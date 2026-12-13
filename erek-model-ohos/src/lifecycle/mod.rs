//! OpenHarmony component discovery (`UIAbility`, `*ExtensionAbility`, `AbilityStage`,
//! ArkUI `ViewPU` / `View` / `@Entry`), JSON5 `module.json` manifest parsing, and
//! steady-state `while (*)` lifecycle harness planning (`ADR-26` §3, `D3`).

mod harness;
mod manifest;

pub use self::harness::{plan_ohos_entry_model, synthesize_ohos_harness};
pub use self::manifest::parse_manifest_src_entries;

use std::collections::{BTreeMap, BTreeSet, HashSet};

use erek_analysis::dataflow::peel_movs;
use erek_analysis::module_link::ModuleLinkTable;
use erek_ir::function::Inst;
use erek_ir::module::{ClassData, ClassRole, Dialect, FunctionKind, Modifiers};
use erek_ir::{
    CallKind, ClassId, Const, ConstId, FuncId, InstId, Module, Op, Sym, ValueDef, ValueId,
};

use crate::ohmurl::OhmUrl;

/// Synthetic global marker loaded to represent framework-supplied `Want`
/// objects passed into Ability / ExtensionAbility lifecycle callbacks.
pub const OHOS_WANT_GLOBAL: &str = "__ohos_want__";

/// Synthetic global marker loaded to represent `UIAbilityContext` /
/// `ExtensionContext` attached to `this.context` on Ability instances.
pub const OHOS_CONTEXT_GLOBAL: &str = "__ohos_ability_context__";

/// Synthetic global condition marker driving non-deterministic dispatch in
/// [`OHOS_HARNESS_FUNC`]'s steady-state lifecycle loop.
pub const OHOS_LIFECYCLE_COND_GLOBAL: &str = "__ohos_lifecycle_cond__";

/// Alias for [`OHOS_LIFECYCLE_COND_GLOBAL`].
pub const OHOS_COND_GLOBAL: &str = OHOS_LIFECYCLE_COND_GLOBAL;

/// Synthetic harness function name appended to augmented modules.
pub const OHOS_HARNESS_FUNC: &str = "__erek_ohos_harness__";

/// Classification of an OpenHarmony framework component class.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum OhosComponentKind {
    /// `UIAbility` / `Ability` / `AbilityStage`.
    Ability,
    /// `*ExtensionAbility` (`FormExtensionAbility`, `WorkSchedulerExtensionAbility`,
    /// `ServiceExtensionAbility`, `UIExtensionAbility`, `BackupExtensionAbility`, …).
    ExtensionAbility,
    /// Declarative ArkUI component (`ViewPU` / `View` / `ViewV2` / `BaseCustomDialog` / `CustomComponent`).
    ArkUiView,
}

/// Discovered OpenHarmony component class and its lifecycle/member methods.
#[derive(Clone, Debug)]
pub struct DiscoveredComponent {
    /// Owning record `ClassId`.
    pub class_id: ClassId,
    /// Constructor `FuncId`.
    pub ctor: FuncId,
    /// Component kind.
    pub kind: OhosComponentKind,
    /// Method name → `FuncId`s (from `DefineClass.members` and prototype stores).
    pub methods: BTreeMap<String, Vec<FuncId>>,
}

fn module_may_have_decorated_view_classes(module: &Module) -> bool {
    [
        "__decorate",
        "Component",
        "ComponentV2",
        "CustomDialog",
        "Entry",
        "Reusable",
        "ReusableV2",
        "__ReusableV2_Inner_Decorator__",
    ]
    .iter()
    .any(|name| module.sym.get(name).is_some())
}

fn decorated_ctors_from_sites(module: &Module, sites: &BTreeSet<InstId>) -> BTreeSet<FuncId> {
    let mut set = BTreeSet::new();
    for &cs in sites {
        if let Some(Op::DefineClass(cls) | Op::DefineSendableClass(cls)) =
            module.inst(cs).map(|i| &i.op)
        {
            set.insert(cls.ctor);
        }
    }
    set
}

/// Discover all OpenHarmony Ability, ExtensionAbility, and ArkUI `ViewPU`/`View`
/// component classes inside `module`.
#[must_use]
pub fn discover_components(
    module: &Module,
    links: &ModuleLinkTable,
    manifest_json: Option<&str>,
) -> Vec<DiscoveredComponent> {
    discover_components_with_v2_views(module, links, manifest_json, None)
}

#[must_use]
pub(crate) fn discover_components_with_v2_views(
    module: &Module,
    links: &ModuleLinkTable,
    manifest_json: Option<&str>,
    precomputed_view_sites: Option<&BTreeSet<InstId>>,
) -> Vec<DiscoveredComponent> {
    let manifest_entries = manifest_json
        .map(parse_manifest_src_entries)
        .unwrap_or_default();

    let mut decorated_view_ctors: Option<BTreeSet<FuncId>> =
        precomputed_view_sites.map(|sites| decorated_ctors_from_sites(module, sites));

    let mut out = Vec::new();
    let mut seen_ctors = BTreeSet::new();

    for (fi, f) in module.functions.iter().enumerate() {
        let fid = FuncId::new(fi as u32);
        let cid = f.class_id;

        let mut class_defs: Vec<(ValueId, FuncId, Option<ValueId>, ConstId)> = Vec::new();
        let mut class_def_vals: HashSet<ValueId> = HashSet::new();
        for &b in &f.blocks {
            let Some(bb) = module.block(b) else { continue };
            for &iid in &bb.insts {
                if let Some(Inst {
                    op: Op::DefineClass(cls) | Op::DefineSendableClass(cls),
                    result: Some(res),
                    ..
                }) = module.inst(iid)
                {
                    class_defs.push((*res, cls.ctor, cls.heritage, cls.members));
                    class_def_vals.insert(*res);
                }
            }
        }
        if class_defs.is_empty() {
            continue;
        }

        let mut proto_to_cls: BTreeMap<ValueId, ValueId> = BTreeMap::new();
        let mut extra_methods: BTreeMap<ValueId, Vec<(String, FuncId)>> = BTreeMap::new();
        let mut route_registered_classes: HashSet<ValueId> = HashSet::new();
        let mut has_register_named_route = false;

        for &b in &f.blocks {
            let Some(bb) = module.block(b) else { continue };
            for &iid in &bb.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                match &inst.op {
                    Op::LoadProp { object, name } if sym_str(module, *name) == "prototype" => {
                        let root = peel_mov(module, *object);
                        if class_def_vals.contains(&root)
                            && let Some(res) = inst.result
                        {
                            proto_to_cls.insert(res, root);
                        }
                    }
                    Op::StoreProp {
                        object,
                        name,
                        value,
                    }
                    | Op::StoreOwnPropName {
                        object,
                        name,
                        value,
                        ..
                    } if !proto_to_cls.is_empty() => {
                        let root_obj = peel_mov(module, *object);
                        if let Some(&cls_val) = proto_to_cls.get(&root_obj)
                            && let Some(mfid) = peel_closure_func(module, *value)
                        {
                            let mname = sym_str(module, *name);
                            if !mname.is_empty()
                                && !mname.starts_with("#~@")
                                && !mname.starts_with("__erek_v2_mon$")
                            {
                                extra_methods
                                    .entry(cls_val)
                                    .or_default()
                                    .push((mname.to_owned(), mfid));
                            }
                        }
                    }
                    Op::DefineMethod {
                        object, name, func, ..
                    } if !proto_to_cls.is_empty() => {
                        let root_obj = peel_mov(module, *object);
                        if let Some(&cls_val) = proto_to_cls.get(&root_obj)
                            && let Some(mfid) = peel_closure_func(module, *func)
                        {
                            let mname = sym_str(module, *name);
                            if !mname.is_empty()
                                && !mname.starts_with("#~@")
                                && !mname.starts_with("__erek_v2_mon$")
                            {
                                extra_methods
                                    .entry(cls_val)
                                    .or_default()
                                    .push((mname.to_owned(), mfid));
                            }
                        }
                    }
                    Op::Call {
                        callee,
                        args,
                        kind: CallKind::Direct | CallKind::Dynamic,
                        ..
                    } => {
                        let croot = peel_mov(module, *callee);
                        if let Some(ValueDef::Inst(ciid)) = module.value(croot).map(|v| v.def)
                            && let Some(Op::TryGetGlobal { name, .. }) =
                                module.inst(ciid).map(|i| &i.op)
                        {
                            match sym_str(module, *name) {
                                "registerNamedRoute" => {
                                    has_register_named_route = true;
                                }
                                "loadDocument" => {
                                    if let Some(&first_arg) = args.first() {
                                        let new_v = peel_mov(module, first_arg);
                                        if let Some(ValueDef::Inst(niid)) =
                                            module.value(new_v).map(|v| v.def)
                                            && let Some(Op::Call {
                                                callee: new_callee,
                                                kind: CallKind::New,
                                                ..
                                            }) = module.inst(niid).map(|i| &i.op)
                                        {
                                            let cls_root = peel_mov(module, *new_callee);
                                            if class_def_vals.contains(&cls_root) {
                                                route_registered_classes.insert(cls_root);
                                            }
                                        }
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                    _ => {}
                }
            }
        }

        let record_desc = module
            .class(cid)
            .map_or("", |cls_data| sym_str(module, cls_data.descriptor));
        let in_manifest = manifest_entries
            .iter()
            .any(|e| record_desc.contains(e.as_str()));

        for (cls_val, ctor, heritage, members) in class_defs {
            if module.func(ctor).is_none() || !seen_ctors.insert(ctor) {
                continue;
            }
            let mut methods = collect_member_methods(module, members);
            if let Some(extras) = extra_methods.get(&cls_val) {
                for (mname, mfid) in extras {
                    if module.func(*mfid).is_none() {
                        continue;
                    }
                    let list = methods.entry(mname.clone()).or_default();
                    if !list.contains(mfid) {
                        list.push(*mfid);
                    }
                }
            }

            let is_route_target =
                has_register_named_route || route_registered_classes.contains(&cls_val);
            let heritage_kind = heritage.and_then(|h| classify_heritage(module, links, fid, h));
            let inferred_kind = heritage_kind
                .or_else(|| {
                    let ctors = decorated_view_ctors.get_or_insert_with(|| {
                        if !module_may_have_decorated_view_classes(module) {
                            return BTreeSet::new();
                        }
                        let lex_env =
                            erek_analysis::dataflow::StaticLexEnvIndex::build(module, links);
                        let scan =
                            crate::reactive::arkui_v2::scan_arkui_v2(module, links, &lex_env);
                        decorated_ctors_from_sites(module, &scan.view_decorated_classes)
                    });
                    ctors
                        .contains(&ctor)
                        .then_some(OhosComponentKind::ArkUiView)
                })
                .or_else(|| {
                    infer_kind_from_methods(module, &methods, in_manifest, is_route_target)
                });
            if let Some(kind) = inferred_kind {
                out.push(DiscoveredComponent {
                    class_id: cid,
                    ctor,
                    kind,
                    methods,
                });
            }
        }
    }

    discover_static_components(module, links, &manifest_entries, &mut seen_ctors, &mut out);

    out
}

fn short_static_member_name(raw: &str) -> &str {
    raw.rsplit(['#', '.']).next().unwrap_or(raw)
}

fn static_descriptor_leaf(raw: &str) -> &str {
    let stripped = OhmUrl::strip_descriptor(raw);
    let peeled = OhmUrl::peel_ohmurl_path(stripped);
    let after_slash = peeled.rsplit('/').next().unwrap_or(peeled);
    let after_dollar = match after_slash.rsplit_once('$') {
        Some((_, tail)) if !tail.is_empty() => tail,
        _ => after_slash,
    };
    let leaf = after_dollar.rsplit('.').next().unwrap_or(after_dollar);
    leaf.split('<').next().unwrap_or(leaf)
}

fn is_static_synthetic_carrier_name(s: &str) -> bool {
    s.contains("%%lambda-")
        || s.contains("LambdaObject")
        || s.contains("$lambda$")
        || s.contains("%%partial-")
}

fn discover_static_components(
    module: &Module,
    links: &ModuleLinkTable,
    manifest_entries: &BTreeSet<String>,
    seen_ctors: &mut BTreeSet<FuncId>,
    out: &mut Vec<DiscoveredComponent>,
) {
    for (ci, cls) in module.classes.iter().enumerate() {
        if cls.role != ClassRole::Normal
            || cls.is_external()
            || cls.modifiers.intersects(
                Modifiers::INTERFACE
                    .union(Modifiers::ANNOTATION)
                    .union(Modifiers::ENUM)
                    .union(Modifiers::ABSTRACT),
            )
        {
            continue;
        }
        let desc = sym_str(module, cls.descriptor);
        let cname = sym_str(module, cls.name);
        if desc == "LETSGLOBAL;"
            || desc.ends_with("/ETSGLOBAL;")
            || is_static_synthetic_carrier_name(desc)
            || is_static_synthetic_carrier_name(cname)
        {
            continue;
        }
        let leaf = static_descriptor_leaf(if desc.is_empty() { cname } else { desc });
        if leaf.starts_with("__Options_") || leaf.starts_with("$$Options_") {
            continue;
        }
        let has_static_dialect_method = cls.methods.iter().any(|&mfid| {
            module
                .func(mfid)
                .is_some_and(|fd| fd.dialect == Dialect::StaticArkTS)
        });
        if !has_static_dialect_method {
            continue;
        }

        let mut ctor_opt: Option<FuncId> = None;
        for &mfid in &cls.methods {
            let Some(mfd) = module.func(mfid) else {
                continue;
            };
            if mfd.dialect != Dialect::StaticArkTS
                || mfd.modifiers.contains(Modifiers::STATIC)
                || mfd.is_bodyless()
                || mfd.blocks.is_empty()
            {
                continue;
            }
            let short = short_static_member_name(sym_str(module, mfd.name));
            if mfd.kind == FunctionKind::Constructor
                || matches!(short, "<ctor>" | "_ctor_" | "constructor")
            {
                ctor_opt = Some(mfid);
                break;
            }
        }
        let Some(ctor) = ctor_opt else {
            continue;
        };
        if !seen_ctors.insert(ctor) {
            continue;
        }

        let mut methods: BTreeMap<String, Vec<FuncId>> = BTreeMap::new();
        for &mfid in &cls.methods {
            if mfid == ctor {
                continue;
            }
            let Some(mfd) = module.func(mfid) else {
                continue;
            };
            if mfd.dialect != Dialect::StaticArkTS
                || mfd.modifiers.contains(Modifiers::STATIC)
                || mfd.is_bodyless()
                || mfd.blocks.is_empty()
            {
                continue;
            }
            let short = short_static_member_name(sym_str(module, mfd.name));
            if short.is_empty()
                || short.starts_with("%%")
                || matches!(
                    short,
                    "<ctor>" | "_ctor_" | "constructor" | "__updateStruct" | "__toRecord"
                )
            {
                continue;
            }
            let list = methods.entry(short.to_owned()).or_default();
            if !list.contains(&mfid) {
                list.push(mfid);
            }
        }

        let cid = ClassId::new(ci as u32);
        let inferred_kind = classify_static_super_chain(module, links, cid)
            .or_else(|| classify_static_view_annotations(module, cls))
            .or_else(|| {
                let peeled =
                    OhmUrl::peel_ohmurl_path(OhmUrl::strip_descriptor(desc)).replace('.', "/");
                let in_manifest = manifest_entries.iter().any(|e| {
                    desc.contains(e.as_str())
                        || peeled.contains(e.as_str())
                        || (!leaf.is_empty() && e.rsplit('/').next().is_some_and(|el| el == leaf))
                });
                infer_kind_from_methods(module, &methods, in_manifest, false)
            });

        if let Some(kind) = inferred_kind {
            out.push(DiscoveredComponent {
                class_id: cid,
                ctor,
                kind,
                methods,
            });
        }
    }
}

fn classify_static_super_chain(
    module: &Module,
    links: &ModuleLinkTable,
    start_cid: ClassId,
) -> Option<OhosComponentKind> {
    let mut work: Vec<ClassId> = Vec::new();
    let mut visited: BTreeSet<ClassId> = BTreeSet::new();
    visited.insert(start_cid);
    if let Some(cls) = module.class(start_cid) {
        for &icid in cls.interfaces.iter().rev() {
            work.push(icid);
        }
        if let Some(scid) = cls.super_class {
            work.push(scid);
        }
    }

    while let Some(cur_cid) = work.pop() {
        if !visited.insert(cur_cid) || visited.len() > 64 {
            continue;
        }
        let Some(scls) = module.class(cur_cid) else {
            continue;
        };
        let sdesc = sym_str(module, scls.descriptor);
        let sname = sym_str(module, scls.name);
        for cand in [static_descriptor_leaf(sdesc), static_descriptor_leaf(sname)] {
            if !cand.is_empty()
                && let Some(kind) = classify_base_class_name(cand)
            {
                return Some(kind);
            }
        }
        for &icid in scls.interfaces.iter().rev() {
            if !visited.contains(&icid) {
                work.push(icid);
            }
        }
        if let Some(next_sup) = scls.super_class {
            if !visited.contains(&next_sup) {
                work.push(next_sup);
            }
        } else if scls.is_external()
            && !sdesc.is_empty()
            && let Some(def_cid) = links.static_class_by_descriptor(sdesc)
            && !visited.contains(&def_cid)
        {
            work.push(def_cid);
        }
    }
    None
}

fn classify_static_view_annotations(module: &Module, cls: &ClassData) -> Option<OhosComponentKind> {
    for ann in &cls.annotations {
        let Some(acls) = module.class(ann.class) else {
            continue;
        };
        let adesc = sym_str(module, acls.descriptor);
        let aname = sym_str(module, acls.name);
        let raw_leaf = {
            let l = static_descriptor_leaf(adesc);
            if l.is_empty() {
                static_descriptor_leaf(aname)
            } else {
                l
            }
        };
        let clean = raw_leaf.strip_suffix("Annotation").unwrap_or(raw_leaf);
        if matches!(
            clean,
            "Entry"
                | "Component"
                | "ComponentV2"
                | "CustomDialog"
                | "Reusable"
                | "ReusableV2"
                | "__ReusableV2_Inner_Decorator__"
        ) {
            return Some(OhosComponentKind::ArkUiView);
        }
    }
    None
}

fn collect_member_methods(module: &Module, members: ConstId) -> BTreeMap<String, Vec<FuncId>> {
    let mut map: BTreeMap<String, Vec<FuncId>> = BTreeMap::new();
    let Some(Const::ArrayLiteral(items)) = module.consts.get(members) else {
        return map;
    };
    let mut pending_name: Option<String> = None;
    for &item_cid in items {
        match module.consts.get(item_cid) {
            Some(Const::String(s)) => {
                pending_name = Some(sym_str(module, *s).to_owned());
            }
            Some(Const::MethodRef { func: fid, .. }) => {
                if let Some(name) = pending_name.take()
                    && !name.is_empty()
                {
                    let list = map.entry(name).or_default();
                    if !list.contains(fid) {
                        list.push(*fid);
                    }
                }
            }
            _ => {}
        }
    }
    map
}

fn classify_heritage(
    module: &Module,
    links: &ModuleLinkTable,
    in_func: FuncId,
    heritage: ValueId,
) -> Option<OhosComponentKind> {
    let base_name = resolve_heritage_name(module, links, in_func, heritage)?;
    classify_base_class_name(&base_name)
}

fn classify_base_class_name(name: &str) -> Option<OhosComponentKind> {
    let leaf = name.rsplit('.').next().unwrap_or(name);
    if crate::generated::arkui_tables::classify_arkui_view_base(leaf).is_some()
        || matches!(
            leaf,
            "CustomComponent" | "CustomComponentV2" | "BaseCustomDialog"
        )
    {
        return Some(OhosComponentKind::ArkUiView);
    }
    if matches!(
        leaf,
        "UIAbility" | "Ability" | "AbilityStage" | "EmbeddableUIAbility"
    ) {
        return Some(OhosComponentKind::Ability);
    }
    if leaf.ends_with("ExtensionAbility") || leaf == "DataShareExtAbility" {
        return Some(OhosComponentKind::ExtensionAbility);
    }
    None
}

fn find_module_slot_store(
    links: &ModuleLinkTable,
    cid: ClassId,
    slot: u32,
) -> Option<(FuncId, ValueId)> {
    links
        .stored_values(erek_analysis::module_link::ModuleSlotRef {
            class_id: cid,
            slot,
        })
        .first()
        .copied()
}

/// Iteratively resolve an `Op::DefineClass` heritage `ValueId` into a dotted
/// superclass name (`UIAbility`, `ViewPU`, `ViewV2`, …) across local and
/// cross-record `extends` chains with cycle protection (`0` recursion).
pub fn resolve_heritage_name(
    module: &Module,
    links: &ModuleLinkTable,
    in_func: FuncId,
    val: ValueId,
) -> Option<String> {
    let mut cur_func = in_func;
    let mut cur = val;
    let mut suffixes: Vec<&str> = Vec::new();
    let mut visited: HashSet<(FuncId, ValueId)> = HashSet::new();
    let mut class_hops = 0usize;
    let mut acc = loop {
        let root = peel_mov(module, cur);
        if !visited.insert((cur_func, root)) {
            return None;
        }
        let ValueDef::Inst(iid) = module.value(root)?.def else {
            return None;
        };
        match &module.inst(iid)?.op {
            Op::TryGetGlobal { name, .. } => break sym_str(module, *name).to_owned(),
            Op::DefineClass(cls) | Op::DefineSendableClass(cls) => {
                class_hops += 1;
                if class_hops > 32 {
                    return None;
                }
                let parent_h = cls.heritage?;
                if let Some(owner_f) = links.inst_func(module, iid) {
                    cur_func = owner_f;
                }
                suffixes.clear();
                cur = parent_h;
            }
            Op::ThrowUndefinedIfHoleWithName { value, .. }
            | Op::ThrowUndefinedIfHole { value, .. } => {
                cur = *value;
            }
            Op::Call {
                callee,
                args,
                kind: CallKind::Direct | CallKind::Dynamic,
                ..
            } => {
                let pcal = peel_mov(module, *callee);
                let callee_name = match module.value(pcal).map(|v| v.def) {
                    Some(ValueDef::Inst(ci)) => match module.inst(ci).map(|i| &i.op) {
                        Some(Op::TryGetGlobal { name, .. } | Op::LoadProp { name, .. }) => {
                            Some(sym_str(module, *name))
                        }
                        _ => None,
                    },
                    _ => None,
                };
                if callee_name.is_some_and(|s| s == "__decorate" || s.ends_with("__decorate"))
                    && args.len() == 2
                {
                    cur = args[1];
                } else if args.len() == 1
                    && callee_name
                        .and_then(crate::generated::arkui_tables::classify_arkui_decorator_ident)
                        .is_some()
                {
                    cur = args[0];
                } else {
                    return None;
                }
            }
            Op::LoadProp { object, name } => {
                let leaf = sym_str(module, *name);
                if suffixes.is_empty() && classify_base_class_name(leaf).is_some() {
                    break leaf.to_owned();
                }
                suffixes.push(leaf);
                cur = *object;
            }
            Op::LoadModuleVar { index, kind } => {
                class_hops += 1;
                if class_hops > 32 {
                    return None;
                }
                let cid = links
                    .func_class(cur_func)
                    .or_else(|| module.func(cur_func).map(|f| f.class_id))?;
                if kind.is_local() {
                    let (store_fid, stored_val) = find_module_slot_store(links, cid, *index)?;
                    cur_func = store_fid;
                    cur = stored_val;
                    continue;
                }
                let target = links.external_load(cid, *index)?;
                let mut resolved: Option<String> = None;
                for &(spec, imp) in &target.external_imports {
                    let imp_s = sym_str(module, imp);
                    let spec_s = sym_str(module, spec);
                    if imp_s != "default" && classify_base_class_name(imp_s).is_some() {
                        resolved = Some(imp_s.to_owned());
                        break;
                    }
                    if let Some(tail) = spec_s.rsplit(['.', ':']).next()
                        && classify_base_class_name(tail).is_some()
                    {
                        resolved = Some(tail.to_owned());
                        break;
                    }
                }
                if let Some(sdk_name) = resolved {
                    break sdk_name;
                }
                let mut next_hop: Option<(FuncId, ValueId)> = None;
                for sr in &target.slots {
                    if let Some(hop) = find_module_slot_store(links, sr.class_id, sr.slot) {
                        next_hop = Some(hop);
                        break;
                    }
                }
                let (store_fid, stored_val) = next_hop?;
                cur_func = store_fid;
                cur = stored_val;
            }
            _ => return None,
        }
    };
    for suf in suffixes.into_iter().rev() {
        acc.push('.');
        acc.push_str(suf);
    }
    Some(acc)
}

fn infer_kind_from_methods(
    module: &Module,
    methods: &BTreeMap<String, Vec<FuncId>>,
    in_manifest: bool,
    is_route_target: bool,
) -> Option<OhosComponentKind> {
    if methods.contains_key("initialRender")
        && (methods.contains_key("rerender")
            || methods.contains_key("updateStateVars")
            || methods.contains_key("purgeVariableDependenciesOnElmtId")
            || methods
                .values()
                .flatten()
                .any(|&mfid| func_calls_observe(module, mfid)))
    {
        return Some(OhosComponentKind::ArkUiView);
    }
    if methods.contains_key("__initializeStruct")
        && (methods.contains_key("_build") || methods.contains_key("build"))
    {
        return Some(OhosComponentKind::ArkUiView);
    }
    if (is_route_target || methods.contains_key("getEntryName"))
        && (methods.contains_key("initialRender") || methods.contains_key("build"))
    {
        return Some(OhosComponentKind::ArkUiView);
    }
    if methods.contains_key("onWindowStageCreate") {
        return Some(OhosComponentKind::Ability);
    }
    if in_manifest {
        if methods.contains_key("onAddForm")
            || methods.contains_key("onWorkStart")
            || methods.contains_key("onConnect")
            || methods.contains_key("onRequest")
        {
            return Some(OhosComponentKind::ExtensionAbility);
        }
        if methods.contains_key("onCreate") || methods.contains_key("onForeground") {
            return Some(OhosComponentKind::Ability);
        }
    }
    None
}

pub(super) fn func_calls_observe(module: &Module, fid: FuncId) -> bool {
    let Some(fd) = module.func(fid) else {
        return false;
    };
    for &b in &fd.blocks {
        let Some(bb) = module.block(b) else { continue };
        for &iid in &bb.insts {
            if let Some(Inst {
                op: Op::LoadProp { name, .. },
                ..
            }) = module.inst(iid)
            {
                let s = sym_str(module, *name);
                if matches!(
                    s,
                    "observeComponentCreation2"
                        | "observeComponentCreation"
                        | "observeRecycleComponentCreation"
                ) {
                    return true;
                }
            }
        }
    }
    false
}

fn peel_mov(module: &Module, v: ValueId) -> ValueId {
    peel_movs(module, v)
}

fn peel_closure_func(module: &Module, mut v: ValueId) -> Option<FuncId> {
    let mut visited = HashSet::new();
    while visited.insert(v) {
        let ValueDef::Inst(iid) = module.value(v)?.def else {
            return None;
        };
        match &module.inst(iid)?.op {
            Op::Mov { src }
            | Op::AllocClosure { func: src }
            | Op::CreateGenerator { func: src }
            | Op::CreateAsyncGenerator { func: src }
            | Op::DefineMethod { func: src, .. } => {
                v = *src;
            }
            Op::DefineFunc { body, .. } => return Some(*body),
            Op::LoadConst(c) => {
                return match module.consts.get(*c) {
                    Some(Const::MethodRef { func: f, .. }) => Some(*f),
                    _ => None,
                };
            }
            _ => return None,
        }
    }
    None
}

fn sym_str(module: &Module, sym: Sym) -> &str {
    module.sym.resolve(sym).unwrap_or("")
}
