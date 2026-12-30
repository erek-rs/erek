//! OpenHarmony component discovery (`UIAbility`, `*ExtensionAbility`, `AbilityStage`,
//! ArkUI `ViewPU` / `View` / `@Entry`), JSON5 `module.json` manifest parsing, and
//! non-deterministic steady-state `while (*)` lifecycle harness planning (`#94`).

mod harness;
mod manifest;

pub(crate) use self::harness::plan_ohos_entry_model_with_ctx;
pub use self::harness::{plan_ohos_entry_model, synthesize_ohos_harness};
pub use self::manifest::parse_manifest_src_entries;

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use erek_analysis::bridge::BridgeHostContextSpec;
use erek_analysis::module_link::ModuleLinkTable;
use erek_ir::function::Inst;
use erek_ir::module::{ClassData, ClassRole, Dialect, FunctionKind, Modifiers};
use erek_ir::query::{CarrierPolicy, peel_closure_func_with_policy, peel_movs};
use erek_ir::{CallKind, ClassId, FuncId, InstId, Module, Op, Sym, ValueDef, ValueId};

use crate::ohmurl::OhmUrl;

/// OpenHarmony synthetic global, lifecycle harness, and RNOH host-context
/// symbol namespace (`#148`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OhosSymbols;

impl OhosSymbols {
    /// Synthetic global marker loaded to represent framework-supplied `Want`
    /// objects passed into Ability / ExtensionAbility lifecycle callbacks.
    pub const WANT_GLOBAL: &'static str = "__ohos_want__";

    /// Synthetic global marker loaded to represent `UIAbilityContext` /
    /// `ExtensionContext` attached to `this.context` on Ability instances.
    pub const CONTEXT_GLOBAL: &'static str = "__ohos_ability_context__";

    /// Synthetic global condition marker driving non-deterministic dispatch in
    /// [`Self::HARNESS_FUNC`]'s steady-state lifecycle loop.
    pub const LIFECYCLE_COND_GLOBAL: &'static str = "__ohos_lifecycle_cond__";

    /// Alias for [`Self::LIFECYCLE_COND_GLOBAL`].
    pub const COND_GLOBAL: &'static str = Self::LIFECYCLE_COND_GLOBAL;

    /// Synthetic harness function name appended to augmented modules.
    pub const HARNESS_FUNC: &'static str = "__erek_ohos_harness__";

    /// Host-context materialization spec for OpenHarmony / RNOH `TurboModule`
    /// instances (`this.ctx.{uiAbilityContext, abilityContext, rnInstance}` and
    /// `this.context` rooted at [`Self::CONTEXT_GLOBAL`]).
    pub const BRIDGE_HOST_CONTEXT: BridgeHostContextSpec = BridgeHostContextSpec {
        root_context_global: Self::CONTEXT_GLOBAL,
        wrapper_context_props: &["uiAbilityContext", "abilityContext"],
        wrapper_fresh_obj_props: &["rnInstance"],
        instance_wrapper_prop: Some("ctx"),
        instance_root_prop: Some("context"),
    };
}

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

pub(super) enum LifecycleScanProvider<'a> {
    PrecomputedViews {
        links: &'a ModuleLinkTable,
        view_sites: &'a BTreeSet<InstId>,
    },
    Links {
        links: &'a ModuleLinkTable,
        cached_scan: Option<Box<crate::reactive::arkui_v2::ArkUiV2Scan>>,
    },
    Ctx(&'a mut erek_analysis::bridge::PrepareCtx),
}

impl LifecycleScanProvider<'_> {
    pub(super) fn link_table(&mut self, module: &Module) -> &ModuleLinkTable {
        match self {
            Self::PrecomputedViews { links, .. } | Self::Links { links, .. } => links,
            Self::Ctx(ctx) => ctx.ensure_links(module),
        }
    }

    pub(super) fn cached_link_table(&mut self, module: &Module) -> &ModuleLinkTable {
        match self {
            Self::PrecomputedViews { links, .. } | Self::Links { links, .. } => links,
            Self::Ctx(ctx) => {
                if ctx.cached_links().is_none() {
                    return ctx.ensure_links(module);
                }
                ctx.cached_links()
                    .expect("cached_links checked non-empty above")
            }
        }
    }

    pub(super) fn decorated_view_ctors(&mut self, module: &Module) -> BTreeSet<FuncId> {
        match self {
            Self::PrecomputedViews { view_sites, .. } => {
                decorated_ctors_from_sites(module, view_sites)
            }
            Self::Links { links, cached_scan } => {
                if !module_may_have_decorated_view_classes(module) {
                    return BTreeSet::new();
                }
                let scan = cached_scan.get_or_insert_with(|| {
                    let lex_env = erek_analysis::dataflow::StaticLexEnvIndex::build(module, links);
                    Box::new(crate::reactive::arkui_v2::scan_arkui_v2(
                        module, links, &lex_env,
                    ))
                });
                decorated_ctors_from_sites(module, &scan.view_decorated_classes)
            }
            Self::Ctx(ctx) => {
                if !module_may_have_decorated_view_classes(module) {
                    return BTreeSet::new();
                }
                let scan = crate::reactive::arkui_v2::ensure_arkui_v2_scan(module, ctx);
                decorated_ctors_from_sites(module, &scan.view_decorated_classes)
            }
        }
    }

    pub(super) fn with_scan<R>(
        &mut self,
        module: &Module,
        f: impl FnOnce(&crate::reactive::arkui_v2::ArkUiV2Scan) -> R,
    ) -> R {
        match self {
            Self::PrecomputedViews { links, .. } => {
                let lex_env = erek_analysis::dataflow::StaticLexEnvIndex::build(module, links);
                let scan = crate::reactive::arkui_v2::scan_arkui_v2(module, links, &lex_env);
                f(&scan)
            }
            Self::Links { links, cached_scan } => {
                let scan = cached_scan.get_or_insert_with(|| {
                    let lex_env = erek_analysis::dataflow::StaticLexEnvIndex::build(module, links);
                    Box::new(crate::reactive::arkui_v2::scan_arkui_v2(
                        module, links, &lex_env,
                    ))
                });
                f(scan)
            }
            Self::Ctx(ctx) => {
                let scan = crate::reactive::arkui_v2::ensure_arkui_v2_scan(module, ctx);
                f(&scan)
            }
        }
    }
}

/// Discover all OpenHarmony Ability, ExtensionAbility, and ArkUI `ViewPU`/`View`
/// component classes inside `module`.
#[must_use]
pub fn discover_components(
    module: &Module,
    links: &ModuleLinkTable,
    manifest_json: Option<&str>,
) -> Vec<DiscoveredComponent> {
    let mut provider = LifecycleScanProvider::Links {
        links,
        cached_scan: None,
    };
    discover_components_with_provider(module, &mut provider, manifest_json)
}

#[must_use]
pub(crate) fn discover_components_with_v2_views(
    module: &Module,
    links: &ModuleLinkTable,
    manifest_json: Option<&str>,
    precomputed_view_sites: Option<&BTreeSet<InstId>>,
) -> Vec<DiscoveredComponent> {
    let mut provider = match precomputed_view_sites {
        Some(view_sites) => LifecycleScanProvider::PrecomputedViews { links, view_sites },
        None => LifecycleScanProvider::Links {
            links,
            cached_scan: None,
        },
    };
    discover_components_with_provider(module, &mut provider, manifest_json)
}

#[must_use]
pub(super) fn discover_components_with_provider(
    module: &Module,
    provider: &mut LifecycleScanProvider<'_>,
    manifest_json: Option<&str>,
) -> Vec<DiscoveredComponent> {
    let _ = provider.link_table(module);
    let manifest_entries = manifest_json
        .map(parse_manifest_src_entries)
        .unwrap_or_default();

    let mut decorated_view_ctors: Option<BTreeSet<FuncId>> = match provider {
        LifecycleScanProvider::PrecomputedViews { view_sites, .. } => {
            Some(decorated_ctors_from_sites(module, view_sites))
        }
        LifecycleScanProvider::Links { .. } | LifecycleScanProvider::Ctx(_) => None,
    };

    let mut out = Vec::new();
    let mut seen_ctors = BTreeSet::new();
    let peeled = crate::reactive::PeeledVals::build(module);
    let mut lazy_lex_puts: Option<UniqueRecLexPuts> = None;
    let mut heritage_memo = HeritageMemo::default();

    for (fi, f) in module.functions.iter().enumerate() {
        let fid = FuncId::new(fi as u32);
        let cid = f.class_id;

        let mut class_defs: Vec<(ValueId, FuncId, Option<ValueId>, InstId)> = Vec::new();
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
                    class_defs.push((*res, cls.ctor, cls.heritage, iid));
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
                        let root = peeled.mov(*object);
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
                        let root_obj = peeled.mov(*object);
                        if let Some(&cls_val) = proto_to_cls.get(&root_obj)
                            && let Some(mfid) = peel_closure_func_with_policy(
                                module,
                                *value,
                                CarrierPolicy::METHOD_OR_CLOSURE,
                            )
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
                        let root_obj = peeled.mov(*object);
                        if let Some(&cls_val) = proto_to_cls.get(&root_obj)
                            && let Some(mfid) = peel_closure_func_with_policy(
                                module,
                                *func,
                                CarrierPolicy::METHOD_OR_CLOSURE,
                            )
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
                        let croot = peeled.mov(*callee);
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
                                        let new_v = peeled.mov(first_arg);
                                        if let Some(ValueDef::Inst(niid)) =
                                            module.value(new_v).map(|v| v.def)
                                            && let Some(Op::Call {
                                                callee: new_callee,
                                                kind: CallKind::New,
                                                ..
                                            }) = module.inst(niid).map(|i| &i.op)
                                        {
                                            let cls_root = peeled.mov(*new_callee);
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

        for (cls_val, ctor, heritage, cls_iid) in class_defs {
            if module.func(ctor).is_none() || !seen_ctors.insert(ctor) {
                continue;
            }
            let mut methods = module.inst(cls_iid).map_or_else(BTreeMap::new, |inst| {
                collect_member_methods(module, &inst.op)
            });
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
            let heritage_kind = heritage.and_then(|h| {
                classify_heritage_with_lex(
                    Some(&peeled),
                    module,
                    provider.cached_link_table(module),
                    &mut lazy_lex_puts,
                    &mut heritage_memo,
                    fid,
                    h,
                )
            });
            let inferred_kind = heritage_kind
                .or_else(|| {
                    let ctors = decorated_view_ctors
                        .get_or_insert_with(|| provider.decorated_view_ctors(module));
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

    discover_static_components(
        module,
        provider.cached_link_table(module),
        &manifest_entries,
        &mut seen_ctors,
        &mut out,
    );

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

fn collect_member_methods(module: &Module, op: &Op) -> BTreeMap<String, Vec<FuncId>> {
    let mut map: BTreeMap<String, Vec<FuncId>> = BTreeMap::new();
    op.for_each_class_method(module, |m| {
        let Some(s) = m.key_sym else {
            return;
        };
        let name = sym_str(module, s);
        if !name.is_empty() {
            let list = map.entry(name.to_owned()).or_default();
            if !list.contains(&m.func) {
                list.push(m.func);
            }
        }
    });
    map
}

type UniqueRecLexPuts =
    erek_ir::collections::DetHashMap<(ClassId, u8, u16), Option<(FuncId, ValueId)>>;

fn build_unique_rec_lex_puts(
    peeled: Option<&crate::reactive::PeeledVals>,
    module: &Module,
    links: &ModuleLinkTable,
) -> UniqueRecLexPuts {
    let mut map: UniqueRecLexPuts = erek_ir::collections::DetHashMap::default();
    for (fi, fd) in module.functions.iter().enumerate() {
        if fd.blocks.is_empty() {
            continue;
        }
        let fid = FuncId::new(fi as u32);
        let cid = links.func_class(fid).unwrap_or(fd.class_id);
        for &b in &fd.blocks {
            let Some(bb) = module.block(b) else { continue };
            for &iid in &bb.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                if let Op::PutLexVar {
                    slot, value, kind, ..
                } = &inst.op
                    && *kind != erek_ir::LexEnvKind::Patch
                    && !erek_analysis::dataflow::const_strings::is_nullish_val(module, *value)
                {
                    let pv = match peeled {
                        Some(p) => p.get(*value),
                        None => erek_ir::query::peel_movs_and_hole_checks(module, *value),
                    };
                    let key = (cid, crate::reactive::lex_kind_tag(*kind), *slot);
                    match map.get_mut(&key) {
                        None => {
                            map.insert(key, Some((fid, pv)));
                        }
                        Some(Some((_, prev_v))) if *prev_v == pv => {}
                        Some(cur @ Some(_)) => {
                            *cur = None;
                        }
                        Some(None) => {}
                    }
                }
            }
        }
    }
    map
}

fn classify_heritage_with_lex(
    peeled: Option<&crate::reactive::PeeledVals>,
    module: &Module,
    links: &ModuleLinkTable,
    lazy_lex_puts: &mut Option<UniqueRecLexPuts>,
    heritage_memo: &mut HeritageMemo,
    in_func: FuncId,
    heritage: ValueId,
) -> Option<OhosComponentKind> {
    let rope = resolve_heritage_rope_inner(
        peeled,
        module,
        links,
        lazy_lex_puts,
        heritage_memo,
        in_func,
        heritage,
    )?;
    let leaf = heritage_memo.tail_leaf(module, rope)?;
    classify_base_class_name(leaf)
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
    let mut lazy_lex_puts = None;
    let mut heritage_memo = HeritageMemo::default();
    let rope = resolve_heritage_rope_inner(
        None,
        module,
        links,
        &mut lazy_lex_puts,
        &mut heritage_memo,
        in_func,
        val,
    )?;
    heritage_memo.materialize_string(module, rope)
}

type HeritageStateKey = (FuncId, ValueId, bool);

#[derive(Clone, Copy)]
enum HeritageRopeNode {
    Sym(Sym),
    SymByteOffset { sym: Sym, start: u32 },
    Dot { base: u32, leaf: Sym },
}

#[derive(Clone, Copy)]
enum HeritageMemoVal {
    InProgress,
    Done {
        rope: Option<u32>,
        from_define_class: bool,
    },
}

#[derive(Default)]
struct HeritageMemo {
    nodes: Vec<HeritageRopeNode>,
    states: HashMap<HeritageStateKey, HeritageMemoVal>,
}

impl HeritageMemo {
    fn push_node(&mut self, node: HeritageRopeNode) -> Option<u32> {
        let idx = u32::try_from(self.nodes.len()).ok()?;
        self.nodes.push(node);
        Some(idx)
    }

    fn push_dot(&mut self, base: u32, leaf: Sym) -> Option<u32> {
        self.push_node(HeritageRopeNode::Dot { base, leaf })
    }

    fn tail_leaf<'a>(&'a self, module: &'a Module, rope: u32) -> Option<&'a str> {
        match self.nodes.get(rope as usize)? {
            HeritageRopeNode::Sym(sym) => {
                let s = sym_str(module, *sym);
                Some(s.rsplit('.').next().unwrap_or(s))
            }
            HeritageRopeNode::SymByteOffset { sym, start } => {
                let s = sym_str(module, *sym).get(*start as usize..)?;
                Some(s.rsplit('.').next().unwrap_or(s))
            }
            HeritageRopeNode::Dot { leaf, .. } => Some(sym_str(module, *leaf)),
        }
    }

    fn materialize_string(&self, module: &Module, rope: u32) -> Option<String> {
        let mut leaves: Vec<&str> = Vec::new();
        let mut cur = rope;
        let mut total_len: usize = 0;
        let mut steps: usize = 0;
        let max_steps = self.nodes.len();
        let root_atom: &str = loop {
            if steps > max_steps {
                return None;
            }
            steps += 1;
            match self.nodes.get(cur as usize)? {
                HeritageRopeNode::Sym(sym) => {
                    let s = sym_str(module, *sym);
                    total_len = total_len.saturating_add(s.len());
                    break s;
                }
                HeritageRopeNode::SymByteOffset { sym, start } => {
                    let s = sym_str(module, *sym).get(*start as usize..)?;
                    total_len = total_len.saturating_add(s.len());
                    break s;
                }
                HeritageRopeNode::Dot { base, leaf } => {
                    let ls = sym_str(module, *leaf);
                    total_len = total_len.saturating_add(1 + ls.len());
                    leaves.push(ls);
                    cur = *base;
                }
            }
        };
        let mut out = String::with_capacity(total_len);
        out.push_str(root_atom);
        while let Some(ls) = leaves.pop() {
            out.push('.');
            out.push_str(ls);
        }
        Some(out)
    }
}

#[derive(Clone, Copy)]
enum HeritageFrameOp {
    PassThrough,
    DefineClass,
    AppendSuffix(Sym),
}

struct HeritageDfsFrame {
    state: HeritageStateKey,
    op: HeritageFrameOp,
}

fn resolve_heritage_rope_inner(
    peeled: Option<&crate::reactive::PeeledVals>,
    module: &Module,
    links: &ModuleLinkTable,
    lazy_lex_puts: &mut Option<UniqueRecLexPuts>,
    heritage_memo: &mut HeritageMemo,
    in_func: FuncId,
    val: ValueId,
) -> Option<u32> {
    let peel_val = |v: ValueId| -> ValueId {
        match peeled {
            Some(p) => p.get(v),
            None => erek_ir::query::peel_movs_and_hole_checks(module, v),
        }
    };
    let peel_mov = |v: ValueId| -> ValueId {
        match peeled {
            Some(p) => p.mov(v),
            None => peel_movs(module, v),
        }
    };
    let start_state: HeritageStateKey = (in_func, peel_val(val), false);
    if let Some(&HeritageMemoVal::Done { rope, .. }) = heritage_memo.states.get(&start_state) {
        return rope;
    }

    let mut stack: Vec<HeritageDfsFrame> = Vec::new();
    let mut cur_state: Option<HeritageStateKey> = Some(start_state);
    let mut child_res: (Option<u32>, bool) = (None, false);

    while let Some(state) = cur_state.take() {
        match heritage_memo.states.get(&state).copied() {
            Some(HeritageMemoVal::Done {
                rope,
                from_define_class,
            }) => {
                child_res = (rope, from_define_class);
                break;
            }
            Some(HeritageMemoVal::InProgress) => {
                child_res = (None, false);
                break;
            }
            None => {}
        }
        heritage_memo
            .states
            .insert(state, HeritageMemoVal::InProgress);
        let (cur_func, root, under_prop_suffix) = state;
        let Some(ValueDef::Inst(iid)) = module.value(root).map(|v| v.def) else {
            heritage_memo.states.insert(
                state,
                HeritageMemoVal::Done {
                    rope: None,
                    from_define_class: false,
                },
            );
            child_res = (None, false);
            break;
        };
        let Some(inst) = module.inst(iid) else {
            heritage_memo.states.insert(
                state,
                HeritageMemoVal::Done {
                    rope: None,
                    from_define_class: false,
                },
            );
            child_res = (None, false);
            break;
        };
        match &inst.op {
            Op::TryGetGlobal { name, .. } => {
                let r = heritage_memo.push_node(HeritageRopeNode::Sym(*name));
                heritage_memo.states.insert(
                    state,
                    HeritageMemoVal::Done {
                        rope: r,
                        from_define_class: false,
                    },
                );
                child_res = (r, false);
                break;
            }
            Op::DefineClass(cls) | Op::DefineSendableClass(cls) => {
                if let Some(parent_h) = cls.heritage {
                    let next_func = links.inst_func(module, iid).unwrap_or(cur_func);
                    stack.push(HeritageDfsFrame {
                        state,
                        op: HeritageFrameOp::DefineClass,
                    });
                    cur_state = Some((next_func, peel_val(parent_h), false));
                } else {
                    heritage_memo.states.insert(
                        state,
                        HeritageMemoVal::Done {
                            rope: None,
                            from_define_class: true,
                        },
                    );
                    child_res = (None, true);
                    break;
                }
            }
            Op::GetLexVar { slot, kind, .. } if *kind != erek_ir::LexEnvKind::Patch => {
                let next_hop = links
                    .func_class(cur_func)
                    .or_else(|| module.func(cur_func).map(|f| f.class_id))
                    .and_then(|cid| {
                        let map = lazy_lex_puts.get_or_insert_with(|| {
                            build_unique_rec_lex_puts(peeled, module, links)
                        });
                        map.get(&(cid, crate::reactive::lex_kind_tag(*kind), *slot))
                            .and_then(Option::as_ref)
                            .copied()
                    });
                if let Some((store_fid, stored_val)) = next_hop {
                    stack.push(HeritageDfsFrame {
                        state,
                        op: HeritageFrameOp::PassThrough,
                    });
                    cur_state = Some((store_fid, peel_val(stored_val), under_prop_suffix));
                } else {
                    heritage_memo.states.insert(
                        state,
                        HeritageMemoVal::Done {
                            rope: None,
                            from_define_class: false,
                        },
                    );
                    child_res = (None, false);
                    break;
                }
            }
            Op::ThrowUndefinedIfHoleWithName { value, .. }
            | Op::ThrowUndefinedIfHole { value, .. } => {
                stack.push(HeritageDfsFrame {
                    state,
                    op: HeritageFrameOp::PassThrough,
                });
                cur_state = Some((cur_func, peel_val(*value), under_prop_suffix));
            }
            Op::Call {
                callee,
                args,
                kind: CallKind::Direct | CallKind::Dynamic,
                ..
            } => {
                let pcal = peel_mov(*callee);
                let callee_name = match module.value(pcal).map(|v| v.def) {
                    Some(ValueDef::Inst(ci)) => match module.inst(ci).map(|i| &i.op) {
                        Some(Op::TryGetGlobal { name, .. } | Op::LoadProp { name, .. }) => {
                            Some(sym_str(module, *name))
                        }
                        _ => None,
                    },
                    _ => None,
                };
                let inner_val = if callee_name
                    .is_some_and(|s| s == "__decorate" || s.ends_with("__decorate"))
                    && args.len() == 2
                {
                    Some(args[1])
                } else if args.len() == 1
                    && callee_name
                        .and_then(crate::generated::arkui_tables::classify_arkui_decorator_ident)
                        .is_some()
                {
                    Some(args[0])
                } else {
                    None
                };
                if let Some(inner_v) = inner_val {
                    stack.push(HeritageDfsFrame {
                        state,
                        op: HeritageFrameOp::PassThrough,
                    });
                    cur_state = Some((cur_func, peel_val(inner_v), under_prop_suffix));
                } else {
                    heritage_memo.states.insert(
                        state,
                        HeritageMemoVal::Done {
                            rope: None,
                            from_define_class: false,
                        },
                    );
                    child_res = (None, false);
                    break;
                }
            }
            Op::LoadProp { object, name } => {
                let leaf = sym_str(module, *name);
                if !under_prop_suffix && classify_base_class_name(leaf).is_some() {
                    let r = heritage_memo.push_node(HeritageRopeNode::Sym(*name));
                    heritage_memo.states.insert(
                        state,
                        HeritageMemoVal::Done {
                            rope: r,
                            from_define_class: false,
                        },
                    );
                    child_res = (r, false);
                    break;
                }
                stack.push(HeritageDfsFrame {
                    state,
                    op: HeritageFrameOp::AppendSuffix(*name),
                });
                cur_state = Some((cur_func, peel_val(*object), true));
            }
            Op::LoadModuleVar { index, kind } => {
                let Some(cid) = links
                    .func_class(cur_func)
                    .or_else(|| module.func(cur_func).map(|f| f.class_id))
                else {
                    heritage_memo.states.insert(
                        state,
                        HeritageMemoVal::Done {
                            rope: None,
                            from_define_class: false,
                        },
                    );
                    child_res = (None, false);
                    break;
                };
                if kind.is_local() {
                    if let Some((store_fid, stored_val)) =
                        find_module_slot_store(links, cid, *index)
                    {
                        stack.push(HeritageDfsFrame {
                            state,
                            op: HeritageFrameOp::PassThrough,
                        });
                        cur_state = Some((store_fid, peel_val(stored_val), under_prop_suffix));
                    } else {
                        heritage_memo.states.insert(
                            state,
                            HeritageMemoVal::Done {
                                rope: None,
                                from_define_class: false,
                            },
                        );
                        child_res = (None, false);
                        break;
                    }
                } else if let Some(target) = links.external_load(cid, *index) {
                    let mut resolved: Option<HeritageRopeNode> = None;
                    for &(spec, imp) in &target.external_imports {
                        let imp_s = sym_str(module, imp);
                        if imp_s != "default" && classify_base_class_name(imp_s).is_some() {
                            resolved = Some(HeritageRopeNode::Sym(imp));
                            break;
                        }
                        let spec_s = sym_str(module, spec);
                        if let Some(tail) = spec_s.rsplit(['.', ':']).next()
                            && classify_base_class_name(tail).is_some()
                            && let Ok(start) = u32::try_from(spec_s.len() - tail.len())
                        {
                            resolved = Some(HeritageRopeNode::SymByteOffset { sym: spec, start });
                            break;
                        }
                    }
                    if let Some(sdk_node) = resolved {
                        let r = heritage_memo.push_node(sdk_node);
                        heritage_memo.states.insert(
                            state,
                            HeritageMemoVal::Done {
                                rope: r,
                                from_define_class: false,
                            },
                        );
                        child_res = (r, false);
                        break;
                    }
                    let mut next_hop: Option<(FuncId, ValueId)> = None;
                    for sr in &target.slots {
                        if let Some(hop) = find_module_slot_store(links, sr.class_id, sr.slot) {
                            next_hop = Some(hop);
                            break;
                        }
                    }
                    if let Some((store_fid, stored_val)) = next_hop {
                        stack.push(HeritageDfsFrame {
                            state,
                            op: HeritageFrameOp::PassThrough,
                        });
                        cur_state = Some((store_fid, peel_val(stored_val), under_prop_suffix));
                    } else {
                        heritage_memo.states.insert(
                            state,
                            HeritageMemoVal::Done {
                                rope: None,
                                from_define_class: false,
                            },
                        );
                        child_res = (None, false);
                        break;
                    }
                } else {
                    heritage_memo.states.insert(
                        state,
                        HeritageMemoVal::Done {
                            rope: None,
                            from_define_class: false,
                        },
                    );
                    child_res = (None, false);
                    break;
                }
            }
            _ => {
                heritage_memo.states.insert(
                    state,
                    HeritageMemoVal::Done {
                        rope: None,
                        from_define_class: false,
                    },
                );
                child_res = (None, false);
                break;
            }
        }
    }

    while let Some(frame) = stack.pop() {
        match frame.op {
            HeritageFrameOp::PassThrough => {}
            HeritageFrameOp::DefineClass => {
                child_res.1 = true;
            }
            HeritageFrameOp::AppendSuffix(leaf_sym) => {
                if !child_res.1 {
                    child_res.0 = child_res
                        .0
                        .and_then(|base| heritage_memo.push_dot(base, leaf_sym));
                }
            }
        }
        heritage_memo.states.insert(
            frame.state,
            HeritageMemoVal::Done {
                rope: child_res.0,
                from_define_class: child_res.1,
            },
        );
    }
    child_res.0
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

fn sym_str(module: &Module, sym: Sym) -> &str {
    module.sym.resolve(sym).unwrap_or("")
}

#[cfg(test)]
mod tests {
    use erek_ir::Const;
    use erek_ir::function::{Block, FunctionData, Value};
    use erek_ir::id::BlockId;
    use erek_ir::module::FuncRole;
    use erek_ir::op::{DefineClassData, EnvBase};
    use erek_ir::ty::Ty;
    use erek_ir::verify_module;

    use crate::ohmurl::OHOS_SPECIFIER_POLICY;

    use super::*;

    fn add_fn(
        m: &mut Module,
        cid: ClassId,
        name: &str,
        kind: FunctionKind,
        params: u16,
    ) -> (FuncId, BlockId) {
        let sym = m.sym.intern(name);
        let fid = FuncId::new(m.functions.len() as u32);
        let mut fd = FunctionData::new(cid, sym, kind);
        if name == "func_main_0" {
            fd.role = FuncRole::ModuleInit;
        }
        let bid = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        fd.blocks.push(bid);
        for idx in 0..params {
            let vid = ValueId::new(m.values.len() as u32);
            m.values.push(Value {
                def: ValueDef::Param(idx),
                ty: Ty::Any,
            });
            fd.params.push(vid);
        }
        m.functions.push(fd);
        m.classes[cid.index()].methods.push(fid);
        (fid, bid)
    }

    fn emit_val(m: &mut Module, b: BlockId, op: Op) -> ValueId {
        let iid = InstId::new(m.insts.len() as u32);
        let vid = ValueId::new(m.values.len() as u32);
        m.insts.push(Inst {
            op,
            result: Some(vid),
            block: b,
            loc: None,
        });
        m.values.push(Value {
            def: ValueDef::Inst(iid),
            ty: Ty::Any,
        });
        m.blocks[b.index()].insts.push(iid);
        vid
    }

    fn emit_void(m: &mut Module, b: BlockId, op: Op) {
        let iid = InstId::new(m.insts.len() as u32);
        m.insts.push(Inst {
            op,
            result: None,
            block: b,
            loc: None,
        });
        m.blocks[b.index()].insts.push(iid);
    }

    #[test]
    fn prototype_discovery_excludes_generator_objects_and_retains_closures() {
        let mut m = Module::new();
        let g = m.sym.intern("_GLOBAL");
        m.classes.push(ClassData::new(g, g));
        let cid = ClassId::new(0);

        let (ctor, b_ctor) = add_fn(&mut m, cid, "EntryAbility", FunctionKind::Constructor, 3);
        emit_void(&mut m, b_ctor, Op::Return { value: None });

        let (m_gen, b_gen) = add_fn(&mut m, cid, "genBody", FunctionKind::Generator, 3);
        emit_void(&mut m, b_gen, Op::Return { value: None });

        let (m_agen, b_agen) = add_fn(&mut m, cid, "asyncGenBody", FunctionKind::AsyncGenerator, 3);
        emit_void(&mut m, b_agen, Op::Return { value: None });

        let (m_win, b_win) = add_fn(&mut m, cid, "winStageBody", FunctionKind::Function, 4);
        emit_void(&mut m, b_win, Op::Return { value: None });

        let (m_destroy, b_destroy) = add_fn(&mut m, cid, "destroyBody", FunctionKind::Function, 3);
        emit_void(&mut m, b_destroy, Op::Return { value: None });

        let (_, b_main) = add_fn(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
        let s_ui = m.sym.intern("UIAbility");
        let ui_base = emit_val(
            &mut m,
            b_main,
            Op::TryGetGlobal {
                name: s_ui,
                default: None,
            },
        );
        let c_ns = m.consts.push(Const::Int32(0));
        let members = m.consts.push_array(vec![c_ns]);
        let cls_val = emit_val(
            &mut m,
            b_main,
            Op::DefineClass(Box::new(DefineClassData {
                ctor,
                heritage: Some(ui_base),
                members,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );
        let s_proto = m.sym.intern("prototype");
        let proto = emit_val(
            &mut m,
            b_main,
            Op::LoadProp {
                object: cls_val,
                name: s_proto,
            },
        );

        let df_gen = emit_val(
            &mut m,
            b_main,
            Op::DefineFunc {
                body: m_gen,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
        );
        let cl_gen = emit_val(&mut m, b_main, Op::AllocClosure { func: df_gen });
        let gen_obj = emit_val(&mut m, b_main, Op::CreateGenerator { func: cl_gen });
        let gen_mov = emit_val(&mut m, b_main, Op::Mov { src: gen_obj });
        let s_on_create = m.sym.intern("onCreate");
        emit_void(
            &mut m,
            b_main,
            Op::StoreProp {
                object: proto,
                name: s_on_create,
                value: gen_mov,
            },
        );

        let df_agen = emit_val(
            &mut m,
            b_main,
            Op::DefineFunc {
                body: m_agen,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
        );
        let cl_agen = emit_val(&mut m, b_main, Op::AllocClosure { func: df_agen });
        let agen_obj = emit_val(&mut m, b_main, Op::CreateAsyncGenerator { func: cl_agen });
        let s_on_fg = m.sym.intern("onForeground");
        emit_void(
            &mut m,
            b_main,
            Op::StoreProp {
                object: proto,
                name: s_on_fg,
                value: agen_obj,
            },
        );
        let s_on_bg = m.sym.intern("onBackground");
        let _ = emit_val(
            &mut m,
            b_main,
            Op::DefineMethod {
                object: proto,
                name: s_on_bg,
                func: agen_obj,
                length: 0,
            },
        );

        let df_win = emit_val(
            &mut m,
            b_main,
            Op::DefineFunc {
                body: m_win,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 1,
            },
        );
        let cl_win = emit_val(&mut m, b_main, Op::AllocClosure { func: df_win });
        let cl_win_mov = emit_val(&mut m, b_main, Op::Mov { src: cl_win });
        let s_on_win = m.sym.intern("onWindowStageCreate");
        emit_void(
            &mut m,
            b_main,
            Op::StoreProp {
                object: proto,
                name: s_on_win,
                value: cl_win_mov,
            },
        );

        let df_destroy = emit_val(
            &mut m,
            b_main,
            Op::DefineFunc {
                body: m_destroy,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
        );
        let cl_destroy = emit_val(&mut m, b_main, Op::AllocClosure { func: df_destroy });
        let s_on_destroy = m.sym.intern("onDestroy");
        let _ = emit_val(
            &mut m,
            b_main,
            Op::DefineMethod {
                object: proto,
                name: s_on_destroy,
                func: cl_destroy,
                length: 0,
            },
        );
        emit_void(&mut m, b_main, Op::Return { value: None });

        assert!(verify_module(&m).is_ok());

        let links = ModuleLinkTable::build_with_policy(&m, None, OHOS_SPECIFIER_POLICY);
        let comps = discover_components(&m, &links, None);
        assert_eq!(comps.len(), 1);
        let comp = &comps[0];
        assert_eq!(comp.kind, OhosComponentKind::Ability);
        assert!(!comp.methods.contains_key("onCreate"));
        assert!(!comp.methods.contains_key("onForeground"));
        assert!(!comp.methods.contains_key("onBackground"));
        assert_eq!(comp.methods.get("onWindowStageCreate"), Some(&vec![m_win]));
        assert_eq!(comp.methods.get("onDestroy"), Some(&vec![m_destroy]));
    }
}
