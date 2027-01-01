//! OpenHarmony lifecycle SDK base classes (`UIAbility`, `*ExtensionAbility`,
//! `AbilityStage`) identifier carriers and `super.<method>(...)` indexing.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use erek_analysis::callgraph::reactive::{
    CandChannelHandleCall, ChannelApiCall, ChannelDomain, ReactiveAccessorBridge,
    peel_callable_func,
};
use erek_analysis::dataflow::const_strings::{
    AccessorKey, AccessorPair, ConstStringAnalysis, Placement,
};
use erek_analysis::dataflow::{
    May, MayDomain, SlotFlowBuilder, StaticLexEnvIndex, const_string_sym,
};
use erek_analysis::module_link::ModuleLinkTable;
use erek_ir::collections::{DetHashMap, Worklist};
use erek_ir::query::{CarrierPolicy, peel_closure_func_with_policy};
use erek_ir::{
    CallKind, ClassId, EnvBase, FuncId, FunctionKind, InstId, LexEnvKind, Module, Op, SuperKey,
    Sym, ValueDef, ValueId,
};

use crate::ohmurl::OhmUrl;

use super::OhosChannelDomains;
use super::accessors::{
    EscapedClasses, EscapedProtoMutations, PeeledVals, ProtoMayFact, coalesce_intervals,
    is_confirmed_non_class_ctor,
};
use super::view_methods::{
    is_arkui_core_global_ident, is_global_obj_val, is_ohos_lifecycle_sdk_base_name,
    resolve_clean_sdk_ident_peeled,
};

type AccessorLookup = HashMap<AccessorKey, AccessorPair>;

pub(super) struct SdkStorageCtx<'a> {
    pub(super) peeled: &'a PeeledVals,
    pub(super) module: &'a Module,
    pub(super) links: &'a ModuleLinkTable,
    pub(super) lex_env: &'a StaticLexEnvIndex,
    pub(super) channels: OhosChannelDomains,
    pub(super) explicit_global_written_syms: &'a HashSet<Sym>,
    pub(super) sdk_ident_carriers: &'a HashMap<ValueId, String>,
    pub(super) escaped_cls: &'a EscapedClasses,
    pub(super) escaped_proto: &'a EscapedProtoMutations,
    pub(super) class_sites_ordered: &'a [(InstId, FuncId, FuncId, Option<ValueId>)],
    pub(super) view_class_sites: &'a HashSet<InstId>,
    pub(super) view_related_funcs: &'a HashSet<FuncId>,
    pub(super) view_inst_func_owners: &'a HashMap<FuncId, Vec<InstId>>,
    pub(super) saturated_view_inst_funcs: &'a HashSet<FuncId>,
    pub(super) non_view_owned_funcs: &'a HashSet<FuncId>,
    pub(super) non_self_return_class_sites: &'a HashSet<InstId>,
    pub(super) class_super_site: &'a HashMap<InstId, InstId>,
    pub(super) proto_to_cls: &'a HashMap<ValueId, InstId>,
    pub(super) proto_may_cls: &'a DetHashMap<ValueId, ProtoMayFact>,
    pub(super) val_cls: &'a HashMap<ValueId, Vec<InstId>>,
    pub(super) saturated_val_cls: &'a HashSet<ValueId>,
    pub(super) may_unknown_cls: &'a HashSet<ValueId>,
    pub(super) own_non_bridge_inst_members: &'a HashSet<(InstId, Sym)>,
    pub(super) may_own_non_bridge_inst_members: &'a HashSet<(InstId, Sym)>,
    pub(super) global_own_non_bridge_inst_member_syms: &'a HashSet<Sym>,
    pub(super) opaque_inst_member_classes: &'a HashSet<InstId>,
    pub(super) global_opaque_inst_members: bool,
    pub(super) bridges_by_class_prop: &'a HashMap<(InstId, Sym), ReactiveAccessorBridge>,
    pub(super) accessor_lookup: &'a AccessorLookup,
    pub(super) observed_decorator_calls: &'a HashSet<InstId>,
    pub(super) carrier_insts: &'a [(ClassId, InstId)],
}

/// calls, and `AppStorage` / `LocalStorage` operations.
#[derive(Default)]
pub(super) struct IndexedSdkAndStorage {
    pub(super) sdk_lifecycle_class_sites: HashSet<InstId>,
    pub(super) sdk_super_method_loads: HashSet<InstId>,
    pub(super) sdk_super_method_calls: HashMap<InstId, bool>,
    pub(super) storage_api_calls: BTreeMap<InstId, ChannelApiCall>,
    pub(super) cand_local_storage_calls: BTreeMap<InstId, CandChannelHandleCall>,
    pub(super) cand_local_storage_loads: HashMap<InstId, ValueId>,
    pub(super) local_storage_method_syms: HashSet<Sym>,
    pub(super) view_local_storage_loads: HashSet<InstId>,
    pub(super) all_storage_writer_funcs: [Vec<FuncId>; ChannelDomain::COUNT],
    pub(super) dyn_storage_writer_funcs: [Vec<FuncId>; ChannelDomain::COUNT],
    pub(super) storage_writer_funcs_by_key: [HashMap<Sym, Vec<FuncId>>; ChannelDomain::COUNT],
    pub(super) has_any_dyn_storage_read: [bool; ChannelDomain::COUNT],
    pub(super) storage_write_site_count: [usize; ChannelDomain::COUNT],
    pub(super) dyn_storage_write_site_count: [usize; ChannelDomain::COUNT],
    pub(super) const_strings: ConstStringAnalysis,
}

pub(super) fn is_local_storage_method_name(name: &str) -> bool {
    matches!(
        name,
        "setOrCreate"
            | "SetOrCreate"
            | "set"
            | "Set"
            | "get"
            | "Get"
            | "prop"
            | "Prop"
            | "link"
            | "Link"
            | "setAndProp"
            | "SetAndProp"
            | "setAndLink"
            | "SetAndLink"
            | "has"
            | "Has"
            | "delete"
            | "Delete"
            | "clear"
            | "Clear"
            | "keys"
            | "Keys"
            | "size"
            | "Size"
            | "aboutToBeDeleted"
    )
}

pub(super) fn is_object_proto_meta_sym(module: &Module, sym: Sym) -> bool {
    matches!(
        module.sym.resolve(sym),
        Some(
            "constructor"
                | "__proto__"
                | "prototype"
                | "__defineGetter__"
                | "__defineSetter__"
                | "__lookupGetter__"
                | "__lookupSetter__"
        )
    )
}

/// Resolve an unshadowed global or `@ohos.*` / `@kit.*` / `@system.*` / `@hms.*` /
/// `@arkts.*` external ESM import leaf identifier for OHOS lifecycle base classes.
fn resolve_direct_ohos_sdk_ident(
    peeled: &PeeledVals,
    module: &Module,
    links: &ModuleLinkTable,
    explicit_global_written_syms: &HashSet<Sym>,
    in_func: FuncId,
    val: ValueId,
) -> Option<String> {
    let pv = peeled.get(val);
    let ValueDef::Inst(iid) = module.value(pv)?.def else {
        return None;
    };
    let f_cid = links.func_class(in_func).unwrap_or_else(|| {
        module
            .func(in_func)
            .map_or(ClassId::new(0), |fd| fd.class_id)
    });
    let check_global = |name: Sym| -> Option<String> {
        let s = module.sym.resolve(name)?;
        (is_ohos_lifecycle_sdk_base_name(s) && !explicit_global_written_syms.contains(&name))
            .then(|| s.to_owned())
    };
    let extract_sdk_import_ident = |spec: Sym, imp: Sym| -> Option<String> {
        let spec_s = module.sym.resolve(spec)?;
        if !OhmUrl::is_sdk_specifier(spec_s) {
            return None;
        }
        let imp_s = module.sym.resolve(imp).unwrap_or("");
        if !imp_s.is_empty() && imp_s != "default" {
            return is_ohos_lifecycle_sdk_base_name(imp_s).then(|| imp_s.to_owned());
        }
        let tail = spec_s.rsplit(['.', ':', '/']).next()?;
        is_ohos_lifecycle_sdk_base_name(tail).then(|| tail.to_owned())
    };

    match &module.inst(iid)?.op {
        Op::TryGetGlobal { name, .. } => check_global(*name),
        Op::LoadProp { object, name } => {
            if is_global_obj_val(module, peeled.mov(*object)) {
                return check_global(*name);
            }
            let po = peeled.get(*object);
            let ValueDef::Inst(oiid) = module.value(po)?.def else {
                return None;
            };
            let prop_s = module.sym.resolve(*name)?;
            match &module.inst(oiid)?.op {
                Op::LoadModuleVar { index, kind } if !kind.is_local() => {
                    let t = links.external_load(f_cid, *index)?;
                    if !t.slots.is_empty() || !t.namespace_classes.is_empty() {
                        return None;
                    }
                    if prop_s != "default" {
                        let any_sdk = t.external_imports.iter().any(|&(spec, _)| {
                            module
                                .sym
                                .resolve(spec)
                                .is_some_and(OhmUrl::is_sdk_specifier)
                        });
                        return (any_sdk && is_ohos_lifecycle_sdk_base_name(prop_s))
                            .then(|| prop_s.to_owned());
                    }
                    for &(spec, imp) in &t.external_imports {
                        if let Some(found) = extract_sdk_import_ident(spec, imp) {
                            return Some(found);
                        }
                    }
                    None
                }
                Op::GetModuleNamespace { index } => {
                    if links.namespace_target(f_cid, *index).is_some() {
                        return None;
                    }
                    let req_spec = module
                        .class_es_module(f_cid)
                        .and_then(|em| em.module_requests.get(*index as usize))
                        .and_then(|mr| module.sym.resolve(mr.specifier))?;
                    if !OhmUrl::is_sdk_specifier(req_spec) {
                        return None;
                    }
                    if prop_s != "default" {
                        return is_ohos_lifecycle_sdk_base_name(prop_s).then(|| prop_s.to_owned());
                    }
                    let tail = req_spec.rsplit(['.', ':', '/']).next()?;
                    is_ohos_lifecycle_sdk_base_name(tail).then(|| tail.to_owned())
                }
                _ => None,
            }
        }
        Op::LoadModuleVar { index, kind } if !kind.is_local() => {
            let t = links.external_load(f_cid, *index)?;
            if !t.slots.is_empty() || !t.namespace_classes.is_empty() {
                return None;
            }
            for &(spec, imp) in &t.external_imports {
                if let Some(found) = extract_sdk_import_ident(spec, imp) {
                    return Some(found);
                }
            }
            None
        }
        _ => None,
    }
}

/// Propagate clean SDK identifiers (`UIAbility`, `AppStorage`, `LocalStorage`, …)
/// across `Mov`, `ThrowUndefinedIfHole*`, `Phi`, unpoisoned `PutLexVar`→`GetLexVar`,
/// and unpoisoned `StoreModuleVar`→`LoadModuleVar`.
pub(super) fn build_sdk_ident_carriers(
    peeled: &PeeledVals,
    module: &Module,
    links: &ModuleLinkTable,
    lex_env: &StaticLexEnvIndex,
    global_written_syms: &HashSet<Sym>,
    explicit_global_written_syms: &HashSet<Sym>,
    carrier_insts: &[(ClassId, InstId)],
) -> HashMap<ValueId, String> {
    let mut seeds: Vec<(ValueId, String)> = Vec::new();

    for (fi, fd) in module.functions.iter().enumerate() {
        if fd.blocks.is_empty() {
            continue;
        }
        let fid = FuncId::new(fi as u32);
        for &b in &fd.blocks {
            let Some(bb) = module.block(b) else { continue };
            for &iid in &bb.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                let Some(res) = inst.result else { continue };
                if !matches!(
                    inst.op,
                    Op::TryGetGlobal { .. } | Op::LoadProp { .. } | Op::LoadModuleVar { .. }
                ) {
                    continue;
                }
                let ident_opt = resolve_direct_ohos_sdk_ident(
                    peeled,
                    module,
                    links,
                    explicit_global_written_syms,
                    fid,
                    res,
                )
                .or_else(|| {
                    resolve_clean_sdk_ident_peeled(
                        peeled,
                        module,
                        links,
                        global_written_syms,
                        explicit_global_written_syms,
                        fid,
                        res,
                    )
                    .filter(|s| {
                        is_arkui_core_global_ident(s) && !is_ohos_lifecycle_sdk_base_name(s)
                    })
                });
                if let Some(ident) = ident_opt {
                    seeds.push((res, ident));
                }
            }
        }
    }

    if seeds.is_empty() {
        return HashMap::new();
    }

    let roots = peeled.guard_roots();
    let mut builder: SlotFlowBuilder<May<String>> = SlotFlowBuilder::new();
    for (res, ident) in seeds {
        builder.seed_base_value(res, May::singleton(ident));
    }

    let multi_esm = links.has_multi_record_esm();
    for &(class_id, iid) in carrier_insts {
        let Some(inst) = module.inst(iid) else {
            continue;
        };
        match &inst.op {
            Op::Mov { src }
            | Op::ThrowUndefinedIfHole { value: src, .. }
            | Op::ThrowUndefinedIfHoleWithName { value: src, .. } => {
                if let Some(r) = inst.result {
                    builder.add_copy(*src, r);
                }
            }
            Op::Phi { entries } => {
                if let Some(r) = inst.result {
                    builder.add_phi(entries, r);
                }
            }
            Op::PutLexVar {
                slot, value, kind, ..
            } if *kind != LexEnvKind::Patch => {
                builder.add_lex_put_eids(
                    module,
                    roots,
                    class_id,
                    *kind,
                    *slot,
                    *value,
                    lex_env.env_ids_at(iid),
                );
            }
            Op::GetLexVar {
                env, slot, kind, ..
            } if *kind != LexEnvKind::Patch => {
                if let Some(r) = inst.result {
                    builder.add_lex_get_eids(
                        class_id,
                        *kind,
                        *slot,
                        matches!(env, EnvBase::Value(_)),
                        r,
                        lex_env.env_ids_at(iid),
                    );
                }
            }
            Op::StoreModuleVar { index, value } if multi_esm => {
                builder.add_module_store(module, roots, class_id, *index, *value);
            }
            Op::LoadModuleVar { index, kind } if multi_esm => {
                if let Some(r) = inst.result {
                    builder.add_module_load(links, class_id, *index, kind.is_local(), r);
                }
            }
            _ => {}
        }
    }

    let domain: MayDomain<String> = MayDomain::closed_world(1);
    let flow = builder.solve(module, roots, &domain);
    flow.iter_values()
        .filter_map(|(v, fact)| fact.exact().map(|s| (v, s.clone())))
        .collect()
}

pub(super) fn resolve_ohos_lifecycle_base_with_carriers(
    peeled: &PeeledVals,
    module: &Module,
    links: &ModuleLinkTable,
    explicit_global_written_syms: &HashSet<Sym>,
    sdk_ident_carriers: &HashMap<ValueId, String>,
    in_func: FuncId,
    val: ValueId,
) -> bool {
    let pv = peeled.get(val);
    if sdk_ident_carriers
        .get(&val)
        .or_else(|| sdk_ident_carriers.get(&pv))
        .is_some_and(|s| is_ohos_lifecycle_sdk_base_name(s))
    {
        return true;
    }
    resolve_direct_ohos_sdk_ident(
        peeled,
        module,
        links,
        explicit_global_written_syms,
        in_func,
        val,
    )
    .is_some()
}

pub(super) struct SdkSuperResult {
    pub(super) out: IndexedSdkAndStorage,
    pub(super) app_storage_explicitly_shadowed: bool,
    pub(super) local_storage_explicitly_shadowed: bool,
    pub(super) open_proto_classes: HashSet<InstId>,
    pub(super) global_open_proto: bool,
    pub(super) sdk_inst_func_owners: HashMap<FuncId, Vec<InstId>>,
    pub(super) non_sdk_func_owners: HashSet<FuncId>,
    pub(super) may_sdk_inst_func_owners: HashMap<FuncId, Vec<InstId>>,
    pub(super) saturated_sdk_inst_funcs: HashSet<FuncId>,
}

pub(super) fn record_writer(
    out: &mut IndexedSdkAndStorage,
    ch: ChannelDomain,
    f: FuncId,
    key: Option<Sym>,
) {
    let ci = ch.idx();
    out.storage_write_site_count[ci] += 1;
    if key.is_none() {
        out.dyn_storage_write_site_count[ci] += 1;
    }
    if !out.all_storage_writer_funcs[ci].contains(&f) {
        out.all_storage_writer_funcs[ci].push(f);
    }
    match key {
        Some(ksym) => {
            let list = out.storage_writer_funcs_by_key[ci].entry(ksym).or_default();
            if !list.contains(&f) {
                list.push(f);
            }
        }
        None => {
            if !out.dyn_storage_writer_funcs[ci].contains(&f) {
                out.dyn_storage_writer_funcs[ci].push(f);
            }
        }
    }
}

pub(super) fn init_and_index_sdk_super(
    ctx: &SdkStorageCtx<'_>,
    sdk_lifecycle_class_sites: HashSet<InstId>,
) -> SdkSuperResult {
    let peeled = ctx.peeled;
    let module = ctx.module;
    let explicit_global_written_syms = ctx.explicit_global_written_syms;
    let class_sites_ordered = ctx.class_sites_ordered;
    let view_class_sites = ctx.view_class_sites;
    let class_super_site = ctx.class_super_site;
    let proto_to_cls = ctx.proto_to_cls;
    let proto_may_cls = ctx.proto_may_cls;
    let val_cls = ctx.val_cls;
    let saturated_val_cls = ctx.saturated_val_cls;
    let may_unknown_cls = ctx.may_unknown_cls;
    let own_non_bridge_inst_members = ctx.own_non_bridge_inst_members;
    let opaque_inst_member_classes = ctx.opaque_inst_member_classes;
    let bridges_by_class_prop = ctx.bridges_by_class_prop;
    let accessor_lookup = ctx.accessor_lookup;
    let mut out = IndexedSdkAndStorage {
        sdk_lifecycle_class_sites,
        ..IndexedSdkAndStorage::default()
    };

    let mut app_storage_explicitly_shadowed = false;
    let mut local_storage_explicitly_shadowed = false;
    for si in 0..module.sym.len() {
        let sym = Sym::new(si as u32);
        if let Some(s) = module.sym.resolve(sym) {
            if is_local_storage_method_name(s) {
                out.local_storage_method_syms.insert(sym);
            }
            if s == "AppStorage" && explicit_global_written_syms.contains(&sym) {
                app_storage_explicitly_shadowed = true;
            }
            if s == "LocalStorage" && explicit_global_written_syms.contains(&sym) {
                local_storage_explicitly_shadowed = true;
            }
        }
    }

    // 1. Detect prototypes with dynamic/open mutations so `super.<m>(...)` stays
    //    conservative if an intermediate user prototype was dynamically mutated.
    let mut open_proto_classes: HashSet<InstId> = opaque_inst_member_classes.clone();
    let mut global_open_proto = ctx.global_opaque_inst_members;
    let mut open_proto_on_escaped = ctx.escaped_proto.opaque;
    for fd in &module.functions {
        for &b in &fd.blocks {
            let Some(bb) = module.block(b) else { continue };
            for &iid in &bb.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                match &inst.op {
                    Op::StoreProp { object, name, .. }
                    | Op::StoreOwnPropName { object, name, .. }
                    | Op::DefineMethod { object, name, .. } => {
                        let pobj = peeled.get(*object);
                        let prop_s = module.sym.resolve(*name);
                        if prop_s == Some("__proto__")
                            && let Some(pf) = proto_may_cls
                                .get(object)
                                .or_else(|| proto_may_cls.get(&pobj))
                        {
                            for &cs in &pf.sites {
                                open_proto_classes.insert(cs);
                            }
                            if pf.may_escaped_or_unknown {
                                open_proto_on_escaped = true;
                                if !pf.sites.is_empty() {
                                    global_open_proto = true;
                                }
                            }
                            if pf.saturated_classes {
                                global_open_proto = true;
                            }
                        }
                        if matches!(prop_s, Some("prototype" | "__proto__")) {
                            let sat = saturated_val_cls.contains(object)
                                || saturated_val_cls.contains(&pobj);
                            let unk =
                                may_unknown_cls.contains(object) || may_unknown_cls.contains(&pobj);
                            if let Some(cs_list) = val_cls
                                .get(object)
                                .or_else(|| val_cls.get(&pobj))
                                .filter(|v| !v.is_empty())
                            {
                                for &cs in cs_list {
                                    open_proto_classes.insert(cs);
                                }
                                if sat {
                                    global_open_proto = true;
                                } else if unk {
                                    global_open_proto = true;
                                    open_proto_on_escaped = true;
                                }
                            } else if sat {
                                global_open_proto = true;
                            } else if prop_s == Some("prototype")
                                && !is_confirmed_non_class_ctor(peeled, module, *object)
                            {
                                open_proto_on_escaped = true;
                            }
                        }
                    }
                    Op::StorePropDyn { object, key, .. }
                    | Op::StoreOwnPropDyn { object, key, .. } => {
                        if const_string_sym(module, peeled.mov(*key)).is_none() {
                            let pobj = peeled.get(*object);
                            if let Some(pf) = proto_may_cls
                                .get(object)
                                .or_else(|| proto_may_cls.get(&pobj))
                            {
                                for &cs in &pf.sites {
                                    open_proto_classes.insert(cs);
                                }
                                if pf.may_escaped_or_unknown {
                                    open_proto_on_escaped = true;
                                    if !pf.sites.is_empty() {
                                        global_open_proto = true;
                                    }
                                }
                                if pf.saturated_classes {
                                    global_open_proto = true;
                                }
                            }
                        }
                    }
                    Op::CopyDataProps { dst: obj, .. }
                    | Op::SetObjectWithProto { obj, .. }
                    | Op::StorePropIdx { object: obj, .. }
                    | Op::StoreOwnPropIdx { object: obj, .. }
                    | Op::StoreElem { arr: obj, .. } => {
                        let pobj = peeled.get(*obj);
                        if let Some(pf) =
                            proto_may_cls.get(obj).or_else(|| proto_may_cls.get(&pobj))
                        {
                            for &cs in &pf.sites {
                                open_proto_classes.insert(cs);
                            }
                            if pf.may_escaped_or_unknown {
                                open_proto_on_escaped = true;
                                if !pf.sites.is_empty() {
                                    global_open_proto = true;
                                }
                            }
                            if pf.saturated_classes {
                                global_open_proto = true;
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    if open_proto_on_escaped {
        if ctx.escaped_cls.all_escaped {
            global_open_proto = true;
        } else {
            open_proto_classes.extend(ctx.escaped_cls.sites.iter().copied());
        }
    }

    // 2. Index `super.<m>(...)` inside methods/constructors/arrows of classes whose
    //    static inheritance chain ends at an SDK base class (`ViewPU` / `UIAbility` / …)
    //    and defines no intermediate user `<m>`.
    const MAX_SDK_FUNC_OWNERS: usize = 32;
    let mut sdk_inst_func_owners: HashMap<FuncId, Vec<InstId>> = HashMap::new();
    let mut non_sdk_func_owners: HashSet<FuncId> = HashSet::new();
    let mut may_sdk_inst_func_owners: HashMap<FuncId, Vec<InstId>> = HashMap::new();
    let mut saturated_sdk_inst_funcs: HashSet<FuncId> = HashSet::new();
    let is_sdk_cls = |cs: InstId, sdk_life: &HashSet<InstId>| -> bool {
        view_class_sites.contains(&cs) || sdk_life.contains(&cs)
    };
    let push_owner = |map: &mut HashMap<FuncId, Vec<InstId>>,
                      non_sdk: &mut HashSet<FuncId>,
                      f: FuncId,
                      cs: InstId| {
        if non_sdk.contains(&f) {
            return;
        }
        let list = map.entry(f).or_default();
        if list.contains(&cs) {
            return;
        }
        if list.len() < MAX_SDK_FUNC_OWNERS {
            list.push(cs);
        } else {
            non_sdk.insert(f);
        }
    };
    let push_may_sdk_owner = |may_map: &mut HashMap<FuncId, Vec<InstId>>,
                              sat_set: &mut HashSet<FuncId>,
                              f: FuncId,
                              cs: InstId| {
        let list = may_map.entry(f).or_default();
        if list.contains(&cs) {
            return;
        }
        if list.len() < MAX_SDK_FUNC_OWNERS {
            list.push(cs);
        } else {
            sat_set.insert(f);
        }
    };

    for &(cls_site, _enc_fid, ctor, _heritage) in class_sites_ordered {
        let is_sdk_sub = is_sdk_cls(cls_site, &out.sdk_lifecycle_class_sites);
        if is_sdk_sub {
            push_owner(
                &mut sdk_inst_func_owners,
                &mut non_sdk_func_owners,
                ctor,
                cls_site,
            );
            push_may_sdk_owner(
                &mut may_sdk_inst_func_owners,
                &mut saturated_sdk_inst_funcs,
                ctor,
                cls_site,
            );
        } else {
            non_sdk_func_owners.insert(ctor);
        }
        if let Some(inst) = module.inst(cls_site) {
            inst.op.for_each_class_method(module, |m| {
                if !m.is_static && is_sdk_sub {
                    push_may_sdk_owner(
                        &mut may_sdk_inst_func_owners,
                        &mut saturated_sdk_inst_funcs,
                        m.func,
                        cls_site,
                    );
                }
                if m.key_sym.is_some() {
                    if !m.is_static && is_sdk_sub {
                        push_owner(
                            &mut sdk_inst_func_owners,
                            &mut non_sdk_func_owners,
                            m.func,
                            cls_site,
                        );
                    } else {
                        non_sdk_func_owners.insert(m.func);
                    }
                }
            });
        }
    }
    let mut sorted_sdk_accessors: Vec<(InstId, Sym, Option<FuncId>, Option<FuncId>)> =
        accessor_lookup
            .iter()
            .filter(|(ak, _)| {
                ak.placement == Placement::Instance
                    && is_sdk_cls(ak.class_site, &out.sdk_lifecycle_class_sites)
            })
            .map(|(ak, pair)| (ak.class_site, ak.prop, pair.getter, pair.setter))
            .collect();
    sorted_sdk_accessors.sort_unstable_by_key(|&(cs, prop, _, _)| (cs.raw(), prop.raw()));
    for (cs, _prop, getter, setter) in sorted_sdk_accessors {
        for fn_id in [getter, setter].into_iter().flatten() {
            push_may_sdk_owner(
                &mut may_sdk_inst_func_owners,
                &mut saturated_sdk_inst_funcs,
                fn_id,
                cs,
            );
        }
    }
    let mut escaped_proto_sdk_funcs: BTreeSet<FuncId> = BTreeSet::new();
    for fd in &module.functions {
        for &b in &fd.blocks {
            let Some(bb) = module.block(b) else { continue };
            for &iid in &bb.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                if let Op::DefineMethod {
                    object, func: mval, ..
                }
                | Op::StoreProp {
                    object,
                    value: mval,
                    ..
                }
                | Op::StoreOwnPropName {
                    object,
                    value: mval,
                    ..
                } = &inst.op
                    && let Some(mfid) = peel_closure_func_with_policy(
                        module,
                        peeled.get(*mval),
                        CarrierPolicy::METHOD_OR_CLOSURE,
                    )
                {
                    let pobj = peeled.get(*object);
                    if let Some(&cls_site) =
                        proto_to_cls.get(object).or_else(|| proto_to_cls.get(&pobj))
                    {
                        if is_sdk_cls(cls_site, &out.sdk_lifecycle_class_sites) {
                            push_owner(
                                &mut sdk_inst_func_owners,
                                &mut non_sdk_func_owners,
                                mfid,
                                cls_site,
                            );
                            push_may_sdk_owner(
                                &mut may_sdk_inst_func_owners,
                                &mut saturated_sdk_inst_funcs,
                                mfid,
                                cls_site,
                            );
                        } else {
                            non_sdk_func_owners.insert(mfid);
                        }
                    } else {
                        non_sdk_func_owners.insert(mfid);
                        if let Some(pf) = proto_may_cls
                            .get(object)
                            .or_else(|| proto_may_cls.get(&pobj))
                        {
                            for &cs in &pf.sites {
                                if is_sdk_cls(cs, &out.sdk_lifecycle_class_sites) {
                                    push_may_sdk_owner(
                                        &mut may_sdk_inst_func_owners,
                                        &mut saturated_sdk_inst_funcs,
                                        mfid,
                                        cs,
                                    );
                                }
                            }
                            if pf.may_escaped_or_unknown {
                                escaped_proto_sdk_funcs.insert(mfid);
                            }
                            if pf.saturated_classes {
                                saturated_sdk_inst_funcs.insert(mfid);
                            }
                        }
                    }
                }
            }
        }
    }
    if !escaped_proto_sdk_funcs.is_empty() {
        if ctx.escaped_cls.all_escaped {
            if !view_class_sites.is_empty() || !out.sdk_lifecycle_class_sites.is_empty() {
                saturated_sdk_inst_funcs.extend(escaped_proto_sdk_funcs);
            }
        } else {
            let mut escaped_sdk_sorted: Vec<InstId> = ctx
                .escaped_cls
                .sites
                .iter()
                .copied()
                .filter(|&cs| is_sdk_cls(cs, &out.sdk_lifecycle_class_sites))
                .collect();
            escaped_sdk_sorted.sort_unstable_by_key(|cs| cs.raw());
            let prefix =
                &escaped_sdk_sorted[..escaped_sdk_sorted.len().min(MAX_SDK_FUNC_OWNERS + 1)];
            for mfid in escaped_proto_sdk_funcs {
                for &cs in prefix {
                    push_may_sdk_owner(
                        &mut may_sdk_inst_func_owners,
                        &mut saturated_sdk_inst_funcs,
                        mfid,
                        cs,
                    );
                }
            }
        }
    }

    // Propagate lexical `super` ownership into nested arrow functions.
    let mut arrow_wl: Worklist<u32> = Worklist::with_domain(module.functions.len());
    let mut arrow_seeds: Vec<FuncId> = sdk_inst_func_owners
        .keys()
        .copied()
        .chain(non_sdk_func_owners.iter().copied())
        .collect();
    arrow_seeds.sort_unstable_by_key(|f| f.raw());
    arrow_seeds.dedup();
    for f in arrow_seeds {
        arrow_wl.push(f.raw());
    }
    while let Some(raw_pf) = arrow_wl.pop() {
        let pfid = FuncId::new(raw_pf);
        let p_non_sdk = non_sdk_func_owners.contains(&pfid);
        let owners = if p_non_sdk {
            Vec::new()
        } else {
            sdk_inst_func_owners.get(&pfid).cloned().unwrap_or_default()
        };
        if !p_non_sdk && owners.is_empty() {
            continue;
        }
        let Some(pfd) = module.func(pfid) else {
            continue;
        };
        for &b in &pfd.blocks {
            let Some(bb) = module.block(b) else { continue };
            for &iid in &bb.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                let child_opt = match &inst.op {
                    Op::DefineFunc { body, .. } => Some(*body),
                    Op::AllocClosure { func } => peel_callable_func(module, peeled.mov(*func)),
                    _ => None,
                };
                if let Some(cfid) = child_opt
                    && matches!(
                        module.func(cfid).map(|f| f.kind),
                        Some(FunctionKind::Arrow | FunctionKind::AsyncArrow)
                    )
                {
                    let mut changed = false;
                    if p_non_sdk {
                        changed |= non_sdk_func_owners.insert(cfid);
                    } else {
                        let prev_len = sdk_inst_func_owners.get(&cfid).map_or(0, Vec::len);
                        let prev_non = non_sdk_func_owners.contains(&cfid);
                        for &cs in &owners {
                            push_owner(
                                &mut sdk_inst_func_owners,
                                &mut non_sdk_func_owners,
                                cfid,
                                cs,
                            );
                        }
                        let cur_len = sdk_inst_func_owners.get(&cfid).map_or(0, Vec::len);
                        let cur_non = non_sdk_func_owners.contains(&cfid);
                        changed |= cur_len != prev_len || cur_non != prev_non;
                    }
                    if changed {
                        arrow_wl.push(cfid.raw());
                    }
                }
            }
        }
    }

    let mut all_super_sites: Vec<InstId> = class_sites_ordered
        .iter()
        .map(|&(cs, ..)| cs)
        .chain(class_super_site.keys().copied())
        .chain(class_super_site.values().copied())
        .chain(open_proto_classes.iter().copied())
        .chain(ctx.escaped_cls.sites.iter().copied())
        .chain(opaque_inst_member_classes.iter().copied())
        .chain(own_non_bridge_inst_members.iter().map(|&(cs, _)| cs))
        .chain(
            ctx.may_own_non_bridge_inst_members
                .iter()
                .map(|&(cs, _)| cs),
        )
        .chain(bridges_by_class_prop.keys().map(|&(cs, _)| cs))
        .chain(
            accessor_lookup
                .keys()
                .filter(|k| k.placement == Placement::Instance)
                .map(|k| k.class_site),
        )
        .collect();
    all_super_sites.sort_unstable_by_key(|id| id.raw());
    all_super_sites.dedup();

    let n_sup_cls = all_super_sites.len();
    let mut sup_cls_to_idx: DetHashMap<InstId, u32> = DetHashMap::default();
    for (i, &cs) in all_super_sites.iter().enumerate() {
        if let Ok(u) = u32::try_from(i) {
            sup_cls_to_idx.insert(cs, u);
        }
    }
    let mut sup_forest_parent: Vec<Option<u32>> = vec![None; n_sup_cls];
    let mut sup_node_dirty: Vec<bool> = all_super_sites
        .iter()
        .map(|cs| open_proto_classes.contains(cs) || opaque_inst_member_classes.contains(cs))
        .collect();
    let mut sup_visit_state: Vec<u8> = vec![0; n_sup_cls];
    let mut sup_path: Vec<u32> = Vec::new();
    for start in 0..n_sup_cls {
        if sup_visit_state[start] != 0 {
            continue;
        }
        sup_path.clear();
        let mut cur = start;
        loop {
            sup_visit_state[cur] = 1;
            sup_path.push(cur as u32);
            let Some(sup_u) = class_super_site
                .get(&all_super_sites[cur])
                .and_then(|s| sup_cls_to_idx.get(s).copied())
            else {
                break;
            };
            let sup_i = sup_u as usize;
            match sup_visit_state[sup_i] {
                0 => {
                    sup_forest_parent[cur] = Some(sup_u);
                    cur = sup_i;
                }
                1 => {
                    if let Some(cyc_pos) = sup_path.iter().position(|&p| p == sup_u) {
                        for &cyc_u in &sup_path[cyc_pos..] {
                            sup_node_dirty[cyc_u as usize] = true;
                        }
                    }
                    break;
                }
                _ => {
                    sup_forest_parent[cur] = Some(sup_u);
                    break;
                }
            }
        }
        for &u in &sup_path {
            sup_visit_state[u as usize] = 2;
        }
    }

    let mut sup_children: Vec<Vec<u32>> = vec![Vec::new(); n_sup_cls];
    for (u, &p_opt) in sup_forest_parent.iter().enumerate() {
        if let Some(p) = p_opt
            && let Ok(uu) = u32::try_from(u)
        {
            sup_children[p as usize].push(uu);
        }
    }
    let sup_is_escaped: Vec<bool> = all_super_sites
        .iter()
        .map(|cs| ctx.escaped_cls.all_escaped || ctx.escaped_cls.sites.contains(cs))
        .collect();
    let mut sup_tin: Vec<u32> = vec![0; n_sup_cls];
    let mut sup_tout: Vec<u32> = vec![0; n_sup_cls];
    let mut sup_chain_dirty_vec: Vec<bool> = vec![false; n_sup_cls];
    let mut sup_strict_anc_escaped: Vec<bool> = vec![false; n_sup_cls];
    let mut ancestor_chain_dirty: DetHashMap<InstId, bool> = DetHashMap::default();
    let mut has_escaped_strict_ancestor: HashSet<InstId> = HashSet::new();
    let mut sup_timer = 0u32;
    let mut sup_dfs: Vec<(u32, u32)> = Vec::new();
    for (root, &p_opt) in sup_forest_parent.iter().enumerate() {
        if p_opt.is_some() {
            continue;
        }
        let Ok(root_u) = u32::try_from(root) else {
            continue;
        };
        sup_dfs.push((root_u, 0));
        while let Some(&mut (u, ref mut ci)) = sup_dfs.last_mut() {
            let ui = u as usize;
            if *ci == 0 {
                sup_tin[ui] = sup_timer;
                sup_timer += 1;
                let p_dirty =
                    sup_forest_parent[ui].is_some_and(|p| sup_chain_dirty_vec[p as usize]);
                let dirty = p_dirty || sup_node_dirty[ui];
                sup_chain_dirty_vec[ui] = dirty;
                ancestor_chain_dirty.insert(all_super_sites[ui], dirty);
                let strict_esc = sup_forest_parent[ui].is_some_and(|p| {
                    let pi = p as usize;
                    sup_is_escaped[pi] || sup_strict_anc_escaped[pi]
                });
                sup_strict_anc_escaped[ui] = strict_esc;
                if strict_esc {
                    has_escaped_strict_ancestor.insert(all_super_sites[ui]);
                }
            }
            if (*ci as usize) < sup_children[ui].len() {
                let child = sup_children[ui][*ci as usize];
                *ci += 1;
                sup_dfs.push((child, 0));
            } else {
                sup_tout[ui] = sup_timer;
                sup_dfs.pop();
            }
        }
    }

    let mut raw_intervals_by_prop: DetHashMap<Sym, Vec<(u32, u32)>> = DetHashMap::default();
    let mut push_strict_desc_interval = |cs: InstId, prop: Sym| {
        if let Some(&u) = sup_cls_to_idx.get(&cs) {
            let lo = sup_tin[u as usize].saturating_add(1);
            let hi = sup_tout[u as usize];
            if lo < hi {
                raw_intervals_by_prop
                    .entry(prop)
                    .or_default()
                    .push((lo, hi));
            }
        }
    };
    for &(cs, prop) in own_non_bridge_inst_members {
        push_strict_desc_interval(cs, prop);
    }
    for &(cs, prop) in ctx.may_own_non_bridge_inst_members {
        push_strict_desc_interval(cs, prop);
    }
    for &(cs, prop) in bridges_by_class_prop.keys() {
        push_strict_desc_interval(cs, prop);
    }
    for ak in accessor_lookup.keys() {
        if ak.placement == Placement::Instance {
            push_strict_desc_interval(ak.class_site, ak.prop);
        }
    }
    let strict_desc_intervals_by_prop: DetHashMap<Sym, Box<[(u32, u32)]>> = raw_intervals_by_prop
        .into_iter()
        .map(|(prop, raw)| (prop, coalesce_intervals(raw)))
        .collect();

    let chain_is_clean_and_omits_prop = |start_cls: InstId, prop: Sym| -> bool {
        if global_open_proto
            || ctx.global_opaque_inst_members
            || ctx.global_own_non_bridge_inst_member_syms.contains(&prop)
            || ancestor_chain_dirty
                .get(&start_cls)
                .copied()
                .unwrap_or(false)
            || (has_escaped_strict_ancestor.contains(&start_cls)
                && (ctx.escaped_proto.opaque || ctx.escaped_proto.syms.contains(&prop)))
        {
            return false;
        }
        let Some(intervals) = strict_desc_intervals_by_prop.get(&prop) else {
            return true;
        };
        let Some(&u) = sup_cls_to_idx.get(&start_cls) else {
            return true;
        };
        let tin_start = sup_tin[u as usize];
        let idx = intervals.partition_point(|&(lo, _)| lo <= tin_start);
        idx == 0 || tin_start >= intervals[idx - 1].1
    };

    for (fi, fd) in module.functions.iter().enumerate() {
        if fd.blocks.is_empty() {
            continue;
        }
        let fid = FuncId::new(fi as u32);
        if non_sdk_func_owners.contains(&fid) {
            continue;
        }
        let Some(owners) = sdk_inst_func_owners.get(&fid) else {
            continue;
        };
        if owners.is_empty() {
            continue;
        }

        // Collect all `LoadSuper { key: SuperKey::Name(m), this_value }` in `fid`.
        let mut super_loads: HashMap<InstId, (ValueId, Sym, ValueId)> = HashMap::new();
        for &b in &fd.blocks {
            let Some(bb) = module.block(b) else { continue };
            for &iid in &bb.insts {
                if let Some(inst) = module.inst(iid)
                    && let Some(res) = inst.result
                    && let Op::LoadSuper {
                        key: SuperKey::Name(msym),
                        this_value,
                    } = &inst.op
                    && !is_object_proto_meta_sym(module, *msym)
                    && owners
                        .iter()
                        .all(|&cs| chain_is_clean_and_omits_prop(cs, *msym))
                {
                    super_loads.insert(iid, (res, *msym, *this_value));
                }
            }
        }
        if super_loads.is_empty() {
            continue;
        }

        // Track `Mov` aliases of `super_loads` and verify every non-`Mov` use is
        // exclusively `callee` of a `Direct | Dynamic` call with matching `this`.
        let mut val_to_load: HashMap<ValueId, InstId> = HashMap::new();
        for (&liid, &(lres, _, _)) in &super_loads {
            val_to_load.insert(lres, liid);
        }
        let mut mov_edges: Vec<(ValueId, ValueId)> = Vec::new();
        let mut mov_readers: DetHashMap<ValueId, Vec<u32>> = DetHashMap::default();
        for &b in &fd.blocks {
            let Some(bb) = module.block(b) else { continue };
            for &iid in &bb.insts {
                if let Some(inst) = module.inst(iid)
                    && let Some(r) = inst.result
                    && let Op::Mov { src } = &inst.op
                    && let Ok(mi) = u32::try_from(mov_edges.len())
                {
                    mov_edges.push((*src, r));
                    mov_readers.entry(*src).or_default().push(mi);
                }
            }
        }
        let mut mov_wl = Worklist::<u32>::with_domain(mov_edges.len());
        let mut lres_seeds: Vec<ValueId> = val_to_load.keys().copied().collect();
        lres_seeds.sort_unstable_by_key(|v| v.raw());
        for lres in lres_seeds {
            if let Some(readers) = mov_readers.get(&lres) {
                mov_wl.extend(readers.iter().copied());
            }
        }
        while let Some(mi) = mov_wl.pop() {
            let Some(&(src, r)) = mov_edges.get(mi as usize) else {
                continue;
            };
            if !val_to_load.contains_key(&r)
                && let Some(&liid) = val_to_load.get(&src)
            {
                val_to_load.insert(r, liid);
                if let Some(readers) = mov_readers.get(&r) {
                    mov_wl.extend(readers.iter().copied());
                }
            }
        }

        let mut used_vals_in_fn: HashSet<ValueId> = HashSet::new();
        let mut disqualified_loads: HashSet<InstId> = HashSet::new();
        let mut matched_calls: Vec<(InstId, InstId, Option<ValueId>)> = Vec::new();
        for &b in &fd.blocks {
            let Some(bb) = module.block(b) else { continue };
            for &iid in &bb.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                inst.op.for_each_operand(|ov| {
                    used_vals_in_fn.insert(ov);
                });
                match &inst.op {
                    Op::Mov { .. } => {}
                    Op::Call {
                        callee,
                        this,
                        args,
                        kind: CallKind::Direct | CallKind::Dynamic,
                    } if val_to_load.contains_key(callee) => {
                        let liid = val_to_load[callee];
                        let &(_, _, sup_this) = &super_loads[&liid];
                        let this_ok = this.is_none_or(|t| {
                            !val_to_load.contains_key(&t) && peeled.mov(t) == peeled.mov(sup_this)
                        });
                        let args_ok = args.iter().all(|a| !val_to_load.contains_key(a));
                        if this_ok && args_ok {
                            matched_calls.push((liid, iid, inst.result));
                        } else {
                            disqualified_loads.insert(liid);
                        }
                    }
                    _ => {
                        inst.op.for_each_operand(|ov| {
                            if let Some(&liid) = val_to_load.get(&ov) {
                                disqualified_loads.insert(liid);
                            }
                        });
                    }
                }
            }
        }

        for &liid in super_loads.keys() {
            if !disqualified_loads.contains(&liid) {
                out.sdk_super_method_loads.insert(liid);
            }
        }
        for (liid, call_iid, res_opt) in matched_calls {
            if !disqualified_loads.contains(&liid) {
                let result_used = res_opt.is_some_and(|rv| used_vals_in_fn.contains(&rv));
                out.sdk_super_method_calls.insert(call_iid, result_used);
            }
        }
    }

    SdkSuperResult {
        out,
        app_storage_explicitly_shadowed,
        local_storage_explicitly_shadowed,
        open_proto_classes,
        global_open_proto,
        sdk_inst_func_owners,
        non_sdk_func_owners,
        may_sdk_inst_func_owners,
        saturated_sdk_inst_funcs,
    }
}
