//! Local ArkUI `ViewPU` / `View` / `ViewV2` & OHOS lifecycle class hierarchy index.

mod methods;
mod queries;

use std::collections::{HashMap, HashSet};

use erek_analysis::callgraph::ReactiveModelIndex;
use erek_analysis::dataflow::StaticLexEnvIndex;
use erek_analysis::module_link::ModuleLinkTable;
use erek_ir::collections::{DetHashMap, DetHashSet, Worklist};
use erek_ir::{CallKind, ClassId, FuncId, InstId, LexEnvKind, Module, Op, Sym, ValueId};
use erek_taint::oracle::Oracle;
use erek_taint::platform::{ReactiveTaintBuildCtx, ReactiveTaintViewCtx};

use crate::reactive::{EscapedClasses, PeeledVals, lex_kind_tag};

use super::ohos_sdk::{SdkBaseKind, is_sdk_storage_ident, resolve_sdk_base_kind};

#[inline]
pub(super) fn is_view_bookkeeping_method_name(name: &str) -> bool {
    crate::generated::arkui_tables::is_arkui_view_bookkeeping_method(name)
}

#[inline]
pub(super) fn is_modeled_sdk_view_method_name(name: &str) -> bool {
    matches!(
        name,
        "declareWatch"
            | "observeComponentCreation"
            | "observeComponentCreation2"
            | "observeRecycleComponentCreation"
            | "ifElseBranchUpdateFunction"
            | "forEachUpdateFunction"
            | "initParam"
            | "updateParam"
    ) || is_view_bookkeeping_method_name(name)
}

#[inline]
fn merge_sdk_entry<K: Eq + std::hash::Hash>(
    dst: &mut HashMap<K, Option<SdkBaseKind>>,
    key: K,
    k: Option<SdkBaseKind>,
) -> bool {
    match dst.get_mut(&key) {
        None => {
            dst.insert(key, k);
            true
        }
        Some(slot) => {
            if slot.is_none() || *slot == k {
                false
            } else {
                *slot = None;
                true
            }
        }
    }
}

const MAX_CARRIER_CLASS_SITES: usize = 32;

#[inline]
fn merge_carrier_class_sites<K: Copy + Eq + std::hash::Hash>(
    map: &mut HashMap<K, Vec<InstId>>,
    saturated: &mut HashSet<K>,
    key: K,
    src_sites: &[InstId],
    src_sat: bool,
) -> bool {
    if src_sites.is_empty() && !src_sat {
        return false;
    }
    let dst = map.entry(key).or_default();
    let mut is_sat = saturated.contains(&key);
    let mut changed = false;
    for &s in src_sites {
        if dst.contains(&s) {
            continue;
        }
        if dst.len() < MAX_CARRIER_CLASS_SITES {
            dst.push(s);
            changed = true;
        } else if !is_sat {
            is_sat = true;
            saturated.insert(key);
            changed = true;
        }
    }
    if src_sat && !is_sat {
        saturated.insert(key);
        changed = true;
    }
    changed
}

#[derive(Clone, Copy)]
pub(super) struct NearestMethodInterval {
    pub(super) lo: u32,
    pub(super) hi: u32,
    pub(super) chain_idx: u32,
}

#[derive(Clone, Copy)]
pub(super) struct MethodDefinerNode {
    pub(super) cls_site: InstId,
    pub(super) prev_idx: Option<u32>,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct OverflowMethodTin {
    pub(super) tin: u32,
    pub(super) group_id: u32,
}

#[derive(Default)]
pub(super) struct HierarchyEulerIndex {
    pub(super) cls_to_idx: DetHashMap<InstId, u32>,
    pub(super) tin: Vec<u32>,
    pub(super) tout: Vec<u32>,
    pub(super) family_dirty: Vec<bool>,
    pub(super) family_escaped: Vec<bool>,
    pub(super) strict_super_chain_clean: Vec<bool>,
    pub(super) strict_anc_escaped: Vec<bool>,
    pub(super) definite_override_intervals: DetHashMap<Sym, Box<[(u32, u32)]>>,
    pub(super) inclusive_override_intervals: DetHashMap<Sym, Box<[(u32, u32)]>>,
    pub(super) strict_desc_override_intervals: DetHashMap<Sym, Box<[(u32, u32)]>>,
    pub(super) inclusive_method_intervals: DetHashMap<Sym, Box<[(u32, u32)]>>,
    pub(super) nearest_method_intervals: DetHashMap<Sym, Box<[NearestMethodInterval]>>,
    pub(super) method_definer_chains: DetHashMap<Sym, Box<[MethodDefinerNode]>>,
    pub(super) method_tins: DetHashMap<Sym, Vec<(u32, InstId)>>,
    pub(super) overflow_sub_tins: DetHashMap<Sym, Box<[OverflowMethodTin]>>,
    pub(super) saturated_all_view_methods: DetHashMap<Sym, Box<[FuncId]>>,
    pub(super) saturated_all_view_overflow_groups: DetHashMap<Sym, Box<[u32]>>,
}

pub(super) struct LocalViewHierarchy {
    pub(super) ctor_to_class_site: HashMap<FuncId, InstId>,
    pub(super) non_self_return_class_sites: HashSet<InstId>,
    pub(super) saturated_val_cls: HashSet<ValueId>,
    pub(super) may_unknown_cls: HashSet<ValueId>,
    view_class_sites: HashSet<InstId>,
    sdk_base_class_sites: HashSet<InstId>,
    direct_sdk_base_classes: HashSet<InstId>,
    proto_mutated_classes: HashSet<InstId>,
    global_proto_mutated: bool,
    escaped_cls: EscapedClasses,
    escaped_view_sites: Box<[InstId]>,
    escaped_view_sites_saturated: bool,
    escaped_proto_overrides: DetHashSet<Sym>,
    escaped_proto_mutated: bool,
    escaped_dyn_overridden: bool,
    escaped_proto_methods_by_sym: DetHashMap<Sym, Vec<FuncId>>,
    saturated_proto_methods_by_sym: DetHashMap<Sym, Vec<FuncId>>,
    escaped_view_prop_closures: DetHashMap<Sym, Vec<FuncId>>,
    saturated_view_prop_closures: DetHashMap<Sym, Vec<FuncId>>,
    class_super_site: HashMap<InstId, InstId>,
    class_sub_sites: HashMap<InstId, Vec<InstId>>,
    pub(super) view_func_class_sites: HashMap<FuncId, Vec<InstId>>,
    pub(super) saturated_view_funcs: HashSet<FuncId>,
    pub(super) escaped_proto_bound_funcs: DetHashSet<FuncId>,
    pub(super) non_view_owned_funcs: HashSet<FuncId>,
    pub(super) sdk_func_class_site: HashMap<FuncId, InstId>,
    pub(super) ambiguous_sdk_funcs: HashSet<FuncId>,
    ctor_of_sdk_func: HashMap<FuncId, FuncId>,
    direct_sdk_member_funcs: HashSet<FuncId>,
    definite_own_inst_overrides: HashSet<(InstId, Sym)>,
    own_inst_overrides: HashSet<(InstId, Sym)>,
    definite_method_sites: HashSet<(InstId, Sym)>,
    bridged_prop_set: HashSet<(InstId, Sym)>,
    dyn_overridden_classes: HashSet<InstId>,
    inst_methods_by_class: HashMap<(InstId, Sym), Vec<FuncId>>,
    overflow_method_groups: Vec<std::sync::Arc<[FuncId]>>,
    overflow_direct_groups:
        std::collections::BTreeMap<crate::reactive::arkui_v2::ClassPropTarget, Vec<u32>>,
    shadowed_sdk_view_methods: HashSet<Sym>,
    all_sdk_view_methods_shadowed: bool,
    valid_sdk_this: HashMap<FuncId, HashSet<ValueId>>,
    any_may_view_this: HashSet<(FuncId, ValueId)>,
    this_lex_slots: HashSet<(u32, u16)>,
    non_this_lex_slots: HashSet<(u32, u16)>,
    conflicting_non_this_lex_slots: HashSet<(u32, u16)>,
    unmapped_non_this_slots: HashSet<(ClassId, u8, u16)>,
    unmapped_conflicting_non_this_slots: HashSet<(ClassId, u8, u16)>,
    euler: HierarchyEulerIndex,
}

pub(super) struct HierarchyBuildInputs<'a, 'm> {
    pub(super) module: &'m Module,
    pub(super) links: &'a ModuleLinkTable,
    pub(super) static_lex_env: &'a StaticLexEnvIndex,
    pub(super) reactive_model: Option<&'a ReactiveModelIndex>,
    pub(super) oracle: &'a Oracle<'m>,
    pub(super) global_stores: &'a HashMap<Sym, Vec<ValueId>>,
    pub(super) harness_func: Option<FuncId>,
    pub(super) v2_scan: &'a crate::reactive::arkui_v2::ArkUiV2Scan,
}

impl LocalViewHierarchy {
    pub(super) fn build_with_peeled(
        ctx: &ReactiveTaintViewCtx<'_, '_>,
        v2_scan: &crate::reactive::arkui_v2::ArkUiV2Scan,
        peeled: &PeeledVals,
    ) -> Self {
        let oracle = ctx.oracle();
        Self::build_with_inputs(
            &HierarchyBuildInputs {
                module: ctx.module(),
                links: ctx.links(),
                static_lex_env: ctx.static_lex_env(),
                reactive_model: ctx.reactive_model(),
                oracle: &oracle,
                global_stores: ctx.global_stores(),
                harness_func: ctx.harness_func(),
                v2_scan,
            },
            peeled,
        )
    }

    pub(super) fn build_for_pass1(
        ctx: &ReactiveTaintBuildCtx<'_>,
        v2_scan: &crate::reactive::arkui_v2::ArkUiV2Scan,
        peeled: &PeeledVals,
    ) -> Self {
        Self::build_with_inputs(
            &HierarchyBuildInputs {
                module: ctx.module,
                links: ctx.links,
                static_lex_env: ctx.static_lex_env,
                reactive_model: Some(ctx.reactive_model),
                oracle: ctx.oracle,
                global_stores: ctx.global_stores,
                harness_func: ctx.harness_func,
                v2_scan,
            },
            peeled,
        )
    }

    fn build_with_inputs(inputs: &HierarchyBuildInputs<'_, '_>, peeled: &PeeledVals) -> Self {
        let module = inputs.module;
        let links = inputs.links;
        let lex_env = inputs.static_lex_env;
        let global_stores = inputs.global_stores;
        let harness_func = inputs.harness_func;
        let v2_scan = inputs.v2_scan;
        let ns_carriers = crate::reactive::TaintNamespaceCarrierIndex::build(
            peeled,
            module,
            links,
            lex_env,
            harness_func,
            false,
        );
        let mut class_sites_ordered: Vec<(InstId, FuncId, FuncId, Option<ValueId>)> = Vec::new();
        let mut ctor_to_class_site: HashMap<FuncId, InstId> = HashMap::new();
        let mut val_cls: HashMap<ValueId, Vec<InstId>> = HashMap::new();
        let mut class_seeds: HashSet<ValueId> = HashSet::new();
        let mut saturated_val_cls: HashSet<ValueId> = HashSet::new();
        let mut may_unknown_cls: HashSet<ValueId> = HashSet::new();
        let mut lex_cls: HashMap<(u32, u16), Vec<InstId>> = HashMap::new();
        let mut saturated_lex_cls: HashSet<(u32, u16)> = HashSet::new();
        let mut lex_may_unknown_cls: HashSet<(u32, u16)> = HashSet::new();
        let mut mod_cls: HashMap<(ClassId, u32), Vec<InstId>> = HashMap::new();
        let mut saturated_mod_cls: HashSet<(ClassId, u32)> = HashSet::new();
        let mut mod_may_unknown_cls: HashSet<(ClassId, u32)> = HashSet::new();
        let mut val_sdk: HashMap<ValueId, Option<SdkBaseKind>> = HashMap::new();
        let mut lex_sdk: HashMap<(u32, u16), Option<SdkBaseKind>> = HashMap::new();
        let mut rec_slot_sdk: HashMap<(ClassId, u8, u16), Option<SdkBaseKind>> = HashMap::new();
        let mut unknown_put_sdk: HashMap<(ClassId, u8, u16), Option<SdkBaseKind>> = HashMap::new();
        let mut mod_sdk: HashMap<(ClassId, u32), Option<SdkBaseKind>> = HashMap::new();
        let mut observed_calls: HashSet<InstId> = v2_scan.class_decorator_1arg_calls.clone();
        let mut carrier_insts: Vec<(ClassId, InstId)> = Vec::new();

        for (fi, fd) in module.functions.iter().enumerate() {
            let fid = FuncId::new(fi as u32);
            if Some(fid) == harness_func || fd.blocks.is_empty() {
                continue;
            }
            let f_cid = links.func_class(fid).unwrap_or(fd.class_id);
            for &b in &fd.blocks {
                let Some(bb) = module.block(b) else { continue };
                for &iid in &bb.insts {
                    let Some(inst) = module.inst(iid) else {
                        continue;
                    };
                    if let Some(r) = inst.result
                        && let Some(sk) = resolve_sdk_base_kind(
                            module,
                            links,
                            global_stores,
                            f_cid,
                            peeled.get(r),
                        )
                    {
                        val_sdk.insert(r, Some(sk));
                    }
                    match &inst.op {
                        Op::DefineClass(cls) | Op::DefineSendableClass(cls) => {
                            class_sites_ordered.push((iid, fid, cls.ctor, cls.heritage));
                            ctor_to_class_site.insert(cls.ctor, iid);
                            if let Some(r) = inst.result {
                                class_seeds.insert(r);
                                val_cls.entry(r).or_default().push(iid);
                            }
                        }
                        Op::Mov { .. }
                        | Op::ThrowUndefinedIfHole { .. }
                        | Op::ThrowUndefinedIfHoleWithName { .. }
                        | Op::Phi { .. }
                        | Op::LoadModuleVar { .. } => {
                            if inst.result.is_some() {
                                carrier_insts.push((f_cid, iid));
                            }
                        }
                        Op::LoadProp { .. } | Op::LoadPropDyn { .. } => {
                            if inst.result.is_some()
                                && ns_carriers
                                    .resolve_export_lookup(peeled, module, links, &inst.op)
                                    .is_some()
                            {
                                carrier_insts.push((f_cid, iid));
                            }
                        }
                        Op::PutLexVar { kind, .. } if *kind != LexEnvKind::Patch => {
                            carrier_insts.push((f_cid, iid));
                        }
                        Op::GetLexVar { kind, .. } if *kind != LexEnvKind::Patch => {
                            if inst.result.is_some() {
                                carrier_insts.push((f_cid, iid));
                            }
                        }
                        Op::StoreModuleVar { .. } => {
                            carrier_insts.push((f_cid, iid));
                        }
                        Op::Call {
                            callee,
                            args,
                            kind: CallKind::Direct | CallKind::Dynamic,
                            ..
                        } => {
                            let is_obs_1arg = observed_calls.contains(&iid)
                                || (args.len() == 1
                                    && matches!(
                                        is_sdk_storage_ident(
                                            module,
                                            links,
                                            global_stores,
                                            f_cid,
                                            peeled.get(*callee),
                                        ),
                                        Some("Observed" | "ObservedV2")
                                    ));
                            if is_obs_1arg {
                                observed_calls.insert(iid);
                                if inst.result.is_some() {
                                    carrier_insts.push((f_cid, iid));
                                }
                            } else if v2_scan.tslib_class_decorate_2arg_calls.contains_key(&iid)
                                && inst.result.is_some()
                            {
                                carrier_insts.push((f_cid, iid));
                            }
                        }
                        _ => {}
                    }
                }
            }
        }

        let callable_carriers_opt = (!val_cls.is_empty()
            || !val_sdk.is_empty()
            || !v2_scan.val_cls.is_empty())
        .then(|| {
            crate::reactive::TaintCallableCarrierIndex::build(
                peeled,
                module,
                links,
                lex_env,
                &ns_carriers,
                harness_func,
                false,
            )
        });

        if let Some(ref callable_carriers) = callable_carriers_opt {
            let mut sorted_v2_vals: Vec<ValueId> = v2_scan.val_cls.keys().copied().collect();
            sorted_v2_vals.sort_unstable_by_key(|v| v.raw());
            let mut clean_v2_non_carrier_vals: HashSet<ValueId> = HashSet::new();
            for v in sorted_v2_vals {
                if let Some(sites) = v2_scan.val_cls.get(&v) {
                    let v2_sat = v2_scan.saturated_val_cls.contains(&v);
                    let _ = merge_carrier_class_sites(
                        &mut val_cls,
                        &mut saturated_val_cls,
                        v,
                        sites,
                        v2_sat,
                    );
                    if !v2_scan.may_unknown_cls.contains(&v) {
                        clean_v2_non_carrier_vals.insert(v);
                    }
                }
            }
            for &v in &v2_scan.saturated_val_cls {
                saturated_val_cls.insert(v);
            }
            for &v in &v2_scan.may_unknown_cls {
                may_unknown_cls.insert(v);
            }

            let seed_sdk_vals: HashSet<ValueId> = val_sdk.keys().copied().collect();
            let mut derived_cls_vals: HashSet<ValueId> = HashSet::new();
            let mut derived_sdk_carriers: HashSet<ValueId> = HashSet::new();
            let mut stored_lex_slots: HashSet<(u32, u16)> = HashSet::new();
            let mut stored_rec_slots: HashSet<(ClassId, u8, u16)> = HashSet::new();
            let mut unknown_put_rec_slots: HashSet<(ClassId, u8, u16)> = HashSet::new();
            let mut stored_mod_slots: HashSet<(ClassId, u32)> = HashSet::new();

            for &(f_cid, iid) in &carrier_insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                match &inst.op {
                    Op::PutLexVar {
                        slot, value, kind, ..
                    } if *kind != LexEnvKind::Patch => {
                        if !peeled.is_nullish(module, *value) {
                            let slot_key = (f_cid, lex_kind_tag(*kind), *slot);
                            stored_rec_slots.insert(slot_key);
                            let eids = lex_env.env_ids_at(iid);
                            if eids.is_empty() {
                                unknown_put_rec_slots.insert(slot_key);
                            } else {
                                for &eid in eids {
                                    stored_lex_slots.insert((eid, *slot));
                                }
                            }
                        }
                    }
                    Op::StoreModuleVar { index, value } if !peeled.is_nullish(module, *value) => {
                        stored_mod_slots.insert((f_cid, *index));
                    }
                    _ => {}
                }
            }

            let mut val_readers: DetHashMap<ValueId, Vec<u32>> = DetHashMap::default();
            let mut lex_readers: DetHashMap<(u32, u16), Vec<u32>> = DetHashMap::default();
            let mut empty_eids_get_readers: DetHashMap<(ClassId, u8, u16), Vec<u32>> =
                DetHashMap::default();
            let mut known_eids_get_readers: DetHashMap<(ClassId, u8, u16), Vec<u32>> =
                DetHashMap::default();
            let mut mod_readers: DetHashMap<(ClassId, u32), Vec<u32>> = DetHashMap::default();

            let mut unknown_put_lex_cls: HashMap<(ClassId, u8, u16), Vec<InstId>> = HashMap::new();
            let mut saturated_unknown_put_lex_cls: HashSet<(ClassId, u8, u16)> = HashSet::new();
            let mut unknown_put_may_unknown_cls: HashSet<(ClassId, u8, u16)> = HashSet::new();
            let mut rec_slot_lex_cls: HashMap<(ClassId, u8, u16), Vec<InstId>> = HashMap::new();
            let mut saturated_rec_slot_lex_cls: HashSet<(ClassId, u8, u16)> = HashSet::new();
            let mut rec_slot_may_unknown_cls: HashSet<(ClassId, u8, u16)> = HashSet::new();

            let push_reader = |list: &mut Vec<u32>, ci: u32| {
                if list.last() != Some(&ci) {
                    list.push(ci);
                }
            };
            let mut add_val_reader = |v: ValueId, ci: u32| {
                push_reader(val_readers.entry(v).or_default(), ci);
                let pv = peeled.get(v);
                if pv != v {
                    push_reader(val_readers.entry(pv).or_default(), ci);
                }
            };

            for (idx_u, &(f_cid, iid)) in carrier_insts.iter().enumerate() {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                let Ok(ci) = u32::try_from(idx_u) else {
                    continue;
                };
                match &inst.op {
                    Op::Mov { src }
                    | Op::ThrowUndefinedIfHole { value: src, .. }
                    | Op::ThrowUndefinedIfHoleWithName { value: src, .. } => {
                        if let Some(r) = inst.result {
                            add_val_reader(*src, ci);
                            if !class_seeds.contains(&r) {
                                clean_v2_non_carrier_vals.remove(&r);
                                derived_cls_vals.insert(r);
                            }
                            if !seed_sdk_vals.contains(&r) {
                                derived_sdk_carriers.insert(r);
                            }
                        }
                    }
                    Op::Phi { entries } => {
                        if let Some(r) = inst.result {
                            for entry in entries {
                                if entry.value != r {
                                    add_val_reader(entry.value, ci);
                                }
                            }
                            if !class_seeds.contains(&r) {
                                clean_v2_non_carrier_vals.remove(&r);
                                if entries.is_empty() {
                                    may_unknown_cls.insert(r);
                                } else {
                                    derived_cls_vals.insert(r);
                                }
                            }
                            if !seed_sdk_vals.contains(&r) {
                                derived_sdk_carriers.insert(r);
                            }
                        }
                    }
                    Op::PutLexVar { value, kind, .. } if *kind != LexEnvKind::Patch => {
                        add_val_reader(*value, ci);
                    }
                    Op::GetLexVar { slot, kind, .. } if *kind != LexEnvKind::Patch => {
                        if let Some(r) = inst.result {
                            let eids = lex_env.env_ids_at(iid);
                            let slot_key = (f_cid, lex_kind_tag(*kind), *slot);
                            if eids.is_empty() {
                                push_reader(
                                    empty_eids_get_readers.entry(slot_key).or_default(),
                                    ci,
                                );
                                if !class_seeds.contains(&r) {
                                    clean_v2_non_carrier_vals.remove(&r);
                                    derived_cls_vals.insert(r);
                                    if !stored_rec_slots.contains(&slot_key) {
                                        may_unknown_cls.insert(r);
                                    }
                                }
                            } else {
                                for &eid in eids {
                                    push_reader(lex_readers.entry((eid, *slot)).or_default(), ci);
                                }
                                push_reader(
                                    known_eids_get_readers.entry(slot_key).or_default(),
                                    ci,
                                );
                                if !class_seeds.contains(&r) {
                                    clean_v2_non_carrier_vals.remove(&r);
                                    derived_cls_vals.insert(r);
                                    if eids
                                        .iter()
                                        .any(|&eid| !stored_lex_slots.contains(&(eid, *slot)))
                                        && !unknown_put_rec_slots.contains(&slot_key)
                                    {
                                        may_unknown_cls.insert(r);
                                    }
                                }
                            }
                            if !seed_sdk_vals.contains(&r) {
                                derived_sdk_carriers.insert(r);
                            }
                        }
                    }
                    Op::StoreModuleVar { value, .. } => {
                        add_val_reader(*value, ci);
                    }
                    Op::LoadModuleVar { index, kind } => {
                        if let Some(r) = inst.result {
                            if kind.is_local() {
                                let key = (f_cid, *index);
                                push_reader(mod_readers.entry(key).or_default(), ci);
                                if !class_seeds.contains(&r) {
                                    clean_v2_non_carrier_vals.remove(&r);
                                    derived_cls_vals.insert(r);
                                    if !stored_mod_slots.contains(&key) {
                                        may_unknown_cls.insert(r);
                                    }
                                }
                            } else if let Some(ext) = links.external_load(f_cid, *index) {
                                for sr in &ext.slots {
                                    push_reader(
                                        mod_readers.entry((sr.class_id, sr.slot)).or_default(),
                                        ci,
                                    );
                                }
                                if !class_seeds.contains(&r) {
                                    clean_v2_non_carrier_vals.remove(&r);
                                    if ext.unresolved_external
                                        || !ext.external_imports.is_empty()
                                        || !ext.namespace_classes.is_empty()
                                        || ext.slots.is_empty()
                                        || ext.slots.iter().any(|sr| {
                                            !stored_mod_slots.contains(&(sr.class_id, sr.slot))
                                        })
                                    {
                                        may_unknown_cls.insert(r);
                                    }
                                    derived_cls_vals.insert(r);
                                }
                            } else if !class_seeds.contains(&r) {
                                clean_v2_non_carrier_vals.remove(&r);
                                may_unknown_cls.insert(r);
                            }
                            if !seed_sdk_vals.contains(&r) {
                                derived_sdk_carriers.insert(r);
                            }
                        }
                    }
                    Op::LoadProp { .. } | Op::LoadPropDyn { .. } => {
                        if let Some(r) = inst.result {
                            if let Some(lu) =
                                ns_carriers.resolve_export_lookup(peeled, module, links, &inst.op)
                            {
                                for sr in lu.slots.as_slice() {
                                    push_reader(
                                        mod_readers.entry((sr.class_id, sr.slot)).or_default(),
                                        ci,
                                    );
                                }
                                if !class_seeds.contains(&r) {
                                    clean_v2_non_carrier_vals.remove(&r);
                                    derived_cls_vals.insert(r);
                                    if lu.ext_unresolved
                                        || lu.slots.iter().any(|sr| {
                                            !stored_mod_slots.contains(&(sr.class_id, sr.slot))
                                        })
                                    {
                                        may_unknown_cls.insert(r);
                                    }
                                }
                            } else if !class_seeds.contains(&r) {
                                clean_v2_non_carrier_vals.remove(&r);
                                may_unknown_cls.insert(r);
                            }
                            if !seed_sdk_vals.contains(&r) {
                                derived_sdk_carriers.insert(r);
                            }
                        }
                    }
                    Op::Call { args, .. } if observed_calls.contains(&iid) => {
                        if let Some(r) = inst.result {
                            if let [arg0] = args.as_slice() {
                                add_val_reader(*arg0, ci);
                            }
                            if !class_seeds.contains(&r) {
                                clean_v2_non_carrier_vals.remove(&r);
                                derived_cls_vals.insert(r);
                            }
                            if !seed_sdk_vals.contains(&r) {
                                derived_sdk_carriers.insert(r);
                            }
                        }
                    }
                    Op::Call { .. } => {
                        if let Some(&cls_arg) = v2_scan.tslib_class_decorate_2arg_calls.get(&iid)
                            && let Some(r) = inst.result
                        {
                            add_val_reader(cls_arg, ci);
                            if !class_seeds.contains(&r) {
                                clean_v2_non_carrier_vals.remove(&r);
                                derived_cls_vals.insert(r);
                            }
                        }
                    }
                    _ => {}
                }
            }

            let mut ret_hub = crate::reactive::TaintCallReturnClassHub::build(
                peeled,
                module,
                callable_carriers,
                &|iid| {
                    observed_calls.contains(&iid)
                        || v2_scan.tslib_class_decorate_2arg_calls.contains_key(&iid)
                },
                harness_func,
                false,
            );
            ret_hub.register_derived_calls(
                &class_seeds,
                &mut derived_cls_vals,
                Some(&mut clean_v2_non_carrier_vals),
                &mut may_unknown_cls,
            );
            let mut call_wl = Worklist::<u32>::with_domain(ret_hub.call_nodes.len());

            let val_is_may_unknown_cls = |may_unk: &HashSet<ValueId>, v: ValueId| -> bool {
                if peeled.is_nullish(module, v)
                    || class_seeds.contains(&v)
                    || clean_v2_non_carrier_vals.contains(&v)
                {
                    return false;
                }
                let pv = peeled.get(v);
                if peeled.is_nullish(module, pv)
                    || class_seeds.contains(&pv)
                    || clean_v2_non_carrier_vals.contains(&pv)
                {
                    return false;
                }
                if may_unk.contains(&v) || may_unk.contains(&pv) {
                    return true;
                }
                !derived_cls_vals.contains(&v) && !derived_cls_vals.contains(&pv)
            };

            if !ret_hub.is_empty() {
                ret_hub.seed_initial_returns(
                    peeled,
                    module,
                    &val_cls,
                    &saturated_val_cls,
                    &|v| val_is_may_unknown_cls(&may_unknown_cls, v),
                    &mut call_wl,
                );
            }

            let classify_sdk_operand = |val_sdk: &HashMap<ValueId, Option<SdkBaseKind>>,
                                        v: ValueId|
             -> Option<Option<SdkBaseKind>> {
                if peeled.is_nullish(module, v) {
                    return None;
                }
                let pv = peeled.get(v);
                if peeled.is_nullish(module, pv) {
                    return None;
                }
                if let Some(&sk) = val_sdk.get(&v).or_else(|| val_sdk.get(&pv)) {
                    return Some(sk);
                }
                if derived_sdk_carriers.contains(&v) || derived_sdk_carriers.contains(&pv) {
                    None
                } else {
                    Some(None)
                }
            };

            let read_val_cls_with_peel = |val_cls: &HashMap<ValueId, Vec<InstId>>,
                                          saturated_val_cls: &HashSet<ValueId>,
                                          v: ValueId|
             -> Option<(Vec<InstId>, bool)> {
                let pv = peeled.get(v);
                let sat = saturated_val_cls.contains(&v) || saturated_val_cls.contains(&pv);
                match (val_cls.get(&v), val_cls.get(&pv)) {
                    (Some(a), Some(b)) if pv != v => {
                        let mut merged =
                            Vec::with_capacity((a.len() + b.len()).min(MAX_CARRIER_CLASS_SITES));
                        let mut m_sat = sat;
                        for &s in a.iter().chain(b.iter()) {
                            if merged.contains(&s) {
                                continue;
                            }
                            if merged.len() < MAX_CARRIER_CLASS_SITES {
                                merged.push(s);
                            } else {
                                m_sat = true;
                            }
                        }
                        Some((merged, m_sat))
                    }
                    (Some(a), _) => Some((a.clone(), sat)),
                    (None, Some(b)) => Some((b.clone(), sat)),
                    (None, None) => sat.then_some((Vec::new(), true)),
                }
            };

            let mut worklist = Worklist::<u32>::with_domain(carrier_insts.len());
            for idx_u in 0..carrier_insts.len() {
                if let Ok(ci) = u32::try_from(idx_u) {
                    worklist.push(ci);
                }
            }

            let notify_val_changed =
                |v: ValueId,
                 val_readers: &DetHashMap<ValueId, Vec<u32>>,
                 wl: &mut Worklist<u32>,
                 ret_hub: &mut crate::reactive::TaintCallReturnClassHub,
                 call_wl: &mut Worklist<u32>,
                 val_cls: &HashMap<ValueId, Vec<InstId>>,
                 saturated_val_cls: &HashSet<ValueId>,
                 may_unknown_cls: &HashSet<ValueId>| {
                    if let Some(readers) = val_readers.get(&v) {
                        wl.extend(readers.iter().copied());
                    }
                    if !ret_hub.is_empty() {
                        ret_hub.on_val_changed(
                            peeled,
                            module,
                            v,
                            val_cls,
                            saturated_val_cls,
                            &|u| val_is_may_unknown_cls(may_unknown_cls, u),
                            call_wl,
                        );
                    }
                };

            for pass in 0..2u8 {
                if pass == 1 {
                    let mut ungrounded_cls: Vec<ValueId> = derived_cls_vals
                        .iter()
                        .copied()
                        .filter(|v| {
                            !val_cls.contains_key(v)
                                && !saturated_val_cls.contains(v)
                                && !may_unknown_cls.contains(v)
                        })
                        .collect();
                    let mut ungrounded_sdk: Vec<ValueId> = derived_sdk_carriers
                        .iter()
                        .copied()
                        .filter(|v| !val_sdk.contains_key(v))
                        .collect();
                    if ungrounded_cls.is_empty() && ungrounded_sdk.is_empty() {
                        break;
                    }
                    ungrounded_cls.sort_unstable_by_key(|v| v.raw());
                    for v in ungrounded_cls {
                        may_unknown_cls.insert(v);
                        notify_val_changed(
                            v,
                            &val_readers,
                            &mut worklist,
                            &mut ret_hub,
                            &mut call_wl,
                            &val_cls,
                            &saturated_val_cls,
                            &may_unknown_cls,
                        );
                    }
                    ungrounded_sdk.sort_unstable_by_key(|v| v.raw());
                    for v in ungrounded_sdk {
                        val_sdk.insert(v, None);
                        if let Some(readers) = val_readers.get(&v) {
                            worklist.extend(readers.iter().copied());
                        }
                    }
                    if worklist.is_empty() && call_wl.is_empty() {
                        break;
                    }
                }
                loop {
                    while let Some(ci) = worklist.pop() {
                        let Some(&(f_cid, iid)) = carrier_insts.get(ci as usize) else {
                            continue;
                        };
                        let Some(inst) = module.inst(iid) else {
                            continue;
                        };
                        match &inst.op {
                            Op::Mov { src }
                            | Op::ThrowUndefinedIfHole { value: src, .. }
                            | Op::ThrowUndefinedIfHoleWithName { value: src, .. } => {
                                if let Some(r) = inst.result {
                                    let mut val_changed = false;
                                    if let Some((cs, sat)) =
                                        read_val_cls_with_peel(&val_cls, &saturated_val_cls, *src)
                                    {
                                        val_changed |= merge_carrier_class_sites(
                                            &mut val_cls,
                                            &mut saturated_val_cls,
                                            r,
                                            &cs,
                                            sat,
                                        );
                                    }
                                    if !class_seeds.contains(&r)
                                        && val_is_may_unknown_cls(&may_unknown_cls, *src)
                                    {
                                        val_changed |= may_unknown_cls.insert(r);
                                    }
                                    if !seed_sdk_vals.contains(&r)
                                        && let Some(sk) = classify_sdk_operand(&val_sdk, *src)
                                    {
                                        val_changed |= merge_sdk_entry(&mut val_sdk, r, sk);
                                    }
                                    if val_changed {
                                        notify_val_changed(
                                            r,
                                            &val_readers,
                                            &mut worklist,
                                            &mut ret_hub,
                                            &mut call_wl,
                                            &val_cls,
                                            &saturated_val_cls,
                                            &may_unknown_cls,
                                        );
                                    }
                                }
                            }
                            Op::Phi { entries } => {
                                if let Some(r) = inst.result {
                                    let mut val_changed = false;
                                    let mut acc = Vec::new();
                                    let mut acc_sat = false;
                                    let mut acc_unk = entries.is_empty();
                                    for entry in entries {
                                        if entry.value == r {
                                            continue;
                                        }
                                        acc_unk |=
                                            val_is_may_unknown_cls(&may_unknown_cls, entry.value);
                                        if let Some((cs, sat)) = read_val_cls_with_peel(
                                            &val_cls,
                                            &saturated_val_cls,
                                            entry.value,
                                        ) {
                                            acc_sat |= sat;
                                            for c in cs {
                                                if acc.contains(&c) {
                                                    continue;
                                                }
                                                if acc.len() < MAX_CARRIER_CLASS_SITES {
                                                    acc.push(c);
                                                } else {
                                                    acc_sat = true;
                                                }
                                            }
                                        }
                                    }
                                    if !acc.is_empty() || acc_sat {
                                        val_changed |= merge_carrier_class_sites(
                                            &mut val_cls,
                                            &mut saturated_val_cls,
                                            r,
                                            &acc,
                                            acc_sat,
                                        );
                                    }
                                    if !class_seeds.contains(&r) && acc_unk {
                                        val_changed |= may_unknown_cls.insert(r);
                                    }
                                    if !seed_sdk_vals.contains(&r) {
                                        let mut saw_any_non_null = false;
                                        let mut saw_conflict = false;
                                        let mut agreed: Option<SdkBaseKind> = None;
                                        for entry in entries {
                                            let inc = entry.value;
                                            if inc == r || peeled.is_nullish(module, inc) {
                                                continue;
                                            }
                                            saw_any_non_null = true;
                                            match classify_sdk_operand(&val_sdk, inc) {
                                                None => {}
                                                Some(None) => saw_conflict = true,
                                                Some(Some(sk)) => match agreed {
                                                    None => agreed = Some(sk),
                                                    Some(prev) if prev == sk => {}
                                                    Some(_) => saw_conflict = true,
                                                },
                                            }
                                        }
                                        if saw_conflict || !saw_any_non_null {
                                            val_changed |= merge_sdk_entry(&mut val_sdk, r, None);
                                        } else if let Some(sk) = agreed {
                                            val_changed |=
                                                merge_sdk_entry(&mut val_sdk, r, Some(sk));
                                        }
                                    }
                                    if val_changed {
                                        notify_val_changed(
                                            r,
                                            &val_readers,
                                            &mut worklist,
                                            &mut ret_hub,
                                            &mut call_wl,
                                            &val_cls,
                                            &saturated_val_cls,
                                            &may_unknown_cls,
                                        );
                                    }
                                }
                            }
                            Op::PutLexVar {
                                slot, value, kind, ..
                            } if *kind != LexEnvKind::Patch => {
                                if peeled.is_nullish(module, *value) {
                                    continue;
                                }
                                let cls_opt =
                                    read_val_cls_with_peel(&val_cls, &saturated_val_cls, *value);
                                let v_unk = val_is_may_unknown_cls(&may_unknown_cls, *value);
                                let sdk_opt = classify_sdk_operand(&val_sdk, *value);
                                let eids = lex_env.env_ids_at(iid);
                                let slot_key = (f_cid, lex_kind_tag(*kind), *slot);

                                let mut rec_changed = false;
                                if let Some((ref cs, sat)) = cls_opt {
                                    rec_changed |= merge_carrier_class_sites(
                                        &mut rec_slot_lex_cls,
                                        &mut saturated_rec_slot_lex_cls,
                                        slot_key,
                                        cs,
                                        sat,
                                    );
                                }
                                if v_unk {
                                    rec_changed |= rec_slot_may_unknown_cls.insert(slot_key);
                                }
                                if let Some(sk) = sdk_opt {
                                    rec_changed |= merge_sdk_entry(&mut rec_slot_sdk, slot_key, sk);
                                }
                                if rec_changed
                                    && let Some(readers) = empty_eids_get_readers.get(&slot_key)
                                {
                                    worklist.extend(readers.iter().copied());
                                }

                                if eids.is_empty() {
                                    let mut u_changed = false;
                                    if let Some((ref cs, sat)) = cls_opt {
                                        u_changed |= merge_carrier_class_sites(
                                            &mut unknown_put_lex_cls,
                                            &mut saturated_unknown_put_lex_cls,
                                            slot_key,
                                            cs,
                                            sat,
                                        );
                                    }
                                    if v_unk {
                                        u_changed |= unknown_put_may_unknown_cls.insert(slot_key);
                                    }
                                    if let Some(sk) = sdk_opt {
                                        u_changed |=
                                            merge_sdk_entry(&mut unknown_put_sdk, slot_key, sk);
                                    }
                                    if u_changed
                                        && let Some(readers) = known_eids_get_readers.get(&slot_key)
                                    {
                                        worklist.extend(readers.iter().copied());
                                    }
                                } else {
                                    for &eid in eids {
                                        let key = (eid, *slot);
                                        let mut slot_changed = false;
                                        if let Some((ref cs, sat)) = cls_opt {
                                            slot_changed |= merge_carrier_class_sites(
                                                &mut lex_cls,
                                                &mut saturated_lex_cls,
                                                key,
                                                cs,
                                                sat,
                                            );
                                        }
                                        if v_unk {
                                            slot_changed |= lex_may_unknown_cls.insert(key);
                                        }
                                        if let Some(sk) = sdk_opt {
                                            slot_changed |= merge_sdk_entry(&mut lex_sdk, key, sk);
                                        }
                                        if slot_changed && let Some(readers) = lex_readers.get(&key)
                                        {
                                            worklist.extend(readers.iter().copied());
                                        }
                                    }
                                }
                            }
                            Op::GetLexVar { slot, kind, .. } if *kind != LexEnvKind::Patch => {
                                if let Some(r) = inst.result {
                                    let mut val_changed = false;
                                    let eids = lex_env.env_ids_at(iid);
                                    let slot_key = (f_cid, lex_kind_tag(*kind), *slot);
                                    if eids.is_empty() {
                                        let sat = saturated_rec_slot_lex_cls.contains(&slot_key);
                                        if let Some(cs) = rec_slot_lex_cls.get(&slot_key).cloned() {
                                            val_changed |= merge_carrier_class_sites(
                                                &mut val_cls,
                                                &mut saturated_val_cls,
                                                r,
                                                &cs,
                                                sat,
                                            );
                                        } else if sat {
                                            val_changed |= merge_carrier_class_sites(
                                                &mut val_cls,
                                                &mut saturated_val_cls,
                                                r,
                                                &[],
                                                true,
                                            );
                                        }
                                        if !class_seeds.contains(&r)
                                            && (rec_slot_may_unknown_cls.contains(&slot_key)
                                                || !stored_rec_slots.contains(&slot_key))
                                        {
                                            val_changed |= may_unknown_cls.insert(r);
                                        }
                                        if !seed_sdk_vals.contains(&r) {
                                            if !stored_rec_slots.contains(&slot_key) {
                                                val_changed |=
                                                    merge_sdk_entry(&mut val_sdk, r, None);
                                            } else if let Some(&sk) = rec_slot_sdk.get(&slot_key) {
                                                val_changed |= merge_sdk_entry(&mut val_sdk, r, sk);
                                            }
                                        }
                                    } else {
                                        for &eid in eids {
                                            let key = (eid, *slot);
                                            let sat = saturated_lex_cls.contains(&key);
                                            if let Some(cs) = lex_cls.get(&key).cloned() {
                                                val_changed |= merge_carrier_class_sites(
                                                    &mut val_cls,
                                                    &mut saturated_val_cls,
                                                    r,
                                                    &cs,
                                                    sat,
                                                );
                                            } else if sat {
                                                val_changed |= merge_carrier_class_sites(
                                                    &mut val_cls,
                                                    &mut saturated_val_cls,
                                                    r,
                                                    &[],
                                                    true,
                                                );
                                            }
                                        }
                                        let u_sat =
                                            saturated_unknown_put_lex_cls.contains(&slot_key);
                                        if let Some(cs) =
                                            unknown_put_lex_cls.get(&slot_key).cloned()
                                        {
                                            val_changed |= merge_carrier_class_sites(
                                                &mut val_cls,
                                                &mut saturated_val_cls,
                                                r,
                                                &cs,
                                                u_sat,
                                            );
                                        } else if u_sat {
                                            val_changed |= merge_carrier_class_sites(
                                                &mut val_cls,
                                                &mut saturated_val_cls,
                                                r,
                                                &[],
                                                true,
                                            );
                                        }
                                        let unk_has_put = unknown_put_rec_slots.contains(&slot_key);
                                        if !class_seeds.contains(&r)
                                            && (unknown_put_may_unknown_cls.contains(&slot_key)
                                                || eids.iter().any(|&eid| {
                                                    lex_may_unknown_cls.contains(&(eid, *slot))
                                                        || (!stored_lex_slots
                                                            .contains(&(eid, *slot))
                                                            && !unk_has_put)
                                                }))
                                        {
                                            val_changed |= may_unknown_cls.insert(r);
                                        }
                                        if !seed_sdk_vals.contains(&r) {
                                            if eids.iter().any(|&eid| {
                                                !stored_lex_slots.contains(&(eid, *slot))
                                                    && !unk_has_put
                                            }) {
                                                val_changed |=
                                                    merge_sdk_entry(&mut val_sdk, r, None);
                                            } else {
                                                for &eid in eids {
                                                    if let Some(&sk) = lex_sdk.get(&(eid, *slot)) {
                                                        val_changed |=
                                                            merge_sdk_entry(&mut val_sdk, r, sk);
                                                    }
                                                }
                                                if unk_has_put
                                                    && let Some(&sk) =
                                                        unknown_put_sdk.get(&slot_key)
                                                {
                                                    val_changed |=
                                                        merge_sdk_entry(&mut val_sdk, r, sk);
                                                }
                                            }
                                        }
                                    }
                                    if val_changed {
                                        notify_val_changed(
                                            r,
                                            &val_readers,
                                            &mut worklist,
                                            &mut ret_hub,
                                            &mut call_wl,
                                            &val_cls,
                                            &saturated_val_cls,
                                            &may_unknown_cls,
                                        );
                                    }
                                }
                            }
                            Op::StoreModuleVar { index, value } => {
                                if peeled.is_nullish(module, *value) {
                                    continue;
                                }
                                let key = (f_cid, *index);
                                let mut slot_changed = false;
                                if let Some((cs, sat)) =
                                    read_val_cls_with_peel(&val_cls, &saturated_val_cls, *value)
                                {
                                    slot_changed |= merge_carrier_class_sites(
                                        &mut mod_cls,
                                        &mut saturated_mod_cls,
                                        key,
                                        &cs,
                                        sat,
                                    );
                                }
                                if val_is_may_unknown_cls(&may_unknown_cls, *value) {
                                    slot_changed |= mod_may_unknown_cls.insert(key);
                                }
                                if let Some(sk) = classify_sdk_operand(&val_sdk, *value) {
                                    slot_changed |= merge_sdk_entry(&mut mod_sdk, key, sk);
                                }
                                if slot_changed && let Some(readers) = mod_readers.get(&key) {
                                    worklist.extend(readers.iter().copied());
                                }
                            }
                            Op::LoadModuleVar { index, kind } => {
                                if let Some(r) = inst.result {
                                    let mut val_changed = false;
                                    if kind.is_local() {
                                        let key = (f_cid, *index);
                                        let sat = saturated_mod_cls.contains(&key);
                                        if let Some(cs) = mod_cls.get(&key).cloned() {
                                            val_changed |= merge_carrier_class_sites(
                                                &mut val_cls,
                                                &mut saturated_val_cls,
                                                r,
                                                &cs,
                                                sat,
                                            );
                                        } else if sat {
                                            val_changed |= merge_carrier_class_sites(
                                                &mut val_cls,
                                                &mut saturated_val_cls,
                                                r,
                                                &[],
                                                true,
                                            );
                                        }
                                        if !class_seeds.contains(&r)
                                            && (mod_may_unknown_cls.contains(&key)
                                                || !stored_mod_slots.contains(&key))
                                        {
                                            val_changed |= may_unknown_cls.insert(r);
                                        }
                                        if !seed_sdk_vals.contains(&r) {
                                            if !stored_mod_slots.contains(&key) {
                                                val_changed |=
                                                    merge_sdk_entry(&mut val_sdk, r, None);
                                            } else if let Some(&sk) = mod_sdk.get(&key) {
                                                val_changed |= merge_sdk_entry(&mut val_sdk, r, sk);
                                            }
                                        }
                                    } else if let Some(ext) = links.external_load(f_cid, *index) {
                                        for sr in &ext.slots {
                                            let key = (sr.class_id, sr.slot);
                                            let sat = saturated_mod_cls.contains(&key);
                                            if let Some(cs) = mod_cls.get(&key).cloned() {
                                                val_changed |= merge_carrier_class_sites(
                                                    &mut val_cls,
                                                    &mut saturated_val_cls,
                                                    r,
                                                    &cs,
                                                    sat,
                                                );
                                            } else if sat {
                                                val_changed |= merge_carrier_class_sites(
                                                    &mut val_cls,
                                                    &mut saturated_val_cls,
                                                    r,
                                                    &[],
                                                    true,
                                                );
                                            }
                                        }
                                        if !class_seeds.contains(&r)
                                            && (ext.unresolved_external
                                                || !ext.external_imports.is_empty()
                                                || !ext.namespace_classes.is_empty()
                                                || ext.slots.is_empty()
                                                || ext.slots.iter().any(|sr| {
                                                    mod_may_unknown_cls
                                                        .contains(&(sr.class_id, sr.slot))
                                                        || !stored_mod_slots
                                                            .contains(&(sr.class_id, sr.slot))
                                                }))
                                        {
                                            val_changed |= may_unknown_cls.insert(r);
                                        }
                                        if !seed_sdk_vals.contains(&r) {
                                            if ext.unresolved_external
                                                || !ext.external_imports.is_empty()
                                                || !ext.namespace_classes.is_empty()
                                                || ext.slots.is_empty()
                                                || ext.slots.iter().any(|sr| {
                                                    !stored_mod_slots
                                                        .contains(&(sr.class_id, sr.slot))
                                                })
                                            {
                                                val_changed |=
                                                    merge_sdk_entry(&mut val_sdk, r, None);
                                            } else {
                                                for sr in &ext.slots {
                                                    if let Some(&sk) =
                                                        mod_sdk.get(&(sr.class_id, sr.slot))
                                                    {
                                                        val_changed |=
                                                            merge_sdk_entry(&mut val_sdk, r, sk);
                                                    }
                                                }
                                            }
                                        }
                                    } else {
                                        if !class_seeds.contains(&r) {
                                            val_changed |= may_unknown_cls.insert(r);
                                        }
                                        if !seed_sdk_vals.contains(&r) {
                                            val_changed |= merge_sdk_entry(&mut val_sdk, r, None);
                                        }
                                    }
                                    if val_changed {
                                        notify_val_changed(
                                            r,
                                            &val_readers,
                                            &mut worklist,
                                            &mut ret_hub,
                                            &mut call_wl,
                                            &val_cls,
                                            &saturated_val_cls,
                                            &may_unknown_cls,
                                        );
                                    }
                                }
                            }
                            Op::LoadProp { .. } | Op::LoadPropDyn { .. } => {
                                if let Some(r) = inst.result {
                                    let mut val_changed = false;
                                    if let Some(lu) = ns_carriers
                                        .resolve_export_lookup(peeled, module, links, &inst.op)
                                    {
                                        for sr in lu.slots.as_slice() {
                                            let key = (sr.class_id, sr.slot);
                                            let sat = saturated_mod_cls.contains(&key);
                                            if let Some(cs) = mod_cls.get(&key).cloned() {
                                                val_changed |= merge_carrier_class_sites(
                                                    &mut val_cls,
                                                    &mut saturated_val_cls,
                                                    r,
                                                    &cs,
                                                    sat,
                                                );
                                            } else if sat {
                                                val_changed |= merge_carrier_class_sites(
                                                    &mut val_cls,
                                                    &mut saturated_val_cls,
                                                    r,
                                                    &[],
                                                    true,
                                                );
                                            }
                                        }
                                        if !class_seeds.contains(&r)
                                            && (lu.ext_unresolved
                                                || lu.slots.iter().any(|sr| {
                                                    mod_may_unknown_cls
                                                        .contains(&(sr.class_id, sr.slot))
                                                        || !stored_mod_slots
                                                            .contains(&(sr.class_id, sr.slot))
                                                }))
                                        {
                                            val_changed |= may_unknown_cls.insert(r);
                                        }
                                        if !seed_sdk_vals.contains(&r) {
                                            if lu.ext_unresolved
                                                || lu.slots.iter().any(|sr| {
                                                    !stored_mod_slots
                                                        .contains(&(sr.class_id, sr.slot))
                                                })
                                            {
                                                val_changed |=
                                                    merge_sdk_entry(&mut val_sdk, r, None);
                                            } else {
                                                for sr in lu.slots.as_slice() {
                                                    if let Some(&sk) =
                                                        mod_sdk.get(&(sr.class_id, sr.slot))
                                                    {
                                                        val_changed |=
                                                            merge_sdk_entry(&mut val_sdk, r, sk);
                                                    }
                                                }
                                            }
                                        }
                                    } else {
                                        if !class_seeds.contains(&r) {
                                            val_changed |= may_unknown_cls.insert(r);
                                        }
                                        if !seed_sdk_vals.contains(&r) {
                                            val_changed |= merge_sdk_entry(&mut val_sdk, r, None);
                                        }
                                    }
                                    if val_changed {
                                        notify_val_changed(
                                            r,
                                            &val_readers,
                                            &mut worklist,
                                            &mut ret_hub,
                                            &mut call_wl,
                                            &val_cls,
                                            &saturated_val_cls,
                                            &may_unknown_cls,
                                        );
                                    }
                                }
                            }
                            Op::Call { args, .. } if observed_calls.contains(&iid) => {
                                if let Some(r) = inst.result
                                    && let [arg0] = args.as_slice()
                                {
                                    let mut val_changed = false;
                                    if let Some((cs, sat)) =
                                        read_val_cls_with_peel(&val_cls, &saturated_val_cls, *arg0)
                                    {
                                        val_changed |= merge_carrier_class_sites(
                                            &mut val_cls,
                                            &mut saturated_val_cls,
                                            r,
                                            &cs,
                                            sat,
                                        );
                                    }
                                    if !class_seeds.contains(&r)
                                        && val_is_may_unknown_cls(&may_unknown_cls, *arg0)
                                    {
                                        val_changed |= may_unknown_cls.insert(r);
                                    }
                                    if !seed_sdk_vals.contains(&r)
                                        && let Some(sk) = classify_sdk_operand(&val_sdk, *arg0)
                                    {
                                        val_changed |= merge_sdk_entry(&mut val_sdk, r, sk);
                                    }
                                    if val_changed {
                                        notify_val_changed(
                                            r,
                                            &val_readers,
                                            &mut worklist,
                                            &mut ret_hub,
                                            &mut call_wl,
                                            &val_cls,
                                            &saturated_val_cls,
                                            &may_unknown_cls,
                                        );
                                    }
                                }
                            }
                            Op::Call { .. } => {
                                if let Some(&cls_arg) =
                                    v2_scan.tslib_class_decorate_2arg_calls.get(&iid)
                                    && let Some(r) = inst.result
                                {
                                    let mut val_changed = false;
                                    if let Some((cs, sat)) = read_val_cls_with_peel(
                                        &val_cls,
                                        &saturated_val_cls,
                                        cls_arg,
                                    ) {
                                        val_changed |= merge_carrier_class_sites(
                                            &mut val_cls,
                                            &mut saturated_val_cls,
                                            r,
                                            &cs,
                                            sat,
                                        );
                                    }
                                    if !class_seeds.contains(&r)
                                        && val_is_may_unknown_cls(&may_unknown_cls, cls_arg)
                                    {
                                        val_changed |= may_unknown_cls.insert(r);
                                    }
                                    if !seed_sdk_vals.contains(&r) {
                                        val_changed |= merge_sdk_entry(&mut val_sdk, r, None);
                                    }
                                    if val_changed {
                                        notify_val_changed(
                                            r,
                                            &val_readers,
                                            &mut worklist,
                                            &mut ret_hub,
                                            &mut call_wl,
                                            &val_cls,
                                            &saturated_val_cls,
                                            &may_unknown_cls,
                                        );
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                    let Some(call_idx) = call_wl.pop() else {
                        break;
                    };
                    if let Some(call_res) = ret_hub.eval_call(
                        call_idx,
                        &class_seeds,
                        &mut val_cls,
                        &mut saturated_val_cls,
                        &mut may_unknown_cls,
                    ) {
                        notify_val_changed(
                            call_res,
                            &val_readers,
                            &mut worklist,
                            &mut ret_hub,
                            &mut call_wl,
                            &val_cls,
                            &saturated_val_cls,
                            &may_unknown_cls,
                        );
                    }
                }
            }
        }

        let is_val_cls_saturated = |v: ValueId, pv: ValueId| -> bool {
            saturated_val_cls.contains(&v) || saturated_val_cls.contains(&pv)
        };
        let is_val_cls_uncertain = |v: ValueId, pv: ValueId| -> bool {
            is_val_cls_saturated(v, pv)
                || may_unknown_cls.contains(&v)
                || may_unknown_cls.contains(&pv)
        };

        let mut view_class_sites: HashSet<InstId> =
            v2_scan.view_decorated_classes.iter().copied().collect();
        let mut sdk_base_class_sites: HashSet<InstId> =
            v2_scan.view_decorated_classes.iter().copied().collect();
        let mut direct_sdk_base_classes: HashSet<InstId> = HashSet::new();
        let mut ambiguous_super_classes: HashSet<InstId> = HashSet::new();
        let mut class_super_site: HashMap<InstId, InstId> = HashMap::new();
        let mut class_sub_sites: HashMap<InstId, Vec<InstId>> = HashMap::new();

        for &(cls_site, enc_fid, _ctor, heritage) in &class_sites_ordered {
            let Some(hv) = heritage else { continue };
            let phv = peeled.get(hv);
            let f_cid = links
                .func_class(enc_fid)
                .or_else(|| module.func(enc_fid).map(|f| f.class_id))
                .unwrap_or(ClassId::new(0));
            let cls_cands = val_cls.get(&hv).or_else(|| val_cls.get(&phv));
            let hv_sat = is_val_cls_saturated(hv, phv);
            let hv_uncertain = is_val_cls_uncertain(hv, phv);
            let sdk_kind_opt = val_sdk
                .get(&hv)
                .copied()
                .flatten()
                .or_else(|| val_sdk.get(&phv).copied().flatten())
                .or_else(|| resolve_sdk_base_kind(module, links, global_stores, f_cid, phv));
            if cls_cands.is_some_and(|cs| !cs.is_empty()) || hv_sat {
                if sdk_kind_opt.is_none()
                    && !hv_uncertain
                    && let Some(cs) = cls_cands
                    && let [sup_site] = cs.as_slice()
                    && *sup_site != cls_site
                {
                    class_super_site.insert(cls_site, *sup_site);
                    class_sub_sites.entry(*sup_site).or_default().push(cls_site);
                } else {
                    ambiguous_super_classes.insert(cls_site);
                }
            } else if let Some(sk) = sdk_kind_opt {
                direct_sdk_base_classes.insert(cls_site);
                sdk_base_class_sites.insert(cls_site);
                if sk == SdkBaseKind::ArkUiView {
                    view_class_sites.insert(cls_site);
                }
            }
        }

        if !class_sub_sites.is_empty() {
            let mut view_stack: Vec<InstId> = view_class_sites.iter().copied().collect();
            view_stack.sort_unstable_by_key(|id| id.raw());
            while let Some(cur) = view_stack.pop() {
                if let Some(subs) = class_sub_sites.get(&cur) {
                    for &sub in subs {
                        if view_class_sites.insert(sub) {
                            view_stack.push(sub);
                        }
                    }
                }
            }
            let mut sdk_stack: Vec<InstId> = sdk_base_class_sites.iter().copied().collect();
            sdk_stack.sort_unstable_by_key(|id| id.raw());
            while let Some(cur) = sdk_stack.pop() {
                if let Some(subs) = class_sub_sites.get(&cur) {
                    for &sub in subs {
                        if sdk_base_class_sites.insert(sub) {
                            sdk_stack.push(sub);
                        }
                    }
                }
            }
        }

        if sdk_base_class_sites.is_empty() {
            return Self {
                ctor_to_class_site,
                non_self_return_class_sites: HashSet::new(),
                saturated_val_cls,
                may_unknown_cls,
                view_class_sites,
                sdk_base_class_sites,
                direct_sdk_base_classes,
                proto_mutated_classes: HashSet::new(),
                global_proto_mutated: false,
                escaped_cls: EscapedClasses::default(),
                escaped_view_sites: Box::new([]),
                escaped_view_sites_saturated: false,
                escaped_proto_overrides: DetHashSet::default(),
                escaped_proto_mutated: false,
                escaped_dyn_overridden: false,
                escaped_proto_methods_by_sym: DetHashMap::default(),
                saturated_proto_methods_by_sym: DetHashMap::default(),
                escaped_view_prop_closures: DetHashMap::default(),
                saturated_view_prop_closures: DetHashMap::default(),
                class_super_site,
                class_sub_sites,
                view_func_class_sites: HashMap::new(),
                saturated_view_funcs: HashSet::new(),
                escaped_proto_bound_funcs: DetHashSet::default(),
                non_view_owned_funcs: HashSet::new(),
                sdk_func_class_site: HashMap::new(),
                ambiguous_sdk_funcs: HashSet::new(),
                ctor_of_sdk_func: HashMap::new(),
                direct_sdk_member_funcs: HashSet::new(),
                definite_own_inst_overrides: HashSet::new(),
                own_inst_overrides: HashSet::new(),
                definite_method_sites: HashSet::new(),
                bridged_prop_set: HashSet::new(),
                dyn_overridden_classes: HashSet::new(),
                inst_methods_by_class: HashMap::new(),
                overflow_method_groups: Vec::new(),
                overflow_direct_groups: std::collections::BTreeMap::new(),
                shadowed_sdk_view_methods: HashSet::new(),
                all_sdk_view_methods_shadowed: false,
                valid_sdk_this: HashMap::new(),
                any_may_view_this: HashSet::new(),
                this_lex_slots: HashSet::new(),
                non_this_lex_slots: HashSet::new(),
                conflicting_non_this_lex_slots: HashSet::new(),
                unmapped_non_this_slots: HashSet::new(),
                unmapped_conflicting_non_this_slots: HashSet::new(),
                euler: HierarchyEulerIndex::default(),
            };
        }

        let mut bridged_prop_set: HashSet<(InstId, Sym)> = HashSet::new();
        if let Some(pi) = inputs.reactive_model {
            for &cs in &view_class_sites {
                for br in pi.bridges_of_class(cs) {
                    bridged_prop_set.insert((cs, br.prop));
                }
            }
        }

        let crate::reactive::ProtoMaps {
            exact: mut proto_to_cls,
            may: mut proto_may_cls,
        } = crate::reactive::build_proto_maps(
            peeled,
            module,
            links,
            lex_env,
            &ns_carriers,
            &val_cls,
            &saturated_val_cls,
            &may_unknown_cls,
            harness_func,
            false,
        );
        for (&pv, &cs) in &v2_scan.proto_to_cls {
            proto_to_cls.entry(pv).or_insert(cs);
            let _ = proto_may_cls
                .entry(pv)
                .or_default()
                .merge_from(&[cs], false, false);
        }
        let escaped_cls: EscapedClasses = match callable_carriers_opt {
            Some(ref callable_carriers) => {
                let mut safe_1arg = observed_calls.clone();
                safe_1arg.extend(v2_scan.ui_utils_identity_calls.keys().copied());
                crate::reactive::compute_escaped_cls_sites(
                    &crate::reactive::TaintEscapedClsInputs {
                        peeled,
                        module,
                        links,
                        lex_env,
                        ns_carriers: &ns_carriers,
                        callable_carriers,
                        val_cls: &val_cls,
                        saturated_val_cls: &saturated_val_cls,
                        proto_may_cls: &proto_may_cls,
                        safe_1arg_class_calls: &safe_1arg,
                        clean_tslib_2arg_calls: &v2_scan.clean_tslib_class_decorate_calls,
                        v2_bookkeeping_calls: &v2_scan.decorator_bookkeeping_calls,
                        v2_store_connects: &v2_scan.v2_store_connects,
                        skip_func: harness_func,
                        skip_harness: false,
                    },
                )
            }
            None => EscapedClasses::default(),
        };

        let mut sdk_view_protos: HashSet<ValueId> = HashSet::new();
        for (fi, fd) in module.functions.iter().enumerate() {
            let fid = FuncId::new(fi as u32);
            if Some(fid) == harness_func || fd.blocks.is_empty() {
                continue;
            }
            let f_cid = links.func_class(fid).unwrap_or(fd.class_id);
            for &b in &fd.blocks {
                let Some(bb) = module.block(b) else { continue };
                for &iid in &bb.insts {
                    let Some(inst) = module.inst(iid) else {
                        continue;
                    };
                    match &inst.op {
                        Op::LoadProp { object, name }
                            if module.sym.resolve(*name) == Some("prototype") =>
                        {
                            let pobj = peeled.get(*object);
                            if let Some(r) = inst.result
                                && !proto_to_cls.contains_key(&r)
                                && val_sdk
                                    .get(object)
                                    .copied()
                                    .flatten()
                                    .or_else(|| val_sdk.get(&pobj).copied().flatten())
                                    .or_else(|| {
                                        resolve_sdk_base_kind(
                                            module,
                                            links,
                                            global_stores,
                                            f_cid,
                                            pobj,
                                        )
                                    })
                                    .is_some()
                            {
                                sdk_view_protos.insert(r);
                            }
                        }
                        Op::Mov { src } => {
                            if let Some(r) = inst.result
                                && sdk_view_protos.contains(src)
                            {
                                sdk_view_protos.insert(r);
                            }
                        }
                        _ => {}
                    }
                }
            }
        }

        let non_self_return_class_sites = crate::reactive::compute_non_self_return_class_sites(
            peeled,
            module,
            &class_sites_ordered,
            &class_super_site,
            callable_carriers_opt
                .as_ref()
                .map(|cc| &cc.ctor_may_ret_non_self),
        );

        let mut hier = Self {
            ctor_to_class_site,
            non_self_return_class_sites,
            saturated_val_cls: HashSet::new(),
            may_unknown_cls: HashSet::new(),
            view_class_sites,
            sdk_base_class_sites,
            direct_sdk_base_classes,
            proto_mutated_classes: HashSet::new(),
            global_proto_mutated: false,
            escaped_cls,
            escaped_view_sites: Box::new([]),
            escaped_view_sites_saturated: false,
            escaped_proto_overrides: DetHashSet::default(),
            escaped_proto_mutated: false,
            escaped_dyn_overridden: false,
            escaped_proto_methods_by_sym: DetHashMap::default(),
            saturated_proto_methods_by_sym: DetHashMap::default(),
            escaped_view_prop_closures: DetHashMap::default(),
            saturated_view_prop_closures: DetHashMap::default(),
            class_super_site,
            class_sub_sites,
            view_func_class_sites: HashMap::new(),
            saturated_view_funcs: HashSet::new(),
            escaped_proto_bound_funcs: DetHashSet::default(),
            non_view_owned_funcs: HashSet::new(),
            sdk_func_class_site: HashMap::new(),
            ambiguous_sdk_funcs: HashSet::new(),
            ctor_of_sdk_func: HashMap::new(),
            direct_sdk_member_funcs: HashSet::new(),
            definite_own_inst_overrides: HashSet::new(),
            own_inst_overrides: HashSet::new(),
            definite_method_sites: HashSet::new(),
            bridged_prop_set,
            dyn_overridden_classes: ambiguous_super_classes,
            inst_methods_by_class: HashMap::new(),
            overflow_method_groups: Vec::new(),
            overflow_direct_groups: std::collections::BTreeMap::new(),
            shadowed_sdk_view_methods: HashSet::new(),
            all_sdk_view_methods_shadowed: false,
            valid_sdk_this: HashMap::new(),
            any_may_view_this: HashSet::new(),
            this_lex_slots: HashSet::new(),
            non_this_lex_slots: HashSet::new(),
            conflicting_non_this_lex_slots: HashSet::new(),
            unmapped_non_this_slots: HashSet::new(),
            unmapped_conflicting_non_this_slots: HashSet::new(),
            euler: HierarchyEulerIndex::default(),
        };
        hier.populate_methods_and_this(
            peeled,
            inputs,
            &ns_carriers,
            &class_sites_ordered,
            &val_cls,
            &saturated_val_cls,
            &may_unknown_cls,
            &proto_to_cls,
            &proto_may_cls,
            &sdk_view_protos,
        );
        hier.rebuild_euler_index(&class_sites_ordered);
        hier.saturated_val_cls = saturated_val_cls;
        hier.may_unknown_cls = may_unknown_cls;
        hier
    }
}
