//! Local ArkUI `ViewPU` / `View` / `ViewV2` & OHOS lifecycle class hierarchy index.

mod methods;
mod queries;

use std::collections::{HashMap, HashSet};

use erek_analysis::callgraph::ReactiveModelIndex;
use erek_analysis::dataflow::{
    May, MayDomain, OpenFlags, SlotFlow, SlotFlowBuilder, SlotKey, StaticLexEnvIndex,
};
use erek_analysis::module_link::ModuleLinkTable;
use erek_ir::collections::{DetHashMap, DetHashSet};
use erek_ir::{CallKind, ClassId, FuncId, InstId, LexEnvKind, Module, Op, Sym, ValueId};
use erek_taint::oracle::Oracle;
use erek_taint::platform::{ReactiveTaintBuildCtx, ReactiveTaintViewCtx};

use crate::reactive::{
    EscapedClasses, PeeledVals, TaintSolvedClassCarriers, seed_taint_v2_scan_class_carriers,
};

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

const MAX_CARRIER_CLASS_SITES: usize = 32;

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
    unmapped_non_this_slots: HashSet<(ClassId, LexEnvKind, u16)>,
    unmapped_conflicting_non_this_slots: HashSet<(ClassId, LexEnvKind, u16)>,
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
        let mut cls_seeds: Vec<(ValueId, InstId)> = Vec::new();
        let mut sdk_seeds: Vec<(ValueId, SdkBaseKind)> = Vec::new();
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
                        sdk_seeds.push((r, sk));
                    }
                    match &inst.op {
                        Op::DefineClass(cls) | Op::DefineSendableClass(cls) => {
                            class_sites_ordered.push((iid, fid, cls.ctor, cls.heritage));
                            ctor_to_class_site.insert(cls.ctor, iid);
                            if let Some(r) = inst.result {
                                cls_seeds.push((r, iid));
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

        let callable_carriers_opt = (!cls_seeds.is_empty()
            || !sdk_seeds.is_empty()
            || !v2_scan.val_cls.is_empty()
            || !v2_scan.saturated_val_cls.is_empty())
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

        let roots = peeled.guard_roots();
        let TaintSolvedClassCarriers {
            val_cls,
            saturated_val_cls,
            may_unknown_cls,
            overflow_cls_sites,
        } = if let Some(ref callable_carriers) = callable_carriers_opt {
            let mut cls_builder: SlotFlowBuilder<May<InstId>> = SlotFlowBuilder::new();
            for &(r, cls_site) in &cls_seeds {
                cls_builder.seed_base_value(r, May::singleton(cls_site));
            }
            seed_taint_v2_scan_class_carriers(&mut cls_builder, v2_scan);
            for &(f_cid, iid) in &carrier_insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                if matches!(inst.op, Op::CheckCast { .. } | Op::EtsNullCheck { .. }) {
                    continue;
                }
                if cls_builder
                    .add_standard_inst(module, links, lex_env, roots, f_cid, iid, inst, false)
                {
                    continue;
                }
                match &inst.op {
                    Op::LoadProp { .. } | Op::LoadPropDyn { .. } => {
                        if let Some(r) = inst.result {
                            if let Some(lu) =
                                ns_carriers.resolve_export_lookup(peeled, module, links, &inst.op)
                            {
                                cls_builder.add_export_slots_load(
                                    lu.slots.as_slice(),
                                    lu.ext_unresolved,
                                    r,
                                );
                            } else {
                                cls_builder.mark_derived_value(r);
                                cls_builder.seed(SlotKey::Value(r), May::open(OpenFlags::ESCAPED));
                            }
                        }
                    }
                    Op::Call { args, .. } if observed_calls.contains(&iid) => {
                        if let Some(r) = inst.result {
                            if let [arg0] = args.as_slice() {
                                cls_builder.add_copy(*arg0, r);
                            } else {
                                cls_builder.mark_derived_value(r);
                            }
                        }
                    }
                    Op::Call { .. } => {
                        if let Some(&cls_arg) = v2_scan.tslib_class_decorate_2arg_calls.get(&iid)
                            && let Some(r) = inst.result
                        {
                            cls_builder.add_copy(cls_arg, r);
                        }
                    }
                    _ => {}
                }
            }
            let ret_hub = crate::reactive::TaintCallReturnClassHub::build(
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
            let cls_flow = ret_hub.solve_slot_flow(peeled, module, cls_builder);
            let mut carriers = TaintSolvedClassCarriers::from_flow(&cls_flow);
            carriers.merge_overflow_sites(&v2_scan.overflow_cls_sites);
            carriers
        } else {
            TaintSolvedClassCarriers::default()
        };

        let sdk_flow: SlotFlow<May<SdkBaseKind>> = if sdk_seeds.is_empty() {
            SlotFlow::default()
        } else {
            let mut sdk_builder: SlotFlowBuilder<May<SdkBaseKind>> = SlotFlowBuilder::new();
            for &(r, sk) in &sdk_seeds {
                sdk_builder.seed_base_value(r, May::singleton(sk));
            }
            for &(f_cid, iid) in &carrier_insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                if matches!(inst.op, Op::CheckCast { .. } | Op::EtsNullCheck { .. }) {
                    continue;
                }
                if sdk_builder
                    .add_standard_inst(module, links, lex_env, roots, f_cid, iid, inst, false)
                {
                    continue;
                }
                match &inst.op {
                    Op::LoadProp { .. } | Op::LoadPropDyn { .. } => {
                        if let Some(r) = inst.result {
                            if let Some(lu) =
                                ns_carriers.resolve_export_lookup(peeled, module, links, &inst.op)
                            {
                                sdk_builder.add_export_slots_load(
                                    lu.slots.as_slice(),
                                    lu.ext_unresolved,
                                    r,
                                );
                            } else {
                                sdk_builder.mark_derived_value(r);
                                sdk_builder.seed(SlotKey::Value(r), May::open(OpenFlags::ESCAPED));
                            }
                        }
                    }
                    Op::Call { args, .. } if observed_calls.contains(&iid) => {
                        if let Some(r) = inst.result {
                            if let [arg0] = args.as_slice() {
                                sdk_builder.add_copy(*arg0, r);
                            } else {
                                sdk_builder.mark_derived_value(r);
                                sdk_builder.seed(SlotKey::Value(r), May::open(OpenFlags::ESCAPED));
                            }
                        }
                    }
                    Op::Call { .. } => {
                        if v2_scan.tslib_class_decorate_2arg_calls.contains_key(&iid)
                            && let Some(r) = inst.result
                        {
                            sdk_builder.mark_derived_value(r);
                            sdk_builder.seed(SlotKey::Value(r), May::open(OpenFlags::ESCAPED));
                        }
                    }
                    _ => {}
                }
            }
            let sdk_domain: MayDomain<SdkBaseKind> = MayDomain::closed_world(1);
            sdk_builder.solve(module, roots, &sdk_domain)
        };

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
            let sdk_kind_opt = sdk_flow
                .exact_value(roots, hv)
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
                                && sdk_flow
                                    .exact_value(roots, *object)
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
            &overflow_cls_sites,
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
