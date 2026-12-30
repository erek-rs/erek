//! ArkUI `ViewPU` / `View` / `ViewV2` / `BaseCustomDialog` `@Watch`, declarative
//! render closures, `LazyForEach`, `Context.animateTo`, `ViewV2` `@Param` sync,
//! and pure SDK bookkeeping call population for [`ReactiveTaintIndex`].

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use erek_analysis::dataflow::const_string_sym;
use erek_analysis::dataflow::heap::{AllocSiteSet, FieldKey};
use erek_analysis::dataflow::ifds::CallGraphOracle;
use erek_ir::{CallKind, FuncId, InstId, Module, Op, ValueDef, ValueId};
use erek_taint::platform::ReactiveTaintViewCtx;
use erek_taint::reactive::{
    DeclareWatchInfo, ForEachUpdateInfo, LAZY_BRIDGE_VAL_TAG, LazyIterCreateInfo, LazyIterPopInfo,
    ParamSyncCallInfo, ReactiveTaintIndex, RenderClosureInfo, RenderClosureKind,
};

use crate::reactive::PeeledVals;

use super::hierarchy::{
    LocalViewHierarchy, is_modeled_sdk_view_method_name, is_view_bookkeeping_method_name,
};
use super::lazy_datasource::{has_closure_arg_at, resolve_lazy_datasource_get_data};
use super::ohos_sdk::{is_ohos_lifecycle_method_name, is_sdk_storage_ident};

#[inline]
fn is_global_object(peeled: &PeeledVals, module: &Module, v: ValueId) -> bool {
    let root = peeled.mov(v);
    let Some(ValueDef::Inst(iid)) = module.value(root).map(|val| val.def) else {
        return false;
    };
    matches!(module.inst(iid).map(|i| &i.op), Some(Op::LoadGlobalObject))
}

pub(super) fn populate_ohos_view_edges(
    ctx: &ReactiveTaintViewCtx<'_, '_>,
    index: &mut ReactiveTaintIndex,
    edges: &mut BTreeMap<InstId, Vec<FuncId>>,
) {
    let module = ctx.module();
    let peeled = PeeledVals::build(module);
    let owned_v2_scan;
    let v2_scan: &crate::reactive::arkui_v2::ArkUiV2Scan = match ctx
        .facts()
        .and_then(|f| f.platform_ext::<crate::reactive::arkui_v2::ArkUiV2Scan>())
        .filter(|s| s.is_valid_for_module(module))
    {
        Some(cached) => cached.as_ref(),
        None => {
            owned_v2_scan =
                crate::reactive::arkui_v2::scan_arkui_v2(module, ctx.links(), ctx.static_lex_env());
            &owned_v2_scan
        }
    };
    let view_hier = LocalViewHierarchy::build_with_peeled(ctx, v2_scan, &peeled);

    let mut synthetic_idx = 0u32;
    let mut lazy_creates: HashMap<InstId, LazyIterCreateInfo> = HashMap::new();
    let mut lazy_pops: HashMap<InstId, LazyIterPopInfo> = HashMap::new();
    let mut lazy_pop_uses: HashMap<InstId, Vec<ValueId>> = HashMap::new();
    let mut synthetic_lazy_bridge_end: HashMap<ValueId, InstId> = HashMap::new();
    let mut view_create_calls: HashSet<InstId> = HashSet::new();
    let mut animate_to_calls: HashMap<InstId, Vec<FuncId>> = HashMap::new();
    let mut declare_watch_calls: HashMap<InstId, DeclareWatchInfo> = HashMap::new();
    let mut render_closure_calls: HashMap<InstId, RenderClosureInfo> = HashMap::new();
    let mut foreach_update_calls: HashMap<InstId, ForEachUpdateInfo> = HashMap::new();
    let mut param_sync_calls: HashMap<InstId, ParamSyncCallInfo> = HashMap::new();
    let mut sdk_super_ctor_calls: HashMap<InstId, Option<ValueId>> = HashMap::new();
    let mut bookkeeping_noop_calls = std::mem::take(&mut index.bookkeeping_noop_calls);
    bookkeeping_noop_calls.retain(|&iid| !ctx.call_has_body_callee(iid));

    let is_fresh_user_obj = |v: ValueId| -> bool {
        let pv = peeled.mov(v);
        matches!(
            module.value(pv).and_then(|val| match val.def {
                ValueDef::Inst(oi) => module.inst(oi).map(|i| &i.op),
                _ => None,
            }),
            Some(
                Op::AllocObject { .. }
                    | Op::AllocArray { .. }
                    | Op::AllocClosure { .. }
                    | Op::CreateObjectWithExcludedKeys { .. }
                    | Op::DefineClass(_)
                    | Op::DefineSendableClass(_)
            )
        )
    };

    let mut shadowed_create = false;
    let mut shadowed_animate_to = false;
    let mut shadowed_animate_to_imm = false;
    let mut shadowed_sub_mgr = false;
    for (fi, fd) in module.functions.iter().enumerate() {
        let fid = FuncId::new(fi as u32);
        if Some(fid) == ctx.harness_func() || fd.blocks.is_empty() {
            continue;
        }
        let f_cid = ctx.links().func_class(fid).unwrap_or(fd.class_id);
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
                        if !is_fresh_user_obj(*object)
                            && !is_global_object(&peeled, module, *object)
                        {
                            match module.sym.resolve(*name) {
                                Some("create" | "pop") => shadowed_create = true,
                                Some("animateTo") => shadowed_animate_to = true,
                                Some("animateToImmediately") => shadowed_animate_to_imm = true,
                                Some("Get") => shadowed_sub_mgr = true,
                                _ => {}
                            }
                        }
                    }
                    Op::StorePropDyn { object, .. }
                    | Op::StoreOwnPropDyn { object, .. }
                    | Op::StorePropIdx { object, .. }
                    | Op::StoreOwnPropIdx { object, .. } => {
                        match is_sdk_storage_ident(
                            module,
                            ctx.links(),
                            ctx.global_stores(),
                            f_cid,
                            *object,
                        ) {
                            Some("LazyForEach") => shadowed_create = true,
                            Some(s)
                                if crate::generated::arkui_tables::classify_arkui_view_base(s)
                                    .is_some() =>
                            {
                                shadowed_create = true;
                            }
                            Some("Context") => {
                                shadowed_animate_to = true;
                                shadowed_animate_to_imm = true;
                            }
                            Some("SubscriberManager") => shadowed_sub_mgr = true,
                            _ => {}
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    let insert_gap_callees =
        |edges: &mut BTreeMap<InstId, Vec<FuncId>>, call_iid: InstId, funcs: &[FuncId]| {
            if funcs.is_empty() {
                return;
            }
            let entry = edges.entry(call_iid).or_default();
            entry.extend_from_slice(funcs);
            entry.sort_unstable();
            entry.dedup();
        };

    let resolve_view_cb_or_method = |cls_sites: &[InstId],
                                     is_sat_view_fn: bool,
                                     recv_this: ValueId,
                                     cb_val: ValueId,
                                     call_iid: InstId,
                                     allow_method_name_str: bool|
     -> Vec<FuncId> {
        let mut cbs: BTreeSet<FuncId> = BTreeSet::new();
        let mut gap_visiting: HashSet<ValueId> = HashSet::new();
        let oracle = ctx.oracle();
        erek_taint::gap::resolve_callback_funcs_into(
            module,
            &oracle,
            cb_val,
            call_iid,
            &mut gap_visiting,
            &mut cbs,
        );
        let precv_this = peeled.mov(recv_this);
        let root_cb = peeled.mov(cb_val);
        let mut stack = vec![cb_val];
        let mut seen: HashSet<ValueId> = HashSet::new();
        while let Some(cur) = stack.pop() {
            let pv = peeled.mov(cur);
            if !seen.insert(pv) {
                continue;
            }
            if allow_method_name_str && let Some(msym) = const_string_sym(module, pv) {
                for &cs in cls_sites {
                    for wf in view_hier.resolve_view_method_targets(cs, msym) {
                        cbs.insert(wf);
                    }
                }
                if is_sat_view_fn {
                    cbs.extend(
                        view_hier
                            .resolve_saturated_view_method_targets(msym)
                            .iter()
                            .copied(),
                    );
                }
            }
            let Some(ValueDef::Inst(diid)) = module.value(pv).map(|v| v.def) else {
                if pv != root_cb {
                    erek_taint::gap::resolve_callback_funcs_into(
                        module,
                        &oracle,
                        pv,
                        call_iid,
                        &mut gap_visiting,
                        &mut cbs,
                    );
                }
                continue;
            };
            let Some(dinst) = module.inst(diid) else {
                continue;
            };
            let is_relay_op = matches!(
                dinst.op,
                Op::Phi { .. }
                    | Op::Mov { .. }
                    | Op::CheckCast { .. }
                    | Op::ThrowUndefinedIfHole { .. }
                    | Op::ThrowUndefinedIfHoleWithName { .. }
            );
            if !is_relay_op && pv != root_cb {
                erek_taint::gap::resolve_callback_funcs_into(
                    module,
                    &oracle,
                    pv,
                    call_iid,
                    &mut gap_visiting,
                    &mut cbs,
                );
            }
            match &dinst.op {
                Op::Phi { entries } => {
                    for entry in entries {
                        stack.push(entry.value);
                    }
                }
                Op::CheckCast { val: value, .. }
                | Op::ThrowUndefinedIfHole { value, .. }
                | Op::ThrowUndefinedIfHoleWithName { value, .. } => {
                    stack.push(*value);
                }
                Op::LoadProp {
                    object: cb_recv,
                    name: msym,
                } => {
                    if peeled.mov(*cb_recv) == precv_this
                        || ctx.local_alias_evidence(*cb_recv, recv_this, call_iid)
                    {
                        for &cs in cls_sites {
                            for f in view_hier.resolve_view_method_targets(cs, *msym) {
                                cbs.insert(f);
                            }
                        }
                        if is_sat_view_fn {
                            cbs.extend(
                                view_hier
                                    .resolve_saturated_view_method_targets(*msym)
                                    .iter()
                                    .copied(),
                            );
                        }
                    }
                }
                Op::LoadPropDyn {
                    object: cb_recv,
                    key,
                } => {
                    if let Some(msym) = const_string_sym(module, peeled.mov(*key))
                        && (peeled.mov(*cb_recv) == precv_this
                            || ctx.local_alias_evidence(*cb_recv, recv_this, call_iid))
                    {
                        for &cs in cls_sites {
                            for f in view_hier.resolve_view_method_targets(cs, msym) {
                                cbs.insert(f);
                            }
                        }
                        if is_sat_view_fn {
                            cbs.extend(
                                view_hier
                                    .resolve_saturated_view_method_targets(msym)
                                    .iter()
                                    .copied(),
                            );
                        }
                    }
                }
                _ => {}
            }
        }
        cbs.into_iter().collect()
    };

    for (fi, fd) in module.functions.iter().enumerate() {
        let fid = FuncId::new(fi as u32);
        if Some(fid) == ctx.harness_func() || fd.blocks.is_empty() {
            continue;
        }
        let f_cid = ctx.links().func_class(fid).unwrap_or(fd.class_id);
        let view_owners = view_hier.view_func_owners(fid);
        let is_sat_view_fn = view_hier.is_saturated_view_func(fid);
        let view_owners_sealed =
            !view_owners.is_empty() && !is_sat_view_fn && !view_hier.has_non_view_owner(fid);
        let mut open_creates: Vec<InstId> = Vec::new();
        let mut paired: HashMap<InstId, InstId> = HashMap::new();
        let mut fn_creates: Vec<InstId> = Vec::new();
        let mut sub_mgr_vals: HashSet<ValueId> = HashSet::new();

        for &b in &fd.blocks {
            let Some(bb) = module.block(b) else { continue };
            for &iid in &bb.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                match &inst.op {
                    Op::Mov { src } => {
                        if sub_mgr_vals.contains(src)
                            && let Some(r) = inst.result
                        {
                            sub_mgr_vals.insert(r);
                        }
                        continue;
                    }
                    Op::Phi { entries } => {
                        if !entries.is_empty()
                            && entries.iter().all(|e| sub_mgr_vals.contains(&e.value))
                            && let Some(r) = inst.result
                        {
                            sub_mgr_vals.insert(r);
                        }
                        continue;
                    }
                    _ => {}
                }
                if let Op::Call {
                    callee,
                    this,
                    kind:
                        kind @ (CallKind::Super
                        | CallKind::SuperSpread
                        | CallKind::SuperForwardAllArgs
                        | CallKind::SuperArrow),
                    ..
                } = &inst.op
                    && !ctx.call_has_body_callee(iid)
                    && let Some(ctor_fid) = view_hier
                        .is_direct_sdk_super_ctor_call(&peeled, module, fid, *kind, *callee)
                {
                    let own_this = this.or_else(|| ctx.ctor_this_of(ctor_fid));
                    if let Some(ot) = own_this {
                        let uses = lazy_pop_uses.entry(iid).or_default();
                        if !uses.contains(&ot) {
                            uses.push(ot);
                        }
                    }
                    bookkeeping_noop_calls.insert(iid);
                    sdk_super_ctor_calls.insert(iid, own_this);
                    continue;
                }
                if let Op::Call {
                    callee,
                    this,
                    args,
                    kind: CallKind::Direct | CallKind::Dynamic,
                } = &inst.op
                    && !ctx.call_has_body_callee(iid)
                {
                    let pcal = peeled.mov(*callee);
                    if let Some(ValueDef::Inst(load_iid)) = module.value(pcal).map(|v| v.def)
                        && let Some(Op::LoadSuper {
                            key: erek_ir::op::SuperKey::Name(method_sym),
                            this_value,
                        }) = module.inst(load_iid).map(|i| &i.op)
                        && this.is_none_or(|t| peeled.mov(t) == peeled.mov(*this_value))
                        && let Some(&cls_site) = view_hier.sdk_func_class_site.get(&fid)
                        && !view_hier.ambiguous_sdk_funcs.contains(&fid)
                        && (view_hier.is_view_class_site(cls_site)
                            || module
                                .sym
                                .resolve(*method_sym)
                                .is_some_and(is_ohos_lifecycle_method_name))
                        && view_hier.is_sdk_this_at(&peeled, ctx, fid, iid, *this_value)
                        && !view_hier
                            .is_method_defined_in_strict_superclasses(cls_site, *method_sym)
                        && !has_closure_arg_at(ctx, iid, args)
                    {
                        bookkeeping_noop_calls.insert(iid);
                        continue;
                    }
                }
                let Op::Call {
                    callee,
                    this,
                    args,
                    kind: CallKind::Direct | CallKind::Dynamic,
                } = &inst.op
                else {
                    continue;
                };

                let pcal = peeled.mov(*callee);
                let Some(ValueDef::Inst(load_iid)) = module.value(pcal).map(|v| v.def) else {
                    continue;
                };
                let Some(Op::LoadProp {
                    object: raw_recv,
                    name: method_sym,
                }) = module.inst(load_iid).map(|i| &i.op)
                else {
                    continue;
                };
                let recv_obj = peeled.mov(*raw_recv);
                if this.is_some_and(|t| peeled.mov(t) != recv_obj) {
                    continue;
                }
                let Some(mname) = module.sym.resolve(*method_sym) else {
                    continue;
                };

                // 1) `SubscriberManager.Get()` & `SubscriberManager.Get().delete(...)`.
                if !shadowed_sub_mgr && !ctx.call_has_body_callee(iid) {
                    if mname == "Get"
                        && args.is_empty()
                        && is_sdk_storage_ident(
                            module,
                            ctx.links(),
                            ctx.global_stores(),
                            f_cid,
                            recv_obj,
                        ) == Some("SubscriberManager")
                    {
                        bookkeeping_noop_calls.insert(iid);
                        if let Some(r) = inst.result {
                            sub_mgr_vals.insert(r);
                        }
                        continue;
                    }
                    if mname == "delete"
                        && (sub_mgr_vals.contains(raw_recv) || sub_mgr_vals.contains(&recv_obj))
                    {
                        bookkeeping_noop_calls.insert(iid);
                        continue;
                    }
                }

                // 2) Reactive wrapper `.purgeDependencyOnElmtId(...)` / `.aboutToBeDeleted()`.
                if matches!(mname, "purgeDependencyOnElmtId" | "aboutToBeDeleted")
                    && !ctx.call_has_body_callee(iid)
                {
                    let is_wrapper = index.wrapper_val_sites.contains(&recv_obj)
                        || match module.value(recv_obj).map(|v| v.def) {
                            Some(ValueDef::Inst(riid)) => {
                                index.wrapper_sites.contains(&riid)
                                    || ctx
                                        .reactive_model()
                                        .is_some_and(|pi| pi.wrapper_kind(riid).is_some())
                                    || matches!(
                                        module.inst(riid).map(|i| &i.op),
                                        Some(Op::LoadProp {
                                            object: w_owner,
                                            name: rprop,
                                        }) if index.backing_props.contains(rprop)
                                            || (view_owners_sealed
                                                && module
                                                    .sym
                                                    .resolve(*rprop)
                                                    .is_some_and(|s| s.starts_with("__") && s.len() > 2)
                                                && view_hier.is_view_this_at(
                                                    &peeled, ctx, fid, iid, *w_owner,
                                                )
                                                && view_owners.iter().all(|&cs| {
                                                    !view_hier
                                                        .is_method_overridden_in_hierarchy(cs, *rprop)
                                                }))
                                    )
                            }
                            _ => false,
                        }
                        || {
                            let info = ctx.oracle().site_info_at(recv_obj, iid);
                            !info.sites.is_empty()
                                && !info.has_unknown
                                && info.sites.iter().all(|s| index.wrapper_sites.contains(&s))
                        };
                    if is_wrapper {
                        bookkeeping_noop_calls.insert(iid);
                        continue;
                    }
                }

                // 3) `ViewPU` / `ViewV2` / `View` / `BaseCustomDialog` instance calls on `this` or may-View receivers.
                if is_modeled_sdk_view_method_name(mname) {
                    let recv_info =
                        view_hier.may_view_this_info_at(&peeled, ctx, fid, iid, recv_obj);
                    let may_view_this = recv_info.definite_view_this
                        || !recv_info.candidate_view_sites.is_empty()
                        || recv_info.is_saturated;
                    if may_view_this {
                        let all_owners_unoverridden = recv_info.definite_view_this
                            && recv_info.owners_sealed
                            && recv_info.candidate_view_sites.iter().all(|&cs| {
                                !view_hier.is_method_overridden_in_hierarchy(cs, *method_sym)
                            });
                        let any_candidate_owner_unoverridden = recv_info.is_saturated
                            || recv_info.candidate_view_sites.iter().any(|&cs| {
                                !view_hier.is_method_overridden_on_or_above(cs, *method_sym)
                            });
                        let mark_uncertain = !recv_info.definite_view_this
                            || !recv_info.owners_sealed
                            || !all_owners_unoverridden;
                        if !all_owners_unoverridden {
                            let cg_cals = ctx.callgraph().callees_of_call_at(iid);
                            let mut ov_set: BTreeSet<FuncId> = BTreeSet::new();
                            for &cs in &recv_info.candidate_view_sites {
                                for f in view_hier.resolve_view_method_targets(cs, *method_sym) {
                                    if !cg_cals.contains(&f) {
                                        ov_set.insert(f);
                                    }
                                }
                            }
                            if recv_info.is_saturated {
                                for &f in
                                    view_hier.resolve_saturated_view_method_targets(*method_sym)
                                {
                                    if !cg_cals.contains(&f) {
                                        ov_set.insert(f);
                                    }
                                }
                            }
                            if !ov_set.is_empty() {
                                let ov_funcs: Vec<FuncId> = ov_set.into_iter().collect();
                                insert_gap_callees(edges, iid, &ov_funcs);
                            }
                        }
                        match mname {
                            "declareWatch"
                                if any_candidate_owner_unoverridden && args.len() >= 2 =>
                            {
                                let watch_funcs = resolve_view_cb_or_method(
                                    &recv_info.candidate_view_sites,
                                    recv_info.is_saturated,
                                    recv_obj,
                                    args[1],
                                    iid,
                                    true,
                                );
                                insert_gap_callees(edges, iid, &watch_funcs);
                                declare_watch_calls.insert(
                                    iid,
                                    DeclareWatchInfo {
                                        recv_this: this.unwrap_or(*raw_recv),
                                        prop_arg: args[0],
                                        watch_funcs,
                                    },
                                );
                                if mark_uncertain {
                                    index.mark_uncertain_reactive_call(iid);
                                }
                                continue;
                            }
                            "observeComponentCreation" | "observeComponentCreation2"
                                if any_candidate_owner_unoverridden && !args.is_empty() =>
                            {
                                let cb_funcs = resolve_view_cb_or_method(
                                    &recv_info.candidate_view_sites,
                                    recv_info.is_saturated,
                                    recv_obj,
                                    args[0],
                                    iid,
                                    false,
                                );
                                insert_gap_callees(edges, iid, &cb_funcs);
                                render_closure_calls.insert(
                                    iid,
                                    RenderClosureInfo {
                                        kind: RenderClosureKind::ObserveComponent,
                                        cb_funcs,
                                    },
                                );
                                if mark_uncertain {
                                    index.mark_uncertain_reactive_call(iid);
                                }
                                continue;
                            }
                            "observeRecycleComponentCreation"
                                if any_candidate_owner_unoverridden && args.len() >= 2 =>
                            {
                                let cb_funcs = resolve_view_cb_or_method(
                                    &recv_info.candidate_view_sites,
                                    recv_info.is_saturated,
                                    recv_obj,
                                    args[1],
                                    iid,
                                    false,
                                );
                                insert_gap_callees(edges, iid, &cb_funcs);
                                render_closure_calls.insert(
                                    iid,
                                    RenderClosureInfo {
                                        kind: RenderClosureKind::IfElseBranch,
                                        cb_funcs,
                                    },
                                );
                                if mark_uncertain {
                                    index.mark_uncertain_reactive_call(iid);
                                }
                                continue;
                            }
                            "ifElseBranchUpdateFunction"
                                if any_candidate_owner_unoverridden && args.len() >= 2 =>
                            {
                                let cb_funcs = resolve_view_cb_or_method(
                                    &recv_info.candidate_view_sites,
                                    recv_info.is_saturated,
                                    recv_obj,
                                    args[1],
                                    iid,
                                    false,
                                );
                                insert_gap_callees(edges, iid, &cb_funcs);
                                render_closure_calls.insert(
                                    iid,
                                    RenderClosureInfo {
                                        kind: RenderClosureKind::IfElseBranch,
                                        cb_funcs,
                                    },
                                );
                                if mark_uncertain {
                                    index.mark_uncertain_reactive_call(iid);
                                }
                                continue;
                            }
                            "forEachUpdateFunction"
                                if any_candidate_owner_unoverridden && args.len() >= 3 =>
                            {
                                let mut gen_set: BTreeSet<FuncId> = BTreeSet::new();
                                for f in resolve_view_cb_or_method(
                                    &recv_info.candidate_view_sites,
                                    recv_info.is_saturated,
                                    recv_obj,
                                    args[2],
                                    iid,
                                    false,
                                ) {
                                    gen_set.insert(f);
                                }
                                if let Some(&kg_v) = args.get(3) {
                                    for f in resolve_view_cb_or_method(
                                        &recv_info.candidate_view_sites,
                                        recv_info.is_saturated,
                                        recv_obj,
                                        kg_v,
                                        iid,
                                        false,
                                    ) {
                                        gen_set.insert(f);
                                    }
                                }
                                let gen_funcs: Vec<FuncId> = gen_set.into_iter().collect();
                                insert_gap_callees(edges, iid, &gen_funcs);
                                foreach_update_calls.insert(
                                    iid,
                                    ForEachUpdateInfo {
                                        arr: args[1],
                                        gen_funcs,
                                        wrap_field: None,
                                    },
                                );
                                if mark_uncertain {
                                    index.mark_uncertain_reactive_call(iid);
                                }
                                continue;
                            }
                            "initParam" | "updateParam"
                                if any_candidate_owner_unoverridden && args.len() >= 2 =>
                            {
                                let key = match const_string_sym(module, peeled.mov(args[0])) {
                                    Some(sym) => FieldKey::Named(sym),
                                    None => FieldKey::AnyDynamic,
                                };
                                param_sync_calls.insert(
                                    iid,
                                    ParamSyncCallInfo {
                                        recv_this: this.unwrap_or(*raw_recv),
                                        key,
                                        val: args[1],
                                    },
                                );
                                if mark_uncertain || ctx.call_has_body_callee(iid) {
                                    index.mark_uncertain_reactive_call(iid);
                                }
                                continue;
                            }
                            _ if all_owners_unoverridden
                                && is_view_bookkeeping_method_name(mname)
                                && !ctx.call_has_body_callee(iid) =>
                            {
                                bookkeeping_noop_calls.insert(iid);
                                continue;
                            }
                            _ => {}
                        }
                    }
                }

                // 3b) `initParam` / `updateParam` / view bookkeeping on constructed child
                //     `ViewPU` / `ViewV2` instances (`const c = new ChildV2(); c.initParam("k", v);`).
                if matches!(mname, "initParam" | "updateParam")
                    || is_view_bookkeeping_method_name(mname)
                {
                    let (all_child_views_clean, any_child_view_unoverridden_above) = {
                        let oracle = ctx.oracle();
                        let info = oracle.site_info_at(recv_obj, iid);
                        if info.sites.is_empty() || info.has_unknown {
                            (false, false)
                        } else {
                            let mut all_clean = true;
                            let mut any_unoverridden_above = false;
                            let mut all_sites_view = true;
                            for s in info.sites.iter() {
                                let Some(Op::Call {
                                    callee: new_cal,
                                    kind: CallKind::New,
                                    ..
                                }) = module.inst(s).map(|i| &i.op)
                                else {
                                    all_sites_view = false;
                                    break;
                                };
                                let pnew_cal = peeled.mov(*new_cal);
                                let cal_uncertain = view_hier.may_unknown_cls.contains(new_cal)
                                    || view_hier.may_unknown_cls.contains(&pnew_cal)
                                    || view_hier.saturated_val_cls.contains(new_cal)
                                    || view_hier.saturated_val_cls.contains(&pnew_cal)
                                    || oracle.site_info_at(*new_cal, s).has_unknown;
                                if cal_uncertain {
                                    all_clean = false;
                                }
                                let cals = ctx.callgraph().callees_of_call_at(s);
                                if cals.is_empty()
                                    || !cals.iter().all(|cf| {
                                        view_hier
                                            .ctor_to_class_site
                                            .get(cf)
                                            .is_some_and(|&cs| view_hier.is_view_class_site(cs))
                                    })
                                {
                                    all_sites_view = false;
                                    break;
                                }
                                for cf in cals {
                                    if let Some(&cs) = view_hier.ctor_to_class_site.get(cf) {
                                        if view_hier
                                            .is_method_overridden_in_hierarchy(cs, *method_sym)
                                        {
                                            all_clean = false;
                                        }
                                        if !view_hier
                                            .is_method_overridden_on_or_above(cs, *method_sym)
                                        {
                                            any_unoverridden_above = true;
                                        }
                                    }
                                }
                            }
                            if !all_sites_view {
                                (false, false)
                            } else {
                                (all_clean, any_unoverridden_above)
                            }
                        }
                    };
                    if matches!(mname, "initParam" | "updateParam")
                        && any_child_view_unoverridden_above
                        && args.len() >= 2
                        && (!ctx.call_has_body_callee(iid) || !all_child_views_clean)
                    {
                        let key = match const_string_sym(module, peeled.mov(args[0])) {
                            Some(sym) => FieldKey::Named(sym),
                            None => FieldKey::AnyDynamic,
                        };
                        param_sync_calls.insert(
                            iid,
                            ParamSyncCallInfo {
                                recv_this: this.unwrap_or(*raw_recv),
                                key,
                                val: args[1],
                            },
                        );
                        if !all_child_views_clean || ctx.call_has_body_callee(iid) {
                            index.mark_uncertain_reactive_call(iid);
                        }
                        continue;
                    }
                    if all_child_views_clean
                        && !ctx.call_has_body_callee(iid)
                        && is_view_bookkeeping_method_name(mname)
                    {
                        bookkeeping_noop_calls.insert(iid);
                        continue;
                    }
                }

                // 4) Global/imported `View*.create`, `Context.animateTo*`, `LazyForEach.create/pop`.
                let ident =
                    is_sdk_storage_ident(module, ctx.links(), ctx.global_stores(), f_cid, recv_obj);
                let is_view_base_ident = ident.is_some_and(|s| {
                    crate::generated::arkui_tables::classify_arkui_view_base(s).is_some()
                });
                match (ident, mname) {
                    (_, "create") if is_view_base_ident && !shadowed_create && args.len() == 1 => {
                        view_create_calls.insert(iid);
                    }
                    (_, "observeComponentCreation" | "observeComponentCreation2")
                        if is_view_base_ident && !args.is_empty() =>
                    {
                        let mut cbs: BTreeSet<FuncId> = BTreeSet::new();
                        {
                            let oracle = ctx.oracle();
                            for f in erek_taint::gap::resolve_callback_funcs(
                                module, &oracle, args[0], iid,
                            ) {
                                cbs.insert(f);
                            }
                        }
                        for &f in ctx.callgraph().callees_of_call_at(iid) {
                            if module
                                .func(f)
                                .is_some_and(|cfd| !cfd.is_external && !cfd.blocks.is_empty())
                            {
                                cbs.insert(f);
                            }
                        }
                        let cb_funcs: Vec<FuncId> = cbs.into_iter().collect();
                        insert_gap_callees(edges, iid, &cb_funcs);
                        render_closure_calls.insert(
                            iid,
                            RenderClosureInfo {
                                kind: RenderClosureKind::ObserveComponent,
                                cb_funcs,
                            },
                        );
                    }
                    (_, "observeRecycleComponentCreation")
                        if is_view_base_ident && args.len() >= 2 =>
                    {
                        let mut cbs: BTreeSet<FuncId> = BTreeSet::new();
                        {
                            let oracle = ctx.oracle();
                            for f in erek_taint::gap::resolve_callback_funcs(
                                module, &oracle, args[1], iid,
                            ) {
                                cbs.insert(f);
                            }
                        }
                        for &f in ctx.callgraph().callees_of_call_at(iid) {
                            if module
                                .func(f)
                                .is_some_and(|cfd| !cfd.is_external && !cfd.blocks.is_empty())
                            {
                                cbs.insert(f);
                            }
                        }
                        let cb_funcs: Vec<FuncId> = cbs.into_iter().collect();
                        insert_gap_callees(edges, iid, &cb_funcs);
                        render_closure_calls.insert(
                            iid,
                            RenderClosureInfo {
                                kind: RenderClosureKind::IfElseBranch,
                                cb_funcs,
                            },
                        );
                    }
                    (Some("Context"), "animateTo" | "animateToImmediately")
                        if args.len() >= 2
                            && ((mname == "animateTo" && !shadowed_animate_to)
                                || (mname == "animateToImmediately"
                                    && !shadowed_animate_to_imm)) =>
                    {
                        let mut cbs: BTreeSet<FuncId> = BTreeSet::new();
                        {
                            let oracle = ctx.oracle();
                            for f in erek_taint::gap::resolve_callback_funcs(
                                module, &oracle, args[1], iid,
                            ) {
                                cbs.insert(f);
                            }
                        }
                        for f in
                            ctx.resolve_local_object_prop_callbacks(fid, args[0], "onFinish", iid)
                        {
                            cbs.insert(f);
                        }
                        for &f in ctx.callgraph().callees_of_call_at(iid) {
                            if module
                                .func(f)
                                .is_some_and(|cfd| !cfd.is_external && !cfd.blocks.is_empty())
                            {
                                cbs.insert(f);
                            }
                        }
                        let cb_vec: Vec<FuncId> = cbs.into_iter().collect();
                        insert_gap_callees(edges, iid, &cb_vec);
                        animate_to_calls.insert(iid, cb_vec);
                    }
                    (Some("LazyForEach"), "create") if !shadowed_create && args.len() >= 4 => {
                        fn_creates.push(iid);
                        open_creates.push(iid);
                    }
                    (Some("LazyForEach"), "pop") if !shadowed_create && args.is_empty() => {
                        if let Some(ciid) = open_creates.pop() {
                            paired.insert(ciid, iid);
                        }
                    }
                    _ => {}
                }
            }
        }

        for create_iid in fn_creates {
            let Some(c_inst) = module.inst(create_iid) else {
                continue;
            };
            let Op::Call { args, .. } = &c_inst.op else {
                continue;
            };
            let ds_val = args[2];
            let mut gen_set: BTreeSet<FuncId> = BTreeSet::new();
            {
                let oracle = ctx.oracle();
                for &gv in &args[3..] {
                    for gf in
                        erek_taint::gap::resolve_callback_funcs(module, &oracle, gv, create_iid)
                    {
                        gen_set.insert(gf);
                    }
                }
            }
            let get_data_funcs = resolve_lazy_datasource_get_data(
                ctx,
                f_cid,
                create_iid,
                ds_val,
                &gen_set,
                &view_hier.ctor_to_class_site,
            );
            for &gdf in &get_data_funcs {
                gen_set.remove(&gdf);
            }
            let gen_funcs: Vec<FuncId> = gen_set.into_iter().collect();
            let paired_pop = paired.get(&create_iid).copied();

            let mut get_data_ret_sites = AllocSiteSet::new();
            if paired_pop.is_none() {
                let oracle = ctx.oracle();
                for &gdf in &get_data_funcs {
                    if let Some(gfd) = module.func(gdf) {
                        for &gb in &gfd.blocks {
                            let Some(gbb) = module.block(gb) else {
                                continue;
                            };
                            for &giid in &gbb.insts {
                                if let Some(Op::Return { value: Some(rv) }) =
                                    module.inst(giid).map(|i| &i.op)
                                {
                                    get_data_ret_sites
                                        .union_with(&oracle.site_info_at(*rv, giid).sites);
                                    get_data_ret_sites
                                        .union_with(&oracle.known_sites_at(*rv, giid));
                                }
                            }
                        }
                    }
                }
            }

            let bridge_val = if let Some(pop_iid) = paired_pop {
                let bv = match c_inst.result {
                    Some(rv) => {
                        let uses = lazy_pop_uses.entry(pop_iid).or_default();
                        if !uses.contains(&rv) {
                            uses.push(rv);
                        }
                        rv
                    }
                    None => {
                        let sv = ValueId::new(LAZY_BRIDGE_VAL_TAG | (synthetic_idx & 0xFFFE));
                        synthetic_idx = synthetic_idx.saturating_add(1);
                        synthetic_lazy_bridge_end.insert(sv, pop_iid);
                        sv
                    }
                };
                if get_data_funcs.is_empty() {
                    let uses = lazy_pop_uses.entry(pop_iid).or_default();
                    if !uses.contains(&ds_val) {
                        uses.push(ds_val);
                    }
                }
                insert_gap_callees(edges, pop_iid, &gen_funcs);
                lazy_pops.insert(
                    pop_iid,
                    LazyIterPopInfo {
                        bridge_val: bv,
                        data_source: ds_val,
                        has_resolved_get_data: !get_data_funcs.is_empty(),
                        gen_funcs: gen_funcs.clone(),
                    },
                );
                Some(bv)
            } else {
                None
            };

            let unpaired_gen_funcs = if paired_pop.is_none() {
                gen_funcs
            } else {
                Vec::new()
            };
            if !get_data_funcs.is_empty() || !unpaired_gen_funcs.is_empty() {
                let c_entry = edges.entry(create_iid).or_default();
                c_entry.extend(
                    get_data_funcs
                        .iter()
                        .copied()
                        .chain(unpaired_gen_funcs.iter().copied()),
                );
                c_entry.sort_unstable();
                c_entry.dedup();
            }
            lazy_creates.insert(
                create_iid,
                LazyIterCreateInfo {
                    data_source: ds_val,
                    get_data_funcs,
                    unpaired_gen_funcs,
                    get_data_ret_sites,
                    paired_pop,
                    bridge_val,
                },
            );
        }
    }

    if !v2_scan.repeat_steps.is_empty() {
        use crate::reactive::arkui_v2::RepeatChainStep;
        let item_sym = module.sym.get("item");
        let resolve_repeat_cb = |cb_val: ValueId, call_iid: InstId| -> Vec<FuncId> {
            let mut cbs: BTreeSet<FuncId> = BTreeSet::new();
            {
                let oracle = ctx.oracle();
                for f in erek_taint::gap::resolve_callback_funcs(module, &oracle, cb_val, call_iid)
                {
                    cbs.insert(f);
                }
            }
            for &f in ctx.callgraph().callees_of_call_at(call_iid) {
                if module
                    .func(f)
                    .is_some_and(|cfd| !cfd.is_external && !cfd.blocks.is_empty())
                {
                    cbs.insert(f);
                }
            }
            cbs.into_iter().collect()
        };
        for (&iid, step) in &v2_scan.repeat_steps {
            match step {
                RepeatChainStep::WrappedItem {
                    arr,
                    cb,
                    cb_arg_idx,
                } => {
                    let gen_funcs = resolve_repeat_cb(*cb, iid);
                    insert_gap_callees(edges, iid, &gen_funcs);
                    if item_sym.is_some() {
                        foreach_update_calls.insert(
                            iid,
                            ForEachUpdateInfo {
                                arr: *arr,
                                gen_funcs,
                                wrap_field: item_sym,
                            },
                        );
                    } else {
                        let kind = if *cb_arg_idx == 1 {
                            RenderClosureKind::IfElseBranch
                        } else {
                            RenderClosureKind::ObserveComponent
                        };
                        render_closure_calls.insert(
                            iid,
                            RenderClosureInfo {
                                kind,
                                cb_funcs: gen_funcs,
                            },
                        );
                    }
                }
                RepeatChainStep::UnwrappedItem { arr, cb } => {
                    let gen_funcs = resolve_repeat_cb(*cb, iid);
                    insert_gap_callees(edges, iid, &gen_funcs);
                    foreach_update_calls.insert(
                        iid,
                        ForEachUpdateInfo {
                            arr: *arr,
                            gen_funcs,
                            wrap_field: None,
                        },
                    );
                }
                RepeatChainStep::OnMove { cbs } => {
                    let mut cb_set: BTreeSet<FuncId> = BTreeSet::new();
                    for &cb_v in cbs {
                        for f in resolve_repeat_cb(cb_v, iid) {
                            cb_set.insert(f);
                        }
                    }
                    let cb_vec: Vec<FuncId> = cb_set.into_iter().collect();
                    if cb_vec.is_empty() && !ctx.call_has_body_callee(iid) {
                        bookkeeping_noop_calls.insert(iid);
                    } else {
                        insert_gap_callees(edges, iid, &cb_vec);
                        animate_to_calls.insert(iid, cb_vec);
                    }
                }
                RepeatChainStep::Bookkeeping => {
                    if !ctx.call_has_body_callee(iid) {
                        bookkeeping_noop_calls.insert(iid);
                    }
                }
            }
        }
    }

    index.lazy_creates = lazy_creates;
    index.lazy_pops = lazy_pops;
    index.lazy_pop_uses = lazy_pop_uses;
    index.synthetic_lazy_bridge_end = synthetic_lazy_bridge_end;
    index.view_create_calls = view_create_calls;
    index.animate_to_calls = animate_to_calls;
    index.declare_watch_calls = declare_watch_calls;
    index.render_closure_calls = render_closure_calls;
    index.foreach_update_calls = foreach_update_calls;
    index.param_sync_calls = param_sync_calls;
    index.sdk_super_ctor_calls = sdk_super_ctor_calls;
    index.bookkeeping_noop_calls = bookkeeping_noop_calls;
}
