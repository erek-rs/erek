//! Pass 1 of OpenHarmony [`ReactiveTaintIndex`] construction: wrapper, `@Provide`/`@Consume`,
//! `AppStorage`/`LocalStorage`, and `ObservedObject.GetRawObject` harvesting.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use erek_analysis::callgraph::reactive::{ChannelDomain, ReactiveWrapperKind};
use erek_analysis::dataflow::const_string_sym;
use erek_analysis::dataflow::ifds::CallGraphOracle;
use erek_ir::query::{CarrierPolicy, peel_closure_func_with_policy};
use erek_ir::{CallKind, ClassId, FuncId, InstId, Op, Sym, ValueDef, ValueId};
use erek_taint::platform::ReactiveTaintBuildCtx;
use erek_taint::reactive::{
    CONTEXT_ANY_SYM, ChannelHandleInfo, ChannelValueOperand, ChannelValueWrite,
    ContextProviderEdge, ContextProviderLink, HandlePropStore, ReactiveTaintIndex,
    WrapperCandidateSite, channel_sym, channel_sym_or_any, context_sym, scoped_param_sym,
};

use crate::reactive::arkui_v2::{ArkUiV2Scan, V2ContextPropSpec, scan_arkui_v2};
use crate::reactive::{OhosChannelDomains, PeeledVals};

use super::ohos_sdk::{
    is_observed_get_raw_object, is_plausible_view_this_recv, is_sdk_storage_ident,
    is_storage_bookkeeping_method_name, member_call_recv_and_name,
};
use super::reactive_props::associate_reactive_props_and_readers;
use super::storage::{LocalStoragePreScan, collect_local_storage_and_shadowing};

pub(super) struct HarvestedPass1 {
    pub(super) peeled: PeeledVals,
    pub(super) idx: ReactiveTaintIndex,
    pub(super) pre_scan: LocalStoragePreScan,
    pub(super) confirmed_channel_has_calls: HashSet<InstId>,
    pub(super) wrapper_sites: HashSet<InstId>,
    pub(super) wrapper_init_args: HashMap<InstId, ValueId>,
    pub(super) provide_calls: HashMap<InstId, ContextProviderLink>,
    pub(super) channel_read_calls: HashMap<InstId, Sym>,
    pub(super) channel_write_calls: HashMap<InstId, Vec<ChannelValueOperand>>,
    pub(super) confirmed_storage_writes: HashMap<InstId, ChannelDomain>,
    pub(super) confirmed_storage_reads: HashMap<InstId, ChannelDomain>,
    pub(super) channel_value_operands: Vec<ChannelValueWrite>,
    pub(super) providers_by_psym: BTreeMap<Sym, Vec<(InstId, ValueId)>>,
    pub(super) get_raw_object_calls: HashMap<InstId, ValueId>,
    pub(super) readable_wrapper_vals: HashMap<ValueId, Vec<Sym>>,
    pub(super) writable_wrapper_vals: HashMap<ValueId, Vec<Sym>>,
    pub(super) wrapper_val_sites: HashSet<ValueId>,
    pub(super) synched_two_way_inits: Vec<(InstId, ValueId)>,
    pub(super) synched_two_way_by_site: HashMap<InstId, ValueId>,
    pub(super) synched_two_way_val_map: HashMap<ValueId, (InstId, ValueId)>,
    pub(super) bookkeeping_noop_calls: HashSet<InstId>,
    pub(super) local_storage_new_calls: HashSet<InstId>,
    pub(super) local_storage_new_inits: HashMap<InstId, ValueId>,
    pub(super) wrapper_channel_read_cands: Vec<WrapperCandidateSite>,
    pub(super) consume_provider_links: Vec<ContextProviderEdge>,
    pub(super) val_handles: HashMap<ValueId, Vec<InstId>>,
    pub(super) handle_prop_stores: Vec<HandlePropStore>,
    pub(super) v2_context_props: Vec<V2ContextPropSpec>,
    pub(super) v2_param_props: Vec<(ClassId, InstId, Sym, Sym)>,
}

pub(super) fn build_ohos_reactive_taint(
    ctx: &ReactiveTaintBuildCtx<'_>,
    channels: OhosChannelDomains,
    v2_dom: ChannelDomain,
) -> ReactiveTaintIndex {
    match harvest_pass1(ctx, channels, v2_dom) {
        Ok(p1) => associate_reactive_props_and_readers(ctx, p1, channels, v2_dom),
        Err(early) => early,
    }
}

#[expect(
    clippy::result_large_err,
    reason = "early exit returns empty ReactiveTaintIndex on cold plain-JS path"
)]
fn harvest_pass1(
    ctx: &ReactiveTaintBuildCtx<'_>,
    channels: OhosChannelDomains,
    v2_dom: ChannelDomain,
) -> Result<HarvestedPass1, ReactiveTaintIndex> {
    let app_dom = channels.app_storage;
    let ls_dom = channels.local_storage;
    let module = ctx.module;
    let links = ctx.links;
    let static_lex_env = ctx.static_lex_env;
    let prop_idx = ctx.reactive_model;
    let oracle = ctx.oracle;
    let global_stores = ctx.global_stores;

    let peeled = PeeledVals::build(module);
    let mut idx = ReactiveTaintIndex::from_reactive_model_bridges(module, prop_idx);
    let owned_v2_scan;
    let v2_scan: &ArkUiV2Scan = match ctx
        .facts
        .and_then(|f| f.platform_ext::<ArkUiV2Scan>())
        .filter(|s| s.is_valid_for_module(module))
    {
        Some(cached) => cached.as_ref(),
        None => {
            owned_v2_scan = scan_arkui_v2(module, links, static_lex_env);
            &owned_v2_scan
        }
    };
    {
        let mut closure_work: std::collections::VecDeque<FuncId> =
            std::collections::VecDeque::new();
        for acc in &prop_idx.class_accessors {
            if !acc.is_static {
                for fn_id in [acc.getter, acc.setter].into_iter().flatten() {
                    if let Some(slot) = idx.func_class_sites.get_mut(fn_id.index())
                        && slot.is_none()
                    {
                        *slot = Some(acc.class_site);
                        closure_work.push_back(fn_id);
                    }
                }
            }
        }
        for (&(csite, _), fids) in &v2_scan.define_property_methods {
            for &mfid in fids {
                if let Some(slot) = idx.func_class_sites.get_mut(mfid.index())
                    && slot.is_none()
                {
                    *slot = Some(csite);
                    closure_work.push_back(mfid);
                }
            }
        }
        let mut ov_assigned_owner: std::collections::BTreeMap<FuncId, Option<InstId>> =
            std::collections::BTreeMap::new();
        for grp in &v2_scan.overflow_define_property_groups {
            if grp.is_saturated_carrier_group {
                continue;
            }
            let Some(first) = grp.inst_targets.first() else {
                continue;
            };
            let grp_single_cs = grp.inst_targets[1..]
                .iter()
                .all(|t| t.class_site == first.class_site)
                .then_some(first.class_site);
            for &fn_id in grp
                .getters
                .iter()
                .chain(grp.setters.iter())
                .chain(grp.methods.iter())
            {
                match ov_assigned_owner.entry(fn_id) {
                    std::collections::btree_map::Entry::Vacant(e) => {
                        e.insert(grp_single_cs);
                    }
                    std::collections::btree_map::Entry::Occupied(mut e) => {
                        if *e.get() != grp_single_cs {
                            e.insert(None);
                        }
                    }
                }
            }
        }
        for (fn_id, cs_opt) in ov_assigned_owner {
            if let Some(csite) = cs_opt
                && let Some(slot) = idx.func_class_sites.get_mut(fn_id.index())
                && slot.is_none()
            {
                *slot = Some(csite);
                closure_work.push_back(fn_id);
            }
        }
        if !v2_scan.proto_to_cls.is_empty() {
            for fd in &module.functions {
                for &b in &fd.blocks {
                    let Some(bb) = module.block(b) else { continue };
                    for &iid in &bb.insts {
                        let Some(inst) = module.inst(iid) else {
                            continue;
                        };
                        match &inst.op {
                            Op::DefineMethod {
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
                            } => {
                                let pobj = peeled.mov(*object);
                                if let Some(&csite) = v2_scan
                                    .proto_to_cls
                                    .get(object)
                                    .or_else(|| v2_scan.proto_to_cls.get(&pobj))
                                    && let Some(mfid) = peel_closure_func_with_policy(
                                        module,
                                        peeled.get(*mval),
                                        CarrierPolicy::METHOD_OR_CLOSURE,
                                    )
                                    && let Some(slot) = idx.func_class_sites.get_mut(mfid.index())
                                    && slot.is_none()
                                {
                                    *slot = Some(csite);
                                    closure_work.push_back(mfid);
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }
        }
        while let Some(enc_fid) = closure_work.pop_front() {
            let Some(csite) = idx.func_class_sites.get(enc_fid.index()).copied().flatten() else {
                continue;
            };
            let Some(fd) = module.func(enc_fid) else {
                continue;
            };
            for &b in &fd.blocks {
                let Some(bb) = module.block(b) else { continue };
                for &iid in &bb.insts {
                    let inner = match module.inst(iid).map(|i| &i.op) {
                        Some(Op::DefineFunc { body, .. }) => Some(*body),
                        Some(Op::AllocClosure { func }) => peel_closure_func_with_policy(
                            module,
                            peeled.get(*func),
                            CarrierPolicy::CALLABLE_NO_GENERATORS,
                        ),
                        _ => None,
                    };
                    if let Some(cfid) = inner
                        && let Some(slot) = idx.func_class_sites.get_mut(cfid.index())
                        && slot.is_none()
                    {
                        *slot = Some(csite);
                        closure_work.push_back(cfid);
                    }
                }
            }
        }
    }
    let mut confirmed_channel_has_calls: HashSet<InstId> = HashSet::new();
    let mut pre_scan = collect_local_storage_and_shadowing(
        module,
        links,
        static_lex_env,
        prop_idx,
        &idx.func_class_sites,
        global_stores,
    );

    let mut wrapper_sites: HashSet<InstId> = HashSet::new();
    let mut wrapper_init_args: HashMap<InstId, ValueId> = HashMap::new();
    let mut consume_calls: HashMap<InstId, Sym> = HashMap::new();
    let mut provide_calls: HashMap<InstId, ContextProviderLink> = HashMap::new();
    let mut channel_read_calls: HashMap<InstId, Sym> = HashMap::new();
    let mut channel_write_calls: HashMap<InstId, Vec<ChannelValueOperand>> = HashMap::new();
    let mut confirmed_storage_writes: HashMap<InstId, ChannelDomain> = HashMap::new();
    let mut confirmed_storage_reads: HashMap<InstId, ChannelDomain> = HashMap::new();
    let mut channel_value_operands: Vec<ChannelValueWrite> = Vec::new();
    let mut providers_by_psym: BTreeMap<Sym, Vec<(InstId, ValueId)>> = BTreeMap::new();
    let mut all_providers: Vec<(InstId, ValueId)> = Vec::new();
    let mut get_raw_object_calls: HashMap<InstId, ValueId> = HashMap::new();
    let mut readable_wrapper_vals: HashMap<ValueId, Vec<Sym>> = HashMap::new();
    let mut writable_wrapper_vals: HashMap<ValueId, Vec<Sym>> = HashMap::new();
    let mut wrapper_val_sites: HashSet<ValueId> = HashSet::new();
    let mut synched_two_way_inits: Vec<(InstId, ValueId)> = Vec::new();
    let mut synched_two_way_by_site: HashMap<InstId, ValueId> = HashMap::new();
    let mut synched_two_way_val_map: HashMap<ValueId, (InstId, ValueId)> = HashMap::new();
    let mut storage_handles: HashMap<InstId, ChannelHandleInfo> = HashMap::new();
    let mut uncertain_reactive_calls: Vec<InstId> = Vec::new();
    let mut uncertain_handle_vals: Vec<ValueId> = Vec::new();
    let mut bookkeeping_noop_calls: HashSet<InstId> = HashSet::new();
    let local_storage_new_calls = if pre_scan.local_storage_shadowed {
        HashSet::new()
    } else {
        std::mem::take(&mut pre_scan.local_storage_new_calls)
    };
    let local_storage_new_inits = if pre_scan.local_storage_shadowed {
        HashMap::new()
    } else {
        std::mem::take(&mut pre_scan.local_storage_new_inits)
    };
    for &new_iid in &local_storage_new_calls {
        if !local_storage_new_inits.contains_key(&new_iid) {
            bookkeeping_noop_calls.insert(new_iid);
        }
    }
    if !local_storage_new_inits.is_empty() {
        let mut sorted_inits: Vec<(InstId, ValueId)> = local_storage_new_inits
            .iter()
            .map(|(&i, &v)| (i, v))
            .collect();
        sorted_inits.sort_by_key(|&(i, _)| i);
        for (new_iid, init_v) in sorted_inits {
            let p_init = peeled.mov(init_v);
            if let Some(ValueDef::Inst(alloc_iid)) = module.value(p_init).map(|v| v.def)
                && matches!(
                    module.inst(alloc_iid).map(|i| &i.op),
                    Some(Op::AllocObject { .. })
                )
                && let Some(owner_f) = links.inst_func(module, alloc_iid)
                && let Some(ofd) = module.func(owner_f)
            {
                for &ob in &ofd.blocks {
                    let Some(obb) = module.block(ob) else {
                        continue;
                    };
                    for &oi in &obb.insts {
                        match module.inst(oi).map(|i| &i.op) {
                            Some(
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
                                },
                            ) if peeled.mov(*object) == p_init => {
                                channel_value_operands.push(ChannelValueWrite::new(
                                    channel_sym(ls_dom, *name),
                                    new_iid,
                                    *value,
                                ));
                            }
                            Some(
                                Op::StorePropDyn { object, key, value }
                                | Op::StoreOwnPropDyn {
                                    object, key, value, ..
                                },
                            ) if peeled.mov(*object) == p_init => {
                                let ssym = channel_sym_or_any(
                                    ls_dom,
                                    prop_idx.resolve_const_string_sym(module, *key),
                                );
                                channel_value_operands
                                    .push(ChannelValueWrite::new(ssym, new_iid, *value));
                            }
                            _ => {}
                        }
                    }
                }
            }
        }
    }

    let push_sym_uniq = |map: &mut HashMap<ValueId, Vec<Sym>>, v: ValueId, s: Sym| {
        let list = map.entry(v).or_default();
        if !list.contains(&s) {
            list.push(s);
        }
    };

    let view_hier_opt =
        if module.sym.get("initParam").is_some() || module.sym.get("updateParam").is_some() {
            Some(super::hierarchy::LocalViewHierarchy::build_for_pass1(
                ctx, v2_scan, &peeled,
            ))
        } else {
            None
        };
    let mut raw_v2_param_calls: Vec<(InstId, ValueId, ClassId, InstId, Sym)> = Vec::new();

    // Pass 1: Harvest wrapper constructors, `@Provide` / `@Consume`, `AppStorage` /
    // `LocalStorage`, `@Link` (`SynchedTwoWay`), V2 `@Param` (`initParam` / `updateParam`),
    // and `ObservedObject.GetRawObject`.
    let mut wrapper_channel_read_cands: Vec<WrapperCandidateSite> = Vec::new();
    for (fi, fd) in module.functions.iter().enumerate() {
        if fd.blocks.is_empty() {
            continue;
        }
        let fid = FuncId::new(fi as u32);
        let f_cid = links.func_class(fid).unwrap_or(fd.class_id);
        let is_view_fn = prop_idx.is_view_related_func(fid);

        for &b in &fd.blocks {
            let Some(bb) = module.block(b) else { continue };
            for &iid in &bb.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                match &inst.op {
                    Op::Call {
                        callee,
                        this,
                        args,
                        kind,
                    } => {
                        if let Some(wkind) = prop_idx.wrapper_kind(iid) {
                            match wkind {
                                ReactiveWrapperKind::ObservedLocal
                                | ReactiveWrapperKind::SynchedOneWay
                                | ReactiveWrapperKind::SynchedObjectLink => {
                                    wrapper_sites.insert(iid);
                                    if let Some(res) = inst.result {
                                        wrapper_val_sites.insert(res);
                                    }
                                    if let Some(&init_v) = args.first() {
                                        wrapper_init_args.insert(iid, init_v);
                                    }
                                }
                                ReactiveWrapperKind::SynchedTwoWay => {
                                    wrapper_sites.insert(iid);
                                    if let Some(res) = inst.result {
                                        wrapper_val_sites.insert(res);
                                    }
                                    if let Some(&init_v) = args.first() {
                                        wrapper_init_args.insert(iid, init_v);
                                        synched_two_way_inits.push((iid, init_v));
                                        synched_two_way_by_site.insert(iid, init_v);
                                        if let Some(res) = inst.result {
                                            synched_two_way_val_map.insert(res, (iid, init_v));
                                        }
                                    }
                                }
                                ReactiveWrapperKind::ContextConsume { alias } => {
                                    wrapper_sites.insert(iid);
                                    if let Some(res) = inst.result {
                                        wrapper_val_sites.insert(res);
                                    }
                                    let psym = context_sym(alias);
                                    consume_calls.insert(iid, psym);
                                    channel_read_calls.insert(iid, psym);
                                    wrapper_channel_read_cands.push(WrapperCandidateSite::new(
                                        fid,
                                        iid,
                                        inst.result,
                                    ));
                                    if let Some(res) = inst.result {
                                        push_sym_uniq(&mut readable_wrapper_vals, res, psym);
                                        push_sym_uniq(&mut writable_wrapper_vals, res, psym);
                                    }
                                }
                                ReactiveWrapperKind::ChannelBacked => {
                                    let r_and_n = member_call_recv_and_name(
                                        module,
                                        peeled.get(*callee),
                                        this.map(|t| peeled.get(t)),
                                    );
                                    if is_view_fn
                                        && let Some((recv_obj, "initializeConsume")) = r_and_n
                                        && is_plausible_view_this_recv(module, peeled.get(recv_obj))
                                    {
                                        wrapper_sites.insert(iid);
                                        if let Some(res) = inst.result {
                                            wrapper_val_sites.insert(res);
                                        }
                                        let alias_opt = args.first().and_then(|&a0| {
                                            if peeled.is_nullish(module, a0) {
                                                args.get(1).and_then(|&a1| {
                                                    prop_idx.resolve_const_string_sym(module, a1)
                                                })
                                            } else {
                                                prop_idx.resolve_const_string_sym(module, a0)
                                            }
                                        });
                                        let psym = alias_opt.map_or(CONTEXT_ANY_SYM, context_sym);
                                        consume_calls.insert(iid, psym);
                                        channel_read_calls.insert(iid, psym);
                                        wrapper_channel_read_cands.push(WrapperCandidateSite::new(
                                            fid,
                                            iid,
                                            inst.result,
                                        ));
                                        if let Some(res) = inst.result {
                                            push_sym_uniq(&mut readable_wrapper_vals, res, psym);
                                            push_sym_uniq(&mut writable_wrapper_vals, res, psym);
                                        }
                                    } else {
                                        let mname = r_and_n.map(|(_, n)| n);
                                        let (ch, is_confirmed_recv) = match r_and_n {
                                            Some((
                                                recv_obj,
                                                "createLocalStorageLink" | "createLocalStorageProp",
                                            )) => (
                                                ls_dom,
                                                !pre_scan.local_storage_shadowed
                                                    && is_view_fn
                                                    && is_plausible_view_this_recv(
                                                        module,
                                                        peeled.get(recv_obj),
                                                    ),
                                            ),
                                            Some((
                                                recv_obj,
                                                "createStorageLink" | "createStorageProp",
                                            )) => (
                                                app_dom,
                                                !pre_scan.app_storage_shadowed
                                                    && is_view_fn
                                                    && is_plausible_view_this_recv(
                                                        module,
                                                        peeled.get(recv_obj),
                                                    ),
                                            ),
                                            Some((recv_obj, _)) => match is_sdk_storage_ident(
                                                module,
                                                links,
                                                global_stores,
                                                f_cid,
                                                peeled.get(recv_obj),
                                            ) {
                                                Some("LocalStorage") => {
                                                    (ls_dom, !pre_scan.local_storage_shadowed)
                                                }
                                                Some("AppStorage") => {
                                                    (app_dom, !pre_scan.app_storage_shadowed)
                                                }
                                                _ if pre_scan.is_local_storage_instance_at(
                                                    oracle, recv_obj, iid,
                                                ) =>
                                                {
                                                    (ls_dom, true)
                                                }
                                                _ if pre_scan.may_be_local_storage_instance_at(
                                                    oracle, recv_obj, iid,
                                                ) =>
                                                {
                                                    (ls_dom, false)
                                                }
                                                _ => (app_dom, false),
                                            },
                                            None => (app_dom, false),
                                        };
                                        if is_confirmed_recv {
                                            wrapper_sites.insert(iid);
                                        } else {
                                            uncertain_reactive_calls.push(iid);
                                        }
                                        let is_two_way_link = matches!(
                                            mname,
                                            Some(
                                                "createStorageLink"
                                                    | "createLocalStorageLink"
                                                    | "link"
                                                    | "Link"
                                                    | "ref"
                                                    | "Ref"
                                                    | "setAndLink"
                                                    | "SetAndLink"
                                                    | "setAndRef"
                                                    | "SetAndRef"
                                            )
                                        );
                                        let has_default_arg = !matches!(
                                            mname,
                                            Some("link" | "Link" | "ref" | "Ref" | "prop" | "Prop")
                                        );
                                        let ssym = channel_sym_or_any(
                                            ch,
                                            args.first().and_then(|&kv| {
                                                prop_idx.resolve_const_string_sym(module, kv)
                                            }),
                                        );
                                        storage_handles.insert(
                                            iid,
                                            ChannelHandleInfo {
                                                channel_sym: ssym,
                                                is_two_way: is_two_way_link,
                                            },
                                        );
                                        channel_read_calls.insert(iid, ssym);
                                        wrapper_channel_read_cands.push(WrapperCandidateSite::new(
                                            fid,
                                            iid,
                                            inst.result,
                                        ));
                                        if has_default_arg && let Some(&init_v) = args.get(1) {
                                            wrapper_init_args.insert(iid, init_v);
                                            channel_write_calls
                                                .entry(iid)
                                                .or_default()
                                                .push(ChannelValueOperand::new(ssym, init_v));
                                            channel_value_operands
                                                .push(ChannelValueWrite::new(ssym, iid, init_v));
                                        }
                                        if let Some(res) = inst.result {
                                            if is_confirmed_recv {
                                                wrapper_val_sites.insert(res);
                                            } else {
                                                uncertain_handle_vals.push(res);
                                            }
                                            push_sym_uniq(&mut readable_wrapper_vals, res, ssym);
                                            if is_two_way_link {
                                                push_sym_uniq(
                                                    &mut writable_wrapper_vals,
                                                    res,
                                                    ssym,
                                                );
                                            }
                                        }
                                    }
                                }
                            }
                            continue;
                        }

                        if matches!(kind, CallKind::Direct | CallKind::Dynamic) {
                            if is_view_fn
                                && args.len() >= 2
                                && let Some((recv_obj, "addProvidedVar")) =
                                    member_call_recv_and_name(
                                        module,
                                        peeled.get(*callee),
                                        this.map(|t| peeled.get(t)),
                                    )
                                && is_plausible_view_this_recv(module, peeled.get(recv_obj))
                            {
                                let psym = prop_idx
                                    .resolve_const_string_sym(module, args[0])
                                    .map_or(CONTEXT_ANY_SYM, context_sym);
                                provide_calls.insert(iid, ContextProviderLink::new(psym, args[1]));
                                let p_arg = peeled.mov(args[1]);
                                if wrapper_val_sites.contains(&p_arg) {
                                    if let Some(ValueDef::Inst(wiid)) =
                                        module.value(p_arg).map(|v| v.def)
                                        && let Some(&init_v) = wrapper_init_args.get(&wiid)
                                    {
                                        channel_write_calls
                                            .entry(iid)
                                            .or_default()
                                            .push(ChannelValueOperand::new(psym, init_v));
                                        channel_value_operands
                                            .push(ChannelValueWrite::new(psym, wiid, init_v));
                                    }
                                    channel_write_calls
                                        .entry(iid)
                                        .or_default()
                                        .push(ChannelValueOperand::new(psym, args[1]));
                                } else {
                                    channel_write_calls
                                        .entry(iid)
                                        .or_default()
                                        .push(ChannelValueOperand::new(psym, args[1]));
                                    let is_backing_load = matches!(
                                        module.value(p_arg).and_then(|v| match v.def {
                                            ValueDef::Inst(li) => module.inst(li).map(|i| &i.op),
                                            _ => None,
                                        }),
                                        Some(Op::LoadProp { name, .. })
                                            if idx.backing_props.contains(name)
                                    );
                                    if !is_backing_load {
                                        channel_value_operands
                                            .push(ChannelValueWrite::new(psym, iid, args[1]));
                                    }
                                }
                                providers_by_psym
                                    .entry(psym)
                                    .or_default()
                                    .push((iid, args[1]));
                                all_providers.push((iid, args[1]));
                                continue;
                            }

                            if args.len() == 1
                                && is_observed_get_raw_object(
                                    module,
                                    links,
                                    global_stores,
                                    f_cid,
                                    peeled.get(*callee),
                                )
                            {
                                get_raw_object_calls.insert(iid, args[0]);
                                continue;
                            }

                            if let Some((recv_obj, mname)) = member_call_recv_and_name(
                                module,
                                peeled.get(*callee),
                                this.map(|t| peeled.get(t)),
                            ) {
                                let (recv_channel, is_confirmed_recv) = match is_sdk_storage_ident(
                                    module,
                                    links,
                                    global_stores,
                                    f_cid,
                                    peeled.get(recv_obj),
                                ) {
                                    Some("AppStorage") if !pre_scan.app_storage_shadowed => {
                                        (Some(app_dom), true)
                                    }
                                    Some("LocalStorage") if !pre_scan.local_storage_shadowed => {
                                        (Some(ls_dom), true)
                                    }
                                    _ if pre_scan
                                        .is_local_storage_instance_at(oracle, recv_obj, iid) =>
                                    {
                                        (Some(ls_dom), true)
                                    }
                                    _ if pre_scan.may_be_local_storage_instance_at(
                                        oracle, recv_obj, iid,
                                    ) =>
                                    {
                                        (Some(ls_dom), false)
                                    }
                                    _ => (None, false),
                                };
                                if let Some(ch) = recv_channel {
                                    if is_storage_bookkeeping_method_name(mname) {
                                        if is_confirmed_recv {
                                            bookkeeping_noop_calls.insert(iid);
                                            if matches!(
                                                mname,
                                                "has" | "Has" | "hasProp" | "HasProp"
                                            ) {
                                                confirmed_channel_has_calls.insert(iid);
                                            }
                                        }
                                    } else {
                                        match mname {
                                            "setOrCreate" | "SetOrCreate" | "set" | "Set" => {
                                                if args.len() >= 2 {
                                                    let ssym = channel_sym_or_any(
                                                        ch,
                                                        prop_idx.resolve_const_string_sym(
                                                            module, args[0],
                                                        ),
                                                    );
                                                    if is_confirmed_recv {
                                                        confirmed_storage_writes.insert(iid, ch);
                                                    } else {
                                                        uncertain_reactive_calls.push(iid);
                                                    }
                                                    channel_write_calls
                                                        .entry(iid)
                                                        .or_default()
                                                        .push(ChannelValueOperand::new(
                                                            ssym, args[1],
                                                        ));
                                                    channel_value_operands.push(
                                                        ChannelValueWrite::new(ssym, iid, args[1]),
                                                    );
                                                } else if is_confirmed_recv {
                                                    bookkeeping_noop_calls.insert(iid);
                                                }
                                            }
                                            "get" | "Get" => {
                                                if !args.is_empty() {
                                                    let ssym = channel_sym_or_any(
                                                        ch,
                                                        prop_idx.resolve_const_string_sym(
                                                            module, args[0],
                                                        ),
                                                    );
                                                    if is_confirmed_recv {
                                                        confirmed_storage_reads.insert(iid, ch);
                                                    } else {
                                                        uncertain_reactive_calls.push(iid);
                                                    }
                                                    channel_read_calls.insert(iid, ssym);
                                                } else if is_confirmed_recv {
                                                    bookkeeping_noop_calls.insert(iid);
                                                }
                                            }
                                            "link" | "Link" | "ref" | "Ref" | "prop" | "Prop"
                                            | "setAndLink" | "SetAndLink" | "setAndRef"
                                            | "SetAndRef" | "setAndProp" | "SetAndProp" => {
                                                if !args.is_empty() {
                                                    let is_two_way = matches!(
                                                        mname,
                                                        "link"
                                                            | "Link"
                                                            | "ref"
                                                            | "Ref"
                                                            | "setAndLink"
                                                            | "SetAndLink"
                                                            | "setAndRef"
                                                            | "SetAndRef"
                                                    );
                                                    let ssym = channel_sym_or_any(
                                                        ch,
                                                        prop_idx.resolve_const_string_sym(
                                                            module, args[0],
                                                        ),
                                                    );
                                                    if is_confirmed_recv {
                                                        wrapper_sites.insert(iid);
                                                    } else {
                                                        uncertain_reactive_calls.push(iid);
                                                    }
                                                    storage_handles.insert(
                                                        iid,
                                                        ChannelHandleInfo {
                                                            channel_sym: ssym,
                                                            is_two_way,
                                                        },
                                                    );
                                                    channel_read_calls.insert(iid, ssym);
                                                    wrapper_channel_read_cands.push(
                                                        WrapperCandidateSite::new(
                                                            fid,
                                                            iid,
                                                            inst.result,
                                                        ),
                                                    );
                                                    if matches!(
                                                        mname,
                                                        "setAndLink"
                                                            | "SetAndLink"
                                                            | "setAndRef"
                                                            | "SetAndRef"
                                                            | "setAndProp"
                                                            | "SetAndProp"
                                                    ) && let Some(&init_v) = args.get(1)
                                                    {
                                                        wrapper_init_args.insert(iid, init_v);
                                                        channel_write_calls
                                                            .entry(iid)
                                                            .or_default()
                                                            .push(ChannelValueOperand::new(
                                                                ssym, init_v,
                                                            ));
                                                        channel_value_operands.push(
                                                            ChannelValueWrite::new(
                                                                ssym, iid, init_v,
                                                            ),
                                                        );
                                                    }
                                                    if let Some(res) = inst.result {
                                                        if is_confirmed_recv {
                                                            wrapper_val_sites.insert(res);
                                                        } else {
                                                            uncertain_handle_vals.push(res);
                                                        }
                                                        push_sym_uniq(
                                                            &mut readable_wrapper_vals,
                                                            res,
                                                            ssym,
                                                        );
                                                        if is_two_way {
                                                            push_sym_uniq(
                                                                &mut writable_wrapper_vals,
                                                                res,
                                                                ssym,
                                                            );
                                                        }
                                                    }
                                                } else if is_confirmed_recv {
                                                    bookkeeping_noop_calls.insert(iid);
                                                }
                                            }
                                            _ => {}
                                        }
                                    }
                                } else if matches!(mname, "initParam" | "updateParam")
                                    && args.len() >= 2
                                    && Some(fid) != ctx.harness_func
                                    && let Some(view_hier) = &view_hier_opt
                                    && let Some(method_sym) = module.sym.get(mname)
                                    && !ctx.callgraph.callees_of_call_at(iid).iter().any(|&c| {
                                        module.func(c).is_some_and(|cfd| {
                                            !cfd.is_external && !cfd.blocks.is_empty()
                                        })
                                    })
                                {
                                    let info = oracle.site_info_at(recv_obj, iid);
                                    if !info.sites.is_empty() && !info.has_unknown {
                                        let mut targets: BTreeSet<(ClassId, InstId)> =
                                            BTreeSet::new();
                                        let all_child_views = info.sites.iter().all(|s| {
                                            let Some(Op::Call {
                                                callee: new_cal,
                                                kind: CallKind::New,
                                                ..
                                            }) = module.inst(s).map(|i| &i.op)
                                            else {
                                                return false;
                                            };
                                            let pnew_cal = peeled.mov(*new_cal);
                                            if view_hier.may_unknown_cls.contains(new_cal)
                                                || view_hier.may_unknown_cls.contains(&pnew_cal)
                                                || view_hier.saturated_val_cls.contains(new_cal)
                                                || view_hier.saturated_val_cls.contains(&pnew_cal)
                                                || oracle.site_info_at(*new_cal, s).has_unknown
                                            {
                                                return false;
                                            }
                                            let cals = ctx.callgraph.callees_of_call_at(s);
                                            !cals.is_empty()
                                                && cals.iter().all(|&ctor_fid| {
                                                    let Some(&cs) =
                                                        view_hier.ctor_to_class_site.get(&ctor_fid)
                                                    else {
                                                        return false;
                                                    };
                                                    if !view_hier.is_view_class_site(cs)
                                                        || view_hier
                                                            .is_method_overridden_in_hierarchy(
                                                                cs, method_sym,
                                                            )
                                                    {
                                                        return false;
                                                    }
                                                    let child_cid = links
                                                        .func_class(ctor_fid)
                                                        .unwrap_or_else(|| {
                                                            module
                                                                .func(ctor_fid)
                                                                .map_or(fd.class_id, |cfd| {
                                                                    cfd.class_id
                                                                })
                                                        });
                                                    targets.insert((child_cid, cs));
                                                    true
                                                })
                                        });
                                        if all_child_views
                                            && let Some(prop_sym) =
                                                const_string_sym(module, args[0]).or_else(|| {
                                                    prop_idx
                                                        .resolve_const_string_sym(module, args[0])
                                                })
                                        {
                                            for (child_cid, cs) in targets {
                                                raw_v2_param_calls
                                                    .push((iid, args[1], child_cid, cs, prop_sym));
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    Op::StoreProp { name, value, .. }
                    | Op::StoreOwnPropName { name, value, .. } => {
                        let pv = peeled.mov(*value);
                        if wrapper_val_sites.contains(&pv) {
                            idx.backing_props.insert(*name);
                        }
                    }
                    Op::CallStatic { .. } | Op::CallVirt { .. }
                        if !pre_scan.app_storage_shadowed =>
                    {
                        if let Some((mname, s_args)) =
                            crate::reactive::storage::classify_static_app_storage_call(
                                module, &inst.op,
                            )
                        {
                            if is_storage_bookkeeping_method_name(mname) {
                                bookkeeping_noop_calls.insert(iid);
                                if matches!(mname, "has" | "Has" | "hasProp" | "HasProp") {
                                    confirmed_channel_has_calls.insert(iid);
                                }
                            } else {
                                match mname {
                                    "setOrCreate" | "SetOrCreate" | "set" | "Set" => {
                                        if s_args.len() >= 2 {
                                            let key_sym = const_string_sym(module, s_args[0])
                                                .or_else(|| {
                                                    prop_idx
                                                        .resolve_const_string_sym(module, s_args[0])
                                                });
                                            let ssym = channel_sym_or_any(app_dom, key_sym);
                                            confirmed_storage_writes.insert(iid, app_dom);
                                            channel_write_calls
                                                .entry(iid)
                                                .or_default()
                                                .push(ChannelValueOperand::new(ssym, s_args[1]));
                                            channel_value_operands
                                                .push(ChannelValueWrite::new(ssym, iid, s_args[1]));
                                        } else {
                                            bookkeeping_noop_calls.insert(iid);
                                        }
                                    }
                                    "get" | "Get" => {
                                        if !s_args.is_empty() {
                                            let key_sym = const_string_sym(module, s_args[0])
                                                .or_else(|| {
                                                    prop_idx
                                                        .resolve_const_string_sym(module, s_args[0])
                                                });
                                            let ssym = channel_sym_or_any(app_dom, key_sym);
                                            confirmed_storage_reads.insert(iid, app_dom);
                                            channel_read_calls.insert(iid, ssym);
                                        } else {
                                            bookkeeping_noop_calls.insert(iid);
                                        }
                                    }
                                    "link" | "Link" | "ref" | "Ref" | "prop" | "Prop"
                                    | "setAndLink" | "SetAndLink" | "setAndRef" | "SetAndRef"
                                    | "setAndProp" | "SetAndProp" => {
                                        if !s_args.is_empty() {
                                            let is_two_way = matches!(
                                                mname,
                                                "link"
                                                    | "Link"
                                                    | "ref"
                                                    | "Ref"
                                                    | "setAndLink"
                                                    | "SetAndLink"
                                                    | "setAndRef"
                                                    | "SetAndRef"
                                            );
                                            let key_sym = const_string_sym(module, s_args[0])
                                                .or_else(|| {
                                                    prop_idx
                                                        .resolve_const_string_sym(module, s_args[0])
                                                });
                                            let ssym = channel_sym_or_any(app_dom, key_sym);
                                            wrapper_sites.insert(iid);
                                            storage_handles.insert(
                                                iid,
                                                ChannelHandleInfo {
                                                    channel_sym: ssym,
                                                    is_two_way,
                                                },
                                            );
                                            channel_read_calls.insert(iid, ssym);
                                            wrapper_channel_read_cands.push(
                                                WrapperCandidateSite::new(fid, iid, inst.result),
                                            );
                                            if matches!(
                                                mname,
                                                "setAndLink"
                                                    | "SetAndLink"
                                                    | "setAndRef"
                                                    | "SetAndRef"
                                                    | "setAndProp"
                                                    | "SetAndProp"
                                            ) && let Some(&init_v) = s_args.get(1)
                                            {
                                                wrapper_init_args.insert(iid, init_v);
                                                channel_write_calls
                                                    .entry(iid)
                                                    .or_default()
                                                    .push(ChannelValueOperand::new(ssym, init_v));
                                                channel_value_operands.push(
                                                    ChannelValueWrite::new(ssym, iid, init_v),
                                                );
                                            }
                                            if let Some(res) = inst.result {
                                                wrapper_val_sites.insert(res);
                                                push_sym_uniq(
                                                    &mut readable_wrapper_vals,
                                                    res,
                                                    ssym,
                                                );
                                                if is_two_way {
                                                    push_sym_uniq(
                                                        &mut writable_wrapper_vals,
                                                        res,
                                                        ssym,
                                                    );
                                                }
                                            }
                                        } else {
                                            bookkeeping_noop_calls.insert(iid);
                                        }
                                    }
                                    _ => {}
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    for (&iid, &arg_v) in &v2_scan.ui_utils_identity_calls {
        get_raw_object_calls.insert(iid, arg_v);
    }
    for (&iid, &cls_v) in &v2_scan.tslib_class_decorate_2arg_calls {
        get_raw_object_calls.insert(iid, cls_v);
    }
    let def_prop_acc_by_inst = v2_scan.index_define_property_accessors_by_inst();
    for &iid in &v2_scan.decorator_bookkeeping_calls {
        let export_bookkeeping = !v2_scan.non_generic_define_property_calls.contains(&iid)
            || v2_scan.any_define_property_accessor_at(&def_prop_acc_by_inst, iid, |acc| {
                !acc.is_static
                    && prop_idx.is_sealed_accessor_attach(iid)
                    && !prop_idx.may_override_inst_member(acc.class_site, acc.prop)
                    && prop_idx
                        .bridges_by_class_prop
                        .get(&(acc.class_site, acc.prop))
                        .is_some_and(|b| {
                            acc.getter.is_none_or(|g| g == b.getter)
                                && acc.setter.is_none_or(|s| b.setter == Some(s))
                        })
            });
        if export_bookkeeping {
            bookkeeping_noop_calls.insert(iid);
        }
    }
    for &iid in &v2_scan.v2_synthetic_monitor_calls {
        bookkeeping_noop_calls.insert(iid);
    }
    for &iid in v2_scan.v2_store_aux_calls.keys() {
        bookkeeping_noop_calls.insert(iid);
    }
    if !pre_scan.app_storage_v2_shadowed {
        for (&iid, spec) in &v2_scan.v2_store_connects {
            if crate::reactive::arkui_v2::is_generic_param_wrapper_connect(module, iid, spec) {
                continue;
            }
            let ssym = channel_sym_or_any(v2_dom, spec.key);
            confirmed_storage_reads.insert(iid, v2_dom);
            channel_read_calls.insert(iid, ssym);
            let mut creator_fids: Vec<FuncId> = Vec::new();
            if let Some(cv) = spec.default_creator_val {
                for f in erek_taint::gap::resolve_callback_funcs(module, oracle, cv, iid) {
                    if !creator_fids.contains(&f) {
                        creator_fids.push(f);
                    }
                }
                if let Some(f) =
                    peel_closure_func_with_policy(module, cv, CarrierPolicy::CALLABLE_NO_GENERATORS)
                    && !creator_fids.contains(&f)
                {
                    creator_fids.push(f);
                }
            }
            for cfid in creator_fids {
                if let Some(cfd) = module.func(cfid) {
                    for &cb in &cfd.blocks {
                        let Some(cbb) = module.block(cb) else {
                            continue;
                        };
                        for &ciid in &cbb.insts {
                            if let Some(Op::Return { value: Some(rv) }) =
                                module.inst(ciid).map(|i| &i.op)
                            {
                                channel_value_operands
                                    .push(ChannelValueWrite::new(ssym, ciid, *rv));
                            }
                        }
                    }
                }
            }
        }
        for (&iid, &(_seed_fid, key_opt, seed_val)) in &v2_scan.v2_synthetic_store_seeds {
            let ssym = channel_sym_or_any(v2_dom, key_opt);
            confirmed_storage_writes.insert(iid, v2_dom);
            channel_write_calls
                .entry(iid)
                .or_default()
                .push(ChannelValueOperand::new(ssym, seed_val));
            channel_value_operands.push(ChannelValueWrite::new(ssym, iid, seed_val));
        }
    }

    let mut v2_param_props: Vec<(ClassId, InstId, Sym, Sym)> = Vec::new();
    if !raw_v2_param_calls.is_empty() {
        let mut unique_cs_props: BTreeSet<(InstId, Sym)> = BTreeSet::new();
        for &(_, _, _, cs, prop_sym) in &raw_v2_param_calls {
            unique_cs_props.insert((cs, prop_sym));
        }
        let mut cs_prop_to_psym: BTreeMap<(InstId, Sym), Sym> = BTreeMap::new();
        for (seq, key) in unique_cs_props.into_iter().enumerate() {
            let seq_u32 = u32::try_from(seq).unwrap_or(u32::MAX);
            let psym = scoped_param_sym(seq_u32);
            cs_prop_to_psym.insert(key, psym);
        }
        let mut param_prop_set: BTreeSet<(ClassId, InstId, Sym, Sym)> = BTreeSet::new();
        for (iid, val_arg, child_cid, cs, prop_sym) in raw_v2_param_calls {
            let Some(&psym) = cs_prop_to_psym.get(&(cs, prop_sym)) else {
                continue;
            };
            let writes = channel_write_calls.entry(iid).or_default();
            let op_entry = ChannelValueOperand::new(psym, val_arg);
            if !writes.contains(&op_entry) {
                writes.push(op_entry);
            }
            channel_value_operands.push(ChannelValueWrite::new(psym, iid, val_arg));
            param_prop_set.insert((child_cid, cs, prop_sym, psym));
        }
        v2_param_props.extend(param_prop_set);
    }

    // Fast exit for plain non-ArkUI modules.
    if idx.bridged_peers.is_empty()
        && wrapper_sites.is_empty()
        && provide_calls.is_empty()
        && channel_read_calls.is_empty()
        && channel_write_calls.is_empty()
        && get_raw_object_calls.is_empty()
        && storage_handles.is_empty()
        && local_storage_new_calls.is_empty()
        && bookkeeping_noop_calls.is_empty()
        && v2_scan.v2_context_props.is_empty()
        && v2_scan.repeat_steps.is_empty()
        && v2_param_props.is_empty()
    {
        idx.wrapper_sites = wrapper_sites;
        idx.wrapper_val_sites = wrapper_val_sites;
        return Err(idx);
    }

    let mut consume_provider_links: Vec<ContextProviderEdge> = Vec::new();
    let dyn_providers = providers_by_psym
        .get(&CONTEXT_ANY_SYM)
        .map_or(&[][..], Vec::as_slice);
    for (&cons_iid, &psym) in &consume_calls {
        if psym == CONTEXT_ANY_SYM {
            for &(prov_iid, prov_val) in &all_providers {
                consume_provider_links.push(ContextProviderEdge::new(cons_iid, prov_iid, prov_val));
            }
        } else {
            if let Some(provs) = providers_by_psym.get(&psym) {
                for &(prov_iid, prov_val) in provs {
                    consume_provider_links
                        .push(ContextProviderEdge::new(cons_iid, prov_iid, prov_val));
                }
            }
            for &(prov_iid, prov_val) in dyn_providers {
                consume_provider_links.push(ContextProviderEdge::new(cons_iid, prov_iid, prov_val));
            }
        }
    }
    consume_provider_links.sort();
    consume_provider_links.dedup();

    idx.channel_handles = storage_handles;
    for &iid in &uncertain_reactive_calls {
        idx.mark_uncertain_reactive_call(iid);
    }
    for &v in &uncertain_handle_vals {
        idx.mark_uncertain_handle_carrier(v);
    }
    let (val_handles, handle_prop_stores) =
        idx.propagate_channel_handle_vals(module, links, static_lex_env);
    for &v in &uncertain_handle_vals {
        idx.mark_uncertain_handle_carrier(v);
    }

    Ok(HarvestedPass1 {
        peeled,
        idx,
        pre_scan,
        confirmed_channel_has_calls,
        wrapper_sites,
        wrapper_init_args,
        provide_calls,
        channel_read_calls,
        channel_write_calls,
        confirmed_storage_writes,
        confirmed_storage_reads,
        channel_value_operands,
        providers_by_psym,
        get_raw_object_calls,
        readable_wrapper_vals,
        writable_wrapper_vals,
        wrapper_val_sites,
        synched_two_way_inits,
        synched_two_way_by_site,
        synched_two_way_val_map,
        bookkeeping_noop_calls,
        local_storage_new_calls,
        local_storage_new_inits,
        wrapper_channel_read_cands,
        consume_provider_links,
        val_handles,
        handle_prop_stores,
        v2_context_props: v2_scan.v2_context_props.clone(),
        v2_param_props,
    })
}

#[cfg(test)]
mod tests {
    use erek_ir::consts::Const;
    use erek_ir::function::{Block, FunctionData, Inst, Value};
    use erek_ir::id::BlockId;
    use erek_ir::module::{ClassData, FuncRole, FunctionKind, Module};
    use erek_ir::op::{DefineClassData, EnvBase};
    use erek_ir::ty::Ty;
    use erek_ir::verify_module;
    use erek_taint::{SinkSpec, SourceSpec, TaintConfig, run_taint};

    use crate::taint::attach_ohos_model;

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

    fn load_str(m: &mut Module, b: BlockId, s: &str) -> ValueId {
        let sym = m.sym.intern(s);
        let cid = m.consts.push(Const::String(sym));
        emit_val(m, b, Op::LoadConst(cid))
    }

    fn alloc_closure(m: &mut Module, b: BlockId, body: FuncId) -> ValueId {
        let df = emit_val(
            m,
            b,
            Op::DefineFunc {
                body,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
        );
        emit_val(m, b, Op::AllocClosure { func: df })
    }

    #[test]
    fn taint_excludes_generator_storage_creators_and_retains_valid_closure_creators() {
        let mut m = Module::new();
        let g = m.sym.intern("_GLOBAL");
        m.classes.push(ClassData::new(g, g));
        let cid = ClassId::new(0);

        let (ctor, b_ctor) = add_fn(&mut m, cid, "StoreModel", FunctionKind::Constructor, 3);
        emit_void(&mut m, b_ctor, Op::Return { value: None });

        // Generator creator returning `secret_source()`
        let (f_gen, b_gen) = add_fn(&mut m, cid, "genCreator", FunctionKind::Generator, 3);
        let s_src = m.sym.intern("secret_source");
        let src_g = emit_val(
            &mut m,
            b_gen,
            Op::TryGetGlobal {
                name: s_src,
                default: None,
            },
        );
        let secret_v = emit_val(
            &mut m,
            b_gen,
            Op::Call {
                callee: src_g,
                this: None,
                args: Vec::new(),
                kind: CallKind::Direct,
            },
        );
        emit_void(
            &mut m,
            b_gen,
            Op::Return {
                value: Some(secret_v),
            },
        );

        // Valid closure creator returning `secret_source()`
        let (f_valid, b_valid) = add_fn(&mut m, cid, "validCreator", FunctionKind::Function, 3);
        let src_v2 = emit_val(
            &mut m,
            b_valid,
            Op::TryGetGlobal {
                name: s_src,
                default: None,
            },
        );
        let valid_secret = emit_val(
            &mut m,
            b_valid,
            Op::Call {
                callee: src_v2,
                this: None,
                args: Vec::new(),
                kind: CallKind::Direct,
            },
        );
        emit_void(
            &mut m,
            b_valid,
            Op::Return {
                value: Some(valid_secret),
            },
        );

        let (_, b_main) = add_fn(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
        let c_ns = m.consts.push(Const::Int32(0));
        let members = m.consts.push_array(vec![c_ns]);
        let cls_val = emit_val(
            &mut m,
            b_main,
            Op::DefineClass(Box::new(DefineClassData {
                ctor,
                heritage: None,
                members,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );

        let cl_gen = alloc_closure(&mut m, b_main, f_gen);
        let gen_obj = emit_val(&mut m, b_main, Op::CreateGenerator { func: cl_gen });
        let valid_cl = alloc_closure(&mut m, b_main, f_valid);

        let s_asv2 = m.sym.intern("AppStorageV2");
        let asv2 = emit_val(
            &mut m,
            b_main,
            Op::TryGetGlobal {
                name: s_asv2,
                default: None,
            },
        );
        let s_connect = m.sym.intern("connect");
        let connect_fn = emit_val(
            &mut m,
            b_main,
            Op::LoadProp {
                object: asv2,
                name: s_connect,
            },
        );

        // Generator object passed as creator on `"genKey"` must NOT seed `"genKey"`.
        let k_gen1 = load_str(&mut m, b_main, "genKey");
        let _ = emit_val(
            &mut m,
            b_main,
            Op::Call {
                callee: connect_fn,
                this: Some(asv2),
                args: vec![cls_val, k_gen1, gen_obj],
                kind: CallKind::Direct,
            },
        );
        let k_gen2 = load_str(&mut m, b_main, "genKey");
        let read_gen = emit_val(
            &mut m,
            b_main,
            Op::Call {
                callee: connect_fn,
                this: Some(asv2),
                args: vec![cls_val, k_gen2],
                kind: CallKind::Direct,
            },
        );
        let s_sink_gen = m.sym.intern("sink_gen");
        let sink_gen_fn = emit_val(
            &mut m,
            b_main,
            Op::TryGetGlobal {
                name: s_sink_gen,
                default: None,
            },
        );
        let _ = emit_val(
            &mut m,
            b_main,
            Op::Call {
                callee: sink_gen_fn,
                this: None,
                args: vec![read_gen],
                kind: CallKind::Direct,
            },
        );

        // Valid closure creator on `"validKey"` MUST seed `"validKey"`.
        let k_val1 = load_str(&mut m, b_main, "validKey");
        let _ = emit_val(
            &mut m,
            b_main,
            Op::Call {
                callee: connect_fn,
                this: Some(asv2),
                args: vec![cls_val, k_val1, valid_cl],
                kind: CallKind::Direct,
            },
        );
        let k_val2 = load_str(&mut m, b_main, "validKey");
        let read_val = emit_val(
            &mut m,
            b_main,
            Op::Call {
                callee: connect_fn,
                this: Some(asv2),
                args: vec![cls_val, k_val2],
                kind: CallKind::Direct,
            },
        );
        let s_sink_val = m.sym.intern("sink_valid");
        let sink_val_fn = emit_val(
            &mut m,
            b_main,
            Op::TryGetGlobal {
                name: s_sink_val,
                default: None,
            },
        );
        let _ = emit_val(
            &mut m,
            b_main,
            Op::Call {
                callee: sink_val_fn,
                this: None,
                args: vec![read_val],
                kind: CallKind::Direct,
            },
        );

        emit_void(&mut m, b_main, Op::Return { value: None });
        assert!(verify_module(&m).is_ok());

        let mut cfg = TaintConfig {
            sources: vec![SourceSpec::CallReturn {
                name: "secret_source".to_owned(),
            }],
            sinks: vec![
                SinkSpec::Call {
                    name: "sink_gen".to_owned(),
                },
                SinkSpec::Call {
                    name: "sink_valid".to_owned(),
                },
            ],
            builtin_summaries: false,
            ..TaintConfig::default()
        };
        attach_ohos_model(&mut cfg);
        let report = run_taint(&m, &cfg);

        assert!(
            !report.hits.iter().any(|h| h.sink.contains("sink_gen")),
            "generator object passed as storage defaultCreator must never seed channel taint"
        );
        assert!(
            report.hits.iter().any(|h| h.sink.contains("sink_valid")),
            "valid AllocClosure defaultCreator must seed channel taint"
        );
    }

    #[test]
    fn deep_literal_buffer_ref_and_object_literal_view_methods_propagate_taint() {
        use erek_ir::consts::{LitMethodKind, ObjectEntry};

        let mut m = Module::new();
        let g = m.sym.intern("_GLOBAL");
        m.classes.push(ClassData::new(g, g));
        let cid = ClassId::new(0);

        let s_src = m.sym.intern("secret_source");
        let s_sink_deep = m.sym.intern("sink_deep");
        let s_sink_obj = m.sym.intern("sink_obj");
        let s_sink_static = m.sym.intern("sink_static");
        let s_declare_watch = m.sym.intern("declareWatch");
        let s_initial_render = m.sym.intern("initialRender");
        let s_render_deep = m.sym.intern("renderDeep");
        let s_render_obj = m.sym.intern("renderObj");

        let add_js_fn =
            |m: &mut Module, cid: ClassId, name: &str, kind: FunctionKind, params: u16| {
                let (fid, bid) = add_fn(m, cid, name, kind, params);
                m.functions[fid.index()].modifiers =
                    erek_ir::Modifiers::PUBLIC.union(erek_ir::Modifiers::STATIC);
                (fid, bid)
            };

        // 1) `DeepView` (`DefineSendableClass` extending `ViewV2`) with trailing
        //    `nonStaticNum = 2` + sendable layout array.
        let (ctor_deep, b_cd) = add_js_fn(&mut m, cid, "DeepView", FunctionKind::Constructor, 3);
        emit_void(&mut m, b_cd, Op::Return { value: None });

        let (f_render_a, b_ra) = add_js_fn(&mut m, cid, "initialRender", FunctionKind::Function, 3);
        let p_ra_this = m.functions[f_render_a.index()].params[2];
        let v_src_a = emit_val(
            &mut m,
            b_ra,
            Op::TryGetGlobal {
                name: s_src,
                default: None,
            },
        );
        let v_sec_a = emit_val(
            &mut m,
            b_ra,
            Op::Call {
                callee: v_src_a,
                this: None,
                args: Vec::new(),
                kind: CallKind::Direct,
            },
        );
        let v_dw_a = emit_val(
            &mut m,
            b_ra,
            Op::LoadProp {
                object: p_ra_this,
                name: s_declare_watch,
            },
        );
        let v_cb_deep = emit_val(
            &mut m,
            b_ra,
            Op::LoadProp {
                object: p_ra_this,
                name: s_render_deep,
            },
        );
        let _ = emit_val(
            &mut m,
            b_ra,
            Op::Call {
                callee: v_dw_a,
                this: Some(p_ra_this),
                args: vec![v_sec_a, v_cb_deep],
                kind: CallKind::Direct,
            },
        );
        emit_void(&mut m, b_ra, Op::Return { value: None });

        let (f_leaf_a, b_la) = add_js_fn(&mut m, cid, "renderDeep", FunctionKind::Function, 4);
        let p_la_item = m.functions[f_leaf_a.index()].params[3];
        let v_sink_deep_fn = emit_val(
            &mut m,
            b_la,
            Op::TryGetGlobal {
                name: s_sink_deep,
                default: None,
            },
        );
        let _ = emit_val(
            &mut m,
            b_la,
            Op::Call {
                callee: v_sink_deep_fn,
                this: None,
                args: vec![p_la_item],
                kind: CallKind::Direct,
            },
        );
        emit_void(&mut m, b_la, Op::Return { value: None });

        // Static method with the same name (`pair_index = 2 >= nonStaticNum = 2`) must NOT be
        // registered as an instance method target on `this.renderDeep`.
        let (f_static_a, b_sa) =
            add_js_fn(&mut m, cid, "renderDeepStatic", FunctionKind::Function, 4);
        let p_sa_item = m.functions[f_static_a.index()].params[3];
        let v_sink_st_fn = emit_val(
            &mut m,
            b_sa,
            Op::TryGetGlobal {
                name: s_sink_static,
                default: None,
            },
        );
        let _ = emit_val(
            &mut m,
            b_sa,
            Op::Call {
                callee: v_sink_st_fn,
                this: None,
                args: vec![p_sa_item],
                kind: CallKind::Direct,
            },
        );
        emit_void(&mut m, b_sa, Op::Return { value: None });

        let c_k_ir = m.consts.push(Const::String(s_initial_render));
        let c_m_ra = m.consts.push(Const::MethodRef {
            func: f_render_a,
            kind: LitMethodKind::Method,
        });
        let c_aff0 = m.consts.push(Const::MethodAffiliate(0));
        let c_aff1 = m.consts.push(Const::MethodAffiliate(1));
        let c_k_rd = m.consts.push(Const::String(s_render_deep));
        let c_m_la = m.consts.push(Const::MethodRef {
            func: f_leaf_a,
            kind: LitMethodKind::Method,
        });
        let c_m_sa = m.consts.push(Const::MethodRef {
            func: f_static_a,
            kind: LitMethodKind::Method,
        });
        let c_ns = m.consts.push(Const::Int32(2));
        let c_layout = m.consts.push_array(vec![c_k_rd, c_ns]);

        let members_deep = m.consts.push_array(vec![
            c_k_ir, c_m_ra, c_aff0, c_k_rd, c_m_la, c_aff1, c_k_rd, c_m_sa, c_aff1, c_ns, c_layout,
        ]);

        // 2) `ObjView` (`DefineClass` extending `ViewV2`) backed by `Const::ObjectLiteral`.
        let (ctor_obj, b_co) = add_js_fn(&mut m, cid, "ObjView", FunctionKind::Constructor, 3);
        emit_void(&mut m, b_co, Op::Return { value: None });

        let (f_render_b, b_rb) =
            add_js_fn(&mut m, cid, "initialRenderObj", FunctionKind::Function, 3);
        let p_rb_this = m.functions[f_render_b.index()].params[2];
        let v_src_b = emit_val(
            &mut m,
            b_rb,
            Op::TryGetGlobal {
                name: s_src,
                default: None,
            },
        );
        let v_sec_b = emit_val(
            &mut m,
            b_rb,
            Op::Call {
                callee: v_src_b,
                this: None,
                args: Vec::new(),
                kind: CallKind::Direct,
            },
        );
        let v_dw_b = emit_val(
            &mut m,
            b_rb,
            Op::LoadProp {
                object: p_rb_this,
                name: s_declare_watch,
            },
        );
        let v_cb_obj = emit_val(
            &mut m,
            b_rb,
            Op::LoadProp {
                object: p_rb_this,
                name: s_render_obj,
            },
        );
        let _ = emit_val(
            &mut m,
            b_rb,
            Op::Call {
                callee: v_dw_b,
                this: Some(p_rb_this),
                args: vec![v_sec_b, v_cb_obj],
                kind: CallKind::Direct,
            },
        );
        emit_void(&mut m, b_rb, Op::Return { value: None });

        let (f_leaf_b, b_lb) = add_js_fn(&mut m, cid, "renderObj", FunctionKind::Function, 4);
        let p_lb_item = m.functions[f_leaf_b.index()].params[3];
        let v_sink_obj_fn = emit_val(
            &mut m,
            b_lb,
            Op::TryGetGlobal {
                name: s_sink_obj,
                default: None,
            },
        );
        let _ = emit_val(
            &mut m,
            b_lb,
            Op::Call {
                callee: v_sink_obj_fn,
                this: None,
                args: vec![p_lb_item],
                kind: CallKind::Direct,
            },
        );
        emit_void(&mut m, b_lb, Op::Return { value: None });

        let c_m_rb = m.consts.push(Const::MethodRef {
            func: f_render_b,
            kind: LitMethodKind::Method,
        });
        let c_k_ro = m.consts.push(Const::String(s_render_obj));
        let c_m_lb = m.consts.push(Const::MethodRef {
            func: f_leaf_b,
            kind: LitMethodKind::Method,
        });
        let members_obj = m.consts.push_object([
            ObjectEntry::new(c_k_ir, c_m_rb),
            ObjectEntry::new(c_k_ro, c_m_lb),
        ]);

        let (_, b_main) = add_js_fn(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
        let s_view = m.sym.intern("ViewV2");
        let view_base = emit_val(
            &mut m,
            b_main,
            Op::TryGetGlobal {
                name: s_view,
                default: None,
            },
        );
        let cls_deep = emit_val(
            &mut m,
            b_main,
            Op::DefineSendableClass(Box::new(DefineClassData {
                ctor: ctor_deep,
                heritage: Some(view_base),
                members: members_deep,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );
        let cls_obj = emit_val(
            &mut m,
            b_main,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: ctor_obj,
                heritage: Some(view_base),
                members: members_obj,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );

        let inst_deep = emit_val(
            &mut m,
            b_main,
            Op::Call {
                callee: cls_deep,
                this: None,
                args: Vec::new(),
                kind: CallKind::New,
            },
        );
        let ir_deep = emit_val(
            &mut m,
            b_main,
            Op::LoadProp {
                object: inst_deep,
                name: s_initial_render,
            },
        );
        let _ = emit_val(
            &mut m,
            b_main,
            Op::Call {
                callee: ir_deep,
                this: Some(inst_deep),
                args: Vec::new(),
                kind: CallKind::Direct,
            },
        );

        let inst_obj = emit_val(
            &mut m,
            b_main,
            Op::Call {
                callee: cls_obj,
                this: None,
                args: Vec::new(),
                kind: CallKind::New,
            },
        );
        let ir_obj = emit_val(
            &mut m,
            b_main,
            Op::LoadProp {
                object: inst_obj,
                name: s_initial_render,
            },
        );
        let _ = emit_val(
            &mut m,
            b_main,
            Op::Call {
                callee: ir_obj,
                this: Some(inst_obj),
                args: Vec::new(),
                kind: CallKind::Direct,
            },
        );
        emit_void(&mut m, b_main, Op::Return { value: None });

        assert!(verify_module(&m).is_ok());

        let mut cfg = TaintConfig {
            sources: vec![SourceSpec::CallReturn {
                name: "secret_source".to_owned(),
            }],
            sinks: vec![
                SinkSpec::Call {
                    name: "sink_deep".to_owned(),
                },
                SinkSpec::Call {
                    name: "sink_obj".to_owned(),
                },
                SinkSpec::Call {
                    name: "sink_static".to_owned(),
                },
            ],
            builtin_summaries: false,
            ..TaintConfig::default()
        };
        attach_ohos_model(&mut cfg);
        let report = run_taint(&m, &cfg);

        assert!(
            report.hits.iter().any(|h| h.sink.contains("sink_deep")),
            "sendable ViewV2 methods must resolve in taint hierarchy: {:?}",
            report.hits
        );
        assert!(
            report.hits.iter().any(|h| h.sink.contains("sink_obj")),
            "ObjectLiteral ViewV2 methods must resolve in taint hierarchy"
        );
        assert!(
            !report.hits.iter().any(|h| h.sink.contains("sink_static")),
            "static method past nonStaticNum must not be dispatched as an instance method"
        );
    }
}
