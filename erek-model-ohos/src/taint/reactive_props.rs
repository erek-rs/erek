//! Passes 2 & 3 of OpenHarmony [`ReactiveTaintIndex`] construction: scoped property
//! association, bidirectional `@Provide`<->`@Consume` linking, pure wrapper read pruning,
//! and channel reader/writer table assembly.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use erek_analysis::callgraph::reactive::ChannelDomain;
use erek_ir::{CallKind, ClassId, FuncId, InstId, Modifiers, Op, Sym, ValueDef, ValueId};
use erek_taint::platform::ReactiveTaintBuildCtx;
use erek_taint::reactive::{
    CONTEXT_ANY_SYM, ChannelHandleInfo, ChannelValueWrite, ContextProviderLink, HandleSetCall,
    ReactiveTaintIndex, SATURATED_CHANNEL_HANDLE, ScopedPropKey, WrapperOwnerProp,
    WrapperReadPruneCtx, WrapperSetCall, channel_any_sym, channel_domain_of_sym, context_sym,
    is_context_sym, is_domain_sym, prune_pure_wrapper_channel_reads,
};

use crate::reactive::OhosChannelDomains;

use super::reactive_index::HarvestedPass1;

pub(super) fn associate_reactive_props_and_readers(
    ctx: &ReactiveTaintBuildCtx<'_>,
    p1: HarvestedPass1,
    channels: OhosChannelDomains,
    v2_dom: ChannelDomain,
) -> ReactiveTaintIndex {
    let app_dom = channels.app_storage;
    let ls_dom = channels.local_storage;
    let module = ctx.module;
    let links = ctx.links;
    let HarvestedPass1 {
        peeled,
        mut idx,
        pre_scan,
        confirmed_channel_has_calls,
        wrapper_sites,
        mut wrapper_init_args,
        provide_calls,
        mut channel_read_calls,
        channel_write_calls,
        confirmed_storage_writes,
        confirmed_storage_reads,
        mut channel_value_operands,
        providers_by_psym,
        get_raw_object_calls,
        readable_wrapper_vals,
        writable_wrapper_vals,
        wrapper_val_sites,
        synched_two_way_inits,
        synched_two_way_by_site,
        synched_two_way_val_map,
        mut bookkeeping_noop_calls,
        local_storage_new_calls,
        local_storage_new_inits,
        wrapper_channel_read_cands,
        consume_provider_links,
        val_handles,
        handle_prop_stores,
        v2_context_props,
        v2_param_props,
    } = p1;
    // Pass 2: Associate `@Provide` / `@Consume` / `@Storage*` / `@Link` with
    // `(ClassId, Option<DefineClass>, prop)` and collect `w.get()` / `w.set(v)` calls.
    let mut readable_map: BTreeMap<ScopedPropKey, BTreeSet<Sym>> = BTreeMap::new();
    let mut writable_map: BTreeMap<ScopedPropKey, BTreeSet<Sym>> = BTreeMap::new();
    let mut synched_two_way_props_map: BTreeMap<ScopedPropKey, Vec<(InstId, ValueId)>> =
        BTreeMap::new();
    let mut wrapper_owner_props: HashMap<InstId, Vec<WrapperOwnerProp>> = HashMap::new();
    let mut wrapper_get_calls: HashMap<InstId, ValueId> = HashMap::new();
    let mut wrapper_set_calls: HashMap<InstId, WrapperSetCall> = HashMap::new();
    let mut handle_get_calls: HashMap<InstId, Vec<InstId>> = HashMap::new();
    let mut handle_set_calls: HashMap<InstId, HandleSetCall> = HashMap::new();

    let insert_with_peers = |map: &mut BTreeMap<ScopedPropKey, BTreeSet<Sym>>,
                             cid: ClassId,
                             csite: Option<InstId>,
                             prop: Sym,
                             sym: Sym| {
        map.entry(ScopedPropKey::new(cid, csite, prop))
            .or_default()
            .insert(sym);
        if let Some(peers) = idx.bridged_peers.get(&prop) {
            for &peer in peers {
                map.entry(ScopedPropKey::new(cid, csite, peer))
                    .or_default()
                    .insert(sym);
            }
        }
    };

    let mut v2_direct_read_props: BTreeSet<ScopedPropKey> = BTreeSet::new();
    for spec in &v2_context_props {
        let csym = spec.alias_sym.map_or(CONTEXT_ANY_SYM, context_sym);
        let csite = Some(spec.cls_site);
        insert_with_peers(&mut readable_map, spec.class_id, csite, spec.prop_sym, csym);
        insert_with_peers(&mut writable_map, spec.class_id, csite, spec.prop_sym, csym);
        v2_direct_read_props.insert(ScopedPropKey::new(spec.class_id, csite, spec.prop_sym));
        if let Some(peers) = idx.bridged_peers.get(&spec.prop_sym) {
            for &peer in peers {
                v2_direct_read_props.insert(ScopedPropKey::new(spec.class_id, csite, peer));
            }
        }
    }
    for &(child_cid, cs, prop_sym, psym) in &v2_param_props {
        let csite = Some(cs);
        insert_with_peers(&mut readable_map, child_cid, csite, prop_sym, psym);
        v2_direct_read_props.insert(ScopedPropKey::new(child_cid, csite, prop_sym));
        if let Some(peers) = idx.bridged_peers.get(&prop_sym) {
            for &peer in peers {
                v2_direct_read_props.insert(ScopedPropKey::new(child_cid, csite, peer));
            }
        }
        if let Some(raw_name) = module.sym.resolve(prop_sym)
            && !raw_name.starts_with("__ob_")
            && let Some(ob_sym) = module.sym.get(&format!("__ob_{raw_name}"))
        {
            insert_with_peers(&mut readable_map, child_cid, csite, ob_sym, psym);
            v2_direct_read_props.insert(ScopedPropKey::new(child_cid, csite, ob_sym));
        }
    }

    let is_unshadowed_handle_info = |info: &ChannelHandleInfo| -> bool {
        if is_domain_sym(app_dom, info.channel_sym) {
            !pre_scan.app_storage_shadowed
        } else if is_domain_sym(v2_dom, info.channel_sym) {
            !pre_scan.app_storage_v2_shadowed
        } else {
            !pre_scan.local_storage_shadowed
        }
    };
    let any_unshadowed_handle = idx
        .channel_handles
        .iter()
        .any(|(&hs, info)| hs != SATURATED_CHANNEL_HANDLE && is_unshadowed_handle_info(info));
    let hs_list_is_valid =
        |channel_handles: &HashMap<InstId, ChannelHandleInfo>, hs_list: &[InstId]| -> bool {
            !hs_list.is_empty()
                && hs_list.iter().all(|&hs| {
                    if hs == SATURATED_CHANNEL_HANDLE {
                        any_unshadowed_handle
                    } else {
                        channel_handles
                            .get(&hs)
                            .is_some_and(is_unshadowed_handle_info)
                    }
                })
        };

    for (fi, fd) in module.functions.iter().enumerate() {
        if fd.blocks.is_empty() {
            continue;
        }
        let fid = FuncId::new(fi as u32);
        let f_cid = links.func_class(fid).unwrap_or(fd.class_id);
        let cls_site = idx.func_class_sites.get(fi).copied().flatten();
        let mut local_wrapper_prop: HashMap<ValueId, Sym> = HashMap::new();
        let mut local_prop_wrapper: HashMap<Sym, InstId> = HashMap::new();

        for &b in &fd.blocks {
            let Some(bb) = module.block(b) else { continue };
            for &iid in &bb.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                if let Op::StoreProp {
                    object,
                    name,
                    value,
                }
                | Op::StoreOwnPropName {
                    object,
                    name,
                    value,
                    ..
                } = &inst.op
                {
                    let pv = peeled.mov(*value);
                    if wrapper_val_sites.contains(&pv) {
                        local_wrapper_prop.insert(pv, *name);
                        if let Some(ValueDef::Inst(wiid)) = module.value(pv).map(|v| v.def) {
                            local_prop_wrapper.insert(*name, wiid);
                            let entry = wrapper_owner_props.entry(wiid).or_default();
                            entry.push(WrapperOwnerProp::new(iid, *object, *name));
                            if let Some(peers) = idx.bridged_peers.get(name) {
                                for &peer in peers {
                                    entry.push(WrapperOwnerProp::new(iid, *object, peer));
                                }
                            }
                        }
                    }
                    if let Some(rsyms) = readable_wrapper_vals.get(&pv) {
                        for &sym in rsyms {
                            insert_with_peers(&mut readable_map, f_cid, cls_site, *name, sym);
                        }
                    }
                    if let Some(wsyms) = writable_wrapper_vals.get(&pv) {
                        for &sym in wsyms {
                            insert_with_peers(&mut writable_map, f_cid, cls_site, *name, sym);
                        }
                    }
                    if let Some(&pair) = synched_two_way_val_map.get(&pv) {
                        let push_pair = |k: ScopedPropKey,
                                         m: &mut BTreeMap<
                            ScopedPropKey,
                            Vec<(InstId, ValueId)>,
                        >| {
                            let list = m.entry(k).or_default();
                            if !list.contains(&pair) {
                                list.push(pair);
                            }
                        };
                        push_pair(
                            ScopedPropKey::new(f_cid, cls_site, *name),
                            &mut synched_two_way_props_map,
                        );
                        if let Some(peers) = idx.bridged_peers.get(name) {
                            for &peer in peers {
                                push_pair(
                                    ScopedPropKey::new(f_cid, cls_site, peer),
                                    &mut synched_two_way_props_map,
                                );
                            }
                        }
                    }
                }
            }
        }

        for &b in &fd.blocks {
            let Some(bb) = module.block(b) else { continue };
            for &iid in &bb.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                if let Some(&ContextProviderLink {
                    context_sym: psym,
                    value: val_arg,
                }) = provide_calls.get(&iid)
                {
                    let pv = peeled.mov(val_arg);
                    let bound_prop = local_wrapper_prop.get(&pv).copied().or_else(|| {
                        let ValueDef::Inst(liid) = module.value(pv)?.def else {
                            return None;
                        };
                        match &module.inst(liid)?.op {
                            Op::LoadProp { name, .. } => Some(*name),
                            _ => None,
                        }
                    });
                    if let Some(bp) = bound_prop {
                        // `@Provide` <-> `@Consume` is bidirectional (`Gemini S10.5` & `S5.3`).
                        insert_with_peers(&mut readable_map, f_cid, cls_site, bp, psym);
                        insert_with_peers(&mut writable_map, f_cid, cls_site, bp, psym);
                        if let Some(&wiid) = local_prop_wrapper.get(&bp)
                            && let Some(&init_v) = wrapper_init_args.get(&wiid)
                        {
                            channel_value_operands.push(ChannelValueWrite::new(psym, wiid, init_v));
                        }
                    }
                }

                if let Op::Call {
                    callee,
                    this,
                    args,
                    kind: CallKind::Direct | CallKind::Dynamic,
                } = &inst.op
                {
                    let pcal = peeled.mov(*callee);
                    let Some(ValueDef::Inst(load_iid)) = module.value(pcal).map(|v| v.def) else {
                        continue;
                    };
                    let Some(Op::LoadProp { object, name }) = module.inst(load_iid).map(|i| &i.op)
                    else {
                        continue;
                    };
                    if !this.is_none_or(|t| peeled.mov(t) == peeled.mov(*object)) {
                        continue;
                    }
                    let recv = peeled.mov(*object);
                    if let Some(hs_list) =
                        val_handles.get(object).or_else(|| val_handles.get(&recv))
                        && hs_list_is_valid(&idx.channel_handles, hs_list)
                    {
                        match (module.sym.resolve(*name), args.as_slice()) {
                            (Some("get" | "getUnmonitored"), []) => {
                                wrapper_get_calls.insert(iid, recv);
                                handle_get_calls.insert(iid, hs_list.clone());
                            }
                            (Some("set" | "reset"), [val_v, ..]) => {
                                wrapper_set_calls.insert(iid, WrapperSetCall::new(recv, *val_v));
                                handle_set_calls
                                    .insert(iid, HandleSetCall::new(hs_list.clone(), *val_v));
                            }
                            (
                                Some(
                                    "aboutToBeDeleted"
                                    | "purgeDependencyOnElmtId"
                                    | "info"
                                    | "propName",
                                ),
                                _,
                            ) if !idx.is_uncertain_handle_carrier(*object)
                                && !idx.is_uncertain_handle_carrier(recv) =>
                            {
                                bookkeeping_noop_calls.insert(iid);
                            }
                            _ => {}
                        }
                        continue;
                    }
                    let is_wrapper_recv = match module.value(recv).map(|v| v.def) {
                        Some(ValueDef::Inst(riid)) => {
                            wrapper_sites.contains(&riid)
                                || matches!(
                                    module.inst(riid).map(|i| &i.op),
                                    Some(Op::LoadProp { name: rprop, .. })
                                        if idx.backing_props.contains(rprop)
                                )
                        }
                        _ => false,
                    };
                    if !is_wrapper_recv {
                        continue;
                    }
                    match (module.sym.resolve(*name), args.as_slice()) {
                        (Some("get" | "getUnmonitored"), []) => {
                            wrapper_get_calls.insert(iid, recv);
                        }
                        (Some("set" | "reset"), [val_v, ..]) => {
                            wrapper_set_calls.insert(iid, WrapperSetCall::new(recv, *val_v));
                        }
                        _ => {}
                    }
                } else if matches!(inst.op, Op::CallVirt { .. } | Op::CallStatic { .. }) {
                    let (callee, recv_opt, s_args) = match &inst.op {
                        Op::CallVirt {
                            callee,
                            receiver,
                            args,
                        } => (*callee, Some(*receiver), args.as_ref()),
                        Op::CallStatic { callee, args } => {
                            let non_static = module
                                .func(*callee)
                                .is_some_and(|cfd| !cfd.modifiers.contains(Modifiers::STATIC));
                            if non_static {
                                (*callee, args.first().copied(), args.get(1..).unwrap_or(&[]))
                            } else {
                                (*callee, None, args.as_ref())
                            }
                        }
                        _ => (FuncId::new(0), None, &[][..]),
                    };
                    if let Some(raw_recv) = recv_opt
                        && let Some(cfd) = module.func(callee)
                        && let Some(raw_mname) = module.sym.resolve(cfd.name)
                    {
                        let mname = raw_mname.rsplit(['#', '.']).next().unwrap_or(raw_mname);
                        let recv = peeled.mov(raw_recv);
                        if let Some(hs_list) = val_handles
                            .get(&raw_recv)
                            .or_else(|| val_handles.get(&recv))
                            && hs_list_is_valid(&idx.channel_handles, hs_list)
                        {
                            match (mname, s_args) {
                                ("get" | "getUnmonitored", []) => {
                                    wrapper_get_calls.insert(iid, recv);
                                    handle_get_calls.insert(iid, hs_list.clone());
                                }
                                ("set" | "reset", [val_v, ..]) => {
                                    wrapper_set_calls
                                        .insert(iid, WrapperSetCall::new(recv, *val_v));
                                    handle_set_calls
                                        .insert(iid, HandleSetCall::new(hs_list.clone(), *val_v));
                                }
                                (
                                    "aboutToBeDeleted"
                                    | "purgeDependencyOnElmtId"
                                    | "info"
                                    | "propName",
                                    _,
                                ) if !idx.is_uncertain_handle_carrier(raw_recv)
                                    && !idx.is_uncertain_handle_carrier(recv) =>
                                {
                                    bookkeeping_noop_calls.insert(iid);
                                }
                                _ => {}
                            }
                        }
                    }
                }
            }
        }
    }

    let readable_channel_props: HashMap<ScopedPropKey, Vec<Sym>> = readable_map
        .into_iter()
        .map(|(k, set)| (k, set.into_iter().collect()))
        .collect();
    let writable_channel_props: HashMap<ScopedPropKey, Vec<Sym>> = writable_map
        .into_iter()
        .map(|(k, set)| (k, set.into_iter().collect()))
        .collect();
    let synched_two_way_props: HashMap<ScopedPropKey, Vec<(InstId, ValueId)>> =
        synched_two_way_props_map.into_iter().collect();

    if !wrapper_channel_read_cands.is_empty() {
        prune_pure_wrapper_channel_reads(
            &WrapperReadPruneCtx {
                module,
                links,
                func_class_sites: &idx.func_class_sites,
                readable_channel_props: &readable_channel_props,
                wrapper_get_calls: &wrapper_get_calls,
                wrapper_set_calls: &wrapper_set_calls,
                handle_get_calls: &handle_get_calls,
                handle_set_calls: &handle_set_calls,
                bookkeeping_noop_calls: &bookkeeping_noop_calls,
                context_provide_calls: &provide_calls,
                channel_handles: &idx.channel_handles,
                channel_write_calls: &channel_write_calls,
            },
            &wrapper_channel_read_cands,
            &mut channel_read_calls,
            &mut wrapper_init_args,
        );
    }

    // Pass 3: Collect global reader/writer functions and post-init channel value writes.
    let mut reader_set: BTreeSet<(Sym, FuncId)> = BTreeSet::new();
    let mut post_read_dyn_loads: Vec<(InstId, Sym)> = Vec::new();
    let mut has_dynamic_provider = providers_by_psym.contains_key(&CONTEXT_ANY_SYM);
    let mut has_dynamic_app_storage_writer = false;
    let mut has_dynamic_local_storage_writer = !local_storage_new_inits.is_empty();
    let mut has_dynamic_v2_storage_writer = false;

    let dom0_any = channel_any_sym(app_dom);
    let dom1_any = channel_any_sym(ls_dom);
    let dom_v2_any = channel_any_sym(v2_dom);

    let mark_dyn_writer = |csym: Sym,
                           dyn_prov: &mut bool,
                           dyn_app: &mut bool,
                           dyn_local: &mut bool,
                           dyn_v2: &mut bool| {
        if csym == CONTEXT_ANY_SYM {
            *dyn_prov = true;
        } else if csym == dom0_any {
            *dyn_app = true;
        } else if csym == dom1_any {
            *dyn_local = true;
        } else if csym == dom_v2_any {
            *dyn_v2 = true;
        }
    };

    for &ChannelValueWrite {
        channel_sym: csym, ..
    } in &channel_value_operands
    {
        mark_dyn_writer(
            csym,
            &mut has_dynamic_provider,
            &mut has_dynamic_app_storage_writer,
            &mut has_dynamic_local_storage_writer,
            &mut has_dynamic_v2_storage_writer,
        );
    }

    let has_any_saturated_call = handle_get_calls
        .values()
        .any(|l| l.contains(&SATURATED_CHANNEL_HANDLE))
        || handle_set_calls
            .values()
            .any(|h| h.handle_sites.contains(&SATURATED_CHANNEL_HANDLE));
    let (sat_read_syms, sat_two_way_syms): (Vec<Sym>, Vec<Sym>) = if has_any_saturated_call {
        const SATURATED_FOLD_THRESHOLD: usize = 32;
        let fold = idx
            .channel_handles
            .keys()
            .filter(|&&hs| hs != SATURATED_CHANNEL_HANDLE)
            .count()
            > SATURATED_FOLD_THRESHOLD;
        let map_sym = |csym: Sym| -> Sym {
            if !fold {
                csym
            } else if let Some(dom) = channel_domain_of_sym(csym) {
                channel_any_sym(dom)
            } else if is_context_sym(csym) {
                CONTEXT_ANY_SYM
            } else {
                csym
            }
        };
        let mut r_syms = BTreeSet::new();
        let mut tw_syms = BTreeSet::new();
        for (&hs, info) in &idx.channel_handles {
            if hs != SATURATED_CHANNEL_HANDLE && is_unshadowed_handle_info(info) {
                let mapped = map_sym(info.channel_sym);
                r_syms.insert(mapped);
                if info.is_two_way {
                    tw_syms.insert(mapped);
                }
            }
        }
        (r_syms.into_iter().collect(), tw_syms.into_iter().collect())
    } else {
        (Vec::new(), Vec::new())
    };

    for (fi, fd) in module.functions.iter().enumerate() {
        if fd.blocks.is_empty() {
            continue;
        }
        let fid = FuncId::new(fi as u32);
        let f_cid = links.func_class(fid).unwrap_or(fd.class_id);
        let cls_site = idx.func_class_sites.get(fi).copied().flatten();
        for &b in &fd.blocks {
            let Some(bb) = module.block(b) else { continue };
            for &iid in &bb.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                if let Some(&rsym) = channel_read_calls.get(&iid) {
                    reader_set.insert((rsym, fid));
                }
                if let Some(hs_list) = handle_get_calls.get(&iid) {
                    for &hs in hs_list {
                        if hs == SATURATED_CHANNEL_HANDLE {
                            for &csym in &sat_read_syms {
                                reader_set.insert((csym, fid));
                            }
                        } else if let Some(info) = idx.channel_handles.get(&hs) {
                            reader_set.insert((info.channel_sym, fid));
                        }
                    }
                }
                if let Some(HandleSetCall {
                    handle_sites: hs_list,
                    value: val_v,
                }) = handle_set_calls.get(&iid)
                {
                    for &hs in hs_list {
                        if hs == SATURATED_CHANNEL_HANDLE {
                            for &csym in &sat_two_way_syms {
                                mark_dyn_writer(
                                    csym,
                                    &mut has_dynamic_provider,
                                    &mut has_dynamic_app_storage_writer,
                                    &mut has_dynamic_local_storage_writer,
                                    &mut has_dynamic_v2_storage_writer,
                                );
                                channel_value_operands
                                    .push(ChannelValueWrite::new(csym, iid, *val_v));
                            }
                        } else if let Some(info) = idx.channel_handles.get(&hs)
                            && info.is_two_way
                        {
                            mark_dyn_writer(
                                info.channel_sym,
                                &mut has_dynamic_provider,
                                &mut has_dynamic_app_storage_writer,
                                &mut has_dynamic_local_storage_writer,
                                &mut has_dynamic_v2_storage_writer,
                            );
                            channel_value_operands.push(ChannelValueWrite::new(
                                info.channel_sym,
                                iid,
                                *val_v,
                            ));
                        }
                    }
                }
                match &inst.op {
                    Op::LoadProp { name, .. } => {
                        let key = ScopedPropKey::new(f_cid, cls_site, *name);
                        if let Some(syms) = readable_channel_props.get(&key) {
                            for &sym in syms {
                                reader_set.insert((sym, fid));
                            }
                            if v2_direct_read_props.contains(&key)
                                && let [only_sym] = syms.as_slice()
                            {
                                channel_read_calls.entry(iid).or_insert(*only_sym);
                            }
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
                    } => {
                        if !wrapper_val_sites.contains(&peeled.mov(*value))
                            && let Some(syms) = writable_channel_props
                                .get(&ScopedPropKey::new(f_cid, cls_site, *name))
                        {
                            for &sym in syms {
                                mark_dyn_writer(
                                    sym,
                                    &mut has_dynamic_provider,
                                    &mut has_dynamic_app_storage_writer,
                                    &mut has_dynamic_local_storage_writer,
                                    &mut has_dynamic_v2_storage_writer,
                                );
                                channel_value_operands
                                    .push(ChannelValueWrite::new(sym, iid, *value));
                            }
                        }
                        if let Some(ValueDef::Inst(load_iid)) =
                            module.value(peeled.mov(*object)).map(|v| v.def)
                        {
                            if let Some(&csym) = channel_read_calls
                                .get(&load_iid)
                                .filter(|_| !idx.channel_handles.contains_key(&load_iid))
                            {
                                if csym == dom0_any || csym == dom1_any || csym == dom_v2_any {
                                    post_read_dyn_loads.push((load_iid, csym));
                                }
                                mark_dyn_writer(
                                    csym,
                                    &mut has_dynamic_provider,
                                    &mut has_dynamic_app_storage_writer,
                                    &mut has_dynamic_local_storage_writer,
                                    &mut has_dynamic_v2_storage_writer,
                                );
                            }
                            if let Some(hs_list) = handle_get_calls.get(&load_iid) {
                                for &hs in hs_list {
                                    if hs == SATURATED_CHANNEL_HANDLE {
                                        for &csym in &sat_two_way_syms {
                                            if csym == dom0_any
                                                || csym == dom1_any
                                                || csym == dom_v2_any
                                            {
                                                post_read_dyn_loads.push((load_iid, csym));
                                            }
                                            mark_dyn_writer(
                                                csym,
                                                &mut has_dynamic_provider,
                                                &mut has_dynamic_app_storage_writer,
                                                &mut has_dynamic_local_storage_writer,
                                                &mut has_dynamic_v2_storage_writer,
                                            );
                                        }
                                    } else if let Some(info) = idx.channel_handles.get(&hs)
                                        && info.is_two_way
                                    {
                                        if info.channel_sym == dom0_any
                                            || info.channel_sym == dom1_any
                                            || info.channel_sym == dom_v2_any
                                        {
                                            post_read_dyn_loads.push((load_iid, info.channel_sym));
                                        }
                                        mark_dyn_writer(
                                            info.channel_sym,
                                            &mut has_dynamic_provider,
                                            &mut has_dynamic_app_storage_writer,
                                            &mut has_dynamic_local_storage_writer,
                                            &mut has_dynamic_v2_storage_writer,
                                        );
                                    }
                                }
                            }
                        }
                    }
                    Op::StorePropDyn { object, .. }
                    | Op::StoreOwnPropDyn { object, .. }
                    | Op::StorePropIdx { object, .. }
                    | Op::StoreOwnPropIdx { object, .. } => {
                        if let Some(ValueDef::Inst(load_iid)) =
                            module.value(peeled.mov(*object)).map(|v| v.def)
                        {
                            if let Some(&csym) = channel_read_calls
                                .get(&load_iid)
                                .filter(|_| !idx.channel_handles.contains_key(&load_iid))
                            {
                                if csym == dom0_any || csym == dom1_any || csym == dom_v2_any {
                                    post_read_dyn_loads.push((load_iid, csym));
                                }
                                mark_dyn_writer(
                                    csym,
                                    &mut has_dynamic_provider,
                                    &mut has_dynamic_app_storage_writer,
                                    &mut has_dynamic_local_storage_writer,
                                    &mut has_dynamic_v2_storage_writer,
                                );
                            }
                            if let Some(hs_list) = handle_get_calls.get(&load_iid) {
                                for &hs in hs_list {
                                    if hs == SATURATED_CHANNEL_HANDLE {
                                        for &csym in &sat_two_way_syms {
                                            if csym == dom0_any
                                                || csym == dom1_any
                                                || csym == dom_v2_any
                                            {
                                                post_read_dyn_loads.push((load_iid, csym));
                                            }
                                            mark_dyn_writer(
                                                csym,
                                                &mut has_dynamic_provider,
                                                &mut has_dynamic_app_storage_writer,
                                                &mut has_dynamic_local_storage_writer,
                                                &mut has_dynamic_v2_storage_writer,
                                            );
                                        }
                                    } else if let Some(info) = idx.channel_handles.get(&hs)
                                        && info.is_two_way
                                    {
                                        if info.channel_sym == dom0_any
                                            || info.channel_sym == dom1_any
                                            || info.channel_sym == dom_v2_any
                                        {
                                            post_read_dyn_loads.push((load_iid, info.channel_sym));
                                        }
                                        mark_dyn_writer(
                                            info.channel_sym,
                                            &mut has_dynamic_provider,
                                            &mut has_dynamic_app_storage_writer,
                                            &mut has_dynamic_local_storage_writer,
                                            &mut has_dynamic_v2_storage_writer,
                                        );
                                    }
                                }
                            }
                        }
                    }
                    _ => {}
                }
                if let Some(&recv) = wrapper_get_calls.get(&iid) {
                    if let Some(syms) = readable_wrapper_vals.get(&recv) {
                        for &sym in syms {
                            reader_set.insert((sym, fid));
                        }
                    }
                    if let Some(ValueDef::Inst(liid)) = module.value(recv).map(|v| v.def)
                        && let Some(Op::LoadProp { name, .. }) = module.inst(liid).map(|i| &i.op)
                        && let Some(syms) =
                            readable_channel_props.get(&ScopedPropKey::new(f_cid, cls_site, *name))
                    {
                        for &sym in syms {
                            reader_set.insert((sym, fid));
                        }
                    }
                }
                if let Some(&WrapperSetCall {
                    receiver: recv,
                    value: val_v,
                }) = wrapper_set_calls.get(&iid)
                {
                    if let Some(syms) = writable_wrapper_vals.get(&recv) {
                        for &sym in syms {
                            mark_dyn_writer(
                                sym,
                                &mut has_dynamic_provider,
                                &mut has_dynamic_app_storage_writer,
                                &mut has_dynamic_local_storage_writer,
                                &mut has_dynamic_v2_storage_writer,
                            );
                            channel_value_operands.push(ChannelValueWrite::new(sym, iid, val_v));
                        }
                    }
                    if let Some(ValueDef::Inst(liid)) = module.value(recv).map(|v| v.def)
                        && let Some(Op::LoadProp { name, .. }) = module.inst(liid).map(|i| &i.op)
                        && let Some(syms) =
                            writable_channel_props.get(&ScopedPropKey::new(f_cid, cls_site, *name))
                    {
                        for &sym in syms {
                            mark_dyn_writer(
                                sym,
                                &mut has_dynamic_provider,
                                &mut has_dynamic_app_storage_writer,
                                &mut has_dynamic_local_storage_writer,
                                &mut has_dynamic_v2_storage_writer,
                            );
                            channel_value_operands.push(ChannelValueWrite::new(sym, iid, val_v));
                        }
                    }
                }
            }
        }
    }

    idx.wrapper_sites = wrapper_sites;
    idx.wrapper_val_sites = wrapper_val_sites;
    idx.wrapper_init_args = wrapper_init_args;
    idx.channel_read_calls = channel_read_calls;
    idx.channel_write_calls = channel_write_calls;
    idx.confirmed_channel_writes = confirmed_storage_writes;
    idx.confirmed_channel_reads = confirmed_storage_reads;
    idx.confirmed_channel_has_calls = confirmed_channel_has_calls;
    idx.post_read_dyn_loads = post_read_dyn_loads;
    idx.has_dynamic_context_writer = has_dynamic_provider;
    idx.has_dynamic_domain_writer[app_dom.idx()] = has_dynamic_app_storage_writer;
    idx.has_dynamic_domain_writer[ls_dom.idx()] = has_dynamic_local_storage_writer;
    idx.has_dynamic_domain_writer[v2_dom.idx()] = has_dynamic_v2_storage_writer;
    idx.context_provider_links = consume_provider_links;
    idx.channel_value_operands = channel_value_operands;
    idx.readable_channel_props = readable_channel_props;
    idx.writable_channel_props = writable_channel_props;
    idx.readable_wrapper_vals = readable_wrapper_vals;
    idx.writable_wrapper_vals = writable_wrapper_vals;
    idx.channel_global_readers = reader_set.into_iter().collect();
    idx.wrapper_get_calls = wrapper_get_calls;
    idx.wrapper_set_calls = wrapper_set_calls;
    idx.get_raw_object_calls = get_raw_object_calls;
    idx.synched_two_way_inits = synched_two_way_inits;
    idx.synched_two_way_by_site = synched_two_way_by_site;
    idx.synched_two_way_props = synched_two_way_props;
    idx.wrapper_owner_props = wrapper_owner_props;
    idx.handle_get_calls = handle_get_calls;
    idx.handle_set_calls = handle_set_calls;
    idx.handle_prop_stores = handle_prop_stores;
    idx.domain_handle_new_calls[ls_dom.idx()] = local_storage_new_calls;
    idx.handle_new_inits = local_storage_new_inits
        .into_iter()
        .map(|(iid, v)| (iid, (ls_dom, v)))
        .collect();
    idx.bookkeeping_noop_calls = bookkeeping_noop_calls;
    idx.rebuild_derived_channel_tables();
    idx
}
