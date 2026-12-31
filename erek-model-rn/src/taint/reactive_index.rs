//! Phase-1 and Phase-2 [`ReactiveTaintIndex`] builders for React Native
//! (`DeviceEventEmitter` / `NativeEventEmitter` event channels, `MMKV`
//! synchronous storage handles, and Metro/CommonJS callable export linking).

use std::collections::{BTreeMap, BTreeSet};

use erek_analysis::callgraph::{CandChannelOp, ChannelApiCall, ChannelDomain};
use erek_analysis::dataflow::const_string_sym;
use erek_analysis::module_link::ModuleSlotRef;
use erek_ir::collections::{DetHashMap, DetHashSet};
use erek_ir::consts::ConstView;
use erek_ir::function::{Inst, ValueDef};
use erek_ir::id::{FuncId, InstId, Sym, ValueId};
use erek_ir::module::Module;
use erek_ir::op::{CallKind, LexEnvKind, Op};
use erek_taint::gap::resolve_callback_funcs;
use erek_taint::platform::{ReactiveTaintBuildCtx, ReactiveTaintViewCtx};
use erek_taint::reactive::{
    ChannelValueOperand, ChannelValueWrite, DeclareWatchInfo, ReactiveTaintIndex,
    channel_sym_or_any,
};

use crate::lifecycle::resolve_rn_callee_name_indexed;
use crate::metro::{InteropCalleeIndex, peel_closure_func, sym_str};
use crate::reactive::{
    CjsFactoryShape, FuncGroupTable, FuncMovRoots, GroupIdSet, ReaderTables, RnChannelDomains,
    SatSet, cjs_store_parts, for_each_cjs_factory, for_each_loaded_mod_slot, forward_sat_set,
    func_movs, merge_val_sat_set, next_carrier_id, prop_key_sym, push_reader,
    single_passthrough_src, wake_readers,
};

/// Phase 1: construct the initial React Native [`ReactiveTaintIndex`] covering
/// `DeviceEventEmitter` / `NativeEventEmitter` (`channels.device_event`) and
/// `MMKV` (`channels.async_storage`) channel reads/writes.
#[must_use]
pub(super) fn build_rn_reactive_taint(
    ctx: &ReactiveTaintBuildCtx<'_>,
    channels: RnChannelDomains,
) -> ReactiveTaintIndex {
    let mut idx = ReactiveTaintIndex::from_reactive_model_bridges(ctx.module, ctx.reactive_model);
    let mut mmkv_new_sites: BTreeSet<InstId> = BTreeSet::new();
    let mut movs_cache: DetHashMap<FuncId, FuncMovRoots> = DetHashMap::default();

    for (&iid, api) in &ctx.reactive_model.channel_api_calls {
        let Some(fid) = ctx.links.inst_func(ctx.module, iid) else {
            continue;
        };
        match *api {
            ChannelApiCall::Write { domain, key, value } => {
                register_channel_write(&mut idx, iid, domain, key, value);
            }
            ChannelApiCall::Read { domain, key } => {
                register_channel_read(&mut idx, iid, fid, domain, key);
            }
            ChannelApiCall::NewHandle { domain, .. } if domain == channels.async_storage => {
                mmkv_new_sites.insert(iid);
                idx.domain_handle_new_calls[channels.async_storage.idx()].insert(iid);
                idx.bookkeeping_noop_calls.insert(iid);
            }
            ChannelApiCall::NewHandle { .. } | ChannelApiCall::SharedHandle { .. } => {
                idx.bookkeeping_noop_calls.insert(iid);
            }
            ChannelApiCall::Keys | ChannelApiCall::PrimitiveNoop => {
                idx.bookkeeping_noop_calls.insert(iid);
                let movs = movs_cache.entry(fid).or_insert_with(|| {
                    ctx.module
                        .func(fid)
                        .map(|fd| FuncMovRoots::build(ctx.module, fd))
                        .unwrap_or_default()
                });
                if is_has_like_call(ctx.module, movs, iid) {
                    idx.confirmed_channel_has_calls.insert(iid);
                }
            }
        }
    }

    if !mmkv_new_sites.is_empty() {
        for (&iid, cand) in &ctx.reactive_model.cand_channel_handle_calls {
            let hits_mmkv = ctx
                .oracle
                .may_sites_at(cand.recv, iid)
                .iter()
                .any(|s| mmkv_new_sites.contains(&s));
            if !hits_mmkv {
                continue;
            }
            match cand.op {
                CandChannelOp::Write { key, value } => {
                    register_channel_write(&mut idx, iid, cand.domain, key, value);
                }
                CandChannelOp::Read { key } => {
                    register_channel_read(&mut idx, iid, cand.func, cand.domain, key);
                }
                CandChannelOp::Keys | CandChannelOp::PrimitiveNoop => {
                    idx.bookkeeping_noop_calls.insert(iid);
                    if matches!(
                        sym_str(ctx.module, cand.method_sym),
                        "contains" | "has" | "listenerCount"
                    ) {
                        idx.confirmed_channel_has_calls.insert(iid);
                    }
                }
                CandChannelOp::Wrapper { .. } => {}
            }
        }
    }

    for reader_funcs in &mut idx.dynamic_domain_reader_funcs {
        reader_funcs.sort_unstable();
        reader_funcs.dedup();
    }
    idx.channel_global_readers.sort_unstable();
    idx.channel_global_readers.dedup();
    idx
}

fn register_channel_write(
    idx: &mut ReactiveTaintIndex,
    iid: InstId,
    domain: ChannelDomain,
    key: Option<Sym>,
    value: ValueId,
) {
    let csym = channel_sym_or_any(domain, key);
    idx.channel_write_calls
        .entry(iid)
        .or_default()
        .push(ChannelValueOperand::new(csym, value));
    idx.confirmed_channel_writes.insert(iid, domain);
    idx.channel_value_operands
        .push(ChannelValueWrite::new(csym, iid, value));
    idx.channel_writes_by_sym
        .entry(csym)
        .or_default()
        .push((iid, value));
    if key.is_none() {
        idx.has_dynamic_domain_writer[domain.idx()] = true;
    }
}

fn register_channel_read(
    idx: &mut ReactiveTaintIndex,
    iid: InstId,
    fid: FuncId,
    domain: ChannelDomain,
    key: Option<Sym>,
) {
    let csym = channel_sym_or_any(domain, key);
    idx.channel_read_calls.insert(iid, csym);
    idx.confirmed_channel_reads.insert(iid, domain);
    idx.channel_global_readers.push((csym, fid));
    if key.is_none() {
        idx.dynamic_domain_reader_funcs[domain.idx()].push(fid);
    }
}

fn is_has_like_call(module: &Module, movs: &FuncMovRoots, iid: InstId) -> bool {
    let Some(Op::Call { callee, .. }) = module.inst(iid).map(|i| &i.op) else {
        return false;
    };
    let root = movs.peel(*callee);
    let Some(ValueDef::Inst(liid)) = module.value(root).map(|v| v.def) else {
        return false;
    };
    let Some(Op::LoadProp { name, .. }) = module.inst(liid).map(|i| &i.op) else {
        return false;
    };
    matches!(sym_str(module, *name), "contains" | "has" | "listenerCount")
}

/// Phase 2: wire `DeviceEventEmitter.emit(event, payload)` -> matching
/// `DeviceEventEmitter.addListener(event, cb)` callbacks (`DeclareWatchInfo` +
/// `gap_edges`) and resolve cross-module Metro/CJS `RequireModule` callable exports.
pub(super) fn populate_rn_view_edges(
    ctx: &ReactiveTaintViewCtx<'_, '_>,
    channels: RnChannelDomains,
    index: &mut ReactiveTaintIndex,
    gap_edges: &mut BTreeMap<InstId, Vec<FuncId>>,
) {
    let mut interop_idx = InteropCalleeIndex::new(ctx.module());
    wire_device_event_emitter_edges(
        ctx,
        &mut interop_idx,
        channels.device_event,
        index,
        gap_edges,
    );
    wire_cjs_require_callable_edges(ctx, &mut interop_idx, gap_edges);
}

fn wire_device_event_emitter_edges(
    ctx: &ReactiveTaintViewCtx<'_, '_>,
    interop_idx: &mut InteropCalleeIndex<'_>,
    event_domain: ChannelDomain,
    index: &mut ReactiveTaintIndex,
    gap_edges: &mut BTreeMap<InstId, Vec<FuncId>>,
) {
    let module = ctx.module();
    let links = ctx.links();
    let rm_opt = ctx.reactive_model();
    let oracle = ctx.oracle();

    let resolve_key = |kv: ValueId| -> Option<Sym> {
        const_string_sym(module, kv)
            .or_else(|| rm_opt.and_then(|rm| rm.const_strings.const_string_sym(module, kv)))
    };

    let mut listeners: Vec<(Option<Sym>, Vec<FuncId>)> = Vec::new();
    let mut emits: Vec<(InstId, Option<Sym>, ValueId, ValueId)> = Vec::new();

    for (fi, fd) in module.functions.iter().enumerate() {
        if fd.is_external || fd.blocks.is_empty() {
            continue;
        }
        let fid = FuncId::new(fi as u32);
        let movs = FuncMovRoots::build(module, fd);
        for &b in &fd.blocks {
            let Some(bb) = module.block(b) else { continue };
            for &iid in &bb.insts {
                let Some(Inst {
                    op:
                        Op::Call {
                            callee,
                            this,
                            args,
                            kind: CallKind::Direct | CallKind::Dynamic,
                        },
                    ..
                }) = module.inst(iid)
                else {
                    continue;
                };
                let pc = movs.peel(*callee);
                let Some(cname) =
                    resolve_rn_callee_name_indexed(module, links, interop_idx, fid, pc)
                else {
                    continue;
                };
                match cname.as_str() {
                    "DeviceEventEmitter.addListener"
                    | "RCTDeviceEventEmitter.addListener"
                    | "NativeEventEmitter.addListener"
                    | "EventEmitter.addListener" => {
                        if let (Some(&kv), Some(&cbv)) = (args.first(), args.get(1)) {
                            let cbs = resolve_callback_funcs(module, &oracle, cbv, iid);
                            if !cbs.is_empty() {
                                listeners.push((resolve_key(kv), cbs));
                            }
                        }
                    }
                    "DeviceEventEmitter.emit"
                    | "RCTDeviceEventEmitter.emit"
                    | "NativeEventEmitter.emit"
                    | "EventEmitter.emit" => {
                        if let (Some(&kv), Some(&payload)) = (args.first(), args.get(1)) {
                            let recv = this.unwrap_or(*callee);
                            emits.push((iid, resolve_key(kv), recv, payload));
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    if listeners.is_empty() || emits.is_empty() {
        return;
    }

    for (emit_iid, emit_key, recv, payload) in emits {
        let mut matched: BTreeSet<FuncId> = BTreeSet::new();
        for (listen_key, cbs) in &listeners {
            if emit_key.is_none() || listen_key.is_none() || emit_key == *listen_key {
                matched.extend(cbs.iter().copied());
            }
        }
        if matched.is_empty() {
            continue;
        }
        let watch_funcs: Vec<FuncId> = matched.into_iter().collect();
        let csym = channel_sym_or_any(event_domain, emit_key);
        for &cb_fid in &watch_funcs {
            index.channel_global_readers.push((csym, cb_fid));
        }
        let _ = extend_funcs_uncapped(gap_edges.entry(emit_iid).or_default(), &watch_funcs);
        index.declare_watch_calls.insert(
            emit_iid,
            DeclareWatchInfo {
                recv_this: recv,
                prop_arg: payload,
                watch_funcs,
            },
        );
    }
    index.channel_global_readers.sort_unstable();
    index.channel_global_readers.dedup();
}

type CjsFuncSet = SatSet<FuncId, 64>;

#[derive(Default)]
struct CjsSlotState {
    reqs: GroupIdSet,
    calls: CjsFuncSet,
}

#[derive(Clone, Default)]
struct CjsCallableExports {
    direct: Vec<FuncId>,
    named: BTreeMap<Sym, Vec<FuncId>>,
}

#[derive(Default)]
struct CjsCallableIndex {
    exports_by_entry: BTreeMap<FuncId, CjsCallableExports>,
    shapes: DetHashMap<FuncId, CjsFactoryShape>,
    all_entries: Vec<FuncId>,
    all_callables: Vec<FuncId>,
}

fn wire_cjs_require_callable_edges(
    ctx: &ReactiveTaintViewCtx<'_, '_>,
    interop_idx: &mut InteropCalleeIndex<'_>,
    gap_edges: &mut BTreeMap<InstId, Vec<FuncId>>,
) {
    let module = ctx.module();
    let links = ctx.links();
    let lex_env = ctx.static_lex_env();
    let mut cjs = collect_cjs_callable_exports(module);
    if cjs.all_callables.is_empty() {
        return;
    }

    let mut func_groups = FuncGroupTable::default();
    let mut req_vals: DetHashMap<ValueId, GroupIdSet> = DetHashMap::default();
    let mut call_vals: DetHashMap<ValueId, CjsFuncSet> = DetHashMap::default();
    let mut seed_vals: Vec<ValueId> = Vec::new();
    let mut carrier_insts: Vec<(FuncId, InstId)> = Vec::new();
    let mut unresolved_calls: Vec<(InstId, ValueId)> = Vec::new();

    let mut readers = ReaderTables::default();
    let mut cjs_readers: DetHashMap<FuncId, Vec<u32>> = DetHashMap::default();

    for (fi, fd) in module.functions.iter().enumerate() {
        if fd.is_external || fd.blocks.is_empty() {
            continue;
        }
        let fid = FuncId::new(fi as u32);
        let f_cid = links.func_class(fid).unwrap_or(fd.class_id);
        let cjs_shape = cjs.shapes.get(&fid);
        let mut tmp_movs = None;
        let movs = func_movs(module, fd, cjs_shape, &mut tmp_movs);

        for &b in &fd.blocks {
            let Some(bb) = module.block(b) else { continue };
            for &iid in &bb.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                if let Op::Call {
                    callee,
                    kind: CallKind::Direct | CallKind::Dynamic,
                    ..
                } = &inst.op
                    && !ctx.call_has_body_callee(iid)
                {
                    unresolved_calls.push((iid, *callee));
                }

                let Some(ci) = next_carrier_id(carrier_insts.len()) else {
                    continue;
                };
                let watched_val = match &inst.op {
                    Op::Mov { src } if inst.result.is_some() => Some(*src),
                    Op::PutLexVar { value, kind, .. }
                        if *kind != LexEnvKind::Patch && !lex_env.env_ids_at(iid).is_empty() =>
                    {
                        Some(*value)
                    }
                    Op::StoreModuleVar { value, .. } => Some(*value),
                    Op::LoadProp { object, .. } if inst.result.is_some() => Some(*object),
                    Op::LoadPropDyn { object, key }
                        if inst.result.is_some() && const_string_sym(module, *key).is_some() =>
                    {
                        Some(*object)
                    }
                    Op::Call {
                        callee,
                        args,
                        kind: CallKind::Direct | CallKind::Dynamic,
                        ..
                    } if inst.result.is_some() && args.len() == 1 => {
                        let pc = movs.peel(*callee);
                        (interop_idx.classify_callee(Some(f_cid), pc).is_some()
                            || interop_idx.classify_callee(Some(fd.class_id), pc).is_some())
                        .then_some(args[0])
                    }
                    Op::Return { value: Some(rv) }
                        if cjs_shape
                            .is_some_and(|sh| peel_valid_func(module, sh, *rv).is_none()) =>
                    {
                        Some(*rv)
                    }
                    _ => cjs_shape.and_then(|sh| {
                        let st = cjs_store_parts(module, &inst.op)?;
                        (peel_valid_func(module, sh, st.value).is_none()
                            && (sh.is_direct_export(module, st.object, st.prop)
                                || sh.is_named_export(module, st.object, st.prop)))
                        .then_some(st.value)
                    }),
                };
                if let Some(val) = watched_val {
                    carrier_insts.push((fid, iid));
                    readers.add_val(val, ci);
                    continue;
                }
                if readers.index_common_op(inst, iid, f_cid, lex_env, links, ci) {
                    carrier_insts.push((fid, iid));
                } else if let Op::RequireModule { specifier } = &inst.op
                    && let Some(res) = inst.result
                {
                    let targets = links.resolve_require_module(module, Some(fid), *specifier);
                    if !targets.is_empty() {
                        let mut direct_fns = Vec::new();
                        for &efid in &targets {
                            push_reader(cjs_readers.entry(efid).or_default(), ci);
                            if let Some(ex) = cjs.exports_by_entry.get(&efid) {
                                extend_funcs_uncapped(&mut direct_fns, &ex.direct);
                            }
                        }
                        carrier_insts.push((fid, iid));
                        let mut seeded = false;
                        if let Some(rgid) = func_groups.intern(targets) {
                            seeded |= req_vals.entry(res).or_default().insert(rgid);
                        }
                        if !direct_fns.is_empty() {
                            seeded |= call_vals.entry(res).or_default().merge_slice(&direct_fns);
                        }
                        if seeded {
                            seed_vals.push(res);
                        }
                    }
                }
            }
        }
    }

    if seed_vals.is_empty() || unresolved_calls.is_empty() {
        return;
    }

    let mut lex_slots: DetHashMap<(u32, u16), CjsSlotState> = DetHashMap::default();
    let mut mod_slots: DetHashMap<ModuleSlotRef, CjsSlotState> = DetHashMap::default();
    let mut subscribed_cjs: DetHashSet<(u32, FuncId)> = DetHashSet::default();
    let mut worklist = readers.init_worklist(&seed_vals, carrier_insts.len());

    while let Some(ci) = worklist.pop() {
        let Some(&(fid, iid)) = carrier_insts.get(ci as usize) else {
            continue;
        };
        let Some(fd) = module.func(fid) else { continue };
        let Some(inst) = module.inst(iid) else {
            continue;
        };
        let f_cid = links.func_class(fid).unwrap_or(fd.class_id);
        if let Some(src) = single_passthrough_src(&inst.op) {
            if let Some(res) = inst.result
                && (forward_sat_set(&mut req_vals, src, res)
                    | forward_sat_set(&mut call_vals, src, res))
            {
                wake_readers(readers.val.get(&res), &mut worklist);
            }
            continue;
        }
        match &inst.op {
            Op::Phi { entries } => {
                if let Some(res) = inst.result {
                    let mut changed = false;
                    for entry in entries {
                        changed |= forward_sat_set(&mut req_vals, entry.value, res);
                        changed |= forward_sat_set(&mut call_vals, entry.value, res);
                    }
                    if changed {
                        wake_readers(readers.val.get(&res), &mut worklist);
                    }
                }
            }
            Op::PutLexVar {
                slot, value, kind, ..
            } if *kind != LexEnvKind::Patch => {
                let (ts, cs) = (req_vals.get(value), call_vals.get(value));
                if ts.is_some_and(|s| !s.is_empty()) || cs.is_some_and(|s| !s.is_empty()) {
                    for &eid in lex_env.env_ids_at(iid) {
                        let dst = lex_slots.entry((eid, *slot)).or_default();
                        let c = ts.is_some_and(|s| dst.reqs.merge_set(s))
                            | cs.is_some_and(|s| dst.calls.merge_set(s));
                        if c {
                            wake_readers(readers.lex.get(&(eid, *slot)), &mut worklist);
                        }
                    }
                }
            }
            Op::GetLexVar { slot, kind, .. } if *kind != LexEnvKind::Patch => {
                if let Some(res) = inst.result {
                    let mut changed = false;
                    for &eid in lex_env.env_ids_at(iid) {
                        if let Some(st) = lex_slots.get(&(eid, *slot)) {
                            changed |= merge_val_sat_set(&mut req_vals, res, &st.reqs)
                                | merge_val_sat_set(&mut call_vals, res, &st.calls);
                        }
                    }
                    if changed {
                        wake_readers(readers.val.get(&res), &mut worklist);
                    }
                }
            }
            Op::StoreModuleVar { index, value } => {
                let (ts, cs) = (req_vals.get(value), call_vals.get(value));
                if ts.is_some_and(|s| !s.is_empty()) || cs.is_some_and(|s| !s.is_empty()) {
                    let sr = ModuleSlotRef {
                        class_id: f_cid,
                        slot: *index,
                    };
                    let dst = mod_slots.entry(sr).or_default();
                    if ts.is_some_and(|s| dst.reqs.merge_set(s))
                        | cs.is_some_and(|s| dst.calls.merge_set(s))
                    {
                        wake_readers(readers.module.get(&sr), &mut worklist);
                    }
                }
            }
            Op::LoadModuleVar { index, kind } => {
                if let Some(res) = inst.result {
                    let mut changed = false;
                    for_each_loaded_mod_slot(links, f_cid, *index, kind.is_local(), |sr| {
                        if let Some(st) = mod_slots.get(&sr) {
                            changed |= merge_val_sat_set(&mut req_vals, res, &st.reqs)
                                | merge_val_sat_set(&mut call_vals, res, &st.calls);
                        }
                    });
                    if changed {
                        wake_readers(readers.val.get(&res), &mut worklist);
                    }
                }
            }
            Op::LoadProp { .. } | Op::LoadPropDyn { .. } => {
                if let Some(res) = inst.result
                    && let Some((object, psym)) = prop_key_sym(module, &inst.op)
                    && req_vals.get(&object).is_some_and(|s| !s.is_empty())
                {
                    let is_default = sym_str(module, psym) == "default";
                    let mut changed = is_default && forward_sat_set(&mut req_vals, object, res);
                    let mut prop_fns = Vec::new();
                    if let Some(rset) = req_vals.get(&object) {
                        rset.for_each_func(&func_groups, &cjs.all_entries, |efid| {
                            if subscribed_cjs.insert((ci, efid)) {
                                cjs_readers.entry(efid).or_default().push(ci);
                            }
                            if let Some(ex) = cjs.exports_by_entry.get(&efid) {
                                if let Some(fs) = ex.named.get(&psym) {
                                    extend_funcs_uncapped(&mut prop_fns, fs);
                                }
                                if is_default {
                                    extend_funcs_uncapped(&mut prop_fns, &ex.direct);
                                }
                            }
                        });
                    }
                    if !prop_fns.is_empty() {
                        changed |= call_vals.entry(res).or_default().merge_slice(&prop_fns);
                    }
                    if changed {
                        wake_readers(readers.val.get(&res), &mut worklist);
                    }
                }
            }
            Op::RequireModule { specifier } => {
                if let Some(res) = inst.result {
                    let mut direct_fns = Vec::new();
                    for efid in links.resolve_require_module(module, Some(fid), *specifier) {
                        if let Some(ex) = cjs.exports_by_entry.get(&efid) {
                            extend_funcs_uncapped(&mut direct_fns, &ex.direct);
                        }
                    }
                    if !direct_fns.is_empty()
                        && call_vals.entry(res).or_default().merge_slice(&direct_fns)
                    {
                        wake_readers(readers.val.get(&res), &mut worklist);
                    }
                }
            }
            _ => {
                if let Some(shape) = cjs.shapes.get(&fid) {
                    let direct_val = match &inst.op {
                        Op::Return { value: Some(rv) } => Some(*rv),
                        _ => cjs_store_parts(module, &inst.op).and_then(|st| {
                            if shape.is_direct_export(module, st.object, st.prop) {
                                Some(st.value)
                            } else {
                                let cs = call_slice(&call_vals, st.value, &cjs.all_callables);
                                if shape.is_named_export(module, st.object, st.prop)
                                    && !cs.is_empty()
                                    && extend_funcs_uncapped(
                                        cjs.exports_by_entry
                                            .entry(fid)
                                            .or_default()
                                            .named
                                            .entry(st.prop)
                                            .or_default(),
                                        cs,
                                    )
                                {
                                    wake_readers(cjs_readers.get(&fid), &mut worklist);
                                }
                                None
                            }
                        }),
                    };
                    if let Some(ev) = direct_val
                        && merge_cjs_callable_direct(
                            fid,
                            ci,
                            call_slice(&call_vals, ev, &cjs.all_callables).to_vec(),
                            req_vals.get(&ev),
                            &func_groups,
                            &mut cjs,
                            &mut subscribed_cjs,
                            &mut cjs_readers,
                        )
                    {
                        wake_readers(cjs_readers.get(&fid), &mut worklist);
                    }
                }
            }
        }
    }

    for (call_iid, callee) in unresolved_calls {
        let is_sat = call_vals.get(&callee).is_some_and(|s| s.saturated);
        let mut targets = call_slice(&call_vals, callee, &cjs.all_callables).to_vec();
        if !is_sat && let Some(rset) = req_vals.get(&callee) {
            rset.for_each_func(&func_groups, &cjs.all_entries, |efid| {
                if let Some(ex) = cjs.exports_by_entry.get(&efid) {
                    extend_funcs_uncapped(&mut targets, &ex.direct);
                }
            });
        }
        if !targets.is_empty() {
            let _ = extend_funcs_uncapped(gap_edges.entry(call_iid).or_default(), &targets);
        }
    }
}

fn call_slice<'a>(
    m: &'a DetHashMap<ValueId, CjsFuncSet>,
    v: ValueId,
    all: &'a [FuncId],
) -> &'a [FuncId] {
    m.get(&v).map_or(&[], |s| s.as_slice(all))
}

#[expect(
    clippy::too_many_arguments,
    reason = "CJS callable re-export merger expands interned require groups and updates subscriptions in place"
)]
fn merge_cjs_callable_direct(
    entry_func: FuncId,
    ci: u32,
    callables: Vec<FuncId>,
    reexport_reqs: Option<&GroupIdSet>,
    func_groups: &FuncGroupTable,
    cjs: &mut CjsCallableIndex,
    subscribed_cjs: &mut DetHashSet<(u32, FuncId)>,
    cjs_readers: &mut DetHashMap<FuncId, Vec<u32>>,
) -> bool {
    let mut changed = !callables.is_empty()
        && extend_funcs_uncapped(
            &mut cjs.exports_by_entry.entry(entry_func).or_default().direct,
            &callables,
        );
    if let Some(rset) = reexport_reqs {
        rset.for_each_func(func_groups, &cjs.all_entries, |target_efid| {
            if target_efid == entry_func {
                return;
            }
            if subscribed_cjs.insert((ci, target_efid)) {
                cjs_readers.entry(target_efid).or_default().push(ci);
            }
            if let Some(src_ex) = cjs.exports_by_entry.get(&target_efid).cloned() {
                let dst = cjs.exports_by_entry.entry(entry_func).or_default();
                changed |= extend_funcs_uncapped(&mut dst.direct, &src_ex.direct);
                for (psym, pfns) in src_ex.named {
                    changed |= extend_funcs_uncapped(dst.named.entry(psym).or_default(), &pfns);
                }
            }
        });
    }
    changed
}

fn collect_cjs_callable_exports(module: &Module) -> CjsCallableIndex {
    let mut cjs = CjsCallableIndex::default();
    for_each_cjs_factory(module, |efid, fd, shape, bag_roots| {
        cjs.all_entries.push(efid);
        let mut exp_info = CjsCallableExports::default();
        for bag_root in bag_roots {
            if let Some(fn_fid) = peel_valid_func(module, &shape, bag_root) {
                let _ = extend_funcs_uncapped(&mut exp_info.direct, &[fn_fid]);
            } else if let Some(ValueDef::Inst(iid)) = module.value(bag_root).map(|v| v.def)
                && let Some(Op::AllocObject { shape: obj_shape }) = module.inst(iid).map(|i| &i.op)
                && let Some(ConstView::ObjectLiteral(entries)) = module.consts.get(*obj_shape)
            {
                for entry in entries {
                    if let (Some(ConstView::String(ks)), Some(ConstView::MethodRef { func, .. })) =
                        (module.consts.get(entry.key), module.consts.get(entry.value))
                        && !sym_str(module, ks).is_empty()
                        && module
                            .func(func)
                            .is_some_and(|f| !f.is_external && !f.blocks.is_empty())
                    {
                        let _ =
                            extend_funcs_uncapped(exp_info.named.entry(ks).or_default(), &[func]);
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
                if let Some(st) = cjs_store_parts(module, &inst.op)
                    && shape.is_named_export(module, st.object, st.prop)
                    && let Some(fn_fid) = peel_valid_func(module, &shape, st.value)
                {
                    let _ = extend_funcs_uncapped(
                        exp_info.named.entry(st.prop).or_default(),
                        &[fn_fid],
                    );
                }
            }
        }
        if !exp_info.direct.is_empty() || !exp_info.named.is_empty() {
            extend_funcs_uncapped(&mut cjs.all_callables, &exp_info.direct);
            for fs in exp_info.named.values() {
                extend_funcs_uncapped(&mut cjs.all_callables, fs);
            }
            cjs.exports_by_entry.insert(efid, exp_info);
        }
        cjs.shapes.insert(efid, shape);
    });
    cjs
}

fn peel_valid_func(module: &Module, shape: &CjsFactoryShape, mut cur: ValueId) -> Option<FuncId> {
    for _ in 0..4 {
        cur = shape.movs.peel(cur);
        if let Some(ValueDef::Inst(iid)) = module.value(cur).map(|v| v.def)
            && let Some(
                Op::AllocClosure { func: s }
                | Op::DefineMethod { func: s, .. }
                | Op::CheckCast { val: s, .. }
                | Op::CreateGenerator { func: s }
                | Op::CreateAsyncGenerator { func: s },
            ) = module.inst(iid).map(|i| &i.op)
        {
            cur = *s;
            continue;
        }
        break;
    }
    let fid = peel_closure_func(module, cur)?;
    module
        .func(fid)
        .is_some_and(|fd| !fd.is_external && !fd.blocks.is_empty())
        .then_some(fid)
}

fn extend_funcs_uncapped(dst: &mut Vec<FuncId>, items: &[FuncId]) -> bool {
    if items.is_empty() {
        return false;
    }
    let prev = dst.len();
    dst.extend_from_slice(items);
    dst.sort_unstable();
    dst.dedup();
    dst.len() != prev
}
