//! Phase-1 and Phase-2 [`ReactiveTaintIndex`] builders for React Native
//! (`DeviceEventEmitter` / `NativeEventEmitter` event channels, `MMKV`
//! synchronous storage handles, and Metro/CommonJS callable export linking).

use std::collections::{BTreeMap, BTreeSet};

use erek_analysis::callgraph::{CandChannelOp, ChannelApiCall, ChannelDomain};
use erek_analysis::dataflow::{
    May, OpenFlags, SlotDomain, SlotFlowBuilder, SlotKey, const_string_sym,
};
use erek_ir::collections::{DenseId, DetHashMap};
use erek_ir::consts::ConstView;
use erek_ir::function::{Inst, ValueDef};
use erek_ir::id::{FuncId, InstId, Sym, ValueId};
use erek_ir::module::Module;
use erek_ir::op::{CallKind, Op};
use erek_ir::query::{CarrierPolicy, FuncValueRoots, ValueRoots, peel_closure_func_with_policy};
use erek_taint::gap::resolve_callback_funcs;
use erek_taint::platform::{ReactiveTaintBuildCtx, ReactiveTaintViewCtx};
use erek_taint::reactive::{
    ChannelValueOperand, ChannelValueWrite, DeclareWatchInfo, ReactiveTaintIndex,
    channel_sym_or_any,
};

use crate::lifecycle::resolve_rn_callee_name_indexed;
use crate::metro::{InteropCalleeIndex, sym_str};
use crate::reactive::{
    CjsFactoryShape, CustomSlotInterner, FuncGroupTable, REQ_GROUP_CAP, RnChannelDomains,
    cjs_store_parts, collect_mmkv_handle_values, for_each_cjs_factory, for_each_req_func,
    func_movs, is_interop_callee, prop_key_sym,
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
    let mut movs_cache: DetHashMap<FuncId, FuncValueRoots> = DetHashMap::default();

    for (&iid, api) in &ctx.reactive_model.channel_api_calls {
        let Some(fid) = ctx.links.inst_func(ctx.module, iid) else {
            continue;
        };
        match *api {
            ChannelApiCall::Write { domain, key, value } => {
                register_channel_write(&mut idx, iid, domain, key, value, true);
            }
            ChannelApiCall::Read { domain, key } => {
                register_channel_read(&mut idx, iid, fid, domain, key, true);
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
                        .map(|fd| FuncValueRoots::build(ctx.module, fd, CarrierPolicy::MOVS))
                        .unwrap_or_default()
                });
                if is_has_like_call(ctx.module, movs, iid) {
                    idx.confirmed_channel_has_calls.insert(iid);
                }
            }
        }
    }

    if !mmkv_new_sites.is_empty() && !ctx.reactive_model.cand_channel_handle_calls.is_empty() {
        let mut interop_idx = InteropCalleeIndex::new(ctx.module);
        let may_only_mmkv = collect_mmkv_handle_values(
            ctx.module,
            ctx.links,
            ctx.static_lex_env,
            &mut interop_idx,
            channels.async_storage,
            None,
        )
        .may_only;
        let roots = ValueRoots::build(ctx.module, CarrierPolicy::CHECK_CAST_AND_HOLE_GUARDS);

        for (&iid, cand) in &ctx.reactive_model.cand_channel_handle_calls {
            let site_info = ctx.oracle.site_info_at(cand.recv, iid);
            let oracle_definite = !site_info.has_unknown
                && !site_info.sites.is_empty()
                && site_info.sites.iter().all(|s| mmkv_new_sites.contains(&s));
            let oracle_may = ctx
                .oracle
                .known_sites_at(cand.recv, iid)
                .iter()
                .any(|s| mmkv_new_sites.contains(&s));
            let peeled_recv = roots.peel(cand.recv);
            let carrier_may =
                may_only_mmkv.contains(&cand.recv) || may_only_mmkv.contains(&peeled_recv);
            if !oracle_definite && !oracle_may && !carrier_may {
                continue;
            }
            if oracle_definite {
                match cand.op {
                    CandChannelOp::Write { key, value } => {
                        register_channel_write(&mut idx, iid, cand.domain, key, value, true);
                    }
                    CandChannelOp::Read { key } => {
                        register_channel_read(&mut idx, iid, cand.func, cand.domain, key, true);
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
            } else {
                match cand.op {
                    CandChannelOp::Write { key, value } => {
                        register_channel_write(&mut idx, iid, cand.domain, key, value, false);
                        idx.mark_uncertain_reactive_call(iid);
                    }
                    CandChannelOp::Read { key } => {
                        register_channel_read(&mut idx, iid, cand.func, cand.domain, key, false);
                        idx.mark_uncertain_reactive_call(iid);
                    }
                    CandChannelOp::Keys
                    | CandChannelOp::PrimitiveNoop
                    | CandChannelOp::Wrapper { .. } => {}
                }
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
    confirmed: bool,
) {
    let csym = channel_sym_or_any(domain, key);
    idx.channel_write_calls
        .entry(iid)
        .or_default()
        .push(ChannelValueOperand::new(csym, value));
    if confirmed {
        idx.confirmed_channel_writes.insert(iid, domain);
    }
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
    confirmed: bool,
) {
    let csym = channel_sym_or_any(domain, key);
    idx.channel_read_calls.insert(iid, csym);
    if confirmed {
        idx.confirmed_channel_reads.insert(iid, domain);
    }
    idx.channel_global_readers.push((csym, fid));
    if key.is_none() {
        idx.dynamic_domain_reader_funcs[domain.idx()].push(fid);
    }
}

fn is_has_like_call(module: &Module, movs: &FuncValueRoots, iid: InstId) -> bool {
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
        let movs = FuncValueRoots::build(module, fd, CarrierPolicy::MOVS);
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

const CJS_CALLABLE_CAP: usize = 64;

#[derive(Clone, Default, PartialEq, Eq)]
struct CjsSlotState {
    reqs: May<u32, OpenFlags>,
    calls: May<FuncId, OpenFlags>,
}

impl CjsSlotState {
    #[inline]
    fn from_calls(funcs: &[FuncId]) -> Self {
        Self {
            reqs: May::empty(),
            calls: May::from_items_capped(
                funcs.iter().copied(),
                CJS_CALLABLE_CAP,
                OpenFlags::OVERFLOW,
            ),
        }
    }

    #[inline]
    const fn is_bottom(&self) -> bool {
        self.reqs.is_bottom() && self.calls.is_bottom()
    }
}

struct CjsSlotDomain;

impl SlotDomain for CjsSlotDomain {
    type Fact = CjsSlotState;

    #[inline]
    fn is_bottom(&self, fact: &Self::Fact) -> bool {
        fact.is_bottom()
    }

    #[inline]
    fn join_from(&self, dst: &mut Self::Fact, src: &Self::Fact) -> bool {
        let c_reqs = dst
            .reqs
            .join_capped(&src.reqs, REQ_GROUP_CAP, OpenFlags::OVERFLOW);
        let c_calls = dst
            .calls
            .join_capped(&src.calls, CJS_CALLABLE_CAP, OpenFlags::OVERFLOW);
        c_reqs || c_calls
    }
}

struct WatchedCjsPropLoad {
    psym: Sym,
    is_default: bool,
    wired_overflow: bool,
    res: ValueId,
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
    let cjs = collect_cjs_callable_exports(module);
    if cjs.all_callables.is_empty() {
        return;
    }

    let roots = ValueRoots::build(module, CarrierPolicy::MOVS);
    let mut builder = SlotFlowBuilder::<CjsSlotState>::new();
    let mut slots = CustomSlotInterner::default();
    let mut func_groups = FuncGroupTable::default();
    let mut prop_loads: Vec<WatchedCjsPropLoad> = Vec::new();
    let mut prop_loads_by_obj: DetHashMap<ValueId, Vec<u32>> = DetHashMap::default();
    let mut unresolved_calls: Vec<(InstId, ValueId)> = Vec::new();
    let mut has_require_seed = false;

    for (&efid, exp_info) in &cjs.exports_by_entry {
        if !exp_info.direct.is_empty() {
            builder.seed(
                slots.cjs_direct(efid),
                CjsSlotState::from_calls(&exp_info.direct),
            );
        }
        for (&ks, fns) in &exp_info.named {
            if !fns.is_empty() {
                builder.seed(slots.cjs_named(efid, ks), CjsSlotState::from_calls(fns));
            }
        }
    }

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

                if builder
                    .add_standard_inst(module, links, lex_env, &roots, f_cid, iid, inst, false)
                {
                    continue;
                }

                match &inst.op {
                    Op::Call {
                        callee,
                        args,
                        kind: CallKind::Direct | CallKind::Dynamic,
                        ..
                    } => {
                        if let Some(res) = inst.result
                            && args.len() == 1
                            && is_interop_callee(
                                module,
                                links,
                                interop_idx,
                                fid,
                                f_cid,
                                fd.class_id,
                                movs.peel(*callee),
                            )
                        {
                            builder.add_copy(args[0], res);
                        }
                    }
                    Op::LoadProp { .. } | Op::LoadPropDyn { .. } => {
                        if let Some(res) = inst.result
                            && let Some((object, psym)) = prop_key_sym(module, &inst.op)
                        {
                            builder.mark_derived_value(res);
                            let load_idx = <u32 as DenseId>::from_index(prop_loads.len());
                            prop_loads.push(WatchedCjsPropLoad {
                                psym,
                                is_default: sym_str(module, psym) == "default",
                                wired_overflow: false,
                                res,
                            });
                            prop_loads_by_obj.entry(object).or_default().push(load_idx);
                        }
                    }
                    Op::RequireModule { specifier } => {
                        if let Some(res) = inst.result {
                            let targets =
                                links.resolve_require_module(module, Some(fid), *specifier);
                            if !targets.is_empty() {
                                builder.mark_derived_value(res);
                                for &efid in &targets {
                                    builder.add_edge(slots.cjs_direct(efid), SlotKey::Value(res));
                                }
                                if let Some(rgid) = func_groups.intern(targets) {
                                    builder.seed(
                                        SlotKey::Value(res),
                                        CjsSlotState {
                                            reqs: May::singleton(rgid),
                                            calls: May::empty(),
                                        },
                                    );
                                    has_require_seed = true;
                                }
                            }
                        }
                    }
                    _ => {
                        if let Some(shape) = cjs_shape {
                            if let Op::Return { value: Some(rv) } = &inst.op {
                                if peel_valid_func(module, shape, *rv).is_none() {
                                    builder.add_value_flow(*rv, slots.cjs_direct(fid));
                                }
                            } else if let Some(st) = cjs_store_parts(module, &inst.op)
                                && peel_valid_func(module, shape, st.value).is_none()
                            {
                                if shape.is_direct_export(module, st.object, st.prop) {
                                    builder.add_value_flow(st.value, slots.cjs_direct(fid));
                                } else if shape.is_named_export(module, st.object, st.prop) {
                                    builder.add_value_flow(st.value, slots.cjs_named(fid, st.prop));
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    if !has_require_seed || unresolved_calls.is_empty() {
        return;
    }

    let domain = CjsSlotDomain;
    let mut req_targets_buf: Vec<FuncId> = Vec::new();
    let flow = builder.solve_with_hook(module, &roots, &domain, |slot_key, runtime| {
        let SlotKey::Value(val) = slot_key else {
            return;
        };
        let Some(load_indices) = prop_loads_by_obj.get(&val) else {
            return;
        };
        let (is_overflow, has_reqs) = {
            let st = runtime.get(slot_key);
            (st.reqs.has_overflow(), st.reqs.has_any_candidate())
        };
        if !has_reqs {
            return;
        }
        let any_unwired = load_indices.iter().any(|&i| {
            prop_loads
                .get(i as usize)
                .is_some_and(|l| !l.wired_overflow)
        });
        req_targets_buf.clear();
        if any_unwired {
            for_each_req_func(
                &runtime.get(slot_key).reqs,
                &func_groups,
                &cjs.all_entries,
                |efid| req_targets_buf.push(efid),
            );
        }
        let has_default_load = load_indices
            .iter()
            .any(|&i| prop_loads.get(i as usize).is_some_and(|l| l.is_default));
        let reqs_only = has_default_load.then(|| CjsSlotState {
            reqs: runtime.get(slot_key).reqs.clone(),
            calls: May::empty(),
        });
        for &lidx in load_indices {
            let Some(load) = prop_loads.get_mut(lidx as usize) else {
                continue;
            };
            let dst = SlotKey::Value(load.res);
            if let Some(ref rf) = reqs_only
                && load.is_default
            {
                runtime.join_into(dst, rf);
            }
            if !load.wired_overflow {
                if is_overflow {
                    load.wired_overflow = true;
                }
                for &efid in &req_targets_buf {
                    runtime.add_edge(slots.cjs_named(efid, load.psym), dst);
                    if load.is_default {
                        runtime.add_edge(slots.cjs_direct(efid), dst);
                    }
                }
            }
        }
    });

    for (call_iid, callee) in unresolved_calls {
        let Some(st) = flow.value_peeled(&roots, callee) else {
            continue;
        };
        let targets = if st.calls.has_overflow() {
            cjs.all_callables.clone()
        } else {
            let mut out = st.calls.known.as_slice().to_vec();
            if st.reqs.has_any_candidate() {
                for_each_req_func(&st.reqs, &func_groups, &cjs.all_entries, |efid| {
                    let direct_calls = &flow.slot_or_bottom(slots.cjs_direct(efid)).calls;
                    let slice = if direct_calls.has_overflow() {
                        cjs.all_callables.as_slice()
                    } else {
                        direct_calls.known.as_slice()
                    };
                    let _ = extend_funcs_uncapped(&mut out, slice);
                });
            }
            out
        };
        if !targets.is_empty() {
            let _ = extend_funcs_uncapped(gap_edges.entry(call_iid).or_default(), &targets);
        }
    }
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

fn peel_valid_func(module: &Module, shape: &CjsFactoryShape, cur: ValueId) -> Option<FuncId> {
    let fid = peel_closure_func_with_policy(module, shape.movs.peel(cur), CarrierPolicy::CALLABLE)?;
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
