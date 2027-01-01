//! React Native `DeviceEventEmitter` / `NativeEventEmitter` ([`RnChannels::DEVICE_EVENT`])
//! and synchronous `MMKV` ([`RnChannels::ASYNC_STORAGE`]) [`ReactiveModelIndex`] builder
//! (`feature = "analysis"`).
//!
//! Allocates two logical [`ChannelRegistry`] domains via [`RnChannelDomains`]
//! (defaulting to `(DOMAIN_0, DOMAIN_1)` standalone, or dynamically shifted via
//! [`RnChannelDomains::allocate`] inside multi-platform compositions) governed by
//! [`RnChannels::CANARY_POLICY`]:
//! - [`RnChannels::DEVICE_EVENT`] (`"rn.device_event"`) — records
//!   `DeviceEventEmitter` / `RCTDeviceEventEmitter` / `NativeEventEmitter` `.emit`
//!   writes by constant event-name [`Sym`] (or dynamic-key wildcard) and marks
//!   listener management calls (`removeAllListeners`, `listenerCount`,
//!   `removeSubscription`) as [`ChannelApiCall::PrimitiveNoop`].
//! - [`RnChannels::ASYNC_STORAGE`] (`"rn.async_storage"`) — tracks `new MMKV(...)`
//!   and `createMMKV(...)` handle allocations across `Mov`, 1-argument interop
//!   wrapper `Call`, `Phi`, mapped [`StaticLexEnvIndex`] lexical slots, and
//!   [`ModuleLinkTable`] module slots via [`SlotFlowBuilder`] under
//!   [`MayDomain::closed_world`], classifying direct `set` / `getString` /
//!   `getNumber` / `getBoolean` / `getBuffer` / `getAllKeys` calls and
//!   registering unresolved receiver calls (including `this.<field>`, unmapped
//!   lexical loads, and mixed `Phi`s) in
//!   [`ReactiveModelIndex::cand_channel_handle_calls`] for Rung-2
//!   pointer-analysis resolution.
//! - Marks React class component instance properties (`props`, `state`, `context`,
//!   `refs`) as host-injected lifecycle properties on [`ReactiveModelIndex`].

use std::collections::{BTreeMap, BTreeSet, HashMap};

use erek_analysis::callgraph::reactive::{
    CandChannelHandleCall, CandChannelOp, ChannelApiCall, ChannelCanaryPolicy, ChannelDomain,
    ChannelRegistry, ReactiveModelIndex,
};
use erek_analysis::dataflow::{
    May, MayDomain, OpenFlags, SlotFlowBuilder, SlotKey, StaticLexEnvIndex, const_string_sym,
};
use erek_analysis::module_link::ModuleLinkTable;
use erek_ir::collections::{DenseId, DetHashMap, DetHashSet};
use erek_ir::frame::FrameSlots;
use erek_ir::function::{FunctionData, Inst, ValueDef};
use erek_ir::id::{ClassId, FuncId, InstId, Sym, ValueId};
use erek_ir::module::{Module, ModuleRecordKind};
use erek_ir::op::{CallKind, EnvBase, LexEnvKind, Op};
use erek_ir::query::{CarrierPolicy, FuncValueRoots, ValueRoots};

use crate::lifecycle::{discover_rn_entries, resolve_rn_callee_name_indexed};
use crate::metro::{InteropCalleeIndex, peel_closure_func, sym_str};

/// Logical [`ChannelRegistry`] identifiers and Rung-2 pointer-analysis canary
/// thresholds for React Native event and synchronous storage channels.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RnChannels;

impl RnChannels {
    /// Logical [`ChannelRegistry`] identifier for React Native `DeviceEventEmitter` /
    /// `NativeEventEmitter` event channels.
    pub const DEVICE_EVENT: &'static str = "rn.device_event";

    /// Logical [`ChannelRegistry`] identifier for React Native synchronous key-value
    /// storage channels (`MMKV`).
    pub const ASYNC_STORAGE: &'static str = "rn.async_storage";

    /// React Native `DeviceEventEmitter` / `NativeEventEmitter` and `MMKV`
    /// canary thresholds for Rung-2 pointer analysis (`64` catch-all writes,
    /// `8` dynamic-key writes).
    pub const CANARY_POLICY: ChannelCanaryPolicy = ChannelCanaryPolicy {
        max_exact_catchall_writes: 64,
        max_exact_wildcard_writes: 8,
    };
}

/// Dynamically allocated [`ChannelDomain`] slots for React Native event-bus and
/// synchronous storage channels, supporting standalone `(DOMAIN_0, DOMAIN_1)`
/// defaults or disjoint slot allocation via [`RnChannelDomains::allocate`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RnChannelDomains {
    /// Event-bus channel domain (`DeviceEventEmitter` / `NativeEventEmitter`).
    pub device_event: ChannelDomain,
    /// Synchronous storage channel domain (`MMKV`).
    pub async_storage: ChannelDomain,
}

impl RnChannelDomains {
    /// Allocate disjoint `device_event` and `async_storage` [`ChannelDomain`]
    /// slots from `registry`, returning `None` if `registry` has fewer than 2 free slots.
    pub fn allocate(registry: &mut ChannelRegistry) -> Option<Self> {
        let device_event = registry.register(RnChannels::DEVICE_EVENT)?;
        let async_storage = registry.register(RnChannels::ASYNC_STORAGE)?;
        Some(Self {
            device_event,
            async_storage,
        })
    }
}

impl Default for RnChannelDomains {
    fn default() -> Self {
        let mut registry = ChannelRegistry::new();
        Self::allocate(&mut registry).unwrap_or(Self {
            device_event: ChannelDomain::DOMAIN_0,
            async_storage: ChannelDomain::DOMAIN_1,
        })
    }
}

const MMKV_HANDLE_METHODS: &[&str] = &[
    "set",
    "getString",
    "getNumber",
    "getBoolean",
    "getBuffer",
    "getAllKeys",
    "contains",
    "delete",
    "remove",
    "clearAll",
];

/// Build the whole-module React Native [`ReactiveModelIndex`] using a freshly
/// constructed [`StaticLexEnvIndex`] and [`RnChannelDomains::default()`].
#[must_use]
pub fn build_rn_reactive_index(module: &Module, links: &ModuleLinkTable) -> ReactiveModelIndex {
    let lex_env = StaticLexEnvIndex::build(module, links);
    build_rn_reactive_index_with_lex_env(module, links, &lex_env)
}

/// Build the whole-module React Native [`ReactiveModelIndex`] reusing `lex_env`
/// and [`RnChannelDomains::default()`].
#[must_use]
pub fn build_rn_reactive_index_with_lex_env(
    module: &Module,
    links: &ModuleLinkTable,
    lex_env: &StaticLexEnvIndex,
) -> ReactiveModelIndex {
    build_rn_reactive_index_with_lex_env_and_channels(
        module,
        links,
        lex_env,
        RnChannelDomains::default(),
    )
}

/// Build the whole-module React Native [`ReactiveModelIndex`] reusing `lex_env`
/// and bound `channels`.
#[must_use]
pub fn build_rn_reactive_index_with_lex_env_and_channels(
    module: &Module,
    links: &ModuleLinkTable,
    lex_env: &StaticLexEnvIndex,
    channels: RnChannelDomains,
) -> ReactiveModelIndex {
    let mut model =
        ReactiveModelIndex::from_es_accessors_with_links_and_lex_env(module, links, lex_env);
    let _ = model.channel_registry.register(RnChannels::DEVICE_EVENT);
    let _ = model.channel_registry.register(RnChannels::ASYNC_STORAGE);

    // 1. Pre-intern/collect MMKV handle method symbols and host-injected `props`.
    for si in 0..module.sym.len() {
        let sym = Sym::new(si as u32);
        if let Some(s) = module.sym.resolve(sym) {
            if MMKV_HANDLE_METHODS.contains(&s) {
                model.channel_handle_method_syms.insert(sym);
            }
            if matches!(s, "props" | "context" | "refs" | "state") {
                model.host_injected_inst_props.insert(sym);
                model.host_lifecycle_base_props.insert(sym);
            }
        }
    }

    // 2. Discover MMKV handle allocations (`new MMKV(...)` / `createMMKV(...)`)
    //    and propagate handle values across `Mov` / `Phi` / `LexVar` / `ModuleVar`.
    let mut interop_idx = InteropCalleeIndex::new(module);
    let mmkv_vals = collect_mmkv_handle_values(
        module,
        links,
        lex_env,
        &mut interop_idx,
        channels.async_storage,
        Some(&mut model.channel_api_calls),
    );

    // 3. Classify `DeviceEventEmitter` / `NativeEventEmitter` (`channels.device_event`)
    //    and `MMKV` (`channels.async_storage`) API calls.
    let mut writer_sets: [BTreeSet<FuncId>; ChannelDomain::COUNT] =
        std::array::from_fn(|_| BTreeSet::new());
    let mut dyn_writer_sets: [BTreeSet<FuncId>; ChannelDomain::COUNT] =
        std::array::from_fn(|_| BTreeSet::new());
    let mut writers_by_key: [BTreeMap<Sym, BTreeSet<FuncId>>; ChannelDomain::COUNT] =
        std::array::from_fn(|_| BTreeMap::new());
    let mut has_dyn_read = [false; ChannelDomain::COUNT];
    let mut write_counts = [0usize; ChannelDomain::COUNT];
    let mut dyn_write_counts = [0usize; ChannelDomain::COUNT];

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
                            args,
                            kind: CallKind::Direct | CallKind::Dynamic,
                            ..
                        },
                    ..
                }) = module.inst(iid)
                else {
                    continue;
                };
                if model.channel_api_calls.contains_key(&iid) {
                    continue;
                }

                let resolve_key = |kv: ValueId| -> Option<Sym> {
                    const_string_sym(module, kv)
                        .or_else(|| model.const_strings.const_string_sym(module, kv))
                };

                let pc = movs.peel(*callee);
                // Direct or imported `DeviceEventEmitter` / `NativeEventEmitter` / static `MMKV` calls.
                if let Some(cname) =
                    resolve_rn_callee_name_indexed(module, links, &mut interop_idx, fid, pc)
                {
                    match cname.as_str() {
                        "DeviceEventEmitter.emit"
                        | "RCTDeviceEventEmitter.emit"
                        | "NativeEventEmitter.emit"
                        | "EventEmitter.emit" => {
                            if let (Some(&kv), Some(&val)) = (args.first(), args.get(1)) {
                                let key = resolve_key(kv);
                                record_write(
                                    &mut model.channel_api_calls,
                                    &mut writer_sets,
                                    &mut dyn_writer_sets,
                                    &mut writers_by_key,
                                    &mut write_counts,
                                    &mut dyn_write_counts,
                                    iid,
                                    fid,
                                    channels.device_event,
                                    key,
                                    val,
                                );
                            }
                            continue;
                        }
                        "DeviceEventEmitter.removeAllListeners"
                        | "DeviceEventEmitter.listenerCount"
                        | "DeviceEventEmitter.removeSubscription"
                        | "RCTDeviceEventEmitter.removeAllListeners"
                        | "NativeEventEmitter.removeAllListeners"
                        | "NativeEventEmitter.listenerCount"
                        | "EventEmitter.removeAllListeners" => {
                            model
                                .channel_api_calls
                                .insert(iid, ChannelApiCall::PrimitiveNoop);
                            continue;
                        }
                        "MMKV.set" => {
                            if let (Some(&kv), Some(&val)) = (args.first(), args.get(1)) {
                                let key = resolve_key(kv);
                                record_write(
                                    &mut model.channel_api_calls,
                                    &mut writer_sets,
                                    &mut dyn_writer_sets,
                                    &mut writers_by_key,
                                    &mut write_counts,
                                    &mut dyn_write_counts,
                                    iid,
                                    fid,
                                    channels.async_storage,
                                    key,
                                    val,
                                );
                            }
                            continue;
                        }
                        "MMKV.getString" | "MMKV.getNumber" | "MMKV.getBoolean"
                        | "MMKV.getBuffer" => {
                            if let Some(&kv) = args.first() {
                                let key = resolve_key(kv);
                                if key.is_none() {
                                    has_dyn_read[channels.async_storage.idx()] = true;
                                }
                                model.channel_api_calls.insert(
                                    iid,
                                    ChannelApiCall::Read {
                                        domain: channels.async_storage,
                                        key,
                                    },
                                );
                            }
                            continue;
                        }
                        "MMKV.getAllKeys" => {
                            model.channel_api_calls.insert(iid, ChannelApiCall::Keys);
                            continue;
                        }
                        "MMKV.contains" | "MMKV.delete" | "MMKV.remove" | "MMKV.clearAll" => {
                            model
                                .channel_api_calls
                                .insert(iid, ChannelApiCall::PrimitiveNoop);
                            continue;
                        }
                        _ => {}
                    }
                }

                // Instance method calls (`storage.set(...)`, `storage.getString(...)`) on MMKV handles.
                let Some(ValueDef::Inst(load_iid)) = module.value(pc).map(|v| v.def) else {
                    continue;
                };
                let Some(Op::LoadProp { object, name }) = module.inst(load_iid).map(|i| &i.op)
                else {
                    continue;
                };
                let mname = sym_str(module, *name);
                if !MMKV_HANDLE_METHODS.contains(&mname) {
                    continue;
                }
                let recv = movs.peel(*object);

                if mmkv_vals.definite.contains(&recv) || mmkv_vals.definite.contains(object) {
                    match mname {
                        "set" => {
                            if let (Some(&kv), Some(&val)) = (args.first(), args.get(1)) {
                                let key = resolve_key(kv);
                                record_write(
                                    &mut model.channel_api_calls,
                                    &mut writer_sets,
                                    &mut dyn_writer_sets,
                                    &mut writers_by_key,
                                    &mut write_counts,
                                    &mut dyn_write_counts,
                                    iid,
                                    fid,
                                    channels.async_storage,
                                    key,
                                    val,
                                );
                            }
                        }
                        "getString" | "getNumber" | "getBoolean" | "getBuffer" => {
                            if let Some(&kv) = args.first() {
                                let key = resolve_key(kv);
                                if key.is_none() {
                                    has_dyn_read[channels.async_storage.idx()] = true;
                                }
                                model.channel_api_calls.insert(
                                    iid,
                                    ChannelApiCall::Read {
                                        domain: channels.async_storage,
                                        key,
                                    },
                                );
                            }
                        }
                        "getAllKeys" => {
                            model.channel_api_calls.insert(iid, ChannelApiCall::Keys);
                        }
                        _ => {
                            model
                                .channel_api_calls
                                .insert(iid, ChannelApiCall::PrimitiveNoop);
                        }
                    }
                } else {
                    // Register candidate handle call for Rung-2 PTA dynamic resolution.
                    let cand_op = match mname {
                        "set" => {
                            let Some(&kv) = args.first() else { continue };
                            let Some(&val) = args.get(1) else { continue };
                            CandChannelOp::Write {
                                key: resolve_key(kv),
                                value: val,
                            }
                        }
                        "getString" | "getNumber" | "getBoolean" | "getBuffer" => {
                            let Some(&kv) = args.first() else { continue };
                            CandChannelOp::Read {
                                key: resolve_key(kv),
                            }
                        }
                        "getAllKeys" => CandChannelOp::Keys,
                        _ => CandChannelOp::PrimitiveNoop,
                    };
                    model.cand_channel_handle_loads.insert(load_iid, recv);
                    model.cand_channel_handle_calls.insert(
                        iid,
                        CandChannelHandleCall {
                            func: fid,
                            domain: channels.async_storage,
                            load_inst: load_iid,
                            recv,
                            method_sym: *name,
                            op: cand_op,
                        },
                    );
                }
            }
        }
    }

    model.all_channel_writer_funcs =
        writer_sets.map(|s| s.into_iter().collect::<Vec<_>>().into_boxed_slice());
    model.dyn_channel_writer_funcs =
        dyn_writer_sets.map(|s| s.into_iter().collect::<Vec<_>>().into_boxed_slice());
    model.channel_writer_funcs_by_key = writers_by_key.map(|m| {
        m.into_iter()
            .map(|(k, s)| {
                let v: Vec<FuncId> = s.into_iter().collect();
                (k, v.into_boxed_slice())
            })
            .collect::<HashMap<_, _>>()
    });
    model.has_any_dyn_channel_read = has_dyn_read;
    model.channel_write_site_count = write_counts;
    model.dyn_channel_write_site_count = dyn_write_counts;

    let mut entry_set: BTreeSet<FuncId> = BTreeSet::new();
    for entry in discover_rn_entries(module, links, None) {
        if module.func(entry.primary_func).is_some() {
            entry_set.insert(entry.primary_func);
        }
        if let Some(pfid) = entry.provider_func {
            entry_set.insert(pfid);
        }
        for fids in entry.methods.values() {
            entry_set.extend(fids.iter().copied());
        }
    }
    model.lifecycle_entry_funcs = entry_set.into_iter().collect();
    model.rebuild_derived_tables();
    model
}

#[expect(
    clippy::too_many_arguments,
    reason = "channel write recorder updates parallel domain sets and counters in place"
)]
fn record_write(
    api_calls: &mut BTreeMap<InstId, ChannelApiCall>,
    writer_sets: &mut [BTreeSet<FuncId>; ChannelDomain::COUNT],
    dyn_writer_sets: &mut [BTreeSet<FuncId>; ChannelDomain::COUNT],
    writers_by_key: &mut [BTreeMap<Sym, BTreeSet<FuncId>>; ChannelDomain::COUNT],
    write_counts: &mut [usize; ChannelDomain::COUNT],
    dyn_write_counts: &mut [usize; ChannelDomain::COUNT],
    iid: InstId,
    fid: FuncId,
    domain: ChannelDomain,
    key: Option<Sym>,
    value: ValueId,
) {
    let di = domain.idx();
    writer_sets[di].insert(fid);
    write_counts[di] += 1;
    if let Some(k) = key {
        writers_by_key[di].entry(k).or_default().insert(fid);
    } else {
        dyn_writer_sets[di].insert(fid);
        dyn_write_counts[di] += 1;
    }
    api_calls.insert(iid, ChannelApiCall::Write { domain, key, value });
}

pub(crate) fn func_movs<'a>(
    m: &Module,
    fd: &FunctionData,
    sh: Option<&'a CjsFactoryShape>,
    slot: &'a mut Option<FuncValueRoots>,
) -> &'a FuncValueRoots {
    sh.map_or_else(
        || &*slot.insert(FuncValueRoots::build(m, fd, CarrierPolicy::MOVS)),
        |s| &s.movs,
    )
}

#[derive(Default)]
pub(crate) struct CjsFactoryShape {
    pub(crate) movs: FuncValueRoots,
    pub(crate) module_vals: DetHashSet<ValueId>,
    pub(crate) exports_vals: DetHashSet<ValueId>,
    pub(crate) export_bag_objs: DetHashSet<ValueId>,
}

impl CjsFactoryShape {
    pub(crate) fn scan(module: &Module, fd: &FunctionData) -> (Self, Vec<ValueId>) {
        let h = FrameSlots::of(module, fd).formal_offset();
        let formal_count = fd.params.len().saturating_sub(h);
        let mut shape = Self {
            movs: FuncValueRoots::build(module, fd, CarrierPolicy::MOVS),
            ..Self::default()
        };
        let slots = if formal_count >= 6 {
            Some((h + 4, h + 5))
        } else if formal_count >= 3 {
            Some((h + 2, h))
        } else {
            None
        };
        if let Some((mi, ei)) = slots {
            if let Some(&mv) = fd.params.get(mi) {
                shape.module_vals.insert(mv);
            }
            if let Some(&ev) = fd.params.get(ei) {
                shape.exports_vals.insert(ev);
            }
        }
        let mut bag_roots = Vec::new();
        for &b in &fd.blocks {
            let Some(bb) = module.block(b) else { continue };
            for &iid in &bb.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                if matches!(inst.op, Op::LoadProp { .. } | Op::LoadPropDyn { .. })
                    && let Some((obj, psym)) = prop_key_sym(module, &inst.op)
                    && shape.is_direct_export(module, obj, psym)
                    && let Some(res) = inst.result
                {
                    shape.exports_vals.insert(res);
                    continue;
                }
                let bag_val = match &inst.op {
                    Op::Return { value: Some(rv) } => Some(*rv),
                    op => cjs_store_parts(module, op)
                        .filter(|st| shape.is_direct_export(module, st.object, st.prop))
                        .map(|st| st.value),
                };
                if let Some(bv) = bag_val
                    && shape.export_bag_objs.insert(shape.movs.peel(bv))
                {
                    bag_roots.push(shape.movs.peel(bv));
                }
            }
        }
        (shape, bag_roots)
    }

    pub(crate) fn is_direct_export(&self, module: &Module, obj: ValueId, prop: Sym) -> bool {
        sym_str(module, prop) == "exports" && self.module_vals.contains(&self.movs.peel(obj))
    }

    pub(crate) fn is_named_export(&self, module: &Module, obj: ValueId, prop: Sym) -> bool {
        let po = self.movs.peel(obj);
        !sym_str(module, prop).is_empty()
            && !self.is_direct_export(module, obj, prop)
            && (self.exports_vals.contains(&po) || self.export_bag_objs.contains(&po))
    }
}

pub(crate) fn for_each_cjs_factory(
    module: &Module,
    mut visit: impl FnMut(FuncId, &FunctionData, CjsFactoryShape, Vec<ValueId>),
) {
    let mut seen: DetHashSet<FuncId> = DetHashSet::default();
    for rec in &module.module_records {
        if matches!(
            rec.kind,
            ModuleRecordKind::Metro { .. } | ModuleRecordKind::Cjs { .. }
        ) && let Some(efid) = rec.entry_func
            && let Some(fd) = module.func(efid)
            && !fd.is_external
            && !fd.blocks.is_empty()
            && seen.insert(efid)
        {
            let (shape, bag_roots) = CjsFactoryShape::scan(module, fd);
            visit(efid, fd, shape, bag_roots);
        }
    }
}

pub(crate) fn prop_key_sym(module: &Module, op: &Op) -> Option<(ValueId, Sym)> {
    match op {
        Op::LoadProp { object, name }
        | Op::StoreProp { object, name, .. }
        | Op::StoreOwnPropName { object, name, .. } => Some((*object, *name)),
        Op::LoadPropDyn { object, key }
        | Op::StorePropDyn { object, key, .. }
        | Op::StoreOwnPropDyn { object, key, .. } => {
            const_string_sym(module, *key).map(|sym| (*object, sym))
        }
        _ => None,
    }
}

pub(crate) struct PropStore {
    pub(crate) object: ValueId,
    pub(crate) prop: Sym,
    pub(crate) value: ValueId,
}

pub(crate) fn cjs_store_parts(module: &Module, op: &Op) -> Option<PropStore> {
    let (object, prop, value) = match *op {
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
        } => (object, name, value),
        Op::DefineMethod {
            object, name, func, ..
        } => (object, name, func),
        Op::StorePropDyn { object, key, value }
        | Op::StoreOwnPropDyn {
            object, key, value, ..
        } => (object, const_string_sym(module, key)?, value),
        _ => return None,
    };
    Some(PropStore {
        object,
        prop,
        value,
    })
}

pub(crate) fn is_this_param(module: &Module, fd: &FunctionData, val: ValueId) -> bool {
    match module.value(val).map(|v| v.def) {
        Some(ValueDef::Param(slot)) => {
            FrameSlots::of(module, fd).this_index() == Some(slot as usize)
        }
        _ => false,
    }
}

pub(crate) fn is_interop_callee(
    module: &Module,
    links: &ModuleLinkTable,
    interop_idx: &mut InteropCalleeIndex<'_>,
    caller: FuncId,
    owner_cid: ClassId,
    fd_cid: ClassId,
    callee: ValueId,
) -> bool {
    if interop_idx
        .classify_callee(Some(owner_cid), callee)
        .is_some()
        || (fd_cid != owner_cid && interop_idx.classify_callee(Some(fd_cid), callee).is_some())
    {
        return true;
    }
    if let Some(target_fid) = peel_closure_func(module, callee)
        && let Some(fd) = module.func(target_fid)
        && is_interop_wrapper_name(sym_str(module, fd.name))
    {
        return true;
    }
    resolve_rn_callee_name_indexed(module, links, interop_idx, caller, callee)
        .is_some_and(|c| is_interop_wrapper_name(&c))
}

fn is_interop_wrapper_name(name: &str) -> bool {
    matches!(
        name,
        "_interopRequireDefault"
            | "_interopRequireWildcard"
            | "interopRequireDefault"
            | "interopRequireWildcard"
            | "importDefault"
            | "importAll"
            | "_$$_IMPORT_DEFAULT"
            | "_$$_IMPORT_ALL"
    ) || name.ends_with("._interopRequireDefault")
        || name.ends_with("._interopRequireWildcard")
        || name.ends_with(".interopRequireDefault")
        || name.ends_with(".interopRequireWildcard")
        || name.ends_with(".importDefault")
        || name.ends_with(".importAll")
}

#[derive(Default)]
pub(crate) struct CustomSlotInterner {
    next_id: u32,
    class_props: DetHashMap<(ClassId, Sym), u32>,
    cjs_direct: DetHashMap<FuncId, u32>,
    cjs_named: DetHashMap<(FuncId, Sym), u32>,
}

impl CustomSlotInterner {
    fn alloc_id(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id = DenseId::from_index((id as usize) + 1);
        id
    }

    #[inline]
    pub(crate) fn class_prop(&mut self, class_id: ClassId, prop: Sym) -> SlotKey {
        if let Some(&id) = self.class_props.get(&(class_id, prop)) {
            return SlotKey::Custom(id);
        }
        let id = self.alloc_id();
        self.class_props.insert((class_id, prop), id);
        SlotKey::Custom(id)
    }

    #[inline]
    pub(crate) fn cjs_direct(&mut self, entry_func: FuncId) -> SlotKey {
        if let Some(&id) = self.cjs_direct.get(&entry_func) {
            return SlotKey::Custom(id);
        }
        let id = self.alloc_id();
        self.cjs_direct.insert(entry_func, id);
        SlotKey::Custom(id)
    }

    #[inline]
    pub(crate) fn cjs_named(&mut self, entry_func: FuncId, prop: Sym) -> SlotKey {
        if let Some(&id) = self.cjs_named.get(&(entry_func, prop)) {
            return SlotKey::Custom(id);
        }
        let id = self.alloc_id();
        self.cjs_named.insert((entry_func, prop), id);
        SlotKey::Custom(id)
    }
}

pub(crate) const REQ_GROUP_CAP: usize = 32;

#[derive(Default)]
pub(crate) struct FuncGroupTable {
    groups: Vec<Vec<FuncId>>,
    intern: BTreeMap<Vec<FuncId>, u32>,
}

impl FuncGroupTable {
    pub(crate) fn intern(&mut self, mut members: Vec<FuncId>) -> Option<u32> {
        if members.is_empty() {
            return None;
        }
        members.sort_unstable();
        members.dedup();
        if let Some(&gid) = self.intern.get(&members) {
            return Some(gid);
        }
        let gid = u32::try_from(self.groups.len()).ok()?;
        self.groups.push(members.clone());
        self.intern.insert(members, gid);
        Some(gid)
    }

    pub(crate) fn members(&self, gid: u32) -> &[FuncId] {
        self.groups.get(gid as usize).map_or(&[], Vec::as_slice)
    }
}

pub(crate) fn for_each_req_func(
    reqs: &May<u32, OpenFlags>,
    groups: &FuncGroupTable,
    all_entries: &[FuncId],
    mut visit: impl FnMut(FuncId),
) {
    if reqs.has_overflow() {
        for &efid in all_entries {
            visit(efid);
        }
    } else {
        for &gid in reqs.known.as_slice() {
            for &efid in groups.members(gid) {
                visit(efid);
            }
        }
    }
}

const MMKV_HANDLE_SITE_CAP: usize = 16;

#[derive(Default)]
pub(crate) struct MmkvHandleValues {
    pub(crate) definite: DetHashSet<ValueId>,
    pub(crate) may_only: DetHashSet<ValueId>,
}

pub(crate) fn collect_mmkv_handle_values(
    module: &Module,
    links: &ModuleLinkTable,
    lex_env: &StaticLexEnvIndex,
    interop_idx: &mut InteropCalleeIndex<'_>,
    storage_domain: ChannelDomain,
    mut channel_api_calls: Option<&mut BTreeMap<InstId, ChannelApiCall>>,
) -> MmkvHandleValues {
    let roots = ValueRoots::build(module, CarrierPolicy::MOVS);
    let mut builder = SlotFlowBuilder::<May<InstId, OpenFlags>>::new();
    let mut has_seed = false;

    for (fi, fd) in module.functions.iter().enumerate() {
        if fd.is_external || fd.blocks.is_empty() {
            continue;
        }
        let fid = FuncId::new(fi as u32);
        let f_cid = links.func_class(fid).unwrap_or(fd.class_id);
        for &b in &fd.blocks {
            let Some(bb) = module.block(b) else { continue };
            for &iid in &bb.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                match &inst.op {
                    Op::Call {
                        callee, args, kind, ..
                    } => {
                        let pc = roots.peel(*callee);
                        let cname =
                            resolve_rn_callee_name_indexed(module, links, interop_idx, fid, pc);
                        let is_alloc = match kind {
                            CallKind::New | CallKind::NewSpread => matches!(
                                cname.as_deref(),
                                Some("MMKV" | "react-native-mmkv" | "react-native-mmkv.MMKV")
                            ),
                            CallKind::Direct | CallKind::Dynamic => matches!(
                                cname.as_deref(),
                                Some(
                                    "createMMKV"
                                        | "MMKV.createMMKV"
                                        | "react-native-mmkv.createMMKV"
                                )
                            ),
                            _ => false,
                        };
                        if is_alloc {
                            if let Some(calls) = channel_api_calls.as_deref_mut() {
                                calls.insert(
                                    iid,
                                    ChannelApiCall::NewHandle {
                                        domain: storage_domain,
                                        init_obj: None,
                                    },
                                );
                            }
                            if let Some(res) = inst.result {
                                builder.seed_base_value(res, May::singleton(iid));
                                has_seed = true;
                            }
                        } else if let Some(res) = inst.result
                            && matches!(kind, CallKind::Direct | CallKind::Dynamic)
                            && args.len() == 1
                            && is_interop_callee(
                                module,
                                links,
                                interop_idx,
                                fid,
                                f_cid,
                                fd.class_id,
                                pc,
                            )
                        {
                            builder.add_copy(args[0], res);
                        }
                    }
                    Op::Mov { src }
                    | Op::ThrowUndefinedIfHole { value: src, .. }
                    | Op::ThrowUndefinedIfHoleWithName { value: src, .. } => {
                        if let Some(res) = inst.result {
                            builder.add_copy(*src, res);
                        }
                    }
                    Op::Phi { entries } => {
                        if let Some(res) = inst.result {
                            builder.add_phi(entries, res);
                        }
                    }
                    Op::PutLexVar {
                        slot, value, kind, ..
                    } if *kind != LexEnvKind::Patch => {
                        let eids = lex_env.env_ids_at(iid);
                        if !eids.is_empty() {
                            builder.add_lex_put_eids(
                                module, &roots, f_cid, *kind, *slot, *value, eids,
                            );
                        }
                    }
                    Op::GetLexVar {
                        env, slot, kind, ..
                    } if *kind != LexEnvKind::Patch => {
                        if let Some(res) = inst.result {
                            let eids = lex_env.env_ids_at(iid);
                            if !eids.is_empty() {
                                builder.add_lex_get_eids(
                                    f_cid,
                                    *kind,
                                    *slot,
                                    matches!(env, EnvBase::Value(_)),
                                    res,
                                    eids,
                                );
                            }
                        }
                    }
                    Op::StoreModuleVar { index, value } => {
                        builder.add_module_store(module, &roots, f_cid, *index, *value);
                    }
                    Op::LoadModuleVar { index, kind } => {
                        if let Some(res) = inst.result {
                            builder.add_module_load(links, f_cid, *index, kind.is_local(), res);
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    if !has_seed {
        return MmkvHandleValues::default();
    }

    let domain = MayDomain::<InstId>::closed_world(MMKV_HANDLE_SITE_CAP)
        .with_unstored_flags(OpenFlags::NULLISH);
    let flow = builder.solve(module, &roots, &domain);
    let mut out = MmkvHandleValues::default();
    for (val, fact) in flow.iter_values() {
        if fact.has_any_candidate() {
            if !fact.has_escaped() && !fact.has_external() {
                out.definite.insert(val);
            } else {
                out.may_only.insert(val);
            }
        }
    }
    out
}
