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
//!   and `createMMKV(...)` handle allocations across `Mov`, `Phi`,
//!   [`StaticLexEnvIndex`] lexical slots, and [`ModuleLinkTable`] module slots,
//!   classifying direct `set` / `getString` / `getNumber` / `getBoolean` /
//!   `getBuffer` / `getAllKeys` calls and registering unresolved receiver calls in
//!   [`ReactiveModelIndex::cand_channel_handle_calls`] for Rung-2 pointer-analysis
//!   resolution.
//! - Marks React class component instance properties (`props`, `state`, `context`,
//!   `refs`) as host-injected lifecycle properties on [`ReactiveModelIndex`].

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use erek_analysis::callgraph::reactive::{
    CandChannelHandleCall, CandChannelOp, ChannelApiCall, ChannelCanaryPolicy, ChannelDomain,
    ChannelRegistry, ReactiveModelIndex,
};
use erek_analysis::dataflow::{StaticLexEnvIndex, const_string_sym, peel_movs};
use erek_analysis::module_link::{ModuleLinkTable, ModuleSlotRef};
use erek_ir::function::{Inst, ValueDef};
use erek_ir::id::{ClassId, FuncId, InstId, Sym, ValueId};
use erek_ir::module::Module;
use erek_ir::op::{CallKind, LexEnvKind, Op};

use crate::lifecycle::{discover_rn_entries, resolve_rn_callee_name_indexed};
use crate::metro::{InteropCalleeIndex, sym_str};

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
        &mut model.channel_api_calls,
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

                // Direct or imported `DeviceEventEmitter` / `NativeEventEmitter` / static `MMKV` calls.
                if let Some(cname) =
                    resolve_rn_callee_name_indexed(module, links, &mut interop_idx, fid, *callee)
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
                let pc = peel_movs(module, *callee);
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
                let recv = peel_movs(module, *object);

                if mmkv_vals.contains(&recv) || mmkv_vals.contains(object) {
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

pub(crate) fn collect_mmkv_handle_values(
    module: &Module,
    links: &ModuleLinkTable,
    lex_env: &StaticLexEnvIndex,
    interop_idx: &mut InteropCalleeIndex<'_>,
    storage_domain: ChannelDomain,
    channel_api_calls: &mut BTreeMap<InstId, ChannelApiCall>,
) -> HashSet<ValueId> {
    let mut handle_vals: HashSet<ValueId> = HashSet::new();
    let mut lex_slots: HashSet<(u32, u16)> = HashSet::new();
    let mut mod_slots: HashSet<ModuleSlotRef> = HashSet::new();
    let mut carrier_insts: Vec<(ClassId, InstId)> = Vec::new();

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
                    Op::Call { callee, kind, .. } => {
                        let cname = resolve_rn_callee_name_indexed(
                            module,
                            links,
                            interop_idx,
                            fid,
                            *callee,
                        );
                        let is_mmkv_alloc = match kind {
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
                        if is_mmkv_alloc {
                            channel_api_calls.insert(
                                iid,
                                ChannelApiCall::NewHandle {
                                    domain: storage_domain,
                                    init_obj: None,
                                },
                            );
                            if let Some(res) = inst.result {
                                handle_vals.insert(res);
                            }
                        }
                    }
                    Op::Mov { .. }
                    | Op::Phi { .. }
                    | Op::PutLexVar { .. }
                    | Op::GetLexVar { .. }
                    | Op::StoreModuleVar { .. }
                    | Op::LoadModuleVar { .. } => {
                        carrier_insts.push((f_cid, iid));
                    }
                    _ => {}
                }
            }
        }
    }

    if handle_vals.is_empty() {
        return handle_vals;
    }

    for _pass in 0..3 {
        let mut changed = false;
        for &(f_cid, iid) in &carrier_insts {
            let Some(inst) = module.inst(iid) else {
                continue;
            };
            match &inst.op {
                Op::Mov { src } => {
                    if let Some(res) = inst.result
                        && handle_vals.contains(src)
                    {
                        changed |= handle_vals.insert(res);
                    }
                }
                Op::Phi { entries } => {
                    if let Some(res) = inst.result
                        && entries
                            .iter()
                            .any(|entry| handle_vals.contains(&entry.value))
                    {
                        changed |= handle_vals.insert(res);
                    }
                }
                Op::PutLexVar {
                    slot, value, kind, ..
                } if *kind != LexEnvKind::Patch => {
                    let pv = peel_movs(module, *value);
                    if handle_vals.contains(value) || handle_vals.contains(&pv) {
                        for &eid in lex_env.env_ids_at(iid) {
                            changed |= lex_slots.insert((eid, *slot));
                        }
                    }
                }
                Op::GetLexVar { slot, kind, .. } if *kind != LexEnvKind::Patch => {
                    if let Some(res) = inst.result
                        && lex_env
                            .env_ids_at(iid)
                            .iter()
                            .any(|&eid| lex_slots.contains(&(eid, *slot)))
                    {
                        changed |= handle_vals.insert(res);
                    }
                }
                Op::StoreModuleVar { index, value } => {
                    let pv = peel_movs(module, *value);
                    if handle_vals.contains(value) || handle_vals.contains(&pv) {
                        changed |= mod_slots.insert(ModuleSlotRef {
                            class_id: f_cid,
                            slot: *index,
                        });
                    }
                }
                Op::LoadModuleVar { index, kind } => {
                    if let Some(res) = inst.result {
                        let hit = if kind.is_local() {
                            mod_slots.contains(&ModuleSlotRef {
                                class_id: f_cid,
                                slot: *index,
                            })
                        } else {
                            links.external_load(f_cid, *index).is_some_and(|ext| {
                                ext.slots.iter().any(|sr| mod_slots.contains(sr))
                            })
                        };
                        if hit {
                            changed |= handle_vals.insert(res);
                        }
                    }
                }
                _ => {}
            }
        }
        if !changed {
            break;
        }
    }

    handle_vals
}
