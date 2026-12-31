//! OpenHarmony / ArkUI V1 & V2 (`ViewPU`, `View`, `ViewV2`, `BaseCustomDialog`)
//! reactive state, `@Provide` / `@Consume`, `@Observed` / `@ObservedV2`,
//! `AppStorage` (`DOMAIN_0`), `LocalStorage` (`DOMAIN_1`), `@Watch`, and
//! `LazyForEach` [`ReactiveModelIndex`] builder (`#109`).

mod accessors;
pub(crate) mod arkui_v2;
mod observed;
mod sdk;
pub(crate) mod storage;
mod storage_handles;
mod view_methods;
mod wrappers;

use std::collections::{BTreeSet, HashMap, HashSet};

use erek_analysis::callgraph::reactive::{
    ChannelCanaryPolicy, ChannelDomain, ChannelRegistry, DataSourceMethodKind, ReactiveModelIndex,
    ViewLifecycleEntry,
};
use erek_analysis::dataflow::{StaticLexEnvIndex, const_string_sym};
use erek_analysis::module_link::{ModuleLinkTable, ModuleSlotRef};
use erek_ir::collections::{DetHashMap, DetHashSet, Worklist};
use erek_ir::{CallKind, ClassId, FuncId, InstId, LexEnvKind, Module, Op, Sym, ValueDef, ValueId};

use self::accessors::{
    CallReturnClassHub, CallableCarrierIndex, CollectedAccessors, EscapedClsInputs,
    NamespaceCarrierIndex, NonViewOwnerInputs, build_proto_maps as build_reactive_proto_maps,
    collect_prototypes_and_accessors,
    compute_escaped_cls_sites as compute_reactive_escaped_cls_sites,
    compute_non_self_return_class_sites as compute_reactive_non_self_return_class_sites,
    compute_non_view_owned_funcs as compute_reactive_non_view_owned_funcs,
};
#[cfg(feature = "taint")]
pub(crate) use self::accessors::{
    CallReturnClassHub as TaintCallReturnClassHub,
    CallableCarrierIndex as TaintCallableCarrierIndex, EscapedClsInputs as TaintEscapedClsInputs,
    NamespaceCarrierIndex as TaintNamespaceCarrierIndex,
    NonViewOwnerInputs as TaintNonViewOwnerInputs, ProtoMaps, ProtoMayFact, build_proto_maps,
    coalesce_intervals, compute_escaped_cls_sites, compute_non_self_return_class_sites,
    compute_non_view_owned_funcs, inst_may_interrupt_class_init_dominance,
    is_confirmed_non_class_ctor, resolve_class_member_key,
};
pub(crate) use self::accessors::{EscapedClasses, PeeledVals};
use self::observed::{FinalizedBridgesAndViews, finalize_bridges_and_escaped_views};
use self::sdk::{build_sdk_ident_carriers, resolve_ohos_lifecycle_base_with_carriers};
use self::view_methods::{
    build_class_sub_sites, is_arkui_view_setter_free_backing_name, is_global_obj_val,
    is_view_bookkeeping_method_name, resolve_clean_sdk_ident,
};
use self::wrappers::{ScannedWrappersAndUi, scan_wrappers_and_ui_calls};

/// Map [`LexEnvKind`] to a dense 2-bit tag (`Plain = 0`, `Sendable = 1`, `Patch = 2`).
#[must_use]
#[inline]
pub(crate) const fn lex_kind_tag(kind: LexEnvKind) -> u8 {
    match kind {
        LexEnvKind::Plain => 0,
        LexEnvKind::Sendable => 1,
        LexEnvKind::Patch => 2,
    }
}

/// OpenHarmony storage channel names and Rung-2 PTA canary thresholds (`#148`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OhosChannels;

impl OhosChannels {
    /// Logical channel name for OpenHarmony `AppStorage` in [`ChannelRegistry`].
    pub const APP_STORAGE: &'static str = "ohos.app_storage";

    /// Logical channel name for OpenHarmony `LocalStorage` in [`ChannelRegistry`].
    pub const LOCAL_STORAGE: &'static str = "ohos.local_storage";

    /// Logical channel identifier for OpenHarmony ArkUI V2 `AppStorageV2` / `PersistenceV2`
    /// (isolated in the top-reserved [`ChannelDomain`] slot disjoint from V1
    /// [`Self::APP_STORAGE`] without shifting sequential [`ChannelRegistry`] slots).
    pub const APP_STORAGE_V2: &'static str = "ohos.app_storage_v2";

    /// OpenHarmony `AppStorage` and `LocalStorage` canary thresholds for Rung-2
    /// pointer analysis (`64` catch-all writes, `8` dynamic-key writes).
    pub const CANARY_POLICY: ChannelCanaryPolicy = ChannelCanaryPolicy {
        max_exact_catchall_writes: 64,
        max_exact_wildcard_writes: 8,
    };
}

/// Default top-reserved [`ChannelDomain`] (`slot 15`) for ArkUI V2
/// `AppStorageV2` / `PersistenceV2`, preserving sequential `0..3`
/// [`ChannelRegistry`] indices when composed with guest platform models in
/// `CompositePlatform([ohos, rn])`.
pub(crate) const DEFAULT_V2_STORAGE_DOMAIN: ChannelDomain =
    ChannelDomain::ALL[ChannelDomain::MAX_DOMAINS - 1];

/// Select the highest [`ChannelDomain`] in [`ChannelDomain::ALL`] disjoint from both
/// `channels.app_storage` and `channels.local_storage`.
#[must_use]
#[inline]
pub(crate) const fn default_v2_storage_domain(channels: OhosChannelDomains) -> ChannelDomain {
    let mut i = ChannelDomain::ALL.len();
    while i > 0 {
        i -= 1;
        let cand = ChannelDomain::ALL[i];
        if cand.raw() != channels.app_storage.raw() && cand.raw() != channels.local_storage.raw() {
            return cand;
        }
    }
    DEFAULT_V2_STORAGE_DOMAIN
}

/// Bound [`ChannelDomain`] slots for OpenHarmony `AppStorage` and `LocalStorage`,
/// dynamically allocated per [`ChannelRegistry`] for standalone and multi-platform
/// `CompositePlatform` analysis (`#125`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OhosChannelDomains {
    /// [`ChannelDomain`] slot assigned to `AppStorage` ([`OhosChannels::APP_STORAGE`]).
    pub app_storage: ChannelDomain,
    /// [`ChannelDomain`] slot assigned to `LocalStorage` ([`OhosChannels::LOCAL_STORAGE`]).
    pub local_storage: ChannelDomain,
}

impl OhosChannelDomains {
    /// Default standalone OpenHarmony channel assignment (`DOMAIN_0` for `AppStorage`,
    /// `DOMAIN_1` for `LocalStorage`).
    pub const DEFAULT: Self = Self {
        app_storage: ChannelDomain::DOMAIN_0,
        local_storage: ChannelDomain::DOMAIN_1,
    };

    /// Allocate (or reuse) [`OhosChannels::APP_STORAGE`] and [`OhosChannels::LOCAL_STORAGE`]
    /// in `registry`, returning `None` if `registry` lacks sufficient free slots.
    pub fn allocate(registry: &mut ChannelRegistry) -> Option<Self> {
        let mut next = registry.clone();
        let app_storage = next.register(OhosChannels::APP_STORAGE)?;
        let local_storage = next.register(OhosChannels::LOCAL_STORAGE)?;
        *registry = next;
        Some(Self {
            app_storage,
            local_storage,
        })
    }
}

impl Default for OhosChannelDomains {
    fn default() -> Self {
        let mut registry = ChannelRegistry::new();
        Self::allocate(&mut registry).unwrap_or(Self::DEFAULT)
    }
}

fn is_ohos_host_lifecycle_base_prop_name(prop_name: &str) -> bool {
    matches!(
        prop_name,
        "context"
            | "launchWant"
            | "lastRequestWant"
            | "callee"
            | "onCreate"
            | "onDestroy"
            | "onDestroyAsync"
            | "onWindowStageCreate"
            | "onWindowStageWillDestroy"
            | "onWindowStageDestroy"
            | "onWindowStageRestore"
            | "onForeground"
            | "onBackground"
            | "onNewWant"
            | "onContinue"
            | "onSaveState"
            | "onSaveStateAsync"
            | "onShare"
            | "onPrepareToTerminate"
            | "onPrepareToTerminateAsync"
            | "onBackPressed"
            | "onSessionCreate"
            | "onSessionDestroy"
            | "onDump"
            | "onConfigurationUpdate"
            | "onConfigurationUpdated"
            | "onMemoryLevel"
            | "onAcceptWant"
            | "onAcceptWantAsync"
            | "onNewProcessRequest"
            | "onNewProcessRequestAsync"
            | "onConnect"
            | "onConnectAsync"
            | "onDisconnect"
            | "onDisconnectAsync"
            | "onRequest"
            | "onReconnect"
            | "onAddForm"
            | "onCastToNormalForm"
            | "onUpdateForm"
            | "onChangeFormVisibility"
            | "onFormEvent"
            | "onRemoveForm"
            | "onAcquireFormState"
            | "onShareForm"
            | "onAcquireFormData"
            | "onStopForm"
            | "onFormLocationChanged"
            | "onSizeChanged"
            | "onBackup"
            | "onBackupEx"
            | "onRestore"
            | "onRestoreEx"
            | "onProcess"
            | "onRelease"
            | "onWorkStart"
            | "onWorkStop"
            | "onStartContentEditing"
            | "onCollaborate"
    )
}

pub(super) const SDK_PROP_CREATE: u8 = 1 << 0;
pub(super) const SDK_PROP_ANIMATE_TO: u8 = 1 << 1;
pub(super) const SDK_PROP_ANIMATE_TO_IMM: u8 = 1 << 2;
pub(super) const SDK_PROP_GET: u8 = 1 << 3;

pub(super) fn sdk_member_prop_bit(name: &str) -> Option<u8> {
    match name {
        "create" => Some(SDK_PROP_CREATE),
        "animateTo" => Some(SDK_PROP_ANIMATE_TO),
        "animateToImmediately" => Some(SDK_PROP_ANIMATE_TO_IMM),
        "Get" => Some(SDK_PROP_GET),
        _ => None,
    }
}

/// Build the whole-module OpenHarmony / ArkUI [`ReactiveModelIndex`] using a freshly
/// constructed [`StaticLexEnvIndex`].
#[must_use]
pub fn build_ohos_reactive_index(module: &Module, links: &ModuleLinkTable) -> ReactiveModelIndex {
    let lex_env = StaticLexEnvIndex::build(module, links);
    build_ohos_reactive_index_with_lex_env(module, links, &lex_env)
}

/// Build the whole-module OpenHarmony / ArkUI [`ReactiveModelIndex`] reusing `lex_env`.
#[must_use]
pub fn build_ohos_reactive_index_with_lex_env(
    module: &Module,
    links: &ModuleLinkTable,
    lex_env: &StaticLexEnvIndex,
) -> ReactiveModelIndex {
    build_ohos_reactive_index_with_lex_env_and_channels(
        module,
        links,
        lex_env,
        OhosChannelDomains::default(),
        false,
    )
}

/// Build the whole-module OpenHarmony / ArkUI [`ReactiveModelIndex`] reusing `lex_env`,
/// bound `channels`, and optional hybrid `bridge_host` field-injection gating.
#[must_use]
pub fn build_ohos_reactive_index_with_lex_env_and_channels(
    module: &Module,
    links: &ModuleLinkTable,
    lex_env: &StaticLexEnvIndex,
    channels: OhosChannelDomains,
    bridge_host: bool,
) -> ReactiveModelIndex {
    build_ohos_reactive_index_with_lex_env_and_all_channels(
        module,
        links,
        lex_env,
        channels,
        default_v2_storage_domain(channels),
        bridge_host,
    )
}

#[must_use]
pub(crate) fn build_ohos_reactive_index_with_ctx(
    module: &Module,
    ctx: &mut erek_analysis::bridge::PrepareCtx,
    channels: OhosChannelDomains,
    v2_storage: ChannelDomain,
    bridge_host: bool,
) -> ReactiveModelIndex {
    let v2_scan = arkui_v2::ensure_arkui_v2_scan(module, ctx);
    let (links, lex_env) = match ctx.cached_links_and_lex_env() {
        Some(pair) => pair,
        None => ctx.ensure_links_and_lex_env(module),
    };
    build_ohos_reactive_index_inner(
        module,
        links,
        lex_env,
        &v2_scan,
        channels,
        v2_storage,
        bridge_host,
    )
}

#[must_use]
pub(crate) fn build_ohos_reactive_index_with_lex_env_and_all_channels(
    module: &Module,
    links: &ModuleLinkTable,
    lex_env: &StaticLexEnvIndex,
    channels: OhosChannelDomains,
    v2_dom: ChannelDomain,
    bridge_host: bool,
) -> ReactiveModelIndex {
    let v2_scan = arkui_v2::scan_arkui_v2(module, links, lex_env);
    build_ohos_reactive_index_inner(
        module,
        links,
        lex_env,
        &v2_scan,
        channels,
        v2_dom,
        bridge_host,
    )
}

#[must_use]
fn build_ohos_reactive_index_inner(
    module: &Module,
    links: &ModuleLinkTable,
    lex_env: &StaticLexEnvIndex,
    v2_scan: &arkui_v2::ArkUiV2Scan,
    channels: OhosChannelDomains,
    v2_dom: ChannelDomain,
    bridge_host: bool,
) -> ReactiveModelIndex {
    let peeled = PeeledVals::build(module);
    let mut global_written_syms: HashSet<Sym> = HashSet::new();
    let mut has_dyn_global_store = false;
    for fd in &module.functions {
        for &b in &fd.blocks {
            let Some(bb) = module.block(b) else { continue };
            for &iid in &bb.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                match &inst.op {
                    Op::StoreGlobal { name, .. }
                    | Op::StoreGlobalRecord { name, .. }
                    | Op::TryStoreGlobal { name, .. } => {
                        global_written_syms.insert(*name);
                    }
                    Op::StoreProp { object, name, .. }
                    | Op::StoreOwnPropName { object, name, .. }
                    | Op::DefineMethod { object, name, .. } => {
                        if is_global_obj_val(module, peeled.mov(*object)) {
                            global_written_syms.insert(*name);
                        }
                    }
                    Op::StorePropDyn { object, key, .. }
                    | Op::StoreOwnPropDyn { object, key, .. }
                    | Op::DefineGetterSetterByValue {
                        obj: object, key, ..
                    }
                    | Op::DeleteProp { object, key } => {
                        if is_global_obj_val(module, peeled.mov(*object)) {
                            if let Some(ksym) = const_string_sym(module, peeled.mov(*key)) {
                                global_written_syms.insert(ksym);
                            } else {
                                has_dyn_global_store = true;
                            }
                        }
                    }
                    Op::CopyDataProps { dst: object, .. }
                    | Op::SetObjectWithProto { obj: object, .. }
                        if is_global_obj_val(module, peeled.mov(*object)) =>
                    {
                        has_dyn_global_store = true;
                    }
                    _ => {}
                }
            }
        }
    }
    let explicit_global_written_syms = global_written_syms.clone();
    if has_dyn_global_store {
        for si in 0..module.sym.len() {
            global_written_syms.insert(Sym::new(si as u32));
        }
    }

    let mut on_finish_syms = Vec::new();
    let mut data_source_method_syms = Vec::new();
    let mut listener_method_syms = HashSet::new();
    let mut view_bookkeeping_syms = HashSet::new();
    let mut subscriber_manager_noop_syms = HashSet::new();
    for si in 0..module.sym.len() {
        let sym = Sym::new(si as u32);
        if let Some(s) = module.sym.resolve(sym) {
            if is_view_bookkeeping_method_name(s) {
                view_bookkeeping_syms.insert(sym);
            }
            if matches!(s, "delete" | "id__") {
                subscriber_manager_noop_syms.insert(sym);
            }
            match s {
                "onFinish" => on_finish_syms.push(sym),
                "getData" => {
                    data_source_method_syms.push((sym, DataSourceMethodKind::GetData));
                }
                "totalCount" => {
                    data_source_method_syms.push((sym, DataSourceMethodKind::TotalCount));
                }
                "registerDataChangeListener" => {
                    data_source_method_syms.push((sym, DataSourceMethodKind::RegisterListener));
                }
                "unregisterDataChangeListener" => {
                    data_source_method_syms.push((sym, DataSourceMethodKind::UnregisterListener));
                }
                "onDataReloaded" | "onDataAdded" | "onDataAdd" | "onDataMoved" | "onDataMove"
                | "onDataDeleted" | "onDataDelete" | "onDataChanged" | "onDataChange"
                | "onDatasetChange" => {
                    listener_method_syms.insert(sym);
                }
                _ => {}
            }
        }
    }

    // 1. Collect all `DefineClass` / `DefineSendableClass` sites and track
    //    `Cls` values across `Mov` / `Phi` / `PutLexVar` / `StoreModuleVar` / `Observed(Cls)`.
    let mut class_sites_ordered: Vec<(InstId, FuncId, FuncId, Option<ValueId>)> = Vec::new();
    let mut ctor_to_class_site: HashMap<FuncId, InstId> = HashMap::new();
    let mut val_cls: HashMap<ValueId, Vec<InstId>> = HashMap::new();
    let mut class_seeds: HashSet<ValueId> = HashSet::new();
    let mut saturated_val_cls: HashSet<ValueId> = HashSet::new();
    let mut may_unknown_cls: HashSet<ValueId> = HashSet::new();
    let mut lex_cls: HashMap<(u32, u16), Vec<InstId>> = HashMap::new();
    let mut saturated_lex_cls: HashSet<(u32, u16)> = HashSet::new();
    let mut lex_may_unknown_cls: HashSet<(u32, u16)> = HashSet::new();
    let mut mod_cls: HashMap<ModuleSlotRef, Vec<InstId>> = HashMap::new();
    let mut saturated_mod_cls: HashSet<ModuleSlotRef> = HashSet::new();
    let mut mod_may_unknown_cls: HashSet<ModuleSlotRef> = HashSet::new();
    let ns_carriers = NamespaceCarrierIndex::build(&peeled, module, links, lex_env, None, false);

    let mut observed_decorator_calls: HashSet<InstId> = v2_scan.class_decorator_1arg_calls.clone();
    let mut carrier_insts: Vec<(ClassId, InstId)> = Vec::new();

    for (fi, fd) in module.functions.iter().enumerate() {
        if fd.blocks.is_empty() {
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
                                .resolve_export_lookup(&peeled, module, links, &inst.op)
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
                        this,
                        args,
                        kind: CallKind::Direct | CallKind::Dynamic,
                    } => {
                        let is_obs_1arg = observed_decorator_calls.contains(&iid)
                            || (args.len() == 1
                                && this.is_none_or(|t| peeled.is_nullish(module, t))
                                && resolve_clean_sdk_ident(
                                    module,
                                    links,
                                    &global_written_syms,
                                    &explicit_global_written_syms,
                                    fid,
                                    peeled.get(*callee),
                                )
                                .is_some_and(|s| matches!(s.as_str(), "Observed" | "ObservedV2")));
                        if is_obs_1arg {
                            observed_decorator_calls.insert(iid);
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

    const MAX_REACTIVE_CARRIER_SITES: usize = 32;

    fn merge_reactive_class_sites<K: Copy + Eq + std::hash::Hash>(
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
            if dst.len() < MAX_REACTIVE_CARRIER_SITES {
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

    let callable_carriers_opt = (!val_cls.is_empty() || !v2_scan.val_cls.is_empty()).then(|| {
        CallableCarrierIndex::build(&peeled, module, links, lex_env, &ns_carriers, None, false)
    });

    if let Some(ref callable_carriers) = callable_carriers_opt {
        let mut sorted_v2_vals: Vec<ValueId> = v2_scan.val_cls.keys().copied().collect();
        sorted_v2_vals.sort_unstable_by_key(|v| v.raw());
        let mut clean_v2_non_carrier_vals: HashSet<ValueId> = HashSet::new();
        for v in sorted_v2_vals {
            if let Some(sites) = v2_scan.val_cls.get(&v) {
                let v2_sat = v2_scan.saturated_val_cls.contains(&v);
                let _ = merge_reactive_class_sites(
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

        let mut unknown_put_lex_cls: HashMap<(ClassId, u8, u16), Vec<InstId>> = HashMap::new();
        let mut saturated_unknown_put_lex_cls: HashSet<(ClassId, u8, u16)> = HashSet::new();
        let mut unknown_put_may_unknown_cls: HashSet<(ClassId, u8, u16)> = HashSet::new();
        let mut rec_slot_lex_cls: HashMap<(ClassId, u8, u16), Vec<InstId>> = HashMap::new();
        let mut saturated_rec_slot_lex_cls: HashSet<(ClassId, u8, u16)> = HashSet::new();
        let mut rec_slot_may_unknown_cls: HashSet<(ClassId, u8, u16)> = HashSet::new();

        let mut stored_lex_slots: HashSet<(u32, u16)> = HashSet::new();
        let mut stored_rec_slots: HashSet<(ClassId, u8, u16)> = HashSet::new();
        let mut unknown_put_rec_slots: HashSet<(ClassId, u8, u16)> = HashSet::new();
        let mut stored_mod_slots: HashSet<ModuleSlotRef> = HashSet::new();
        let mut derived_cls_vals: HashSet<ValueId> = HashSet::new();

        for &(class_id, iid) in &carrier_insts {
            let Some(inst) = module.inst(iid) else {
                continue;
            };
            match &inst.op {
                Op::PutLexVar {
                    slot, value, kind, ..
                } if *kind != LexEnvKind::Patch => {
                    if !peeled.is_nullish(module, *value) {
                        let slot_key = (class_id, lex_kind_tag(*kind), *slot);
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
                    stored_mod_slots.insert(ModuleSlotRef {
                        class_id,
                        slot: *index,
                    });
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
        let mut mod_readers: DetHashMap<ModuleSlotRef, Vec<u32>> = DetHashMap::default();

        let push_reader = |list: &mut Vec<u32>, ci: u32| {
            if list.last() != Some(&ci) {
                list.push(ci);
            }
        };
        let add_val_reader =
            |val_readers: &mut DetHashMap<ValueId, Vec<u32>>, v: ValueId, ci: u32| {
                push_reader(val_readers.entry(v).or_default(), ci);
                let pv = peeled.get(v);
                if pv != v {
                    push_reader(val_readers.entry(pv).or_default(), ci);
                }
            };

        for (idx_u, &(class_id, iid)) in carrier_insts.iter().enumerate() {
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
                    add_val_reader(&mut val_readers, *src, ci);
                    if let Some(r) = inst.result
                        && !class_seeds.contains(&r)
                    {
                        clean_v2_non_carrier_vals.remove(&r);
                        derived_cls_vals.insert(r);
                    }
                }
                Op::Phi { entries } => {
                    if let Some(r) = inst.result {
                        for entry in entries {
                            if entry.value != r {
                                add_val_reader(&mut val_readers, entry.value, ci);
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
                    }
                }
                Op::PutLexVar { value, kind, .. } if *kind != LexEnvKind::Patch => {
                    add_val_reader(&mut val_readers, *value, ci);
                }
                Op::GetLexVar { slot, kind, .. } if *kind != LexEnvKind::Patch => {
                    let eids = lex_env.env_ids_at(iid);
                    let slot_key = (class_id, lex_kind_tag(*kind), *slot);
                    if eids.is_empty() {
                        push_reader(empty_eids_get_readers.entry(slot_key).or_default(), ci);
                        if let Some(r) = inst.result
                            && !class_seeds.contains(&r)
                        {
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
                        push_reader(known_eids_get_readers.entry(slot_key).or_default(), ci);
                        if let Some(r) = inst.result
                            && !class_seeds.contains(&r)
                        {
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
                }
                Op::StoreModuleVar { value, .. } => {
                    add_val_reader(&mut val_readers, *value, ci);
                }
                Op::LoadModuleVar { index, kind } => {
                    if kind.is_local() {
                        let sr = ModuleSlotRef {
                            class_id,
                            slot: *index,
                        };
                        push_reader(mod_readers.entry(sr).or_default(), ci);
                        if let Some(r) = inst.result
                            && !class_seeds.contains(&r)
                        {
                            clean_v2_non_carrier_vals.remove(&r);
                            derived_cls_vals.insert(r);
                            if !stored_mod_slots.contains(&sr) {
                                may_unknown_cls.insert(r);
                            }
                        }
                    } else if let Some(t) = links.external_load(class_id, *index) {
                        for &sr in &t.slots {
                            push_reader(mod_readers.entry(sr).or_default(), ci);
                        }
                        if let Some(r) = inst.result
                            && !class_seeds.contains(&r)
                        {
                            clean_v2_non_carrier_vals.remove(&r);
                            if t.unresolved_external
                                || !t.external_imports.is_empty()
                                || !t.namespace_classes.is_empty()
                                || t.slots.is_empty()
                                || t.slots.iter().any(|sr| !stored_mod_slots.contains(sr))
                            {
                                may_unknown_cls.insert(r);
                            }
                            derived_cls_vals.insert(r);
                        }
                    } else if let Some(r) = inst.result
                        && !class_seeds.contains(&r)
                    {
                        clean_v2_non_carrier_vals.remove(&r);
                        may_unknown_cls.insert(r);
                    }
                }
                Op::LoadProp { .. } | Op::LoadPropDyn { .. } => {
                    if let Some(r) = inst.result {
                        if let Some(lu) =
                            ns_carriers.resolve_export_lookup(&peeled, module, links, &inst.op)
                        {
                            for &sr in lu.slots.as_slice() {
                                push_reader(mod_readers.entry(sr).or_default(), ci);
                            }
                            if !class_seeds.contains(&r) {
                                clean_v2_non_carrier_vals.remove(&r);
                                derived_cls_vals.insert(r);
                                if lu.ext_unresolved
                                    || lu.slots.iter().any(|sr| !stored_mod_slots.contains(sr))
                                {
                                    may_unknown_cls.insert(r);
                                }
                            }
                        } else if !class_seeds.contains(&r) {
                            clean_v2_non_carrier_vals.remove(&r);
                            may_unknown_cls.insert(r);
                        }
                    }
                }
                Op::Call { args, .. } if observed_decorator_calls.contains(&iid) => {
                    if let [arg0] = args.as_slice() {
                        add_val_reader(&mut val_readers, *arg0, ci);
                    }
                    if let Some(r) = inst.result
                        && !class_seeds.contains(&r)
                    {
                        clean_v2_non_carrier_vals.remove(&r);
                        derived_cls_vals.insert(r);
                    }
                }
                Op::Call { .. } => {
                    if let Some(&cls_arg) = v2_scan.tslib_class_decorate_2arg_calls.get(&iid) {
                        add_val_reader(&mut val_readers, cls_arg, ci);
                        if let Some(r) = inst.result
                            && !class_seeds.contains(&r)
                        {
                            clean_v2_non_carrier_vals.remove(&r);
                            derived_cls_vals.insert(r);
                        }
                    }
                }
                _ => {}
            }
        }

        let mut ret_hub = CallReturnClassHub::build(
            &peeled,
            module,
            callable_carriers,
            &|iid| {
                observed_decorator_calls.contains(&iid)
                    || v2_scan.tslib_class_decorate_2arg_calls.contains_key(&iid)
            },
            None,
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
                &peeled,
                module,
                &val_cls,
                &saturated_val_cls,
                &|v| val_is_may_unknown_cls(&may_unknown_cls, v),
                &mut call_wl,
            );
        }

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
             ret_hub: &mut CallReturnClassHub,
             call_wl: &mut Worklist<u32>,
             val_cls: &HashMap<ValueId, Vec<InstId>>,
             saturated_val_cls: &HashSet<ValueId>,
             may_unknown_cls: &HashSet<ValueId>| {
                if let Some(readers) = val_readers.get(&v) {
                    wl.extend(readers.iter().copied());
                }
                if !ret_hub.is_empty() {
                    ret_hub.on_val_changed(
                        &peeled,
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
                let mut ungrounded: Vec<ValueId> = derived_cls_vals
                    .iter()
                    .copied()
                    .filter(|v| {
                        !val_cls.contains_key(v)
                            && !saturated_val_cls.contains(v)
                            && !may_unknown_cls.contains(v)
                    })
                    .collect();
                if ungrounded.is_empty() {
                    break;
                }
                ungrounded.sort_unstable_by_key(|v| v.raw());
                for v in ungrounded {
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
                if worklist.is_empty() && call_wl.is_empty() {
                    break;
                }
            }
            loop {
                while let Some(ci) = worklist.pop() {
                    let Some(&(class_id, iid)) = carrier_insts.get(ci as usize) else {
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
                                let s_sat = saturated_val_cls.contains(src);
                                let mut changed = if let Some(cs) = val_cls.get(src).cloned() {
                                    merge_reactive_class_sites(
                                        &mut val_cls,
                                        &mut saturated_val_cls,
                                        r,
                                        &cs,
                                        s_sat,
                                    )
                                } else if s_sat {
                                    merge_reactive_class_sites(
                                        &mut val_cls,
                                        &mut saturated_val_cls,
                                        r,
                                        &[],
                                        true,
                                    )
                                } else {
                                    false
                                };
                                if !class_seeds.contains(&r)
                                    && val_is_may_unknown_cls(&may_unknown_cls, *src)
                                {
                                    changed |= may_unknown_cls.insert(r);
                                }
                                if changed {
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
                                let mut acc = Vec::new();
                                let mut acc_sat = false;
                                let mut acc_unk = entries.is_empty();
                                for entry in entries {
                                    if entry.value == r {
                                        continue;
                                    }
                                    acc_sat |= saturated_val_cls.contains(&entry.value);
                                    acc_unk |=
                                        val_is_may_unknown_cls(&may_unknown_cls, entry.value);
                                    if let Some(cs) = val_cls.get(&entry.value) {
                                        for &c in cs {
                                            if acc.contains(&c) {
                                                continue;
                                            }
                                            if acc.len() < MAX_REACTIVE_CARRIER_SITES {
                                                acc.push(c);
                                            } else {
                                                acc_sat = true;
                                            }
                                        }
                                    }
                                }
                                let mut changed = false;
                                if !acc.is_empty() || acc_sat {
                                    changed |= merge_reactive_class_sites(
                                        &mut val_cls,
                                        &mut saturated_val_cls,
                                        r,
                                        &acc,
                                        acc_sat,
                                    );
                                }
                                if !class_seeds.contains(&r) && acc_unk {
                                    changed |= may_unknown_cls.insert(r);
                                }
                                if changed {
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
                            let pv = peeled.get(*value);
                            let v_sat = saturated_val_cls.contains(value)
                                || saturated_val_cls.contains(&pv);
                            let v_unk = val_is_may_unknown_cls(&may_unknown_cls, *value);
                            let cs_opt = val_cls.get(value).or_else(|| val_cls.get(&pv)).cloned();
                            let eids = lex_env.env_ids_at(iid);
                            let slot_key = (class_id, lex_kind_tag(*kind), *slot);

                            let mut rec_changed = false;
                            if cs_opt.is_some() || v_sat {
                                rec_changed |= merge_reactive_class_sites(
                                    &mut rec_slot_lex_cls,
                                    &mut saturated_rec_slot_lex_cls,
                                    slot_key,
                                    cs_opt.as_deref().unwrap_or(&[]),
                                    v_sat,
                                );
                            }
                            if v_unk {
                                rec_changed |= rec_slot_may_unknown_cls.insert(slot_key);
                            }
                            if rec_changed
                                && let Some(readers) = empty_eids_get_readers.get(&slot_key)
                            {
                                worklist.extend(readers.iter().copied());
                            }

                            if eids.is_empty() {
                                let mut u_changed = false;
                                if cs_opt.is_some() || v_sat {
                                    u_changed |= merge_reactive_class_sites(
                                        &mut unknown_put_lex_cls,
                                        &mut saturated_unknown_put_lex_cls,
                                        slot_key,
                                        cs_opt.as_deref().unwrap_or(&[]),
                                        v_sat,
                                    );
                                }
                                if v_unk {
                                    u_changed |= unknown_put_may_unknown_cls.insert(slot_key);
                                }
                                if u_changed
                                    && let Some(readers) = known_eids_get_readers.get(&slot_key)
                                {
                                    worklist.extend(readers.iter().copied());
                                }
                            } else {
                                for &eid in eids {
                                    let key = (eid, *slot);
                                    let mut s_changed = false;
                                    if cs_opt.is_some() || v_sat {
                                        s_changed |= merge_reactive_class_sites(
                                            &mut lex_cls,
                                            &mut saturated_lex_cls,
                                            key,
                                            cs_opt.as_deref().unwrap_or(&[]),
                                            v_sat,
                                        );
                                    }
                                    if v_unk {
                                        s_changed |= lex_may_unknown_cls.insert(key);
                                    }
                                    if s_changed && let Some(readers) = lex_readers.get(&key) {
                                        worklist.extend(readers.iter().copied());
                                    }
                                }
                            }
                        }
                        Op::GetLexVar { slot, kind, .. } if *kind != LexEnvKind::Patch => {
                            if let Some(r) = inst.result {
                                let eids = lex_env.env_ids_at(iid);
                                let slot_key = (class_id, lex_kind_tag(*kind), *slot);
                                let mut changed = false;
                                if eids.is_empty() {
                                    let a_sat = saturated_rec_slot_lex_cls.contains(&slot_key);
                                    if let Some(cs) = rec_slot_lex_cls.get(&slot_key).cloned() {
                                        changed |= merge_reactive_class_sites(
                                            &mut val_cls,
                                            &mut saturated_val_cls,
                                            r,
                                            &cs,
                                            a_sat,
                                        );
                                    } else if a_sat {
                                        changed |= merge_reactive_class_sites(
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
                                        changed |= may_unknown_cls.insert(r);
                                    }
                                } else {
                                    for &eid in eids {
                                        let key = (eid, *slot);
                                        let l_sat = saturated_lex_cls.contains(&key);
                                        if let Some(cs) = lex_cls.get(&key).cloned() {
                                            changed |= merge_reactive_class_sites(
                                                &mut val_cls,
                                                &mut saturated_val_cls,
                                                r,
                                                &cs,
                                                l_sat,
                                            );
                                        } else if l_sat {
                                            changed |= merge_reactive_class_sites(
                                                &mut val_cls,
                                                &mut saturated_val_cls,
                                                r,
                                                &[],
                                                true,
                                            );
                                        }
                                    }
                                    let u_sat = saturated_unknown_put_lex_cls.contains(&slot_key);
                                    if let Some(cs) = unknown_put_lex_cls.get(&slot_key).cloned() {
                                        changed |= merge_reactive_class_sites(
                                            &mut val_cls,
                                            &mut saturated_val_cls,
                                            r,
                                            &cs,
                                            u_sat,
                                        );
                                    } else if u_sat {
                                        changed |= merge_reactive_class_sites(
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
                                                    || (!stored_lex_slots.contains(&(eid, *slot))
                                                        && !unk_has_put)
                                            }))
                                    {
                                        changed |= may_unknown_cls.insert(r);
                                    }
                                }
                                if changed {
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
                            let pv = peeled.get(*value);
                            let v_sat = saturated_val_cls.contains(value)
                                || saturated_val_cls.contains(&pv);
                            let v_unk = val_is_may_unknown_cls(&may_unknown_cls, *value);
                            let sr = ModuleSlotRef {
                                class_id,
                                slot: *index,
                            };
                            let mut changed = if let Some(cs) =
                                val_cls.get(value).or_else(|| val_cls.get(&pv)).cloned()
                            {
                                merge_reactive_class_sites(
                                    &mut mod_cls,
                                    &mut saturated_mod_cls,
                                    sr,
                                    &cs,
                                    v_sat,
                                )
                            } else if v_sat {
                                merge_reactive_class_sites(
                                    &mut mod_cls,
                                    &mut saturated_mod_cls,
                                    sr,
                                    &[],
                                    true,
                                )
                            } else {
                                false
                            };
                            if v_unk {
                                changed |= mod_may_unknown_cls.insert(sr);
                            }
                            if changed && let Some(readers) = mod_readers.get(&sr) {
                                worklist.extend(readers.iter().copied());
                            }
                        }
                        Op::LoadModuleVar { index, kind } => {
                            if let Some(r) = inst.result {
                                let mut changed = false;
                                if kind.is_local() {
                                    let sr = ModuleSlotRef {
                                        class_id,
                                        slot: *index,
                                    };
                                    let m_sat = saturated_mod_cls.contains(&sr);
                                    if let Some(cs) = mod_cls.get(&sr).cloned() {
                                        changed |= merge_reactive_class_sites(
                                            &mut val_cls,
                                            &mut saturated_val_cls,
                                            r,
                                            &cs,
                                            m_sat,
                                        );
                                    } else if m_sat {
                                        changed |= merge_reactive_class_sites(
                                            &mut val_cls,
                                            &mut saturated_val_cls,
                                            r,
                                            &[],
                                            true,
                                        );
                                    }
                                    if !class_seeds.contains(&r)
                                        && (mod_may_unknown_cls.contains(&sr)
                                            || !stored_mod_slots.contains(&sr))
                                    {
                                        changed |= may_unknown_cls.insert(r);
                                    }
                                } else if let Some(t) = links.external_load(class_id, *index) {
                                    for sr in &t.slots {
                                        let m_sat = saturated_mod_cls.contains(sr);
                                        if let Some(cs) = mod_cls.get(sr).cloned() {
                                            changed |= merge_reactive_class_sites(
                                                &mut val_cls,
                                                &mut saturated_val_cls,
                                                r,
                                                &cs,
                                                m_sat,
                                            );
                                        } else if m_sat {
                                            changed |= merge_reactive_class_sites(
                                                &mut val_cls,
                                                &mut saturated_val_cls,
                                                r,
                                                &[],
                                                true,
                                            );
                                        }
                                    }
                                    if !class_seeds.contains(&r)
                                        && (t.unresolved_external
                                            || !t.external_imports.is_empty()
                                            || !t.namespace_classes.is_empty()
                                            || t.slots.is_empty()
                                            || t.slots.iter().any(|sr| {
                                                mod_may_unknown_cls.contains(sr)
                                                    || !stored_mod_slots.contains(sr)
                                            }))
                                    {
                                        changed |= may_unknown_cls.insert(r);
                                    }
                                } else if !class_seeds.contains(&r) {
                                    changed |= may_unknown_cls.insert(r);
                                }
                                if changed {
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
                                let mut changed = false;
                                if let Some(lu) = ns_carriers
                                    .resolve_export_lookup(&peeled, module, links, &inst.op)
                                {
                                    for sr in lu.slots.as_slice() {
                                        let m_sat = saturated_mod_cls.contains(sr);
                                        if let Some(cs) = mod_cls.get(sr).cloned() {
                                            changed |= merge_reactive_class_sites(
                                                &mut val_cls,
                                                &mut saturated_val_cls,
                                                r,
                                                &cs,
                                                m_sat,
                                            );
                                        } else if m_sat {
                                            changed |= merge_reactive_class_sites(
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
                                                mod_may_unknown_cls.contains(sr)
                                                    || !stored_mod_slots.contains(sr)
                                            }))
                                    {
                                        changed |= may_unknown_cls.insert(r);
                                    }
                                } else if !class_seeds.contains(&r) {
                                    changed |= may_unknown_cls.insert(r);
                                }
                                if changed {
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
                        Op::Call { args, .. } if observed_decorator_calls.contains(&iid) => {
                            if let Some(r) = inst.result
                                && let [arg0] = args.as_slice()
                            {
                                let pa0 = peeled.get(*arg0);
                                let a_sat = saturated_val_cls.contains(arg0)
                                    || saturated_val_cls.contains(&pa0);
                                let mut changed = if let Some(cs) =
                                    val_cls.get(arg0).or_else(|| val_cls.get(&pa0)).cloned()
                                {
                                    merge_reactive_class_sites(
                                        &mut val_cls,
                                        &mut saturated_val_cls,
                                        r,
                                        &cs,
                                        a_sat,
                                    )
                                } else if a_sat {
                                    merge_reactive_class_sites(
                                        &mut val_cls,
                                        &mut saturated_val_cls,
                                        r,
                                        &[],
                                        true,
                                    )
                                } else {
                                    false
                                };
                                if !class_seeds.contains(&r)
                                    && val_is_may_unknown_cls(&may_unknown_cls, *arg0)
                                {
                                    changed |= may_unknown_cls.insert(r);
                                }
                                if changed {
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
                                let pca = peeled.get(cls_arg);
                                let a_sat = saturated_val_cls.contains(&cls_arg)
                                    || saturated_val_cls.contains(&pca);
                                let mut changed = if let Some(cs) =
                                    val_cls.get(&cls_arg).or_else(|| val_cls.get(&pca)).cloned()
                                {
                                    merge_reactive_class_sites(
                                        &mut val_cls,
                                        &mut saturated_val_cls,
                                        r,
                                        &cs,
                                        a_sat,
                                    )
                                } else if a_sat {
                                    merge_reactive_class_sites(
                                        &mut val_cls,
                                        &mut saturated_val_cls,
                                        r,
                                        &[],
                                        true,
                                    )
                                } else {
                                    false
                                };
                                if !class_seeds.contains(&r)
                                    && val_is_may_unknown_cls(&may_unknown_cls, cls_arg)
                                {
                                    changed |= may_unknown_cls.insert(r);
                                }
                                if changed {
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

    let is_reactive_cls_saturated = |v: ValueId, pv: ValueId| -> bool {
        saturated_val_cls.contains(&v) || saturated_val_cls.contains(&pv)
    };
    let is_reactive_cls_uncertain = |v: ValueId, pv: ValueId| -> bool {
        is_reactive_cls_saturated(v, pv)
            || may_unknown_cls.contains(&v)
            || may_unknown_cls.contains(&pv)
    };

    let sdk_ident_carriers = build_sdk_ident_carriers(
        &peeled,
        module,
        links,
        lex_env,
        &global_written_syms,
        &explicit_global_written_syms,
        &carrier_insts,
    );

    // 2. Identify `ViewPU` / `View` / `ViewV2` / `BaseCustomDialog` and OHOS
    //    lifecycle SDK (`UIAbility` / `*ExtensionAbility` / `AbilityStage`) classes.
    let mut view_class_sites: HashSet<InstId> =
        v2_scan.view_decorated_classes.iter().copied().collect();
    let mut sdk_lifecycle_class_sites: HashSet<InstId> = HashSet::new();
    let mut ambiguous_super_classes: HashSet<InstId> = HashSet::new();
    let mut class_super_site: HashMap<InstId, InstId> = HashMap::new();
    for &(cls_site, enc_fid, _ctor, heritage) in &class_sites_ordered {
        let Some(hv) = heritage else { continue };
        let phv = peeled.get(hv);
        let hv_sat = is_reactive_cls_saturated(hv, phv);
        let hv_uncertain = is_reactive_cls_uncertain(hv, phv);
        let cls_cands = val_cls.get(&hv).or_else(|| val_cls.get(&phv));
        if cls_cands.is_some_and(|cs| !cs.is_empty()) || hv_sat {
            if !hv_uncertain
                && let Some(cs) = cls_cands
                && let [sup_site] = cs.as_slice()
                && *sup_site != cls_site
            {
                class_super_site.insert(cls_site, *sup_site);
            } else {
                ambiguous_super_classes.insert(cls_site);
            }
        } else if sdk_ident_carriers
            .get(&hv)
            .or_else(|| sdk_ident_carriers.get(&phv))
            .cloned()
            .or_else(|| {
                resolve_clean_sdk_ident(
                    module,
                    links,
                    &global_written_syms,
                    &explicit_global_written_syms,
                    enc_fid,
                    phv,
                )
            })
            .is_some_and(|s| crate::generated::arkui_tables::classify_arkui_view_base(&s).is_some())
        {
            view_class_sites.insert(cls_site);
        } else if resolve_ohos_lifecycle_base_with_carriers(
            &peeled,
            module,
            links,
            &explicit_global_written_syms,
            &sdk_ident_carriers,
            enc_fid,
            hv,
        ) {
            sdk_lifecycle_class_sites.insert(cls_site);
        }
    }
    if !class_super_site.is_empty() {
        let sub_map = build_class_sub_sites(&class_super_site);
        let mut view_stack: Vec<InstId> = view_class_sites.iter().copied().collect();
        view_stack.sort_unstable_by_key(|id| id.raw());
        while let Some(cur) = view_stack.pop() {
            if let Some(subs) = sub_map.get(&cur) {
                for &sub in subs {
                    if view_class_sites.insert(sub) {
                        view_stack.push(sub);
                    }
                }
            }
        }
        let mut sdk_stack: Vec<InstId> = sdk_lifecycle_class_sites.iter().copied().collect();
        sdk_stack.sort_unstable_by_key(|id| id.raw());
        while let Some(cur) = sdk_stack.pop() {
            if let Some(subs) = sub_map.get(&cur) {
                for &sub in subs {
                    if sdk_lifecycle_class_sites.insert(sub) {
                        sdk_stack.push(sub);
                    }
                }
            }
        }
    }

    let mut proto_maps = build_reactive_proto_maps(
        &peeled,
        module,
        links,
        lex_env,
        &ns_carriers,
        &val_cls,
        &saturated_val_cls,
        &may_unknown_cls,
        None,
        false,
    );
    for (&pv, &cs) in &v2_scan.proto_to_cls {
        proto_maps.exact.entry(pv).or_insert(cs);
        let _ = proto_maps
            .may
            .entry(pv)
            .or_default()
            .merge_from(&[cs], false, false);
    }
    let escaped_cls: EscapedClasses = match callable_carriers_opt {
        Some(ref callable_carriers) => {
            let mut safe_1arg = observed_decorator_calls.clone();
            safe_1arg.extend(v2_scan.ui_utils_identity_calls.keys().copied());
            compute_reactive_escaped_cls_sites(&EscapedClsInputs {
                peeled: &peeled,
                module,
                links,
                lex_env,
                ns_carriers: &ns_carriers,
                callable_carriers,
                val_cls: &val_cls,
                saturated_val_cls: &saturated_val_cls,
                proto_may_cls: &proto_maps.may,
                safe_1arg_class_calls: &safe_1arg,
                clean_tslib_2arg_calls: &v2_scan.clean_tslib_class_decorate_calls,
                v2_bookkeeping_calls: &v2_scan.decorator_bookkeeping_calls,
                v2_store_connects: &v2_scan.v2_store_connects,
                skip_func: None,
                skip_harness: false,
            })
        }
        None => EscapedClasses::default(),
    };

    let mut acc_state = collect_prototypes_and_accessors(
        &peeled,
        module,
        proto_maps,
        &escaped_cls,
        &class_sites_ordered,
        &view_class_sites,
        &class_super_site,
        &val_cls,
        &saturated_val_cls,
        &may_unknown_cls,
        &v2_scan.decorator_bookkeeping_calls,
        &v2_scan.define_property_accessors,
        &v2_scan.define_property_inst_data_props,
        &v2_scan.define_property_static_overrides,
        v2_scan.object_builtin_unmutated,
        v2_scan.object_proto_clean,
        &v2_scan.objs_with_own_accessors,
    );
    acc_state.non_view_owned_funcs = compute_reactive_non_view_owned_funcs(&NonViewOwnerInputs {
        peeled: &peeled,
        module,
        links,
        lex_env,
        ns_carriers: &ns_carriers,
        class_sites_ordered: &class_sites_ordered,
        view_class_sites: &view_class_sites,
        escaped_cls: &escaped_cls,
        proto_to_cls: &acc_state.proto_to_cls,
        proto_may_cls: &acc_state.proto_may_cls,
        val_cls: &val_cls,
        v2_scan,
        skip_func: None,
    })
    .0;
    acc_state.non_self_return_class_sites = compute_reactive_non_self_return_class_sites(
        &peeled,
        module,
        &class_sites_ordered,
        &class_super_site,
        callable_carriers_opt
            .as_ref()
            .map(|cc| &cc.ctor_may_ret_non_self),
    );
    acc_state
        .opaque_inst_member_classes
        .extend(ambiguous_super_classes);
    let mut v2_added_view_funcs: Vec<FuncId> = Vec::new();
    for acc in &v2_scan.define_property_accessors {
        if let Some(att_iid) = acc.attach_inst {
            if acc_state.definite_accessor_attach_insts.contains(&att_iid) {
                acc_state.sealed_accessor_attach_insts.insert(att_iid);
            } else {
                acc_state
                    .unsealed_named_by_cls
                    .insert((acc.class_site, acc.is_static, acc.prop));
                if !acc.is_static {
                    acc_state
                        .may_own_non_bridge_inst_members
                        .insert((acc.class_site, acc.prop));
                }
            }
        }
        acc_state.class_accessors.push(*acc);
        if view_class_sites.contains(&acc.class_site) {
            for fn_id in [acc.getter, acc.setter].into_iter().flatten() {
                if acc_state.view_related_funcs.insert(fn_id) {
                    v2_added_view_funcs.push(fn_id);
                }
                if !acc.is_static {
                    accessors::record_view_inst_owner(
                        &mut acc_state.view_inst_func_owners,
                        &mut acc_state.saturated_view_inst_funcs,
                        fn_id,
                        acc.class_site,
                    );
                }
            }
        }
    }
    for (&(cls_site, _), fids) in &v2_scan.define_property_methods {
        if view_class_sites.contains(&cls_site) {
            for &fn_id in fids {
                if acc_state.view_related_funcs.insert(fn_id) {
                    v2_added_view_funcs.push(fn_id);
                }
                accessors::record_view_inst_owner(
                    &mut acc_state.view_inst_func_owners,
                    &mut acc_state.saturated_view_inst_funcs,
                    fn_id,
                    cls_site,
                );
            }
        }
    }
    for grp in &v2_scan.overflow_define_property_groups {
        for ak in &grp.accessor_keys {
            let is_st = ak.placement.is_static();
            acc_state
                .unsealed_named_by_cls
                .insert((ak.class_site, is_st, ak.prop));
            if !is_st {
                acc_state
                    .may_own_non_bridge_inst_members
                    .insert((ak.class_site, ak.prop));
            }
        }
        let mut unique_inst_view_sites: Vec<InstId> = Vec::new();
        let mut has_inst_view_target = false;
        let mut inst_view_saturated = false;
        for t in &grp.inst_targets {
            if view_class_sites.contains(&t.class_site) {
                has_inst_view_target = true;
                if grp.is_saturated_carrier_group {
                    inst_view_saturated = true;
                    break;
                }
                if !inst_view_saturated
                    && unique_inst_view_sites.last() != Some(&t.class_site)
                    && !unique_inst_view_sites.contains(&t.class_site)
                {
                    if unique_inst_view_sites.len() < accessors::MAX_VIEW_FUNC_OWNERS {
                        unique_inst_view_sites.push(t.class_site);
                    } else {
                        inst_view_saturated = true;
                    }
                }
            }
        }
        let has_static_view_target = !has_inst_view_target
            && grp
                .static_targets
                .iter()
                .any(|t| view_class_sites.contains(&t.class_site));
        if has_inst_view_target || has_static_view_target {
            for &fn_id in grp.getters.iter().chain(grp.setters.iter()) {
                if acc_state.view_related_funcs.insert(fn_id) {
                    v2_added_view_funcs.push(fn_id);
                }
                if inst_view_saturated {
                    acc_state.saturated_view_inst_funcs.insert(fn_id);
                } else {
                    for &vcs in &unique_inst_view_sites {
                        accessors::record_view_inst_owner(
                            &mut acc_state.view_inst_func_owners,
                            &mut acc_state.saturated_view_inst_funcs,
                            fn_id,
                            vcs,
                        );
                    }
                }
            }
        }
        if has_inst_view_target {
            for &fn_id in grp.methods.iter() {
                if acc_state.view_related_funcs.insert(fn_id) {
                    v2_added_view_funcs.push(fn_id);
                }
                if inst_view_saturated {
                    acc_state.saturated_view_inst_funcs.insert(fn_id);
                } else {
                    for &vcs in &unique_inst_view_sites {
                        accessors::record_view_inst_owner(
                            &mut acc_state.view_inst_func_owners,
                            &mut acc_state.saturated_view_inst_funcs,
                            fn_id,
                            vcs,
                        );
                    }
                }
            }
        }
    }
    if !v2_added_view_funcs.is_empty() {
        accessors::close_view_related_funcs(
            &peeled,
            module,
            &mut acc_state.view_related_funcs,
            v2_added_view_funcs,
        );
    }
    let mut sorted_view_class_sites: Vec<InstId> = view_class_sites.iter().copied().collect();
    sorted_view_class_sites.sort_unstable_by_key(|id| id.raw());
    for view_cs in sorted_view_class_sites {
        let resolved = v2_scan.resolved_monitor_funcs(module, view_cs);
        if resolved.is_empty() {
            continue;
        }
        let list = acc_state.view_lifecycle_methods.entry(view_cs).or_default();
        let mut seen_entries: DetHashSet<(Sym, FuncId)> =
            list.iter().map(|e| (e.prop, e.func)).collect();
        for (msym, mfid) in resolved {
            if seen_entries.insert((msym, mfid)) {
                list.push(ViewLifecycleEntry {
                    prop: msym,
                    func: mfid,
                    takes_params_obj: false,
                });
            }
        }
    }
    let mut wrap_state = scan_wrappers_and_ui_calls(
        &peeled,
        module,
        links,
        &global_written_syms,
        &explicit_global_written_syms,
        &val_cls,
        &may_unknown_cls,
        &view_class_sites,
        channels,
        &v2_scan.decorator_bookkeeping_calls,
        &v2_scan.define_property_inst_data_props,
        &v2_scan.define_property_static_overrides,
        v2_scan.object_builtin_unmutated,
        v2_scan.object_proto_clean,
        &v2_scan.objs_with_own_accessors,
        &mut acc_state,
    );
    acc_state.apply_accessor_invalidations(&escaped_cls);
    {
        let live_attach_insts: HashSet<InstId> = acc_state
            .class_accessors
            .iter()
            .filter_map(|acc| acc.attach_inst)
            .collect();
        acc_state
            .sealed_accessor_attach_insts
            .retain(|iid| live_attach_insts.contains(iid));
    }
    for (&iid, &arg_v) in &v2_scan.ui_utils_identity_calls {
        wrap_state.get_raw_object_calls.insert(iid, arg_v);
    }
    for (&iid, &cls_v) in &v2_scan.tslib_class_decorate_2arg_calls {
        wrap_state.get_raw_object_calls.insert(iid, cls_v);
    }
    let mut v2_safe_class_calls: HashSet<InstId> = v2_scan.decorator_bookkeeping_calls.clone();
    v2_safe_class_calls.extend(v2_scan.v2_store_connects.keys().copied());
    let finalized = finalize_bridges_and_escaped_views(
        &peeled,
        module,
        links,
        lex_env,
        &ns_carriers,
        &explicit_global_written_syms,
        &sdk_ident_carriers,
        &escaped_cls,
        &class_sites_ordered,
        &view_class_sites,
        sdk_lifecycle_class_sites,
        &class_super_site,
        &val_cls,
        &saturated_val_cls,
        &may_unknown_cls,
        &observed_decorator_calls,
        &v2_safe_class_calls,
        &v2_scan.overflow_define_property_groups,
        &carrier_insts,
        channels,
        &mut acc_state,
        &mut wrap_state,
    );
    let CollectedAccessors {
        class_accessors,
        sealed_accessor_attach_insts,
        own_non_bridge_inst_members,
        may_own_non_bridge_inst_members,
        global_own_non_bridge_inst_member_syms,
        opaque_inst_member_classes,
        global_opaque_inst_members,
        escaped_proto,
        view_related_funcs,
        view_lifecycle_methods,
        ..
    } = acc_state;
    let ScannedWrappersAndUi {
        wrapper_calls,
        provide_calls_by_inst,
        providers_by_alias,
        has_dynamic_provide_alias,
        wrapper_method_calls,
        wrapper_method_loads,
        get_raw_object_calls,
        root_registration_calls,
        route_factory_funcs,
        polyfill_reflect_set_calls,
        animate_to_calls,
        lazy_foreach_calls,
        subscriber_manager_get_calls,
        static_view_render_calls,
    } = wrap_state;
    let FinalizedBridgesAndViews {
        bridges_by_class_prop,
        bridges_by_class,
        accessors_by_class,
        accessor_lookup,
        escaped_view_classes,
        mut view_sdk,
        mut sdk_and_storage,
    } = finalized;
    for (iid, rc) in static_view_render_calls {
        view_sdk.view_render_calls.entry(iid).or_insert(rc);
    }
    let def_prop_acc_by_inst = v2_scan.index_define_property_accessors_by_inst();
    for &iid in &v2_scan.decorator_bookkeeping_calls {
        let export_bookkeeping = !v2_scan.non_generic_define_property_calls.contains(&iid)
            || v2_scan.any_define_property_accessor_at(&def_prop_acc_by_inst, iid, |acc| {
                !acc.is_static
                    && sealed_accessor_attach_insts.contains(&iid)
                    && !may_own_non_bridge_inst_members.contains(&(acc.class_site, acc.prop))
                    && bridges_by_class_prop
                        .get(&(acc.class_site, acc.prop))
                        .is_some_and(|b| {
                            acc.getter.is_none_or(|g| g == b.getter)
                                && acc.setter.is_none_or(|s| b.setter == Some(s))
                        })
            });
        if export_bookkeeping {
            view_sdk.view_this_bookkeeping_calls.insert(iid);
        }
    }
    let item_sym = module.sym.get("item");
    for (&iid, step) in &v2_scan.repeat_steps {
        use self::arkui_v2::RepeatChainStep;
        use erek_analysis::callgraph::reactive::ViewRenderCall;
        match step {
            RepeatChainStep::WrappedItem { arr, cb, .. } => {
                let vrc = match item_sym {
                    Some(wf) => ViewRenderCall::ForEachWrappedUpdate {
                        arr: *arr,
                        wrap_field: wf,
                        generators: Box::new([*cb]),
                    },
                    None => ViewRenderCall::ObserveComponent {
                        cb: *cb,
                        view_class: None,
                    },
                };
                view_sdk.view_render_calls.insert(iid, vrc);
            }
            RepeatChainStep::UnwrappedItem { arr, cb } => {
                view_sdk.view_render_calls.insert(
                    iid,
                    ViewRenderCall::ForEachUpdate {
                        arr: *arr,
                        generators: Box::new([*cb]),
                    },
                );
            }
            RepeatChainStep::OnMove { cbs } => match cbs.as_slice() {
                [] => {
                    view_sdk.view_this_bookkeeping_calls.insert(iid);
                }
                [only_cb] => {
                    view_sdk.view_render_calls.insert(
                        iid,
                        ViewRenderCall::ObserveComponent {
                            cb: *only_cb,
                            view_class: None,
                        },
                    );
                }
                _ => {
                    view_sdk.view_render_calls.insert(
                        iid,
                        ViewRenderCall::Callbacks {
                            cbs: cbs.clone().into_boxed_slice(),
                        },
                    );
                }
            },
            RepeatChainStep::Bookkeeping => {
                view_sdk.view_this_bookkeeping_calls.insert(iid);
            }
        }
    }
    {
        use erek_analysis::callgraph::reactive::ChannelApiCall;
        for (&iid, spec) in &v2_scan.v2_store_connects {
            if self::arkui_v2::is_generic_param_wrapper_connect(module, iid, spec) {
                continue;
            }
            if spec.key.is_none() {
                sdk_and_storage.has_any_dyn_storage_read[v2_dom.idx()] = true;
            }
            sdk_and_storage.storage_api_calls.insert(
                iid,
                ChannelApiCall::Read {
                    domain: v2_dom,
                    key: spec.key,
                },
            );
        }
        for (&iid, &(seed_fid, key_opt, seed_val)) in &v2_scan.v2_synthetic_store_seeds {
            sdk::record_writer(&mut sdk_and_storage, v2_dom, seed_fid, key_opt);
            sdk_and_storage.storage_api_calls.insert(
                iid,
                ChannelApiCall::Write {
                    domain: v2_dom,
                    key: key_opt,
                    value: seed_val,
                },
            );
        }
        for (&iid, &is_keys) in &v2_scan.v2_store_aux_calls {
            sdk_and_storage.storage_api_calls.insert(
                iid,
                if is_keys {
                    ChannelApiCall::Keys
                } else {
                    ChannelApiCall::PrimitiveNoop
                },
            );
        }
    }
    let observed_classes: HashSet<InstId> =
        v2_scan.observed_model_classes.iter().copied().collect();

    let mut host_injected_inst_props: HashSet<Sym> = HashSet::new();
    let mut host_lifecycle_base_props: HashSet<Sym> = HashSet::new();
    for si in 0..module.sym.len() {
        let sym = Sym::new(si as u32);
        if let Some(s) = module.sym.resolve(sym) {
            if matches!(s, "context" | "launchWant" | "lastRequestWant" | "callee") {
                host_injected_inst_props.insert(sym);
            }
            if is_ohos_host_lifecycle_base_prop_name(s) {
                host_lifecycle_base_props.insert(sym);
            }
        }
    }

    let mut reactive_view_setter_free_props: HashSet<Sym> = HashSet::new();
    for bridge in bridges_by_class_prop.values() {
        if module
            .sym
            .resolve(bridge.backing_prop)
            .is_some_and(is_arkui_view_setter_free_backing_name)
        {
            reactive_view_setter_free_props.insert(bridge.backing_prop);
        }
    }
    if !view_related_funcs.is_empty() && !wrapper_calls.is_empty() {
        for (fi, fd) in module.functions.iter().enumerate() {
            let fid = FuncId::new(fi as u32);
            if !view_related_funcs.contains(&fid) || fd.blocks.is_empty() {
                continue;
            }
            for &b in &fd.blocks {
                let Some(bb) = module.block(b) else { continue };
                for &iid in &bb.insts {
                    if let Some(
                        Op::StoreProp { name, value, .. }
                        | Op::StoreOwnPropName { name, value, .. },
                    ) = module.inst(iid).map(|i| &i.op)
                        && module
                            .sym
                            .resolve(*name)
                            .is_some_and(is_arkui_view_setter_free_backing_name)
                    {
                        let pval = peeled.mov(*value);
                        if let Some(ValueDef::Inst(def_iid)) = module.value(pval).map(|v| v.def)
                            && wrapper_calls.contains_key(&def_iid)
                        {
                            reactive_view_setter_free_props.insert(*name);
                        }
                    }
                }
            }
        }
    }
    if bridge_host
        && (module.sym.get("UITurboModule").is_some()
            || module.sym.get("AnyThreadTurboModule").is_some()
            || module.sym.get("TurboModule").is_some()
            || module.sym.get("rnInstance").is_some())
    {
        for prop_name in ["ctx", "uiAbilityContext", "abilityContext", "rnInstance"] {
            if let Some(sym) = module.sym.get(prop_name) {
                host_injected_inst_props.insert(sym);
                host_lifecycle_base_props.insert(sym);
            }
        }
    }

    let mut entry_set: BTreeSet<FuncId> = BTreeSet::new();
    for comp in crate::lifecycle::discover_components_with_v2_views(
        module,
        links,
        None,
        Some(&v2_scan.view_decorated_classes),
    ) {
        entry_set.insert(comp.ctor);
        for fids in comp.methods.values() {
            entry_set.extend(fids.iter().copied());
        }
    }
    let lifecycle_entry_funcs: Vec<FuncId> = entry_set.into_iter().collect();

    let view_channel_handle_loads: HashMap<InstId, ChannelDomain> = sdk_and_storage
        .view_local_storage_loads
        .into_iter()
        .map(|iid| (iid, channels.local_storage))
        .collect();

    let mut channel_registry = ChannelRegistry::new();
    let _ = channel_registry.register(OhosChannels::APP_STORAGE);
    let _ = channel_registry.register(OhosChannels::LOCAL_STORAGE);

    let has_any_dyn_channel_read = sdk_and_storage.has_any_dyn_storage_read;
    let channel_write_site_count = sdk_and_storage.storage_write_site_count;
    let dyn_channel_write_site_count = sdk_and_storage.dyn_storage_write_site_count;

    let mut model = ReactiveModelIndex {
        reactive_view_classes: view_class_sites,
        sdk_lifecycle_classes: sdk_and_storage.sdk_lifecycle_class_sites,
        observed_classes,
        view_related_funcs,
        escaped_view_classes,
        ctor_to_class_site,
        class_super_site,
        bridges_by_class_prop,
        bridges_by_class,
        own_non_bridge_inst_members,
        global_own_non_bridge_inst_member_syms,
        opaque_inst_member_classes,
        global_opaque_inst_members,
        class_accessors,
        accessors_by_class,
        accessor_lookup,
        sealed_accessor_attach_insts,
        wrapper_calls,
        channel_api_calls: sdk_and_storage.storage_api_calls,
        cand_channel_handle_calls: sdk_and_storage.cand_local_storage_calls,
        cand_channel_handle_loads: sdk_and_storage.cand_local_storage_loads,
        channel_handle_method_syms: sdk_and_storage.local_storage_method_syms,
        view_channel_handle_loads,
        all_channel_writer_funcs: sdk_and_storage
            .all_storage_writer_funcs
            .map(Vec::into_boxed_slice),
        dyn_channel_writer_funcs: sdk_and_storage
            .dyn_storage_writer_funcs
            .map(Vec::into_boxed_slice),
        channel_writer_funcs_by_key: sdk_and_storage.storage_writer_funcs_by_key.map(|m| {
            m.into_iter()
                .map(|(k, v)| (k, v.into_boxed_slice()))
                .collect()
        }),
        has_any_dyn_channel_read,
        channel_write_site_count,
        dyn_channel_write_site_count,
        sdk_super_method_loads: sdk_and_storage.sdk_super_method_loads,
        sdk_super_calls: sdk_and_storage.sdk_super_method_calls,
        provide_calls_by_inst,
        providers_by_alias,
        has_dynamic_provide_alias,
        wrapper_method_calls,
        wrapper_method_loads,
        get_raw_object_calls,
        observed_decorator_calls,
        root_registration_calls,
        route_factory_funcs,
        polyfill_reflect_set_calls,
        animate_to_calls,
        data_source_calls: lazy_foreach_calls,
        declare_watch_calls: view_sdk.declare_watch_calls,
        view_render_calls: view_sdk.view_render_calls,
        view_param_sync_calls: view_sdk.view_param_sync_calls,
        bookkeeping_calls: view_sdk.view_this_bookkeeping_calls,
        cand_bookkeeping_calls: view_sdk.view_cand_bookkeeping_calls,
        view_method_loads: view_sdk.view_method_loads,
        bookkeeping_syms: view_bookkeeping_syms,
        view_lifecycle_methods,
        subscriber_registry_get_calls: subscriber_manager_get_calls,
        subscriber_registry_noop_syms: subscriber_manager_noop_syms,
        on_finish_syms: on_finish_syms.into_boxed_slice(),
        data_source_method_syms: data_source_method_syms.into_boxed_slice(),
        listener_method_syms,
        host_injected_inst_props,
        host_lifecycle_base_props,
        reactive_view_setter_free_props,
        lifecycle_entry_funcs,
        channel_registry,
        const_strings: sdk_and_storage.const_strings,
    };
    model.extend_may_own_non_bridge_inst_members(may_own_non_bridge_inst_members);
    for grp in &v2_scan.overflow_define_property_groups {
        if !grp.getters.is_empty() || !grp.setters.is_empty() {
            model.register_shared_multi_accessor_group(
                &grp.accessor_keys,
                std::sync::Arc::clone(&grp.getters),
                std::sync::Arc::clone(&grp.setters),
            );
        }
    }
    for iid in view_sdk.uncertain_view_sdk_calls {
        model.mark_uncertain_view_sdk_call(iid);
    }
    if !escaped_cls.all_escaped
        && !escaped_cls.sites.is_empty()
        && (!escaped_proto.syms.is_empty() || escaped_proto.opaque)
    {
        model.set_escaped_unknown_proto_overrides(
            escaped_cls.sites.into_iter().collect(),
            escaped_proto.syms.into_iter().collect(),
            escaped_proto.opaque,
        );
    }
    model.rebuild_derived_tables();
    model.has_any_dyn_channel_read = has_any_dyn_channel_read;
    model.channel_write_site_count = channel_write_site_count;
    model.dyn_channel_write_site_count = dyn_channel_write_site_count;
    model
}
