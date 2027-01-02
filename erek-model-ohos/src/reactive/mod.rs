//! OpenHarmony / ArkUI V1 & V2 (`ViewPU`, `View`, `ViewV2`, `BaseCustomDialog`)
//! reactive state, `@Provide` / `@Consume`, `@Observed` / `@ObservedV2`,
//! `AppStorage` (`DOMAIN_0`), `LocalStorage` (`DOMAIN_1`), `@Watch`, and
//! `LazyForEach` [`ReactiveModelIndex`] builder (`#109`).

mod accessors;
pub(crate) mod arkui_v2;
pub(crate) mod hierarchy;
mod observed;
mod sdk;
pub(crate) mod storage;
mod storage_handles;
mod view_methods;
mod wrappers;

use std::collections::{BTreeSet, HashMap, HashSet};

use erek_analysis::callgraph::reactive::{
    ChannelCanaryPolicy, ChannelDomain, ChannelRegistry, DataSourceMethodKind, ReactiveMemberIndex,
    ReactiveModelIndex,
};
use erek_analysis::dataflow::StaticLexEnvIndex;
use erek_analysis::module_link::ModuleLinkTable;
use erek_ir::{FuncId, InstId, Module, Op, Sym, ValueDef};

pub(crate) use self::accessors::PeeledVals;
use self::accessors::{CollectedAccessors, collect_prototypes_and_accessors};
#[cfg(feature = "taint")]
pub(crate) use self::accessors::{
    EscapedClasses, is_confirmed_non_class_ctor, resolve_class_member_key,
};
use self::observed::{FinalizedBridgesAndViews, finalize_bridges_and_escaped_views};
use self::view_methods::{is_arkui_view_setter_free_backing_name, is_view_bookkeeping_method_name};
use self::wrappers::{ScannedWrappersAndUi, scan_wrappers_and_ui_calls};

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
    let hier = &v2_scan.view_hierarchy;
    let explicit_global_written_syms = &hier.explicit_global_written_syms;
    let mut global_written_syms: HashSet<Sym> = explicit_global_written_syms.clone();
    if hier.has_dyn_global_store {
        let mut si = 0usize;
        while si < module.sym.len() {
            global_written_syms.insert(Sym::new(si as u32));
            si += 1;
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

    let mut acc_state = collect_prototypes_and_accessors(&peeled, module, v2_scan);
    let mut wrap_state = scan_wrappers_and_ui_calls(
        &peeled,
        module,
        links,
        &global_written_syms,
        explicit_global_written_syms,
        v2_scan,
        &acc_state.view_related_funcs,
        channels,
    );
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
        v2_scan,
        &v2_safe_class_calls,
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
        reactive_view_classes: hier.view_class_sites.clone(),
        sdk_lifecycle_classes: sdk_and_storage.sdk_lifecycle_class_sites,
        observed_classes,
        view_related_funcs,
        escaped_view_classes,
        ctor_to_class_site: hier.ctor_to_class_site.clone(),
        class_super_site: hier.class_super_site.clone(),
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
        observed_decorator_calls: hier.observed_decorator_calls.clone(),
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
        member_index: ReactiveMemberIndex::default(),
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
    if !hier.escaped_cls.all_escaped
        && !hier.escaped_cls.sites.is_empty()
        && (!escaped_proto.syms.is_empty() || escaped_proto.opaque)
    {
        model.set_escaped_unknown_proto_overrides(
            hier.escaped_cls.sites.iter().copied().collect(),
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
