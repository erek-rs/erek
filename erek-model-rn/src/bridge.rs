//! React Native guest cross-VM [`BridgeSurface`] extraction and [`RnAnalysisModel`]
//! (`feature = "analysis"`, zero `erek-taint` dependency).
//!
//! Propagates React Native bridge carrier tags (`react-native`,
//! `TurboModuleRegistry`, `__turboModuleProxy`, `NativeModules`,
//! `DeviceEventEmitter`, `NativeEventEmitter`) across ES imports, Metro `__d` /
//! `_$$_REQUIRE` CommonJS exports (including numeric Metro IDs), 1-argument Babel
//! interop wrappers, [`StaticLexEnvIndex`] closure slots, and `this.<field>` class
//! properties to extract:
//! - Static [`BridgeModuleImportSite`]s and dynamic module-lookup [`erek_ir::InstId`]s from
//!   `TurboModuleRegistry.get` / `getEnforcing`, `global.__turboModuleProxy`, and
//!   `NativeModules.<Mod>` / `NativeModules["<Mod>"]`;
//! - [`BridgeEventListenerSite`]s from `DeviceEventEmitter` /
//!   `RCTDeviceEventEmitter` (falling back to
//!   [`RnSymbols::BRIDGE_PAYLOAD_GLOBAL`] when unwired by host emissions) and
//!   `new NativeEventEmitter(...)` `.addListener(event, cb)` subscriptions bound to
//!   the configured [`ChannelDomain`];
//! - Guest-to-host [`BridgeEventEmitSite`]s from `DeviceEventEmitter` /
//!   `RCTDeviceEventEmitter` / `NativeEventEmitter` `.emit(event, payload)` calls.
//!
//! [`RnAnalysisModel`] packages [`RN_SPECIFIER_POLICY`], copy-on-first-write
//! [`recover_metro_modules`] detection (`needs_prepare_module`,
//! `prepare_module_cow`), [`PrepareCtx`]-cached [`plan_rn_entry_model`] and
//! [`ReactiveModelIndex`] construction, [`RnChannels::CANARY_POLICY`], and ranged
//! [`BridgeSurface`] extraction into [`AnalysisPlatform`] so
//! [`erek_analysis::bridge::link_bridge_modules`] links guest bundles against any
//! host [`AnalysisPlatform`] without cross-model crate dependencies.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;

use erek_analysis::bridge::{
    AnalysisPlatform, BridgeEventEmitSite, BridgeEventListenerSite, BridgeEventPayload,
    BridgeModuleImportSite, BridgeSurface, PrepareCtx, PrepareStatus,
};
use erek_analysis::callgraph::{ChannelCanaryPolicy, ChannelDomain, ReactiveModelIndex};
use erek_analysis::dataflow::{
    May, OpenFlags, SlotDomain, SlotFlowBuilder, SlotKey, StaticLexEnvIndex, const_string_sym,
};
use erek_analysis::lifecycle::EntryPlan;
use erek_analysis::module_link::{ModuleLinkTable, SpecifierPolicy};
use erek_ir::collections::{DenseId, DetHashMap};
use erek_ir::consts::ConstView;
use erek_ir::frame::FrameSlots;
use erek_ir::function::{FunctionData, ValueDef};
use erek_ir::id::{ClassId, FuncId, Sym, ValueId};
use erek_ir::module::{Module, ModuleRecordKind};
use erek_ir::op::{CallKind, Op};
use erek_ir::query::{CarrierPolicy, FuncValueRoots, ValueRoots};

use crate::lifecycle::{RnSymbols, plan_rn_entry_model, resolve_rn_callee_name_indexed};
use crate::metro::{
    InteropCalleeIndex, const_string_from_val, const_string_sym_str, has_unrecovered_metro_work,
    recover_metro_modules, recover_metro_modules_cow, sym_str,
};
use crate::reactive::{
    CjsFactoryShape, CustomSlotInterner, FuncGroupTable, REQ_GROUP_CAP, RnChannelDomains,
    RnChannels, build_rn_reactive_index_with_lex_env_and_channels, cjs_store_parts,
    for_each_cjs_factory, for_each_req_func, func_movs, is_interop_callee, is_this_param,
    prop_key_sym,
};
use crate::specifier::{RN_SPECIFIER_POLICY, normalize_rn_specifier, rn_canonical_import_alias};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum RnCarrierTag {
    ReactNativePkg,
    TurboModuleRegistry,
    TurboModuleProxyFn,
    NativeModules,
    DeviceEventEmitter,
    NativeEventEmitter,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct RnCarrierTagSet(u8);

impl RnCarrierTagSet {
    #[inline]
    const fn bit(tag: RnCarrierTag) -> u8 {
        match tag {
            RnCarrierTag::ReactNativePkg => 1 << 0,
            RnCarrierTag::TurboModuleRegistry => 1 << 1,
            RnCarrierTag::TurboModuleProxyFn => 1 << 2,
            RnCarrierTag::NativeModules => 1 << 3,
            RnCarrierTag::DeviceEventEmitter => 1 << 4,
            RnCarrierTag::NativeEventEmitter => 1 << 5,
        }
    }

    #[inline]
    const fn singleton(tag: RnCarrierTag) -> Self {
        Self(Self::bit(tag))
    }

    #[inline]
    const fn is_empty(self) -> bool {
        self.0 == 0
    }

    #[inline]
    const fn contains(self, tag: RnCarrierTag) -> bool {
        (self.0 & Self::bit(tag)) != 0
    }

    #[inline]
    fn insert(&mut self, tag: RnCarrierTag) -> bool {
        let next = self.0 | Self::bit(tag);
        let changed = next != self.0;
        self.0 = next;
        changed
    }

    #[inline]
    fn union_with(&mut self, other: Self) -> bool {
        let next = self.0 | other.0;
        let changed = next != self.0;
        self.0 = next;
        changed
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EventEmitterKind {
    Device,
    Native,
}

#[derive(Clone, Default)]
struct CjsCarrierExports {
    direct_tags: RnCarrierTagSet,
    named_tags: BTreeMap<Sym, RnCarrierTagSet>,
}

struct CarrierMaps {
    val_tags: DetHashMap<ValueId, RnCarrierTagSet>,
}

/// Composable React Native / Metro [`AnalysisPlatform`] adapter (`feature = "analysis"`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RnAnalysisModel {
    channels: RnChannelDomains,
}

impl RnAnalysisModel {
    /// Construct a standalone [`RnAnalysisModel`] with [`RnChannelDomains::default()`].
    #[must_use]
    pub fn new() -> Self {
        Self {
            channels: RnChannelDomains::default(),
        }
    }

    /// Construct an [`RnAnalysisModel`] bound to pre-allocated `channels`.
    #[must_use]
    pub const fn with_channels(channels: RnChannelDomains) -> Self {
        Self { channels }
    }

    /// Return the bound [`RnChannelDomains`] of this model.
    #[must_use]
    #[inline]
    pub const fn channels(&self) -> RnChannelDomains {
        self.channels
    }
}

impl AnalysisPlatform for RnAnalysisModel {
    fn specifier_policy(&self) -> SpecifierPolicy {
        RN_SPECIFIER_POLICY
    }

    fn needs_prepare_module(&self, module: &Module) -> bool {
        has_unrecovered_metro_work(module)
    }

    fn prepare_module(&self, module: &mut Module) {
        if has_unrecovered_metro_work(module) {
            let _ = recover_metro_modules(module);
        }
    }

    fn prepare_module_cow(
        &self,
        module: &mut Cow<'_, Module>,
        ctx: &mut PrepareCtx,
    ) -> PrepareStatus {
        if recover_metro_modules_cow(module) {
            ctx.invalidate_after_in_place_mutation();
            PrepareStatus::Mutated
        } else {
            PrepareStatus::Unchanged
        }
    }

    fn plan_entry(
        &self,
        module: &Module,
        links: &ModuleLinkTable,
        manifest_json: Option<&str>,
    ) -> EntryPlan {
        plan_rn_entry_model(module, links, manifest_json)
    }

    fn plan_entry_with_ctx(
        &self,
        module: &Module,
        ctx: &mut PrepareCtx,
        manifest_json: Option<&str>,
    ) -> EntryPlan {
        let links = ctx.ensure_links(module);
        plan_rn_entry_model(module, links, manifest_json)
    }

    fn build_reactive_model(&self, module: &Module, links: &ModuleLinkTable) -> ReactiveModelIndex {
        let lex_env = StaticLexEnvIndex::build(module, links);
        build_rn_reactive_index_with_lex_env_and_channels(module, links, &lex_env, self.channels)
    }

    fn build_reactive_model_with_ctx(
        &self,
        module: &Module,
        ctx: &mut PrepareCtx,
    ) -> ReactiveModelIndex {
        let (links, lex_env) = ctx.ensure_links_and_lex_env(module);
        build_rn_reactive_index_with_lex_env_and_channels(module, links, lex_env, self.channels)
    }

    fn canary_policy(&self) -> ChannelCanaryPolicy {
        RnChannels::CANARY_POLICY
    }

    fn extract_bridge_surface_in_range(
        &self,
        module: &Module,
        links: &ModuleLinkTable,
        func_range: Range<usize>,
    ) -> BridgeSurface {
        extract_rn_bridge_surface_in_range_with_domain(
            module,
            links,
            func_range,
            self.channels.device_event,
        )
    }
}

/// Extract the React Native guest [`BridgeSurface`] across all functions in `module`
/// using [`RN_SPECIFIER_POLICY`] and [`RnChannelDomains::default()`].
#[must_use]
pub fn extract_rn_bridge_surface(module: &Module) -> BridgeSurface {
    let links = ModuleLinkTable::build_with_policy(module, None, RN_SPECIFIER_POLICY);
    extract_rn_bridge_surface_in_range(module, &links, 0..module.functions.len())
}

/// Extract the React Native guest [`BridgeSurface`] restricted to `module.functions[func_range]`
/// using a prebuilt [`ModuleLinkTable`] and [`RnChannelDomains::default()`].
#[must_use]
pub fn extract_rn_bridge_surface_in_range(
    module: &Module,
    links: &ModuleLinkTable,
    func_range: Range<usize>,
) -> BridgeSurface {
    extract_rn_bridge_surface_in_range_with_domain(
        module,
        links,
        func_range,
        RnChannelDomains::default().device_event,
    )
}

/// Extract the React Native guest [`BridgeSurface`] restricted to `module.functions[func_range]`
/// using a prebuilt [`ModuleLinkTable`] and explicit `event_domain`.
#[must_use]
pub fn extract_rn_bridge_surface_in_range_with_domain(
    module: &Module,
    links: &ModuleLinkTable,
    func_range: Range<usize>,
    event_domain: ChannelDomain,
) -> BridgeSurface {
    let range = clamped_func_range(module, func_range);
    let mut surface = BridgeSurface::default();
    if range.is_empty() {
        return surface;
    }

    let lex_env = StaticLexEnvIndex::build(module, links);
    let mut interop_idx = InteropCalleeIndex::new(module);
    let metro_entries = collect_metro_entry_funcs(module);
    let carriers = propagate_rn_carriers(
        module,
        links,
        &lex_env,
        &mut interop_idx,
        &metro_entries,
        range.clone(),
    );

    for fi in range {
        let fid = FuncId::new(fi as u32);
        let Some(fd) = module.func(fid) else {
            continue;
        };
        if fd.is_external || fd.blocks.is_empty() {
            continue;
        }
        let movs = FuncValueRoots::build(module, fd, CarrierPolicy::MOVS);
        for &b in &fd.blocks {
            let Some(bb) = module.block(b) else { continue };
            for &iid in &bb.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                match &inst.op {
                    Op::LoadProp { object, name } if inst.result.is_some() => {
                        let prop = sym_str(module, *name);
                        if is_valid_native_module_prop(prop)
                            && is_native_modules_object(
                                module,
                                links,
                                &mut interop_idx,
                                fid,
                                movs.peel(*object),
                                &carriers.val_tags,
                            )
                        {
                            surface.module_imports.push(BridgeModuleImportSite {
                                func: fid,
                                block: b,
                                inst: iid,
                                module_name: prop.to_owned(),
                            });
                        }
                    }
                    Op::LoadPropDyn { object, key } if inst.result.is_some() => {
                        if is_native_modules_object(
                            module,
                            links,
                            &mut interop_idx,
                            fid,
                            movs.peel(*object),
                            &carriers.val_tags,
                        ) {
                            if let Some(prop) = const_string_from_val(module, *key) {
                                if is_valid_native_module_prop(&prop) {
                                    surface.module_imports.push(BridgeModuleImportSite {
                                        func: fid,
                                        block: b,
                                        inst: iid,
                                        module_name: prop,
                                    });
                                } else if prop.is_empty() {
                                    surface.dynamic_module_imports.push(iid);
                                }
                            } else {
                                surface.dynamic_module_imports.push(iid);
                            }
                        }
                    }
                    Op::LoadPropIdx { object, .. } if inst.result.is_some() => {
                        if is_native_modules_object(
                            module,
                            links,
                            &mut interop_idx,
                            fid,
                            movs.peel(*object),
                            &carriers.val_tags,
                        ) {
                            surface.dynamic_module_imports.push(iid);
                        }
                    }
                    Op::Call {
                        callee,
                        args,
                        kind: CallKind::Direct | CallKind::Dynamic,
                        ..
                    } => {
                        let pc = movs.peel(*callee);
                        let cname = resolve_rn_callee_name_indexed(
                            module,
                            links,
                            &mut interop_idx,
                            fid,
                            pc,
                        );
                        if is_turbo_lookup_call(
                            module,
                            pc,
                            &movs,
                            cname.as_deref(),
                            &carriers.val_tags,
                        ) {
                            if inst.result.is_some() {
                                if let Some(&arg0) = args.first()
                                    && let Some(mod_name) = const_string_from_val(module, arg0)
                                    && !mod_name.is_empty()
                                {
                                    surface.module_imports.push(BridgeModuleImportSite {
                                        func: fid,
                                        block: b,
                                        inst: iid,
                                        module_name: mod_name,
                                    });
                                } else {
                                    surface.dynamic_module_imports.push(iid);
                                }
                            }
                        } else if let Some(emitter_kind) = classify_event_listener_call(
                            module,
                            pc,
                            cname.as_deref(),
                            &carriers.val_tags,
                        ) {
                            if let (Some(&ev_v), Some(&cb_v)) = (args.first(), args.get(1)) {
                                surface.event_listeners.push(BridgeEventListenerSite {
                                    func: fid,
                                    block: b,
                                    inst: iid,
                                    event_name: const_string_from_val(module, ev_v),
                                    callback: cb_v,
                                    unwired_payload_global: match emitter_kind {
                                        EventEmitterKind::Device => {
                                            Some(RnSymbols::BRIDGE_PAYLOAD_GLOBAL)
                                        }
                                        EventEmitterKind::Native => None,
                                    },
                                    channel_domain: event_domain,
                                });
                            }
                        } else if is_event_emit_call(
                            module,
                            pc,
                            cname.as_deref(),
                            &carriers.val_tags,
                        ) {
                            if let (Some(&ev_v), Some(&payload)) = (args.first(), args.get(1)) {
                                surface.event_emits.push(BridgeEventEmitSite {
                                    func: fid,
                                    block: b,
                                    inst: iid,
                                    event_name: const_string_from_val(module, ev_v),
                                    event_sym: const_string_sym(module, ev_v),
                                    payload: BridgeEventPayload::Direct(payload),
                                    from_host: false,
                                });
                            } else {
                                surface.unresolved_emit_sites += 1;
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    surface
}

fn clamped_func_range(module: &Module, range: Range<usize>) -> Range<usize> {
    let end = range.end.min(module.functions.len());
    let start = range.start.min(end);
    start..end
}

fn collect_metro_entry_funcs(module: &Module) -> BTreeSet<FuncId> {
    let mut out = BTreeSet::new();
    for rec in &module.module_records {
        if matches!(rec.kind, ModuleRecordKind::Metro { .. })
            && let Some(efid) = rec.entry_func
        {
            out.insert(efid);
        }
    }
    out
}

fn lookup_val_tags(
    val_tags: &DetHashMap<ValueId, RnCarrierTagSet>,
    val: ValueId,
) -> RnCarrierTagSet {
    val_tags.get(&val).copied().unwrap_or_default()
}

fn collect_cjs_factory_shapes(
    module: &Module,
    cjs_exports: &mut DetHashMap<FuncId, CjsCarrierExports>,
) -> (DetHashMap<FuncId, CjsFactoryShape>, Vec<FuncId>) {
    let mut shapes: DetHashMap<FuncId, CjsFactoryShape> = DetHashMap::default();
    let mut cjs_entry_funcs: Vec<FuncId> = Vec::new();
    for_each_cjs_factory(module, |efid, _fd, shape, bag_roots| {
        cjs_entry_funcs.push(efid);
        let mut static_exp = CjsCarrierExports::default();
        for bag_root in bag_roots {
            if let Some(ValueDef::Inst(iid)) = module.value(bag_root).map(|v| v.def)
                && let Some(Op::AllocObject { shape: obj_shape }) = module.inst(iid).map(|i| &i.op)
                && let Some(ConstView::ObjectLiteral(entries)) = module.consts.get(*obj_shape)
            {
                for entry in entries {
                    if let (Some(ConstView::String(ks)), Some(ConstView::String(vs))) =
                        (module.consts.get(entry.key), module.consts.get(entry.value))
                        && let Some(tag) = tag_for_ident(sym_str(module, vs))
                    {
                        let k = sym_str(module, ks);
                        if !k.is_empty() {
                            static_exp.named_tags.entry(ks).or_default().insert(tag);
                            if k == "default" {
                                static_exp.direct_tags.insert(tag);
                            }
                        }
                    }
                }
            }
        }
        if !static_exp.direct_tags.is_empty() || !static_exp.named_tags.is_empty() {
            cjs_exports.insert(efid, static_exp);
        }
        shapes.insert(efid, shape);
    });
    (shapes, cjs_entry_funcs)
}

#[expect(
    clippy::too_many_arguments,
    reason = "single-instruction static carrier seeder inspects module, links, interop index, and caller frame together"
)]
fn static_inst_carrier_tags(
    module: &Module,
    links: &ModuleLinkTable,
    interop_idx: &mut InteropCalleeIndex<'_>,
    fid: FuncId,
    f_cid: ClassId,
    fd: &FunctionData,
    movs: &FuncValueRoots,
    is_metro_factory: bool,
    op: &Op,
    res: ValueId,
) -> RnCarrierTagSet {
    let mut tags = RnCarrierTagSet::default();
    match op {
        Op::TryGetGlobal { name, .. } => {
            if let Some(tag) = tag_for_ident(sym_str(module, *name)) {
                tags.insert(tag);
            }
        }
        Op::LoadProp { .. } | Op::LoadPropDyn { .. } => {
            if let Some((object, psym)) = prop_key_sym(module, op)
                && let Some(tag) = tag_for_rn_prop(sym_str(module, psym))
            {
                if is_global_like_obj(module, fd, is_metro_factory, movs.peel(object)) {
                    tags.insert(tag);
                } else if let Some(cname) =
                    resolve_rn_callee_name_indexed(module, links, interop_idx, fid, res)
                    && let Some(rtag) = tag_for_resolved_name(&cname)
                {
                    tags.insert(rtag);
                }
            }
        }
        Op::RequireModule { .. } | Op::LoadModuleVar { .. } | Op::GetModuleNamespace { .. } => {
            if let Some(cname) =
                resolve_rn_callee_name_indexed(module, links, interop_idx, fid, res)
                && let Some(tag) = tag_for_resolved_name(&cname)
            {
                tags.insert(tag);
            }
            if let Op::LoadModuleVar { index, kind } = op
                && !kind.is_local()
                && let Some(ext) = links.external_load(f_cid, *index)
            {
                for &(spec_sym, imp_sym) in &ext.external_imports {
                    if let Some(tag) = tag_for_external_import(module, spec_sym, imp_sym) {
                        tags.insert(tag);
                    }
                }
            }
        }
        Op::Call {
            kind: CallKind::Direct | CallKind::Dynamic,
            ..
        } => {
            if let Some(cname) =
                resolve_rn_callee_name_indexed(module, links, interop_idx, fid, res)
                && let Some(tag) = tag_for_resolved_name(&cname)
            {
                tags.insert(tag);
            }
        }
        Op::Call {
            callee,
            kind: CallKind::New | CallKind::NewSpread,
            ..
        } => {
            let pc = movs.peel(*callee);
            if resolve_rn_callee_name_indexed(module, links, interop_idx, fid, pc)
                .is_some_and(|c| c == "NativeEventEmitter" || c.ends_with(".NativeEventEmitter"))
            {
                tags.insert(RnCarrierTag::NativeEventEmitter);
            }
        }
        _ => {}
    }
    tags
}

fn seed_resolved_export_val(
    module: &Module,
    links: &ModuleLinkTable,
    interop_idx: &mut InteropCalleeIndex<'_>,
    efid: FuncId,
    val: ValueId,
    peeled_val: ValueId,
    builder: &mut SlotFlowBuilder<BridgeSlotState>,
) -> bool {
    if let Some(cname) =
        resolve_rn_callee_name_indexed(module, links, interop_idx, efid, peeled_val)
        && let Some(tag) = tag_for_resolved_name(&cname)
    {
        builder.seed(
            SlotKey::Value(val),
            BridgeSlotState::from_tags(RnCarrierTagSet::singleton(tag)),
        );
        true
    } else {
        false
    }
}

#[derive(Clone, Default, PartialEq, Eq)]
struct BridgeSlotState {
    tags: RnCarrierTagSet,
    reqs: May<u32, OpenFlags>,
}

impl BridgeSlotState {
    #[inline]
    const fn from_tags(tags: RnCarrierTagSet) -> Self {
        Self {
            tags,
            reqs: May::empty(),
        }
    }

    #[inline]
    const fn is_bottom(&self) -> bool {
        self.tags.is_empty() && self.reqs.is_bottom()
    }
}

struct BridgeSlotDomain;

impl SlotDomain for BridgeSlotDomain {
    type Fact = BridgeSlotState;

    #[inline]
    fn is_bottom(&self, fact: &Self::Fact) -> bool {
        fact.is_bottom()
    }

    #[inline]
    fn join_from(&self, dst: &mut Self::Fact, src: &Self::Fact) -> bool {
        let c_tags = dst.tags.union_with(src.tags);
        let c_reqs = dst
            .reqs
            .join_capped(&src.reqs, REQ_GROUP_CAP, OpenFlags::OVERFLOW);
        c_tags || c_reqs
    }
}

struct WatchedPropLoad {
    psym: Sym,
    rn_prop_tag: Option<RnCarrierTag>,
    is_default: bool,
    wired_overflow: bool,
    res: ValueId,
}

fn propagate_rn_carriers(
    module: &Module,
    links: &ModuleLinkTable,
    lex_env: &StaticLexEnvIndex,
    interop_idx: &mut InteropCalleeIndex<'_>,
    metro_entries: &BTreeSet<FuncId>,
    range: Range<usize>,
) -> CarrierMaps {
    let mut cjs_exports: DetHashMap<FuncId, CjsCarrierExports> = DetHashMap::default();
    let (cjs_shapes, cjs_entry_funcs) = collect_cjs_factory_shapes(module, &mut cjs_exports);

    let mut scan_funcs: Vec<FuncId> = Vec::with_capacity(range.len() + cjs_entry_funcs.len());
    for fi in range.clone() {
        scan_funcs.push(FuncId::new(fi as u32));
    }
    for &efid in &cjs_entry_funcs {
        if !range.contains(&efid.index()) {
            scan_funcs.push(efid);
        }
    }

    let roots = ValueRoots::build(module, CarrierPolicy::MOVS);
    let mut builder = SlotFlowBuilder::<BridgeSlotState>::new();
    let mut slots = CustomSlotInterner::default();
    let mut req_groups = FuncGroupTable::default();
    let mut prop_loads: Vec<WatchedPropLoad> = Vec::new();
    let mut prop_loads_by_obj: DetHashMap<ValueId, Vec<u32>> = DetHashMap::default();
    let mut new_emitters_by_callee: DetHashMap<ValueId, Vec<ValueId>> = DetHashMap::default();
    let mut default_named_to_direct: DetHashMap<u32, FuncId> = DetHashMap::default();
    let mut has_seed = false;

    for &efid in &cjs_entry_funcs {
        if let Some(static_exp) = cjs_exports.get(&efid) {
            if !static_exp.direct_tags.is_empty() {
                builder.seed(
                    slots.cjs_direct(efid),
                    BridgeSlotState::from_tags(static_exp.direct_tags),
                );
                has_seed = true;
            }
            for (&ks, &ntags) in &static_exp.named_tags {
                if !ntags.is_empty() {
                    builder.seed(slots.cjs_named(efid, ks), BridgeSlotState::from_tags(ntags));
                    has_seed = true;
                }
            }
        }
    }

    for fid in scan_funcs {
        let Some(fd) = module.func(fid) else { continue };
        if fd.is_external || fd.blocks.is_empty() {
            continue;
        }
        let f_cid = links.func_class(fid).unwrap_or(fd.class_id);
        let is_metro = metro_entries.contains(&fid);
        let cjs_shape = cjs_shapes.get(&fid);
        let mut tmp_movs = None;
        let movs = func_movs(module, fd, cjs_shape, &mut tmp_movs);

        for &b in &fd.blocks {
            let Some(bb) = module.block(b) else { continue };
            for &iid in &bb.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                if let Some(res) = inst.result {
                    let init_tags = static_inst_carrier_tags(
                        module,
                        links,
                        interop_idx,
                        fid,
                        f_cid,
                        fd,
                        movs,
                        is_metro,
                        &inst.op,
                        res,
                    );
                    if !init_tags.is_empty() {
                        builder.seed(SlotKey::Value(res), BridgeSlotState::from_tags(init_tags));
                        has_seed = true;
                    }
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
                    Op::Call {
                        callee,
                        kind: CallKind::New | CallKind::NewSpread,
                        ..
                    } => {
                        if let Some(res) = inst.result {
                            builder.mark_derived_value(res);
                            new_emitters_by_callee.entry(*callee).or_default().push(res);
                        }
                    }
                    Op::LoadProp { .. } | Op::LoadPropDyn { .. } => {
                        if let Some(res) = inst.result
                            && let Some((object, psym)) = prop_key_sym(module, &inst.op)
                        {
                            builder.mark_derived_value(res);
                            let po = movs.peel(object);
                            if is_this_param(module, fd, po) {
                                builder
                                    .add_edge(slots.class_prop(f_cid, psym), SlotKey::Value(res));
                            }
                            let prop = sym_str(module, psym);
                            let is_default = prop == "default";
                            if is_default {
                                builder.add_value_flow(object, SlotKey::Value(res));
                            }
                            let load_idx = <u32 as DenseId>::from_index(prop_loads.len());
                            prop_loads.push(WatchedPropLoad {
                                psym,
                                rn_prop_tag: (!is_default).then(|| tag_for_rn_prop(prop)).flatten(),
                                is_default,
                                wired_overflow: false,
                                res,
                            });
                            prop_loads_by_obj.entry(object).or_default().push(load_idx);
                        }
                    }
                    Op::StoreProp { .. }
                    | Op::StoreOwnPropName { .. }
                    | Op::StorePropDyn { .. }
                    | Op::StoreOwnPropDyn { .. }
                    | Op::Return { value: Some(_) } => {
                        if let Op::Return { value: Some(rv) } = &inst.op {
                            if let Some(sh) = cjs_shape {
                                has_seed |= seed_resolved_export_val(
                                    module,
                                    links,
                                    interop_idx,
                                    fid,
                                    *rv,
                                    sh.movs.peel(*rv),
                                    &mut builder,
                                );
                                builder.add_value_flow(*rv, slots.cjs_direct(fid));
                            }
                        } else if let Some(st) = cjs_store_parts(module, &inst.op) {
                            if is_this_param(module, fd, movs.peel(st.object)) {
                                builder.add_value_flow(st.value, slots.class_prop(f_cid, st.prop));
                            }
                            if let Some(sh) = cjs_shape {
                                if sh.is_direct_export(module, st.object, st.prop) {
                                    has_seed |= seed_resolved_export_val(
                                        module,
                                        links,
                                        interop_idx,
                                        fid,
                                        st.value,
                                        sh.movs.peel(st.value),
                                        &mut builder,
                                    );
                                    builder.add_value_flow(st.value, slots.cjs_direct(fid));
                                } else if sh.is_named_export(module, st.object, st.prop) {
                                    has_seed |= seed_resolved_export_val(
                                        module,
                                        links,
                                        interop_idx,
                                        fid,
                                        st.value,
                                        sh.movs.peel(st.value),
                                        &mut builder,
                                    );
                                    let named_slot = slots.cjs_named(fid, st.prop);
                                    builder.add_value_flow(st.value, named_slot);
                                    if sym_str(module, st.prop) == "default"
                                        && let SlotKey::Custom(cid) = named_slot
                                    {
                                        default_named_to_direct.insert(cid, fid);
                                    }
                                }
                            }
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
                                if let Some(gid) = req_groups.intern(targets) {
                                    builder.seed(
                                        SlotKey::Value(res),
                                        BridgeSlotState {
                                            tags: RnCarrierTagSet::default(),
                                            reqs: May::singleton(gid),
                                        },
                                    );
                                    has_seed = true;
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    if !has_seed {
        return CarrierMaps {
            val_tags: DetHashMap::default(),
        };
    }

    let domain = BridgeSlotDomain;
    let mut req_targets_buf: Vec<FuncId> = Vec::new();
    let flow = builder.solve_with_hook(module, &roots, &domain, |slot_key, runtime| {
        if let SlotKey::Custom(cid) = slot_key {
            if let Some(&efid) = default_named_to_direct.get(&cid) {
                let tags = runtime.get(slot_key).tags;
                if !tags.is_empty() {
                    runtime.join_into(slots.cjs_direct(efid), &BridgeSlotState::from_tags(tags));
                }
            }
            return;
        }
        let SlotKey::Value(val) = slot_key else {
            return;
        };
        if let Some(load_indices) = prop_loads_by_obj.get(&val) {
            let (obj_tags, is_overflow, has_reqs) = {
                let st = runtime.get(slot_key);
                (st.tags, st.reqs.has_overflow(), st.reqs.has_any_candidate())
            };
            let any_unwired = has_reqs
                && load_indices.iter().any(|&i| {
                    prop_loads
                        .get(i as usize)
                        .is_some_and(|l| !l.wired_overflow)
                });
            req_targets_buf.clear();
            if any_unwired {
                for_each_req_func(
                    &runtime.get(slot_key).reqs,
                    &req_groups,
                    &cjs_entry_funcs,
                    |efid| req_targets_buf.push(efid),
                );
            }
            for &lidx in load_indices {
                let Some(load) = prop_loads.get_mut(lidx as usize) else {
                    continue;
                };
                if let Some(tag) = load.rn_prop_tag
                    && obj_tags.contains(RnCarrierTag::ReactNativePkg)
                {
                    runtime.join_into(
                        SlotKey::Value(load.res),
                        &BridgeSlotState::from_tags(RnCarrierTagSet::singleton(tag)),
                    );
                }
                if has_reqs && !load.wired_overflow {
                    if is_overflow {
                        load.wired_overflow = true;
                    }
                    let dst = SlotKey::Value(load.res);
                    for &efid in &req_targets_buf {
                        runtime.add_edge(slots.cjs_named(efid, load.psym), dst);
                        if load.is_default {
                            runtime.add_edge(slots.cjs_direct(efid), dst);
                        }
                    }
                }
            }
        }
        if let Some(emitter_results) = new_emitters_by_callee.get(&val)
            && runtime
                .get(slot_key)
                .tags
                .contains(RnCarrierTag::NativeEventEmitter)
        {
            let nee_fact = BridgeSlotState::from_tags(RnCarrierTagSet::singleton(
                RnCarrierTag::NativeEventEmitter,
            ));
            for &res in emitter_results {
                runtime.join_into(SlotKey::Value(res), &nee_fact);
            }
        }
    });

    let mut val_tags: DetHashMap<ValueId, RnCarrierTagSet> = DetHashMap::default();
    for (val, state) in flow.iter_values() {
        if !state.tags.is_empty() {
            val_tags.insert(val, state.tags);
        }
    }

    CarrierMaps { val_tags }
}

fn is_native_modules_object(
    module: &Module,
    links: &ModuleLinkTable,
    interop_idx: &mut InteropCalleeIndex<'_>,
    caller: FuncId,
    root: ValueId,
    val_tags: &DetHashMap<ValueId, RnCarrierTagSet>,
) -> bool {
    if lookup_val_tags(val_tags, root).contains(RnCarrierTag::NativeModules) {
        return true;
    }
    resolve_rn_callee_name_indexed(module, links, interop_idx, caller, root).is_some_and(|c| {
        matches!(
            c.as_str(),
            "NativeModules"
                | "react-native.NativeModules"
                | "global.NativeModules"
                | "globalThis.NativeModules"
        ) || c.ends_with(".NativeModules")
    })
}

fn inst_prop_load(module: &Module, root: ValueId) -> Option<(ValueId, &str)> {
    let ValueDef::Inst(iid) = module.value(root)?.def else {
        return None;
    };
    match &module.inst(iid)?.op {
        Op::LoadProp { object, name } => Some((*object, sym_str(module, *name))),
        Op::LoadPropDyn { object, key } => Some((*object, const_string_sym_str(module, *key)?)),
        _ => None,
    }
}

fn is_turbo_lookup_call(
    module: &Module,
    callee_root: ValueId,
    movs: &FuncValueRoots,
    cname: Option<&str>,
    val_tags: &DetHashMap<ValueId, RnCarrierTagSet>,
) -> bool {
    if lookup_val_tags(val_tags, callee_root).contains(RnCarrierTag::TurboModuleProxyFn) {
        return true;
    }
    if cname.is_some_and(|c| {
        matches!(
            c,
            "__turboModuleProxy"
                | "TurboModuleRegistry.get"
                | "TurboModuleRegistry.getEnforcing"
                | "react-native.TurboModuleRegistry.get"
                | "react-native.TurboModuleRegistry.getEnforcing"
        ) || c.ends_with(".__turboModuleProxy")
            || c.ends_with(".TurboModuleRegistry.get")
            || c.ends_with(".TurboModuleRegistry.getEnforcing")
    }) {
        return true;
    }

    let Some((object, prop)) = inst_prop_load(module, callee_root) else {
        return false;
    };
    if !matches!(prop, "get" | "getEnforcing") {
        return false;
    }
    if lookup_val_tags(val_tags, object).contains(RnCarrierTag::TurboModuleRegistry) {
        return true;
    }
    let obj_root = movs.peel(object);
    matches!(
        module
            .value(obj_root)
            .and_then(|v| match v.def {
                ValueDef::Inst(li) => module.inst(li).map(|i| &i.op),
                _ => None,
            }),
        Some(Op::LoadProp { name: oname, .. } | Op::TryGetGlobal { name: oname, .. })
            if sym_str(module, *oname) == "TurboModuleRegistry"
    )
}

fn classify_event_listener_call(
    module: &Module,
    callee_root: ValueId,
    cname: Option<&str>,
    val_tags: &DetHashMap<ValueId, RnCarrierTagSet>,
) -> Option<EventEmitterKind> {
    if cname.is_some_and(|c| {
        matches!(
            c,
            "DeviceEventEmitter.addListener"
                | "RCTDeviceEventEmitter.addListener"
                | "react-native.DeviceEventEmitter.addListener"
                | "react-native.RCTDeviceEventEmitter.addListener"
        ) || c.ends_with(".DeviceEventEmitter.addListener")
            || c.ends_with(".RCTDeviceEventEmitter.addListener")
    }) {
        return Some(EventEmitterKind::Device);
    }
    if cname.is_some_and(|c| {
        c == "NativeEventEmitter.addListener" || c.ends_with(".NativeEventEmitter.addListener")
    }) {
        return Some(EventEmitterKind::Native);
    }

    let (object, prop) = inst_prop_load(module, callee_root)?;
    if prop != "addListener" {
        return None;
    }
    let tags = lookup_val_tags(val_tags, object);
    if tags.contains(RnCarrierTag::DeviceEventEmitter) {
        Some(EventEmitterKind::Device)
    } else if tags.contains(RnCarrierTag::NativeEventEmitter) {
        Some(EventEmitterKind::Native)
    } else {
        None
    }
}

fn is_event_emit_call(
    module: &Module,
    callee_root: ValueId,
    cname: Option<&str>,
    val_tags: &DetHashMap<ValueId, RnCarrierTagSet>,
) -> bool {
    if cname.is_some_and(|c| {
        matches!(
            c,
            "DeviceEventEmitter.emit"
                | "RCTDeviceEventEmitter.emit"
                | "react-native.DeviceEventEmitter.emit"
                | "react-native.RCTDeviceEventEmitter.emit"
        ) || c.ends_with(".DeviceEventEmitter.emit")
            || c.ends_with(".RCTDeviceEventEmitter.emit")
    }) {
        return true;
    }

    let Some((object, prop)) = inst_prop_load(module, callee_root) else {
        return false;
    };
    if prop != "emit" {
        return false;
    }
    lookup_val_tags(val_tags, object).contains(RnCarrierTag::DeviceEventEmitter)
}

fn tag_for_external_import(module: &Module, spec_sym: Sym, imp_sym: Sym) -> Option<RnCarrierTag> {
    let raw_spec = sym_str(module, spec_sym);
    let norm_spec = normalize_rn_specifier(raw_spec);
    let spec = norm_spec.as_deref().unwrap_or(raw_spec);
    let imp = sym_str(module, imp_sym);
    if imp == "default" || imp == "*" {
        return tag_for_resolved_name(spec);
    }
    if let Some(canon) = rn_canonical_import_alias(spec, imp) {
        return tag_for_resolved_name(canon);
    }
    tag_for_rn_prop(imp).filter(|_| matches!(spec, "react-native" | "ReactNative"))
}

fn tag_for_ident(name: &str) -> Option<RnCarrierTag> {
    match name {
        "react-native" | "ReactNative" => Some(RnCarrierTag::ReactNativePkg),
        "TurboModuleRegistry" | "RN$Bridgeless" => Some(RnCarrierTag::TurboModuleRegistry),
        "__turboModuleProxy" => Some(RnCarrierTag::TurboModuleProxyFn),
        "NativeModules" => Some(RnCarrierTag::NativeModules),
        "DeviceEventEmitter" | "RCTDeviceEventEmitter" => Some(RnCarrierTag::DeviceEventEmitter),
        "NativeEventEmitter" => Some(RnCarrierTag::NativeEventEmitter),
        _ => None,
    }
}

fn tag_for_rn_prop(prop: &str) -> Option<RnCarrierTag> {
    match prop {
        "ReactNative" => Some(RnCarrierTag::ReactNativePkg),
        "TurboModuleRegistry" | "RN$Bridgeless" => Some(RnCarrierTag::TurboModuleRegistry),
        "__turboModuleProxy" => Some(RnCarrierTag::TurboModuleProxyFn),
        "NativeModules" => Some(RnCarrierTag::NativeModules),
        "DeviceEventEmitter" | "RCTDeviceEventEmitter" => Some(RnCarrierTag::DeviceEventEmitter),
        "NativeEventEmitter" => Some(RnCarrierTag::NativeEventEmitter),
        _ => None,
    }
}

fn tag_for_resolved_name(cname: &str) -> Option<RnCarrierTag> {
    if let Some(tag) = tag_for_ident(cname) {
        return Some(tag);
    }
    if let Some((_, leaf)) = cname.rsplit_once('.') {
        match leaf {
            "TurboModuleRegistry" => return Some(RnCarrierTag::TurboModuleRegistry),
            "__turboModuleProxy" => return Some(RnCarrierTag::TurboModuleProxyFn),
            "NativeModules" => return Some(RnCarrierTag::NativeModules),
            "DeviceEventEmitter" | "RCTDeviceEventEmitter" => {
                return Some(RnCarrierTag::DeviceEventEmitter);
            }
            "NativeEventEmitter" => return Some(RnCarrierTag::NativeEventEmitter),
            _ => {}
        }
    }
    None
}

fn is_global_like_obj(
    module: &Module,
    fd: &FunctionData,
    is_metro_factory: bool,
    obj_root: ValueId,
) -> bool {
    match module.value(obj_root).map(|v| v.def) {
        Some(ValueDef::Param(slot)) if is_metro_factory => {
            let h = FrameSlots::of(module, fd).formal_offset();
            fd.params.len().saturating_sub(h) >= 6 && (slot as usize) == h
        }
        Some(ValueDef::Inst(iid)) => match module.inst(iid).map(|i| &i.op) {
            Some(Op::LoadGlobalObject) => true,
            Some(Op::TryGetGlobal { name, .. }) => {
                matches!(sym_str(module, *name), "global" | "globalThis" | "window")
            }
            _ => false,
        },
        _ => false,
    }
}

fn is_valid_native_module_prop(prop: &str) -> bool {
    !prop.is_empty()
        && !matches!(
            prop,
            "default" | "__esModule" | "prototype" | "constructor" | "toString" | "valueOf"
        )
}

#[cfg(test)]
mod tests {
    use std::borrow::Cow;
    use std::sync::Arc;

    use erek_analysis::bridge::{AnalysisPlatform, ModuleShape, PrepareCtx, PrepareStatus};
    use erek_ir::consts::Const;
    use erek_ir::frame::FrameAbi;
    use erek_ir::function::{Block, FunctionData, Inst, Value, ValueDef};
    use erek_ir::id::{BlockId, ClassId, FuncId, InstId, ValueId};
    use erek_ir::module::{ClassData, ClassRole, FuncRole, FunctionKind, Module};
    use erek_ir::op::{CallKind, EnvBase, Op};
    use erek_ir::ty::Ty;
    use erek_ir::verify_module;

    use super::RnAnalysisModel;
    use crate::metro::recover_metro_modules;

    fn mk_global_module() -> Module {
        let mut m = Module::new();
        let desc = m.sym.intern("L_GLOBAL;");
        let name = m.sym.intern("_GLOBAL");
        let mut cls = ClassData::new(desc, name);
        cls.role = ClassRole::Global;
        m.classes.push(cls);
        m
    }

    fn add_hermes_func(
        m: &mut Module,
        name: &str,
        role: FuncRole,
        formal_count: usize,
    ) -> (FuncId, BlockId, Vec<ValueId>) {
        let sym = m.sym.intern(name);
        let fid = FuncId::new(m.functions.len() as u32);
        let mut fd = FunctionData::new(ClassId::new(0), sym, FunctionKind::Function);
        fd.role = role;
        fd.frame_abi = FrameAbi::HERMES_DEFAULT;
        let total = 1 + formal_count;
        let mut params = Vec::with_capacity(total);
        for idx in 0..total {
            let vid = ValueId::new(m.values.len() as u32);
            m.values.push(Value {
                def: ValueDef::Param(idx as u16),
                ty: Ty::Any,
            });
            params.push(vid);
        }
        fd.params.clone_from(&params);
        let bid = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        fd.blocks.push(bid);
        m.functions.push(fd);
        m.classes[0].methods.push(fid);
        (fid, bid, params)
    }

    fn emit_res(m: &mut Module, block: BlockId, op: Op) -> ValueId {
        let iid = InstId::new(m.insts.len() as u32);
        let vid = ValueId::new(m.values.len() as u32);
        m.values.push(Value {
            def: ValueDef::Inst(iid),
            ty: Ty::Any,
        });
        m.insts.push(Inst {
            op,
            result: Some(vid),
            block,
            loc: None,
        });
        m.blocks[block.index()].insts.push(iid);
        vid
    }

    fn emit_no_res(m: &mut Module, block: BlockId, op: Op) {
        let iid = InstId::new(m.insts.len() as u32);
        m.insts.push(Inst {
            op,
            result: None,
            block,
            loc: None,
        });
        m.blocks[block.index()].insts.push(iid);
    }

    fn build_plain_js_with_d_and_r_symbols() -> Module {
        let mut m = mk_global_module();
        let (_f_main, b_main, _) = add_hermes_func(&mut m, "global", FuncRole::ModuleInit, 0);
        let (f_helper, b_helper, p_helper) = add_hermes_func(&mut m, "__d", FuncRole::Normal, 1);

        // Helper named `__d` calling global `__r(non_const_param)` — neither a Metro
        // `__d(factory, const_u32)` registration nor a rewritable `__r(const_u32)`.
        let r_sym = m.sym.intern("__r");
        let r_fn = emit_res(
            &mut m,
            b_helper,
            Op::TryGetGlobal {
                name: r_sym,
                default: None,
            },
        );
        let r_ret = emit_res(
            &mut m,
            b_helper,
            Op::Call {
                callee: r_fn,
                this: None,
                args: vec![p_helper[1]],
                kind: CallKind::Direct,
            },
        );
        emit_no_res(&mut m, b_helper, Op::Return { value: Some(r_ret) });

        let d_sym = m.sym.intern("__d");
        let d_fn = emit_res(
            &mut m,
            b_main,
            Op::TryGetGlobal {
                name: d_sym,
                default: None,
            },
        );
        let str_sym = m.sym.intern("not_a_factory");
        let str_cid = m.consts.intern(Const::String(str_sym));
        let str_val = emit_res(&mut m, b_main, Op::LoadConst(str_cid));
        let zero_cid = m.consts.intern(Const::Int32(0));
        let zero_val = emit_res(&mut m, b_main, Op::LoadConst(zero_cid));
        let _ = emit_res(
            &mut m,
            b_main,
            Op::Call {
                callee: d_fn,
                this: None,
                args: vec![str_val, zero_val],
                kind: CallKind::Direct,
            },
        );

        let helper_cls = emit_res(
            &mut m,
            b_main,
            Op::DefineFunc {
                body: f_helper,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 1,
            },
        );
        let bad_id_sym = m.sym.intern("non_numeric_id");
        let bad_id_cid = m.consts.intern(Const::String(bad_id_sym));
        let bad_id_val = emit_res(&mut m, b_main, Op::LoadConst(bad_id_cid));
        let _ = emit_res(
            &mut m,
            b_main,
            Op::Call {
                callee: d_fn,
                this: None,
                args: vec![helper_cls, bad_id_val],
                kind: CallKind::Direct,
            },
        );
        emit_no_res(&mut m, b_main, Op::Return { value: None });

        assert!(verify_module(&m).is_ok());
        assert!(m.sym.get("__d").is_some());
        assert!(m.sym.get("__r").is_some());
        m
    }

    fn build_raw_two_module_metro() -> Module {
        let mut m = mk_global_module();
        let (_f_main, b_main, _) = add_hermes_func(&mut m, "global", FuncRole::ModuleInit, 0);
        let (f_mod0, b_mod0, p_mod0) = add_hermes_func(&mut m, "m0", FuncRole::Normal, 7);
        let (f_mod1, b_mod1, _) = add_hermes_func(&mut m, "m1", FuncRole::Normal, 7);

        let idx0_cid = m.consts.intern(Const::Int32(0));
        let idx0 = emit_res(&mut m, b_mod0, Op::LoadConst(idx0_cid));
        let dep0 = emit_res(
            &mut m,
            b_mod0,
            Op::LoadPropIdx {
                object: p_mod0[7],
                index: idx0,
            },
        );
        let _ = emit_res(
            &mut m,
            b_mod0,
            Op::Call {
                callee: p_mod0[2],
                this: None,
                args: vec![dep0],
                kind: CallKind::Direct,
            },
        );
        emit_no_res(&mut m, b_mod0, Op::Return { value: None });
        emit_no_res(&mut m, b_mod1, Op::Return { value: None });

        let d_sym = m.sym.intern("__d");
        let d_fn = emit_res(
            &mut m,
            b_main,
            Op::TryGetGlobal {
                name: d_sym,
                default: None,
            },
        );
        let c0 = emit_res(
            &mut m,
            b_main,
            Op::DefineFunc {
                body: f_mod0,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 7,
            },
        );
        let id0_cid = m.consts.intern(Const::Int32(0));
        let id0 = emit_res(&mut m, b_main, Op::LoadConst(id0_cid));
        let id1_cid = m.consts.intern(Const::Int32(1));
        let dm0_shape = m.consts.push_array(vec![id1_cid]);
        let dm0 = emit_res(
            &mut m,
            b_main,
            Op::AllocArray {
                shape: Some(dm0_shape),
            },
        );
        let _ = emit_res(
            &mut m,
            b_main,
            Op::Call {
                callee: d_fn,
                this: None,
                args: vec![c0, id0, dm0],
                kind: CallKind::Direct,
            },
        );

        let c1 = emit_res(
            &mut m,
            b_main,
            Op::DefineFunc {
                body: f_mod1,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 7,
            },
        );
        let id1 = emit_res(&mut m, b_main, Op::LoadConst(id1_cid));
        let dm1_shape = m.consts.push_array(Vec::new());
        let dm1 = emit_res(
            &mut m,
            b_main,
            Op::AllocArray {
                shape: Some(dm1_shape),
            },
        );
        let _ = emit_res(
            &mut m,
            b_main,
            Op::Call {
                callee: d_fn,
                this: None,
                args: vec![c1, id1, dm1],
                kind: CallKind::Direct,
            },
        );

        let r_sym = m.sym.intern("__r");
        let r_fn = emit_res(
            &mut m,
            b_main,
            Op::TryGetGlobal {
                name: r_sym,
                default: None,
            },
        );
        let entry0 = emit_res(&mut m, b_main, Op::LoadConst(id0_cid));
        let _ = emit_res(
            &mut m,
            b_main,
            Op::Call {
                callee: r_fn,
                this: None,
                args: vec![entry0],
                kind: CallKind::Direct,
            },
        );
        emit_no_res(&mut m, b_main, Op::Return { value: None });

        assert!(verify_module(&m).is_ok());
        m
    }

    #[test]
    fn analysis_model_prepare_cow_preserves_borrowed_on_plain_and_recovered_modules() {
        let model = RnAnalysisModel::new();
        let plain = build_plain_js_with_d_and_r_symbols();
        assert!(!model.needs_prepare_module(&plain));

        let mut ctx = PrepareCtx::new(model.specifier_policy_chain());
        let (_, lex_before) = ctx.ensure_links_and_lex_env(&plain);
        let lex_before = Arc::clone(lex_before);

        let mut cow = Cow::Borrowed(&plain);
        assert_eq!(
            model.prepare_module_cow(&mut cow, &mut ctx),
            PrepareStatus::Unchanged
        );
        assert!(matches!(cow, Cow::Borrowed(_)));
        assert!(std::ptr::eq(&*cow, &plain));
        assert_eq!(ctx.shape(), Some(ModuleShape::of(&plain)));

        let plan_ctx = model.plan_entry_with_ctx(&cow, &mut ctx, None);
        let reactive_ctx = model.build_reactive_model_with_ctx(&cow, &mut ctx);
        let (_, lex_after) = ctx.ensure_links_and_lex_env(&cow);
        assert!(Arc::ptr_eq(&lex_before, lex_after));

        let links_direct = ctx.ensure_links(&cow).clone();
        assert_eq!(
            plan_ctx.init_funcs(),
            model.plan_entry(&cow, &links_direct, None).init_funcs()
        );
        assert_eq!(
            reactive_ctx.lifecycle_entry_funcs,
            model
                .build_reactive_model(&cow, &links_direct)
                .lifecycle_entry_funcs
        );

        let mut recovered = build_raw_two_module_metro();
        let stats = recover_metro_modules(&mut recovered);
        assert_eq!(stats.modules_recovered, 2);
        assert!(recovered.sym.get("__d").is_some());
        assert!(recovered.sym.get("__r").is_some());
        assert!(!model.needs_prepare_module(&recovered));

        let mut rec_ctx = PrepareCtx::new(model.specifier_policy_chain());
        let mut rec_cow = Cow::Borrowed(&recovered);
        assert_eq!(
            model.prepare_module_cow(&mut rec_cow, &mut rec_ctx),
            PrepareStatus::Unchanged
        );
        assert!(matches!(rec_cow, Cow::Borrowed(_)));
        assert!(std::ptr::eq(&*rec_cow, &recovered));
    }

    #[test]
    fn analysis_model_prepare_cow_promotes_and_invalidates_ctx_on_raw_metro() {
        let model = RnAnalysisModel::new();
        let raw = build_raw_two_module_metro();
        assert!(model.needs_prepare_module(&raw));

        let mut ctx = PrepareCtx::new(model.specifier_policy_chain());
        let _ = ctx.ensure_links_and_lex_env(&raw);
        assert_eq!(ctx.shape(), Some(ModuleShape::of(&raw)));

        let mut cow = Cow::Borrowed(&raw);
        assert_eq!(
            model.prepare_module_cow(&mut cow, &mut ctx),
            PrepareStatus::Mutated
        );
        assert!(matches!(cow, Cow::Owned(_)));
        assert_eq!(ctx.shape(), None);
        assert!(raw.module_records.is_empty());
        assert_eq!(cow.module_records.len(), 2);
        assert!(!model.needs_prepare_module(&cow));

        let plan = model.plan_entry_with_ctx(&cow, &mut ctx, None);
        let _reactive = model.build_reactive_model_with_ctx(&cow, &mut ctx);
        assert_eq!(ctx.shape(), Some(ModuleShape::of(&cow)));
        assert_eq!(plan.init_funcs(), &[FuncId::new(0)]);
    }

    #[test]
    fn analysis_model_prepare_cow_folds_interop_require_without_d_or_r_symbols() {
        let mut m = mk_global_module();
        let (_f_main, b_main, _) = add_hermes_func(&mut m, "entry", FuncRole::ModuleInit, 0);

        let spec_sym = m.sym.intern("./dep");
        let spec_cid = m.consts.intern(Const::String(spec_sym));
        let spec_val = emit_res(&mut m, b_main, Op::LoadConst(spec_cid));
        let req_val = emit_res(
            &mut m,
            b_main,
            Op::RequireModule {
                specifier: spec_val,
            },
        );
        let interop_sym = m.sym.intern("_interopRequireDefault");
        let interop_fn = emit_res(
            &mut m,
            b_main,
            Op::TryGetGlobal {
                name: interop_sym,
                default: None,
            },
        );
        let fold_iid = InstId::new(m.insts.len() as u32);
        let wrapped = emit_res(
            &mut m,
            b_main,
            Op::Call {
                callee: interop_fn,
                this: None,
                args: vec![req_val],
                kind: CallKind::Direct,
            },
        );
        emit_no_res(
            &mut m,
            b_main,
            Op::Return {
                value: Some(wrapped),
            },
        );

        assert!(verify_module(&m).is_ok());
        assert!(m.sym.get("__d").is_none());
        assert!(m.sym.get("__r").is_none());

        let model = RnAnalysisModel::new();
        assert!(model.needs_prepare_module(&m));

        let mut direct = m.clone();
        let stats = recover_metro_modules(&mut direct);
        assert_eq!(stats.interop_requires_folded, 1);

        let mut ctx = PrepareCtx::new(model.specifier_policy_chain());
        let _ = ctx.ensure_links(&m);
        assert_eq!(ctx.shape(), Some(ModuleShape::of(&m)));

        let mut cow = Cow::Borrowed(&m);
        assert_eq!(
            model.prepare_module_cow(&mut cow, &mut ctx),
            PrepareStatus::Mutated
        );
        assert!(matches!(cow, Cow::Owned(_)));
        assert_eq!(ctx.shape(), None);
        assert_eq!(
            cow.inst(fold_iid).map(|i| &i.op),
            Some(&Op::Mov { src: req_val })
        );
        assert_eq!(cow.inst(fold_iid), direct.inst(fold_iid));
        assert!(!model.needs_prepare_module(&cow));

        let mut ctx2 = PrepareCtx::new(model.specifier_policy_chain());
        let mut cow2 = Cow::Borrowed(&*cow);
        assert_eq!(
            model.prepare_module_cow(&mut cow2, &mut ctx2),
            PrepareStatus::Unchanged
        );
        assert!(matches!(cow2, Cow::Borrowed(_)));
        assert!(std::ptr::eq(&*cow2, &*cow));
    }

    #[test]
    fn analysis_model_prepare_cow_matches_recover_metro_modules_across_64_chained_factories() {
        const F: usize = 64;
        let mut m = mk_global_module();
        let (_f_main, b_main, _) = add_hermes_func(&mut m, "global", FuncRole::ModuleInit, 0);

        let mut factories = Vec::with_capacity(F);
        for k in 0..F {
            factories.push(add_hermes_func(
                &mut m,
                &format!("f_{k}"),
                FuncRole::Normal,
                7,
            ));
        }

        for (k, &(_, bid, ref params)) in factories.iter().enumerate() {
            if matches!(k, 0 | 32) {
                emit_no_res(&mut m, bid, Op::Return { value: None });
                continue;
            }
            let helper_id = if k > 32 { 32u32 } else { 0u32 };
            let hc = m.consts.intern(Const::Int32(helper_id));
            let hv = emit_res(&mut m, bid, Op::LoadConst(hc));
            let helper_req = emit_res(&mut m, bid, Op::RequireModule { specifier: hv });

            let zc = m.consts.intern(Const::Int32(0));
            let zv = emit_res(&mut m, bid, Op::LoadConst(zc));
            let dep0 = emit_res(
                &mut m,
                bid,
                Op::LoadPropIdx {
                    object: params[7],
                    index: zv,
                },
            );
            let _ = emit_res(
                &mut m,
                bid,
                Op::Call {
                    callee: helper_req,
                    this: None,
                    args: vec![dep0],
                    kind: CallKind::Direct,
                },
            );

            let nc = m.consts.intern(Const::Int32(((k + 1) % F) as u32));
            let nv = emit_res(&mut m, bid, Op::LoadConst(nc));
            let req_next = emit_res(&mut m, bid, Op::RequireModule { specifier: nv });
            let wrapped = emit_res(
                &mut m,
                bid,
                Op::Call {
                    callee: helper_req,
                    this: None,
                    args: vec![req_next],
                    kind: CallKind::Direct,
                },
            );
            emit_no_res(
                &mut m,
                bid,
                Op::Return {
                    value: Some(wrapped),
                },
            );
        }

        let d_sym = m.sym.intern("__d");
        let d_fn = emit_res(
            &mut m,
            b_main,
            Op::TryGetGlobal {
                name: d_sym,
                default: None,
            },
        );
        for (k, &(fid, _, _)) in factories.iter().enumerate() {
            let clos = emit_res(
                &mut m,
                b_main,
                Op::DefineFunc {
                    body: fid,
                    env: EnvBase::Current,
                    captures: Vec::new(),
                    length: 7,
                },
            );
            let id_c = m.consts.intern(Const::Int32(k as u32));
            let id_v = emit_res(&mut m, b_main, Op::LoadConst(id_c));
            let next_c = m.consts.intern(Const::Int32(((k + 1) % F) as u32));
            let dm_shape = m.consts.push_array(if matches!(k, 0 | 32) {
                Vec::new()
            } else {
                vec![next_c]
            });
            let dm_v = emit_res(
                &mut m,
                b_main,
                Op::AllocArray {
                    shape: Some(dm_shape),
                },
            );
            let vname = match k {
                0 => "@babel/runtime/helpers/interopRequireDefault.js".to_owned(),
                32 => "src/helpers/late_importAll.js".to_owned(),
                _ => format!("src/mod_{k}.js"),
            };
            let vs = m.sym.intern(&vname);
            let vc = m.consts.intern(Const::String(vs));
            let vv = emit_res(&mut m, b_main, Op::LoadConst(vc));
            let _ = emit_res(
                &mut m,
                b_main,
                Op::Call {
                    callee: d_fn,
                    this: None,
                    args: vec![clos, id_v, dm_v, vv],
                    kind: CallKind::Direct,
                },
            );
        }
        emit_no_res(&mut m, b_main, Op::Return { value: None });
        assert!(verify_module(&m).is_ok());

        let mut direct = m.clone();
        let stats = recover_metro_modules(&mut direct);
        assert_eq!(stats.modules_recovered, F);
        assert_eq!(stats.factory_requires_rewritten, F - 2);
        assert_eq!(stats.interop_requires_folded, F - 2);

        let model = RnAnalysisModel::new();
        let mut ctx = PrepareCtx::new(model.specifier_policy_chain());
        let _ = ctx.ensure_links(&m);
        let mut cow = Cow::Borrowed(&m);
        assert_eq!(
            model.prepare_module_cow(&mut cow, &mut ctx),
            PrepareStatus::Mutated
        );
        assert!(matches!(cow, Cow::Owned(_)));
        assert_eq!(ctx.shape(), None);
        assert_eq!(cow.module_records, direct.module_records);
        assert_eq!(cow.insts, direct.insts);
        assert!(!model.needs_prepare_module(&cow));
    }
}
