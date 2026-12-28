//! React Native guest cross-VM [`BridgeSurface`] extraction and [`RnAnalysisModel`]
//! (`feature = "analysis"`, zero `erek-taint` dependency).
//!
//! Propagates React Native bridge carrier tags (`react-native`,
//! `TurboModuleRegistry`, `__turboModuleProxy`, `NativeModules`,
//! `DeviceEventEmitter`, `NativeEventEmitter`) across ES imports, Metro `__d` /
//! `_$$_REQUIRE` CommonJS exports (including numeric Metro IDs), 1-argument Babel
//! interop wrappers, [`StaticLexEnvIndex`] closure slots, and `this.<field>` class
//! properties to extract:
//! - Static [`BridgeModuleImportSite`]s and dynamic module-lookup [`InstId`]s from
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
use erek_analysis::dataflow::{StaticLexEnvIndex, const_string_sym};
use erek_analysis::lifecycle::EntryPlan;
use erek_analysis::module_link::{ModuleLinkTable, ModuleSlotRef, SpecifierPolicy};
use erek_ir::consts::ConstView;
use erek_ir::frame::FrameSlots;
use erek_ir::function::{FunctionData, ValueDef};
use erek_ir::id::{ClassId, FuncId, InstId, Sym, ValueId};
use erek_ir::module::{Module, ModuleRecordKind};
use erek_ir::op::{CallKind, LexEnvKind, Op};
use erek_ir::query::peel_movs;

use crate::lifecycle::{RnSymbols, plan_rn_entry_model, resolve_rn_callee_name_indexed};
use crate::metro::{
    InteropCalleeIndex, const_string_from_val, const_string_sym_str, has_unrecovered_metro_work,
    peel_closure_func, recover_metro_modules, recover_metro_modules_cow, sym_str,
};
use crate::reactive::{
    RnChannelDomains, RnChannels, build_rn_reactive_index_with_lex_env_and_channels,
};
use crate::specifier::{RN_SPECIFIER_POLICY, normalize_rn_specifier, rn_canonical_import_alias};

const MAX_CARRIER_PASSES: usize = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum RnCarrierTag {
    ReactNativePkg,
    TurboModuleRegistry,
    TurboModuleProxyFn,
    NativeModules,
    DeviceEventEmitter,
    NativeEventEmitter,
}

#[derive(Clone, Default)]
struct CjsCarrierExports {
    direct_tags: BTreeSet<RnCarrierTag>,
    named_tags: BTreeMap<String, BTreeSet<RnCarrierTag>>,
}

struct CarrierMaps {
    val_tags: BTreeMap<ValueId, BTreeSet<RnCarrierTag>>,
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
    let cjs_exports = collect_cjs_carrier_exports(module, links, &mut interop_idx, &metro_entries);
    let carriers = propagate_rn_carriers(
        module,
        links,
        &lex_env,
        &mut interop_idx,
        &metro_entries,
        &cjs_exports,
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
                                *object,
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
                            *object,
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
                            *object,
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
                        let cname = resolve_rn_callee_name_indexed(
                            module,
                            links,
                            &mut interop_idx,
                            fid,
                            *callee,
                        );
                        if is_turbo_lookup_call(
                            module,
                            *callee,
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
                        } else if let Some(is_device_emitter) = classify_event_listener_call(
                            module,
                            *callee,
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
                                    unwired_payload_global: if is_device_emitter {
                                        Some(RnSymbols::BRIDGE_PAYLOAD_GLOBAL)
                                    } else {
                                        None
                                    },
                                    channel_domain: event_domain,
                                });
                            }
                        } else if is_event_emit_call(
                            module,
                            *callee,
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

fn collect_cjs_carrier_exports(
    module: &Module,
    links: &ModuleLinkTable,
    interop_idx: &mut InteropCalleeIndex<'_>,
    metro_entries: &BTreeSet<FuncId>,
) -> BTreeMap<FuncId, CjsCarrierExports> {
    let mut out: BTreeMap<FuncId, CjsCarrierExports> = BTreeMap::new();
    for rec in &module.module_records {
        if !matches!(
            rec.kind,
            ModuleRecordKind::Metro { .. } | ModuleRecordKind::Cjs { .. }
        ) {
            continue;
        }
        let Some(efid) = rec.entry_func else { continue };
        let Some(fd) = module.func(efid) else {
            continue;
        };
        if fd.is_external || fd.blocks.is_empty() {
            continue;
        }
        let f_cid = links.func_class(efid).unwrap_or(fd.class_id);
        let is_metro = metro_entries.contains(&efid);

        let h = FrameSlots::of(module, fd).formal_offset();
        let formal_count = fd.params.len().saturating_sub(h);
        let mut module_vals: BTreeSet<ValueId> = BTreeSet::new();
        let mut exports_vals: BTreeSet<ValueId> = BTreeSet::new();
        if formal_count >= 6 {
            if let Some(&mv) = fd.params.get(h + 4) {
                module_vals.insert(mv);
            }
            if let Some(&ev) = fd.params.get(h + 5) {
                exports_vals.insert(ev);
            }
        } else if formal_count >= 3 {
            if let Some(&ev) = fd.params.get(h) {
                exports_vals.insert(ev);
            }
            if let Some(&mv) = fd.params.get(h + 2) {
                module_vals.insert(mv);
            }
        }

        let mut local_tags: BTreeMap<ValueId, BTreeSet<RnCarrierTag>> = BTreeMap::new();
        let mut export_bag_objs: BTreeSet<ValueId> = BTreeSet::new();
        let mut exp = CjsCarrierExports::default();

        // Pass 1: seed intra-factory carrier tags and identify `module.exports` / bag objects.
        for &b in &fd.blocks {
            let Some(bb) = module.block(b) else { continue };
            for &iid in &bb.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                if let Some(res) = inst.result {
                    seed_inst_carrier_tags(
                        module,
                        links,
                        interop_idx,
                        efid,
                        f_cid,
                        fd,
                        is_metro,
                        &inst.op,
                        res,
                        &mut local_tags,
                    );
                }
                match &inst.op {
                    Op::LoadProp { object, name } if sym_str(module, *name) == "exports" => {
                        let po = peel_movs(module, *object);
                        if (module_vals.contains(object) || module_vals.contains(&po))
                            && let Some(res) = inst.result
                        {
                            exports_vals.insert(res);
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
                    } if sym_str(module, *name) == "exports" => {
                        let po = peel_movs(module, *object);
                        if module_vals.contains(object) || module_vals.contains(&po) {
                            export_bag_objs.insert(peel_movs(module, *value));
                        }
                    }
                    Op::Return { value: Some(rv) } => {
                        export_bag_objs.insert(peel_movs(module, *rv));
                    }
                    _ => {}
                }
            }
        }

        // Also seed static `ObjectLiteral` shapes on any exported bag object.
        for &bag_root in &export_bag_objs {
            if let Some(ValueDef::Inst(iid)) = module.value(bag_root).map(|v| v.def)
                && let Some(Op::AllocObject { shape }) = module.inst(iid).map(|i| &i.op)
                && let Some(ConstView::ObjectLiteral(entries)) = module.consts.get(*shape)
            {
                for entry in entries {
                    if let (Some(ConstView::String(ks)), Some(ConstView::String(vs))) =
                        (module.consts.get(entry.key), module.consts.get(entry.value))
                        && let Some(tag) = tag_for_ident(sym_str(module, vs))
                    {
                        let k = sym_str(module, ks);
                        if !k.is_empty() {
                            exp.named_tags.entry(k.to_owned()).or_default().insert(tag);
                        }
                    }
                }
            }
        }

        // Pass 2: harvest `exports.<prop> = val`, `module.exports = val`, and `return val`.
        for &b in &fd.blocks {
            let Some(bb) = module.block(b) else { continue };
            for &iid in &bb.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                match &inst.op {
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
                        let po = peel_movs(module, *object);
                        let prop = sym_str(module, *name);
                        let vtags = value_carrier_tags(
                            module,
                            links,
                            interop_idx,
                            efid,
                            *value,
                            &local_tags,
                        );
                        if vtags.is_empty() {
                            continue;
                        }
                        if prop == "exports"
                            && (module_vals.contains(object) || module_vals.contains(&po))
                        {
                            insert_all(&mut exp.direct_tags, &vtags);
                        } else if !prop.is_empty()
                            && (exports_vals.contains(object)
                                || exports_vals.contains(&po)
                                || export_bag_objs.contains(&po))
                        {
                            if prop == "default" {
                                insert_all(&mut exp.direct_tags, &vtags);
                            }
                            insert_all(exp.named_tags.entry(prop.to_owned()).or_default(), &vtags);
                        }
                    }
                    Op::StorePropDyn { object, key, value }
                    | Op::StoreOwnPropDyn {
                        object, key, value, ..
                    } => {
                        let Some(prop) = const_string_from_val(module, *key) else {
                            continue;
                        };
                        let po = peel_movs(module, *object);
                        let vtags = value_carrier_tags(
                            module,
                            links,
                            interop_idx,
                            efid,
                            *value,
                            &local_tags,
                        );
                        if vtags.is_empty() {
                            continue;
                        }
                        if prop == "exports"
                            && (module_vals.contains(object) || module_vals.contains(&po))
                        {
                            insert_all(&mut exp.direct_tags, &vtags);
                        } else if !prop.is_empty()
                            && (exports_vals.contains(object)
                                || exports_vals.contains(&po)
                                || export_bag_objs.contains(&po))
                        {
                            if prop == "default" {
                                insert_all(&mut exp.direct_tags, &vtags);
                            }
                            insert_all(exp.named_tags.entry(prop).or_default(), &vtags);
                        }
                    }
                    Op::Return { value: Some(rv) } => {
                        let vtags =
                            value_carrier_tags(module, links, interop_idx, efid, *rv, &local_tags);
                        insert_all(&mut exp.direct_tags, &vtags);
                    }
                    _ => {}
                }
            }
        }

        if !exp.direct_tags.is_empty() || !exp.named_tags.is_empty() {
            out.insert(efid, exp);
        }
    }
    out
}

#[expect(
    clippy::too_many_arguments,
    reason = "single-instruction carrier seeder inspects module, links, interop index, caller frame, and local tag map together"
)]
fn seed_inst_carrier_tags(
    module: &Module,
    links: &ModuleLinkTable,
    interop_idx: &mut InteropCalleeIndex<'_>,
    fid: FuncId,
    f_cid: ClassId,
    fd: &FunctionData,
    is_metro_factory: bool,
    op: &Op,
    res: ValueId,
    tags: &mut BTreeMap<ValueId, BTreeSet<RnCarrierTag>>,
) {
    match op {
        Op::TryGetGlobal { name, .. } => {
            if let Some(tag) = tag_for_ident(sym_str(module, *name)) {
                tags.entry(res).or_default().insert(tag);
            }
        }
        Op::Mov { src } => {
            if let Some(ts) = tags.get(src).cloned() {
                insert_all(tags.entry(res).or_default(), &ts);
            }
        }
        Op::Phi { entries } => {
            for entry in entries {
                if let Some(ts) = tags.get(&entry.value).cloned() {
                    insert_all(tags.entry(res).or_default(), &ts);
                }
            }
        }
        Op::LoadProp { object, name } => {
            let prop = sym_str(module, *name);
            seed_prop_load_tags(module, fd, is_metro_factory, *object, prop, res, tags);
            if let Some(cname) =
                resolve_rn_callee_name_indexed(module, links, interop_idx, fid, res)
                && let Some(tag) = tag_for_resolved_name(&cname)
            {
                tags.entry(res).or_default().insert(tag);
            }
        }
        Op::LoadPropDyn { object, key } => {
            if let Some(prop) = const_string_sym_str(module, *key) {
                seed_prop_load_tags(module, fd, is_metro_factory, *object, prop, res, tags);
            }
            if let Some(cname) =
                resolve_rn_callee_name_indexed(module, links, interop_idx, fid, res)
                && let Some(tag) = tag_for_resolved_name(&cname)
            {
                tags.entry(res).or_default().insert(tag);
            }
        }
        Op::RequireModule { .. } | Op::LoadModuleVar { .. } | Op::GetModuleNamespace { .. } => {
            if let Some(cname) =
                resolve_rn_callee_name_indexed(module, links, interop_idx, fid, res)
                && let Some(tag) = tag_for_resolved_name(&cname)
            {
                tags.entry(res).or_default().insert(tag);
            }
            if let Op::LoadModuleVar { index, kind } = op
                && !kind.is_local()
                && let Some(ext) = links.external_load(f_cid, *index)
            {
                for &(spec_sym, imp_sym) in &ext.external_imports {
                    if let Some(tag) = tag_for_external_import(module, spec_sym, imp_sym) {
                        tags.entry(res).or_default().insert(tag);
                    }
                }
            }
        }
        Op::Call {
            callee,
            args,
            kind: CallKind::Direct | CallKind::Dynamic,
            ..
        } => {
            if let Some(cname) =
                resolve_rn_callee_name_indexed(module, links, interop_idx, fid, res)
                && let Some(tag) = tag_for_resolved_name(&cname)
            {
                tags.entry(res).or_default().insert(tag);
            }
            if args.len() == 1 && is_interop_callee(module, links, interop_idx, fid, f_cid, *callee)
            {
                let pa0 = peel_movs(module, args[0]);
                if let Some(ts) = tags.get(&args[0]).or_else(|| tags.get(&pa0)).cloned() {
                    insert_all(tags.entry(res).or_default(), &ts);
                }
            }
        }
        Op::Call {
            callee,
            kind: CallKind::New | CallKind::NewSpread,
            ..
        } => {
            let pc = peel_movs(module, *callee);
            let is_nee = tags
                .get(callee)
                .or_else(|| tags.get(&pc))
                .is_some_and(|s| s.contains(&RnCarrierTag::NativeEventEmitter))
                || resolve_rn_callee_name_indexed(module, links, interop_idx, fid, *callee)
                    .is_some_and(|c| {
                        c == "NativeEventEmitter" || c.ends_with(".NativeEventEmitter")
                    });
            if is_nee {
                tags.entry(res)
                    .or_default()
                    .insert(RnCarrierTag::NativeEventEmitter);
            }
        }
        _ => {}
    }
}

fn seed_prop_load_tags(
    module: &Module,
    fd: &FunctionData,
    is_metro_factory: bool,
    object: ValueId,
    prop: &str,
    res: ValueId,
    tags: &mut BTreeMap<ValueId, BTreeSet<RnCarrierTag>>,
) {
    let obj_root = peel_movs(module, object);
    if prop == "default" {
        if let Some(ts) = tags.get(&object).or_else(|| tags.get(&obj_root)).cloned() {
            insert_all(tags.entry(res).or_default(), &ts);
        }
    } else if let Some(tag) = tag_for_rn_prop(prop) {
        let is_rn_or_global = is_global_like_obj(module, fd, is_metro_factory, obj_root)
            || tags
                .get(&object)
                .or_else(|| tags.get(&obj_root))
                .is_some_and(|s| s.contains(&RnCarrierTag::ReactNativePkg));
        if is_rn_or_global {
            tags.entry(res).or_default().insert(tag);
        }
    }
}

fn value_carrier_tags(
    module: &Module,
    links: &ModuleLinkTable,
    interop_idx: &mut InteropCalleeIndex<'_>,
    fid: FuncId,
    val: ValueId,
    local_tags: &BTreeMap<ValueId, BTreeSet<RnCarrierTag>>,
) -> BTreeSet<RnCarrierTag> {
    let mut out = BTreeSet::new();
    let pv = peel_movs(module, val);
    if let Some(ts) = local_tags.get(&val) {
        insert_all(&mut out, ts);
    }
    if let Some(ts) = local_tags.get(&pv) {
        insert_all(&mut out, ts);
    }
    if let Some(cname) = resolve_rn_callee_name_indexed(module, links, interop_idx, fid, val)
        && let Some(tag) = tag_for_resolved_name(&cname)
    {
        out.insert(tag);
    }
    out
}

fn propagate_rn_carriers(
    module: &Module,
    links: &ModuleLinkTable,
    lex_env: &StaticLexEnvIndex,
    interop_idx: &mut InteropCalleeIndex<'_>,
    metro_entries: &BTreeSet<FuncId>,
    cjs_exports: &BTreeMap<FuncId, CjsCarrierExports>,
    range: Range<usize>,
) -> CarrierMaps {
    let mut val_tags: BTreeMap<ValueId, BTreeSet<RnCarrierTag>> = BTreeMap::new();
    let mut req_targets: BTreeMap<ValueId, Vec<FuncId>> = BTreeMap::new();
    let mut lex_tags: BTreeMap<(u32, u16), BTreeSet<RnCarrierTag>> = BTreeMap::new();
    let mut lex_reqs: BTreeMap<(u32, u16), Vec<FuncId>> = BTreeMap::new();
    let mut mod_tags: BTreeMap<ModuleSlotRef, BTreeSet<RnCarrierTag>> = BTreeMap::new();
    let mut mod_reqs: BTreeMap<ModuleSlotRef, Vec<FuncId>> = BTreeMap::new();
    let mut class_prop_tags: BTreeMap<(ClassId, Sym), BTreeSet<RnCarrierTag>> = BTreeMap::new();
    let mut carrier_insts: Vec<(FuncId, ClassId, bool, InstId)> = Vec::new();

    for fi in range {
        let fid = FuncId::new(fi as u32);
        let Some(fd) = module.func(fid) else { continue };
        if fd.is_external || fd.blocks.is_empty() {
            continue;
        }
        let f_cid = links.func_class(fid).unwrap_or(fd.class_id);
        let is_metro = metro_entries.contains(&fid);

        for &b in &fd.blocks {
            let Some(bb) = module.block(b) else { continue };
            for &iid in &bb.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                if let Some(res) = inst.result {
                    seed_inst_carrier_tags(
                        module,
                        links,
                        interop_idx,
                        fid,
                        f_cid,
                        fd,
                        is_metro,
                        &inst.op,
                        res,
                        &mut val_tags,
                    );
                    if let Op::RequireModule { specifier } = &inst.op {
                        let targets = links.resolve_require_module(module, Some(fid), *specifier);
                        if !targets.is_empty() {
                            for &efid in &targets {
                                if let Some(ex) = cjs_exports.get(&efid) {
                                    insert_all(val_tags.entry(res).or_default(), &ex.direct_tags);
                                }
                            }
                            extend_funcs(req_targets.entry(res).or_default(), &targets);
                        }
                    }
                }

                let track = match &inst.op {
                    Op::Mov { .. }
                    | Op::Phi { .. }
                    | Op::LoadProp { .. }
                    | Op::LoadPropDyn { .. }
                    | Op::PutLexVar { .. }
                    | Op::GetLexVar { .. }
                    | Op::StoreModuleVar { .. }
                    | Op::LoadModuleVar { .. }
                    | Op::Call {
                        kind: CallKind::New | CallKind::NewSpread,
                        ..
                    } => true,
                    Op::Call {
                        callee,
                        args,
                        kind: CallKind::Direct | CallKind::Dynamic,
                        ..
                    } => {
                        args.len() == 1
                            && is_interop_callee(module, links, interop_idx, fid, f_cid, *callee)
                    }
                    Op::StoreProp { object, .. } | Op::StoreOwnPropName { object, .. } => {
                        is_this_param(module, fd, peel_movs(module, *object))
                    }
                    _ => false,
                };
                if track {
                    carrier_insts.push((fid, f_cid, is_metro, iid));
                }
            }
        }
    }

    for _pass in 0..MAX_CARRIER_PASSES {
        let mut changed = false;
        for &(fid, f_cid, is_metro, iid) in &carrier_insts {
            let Some(fd) = module.func(fid) else { continue };
            let Some(inst) = module.inst(iid) else {
                continue;
            };
            match &inst.op {
                Op::Mov { src } => {
                    if let Some(res) = inst.result {
                        if let Some(ts) = val_tags.get(src).cloned() {
                            changed |= insert_all(val_tags.entry(res).or_default(), &ts);
                        }
                        if let Some(rs) = req_targets.get(src).cloned() {
                            changed |= extend_funcs(req_targets.entry(res).or_default(), &rs);
                        }
                    }
                }
                Op::Phi { entries } => {
                    if let Some(res) = inst.result {
                        for entry in entries {
                            if let Some(ts) = val_tags.get(&entry.value).cloned() {
                                changed |= insert_all(val_tags.entry(res).or_default(), &ts);
                            }
                            if let Some(rs) = req_targets.get(&entry.value).cloned() {
                                changed |= extend_funcs(req_targets.entry(res).or_default(), &rs);
                            }
                        }
                    }
                }
                Op::LoadProp { object, name } => {
                    if let Some(res) = inst.result {
                        let prop = sym_str(module, *name);
                        changed |= propagate_prop_load(
                            module,
                            fd,
                            f_cid,
                            is_metro,
                            *object,
                            prop,
                            Some(*name),
                            res,
                            cjs_exports,
                            &class_prop_tags,
                            &mut val_tags,
                            &mut req_targets,
                        );
                    }
                }
                Op::LoadPropDyn { object, key } => {
                    if let Some(res) = inst.result
                        && let Some(prop) = const_string_sym_str(module, *key)
                    {
                        let prop_sym = const_string_sym(module, *key);
                        changed |= propagate_prop_load(
                            module,
                            fd,
                            f_cid,
                            is_metro,
                            *object,
                            prop,
                            prop_sym,
                            res,
                            cjs_exports,
                            &class_prop_tags,
                            &mut val_tags,
                            &mut req_targets,
                        );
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
                    if is_this_param(module, fd, peel_movs(module, *object)) {
                        let pv = peel_movs(module, *value);
                        if let Some(ts) = val_tags.get(value).or_else(|| val_tags.get(&pv)).cloned()
                        {
                            changed |=
                                insert_all(class_prop_tags.entry((f_cid, *name)).or_default(), &ts);
                        }
                    }
                }
                Op::Call {
                    callee,
                    args,
                    kind: CallKind::Direct | CallKind::Dynamic,
                    ..
                } if args.len() == 1 => {
                    if let Some(res) = inst.result {
                        let arg0 = args[0];
                        let pa0 = peel_movs(module, arg0);
                        if let Some(ts) =
                            val_tags.get(&arg0).or_else(|| val_tags.get(&pa0)).cloned()
                        {
                            changed |= insert_all(val_tags.entry(res).or_default(), &ts);
                        }
                        if let Some(rs) = req_targets
                            .get(&arg0)
                            .or_else(|| req_targets.get(&pa0))
                            .cloned()
                        {
                            changed |= extend_funcs(req_targets.entry(res).or_default(), &rs);
                        }
                        let _ = callee;
                    }
                }
                Op::Call {
                    callee,
                    kind: CallKind::New | CallKind::NewSpread,
                    ..
                } => {
                    if let Some(res) = inst.result {
                        let pc = peel_movs(module, *callee);
                        if val_tags
                            .get(callee)
                            .or_else(|| val_tags.get(&pc))
                            .is_some_and(|s| s.contains(&RnCarrierTag::NativeEventEmitter))
                        {
                            changed |= val_tags
                                .entry(res)
                                .or_default()
                                .insert(RnCarrierTag::NativeEventEmitter);
                        }
                    }
                }
                Op::PutLexVar {
                    slot, value, kind, ..
                } if *kind != LexEnvKind::Patch => {
                    let pv = peel_movs(module, *value);
                    if let Some(ts) = val_tags.get(value).or_else(|| val_tags.get(&pv)).cloned() {
                        for &eid in lex_env.env_ids_at(iid) {
                            changed |= insert_all(lex_tags.entry((eid, *slot)).or_default(), &ts);
                        }
                    }
                    if let Some(rs) = req_targets
                        .get(value)
                        .or_else(|| req_targets.get(&pv))
                        .cloned()
                    {
                        for &eid in lex_env.env_ids_at(iid) {
                            changed |= extend_funcs(lex_reqs.entry((eid, *slot)).or_default(), &rs);
                        }
                    }
                }
                Op::GetLexVar { slot, kind, .. } if *kind != LexEnvKind::Patch => {
                    if let Some(res) = inst.result {
                        for &eid in lex_env.env_ids_at(iid) {
                            if let Some(ts) = lex_tags.get(&(eid, *slot)).cloned() {
                                changed |= insert_all(val_tags.entry(res).or_default(), &ts);
                            }
                            if let Some(rs) = lex_reqs.get(&(eid, *slot)).cloned() {
                                changed |= extend_funcs(req_targets.entry(res).or_default(), &rs);
                            }
                        }
                    }
                }
                Op::StoreModuleVar { index, value } => {
                    let pv = peel_movs(module, *value);
                    let sr = ModuleSlotRef {
                        class_id: f_cid,
                        slot: *index,
                    };
                    if let Some(ts) = val_tags.get(value).or_else(|| val_tags.get(&pv)).cloned() {
                        changed |= insert_all(mod_tags.entry(sr).or_default(), &ts);
                    }
                    if let Some(rs) = req_targets
                        .get(value)
                        .or_else(|| req_targets.get(&pv))
                        .cloned()
                    {
                        changed |= extend_funcs(mod_reqs.entry(sr).or_default(), &rs);
                    }
                }
                Op::LoadModuleVar { index, kind } => {
                    if let Some(res) = inst.result {
                        if kind.is_local() {
                            let sr = ModuleSlotRef {
                                class_id: f_cid,
                                slot: *index,
                            };
                            if let Some(ts) = mod_tags.get(&sr).cloned() {
                                changed |= insert_all(val_tags.entry(res).or_default(), &ts);
                            }
                            if let Some(rs) = mod_reqs.get(&sr).cloned() {
                                changed |= extend_funcs(req_targets.entry(res).or_default(), &rs);
                            }
                        } else if let Some(ext) = links.external_load(f_cid, *index) {
                            for &sr in &ext.slots {
                                if let Some(ts) = mod_tags.get(&sr).cloned() {
                                    changed |= insert_all(val_tags.entry(res).or_default(), &ts);
                                }
                                if let Some(rs) = mod_reqs.get(&sr).cloned() {
                                    changed |=
                                        extend_funcs(req_targets.entry(res).or_default(), &rs);
                                }
                            }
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

    CarrierMaps { val_tags }
}

#[expect(
    clippy::too_many_arguments,
    reason = "property carrier propagation combines global/package, CJS export, and class-property sources"
)]
fn propagate_prop_load(
    module: &Module,
    fd: &FunctionData,
    f_cid: ClassId,
    is_metro_factory: bool,
    object: ValueId,
    prop: &str,
    prop_sym: Option<Sym>,
    res: ValueId,
    cjs_exports: &BTreeMap<FuncId, CjsCarrierExports>,
    class_prop_tags: &BTreeMap<(ClassId, Sym), BTreeSet<RnCarrierTag>>,
    val_tags: &mut BTreeMap<ValueId, BTreeSet<RnCarrierTag>>,
    req_targets: &mut BTreeMap<ValueId, Vec<FuncId>>,
) -> bool {
    let mut changed = false;
    let obj_root = peel_movs(module, object);

    if prop == "default" {
        if let Some(ts) = val_tags
            .get(&object)
            .or_else(|| val_tags.get(&obj_root))
            .cloned()
        {
            changed |= insert_all(val_tags.entry(res).or_default(), &ts);
        }
        if let Some(rs) = req_targets
            .get(&object)
            .or_else(|| req_targets.get(&obj_root))
            .cloned()
        {
            changed |= extend_funcs(req_targets.entry(res).or_default(), &rs);
        }
    } else if let Some(tag) = tag_for_rn_prop(prop) {
        let is_rn_or_global = is_global_like_obj(module, fd, is_metro_factory, obj_root)
            || val_tags
                .get(&object)
                .or_else(|| val_tags.get(&obj_root))
                .is_some_and(|s| s.contains(&RnCarrierTag::ReactNativePkg));
        if is_rn_or_global {
            changed |= val_tags.entry(res).or_default().insert(tag);
        }
    }

    if let Some(targets) = req_targets
        .get(&object)
        .or_else(|| req_targets.get(&obj_root))
        .cloned()
    {
        for efid in targets {
            if let Some(ex) = cjs_exports.get(&efid) {
                if let Some(ntags) = ex.named_tags.get(prop) {
                    changed |= insert_all(val_tags.entry(res).or_default(), ntags);
                }
                if prop == "default" {
                    changed |= insert_all(val_tags.entry(res).or_default(), &ex.direct_tags);
                }
            }
        }
    }

    if let Some(psym) = prop_sym
        && is_this_param(module, fd, obj_root)
        && let Some(ts) = class_prop_tags.get(&(f_cid, psym))
    {
        changed |= insert_all(val_tags.entry(res).or_default(), ts);
    }

    changed
}

fn is_native_modules_object(
    module: &Module,
    links: &ModuleLinkTable,
    interop_idx: &mut InteropCalleeIndex<'_>,
    caller: FuncId,
    object: ValueId,
    val_tags: &BTreeMap<ValueId, BTreeSet<RnCarrierTag>>,
) -> bool {
    let root = peel_movs(module, object);
    if val_tags
        .get(&object)
        .or_else(|| val_tags.get(&root))
        .is_some_and(|s| s.contains(&RnCarrierTag::NativeModules))
    {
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

fn is_interop_callee(
    module: &Module,
    links: &ModuleLinkTable,
    interop_idx: &mut InteropCalleeIndex<'_>,
    caller: FuncId,
    owner_cid: ClassId,
    callee: ValueId,
) -> bool {
    if interop_idx
        .classify_callee(Some(owner_cid), callee)
        .is_some()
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

fn inst_prop_load(module: &Module, val: ValueId) -> Option<(ValueId, &str)> {
    let root = peel_movs(module, val);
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
    callee: ValueId,
    cname: Option<&str>,
    val_tags: &BTreeMap<ValueId, BTreeSet<RnCarrierTag>>,
) -> bool {
    let root = peel_movs(module, callee);
    if val_tags
        .get(&callee)
        .or_else(|| val_tags.get(&root))
        .is_some_and(|s| s.contains(&RnCarrierTag::TurboModuleProxyFn))
    {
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

    let Some((object, prop)) = inst_prop_load(module, callee) else {
        return false;
    };
    if !matches!(prop, "get" | "getEnforcing") {
        return false;
    }
    let obj_root = peel_movs(module, object);
    if val_tags
        .get(&object)
        .or_else(|| val_tags.get(&obj_root))
        .is_some_and(|s| s.contains(&RnCarrierTag::TurboModuleRegistry))
    {
        return true;
    }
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
    callee: ValueId,
    cname: Option<&str>,
    val_tags: &BTreeMap<ValueId, BTreeSet<RnCarrierTag>>,
) -> Option<bool> {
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
        return Some(true);
    }
    if cname.is_some_and(|c| {
        c == "NativeEventEmitter.addListener" || c.ends_with(".NativeEventEmitter.addListener")
    }) {
        return Some(false);
    }

    let (object, prop) = inst_prop_load(module, callee)?;
    if prop != "addListener" {
        return None;
    }
    let obj_root = peel_movs(module, object);
    let tags = val_tags.get(&object).or_else(|| val_tags.get(&obj_root))?;
    if tags.contains(&RnCarrierTag::DeviceEventEmitter) {
        Some(true)
    } else if tags.contains(&RnCarrierTag::NativeEventEmitter) {
        Some(false)
    } else {
        None
    }
}

fn is_event_emit_call(
    module: &Module,
    callee: ValueId,
    cname: Option<&str>,
    val_tags: &BTreeMap<ValueId, BTreeSet<RnCarrierTag>>,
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

    let Some((object, prop)) = inst_prop_load(module, callee) else {
        return false;
    };
    if prop != "emit" {
        return false;
    }
    let obj_root = peel_movs(module, object);
    val_tags
        .get(&object)
        .or_else(|| val_tags.get(&obj_root))
        .is_some_and(|s| s.contains(&RnCarrierTag::DeviceEventEmitter))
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

fn is_this_param(module: &Module, fd: &FunctionData, val: ValueId) -> bool {
    match module.value(val).map(|v| v.def) {
        Some(ValueDef::Param(slot)) => {
            FrameSlots::of(module, fd).this_index() == Some(slot as usize)
        }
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

fn insert_all(dst: &mut BTreeSet<RnCarrierTag>, src: &BTreeSet<RnCarrierTag>) -> bool {
    let before = dst.len();
    dst.extend(src.iter().copied());
    dst.len() != before
}

fn extend_funcs(dst: &mut Vec<FuncId>, src: &[FuncId]) -> bool {
    let mut added = false;
    for &f in src {
        if !dst.contains(&f) && dst.len() < 32 {
            dst.push(f);
            added = true;
        }
    }
    if added {
        dst.sort_unstable();
    }
    added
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
