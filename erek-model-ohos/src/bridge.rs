//! OpenHarmony / ArkTS host cross-VM [`BridgeSurface`] extraction, hybrid
//! ArkTS 1.1↔1.2 pre-analysis preparation, and [`OhosAnalysisModel`] (`#125`, `#148`).
//!
//! - **RNOH Host [`BridgeSurface`] Extraction**: Discovers ArkTS
//!   `UITurboModule` / `TurboModule` / `AnyThreadTurboModule` /
//!   `RNOHTurboModule` implementations, factory registrations,
//!   [`OhosSymbols::BRIDGE_HOST_CONTEXT`] (`this.ctx.{uiAbilityContext,
//!   abilityContext, rnInstance}` and `this.context` rooted at
//!   [`OhosSymbols::CONTEXT_GLOBAL`]), `rnInstance.emitDeviceEvent` calls, and
//!   `rnInstance.callRNFunction` event emissions as engine-neutral
//!   [`erek_analysis::bridge`] descriptors with zero guest-VM (`erek-model-rn`)
//!   dependencies.
//! - **Hybrid ArkTS 1.1 ↔ ArkTS 1.2 Interop Preparation**: Delegates
//!   [`AnalysisPlatform::needs_prepare_module`] and
//!   [`AnalysisPlatform::prepare_module`] to internal `interop_js` bridging so
//!   `std.interop.ESValue.load` / `JSRuntime.loadModule*` + `invokeMethod` and
//!   dynamic ES `import` / `Panda.getClass` calls connect directly across
//!   `Dialect::DynamicEcma` and `Dialect::StaticArkTS` functions before
//!   call-graph and Rung-2 pointer analysis run.

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;

use erek_analysis::bridge::{
    AnalysisPlatform, BridgeEventEmitSite, BridgeEventPayload, BridgeModuleExport, BridgeSurface,
    const_u32_of,
};
use erek_analysis::callgraph::{ChannelCanaryPolicy, ChannelDomain, ReactiveModelIndex};
use erek_analysis::dataflow::{StaticLexEnvIndex, const_string_sym, peel_movs};
use erek_analysis::lifecycle::EntryPlan;
use erek_analysis::module_link::{ModuleLinkTable, SpecifierPolicy};
use erek_ir::consts::ConstView;
use erek_ir::dom::Dominators;
use erek_ir::function::{Inst, ValueDef};
use erek_ir::id::{BlockId, ClassId, ConstId, FuncId, InstId, Sym, ValueId};
use erek_ir::module::{ClassRole, Dialect, FunctionKind, Modifiers, Module};
use erek_ir::op::{CallKind, ClassMemberValue, CmpOp, Op};
use erek_ir::query::{CarrierPolicy, peel_closure_func_with_policy};

use crate::lifecycle::{OhosSymbols, plan_ohos_entry_model, plan_ohos_entry_model_with_ctx};
use crate::ohmurl::OHOS_SPECIFIER_POLICY;
use crate::reactive::{
    DEFAULT_V2_STORAGE_DOMAIN, OhosChannelDomains, OhosChannels,
    build_ohos_reactive_index_with_ctx, build_ohos_reactive_index_with_lex_env_and_all_channels,
    default_v2_storage_domain,
};

const TURBO_BASES: &[&str] = &[
    "UITurboModule",
    "TurboModule",
    "AnyThreadTurboModule",
    "RNOHTurboModule",
];

/// Composable OpenHarmony / HarmonyOS NEXT / ArkUI [`AnalysisPlatform`] adapter
/// for standalone OpenHarmony bundles and multi-platform `CompositePlatform` pipelines (`#125`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OhosAnalysisModel {
    channels: OhosChannelDomains,
    v2_storage: ChannelDomain,
    bridge_host: bool,
}

impl Default for OhosAnalysisModel {
    fn default() -> Self {
        Self::new()
    }
}

impl OhosAnalysisModel {
    /// Create a standalone OpenHarmony [`OhosAnalysisModel`] (`bridge_host = false`)
    /// bound to [`OhosChannelDomains::DEFAULT`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            channels: OhosChannelDomains::DEFAULT,
            v2_storage: DEFAULT_V2_STORAGE_DOMAIN,
            bridge_host: false,
        }
    }

    /// Create a hybrid cross-VM host [`OhosAnalysisModel`] (`bridge_host = true`)
    /// enabling `TurboModule` / `RNOHTurboModuleContext` host-injected field rules
    /// when `TurboModule` / `rnInstance` symbols are present in `module`.
    #[must_use]
    pub const fn bridge_host() -> Self {
        Self {
            channels: OhosChannelDomains::DEFAULT,
            v2_storage: DEFAULT_V2_STORAGE_DOMAIN,
            bridge_host: true,
        }
    }

    /// Return a copy of `self` rebound to `channels`.
    #[must_use]
    pub const fn with_channels(mut self, channels: OhosChannelDomains) -> Self {
        self.channels = channels;
        self.v2_storage = default_v2_storage_domain(channels);
        self
    }

    /// Return a copy of `self` rebound to `channels` and an explicit V2 storage [`ChannelDomain`].
    #[cfg_attr(
        not(feature = "taint"),
        allow(dead_code, reason = "consumed by taint::OhosPlatformModel")
    )]
    #[must_use]
    pub(crate) const fn with_channels_and_v2(
        mut self,
        channels: OhosChannelDomains,
        v2_storage: ChannelDomain,
    ) -> Self {
        self.channels = channels;
        self.v2_storage = v2_storage;
        self
    }

    /// Bound [`OhosChannelDomains`] (`AppStorage` and `LocalStorage`) of this model.
    #[must_use]
    pub const fn channels(&self) -> OhosChannelDomains {
        self.channels
    }

    /// Bound [`ChannelDomain`] for ArkUI V2 `AppStorageV2` / `PersistenceV2`.
    #[cfg_attr(
        not(feature = "taint"),
        allow(dead_code, reason = "consumed by taint::OhosPlatformModel")
    )]
    #[must_use]
    pub(crate) const fn v2_storage_channel(&self) -> ChannelDomain {
        self.v2_storage
    }

    /// Whether hybrid RNOH `TurboModule` host-context field rules are enabled.
    #[must_use]
    pub const fn is_bridge_host(&self) -> bool {
        self.bridge_host
    }

    /// Build the OpenHarmony [`ReactiveModelIndex`] reusing a precomputed [`StaticLexEnvIndex`].
    #[must_use]
    pub fn build_reactive_model_with_lex_env(
        &self,
        module: &Module,
        links: &ModuleLinkTable,
        lex_env: &StaticLexEnvIndex,
    ) -> ReactiveModelIndex {
        build_ohos_reactive_index_with_lex_env_and_all_channels(
            module,
            links,
            lex_env,
            self.channels,
            self.v2_storage,
            self.bridge_host,
        )
    }
}

impl AnalysisPlatform for OhosAnalysisModel {
    fn specifier_policy(&self) -> SpecifierPolicy {
        OHOS_SPECIFIER_POLICY
    }

    fn needs_prepare_module(&self, module: &Module) -> bool {
        crate::reactive::arkui_v2::needs_prepare_ohos_module(module)
            || crate::interop::needs_prepare_interop_module(module)
    }

    fn prepare_module(&self, module: &mut Module) {
        crate::reactive::arkui_v2::prepare_ohos_module(module);
        crate::interop::prepare_interop_module(module);
    }

    fn prepare_module_cow(
        &self,
        module: &mut std::borrow::Cow<'_, Module>,
        ctx: &mut erek_analysis::bridge::PrepareCtx,
    ) -> erek_analysis::bridge::PrepareStatus {
        let v2_status = crate::reactive::arkui_v2::prepare_ohos_module_cow(module, ctx);
        let interop_status = crate::interop::prepare_interop_module_cow(module, ctx);
        if v2_status == erek_analysis::bridge::PrepareStatus::Mutated
            || interop_status == erek_analysis::bridge::PrepareStatus::Mutated
        {
            erek_analysis::bridge::PrepareStatus::Mutated
        } else {
            erek_analysis::bridge::PrepareStatus::Unchanged
        }
    }

    fn plan_entry(
        &self,
        module: &Module,
        links: &ModuleLinkTable,
        manifest_json: Option<&str>,
    ) -> EntryPlan {
        plan_ohos_entry_model(module, links, manifest_json)
    }

    fn plan_entry_with_ctx(
        &self,
        module: &Module,
        ctx: &mut erek_analysis::bridge::PrepareCtx,
        manifest_json: Option<&str>,
    ) -> EntryPlan {
        plan_ohos_entry_model_with_ctx(module, ctx, manifest_json)
    }

    fn build_reactive_model(&self, module: &Module, links: &ModuleLinkTable) -> ReactiveModelIndex {
        let lex_env = StaticLexEnvIndex::build(module, links);
        self.build_reactive_model_with_lex_env(module, links, &lex_env)
    }

    fn build_reactive_model_with_ctx(
        &self,
        module: &Module,
        ctx: &mut erek_analysis::bridge::PrepareCtx,
    ) -> ReactiveModelIndex {
        build_ohos_reactive_index_with_ctx(
            module,
            ctx,
            self.channels,
            self.v2_storage,
            self.bridge_host,
        )
    }

    fn canary_policy(&self) -> ChannelCanaryPolicy {
        OhosChannels::CANARY_POLICY
    }

    fn extract_bridge_surface_in_range(
        &self,
        module: &Module,
        links: &ModuleLinkTable,
        func_range: Range<usize>,
    ) -> BridgeSurface {
        extract_ohos_bridge_surface_in_range(module, links, func_range)
    }
}

#[derive(Default)]
struct RawClassCand {
    class_name: String,
    ctor: Option<FuncId>,
    extends_turbo_base: bool,
    instantiated_in_factory: bool,
    explicit_names: BTreeSet<String>,
    methods: BTreeMap<String, Vec<FuncId>>,
}

/// Extract the OpenHarmony / ArkTS host [`BridgeSurface`] across all functions in `module`.
#[must_use]
pub fn extract_ohos_bridge_surface(module: &Module) -> BridgeSurface {
    let links = ModuleLinkTable::build_with_policy(module, None, OHOS_SPECIFIER_POLICY);
    extract_ohos_bridge_surface_in_range(module, &links, 0..module.functions.len())
}

/// Extract the OpenHarmony / ArkTS host [`BridgeSurface`] restricted to
/// `module.functions[func_range]` using precomputed `links`.
#[must_use]
pub fn extract_ohos_bridge_surface_in_range(
    module: &Module,
    links: &ModuleLinkTable,
    func_range: Range<usize>,
) -> BridgeSurface {
    let end = func_range.end.min(module.functions.len());
    let start = func_range.start.min(end);
    let range = start..end;

    let peeled = crate::reactive::PeeledVals::build(module);
    let mut cands_by_ctor: BTreeMap<FuncId, RawClassCand> = BTreeMap::new();
    let mut val_to_ctor: BTreeMap<ValueId, FuncId> = BTreeMap::new();
    let mut slot_to_ctor: BTreeMap<(ClassId, u32), FuncId> = BTreeMap::new();
    let mut global_to_ctor: BTreeMap<String, FuncId> = BTreeMap::new();

    // Pass 1: Harvest `DefineClass` / `DefineSendableClass`, prototype methods, and static `NAME`.
    for fi in range.clone() {
        let fid = FuncId::new(fi as u32);
        let Some(fd) = module.func(fid) else { continue };
        let cid = links.func_class(fid).unwrap_or(fd.class_id);
        let mut proto_to_ctor: BTreeMap<ValueId, FuncId> = BTreeMap::new();

        for &b in &fd.blocks {
            let Some(bb) = module.block(b) else { continue };
            for &iid in &bb.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                if let Op::DefineClass(cls) | Op::DefineSendableClass(cls) = &inst.op {
                    let ctor = cls.ctor;
                    let raw_name = clean_arkts_class_name(
                        module
                            .func(ctor)
                            .map_or("", |cfd| sym_str(module, cfd.name)),
                    );
                    let extends_tb = cls
                        .heritage
                        .is_some_and(|h| heritage_is_turbo_base(module, links, fid, h));
                    let entry = cands_by_ctor.entry(ctor).or_default();
                    if entry.class_name.is_empty() && !raw_name.is_empty() {
                        entry.class_name = raw_name;
                    }
                    entry.ctor = Some(ctor);
                    entry.extends_turbo_base |= extends_tb;
                    collect_member_buffer(
                        module,
                        &inst.op,
                        &mut entry.methods,
                        &mut entry.explicit_names,
                    );
                    if let Some(res) = inst.result {
                        val_to_ctor.insert(res, ctor);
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
                match &inst.op {
                    Op::Mov { src } => {
                        if let (Some(res), Some(&ctor)) =
                            (inst.result, val_to_ctor.get(&peeled.mov(*src)))
                        {
                            val_to_ctor.insert(res, ctor);
                        }
                    }
                    Op::StoreModuleVar { index, value } => {
                        if let Some(&ctor) = val_to_ctor.get(&peeled.mov(*value)) {
                            slot_to_ctor.insert((cid, *index), ctor);
                        }
                    }
                    Op::StoreGlobal { name, value }
                    | Op::StoreGlobalRecord { name, value, .. }
                    | Op::TryStoreGlobal { name, value } => {
                        if let Some(&ctor) = val_to_ctor.get(&peeled.mov(*value)) {
                            global_to_ctor.insert(sym_str(module, *name).to_owned(), ctor);
                        }
                    }
                    Op::LoadProp { object, name } if sym_str(module, *name) == "prototype" => {
                        if let (Some(res), Some(&ctor)) =
                            (inst.result, val_to_ctor.get(&peeled.mov(*object)))
                        {
                            proto_to_ctor.insert(res, ctor);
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
                        let obj_root = peeled.mov(*object);
                        let prop = sym_str(module, *name);
                        if prop == "NAME"
                            && let Some(&ctor) = val_to_ctor.get(&obj_root)
                            && let Some(s) = const_string_of(module, *value)
                            && !s.is_empty()
                            && let Some(cand) = cands_by_ctor.get_mut(&ctor)
                        {
                            cand.explicit_names.insert(s);
                        } else if let Some(&ctor) = proto_to_ctor.get(&obj_root)
                            && let Some(mfid) = peel_closure_func_with_policy(
                                module,
                                peeled.get(*value),
                                CarrierPolicy::METHOD_OR_CLOSURE,
                            )
                            && is_user_method_name(prop)
                            && let Some(cand) = cands_by_ctor.get_mut(&ctor)
                        {
                            push_method(&mut cand.methods, prop, mfid);
                        }
                    }
                    Op::DefineMethod {
                        object, name, func, ..
                    } => {
                        let obj_root = peeled.mov(*object);
                        let prop = sym_str(module, *name);
                        if let Some(&ctor) = proto_to_ctor.get(&obj_root)
                            && let Some(mfid) = peel_closure_func_with_policy(
                                module,
                                peeled.get(*func),
                                CarrierPolicy::METHOD_OR_CLOSURE,
                            )
                            && is_user_method_name(prop)
                            && let Some(cand) = cands_by_ctor.get_mut(&ctor)
                        {
                            push_method(&mut cand.methods, prop, mfid);
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    // Pass 1b: Fallback convention scan (`ClassName#method`, `ClassName.prototype.method`,
    // and StaticArkTS `ClassData` records without `DefineClass`).
    let mut named_cands: BTreeMap<String, RawClassCand> = BTreeMap::new();
    let known_class_names: BTreeSet<String> = cands_by_ctor
        .values()
        .map(|c| c.class_name.clone())
        .filter(|s| !s.is_empty())
        .collect();

    for fi in range.clone() {
        let fid = FuncId::new(fi as u32);
        let Some(fd) = module.func(fid) else { continue };
        let fname = sym_str(module, fd.name);
        if let Some((cls_part, meth_part)) = split_method_convention_name(fname) {
            let cname = clean_arkts_class_name(cls_part);
            if !cname.is_empty() && !known_class_names.contains(&cname) {
                let entry = named_cands.entry(cname.clone()).or_default();
                entry.class_name = cname;
                if meth_part == "constructor"
                    || meth_part == "<ctor>"
                    || fd.kind == FunctionKind::Constructor
                {
                    entry.ctor.get_or_insert(fid);
                } else if fd.dialect == Dialect::StaticArkTS
                    && fd.modifiers.contains(Modifiers::STATIC)
                {
                    if meth_part == "getName" {
                        for ret_s in extract_const_return_strings(module, fid) {
                            if !ret_s.is_empty() {
                                entry.explicit_names.insert(ret_s);
                            }
                        }
                    }
                } else if is_user_method_name(meth_part) {
                    push_method(&mut entry.methods, meth_part, fid);
                }
            }
        }
    }

    for cls in &module.classes {
        if cls.role != ClassRole::Normal {
            continue;
        }
        let cname = clean_arkts_class_name(sym_str(module, cls.name));
        if cname.is_empty()
            || cname == "_GLOBAL"
            || known_class_names.contains(&cname)
            || !cls.methods.iter().any(|f| range.contains(&f.index()))
        {
            continue;
        }
        let super_is_tb = cls.super_class.is_some_and(|scid| {
            module.class(scid).is_some_and(|sc| {
                is_turbo_base_leaf(&clean_arkts_class_name(sym_str(module, sc.name)))
            })
        });
        if !super_is_tb && !cname.ends_with("TurboModule") {
            continue;
        }
        let entry = named_cands.entry(cname.clone()).or_default();
        entry.class_name = cname;
        entry.extends_turbo_base |= super_is_tb;
        for &mfid in &cls.methods {
            if !range.contains(&mfid.index()) {
                continue;
            }
            let Some(mfd) = module.func(mfid) else {
                continue;
            };
            let mleaf = sym_str(module, mfd.name);
            let short = mleaf.rsplit(['#', '.']).next().unwrap_or(mleaf);
            if mfd.kind == FunctionKind::Constructor || matches!(short, "<ctor>" | "constructor") {
                entry.ctor.get_or_insert(mfid);
            } else if mfd.modifiers.contains(Modifiers::STATIC) {
                if short == "getName" {
                    for ret_s in extract_const_return_strings(module, mfid) {
                        if !ret_s.is_empty() {
                            entry.explicit_names.insert(ret_s);
                        }
                    }
                }
            } else if is_user_method_name(short) {
                push_method(&mut entry.methods, short, mfid);
            }
        }
    }

    // Pass 2: Factory (`createTurboModule` / `getTurboModule` / `createTurboModulesFactory`)
    // instantiation + string comparison, plus `emitDeviceEvent` & `callRNFunction`.
    let mut surface = BridgeSurface::default();

    for fi in range {
        let fid = FuncId::new(fi as u32);
        let Some(fd) = module.func(fid) else { continue };
        let fn_leaf = sym_str(module, fd.name);
        let is_factory = is_turbo_factory_name(fn_leaf);
        let (block_idx_map, factory_cmp_strings) = if is_factory {
            let bmap: BTreeMap<BlockId, usize> = fd
                .blocks
                .iter()
                .copied()
                .enumerate()
                .map(|(i, b)| (b, i))
                .collect();
            let cmps = collect_factory_cmp_strings(module, fd, &bmap);
            (bmap, cmps)
        } else {
            (BTreeMap::new(), BTreeMap::new())
        };

        let mut dom_cache: Option<Dominators> = None;
        for (bi, &b) in fd.blocks.iter().enumerate() {
            let Some(bb) = module.block(b) else { continue };
            for &iid in &bb.insts {
                let Some(Inst {
                    op:
                        Op::Call {
                            callee, args, kind, ..
                        },
                    ..
                }) = module.inst(iid)
                else {
                    continue;
                };

                if is_factory && matches!(kind, CallKind::New | CallKind::NewSpread) {
                    if let Some(ctor) = resolve_ctor_callee(
                        module,
                        links,
                        fid,
                        *callee,
                        &val_to_ctor,
                        &slot_to_ctor,
                        &global_to_ctor,
                    ) && let Some(cand) = cands_by_ctor.get_mut(&ctor)
                    {
                        cand.instantiated_in_factory = true;
                        for name_s in associated_factory_names(
                            module,
                            fd,
                            bi,
                            &block_idx_map,
                            &factory_cmp_strings,
                        ) {
                            cand.explicit_names.insert(name_s);
                        }
                    } else if let Some(gname) = global_callee_name(module, *callee)
                        && let Some(cand) = named_cands.get_mut(&gname)
                    {
                        cand.instantiated_in_factory = true;
                        for name_s in associated_factory_names(
                            module,
                            fd,
                            bi,
                            &block_idx_map,
                            &factory_cmp_strings,
                        ) {
                            cand.explicit_names.insert(name_s);
                        }
                    }
                }

                if matches!(kind, CallKind::Direct | CallKind::Dynamic)
                    && let Some(mleaf) = prop_call_leaf(module, *callee)
                {
                    match mleaf {
                        "emitDeviceEvent" => {
                            if let (Some(&ev_v), Some(&payload)) = (args.first(), args.get(1)) {
                                surface.event_emits.push(BridgeEventEmitSite {
                                    func: fid,
                                    block: b,
                                    inst: iid,
                                    event_name: const_string_of(module, ev_v),
                                    event_sym: const_string_sym(module, ev_v),
                                    payload: BridgeEventPayload::Direct(payload),
                                    from_host: true,
                                });
                            }
                        }
                        "callRNFunction" => {
                            if let (Some(&mod_v), Some(&fn_v)) = (args.first(), args.get(1)) {
                                let mod_name = const_string_of(module, mod_v);
                                let fn_name = const_string_of(module, fn_v);
                                if matches!(
                                    mod_name.as_deref(),
                                    Some("RCTDeviceEventEmitter" | "DeviceEventEmitter")
                                ) && fn_name.as_deref() == Some("emit")
                                {
                                    if let Some(&args_val) = args.get(2) {
                                        let (event_name, event_sym, direct_elem) =
                                            inspect_rn_emit_args_array(
                                                module,
                                                fid,
                                                b,
                                                iid,
                                                args_val,
                                                &mut dom_cache,
                                            );
                                        surface.event_emits.push(BridgeEventEmitSite {
                                            func: fid,
                                            block: b,
                                            inst: iid,
                                            event_name,
                                            event_sym,
                                            payload: BridgeEventPayload::ArrayElement {
                                                array: args_val,
                                                index: 1,
                                                direct_elem,
                                            },
                                            from_host: true,
                                        });
                                    } else {
                                        surface.unresolved_emit_sites += 1;
                                    }
                                } else if mod_name.is_none() || fn_name.is_none() {
                                    surface.unresolved_emit_sites += 1;
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
    }

    for cand in cands_by_ctor.into_values().chain(named_cands.into_values()) {
        if let Some(exp) = finalize_bridge_module(module, cand) {
            surface.module_exports.push(exp);
        }
    }

    surface
}

fn finalize_bridge_module(module: &Module, mut cand: RawClassCand) -> Option<BridgeModuleExport> {
    let is_factory_class = cand.class_name.ends_with("TurboModulesFactory")
        || cand.class_name.ends_with("TurboModuleFactory");
    if is_factory_class {
        let has_non_factory_method = cand.methods.keys().any(|m| {
            !matches!(
                m.as_str(),
                "createTurboModule" | "getTurboModule" | "hasTurboModule"
            )
        });
        if !cand.extends_turbo_base || !has_non_factory_method {
            return None;
        }
    }

    let is_tb_suffix = cand.class_name.ends_with("TurboModule");
    let qualifies = cand.extends_turbo_base || is_tb_suffix || cand.instantiated_in_factory;
    if !qualifies {
        return None;
    }

    if let Some(get_name_fids) = cand.methods.get("getName") {
        for &gfid in get_name_fids {
            for ret_s in extract_const_return_strings(module, gfid) {
                if !ret_s.is_empty() {
                    cand.explicit_names.insert(ret_s);
                }
            }
        }
    }

    let mut names: BTreeSet<String> = cand.explicit_names;
    if !cand.class_name.is_empty() {
        names.insert(cand.class_name.clone());
        if let Some(stem) = cand.class_name.strip_suffix("TurboModule") {
            if !stem.is_empty() {
                names.insert(stem.to_owned());
            }
        } else if (cand.extends_turbo_base || cand.instantiated_in_factory)
            && let Some(stem) = cand.class_name.strip_suffix("Module")
            && !stem.is_empty()
        {
            names.insert(stem.to_owned());
        }
    }
    if names.is_empty() {
        return None;
    }

    Some(BridgeModuleExport {
        class_name: cand.class_name,
        registered_names: names.into_iter().collect(),
        ctor: cand.ctor,
        methods: cand.methods,
        host_context: Some(OhosSymbols::BRIDGE_HOST_CONTEXT),
    })
}

fn extract_array_elem_store(
    module: &Module,
    inst: &Inst,
    arr_root: ValueId,
) -> Option<(u32, ValueId)> {
    match &inst.op {
        Op::StoreOwnPropIdx {
            object,
            index,
            value,
            ..
        }
        | Op::StorePropIdx {
            object,
            index,
            value,
        }
        | Op::StoreOwnPropDyn {
            object,
            key: index,
            value,
            ..
        }
        | Op::StorePropDyn {
            object,
            key: index,
            value,
        } if peel_movs(module, *object) == arr_root => {
            const_u32_of(module, *index).map(|idx| (idx, *value))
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
        } if peel_movs(module, *object) == arr_root => sym_str(module, *name)
            .parse::<u32>()
            .ok()
            .map(|idx| (idx, *value)),
        _ => None,
    }
}

fn inspect_rn_emit_args_array(
    module: &Module,
    func: FuncId,
    call_block: BlockId,
    call_inst: InstId,
    args_val: ValueId,
    dom_cache: &mut Option<Dominators>,
) -> (Option<String>, Option<Sym>, Option<ValueId>) {
    let arr_root = peel_movs(module, args_val);
    let mut shape_event: Option<(String, Sym)> = None;

    if let Some(ValueDef::Inst(alloc_iid)) = module.value(arr_root).map(|v| v.def)
        && let Some(Op::AllocArray {
            shape: Some(shape_cid),
        }) = module.inst(alloc_iid).map(|i| &i.op)
        && let Some(items) = resolve_array_literal(module, *shape_cid)
        && let Some(&first_cid) = items.first()
        && let Some(ConstView::String(sym)) = module.consts.get(first_cid)
    {
        let s = sym_str(module, sym);
        if !s.is_empty() {
            shape_event = Some((s.to_owned(), sym));
        }
    }

    let mut saw_elem0_store = false;
    let mut found_ev0: Option<(String, Option<Sym>)> = None;
    let mut direct_elem: Option<ValueId> = None;

    let scan_block_slice = |insts: &[InstId],
                            saw_elem0: &mut bool,
                            ev0: &mut Option<(String, Option<Sym>)>,
                            elem1: &mut Option<ValueId>| {
        for &iid in insts.iter().rev() {
            if *saw_elem0 && elem1.is_some() {
                break;
            }
            let Some(inst) = module.inst(iid) else {
                continue;
            };
            match extract_array_elem_store(module, inst, arr_root) {
                Some((0, val)) if !*saw_elem0 => {
                    *saw_elem0 = true;
                    if let Some(s) = const_string_of(module, val)
                        && !s.is_empty()
                    {
                        *ev0 = Some((s, const_string_sym(module, val)));
                    }
                }
                Some((1, val)) if elem1.is_none() => {
                    *elem1 = Some(val);
                }
                _ => {}
            }
        }
    };

    if let Some(bb) = module.block(call_block) {
        let end_pos = bb
            .insts
            .iter()
            .position(|&x| x == call_inst)
            .unwrap_or(bb.insts.len());
        scan_block_slice(
            &bb.insts[..end_pos],
            &mut saw_elem0_store,
            &mut found_ev0,
            &mut direct_elem,
        );
    }

    if !saw_elem0_store || direct_elem.is_none() {
        let dom = dom_cache.get_or_insert_with(|| Dominators::compute(module, func));
        let mut visited = BTreeSet::new();
        visited.insert(call_block);
        let mut cur = dom.idom(call_block);
        while let Some(db) = cur {
            if !visited.insert(db) {
                break;
            }
            if let Some(dbb) = module.block(db) {
                scan_block_slice(
                    &dbb.insts,
                    &mut saw_elem0_store,
                    &mut found_ev0,
                    &mut direct_elem,
                );
            }
            if saw_elem0_store && direct_elem.is_some() {
                break;
            }
            cur = dom.idom(db);
        }
    }

    let (event_name, event_sym) = if saw_elem0_store {
        match found_ev0 {
            Some((s, sym)) => (Some(s), sym),
            None => (None, None),
        }
    } else {
        match shape_event {
            Some((s, sym)) => (Some(s), Some(sym)),
            None => (None, None),
        }
    };

    (event_name, event_sym, direct_elem)
}

fn resolve_array_literal(module: &Module, cid: ConstId) -> Option<&[ConstId]> {
    match module.consts.get(cid) {
        Some(ConstView::ArrayLiteral(items)) => Some(items),
        _ => None,
    }
}

fn collect_member_buffer(
    module: &Module,
    op: &Op,
    methods: &mut BTreeMap<String, Vec<FuncId>>,
    explicit_names: &mut BTreeSet<String>,
) {
    op.for_each_class_member(module, |m| {
        let Some(ksym) = m.key_sym else {
            return;
        };
        let mname = sym_str(module, ksym);
        match m.value {
            ClassMemberValue::Value(val_cid) => {
                if mname == "NAME"
                    && let Some(ConstView::String(vsym)) = module.consts.get(val_cid)
                {
                    let text = sym_str(module, vsym);
                    if !text.is_empty() {
                        explicit_names.insert(text.to_owned());
                    }
                }
            }
            ClassMemberValue::Method { func, .. } => {
                let is_static = m.is_static
                    || module.func(func).is_some_and(|fd| {
                        fd.dialect == Dialect::StaticArkTS
                            && fd.modifiers.contains(Modifiers::STATIC)
                    });
                if is_static {
                    if mname == "getName" {
                        for ret_s in extract_const_return_strings(module, func) {
                            if !ret_s.is_empty() {
                                explicit_names.insert(ret_s);
                            }
                        }
                    }
                } else if is_user_method_name(mname) {
                    push_method(methods, mname, func);
                }
            }
        }
    });
}

fn extract_const_return_strings(module: &Module, fid: FuncId) -> Vec<String> {
    let mut out = Vec::new();
    let Some(fd) = module.func(fid) else {
        return out;
    };
    for &b in &fd.blocks {
        let Some(bb) = module.block(b) else { continue };
        for &iid in &bb.insts {
            if let Some(Op::Return { value: Some(v) }) = module.inst(iid).map(|i| &i.op)
                && let Some(s) = const_string_of(module, *v)
            {
                out.push(s);
            }
        }
    }
    out
}

fn heritage_is_turbo_base(
    module: &Module,
    links: &ModuleLinkTable,
    in_func: FuncId,
    mut cur: ValueId,
) -> bool {
    let mut visited = BTreeSet::new();
    while visited.insert(cur) {
        let root = peel_movs(module, cur);
        let Some(ValueDef::Inst(iid)) = module.value(root).map(|v| v.def) else {
            return false;
        };
        let Some(inst) = module.inst(iid) else {
            return false;
        };
        match &inst.op {
            Op::TryGetGlobal { name, .. } => return is_turbo_base_leaf(sym_str(module, *name)),
            Op::LoadProp { object, name } => {
                if is_turbo_base_leaf(sym_str(module, *name)) {
                    return true;
                }
                cur = *object;
            }
            Op::LoadModuleVar { index, kind } if !kind.is_local() => {
                let Some(cid) = links.func_class(in_func) else {
                    return false;
                };
                let Some(target) = links.external_load(cid, *index) else {
                    return false;
                };
                return target.external_imports.iter().any(|&(spec, imp)| {
                    is_turbo_base_leaf(sym_str(module, imp))
                        || sym_str(module, spec)
                            .rsplit(['/', '.', ':'])
                            .next()
                            .is_some_and(is_turbo_base_leaf)
                });
            }
            _ => return false,
        }
    }
    false
}

fn resolve_ctor_callee(
    module: &Module,
    links: &ModuleLinkTable,
    caller: FuncId,
    callee: ValueId,
    val_to_ctor: &BTreeMap<ValueId, FuncId>,
    slot_to_ctor: &BTreeMap<(ClassId, u32), FuncId>,
    global_to_ctor: &BTreeMap<String, FuncId>,
) -> Option<FuncId> {
    let root = peel_movs(module, callee);
    if let Some(&ctor) = val_to_ctor.get(&root) {
        return Some(ctor);
    }
    let ValueDef::Inst(iid) = module.value(root)?.def else {
        return None;
    };
    match &module.inst(iid)?.op {
        Op::TryGetGlobal { name, .. } => global_to_ctor.get(sym_str(module, *name)).copied(),
        Op::LoadModuleVar { index, kind } => {
            let cid = links.func_class(caller)?;
            if kind.is_local() {
                slot_to_ctor.get(&(cid, *index)).copied()
            } else {
                let target = links.external_load(cid, *index)?;
                for &sr in &target.slots {
                    if let Some(&ctor) = slot_to_ctor.get(&(sr.class_id, sr.slot)) {
                        return Some(ctor);
                    }
                    for &(_, sv) in links.stored_values(sr) {
                        if let Some(&ctor) = val_to_ctor.get(&peel_movs(module, sv)) {
                            return Some(ctor);
                        }
                    }
                }
                None
            }
        }
        _ => None,
    }
}

fn collect_factory_cmp_strings(
    module: &Module,
    fd: &erek_ir::FunctionData,
    block_idx_map: &BTreeMap<BlockId, usize>,
) -> BTreeMap<usize, Vec<String>> {
    let mut map: BTreeMap<usize, Vec<String>> = BTreeMap::new();
    for (bi, &b) in fd.blocks.iter().enumerate() {
        let Some(bb) = module.block(b) else { continue };
        for &iid in &bb.insts {
            let Some(inst) = module.inst(iid) else {
                continue;
            };
            match &inst.op {
                Op::Compare {
                    op: CmpOp::StrictEq | CmpOp::Eq,
                    lhs,
                    rhs,
                } => {
                    if let Some(s) =
                        const_string_of(module, *lhs).or_else(|| const_string_of(module, *rhs))
                        && !s.is_empty()
                    {
                        map.entry(bi).or_default().push(s);
                    }
                }
                Op::Switch(sw) => {
                    for case in &sw.cases {
                        if let Some(ConstView::String(sym)) = module.consts.get(case.value)
                            && let Some(&tbi) = block_idx_map.get(&case.target)
                        {
                            let s = sym_str(module, sym);
                            if !s.is_empty() {
                                map.entry(tbi).or_default().push(s.to_owned());
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }
    map
}

fn associated_factory_names(
    module: &Module,
    fd: &erek_ir::FunctionData,
    block_idx: usize,
    block_idx_map: &BTreeMap<BlockId, usize>,
    cmp_by_block: &BTreeMap<usize, Vec<String>>,
) -> Vec<String> {
    let mut out = Vec::new();
    if let Some(local) = cmp_by_block.get(&block_idx) {
        out.extend(local.iter().cloned());
    }
    if let Some(&b) = fd.blocks.get(block_idx)
        && let Some(bb) = module.block(b)
    {
        for pred in &bb.preds {
            if let Some(&pbi) = block_idx_map.get(&pred.from)
                && let Some(ps) = cmp_by_block.get(&pbi)
                && let Some(pbb) = module.block(pred.from)
                && matches!(
                    pbb.insts.last().and_then(|&ti| module.inst(ti)).map(|i| &i.op),
                    Some(Op::CondBranch { true_dest, .. }) if *true_dest == b
                )
            {
                out.extend(ps.iter().cloned());
            }
        }
    }
    out
}

fn sym_str(module: &Module, sym: Sym) -> &str {
    module.sym.resolve(sym).unwrap_or("")
}

fn const_string_of(module: &Module, val: ValueId) -> Option<String> {
    const_string_sym(module, val).map(|sym| sym_str(module, sym).to_owned())
}

fn global_callee_name(module: &Module, callee: ValueId) -> Option<String> {
    let root = peel_movs(module, callee);
    let ValueDef::Inst(iid) = module.value(root)?.def else {
        return None;
    };
    match &module.inst(iid)?.op {
        Op::TryGetGlobal { name, .. } => Some(sym_str(module, *name).to_owned()),
        _ => None,
    }
}

fn prop_call_leaf(module: &Module, callee: ValueId) -> Option<&str> {
    let root = peel_movs(module, callee);
    let ValueDef::Inst(iid) = module.value(root)?.def else {
        return None;
    };
    match &module.inst(iid)?.op {
        Op::LoadProp { name, .. } => Some(sym_str(module, *name)),
        _ => None,
    }
}

fn clean_arkts_class_name(raw: &str) -> String {
    let s = raw
        .strip_prefix('L')
        .and_then(|x| x.strip_suffix(';'))
        .unwrap_or(raw);
    let tail = s.rsplit(['#', '/', '.']).next().unwrap_or(s);
    let tail = tail.strip_prefix('=').unwrap_or(tail);
    tail.trim().to_owned()
}

fn split_method_convention_name(raw: &str) -> Option<(&str, &str)> {
    if let Some((lhs, rhs)) = raw.rsplit_once('#')
        && !lhs.is_empty()
        && !rhs.is_empty()
        && !rhs.starts_with("~@")
    {
        return Some((lhs, rhs));
    }
    if let Some((lhs, rhs)) = raw.rsplit_once(".prototype.")
        && !lhs.is_empty()
        && !rhs.is_empty()
    {
        return Some((lhs, rhs));
    }
    None
}

fn is_turbo_base_leaf(name: &str) -> bool {
    let leaf = name.rsplit(['.', '/']).next().unwrap_or(name);
    TURBO_BASES.contains(&leaf)
}

fn is_turbo_factory_name(raw: &str) -> bool {
    let leaf = raw.rsplit(['#', '.', '/']).next().unwrap_or(raw);
    matches!(
        leaf,
        "createTurboModule" | "getTurboModule" | "createTurboModulesFactory"
    )
}

fn is_user_method_name(name: &str) -> bool {
    !name.is_empty()
        && name != "constructor"
        && name != "<ctor>"
        && name != "<cctor>"
        && !name.starts_with("#~@")
}

fn push_method(map: &mut BTreeMap<String, Vec<FuncId>>, name: &str, fid: FuncId) {
    let list = map.entry(name.to_owned()).or_default();
    if !list.contains(&fid) {
        list.push(fid);
    }
}

#[cfg(test)]
mod tests {
    use erek_ir::consts::Const;
    use erek_ir::function::{Block, Edge, EdgeKind, FunctionData, Value};
    use erek_ir::id::InstId;
    use erek_ir::module::{ClassData, FuncRole};
    use erek_ir::op::{DefineClassData, EnvBase, OwnStoreKind, SwitchCase, SwitchData};
    use erek_ir::ty::Ty;
    use erek_ir::verify_module;

    use super::*;

    fn add_fn(
        m: &mut Module,
        cid: ClassId,
        name: &str,
        kind: FunctionKind,
        params: u16,
    ) -> (FuncId, BlockId, Vec<ValueId>) {
        let sym = m.sym.intern(name);
        let fid = FuncId::new(m.functions.len() as u32);
        let mut fd = FunctionData::new(cid, sym, kind);
        if name == "func_main_0" {
            fd.role = FuncRole::ModuleInit;
        }
        let bid = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        fd.blocks.push(bid);
        let mut pvals = Vec::new();
        for idx in 0..params {
            let vid = ValueId::new(m.values.len() as u32);
            m.values.push(Value {
                def: ValueDef::Param(idx),
                ty: Ty::Any,
            });
            fd.params.push(vid);
            pvals.push(vid);
        }
        m.functions.push(fd);
        m.classes[cid.index()].methods.push(fid);
        (fid, bid, pvals)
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

    fn emit_void(m: &mut Module, b: BlockId, op: Op) -> InstId {
        let iid = InstId::new(m.insts.len() as u32);
        m.insts.push(Inst {
            op,
            result: None,
            block: b,
            loc: None,
        });
        m.blocks[b.index()].insts.push(iid);
        iid
    }

    fn load_str(m: &mut Module, b: BlockId, s: &str) -> ValueId {
        let sym = m.sym.intern(s);
        let cid = m.consts.push(Const::String(sym));
        emit_val(m, b, Op::LoadConst(cid))
    }

    #[test]
    fn extracts_turbomodules_factory_switch_and_filters_pure_factory_classes() {
        let mut m = Module::new();
        let g = m.sym.intern("_GLOBAL");
        m.classes.push(ClassData::new(g, g));
        let cid = ClassId::new(0);

        let (ctor_tm, b_ctor_tm, _) =
            add_fn(&mut m, cid, "PayBridgeModule", FunctionKind::Constructor, 3);
        emit_void(&mut m, b_ctor_tm, Op::Return { value: None });

        let (m_open, b_open, _) = add_fn(&mut m, cid, "openOrder", FunctionKind::Function, 4);
        emit_void(&mut m, b_open, Op::Return { value: None });

        let (m_get_name, b_gname, _) = add_fn(&mut m, cid, "getName", FunctionKind::Function, 3);
        let v_alias = load_str(&mut m, b_gname, "PayAlias");
        emit_void(
            &mut m,
            b_gname,
            Op::Return {
                value: Some(v_alias),
            },
        );

        // Pure `*TurboModulesFactory` class without `extends_turbo_base` must be filtered out.
        let (ctor_fac, b_ctor_fac, _) = add_fn(
            &mut m,
            cid,
            "AppTurboModulesFactory",
            FunctionKind::Constructor,
            3,
        );
        emit_void(&mut m, b_ctor_fac, Op::Return { value: None });
        let (m_create_tm, b_ctm, p_ctm) = add_fn(
            &mut m,
            cid,
            "AppTurboModulesFactory#createTurboModule",
            FunctionKind::Function,
            4,
        );
        let b_case = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        m.func_mut(m_create_tm).unwrap().blocks.push(b_case);
        let b_def = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        m.func_mut(m_create_tm).unwrap().blocks.push(b_def);
        m.blocks[b_case.index()].preds.push(Edge {
            from: b_ctm,
            kind: EdgeKind::Normal,
        });
        m.blocks[b_def.index()].preds.push(Edge {
            from: b_ctm,
            kind: EdgeKind::Normal,
        });
        let s_switch_name = m.sym.intern("SwitchPay");
        let c_switch_name = m.consts.push(Const::String(s_switch_name));
        emit_void(
            &mut m,
            b_ctm,
            Op::Switch(Box::new(SwitchData {
                discriminant: p_ctm[3],
                cases: vec![SwitchCase::new(c_switch_name, b_case)],
                default_dest: b_def,
            })),
        );
        let s_pay_glob = m.sym.intern("PayBridgeModule");
        let cls_fn = emit_val(
            &mut m,
            b_case,
            Op::TryGetGlobal {
                name: s_pay_glob,
                default: None,
            },
        );
        let inst_v = emit_val(
            &mut m,
            b_case,
            Op::Call {
                callee: cls_fn,
                this: None,
                args: Vec::new(),
                kind: CallKind::New,
            },
        );
        emit_void(
            &mut m,
            b_case,
            Op::Return {
                value: Some(inst_v),
            },
        );
        emit_void(&mut m, b_def, Op::Return { value: None });

        let (_, b_main, _) = add_fn(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
        let s_tb = m.sym.intern("UITurboModule");
        let tb_base = emit_val(
            &mut m,
            b_main,
            Op::TryGetGlobal {
                name: s_tb,
                default: None,
            },
        );
        let s_open = m.sym.intern("openOrder");
        let c_open_s = m.consts.push(Const::String(s_open));
        let c_open_m = m.consts.push(Const::method_ref(m_open));
        let s_gn = m.sym.intern("getName");
        let c_gn_s = m.consts.push(Const::String(s_gn));
        let c_gn_m = m.consts.push(Const::method_ref(m_get_name));
        let c_ns = m.consts.push(Const::Int32(1));
        let members = m
            .consts
            .push_array(vec![c_open_s, c_open_m, c_gn_s, c_gn_m, c_ns]);
        let cls_val = emit_val(
            &mut m,
            b_main,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: ctor_tm,
                heritage: Some(tb_base),
                members,
                member_attrs: Vec::new(),
                count: 1,
            })),
        );
        let s_name_prop = m.sym.intern("NAME");
        let v_exp = load_str(&mut m, b_main, "ExplicitPay");
        emit_void(
            &mut m,
            b_main,
            Op::StoreProp {
                object: cls_val,
                name: s_name_prop,
                value: v_exp,
            },
        );
        emit_void(
            &mut m,
            b_main,
            Op::TryStoreGlobal {
                name: s_pay_glob,
                value: cls_val,
            },
        );

        let c_ctm_s = m
            .consts
            .push(Const::String(m.sym.intern("createTurboModule")));
        let c_ctm_m = m.consts.push(Const::method_ref(m_create_tm));
        let c_ns_f = m.consts.push(Const::Int32(1));
        let fac_members = m.consts.push_array(vec![c_ctm_s, c_ctm_m, c_ns_f]);
        let _ = emit_val(
            &mut m,
            b_main,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: ctor_fac,
                heritage: None,
                members: fac_members,
                member_attrs: Vec::new(),
                count: 1,
            })),
        );
        emit_void(&mut m, b_main, Op::Return { value: None });

        let surface = extract_ohos_bridge_surface(&m);
        assert_eq!(surface.module_exports.len(), 1);
        let exp = &surface.module_exports[0];
        assert_eq!(exp.class_name, "PayBridgeModule");
        assert_eq!(exp.ctor, Some(ctor_tm));
        assert_eq!(exp.host_context, Some(OhosSymbols::BRIDGE_HOST_CONTEXT));
        assert_eq!(
            exp.registered_names,
            vec![
                "ExplicitPay",
                "PayAlias",
                "PayBridge",
                "PayBridgeModule",
                "SwitchPay"
            ]
        );
        assert_eq!(exp.methods.get("openOrder"), Some(&vec![m_open]));
    }

    #[test]
    fn extracts_emit_device_event_call_rn_function_and_unresolved_counts() {
        let mut m = Module::new();
        let g = m.sym.intern("_GLOBAL");
        m.classes.push(ClassData::new(g, g));
        let cid = ClassId::new(0);

        let (fid, b, p) = add_fn(&mut m, cid, "emitEvents", FunctionKind::Function, 5);
        let s_emit_dev = m.sym.intern("emitDeviceEvent");
        let s_call_rn = m.sym.intern("callRNFunction");

        let recv = p[2];
        let payload = p[3];
        let dyn_val = p[4];

        // 1. `recv.emitDeviceEvent("onPush", payload)` -> Direct(payload)
        let fn_ed = emit_val(
            &mut m,
            b,
            Op::LoadProp {
                object: recv,
                name: s_emit_dev,
            },
        );
        let ev1 = load_str(&mut m, b, "onPush");
        let _ = emit_val(
            &mut m,
            b,
            Op::Call {
                callee: fn_ed,
                this: Some(recv),
                args: vec![ev1, payload],
                kind: CallKind::Direct,
            },
        );

        // 2. `recv.callRNFunction("RCTDeviceEventEmitter", "emit", arr)` -> ArrayElement
        let arr = emit_val(&mut m, b, Op::AllocArray { shape: None });
        let c0 = m.consts.push(Const::Int32(0));
        let idx0 = emit_val(&mut m, b, Op::LoadConst(c0));
        let c1 = m.consts.push(Const::Int32(1));
        let idx1 = emit_val(&mut m, b, Op::LoadConst(c1));
        let ev2 = load_str(&mut m, b, "onAuth");
        emit_void(
            &mut m,
            b,
            Op::StoreOwnPropIdx {
                object: arr,
                index: idx0,
                value: ev2,
                kind: OwnStoreKind::OwnProp,
            },
        );
        emit_void(
            &mut m,
            b,
            Op::StoreOwnPropIdx {
                object: arr,
                index: idx1,
                value: payload,
                kind: OwnStoreKind::OwnProp,
            },
        );
        let fn_crn = emit_val(
            &mut m,
            b,
            Op::LoadProp {
                object: recv,
                name: s_call_rn,
            },
        );
        let mod_s = load_str(&mut m, b, "RCTDeviceEventEmitter");
        let emit_s = load_str(&mut m, b, "emit");
        let _ = emit_val(
            &mut m,
            b,
            Op::Call {
                callee: fn_crn,
                this: Some(recv),
                args: vec![mod_s, emit_s, arr],
                kind: CallKind::Direct,
            },
        );

        // 3. `recv.callRNFunction("DeviceEventEmitter", "emit")` (missing args array) -> unresolved
        let mod_dee = load_str(&mut m, b, "DeviceEventEmitter");
        let _ = emit_val(
            &mut m,
            b,
            Op::Call {
                callee: fn_crn,
                this: Some(recv),
                args: vec![mod_dee, emit_s],
                kind: CallKind::Direct,
            },
        );

        // 4. `recv.callRNFunction(dyn_val, "emit", arr)` -> unresolved
        let _ = emit_val(
            &mut m,
            b,
            Op::Call {
                callee: fn_crn,
                this: Some(recv),
                args: vec![dyn_val, emit_s, arr],
                kind: CallKind::Direct,
            },
        );
        emit_void(&mut m, b, Op::Return { value: None });

        let links = ModuleLinkTable::build_with_policy(&m, None, OHOS_SPECIFIER_POLICY);
        let model = OhosAnalysisModel::new();
        let surface = model.extract_bridge_surface(&m, &links);
        assert_eq!(surface.unresolved_emit_sites, 2);
        assert_eq!(surface.event_emits.len(), 2);

        assert_eq!(surface.event_emits[0].func, fid);
        assert_eq!(surface.event_emits[0].event_name.as_deref(), Some("onPush"));
        assert_eq!(surface.event_emits[0].event_sym, m.sym.get("onPush"));
        assert_eq!(
            surface.event_emits[0].payload,
            BridgeEventPayload::Direct(payload)
        );
        assert!(surface.event_emits[0].from_host);

        assert_eq!(surface.event_emits[1].func, fid);
        assert_eq!(surface.event_emits[1].event_name.as_deref(), Some("onAuth"));
        assert_eq!(surface.event_emits[1].event_sym, m.sym.get("onAuth"));
        assert_eq!(
            surface.event_emits[1].payload,
            BridgeEventPayload::ArrayElement {
                array: arr,
                index: 1,
                direct_elem: Some(payload),
            }
        );
        assert!(surface.event_emits[1].from_host);
        assert_eq!(model.canary_policy(), OhosChannels::CANARY_POLICY);
    }

    #[test]
    fn prototype_method_extraction_excludes_generator_objects_and_retains_closures() {
        let mut m = Module::new();
        let g = m.sym.intern("_GLOBAL");
        m.classes.push(ClassData::new(g, g));
        let cid = ClassId::new(0);

        let (ctor_tm, b_ctor, _) =
            add_fn(&mut m, cid, "GenBridgeModule", FunctionKind::Constructor, 3);
        emit_void(&mut m, b_ctor, Op::Return { value: None });

        let (m_gen, b_gen, _) = add_fn(&mut m, cid, "genBody", FunctionKind::Generator, 3);
        emit_void(&mut m, b_gen, Op::Return { value: None });

        let (m_agen, b_agen, _) =
            add_fn(&mut m, cid, "asyncGenBody", FunctionKind::AsyncGenerator, 3);
        emit_void(&mut m, b_agen, Op::Return { value: None });

        let (m_run, b_run, _) = add_fn(&mut m, cid, "runBody", FunctionKind::Function, 3);
        emit_void(&mut m, b_run, Op::Return { value: None });

        let (m_def, b_def, _) = add_fn(&mut m, cid, "defBody", FunctionKind::Function, 3);
        emit_void(&mut m, b_def, Op::Return { value: None });

        let (_, b_main, _) = add_fn(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
        let s_tb = m.sym.intern("UITurboModule");
        let tb_base = emit_val(
            &mut m,
            b_main,
            Op::TryGetGlobal {
                name: s_tb,
                default: None,
            },
        );
        let c_ns = m.consts.push(Const::Int32(0));
        let members = m.consts.push_array(vec![c_ns]);
        let cls_val = emit_val(
            &mut m,
            b_main,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: ctor_tm,
                heritage: Some(tb_base),
                members,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );
        let s_proto = m.sym.intern("prototype");
        let proto = emit_val(
            &mut m,
            b_main,
            Op::LoadProp {
                object: cls_val,
                name: s_proto,
            },
        );

        // Storing `CreateGenerator` / `CreateAsyncGenerator` objects onto `Ctor.prototype.*`
        // (including through `Mov` or `DefineMethod`) must NOT register generator functions
        // as callable prototype methods.
        let df_gen = emit_val(
            &mut m,
            b_main,
            Op::DefineFunc {
                body: m_gen,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
        );
        let cl_gen = emit_val(&mut m, b_main, Op::AllocClosure { func: df_gen });
        let gen_obj = emit_val(&mut m, b_main, Op::CreateGenerator { func: cl_gen });
        let gen_mov = emit_val(&mut m, b_main, Op::Mov { src: gen_obj });
        let s_gen = m.sym.intern("gen");
        emit_void(
            &mut m,
            b_main,
            Op::StoreProp {
                object: proto,
                name: s_gen,
                value: gen_mov,
            },
        );

        let df_agen = emit_val(
            &mut m,
            b_main,
            Op::DefineFunc {
                body: m_agen,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
        );
        let cl_agen = emit_val(&mut m, b_main, Op::AllocClosure { func: df_agen });
        let agen_obj = emit_val(&mut m, b_main, Op::CreateAsyncGenerator { func: cl_agen });
        let s_agen = m.sym.intern("asyncGen");
        emit_void(
            &mut m,
            b_main,
            Op::StoreProp {
                object: proto,
                name: s_agen,
                value: agen_obj,
            },
        );
        let s_def_agen = m.sym.intern("defAsyncGen");
        let _ = emit_val(
            &mut m,
            b_main,
            Op::DefineMethod {
                object: proto,
                name: s_def_agen,
                func: agen_obj,
                length: 0,
            },
        );

        // Normal `AllocClosure` and `DefineMethod` closures on `Ctor.prototype.*` must be retained.
        let df_run = emit_val(
            &mut m,
            b_main,
            Op::DefineFunc {
                body: m_run,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
        );
        let cl_run = emit_val(&mut m, b_main, Op::AllocClosure { func: df_run });
        let cl_run_mov = emit_val(&mut m, b_main, Op::Mov { src: cl_run });
        let s_run = m.sym.intern("run");
        emit_void(
            &mut m,
            b_main,
            Op::StoreProp {
                object: proto,
                name: s_run,
                value: cl_run_mov,
            },
        );

        let df_def = emit_val(
            &mut m,
            b_main,
            Op::DefineFunc {
                body: m_def,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
        );
        let cl_def = emit_val(&mut m, b_main, Op::AllocClosure { func: df_def });
        let s_def_run = m.sym.intern("defRun");
        let _ = emit_val(
            &mut m,
            b_main,
            Op::DefineMethod {
                object: proto,
                name: s_def_run,
                func: cl_def,
                length: 0,
            },
        );
        emit_void(&mut m, b_main, Op::Return { value: None });

        assert!(verify_module(&m).is_ok());

        let surface = extract_ohos_bridge_surface(&m);
        assert_eq!(surface.module_exports.len(), 1);
        let exp = &surface.module_exports[0];
        assert!(!exp.methods.contains_key("gen"));
        assert!(!exp.methods.contains_key("asyncGen"));
        assert!(!exp.methods.contains_key("defAsyncGen"));
        assert_eq!(exp.methods.get("run"), Some(&vec![m_run]));
        assert_eq!(exp.methods.get("defRun"), Some(&vec![m_def]));
    }
}
