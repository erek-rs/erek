//! OpenHarmony / HarmonyOS NEXT / ArkUI taint platform model, name rules,
//! reactive state/storage taint index, and curated source/sink/summary preset.

mod hierarchy;
mod lazy_datasource;
pub mod names;
mod ohos_sdk;
pub mod preset;
mod reactive_index;
mod reactive_props;
mod sdk_catalog;
mod storage;
mod view;

use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::Arc;

use erek_analysis::bridge::{AnalysisPlatform, BridgeSurface};
use erek_analysis::callgraph::{
    ChannelCanaryPolicy, ChannelDomain, ChannelRegistry, ReactiveModelIndex,
};
use erek_analysis::dataflow::StaticLexEnvIndex;
use erek_analysis::lifecycle::EntryPlan;
use erek_analysis::module_link::{ModuleLinkTable, SpecifierPolicy, SpecifierPolicyChain};
use erek_ir::{FuncId, InstId, Module};
use erek_taint::platform::{
    PlatformNameRules, ReactiveTaintBuildCtx, ReactiveTaintViewCtx, TaintPlatformModel,
};
use erek_taint::reactive::ReactiveTaintIndex;
use erek_taint::summary::{Summary, SummaryRule};

use crate::bridge::OhosAnalysisModel;
use crate::reactive::{OhosChannelDomains, default_v2_storage_domain};
pub use names::{
    OhosBridgeHostNameRules, OhosNameRules, canonicalize_kit_callee, kit_canonical_alias,
    normalize_sdk_specifier, sdk_factory_callback_payload_formal, sdk_factory_return_type,
    sdk_property_return_type,
};
pub use preset::{
    OHOS_PRESET_VERSION, apply_ohos_preset, attach_ohos_model, ohos_bridge_host_platform_model,
    ohos_platform_model, ohos_preset, ohos_sinks, ohos_sources, ohos_summaries,
};

static OHOS_NAME_RULES: OhosNameRules = OhosNameRules;
static OHOS_BRIDGE_HOST_NAME_RULES: OhosBridgeHostNameRules = OhosBridgeHostNameRules;

/// Pluggable OpenHarmony / HarmonyOS NEXT / ArkUI [`TaintPlatformModel`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OhosPlatformModel {
    analysis: OhosAnalysisModel,
}

impl OhosPlatformModel {
    /// Create a standalone OpenHarmony [`OhosPlatformModel`] (`bridge_host = false`)
    /// using [`OhosNameRules`] and [`OhosChannelDomains::DEFAULT`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            analysis: OhosAnalysisModel::new(),
        }
    }

    /// Create a hybrid cross-VM host [`OhosPlatformModel`] (`bridge_host = true`)
    /// using [`OhosBridgeHostNameRules`] and [`OhosChannelDomains::DEFAULT`].
    #[must_use]
    pub const fn bridge_host() -> Self {
        Self {
            analysis: OhosAnalysisModel::bridge_host(),
        }
    }

    /// Return a copy of `self` rebound to `channels`, preserving `bridge_host`.
    #[must_use]
    pub const fn with_channels(mut self, channels: OhosChannelDomains) -> Self {
        self.analysis = self.analysis.with_channels(channels);
        self
    }

    /// Return a copy of `self` rebound to `channels` and an explicit V2 storage [`ChannelDomain`].
    #[must_use]
    pub(crate) const fn with_channels_and_v2(
        mut self,
        channels: OhosChannelDomains,
        v2_storage: ChannelDomain,
    ) -> Self {
        self.analysis = self.analysis.with_channels_and_v2(channels, v2_storage);
        self
    }

    /// Bound [`OhosChannelDomains`] (`AppStorage` and `LocalStorage`) of this model.
    #[must_use]
    pub const fn channels(&self) -> OhosChannelDomains {
        self.analysis.channels()
    }

    /// Bound [`ChannelDomain`] for ArkUI V2 `AppStorageV2` / `PersistenceV2`.
    #[must_use]
    #[allow(
        dead_code,
        reason = "paired crate-internal accessor mirroring OhosAnalysisModel::v2_storage_channel"
    )]
    pub(crate) const fn v2_storage_channel(&self) -> ChannelDomain {
        self.analysis.v2_storage_channel()
    }

    /// Whether hybrid RNOH `TurboModule` host-context rules are enabled.
    #[must_use]
    pub const fn is_bridge_host(&self) -> bool {
        self.analysis.is_bridge_host()
    }

    /// Borrow the underlying [`OhosAnalysisModel`].
    #[must_use]
    pub const fn analysis_model(&self) -> &OhosAnalysisModel {
        &self.analysis
    }
}

impl AnalysisPlatform for OhosPlatformModel {
    fn specifier_policy(&self) -> SpecifierPolicy {
        self.analysis.specifier_policy()
    }

    fn specifier_policy_chain(&self) -> SpecifierPolicyChain {
        self.analysis.specifier_policy_chain()
    }

    fn needs_prepare_module(&self, module: &Module) -> bool {
        self.analysis.needs_prepare_module(module)
    }

    fn prepare_module(&self, module: &mut Module) {
        self.analysis.prepare_module(module);
    }

    fn prepare_module_cow(
        &self,
        module: &mut std::borrow::Cow<'_, Module>,
        ctx: &mut erek_analysis::bridge::PrepareCtx,
    ) -> erek_analysis::bridge::PrepareStatus {
        self.analysis.prepare_module_cow(module, ctx)
    }

    fn plan_entry(
        &self,
        module: &Module,
        links: &ModuleLinkTable,
        manifest_json: Option<&str>,
    ) -> EntryPlan {
        self.analysis.plan_entry(module, links, manifest_json)
    }

    fn plan_entry_with_ctx(
        &self,
        module: &Module,
        ctx: &mut erek_analysis::bridge::PrepareCtx,
        manifest_json: Option<&str>,
    ) -> EntryPlan {
        self.analysis
            .plan_entry_with_ctx(module, ctx, manifest_json)
    }

    fn build_reactive_model(&self, module: &Module, links: &ModuleLinkTable) -> ReactiveModelIndex {
        self.analysis.build_reactive_model(module, links)
    }

    fn build_reactive_model_with_ctx(
        &self,
        module: &Module,
        ctx: &mut erek_analysis::bridge::PrepareCtx,
    ) -> ReactiveModelIndex {
        self.analysis.build_reactive_model_with_ctx(module, ctx)
    }

    fn canary_policy(&self) -> ChannelCanaryPolicy {
        self.analysis.canary_policy()
    }

    fn extract_bridge_surface_in_range(
        &self,
        module: &Module,
        links: &ModuleLinkTable,
        func_range: Range<usize>,
    ) -> BridgeSurface {
        self.analysis
            .extract_bridge_surface_in_range(module, links, func_range)
    }

    fn extract_bridge_surface(&self, module: &Module, links: &ModuleLinkTable) -> BridgeSurface {
        self.analysis.extract_bridge_surface(module, links)
    }
}

impl TaintPlatformModel for OhosPlatformModel {
    fn name_rules(&self) -> &dyn PlatformNameRules {
        if self.analysis.is_bridge_host() {
            &OHOS_BRIDGE_HOST_NAME_RULES
        } else {
            &OHOS_NAME_RULES
        }
    }

    fn bind_channels(&self, registry: &mut ChannelRegistry) -> Option<Arc<dyn TaintPlatformModel>> {
        let mut next = registry.clone();
        let ch = OhosChannelDomains::allocate(&mut next)?;
        let v2_dom = default_v2_storage_domain(ch);
        if next.len() >= ChannelDomain::MAX_DOMAINS || next.name_of(v2_dom).is_some() {
            return None;
        }
        *registry = next;
        Some(Arc::new(self.with_channels_and_v2(ch, v2_dom)) as Arc<dyn TaintPlatformModel>)
    }

    fn is_stateless_for_session_cache(&self) -> bool {
        true
    }

    fn build_reactive_model_with_lex_env(
        &self,
        module: &Module,
        links: &ModuleLinkTable,
        lex_env: &StaticLexEnvIndex,
    ) -> ReactiveModelIndex {
        self.analysis
            .build_reactive_model_with_lex_env(module, links, lex_env)
    }

    fn build_reactive_model_for_taint(
        &self,
        module: &Module,
        ctx: &mut erek_analysis::bridge::PrepareCtx,
    ) -> ReactiveModelIndex {
        self.build_reactive_model_with_ctx(module, ctx)
    }

    fn framework_summaries(&self) -> Vec<SummaryRule> {
        Vec::new()
    }

    fn lookup_framework_summary(&self, name: &str, argc: usize) -> Option<&Summary> {
        sdk_catalog::catalog().lookup(name, argc)
    }

    fn has_any_framework_summary(&self, name: &str) -> bool {
        sdk_catalog::catalog().has_any(name)
    }

    fn has_framework_callback_leaf(&self, leaf: &str) -> bool {
        sdk_catalog::has_callback_leaf(leaf)
    }

    fn build_reactive_taint(&self, ctx: &ReactiveTaintBuildCtx<'_>) -> ReactiveTaintIndex {
        reactive_index::build_ohos_reactive_taint(
            ctx,
            self.analysis.channels(),
            self.analysis.v2_storage_channel(),
        )
    }

    fn populate_reactive_view_edges(
        &self,
        ctx: &ReactiveTaintViewCtx<'_, '_>,
        index: &mut ReactiveTaintIndex,
        gap_edges: &mut BTreeMap<InstId, Vec<FuncId>>,
    ) {
        view::populate_ohos_view_edges(ctx, index, gap_edges);
        crate::interop::populate_unlowered_static_interop_gap_edges(
            ctx.module(),
            ctx.links(),
            gap_edges,
        );
    }
}

#[cfg(test)]
mod tests {
    use std::borrow::Cow;
    use std::sync::Arc;

    use erek_analysis::bridge::{PrepareCtx, PrepareStatus};
    use erek_ir::consts::{Const, LitMethodKind};
    use erek_ir::function::{Block, FunctionData, Inst, Value};
    use erek_ir::id::{BlockId, ClassId, FuncId, InstId, ValueId};
    use erek_ir::module::{ClassData, Dialect, FuncRole, FunctionKind, Modifiers, Module};
    use erek_ir::op::{CallKind, DefineClassData, EnvBase, Op};
    use erek_ir::ty::Ty;
    use erek_ir::{ValueDef, verify_module};
    use erek_taint::{
        PreparedModule, SinkSpec, SourceSpec, TaintConfig, run_taint_prepared,
        try_run_taint_prepared,
    };

    use super::*;
    use crate::reactive::arkui_v2::{
        ArkUiV2Scan, OHOS_V2_STORE_SEED_GLOBAL, reset_scan_arkui_v2_count, scan_arkui_v2_count,
    };

    fn add_js_fn(
        m: &mut Module,
        cid: ClassId,
        name: &str,
        kind: FunctionKind,
        params: u16,
    ) -> (FuncId, BlockId) {
        let sym = m.sym.intern(name);
        let fid = FuncId::new(m.functions.len() as u32);
        let mut fd = FunctionData::new(cid, sym, kind);
        fd.modifiers = Modifiers::PUBLIC.union(Modifiers::STATIC);
        if name == "func_main_0" {
            fd.role = FuncRole::ModuleInit;
        }
        let bid = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        fd.blocks.push(bid);
        for idx in 0..params {
            let vid = ValueId::new(m.values.len() as u32);
            m.values.push(Value {
                def: ValueDef::Param(idx),
                ty: Ty::Any,
            });
            fd.params.push(vid);
        }
        m.functions.push(fd);
        m.classes[cid.index()].methods.push(fid);
        (fid, bid)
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

    fn emit_void(m: &mut Module, b: BlockId, op: Op) {
        let iid = InstId::new(m.insts.len() as u32);
        m.insts.push(Inst {
            op,
            result: None,
            block: b,
            loc: None,
        });
        m.blocks[b.index()].insts.push(iid);
    }

    fn load_str(m: &mut Module, b: BlockId, s: &str) -> ValueId {
        let sym = m.sym.intern(s);
        let cid = m.consts.push(Const::String(sym));
        emit_val(m, b, Op::LoadConst(cid))
    }

    fn alloc_closure(m: &mut Module, b: BlockId, body: FuncId) -> ValueId {
        let df = emit_val(
            m,
            b,
            Op::DefineFunc {
                body,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
        );
        emit_val(m, b, Op::AllocClosure { func: df })
    }

    #[test]
    fn prepared_module_shared_runs_single_arkui_v2_scan_and_zero_clone_cow() {
        let mut m = Module::new();
        let g = m.sym.intern("_GLOBAL");
        m.classes.push(ClassData::new(g, g));
        let cid = ClassId::new(0);

        // Intern `"Monitor"` without any unlowered `@Monitor` method or `AppStorageV2.connect`
        // so `prepare_module_cow` runs `ensure_arkui_v2_scan` and returns `PrepareStatus::Unchanged`,
        // caching `Arc<ArkUiV2Scan>` across all remaining preparation and taint phases.
        let _ = m.sym.intern("Monitor");

        let s_proto = m.sym.intern("prototype");
        let s_src = m.sym.intern("secret_source");
        let s_sink = m.sym.intern("sink_leak");
        let s_shared_msg = m.sym.intern("sharedMsg");
        let s_consumed_msg = m.sym.intern("consumedMsg");
        let s_appear = m.sym.intern("aboutToAppear");
        let s_build = m.sym.intern("build");
        let s_init_render = m.sym.intern("initialRender");
        let s_obs_comp = m.sym.intern("observeComponentCreation2");

        // `@Component` `ProviderCard` writing `this.sharedMsg = secret_source()` via `@Provider("ctxKey")`.
        let (ctor_prov, b_cp) =
            add_js_fn(&mut m, cid, "ProviderCard", FunctionKind::Constructor, 3);
        emit_void(&mut m, b_cp, Op::Return { value: None });

        let (f_appear, b_ap) = add_js_fn(&mut m, cid, "aboutToAppear", FunctionKind::Function, 3);
        let p_ap_this = m.functions[f_appear.index()].params[2];
        let src_fn = emit_val(
            &mut m,
            b_ap,
            Op::TryGetGlobal {
                name: s_src,
                default: None,
            },
        );
        let secret_v = emit_val(
            &mut m,
            b_ap,
            Op::Call {
                callee: src_fn,
                this: None,
                args: Vec::new(),
                kind: CallKind::Direct,
            },
        );
        emit_void(
            &mut m,
            b_ap,
            Op::StoreProp {
                object: p_ap_this,
                name: s_shared_msg,
                value: secret_v,
            },
        );
        emit_void(&mut m, b_ap, Op::Return { value: None });

        let (f_prov_build, b_pb) = add_js_fn(&mut m, cid, "buildProv", FunctionKind::Function, 3);
        emit_void(&mut m, b_pb, Op::Return { value: None });

        // `@Component` `ConsumerCard` reading `this.consumedMsg` via `@Consumer("ctxKey")` into `sink_leak`.
        let (ctor_cons, b_cc) =
            add_js_fn(&mut m, cid, "ConsumerCard", FunctionKind::Constructor, 3);
        emit_void(&mut m, b_cc, Op::Return { value: None });

        let (f_render_cb, b_rcb) = add_js_fn(&mut m, cid, "renderCb", FunctionKind::Function, 4);
        emit_void(&mut m, b_rcb, Op::Return { value: None });

        let (f_cons_ir, b_cir) = add_js_fn(&mut m, cid, "initialRender", FunctionKind::Function, 3);
        let p_cir_this = m.functions[f_cons_ir.index()].params[2];
        let obs_fn = emit_val(
            &mut m,
            b_cir,
            Op::LoadProp {
                object: p_cir_this,
                name: s_obs_comp,
            },
        );
        let render_cl = alloc_closure(&mut m, b_cir, f_render_cb);
        let _ = emit_val(
            &mut m,
            b_cir,
            Op::Call {
                callee: obs_fn,
                this: Some(p_cir_this),
                args: vec![render_cl],
                kind: CallKind::Direct,
            },
        );
        emit_void(&mut m, b_cir, Op::Return { value: None });

        let (f_cons_build, b_cb) = add_js_fn(&mut m, cid, "build", FunctionKind::Function, 3);
        let p_cb_this = m.functions[f_cons_build.index()].params[2];
        let consumed_v = emit_val(
            &mut m,
            b_cb,
            Op::LoadProp {
                object: p_cb_this,
                name: s_consumed_msg,
            },
        );
        let sink_fn = emit_val(
            &mut m,
            b_cb,
            Op::TryGetGlobal {
                name: s_sink,
                default: None,
            },
        );
        let _ = emit_val(
            &mut m,
            b_cb,
            Op::Call {
                callee: sink_fn,
                this: None,
                args: vec![consumed_v],
                kind: CallKind::Direct,
            },
        );
        emit_void(&mut m, b_cb, Op::Return { value: None });

        let (_, b_main) = add_js_fn(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
        let c_aff0 = m.consts.push(Const::MethodAffiliate(0));
        let c_ns2 = m.consts.push(Const::Int32(2));

        let c_k_ap = m.consts.push(Const::String(s_appear));
        let c_m_ap = m.consts.push(Const::MethodRef {
            func: f_appear,
            kind: LitMethodKind::Method,
        });
        let c_k_build = m.consts.push(Const::String(s_build));
        let c_m_pb = m.consts.push(Const::MethodRef {
            func: f_prov_build,
            kind: LitMethodKind::Method,
        });
        let prov_members = m.consts.push_array(vec![
            c_k_ap, c_m_ap, c_aff0, c_k_build, c_m_pb, c_aff0, c_ns2,
        ]);
        let cls_prov = emit_val(
            &mut m,
            b_main,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: ctor_prov,
                heritage: None,
                members: prov_members,
                member_attrs: Vec::new(),
                count: 2,
            })),
        );

        let c_k_ir = m.consts.push(Const::String(s_init_render));
        let c_m_cir = m.consts.push(Const::MethodRef {
            func: f_cons_ir,
            kind: LitMethodKind::Method,
        });
        let c_m_cb = m.consts.push(Const::MethodRef {
            func: f_cons_build,
            kind: LitMethodKind::Method,
        });
        let cons_members = m.consts.push_array(vec![
            c_k_ir, c_m_cir, c_aff0, c_k_build, c_m_cb, c_aff0, c_ns2,
        ]);
        let cls_cons = emit_val(
            &mut m,
            b_main,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: ctor_cons,
                heritage: None,
                members: cons_members,
                member_attrs: Vec::new(),
                count: 2,
            })),
        );

        let s_comp = m.sym.intern("Component");
        let comp_fn = emit_val(
            &mut m,
            b_main,
            Op::TryGetGlobal {
                name: s_comp,
                default: None,
            },
        );
        let _ = emit_val(
            &mut m,
            b_main,
            Op::Call {
                callee: comp_fn,
                this: None,
                args: vec![cls_prov],
                kind: CallKind::Direct,
            },
        );
        let _ = emit_val(
            &mut m,
            b_main,
            Op::Call {
                callee: comp_fn,
                this: None,
                args: vec![cls_cons],
                kind: CallKind::Direct,
            },
        );

        let proto_prov = emit_val(
            &mut m,
            b_main,
            Op::LoadProp {
                object: cls_prov,
                name: s_proto,
            },
        );
        let s_provider = m.sym.intern("Provider");
        let prov_fn = emit_val(
            &mut m,
            b_main,
            Op::TryGetGlobal {
                name: s_provider,
                default: None,
            },
        );
        let k_ctx1 = load_str(&mut m, b_main, "ctxKey");
        let prov_dec = emit_val(
            &mut m,
            b_main,
            Op::Call {
                callee: prov_fn,
                this: None,
                args: vec![k_ctx1],
                kind: CallKind::Direct,
            },
        );
        let k_shared_prop = load_str(&mut m, b_main, "sharedMsg");
        let _ = emit_val(
            &mut m,
            b_main,
            Op::Call {
                callee: prov_dec,
                this: None,
                args: vec![proto_prov, k_shared_prop],
                kind: CallKind::Direct,
            },
        );

        let proto_cons = emit_val(
            &mut m,
            b_main,
            Op::LoadProp {
                object: cls_cons,
                name: s_proto,
            },
        );
        let s_consumer = m.sym.intern("Consumer");
        let cons_fn = emit_val(
            &mut m,
            b_main,
            Op::TryGetGlobal {
                name: s_consumer,
                default: None,
            },
        );
        let k_ctx2 = load_str(&mut m, b_main, "ctxKey");
        let cons_dec = emit_val(
            &mut m,
            b_main,
            Op::Call {
                callee: cons_fn,
                this: None,
                args: vec![k_ctx2],
                kind: CallKind::Direct,
            },
        );
        let k_cons_prop = load_str(&mut m, b_main, "consumedMsg");
        let _ = emit_val(
            &mut m,
            b_main,
            Op::Call {
                callee: cons_dec,
                this: None,
                args: vec![proto_cons, k_cons_prop],
                kind: CallKind::Direct,
            },
        );

        // Also invoke `aboutToAppear` and `build` in `func_main_0` so `lifecycle_harness == false`
        // exercises the full IFDS reactive propagation path without cloning `ir`.
        let prov_inst = emit_val(
            &mut m,
            b_main,
            Op::Call {
                callee: cls_prov,
                this: None,
                args: Vec::new(),
                kind: CallKind::New,
            },
        );
        let ap_m = emit_val(
            &mut m,
            b_main,
            Op::LoadProp {
                object: prov_inst,
                name: s_appear,
            },
        );
        let _ = emit_val(
            &mut m,
            b_main,
            Op::Call {
                callee: ap_m,
                this: Some(prov_inst),
                args: Vec::new(),
                kind: CallKind::Direct,
            },
        );
        let cons_inst = emit_val(
            &mut m,
            b_main,
            Op::Call {
                callee: cls_cons,
                this: None,
                args: Vec::new(),
                kind: CallKind::New,
            },
        );
        let build_m = emit_val(
            &mut m,
            b_main,
            Op::LoadProp {
                object: cons_inst,
                name: s_build,
            },
        );
        let _ = emit_val(
            &mut m,
            b_main,
            Op::Call {
                callee: build_m,
                this: Some(cons_inst),
                args: Vec::new(),
                kind: CallKind::Direct,
            },
        );
        emit_void(&mut m, b_main, Op::Return { value: None });

        assert!(verify_module(&m).is_ok());
        let ir = Arc::new(m);

        // 1) Full 5-phase lifecycle-harness pipeline (`prepare_module_cow` ->
        //    `plan_entry_with_ctx` -> `EntryPlan::append` + `extend_tail_appended` ->
        //    `build_reactive_model_with_ctx` -> `build_reactive_taint` ->
        //    `populate_reactive_view_edges`) runs `scan_arkui_v2` EXACTLY ONCE.
        let mut cfg = TaintConfig {
            sources: vec![SourceSpec::CallReturn {
                name: "secret_source".to_owned(),
            }],
            sinks: vec![SinkSpec::Call {
                name: "sink_leak".to_owned(),
            }],
            lifecycle_harness: true,
            builtin_summaries: false,
            ..TaintConfig::default()
        };
        attach_ohos_model(&mut cfg);

        assert!(OhosPlatformModel::new().is_stateless_for_session_cache());
        assert!(OhosPlatformModel::bridge_host().is_stateless_for_session_cache());

        reset_scan_arkui_v2_count();
        let prep_harness = PreparedModule::shared(Arc::clone(&ir), &cfg);
        assert!(prep_harness.harness().and_then(|h| h.func).is_some());
        assert!(prep_harness.facts().platform_ext::<ArkUiV2Scan>().is_some());
        assert_eq!(
            scan_arkui_v2_count(),
            1,
            "PreparedModule::shared across prepare + plan_entry + tail harness + build_reactive_model_for_taint must scan once"
        );
        let rep_harness = try_run_taint_prepared(&prep_harness, &cfg)
            .expect("uncancelled try_run_taint_prepared must succeed")
            .into_value();
        assert_eq!(
            scan_arkui_v2_count(),
            1,
            "try_run_taint_prepared must reuse frozen ModuleFacts ArkUiV2Scan across build_reactive_taint and populate_reactive_view_edges"
        );
        assert!(
            rep_harness
                .hits
                .iter()
                .any(|h| h.sink.contains("sink_leak")),
            "expected @Provider -> @Consumer taint flow"
        );

        // 2) With `lifecycle_harness == false`, `PreparedModule::shared` performs zero
        //    `Module::clone()` (`is_shared_unmutated() == true`) and `scan_arkui_v2` runs once.
        let mut cfg_no_harness = cfg;
        cfg_no_harness.lifecycle_harness = false;
        reset_scan_arkui_v2_count();
        let prep_shared = PreparedModule::shared(Arc::clone(&ir), &cfg_no_harness);
        assert!(
            prep_shared.is_shared_unmutated(),
            "unmutated ArkUI module with lifecycle_harness=false must stay zero-clone shared"
        );
        assert!(std::ptr::eq(prep_shared.module(), Arc::as_ptr(&ir)));
        let rep_shared = run_taint_prepared(&prep_shared, &cfg_no_harness);
        assert_eq!(scan_arkui_v2_count(), 1);
        assert!(rep_shared.hits.iter().any(|h| h.sink.contains("sink_leak")));
    }

    #[test]
    fn prepared_module_shared_mutating_v2_invalidates_once_and_matches_owned_parity() {
        let mut m = Module::new();
        let g = m.sym.intern("_GLOBAL");
        m.classes.push(ClassData::new(g, g));
        let cid = ClassId::new(0);

        let s_proto = m.sym.intern("prototype");
        let s_token = m.sym.intern("token");
        let s_on_token = m.sym.intern("onToken");
        let s_value = m.sym.intern("value");
        let s_now = m.sym.intern("now");
        let s_src = m.sym.intern("secret_source");
        let s_sink_mon = m.sym.intern("sink_monitor");
        let s_sink_store = m.sym.intern("sink_store");
        let s_asv2 = m.sym.intern("AppStorageV2");
        let s_connect = m.sym.intern("connect");
        let s_build = m.sym.intern("build");

        // `@ObservedV2` `AuthStore` with `@Monitor("token") onToken(mon)`.
        let (ctor_store, b_cs) = add_js_fn(&mut m, cid, "AuthStore", FunctionKind::Constructor, 3);
        let p_cs_this = m.functions[ctor_store.index()].params[2];
        let v_empty = load_str(&mut m, b_cs, "");
        emit_void(
            &mut m,
            b_cs,
            Op::StoreProp {
                object: p_cs_this,
                name: s_token,
                value: v_empty,
            },
        );
        emit_void(&mut m, b_cs, Op::Return { value: None });

        let (f_on_tok, b_ot) = add_js_fn(&mut m, cid, "onToken", FunctionKind::Function, 4);
        let p_mon = m.functions[f_on_tok.index()].params[3];
        let val_m = emit_val(
            &mut m,
            b_ot,
            Op::LoadProp {
                object: p_mon,
                name: s_value,
            },
        );
        let mv = emit_val(
            &mut m,
            b_ot,
            Op::Call {
                callee: val_m,
                this: Some(p_mon),
                args: Vec::new(),
                kind: CallKind::Direct,
            },
        );
        let now_v = emit_val(
            &mut m,
            b_ot,
            Op::LoadProp {
                object: mv,
                name: s_now,
            },
        );
        let sink_mon_fn = emit_val(
            &mut m,
            b_ot,
            Op::TryGetGlobal {
                name: s_sink_mon,
                default: None,
            },
        );
        let _ = emit_val(
            &mut m,
            b_ot,
            Op::Call {
                callee: sink_mon_fn,
                this: None,
                args: vec![now_v],
                kind: CallKind::Direct,
            },
        );
        emit_void(&mut m, b_ot, Op::Return { value: None });

        // `@ComponentV2` `ReaderPage` connecting `AppStorageV2.connect(AuthStore, "auth")` in `build()`.
        let (ctor_page, b_cp) = add_js_fn(&mut m, cid, "ReaderPage", FunctionKind::Constructor, 3);
        emit_void(&mut m, b_cp, Op::Return { value: None });

        let (f_page_build, b_pb) = add_js_fn(&mut m, cid, "build", FunctionKind::Function, 3);
        let asv2_pb = emit_val(
            &mut m,
            b_pb,
            Op::TryGetGlobal {
                name: s_asv2,
                default: None,
            },
        );
        let conn_pb = emit_val(
            &mut m,
            b_pb,
            Op::LoadProp {
                object: asv2_pb,
                name: s_connect,
            },
        );
        let s_store_glob = m.sym.intern("AuthStoreGlobal");
        let cls_from_glob = emit_val(
            &mut m,
            b_pb,
            Op::TryGetGlobal {
                name: s_store_glob,
                default: None,
            },
        );
        let k_auth_pb = load_str(&mut m, b_pb, "auth");
        let store_pb = emit_val(
            &mut m,
            b_pb,
            Op::Call {
                callee: conn_pb,
                this: Some(asv2_pb),
                args: vec![cls_from_glob, k_auth_pb],
                kind: CallKind::Direct,
            },
        );
        let tok_pb = emit_val(
            &mut m,
            b_pb,
            Op::LoadProp {
                object: store_pb,
                name: s_token,
            },
        );
        let sink_store_fn = emit_val(
            &mut m,
            b_pb,
            Op::TryGetGlobal {
                name: s_sink_store,
                default: None,
            },
        );
        let _ = emit_val(
            &mut m,
            b_pb,
            Op::Call {
                callee: sink_store_fn,
                this: None,
                args: vec![tok_pb],
                kind: CallKind::Direct,
            },
        );
        emit_void(&mut m, b_pb, Op::Return { value: None });

        // `func_main_0`: define classes, apply `@ObservedV2` + `@Monitor("token")` + `@ComponentV2`,
        // connect `AppStorageV2`, and write `store.token = secret_source()`.
        let (_, b_main) = add_js_fn(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
        let c_ns0 = m.consts.push(Const::Int32(0));
        let empty_members = m.consts.push_array(vec![c_ns0]);
        let cls_store = emit_val(
            &mut m,
            b_main,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: ctor_store,
                heritage: None,
                members: empty_members,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );
        emit_void(
            &mut m,
            b_main,
            Op::StoreGlobal {
                name: s_store_glob,
                value: cls_store,
            },
        );
        let s_obs_v2 = m.sym.intern("ObservedV2");
        let obs_v2_fn = emit_val(
            &mut m,
            b_main,
            Op::TryGetGlobal {
                name: s_obs_v2,
                default: None,
            },
        );
        let _ = emit_val(
            &mut m,
            b_main,
            Op::Call {
                callee: obs_v2_fn,
                this: None,
                args: vec![cls_store],
                kind: CallKind::Direct,
            },
        );
        let proto_store = emit_val(
            &mut m,
            b_main,
            Op::LoadProp {
                object: cls_store,
                name: s_proto,
            },
        );
        let cl_on_tok = alloc_closure(&mut m, b_main, f_on_tok);
        emit_void(
            &mut m,
            b_main,
            Op::StoreProp {
                object: proto_store,
                name: s_on_token,
                value: cl_on_tok,
            },
        );
        let s_monitor = m.sym.intern("Monitor");
        let mon_fn = emit_val(
            &mut m,
            b_main,
            Op::TryGetGlobal {
                name: s_monitor,
                default: None,
            },
        );
        let k_tok = load_str(&mut m, b_main, "token");
        let mon_dec = emit_val(
            &mut m,
            b_main,
            Op::Call {
                callee: mon_fn,
                this: None,
                args: vec![k_tok],
                kind: CallKind::Direct,
            },
        );
        let k_on_tok = load_str(&mut m, b_main, "onToken");
        let _ = emit_val(
            &mut m,
            b_main,
            Op::Call {
                callee: mon_dec,
                this: None,
                args: vec![proto_store, k_on_tok],
                kind: CallKind::Direct,
            },
        );

        let c_aff0 = m.consts.push(Const::MethodAffiliate(0));
        let c_k_build = m.consts.push(Const::String(s_build));
        let c_m_pb = m.consts.push(Const::MethodRef {
            func: f_page_build,
            kind: LitMethodKind::Method,
        });
        let c_ns1 = m.consts.push(Const::Int32(1));
        let page_members = m.consts.push_array(vec![c_k_build, c_m_pb, c_aff0, c_ns1]);
        let cls_page = emit_val(
            &mut m,
            b_main,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: ctor_page,
                heritage: None,
                members: page_members,
                member_attrs: Vec::new(),
                count: 1,
            })),
        );
        let s_comp_v2 = m.sym.intern("ComponentV2");
        let comp_v2_fn = emit_val(
            &mut m,
            b_main,
            Op::TryGetGlobal {
                name: s_comp_v2,
                default: None,
            },
        );
        let _ = emit_val(
            &mut m,
            b_main,
            Op::Call {
                callee: comp_v2_fn,
                this: None,
                args: vec![cls_page],
                kind: CallKind::Direct,
            },
        );

        let asv2_main = emit_val(
            &mut m,
            b_main,
            Op::TryGetGlobal {
                name: s_asv2,
                default: None,
            },
        );
        let conn_main = emit_val(
            &mut m,
            b_main,
            Op::LoadProp {
                object: asv2_main,
                name: s_connect,
            },
        );
        let k_auth_main = load_str(&mut m, b_main, "auth");
        let store_main = emit_val(
            &mut m,
            b_main,
            Op::Call {
                callee: conn_main,
                this: Some(asv2_main),
                args: vec![cls_store, k_auth_main],
                kind: CallKind::Direct,
            },
        );
        let src_fn = emit_val(
            &mut m,
            b_main,
            Op::TryGetGlobal {
                name: s_src,
                default: None,
            },
        );
        let secret_v = emit_val(
            &mut m,
            b_main,
            Op::Call {
                callee: src_fn,
                this: None,
                args: Vec::new(),
                kind: CallKind::Direct,
            },
        );
        emit_void(
            &mut m,
            b_main,
            Op::StoreProp {
                object: store_main,
                name: s_token,
                value: secret_v,
            },
        );
        emit_void(&mut m, b_main, Op::Return { value: None });

        assert!(verify_module(&m).is_ok());
        let ir = Arc::new(m);

        let mut cfg = TaintConfig {
            sources: vec![SourceSpec::CallReturn {
                name: "secret_source".to_owned(),
            }],
            sinks: vec![
                SinkSpec::Call {
                    name: "sink_monitor".to_owned(),
                },
                SinkSpec::Call {
                    name: "sink_store".to_owned(),
                },
            ],
            lifecycle_harness: true,
            builtin_summaries: false,
            ..TaintConfig::default()
        };
        attach_ohos_model(&mut cfg);

        reset_scan_arkui_v2_count();
        let prep_shared = PreparedModule::shared(Arc::clone(&ir), &cfg);
        assert!(
            !prep_shared.is_shared_unmutated(),
            "V2 lowering must promote PreparedModule::shared on first write"
        );
        assert!(ir.sym.get(OHOS_V2_STORE_SEED_GLOBAL).is_none());
        assert!(
            prep_shared
                .module()
                .sym
                .get(OHOS_V2_STORE_SEED_GLOBAL)
                .is_some()
        );
        assert_eq!(
            scan_arkui_v2_count(),
            2,
            "1 pre-lowering scan evicted on mutation + 1 post-lowering scan shared across plan_entry and build_reactive_model"
        );

        let rep_shared = run_taint_prepared(&prep_shared, &cfg);
        assert_eq!(
            scan_arkui_v2_count(),
            2,
            "post-lowering ArkUiV2Scan in ModuleFacts must be reused across build_reactive_taint and populate_reactive_view_edges"
        );
        assert!(
            rep_shared
                .hits
                .iter()
                .any(|h| h.sink.contains("sink_monitor")),
            "expected lowered @Monitor hit"
        );
        assert!(
            rep_shared
                .hits
                .iter()
                .any(|h| h.sink.contains("sink_store")),
            "expected lowered AppStorageV2.connect hit"
        );

        reset_scan_arkui_v2_count();
        let prep_owned = PreparedModule::owned((*ir).clone(), &cfg);
        let rep_owned = run_taint_prepared(&prep_owned, &cfg);
        assert_eq!(scan_arkui_v2_count(), 2);
        assert_eq!(
            rep_shared.hits, rep_owned.hits,
            "PreparedModule::shared and PreparedModule::owned must emit bit-exact identical taint hits"
        );
    }

    #[test]
    fn prepare_interop_cow_preserves_ctx_and_borrows_when_plan_is_empty() {
        let mut m = Module::new();
        let g = m.sym.intern("_GLOBAL");
        m.classes.push(ClassData::new(g, g));
        let dyn_cid = ClassId::new(0);
        let _ = m.sym.intern("Monitor");

        let (_, b_dyn) = add_js_fn(&mut m, dyn_cid, "func_main_0", FunctionKind::Function, 3);
        let s_panda = m.sym.intern("Panda");
        let panda_g = emit_val(
            &mut m,
            b_dyn,
            Op::TryGetGlobal {
                name: s_panda,
                default: None,
            },
        );
        let s_get_cls = m.sym.intern("getClass");
        let get_cls_fn = emit_val(
            &mut m,
            b_dyn,
            Op::LoadProp {
                object: panda_g,
                name: s_get_cls,
            },
        );
        let k_missing = load_str(&mut m, b_dyn, "Lnonexistent/Missing;");
        let _ = emit_val(
            &mut m,
            b_dyn,
            Op::Call {
                callee: get_cls_fn,
                this: Some(panda_g),
                args: vec![k_missing],
                kind: CallKind::Direct,
            },
        );
        emit_void(&mut m, b_dyn, Op::Return { value: None });

        // Add an internal `Dialect::StaticArkTS` class/method so `needs_prepare_interop_module(&m)`
        // is `true`, while `Panda.getClass("Lnonexistent/Missing;")` produces an empty `InteropPlan`.
        let st_desc = m.sym.intern("Lpkg/ETSGLOBAL;");
        let st_name = m.sym.intern("ETSGLOBAL");
        let st_cid = ClassId::new(m.classes.len() as u32);
        m.classes.push(ClassData::new(st_desc, st_name));
        let st_fn_sym = m.sym.intern("helper");
        let st_fid = FuncId::new(m.functions.len() as u32);
        let mut st_fd = FunctionData::new(st_cid, st_fn_sym, FunctionKind::Function);
        st_fd.dialect = Dialect::StaticArkTS;
        st_fd.modifiers = Modifiers::PUBLIC.union(Modifiers::STATIC);
        let st_bid = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        st_fd.blocks.push(st_bid);
        m.functions.push(st_fd);
        m.classes[st_cid.index()].methods.push(st_fid);
        emit_void(&mut m, st_bid, Op::Return { value: None });

        assert!(crate::interop::needs_prepare_interop_module(&m));

        let model = OhosAnalysisModel::new();
        let mut ctx = PrepareCtx::new(model.specifier_policy_chain());
        let mut cow = Cow::Borrowed(&m);
        reset_scan_arkui_v2_count();
        let status = model.prepare_module_cow(&mut cow, &mut ctx);
        assert_eq!(status, PrepareStatus::Unchanged);
        assert!(matches!(cow, Cow::Borrowed(_)));
        assert!(ctx.platform_ext::<ArkUiV2Scan>().is_some());
        assert_eq!(scan_arkui_v2_count(), 1);
    }

    #[test]
    fn post_harness_const_string_analysis_keeps_ability_lifecycle_storage_key_conservative() {
        let mut m = Module::new();
        let g = m.sym.intern("_GLOBAL");
        m.classes.push(ClassData::new(g, g));
        let cid = ClassId::new(0);

        let s_ui_ability = m.sym.intern("UIAbility");
        let s_app_storage = m.sym.intern("AppStorage");
        let s_set_or_create = m.sym.intern("setOrCreate");
        let s_get = m.sym.intern("get");
        let s_on_create = m.sym.intern("onCreate");
        let s_on_fg = m.sym.intern("onForeground");
        let s_src = m.sym.intern("secret_source");
        let s_sink = m.sym.intern("sink_other_key");

        let (ctor_ab, b_ctor) =
            add_js_fn(&mut m, cid, "EntryAbility", FunctionKind::Constructor, 3);
        emit_void(&mut m, b_ctor, Op::Return { value: None });

        // `onCreate(want, launchParam)`: writes `AppStorage.setOrCreate(want, secret_source())`.
        // Called once directly from `func_main_0` with `"init_const_key"` AND driven by the
        // synthesized OHOS lifecycle harness with unknown runtime `__ohos_want__`.
        let (f_on_create, b_oc) = add_js_fn(&mut m, cid, "onCreate", FunctionKind::Function, 5);
        let p_want = m.functions[f_on_create.index()].params[3];
        let src_fn = emit_val(
            &mut m,
            b_oc,
            Op::TryGetGlobal {
                name: s_src,
                default: None,
            },
        );
        let secret_v = emit_val(
            &mut m,
            b_oc,
            Op::Call {
                callee: src_fn,
                this: None,
                args: Vec::new(),
                kind: CallKind::Direct,
            },
        );
        let as_oc = emit_val(
            &mut m,
            b_oc,
            Op::TryGetGlobal {
                name: s_app_storage,
                default: None,
            },
        );
        let set_fn = emit_val(
            &mut m,
            b_oc,
            Op::LoadProp {
                object: as_oc,
                name: s_set_or_create,
            },
        );
        let _ = emit_val(
            &mut m,
            b_oc,
            Op::Call {
                callee: set_fn,
                this: Some(as_oc),
                args: vec![p_want, secret_v],
                kind: CallKind::Direct,
            },
        );
        emit_void(&mut m, b_oc, Op::Return { value: None });

        // `onForeground()`: reads `AppStorage.get("other_key")` into `sink_other_key`.
        let (f_on_fg, b_fg) = add_js_fn(&mut m, cid, "onForeground", FunctionKind::Function, 3);
        let as_fg = emit_val(
            &mut m,
            b_fg,
            Op::TryGetGlobal {
                name: s_app_storage,
                default: None,
            },
        );
        let get_fn = emit_val(
            &mut m,
            b_fg,
            Op::LoadProp {
                object: as_fg,
                name: s_get,
            },
        );
        let k_other = load_str(&mut m, b_fg, "other_key");
        let got_v = emit_val(
            &mut m,
            b_fg,
            Op::Call {
                callee: get_fn,
                this: Some(as_fg),
                args: vec![k_other],
                kind: CallKind::Direct,
            },
        );
        let sink_fn = emit_val(
            &mut m,
            b_fg,
            Op::TryGetGlobal {
                name: s_sink,
                default: None,
            },
        );
        let _ = emit_val(
            &mut m,
            b_fg,
            Op::Call {
                callee: sink_fn,
                this: None,
                args: vec![got_v],
                kind: CallKind::Direct,
            },
        );
        emit_void(&mut m, b_fg, Op::Return { value: None });

        // `func_main_0`: defines `EntryAbility extends UIAbility` and calls
        // `(new EntryAbility()).onCreate("init_const_key", undefined)`.
        let (_, b_main) = add_js_fn(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
        let base_ab = emit_val(
            &mut m,
            b_main,
            Op::TryGetGlobal {
                name: s_ui_ability,
                default: None,
            },
        );
        let c_aff2 = m.consts.push(Const::MethodAffiliate(2));
        let c_aff0 = m.consts.push(Const::MethodAffiliate(0));
        let c_k_oc = m.consts.push(Const::String(s_on_create));
        let c_m_oc = m.consts.push(Const::MethodRef {
            func: f_on_create,
            kind: LitMethodKind::Method,
        });
        let c_k_fg = m.consts.push(Const::String(s_on_fg));
        let c_m_fg = m.consts.push(Const::MethodRef {
            func: f_on_fg,
            kind: LitMethodKind::Method,
        });
        let c_ns2 = m.consts.push(Const::Int32(2));
        let ab_members = m
            .consts
            .push_array(vec![c_k_oc, c_m_oc, c_aff2, c_k_fg, c_m_fg, c_aff0, c_ns2]);
        let cls_ab = emit_val(
            &mut m,
            b_main,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: ctor_ab,
                heritage: Some(base_ab),
                members: ab_members,
                member_attrs: Vec::new(),
                count: 2,
            })),
        );
        let ab_inst = emit_val(
            &mut m,
            b_main,
            Op::Call {
                callee: cls_ab,
                this: None,
                args: Vec::new(),
                kind: CallKind::New,
            },
        );
        let oc_prop = emit_val(
            &mut m,
            b_main,
            Op::LoadProp {
                object: ab_inst,
                name: s_on_create,
            },
        );
        let k_init = load_str(&mut m, b_main, "init_const_key");
        let c_undef = m.consts.push(Const::Undefined);
        let v_undef = emit_val(&mut m, b_main, Op::LoadConst(c_undef));
        let _ = emit_val(
            &mut m,
            b_main,
            Op::Call {
                callee: oc_prop,
                this: Some(ab_inst),
                args: vec![k_init, v_undef],
                kind: CallKind::Direct,
            },
        );
        emit_void(&mut m, b_main, Op::Return { value: None });

        assert!(verify_module(&m).is_ok());

        let mut cfg = TaintConfig {
            sources: vec![SourceSpec::CallReturn {
                name: "secret_source".to_owned(),
            }],
            sinks: vec![SinkSpec::Call {
                name: "sink_other_key".to_owned(),
            }],
            lifecycle_harness: true,
            builtin_summaries: false,
            ..TaintConfig::default()
        };
        attach_ohos_model(&mut cfg);

        let prep = PreparedModule::shared(Arc::new(m), &cfg);
        assert!(prep.harness().and_then(|h| h.func).is_some());
        let report = try_run_taint_prepared(&prep, &cfg)
            .expect("uncancelled try_run_taint_prepared must succeed")
            .into_value();
        assert!(
            report
                .hits
                .iter()
                .any(|h| h.sink.contains("sink_other_key")),
            "post-harness ConstStringAnalysis must account for synthetic harness __ohos_want__ caller and preserve conservative dynamic-key AppStorage flow"
        );
    }

    #[test]
    fn app_storage_v2_connect_helper_widens_across_ability_harness_and_preserves_cross_key_taint() {
        let mut m = Module::new();
        let g = m.sym.intern("_GLOBAL");
        m.classes.push(ClassData::new(g, g));
        let cid = ClassId::new(0);

        let s_ui_ability = m.sym.intern("UIAbility");
        let s_asv2 = m.sym.intern("AppStorageV2");
        let s_connect = m.sym.intern("connect");
        let s_obs_v2 = m.sym.intern("ObservedV2");
        let s_comp_v2 = m.sym.intern("ComponentV2");
        let s_box_glob = m.sym.intern("BoxModelGlobal");
        let s_helper_glob = m.sym.intern("connectHelperGlobal");
        let s_token = m.sym.intern("token");
        let s_on_create = m.sym.intern("onCreate");
        let s_appear = m.sym.intern("aboutToAppear");
        let s_build = m.sym.intern("build");
        let s_src = m.sym.intern("secret_source");
        let s_sink = m.sym.intern("sink_box_token");

        // `@ObservedV2 class BoxModel { token = ""; }`
        let (ctor_box, b_cbox) = add_js_fn(&mut m, cid, "BoxModel", FunctionKind::Constructor, 3);
        let p_box_this = m.functions[ctor_box.index()].params[2];
        let v_empty = load_str(&mut m, b_cbox, "");
        emit_void(
            &mut m,
            b_cbox,
            Op::StoreProp {
                object: p_box_this,
                name: s_token,
                value: v_empty,
            },
        );
        emit_void(&mut m, b_cbox, Op::Return { value: None });

        // `() => new BoxModel()`
        let (f_creator, b_cr) = add_js_fn(&mut m, cid, "createBox", FunctionKind::Function, 3);
        let box_cls_cr = emit_val(
            &mut m,
            b_cr,
            Op::TryGetGlobal {
                name: s_box_glob,
                default: None,
            },
        );
        let created_box = emit_val(
            &mut m,
            b_cr,
            Op::Call {
                callee: box_cls_cr,
                this: None,
                args: Vec::new(),
                kind: CallKind::New,
            },
        );
        emit_void(
            &mut m,
            b_cr,
            Op::Return {
                value: Some(created_box),
            },
        );

        // `function connectHelper(k) { return AppStorageV2.connect(BoxModel, k, () => new BoxModel()); }`
        let (f_helper, b_hlp) = add_js_fn(&mut m, cid, "connectHelper", FunctionKind::Function, 4);
        let p_k = m.functions[f_helper.index()].params[3];
        let asv2_hlp = emit_val(
            &mut m,
            b_hlp,
            Op::TryGetGlobal {
                name: s_asv2,
                default: None,
            },
        );
        let conn_hlp = emit_val(
            &mut m,
            b_hlp,
            Op::LoadProp {
                object: asv2_hlp,
                name: s_connect,
            },
        );
        let box_cls_hlp = emit_val(
            &mut m,
            b_hlp,
            Op::TryGetGlobal {
                name: s_box_glob,
                default: None,
            },
        );
        let cl_creator_hlp = alloc_closure(&mut m, b_hlp, f_creator);
        let connected_box = emit_val(
            &mut m,
            b_hlp,
            Op::Call {
                callee: conn_hlp,
                this: Some(asv2_hlp),
                args: vec![box_cls_hlp, p_k, cl_creator_hlp],
                kind: CallKind::Direct,
            },
        );
        emit_void(
            &mut m,
            b_hlp,
            Op::Return {
                value: Some(connected_box),
            },
        );

        // `class EntryAbility extends UIAbility { onCreate(wantKey) { sink_box_token(connectHelper(wantKey).token); } }`
        let (ctor_ab, b_cab) = add_js_fn(&mut m, cid, "EntryAbility", FunctionKind::Constructor, 3);
        emit_void(&mut m, b_cab, Op::Return { value: None });

        let (f_on_create, b_oc) = add_js_fn(&mut m, cid, "onCreate", FunctionKind::Function, 5);
        let p_want_key = m.functions[f_on_create.index()].params[3];
        let helper_oc = emit_val(
            &mut m,
            b_oc,
            Op::TryGetGlobal {
                name: s_helper_glob,
                default: None,
            },
        );
        let dyn_box = emit_val(
            &mut m,
            b_oc,
            Op::Call {
                callee: helper_oc,
                this: None,
                args: vec![p_want_key],
                kind: CallKind::Direct,
            },
        );
        let tok_oc = emit_val(
            &mut m,
            b_oc,
            Op::LoadProp {
                object: dyn_box,
                name: s_token,
            },
        );
        let sink_fn = emit_val(
            &mut m,
            b_oc,
            Op::TryGetGlobal {
                name: s_sink,
                default: None,
            },
        );
        let _ = emit_val(
            &mut m,
            b_oc,
            Op::Call {
                callee: sink_fn,
                this: None,
                args: vec![tok_oc],
                kind: CallKind::Direct,
            },
        );
        emit_void(&mut m, b_oc, Op::Return { value: None });

        // `@ComponentV2 class WriterPage { aboutToAppear() { AppStorageV2.connect(BoxModel, "b", () => new BoxModel()).token = secret_source(); } }`
        let (ctor_writer, b_cw) =
            add_js_fn(&mut m, cid, "WriterPage", FunctionKind::Constructor, 3);
        emit_void(&mut m, b_cw, Op::Return { value: None });

        let (f_writer_appear, b_wb) =
            add_js_fn(&mut m, cid, "aboutToAppear", FunctionKind::Function, 3);
        let asv2_wb = emit_val(
            &mut m,
            b_wb,
            Op::TryGetGlobal {
                name: s_asv2,
                default: None,
            },
        );
        let conn_wb = emit_val(
            &mut m,
            b_wb,
            Op::LoadProp {
                object: asv2_wb,
                name: s_connect,
            },
        );
        let box_cls_wb = emit_val(
            &mut m,
            b_wb,
            Op::TryGetGlobal {
                name: s_box_glob,
                default: None,
            },
        );
        let k_b = load_str(&mut m, b_wb, "b");
        let cl_creator_wb = alloc_closure(&mut m, b_wb, f_creator);
        let b_box = emit_val(
            &mut m,
            b_wb,
            Op::Call {
                callee: conn_wb,
                this: Some(asv2_wb),
                args: vec![box_cls_wb, k_b, cl_creator_wb],
                kind: CallKind::Direct,
            },
        );
        let src_fn = emit_val(
            &mut m,
            b_wb,
            Op::TryGetGlobal {
                name: s_src,
                default: None,
            },
        );
        let secret_v = emit_val(
            &mut m,
            b_wb,
            Op::Call {
                callee: src_fn,
                this: None,
                args: Vec::new(),
                kind: CallKind::Direct,
            },
        );
        emit_void(
            &mut m,
            b_wb,
            Op::StoreProp {
                object: b_box,
                name: s_token,
                value: secret_v,
            },
        );
        emit_void(&mut m, b_wb, Op::Return { value: None });

        let (f_writer_build, b_wbuild) = add_js_fn(&mut m, cid, "build", FunctionKind::Function, 3);
        emit_void(&mut m, b_wbuild, Op::Return { value: None });

        // `func_main_0`: register `BoxModel`, `connectHelper`, `WriterPage`, and `EntryAbility`,
        // and invoke `connectHelper("a")` during module init.
        let (_, b_main) = add_js_fn(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
        let c_ns0 = m.consts.push(Const::Int32(0));
        let empty_members = m.consts.push_array(vec![c_ns0]);
        let cls_box = emit_val(
            &mut m,
            b_main,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: ctor_box,
                heritage: None,
                members: empty_members,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );
        let obs_v2_fn = emit_val(
            &mut m,
            b_main,
            Op::TryGetGlobal {
                name: s_obs_v2,
                default: None,
            },
        );
        let _ = emit_val(
            &mut m,
            b_main,
            Op::Call {
                callee: obs_v2_fn,
                this: None,
                args: vec![cls_box],
                kind: CallKind::Direct,
            },
        );
        emit_void(
            &mut m,
            b_main,
            Op::StoreGlobal {
                name: s_box_glob,
                value: cls_box,
            },
        );

        let cl_helper_main = alloc_closure(&mut m, b_main, f_helper);
        emit_void(
            &mut m,
            b_main,
            Op::StoreGlobal {
                name: s_helper_glob,
                value: cl_helper_main,
            },
        );
        let k_a = load_str(&mut m, b_main, "a");
        let _ = emit_val(
            &mut m,
            b_main,
            Op::Call {
                callee: cl_helper_main,
                this: None,
                args: vec![k_a],
                kind: CallKind::Direct,
            },
        );

        let c_ns1 = m.consts.push(Const::Int32(1));
        let c_ns2 = m.consts.push(Const::Int32(2));
        let c_aff0 = m.consts.push(Const::MethodAffiliate(0));
        let c_k_appear = m.consts.push(Const::String(s_appear));
        let c_m_wa = m.consts.push(Const::MethodRef {
            func: f_writer_appear,
            kind: LitMethodKind::Method,
        });
        let c_k_build = m.consts.push(Const::String(s_build));
        let c_m_wb = m.consts.push(Const::MethodRef {
            func: f_writer_build,
            kind: LitMethodKind::Method,
        });
        let writer_members = m.consts.push_array(vec![
            c_k_appear, c_m_wa, c_aff0, c_k_build, c_m_wb, c_aff0, c_ns2,
        ]);
        let cls_writer = emit_val(
            &mut m,
            b_main,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: ctor_writer,
                heritage: None,
                members: writer_members,
                member_attrs: Vec::new(),
                count: 2,
            })),
        );
        let comp_v2_fn = emit_val(
            &mut m,
            b_main,
            Op::TryGetGlobal {
                name: s_comp_v2,
                default: None,
            },
        );
        let _ = emit_val(
            &mut m,
            b_main,
            Op::Call {
                callee: comp_v2_fn,
                this: None,
                args: vec![cls_writer],
                kind: CallKind::Direct,
            },
        );

        let base_ab = emit_val(
            &mut m,
            b_main,
            Op::TryGetGlobal {
                name: s_ui_ability,
                default: None,
            },
        );
        let c_aff2 = m.consts.push(Const::MethodAffiliate(2));
        let c_k_oc = m.consts.push(Const::String(s_on_create));
        let c_m_oc = m.consts.push(Const::MethodRef {
            func: f_on_create,
            kind: LitMethodKind::Method,
        });
        let ab_members = m.consts.push_array(vec![c_k_oc, c_m_oc, c_aff2, c_ns1]);
        let _ = emit_val(
            &mut m,
            b_main,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: ctor_ab,
                heritage: Some(base_ab),
                members: ab_members,
                member_attrs: Vec::new(),
                count: 1,
            })),
        );
        emit_void(&mut m, b_main, Op::Return { value: None });

        assert!(verify_module(&m).is_ok());

        let mut cfg = TaintConfig {
            sources: vec![SourceSpec::CallReturn {
                name: "secret_source".to_owned(),
            }],
            sinks: vec![SinkSpec::Call {
                name: "sink_box_token".to_owned(),
            }],
            lifecycle_harness: true,
            builtin_summaries: false,
            ..TaintConfig::default()
        };
        attach_ohos_model(&mut cfg);

        let prep = PreparedModule::shared(Arc::new(m), &cfg);
        assert!(prep.harness().and_then(|h| h.func).is_some());
        let report = try_run_taint_prepared(&prep, &cfg)
            .expect("uncancelled try_run_taint_prepared must succeed")
            .into_value();
        assert!(
            report
                .hits
                .iter()
                .any(|h| h.sink.contains("sink_box_token")),
            "post-harness ArkUiV2Scan refresh must widen connectHelper(wantKey) from \"a\" to dynamic key and preserve flow from \"b\""
        );
    }
}
