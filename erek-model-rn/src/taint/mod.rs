//! React Native, Metro, `TurboModuleRegistry` / `NativeModules`, `WebView`, and
//! Expo taint platform model ([`RnPlatformModel`]), name rules ([`RnNameRules`]),
//! reactive channel index, and curated rule pack ([`rn_preset`], `RN001`–`RN008`).
//!
//! [`RnPlatformModel`] implements [`TaintPlatformModel`] on top of
//! [`RnAnalysisModel`]:
//! - Allocates disjoint [`erek_analysis::callgraph::ChannelDomain`] slots via
//!   [`TaintPlatformModel::bind_channels`] ([`RnChannelDomains::allocate`]) when
//!   composed inside [`erek_taint::platform::CompositePlatform`];
//! - Registers [`rn_summaries`] ([`SummaryRule`]) at the framework summary tier;
//! - Builds Phase-1 [`ReactiveTaintIndex`] tables for
//!   [`crate::RnChannels::DEVICE_EVENT`] and [`crate::RnChannels::ASYNC_STORAGE`]
//!   (including Rung-2 pointer-analysis confirmation of `MMKV` candidate receiver
//!   calls);
//! - Wires Phase-2 `DeviceEventEmitter` / `NativeEventEmitter` `.emit(event, payload)`
//!   sites to matching `.addListener(event, cb)` callbacks via
//!   [`erek_taint::reactive::DeclareWatchInfo`] and links cross-module Metro/CJS
//!   [`erek_ir::Op::RequireModule`] callable exports into `gap_edges`.

pub mod names;
pub mod preset;
mod reactive_index;

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::Arc;

use erek_analysis::bridge::{AnalysisPlatform, BridgeSurface, PrepareCtx, PrepareStatus};
use erek_analysis::callgraph::{ChannelCanaryPolicy, ChannelRegistry, ReactiveModelIndex};
use erek_analysis::dataflow::StaticLexEnvIndex;
use erek_analysis::lifecycle::EntryPlan;
use erek_analysis::module_link::{ModuleLinkTable, SpecifierPolicy, SpecifierPolicyChain};
use erek_ir::{FuncId, InstId, Module};
use erek_taint::platform::{
    PlatformNameRules, ReactiveTaintBuildCtx, ReactiveTaintViewCtx, TaintPlatformModel,
};
use erek_taint::reactive::ReactiveTaintIndex;
use erek_taint::summary::SummaryRule;

use crate::bridge::RnAnalysisModel;
use crate::reactive::{RnChannelDomains, build_rn_reactive_index_with_lex_env_and_channels};
pub use names::{
    RnNameRules, normalize_rn_specifier, rn_canonical_import_alias, rn_factory_return_type,
};
pub use preset::{
    RN_PRESET_VERSION, RN_RULES, RnRuleSpec, apply_rn_preset, attach_rn_model, rn_platform_model,
    rn_preset, rn_sinks, rn_sources, rn_summaries,
};

static RN_NAME_RULES: RnNameRules = RnNameRules;

/// Pluggable React Native / Metro / Expo [`TaintPlatformModel`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RnPlatformModel {
    analysis: RnAnalysisModel,
}

impl RnPlatformModel {
    /// Construct a standalone [`RnPlatformModel`] with [`RnChannelDomains::default()`].
    #[must_use]
    pub fn new() -> Self {
        Self {
            analysis: RnAnalysisModel::new(),
        }
    }

    /// Construct an [`RnPlatformModel`] bound to pre-allocated `channels`.
    #[must_use]
    pub const fn with_channels(channels: RnChannelDomains) -> Self {
        Self {
            analysis: RnAnalysisModel::with_channels(channels),
        }
    }

    /// Return the bound [`RnChannelDomains`] of this model.
    #[must_use]
    #[inline]
    pub const fn channels(&self) -> RnChannelDomains {
        self.analysis.channels()
    }
}

impl AnalysisPlatform for RnPlatformModel {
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
        module: &mut Cow<'_, Module>,
        ctx: &mut PrepareCtx,
    ) -> PrepareStatus {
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
        ctx: &mut PrepareCtx,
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
        ctx: &mut PrepareCtx,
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

impl TaintPlatformModel for RnPlatformModel {
    fn name_rules(&self) -> &dyn PlatformNameRules {
        &RN_NAME_RULES
    }

    fn bind_channels(&self, registry: &mut ChannelRegistry) -> Option<Arc<dyn TaintPlatformModel>> {
        RnChannelDomains::allocate(registry)
            .map(|ch| Arc::new(Self::with_channels(ch)) as Arc<dyn TaintPlatformModel>)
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
        build_rn_reactive_index_with_lex_env_and_channels(
            module,
            links,
            lex_env,
            self.analysis.channels(),
        )
    }

    fn build_reactive_model_for_taint(
        &self,
        module: &Module,
        ctx: &mut PrepareCtx,
    ) -> ReactiveModelIndex {
        self.build_reactive_model_with_ctx(module, ctx)
    }

    fn framework_summaries(&self) -> Vec<SummaryRule> {
        rn_summaries()
    }

    fn build_reactive_taint(&self, ctx: &ReactiveTaintBuildCtx<'_>) -> ReactiveTaintIndex {
        reactive_index::build_rn_reactive_taint(ctx, self.analysis.channels())
    }

    fn populate_reactive_view_edges(
        &self,
        ctx: &ReactiveTaintViewCtx<'_, '_>,
        index: &mut ReactiveTaintIndex,
        gap_edges: &mut BTreeMap<InstId, Vec<FuncId>>,
    ) {
        reactive_index::populate_rn_view_edges(ctx, self.analysis.channels(), index, gap_edges);
    }
}
