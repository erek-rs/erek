//! OpenHarmony / HarmonyOS NEXT / ArkUI taint platform model, name rules,
//! reactive state/storage taint index, and curated source/sink/summary preset.

mod hierarchy;
mod lazy_datasource;
pub mod names;
mod ohos_sdk;
pub mod preset;
mod reactive_index;
mod reactive_props;
mod storage;
mod view;

use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::Arc;

use erek_analysis::bridge::{AnalysisPlatform, BridgeSurface};
use erek_analysis::callgraph::{ChannelCanaryPolicy, ChannelRegistry, ReactiveModelIndex};
use erek_analysis::dataflow::StaticLexEnvIndex;
use erek_analysis::lifecycle::EntryPlan;
use erek_analysis::module_link::{ModuleLinkTable, SpecifierPolicy, SpecifierPolicyChain};
use erek_ir::{FuncId, InstId, Module};
use erek_taint::platform::{
    PlatformNameRules, ReactiveTaintBuildCtx, ReactiveTaintViewCtx, TaintPlatformModel,
};
use erek_taint::reactive::ReactiveTaintIndex;
use erek_taint::summary::{Endpoint, Summary};

use crate::bridge::OhosAnalysisModel;
use crate::reactive::OhosChannelDomains;
pub use names::{
    OhosBridgeHostNameRules, OhosNameRules, kit_canonical_alias, normalize_sdk_specifier,
    sdk_factory_return_type,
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

    /// Bound [`OhosChannelDomains`] (`AppStorage` and `LocalStorage`) of this model.
    #[must_use]
    pub const fn channels(&self) -> OhosChannelDomains {
        self.analysis.channels()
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

    fn plan_entry(
        &self,
        module: &Module,
        links: &ModuleLinkTable,
        manifest_json: Option<&str>,
    ) -> EntryPlan {
        self.analysis.plan_entry(module, links, manifest_json)
    }

    fn build_reactive_model(&self, module: &Module, links: &ModuleLinkTable) -> ReactiveModelIndex {
        self.analysis.build_reactive_model(module, links)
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
        OhosChannelDomains::allocate(registry)
            .map(|ch| Arc::new(self.with_channels(ch)) as Arc<dyn TaintPlatformModel>)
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

    fn framework_summaries(&self) -> Vec<(&'static str, Option<usize>, Summary)> {
        use Endpoint::{Param, Return};
        vec![
            (
                "@ohos.util.json.stringify",
                None,
                Summary::new("canonical; value taint → JSON string")
                    .flow(Param(0), Return)
                    .exclusive()
                    .with_returns_primitive()
                    .with_json_stringify_like(),
            ),
            (
                "@kit.ArkTS.JSON.stringify",
                None,
                Summary::new("canonical; value taint → JSON string")
                    .flow(Param(0), Return)
                    .exclusive()
                    .with_returns_primitive()
                    .with_json_stringify_like(),
            ),
            (
                "ViewPU.create",
                Some(1),
                Summary::new("ArkUI ViewPU component creation; void"),
            ),
            (
                "ViewV2.create",
                Some(1),
                Summary::new("ArkUI ViewV2 component creation; void"),
            ),
            (
                "View.create",
                Some(1),
                Summary::new("ArkUI View component creation; void"),
            ),
            (
                "BaseCustomDialog.create",
                Some(1),
                Summary::new("ArkUI BaseCustomDialog creation; void"),
            ),
            (
                "SubscriberManager.Get",
                Some(0),
                Summary::new("ArkUI SubscriberManager singleton; pure bookkeeping"),
            ),
            (
                "Context.animateTo",
                None,
                Summary::new("ArkUI Context.animateTo closure")
                    .spawn_callback(1)
                    .gap_prop_callback(0, "onFinish"),
            ),
            (
                "Context.animateToImmediately",
                None,
                Summary::new("ArkUI Context.animateToImmediately closure")
                    .spawn_callback(1)
                    .gap_prop_callback(0, "onFinish"),
            ),
        ]
    }

    fn build_reactive_taint(&self, ctx: &ReactiveTaintBuildCtx<'_>) -> ReactiveTaintIndex {
        reactive_index::build_ohos_reactive_taint(ctx, self.analysis.channels())
    }

    fn populate_reactive_view_edges(
        &self,
        ctx: &ReactiveTaintViewCtx<'_, '_>,
        index: &mut ReactiveTaintIndex,
        gap_edges: &mut BTreeMap<InstId, Vec<FuncId>>,
    ) {
        view::populate_ohos_view_edges(ctx, index, gap_edges);
    }
}
