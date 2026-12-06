//! Curated OpenHarmony (`@ohos.*` / `@kit.*` / `@arkts.*` / `@hms.*`) taint
//! rule pack (`ADR-26` §3, `#109`, `#130`).
//!
//! Provides a versioned preset ([`ohos_preset`] / [`apply_ohos_preset`] /
//! [`attach_ohos_model`]) covering OpenHarmony Stage/FA lifecycle `Want` inputs,
//! privacy-sensitive SDK & HMS Core sources, network/WebView/file/IPC/RDB/logging
//! sinks, and zero-allocation `interface_sdk-js` + ArkUI framework summaries.

use std::sync::{Arc, OnceLock};

use erek_taint::driver::{SinkSpec, SourceSpec, TaintConfig};
use erek_taint::platform::TaintPlatformModel;
use erek_taint::summary::Summary;

use super::OhosPlatformModel;
use crate::generated::sdk_tables::{SDK_CALL_SINKS, SDK_CALL_SOURCES, SDK_CALLBACK_PARAM_SOURCES};
use crate::lifecycle::OHOS_WANT_GLOBAL;

/// Semantic version of the built-in OpenHarmony taint rule pack.
pub const OHOS_PRESET_VERSION: &str = "2.0.0";

/// Return a shared standalone [`Arc<dyn TaintPlatformModel>`] instance for [`OhosPlatformModel`].
#[must_use]
pub fn ohos_platform_model() -> Arc<dyn TaintPlatformModel> {
    static MODEL: OnceLock<Arc<dyn TaintPlatformModel>> = OnceLock::new();
    Arc::clone(MODEL.get_or_init(|| Arc::new(OhosPlatformModel::new())))
}

/// Return a shared hybrid cross-VM host [`Arc<dyn TaintPlatformModel>`] instance
/// ([`OhosPlatformModel::bridge_host`]) using [`crate::OhosBridgeHostNameRules`].
#[must_use]
pub fn ohos_bridge_host_platform_model() -> Arc<dyn TaintPlatformModel> {
    static BRIDGE_HOST_MODEL: OnceLock<Arc<dyn TaintPlatformModel>> = OnceLock::new();
    Arc::clone(BRIDGE_HOST_MODEL.get_or_init(|| Arc::new(OhosPlatformModel::bridge_host())))
}

/// Attach [`OhosPlatformModel`] onto `config.platform_model` without adding
/// default sources, sinks, or `extra_summaries`.
pub fn attach_ohos_model(config: &mut TaintConfig) {
    config.platform_model = Some(ohos_platform_model());
}

/// Build a [`TaintConfig`] preloaded with [`OhosPlatformModel`] and the
/// OpenHarmony source and sink rule pack.
///
/// [`OhosPlatformModel::lookup_framework_summary`] serves the entire OpenHarmony +
/// ArkUI summary catalog at the platform framework tier with zero per-config cloning:
/// these summaries remain active even when [`TaintConfig::builtin_summaries`] is
/// `false`, while concrete internal function bodies take priority unless explicitly
/// overridden by [`TaintConfig::extra_summaries`].
#[must_use]
pub fn ohos_preset() -> TaintConfig {
    let mut cfg = TaintConfig::default();
    apply_ohos_preset(&mut cfg);
    cfg
}

/// Merge [`OhosPlatformModel`] and the OpenHarmony source/sink rule pack into
/// an existing [`TaintConfig`] (idempotent with respect to duplicate source/sink
/// entries).
///
/// Leaves [`TaintConfig::extra_summaries`] untouched because
/// [`OhosPlatformModel::lookup_framework_summary`] serves the entire OpenHarmony +
/// ArkUI summary catalog at the platform framework tier (remaining active even when
/// [`TaintConfig::builtin_summaries`] is `false`, while concrete internal function
/// bodies take priority unless overridden by [`TaintConfig::extra_summaries`]).
pub fn apply_ohos_preset(config: &mut TaintConfig) {
    config.lifecycle_harness = true;
    attach_ohos_model(config);
    for src in ohos_sources() {
        if !config.sources.contains(&src) {
            config.sources.push(src);
        }
    }
    for snk in ohos_sinks() {
        if !config.sinks.contains(&snk) {
            config.sinks.push(snk);
        }
    }
}

/// OpenHarmony privacy and untrusted-input taint sources.
#[must_use]
pub fn ohos_sources() -> Vec<SourceSpec> {
    let mut out = Vec::with_capacity(SDK_CALL_SOURCES.len() + SDK_CALLBACK_PARAM_SOURCES.len() + 3);
    // Stage / FA Ability & ExtensionAbility `Want` (`want`, `want.uri`, `want.parameters.*`).
    out.push(SourceSpec::GlobalLoad {
        name: OHOS_WANT_GLOBAL.to_owned(),
    });
    // `@ohos.deviceInfo` / `@kit.BasicServicesKit` (`deviceInfo.ODID`, `deviceInfo.serial`, ...).
    out.push(SourceSpec::ModuleImport {
        specifier: "@ohos.deviceInfo".to_owned(),
        import_name: None,
    });
    out.push(SourceSpec::ModuleImport {
        specifier: "@kit.BasicServicesKit".to_owned(),
        import_name: Some("deviceInfo".to_owned()),
    });
    for &name in SDK_CALL_SOURCES {
        out.push(SourceSpec::CallReturn {
            name: name.to_owned(),
        });
    }
    for &(name, callback_arg, tainted_params) in SDK_CALLBACK_PARAM_SOURCES {
        out.push(SourceSpec::CallbackParam {
            name: name.to_owned(),
            callback_arg,
            tainted_params: tainted_params.to_vec(),
        });
    }
    out
}

/// OpenHarmony exfiltration, injection, IPC, storage, and logging sinks.
#[must_use]
pub fn ohos_sinks() -> Vec<SinkSpec> {
    SDK_CALL_SINKS
        .iter()
        .map(|&name| SinkSpec::Call {
            name: name.to_owned(),
        })
        .collect()
}

/// Materialized framework propagation and callback-spawning summaries for
/// OpenHarmony & ArkUI in deterministic `N20` order (`SDK_SUMMARY_SPECS`
/// followed by `ARKUI_EVENT_CALLBACKS`).
#[must_use]
pub fn ohos_summaries() -> Vec<(&'static str, Option<usize>, Summary)> {
    super::sdk_catalog::catalog().all_summaries()
}
