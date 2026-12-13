//! # erek-model-ohos — OpenHarmony / HarmonyOS NEXT domain model pack
//!
//! Pluggable OpenHarmony / ArkUI / OHMUrl / RNOH-host domain pack (`ADR-26` §3,
//! `ADR-27`, `#109`, `#125`) layered cleanly on top of `erek-ir`, with optional
//! `analysis` (`erek-analysis`), `taint` (`erek-taint`, enabled by default),
//! and `decompile` (`erek-decompile`) capability features.

#![forbid(unsafe_code)]
#![deny(missing_docs)]
#![cfg_attr(not(test), deny(clippy::unwrap_used))]

#[cfg(feature = "analysis")]
pub mod bridge;
#[cfg(feature = "decompile")]
pub mod decompile;
/// Pre-generated OpenHarmony SDK structural & taint tables (`#130`).
#[allow(
    clippy::allow_attributes_without_reason,
    reason = "pre-generated SDK tables emitted by scripts/ohos_sdk_codegen.py"
)]
pub mod generated;
#[cfg(feature = "analysis")]
mod interop;
#[cfg(feature = "analysis")]
pub mod lifecycle;
pub mod name_cache;
pub mod ohmurl;
#[cfg(feature = "analysis")]
pub mod reactive;
#[cfg(feature = "taint")]
pub mod taint;

#[cfg(feature = "analysis")]
pub use bridge::{
    OHOS_BRIDGE_HOST_CONTEXT, OhosAnalysisModel, extract_ohos_bridge_surface,
    extract_ohos_bridge_surface_in_range,
};
#[cfg(feature = "analysis")]
pub use lifecycle::{
    DiscoveredComponent, OHOS_COND_GLOBAL, OHOS_CONTEXT_GLOBAL, OHOS_HARNESS_FUNC,
    OHOS_LIFECYCLE_COND_GLOBAL, OHOS_WANT_GLOBAL, OhosComponentKind, discover_components,
    parse_manifest_src_entries, plan_ohos_entry_model, synthesize_ohos_harness,
};
pub use name_cache::{NameCache, NameCacheApplyStats, NameCacheError};
#[cfg(feature = "analysis")]
pub use ohmurl::OHOS_SPECIFIER_POLICY;
pub use ohmurl::{OhmUrl, OhmUrlKind};
#[cfg(feature = "analysis")]
pub use reactive::{
    OHOS_APP_STORAGE_CHANNEL, OHOS_APP_STORAGE_V2_CHANNEL, OHOS_CHANNEL_CANARY_POLICY,
    OHOS_LOCAL_STORAGE_CHANNEL, OhosChannelDomains, build_ohos_reactive_index,
    build_ohos_reactive_index_with_lex_env, build_ohos_reactive_index_with_lex_env_and_channels,
};
#[cfg(feature = "taint")]
pub use taint::{
    OHOS_PRESET_VERSION, OhosBridgeHostNameRules, OhosNameRules, OhosPlatformModel,
    apply_ohos_preset, attach_ohos_model, ohos_bridge_host_platform_model, ohos_platform_model,
    ohos_preset, ohos_sinks, ohos_sources, ohos_summaries,
};
