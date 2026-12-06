//! # erek-model-rn — React Native & Metro domain model pack
//!
//! Pluggable React Native, Metro (`__d` / `_$$_REQUIRE` / `__r`), TurboModule /
//! NativeModules / BatchedBridge, WebView, and Expo domain model pack
//! (`ADR-26` §3, `ADR-27`, `#110`, `#125`) layered cleanly on top of the
//! engine-neutral `erek-ir` core with capability-gated `analysis`, `taint`
//! (default), and `decompile` features.

#![forbid(unsafe_code)]
#![deny(missing_docs)]
#![cfg_attr(not(test), deny(clippy::unwrap_used))]

#[cfg(feature = "analysis")]
pub mod bridge;
#[cfg(feature = "decompile")]
pub mod decompile;
#[cfg(feature = "analysis")]
pub mod lifecycle;
pub mod metro;
#[cfg(feature = "analysis")]
pub mod reactive;
pub mod specifier;
#[cfg(feature = "taint")]
pub mod taint;

#[cfg(feature = "analysis")]
pub use bridge::{
    RnAnalysisModel, extract_rn_bridge_surface, extract_rn_bridge_surface_in_range,
    extract_rn_bridge_surface_in_range_with_domain,
};
#[cfg(feature = "decompile")]
pub use decompile::{RN_SPLIT_POLICY, rn_emit_options};
#[cfg(feature = "analysis")]
pub use lifecycle::{
    DiscoveredRnEntry, RN_BRIDGE_PAYLOAD_GLOBAL, RN_COND_GLOBAL, RN_DEEP_LINK_GLOBAL,
    RN_HARNESS_FUNC, RN_INITIAL_PROPS_GLOBAL, RN_LIFECYCLE_COND_GLOBAL, RnEntryKind,
    discover_rn_entries, plan_rn_entry_model, synthesize_rn_harness,
};
pub use metro::{MetroModuleInfo, MetroRecoveryStats, recover_metro_modules};
#[cfg(feature = "analysis")]
pub use reactive::{
    RN_ASYNC_STORAGE_CHANNEL, RN_CHANNEL_CANARY_POLICY, RN_DEVICE_EVENT_CHANNEL, RnChannelDomains,
    build_rn_reactive_index, build_rn_reactive_index_with_lex_env,
    build_rn_reactive_index_with_lex_env_and_channels,
};
#[cfg(feature = "analysis")]
pub use specifier::RN_SPECIFIER_POLICY;
pub use specifier::{
    collapse_rn_package_subpath, extract_rn_package_subpath, is_rn_external_sdk,
    is_rn_package_path, normalize_rn_specifier, peel_rn_logical_path, rn_canonical_import_alias,
    rn_factory_return_type, strip_rn_descriptor,
};
#[cfg(feature = "taint")]
pub use taint::{
    RN_PRESET_VERSION, RN_RULES, RnNameRules, RnPlatformModel, RnRuleSpec, apply_rn_preset,
    attach_rn_model, rn_platform_model, rn_preset, rn_sinks, rn_sources, rn_summaries,
};
