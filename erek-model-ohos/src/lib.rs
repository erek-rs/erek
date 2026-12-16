//! # erek-model-ohos — OpenHarmony / HarmonyOS NEXT domain model pack
//!
//! Pluggable OpenHarmony / ArkUI / OHMUrl / ArkTS 1.1↔1.2 `interop_js` /
//! RNOH-host domain pack layered cleanly on top of `erek-ir`, with optional
//! `analysis` (`erek-analysis`), `taint` (`erek-taint`, enabled by default),
//! and `decompile` (`erek-decompile`) capability features and zero cross-model
//! (`erek-model-rn`) dependencies.
//!
//! ## Architecture & Capability Layers
//!
//! 1. **OHMUrl & Multi-Module Specifier Linking ([`ohmurl`])**:
//!    - Zero-copy [`OhmUrl`] parser for 5/4/3-field `@normalized:{Y|N}&...` and
//!      bare `&`-prefixed merged `.abc` record descriptors, `@bundle:`,
//!      `@package:pkg_modules/.ohpm/`, `@app:`, `@ohos:*` / `@ohos.*` / `@ohos/*`,
//!      `@kit.*`, `@hms.*`, `@arkts.*`, `@system.*`, and `@native:` specifiers.
//!    - Under `feature = "analysis"`, `OHOS_SPECIFIER_POLICY` plugs into
//!      `erek_analysis::module_link::ModuleLinkTable` (`NormalizedBundleParts`
//!      extraction, `/src/main/{ets,js}/` source-root peeling, and `.ohpm`
//!      package alias indexing).
//! 2. **Stage/FA Lifecycle Discovery & Harness Synthesis (`lifecycle`, `OhosSymbols`)**:
//!    - Iterative JSON5 `module.json` / `module.json5` and `router_map.json`
//!      entry extraction combined with dynamic (`Dialect::DynamicEcma`) and
//!      static ArkTS 1.2 (`Dialect::StaticArkTS`) component discovery across
//!      `UIAbility` / `Ability` / `AbilityStage`, `*ExtensionAbility`, and
//!      ArkUI `ViewPU` / `View` / `ViewV2` / `BaseCustomDialog` /
//!      `CustomComponent*` views.
//!    - Exact-arity `OhosSymbols::HARNESS_FUNC` (`__erek_ohos_harness__`)
//!      synthesis binding `OhosSymbols::CONTEXT_GLOBAL`
//!      (`__ohos_ability_context__`) onto `this.context`, supplying
//!      `OhosSymbols::WANT_GLOBAL` (`__ohos_want__`) arguments, and driving a
//!      non-deterministic `while (__ohos_lifecycle_cond__)` steady-state loop.
//! 3. **Monomorphic ArkUI V1/V2 Reactive State & Storage Channels (`reactive`, `OhosChannels`)**:
//!    - Pre-indexes `ObservedProperty*PU` / `SynchedProperty*` wrappers,
//!      `@State` / `@Prop` / `@Link` / `@ObjectLink` / `@Provide` / `@Consume`,
//!      `@Observed` / `@Track`, `@Watch`, `LazyForEach` `IDataSource`, and
//!      ArkUI V2 (`ViewV2`, `@Local`, `@Param`, `@Once`, `@Event`,
//!      `@Provider` / `@Consumer`, `@ObservedV2` / `@Trace`, `@Monitor`,
//!      `@Computed`) into an engine-neutral `ReactiveModelIndex` (`0`
//!      `dyn Trait` on solver hot loops).
//!    - Allocates `OhosChannels::APP_STORAGE` (`"ohos.app_storage"`) and
//!      `OhosChannels::LOCAL_STORAGE` (`"ohos.local_storage"`) dynamically via
//!      `OhosChannelDomains`, isolates ArkUI V2 `OhosChannels::APP_STORAGE_V2`
//!      (`"ohos.app_storage_v2"` / `PersistenceV2`) in the top-reserved
//!      `ChannelDomain` slot (`slot 15`) so `CompositePlatform([ohos, rn])`
//!      preserves sequential `0..3` slot numbering, and bounds mega-channel
//!      fan-out via `OhosChannels::CANARY_POLICY` (`64` catch-all / `8`
//!      dynamic-key writes).
//! 4. **Pre-Generated `interface_sdk-js` Surface & IFDS Taint ([`generated`], `taint`)**:
//!    - Read-only sorted `const` tables in [`generated::sdk_tables`] (emitted
//!      by `scripts/ohos_sdk_codegen.py` from OpenHarmony `interface_sdk-js`
//!      `.d.ts` / `.d.ets` declarations and `semantics.toml`) feed a
//!      process-shared `OnceLock` zero-allocation `sdk_catalog`: `@kit.*` →
//!      `@ohos.*` / `@arkts.*` canonicalization, multi-step factory and
//!      property return handles, dual sync / `Promise` / error-first
//!      `AsyncCallback<T>` (`(err, data)` at formal index `1`) dispatch, and
//!      `@hms.*` overlays.
//!    - `OhosPlatformModel`, `OhosNameRules`, and `OhosBridgeHostNameRules`
//!      couple the 16-domain `ReactiveTaintIndex` with the curated `2.0.0`
//!      OpenHarmony source/sink/summary preset (`ohos_preset`,
//!      `ohos_summaries` returning `Vec<SummaryRule>`).
//! 5. **Hybrid ArkTS 1.1 ↔ ArkTS 1.2 (`interop_js` / `ESValue` / `ANI`) & RNOH Host Bridge (`bridge`)**:
//!    - `OhosAnalysisModel::prepare_module` bridges mixed dynamic
//!      (`Dialect::DynamicEcma`) and static (`Dialect::StaticArkTS`) merged
//!      bundles before call-graph/PTA construction: `std.interop.ESValue.load`
//!      / `JSRuntime.loadModule*` + varargs `invokeMethod` / `getProperty` +
//!      `invoke` lower to direct `Op::CallStatic` edges; dynamic ES `import` /
//!      `GetModuleNamespace` / `Panda.getClass` / `ETSRuntime` lookups link to
//!      synthesized static `ETSGLOBAL` and class trampolines; cross-VM
//!      `ESValue`, `DynamicFunction`, `InteropTransferHelper`, and
//!      `InteropAppStorage` / `InteropStorage*` wrappers carry explicit taint
//!      summaries; and `Modifiers::NATIVE` methods resolve against
//!      `sdk_catalog` (`ANI` native binding parity).
//!    - `extract_ohos_bridge_surface` discovers ArkTS `UITurboModule` /
//!      `TurboModule` / `AnyThreadTurboModule` / `RNOHTurboModule` host
//!      exports, `OhosSymbols::BRIDGE_HOST_CONTEXT` (`this.ctx.{uiAbilityContext,
//!      abilityContext, rnInstance}` and `this.context`),
//!      `rnInstance.emitDeviceEvent`, and `rnInstance.callRNFunction` into
//!      generic `BridgeSurface` descriptors for `CompositePlatform`.
//! 6. **ArkUI Declarative Decompilation & `arkguard` [`NameCache`] (`decompile`, [`name_cache`])**:
//!    - Under `feature = "decompile"`, `ArkUiDecompileExtension`
//!      (`arkui_emit_options()`, `OHOS_SPLIT_POLICY`) recovers dynamic
//!      (`ViewPU` / `ViewV2`) and static ArkTS 1.2 (`CustomComponent*` /
//!      `Larkui/annotations/*`, `__Options_*` suppression) `@Entry` /
//!      `@Component*` / `@CustomDialog` / `@Reusable* struct` and
//!      `@Observed* class` declarations, `@Extend` / `@AnimatableExtend` /
//!      `@Styles` / `@Builder` functions, and structured `build()` UI trees
//!      (`If`, `ForEach`, `LazyForEach`, `Repeat`) across `.ets`
//!      `--split-modules` trees.
//!    - [`NameCache`] parses `arkguard` `nameCache.json` (`IdentifierCache`,
//!      `MemberMethodCache`, `PropertyCache`), supporting both in-place
//!      append-only IR restoration ([`NameCache::apply_to_module`]) and
//!      unconditional zero-mutation [`erek_ir::SymbolOverlay`] projection
//!      ([`NameCache::to_symbol_overlay`] and class-masked
//!      [`NameCache::to_symbol_overlay_for_classes`] for hybrid OHOS + foreign
//!      VM bundles).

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
    OhosAnalysisModel, extract_ohos_bridge_surface, extract_ohos_bridge_surface_in_range,
};
#[cfg(feature = "analysis")]
pub use lifecycle::{
    DiscoveredComponent, OhosComponentKind, OhosSymbols, discover_components,
    parse_manifest_src_entries, plan_ohos_entry_model, synthesize_ohos_harness,
};
pub use name_cache::{NameCache, NameCacheApplyStats, NameCacheError};
#[cfg(feature = "analysis")]
pub use ohmurl::OHOS_SPECIFIER_POLICY;
pub use ohmurl::{OhmUrl, OhmUrlKind};
#[cfg(feature = "analysis")]
pub use reactive::{
    OhosChannelDomains, OhosChannels, build_ohos_reactive_index,
    build_ohos_reactive_index_with_lex_env, build_ohos_reactive_index_with_lex_env_and_channels,
};
#[cfg(feature = "taint")]
pub use taint::{
    OHOS_PRESET_VERSION, OhosBridgeHostNameRules, OhosNameRules, OhosPlatformModel,
    apply_ohos_preset, attach_ohos_model, ohos_bridge_host_platform_model, ohos_platform_model,
    ohos_preset, ohos_sinks, ohos_sources, ohos_summaries,
};
