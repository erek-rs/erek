//! # `erek-model-rn` — React Native, Metro Bundler & Expo Domain Model Pack
//!
//! Orthogonal React Native, Metro bundler (`__d` / `_$$_REQUIRE` / `__r`),
//! `TurboModuleRegistry` / `NativeModules` / `BatchedBridge`, `WebView`, and Expo
//! platform model pack layered cleanly on top of the engine-neutral [`erek_ir`]
//! core with capability-gated `analysis`, `taint` (default), and `decompile`
//! features.
//!
//! ## 1. Layering, Feature Matrix & Architectural Invariants
//!
//! - **Zero Cross-Model Coupling & Safe Rust**: `erek-model-rn` has zero
//!   dependency on sibling platform model crates, enforces `#![forbid(unsafe_code)]`,
//!   executes every closure-tree, def-chain, and carrier traversal on explicit
//!   heap workstacks (`256 KiB` thread-stack safe, zero recursion), and preserves
//!   bit-exact deterministic ordering (`N20`).
//! - **Monomorphic Hot Loops (`0` `dyn Trait`)**: Cold-path hooks (`RN_SPECIFIER_POLICY`,
//!   `RnAnalysisModel`, `RnPlatformModel`, `RnNameRules`, `RN_SPLIT_POLICY`) run
//!   strictly during module preparation, specifier resolution, and pre-tabulation
//!   indexing to populate dense monomorphic tables (`ReactiveModelIndex` and
//!   `ReactiveTaintIndex`); pointer-analysis and IFDS solver hot loops remain
//!   100% monomorphic.
//! - **Capability-Gated Feature Matrix**:
//!   - **Base (`--no-default-features`, [`erek_ir`] only)** — [`metro`] (`__d` /
//!     `_$$_REQUIRE` / `__r` module graph recovery) and [`specifier`] (pure
//!     descriptor, `node_modules` / pnpm / Yarn subpath, and React Native / Expo
//!     alias normalization).
//!   - **`feature = "analysis"` (`dep:erek-analysis`)** — `RN_SPECIFIER_POLICY`,
//!     steady-state `while (*)` lifecycle discovery & harness synthesis
//!     (`lifecycle`, `RnSymbols`), dynamic `ChannelRegistry`-allocated
//!     `RnChannelDomains` (`RnChannels`) `ReactiveModelIndex` construction
//!     (`reactive`), and zero-`erek-taint` guest `BridgeSurface` extraction +
//!     `RnAnalysisModel` (`bridge`).
//!   - **`feature = "taint"` *(default)* (`analysis`, `dep:erek-taint`)** —
//!     `RnPlatformModel` (`TaintPlatformModel`), `RnNameRules`
//!     (`PlatformNameRules`), `ReactiveTaintIndex` channel & CJS export builders,
//!     and the curated `rn_preset()` (`RN001`–`RN008`) rule pack (`taint`).
//!   - **`feature = "decompile"` (`dep:erek-decompile`)** — `RN_SPLIT_POLICY` and
//!     `rn_emit_options()` (`decompile`) for Metro `--split-modules` bundle
//!     recovery without pulling in `erek-analysis` or `erek-taint`.
//!
//! ## 2. Metro Module Graph Recovery & Specifier Policy ([`metro`], [`specifier`])
//!
//! - **Metro `__d` / `_$$_REQUIRE` / `__r` Recovery ([`recover_metro_modules`])**:
//!   Production React Native `.hbc` / JS bundles compiled by Metro register
//!   CommonJS modules via top-level `__d(factory, moduleId, dependencyMap?, verboseName?)`
//!   calls inside the global entry initializer and link dependencies through
//!   7-formal factory closures `(global, _$$_REQUIRE, _$$_IMPORT_DEFAULT, _$$_IMPORT_ALL, module, exports, _dependencyMap)`
//!   or global `__r(moduleId)` calls. [`recover_metro_modules`] discovers each
//!   `__d` registration, re-homes the factory and its transitive closure/class
//!   method subtree onto a dedicated [`erek_ir::ClassRole::ModuleRecord`] carrier
//!   class backed by [`erek_ir::ModuleRecordKind::Metro`], and rewrites
//!   `_$$_REQUIRE(_dependencyMap[k])`, `_$$_IMPORT_DEFAULT(...)`,
//!   `_$$_IMPORT_ALL(...)`, Babel interop wrappers (`_interopRequireDefault`,
//!   `_interopRequireWildcard`, `importDefault`, `importAll`), and global
//!   `__r(id)` calls into canonical [`erek_ir::Op::RequireModule`] instructions
//!   while keeping [`erek_ir::verify_module`] clean.
//! - **Package & SDK Specifier Normalization ([`specifier`])**: Strips `L...;`
//!   descriptors and `metro://` / `./` prefixes, extracts `<pkg>/<subpath>` from
//!   nested `node_modules/` and pnpm virtual-store paths
//!   (`node_modules/.pnpm/<pkg>@<ver>/node_modules/<subpath>`), collapses
//!   intra-package build roots (`lib/module/`, `lib/commonjs/`, `dist/`,
//!   `build/`, `src/`), keeps bundled `node_modules/react-native/...` records
//!   linkable inside `ModuleLinkTable` (marking only `native://*`,
//!   `turbomodule://*`, and `rn-native://*` URIs external), and canonicalizes
//!   `"react-native"`, `TurboModuleRegistry.get[Enforcing]`, `NativeModules.*`,
//!   `global.__turboModuleProxy`, `WebView`, `@react-native-community/geolocation` /
//!   `navigator.geolocation`, and Expo SDK bindings.
//!
//! ## 3. Lifecycle Harness, React Hooks & Event/Storage Channels (`lifecycle`, `reactive`)
//!
//! - **Application, Navigation & WebView Entry Synthesis (`lifecycle`, `RnSymbols`)**:
//!   `discover_rn_entries`, `plan_rn_entry_model`, and `synthesize_rn_harness`
//!   synthesize a balanced `while (*)` steady-state harness (`RnSymbols::HARNESS_FUNC`,
//!   loop condition `RnSymbols::LIFECYCLE_COND_GLOBAL`) driving:
//!   - `AppRegistry.registerComponent` and `AppRegistry.registerRunnable` root
//!     components — class components run `new Comp(props)` (`this.props` bound to
//!     `RnSymbols::INITIAL_PROPS_GLOBAL`) -> `componentWillMount` /
//!     `componentDidMount` -> steady-state `render` / `shouldComponentUpdate` /
//!     `componentWillUpdate` / `componentDidUpdate` -> `componentWillUnmount`,
//!     while function components re-execute in the steady-state loop with
//!     `RnSymbols::INITIAL_PROPS_GLOBAL`;
//!   - React Navigation screens (`Stack.Screen`, `Tab.Screen`, `Drawer.Screen`,
//!     and `create*Navigator` static route tables) seeded with
//!     `RnSymbols::DEEP_LINK_GLOBAL` (`{ route: { params } }`);
//!   - `BatchedBridge.registerCallableModule` methods and `<WebView onMessage={...} />`
//!     JSX callbacks seeded with `RnSymbols::BRIDGE_PAYLOAD_GLOBAL`;
//!   - `Linking.addEventListener` (`RnSymbols::DEEP_LINK_GLOBAL`),
//!     `DeviceEventEmitter` / `NativeEventEmitter` (`RnSymbols::BRIDGE_PAYLOAD_GLOBAL`
//!     when unwired by JS-side `DeviceEventEmitter.emit`), and
//!     `AppState.addEventListener`.
//! - **React Hook & Cross-Component Channel Propagation (`reactive`, `RnChannels`)**:
//!   Steady-state function-component re-invocation composes with `erek-taint`'s
//!   conservative native-identity call fallback and lexical/heap alias tracking so
//!   initial state, mutable refs, reducer inputs, and memoized values across React
//!   Hooks (`useState`, `useRef`, `useReducer`, `useCallback`, `useMemo`) flow
//!   through destructured state tuples, `.current` ref fields, and captured hook
//!   closures. For cross-component buses, `RnChannelDomains::allocate` dynamically
//!   reserves `RnChannels::DEVICE_EVENT` (`"rn.device_event"`) and
//!   `RnChannels::ASYNC_STORAGE` (`"rn.async_storage"`) in `ChannelRegistry`
//!   (paired with `RnChannels::CANARY_POLICY`) to model key-isolated
//!   `DeviceEventEmitter` / `NativeEventEmitter` pub-sub dispatch and synchronous
//!   `MMKV` (`new MMKV()` / `createMMKV()`, `set` <-> `getString` / `getNumber` /
//!   `getBoolean` / `getBuffer`) key-value storage.
//!
//! ## 4. Guest Cross-VM `BridgeSurface` & Hybrid Composition (`bridge`)
//!
//! `RnAnalysisModel` (`AnalysisPlatform`, with `needs_prepare_module` auto-recovery
//! for unrecovered `__d` / `__r` Metro bundles) and
//! `extract_rn_bridge_surface[_in_range[_with_domain]]` propagate carrier tags
//! across ES imports, Metro numeric CJS modules, Babel interop helpers, and
//! `StaticLexEnvIndex` closure scopes to extract static and dynamic
//! `TurboModuleRegistry.get*`, `__turboModuleProxy`, and `NativeModules.*` module
//! imports alongside `DeviceEventEmitter` / `RCTDeviceEventEmitter` /
//! `NativeEventEmitter` `.addListener` and `.emit` sites. In hybrid bundles (such
//! as React Native on OpenHarmony, RNOH), `erek_analysis::bridge::link_bridge_modules`
//! and `erek_taint::platform::CompositePlatform` pair `RnAnalysisModel` /
//! `RnPlatformModel` with a host platform model, rebinding `RnChannelDomains` to
//! disjoint `ChannelDomain` slots via `TaintPlatformModel::bind_channels` and
//! resolving rewritten `__erek_bridge_mod_<Mod>` globals back to
//! `NativeModules.<Mod>` in `RnNameRules` without cross-model crate dependencies.
//!
//! ## 5. Taint Platform Model & `RN001`–`RN008` Rule Catalog (`taint`)
//!
//! `rn_preset()` (`RN_PRESET_VERSION = "1.0.0"`) attaches `RnPlatformModel` and
//! preloads `rn_sources()` (`GlobalLoad`, `CallReturn`, and positional
//! `SourceSpec::CallbackParam` sources), `rn_sinks()`, and `rn_summaries()`
//! (`Vec<SummaryRule>`) covering the eight canonical React Native security and
//! privacy rules (`RN_RULES`):
//!
//! | Rule | Name | Modeled Source -> Sink Flow |
//! | :--- | :--- | :--- |
//! | `RN001` | Deep-Link / Initial-URL to Sink | `Linking.getInitialURL`, `Linking.addEventListener`, `expo-linking`, `RnSymbols::DEEP_LINK_GLOBAL` -> network, navigation, or code-execution sinks |
//! | `RN002` | WebView `onMessage` Bridge to Code/Sink | `<WebView onMessage={...} />` (`ev.nativeEvent.data` / `RnSymbols::BRIDGE_PAYLOAD_GLOBAL`) -> `eval`, `Function`, navigation, or sensitive sinks |
//! | `RN003` | Clipboard Read Exfiltration | `Clipboard.getString`, `@react-native-clipboard/clipboard.getString` -> network, deep-link, or sharing sinks |
//! | `RN004` | AsyncStorage / MMKV / SecureStore Secret Leak | `AsyncStorage.getItem`, `MMKV.getString`, `expo-secure-store.getItemAsync` -> network, file, or share sinks |
//! | `RN005` | Geolocation Callback Exfiltration | Positional `Geolocation.getCurrentPosition` / `watchPosition` (`navigator.geolocation`) callbacks -> network or external sinks |
//! | `RN006` | Device Identifier Tracking Exfiltration | `react-native-device-info.getUniqueId` / `getDeviceId` -> network or third-party sinks |
//! | `RN007` | WebView `injectJavaScript` / `postMessage` XSS | Untrusted input or cross-channel data -> `WebView.injectJavaScript`, `WebView.postMessage`, `RNCWebView.injectJavaScript` |
//! | `RN008` | NativeModules / TurboModule Bridge Injection | Untrusted input -> `NativeModules.*` / `TurboModuleRegistry` native bridge sinks (`IntentAndroid.openURL`, `sendIntent`, file writes) |
//!
//! ## 6. Multi-Module `--split-modules` Bundle Recovery (`decompile`)
//!
//! Under `feature = "decompile"`, `RN_SPLIT_POLICY` (`SplitPathPolicy`) and
//! `rn_emit_options()` configure `erek_decompile::decompile_module_split` to emit
//! recovered [`erek_ir::Module::module_records`] (both ESM records and
//! [`erek_ir::ModuleRecordKind::Metro`] records recovered by
//! [`recover_metro_modules`]) as a clean relative POSIX directory tree: peeling
//! `L...;`, `metro://`, and `./` prefixes, filtering out synthetic `native://` /
//! `turbomodule://` / `rn-native://` stubs, indexing `node_modules/` (including
//! nested and collapsed `lib/module/` / `dist/` / `src/` subpaths), `/index`
//! directories, and `.ios` / `.android` / `.native` platform stems, and rewriting
//! bare package specifiers and numeric Metro `RequireModule(id)`
//! (`metro_module_<id>`) calls into relative imports.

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
    DiscoveredRnEntry, RnEntryKind, RnSymbols, discover_rn_entries, plan_rn_entry_model,
    synthesize_rn_harness,
};
pub use metro::{MetroModuleInfo, MetroRecoveryStats, recover_metro_modules};
#[cfg(feature = "analysis")]
pub use reactive::{
    RnChannelDomains, RnChannels, build_rn_reactive_index, build_rn_reactive_index_with_lex_env,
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
