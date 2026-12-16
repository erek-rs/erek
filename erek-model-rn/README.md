# `erek-model-rn`

React Native, Metro bundler, TurboModule / NativeModules / JSBridge, WebView, and Expo platform model pack for `erek`, layered cleanly over `erek-ir` with capability-gated `analysis`, `taint` (default), and `decompile` features.

Symmetric to `erek-model-ohos` with **zero cross-model dependencies** (`#![forbid(unsafe_code)]`, zero C/C++ dependencies, zero recursion), `erek-model-rn` layers capability-gated subsystems over `erek-ir`:

- **Base (`--no-default-features`, `erek-ir` only)**: Metro `__d` / `_$$_REQUIRE` / `__r` module graph recovery (`src/metro/`) and pure specifier/alias normalization (`src/specifier.rs`).
- **`feature = "analysis"` (`dep:erek-analysis`)**: `RN_SPECIFIER_POLICY`, steady-state `while (*)` lifecycle planning (`src/lifecycle/`, `RnSymbols`), dynamic `ChannelRegistry`-allocated `RnChannelDomains` (`RnChannels::DEVICE_EVENT` / `RnChannels::ASYNC_STORAGE`, `RnChannels::CANARY_POLICY`) `ReactiveModelIndex` construction (`src/reactive.rs`), and zero-`erek-taint` guest `BridgeSurface` extraction + `RnAnalysisModel` (`src/bridge.rs`).
- **`feature = "taint"` *(default)* (`analysis`, `dep:erek-taint`)**: `RnPlatformModel` (`TaintPlatformModel: AnalysisPlatform`, `bind_channels`, `build_reactive_model_with_lex_env`), `RnNameRules` (`PlatformNameRules`, including `__erek_bridge_mod_<Mod>` -> `NativeModules.<Mod>` bridge alias preservation), `ReactiveTaintIndex` builders, and `rn_preset()` (`RN001`–`RN008`).
- **`feature = "decompile"` (`dep:erek-decompile`)**: `RN_SPLIT_POLICY` and `rn_emit_options()` (`src/decompile.rs`) for Metro / React Native `--split-modules` bundle recovery without pulling in `erek-analysis` or `erek-taint`.

## Subsystems

- **Metro Module Graph Recovery (`src/metro/`, `src/specifier.rs`)**:
  - `recover_metro_modules(&mut Module) -> MetroRecoveryStats` discovers top-level `__d(factory, moduleId, depMap?, verboseName?)` registrations, re-homes each factory closure tree onto a dedicated `ClassRole::ModuleRecord` carrier class (`ModuleRecordKind::Metro`), and rewrites `_$$_REQUIRE(_dependencyMap[k])`, `_$$_IMPORT_DEFAULT(...)`, `_$$_IMPORT_ALL(...)`, Babel interop helpers (`_interopRequireDefault`, `_interopRequireWildcard`, `importDefault`, `importAll`), and global `__r(id)` calls into canonical `Op::RequireModule` instructions while keeping `erek_ir::verify_module` clean.
  - `RN_SPECIFIER_POLICY` links standard `node_modules/`, pnpm virtual-store (`node_modules/.pnpm/<pkg>@<ver>/node_modules/<subpath>`), and Yarn `.yarn/` package paths while preserving intra-bundle `node_modules/react-native/...` records.
- **Guest `BridgeSurface` Extraction & `RnAnalysisModel` (`src/bridge.rs`, `feature = "analysis"`)**:
  - `extract_rn_bridge_surface[_in_range[_with_domain]]` and `RnAnalysisModel` (`AnalysisPlatform`, including `needs_prepare_module` auto-detection for unrecovered `__d`/`__r` Metro bundles) discover static and dynamic `TurboModuleRegistry.get*` / `__turboModuleProxy` / `NativeModules.*` module imports alongside `DeviceEventEmitter` / `RCTDeviceEventEmitter` / `NativeEventEmitter` `.addListener` and `.emit` sites across ES imports, Metro numeric CJS modules, Babel interop wrappers, and `StaticLexEnvIndex` lexical scopes so `erek_analysis::bridge::link_bridge_modules` and `erek_taint::CompositePlatform` compose hybrid RNOH bundles without cross-model crate coupling.
- **React Native Lifecycle Entry Planning (`src/lifecycle/`, `feature = "analysis"`)**:
  - `discover_rn_entries`, `plan_rn_entry_model`, and `synthesize_rn_harness` (`RnSymbols::HARNESS_FUNC`) drive `AppRegistry.registerComponent` / `registerRunnable` (both class and function components seeded with `RnSymbols::INITIAL_PROPS_GLOBAL`), `BatchedBridge.registerCallableModule` (`RnSymbols::BRIDGE_PAYLOAD_GLOBAL`), `Linking` / `DeviceEventEmitter` / `NativeEventEmitter` / `AppState` listeners, `WebView` `onMessage` handlers, and React Navigation `Screen` components (`RnSymbols::DEEP_LINK_GLOBAL`).
- **Reactive Event & Storage Channels (`src/reactive.rs`, `src/taint/`)**:
  - Dynamically allocates `RnChannels::DEVICE_EVENT` (`"rn.device_event"`) and `RnChannels::ASYNC_STORAGE` (`"rn.async_storage"`) via `RnChannelDomains::allocate(&mut ChannelRegistry)` (`(0, 1)` standalone, or rebound to disjoint domains via `TaintPlatformModel::bind_channels` inside `CompositePlatform`) for key-isolated `DeviceEventEmitter` / `NativeEventEmitter` dispatch and synchronous `MMKV` (`set` <-> `getString` / `getNumber` / `getBoolean`) storage channels.
- **Metro `--split-modules` Policy (`src/decompile.rs`, `feature = "decompile"`)**:
  - `RN_SPLIT_POLICY` and `rn_emit_options()` peel `metro://` / `./` prefixes, index nested `node_modules/` and collapsed build-root (`lib/module/`, `dist/`, …) subpaths alongside `/index` and `.ios`/`.android`/`.native` stems, rewrite intra-bundle bare/deep package specifiers and numeric Metro module IDs into relative POSIX imports, and exclude `native://` / `turbomodule://` / `rn-native://` external stubs.
- **Taint Platform Model & Rule Pack (`src/taint/`, `feature = "taint"`)**:
  - `RnPlatformModel` (`TaintPlatformModel`), `RnNameRules` (`PlatformNameRules`), `rn_preset()` (`RN_PRESET_VERSION = "1.0.0"`), `rn_summaries()` (`Vec<SummaryRule>`), and `RN_RULES` (`RN001`–`RN008` rule catalog) provide specifier/alias normalization across `"react-native"`, `TurboModuleRegistry.get[Enforcing]`, `NativeModules.*`, `global.__turboModuleProxy`, `WebView`, `@react-native-community/geolocation` / `navigator.geolocation`, and Expo packages, alongside curated `GlobalLoad`, `CallReturn`, and positional `SourceSpec::CallbackParam` sources (`Geolocation.getCurrentPosition` / `watchPosition`, `Linking.addEventListener`), sinks, and summaries.

## Verification

Domain-organized L1 integration and `256 KiB`-stack tests live in [`tests/integration/`](tests/integration/main.rs) (`metro_and_stack`, `rn_bridge_surface`, `rn_lifecycle_and_channels`, `rn_split_decompile`, `rn_turbomodule_and_webview`):

```sh
./scripts/run-capped.sh cargo test -p erek-model-rn --no-default-features
./scripts/run-capped.sh cargo test -p erek-model-rn --no-default-features --features analysis
./scripts/run-capped.sh cargo test -p erek-model-rn --no-default-features --features decompile
./scripts/run-capped.sh cargo test -p erek-model-rn --all-features
```
