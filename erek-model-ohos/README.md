# `erek-model-ohos`

OpenHarmony / HarmonyOS NEXT platform model pack for `erek` (`ADR-26` §3, `ADR-27`, `#109`, `#125`).

`erek-model-ohos` layers OpenHarmony Stage/FA lifecycle, ArkUI V1/V2 reactive state, `AppStorage` / `LocalStorage` channels, OHMUrl / OHPM specifier semantics, and ArkTS host `BridgeSurface` extraction (`UITurboModule`, `emitDeviceEvent`, `callRNFunction`) cleanly on top of the engine-neutral `erek-ir` foundation—with capability-scoped `analysis`, `taint`, and `decompile` features and zero cross-model (`erek-model-rn`) dependencies. Core analysis and decompilation passes remain 100% framework-agnostic and monomorphic (`0` `dyn Trait`) on hot solver loops.

---

## Dependency Ring & Feature Flags

- **Foundation (`--no-default-features`)**: `erek-ir` only (`#![forbid(unsafe_code)]`, zero `*-sys`) — compiles `ohmurl` (`OhmUrl`, `OhmUrlKind`).
- **Feature `analysis`**: enables `dep:erek-analysis` + `dep:serde_json` (`OHOS_SPECIFIER_POLICY`, `bridge`, `lifecycle`, `reactive`, `OhosAnalysisModel`, `OhosChannelDomains`).
- **Feature `taint` *(default)***: implies `analysis` + `dep:erek-taint` (`OhosPlatformModel`, `OhosNameRules`, `OhosBridgeHostNameRules`, `ohos_platform_model`, `ohos_bridge_host_platform_model`, `ohos_preset`, `ohos_sources`, `ohos_sinks`, `ohos_summaries`).
- **Feature `decompile`**: enables `dep:erek-decompile` (`ArkUiDecompileExtension`, `arkui_emit_options`, `OHOS_SPLIT_POLICY`).

---

## Module Layout

| Module | Feature Gate | Key Exports | Responsibility |
| :--- | :--- | :--- | :--- |
| `ohmurl` | *(always)* / `analysis` | `OhmUrl`, `OhmUrlKind`, `OHOS_SPECIFIER_POLICY` *(analysis)* | Zero-allocation parser for `&N` normalized OHMUrls, `@bundle:`, `@package:`, `@app:`, `@ohos.*`, `@kit.*`, `@hms.*`, `@arkts.*`, `@system.*`, and `@native:`, plus specifier resolution hooks for `ModuleLinkTable`. |
| `bridge` | `analysis` | `OhosAnalysisModel`, `OHOS_BRIDGE_HOST_CONTEXT`, `extract_ohos_bridge_surface`, `extract_ohos_bridge_surface_in_range` | Extracts ArkTS `UITurboModule` / `TurboModule` exports, factory bindings, `emitDeviceEvent`, and `callRNFunction` event emissions into generic `erek_analysis::bridge::BridgeSurface` descriptors for `link_bridge_modules` / `CompositePlatform`. |
| `lifecycle` | `analysis` | `discover_components`, `parse_manifest_src_entries`, `plan_ohos_entry_model`, `synthesize_ohos_harness`, `OHOS_HARNESS_FUNC`, `OHOS_WANT_GLOBAL`, `OHOS_CONTEXT_GLOBAL` | Iterative JSON5 `module.json5` / `router_map.json` entry extraction, `UIAbility` / `*ExtensionAbility` / `AbilityStage` / `ViewPU` / `ViewV2` discovery, and synthetic `__erek_ohos_harness__` entry generation. |
| `reactive` | `analysis` | `build_ohos_reactive_index`, `build_ohos_reactive_index_with_lex_env`, `build_ohos_reactive_index_with_lex_env_and_channels`, `OhosChannelDomains`, `OHOS_APP_STORAGE_CHANNEL`, `OHOS_LOCAL_STORAGE_CHANNEL`, `OHOS_CHANNEL_CANARY_POLICY` | Pre-indexed monomorphic `ReactiveModelIndex` builder covering `ObservedProperty*PU` / `SynchedProperty*` wrappers, `@Observed` / `@Track`, dynamically bound `AppStorage` / `LocalStorage` channel domains, `LazyForEach`, `ViewV2`, and gated RNOH host-context / SDK sealing edges. |
| `taint` | `taint` | `OhosPlatformModel`, `OhosNameRules`, `OhosBridgeHostNameRules`, `ohos_platform_model`, `ohos_bridge_host_platform_model`, `ohos_preset`, `apply_ohos_preset`, `attach_ohos_model`, `ohos_sources`, `ohos_sinks`, `ohos_summaries` | Pluggable `TaintPlatformModel` & `PlatformNameRules` implementations (pure standalone `OhosNameRules` plus explicit `OhosBridgeHostNameRules` for hybrid RNOH `TurboModule` hosts), dynamic `ChannelRegistry` binding, `@ohos.*` / `@kit.*` framework summaries, and the curated OpenHarmony IFDS taint preset. |
| `decompile` | `decompile` | `ArkUiDecompileExtension`, `arkui_extension`, `arkui_emit_options`, `OHOS_SPLIT_POLICY` | Recovers `@Entry` / `@Component struct` declarations, `@State` / `@Prop` / `@Link` / `@Provide` / `@Consume` / `@StorageLink` properties, declarative `build() { ... }` UI trees, and `.ets` path layouts. |

---

## Usage Examples

### Lifecycle, Host Bridge Surface, Reactive PTA & IFDS Taint

```rust
use std::sync::Arc;

use erek_analysis::AnalysisPlatform;
use erek_analysis::callgraph::CallGraph;
use erek_analysis::dataflow::pta::{PtaConfig, analyze_with_links_and_roots};
use erek_analysis::module_link::ModuleLinkTable;
use erek_ir::Module;
use erek_model_ohos::{
    OHOS_CHANNEL_CANARY_POLICY, OHOS_SPECIFIER_POLICY, OhosAnalysisModel,
    build_ohos_reactive_index, ohos_preset, plan_ohos_entry_model, synthesize_ohos_harness,
};
use erek_taint::run_taint;

pub fn analyze_ohos_bundle(module: &Module, module_json5: Option<&str>) {
    // 1. Link ESM / OHMUrl / OHPM specifiers, inspect host bridge exports, and synthesize harness:
    let init_links = ModuleLinkTable::build_with_policy(module, None, OHOS_SPECIFIER_POLICY);
    let _bridge = OhosAnalysisModel::new().extract_bridge_surface(module, &init_links);
    let _plan = plan_ohos_entry_model(module, &init_links, module_json5);

    let mut aug = module.clone();
    let harness = synthesize_ohos_harness(&mut aug, &init_links, module_json5);
    let links = ModuleLinkTable::build_with_policy(&aug, harness.func, OHOS_SPECIFIER_POLICY);

    // 2. Build ArkUI / AppStorage / LocalStorage reactive index & points-to analysis:
    let reactive = Arc::new(build_ohos_reactive_index(&aug, &links));
    let base_cg = CallGraph::build_with_reactive(&aug, &links, &reactive);
    let pta_cfg = PtaConfig {
        harness_func: harness.func,
        reactive_model: Some(reactive),
        canary_policy: OHOS_CHANNEL_CANARY_POLICY,
        ..PtaConfig::default()
    };
    let _pta = analyze_with_links_and_roots(&aug, &links, &base_cg, &pta_cfg, None);

    // 3. Run the curated OpenHarmony / ArkUI IFDS taint preset (via OhosPlatformModel):
    let cfg = ohos_preset();
    let _report = run_taint(module, &cfg);
}
```

### ArkTS / ArkUI Decompilation (`feature = "decompile"`)

```rust,ignore
use erek_decompile::{EmitOptions, decompile_module, decompile_module_split};
use erek_ir::Module;
use erek_model_ohos::decompile::{OHOS_SPLIT_POLICY, arkui_emit_options};

pub fn emit_arkui_sources(module: &Module) {
    // `arkui_emit_options()` configures both `arkui_extension()` and `OHOS_SPLIT_POLICY`:
    let opts = arkui_emit_options();
    let _single = decompile_module(module, &opts);
    let _split = decompile_module_split(module, &opts);

    // Or OHMUrl multi-file splitting without ArkUI struct sugar:
    let plain_split_opts = EmitOptions {
        split_policy: Some(OHOS_SPLIT_POLICY),
        ..EmitOptions::default()
    };
    let _plain_split = decompile_module_split(module, &plain_split_opts);
}
```
