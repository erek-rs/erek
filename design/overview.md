# Architecture Overview

`erek` is a 100% pure-Rust toolkit for inspecting, disassembling, assembling, optimizing, rewriting, analyzing, and decompiling **OpenHarmony / HarmonyOS NEXT ArkCompiler (`.abc`)** and **Meta Hermes / React Native (`.hbc`, `v84`–`v99`)** bytecode and mobile application packages (`.hap`, `.hsp`, `.app`, `.hqf`, `.apk`, `.aab`, `.ipa`, and hybrid RNOH packages), backed by isolated C++17 (`.abc`) and Hermes CLI (`.hbc`) differential oracle suites.

---

## 1. Layered Workspace Architecture

The default Cargo workspace comprises **15 pure-Rust packages** (`14` library/CLI crates + `erek-workspace` integration tests) organized around a strict one-way dependency ring separating `.abc`/`.hbc`/ZIP container codecs (`erek-abc`, `erek-hbc`, `erek-pkg`) and orthogonal OS/framework model packs (`erek-model-ohos`, `erek-model-rn`) from the engine-neutral semantic SSA IR and core analysis/decompile engines (with vendored C++17 `.abc` oracles isolated in the excluded `oracles/abc-cpp/` nested workspace):

```mermaid
flowchart TD
    CLI["erek-cli (thin erek binary + mimalloc)"]
    SDK["erek (zero-feature Rust SDK facade + pipelines)"]
    PKG["erek-pkg (.hap/.app/.apk/.aab/.ipa)"]
    MOD_OH["erek-model-ohos (OHOS/ArkUI/OhmUrl + host bridge)"]
    MOD_RN["erek-model-rn (RN/Metro/TurboModule + guest bridge)"]
    DEC["erek-decompile (JS/TS + Split + DecompileExtension)"]
    TNT["erek-taint (IFDS + ECMA-262 summaries + CompositePlatform)"]
    ANA["erek-analysis (Builtins / IFDS / PTA / CallGraph / Bridge)"]
    OPT["erek-opt (Peephole / SCCP / ADCE / CopyProp / Inline)"]
    ABC_IR["erek-abc-ir (File <-> IR lift & lower)"]
    HBC_IR["erek-hbc-ir (HbcFile <-> IR lift & v99 lower)"]
    IR["erek-ir (125-op SSA IR + ssa_build + regalloc + Verifier)"]
    ABC["erek-abc (.abc isa + decode / encode / pandasm)"]
    HBC["erek-hbc (.hbc isa + decode / v99 HbcBuilder / .hasm)"]

    CLI --> SDK
    SDK --> PKG & ABC & HBC & IR & ABC_IR & HBC_IR & OPT & ANA & TNT & DEC & MOD_OH & MOD_RN
    MOD_OH --> IR & ANA & TNT & DEC
    MOD_RN --> IR & ANA & TNT & DEC
    DEC --> IR
    TNT --> IR & ANA
    ANA --> IR
    OPT --> IR
    ABC_IR --> ABC & IR
    HBC_IR --> HBC & IR
```

### Crate Responsibilities

| Crate | Role |
| :--- | :--- |
| `erek` | Unified zero-feature Safe Rust SDK facade re-exporting all 12 library crates plus terminal-free container ingestion, `PoolConfig`, `PipelineObserver`, `taint.toml` / preset wiring, and `info`/`dis`/`asm`/`decompile`/`analyze`/`taint`/`rewrite` pipelines |
| `erek-abc` | Zero-dependency pure Safe Rust ArkCompiler `.abc` codec: dynamic & static (`0.0.0.6`–`0.1.0.7`) `isa`, `.abc` `decode` & `ItemContainer` `encode` (`Builder` + `StaticAbcBuilder`), lossless MUTF-8 `StringPool`, and dynamic/static `pandasm` `.pa` disassembler/assembler |
| `erek-hbc` | Zero-dependency pure Safe Rust Meta Hermes `.hbc` (`v84`–`v99`) codec: `isa` (`202`-op `HbcOp`, `CodeSlice` switch codec, Fenwick encoder, `HbcBuiltin`), `.hbc` `decode`, `ShapeTable`/SLD/RegExp/`DebugInfo`, FIPS 180-4 SHA-1, `v99` `HbcBuilder`, and `.hasm` disassembler |
| `oracles/abc-cpp` | Excluded C++17 differential oracle workspace (`erek-abc-isa-sys`, `erek-abc-file-sys`, `abc-cpp-oracle`) |
| `erek-pkg` | Pure-Rust, zero-C magic-byte unpacker, stored ZIP writer, and module partitioner for `.hap`, `.hsp`, `.app`, `.hqf`, `.apk`, `.aab`, `.ipa`, and hybrid RNOH packages |
| `erek-ir` | Self-contained `125`-op SSA IR kernel (`Module`, `Op`, `Effects`, `Ty`, `TryRegion`, `FrameAbi`, `ssa_build` CFG + Braun SSA, `regalloc` CSSA dominance-tree coloring, `dom`/`graph`/`scc`/`usedef`, `FuncBuilder`, `verify_module`) |
| `erek-abc-ir` | Bidirectional dynamic (`9.0.0.0`–`24.0.0.0`, plus `0.0.0.2` legacy lift) & static ArkTS 1.2 (`0.0.0.6`–`0.1.0.7`) `File ↔ Module` bridge: entity/literal/module lifting (`lift`) and dynamic/static CSSA register allocation, `acc`-as-cache & typed `isel`, RPO layout, IC-slot sync, and `u16` entity compaction (`lower`) |
| `erek-hbc-ir` | Bidirectional `HbcFile ↔ Module` bridge: `v84`–`v99` lifting (`lift`) and Hermes V1 `v99` coroutine-to-state-machine lowering, `SHLocals` coloring, and V1 `isel` (`lower`) |
| `erek-opt` | `Module → Module` dynamic ECMAScript & fixed-width `Dialect::StaticArkTS` SSA passes: `Peephole`, `Sccp`, `Adce` + `CfgSimplify`, `CopyProp`, and opt-in intra-module `inline` |
| `erek-analysis` | Engine-neutral static analysis library: Semi-NCA dominators, ECMA-262 `builtins`, `ConstStringAnalysis`, IFDS solver, Rung `0`/`1`/`2` alias/PTA ladder, `CallGraph`, `ModuleLinkTable` (`SpecifierPolicyChain`), `EntryPlan` (`lifecycle`), dynamic 16-slot `ChannelDomain(u8)` `ReactiveModelIndex`, and generic cross-VM `bridge` (`BridgeSurface`, `AnalysisPlatform`, `link_bridge_modules`) |
| `erek-taint` | Engine-neutral access-path IFDS taint engine, ECMA-262 builtin & callback-gap summary library, prototype family resolver, `TaintPlatformModel` / `PlatformNameRules`, `CompositePlatform`, and 16-domain `ReactiveTaintIndex` |
| `erek-decompile` | Engine-neutral three-stage bytecode → JS/TS decompiler with `.abc` & Hermes V1 async/generator folds, `SplitPathPolicy` + `ClassRole::ModuleRecord` `--split-modules` tree recovery, and `DecompileExtension` syntax-sugar hooks |
| `erek-model-ohos` | OpenHarmony / HarmonyOS NEXT model pack (`analysis` / `taint` / `decompile`): `OhmUrl` (`OHOS_SPECIFIER_POLICY`), `NameCache` (`arkguard` `nameCache.json` gray-box restoration), `UIAbility`/`ExtensionAbility` `plan_ohos_entry_model`, ArkUI V1/V2 `build_ohos_reactive_index`, ArkTS host `BridgeSurface` extraction, `@ohos.*`/`@kit.*` `ohos_preset()`, and `--arkui` `@Component struct` sugar |
| `erek-model-rn` | React Native / Metro model pack (`analysis` / `taint` / `decompile`): `recover_metro_modules` (`__d`/`__r`), `RN_SPECIFIER_POLICY`, `synthesize_rn_harness`, `build_rn_reactive_index`, RN guest `BridgeSurface` extraction, `rn_preset()`, and `RN_SPLIT_POLICY` |
| `erek-cli` | Thin `erek` CLI (`clap` parsing, `stdout`/`stderr` text & JSON rendering, `mimalloc`, `[profile.dist]` fat-LTO) depending solely on `erek` |

---

## 2. Primary Data-Flow Pipelines

- **Inspection & Extraction**: `.hap/.app/.apk/.aab/.ipa` → `erek-pkg` → `.abc` / `.hbc` → `erek-{abc,hbc}::decode` → `erek info`
- **Disassembly & Pandasm Round-Trip**: `.abc` → `pandasm::emit_file` (`erek dis`, `.pa`) ↔ `pandasm::parse_file` + `encode` (`erek asm`); `.hbc` → `disassemble_hbc` (`erek dis`, `.hasm`)
- **Dual-Engine Bytecode Rewriting**: `.abc` → `decode` → `lift_file` → `verify_module` → `[optimize_module]` → `erek_abc_ir::rewrite_file` → `encode`; `.hbc` (`v84`–`v99`) → `HbcFile::decode` → `lift_hbc` → `verify_module` → `[optimize_module]` → `erek_hbc_ir::lower_to_hbc_v99` (`erek rewrite`)
- **Static, Cross-Module & Cross-Bridge Taint Analysis**: `.abc` / `.hbc` / container → `decode` → `lift_{file,hbc}` → `[recover_metro_modules | merge_ir_modules / link_bridge_modules + synthesize_{ohos,rn}_harness]` → `erek-analysis` / `erek-taint::run_taint` (`erek analyze`, `erek taint --preset {ohos|rn|rnoh}`)
- **Decompilation**: `.abc` / `.hbc` / container → `decode` → `lift_{file,hbc}` → `[recover_metro_modules]` → `erek-decompile::{decompile_module, decompile_module_split}` (`erek decompile [--ts] [--split-modules] [--arkui]`)

---

## 3. Supported Bytecode Format Versions

| Engine & Format Version | SDK / Origin | Status in `erek` |
| :--- | :--- | :--- |
| **ArkCompiler** `0.0.0.2` | OpenHarmony 3.2 / 4.0 pre-freeze (`ecma.*` prefixed ISA) | **Supported (Read / Lift / Analyze / Taint / Decompile)** via `erek-abc-isa::decode_legacy` + `erek-abc-lift` |
| **ArkCompiler** `9.0.0.0`–`24.0.0.0` | API 9–24 (`OpenHarmony-v7.0-Release` pin, incl. `20+ MB` `--merge-abc`) | **Full Support** (`decode`, `encode`, `dis`, `asm`, `lift`, `opt`, `lower`, `decompile`, `analyze`, `taint`) |
| **Meta Hermes** `v84`–`v96` | React Native `0.69`–`0.77` & RNOH Legacy Hermes `.hbc` (`v84`, `v85`, `v89`, `v90`, `v94`, `v96`) | **Full Support (`#110`, `#111`)** (`decode`, `.hasm` `dis`, `lift`, `opt`, `lower_to_hbc_v99` `rewrite`, `decompile`, `--split-modules`, `analyze`, `taint` `rn`/`rnoh`) |
| **Meta Hermes V1** `v98`–`v99` | React Native `0.78+` / Static Hermes V1 (`v98` Early/Release & `v99`) | **Full Support (`#111`)** (`decode`, `v99` `HbcBuilder` `encode`, `.hasm` `dis`, `lift`, `opt`, `lower_to_hbc_v99` `rewrite`, V1 coroutine `decompile`, `analyze`, `taint` `rn`/`rnoh`) |
| **ArkCompiler** `0.0.0.6`–`0.1.0.7` (`STATIC`) | ArkTS 1.2 (`static_core` / `ets2panda` statically typed bytecode, `ets/modules_static.abc` & hybrid `.hap`; `0.0.0.5` classified/inspected) | **Full Support (`#36`, `#62`–`#69`, `#137`)** (`decode`, `encode`, `.language eTS` `dis` & `asm`, `lift`, `verify_module`, fixed-width `opt`, `rewrite`/`lower`, CHA/PTA `analyze`, `ESValue`/`ANI` cross-dialect `taint`, typed ArkTS 1.2 & `--arkui` `decompile`) |
