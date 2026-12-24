# EREK

[![CI](https://github.com/erek-rs/erek/actions/workflows/ci.yml/badge.svg)](https://github.com/erek-rs/erek/actions/workflows/ci.yml)
[![Static Core Oracle](https://github.com/erek-rs/erek/actions/workflows/static-core-oracle.yml/badge.svg)](https://github.com/erek-rs/erek/actions/workflows/static-core-oracle.yml)
[![Release](https://github.com/erek-rs/erek/actions/workflows/release.yml/badge.svg)](https://github.com/erek-rs/erek/actions/workflows/release.yml)
[![codecov](https://codecov.io/github/erek-rs/erek/graph/badge.svg)](https://codecov.io/github/erek-rs/erek)

A high-performance 100% Safe Rust toolkit for inspecting, disassembling, assembling, optimizing, rewriting, statically analyzing, and decompiling **OpenHarmony / HarmonyOS NEXT ArkCompiler (`.abc`)** and **Meta Hermes / React Native (`.hbc`, `v84`–`v99`)** bytecode and mobile application packages (`.hap`, `.hsp`, `.app`, `.hqf`, `.apk`, `.aab`, `.ipa`, and hybrid RNOH bundles).

---

## Features

- **Multi-Container & Dual-Engine Codecs (`erek-pkg`, `erek-abc`, `erek-hbc`)**:
  - 100% pure Safe Rust readers **and** `.abc` / `v99` `.hbc` / ZIP writers (`#![forbid(unsafe_code)]`, zero workspace or C/C++ dependencies) for `.hap`/`.hsp`/`.app`/`.hqf`/`.apk`/`.aab`/`.ipa` packages, `.abc` containers (`60B` dynamic `0.0.0.2`/`0.0.0.3`/`9.0.0.0`–`24.0.0.0` + `64B`/`72B` static `0.0.0.5`/`0.0.0.6`/`0.1.0.7`, `erek_abc` + `erek_abc::isa`), and Meta Hermes `.hbc` containers (`v84`–`v99`, `erek_hbc` + `erek_hbc::isa`, including V1 `12B` `SmallFuncHeader`, `V98Variant::{Early, Release}`, `ShapeTable`, `UIntSwitchImm` / `StringSwitchImm`, SLD literal pools, UTF-16/ASCII string tables, RegExp bytecode, `DebugInfo` `v84`–`v99`, and FIPS 180-4 footer SHA-1), with zero-copy `Arc<[u8]>` spans and `DecodeMode::{Strict, Forensic}`.
  - Byte-identical `.pa` disassembler (`erek dis` on `.abc`, `7,435/7,435` dynamic + `324/324` & `etsstdlib.abc` static vs. upstream `ark_disasm`), bidirectional dynamic (`.language ECMAScript`) & static ArkTS 1.2 (`.language eTS`, `0.0.0.6`–`0.1.0.7`) `.pa` assembler (`erek asm`), and `hbcdump`-compatible `.hasm` disassembler (`erek dis` on `.hbc`).
- **Frontend-Neutral `125`-Op SSA IR & Dual-Engine Rewriters (`erek-ir`, `erek-abc-ir`, `erek-hbc-ir`, `erek-opt`)**:
  - Flat-arena `SymbolTable` & `HashTable`-backed `ConstPool`, built-in Braun SSA construction (`erek_ir::ssa_build`) + dominance-tree CSSA register allocation (`erek_ir::regalloc`), bit-identical parallel dynamic/static `.abc` & `.hbc` (`v84`–`v99`) SSA lifting, `Effects`-driven dynamic ECMAScript & fixed-width `Dialect::StaticArkTS` optimization (`Peephole`, `SCCP`, `ADCE` + `CfgSimplify`, `CopyProp`, intra-module `inline`), dynamic & ArkTS 1.2 static `.abc` lowering (`erek-abc-ir`, verified on `ark_verifier` + live `ark` VM across `324/324` corpus fixtures and all `11,470` functions of `etsstdlib.abc`), and **`v99`-pinned Hermes V1 `.hbc` lowering (`erek-hbc-ir`)** with legacy-coroutine-to-V1-state-machine transformation (`erek rewrite`).
- **Interprocedural Static, Cross-Module & Cross-Bridge Taint Analysis (`erek-analysis`, `erek-taint`, `erek-model-ohos`, `erek-model-rn`)**:
  - Engine-neutral iterative Semi-NCA dominators, ECMA-262 & `std.core`/`std.interop` builtin fact registry, cursor-driven IFDS tabulation with shared `IfdsResult` CSR, `3`-rung alias & `k=1` whole-module pointer analysis (`PTA`), dynamic 16-slot `ChannelDomain` / `ChannelRegistry`, and generic cross-VM `BridgeSurface` (`link_bridge_modules`) + `CompositePlatform` paired with orthogonal **OpenHarmony (`erek-model-ohos`, `--preset ohos`, including dynamic ArkTS 1.1 ↔ static ArkTS 1.2 `ESValue`/`JSRuntime` hybrid interop)** and **React Native / Metro (`erek-model-rn`, `--preset rn`)** domain model packs (automatic `--preset rnoh` composition over `.hap` `resources/rawfile/*.hbc` ↔ `ets/*.abc` ArkTS `UITurboModule` / `emitDeviceEvent` ↔ `@ohos.*` with zero Cartesian-product glue crates).
- **JS / TS, ArkTS 1.2, Metro & ArkUI Decompiler (`erek-decompile`, `erek-model-ohos/decompile`, `erek-model-rn/decompile`)**:
  - Three-stage expression, control-flow, and state-machine (`function*`, `async`, `async*`, `yield*`, `for await..of`, including Hermes V1 `CreateGenerator` / `spawnAsync` stepper state machines and `static_core` `0.1.0.7` ArkTS 1.2 coroutines) recovery across dynamic/static `.abc` (`1,536/1,536` corpus + `3,533/3,533` `test262` dynamic Dream Gates, `324/324` `ets2panda`/`ark_verifier`/`ark` `static_dream_gate` = `24/24` curated + `300/300` `upstream_runtime`, incl. `323/323` runnable VM checks + `1` compile/verify-only harness) and `.hbc` (`v84`/`v89`/`v96`/`v98`/`v99` `hermesc`/`hermes` `6,833/6,833` Dream Gate, zero divergences across all four Dream Gates) with deduplicated instruction-weight batching, `--split-modules` multi-file bundle recovery (`OHOS_SPLIT_POLICY` & `RN_SPLIT_POLICY` over `ClassRole::ModuleRecord` and static package namespaces), and pluggable `--arkui` `@Component` / `@ComponentV2 struct` reconstruction (`DecompileExtension`).

---

## Workspace Crates

| Crate | Description |
| :--- | :--- |
| [`erek`](erek/README.md) | Unified zero-feature Safe Rust SDK facade re-exporting all 12 workspace library crates plus terminal-free `info` / `dis` / `asm` / `decompile` / `analyze` / `taint` / `rewrite` pipelines and the bounded-memory interactive `session::Session` engine (`PoolConfig`, `PipelineObserver`) |
| [`erek-abc`](erek-abc/README.md) | Zero-dependency pure-Rust ArkCompiler `.abc` codec: dynamic & static (`0.0.0.6`–`0.1.0.7`) `isa`, `Strict`/`Forensic` container reader, deterministic `Builder` / `StaticAbcBuilder` / `encode` writers, `StringPool`, and dynamic/static `pandasm` `.pa` layer |
| [`erek-hbc`](erek-hbc/README.md) | Zero-dependency pure-Rust Meta Hermes `.hbc` (`v84`–`v99`) codec: `isa` (`202`-op `HbcOp`, `CodeSlice` switch codec, Fenwick encoder, `HbcBuiltin`), `Strict`/`Forensic` reader, `ShapeTable`/SLD/RegExp/`DebugInfo`, SHA-1, `v99` `HbcBuilder`, and `.hasm` disassembler |
| [`erek-pkg`](erek-pkg/README.md) | Pure-Rust magic-byte container unpacker, stored ZIP writer, and module partitioner for `.hap` / `.hsp` / `.app` / `.hqf` / `.apk` / `.aab` / `.ipa` & hybrid RNOH packages |
| [`erek-ir`](erek-ir/README.md) | Self-contained `125`-op SSA IR kernel: Semi-NCA `DomTree`/`PostDominators`, `UseDefChains`, `ssa_build` (Braun SSA + CFG partitioner), `regalloc` (CSSA dominance-tree coloring), `FuncBuilder`, `collections`, and verifier |
| [`erek-abc-ir`](erek-abc-ir/README.md) | Bidirectional dynamic (`9.0.0.0`–`24.0.0.0`, plus `0.0.0.2` legacy lift) & static ArkTS 1.2 (`0.0.0.6`–`0.1.0.7`) `erek_abc::File` ↔ `erek_ir::Module` SSA lifter, in-place rewriter, and bytecode lowerer |
| [`erek-hbc-ir`](erek-hbc-ir/README.md) | Bidirectional `erek_hbc::HbcFile` (`v84`–`v99`) ↔ `erek_ir::Module` SSA lifter and Hermes V1 `v99` coroutine state-machine & `SHLocals` bytecode lowerer |
| [`erek-opt`](erek-opt/README.md) | Dynamic ECMAScript & fixed-width `Dialect::StaticArkTS` SSA optimization passes (`Peephole`, `SCCP`, `ADCE`, `CopyProp`, `inline`) |
| [`erek-analysis`](erek-analysis/README.md) | Engine-neutral IFDS solver, ECMA-262 builtin facts, Rung `0`–`2` alias/PTA, call graph, `ModuleLinkTable` (`SpecifierPolicyChain`), `EntryPlan`, dynamic `ChannelDomain(u8)` `ReactiveModelIndex`, and generic cross-VM `bridge` (`BridgeSurface`, `AnalysisPlatform`, `link_bridge_modules`) |
| [`erek-taint`](erek-taint/README.md) | Engine-neutral access-path IFDS taint analyzer, ECMA-262 callback-gap summaries, `TaintPlatformModel`, `CompositePlatform`, and 16-domain `ReactiveTaintIndex` |
| [`erek-decompile`](erek-decompile/README.md) | Engine-neutral bytecode → JS/TS decompiler (Ramsey labeled-block structuring, `.abc` & Hermes V1 coroutine folds, `SplitPathPolicy`, `ClassRole::ModuleRecord` splitting, `DecompileExtension`) |
| [`erek-model-ohos`](erek-model-ohos/README.md) | OpenHarmony / HarmonyOS NEXT domain pack (`analysis` / `taint` / `decompile`): `OhmUrl`/OHPM policy, `UIAbility` lifecycle harness, ArkUI V1/V2 reactive model, ArkTS host `BridgeSurface` extraction, `ohos` taint preset, and `--arkui` decompile sugar |
| [`erek-model-rn`](erek-model-rn/README.md) | React Native / Metro domain pack (`analysis` / `taint` / `decompile`): `__d`/`__r` Metro module recovery, `RN_SPECIFIER_POLICY`, RN lifecycle harness, RN guest `BridgeSurface` extraction, `rn` taint preset, and `RN_SPLIT_POLICY` |
| [`erek-cli`](erek-cli/README.md) | Thin `erek` command-line binary & stdio JSON-RPC 2.0 MCP server (`erek mcp`, `clap`, terminal formatting, `mimalloc`, `[profile.dist]` fat-LTO) backed solely by `erek` |

---

## Building & Quick Start

Requires only a stable Rust toolchain (`1.88+`, Edition 2024) and standard host linker (`cc`): `--no-default-features` compiles **zero C and zero C++ crates** across the entire workspace (`default` in `erek-cli` enables only the optional `mimalloc` allocator), and no ArkCompiler or Hermes C++ compiler, Git submodules, Ruby, `bindgen`, or `libclang` are needed at build time. Vendored C++17 differential oracles live in the excluded [`oracles/abc-cpp/`](oracles/abc-cpp/abc-cpp-oracle/README.md) workspace (`./scripts/test-local.sh oracle`).

```sh
cargo build --release -p erek-cli

# Inspect or disassemble an .abc/.hbc file or .hap/.app/.apk/.ipa package directly
./target/release/erek info app.hap
./target/release/erek dis app.apk -o index.android.hasm

# Decompile merged OpenHarmony or React Native Metro bundles into source trees
./target/release/erek decompile app.hap --split-modules --arkui -o out_ohos/
./target/release/erek decompile app.apk --split-modules -o out_rn/

# Run OpenHarmony, React Native, or hybrid RNOH cross-bridge taint analysis
./target/release/erek taint app.hap --all --link-modules --preset ohos --json
./target/release/erek taint app.apk --preset rn --json
./target/release/erek taint rnoh_app.hap --all --preset rnoh --json

# Optimize and rewrite .abc or .hbc (v84..v99 -> Hermes V1 v99) bytecode with verification
./target/release/erek rewrite input.abc --opt --check -o optimized.abc
./target/release/erek rewrite index.android.bundle --opt --check -o index.v99.hbc

# Launch the bounded-memory stdio JSON-RPC 2.0 MCP server for AI agents / IDE hosts
./target/release/erek mcp
```

---

## Testing & Documentation

Local verification runs natively with **zero Docker / OrbStack dependency**:

```sh
./scripts/test-local.sh quick      # Fast fmt + clippy + unit tests (<5s incremental)
./scripts/test-local.sh full       # Full L1 static gates + synthetic workspace suite (<15s)
./scripts/test-local.sh oracle        # Optional C++17 differential .abc oracle suite (oracles/abc-cpp)
./scripts/test-local.sh hbc-oracle    # Live Hermes CLI (v84/v89/v96/v98/v99) + 7,706-fixture Dream & v99 Rewrite Gates
./scripts/test-local.sh static-oracle # Live OpenHarmony static_core 0.1.0.7 CLI (ets2panda/ark/ark_disasm/ark_verifier) Dream, Asm, Rewrite & Hybrid Taint Gates
./scripts/test-local.sh all           # Full L1 + local offline corpus suites (.abc + .hbc + static)
```

Cross-OS builds (`6` 64-bit + `3` 32-bit targets), nightly Rust/C++ `ASan+UBSan` and `TSan` sanitizer gates, `llvm-cov` coverage, host-native Hermes CLI & OpenHarmony `static_core` `0.1.0.7` CLI Dream Gates, and Docker-backed `ark_js_vm` / `es2abc` oracle comparisons run across the **`24`-job CI pipeline** (`.github/workflows/ci.yml`) and **`Static Core Oracle`** workflow (`.github/workflows/static-core-oracle.yml`).

- [**API & Architecture Reference (`docs.rs/erek` / `cargo doc --workspace --no-deps`)**](https://docs.rs/erek) — Full subsystem architecture, invariants (`T1`–`T10`, `X1`–`X5`, `N*`), and `ADR-01`–`ADR-27` registry ([`erek/src/lib.rs`](erek/src/lib.rs))
- [**Contributor & Agent Guide (`AGENTS.md`)**](AGENTS.md) — Dependency ring, mandatory engineering invariants, vendor codegen & FFI firewall, and CI/release pipeline

## License

Apache-2.0.
