//! **EREK** (**E**CMAScript **R**everse **E**ngineering **K**it) — unified
//! zero-feature Safe Rust SDK facade for OpenHarmony / HarmonyOS NEXT
//! ArkCompiler (`.abc`) and Meta Hermes / React Native (`.hbc` `v84`–`v99`)
//! bytecode inspection, SSA intermediate representation, static taint analysis,
//! rewriting, interactive session navigation, and decompilation (`#125`, `#148`).
//!
//! # Layered 14-Crate Workspace Architecture
//!
//! `erek` sits at the top of a strict one-way, `#![forbid(unsafe_code)]`,
//! zero-C/C++ default workspace separating binary container codecs
//! ([`abc`], [`hbc`], [`pkg`]) and orthogonal platform model packs
//! ([`model_ohos`], [`model_rn`]) from the self-contained semantic SSA IR
//! ([`ir`]) and engine-neutral optimization, analysis, taint, and decompilation
//! engines:
//!
//! - **[`pkg`] (`erek-pkg`)** — zero-dependency PKZIP unpacker, stored ZIP
//!   writer, IEEE 802.3 CRC-32 & decompression-bomb [`pkg::Limits`] guard, and
//!   magic-byte payload partitioner across `.hap`, `.hsp`, `.app`, `.hqf`,
//!   `.apk`, `.aab`, `.ipa`, and hybrid RNOH archives.
//! - **[`abc`] / [`abc_isa`] (`erek-abc`)** — zero-dependency ArkCompiler `.abc`
//!   container reader & `ItemContainer` writer (`Builder` + `StaticAbcBuilder`),
//!   dual-bucket lossless MUTF-8 [`abc::StringPool`] (6-byte CESU-8 + lone-surrogate
//!   raw bucket), dynamic & static `pandasm` `.pa` disassembler/assembler, and
//!   table-driven `Bytecode` / `StaticBytecode` codecs with Fenwick branch
//!   relaxation.
//! - **[`hbc`] / [`hbc_isa`] (`erek-hbc`)** — zero-dependency Meta Hermes `.hbc`
//!   (`v84`–`v99`) reader, `v99` [`hbc::HbcBuilder`] writer, `202`-op `HbcOp`
//!   & `CodeSlice` switch codec, `ShapeTable` / SLD / RegExp / `DebugInfo`
//!   parsers, FIPS 180-4 SHA-1 verifier, and `.hasm` disassembler.
//! - **[`ir`] (`erek-ir`)** — self-contained semantic SSA IR kernel (`Module`,
//!   `Op`, two-tier derived `Effects`, `Ty`, `TryRegion`, `FrameAbi`,
//!   `Dialect::{DynamicEcma, StaticArkTS}`, packed `ConstPool` / `ConstView`,
//!   `ConstMethodIndex`, `BytecodeProvenance`, `SymbolOverlay`, `ssa_build`
//!   Braun SSA, `regalloc` Hack–Grund–Goos dominance-tree CSSA coloring,
//!   Georgiadis Semi-NCA `DomTree`, `query::peel_value`, and `verify_module`).
//! - **[`abc_ir`] (`erek-abc-ir`)** — bidirectional dynamic (`0.0.0.2` lift,
//!   `9.0.0.0`–`24.0.0.0` lift & lower) and static ArkTS 1.2 (`0.0.0.6`–`0.1.0.7`
//!   lift & lower) `.abc` ↔ [`ir::Module`] bridge with explicit lossless
//!   container-rewrite fidelity ([`abc_ir::LiftedAbc`]), accumulator-as-cache
//!   instruction selection, IC-slot sync, and per-method `u16` entity compaction.
//! - **[`hbc_ir`] (`erek-hbc-ir`)** — bidirectional `.hbc` (`v84`–`v99` lift ->
//!   `v99` lower) ↔ [`ir::Module`] bridge with coroutine-to-state-machine
//!   lowering and `SHLocals` register coloring.
//! - **[`opt`] (`erek-opt`)** — `Effects`-driven dynamic ECMAScript & fixed-width
//!   `Dialect::StaticArkTS` SSA passes (`peephole`, `sccp` with FDLIBM
//!   `ecma_pow` & canonical `NaN`, `dce` + `CfgSimplify`, `copyprop`, and opt-in
//!   intra-module `inline`).
//! - **[`decompile`] (`erek-decompile`)** — engine-neutral three-stage JS / TS /
//!   typed ArkTS 1.2 decompiler with generator/`async`/`for await` state-machine
//!   folds, Ramsey (*ICFP* 2022) forward labeled-block merges, `--split-modules`
//!   bundle tree recovery, 3-way [`decompile::SourceAnchor`]s, and snapshot-reusable
//!   [`decompile::PreparedDecompile`].
//! - **[`analysis`] (`erek-analysis`)** — ECMA-262 `builtins`, streaming
//!   `ModuleLinkTable` & [`analysis::module_link::ModuleOriginMap`], factored
//!   sparse two-phase IFDS solver, adaptive `1-CFA`/`0-CFA` Rung `0`/`1`/`2`
//!   points-to analysis, `ClosedDispatchIndex`, 16-slot `ChannelDomain`
//!   reactive modeling, `Outcome` / `CancelToken`, and cross-VM `bridge`
//!   ([`analysis::bridge::try_link_bridge_modules`]).
//! - **[`taint`] (`erek-taint`)** — access-path IFDS taint engine, ECMA-262 &
//!   callback-gap summaries, prototype resolver, and [`taint::platform::CompositePlatform`].
//! - **[`model_ohos`] (`erek-model-ohos`)** — OpenHarmony / HarmonyOS NEXT
//!   semantic pack (`OhmUrl`, `NameCache` display overlay & semantic restoration,
//!   `UIAbility`/`ExtensionAbility` lifecycle harness, ArkUI V1/V2 reactive &
//!   `@Component struct` sugar, `ESValue`/`ANI` 1.1↔1.2 interop, and `@ohos.*` /
//!   `@kit.*` taint preset).
//! - **[`model_rn`] (`erek-model-rn`)** — React Native / Metro / Hermes semantic
//!   pack (`recover_metro_modules` `__d`/`__r`, `RN_SPECIFIER_POLICY`, RN
//!   lifecycle & `TurboModule`/`NativeModules`/`DeviceEventEmitter` guest bridge,
//!   `RN001`–`RN008` taint preset, and `RN_SPLIT_POLICY`).
//!
//! # Supported Bytecode Formats & Versions
//!
//! | Engine & Format Version | Origin | Capabilities |
//! | :--- | :--- | :--- |
//! | **ArkCompiler `.abc` `0.0.0.2`** | OpenHarmony 3.2 / 4.0 pre-freeze (`ecma.*` legacy ISA) | `decode_legacy`, `info`, `dis`, `lift`, `analyze`, `taint`, `decompile` (`encode` rejected upstream) |
//! | **ArkCompiler `.abc` `9.0.0.0`–`24.0.0.0`** | OpenHarmony / HarmonyOS API 9–24 dynamic ECMAScript/TS/ArkTS 1.1 (`--merge-abc`) | Full (`decode`, `encode`, `.pa` `dis` & `asm`, `lift`, `opt`, `lower`/`rewrite`, `decompile`, `analyze`, `taint`, `session`) |
//! | **ArkCompiler `.abc` `0.0.0.6`–`0.1.0.7`** | ArkTS 1.2 `static_core` / `ets2panda` statically typed bytecode (`0.0.0.5` classified, rejected pre-`MIN_VERSION`) | Full (`decode`, `encode`, `.language eTS` `dis` & `asm`, `lift`, fixed-width `opt`, `lower`/`rewrite`, CHA/PTA `analyze`, `ESValue`/`ANI` `taint`, typed ArkTS 1.2 `decompile`, `session`) |
//! | **Meta Hermes `.hbc` `v84`–`v96`** | React Native `0.69`–`0.77` & RNOH Legacy Hermes (`v84`, `v85`, `v89`, `v90`, `v94`, `v96`) | Full (`decode`, `.hasm` `dis`, `lift`, `opt`, `v99` `rewrite`, `decompile`, `--split-modules`, `analyze`, `rn`/`rnoh` `taint`, `session`) |
//! | **Meta Hermes V1 `.hbc` `v98`–`v99`** | React Native `0.78+` / Static Hermes V1 (`v98` Early/Release & `v99`) | Full (`decode`, `v99` `HbcBuilder` `encode`, `.hasm` `dis`, `lift`, `opt`, `v99` `rewrite`, V1 coroutine `decompile`, `analyze`, `rn`/`rnoh` `taint`, `session`) |
//!
//! *Explicit Anti-Goals*: Non-ECMAScript VM targets (DEX/JVM, WASM, Dart AOT,
//! Lua, native `.so` / `shermes` C output), stack-VM frontends (QuickJS, PrimJS),
//! V8 `.jsc` heap snapshots, and delta-form `~HBC_MAGIC` bundles without base
//! reconstruction terminate at typed boundary diagnostics.
//!
//! # Primary Data-Flow Pipelines & SDK Modules
//!
//! - **[`error`]** — word-sized [`ErekError`] (`size_of::<ErekError>() == size_of::<usize>()`),
//!   [`ErrorKind`], [`error::ErrorStage`], [`error::ErrorCode`], typed `#[source]`
//!   cause chains, and serializable [`error::Diagnostic`].
//! - **[`input`]** — magic-byte container/bytecode ingestion ([`input::load`],
//!   [`input::load_one`], [`input::load_bytes`], [`input::load_one_bytes`]),
//!   [`input::load_name_cache`], and Windows/APFS-safe case-folded path containment.
//! - **[`lift`]** — [`lift::LiftRequest`] ([`lift::CapacityPolicy`],
//!   [`lift::RecoveryPolicy`]), forensic method/handler stubbing, opt-in
//!   [`ir::BytecodeProvenance`] capture, and eager release of raw/decoded buffers.
//! - **[`preset`]** — `"ohos"` / `"rn"` / `"rnoh"` [`TaintPreset`]s, shared
//!   [`preset::rnoh_composite_platform`], and `taint.toml` configuration parser.
//! - **[`observer`]** — terminal-free [`PipelineObserver`] ([`ForensicWarning`],
//!   [`PhaseTiming`], [`CollectedDiagnostics`]), caller-owned `8 MiB`-stack
//!   [`PoolConfig`], and [`PoolExec`] ([`ir::exec::Executor`]; zero writes to
//!   `stdout`/`stderr`, zero global allocator or global Rayon pool mutation).
//! - **[`pipeline`]** — one-shot `info`, `dis`, `asm`, `decompile`, `analyze`,
//!   `taint`, and `rewrite` pipelines returning typed reports and
//!   [`pipeline::WrittenArtifact`] / [`pipeline::SplitWriteStats`].
//! - **[`session`]** — bounded-memory `Send + Sync` [`session::Session`] with
//!   `22 GiB` soft-budget [`session::AdmissionController`], immutable snapshots,
//!   merge-safe scoped [`session::FuncRef`] / [`session::DocumentRef`] /
//!   [`session::FindingRef`] handles, zero-relift display overlays vs derived
//!   semantic restoration, 5-way [`session::SelectionQuery`] anchor resolution,
//!   and sync/async cancellable taint scans for GUI and MCP hosts.
//!
//! # Core Architectural Invariants & `N*` Tag Reference
//!
//! Every crate in `erek` enforces workspace-wide **zero recursion** (iterative
//! heap workstacks safe on `256 KiB` stacks), **bit-exact determinism (`N20`)**,
//! **checked untrusted-input arithmetic** (zero non-test `unwrap()`), and
//! **explicit soundness floors** (loud decompiler fallback comments and
//! conservative `UnknownCallees` / `Completion::BudgetExceeded` analysis
//! degradation). Historical invariant tags referenced across crate comments map
//! to:
//!
//! | Tag | Architectural Contract |
//! | :--- | :--- |
//! | `S1` / `N2` | Method identity is container entity handle -> [`ir::FuncId`], never raw method-name string matching |
//! | `S2` / `B4` | Dynamic `.abc` lowering reserves low-register (`v0..v255`) range/scratch windows (`S2`) and treats `acc` purely as an `isel` cache (`B4`, never a register color) |
//! | `N10` / `N11` / `N13` / `N18` / `N21` / `X1`–`X5` | RPO places catch handlers after entry and DCE/reachability traverse the exception-augmented CFG (`N10`, `N18`); lexical `TryRegion.protected` coverage (`N11`, `X5`) vs throwing-only `EdgeKind::Exceptional` `Block.preds` (`X1`–`X4`); catch entry seeds `ExceptionParam` (`N13`) with **zero copies on exception edges (`N21`)** |
//! | `N15` / `N53` / `N57`–`N61` / `N65` | Class `.length` (`count`) preserved (`N15`), and distinct runtime semantics stay distinct in IR: `DefineSendableClass` vs `DefineClass` (`N53`), `CallKind::{Apply, NewSpread, SuperArrow, SuperSpread, SuperForwardAllArgs, ClassInit}`, `AllocArray`, `StoreOwnProp*`, `TryStoreGlobal` vs `StoreGlobal`, `DeleteProp` (`obj`, `key`) |
//! | `N20` | Bit-exact byte and text determinism across hash seeds, thread counts, OSes, and architectures (runtime session handle nonces and pointer-width `approx_heap_bytes` telemetry are outside `N20`) |
//! | `N23` / `N27` / `N45` / `N64` | Branch folding prunes dead phi inputs (`N23`); zero-predecessor reachable phis (`N27`) fail `verify_module`; SSA dominance holds over the augmented reachable CFG (`N45`, `N64`) |
//! | `N36`–`N42` | Canonical left-to-right IR `lhs OP rhs` (`N36`, Panda `vreg OP acc` confined to `erek-abc-ir`), `-0.0` bit fidelity (`N37`), handler-phi `Bottom` & nullish `==` (`N38`/`N41`), bitwise `~` (`N39`), IEEE-754 `===` & canonical `NaN` (`N40`), ECMA-262 `ToInt32`/`ToUint32` shifts (`N42`) |
//! | `N46` / `N52` | `erek-ir` stores table-local `ClassId`/`ConstId`/`FuncId`/`Sym` handles, never raw file offsets or wire widths |
//! | `N48` / `N50` | Single-point `Op::effects()` / `Op::effects_in(module)` semantics (`TryGetGlobal` may trap/throw; static `NewObject`/`LoadStaticField`/`StoreStaticField` preserve `<cctor>` first-use barriers) |
//! | `N55` / `N56` / `N62` / `N71` / `N73` | Loud `DebugInfoExtraction` on corrupt LNP (`N55`); `moduleRequestPhaseIdx` relocation (`N56`); content-keyed `LiteralArray` dedup (`N62`); 8-bit-first IC slots & `_ESSlotNumberAnnotation` sync (`N71`, `N73`) |
//! | `N66` / `N67` | Per-function `FrameAbi` (`[func][new.target][this]` dynamic `H <= 3`, Hermes `[this]` `H = 1`, static ArkTS `H = 0` static / `H = 1` instance) |
//! | `N68`–`N70` / `N74` / `N76`–`N80` | Coroutine `acc` modeling, generator/`async`/`for await..of` folds, `late_decl_fold`, tower de-absorption, loop-cut `try` structuring, and `effective_kind` body-evidence `async` detection (`N79`) |
//! | `N72` / `N75` / `N84` | Dual-bucket MUTF-8 lone-surrogate preservation (`N72`), `\uXXXX` decompiler escaping (`N75`), and `ark_disasm`-exact `%g` float formatting (`N84`) |
//! | `N81`–`N83` | C99 oracle FFI prefix+span string bounds (`N81`), payload-clamped element counts (`N83`), and block-terminal inliner pre-validation (`N82`) |
//! | `N8` / `N51` / `N54` *(repealed)* | Historical early hard-error workarounds retired once structural `typeSummaryOffset` (`N8`), `this_param_index` `ldthisby*`/`stthisby*` (`N51`), and `deprecated.defineclasswithbuffer` (`N54`) landed |
//!
//! # Architecture Decision Record (`ADR-01`–`ADR-27`) Registry
//!
//! | ADR | Decision Summary |
//! | :--- | :--- |
//! | `ADR-01` | Container-independent, dialect-aware SSA IR (`Dialect::{DynamicEcma, StaticArkTS}`, `SourceLang`, zero wire offsets or register-width opcodes) |
//! | `ADR-02` | Closed `erek_ir::Op` enum (`size_of::<Op>() <= 40`) with single-point `for_each_operand*` and two-tier `effects()` / `effects_in(module)` |
//! | `ADR-03` | Accumulator-as-cache (`AccContent`) `.abc` lowering (`B4`) with reserved `v0..v255` range/scratch slots (`S2`) |
//! | `ADR-04` | First-class exceptional CFG (`TryRegion`, pre-throw register-write block splits, `ExceptionParam`, zero copies on exception edges `N21`, augmented dominance) |
//! | `ADR-05` | Frontend-populated per-function `FrameAbi` & `Dialect` (`DYNAMIC_DEFAULT` `H = 3`, `L_ESCallTypeAnnotation;`, `HERMES_DEFAULT` `H = 1`, `for_static_arkts` `H = 0`/`1`) |
//! | `ADR-06` | Canonical left-to-right `lhs OP rhs` IR operand order and ECMA-262 `-0.0` / `NaN` / `ToInt32` numeric fidelity |
//! | `ADR-07` | Hard-error boundary strictly for unimplemented upstream opcodes (`UnsupportedFusedCompareBranch` on the 14 dead fused jump mnemonics, `UnsupportedSuperByIndex`) |
//! | `ADR-08` | Full read/lift/analyze/decompile support for legacy OpenHarmony `0.0.0.2` (`Bytecode::Deprecated*`), rejecting raw `0.0.0.2` container emission |
//! | `ADR-09` | Dual-bucket lossless MUTF-8 strings (`Arc<str>` UTF-8 + `RawMutf8` lone surrogates) and content-keyed `LiteralArray` dedup (`N62`) |
//! | `ADR-10` | Two-pass structural `.abc` container relocation (`_ESModuleRecord`, `_ESScopeNamesRecord`, `typeSummaryOffset`, nested literal arrays) and per-method `u16` entity/IC-slot compaction |
//! | `ADR-11` | `ark_disasm` byte-identical `.pa` disassembly (`0` corpus divergences) and lossless `.pa` assembly round-trip |
//! | `ADR-12` | Binary-only `#[global_allocator]` policy (`erek-cli` optional default `mimalloc`; library crates stay allocator-neutral) |
//! | `ADR-13` | Pure-Rust table-driven `.abc` ISA codec with deterministic (`N20`) Fenwick-tree branch relaxation and inverted-branch + `jmp.32` trampolines |
//! | `ADR-14` | Pure-Rust bounded DWARF/LNP debug-info state machine, opt-in `EncodeOptions { verify }`, and explicit container `Dialect` |
//! | `ADR-15` | Mandatory pure-Rust IEEE 802.3 CRC-32 verification and pre-allocation decompression-bomb `Limits` (`512 MiB` / `2 GiB`, `1032x` DEFLATE ratio) in [`pkg`] |
//! | `ADR-16` | Conservative dynamic `Op::effects()` baseline (coercing JS ops may trap/throw) with primitive-proven `Op::effects_in(module)` refinement for `Adce` |
//! | `ADR-17` | Flat `ConstId` literal arenas, shared Georgiadis–Tarjan–Werneck Semi-NCA `DomTree`, and boxed cold `DefineClassData` / `SwitchData` payloads |
//! | `ADR-18` | Typed `EntityRef` offset decoupling, exact `LiteralArray` element tags, and post-rewrite debug-PC reconstruction |
//! | `ADR-19` | First-class opcode variant fidelity, pure-Rust `libm` FDLIBM `ecma_pow`, canonical `0x7ff8_0000_0000_0000` `NaN`, and `[u64]` bitset liveness |
//! | `ADR-20` | Sound static-analysis floor (zero `> 512` cliffs), multi-frame IFDS uncaught-exception propagation, and guaranteed-terminating dual-env PTA with `Obj::Unknown` |
//! | `ADR-21` | Sound decompiler evaluation-order & `NaN`-safe condition structuring, iterative `256 KiB`-stack AST walkers, and portable Windows/APFS path containment |
//! | `ADR-22` | Hack–Grund–Goos dominance-tree CSSA register coloring, Ramsey (*ICFP* 2022) forward labeled-block merges, singleton-only heap strong kills, and workspace-wide zero recursion |
//! | `ADR-23` | Pure-Rust zero-copy `.abc` reader (`DecodeMode::{Strict, Forensic}`), flat droppable `HashTable<u32>` symbol/const indexes, zero-clone `PreparedModule`, and `N20` parallel lifting |
//! | `ADR-24` | Throwing-only `EdgeKind::Exceptional` `Block.preds`, `CoroutineIndex`, adaptive `1-CFA`/`0-CFA` `PtaSession`, `ClosedDispatchIndex`, and factored sparse two-phase IFDS |
//! | `ADR-25` | Dual-pillar bytecode scope (`.abc` + `.hbc` `v84`–`v99` + RNOH), zero-C++ default workspace, verbatim Hermes `.def`/`.h` spec bundles, and excluded `oracles/abc-cpp` |
//! | `ADR-26` | Single closed frontend-neutral `erek-ir`, width-erased `erek-hbc` ISA + `v99`-pinned HBC lowering (including coroutine-to-state-machine lowering), and `erek-analysis::builtins` |
//! | `ADR-27` | 14-crate standalone-usable ring, self-contained `erek-ir` kernel, dynamic `ChannelDomain` + generic `BridgeSurface` + `CompositePlatform` (zero `model-*` cross-deps), and zero-feature `erek` SDK facade |
//!
//! *(Retired early workarounds: `NestedLiteralArrayInAnnotation` `#32`, `Error::TypeSummaryOffset` `N8` `#38`, `UnsupportedDeprecatedDefineClassWithBuffer` `N54` `#38`, `UnsupportedAnnotationArrayType` `#38`, `UnsupportedThisByAccess` `N51` `#93`, raw `std::cerr` C++ shim logging `#38`, and `scripts/remote-test.sh` `#38`.)*

#![forbid(unsafe_code)]
#![deny(missing_docs)]
#![cfg_attr(not(test), deny(clippy::unwrap_used))]

pub use erek_abc as abc;
pub use erek_abc::isa as abc_isa;
pub use erek_abc_ir as abc_ir;
pub use erek_analysis as analysis;
pub use erek_decompile as decompile;
pub use erek_hbc as hbc;
pub use erek_hbc::isa as hbc_isa;
pub use erek_hbc_ir as hbc_ir;
pub use erek_ir as ir;
pub use erek_model_ohos as model_ohos;
pub use erek_model_rn as model_rn;
pub use erek_opt as opt;
pub use erek_pkg as pkg;
pub use erek_taint as taint;

pub mod error;
pub mod input;
pub mod lift;
pub mod observer;
pub mod pipeline;
pub mod preset;
pub mod session;

pub use error::{ErekError, ErrorKind, Result};
pub use input::{ExtractedModule, InputModule, ModuleSelection};
pub use observer::{
    CollectedDiagnostics, DEFAULT_WORKER_STACK_BYTES, ExecOptions, ForensicWarning, NoopObserver,
    PhaseTiming, PipelineObserver, PoolConfig, PoolExec,
};
pub use preset::TaintPreset;

/// Magic header bytes of an OpenHarmony / Panda `.abc` container (`"PANDA\0\0\0"`).
pub const ABC_MAGIC: [u8; 8] = pkg::PANDA_MAGIC;

/// Little-endian 64-bit magic value of an execution-form Meta Hermes `.hbc` bundle.
pub const HBC_MAGIC: u64 = pkg::HBC_MAGIC_U64;

/// Little-endian 64-bit magic value of a delta-form Meta Hermes `.hbc` bundle (`!HBC_MAGIC`).
pub const HBC_DELTA_MAGIC: u64 = pkg::HBC_DELTA_MAGIC_U64;

/// Detected binary payload or archive format from leading wire magic bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PayloadFormat {
    /// OpenHarmony ArkCompiler `.abc` bytecode container with its 4-byte format version
    /// (when at least 16 header bytes are present: `[8B magic][4B checksum][4B version]`).
    Abc {
        /// Parsed 4-byte `.abc` container format version, if the slice has `>= 16` bytes.
        version: Option<[u8; 4]>,
    },
    /// Execution-form Meta Hermes `.hbc` bytecode bundle with its `u32` `BYTECODE_VERSION`
    /// (when at least 12 header bytes are present: `[8B magic][4B version]`).
    Hbc {
        /// Parsed 32-bit Hermes `BYTECODE_VERSION`, if the slice has `>= 12` bytes.
        version: Option<u32>,
    },
    /// Delta-prepped Meta Hermes `.hbc` bytecode bundle (`~HBC_MAGIC`).
    HbcDelta {
        /// Parsed 32-bit Hermes `BYTECODE_VERSION`, if the slice has `>= 12` bytes.
        version: Option<u32>,
    },
    /// PKZIP application archive (`.hap`, `.hsp`, `.app`, `.hqf`, `.apk`, `.ipa`).
    ZipArchive,
    /// Unrecognized or truncated byte slice.
    Unknown,
}

/// Classify a raw byte slice by its wire magic header without trusting file extensions.
#[must_use]
pub fn classify_payload(bytes: &[u8]) -> PayloadFormat {
    match pkg::classify_payload(bytes) {
        pkg::PayloadKind::Bytecode(pkg::BytecodeKind::Abc) => PayloadFormat::Abc {
            version: pkg::peek_abc_version(bytes),
        },
        pkg::PayloadKind::Bytecode(pkg::BytecodeKind::Hbc) => PayloadFormat::Hbc {
            version: pkg::peek_hbc_version(bytes),
        },
        pkg::PayloadKind::Bytecode(pkg::BytecodeKind::HbcDelta) => PayloadFormat::HbcDelta {
            version: pkg::peek_hbc_version(bytes),
        },
        pkg::PayloadKind::Zip => PayloadFormat::ZipArchive,
        pkg::PayloadKind::Unknown => PayloadFormat::Unknown,
    }
}

/// Inspect a single-module `.abc`, `.hbc`, or single-module ZIP container in memory.
pub fn info_bytes(
    bytes: &[u8],
    source_name: &str,
    verify: bool,
) -> Result<pipeline::info::InfoReport> {
    let module = input::load_one_bytes(bytes, source_name, ModuleSelection::Single)?;
    pipeline::info::report(&module, verify)
}

/// Disassemble a single-module `.abc`, `.hbc`, or single-module ZIP container to
/// `.pa` / `.hasm` text bytes in memory.
pub fn disassemble_bytes(bytes: &[u8], source_name: &str) -> Result<Vec<u8>> {
    let module = input::load_one_bytes(bytes, source_name, ModuleSelection::Single)?;
    pipeline::dis::disassemble_owned(module, ExecOptions::default(), &mut NoopObserver)
}

/// Decompile a single-module `.abc`, `.hbc`, or single-module ZIP container to
/// JavaScript / TypeScript / ArkTS in memory (pass [`pipeline::decompile::DecompileOptions::restoration`]
/// for optional OpenHarmony `arkguard` `NameCache` symbol restoration).
pub fn decompile_bytes(
    bytes: &[u8],
    source_name: &str,
    opts: pipeline::decompile::DecompileOptions,
) -> Result<decompile::DecompiledModule> {
    let module = input::load_one_bytes(bytes, source_name, ModuleSelection::Single)?;
    PoolConfig::run_with_jobs(None, || {
        pipeline::decompile::decompile_owned(
            module,
            opts,
            ExecOptions::default(),
            &mut NoopObserver,
        )
    })
}

/// Decompile a single-module `.abc`, `.hbc`, or single-module ZIP container into
/// an in-memory multi-file directory tree (`--split-modules`).
pub fn decompile_split_bytes(
    bytes: &[u8],
    source_name: &str,
    opts: pipeline::decompile::DecompileOptions,
) -> Result<decompile::SplitDecompiledModule> {
    let module = input::load_one_bytes(bytes, source_name, ModuleSelection::Single)?;
    PoolConfig::run_with_jobs(None, || {
        pipeline::decompile::decompile_split_owned(
            module,
            opts,
            ExecOptions::default(),
            &mut NoopObserver,
        )
    })
}

/// Run structural call-graph / dominator / pointer analysis on a single-module
/// `.abc`, `.hbc`, or single-module ZIP container in memory.
pub fn analyze_bytes(
    bytes: &[u8],
    source_name: &str,
    opts: pipeline::analyze::AnalyzeOptions,
) -> Result<pipeline::analyze::AnalyzeReport> {
    let module = input::load_one_bytes(bytes, source_name, ModuleSelection::Single)?;
    PoolConfig::run_with_jobs(None, || {
        pipeline::analyze::report_owned(module, opts, ExecOptions::default(), &mut NoopObserver)
    })
}

/// Run IFDS taint analysis on an `.abc`, `.hbc`, or multi-module ZIP container
/// (automatically linking multi-module and hybrid RNOH `.abc` + `.hbc` archives).
pub fn taint_bytes(
    bytes: &[u8],
    source_name: &str,
    opts: &pipeline::taint::TaintOptions,
) -> Result<pipeline::taint::TaintPipelineReport> {
    let selection = if input::is_container(bytes) {
        ModuleSelection::All
    } else {
        ModuleSelection::Single
    };
    let modules = input::load_bytes(bytes, source_name, selection)?;
    PoolConfig::run_with_jobs(None, || {
        pipeline::taint::report_linked_owned(
            modules,
            opts,
            ExecOptions::default(),
            &mut NoopObserver,
        )
    })
}

/// Rewrite a single-module `.abc`, `.hbc` (`v84`–`v99` -> `v99`), or single-module
/// ZIP container through `decode -> lift -> [opt] -> lower -> encode` in memory.
pub fn rewrite_bytes(
    bytes: &[u8],
    source_name: &str,
    opts: pipeline::rewrite::RewriteOptions,
) -> Result<pipeline::rewrite::RewrittenModule> {
    let module = input::load_one_bytes(bytes, source_name, ModuleSelection::Single)?;
    PoolConfig::run_with_jobs(None, || {
        pipeline::rewrite::rewrite_owned(module, opts, &mut NoopObserver)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classifies_abc_header_with_and_without_version() {
        let mut buf = Vec::from(ABC_MAGIC);
        assert_eq!(classify_payload(&buf), PayloadFormat::Abc { version: None });
        buf.extend_from_slice(&[0x11, 0x22, 0x33, 0x44]); // checksum
        buf.extend_from_slice(&[12, 0, 6, 0]); // version 12.0.6.0
        assert_eq!(
            classify_payload(&buf),
            PayloadFormat::Abc {
                version: Some([12, 0, 6, 0])
            }
        );
    }

    #[test]
    fn classifies_hbc_execution_and_delta_headers() {
        let mut hbc = Vec::from(HBC_MAGIC.to_le_bytes());
        assert_eq!(classify_payload(&hbc), PayloadFormat::Hbc { version: None });
        hbc.extend_from_slice(&99u32.to_le_bytes());
        assert_eq!(
            classify_payload(&hbc),
            PayloadFormat::Hbc { version: Some(99) }
        );

        let mut delta = Vec::from(HBC_DELTA_MAGIC.to_le_bytes());
        delta.extend_from_slice(&96u32.to_le_bytes());
        assert_eq!(
            classify_payload(&delta),
            PayloadFormat::HbcDelta { version: Some(96) }
        );
    }

    #[test]
    fn classifies_zip_and_unknown_inputs() {
        assert_eq!(
            classify_payload(b"PK\x03\x04\x14\x00"),
            PayloadFormat::ZipArchive
        );
        assert_eq!(
            classify_payload(b"PK\x05\x06\x00\x00"),
            PayloadFormat::ZipArchive
        );
        assert_eq!(classify_payload(b""), PayloadFormat::Unknown);
        assert_eq!(classify_payload(b"console.log(1);"), PayloadFormat::Unknown);
    }
}
