//! Bidirectional Meta Hermes Bytecode (`.hbc` `v84`–`v99`) ↔ [`erek_ir::Module`]
//! SSA lifter and Hermes V1 (`v99`) bytecode lowerer.
//!
//! Unifies the Hermes-to-IR and IR-to-Hermes conversion pipelines in 100% pure Safe Rust
//! (`#![forbid(unsafe_code)]`) with zero recursion (iterative heap workstacks verified on
//! `256 KiB` threads) and `N20` bit-exact determinism across runs and worker counts:
//!
//! # Pipeline Overview
//!
//! - [`lift`] — lifts decoded [`erek_hbc::HbcFile`] containers across Legacy Hermes
//!   (`v84`, `v85`, `v89`, `v90`, `v94`, `v96`) and Hermes V1 (`v98`, `v99`) into verified
//!   [`erek_ir::Module`] (`Dialect::DynamicEcma`) SSA graphs ([`lift_hbc`],
//!   [`lift_hbc_with_options`], [`lift_hbc_report`]):
//!   - Preserves unpaired UTF-16 surrogates losslessly via raw CESU-8/WTF-8 symbols,
//!     `BigInt` / `RegExp` pools, bounded `SLD` buffers ([`DEFAULT_MAX_SLD_ELEMENTS`]),
//!     V1 `ShapeTable` + `PutOwnBySlotIdx` / `GetOwnBySlotIdx` property recovery across
//!     loop-header `Phi`s, and CommonJS / Metro [`erek_ir::ModuleRecord`]s.
//!   - Supports non-mutating forensic recovery on `&HbcFile` ([`LiftOptions::forensic`],
//!     reporting deterministic [`LiftDiagnostic`]s in [`LiftOutput::diagnostics`]) and
//!     opt-in external [`erek_ir::InstId`] → [`erek_ir::BytecodeSpan`] provenance capture
//!     ([`LiftOptions::capture_bytecode_spans`], returned in [`LiftOutput::bytecode_spans`]).
//! - [`lower`] — lowers any valid dynamic [`erek_ir::Module`] (lifted from `.hbc` `v84`–`v99`,
//!   cross-engine `.abc`, or synthesized IR) into a deterministic (`N20`) Hermes V1
//!   (`HbcVersion::V99`) `.hbc` binary ([`lower_to_hbc_v99`],
//!   [`lower_to_hbc_v99_with_options`], [`lower_to_hbc_builder_v99`]):
//!   1. **Coroutine-to-V1-State-Machine Pass**: preserves already-lowered V1 coroutines on a
//!      zero-copy `Cow::Borrowed` fast path (`CreateGenerator`,
//!      `GetBuiltinClosure("HermesBuiltin.spawnAsync") + Call4`, and `ThrowIfThisInitialized`
//!      with `FuncKind::{Generator, Async}` / `ProhibitConstruct`), while transforming Legacy
//!      HBC (`v84`–`v96`) and `.abc` `FunctionKind::{Generator, Async}` suspension functions
//!      into V1 outer lexical wrappers + inner `(this, action, value)` state-machine steppers.
//!   2. **Dominance-Tree CSSA Register Allocation & `SHLocals` Frame Layout**: colors SSA
//!      values in iterative `DomTree` preorder ([`erek_ir::regalloc::DomColorer`]) with
//!      Boissinot CSSA `N21` zero-copy exception edges, Kahn parallel-copy cycle breaking
//!      (`r0`), low `Reg8` staging (`r1..=r5` + `MovLong` auto-widening), and exact V1
//!      `SHLocals` caller frame reservation
//!      (`max_call_argc + CALLER_EXTRA_REGISTERS_AT_END_V98`).
//!   3. **Exhaustive V1 Instruction Selection & Container Pooling**: selects V1 opcodes across
//!      all `125` [`erek_ir::Op`] variants (`0` wildcards, rejecting
//!      [`erek_ir::Dialect::StaticArkTS`] ops explicitly with
//!      [`LowerError::UnsupportedInstruction`]), and emits `ShapeTable` + `SLD` buffers,
//!      `UIntSwitchImm` / `StringSwitchImm`, `0xFF` uncached IC indices, CJS/Metro module
//!      tables, and `v99` `HbcDebugInfo`.

#![forbid(unsafe_code)]
#![deny(missing_docs)]
#![cfg_attr(not(test), deny(clippy::unwrap_used))]

pub mod lift;
pub mod lower;

pub use lift::{
    DEFAULT_MAX_SLD_ELEMENTS, LiftDiagnostic, LiftDiagnosticKind, LiftError, LiftOptions,
    LiftOutput, lift_hbc, lift_hbc_report, lift_hbc_with_options,
};
pub use lower::{
    LowerError, LowerOptions, LowerStats, lower_to_hbc_builder_v99, lower_to_hbc_v99,
    lower_to_hbc_v99_with_options,
};
