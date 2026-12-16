//! Hermes V1 (`v99`) SSA [`erek_ir::Module`] → `.hbc` lowerer and bytecode rewriter.
//!
//! Lowers any valid dynamic [`erek_ir::Module`]—lifted from Meta Hermes `.hbc` (`v84`–`v99`),
//! cross-engine OpenHarmony/ArkCompiler `.abc`, or synthesized programmatic IR—into a
//! deterministic (`N20`) Hermes V1 ([`erek_hbc::isa::HbcVersion::V99`]) `.hbc` binary accepted
//! by upstream `hermes` and `hbcdump` ([`lower_to_hbc_v99`],
//! [`lower_to_hbc_v99_with_options`], [`lower_to_hbc_builder_v99`]):
//!
//! 1. **Coroutine-to-V1-State-Machine Pass (`coroutine_lower`)**:
//!    - **Zero-copy V1 preservation (`Cow::Borrowed`)**: recognizes already-lowered V1
//!      coroutines (`__erek_hbc_create_generator` / `__erek_hbc_spawn_async`) without cloning
//!      the module, emitting native `HbcOp::CreateGenerator`,
//!      `GetBuiltinClosure("HermesBuiltin.spawnAsync") + Call4`, and `ThrowIfThisInitialized`
//!      with [`erek_hbc::FuncKind::Generator`] / [`erek_hbc::FuncKind::Async`] and
//!      [`erek_hbc::ProhibitInvoke::ProhibitConstruct`].
//!    - **Legacy & cross-engine state-machine lowering**: transforms Legacy HBC (`v84`–`v96`),
//!      `.abc`, and standalone IR [`erek_ir::FunctionKind::Generator`] /
//!      [`erek_ir::FunctionKind::Async`] suspension functions (`SuspendGenerator` /
//!      `ResumeGenerator` / `GetResumeMode` and `Await` / `AwaitUncaught` /
//!      `AsyncFunctionEnter` / `AsyncResolve` / `AsyncReject`) into V1 outer lexical wrappers
//!      paired with inner `(this, action, value)` state-machine steppers.
//! 2. **Dominance-Tree CSSA Register Allocation & `SHLocals` Frame Layout (`regalloc`,
//!    `copy_resolve`, [`erek_ir::regalloc`], [`erek_ir::parallel_copy`])**:
//!    - Colors SSA live ranges in iterative `DomTree` preorder
//!      ([`erek_ir::regalloc::DomColorer`], Hack–Grund–Goos chordal coloring with zero
//!      materialized $O(V^2)$ interference graph).
//!    - Enforces Boissinot CSSA **`N21` zero-copy exception edges** via partitioned
//!      post-definition and block-entry write-through stores
//!      ([`erek_ir::regalloc::HandlerStorePlan`]), never splitting or scheduling copies onto
//!      exceptional CFG edges.
//!    - Sequentializes normal-edge parallel copies via
//!      [`erek_ir::parallel_copy::resolve_parallel_copies`] with Kahn chain peeling and
//!      reserved `r0` cycle breaking, stages `Reg8` (`0..=255`) operands through low scratch
//!      registers `r1..=r5` with automatic `MovLong` widening for high `Reg32` (`> 255`)
//!      homes, tracks mutable lexical environments / lazy `arguments` / `[self, home_object]`
//!      class closures in dedicated `Reg8` slots, and reserves exact V1 `SHLocals` caller
//!      frame tails (`max_call_argc + CALLER_EXTRA_REGISTERS_AT_END_V98`).
//! 3. **Exhaustive V1 Instruction Selection, Layout & Container Pooling (`isel`, `layout`,
//!    `pool`, `module_lower`)**:
//!    - Selects V1 opcodes across all `125` [`erek_ir::Op`] variants with **`0` wildcard
//!      arms**, rejecting [`erek_ir::Dialect::StaticArkTS`] ops explicitly with
//!      [`LowerError::UnsupportedInstruction`].
//!    - Flattens RPO basic blocks with fallthrough `Jmp` elision, deduplicated normal-edge
//!      parallel-copy trampolines, and inner-first `HBCExceptionHandlerInfo` intervals.
//!    - Emits `BytecodeFileHeader`, deduplicated identifier/literal string tables (preserving
//!      lone UTF-16 surrogates), `BigInt` and compiled `RegExp` pools, iterative V1
//!      `ShapeTable` + `SLD` literal buffers, `UIntSwitchImm` / `StringSwitchImm` jump tables,
//!      dense inline-cache indices (`0..=254`, saturating at `0xFF` /
//!      [`erek_hbc::V1_PROPERTY_CACHING_DISABLED`] uncached sentinel), `CjsModuleEntry`
//!      (`Dynamic` filename & `Static` Metro `module_id`) and `FunctionSourceEntry` tables,
//!      `v99` SLEB128 [`erek_hbc::HbcDebugInfo`], and SHA-1 footers via
//!      [`erek_hbc::HbcBuilder`].

mod copy_resolve;
mod coroutine_lower;
mod error;
mod isel;
mod layout;
mod module_lower;
mod pool;
mod regalloc;

pub use error::{LowerError, LowerOptions, LowerStats};
pub use module_lower::{lower_to_hbc_builder_v99, lower_to_hbc_v99, lower_to_hbc_v99_with_options};
