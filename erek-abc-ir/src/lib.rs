//! Bidirectional ArkCompiler / OpenHarmony (`.abc`) ↔ [`erek_ir::Module`] SSA IR
//! lifter, container-preserving binary rewriter, and bytecode lowerer (`ADR-26`,
//! `ADR-27`, `#125`, `#148`).
//!
//! `erek-abc-ir` bridges decoded `.abc` containers ([`erek_abc`]) and the
//! engine-neutral SSA IR ([`erek_ir`]) in both directions across dynamic
//! ECMAScript / ArkTS 1.1 ([`erek_ir::Dialect::DynamicEcma`]: modern
//! `9.0.0.0`–`24.0.0.0` and legacy `0.0.0.2`) and static ArkTS 1.2
//! ([`erek_ir::Dialect::StaticArkTS`]: `static_core` `0.0.0.6`–`0.1.0.7`):
//!
//! - [`lift`] — Format-aware `.abc` → [`erek_ir::Module`] / [`LiftOutput`] /
//!   [`LiftedAbc`] lifter ([`lift_file`], [`lift_file_with_options`],
//!   [`lift_file_report`], [`lift_lossless`], [`lift_static_file`],
//!   [`lift_static_file_with_options`]):
//!   1. **Two-pass entity reservation & `N20` bit-identical Rayon parallel lifting**:
//!      pre-reserves [`erek_ir::ClassId`] and [`erek_ir::FuncId`] (`== MethodIdx`)
//!      slots and maps file-global [`erek_abc::FieldIdx`] handles to class-local
//!      `(`[`erek_ir::ClassId`]`, `[`erek_ir::FieldId`]`)` pairs alongside
//!      [`erek_ir::ClassData`] headers, ES module records, and `StringId → Sym`
//!      memos before lifting method bodies in bounded contiguous windows across
//!      Rayon workers, replaying encounter-ordered global table mutations
//!      sequentially via [`erek_ir::IdRemapper`], and dropping each window's
//!      fragments immediately (`#84`, `#166`).
//!   2. **CFG, exact try boundaries & Braun SSA ([`erek_ir::ssa_build`])**:
//!      splits instruction streams at jump/fallthrough leaders, exact
//!      `[try_start, try_end)` boundaries, catch-handler entries, and
//!      handler-liveness-aware pre-throw protected register writes (`sta*` / `mov*`
//!      writing registers live into an enclosing catch handler, `R2-C1`, `R2-D1`);
//!      synthesizes zero-predecessor `pre_entry` trampolines when offset `0` has
//!      incoming edges; wires [`erek_ir::EdgeKind::Exceptional`] edges strictly from
//!      throwing protected blocks (`ADR-24`); seeds handler `acc` with
//!      [`erek_ir::ValueDef::ExceptionParam`] (`N13`) and `v[num_vregs + i]` with
//!      [`erek_ir::ValueDef::Param`]; sweeps unreachable islands (`N18`); and
//!      attaches LNP debug line, column, and local-variable scope extents.
//!   3. **Non-mutating forensic recovery, bytecode span provenance & wire fidelity**:
//!      [`LiftOptions::forensic`] strips unexpected bodies on
//!      external/abstract/native declarations, degrades missing or empty concrete
//!      bodies to external stubs, and filters out-of-bounds, empty-try, or
//!      handler-less `TryBlock` / `CatchBlock` entries on `&File` while reporting
//!      [`LiftDiagnostic`]s;
//!      [`LiftOptions::capture_bytecode_spans`] populates an external
//!      [`erek_ir::BytecodeProvenance`] side table of genuine method-relative
//!      `[start_pc, end_pc)` wire byte offsets (decoding lazy `MethodSpan` /
//!      `StaticMethodSpan` bodies once during body translation and consulting
//!      recorded `MethodBody::wire_offsets` on eager `Decoded` bodies); and
//!      [`lift_lossless`] captures private `.abc` wire-tag provenance in
//!      [`LiftedAbc`].
//! - [`lower`] — Format-aware [`erek_ir::Module`] / [`LiftedAbc`] →
//!   [`erek_abc::File`] / [`erek_abc::MethodBody`] lowerer and container-preserving
//!   binary rewriter ([`lower_lossless`], [`rewrite_lossless`],
//!   [`rewrite_lossless_owned`], [`rewrite_file`], [`rewrite_file_owned`],
//!   [`lower_module`], [`lower_module_with_options`], [`lower_module_bodies`]):
//!   1. **Pre-coloring emission fusion**: folds single-use expansion chains
//!      (`DefineFunc → AllocClosure`, constant index loads, `undefined` global-load
//!      defaults, `JumpEqz`/`JumpNez + CondBranch`, and on
//!      [`erek_ir::Dialect::StaticArkTS`] `StaticCompare + CondBranch` into
//!      `jeq*`/`jne*`/`jlt*`/`jle*`/`jgt*`/`jge*` plus handler-safe adjacent
//!      `NewObject + CallStatic(<ctor>)` into `initobj*`) before register coloring.
//!   2. **Dominance-tree CSSA register allocation & `N21` zero-copy exception edges
//!      ([`erek_ir::regalloc`], [`erek_ir::parallel_copy`])**: isolates `Phi` webs
//!      into Conventional SSA, colors live ranges in iterative `DomTree` preorder
//!      with zero $O(V^2)$ interference matrix, pins incoming parameters at
//!      `v[num_vregs .. num_vregs + num_args]`, reserves `u4`/`u8` low scratch
//!      registers and contiguous `<= 255` `*range` argument windows, emits
//!      width-exact parallel-copy moves (`mov`, `mov.64`, `mov.obj`, `mov.dyn`)
//!      with cycle-breaking temporaries on `Normal` edges, and schedules
//!      write-through CSSA stores (`HandlerStorePlan`) so zero instructions execute
//!      on VM exception edges.
//!   3. **Accumulator-cached instruction selection, RPO layout & `u16` entity compaction**:
//!      selects narrow and `wide.*` opcodes with physical `acc` tracking, orders
//!      8-bit IC slots ahead of 16-bit slots (`N71`) while synchronizing
//!      `MethodBody::ic_size` / `_ESSlotNumberAnnotation` (`N73`), reconstructs
//!      `MethodDebugInfo` line/column tables, and compacts module-wide `u32`
//!      [`erek_ir::Sym`] / [`erek_ir::FuncId`] / [`erek_ir::ConstId`] handles into
//!      sorted per-method `u16` [`erek_abc::EntityRef`] and
//!      [`erek_abc::StaticEntityRef`] tables.
//!
//! # ArkTS 1.1 ↔ 1.2 Interop & Static OOP Metadata Boundary
//!
//! Static `.abc` containers (`0.0.0.6`–`0.1.0.7`) lift into
//! [`erek_ir::Dialect::StaticArkTS`] while preserving complete class hierarchies
//! (`super_class`, `interfaces`, array component descriptors, and primitive
//! `lda.type` pseudo-classes) so downstream analyses resolve [`erek_ir::Op::CallStatic`]
//! directly and [`erek_ir::Op::CallVirt`] via Class Hierarchy Analysis (`CHA`) and
//! receiver allocation narrowing (`Op::NewObject` / `Op::CheckCast`). In hybrid
//! OpenHarmony packages combining dynamic `ets/modules.abc` and static
//! `ets/modules_static.abc`, lifted modules preserve exact
//! `Lstd/interop/ESValue;`, `Lstd/interop/js/JSRuntime;`,
//! `Lstd/interop/js/DynamicFunction;`, `Modifiers::NATIVE` ANI method signatures,
//! and `Larkui/annotations/*` metadata across the 1.1 ↔ 1.2 VM boundary.

#![forbid(unsafe_code)]
#![deny(missing_docs)]
#![cfg_attr(not(test), deny(clippy::unwrap_used))]

mod fidelity;
pub mod lift;
pub mod lower;

pub use lift::{
    LiftDiagnostic, LiftDiagnosticKind, LiftError, LiftOptions, LiftOutput, LiftedAbc, lift_file,
    lift_file_report, lift_file_with_options, lift_lossless, lift_static_file,
    lift_static_file_with_options,
};
pub use lower::{
    LowerError, LowerOptions, lower_lossless, lower_module, lower_module_bodies,
    lower_module_with_options, rewrite_file, rewrite_file_owned, rewrite_lossless,
    rewrite_lossless_owned,
};
