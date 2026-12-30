//! # `erek_abc_ir::lift` — lift converter: `erek_abc::File` → `erek_ir::Module`
//!
//! Format-aware lifting layer (`ADR-23`, `ADR-24`, `ADR-26`, `#66`, `#84`, `#148`)
//! that translates decoded `.abc` containers ([`erek_abc::File`]) into the
//! format-independent SSA IR ([`erek_ir::Module`]). Alongside [`crate::lower`],
//! this module forms the boundary between the `.abc`/ISA container layer and the
//! semantic IR:
//!
//! 1. **Two-Pass Entity Reservation & Bit-Identical Parallel Lifting (`#84`, `ADR-23`)** —
//!    Pass 1 pre-reserves [`ClassId`] and [`FuncId`] (`== MethodIdx`) slots and
//!    maps file-global [`erek_abc::FieldIdx`] handles to class-local
//!    `(`[`ClassId`]`, `[`FieldId`]`)` pairs in deterministic container declaration
//!    order while building a dense `StringId → Sym` memo (`#72`). Pass 2a publishes
//!    every [`erek_ir::ClassData`] header (`role`, `module_record`, `scope_names`,
//!    `annotations`, `fields`, and `methods`) plus standalone
//!    [`erek_ir::Module::module_records`] (`D3`, `#107`) — and on
//!    `Dialect::Static` (`0.0.0.6`–`0.1.0.7`) pre-registers external/array/primitive
//!    stub classes, validates acyclic `super_class` + `interfaces` hierarchies via
//!    an iterative 3-color workstack (`LiftError::CyclicClassHierarchy`), and
//!    preserves `Op::CallStatic` / `Op::CallVirt` CHA metadata, `Modifiers::NATIVE`
//!    ANI declarations, and `Lstd/interop/ESValue;` / `JSRuntime` interop carriers
//!    (`#66`, `#67`). Pass 2b/2c partitions method bodies into bounded
//!    contiguous windows (`4,096` methods / `262,144` bytecodes, `#166`),
//!    translates each window across Rayon workers ([`LiftOptions::parallel`]),
//!    replays per-method symbol, class, constant, and literal-array events
//!    sequentially via [`erek_ir::IdRemapper`], and drops the window's
//!    fragments immediately to produce a `100%`
//!    [`erek_ir::remap::modules_structurally_eq`] [`Module`] in bounded RSS.
//! 2. **CFG, Exact Try Boundaries & Handler-Liveness Pre-Write Splitting (`R2-C1`, `R2-D1`)** —
//!    Splits decoded [`erek_abc::isa::Bytecode`] and
//!    [`erek_abc::isa::StaticBytecode`] streams at jump/fallthrough leaders, exact
//!    `[try_start, try_end)` boundaries, catch-handler entries, and before any
//!    register write (`sta*` / `mov*`) following a throwing instruction inside a
//!    protected `try` range when that register is live into an enclosing catch
//!    handler. Whenever bytecode offset `0` has incoming jump or
//!    catch edges, method lifting synthesizes a pure zero-predecessor `pre_entry`
//!    trampoline so `blocks[0]` satisfies the entry invariant without perturbing
//!    standard functions.
//! 3. **Braun SSA & Throwing-Only Exceptional Seeding (`ADR-24`, [`erek_ir::ssa_build`])** —
//!    - Preserves full lexical `[try_start, try_end)` [`TryRegion::protected`] and
//!      [`Catch`] coverage whenever any protected block is reachable (`X5`) while
//!      wiring [`EdgeKind::Exceptional`] predecessor edges strictly from protected
//!      blocks containing throwing instructions (`#100`), followed by post-translation
//!      pruning of blocks that emitted zero throwing IR ops.
//!    - Seeds catch-handler `acc` with [`ValueDef::ExceptionParam`] (`N13`), entry
//!      parameters `v[num_vregs + i]` with [`ValueDef::Param`] (honoring
//!      [`erek_ir::FrameAbi`] across dynamic `[func][new.target][this]` and static
//!      `H = 0/1` conventions), and [`FunctionData::frame_init_consts`] with
//!      [`Const::Undefined`] / [`Const::Hole`] (dynamic) or [`Const::Null`] (static).
//!    - Constructs minimal SSA via iterative Braun on-the-fly block sealing
//!      (sealing remaining cyclic blocks in deterministic raw-block order, `N20`),
//!      sweeps unreachable dead islands (`N18`), runs iterative union-find +
//!      user-cascade trivial-phi elimination, and attaches LNP line, column,
//!      parameter-name, source-text, and local-variable scope metadata.
//! 4. **Literal Arrays, Module Records, Forensic Repair & Bytecode Provenance (`#148`)** —
//!    - [`lift_file`] / [`lift_file_report`] project literal arrays into canonical
//!      [`Const`] trees in [`erek_ir::ConstPool`], parse standalone `_ESModuleRecord`
//!      and `--merge-abc` `moduleRecordIdx` / `moduleRequestPhaseIdx` / `scopeNames`
//!      records into [`erek_ir::ModuleRecord`]s, and merge all four annotation
//!      retention buckets in canonical order (`compile_time`, `runtime`,
//!      `compile_time_type`, `runtime_type`).
//!    - [`LiftOptions::forensic`] repairs anomalous declaration bodies, missing or
//!      empty concrete bodies, and out-of-bounds, empty-try, or handler-less
//!      `TryBlock` / `CatchBlock` entries non-mutatingly on `&File`, emitting
//!      deterministic [`LiftDiagnostic`]s sorted by ascending [`FuncId`].
//!    - [`LiftOptions::capture_bytecode_spans`] captures an external
//!      [`erek_ir::BytecodeProvenance`] side table mapping surviving bytecode-originated
//!      [`InstId`]s to genuine method-relative `[start_pc, end_pc)` wire byte offsets,
//!      decoding lazy `MethodSpan` / `StaticMethodSpan` bodies once during body
//!      translation and reading recorded `MethodBody::wire_offsets` on eager
//!      `Decoded` bodies.
//!    - [`lift_lossless`] additionally captures private per-occurrence wire-tag and
//!      container templates inside [`LiftedAbc`] for [`crate::lower_lossless`] and
//!      [`crate::rewrite_lossless`].
//!
//! Library rule: zero recursion and zero panics on untrusted data; every malformed
//! or unrepresentable input returns a typed [`LiftError`].

mod cfg;
mod metadata;
mod parallel;
mod resolve;
pub(crate) mod static_lift;
mod translate;

use std::collections::{BTreeSet, HashMap};
use std::sync::{Arc, OnceLock};

use erek_abc::{File, Method};
use erek_ir::ssa_build::{
    IrArenas, RegOrAcc, compute_lexical_augmented_idom, prune_non_throwing_exceptional_edges,
    shrink_function_data, sweep_dead_blocks,
};
use erek_ir::{
    Block, BlockId, Catch, ClassId, Const, ConstId, Edge, EdgeKind, FieldId, FuncId, FunctionData,
    InstId, Module, Sym, TryRegion, Ty, ValueDef, ValueId,
};

use self::cfg::{RawCfg, build_cfg};

pub use self::static_lift::{lift_static_file, lift_static_file_with_options};
pub use crate::fidelity::LiftedAbc;

const PARALLEL_MIN_METHODS: usize = 32;
const PARALLEL_MIN_BYTECODES: usize = 1_024;

/// Configuration options for `.abc` → [`erek_ir::Module`] lifting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LiftOptions {
    /// Retain arena tail capacity instead of calling `shrink_to_fit()`.
    pub retain_tail_capacity: bool,
    /// Lift method bodies in parallel across Rayon workers (`N20` deterministic).
    pub parallel: bool,
    /// Forensic recovery mode: non-mutatingly strip anomalous bodies on
    /// external/abstract/native declarations, degrade missing or empty
    /// concrete method bodies to external stubs, and filter out-of-bounds,
    /// empty-try, or handler-less `TryBlock` / `CatchBlock` entries with
    /// structured [`LiftDiagnostic`]s.
    pub forensic: bool,
    /// Capture an external [`erek_ir::BytecodeProvenance`] side table mapping
    /// live lifted [`erek_ir::InstId`]s to method-relative `[start_pc, end_pc)` byte spans.
    pub capture_bytecode_spans: bool,
}

impl Default for LiftOptions {
    fn default() -> Self {
        Self {
            retain_tail_capacity: false,
            parallel: true,
            forensic: false,
            capture_bytecode_spans: false,
        }
    }
}

/// Kind of non-mutating forensic recovery performed during `.abc` lifting.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LiftDiagnosticKind {
    /// An unexpected bytecode body on an external, abstract, or native
    /// declaration was ignored and lifted as a bodyless declaration.
    DeclarationBodyStripped,
    /// An empty (`0`-instruction) concrete method body was degraded to an
    /// external bodyless stub.
    EmptyBodyStubbed,
    /// A missing concrete method body (`body: None`) was degraded to an
    /// external bodyless stub.
    MissingBodyStubbed,
    /// Out-of-bounds, empty-try (`len == 0`), or handler-less (`catches.is_empty()`)
    /// `TryBlock` / `CatchBlock` entries were filtered during forensic CFG
    /// construction without mutating `File` (valid zero-length catch extents
    /// `cb.len == 0` with `cb.handler < bytecodes.len()` are preserved).
    InvalidExceptionHandlersFiltered {
        /// Number of invalid `TryBlock` or `CatchBlock` entries dropped.
        dropped_count: u32,
    },
}

impl LiftDiagnosticKind {
    /// Machine-readable diagnostic category (`"method_body"` or `"exception_handler"`).
    #[inline]
    #[must_use]
    pub const fn category(&self) -> &'static str {
        match self {
            Self::DeclarationBodyStripped | Self::EmptyBodyStubbed | Self::MissingBodyStubbed => {
                "method_body"
            }
            Self::InvalidExceptionHandlersFiltered { .. } => "exception_handler",
        }
    }
}

impl std::fmt::Display for LiftDiagnosticKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::DeclarationBodyStripped => f.write_str(
                "unexpected bytecode body on external/abstract/native declaration stripped",
            ),
            Self::EmptyBodyStubbed => f.write_str("empty bytecode body degraded to external stub"),
            Self::MissingBodyStubbed => {
                f.write_str("missing bytecode body degraded to external stub")
            }
            Self::InvalidExceptionHandlersFiltered { dropped_count } => write!(
                f,
                "ignored {dropped_count} out-of-bounds, empty-try, or handler-less try/catch entry(ies)"
            ),
        }
    }
}

/// Structured diagnostic recorded when [`LiftOptions::forensic`] repairs an
/// anomalous method body or filters invalid exception-handler entries without
/// mutating [`erek_abc::File`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct LiftDiagnostic {
    /// Lifted function in [`erek_ir::Module::functions`].
    pub func: FuncId,
    /// Byte offset of the repaired method record inside the `.abc` container (`Method::offset`).
    pub method_offset: u32,
    /// Specific forensic repair applied to the method.
    pub kind: LiftDiagnosticKind,
}

impl LiftDiagnostic {
    /// Machine-readable diagnostic category (`"method_body"` or `"exception_handler"`).
    #[inline]
    #[must_use]
    pub const fn category(&self) -> &'static str {
        self.kind.category()
    }
}

impl std::fmt::Display for LiftDiagnostic {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Display::fmt(&self.kind, f)
    }
}

/// Complete output of [`lift_file_report`], pairing the lifted [`Module`] with
/// optional [`erek_ir::BytecodeProvenance`] and deterministic [`LiftDiagnostic`]s.
#[derive(Clone, Debug)]
pub struct LiftOutput {
    /// Canonical lifted SSA IR module.
    pub module: Module,
    /// Method-relative `[start_pc, end_pc)` byte-offset provenance side table
    /// when [`LiftOptions::capture_bytecode_spans`] is `true` (`None` otherwise).
    pub bytecode_spans: Option<erek_ir::BytecodeProvenance>,
    /// Forensic method-repair diagnostics ordered deterministically by
    /// ascending [`FuncId`] (empty when [`LiftOptions::forensic`] is `false`).
    pub diagnostics: Vec<LiftDiagnostic>,
}

/// Errors that can occur during lifting (no panics on untrusted data;
/// `Unsupported*` variants are restricted to constructs with zero upstream VM
/// semantics per `ADR-07`).
#[derive(Debug, thiserror::Error)]
pub enum LiftError {
    /// An entity operand could not be resolved through the owning
    /// method's typed index mapping (string/method/literal-array).
    #[error("unresolved entity id {0}")]
    UnresolvedEntity(u32),
    /// A non-external method has no body.
    #[error("method has no body")]
    NoBody,
    /// A method body has no bytecodes.
    #[error("empty bytecode")]
    EmptyBytecode,
    /// The code-header argument count exceeds the u16 parameter limit.
    #[error("method declares num_args {0}, which exceeds the u16 parameter-count limit")]
    ParamCountOverflow(u32),
    /// The code-header frame exceeds the u16 register limit.
    #[error(
        "method frame num_vregs {num_vregs} + num_args {num_args} exceeds the u16 register limit"
    )]
    FrameTooLarge {
        /// Declared virtual-register count.
        num_vregs: u32,
        /// Declared argument count.
        num_args: u32,
    },
    /// Super-property access by constant index: `isa.yaml` has NO
    /// super-by-index opcode, so this can never be produced from real
    /// bytecode — preserved as a hard error (v0.1 lower's
    /// `UnsupportedInstruction` ruling), never silently invented.
    #[error(
        "super-property access by constant index has no ArkCompiler opcode (isa.yaml has no super-by-index form)"
    )]
    UnsupportedSuperByIndex,
    /// The fused compare-and-branch family — the acc-branch forms
    /// (`jstricteqz` / `jnstricteqz`, `jeqnull` / `jnenull`,
    /// `jstricteqnull` / `jnstricteqnull`, `jequndefined` /
    /// `jneundefined`, `jstrictequndefined` / `jnstrictequndefined`)
    /// and the fused compare-branch forms (`jeq` / `jne` /
    /// `jstricteq` / `jnstricteq`)
    /// (erek-abc-isa-sys/arkcompiler_runtime_core/isa/isa.yaml:1700-1796):
    /// isa.yaml documents only `pc += imm` for the family — NO
    /// comparison semantics. The C++ interpreter FATALs all 24
    /// variants (interpreter-inl.cpp:6853-6964), the assembly
    /// interpreter NOP-skips them (interpreter_stub.cpp:5412-5516),
    /// the baseline JIT/AOT ignore them, es2abc never emits them
    /// (pandagen.cpp:1139-1170 lowers unfused:
    /// `ldundefined;eq;jnez` / `ldundefined;stricteq;jnez`), and
    /// abckit marks the null/undefined/zero forms deprecated and the
    /// compare forms replaced. Corpus coverage is zero (0/5517
    /// reference .pa + 156 wild packages), so there is NO upstream
    /// behavior to lift — a hard error (maintainer ruling 2026-10-04,
    /// N51 pattern), never silently invented.
    #[error(
        "unsupported fused compare-and-branch opcode `{0}` (ruling 2026-10-04): isa.yaml documents no comparison semantics (pc += imm only), the vendor interpreters FATAL/NOP-skip the family, and no producer emits it — please report this file to the erek maintainers"
    )]
    UnsupportedFusedCompareBranch(&'static str),
    /// `throw.ifsupernotcorrectcall` carries a check-kind immediate the
    /// vendor does not define (0 = TDZ guard, 1 = re-bind guard).
    #[error(
        "throw.ifsupernotcorrectcall kind {0} is not a vendor-defined check kind (0=NotCalled, 1=Rebind)"
    )]
    InvalidSuperCheckKind(u16),
    /// A literal-array table index is out of range.
    #[error("literal array index {0} out of range")]
    LiteralArrayOutOfRange(u32),
    /// Literal arrays form a reference cycle (or nest pathologically).
    #[error("literal array cycle detected at table index {0}")]
    LiteralArrayCycle(u32),
    /// A module record references a module-request index outside the
    /// record's request list.
    #[error("module record references module_request_idx {idx} but only {count} requests exist")]
    MalformedModuleData {
        /// The offending request index.
        idx: u32,
        /// The record's request count.
        count: usize,
    },
    /// A bytecode operand references a register outside `num_vregs + num_args`.
    #[error("register v{reg} exceeds method frame limit {frame_limit}")]
    InvalidRegister {
        /// Offending register index.
        reg: u16,
        /// Total frame register count (`num_vregs + num_args`).
        frame_limit: u16,
    },
    /// A register-range operand overflows `u16` or carries a negative count.
    #[error("register range start v{start} + count {count} overflows u16")]
    RegisterRangeOverflow {
        /// Window start register.
        start: u16,
        /// Encoded register count.
        count: i64,
    },
    /// A jump target points outside the method's bytecode stream.
    #[error("jump at instruction {pc} targets out-of-bounds instruction {target} (len {len})")]
    JumpTargetOutOfBounds {
        /// Instruction index of the jump.
        pc: usize,
        /// Target instruction index.
        target: usize,
        /// Total instruction count.
        len: usize,
    },
    /// Control falls through past the end of the method's bytecode stream.
    #[error("instruction {pc} falls through past end of bytecode stream (len {len})")]
    FallthroughOutOfBounds {
        /// Instruction index of the falling-through instruction.
        pc: usize,
        /// Total instruction count.
        len: usize,
    },
    /// A `TryBlock` covers an empty or out-of-bounds instruction range.
    #[error("try block [{start}..{start}+{len}) exceeds bytecode length {bytecode_len}")]
    TryRangeOutOfBounds {
        /// Start instruction index.
        start: u32,
        /// Protected instruction count.
        len: u32,
        /// Total instruction count.
        bytecode_len: usize,
    },
    /// A `CatchBlock` handler or length points outside the method's bytecode stream.
    #[error("catch handler [{handler}..{handler}+{len}) exceeds bytecode length {bytecode_len}")]
    CatchRangeOutOfBounds {
        /// Handler entry instruction index.
        handler: u32,
        /// Handler instruction count.
        len: u32,
        /// Total instruction count.
        bytecode_len: usize,
    },
    /// A non-static `.abc` container carries a `static_core` (`MethodCode::Static`)
    /// method body that requires a `Dialect::Static` container (`#66`).
    #[error("static .abc container (`Dialect::Static`) requires the static lifter (#66)")]
    StaticFileRequiresStaticLifter,
    /// [`lift_static_file`] or [`lift_static_file_with_options`] was called on a
    /// non-`Dialect::Static` `.abc` container (`#66`).
    #[error("`lift_static_file` requires a `Dialect::Static` (`0.0.0.6`–`0.1.0.7`) .abc container")]
    ExpectedStaticFile,
    /// A `Dialect::Static` method body carries dynamic `MethodCode` rather than
    /// `MethodCode::Static` (`#66`).
    #[error("`Dialect::Static` method body must carry `MethodCode::Static` instructions")]
    ExpectedStaticMethodCode,
    /// The class/interface hierarchy contains a cycle across `super_class` or
    /// `interfaces` (`#66`).
    #[error("cyclic class or interface inheritance hierarchy in .abc container")]
    CyclicClassHierarchy,
    /// A bodyless declaration (`EXTERNAL`, `ABSTRACT`, or `NATIVE`) unexpectedly
    /// carries a bytecode body (`#66`).
    #[error("bodyless (`EXTERNAL`, `ABSTRACT`, or `NATIVE`) method must not carry a body")]
    BodylessMethodHasBody,
    /// A static method's code header declares `num_args` inconsistent with its
    /// calling convention (`H + method.arg_types.len()`, `#66`).
    #[error("static method declares num_args {actual}, expected {expected} from signature")]
    StaticArgCountMismatch {
        /// Expected total parameter count (`H + explicit_args`).
        expected: u32,
        /// Actual `body.num_args` declared in the code header.
        actual: u32,
    },
    /// A static vs. instance field opcode (`ldstatic*`/`ststatic*` vs.
    /// `ldobj*`/`stobj*`) targets a field with the opposite `STATIC` modifier (`#66`).
    #[error("field access opcode expects is_static={expected_static}, but target field differs")]
    FieldStaticMismatch {
        /// Whether the opcode requires a `STATIC` field.
        expected_static: bool,
    },
    /// A static call, virtual call, or `initobj*` instruction violates the
    /// target method's modifier, arity, or accumulator-position contract (`#66`).
    #[error("invalid static call target or operand layout: {detail}")]
    InvalidStaticCallTarget {
        /// Human-readable description of the call-shape violation.
        detail: &'static str,
    },
    /// Synthesizing array or union component class stubs exceeded the per-module
    /// byte budget or `u32` symbol/class table capacity (`#146`).
    #[error(
        "synthesized static descriptor component stubs exceeded {limit_bytes}-byte module budget or symbol/class table capacity"
    )]
    DescriptorComponentBudgetExceeded {
        /// Maximum total bytes permitted for synthesized component stubs per module.
        limit_bytes: usize,
    },
    /// Constant pool or child-arena capacity overflow (`#148`).
    #[error("constant pool capacity overflow: {0}")]
    ConstPoolOverflow(#[from] erek_ir::consts::ConstPoolOverflow),
    /// Bytecode provenance side-table capacity overflow (`#148`).
    #[error("bytecode provenance table capacity overflow: {0}")]
    ProvenanceOverflow(#[from] erek_ir::provenance::ProvenanceOverflow),
}

/// Shared interface over sequential [`Lifter`] and worker-local
/// [`parallel::MethodLiftCtx`] so [`lift_method_with`], [`metadata`],
/// [`resolve`], and [`translate`] execute one unified code path (`#84`).
pub(crate) trait LiftBackend<'f> {
    type Arenas: IrArenas;

    fn file(&self) -> &'f File;
    fn backend_dialect(&self) -> erek_ir::Dialect;
    fn arenas(&self) -> &Self::Arenas;
    fn arenas_mut(&mut self) -> &mut Self::Arenas;
    fn backend_method_count(&self) -> usize;
    fn backend_method_name(&self, idx: erek_abc::MethodIdx) -> Option<Sym>;
    fn backend_field_id(&self, idx: erek_abc::FieldIdx) -> Option<(ClassId, FieldId)>;
    fn backend_field_name(&self, cid: ClassId, fid: FieldId) -> Option<Sym>;

    fn backend_sym_of_file_sid(&mut self, sid: erek_abc::StringId) -> Option<Sym>;
    fn backend_sym(&mut self, s: &'static str) -> Sym;
    fn backend_class_of_descriptor(&mut self, sid: erek_abc::StringId) -> Option<ClassId>;
    fn backend_const_scalar(&mut self, c: Const) -> ConstId;
    fn backend_const_shape(&mut self, c: Const) -> ConstId;

    fn empty_object_shape(&mut self) -> ConstId {
        self.backend_const_shape(Const::ObjectLiteral(Vec::new()))
    }

    fn backend_resolve_lit_array(&mut self, table_idx: u32) -> Result<ConstId, LiftError>;

    fn backend_try_lit_array_or_null(&mut self, table_idx: u32) -> Result<ConstId, LiftError>;

    fn backend_record_lit_occurrence(
        &mut self,
        func_id: FuncId,
        inst_id: InstId,
        op_kind: crate::fidelity::LitOpKind,
        orig_idx: erek_abc::LiteralArrayIdx,
    );

    fn backend_this_param_index(&self, fd: &FunctionData) -> Option<usize>;
    fn backend_is_const_bool(&self, cid: ConstId) -> bool;

    fn backend_legacy_module_slots(
        &self,
        class_id: ClassId,
    ) -> Option<&metadata::LegacyModuleSlotIndex>;

    fn backend_record_legacy_modvar_fallback(&mut self, inst_id: InstId, sym: Sym);
    fn backend_lookup_scope_names(
        &self,
        class_id: ClassId,
        source_file: Option<Sym>,
    ) -> Option<ConstId>;
    fn backend_resolve_source_code(&mut self, sid: erek_abc::StringId) -> Option<Arc<str>>;
}

/// The module-level conversion state: the v0.2 module under
/// construction plus the identity tables built in pass 1.
pub(crate) struct Lifter<'f> {
    /// The file being lifted.
    pub file: &'f File,
    /// The v0.2 module under construction.
    pub module: Module,
    /// Dense `StringId -> Sym.raw()` memo (`u32::MAX` when uncached, `#72`).
    pub(crate) sid_to_sym: Vec<u32>,
    /// Dense method index (`MethodIdx`) → interned method name [`Sym`] (`#50`).
    pub(crate) method_names: Vec<Sym>,
    /// Class descriptor (file string id) → class-table index. Grows at
    /// lift time for foreign annotation / catch-type classes (stub entries,
    /// see [`Lifter::class_of_descriptor`]).
    pub(crate) class_to_id: HashMap<erek_abc::StringId, ClassId>,
    /// Dense field index (`FieldIdx`) → `(owning ClassId, FieldId)` (`#50`).
    pub(crate) field_ids: Vec<(ClassId, FieldId)>,
    /// `literal_array_idx` → pooled [`ConstId`] (memoized).
    pub(crate) lit_cache: HashMap<u32, ConstId>,
    /// Cycle guard for nested literal arrays.
    pub(crate) lit_active: BTreeSet<u32>,
    /// Whether to record per-instruction literal-array occurrences for [`LiftedAbc`].
    pub(crate) record_fidelity: bool,
    /// Encounter-ordered literal-array instruction occurrences (populated only when `record_fidelity` is `true`).
    pub(crate) raw_occurrences: Vec<crate::fidelity::RawLitOccurrence>,
    /// Deduplicated `Arc<str>` debug source-code payloads keyed by `StringId` (`#58` `R3-A6`).
    pub(crate) source_code_cache: HashMap<erek_abc::StringId, Arc<str>>,
    /// `_ESModuleRecord` blobs, in class/field iteration order.
    pub(crate) module_datas: Vec<&'f erek_abc::model::ModuleData>,
    /// `moduleRequestPhaseIdx` blobs, in class/field iteration order.
    pub(crate) module_phases: Vec<&'f erek_abc::model::ModuleRequestPhase>,
    /// `_ESScopeNamesRecord` fields: `source_file -> scope_names` (first-wins, `#103`).
    pub(crate) scope_name_fields: HashMap<Sym, ConstId>,
    /// Per-class `O(1)` legacy `0.0.0.2` module-var slot index (`#103`).
    pub(crate) class_module_slots: Vec<OnceLock<Box<metadata::LegacyModuleSlotIndex>>>,
    /// Standalone `_ESModuleRecord` `O(1)` legacy `0.0.0.2` slot index (`#103`).
    pub(crate) standalone_module_slots: OnceLock<Box<metadata::LegacyModuleSlotIndex>>,
    /// Deferred constant-pool capacity overflow encountered during scalar/shape
    /// interning (`#148`).
    pub(crate) const_overflow: Option<erek_ir::consts::ConstPoolOverflow>,
    /// Forensic method-repair diagnostics ordered deterministically by ascending [`FuncId`].
    pub(crate) diagnostics: Vec<LiftDiagnostic>,
    /// Opt-in method-relative `[start_pc, end_pc)` byte-offset provenance side table.
    pub(crate) bytecode_spans: Option<erek_ir::BytecodeProvenance>,
}

impl<'f> Lifter<'f> {
    #[cfg(test)]
    fn new(file: &'f File) -> Self {
        Self::new_with_fidelity(file, false)
    }

    pub(crate) fn new_with_fidelity(file: &'f File, record_fidelity: bool) -> Self {
        let dialect = match file.dialect() {
            Some(erek_abc::Dialect::Static) => erek_ir::Dialect::StaticArkTS,
            Some(erek_abc::Dialect::DynamicModern | erek_abc::Dialect::DynamicLegacy) | None => {
                erek_ir::Dialect::DynamicEcma
            }
        };
        Self {
            file,
            module: Module::with_dialect(dialect),
            sid_to_sym: vec![u32::MAX; file.strings.len()],
            method_names: Vec::new(),
            class_to_id: HashMap::new(),
            field_ids: Vec::new(),
            lit_cache: HashMap::new(),
            lit_active: BTreeSet::new(),
            record_fidelity,
            raw_occurrences: Vec::new(),
            source_code_cache: HashMap::new(),
            module_datas: Vec::new(),
            module_phases: Vec::new(),
            scope_name_fields: HashMap::new(),
            class_module_slots: Vec::new(),
            standalone_module_slots: OnceLock::new(),
            const_overflow: None,
            diagnostics: Vec::new(),
            bytecode_spans: None,
        }
    }

    /// Intern a file-level string as a symbol in `O(1)` when cached, preserving
    /// lone-surrogate MUTF-8 bytes losslessly (`#30`, `#72`).
    pub(crate) fn sym_of_file_sid(&mut self, sid: erek_abc::StringId) -> Option<Sym> {
        let idx = sid.index();
        if let Some(&cached) = self.sid_to_sym.get(idx)
            && cached != u32::MAX
        {
            return Some(Sym::new(cached));
        }
        let sym = if let Some(raw) = self.file.strings.raw_mutf8(sid) {
            let lossy = self.file.strings.resolve(sid)?;
            self.module.sym.intern_lossy_raw(lossy, raw)
        } else {
            let s = self.file.strings.as_str(sid)?;
            self.module.sym.intern(s)
        };
        if let Some(slot) = self.sid_to_sym.get_mut(idx) {
            *slot = sym.raw();
        }
        Some(sym)
    }

    /// Intern a string literal as a symbol.
    pub(crate) fn sym(&mut self, s: &str) -> Sym {
        self.module.sym.intern(s)
    }

    /// The class-table index of a file descriptor, appending a minimal
    /// stub entry for descriptors the file never declared (annotation
    /// classes are commonly foreign; documented policy — the class
    /// exists in the module's table so `Annotation.class` /
    /// `AnnValue::Class` / `StaticTy::Reference` stay table-local).
    pub(crate) fn class_of_descriptor(&mut self, sid: erek_abc::StringId) -> Option<ClassId> {
        if let Some(&cid) = self.class_to_id.get(&sid) {
            return Some(cid);
        }
        let descriptor = self.sym_of_file_sid(sid)?;
        let cid = ClassId::new(self.module.classes.len() as u32);
        let mut cls = erek_ir::ClassData::new(descriptor, descriptor);
        if self.module.dialect == erek_ir::Dialect::StaticArkTS {
            cls.modifiers = erek_ir::Modifiers::EXTERNAL;
            cls.source_lang = erek_ir::SourceLang::ArkTS;
        } else if let Some(desc_str) = self.file.strings.as_str(sid) {
            cls.role = metadata::classify_class_role(desc_str, erek_ir::Modifiers::NONE, false);
        }
        self.module.classes.push(cls);
        self.class_module_slots.push(OnceLock::new());
        self.class_to_id.insert(sid, cid);
        Some(cid)
    }

    /// Pool a scalar constant (deduplicated via [`erek_ir::ConstPool::try_intern`]).
    pub(crate) fn const_scalar(&mut self, c: Const) -> ConstId {
        match self.module.consts.try_intern(c) {
            Ok(cid) => cid,
            Err(err) => {
                if self.const_overflow.is_none() {
                    self.const_overflow = Some(err);
                }
                // Never observed in valid output: `const_overflow` aborts lifting before returning or propagating stage errors.
                ConstId::new(0)
            }
        }
    }

    /// Pool a shape constant (array/object/method-ref; structural dedup via
    /// [`erek_ir::ConstPool::try_intern`]).
    pub(crate) fn const_shape(&mut self, c: Const) -> ConstId {
        match self.module.consts.try_intern(c) {
            Ok(cid) => cid,
            Err(err) => {
                if self.const_overflow.is_none() {
                    self.const_overflow = Some(err);
                }
                // Never observed in valid output: `const_overflow` aborts lifting before returning or propagating stage errors.
                ConstId::new(0)
            }
        }
    }

    /// Prioritize any deferred [`Self::const_overflow`] ahead of `res` so an
    /// overflow placeholder [`ConstId`] never allows a subsequent error to mask
    /// [`LiftError::ConstPoolOverflow`].
    #[inline]
    pub(crate) fn check_const_overflow<T>(
        &self,
        res: Result<T, LiftError>,
    ) -> Result<T, LiftError> {
        if let Some(err) = self.const_overflow {
            return Err(LiftError::ConstPoolOverflow(err));
        }
        res
    }
}

impl<'f> LiftBackend<'f> for Lifter<'f> {
    type Arenas = Module;

    #[inline]
    fn file(&self) -> &'f File {
        self.file
    }

    #[inline]
    fn backend_dialect(&self) -> erek_ir::Dialect {
        self.module.dialect
    }

    #[inline]
    fn arenas(&self) -> &Self::Arenas {
        &self.module
    }

    #[inline]
    fn arenas_mut(&mut self) -> &mut Self::Arenas {
        &mut self.module
    }

    #[inline]
    fn backend_method_count(&self) -> usize {
        self.method_names.len()
    }

    #[inline]
    fn backend_method_name(&self, idx: erek_abc::MethodIdx) -> Option<Sym> {
        self.method_names.get(idx.index()).copied()
    }

    #[inline]
    fn backend_field_id(&self, idx: erek_abc::FieldIdx) -> Option<(ClassId, FieldId)> {
        self.field_ids.get(idx.index()).copied()
    }

    #[inline]
    fn backend_field_name(&self, cid: ClassId, fid: FieldId) -> Option<Sym> {
        self.module
            .classes
            .get(cid.index())
            .and_then(|c| c.fields.get(fid.index()))
            .map(|f| f.name)
    }

    #[inline]
    fn backend_sym_of_file_sid(&mut self, sid: erek_abc::StringId) -> Option<Sym> {
        self.sym_of_file_sid(sid)
    }

    #[inline]
    fn backend_sym(&mut self, s: &'static str) -> Sym {
        self.sym(s)
    }

    #[inline]
    fn backend_class_of_descriptor(&mut self, sid: erek_abc::StringId) -> Option<ClassId> {
        self.class_of_descriptor(sid)
    }

    #[inline]
    fn backend_const_scalar(&mut self, c: Const) -> ConstId {
        self.const_scalar(c)
    }

    #[inline]
    fn backend_const_shape(&mut self, c: Const) -> ConstId {
        self.const_shape(c)
    }

    #[inline]
    fn backend_resolve_lit_array(&mut self, table_idx: u32) -> Result<ConstId, LiftError> {
        resolve::const_for_literal_array(self, table_idx)
    }

    #[inline]
    fn backend_try_lit_array_or_null(&mut self, table_idx: u32) -> Result<ConstId, LiftError> {
        match resolve::const_for_literal_array(self, table_idx) {
            Ok(cid) => Ok(cid),
            Err(e @ LiftError::ConstPoolOverflow(_)) => Err(e),
            Err(_) => Ok(self.module.consts.try_intern(Const::Null)?),
        }
    }

    #[inline]
    fn backend_record_lit_occurrence(
        &mut self,
        func_id: FuncId,
        inst_id: InstId,
        op_kind: crate::fidelity::LitOpKind,
        orig_idx: erek_abc::LiteralArrayIdx,
    ) {
        if self.record_fidelity {
            self.raw_occurrences
                .push(crate::fidelity::RawLitOccurrence {
                    func: func_id,
                    inst: inst_id,
                    op_kind,
                    orig_idx,
                });
        }
    }

    #[inline]
    fn backend_this_param_index(&self, fd: &FunctionData) -> Option<usize> {
        erek_ir::frame::this_param_index(&self.module, fd)
    }

    #[inline]
    fn backend_is_const_bool(&self, cid: ConstId) -> bool {
        matches!(
            self.module.consts.get(cid),
            Some(erek_ir::ConstView::Bool(_))
        )
    }

    #[inline]
    fn backend_legacy_module_slots(
        &self,
        class_id: ClassId,
    ) -> Option<&metadata::LegacyModuleSlotIndex> {
        metadata::resolve_legacy_module_slots(
            class_id,
            &self.module.classes,
            &self.module.module_records,
            &self.class_module_slots,
            &self.module.imports,
            &self.module.exports,
            &self.module.module_requests,
            &self.standalone_module_slots,
        )
    }

    #[inline]
    fn backend_record_legacy_modvar_fallback(&mut self, _inst_id: InstId, _sym: Sym) {}

    fn backend_lookup_scope_names(
        &self,
        class_id: ClassId,
        source_file: Option<Sym>,
    ) -> Option<ConstId> {
        self.module
            .classes
            .get(class_id.index())
            .and_then(|c| c.scope_names)
            .or_else(|| source_file.and_then(|sf| self.scope_name_fields.get(&sf).copied()))
    }

    fn backend_resolve_source_code(&mut self, sid: erek_abc::StringId) -> Option<Arc<str>> {
        if let Some(arc) = self.source_code_cache.get(&sid) {
            return Some(Arc::clone(arc));
        }
        let s = self.file.strings.resolve(sid)?;
        let arc: Arc<str> = Arc::from(s);
        self.source_code_cache.insert(sid, Arc::clone(&arc));
        Some(arc)
    }
}

/// Lift an entire ABC file into an [`erek_ir::Module`] using [`LiftOptions::default`].
pub fn lift_file(file: &File) -> Result<Module, LiftError> {
    lift_file_with_options(file, &LiftOptions::default())
}

/// Lift an entire ABC file into an [`erek_ir::Module`] with explicit [`LiftOptions`].
pub fn lift_file_with_options(file: &File, options: &LiftOptions) -> Result<Module, LiftError> {
    lift_file_report(file, options).map(|o| o.module)
}

/// Lift an entire ABC file (dynamic `FileType::Dynamic` or static `Dialect::Static`)
/// into a [`LiftOutput`] carrying the lifted [`Module`], optional
/// [`erek_ir::BytecodeProvenance`], and deterministic [`LiftDiagnostic`]s (`#148`).
pub fn lift_file_report(file: &File, options: &LiftOptions) -> Result<LiftOutput, LiftError> {
    lift_file_report_impl(file, options, parallel::ParallelSchedule::DEFAULT)
}

/// Lift an entire ABC file (dynamic `FileType::Dynamic` or static
/// `Dialect::Static`) into a [`LiftedAbc`] pairing the canonical
/// [`erek_ir::Module`] with `.abc` wire-fidelity provenance, optional
/// [`erek_ir::BytecodeProvenance`], and deterministic [`LiftDiagnostic`]s (`#148`).
///
/// The returned `LiftedAbc::module` is `100%` bit-for-bit identical to
/// [`lift_file_with_options`], and `options.parallel = true` vs `false` produces
/// identical `module`, `bytecode_spans`, `diagnostics`, and fidelity provenance.
pub fn lift_lossless(file: &File, options: &LiftOptions) -> Result<LiftedAbc, LiftError> {
    lift_lossless_impl(file, options, parallel::ParallelSchedule::DEFAULT)
}

/// Force-enable parallel lossless lifting regardless of file size (used by unit tests).
#[cfg(test)]
pub(crate) fn lift_lossless_forced_parallel(
    file: &File,
    retain_tail_capacity: bool,
) -> Result<LiftedAbc, LiftError> {
    lift_lossless_impl(
        file,
        &LiftOptions {
            retain_tail_capacity,
            parallel: true,
            ..LiftOptions::default()
        },
        parallel::ParallelSchedule::FORCED_DEFAULT,
    )
}

#[cfg(test)]
pub(crate) fn lift_lossless_with_options_forced_parallel(
    file: &File,
    options: &LiftOptions,
) -> Result<LiftedAbc, LiftError> {
    lift_lossless_impl(file, options, parallel::ParallelSchedule::FORCED_DEFAULT)
}

#[cfg(test)]
pub(crate) fn lift_lossless_windowed_parallel(
    file: &File,
    options: &LiftOptions,
    max_window_methods: usize,
    target_window_insns: usize,
) -> Result<LiftedAbc, LiftError> {
    lift_lossless_impl(
        file,
        options,
        parallel::ParallelSchedule::forced_windowed(max_window_methods, target_window_insns),
    )
}

fn lift_lossless_impl(
    file: &File,
    options: &LiftOptions,
    schedule: parallel::ParallelSchedule,
) -> Result<LiftedAbc, LiftError> {
    if file.dialect() == Some(erek_abc::Dialect::Static) {
        return static_lift::lift_static_lossless_impl(file, options, schedule);
    }
    let lf = lift_dynamic_core(file, options, schedule, true)?;
    let fidelity = crate::fidelity::AbcFidelity::capture(
        file,
        &lf.module,
        &lf.sid_to_sym,
        &lf.class_to_id,
        &lf.field_ids,
        lf.raw_occurrences,
    );
    Ok(LiftedAbc {
        module: lf.module,
        bytecode_spans: lf.bytecode_spans,
        diagnostics: lf.diagnostics,
        fidelity,
    })
}

/// Force-enable parallel method lifting regardless of file size (used by unit tests).
#[cfg(test)]
pub(crate) fn lift_file_forced_parallel(
    file: &File,
    retain_tail_capacity: bool,
) -> Result<Module, LiftError> {
    lift_file_report_impl(
        file,
        &LiftOptions {
            retain_tail_capacity,
            parallel: true,
            ..LiftOptions::default()
        },
        parallel::ParallelSchedule::FORCED_DEFAULT,
    )
    .map(|o| o.module)
}

#[cfg(test)]
pub(crate) fn lift_file_report_forced_parallel(
    file: &File,
    options: &LiftOptions,
) -> Result<LiftOutput, LiftError> {
    lift_file_report_impl(file, options, parallel::ParallelSchedule::FORCED_DEFAULT)
}

#[cfg(test)]
pub(crate) fn lift_file_report_windowed_parallel(
    file: &File,
    options: &LiftOptions,
    max_window_methods: usize,
    target_window_insns: usize,
) -> Result<LiftOutput, LiftError> {
    lift_file_report_impl(
        file,
        options,
        parallel::ParallelSchedule::forced_windowed(max_window_methods, target_window_insns),
    )
}

fn lift_file_report_impl(
    file: &File,
    options: &LiftOptions,
    schedule: parallel::ParallelSchedule,
) -> Result<LiftOutput, LiftError> {
    if file.dialect() == Some(erek_abc::Dialect::Static) {
        return static_lift::lift_static_report_impl(file, options, schedule);
    }
    let lf = lift_dynamic_core(file, options, schedule, false)?;
    Ok(LiftOutput {
        module: lf.module,
        bytecode_spans: lf.bytecode_spans,
        diagnostics: lf.diagnostics,
    })
}

fn lift_dynamic_core<'f>(
    file: &'f File,
    options: &LiftOptions,
    schedule: parallel::ParallelSchedule,
    record_fidelity: bool,
) -> Result<Lifter<'f>, LiftError> {
    if file.all_methods().any(|(_, m)| {
        (!options.forensic || !m.is_external)
            && matches!(
                m.body.as_ref().map(|b| &b.code),
                Some(erek_abc::MethodCode::Static(_))
            )
    }) {
        return Err(LiftError::StaticFileRequiresStaticLifter);
    }

    let mut lf = Lifter::new_with_fidelity(file, record_fidelity);

    let total_classes = file.classes.len();
    let total_methods: usize = file.classes.values().map(|c| c.methods.len()).sum();
    let total_fields: usize = file.classes.values().map(|c| c.fields.len()).sum();
    let total_bytecodes: usize = file
        .all_methods()
        .filter_map(|(_, m)| m.body.as_ref())
        .fold(0usize, |acc, b| acc.saturating_add(b.insn_count()));
    let use_parallel = schedule.force_parallel
        || (options.parallel
            && total_methods >= PARALLEL_MIN_METHODS
            && total_bytecodes >= PARALLEL_MIN_BYTECODES);
    if options.retain_tail_capacity {
        lf.module
            .classes
            .reserve(total_classes.saturating_add((total_classes >> 4).max(16)));
        lf.module
            .functions
            .reserve(total_methods.saturating_add((total_methods >> 4).max(64)));
    } else {
        lf.module.classes.reserve(total_classes);
        lf.module.functions.reserve_exact(total_methods);
    }
    lf.method_names.reserve_exact(total_methods);
    lf.class_to_id.reserve(total_classes);
    lf.class_module_slots.reserve(total_classes);
    lf.field_ids.reserve_exact(total_fields);
    if !use_parallel {
        let cap_budget = parallel::PARALLEL_WINDOW_TARGET_INSNS;
        let est_blocks = total_methods.saturating_mul(5);
        let arena_ovf = || LiftError::ConstPoolOverflow(erek_ir::consts::ConstPoolOverflow);
        if total_bytecodes <= cap_budget && est_blocks <= cap_budget {
            if options.retain_tail_capacity {
                let bc_extra = (total_bytecodes >> 4).max(64);
                let blk_extra = (est_blocks >> 4).max(64);
                lf.module
                    .insts
                    .try_reserve(total_bytecodes.saturating_add(bc_extra))
                    .map_err(|_| arena_ovf())?;
                lf.module
                    .values
                    .try_reserve(total_bytecodes.saturating_add(bc_extra))
                    .map_err(|_| arena_ovf())?;
                lf.module
                    .blocks
                    .try_reserve(est_blocks.saturating_add(blk_extra))
                    .map_err(|_| arena_ovf())?;
            } else {
                lf.module
                    .insts
                    .try_reserve_exact(total_bytecodes)
                    .map_err(|_| arena_ovf())?;
                lf.module
                    .values
                    .try_reserve_exact(total_bytecodes)
                    .map_err(|_| arena_ovf())?;
                lf.module
                    .blocks
                    .try_reserve_exact(est_blocks)
                    .map_err(|_| arena_ovf())?;
            }
        } else {
            lf.module
                .insts
                .try_reserve(total_bytecodes.min(cap_budget))
                .map_err(|_| arena_ovf())?;
            lf.module
                .values
                .try_reserve(total_bytecodes.min(cap_budget))
                .map_err(|_| arena_ovf())?;
            lf.module
                .blocks
                .try_reserve(est_blocks.min(cap_budget))
                .map_err(|_| arena_ovf())?;
        }
    }

    // Pass 1 — dense identity tables (`#50`): pre-fill the class-table and
    // function-table slots in `file.classes` × declaration order (`== MethodIdx`
    // and `FieldIdx` order) so every forward reference resolves in O(1) and
    // pass 2 ASSIGNS by reserved index (stub-append of foreign descriptors can
    // never disturb the reservation).
    for (class_sid, class) in &file.classes {
        let cid = ClassId::new(lf.module.classes.len() as u32);
        lf.class_to_id.insert(*class_sid, cid);
        let descriptor = lf
            .sym_of_file_sid(class.descriptor)
            .unwrap_or_else(|| lf.sym("<unnamed-class>"));
        lf.module
            .classes
            .push(erek_ir::ClassData::new(descriptor, descriptor));
        lf.class_module_slots.push(OnceLock::new());
        for method in &class.methods {
            let name = lf
                .sym_of_file_sid(method.name)
                .unwrap_or_else(|| lf.sym("<unnamed>"));
            lf.method_names.push(name);
            let kind = metadata::function_kind(method);
            let dialect = lf.module.dialect;
            let mut fd = FunctionData::with_dialect(cid, name, kind, dialect);
            fd.role = metadata::func_role(file, method);
            fd.modifiers = metadata::translate_method_modifiers(file, method);
            fd.frame_abi = metadata::method_frame_abi(file, method, dialect, fd.modifiers);
            lf.module.functions.push(fd);
        }
        for (fi, _field) in class.fields.iter().enumerate() {
            lf.field_ids.push((cid, FieldId::new(fi as u32)));
        }
    }

    // Pass 2a — lift all class headers (`ClassData` with `role`, `module_record`
    // + `Module::module_records`, `scope_names`, `annotations`, `fields`, and
    // `methods`) plus standalone `_ESModuleRecord` / `_ModuleRequestPhaseRecord`
    // / `_ESScopeNamesRecord` tables BEFORE lifting any method body (`D3`,
    // `#107`). This ensures enclosing `ClassData` (`module_record` slot tables
    // for legacy `0.0.0.2` module-var opcodes and `scope_names`) is populated
    // immediately when translating methods.
    let mut func_base = 0u32;
    let mut class_schedule: Vec<(ClassId, &erek_abc::Class, u32)> =
        Vec::with_capacity(total_classes);
    for (&class_sid, class) in &file.classes {
        let res = metadata::lift_class_header(&mut lf, class_sid, class, func_base);
        let class_id = lf.check_const_overflow(res)?;
        class_schedule.push((class_id, class, func_base));
        func_base += class.methods.len() as u32;
    }
    let mod_rec_res = metadata::emit_module_records(&mut lf);
    lf.check_const_overflow(mod_rec_res)?;

    // Pass 2b — lift method bodies either in parallel (with deterministic
    // Pass-2c event-stream replay, `#84`) or sequentially.
    if use_parallel {
        let res = if schedule.max_window_methods == parallel::PARALLEL_WINDOW_MAX_METHODS
            && schedule.target_window_insns == parallel::PARALLEL_WINDOW_TARGET_INSNS
        {
            parallel::lift_methods_parallel(&mut lf, &class_schedule, total_methods, options)
        } else {
            parallel::lift_methods_parallel_windowed(
                &mut lf,
                &class_schedule,
                total_methods,
                options,
                schedule.max_window_methods,
                schedule.target_window_insns,
            )
        };
        lf.check_const_overflow(res)?;
    } else {
        let mut seq_spans: Vec<(InstId, erek_ir::BytecodeSpan)> = if options.capture_bytecode_spans
        {
            Vec::with_capacity(total_bytecodes.min(parallel::PARALLEL_WINDOW_TARGET_INSNS))
        } else {
            Vec::new()
        };
        for (class_id, class, base) in class_schedule {
            for (mi, method) in class.methods.iter().enumerate() {
                let func_id = FuncId::new(base + mi as u32);
                let res = lift_method_with(
                    &mut lf,
                    class_id,
                    method,
                    func_id,
                    options.forensic,
                    options.capture_bytecode_spans,
                );
                let lifted = lf.check_const_overflow(res)?;
                if let Some(diag) = lifted.diagnostic {
                    lf.diagnostics.push(diag);
                }
                if options.capture_bytecode_spans {
                    seq_spans.extend(lifted.inst_spans);
                }
                lf.module.functions[func_id.index()] = lifted.fd;
            }
        }
        if options.capture_bytecode_spans {
            lf.bytecode_spans = Some(build_bytecode_provenance(
                lf.module.insts.len(),
                seq_spans,
                &lf.module,
                options.retain_tail_capacity,
            )?);
        }
    }
    lf.check_const_overflow(Ok(()))?;

    if !options.retain_tail_capacity {
        lf.diagnostics.shrink_to_fit();
        for cls in &mut lf.module.classes {
            cls.interfaces.shrink_to_fit();
            cls.fields.shrink_to_fit();
            cls.methods.shrink_to_fit();
            cls.annotations.shrink_to_fit();
        }
        for rec in &mut lf.module.module_records {
            if let Some(es) = rec.as_esm_mut() {
                es.imports.shrink_to_fit();
                es.exports.shrink_to_fit();
                es.module_requests.shrink_to_fit();
            }
        }
        lf.module.classes.shrink_to_fit();
        lf.module.module_records.shrink_to_fit();
        lf.module.functions.shrink_to_fit();
        lf.module.blocks.shrink_to_fit();
        lf.module.insts.shrink_to_fit();
        lf.module.values.shrink_to_fit();
        lf.module.imports.shrink_to_fit();
        lf.module.exports.shrink_to_fit();
        lf.module.module_requests.shrink_to_fit();
    } else if !use_parallel {
        parallel::finish_windowed_arena_capacity(&mut lf.module, true, true)?;
    }

    Ok(lf)
}

/// Fallibly construct, populate, and prune a [`erek_ir::BytecodeProvenance`]
/// side table across sequential and parallel `.abc` lifting paths (`#148`).
pub(crate) fn build_bytecode_provenance(
    inst_capacity: usize,
    spans: impl IntoIterator<Item = (InstId, erek_ir::BytecodeSpan)>,
    module: &Module,
    retain_tail_capacity: bool,
) -> Result<erek_ir::BytecodeProvenance, LiftError> {
    let mut prov = erek_ir::BytecodeProvenance::try_with_inst_capacity(inst_capacity)?;
    for (iid, span) in spans {
        prov.try_set(iid, span)?;
    }
    prov.retain_live_in_module(module);
    if !retain_tail_capacity {
        prov.shrink_to_fit();
    }
    Ok(prov)
}

pub(crate) struct LiftedDynamicMethod {
    pub(crate) fd: FunctionData,
    pub(crate) diagnostic: Option<LiftDiagnostic>,
    pub(crate) inst_spans: Vec<(InstId, erek_ir::BytecodeSpan)>,
}

#[inline]
pub(crate) fn is_valid_forensic_try_range(tb: &erek_abc::TryBlock, bytecode_len: usize) -> bool {
    tb.len > 0
        && (tb.start as usize)
            .checked_add(tb.len as usize)
            .is_some_and(|end| end <= bytecode_len)
}

#[inline]
pub(crate) fn is_valid_forensic_catch_range(
    cb: &erek_abc::CatchBlock,
    bytecode_len: usize,
) -> bool {
    (cb.handler as usize) < bytecode_len
        && (cb.handler as usize)
            .checked_add(cb.len as usize)
            .is_some_and(|end| end <= bytecode_len)
}

/// Non-mutatingly filter out-of-bounds, empty-try (`len == 0`), or handler-less
/// (`catches.is_empty()`) `TryBlock` and `CatchBlock` entries against
/// `bytecode_len` in forensic recovery mode, returning the surviving `TryBlock`
/// slice and the number of dropped invalid `TryBlock` / `CatchBlock` entries.
pub(crate) fn filter_forensic_try_blocks(
    try_blocks: &[erek_abc::TryBlock],
    bytecode_len: usize,
) -> (std::borrow::Cow<'_, [erek_abc::TryBlock]>, u32) {
    if try_blocks.iter().all(|tb| {
        is_valid_forensic_try_range(tb, bytecode_len)
            && !tb.catches.is_empty()
            && tb
                .catches
                .iter()
                .all(|cb| is_valid_forensic_catch_range(cb, bytecode_len))
    }) {
        return (std::borrow::Cow::Borrowed(try_blocks), 0);
    }

    let mut dropped_count = 0u32;
    let mut filtered = Vec::with_capacity(try_blocks.len());
    for tb in try_blocks {
        if !is_valid_forensic_try_range(tb, bytecode_len) || tb.catches.is_empty() {
            dropped_count = dropped_count.saturating_add(1);
            continue;
        }
        let mut catches = Vec::with_capacity(tb.catches.len());
        for cb in &tb.catches {
            if is_valid_forensic_catch_range(cb, bytecode_len) {
                catches.push(*cb);
            } else {
                dropped_count = dropped_count.saturating_add(1);
            }
        }
        if !catches.is_empty() {
            filtered.push(erek_abc::TryBlock {
                start: tb.start,
                len: tb.len,
                catches,
            });
        }
    }
    (std::borrow::Cow::Owned(filtered), dropped_count)
}

/// Lift a single method body against `lf` (sequential [`Lifter`] or worker-local
/// [`parallel::MethodLiftCtx`]), returning the completed [`FunctionData`],
/// optional forensic [`LiftDiagnostic`], and opt-in bytecode spans.
pub(crate) fn lift_method_with<'f, B: LiftBackend<'f>>(
    lf: &mut B,
    class_id: ClassId,
    method: &'f Method,
    func_id: FuncId,
    forensic: bool,
    capture_bytecode_spans: bool,
) -> Result<LiftedDynamicMethod, LiftError> {
    let dialect = lf.backend_dialect();
    let name = lf
        .backend_sym_of_file_sid(method.name)
        .unwrap_or_else(|| lf.backend_sym("<unnamed>"));
    let kind = metadata::function_kind(method);
    let mut fd = FunctionData::with_dialect(class_id, name, kind, dialect);
    fd.role = metadata::func_role(lf.file(), method);
    fd.sig = metadata::signature(lf, method);
    fd.modifiers = metadata::translate_method_modifiers(lf.file(), method);
    fd.frame_abi = metadata::method_frame_abi(lf.file(), method, dialect, fd.modifiers);
    fd.is_external = method.is_external;
    fd.annotations = metadata::lift_annotations(lf, &method.annotations)?;

    if method.is_external && method.body.is_some() {
        if !forensic {
            return Err(LiftError::BodylessMethodHasBody);
        }
        fd.is_external = true;
        fd.params = metadata::external_params(lf, method);
        fd.params.shrink_to_fit();
        fd.annotations.shrink_to_fit();
        return Ok(LiftedDynamicMethod {
            fd,
            diagnostic: Some(LiftDiagnostic {
                func: func_id,
                method_offset: method.offset,
                kind: LiftDiagnosticKind::DeclarationBodyStripped,
            }),
            inst_spans: Vec::new(),
        });
    }

    let Some(body) = method.body.as_ref() else {
        // v0.1 hard-errors on any body-less method. v0.2 keeps the hard
        // error for NON-external methods (parity) in strict mode, lifts
        // external (native/foreign) declarations into bodyless external
        // functions, and in forensic mode degrades missing concrete bodies
        // to external stubs with `MissingBodyStubbed`.
        if !method.is_external {
            if !forensic {
                return Err(LiftError::NoBody);
            }
            fd.is_external = true;
            fd.params = metadata::external_params(lf, method);
            fd.params.shrink_to_fit();
            fd.annotations.shrink_to_fit();
            return Ok(LiftedDynamicMethod {
                fd,
                diagnostic: Some(LiftDiagnostic {
                    func: func_id,
                    method_offset: method.offset,
                    kind: LiftDiagnosticKind::MissingBodyStubbed,
                }),
                inst_spans: Vec::new(),
            });
        }
        fd.params = metadata::external_params(lf, method);
        fd.params.shrink_to_fit();
        fd.annotations.shrink_to_fit();
        return Ok(LiftedDynamicMethod {
            fd,
            diagnostic: None,
            inst_spans: Vec::new(),
        });
    };

    match &body.code {
        erek_abc::MethodCode::Static(_) => {
            return Err(LiftError::StaticFileRequiresStaticLifter);
        }
        erek_abc::MethodCode::Decoded(_) | erek_abc::MethodCode::Span(_) => {}
    }

    // Borrow `Decoded` in O(1) or transiently decode `MethodSpan` ONCE for this
    // method (`#49`, capturing wire byte offsets in the same single decode pass
    // when `capture_bytecode_spans` is enabled).
    let mut span_wire_offsets: Option<(Vec<u32>, u32)> = None;
    let bytecodes_cow: std::borrow::Cow<'_, [erek_abc::isa::Bytecode]> =
        match (capture_bytecode_spans, &body.code) {
            (true, erek_abc::MethodCode::Span(span)) => {
                let pairs = span.decode_with_offsets();
                let mut bcs = Vec::with_capacity(pairs.len());
                let mut offs = Vec::with_capacity(pairs.len());
                for (bc, off) in pairs {
                    bcs.push(bc);
                    offs.push(off);
                }
                let byte_len = u32::try_from(span.bytes().len()).unwrap_or(u32::MAX);
                span_wire_offsets = Some((offs, byte_len));
                std::borrow::Cow::Owned(bcs)
            }
            _ => body.bytecodes(),
        };
    let bytecodes: &[erek_abc::isa::Bytecode] = &bytecodes_cow;
    if bytecodes.is_empty() {
        if forensic && !method.is_external {
            fd.is_external = true;
            fd.params = metadata::external_params(lf, method);
            fd.params.shrink_to_fit();
            fd.annotations.shrink_to_fit();
            return Ok(LiftedDynamicMethod {
                fd,
                diagnostic: Some(LiftDiagnostic {
                    func: func_id,
                    method_offset: method.offset,
                    kind: LiftDiagnosticKind::EmptyBodyStubbed,
                }),
                inst_spans: Vec::new(),
            });
        }
        return Err(LiftError::EmptyBytecode);
    }

    // Arity and arg-slot base come from the decoded code header (B5).
    // The u32 → u16 conversions are checked: overflow is a hard error,
    // never a truncation.
    let param_count =
        u16::try_from(body.num_args).map_err(|_| LiftError::ParamCountOverflow(body.num_args))?;
    let arg_base = u16::try_from(body.num_vregs).map_err(|_| LiftError::FrameTooLarge {
        num_vregs: body.num_vregs,
        num_args: body.num_args,
    })?;
    let frame_limit = arg_base
        .checked_add(param_count)
        .ok_or(LiftError::FrameTooLarge {
            num_vregs: body.num_vregs,
            num_args: body.num_args,
        })?;

    let (try_blocks_cow, dropped_handlers) = if forensic {
        filter_forensic_try_blocks(&body.try_blocks, bytecodes.len())
    } else {
        (std::borrow::Cow::Borrowed(body.try_blocks.as_slice()), 0)
    };
    let try_blocks: &[erek_abc::TryBlock] = &try_blocks_cow;
    let diagnostic = (dropped_handlers > 0).then_some(LiftDiagnostic {
        func: func_id,
        method_offset: method.offset,
        kind: LiftDiagnosticKind::InvalidExceptionHandlersFiltered {
            dropped_count: dropped_handlers,
        },
    });

    let raw_cfg = build_cfg(bytecodes, try_blocks)?;

    // #32: If raw block 0 (bytecode offset 0) has any incoming edge — a
    // loop back-edge (`jmp 0` / `jnez 0`), a single-block self-loop at 0,
    // or an exception handler targeting offset 0 — synthesize a pure,
    // zero-predecessor pre-entry trampoline at `fd.blocks[0]` that
    // unconditionally branches to `header0` (`block_map[0]`, `fd.blocks[1]`).
    // When raw block 0 has no incoming edges, `entry_block` IS `block_map[0]`
    // so block/inst/value numbering stays 100% unchanged.
    let needs_pre_entry = raw_cfg
        .blocks
        .iter()
        .any(|rb| rb.succs.contains(&0) || rb.catch_succs.contains(&0))
        || try_blocks
            .iter()
            .flat_map(|tb| &tb.catches)
            .any(|c| c.handler == 0);

    // Create the function's blocks: optional synthetic pre-entry first,
    // then dense raw block index → IR BlockId in leader order (`R3-A4`).
    let mut block_map: Vec<BlockId> = Vec::with_capacity(raw_cfg.blocks.len());
    let (entry_block, block_base) = {
        let blocks = lf.arenas_mut().blocks_mut();
        let entry = BlockId::new(blocks.len() as u32);
        let base = entry.index();
        blocks.push(Block::default());
        fd.blocks.push(entry);
        if needs_pre_entry {
            for _ in 0..raw_cfg.blocks.len() {
                let bb = BlockId::new(blocks.len() as u32);
                blocks.push(Block::default());
                fd.blocks.push(bb);
                block_map.push(bb);
            }
        } else {
            block_map.push(entry);
            for _ in 1..raw_cfg.blocks.len() {
                let bb = BlockId::new(blocks.len() as u32);
                blocks.push(Block::default());
                fd.blocks.push(bb);
                block_map.push(bb);
            }
        }
        (entry, base)
    };
    let num_fn_blocks = fd.blocks.len();

    // Predecessor edges (both kinds, materialized before SSA — the
    // empty-phi-free construction). Normal edges from terminator
    // successors (plus `pre_entry -> header0` when synthesized);
    // Exceptional edges only for throwing `(protected block → handler)` pairs
    // (`#100`: non-throwing protected blocks remain in `TryRegion.protected`
    // per `X5` without polluting catch-header `Op::Phi`s).
    {
        let blocks = lf.arenas_mut().blocks_mut();
        if needs_pre_entry {
            let header0 = block_map[0];
            blocks[header0.index()].preds.push(Edge {
                from: entry_block,
                kind: EdgeKind::Normal,
            });
        }
        for (bi, raw_block) in raw_cfg.blocks.iter().enumerate() {
            let ir_block = block_map[bi];
            for &succ_bi in &raw_block.succs {
                let succ_bb = block_map[succ_bi];
                let edge = Edge {
                    from: ir_block,
                    kind: EdgeKind::Normal,
                };
                if !blocks[succ_bb.index()].preds.contains(&edge) {
                    blocks[succ_bb.index()].preds.push(edge);
                }
            }
            if !raw_block.catch_succs.is_empty() {
                let raw_may_throw = bytecodes[raw_block.start..raw_block.end]
                    .iter()
                    .any(|bc| !cfg::cannot_throw_ir(bc));
                if raw_may_throw {
                    for &catch_bi in &raw_block.catch_succs {
                        let catch_bb = block_map[catch_bi];
                        let edge = Edge {
                            from: ir_block,
                            kind: EdgeKind::Exceptional,
                        };
                        if !blocks[catch_bb.index()].preds.contains(&edge) {
                            blocks[catch_bb.index()].preds.push(edge);
                        }
                    }
                }
            }
        }
    }

    // Try regions (protected ranges + handler blocks) from the active
    // `try_blocks` slice.
    fd.try_regions = build_try_regions(lf, try_blocks, &raw_cfg, &block_map)?;

    // SSA construction context.
    let mut fx = translate::FnLift::new(
        lf,
        method,
        body,
        class_id,
        func_id,
        bytecodes.len(),
        frame_limit,
        block_base,
        num_fn_blocks,
        block_map,
        raw_cfg,
    );

    // N13 handler seeding: exception dispatch physically delivers the
    // thrown object in the ACCUMULATOR at handler entry (vendor
    // `SET_ACC(exception)`, interpreter_assembly.cpp:7860-7863).
    // - Pure catch handlers (zero `EdgeKind::Normal` predecessors) seed `Acc`
    //   directly with `ExceptionParam(handler)` (`0` phis, fast path).
    // - Mixed handlers (`Normal` + `Exceptional` predecessors) merge `Acc`
    //   edge-specifically via Braun SSA (`ExceptionParam(handler)` on
    //   `Exceptional` edges, predecessor `Acc` on `Normal` edges).
    // - Normal-only handlers (`>= 1` `Normal` and `0` `Exceptional` preds)
    //   read `Acc` directly from their `Normal` predecessor(s).
    {
        let mut handlers: Vec<BlockId> = fd
            .try_regions
            .iter()
            .flat_map(|region| region.catches.iter().map(|c| c.handler))
            .collect();
        handlers.sort_unstable();
        handlers.dedup();
        let has_zero_pred_handler = handlers
            .iter()
            .any(|&h| h != entry_block && fx.lf.arenas().blocks()[h.index()].preds.is_empty());
        let idom_aug = has_zero_pred_handler
            .then(|| compute_lexical_augmented_idom(&fd, fx.lf.arenas().blocks(), block_base));
        for handler in handlers {
            let val = fx.new_value(ValueDef::ExceptionParam(handler), Ty::Any);
            for region in &mut fd.try_regions {
                for catch in &mut region.catches {
                    if catch.handler == handler {
                        catch.exception = val;
                    }
                }
            }
            let (has_normal_pred, has_exc_pred, preds_empty) = {
                let preds = &fx.lf.arenas().blocks()[handler.index()].preds;
                let norm = preds.iter().any(|e| e.kind == EdgeKind::Normal);
                let exc = preds.iter().any(|e| e.kind == EdgeKind::Exceptional);
                (norm, exc, preds.is_empty())
            };
            if !has_normal_pred {
                fx.ssa.write_variable(RegOrAcc::Acc, handler, val);
            } else if has_exc_pred {
                fx.ssa.set_mixed_handler_exc_acc(handler, val);
            }
            if preds_empty
                && handler != entry_block
                && let Some(dom) = &idom_aug
                && let Some(h_rel) = handler.index().checked_sub(block_base)
                && let Some(dom_rel) = dom.idom(h_rel)
                && let Some(&dom_bb) = fd.blocks.get(dom_rel as usize)
            {
                fx.ssa.set_lexical_dom_pred(handler, dom_bb);
            }
        }
    }

    // Entry seeding (B5 + the ABI top-slot convention): arguments arrive
    // in `Reg(num_vregs + i)`; bind each to a fresh Param value.
    // Frame-slot model (T4/§5.3, canonical — erek_ir::frame): the
    // leading params are the vendored implicit frame slots
    // `[func][new.target][this]` (per the callee's
    // `L_ESCallTypeAnnotation;` callType bits; absent → the `0xF`
    // default, the es2abc shape), then the source formals.
    for i in 0..param_count {
        let ty = method
            .arg_types
            .get(i as usize)
            .map(|t| metadata::ty_of(fx.lf, t))
            .unwrap_or(Ty::Any);
        let val = fx.new_value(ValueDef::Param(i), ty);
        fx.ssa
            .write_variable(RegOrAcc::Reg(arg_base + i), entry_block, val);
        fd.params.push(val);
    }

    // N67: `ldthis` reads the frame's thisObj (vendor
    // `EcmaInterpreter::GetThis`, interpreter-inl.cpp:7907-7912), bound
    // from the this-role frame slot — `params[2]` under the `0xF`
    // default, annotation-aware via erek_ir::frame::this_param_index;
    // `None` (→ undefined) for shapes the model can't cover
    // (documented conservative fallback). NOT `params[0]` — the FUNC
    // slot under `0xF` (the superseded convention, N66).
    fx.this_param = fx.lf.backend_this_param_index(&fd).map(|i| fd.params[i]);

    // The entry block has no predecessors: seal it immediately. When a
    // synthetic pre-entry trampoline was inserted (#32), emit its single
    // unconditional Branch into `header0` (`pc: None` so debug line/scope
    // extents attach exclusively to real bytecode instructions).
    fx.ssa.seal_block(entry_block, fx.lf.arenas_mut());
    if needs_pre_entry {
        let header0 = fx.block_map[0];
        fx.emit_void(entry_block, erek_ir::Op::Branch { dest: header0 }, None);
        fx.ssa
            .seal_lexical_dom_children(entry_block, fx.lf.arenas_mut());
    }

    // Translate bytecodes block by block.
    for bi in 0..fx.raw_cfg.blocks.len() {
        let ir_block = fx.block_map[bi];
        let (start, end) = {
            let raw = &fx.raw_cfg.blocks[bi];
            (raw.start, raw.end)
        };
        for (off, bc) in bytecodes[start..end].iter().enumerate() {
            translate::translate_bytecode(&mut fx, bc, start + off, bi, ir_block)?;
        }

        // Every block must end in an explicit terminator; bytecode
        // instructions such as lda/sta may disappear during SSA
        // lifting, so inspect the emitted IR rather than the last
        // source instruction.
        let terminated = fx.lf.arenas().blocks()[ir_block.index()]
            .insts
            .last()
            .and_then(|&iid| fx.lf.arenas().insts().get(iid.index()))
            .is_some_and(|inst| inst.op.is_terminator());
        if !terminated {
            let single_dest = match fx.raw_cfg.blocks[bi].succs.as_slice() {
                [succ_bi] => Some(fx.block_map[*succ_bi]),
                _ => None,
            };
            match single_dest {
                Some(dest) => fx.emit_void(ir_block, erek_ir::Op::Branch { dest }, None),
                None => fx.emit_void(ir_block, erek_ir::Op::Unreachable, None),
            }
        }

        // Seal successors whose predecessors (and any lexical-augmented
        // dominator parent on zero-pred catch handlers) have all been processed
        // (`entry_block` and `block_map[0..=bi]` have monotonically increasing
        // `BlockId`s <= `ir_block`, giving an O(1) predecessor check).
        fx.ssa.seal_ready_successors(
            ir_block,
            &fx.raw_cfg.blocks[bi],
            &fx.block_map,
            fx.lf.arenas_mut(),
        );
    }

    // Seal any remaining unsealed blocks in raw-block order (`N20`).
    fx.ssa
        .seal_remaining_blocks(&fx.block_map, fx.lf.arenas_mut());

    // Post-translation IR consistency pass (`#100`): if a raw block containing
    // `!cannot_throw_ir(bc)` (e.g. `deprecated.ldmodulevar` in local mode)
    // emitted zero `Op::effects().may_throw` instructions, strip its outgoing
    // `EdgeKind::Exceptional` edges and matching handler `Op::Phi` entries.
    prune_non_throwing_exceptional_edges(&fd, fx.lf.arenas_mut(), &mut fx.ssa, block_base);

    // Record the function's frame-initial constant ValueIds (#30).
    fd.frame_init_consts = fx.ssa.frame_init_consts.clone();

    // N18 dead-island sweep over Normal successors + lexical TryRegion coverage.
    sweep_dead_blocks(&mut fd, fx.lf.arenas_mut(), block_base);

    // Finalize iterative trivial-phi cascade (including any phis reduced to a
    // single live predecessor by edge pruning or `sweep_dead_blocks`) and
    // rewrite all surviving instruction operands and debug references.
    fx.ssa.finalize_function_data(fx.lf.arenas_mut(), &mut fd);

    // Debug data (line/column tables keyed by the lifted InstIds,
    // locals with scope extents, param names, source file/code).
    metadata::finish_debug(&mut fx, &mut fd);

    let mut inst_spans = Vec::new();
    if capture_bytecode_spans {
        let wire_offsets = match &span_wire_offsets {
            Some((offs, byte_len)) => Some((offs.as_slice(), *byte_len)),
            None => body
                .wire_offsets()
                .map(|w| (w.inst_offsets, w.code_byte_len)),
        };
        if let Some((offs, code_byte_len)) = wire_offsets {
            let blocks_arena = fx.lf.arenas().blocks();
            for &bb in &fd.blocks {
                for &iid in &blocks_arena[bb.index()].insts {
                    if let Some(&pc_idx) = fx.inst_pc.get(&iid)
                        && let Some(&start_pc) = offs.get(pc_idx as usize)
                    {
                        let end_pc = offs
                            .get((pc_idx as usize).saturating_add(1))
                            .copied()
                            .unwrap_or(code_byte_len);
                        inst_spans
                            .push((iid, erek_ir::BytecodeSpan::new(func_id, start_pc, end_pc)));
                    }
                }
            }
        }
    }

    shrink_function_data(&mut fd, fx.lf.arenas_mut());

    Ok(LiftedDynamicMethod {
        fd,
        diagnostic,
        inst_spans,
    })
}

/// Build structured try regions from the active `try_blocks` slice.
/// Catch exception values start as a placeholder and are filled by the
/// N13 handler seeding in [`lift_method_with`].
fn build_try_regions<'f, B: LiftBackend<'f>>(
    lf: &mut B,
    try_blocks: &[erek_abc::TryBlock],
    raw_cfg: &RawCfg,
    block_map: &[BlockId],
) -> Result<Vec<TryRegion>, LiftError> {
    let mut regions = Vec::with_capacity(try_blocks.len());

    for try_block in try_blocks {
        let try_start = try_block.start as usize;
        let try_end = try_start.saturating_add(try_block.len as usize);

        // All IR blocks overlapping `[try_start, try_end)` are protected (`O(log B + |protected|)`).
        let first_bi = raw_cfg.blocks.partition_point(|b| b.end <= try_start);
        let end_bi = raw_cfg.blocks.partition_point(|b| b.start < try_end);
        let protected = if first_bi < end_bi {
            block_map
                .get(first_bi..end_bi)
                .map(<[BlockId]>::to_vec)
                .unwrap_or_else(|| {
                    (first_bi..end_bi)
                        .filter_map(|bi| block_map.get(bi).copied())
                        .collect()
                })
        } else {
            Vec::new()
        };

        let mut catches = Vec::with_capacity(try_block.catches.len());
        for c in &try_block.catches {
            let Some(&handler_bi) = raw_cfg.leader_to_block.get(&(c.handler as usize)) else {
                continue;
            };
            let Some(&handler) = block_map.get(handler_bi) else {
                continue;
            };
            let type_class = match c.type_class {
                Some(sid) => Some(
                    lf.backend_class_of_descriptor(sid)
                        .ok_or(LiftError::UnresolvedEntity(sid.index() as u32))?,
                ),
                None => None,
            };
            catches.push(Catch {
                handler,
                // Filled by the N13 handler seeding (the placeholder is never
                // observed: every handler block is seeded before translation,
                // and the sweep prunes dead catches afterwards).
                exception: ValueId::new(u32::MAX),
                type_class,
            });
        }

        regions.push(TryRegion { protected, catches });
    }

    Ok(regions)
}

#[cfg(test)]
mod tests;
