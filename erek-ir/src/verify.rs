//! Structural, entity-bijection, constant-DAG, exception-region (`X1`–`X4`),
//! and split SSA dominance verifier (`N27`, `N38`, `N45`, `N64`: the verifier
//! is a first-class library contract, not a debug-build afterthought).
//!
//! Checks, across the whole [`Module`] ([`verify_module`],
//! [`verify_module_with_exec`]) and per function ([`verify_func`]):
//!
//! - **Arena, symbol, entity & `ModuleRecord` invariants**: arena index bounds,
//!   disjoint cross-function block/instruction ownership, class↔method and
//!   class↔[`ModuleRecord`](crate::ModuleRecord) owner bijections, iterative
//!   acyclic [`ClassData::super_class`](crate::ClassData::super_class)
//!   hierarchies, static vs. instance [`FieldData`](crate::FieldData) modifier
//!   parity, [`EtsAsyncOp`](Op::EtsAsyncOp) operand shapes, and iterative
//!   3-color [`ConstPool`](crate::ConstPool) acyclicity
//!   ([`VerifyErrorKind::ConstCycle`]).
//! - **Exception-region consistency (`X1`–`X4`)**: structured
//!   [`TryRegion`](crate::TryRegion) coverage vs. incoming
//!   [`EdgeKind::Exceptional`] edges on catch handlers (throwing protected
//!   blocks wire exceptional edges to their enclosing catch handlers, while
//!   non-throwing protected blocks may retain lexical coverage without dead
//!   exceptional edges; `#100`).
//! - **Pre-throw / post-normal-exit split SSA dominance (`R2-D1`, `N45`,
//!   `N64`)**: every use is dominated by its definition over actual reachable
//!   `Normal` and `Exceptional` edges in `O(1)` per query via
//!   `cfg::SplitValueDom` (backed by [`crate::cfg::IndexedDom`]). Entry-defined
//!   values (`Param`, entry-block results before the first throw, `Const`)
//!   dominate everything;
//!   [`ValueDef::ExceptionParam`] values are valid in their owning handler and
//!   its dominated downstream; [`Op::Phi`] entries are edge uses checked
//!   against the predecessor's post-normal-exit (`EdgeKind::Normal`) or
//!   pre-first-throw (`EdgeKind::Exceptional`) dominance point. Cross-block
//!   `SplitValueDom` dominance checks apply to blocks reachable from the entry
//!   block, while unreachable blocks still enforce intra-block linear
//!   use-after-definition ordering (`VerifyErrorKind::UseBeforeDef`).
//! - **`N27`**: a phi on a *reachable* block with no predecessors is an error
//!   (no incoming edge can carry it a value).
//! - **Terminators, result parity & `Op::Switch`**: [`Inst::result`](crate::Inst::result)
//!   agrees with [`Op::has_result`]; phis form a contiguous leading prefix;
//!   exactly one terminator ends each block; [`Op::Switch`] cases reference
//!   valid scalar constants and block-local targets matching [`Block::preds`](crate::Block::preds).
//! - **Arity**: fixed-arity ops match [`Op::arity`]; a phi's entry count equals
//!   the block's predecessor count.
//! - **`N38` (warning, not error)**: a handler phi joining distinct values
//!   across exceptional edges is an imprecise join — passes must not
//!   constant-fold it.
//!
//! All findings are collected deterministically (`N20`), never panicked on:
//! errors in [`VerifyError`], warnings in [`VerifyWarning`], both bundled in
//! [`VerifyReport`].

use core::hash::Hash;
use std::fmt;
use std::sync::{Condvar, Mutex};

use crate::cfg::{ExceptionHandlerMap, NormalSuccs, SplitValueDom, normal_succs};
use crate::collections::{BitSet, DenseId, DetHashMap, DetHashSet, DetKey};
use crate::consts::ConstView;
use crate::exec::{Executor, SERIAL, chunk_layout, map_chunks_ordered};
use crate::frame::FrameAbi;
use crate::function::{Edge, EdgeKind, FunctionData, ValueDef};
use crate::id::{BlockId, ClassId, ConstId, FieldId, FuncId, InstId, ModuleRecordId, Sym, ValueId};
use crate::module::{
    AnnValue, Dialect, EsModule, ExportDecl, ImportDecl, Modifiers, Module, ModuleRecordKind,
    StaticClassType, StaticNominalRole,
};
use crate::op::{CallKind, EnvBase, EtsAsyncKind, LexEnvKind, Op, OwnStoreKind, StaticScalarTy};
use crate::ty::{
    StaticTy, Ty, canonicalize_static_class_type_by_desc, classify_module_effective_static_types,
};

/// The error taxonomy. All variants derive their messages via thiserror
/// (library rule: errors via thiserror, no panics on data).
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum VerifyErrorKind {
    /// A non-external function must have a body.
    #[error("function has no blocks but is not external")]
    MissingBody,
    /// A block id listed twice in one function.
    #[error("block list contains duplicate {0}")]
    DuplicateBlock(BlockId),
    /// A block id outside the module's block arena.
    #[error("{0} is outside the block arena")]
    BlockOutOfArena(BlockId),
    /// An instruction id outside the module's inst arena.
    #[error("{0} is outside the inst arena")]
    InstOutOfArena(InstId),
    /// `Inst.block` disagrees with the block listing the instruction.
    #[error("instruction is listed in {expected} but records its block as {actual}")]
    InstBlockMismatch {
        /// The block listing the instruction.
        expected: BlockId,
        /// The block the instruction records.
        actual: BlockId,
    },
    /// A block must contain at least its terminator.
    #[error("block has no instructions (missing terminator)")]
    EmptyBlock,
    /// The last instruction is not a terminator.
    #[error("block does not end with a terminator")]
    MissingTerminator,
    /// A terminator appears before the last instruction (so the block
    /// would have two).
    #[error("terminator in the middle of a block")]
    MidBlockTerminator,
    /// Phis must lead the block.
    #[error("phi node after a non-phi instruction")]
    PhiAfterNonPhi,
    /// [`Op::operands`] disagrees with [`Op::arity`] (taxonomy drift).
    #[error("op arity mismatch: taxonomy declares {expected} operands, operands() yields {actual}")]
    ArityMismatch {
        /// The taxonomy-declared operand count.
        expected: usize,
        /// The operand count `operands()` yields.
        actual: usize,
    },
    /// Phi entry count must equal the predecessor count.
    #[error("phi has {entries} entries but block has {preds} predecessors")]
    PhiArity {
        /// The phi's entry count.
        entries: usize,
        /// The block's predecessor count.
        preds: usize,
    },
    /// A phi entry must key on one of the block's predecessor edges.
    #[error("phi entry edge {edge:?} is not a predecessor edge of the block")]
    PhiForeignEdge {
        /// The offending entry edge.
        edge: Edge,
    },
    /// Duplicate phi entry edge.
    #[error("phi contains duplicate entry edge {edge:?}")]
    PhiDuplicateEdge {
        /// The duplicated entry edge.
        edge: Edge,
    },
    /// N27: a phi on a reachable zero-predecessor block can never receive
    /// a value.
    #[error("phi on a reachable block with no predecessors (N27)")]
    ZeroPredPhi,
    /// The entry block may only be its own predecessor (loop back-edge).
    #[error("entry block has a predecessor from another block")]
    EntryHasPred,
    /// Predecessor edge lists are sets.
    #[error("duplicate predecessor edge {0:?}")]
    DuplicatePred(Edge),
    /// Predecessor edges must originate inside the function.
    #[error("predecessor {0} is not in this function")]
    ForeignPred(BlockId),
    /// A Normal predecessor's terminator must actually target the block.
    #[error("normal predecessor {0}'s terminator does not target this block")]
    PredDoesNotTarget(BlockId),
    /// An Exceptional predecessor must have a try region dispatching to
    /// this handler.
    #[error("exceptional predecessor {0} has no try region dispatching to this handler")]
    ExceptionalPredWithoutRegion(BlockId),
    /// Terminator targets must be inside the function.
    #[error("successor {0} is not in this function")]
    ForeignSuccessor(BlockId),
    /// CFG edge symmetry: the successor must list the edge.
    #[error("successor {0} is missing this block from its predecessors")]
    SuccessorMissingPred(BlockId),
    /// Exceptional edges are first-class (`T5`, `#100`): every throwing
    /// protected block (and any non-throwing protected block that retains an
    /// `Exceptional` edge to another covering handler) must be listed as an
    /// `Exceptional` predecessor.
    #[error(
        "handler {handler} is missing the exceptional predecessor edge from protected block {protected}"
    )]
    MissingExceptionalPred {
        /// The catch handler.
        handler: BlockId,
        /// The protected block whose exceptional edge is missing.
        protected: BlockId,
    },
    /// Try regions reference only the function's own blocks.
    #[error("try region references foreign block {0}")]
    ForeignTryBlock(BlockId),
    /// Catch handlers must be blocks of this function.
    #[error("try region references foreign handler {0}")]
    ForeignHandler(BlockId),
    /// A try region protects a block at most once.
    #[error("try region contains duplicate protected block {0}")]
    DuplicateTryBlock(BlockId),
    /// The catch's exception value must be defined by the dispatch at
    /// that handler.
    #[error("catch exception value {value} is not defined by ExceptionParam({handler})")]
    BadExceptionParam {
        /// The catch's exception value.
        value: ValueId,
        /// The handler block.
        handler: BlockId,
    },
    /// A result value id outside the value arena.
    #[error("result value {0} is outside the value arena")]
    ValueOutOfArena(ValueId),
    /// A result's `ValueDef` must point back at its instruction.
    #[error("result {value} has mismatched definition {actual:?}")]
    ResultDefMismatch {
        /// The result value.
        value: ValueId,
        /// The definition it actually carries.
        actual: ValueDef,
    },
    /// A parameter's `ValueDef` must be `Param` of its index.
    #[error("parameter value {value} has mismatched definition {actual:?}")]
    ParamDefMismatch {
        /// The parameter value.
        value: ValueId,
        /// The definition it actually carries.
        actual: ValueDef,
    },
    /// A use of a value id outside the value arena.
    #[error("uses undefined value {0}")]
    UndefinedValue(ValueId),
    /// A use of a value owned by another function (or by nothing).
    #[error("value {0} is not owned by this function")]
    ForeignValue(ValueId),
    /// Within one block the def must precede the use.
    #[error("uses {value} before its definition in the same block")]
    UseBeforeDef {
        /// The misused value.
        value: ValueId,
    },
    /// N45: cross-block uses need Normal-edge dominance.
    #[error(
        "uses {value} whose definition in {def_block} does not dominate this block (over Normal edges)"
    )]
    UseNotDominated {
        /// The misused value.
        value: ValueId,
        /// The block its definition lives in.
        def_block: BlockId,
    },
    /// N45 for phi edge uses.
    #[error(
        "phi entry from {pred} uses {value} whose definition in {def_block} does not dominate the predecessor (over Normal edges)"
    )]
    PhiUseNotDominated {
        /// The phi entry's source block.
        pred: BlockId,
        /// The misused value.
        value: ValueId,
        /// The block its definition lives in.
        def_block: BlockId,
    },
    /// Exception params live in their handler and its downstream.
    #[error(
        "uses exception value {value} delivered at handler {handler} — not available here (N45)"
    )]
    ExceptionParamOutOfScope {
        /// The exception value.
        value: ValueId,
        /// The handler it was delivered at.
        handler: BlockId,
    },
    /// Exception params on phi edges: valid on an incoming `Exceptional` edge
    /// into `handler` itself or on an edge whose source is dominated by `handler`.
    #[error(
        "phi entry from {pred} uses exception value {value} delivered at handler {handler} (N45)"
    )]
    ExceptionParamPhiOutOfScope {
        /// The phi entry's source block.
        pred: BlockId,
        /// The exception value.
        value: ValueId,
        /// The handler it was delivered at.
        handler: BlockId,
    },
    /// A class reference outside the class table (module level).
    #[error("class {0} is outside the class table")]
    ClassOutOfRange(ClassId),
    /// A function reference outside the function table (module level).
    #[error("function {0} is outside the function table")]
    FuncOutOfRange(FuncId),
    /// A constant reference outside the const pool (module level).
    #[error("constant {0} is outside the const pool")]
    ConstOutOfRange(ConstId),
    /// `Inst.result` presence disagrees with [`Op::has_result`].
    #[error(
        "instruction result presence ({has_result}) disagrees with op.has_result() ({op_expects_result})"
    )]
    ResultPresenceMismatch {
        /// Whether `inst.result` is `Some`.
        has_result: bool,
        /// Whether `inst.op.has_result()` is `true`.
        op_expects_result: bool,
    },
    /// An `InstId` listed more than once across blocks or functions.
    #[error("duplicate instruction listing {0}")]
    DuplicateInst(InstId),
    /// A `ValueId` defined more than once (duplicate param, catch exception, or cross-function claim).
    #[error("duplicate value definition {0}")]
    DuplicateValueDef(ValueId),
    /// `Op::Call` receiver/argument shape violates [`CallKind`] invariants.
    #[error("invalid call operand shape for {kind:?}")]
    InvalidCallShape {
        /// The call kind whose structural contract was violated.
        kind: CallKind,
    },
    /// `LexEnvKind` or `OwnStoreKind` violates its opcode invariant (`#55`).
    #[error("invalid op modifier on {inst}: {detail}")]
    InvalidOpModifier {
        /// The offending instruction id.
        inst: InstId,
        /// Description of the violated modifier rule.
        detail: &'static str,
    },
    /// A symbol reference outside `module.sym`.
    #[error("symbol {0} is outside the symbol table")]
    SymOutOfRange(Sym),
    /// A cycle in `ConstPool` literal references (`ArrayLiteral`, `TypedArrayLiteral`, or `ObjectLiteral`).
    #[error("constant {0} participates in a literal-shape cycle")]
    ConstCycle(ConstId),
    /// A bodyless declaration (`EXTERNAL`, `ABSTRACT`, or `NATIVE`) carries body blocks (`T6`).
    #[error("external/abstract/native function must not have body blocks")]
    ExternalFunctionHasBody,
    /// A field reference outside the owning class's field table.
    #[error("field {field} is outside class {class}'s field table")]
    FieldOutOfRange {
        /// The referenced class.
        class: ClassId,
        /// The out-of-range field id.
        field: FieldId,
    },
    /// A function id is listed more than once across `ClassData::methods`.
    #[error("function {0} is listed multiple times across class method tables")]
    DuplicateClassMethod(FuncId),
    /// `ClassData::methods` lists a function whose `class_id` names another class.
    #[error("class {class} lists method {func}, whose class_id is {actual_class}")]
    ClassMethodOwnerMismatch {
        /// The class listing `func` in `methods`.
        class: ClassId,
        /// The mismatched function id.
        func: FuncId,
        /// The `class_id` recorded on `func`.
        actual_class: ClassId,
    },
    /// A function in `module.functions` is missing from `module.classes[func.class_id].methods`.
    #[error("function {func} declares class_id {class} but is missing from its methods list")]
    UnlistedClassMethod {
        /// The expected owning class.
        class: ClassId,
        /// The unlisted function id.
        func: FuncId,
    },
    /// `DebugData` references an in-arena `InstId` that does not belong to this function.
    #[error("debug info references instruction {0} not in this function")]
    DebugInstNotInFunc(InstId),
    /// A [`Const`](crate::Const) entry or constant-referencing site has an incompatible payload shape.
    #[error("constant {const_id} has invalid payload shape: {detail}")]
    InvalidConstShape {
        /// The offending constant id.
        const_id: ConstId,
        /// Description of the violated shape invariant.
        detail: &'static str,
    },
    /// A module-record reference outside `Module::module_records`.
    #[error("module record {0} is outside the module-record table")]
    ModuleRecordOutOfRange(ModuleRecordId),
    /// Bidirectional `ClassData::module_record` <-> `ModuleRecord::owner_class` mismatch.
    #[error(
        "module-record ownership mismatch between {class} (module_record={class_record:?}) and {module_record} (owner_class={record_owner:?})"
    )]
    ModuleRecordOwnerMismatch {
        /// The class participating in the mismatched link.
        class: ClassId,
        /// The module record participating in the mismatched link.
        module_record: ModuleRecordId,
        /// `ClassData::module_record` recorded on `class`.
        class_record: Option<ModuleRecordId>,
        /// `ModuleRecord::owner_class` recorded on `module_record`.
        record_owner: Option<ClassId>,
    },
    /// `FunctionData::frame_abi` violates calling-convention invariants (`#107`).
    #[error("invalid frame_abi {frame_abi:?} for dialect {dialect:?}: {detail}")]
    InvalidFrameAbi {
        /// The function's execution dialect.
        dialect: Dialect,
        /// The offending calling-convention descriptor.
        frame_abi: FrameAbi,
        /// Description of the violated invariant.
        detail: &'static str,
    },
    /// `ModuleRecord::entry_func` belongs to a different class than `ModuleRecord::owner_class`.
    #[error(
        "module record {module_record} declares owner_class {owner_class} but entry_func {entry_func} belongs to {actual_class}"
    )]
    ModuleRecordEntryClassMismatch {
        /// The offending module record id.
        module_record: ModuleRecordId,
        /// `owner_class` declared on the module record.
        owner_class: ClassId,
        /// `entry_func` declared on the module record.
        entry_func: FuncId,
        /// `FunctionData::class_id` recorded on `entry_func`.
        actual_class: ClassId,
    },
    /// Static vs. instance field access disagrees with `FieldData::modifiers` (`STATIC`).
    #[error(
        "field {field} of class {class} static modifier mismatch (expected static={expected_static})"
    )]
    FieldStaticMismatch {
        /// The referenced class.
        class: ClassId,
        /// The referenced field id.
        field: FieldId,
        /// `true` for `LoadStaticField`/`StoreStaticField`, `false` for `LoadField`/`StoreField`.
        expected_static: bool,
    },
    /// `ClassData` supertype graph (`super_class` and `interfaces`) contains a cycle.
    #[error("class {0} participates in a super_class/interface inheritance cycle")]
    ClassInheritanceCycle(ClassId),
    /// `ClassData::static_type` violates structural invariants (`BoxedPrimitive`
    /// non-scalar, `PrimitiveReflect` reference target, `FixedArray` void /
    /// non-static / `PrimitiveReflect` element, or empty / void / non-static /
    /// `PrimitiveReflect` `Union` member).
    #[error("class {class} has invalid static_type metadata: {detail}")]
    InvalidStaticClassType {
        /// The offending class id.
        class: ClassId,
        /// Description of the violated static_type invariant.
        detail: &'static str,
    },
    /// `ClassData::static_type` `FixedArray` / `Union` / `PrimitiveReflect` containment graph contains a cycle.
    #[error("class {0} participates in a cyclic FixedArray/Union static_type graph")]
    StaticTypeCycle(ClassId),
}

/// The warning taxonomy (non-fatal findings).
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum VerifyWarningKind {
    /// N38: a handler phi joining distinct values across exceptional
    /// edges reads an imprecise join — passes must not fold it to a
    /// constant.
    #[error(
        "handler phi joins {count} distinct values across exceptional edges — imprecise join; passes must NOT constant-fold it (N38)"
    )]
    HandlerPhiImpreciseJoin {
        /// The handler block carrying the phi.
        handler: BlockId,
        /// How many distinct values join across exceptional edges.
        count: usize,
    },
}

/// A verification error with location context.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VerifyError {
    /// The function being verified (`None` for module-level findings).
    pub func: Option<FuncId>,
    /// The block, when applicable.
    pub block: Option<BlockId>,
    /// The instruction, when applicable.
    pub inst: Option<InstId>,
    /// What is wrong.
    pub kind: VerifyErrorKind,
}

impl fmt::Display for VerifyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "verify error")?;
        if let Some(func) = self.func {
            write!(f, " in {func}")?;
        }
        if let Some(bb) = self.block {
            write!(f, " {bb}")?;
        }
        if let Some(i) = self.inst {
            write!(f, " {i}")?;
        }
        write!(f, ": {}", self.kind)
    }
}

impl std::error::Error for VerifyError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(&self.kind)
    }
}

/// A verification warning with location context.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VerifyWarning {
    /// The function being verified.
    pub func: Option<FuncId>,
    /// The block, when applicable.
    pub block: Option<BlockId>,
    /// The instruction, when applicable.
    pub inst: Option<InstId>,
    /// What is suspicious.
    pub kind: VerifyWarningKind,
}

impl fmt::Display for VerifyWarning {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "verify warning")?;
        if let Some(func) = self.func {
            write!(f, " in {func}")?;
        }
        if let Some(bb) = self.block {
            write!(f, " {bb}")?;
        }
        if let Some(i) = self.inst {
            write!(f, " {i}")?;
        }
        write!(f, ": {}", self.kind)
    }
}

impl std::error::Error for VerifyWarning {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(&self.kind)
    }
}

/// The outcome of verifying a module or function: errors (hard
/// violations) and warnings (N38 channel).
#[must_use]
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct VerifyReport {
    /// Hard violations.
    pub errors: Vec<VerifyError>,
    /// Non-fatal findings.
    pub warnings: Vec<VerifyWarning>,
}

impl VerifyReport {
    /// Whether no errors were found (warnings do not affect this).
    #[must_use]
    pub fn is_ok(&self) -> bool {
        self.errors.is_empty()
    }
}

/// Normal-edge successors of `bb` (stack-inline for `0..=2` targets, heap-spilled
/// for `>= 3`-way [`Op::Switch`]).
#[inline]
fn block_normal_succs(module: &Module, bb: BlockId) -> NormalSuccs {
    let Some(block) = module.block(bb) else {
        return NormalSuccs::default();
    };
    let Some(&last) = block.insts.last() else {
        return NormalSuccs::default();
    };
    let Some(inst) = module.inst(last) else {
        return NormalSuccs::default();
    };
    normal_succs(&inst.op)
}

/// Precomputed normal-edge successor table for one basic block (`#107` `P3-8`):
/// keeps encounter-ordered [`NormalSuccs`] stack-inline for `0..=2` successors
/// (`0` heap allocation) and populates a sorted slice only when `ordered.len() > 2`,
/// reducing `K`-way [`Op::Switch`] `PredDoesNotTarget` checks from `O(K^2)` to
/// `O(K log K)`.
struct BlockNormalTargets {
    ordered: NormalSuccs,
    sorted_large: Vec<BlockId>,
}

impl BlockNormalTargets {
    #[inline]
    fn from_block(module: &Module, bb: BlockId) -> Self {
        let ordered = block_normal_succs(module, bb);
        let slice = ordered.as_slice();
        let sorted_large = if slice.len() > 2 {
            let mut v = slice.to_vec();
            v.sort_unstable();
            v
        } else {
            Vec::new()
        };
        Self {
            ordered,
            sorted_large,
        }
    }

    #[inline]
    fn has_target(&self, target: BlockId) -> bool {
        if self.sorted_large.is_empty() {
            self.ordered.as_slice().contains(&target)
        } else {
            self.sorted_large.binary_search(&target).is_ok()
        }
    }
}

#[inline]
const fn is_literal_shape_const(c: ConstView<'_>) -> bool {
    c.is_composite()
}

/// Threshold below which predecessor and `Op::Phi` edge lists are scanned
/// linearly in L1 cache rather than populating a sparse [`DetHashSet<Edge>`].
const SMALL_EDGE_SCAN_LIMIT: usize = 8;

/// Maximum hash-table bucket capacity retained across per-block and
/// per-function [`VerifyScratch`] resets; tables grown beyond this watermark
/// by an outlier high-fan-in block or function are dropped back to empty
/// default tables so subsequent `.clear()` calls never degrade to
/// `O(max_ever_capacity)`.
const SCRATCH_HASH_CAP_WATERMARK: usize = 1024;

/// Arena-size threshold below which standalone [`verify_func`] allocates
/// module-sized dense stamp arrays directly instead of sparse single-function
/// hash fallbacks.
const SINGLE_FUNC_DENSE_THRESHOLD: usize = 4096;

/// Minimum function count at which [`verify_module_with_exec`] activates
/// parallel chunk verification when `exec.parallelism() > 1`.
const PARALLEL_VERIFY_MIN_FUNCS: usize = 64;

/// Minimum functions per chunk on the parallel [`verify_module_with_exec`] path.
const PARALLEL_VERIFY_MIN_CHUNK_FUNCS: usize = 64;

/// Upper bound on effective verifier concurrency (`<= 64` worker leases and
/// `<= 256` chunks regardless of what `exec.parallelism()` reports).
const MAX_VERIFY_PARALLELISM: usize = 64;

#[inline]
fn reset_det_hash_set<T: DetKey>(set: &mut DetHashSet<T>) {
    if set.capacity() > SCRATCH_HASH_CAP_WATERMARK {
        *set = DetHashSet::default();
    } else if !set.is_empty() {
        set.clear();
    }
}

#[inline]
fn clear_det_hash_set_for_len<T: DetKey>(set: &mut DetHashSet<T>, incoming_len: usize) {
    if set.capacity() > SCRATCH_HASH_CAP_WATERMARK && incoming_len <= SCRATCH_HASH_CAP_WATERMARK {
        *set = DetHashSet::default();
    } else if !set.is_empty() {
        set.clear();
    }
}

#[inline]
fn reset_det_hash_map<K: DetKey, V>(map: &mut DetHashMap<K, V>) {
    if map.capacity() > SCRATCH_HASH_CAP_WATERMARK {
        *map = DetHashMap::default();
    } else if !map.is_empty() {
        map.clear();
    }
}

/// Module-wide bounded deduplication set: indices `< limit` use a fixed-size
/// [`BitSet`] (never auto-grown on adversarial `u32::MAX` IDs), while
/// out-of-bounds indices `>= limit` fall back to a lazy [`DetHashSet`].
struct BoundedGlobalSet<K: DenseId + DetKey + Hash> {
    limit: usize,
    in_bounds: BitSet,
    out_of_bounds: DetHashSet<K>,
}

impl<K: DenseId + DetKey + Hash> BoundedGlobalSet<K> {
    fn new(limit: usize) -> Self {
        Self {
            limit,
            in_bounds: BitSet::new(limit),
            out_of_bounds: DetHashSet::default(),
        }
    }

    #[inline]
    fn insert(&mut self, item: K) -> bool {
        let idx = DenseId::index(item);
        if idx < self.limit {
            self.in_bounds.set(idx)
        } else {
            self.out_of_bounds.insert(item)
        }
    }
}

/// Reusable generation-stamped bounded set (`O(1)` cross-function [`Self::reset`]
/// via `cur_gen += 1`, zeroing `stamps` only on `u32::MAX` wrap-around) paired
/// with a lazy [`DetHashSet`] fallback for out-of-arena IDs (`>= limit`).
struct StampedSet<K: DenseId + DetKey + Hash> {
    limit: usize,
    cur_gen: u32,
    stamps: Vec<u32>,
    out_of_bounds: DetHashSet<K>,
}

impl<K: DenseId + DetKey + Hash> StampedSet<K> {
    fn new(limit: usize) -> Self {
        Self {
            limit,
            cur_gen: 1,
            stamps: vec![0u32; limit],
            out_of_bounds: DetHashSet::default(),
        }
    }

    #[inline]
    fn reset(&mut self) {
        if self.cur_gen == u32::MAX {
            self.stamps.fill(0);
            self.cur_gen = 1;
        } else {
            self.cur_gen += 1;
        }
        reset_det_hash_set(&mut self.out_of_bounds);
    }

    #[inline]
    fn insert(&mut self, item: K) -> bool {
        let idx = DenseId::index(item);
        if idx < self.limit {
            let slot = &mut self.stamps[idx];
            if *slot == self.cur_gen {
                false
            } else {
                *slot = self.cur_gen;
                true
            }
        } else {
            self.out_of_bounds.insert(item)
        }
    }

    #[inline]
    fn contains(&self, item: K) -> bool {
        let idx = DenseId::index(item);
        if idx < self.limit {
            self.stamps[idx] == self.cur_gen
        } else {
            self.out_of_bounds.contains(&item)
        }
    }
}

/// Reusable generation-stamped bounded `K -> usize` map (`O(1)` cross-function
/// [`Self::reset`]) storing compact `u32` positions inline (spilling `>= u32::MAX`
/// or out-of-arena keys `>= limit` into a lazy [`DetHashMap`]).
struct StampedUsizeMap<K: DenseId + DetKey + Hash> {
    limit: usize,
    cur_gen: u32,
    stamps: Vec<u32>,
    values: Vec<u32>,
    out_of_bounds: DetHashMap<K, usize>,
}

impl<K: DenseId + DetKey + Hash> StampedUsizeMap<K> {
    fn new(limit: usize) -> Self {
        Self {
            limit,
            cur_gen: 1,
            stamps: vec![0u32; limit],
            values: vec![0u32; limit],
            out_of_bounds: DetHashMap::default(),
        }
    }

    #[inline]
    fn reset(&mut self) {
        if self.cur_gen == u32::MAX {
            self.stamps.fill(0);
            self.cur_gen = 1;
        } else {
            self.cur_gen += 1;
        }
        reset_det_hash_map(&mut self.out_of_bounds);
    }

    #[inline]
    fn insert(&mut self, item: K, val: usize) {
        let idx = DenseId::index(item);
        if idx < self.limit {
            self.stamps[idx] = self.cur_gen;
            match u32::try_from(val) {
                Ok(v32) if v32 != u32::MAX => {
                    self.values[idx] = v32;
                }
                _ => {
                    self.values[idx] = u32::MAX;
                    self.out_of_bounds.insert(item, val);
                }
            }
        } else {
            self.out_of_bounds.insert(item, val);
        }
    }

    #[inline]
    fn insert_if_absent(&mut self, item: K, val: usize) {
        let idx = DenseId::index(item);
        if idx < self.limit {
            if self.stamps[idx] != self.cur_gen {
                self.insert(item, val);
            }
        } else {
            self.out_of_bounds.entry(item).or_insert(val);
        }
    }

    #[inline]
    fn get(&self, item: K) -> Option<usize> {
        let idx = DenseId::index(item);
        if idx < self.limit {
            if self.stamps[idx] != self.cur_gen {
                None
            } else {
                let v32 = self.values[idx];
                if v32 != u32::MAX {
                    Some(v32 as usize)
                } else {
                    self.out_of_bounds.get(&item).copied()
                }
            }
        } else {
            self.out_of_bounds.get(&item).copied()
        }
    }
}

/// Reusable bounded dense/sparse scratch buffers amortized across all functions
/// in [`verify_module`] (and bounded to `O(|func|)` on standalone [`verify_func`]
/// calls inside large modules).
struct VerifyScratch {
    defined: StampedSet<ValueId>,
    temp_values: StampedSet<ValueId>,
    func_blocks: StampedSet<BlockId>,
    region_seen_blocks: StampedSet<BlockId>,
    block_to_idx: StampedUsizeMap<BlockId>,
    seen_insts: StampedSet<InstId>,
    inst_pos: StampedUsizeMap<InstId>,
    block_succ_table: Vec<BlockNormalTargets>,
    requires_exc_edge: Vec<bool>,
    large_pred_sets: DetHashMap<BlockId, DetHashSet<Edge>>,
    seen_edges: DetHashSet<Edge>,
    seen_phi_edges: DetHashSet<Edge>,
    catch_pairs: DetHashSet<(BlockId, ValueId)>,
    dup_tracker: Option<ChunkDupTracker>,
    needs_serial_dup_replay: bool,
}

impl VerifyScratch {
    fn with_limits(block_limit: usize, inst_limit: usize, value_limit: usize) -> Self {
        Self {
            defined: StampedSet::new(value_limit),
            temp_values: StampedSet::new(value_limit),
            func_blocks: StampedSet::new(block_limit),
            region_seen_blocks: StampedSet::new(block_limit),
            block_to_idx: StampedUsizeMap::new(block_limit),
            seen_insts: StampedSet::new(inst_limit),
            inst_pos: StampedUsizeMap::new(inst_limit),
            block_succ_table: Vec::new(),
            requires_exc_edge: Vec::new(),
            large_pred_sets: DetHashMap::default(),
            seen_edges: DetHashSet::default(),
            seen_phi_edges: DetHashSet::default(),
            catch_pairs: DetHashSet::default(),
            dup_tracker: None,
            needs_serial_dup_replay: false,
        }
    }

    fn for_module(module: &Module) -> Self {
        Self::with_limits(module.blocks.len(), module.insts.len(), module.values.len())
    }

    fn for_single_func(module: &Module, func_id: FuncId) -> Self {
        let func_blocks = module.func(func_id).map_or(0, |f| f.blocks.len());
        let use_dense = module.blocks.len()
            <= SINGLE_FUNC_DENSE_THRESHOLD.max(func_blocks.saturating_mul(8))
            && module.insts.len()
                <= SINGLE_FUNC_DENSE_THRESHOLD.max(func_blocks.saturating_mul(64))
            && module.values.len()
                <= SINGLE_FUNC_DENSE_THRESHOLD.max(func_blocks.saturating_mul(64));
        if use_dense {
            Self::for_module(module)
        } else {
            Self::with_limits(0, 0, 0)
        }
    }

    #[inline]
    fn reset_for_func(&mut self) {
        self.defined.reset();
        self.temp_values.reset();
        self.func_blocks.reset();
        self.region_seen_blocks.reset();
        self.block_to_idx.reset();
        self.seen_insts.reset();
        self.inst_pos.reset();
        self.block_succ_table.clear();
        self.requires_exc_edge.clear();
        reset_det_hash_map(&mut self.large_pred_sets);
        reset_det_hash_set(&mut self.seen_edges);
        reset_det_hash_set(&mut self.seen_phi_edges);
        reset_det_hash_set(&mut self.catch_pairs);
    }

    /// Accumulate `func`'s first-occurrence block, instruction, and value IDs
    /// into this pooled worker scratch's persistent `ChunkDupTracker` across all
    /// chunks assigned to this lease.
    fn probe_cross_func_disjointness(&mut self, module: &Module, func: &FunctionData) {
        let mut tracker = self.dup_tracker.take().unwrap_or_else(|| {
            ChunkDupTracker::new(module.blocks.len(), module.insts.len(), module.values.len())
        });
        if tracker.probe_func(module, func, self) {
            self.needs_serial_dup_replay = true;
        }
        self.dup_tracker = Some(tracker);
    }

    #[cfg(test)]
    fn max_retained_hash_capacity(&self) -> usize {
        let max_inner_pred_cap = self
            .large_pred_sets
            .values()
            .map(DetHashSet::capacity)
            .max()
            .unwrap_or(0);
        [
            self.defined.out_of_bounds.capacity(),
            self.temp_values.out_of_bounds.capacity(),
            self.func_blocks.out_of_bounds.capacity(),
            self.region_seen_blocks.out_of_bounds.capacity(),
            self.block_to_idx.out_of_bounds.capacity(),
            self.seen_insts.out_of_bounds.capacity(),
            self.inst_pos.out_of_bounds.capacity(),
            self.large_pred_sets.capacity(),
            max_inner_pred_cap,
            self.seen_edges.capacity(),
            self.seen_phi_edges.capacity(),
            self.catch_pairs.capacity(),
        ]
        .into_iter()
        .max()
        .unwrap_or(0)
    }
}

#[inline]
fn block_has_pred_edge(
    large_pred_sets: &mut DetHashMap<BlockId, DetHashSet<Edge>>,
    bb: BlockId,
    preds: &[Edge],
    edge: Edge,
) -> bool {
    if preds.len() <= SMALL_EDGE_SCAN_LIMIT {
        preds.contains(&edge)
    } else {
        large_pred_sets
            .entry(bb)
            .or_insert_with(|| preds.iter().copied().collect())
            .contains(&edge)
    }
}

fn check_debug_insts(
    module: &Module,
    func_id: FuncId,
    seen_insts: &StampedSet<InstId>,
    report: &mut VerifyReport,
) {
    let Some(dbg) = module.func(func_id).and_then(|f| f.debug.as_ref()) else {
        return;
    };
    let mut check_iid = |iid: InstId| {
        let kind = if module.inst(iid).is_none() {
            Some(VerifyErrorKind::InstOutOfArena(iid))
        } else if !seen_insts.contains(iid) {
            Some(VerifyErrorKind::DebugInstNotInFunc(iid))
        } else {
            None
        };
        if let Some(kind) = kind {
            report.errors.push(VerifyError {
                func: Some(func_id),
                block: None,
                inst: Some(iid),
                kind,
            });
        }
    };
    for entry in &dbg.line_table {
        check_iid(entry.inst);
    }
    for entry in &dbg.column_table {
        check_iid(entry.inst);
    }
    for ln in &dbg.local_names {
        if let Some(scope) = ln.scope {
            check_iid(scope.start);
            check_iid(scope.end);
        }
    }
}

/// Verify one function.
#[must_use = "verification findings must be checked via VerifyReport::is_ok()"]
pub fn verify_func(module: &Module, func_id: FuncId) -> VerifyReport {
    let mut report = VerifyReport::default();
    let mut scratch = VerifyScratch::for_single_func(module, func_id);
    verify_func_with_scratch(module, func_id, &mut scratch, &mut report);
    report
}

fn verify_func_with_scratch(
    module: &Module,
    func_id: FuncId,
    scratch: &mut VerifyScratch,
    report: &mut VerifyReport,
) {
    let Some(func) = module.func(func_id) else {
        report.errors.push(VerifyError {
            func: None,
            block: None,
            inst: None,
            kind: VerifyErrorKind::FuncOutOfRange(func_id),
        });
        return;
    };
    scratch.reset_for_func();

    let err = |block: Option<BlockId>, inst: Option<InstId>, kind: VerifyErrorKind| VerifyError {
        func: Some(func_id),
        block,
        inst,
        kind,
    };

    if func.is_bodyless() && !func.blocks.is_empty() {
        report
            .errors
            .push(err(None, None, VerifyErrorKind::ExternalFunctionHasBody));
    }
    if !func.frame_abi.explicit && func.frame_abi != FrameAbi::DYNAMIC_DEFAULT {
        report.errors.push(err(
            None,
            None,
            VerifyErrorKind::InvalidFrameAbi {
                dialect: func.dialect,
                frame_abi: func.frame_abi,
                detail: "non-explicit frame_abi must equal FrameAbi::DYNAMIC_DEFAULT",
            },
        ));
    } else if func.dialect == Dialect::StaticArkTS
        && func.frame_abi != FrameAbi::for_static_arkts(func.modifiers.contains(Modifiers::STATIC))
    {
        report.errors.push(err(
            None,
            None,
            VerifyErrorKind::InvalidFrameAbi {
                dialect: func.dialect,
                frame_abi: func.frame_abi,
                detail: "StaticArkTS function frame_abi must match FrameAbi::for_static_arkts(modifiers.contains(STATIC))",
            },
        ));
    }

    for (i, &val) in func.params.iter().enumerate() {
        let expected_idx = u16::try_from(i).ok();
        match module.value(val).map(|v| v.def) {
            None => report
                .errors
                .push(err(None, None, VerifyErrorKind::ValueOutOfArena(val))),
            Some(def) if expected_idx.is_none_or(|idx| def != ValueDef::Param(idx)) => {
                report.errors.push(err(
                    None,
                    None,
                    VerifyErrorKind::ParamDefMismatch {
                        value: val,
                        actual: def,
                    },
                ));
            }
            _ => {
                if !scratch.defined.insert(val) {
                    report
                        .errors
                        .push(err(None, None, VerifyErrorKind::DuplicateValueDef(val)));
                }
            }
        }
    }
    for &val in &func.frame_init_consts {
        match module.value(val).map(|v| v.def) {
            None => report
                .errors
                .push(err(None, None, VerifyErrorKind::ValueOutOfArena(val))),
            Some(ValueDef::Const(c)) => {
                if module.consts.get(c).is_some() {
                    scratch.defined.insert(val);
                } else {
                    report
                        .errors
                        .push(err(None, None, VerifyErrorKind::ConstOutOfRange(c)));
                    report
                        .errors
                        .push(err(None, None, VerifyErrorKind::ForeignValue(val)));
                }
            }
            Some(_) => report
                .errors
                .push(err(None, None, VerifyErrorKind::ForeignValue(val))),
        }
    }

    // Bodyless declarations (`EXTERNAL`, `ABSTRACT`, `NATIVE`) carry no body (T6).
    if func.blocks.is_empty() {
        if !func.is_bodyless() {
            report
                .errors
                .push(err(None, None, VerifyErrorKind::MissingBody));
        }
        for region in &func.try_regions {
            for &p in &region.protected {
                report
                    .errors
                    .push(err(None, None, VerifyErrorKind::ForeignTryBlock(p)));
            }
            for catch in &region.catches {
                report.errors.push(err(
                    None,
                    None,
                    VerifyErrorKind::ForeignHandler(catch.handler),
                ));
            }
        }
        check_debug_insts(module, func_id, &scratch.seen_insts, report);
        return;
    }

    for &bb in &func.blocks {
        if !scratch.func_blocks.insert(bb) {
            report
                .errors
                .push(err(None, None, VerifyErrorKind::DuplicateBlock(bb)));
        }
    }
    scratch.block_succ_table.reserve(func.blocks.len());
    for (idx, &bb) in func.blocks.iter().enumerate() {
        scratch.block_to_idx.insert_if_absent(bb, idx);
        scratch
            .block_succ_table
            .push(BlockNormalTargets::from_block(module, bb));
        if module.block(bb).is_none() {
            report
                .errors
                .push(err(None, None, VerifyErrorKind::BlockOutOfArena(bb)));
        }
    }
    let entry = func.blocks[0];

    let exc_map = if func.try_regions.is_empty() {
        None
    } else {
        let Some(map) = ExceptionHandlerMap::build(module, func_id) else {
            return;
        };
        // Precompute per-block exceptional-edge requirement (`#100` `X2` + `X3`):
        // a protected block `p` must wire `EdgeKind::Exceptional` to every covering
        // handler iff `p` may throw OR `p` retains an `Exceptional` edge to at least
        // one in-function covering handler (`X3` all-or-none consistency).
        scratch.requires_exc_edge.resize(func.blocks.len(), false);
        for (bi, &p) in func.blocks.iter().enumerate() {
            if map.block_index(p) != Some(bi) {
                continue;
            }
            if map.block_index_may_throw(bi) {
                scratch.requires_exc_edge[bi] = true;
            } else {
                let edge = Edge {
                    from: p,
                    kind: EdgeKind::Exceptional,
                };
                scratch.requires_exc_edge[bi] = map.handlers_of_index(bi).iter().any(|&h2| {
                    module.block(h2).is_some_and(|hb| {
                        block_has_pred_edge(&mut scratch.large_pred_sets, h2, &hb.preds, edge)
                    })
                });
            }
        }
        Some(map)
    };

    // ── Try-region structure (checked first; edge checks rely on it) ──
    for region in &func.try_regions {
        scratch.region_seen_blocks.reset();
        for &p in &region.protected {
            if !scratch.func_blocks.contains(p) {
                report
                    .errors
                    .push(err(None, None, VerifyErrorKind::ForeignTryBlock(p)));
            }
            if !scratch.region_seen_blocks.insert(p) {
                report
                    .errors
                    .push(err(Some(p), None, VerifyErrorKind::DuplicateTryBlock(p)));
            }
        }
        for catch in &region.catches {
            if !scratch.func_blocks.contains(catch.handler) {
                report.errors.push(err(
                    None,
                    None,
                    VerifyErrorKind::ForeignHandler(catch.handler),
                ));
            }
            if let Some(tc) = catch.type_class
                && module.class(tc).is_none()
            {
                report.errors.push(err(
                    Some(catch.handler),
                    None,
                    VerifyErrorKind::ClassOutOfRange(tc),
                ));
            }
            // The exception value must be the dispatch-defined value of
            // this handler.
            let ok = matches!(
                module.value(catch.exception).map(|v| v.def),
                Some(ValueDef::ExceptionParam(h)) if h == catch.handler
            );
            if !ok {
                report.errors.push(err(
                    Some(catch.handler),
                    None,
                    VerifyErrorKind::BadExceptionParam {
                        value: catch.exception,
                        handler: catch.handler,
                    },
                ));
            } else if scratch.func_blocks.contains(catch.handler) {
                scratch.defined.insert(catch.exception);
            }
            // Exceptional edges are first-class (`T5`, `#100` `X2` + `X3`):
            // every throwing protected block (and any non-throwing protected
            // block retaining an `Exceptional` edge to another covering handler)
            // must be listed as an `Exceptional` predecessor.
            if let Some(handler) = module.block(catch.handler)
                && let Some(map) = &exc_map
            {
                for &p in &region.protected {
                    let edge = Edge {
                        from: p,
                        kind: EdgeKind::Exceptional,
                    };
                    if let Some(pi) = map.block_index(p)
                        && scratch.requires_exc_edge[pi]
                        && !block_has_pred_edge(
                            &mut scratch.large_pred_sets,
                            catch.handler,
                            &handler.preds,
                            edge,
                        )
                    {
                        report.errors.push(err(
                            Some(catch.handler),
                            None,
                            VerifyErrorKind::MissingExceptionalPred {
                                handler: catch.handler,
                                protected: p,
                            },
                        ));
                    }
                }
            }
        }
    }

    // ── Instruction ownership scan ───────────────────────────────────
    for &bb in &func.blocks {
        let Some(block) = module.block(bb) else {
            continue;
        };
        for (pos, &inst_id) in block.insts.iter().enumerate() {
            if !scratch.seen_insts.insert(inst_id) {
                report.errors.push(err(
                    Some(bb),
                    Some(inst_id),
                    VerifyErrorKind::DuplicateInst(inst_id),
                ));
            } else {
                scratch.inst_pos.insert(inst_id, pos);
            }
            let Some(inst) = module.inst(inst_id) else {
                report.errors.push(err(
                    Some(bb),
                    Some(inst_id),
                    VerifyErrorKind::InstOutOfArena(inst_id),
                ));
                continue;
            };
            if inst.block != bb {
                report.errors.push(err(
                    Some(bb),
                    Some(inst_id),
                    VerifyErrorKind::InstBlockMismatch {
                        expected: bb,
                        actual: inst.block,
                    },
                ));
            }
            let has_res = inst.result.is_some();
            let expects_res = inst.op.has_result();
            if has_res != expects_res {
                report.errors.push(err(
                    Some(bb),
                    Some(inst_id),
                    VerifyErrorKind::ResultPresenceMismatch {
                        has_result: has_res,
                        op_expects_result: expects_res,
                    },
                ));
            }
            if let Some(val) = inst.result {
                match module.value(val).map(|v| v.def) {
                    None => report.errors.push(err(
                        Some(bb),
                        Some(inst_id),
                        VerifyErrorKind::ValueOutOfArena(val),
                    )),
                    Some(ValueDef::Inst(def)) if def == inst_id => {
                        if !scratch.defined.insert(val) {
                            report.errors.push(err(
                                Some(bb),
                                Some(inst_id),
                                VerifyErrorKind::DuplicateValueDef(val),
                            ));
                        }
                    }
                    Some(actual) => report.errors.push(err(
                        Some(bb),
                        Some(inst_id),
                        VerifyErrorKind::ResultDefMismatch { value: val, actual },
                    )),
                }
            }
        }
    }

    check_debug_insts(module, func_id, &scratch.seen_insts, report);

    // Entry predecessors: only a Normal self-loop back-edge is legal.
    if let Some(entry_block) = module.block(entry)
        && entry_block
            .preds
            .iter()
            .any(|e| e.from != entry || e.kind != EdgeKind::Normal)
    {
        report
            .errors
            .push(err(Some(entry), None, VerifyErrorKind::EntryHasPred));
    }

    // ── Per-block structural checks ──────────────────────────────────
    for &bb in &func.blocks {
        let Some(block) = module.block(bb) else {
            continue;
        };

        // Predecessor edge consistency.
        let use_large_edge_set = block.preds.len() > SMALL_EDGE_SCAN_LIMIT;
        if use_large_edge_set {
            clear_det_hash_set_for_len(&mut scratch.seen_edges, block.preds.len());
        }
        for (edge_idx, edge) in block.preds.iter().enumerate() {
            let is_dup = if use_large_edge_set {
                !scratch.seen_edges.insert(*edge)
            } else {
                block.preds[..edge_idx].contains(edge)
            };
            if is_dup {
                report
                    .errors
                    .push(err(Some(bb), None, VerifyErrorKind::DuplicatePred(*edge)));
                continue;
            }
            if !scratch.func_blocks.contains(edge.from) {
                report
                    .errors
                    .push(err(Some(bb), None, VerifyErrorKind::ForeignPred(edge.from)));
                continue;
            }
            match edge.kind {
                EdgeKind::Normal => {
                    let has_succ = scratch
                        .block_to_idx
                        .get(edge.from)
                        .is_some_and(|pi| scratch.block_succ_table[pi].has_target(bb));
                    if !has_succ {
                        report.errors.push(err(
                            Some(bb),
                            None,
                            VerifyErrorKind::PredDoesNotTarget(edge.from),
                        ));
                    }
                }
                EdgeKind::Exceptional => {
                    let dispatches = exc_map
                        .as_ref()
                        .is_some_and(|map| map.dispatches_to(edge.from, bb));
                    if !dispatches {
                        report.errors.push(err(
                            Some(bb),
                            None,
                            VerifyErrorKind::ExceptionalPredWithoutRegion(edge.from),
                        ));
                    }
                }
            }
        }

        if block.insts.is_empty() {
            if scratch.seen_edges.capacity() > SCRATCH_HASH_CAP_WATERMARK {
                scratch.seen_edges = DetHashSet::default();
            }
            report
                .errors
                .push(err(Some(bb), None, VerifyErrorKind::EmptyBlock));
            continue;
        }

        // Exactly one terminator, in last position; phis lead the block.
        let mut seen_non_phi = false;
        for (pos, &inst_id) in block.insts.iter().enumerate() {
            let Some(inst) = module.inst(inst_id) else {
                continue;
            };
            let last = pos == block.insts.len() - 1;
            if inst.op.is_terminator() && !last {
                report.errors.push(err(
                    Some(bb),
                    Some(inst_id),
                    VerifyErrorKind::MidBlockTerminator,
                ));
            }
            if inst.op.is_phi() && seen_non_phi {
                report.errors.push(err(
                    Some(bb),
                    Some(inst_id),
                    VerifyErrorKind::PhiAfterNonPhi,
                ));
            }
            if !inst.op.is_phi() {
                seen_non_phi = true;
            }
            if let crate::op::Arity::Exact(n) = inst.op.arity() {
                let mut actual = 0usize;
                inst.op.for_each_operand(|_| actual += 1);
                if actual != n {
                    report.errors.push(err(
                        Some(bb),
                        Some(inst_id),
                        VerifyErrorKind::ArityMismatch {
                            expected: n,
                            actual,
                        },
                    ));
                }
            }
            if let Op::Call {
                this, args, kind, ..
            } = &inst.op
            {
                let valid_shape = match kind {
                    CallKind::Apply => this.is_some() && args.len() == 1,
                    CallKind::SuperSpread | CallKind::SuperForwardAllArgs | CallKind::NewSpread => {
                        this.is_none() && args.len() == 1
                    }
                    CallKind::SuperArrow => this.is_none(),
                    CallKind::ClassInit => this.is_some() && args.is_empty(),
                    CallKind::Dynamic | CallKind::Direct | CallKind::Super | CallKind::New => true,
                };
                if !valid_shape {
                    report.errors.push(err(
                        Some(bb),
                        Some(inst_id),
                        VerifyErrorKind::InvalidCallShape { kind: *kind },
                    ));
                }
            }
            let invalid_mod = match &inst.op {
                Op::NewLexEnv {
                    kind: LexEnvKind::Patch,
                    ..
                } => Some("NewLexEnv cannot use LexEnvKind::Patch"),
                Op::GetLexVar {
                    env,
                    level,
                    kind: LexEnvKind::Patch,
                    ..
                }
                | Op::PutLexVar {
                    env,
                    level,
                    kind: LexEnvKind::Patch,
                    ..
                } if *env != EnvBase::Current || *level != 0 => {
                    Some("LexEnvKind::Patch requires env == EnvBase::Current and level == 0")
                }
                Op::StoreOwnPropDyn {
                    kind: OwnStoreKind::DefineProperty,
                    ..
                } => Some("StoreOwnPropDyn cannot use OwnStoreKind::DefineProperty"),
                Op::StoreOwnPropIdx { kind, .. }
                    if !matches!(kind, OwnStoreKind::OwnProp | OwnStoreKind::ClassField) =>
                {
                    Some("StoreOwnPropIdx only allows OwnProp or ClassField")
                }
                Op::EtsAsyncOp {
                    kind: EtsAsyncKind::Dispatch,
                    arg: Some(_),
                } => Some("EtsAsyncKind::Dispatch must not carry an operand (arg must be None)"),
                Op::EtsAsyncOp { kind, arg: None } if kind.expects_arg() => Some(
                    "EtsAsyncOp Await/Unpack/Resolve/Reject requires an operand (arg must be Some)",
                ),
                _ => None,
            };
            if let Some(detail) = invalid_mod {
                report.errors.push(err(
                    Some(bb),
                    Some(inst_id),
                    VerifyErrorKind::InvalidOpModifier {
                        inst: inst_id,
                        detail,
                    },
                ));
            }
            inst.op.for_each_const_id(|cid| {
                if module.consts.get(cid).is_none() {
                    report.errors.push(err(
                        Some(bb),
                        Some(inst_id),
                        VerifyErrorKind::ConstOutOfRange(cid),
                    ));
                }
            });
            match &inst.op {
                Op::LoadConst(cid) => {
                    if let Some(c) = module.consts.get(*cid)
                        && !c.is_loadable_scalar()
                    {
                        report.errors.push(err(
                            Some(bb),
                            Some(inst_id),
                            VerifyErrorKind::InvalidConstShape {
                                const_id: *cid,
                                detail: "LoadConst requires a scalar constant, not a literal shape or method tag",
                            },
                        ));
                    }
                }
                Op::Switch(d) => {
                    for case in &d.cases {
                        let cid = case.value;
                        if let Some(c) = module.consts.get(cid)
                            && !c.is_loadable_scalar()
                        {
                            report.errors.push(err(
                                Some(bb),
                                Some(inst_id),
                                VerifyErrorKind::InvalidConstShape {
                                    const_id: cid,
                                    detail: "Switch case requires a scalar constant, not a literal shape or method tag",
                                },
                            ));
                        }
                    }
                }
                Op::AllocObject { shape: cid }
                | Op::AllocArray { shape: Some(cid) }
                | Op::NewLexEnvWithName {
                    scope_names: cid, ..
                }
                | Op::CreatePrivateNames { names: cid, .. } => {
                    if let Some(c) = module.consts.get(*cid)
                        && !is_literal_shape_const(c)
                    {
                        report.errors.push(err(
                            Some(bb),
                            Some(inst_id),
                            VerifyErrorKind::InvalidConstShape {
                                const_id: *cid,
                                detail: "op requires a literal-shape constant",
                            },
                        ));
                    }
                }
                Op::DefineClass(d) | Op::DefineSendableClass(d) => {
                    if let Some(c) = module.consts.get(d.members)
                        && !is_literal_shape_const(c)
                    {
                        report.errors.push(err(
                            Some(bb),
                            Some(inst_id),
                            VerifyErrorKind::InvalidConstShape {
                                const_id: d.members,
                                detail: "DefineClass members requires a literal-shape constant",
                            },
                        ));
                    }
                }
                _ => {}
            }
            inst.op.for_each_func_id(|fid| {
                if module.func(fid).is_none() {
                    report.errors.push(err(
                        Some(bb),
                        Some(inst_id),
                        VerifyErrorKind::FuncOutOfRange(fid),
                    ));
                }
            });
            inst.op.for_each_class_id(|cid| {
                if module.class(cid).is_none() {
                    report.errors.push(err(
                        Some(bb),
                        Some(inst_id),
                        VerifyErrorKind::ClassOutOfRange(cid),
                    ));
                }
            });
            match &inst.op {
                Op::LoadField { class, field, .. } | Op::StoreField { class, field, .. } => {
                    if let Some(cls) = module.class(*class) {
                        match cls.fields.get(field.index()) {
                            None => report.errors.push(err(
                                Some(bb),
                                Some(inst_id),
                                VerifyErrorKind::FieldOutOfRange {
                                    class: *class,
                                    field: *field,
                                },
                            )),
                            Some(f_data) if f_data.modifiers.contains(Modifiers::STATIC) => {
                                report.errors.push(err(
                                    Some(bb),
                                    Some(inst_id),
                                    VerifyErrorKind::FieldStaticMismatch {
                                        class: *class,
                                        field: *field,
                                        expected_static: false,
                                    },
                                ));
                            }
                            Some(_) => {}
                        }
                    }
                }
                Op::LoadStaticField { class, field }
                | Op::StoreStaticField { class, field, .. } => {
                    if let Some(cls) = module.class(*class) {
                        match cls.fields.get(field.index()) {
                            None => report.errors.push(err(
                                Some(bb),
                                Some(inst_id),
                                VerifyErrorKind::FieldOutOfRange {
                                    class: *class,
                                    field: *field,
                                },
                            )),
                            Some(f_data) if !f_data.modifiers.contains(Modifiers::STATIC) => {
                                report.errors.push(err(
                                    Some(bb),
                                    Some(inst_id),
                                    VerifyErrorKind::FieldStaticMismatch {
                                        class: *class,
                                        field: *field,
                                        expected_static: true,
                                    },
                                ));
                            }
                            Some(_) => {}
                        }
                    }
                }
                _ => {}
            }
            inst.op.for_each_sym(|sym| {
                if module.sym.resolve(sym).is_none() {
                    report.errors.push(err(
                        Some(bb),
                        Some(inst_id),
                        VerifyErrorKind::SymOutOfRange(sym),
                    ));
                }
            });
        }
        let last_id = block.insts[block.insts.len() - 1];
        if let Some(last) = module.inst(last_id) {
            if !last.op.is_terminator() {
                report.errors.push(err(
                    Some(bb),
                    Some(last_id),
                    VerifyErrorKind::MissingTerminator,
                ));
            }
            let succs: &[BlockId] = match scratch.block_to_idx.get(bb) {
                Some(bi) => scratch.block_succ_table[bi].ordered.as_slice(),
                None => &[],
            };
            for &succ in succs {
                if !scratch.func_blocks.contains(succ) {
                    report.errors.push(err(
                        Some(bb),
                        Some(last_id),
                        VerifyErrorKind::ForeignSuccessor(succ),
                    ));
                } else if let Some(succ_block) = module.block(succ)
                    && !block_has_pred_edge(
                        &mut scratch.large_pred_sets,
                        succ,
                        &succ_block.preds,
                        Edge {
                            from: bb,
                            kind: EdgeKind::Normal,
                        },
                    )
                {
                    report.errors.push(err(
                        Some(bb),
                        Some(last_id),
                        VerifyErrorKind::SuccessorMissingPred(succ),
                    ));
                }
            }
        }

        // Phi arity and edge keys (`O(1)` edge lookup via inline slice or `seen_edges`).
        for &inst_id in &block.insts {
            let Some(inst) = module.inst(inst_id) else {
                continue;
            };
            let Op::Phi { entries } = &inst.op else {
                continue;
            };
            if entries.len() != block.preds.len() {
                report.errors.push(err(
                    Some(bb),
                    Some(inst_id),
                    VerifyErrorKind::PhiArity {
                        entries: entries.len(),
                        preds: block.preds.len(),
                    },
                ));
            }
            let use_large_phi_set = entries.len() > SMALL_EDGE_SCAN_LIMIT;
            if use_large_phi_set {
                clear_det_hash_set_for_len(&mut scratch.seen_phi_edges, entries.len());
            }
            for (entry_idx, entry) in entries.iter().enumerate() {
                let edge = entry.edge;
                let in_preds = if use_large_edge_set {
                    scratch.seen_edges.contains(&edge)
                } else {
                    block.preds.contains(&edge)
                };
                if !in_preds {
                    report.errors.push(err(
                        Some(bb),
                        Some(inst_id),
                        VerifyErrorKind::PhiForeignEdge { edge },
                    ));
                }
                let is_dup_phi_edge = if use_large_phi_set {
                    !scratch.seen_phi_edges.insert(edge)
                } else {
                    entries[..entry_idx].iter().any(|prev| prev.edge == edge)
                };
                if is_dup_phi_edge {
                    report.errors.push(err(
                        Some(bb),
                        Some(inst_id),
                        VerifyErrorKind::PhiDuplicateEdge { edge },
                    ));
                }
            }
        }
        if scratch.seen_edges.capacity() > SCRATCH_HASH_CAP_WATERMARK {
            scratch.seen_edges = DetHashSet::default();
        }
        if scratch.seen_phi_edges.capacity() > SCRATCH_HASH_CAP_WATERMARK {
            scratch.seen_phi_edges = DetHashSet::default();
        }
    }

    // ── Pre-indexed catch exception ownership & split dominance ──────
    for region in &func.try_regions {
        for catch in &region.catches {
            scratch.catch_pairs.insert((catch.handler, catch.exception));
        }
    }
    let ownership = |val: ValueId, scratch: &VerifyScratch| -> Option<VerifyErrorKind> {
        let v = module.value(val)?;
        let owned = match v.def {
            ValueDef::Const(c) => module.consts.get(c).is_some(),
            ValueDef::Param(i) => {
                scratch.defined.contains(val) && func.params.get(i as usize) == Some(&val)
            }
            ValueDef::Inst(def) => {
                scratch.defined.contains(val)
                    && scratch.seen_insts.contains(def)
                    && module.inst(def).is_some_and(|inst| {
                        inst.result == Some(val) && scratch.func_blocks.contains(inst.block)
                    })
            }
            ValueDef::ExceptionParam(h) => {
                scratch.defined.contains(val) && scratch.catch_pairs.contains(&(h, val))
            }
        };
        if owned {
            None
        } else {
            Some(VerifyErrorKind::ForeignValue(val))
        }
    };

    for &bb in &func.blocks {
        let Some(block) = module.block(bb) else {
            continue;
        };
        for &inst_id in &block.insts {
            let Some(inst) = module.inst(inst_id) else {
                continue;
            };
            inst.op.for_each_operand(|val| {
                if module.value(val).is_none() {
                    report.errors.push(err(
                        Some(bb),
                        Some(inst_id),
                        VerifyErrorKind::UndefinedValue(val),
                    ));
                } else {
                    if let Some(ValueDef::Const(c)) = module.value(val).map(|v| v.def)
                        && module.consts.get(c).is_none()
                    {
                        report.errors.push(err(
                            Some(bb),
                            Some(inst_id),
                            VerifyErrorKind::ConstOutOfRange(c),
                        ));
                    }
                    if let Some(kind) = ownership(val, scratch) {
                        report.errors.push(err(Some(bb), Some(inst_id), kind));
                    }
                }
            });
        }
    }

    let vdom = SplitValueDom::compute_with_index(
        module,
        &func.blocks,
        |bb| scratch.block_to_idx.get(bb),
        exc_map.as_ref(),
    );

    // ── N27: reachable zero-pred phi ─────────────────────────────────
    for &bb in &func.blocks {
        let Some(block) = module.block(bb) else {
            continue;
        };
        let Some(bi) = scratch.block_to_idx.get(bb) else {
            continue;
        };
        if !vdom.is_pt_reachable(vdom.entry_pt(bi)) || !block.preds.is_empty() {
            continue;
        }
        for &inst_id in &block.insts {
            if module.inst(inst_id).is_some_and(|i| i.op.is_phi()) {
                report
                    .errors
                    .push(err(Some(bb), Some(inst_id), VerifyErrorKind::ZeroPredPhi));
            }
        }
    }

    // ── N45 / R2-D1 split dominance over Normal + Exceptional edges ──
    verify_dominance(
        module,
        func_id,
        &scratch.defined,
        &scratch.block_to_idx,
        &scratch.inst_pos,
        &vdom,
        report,
    );

    // ── N38: handler-phi imprecise-join warnings (deduped per handler)
    if !func.try_regions.is_empty() {
        scratch.region_seen_blocks.reset();
        for region in &func.try_regions {
            for catch in &region.catches {
                if !scratch.region_seen_blocks.insert(catch.handler) {
                    continue;
                }
                let Some(handler) = module.block(catch.handler) else {
                    continue;
                };
                for &inst_id in &handler.insts {
                    let Some(inst) = module.inst(inst_id) else {
                        continue;
                    };
                    let Op::Phi { entries } = &inst.op else {
                        continue;
                    };
                    scratch.temp_values.reset();
                    let mut distinct_count = 0usize;
                    for entry in entries {
                        if entry.edge.kind == EdgeKind::Exceptional
                            && scratch.temp_values.insert(entry.value)
                        {
                            distinct_count += 1;
                        }
                    }
                    if distinct_count > 1 {
                        report.warnings.push(VerifyWarning {
                            func: Some(func_id),
                            block: Some(catch.handler),
                            inst: Some(inst_id),
                            kind: VerifyWarningKind::HandlerPhiImpreciseJoin {
                                handler: catch.handler,
                                count: distinct_count,
                            },
                        });
                    }
                }
            }
        }
    }
}

/// `N45` / `R2-D1` SSA use-def dominance over the pre-throw (`entry_pt`) and
/// post-normal-exit (`norm_pt`) split CFG (`O(1)` Euler-interval queries per operand).
fn verify_dominance(
    module: &Module,
    func_id: FuncId,
    defined: &StampedSet<ValueId>,
    index: &StampedUsizeMap<BlockId>,
    inst_pos: &StampedUsizeMap<InstId>,
    vdom: &SplitValueDom,
    report: &mut VerifyReport,
) {
    let Some(func) = module.func(func_id) else {
        return;
    };
    let err = |block: Option<BlockId>, inst: Option<InstId>, kind: VerifyErrorKind| VerifyError {
        func: Some(func_id),
        block,
        inst,
        kind,
    };

    for &bb in &func.blocks {
        let Some(block) = module.block(bb) else {
            continue;
        };
        let Some(bi) = index.get(bb) else { continue };
        let bb_entry_pt = vdom.entry_pt(bi);
        let bb_reachable = vdom.is_pt_reachable(bb_entry_pt);

        for (pos, &inst_id) in block.insts.iter().enumerate() {
            let Some(inst) = module.inst(inst_id) else {
                continue;
            };

            if let Op::Phi { entries } = &inst.op {
                for entry in entries {
                    let edge = &entry.edge;
                    let val = entry.value;
                    let Some(v) = module.value(val) else {
                        continue;
                    };
                    let Some(pi) = index.get(edge.from) else {
                        continue;
                    };
                    let use_pt = vdom.edge_use_pt(pi, edge.kind);
                    match v.def {
                        ValueDef::Param(_) | ValueDef::Const(_) => {}
                        ValueDef::ExceptionParam(h) => {
                            if !defined.contains(val) {
                                continue;
                            }
                            // VM exception dispatch delivers `ExceptionParam(h)` directly along
                            // incoming `EdgeKind::Exceptional` edges into `h` itself (`#100`).
                            if h == bb && edge.kind == EdgeKind::Exceptional {
                                continue;
                            }
                            let Some(hi) = index.get(h) else {
                                continue;
                            };
                            let h_pt = vdom.entry_pt(hi);
                            if vdom.is_pt_reachable(use_pt) && !vdom.dominates_pt(h_pt, use_pt) {
                                report.errors.push(err(
                                    Some(bb),
                                    Some(inst_id),
                                    VerifyErrorKind::ExceptionParamPhiOutOfScope {
                                        pred: edge.from,
                                        value: val,
                                        handler: h,
                                    },
                                ));
                            }
                        }
                        ValueDef::Inst(def_inst) => {
                            if !defined.contains(val) {
                                continue;
                            }
                            let Some(def) = module.inst(def_inst) else {
                                continue;
                            };
                            let Some(di) = index.get(def.block) else {
                                continue;
                            };
                            if !vdom.is_pt_reachable(use_pt) {
                                continue;
                            }
                            let def_p = inst_pos.get(def_inst).unwrap_or(usize::MAX);
                            let def_pt = vdom.def_pt(di, def_p);
                            if !vdom.dominates_pt(def_pt, use_pt) {
                                report.errors.push(err(
                                    Some(bb),
                                    Some(inst_id),
                                    VerifyErrorKind::PhiUseNotDominated {
                                        pred: edge.from,
                                        value: val,
                                        def_block: def.block,
                                    },
                                ));
                            }
                        }
                    }
                }
                continue;
            }

            inst.op.for_each_operand(|val| {
                let Some(v) = module.value(val) else { return };
                match v.def {
                    ValueDef::Param(_) | ValueDef::Const(_) => {}
                    ValueDef::ExceptionParam(h) => {
                        if !defined.contains(val) {
                            return;
                        }
                        let Some(hi) = index.get(h) else { return };
                        let h_pt = vdom.entry_pt(hi);
                        if bb_reachable && !vdom.dominates_pt(h_pt, bb_entry_pt) {
                            report.errors.push(err(
                                Some(bb),
                                Some(inst_id),
                                VerifyErrorKind::ExceptionParamOutOfScope {
                                    value: val,
                                    handler: h,
                                },
                            ));
                        }
                    }
                    ValueDef::Inst(def_inst) => {
                        if !defined.contains(val) {
                            return;
                        }
                        let Some(def) = module.inst(def_inst) else {
                            return;
                        };
                        if def.block == bb {
                            let def_p = inst_pos.get(def_inst).unwrap_or(usize::MAX);
                            if def_p >= pos {
                                report.errors.push(err(
                                    Some(bb),
                                    Some(inst_id),
                                    VerifyErrorKind::UseBeforeDef { value: val },
                                ));
                            }
                            return;
                        }
                        let Some(di) = index.get(def.block) else {
                            return;
                        };
                        if !bb_reachable {
                            return;
                        }
                        let def_p = inst_pos.get(def_inst).unwrap_or(usize::MAX);
                        let def_pt = vdom.def_pt(di, def_p);
                        if !vdom.dominates_pt(def_pt, bb_entry_pt) {
                            report.errors.push(err(
                                Some(bb),
                                Some(inst_id),
                                VerifyErrorKind::UseNotDominated {
                                    value: val,
                                    def_block: def.block,
                                },
                            ));
                        }
                    }
                }
            });
        }
    }
}

fn check_ty_classes(module: &Module, ty: &Ty, out: &mut Vec<VerifyError>, func: Option<FuncId>) {
    match ty {
        Ty::Static(StaticTy::Reference(c)) => {
            if module.class(*c).is_none() {
                out.push(VerifyError {
                    func,
                    block: None,
                    inst: None,
                    kind: VerifyErrorKind::ClassOutOfRange(*c),
                });
            }
        }
        Ty::Union(xs) => {
            let mut stack: Vec<&[Ty]> = vec![xs];
            while let Some(slice) = stack.pop() {
                for item in slice {
                    match item {
                        Ty::Static(StaticTy::Reference(c)) if module.class(*c).is_none() => {
                            out.push(VerifyError {
                                func,
                                block: None,
                                inst: None,
                                kind: VerifyErrorKind::ClassOutOfRange(*c),
                            });
                        }
                        Ty::Union(sub) if !sub.is_empty() => stack.push(sub),
                        _ => {}
                    }
                }
            }
        }
        _ => {}
    }
}

fn check_annotations(
    module: &Module,
    anns: &[crate::module::Annotation],
    func: Option<FuncId>,
    out: &mut Vec<VerifyError>,
) {
    for ann in anns {
        if module.class(ann.class).is_none() {
            out.push(VerifyError {
                func,
                block: None,
                inst: None,
                kind: VerifyErrorKind::ClassOutOfRange(ann.class),
            });
        }
        for (name, val) in &ann.elements {
            if module.sym.resolve(*name).is_none() {
                out.push(VerifyError {
                    func,
                    block: None,
                    inst: None,
                    kind: VerifyErrorKind::SymOutOfRange(*name),
                });
            }
            match val {
                AnnValue::Const(c) if module.consts.get(*c).is_none() => out.push(VerifyError {
                    func,
                    block: None,
                    inst: None,
                    kind: VerifyErrorKind::ConstOutOfRange(*c),
                }),
                AnnValue::Class(c) if module.class(*c).is_none() => {
                    out.push(VerifyError {
                        func,
                        block: None,
                        inst: None,
                        kind: VerifyErrorKind::ClassOutOfRange(*c),
                    });
                }
                AnnValue::Field(c, f) => match module.class(*c) {
                    None => out.push(VerifyError {
                        func,
                        block: None,
                        inst: None,
                        kind: VerifyErrorKind::ClassOutOfRange(*c),
                    }),
                    Some(cls) if f.index() >= cls.fields.len() => out.push(VerifyError {
                        func,
                        block: None,
                        inst: None,
                        kind: VerifyErrorKind::FieldOutOfRange {
                            class: *c,
                            field: *f,
                        },
                    }),
                    Some(_) => {}
                },
                AnnValue::Name(s) if module.sym.resolve(*s).is_none() => out.push(VerifyError {
                    func,
                    block: None,
                    inst: None,
                    kind: VerifyErrorKind::SymOutOfRange(*s),
                }),
                _ => {}
            }
        }
    }
}

fn verify_es_decls(
    module: &Module,
    imports: &[ImportDecl],
    exports: &[ExportDecl],
    module_requests: &[crate::module::ModuleRequest],
    out: &mut Vec<VerifyError>,
) {
    let check_sym = |s: Sym, out: &mut Vec<VerifyError>| {
        if module.sym.resolve(s).is_none() {
            out.push(VerifyError {
                func: None,
                block: None,
                inst: None,
                kind: VerifyErrorKind::SymOutOfRange(s),
            });
        }
    };
    for imp in imports {
        match imp {
            ImportDecl::Regular {
                local_name,
                import_name,
                module_request,
            } => {
                check_sym(*local_name, out);
                check_sym(*import_name, out);
                check_sym(*module_request, out);
            }
            ImportDecl::Namespace {
                local_name,
                module_request,
            } => {
                check_sym(*local_name, out);
                check_sym(*module_request, out);
            }
        }
    }
    for exp in exports {
        match exp {
            ExportDecl::Local {
                local_name,
                export_name,
            } => {
                check_sym(*local_name, out);
                check_sym(*export_name, out);
            }
            ExportDecl::Indirect {
                export_name,
                import_name,
                module_request,
            } => {
                check_sym(*export_name, out);
                check_sym(*import_name, out);
                check_sym(*module_request, out);
            }
            ExportDecl::Star { module_request } => {
                check_sym(*module_request, out);
            }
        }
    }
    for req in module_requests {
        check_sym(req.specifier, out);
    }
}

fn verify_es_module(module: &Module, esm: &EsModule, out: &mut Vec<VerifyError>) {
    verify_es_decls(
        module,
        &esm.imports,
        &esm.exports,
        &esm.module_requests,
        out,
    );
}

fn verify_func_module_header(
    module: &Module,
    fid: FuncId,
    func: &FunctionData,
    is_unclaimed_method: bool,
    out: &mut Vec<VerifyError>,
) {
    let check_sym = |s: Sym, out: &mut Vec<VerifyError>| {
        if module.sym.resolve(s).is_none() {
            out.push(VerifyError {
                func: Some(fid),
                block: None,
                inst: None,
                kind: VerifyErrorKind::SymOutOfRange(s),
            });
        }
    };

    if module.class(func.class_id).is_none() {
        out.push(VerifyError {
            func: None,
            block: None,
            inst: None,
            kind: VerifyErrorKind::ClassOutOfRange(func.class_id),
        });
    } else if is_unclaimed_method {
        out.push(VerifyError {
            func: None,
            block: None,
            inst: None,
            kind: VerifyErrorKind::UnlistedClassMethod {
                class: func.class_id,
                func: fid,
            },
        });
    }
    check_sym(func.name, out);
    if let Some(sig) = &func.sig {
        if let Some(ret) = &sig.return_ty {
            check_ty_classes(module, ret, out, Some(fid));
        }
        for pty in &sig.param_tys {
            check_ty_classes(module, pty, out, Some(fid));
        }
    }
    check_annotations(module, &func.annotations, Some(fid), out);
    if let Some(dbg) = &func.debug {
        if let Some(sf) = dbg.source_file {
            check_sym(sf, out);
        }
        for &pn in &dbg.param_names {
            check_sym(pn, out);
        }
        for ln in &dbg.local_names {
            check_sym(ln.name, out);
            if let Some(ty) = &ln.ty {
                check_ty_classes(module, ty, out, Some(fid));
            }
        }
        if let Some(sn) = dbg.scope_names {
            match module.consts.get(sn) {
                None => out.push(VerifyError {
                    func: Some(fid),
                    block: None,
                    inst: None,
                    kind: VerifyErrorKind::ConstOutOfRange(sn),
                }),
                Some(c) if !is_literal_shape_const(c) => {
                    out.push(VerifyError {
                        func: Some(fid),
                        block: None,
                        inst: None,
                        kind: VerifyErrorKind::InvalidConstShape {
                            const_id: sn,
                            detail: "scope_names requires a literal-shape constant",
                        },
                    });
                }
                Some(_) => {}
            }
        }
    }
}

struct GlobalDupSets {
    blocks: BoundedGlobalSet<BlockId>,
    insts: BoundedGlobalSet<InstId>,
    values: BoundedGlobalSet<ValueId>,
}

impl GlobalDupSets {
    fn new(block_limit: usize, inst_limit: usize, value_limit: usize) -> Self {
        Self {
            blocks: BoundedGlobalSet::new(block_limit),
            insts: BoundedGlobalSet::new(inst_limit),
            values: BoundedGlobalSet::new(value_limit),
        }
    }
}

fn collect_func_cross_dup_errors(
    module: &Module,
    fid: FuncId,
    func: &FunctionData,
    scratch: &mut VerifyScratch,
    globals: &mut GlobalDupSets,
    out: &mut Vec<VerifyError>,
) {
    scratch.func_blocks.reset();
    for &bb in &func.blocks {
        if scratch.func_blocks.insert(bb) && !globals.blocks.insert(bb) {
            out.push(VerifyError {
                func: Some(fid),
                block: Some(bb),
                inst: None,
                kind: VerifyErrorKind::DuplicateBlock(bb),
            });
        }
    }
    scratch.defined.reset();
    for &v in func.params.iter().chain(func.frame_init_consts.iter()) {
        if scratch.defined.insert(v) && !globals.values.insert(v) {
            out.push(VerifyError {
                func: Some(fid),
                block: None,
                inst: None,
                kind: VerifyErrorKind::DuplicateValueDef(v),
            });
        }
    }
    for region in &func.try_regions {
        for catch in &region.catches {
            if scratch.defined.insert(catch.exception) && !globals.values.insert(catch.exception) {
                out.push(VerifyError {
                    func: Some(fid),
                    block: Some(catch.handler),
                    inst: None,
                    kind: VerifyErrorKind::DuplicateValueDef(catch.exception),
                });
            }
        }
    }
    scratch.seen_insts.reset();
    scratch.func_blocks.reset();
    for &bb in &func.blocks {
        if !scratch.func_blocks.insert(bb) {
            continue;
        }
        if let Some(block) = module.block(bb) {
            for &iid in &block.insts {
                if scratch.seen_insts.insert(iid) && !globals.insts.insert(iid) {
                    out.push(VerifyError {
                        func: Some(fid),
                        block: Some(bb),
                        inst: Some(iid),
                        kind: VerifyErrorKind::DuplicateInst(iid),
                    });
                }
                if let Some(inst) = module.inst(iid)
                    && let Some(res) = inst.result
                    && scratch.defined.insert(res)
                    && !globals.values.insert(res)
                {
                    out.push(VerifyError {
                        func: Some(fid),
                        block: Some(bb),
                        inst: Some(iid),
                        kind: VerifyErrorKind::DuplicateValueDef(res),
                    });
                }
            }
        }
    }
}

struct ChunkDupTracker {
    blocks: BitSet,
    insts: BitSet,
    values: BitSet,
    block_limit: usize,
    inst_limit: usize,
    value_limit: usize,
}

impl ChunkDupTracker {
    fn new(block_limit: usize, inst_limit: usize, value_limit: usize) -> Self {
        Self {
            blocks: BitSet::new(block_limit),
            insts: BitSet::new(inst_limit),
            values: BitSet::new(value_limit),
            block_limit,
            inst_limit,
            value_limit,
        }
    }

    /// Probe intra-function first occurrences of blocks, instructions, and defined
    /// values against chunk-local fixed-width bitsets. Returns `true` if any ID is
    /// out-of-bounds (`>= *_limit`) or collides with an earlier function in the chunk.
    fn probe_func(
        &mut self,
        module: &Module,
        func: &FunctionData,
        scratch: &mut VerifyScratch,
    ) -> bool {
        let mut collision = false;

        scratch.func_blocks.reset();
        for &bb in &func.blocks {
            if scratch.func_blocks.insert(bb) {
                let idx = bb.index();
                if idx >= self.block_limit || !self.blocks.set(idx) {
                    collision = true;
                }
            }
        }

        scratch.defined.reset();
        for &v in func.params.iter().chain(func.frame_init_consts.iter()) {
            if scratch.defined.insert(v) {
                let idx = v.index();
                if idx >= self.value_limit || !self.values.set(idx) {
                    collision = true;
                }
            }
        }
        for region in &func.try_regions {
            for catch in &region.catches {
                if scratch.defined.insert(catch.exception) {
                    let idx = catch.exception.index();
                    if idx >= self.value_limit || !self.values.set(idx) {
                        collision = true;
                    }
                }
            }
        }

        scratch.seen_insts.reset();
        scratch.func_blocks.reset();
        for &bb in &func.blocks {
            if !scratch.func_blocks.insert(bb) {
                continue;
            }
            if let Some(block) = module.block(bb) {
                for &iid in &block.insts {
                    if scratch.seen_insts.insert(iid) {
                        let idx = iid.index();
                        if idx >= self.inst_limit || !self.insts.set(idx) {
                            collision = true;
                        }
                    }
                    if let Some(inst) = module.inst(iid)
                        && let Some(res) = inst.result
                        && scratch.defined.insert(res)
                    {
                        let v_idx = res.index();
                        if v_idx >= self.value_limit || !self.values.set(v_idx) {
                            collision = true;
                        }
                    }
                }
            }
        }

        collision
    }
}

/// Bitwise-OR `other` into `acc`, returning `true` immediately if any bit
/// overlaps (`(dst & src) != 0`).
#[inline]
fn merge_bitset_disjoint(acc: &mut BitSet, other: &BitSet) -> bool {
    for (dst, &src) in acc.words_mut().iter_mut().zip(other.words().iter()) {
        if (*dst & src) != 0 {
            return true;
        }
        *dst |= src;
    }
    false
}

struct ScratchPoolState {
    free: Vec<VerifyScratch>,
    allocated: usize,
    max_allocated: usize,
}

struct BoundedScratchPool {
    state: Mutex<ScratchPoolState>,
    available: Condvar,
}

impl BoundedScratchPool {
    fn new(max_allocated: usize) -> Self {
        let cap = max_allocated.max(1);
        Self {
            state: Mutex::new(ScratchPoolState {
                free: Vec::with_capacity(cap.min(64)),
                allocated: 0,
                max_allocated: cap,
            }),
            available: Condvar::new(),
        }
    }

    fn acquire<'a>(&'a self, module: &Module) -> ScratchLease<'a> {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some(scratch) = guard.free.pop() {
                return ScratchLease {
                    pool: self,
                    scratch,
                };
            }
            if guard.allocated < guard.max_allocated {
                guard.allocated += 1;
                drop(guard);
                return ScratchLease {
                    pool: self,
                    scratch: VerifyScratch::for_module(module),
                };
            }
            guard = self
                .available
                .wait(guard)
                .unwrap_or_else(|e| e.into_inner());
        }
    }

    fn into_free_scratches(self) -> Vec<VerifyScratch> {
        self.state
            .into_inner()
            .unwrap_or_else(|e| e.into_inner())
            .free
    }

    #[cfg(test)]
    fn allocated_count(&self) -> usize {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .allocated
    }
}

#[derive(Clone, Copy)]
struct CappedExec<'a> {
    inner: &'a dyn Executor,
    par: usize,
}

impl fmt::Debug for CappedExec<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CappedExec")
            .field("par", &self.par)
            .finish()
    }
}

impl Executor for CappedExec<'_> {
    #[inline]
    fn parallelism(&self) -> usize {
        self.par
    }

    #[inline]
    fn for_each_chunk(&self, num_chunks: usize, run_chunk: &(dyn Fn(usize) + Sync)) {
        self.inner.for_each_chunk(num_chunks, run_chunk);
    }
}

struct ScratchLease<'a> {
    pool: &'a BoundedScratchPool,
    scratch: VerifyScratch,
}

impl ScratchLease<'_> {
    #[inline]
    fn get_mut(&mut self) -> &mut VerifyScratch {
        &mut self.scratch
    }
}

impl Drop for ScratchLease<'_> {
    fn drop(&mut self) {
        let scratch = std::mem::replace(&mut self.scratch, VerifyScratch::with_limits(0, 0, 0));
        let mut guard = self.pool.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.free.push(scratch);
        drop(guard);
        self.pool.available.notify_one();
    }
}

struct SparseFuncFindings {
    func_idx: usize,
    header_errors: Vec<VerifyError>,
    body_errors: Vec<VerifyError>,
    body_warnings: Vec<VerifyWarning>,
}

/// Verify the whole module serially: every function, cross-function arena
/// disjointness, and module-level reference & cycle integrity (`R2-H5`,
/// `R2-D5`, `#107`).
#[must_use = "verification findings must be checked via VerifyReport::is_ok()"]
pub fn verify_module(module: &Module) -> VerifyReport {
    verify_module_with_exec(module, &SERIAL)
}

/// Verify the whole module using `exec` for bounded-memory parallel per-function
/// verification, producing a [`VerifyReport`] bit-for-bit identical to
/// [`verify_module`] regardless of thread count or chunk completion order (`N20`).
#[must_use = "verification findings must be checked via VerifyReport::is_ok()"]
pub fn verify_module_with_exec(module: &Module, exec: &dyn Executor) -> VerifyReport {
    let mut report = VerifyReport::default();
    let module_err = |kind: VerifyErrorKind| VerifyError {
        func: None,
        block: None,
        inst: None,
        kind,
    };
    let check_sym = |s: Sym, func: Option<FuncId>, out: &mut Vec<VerifyError>| {
        if module.sym.resolve(s).is_none() {
            out.push(VerifyError {
                func,
                block: None,
                inst: None,
                kind: VerifyErrorKind::SymOutOfRange(s),
            });
        }
    };

    let mut method_claimed_by: Vec<Option<ClassId>> = vec![None; module.functions.len()];
    let effective_static = classify_module_effective_static_types(module);
    let mut explicit_shape_by_rep: DetHashMap<ClassId, StaticClassType> = DetHashMap::default();
    for (ci, cls) in module.classes.iter().enumerate() {
        let rep = effective_static.desc_canon[ci];
        if rep.index() == ci && !cls.static_type.is_default_regular() {
            explicit_shape_by_rep.insert(
                rep,
                canonicalize_static_class_type_by_desc(
                    &cls.static_type,
                    &effective_static.desc_canon,
                ),
            );
        }
    }

    for (ci, class) in module.classes.iter().enumerate() {
        let cid = ClassId::new(ci as u32);
        check_sym(class.descriptor, None, &mut report.errors);
        check_sym(class.name, None, &mut report.errors);
        if let Some(sf) = class.source_file {
            check_sym(sf, None, &mut report.errors);
        }
        class.static_type.for_each_class_id(|ref_cid| {
            if module.class(ref_cid).is_none() {
                report
                    .errors
                    .push(module_err(VerifyErrorKind::ClassOutOfRange(ref_cid)));
            }
        });
        if !class.static_type.is_default_regular() {
            let rep = effective_static.desc_canon[ci];
            let norm_st = canonicalize_static_class_type_by_desc(
                &class.static_type,
                &effective_static.desc_canon,
            );
            match explicit_shape_by_rep.get(&rep) {
                None => {
                    explicit_shape_by_rep.insert(rep, norm_st);
                }
                Some(expected) if *expected != norm_st => {
                    report
                        .errors
                        .push(module_err(VerifyErrorKind::InvalidStaticClassType {
                            class: cid,
                            detail: "duplicate class descriptor carries conflicting explicit StaticClassType metadata",
                        }));
                }
                Some(_) => {}
            }
        }
        match &class.static_type {
            StaticClassType::Nominal(StaticNominalRole::BoxedPrimitive(prim)) => {
                if StaticScalarTy::from_static_ty(*prim).is_none() {
                    report
                        .errors
                        .push(module_err(VerifyErrorKind::InvalidStaticClassType {
                            class: cid,
                            detail: "BoxedPrimitive requires a scalar primitive StaticTy (not Reference or Void)",
                        }));
                }
            }
            StaticClassType::Nominal(_) => {}
            StaticClassType::PrimitiveReflect(ty) => {
                let valid = matches!(ty, Ty::Any)
                    || matches!(ty, Ty::Static(st) if !matches!(st, StaticTy::Reference(_)));
                if !valid {
                    report
                        .errors
                        .push(module_err(VerifyErrorKind::InvalidStaticClassType {
                            class: cid,
                            detail: "PrimitiveReflect requires Ty::Any or a non-Reference StaticTy (scalar or Void)",
                        }));
                }
            }
            StaticClassType::FixedArray { elem } => match elem {
                Ty::Any => {}
                Ty::Static(StaticTy::Reference(elem_cid)) => match module.class(*elem_cid) {
                    // Out-of-range `elem_cid` was already reported as `ClassOutOfRange` above.
                    None => {}
                    Some(_)
                        if matches!(
                            effective_static.effective_type(*elem_cid),
                            Some(StaticClassType::PrimitiveReflect(_))
                        ) =>
                    {
                        report
                            .errors
                            .push(module_err(VerifyErrorKind::InvalidStaticClassType {
                                class: cid,
                                detail: "FixedArray element cannot reference a PrimitiveReflect pseudo-class",
                            }));
                    }
                    Some(_) => {}
                },
                Ty::Static(st) if *st != StaticTy::Void => {}
                _ => {
                    report
                        .errors
                        .push(module_err(VerifyErrorKind::InvalidStaticClassType {
                            class: cid,
                            detail: "FixedArray element requires Ty::Any or a non-Void StaticTy",
                        }));
                }
            },
            StaticClassType::Union { members } => {
                if members.is_empty() {
                    report
                        .errors
                        .push(module_err(VerifyErrorKind::InvalidStaticClassType {
                            class: cid,
                            detail: "StaticClassType::Union requires at least one member",
                        }));
                }
                for member in members.iter() {
                    match member {
                        Ty::Any => {}
                        Ty::Static(StaticTy::Reference(arm_cid)) => match module.class(*arm_cid) {
                            // Out-of-range `arm_cid` was already reported as `ClassOutOfRange` above.
                            None => {}
                            Some(_)
                                if matches!(
                                    effective_static.effective_type(*arm_cid),
                                    Some(StaticClassType::PrimitiveReflect(_))
                                ) =>
                            {
                                report.errors.push(module_err(
                                    VerifyErrorKind::InvalidStaticClassType {
                                        class: cid,
                                        detail: "StaticClassType::Union member cannot reference a PrimitiveReflect pseudo-class",
                                    },
                                ));
                            }
                            Some(_) => {}
                        },
                        Ty::Static(st) if *st != StaticTy::Void => {}
                        _ => {
                            report.errors.push(module_err(
                                VerifyErrorKind::InvalidStaticClassType {
                                    class: cid,
                                    detail: "StaticClassType::Union member requires Ty::Any or a non-Void StaticTy",
                                },
                            ));
                        }
                    }
                }
            }
        }
        if let Some(s) = class.super_class
            && module.class(s).is_none()
        {
            report
                .errors
                .push(module_err(VerifyErrorKind::ClassOutOfRange(s)));
        }
        for &i in &class.interfaces {
            if module.class(i).is_none() {
                report
                    .errors
                    .push(module_err(VerifyErrorKind::ClassOutOfRange(i)));
            }
        }
        for &m in &class.methods {
            let Some(f_data) = module.func(m) else {
                report
                    .errors
                    .push(module_err(VerifyErrorKind::FuncOutOfRange(m)));
                continue;
            };
            if method_claimed_by[m.index()].is_some() {
                report
                    .errors
                    .push(module_err(VerifyErrorKind::DuplicateClassMethod(m)));
            } else {
                method_claimed_by[m.index()] = Some(cid);
            }
            if f_data.class_id != cid {
                report
                    .errors
                    .push(module_err(VerifyErrorKind::ClassMethodOwnerMismatch {
                        class: cid,
                        func: m,
                        actual_class: f_data.class_id,
                    }));
            }
        }
        for field in &class.fields {
            check_sym(field.name, None, &mut report.errors);
            check_ty_classes(module, &field.ty, &mut report.errors, None);
            if let Some(iv) = field.initial_value
                && module.consts.get(iv).is_none()
            {
                report
                    .errors
                    .push(module_err(VerifyErrorKind::ConstOutOfRange(iv)));
            }
            check_annotations(module, &field.annotations, None, &mut report.errors);
        }
        check_annotations(module, &class.annotations, None, &mut report.errors);
        if let Some(sn) = class.scope_names {
            match module.consts.get(sn) {
                None => report
                    .errors
                    .push(module_err(VerifyErrorKind::ConstOutOfRange(sn))),
                Some(c) if !is_literal_shape_const(c) => {
                    report
                        .errors
                        .push(module_err(VerifyErrorKind::InvalidConstShape {
                            const_id: sn,
                            detail: "scope_names requires a literal-shape constant",
                        }));
                }
                Some(_) => {}
            }
        }
        if let Some(mrid) = class.module_record {
            match module.module_record(mrid) {
                None => report
                    .errors
                    .push(module_err(VerifyErrorKind::ModuleRecordOutOfRange(mrid))),
                Some(rec) if rec.owner_class != Some(cid) => {
                    report
                        .errors
                        .push(module_err(VerifyErrorKind::ModuleRecordOwnerMismatch {
                            class: cid,
                            module_record: mrid,
                            class_record: Some(mrid),
                            record_owner: rec.owner_class,
                        }));
                }
                Some(_) => {}
            }
        }
    }

    // Iterative `O(V + E)` 3-color acyclic supertype (`super_class` + `interfaces`)
    // verification (`0 = unvisited`, `1 = on active DFS stack`, `2 = verified acyclic`,
    // zero recursion).
    let num_classes = module.classes.len();
    let mut class_color = vec![0u8; num_classes];
    let mut class_dfs: Vec<(usize, usize)> = Vec::new();
    for start in 0..num_classes {
        if class_color[start] != 0 {
            continue;
        }
        class_color[start] = 1;
        class_dfs.push((start, 0));
        while let Some((ci_ref, edge_pos)) = class_dfs.last_mut() {
            let cur = *ci_ref;
            let cls = &module.classes[cur];
            let next_super = if *edge_pos == 0 {
                *edge_pos = 1;
                if let Some(sup) = cls.super_class {
                    Some(sup)
                } else {
                    continue;
                }
            } else {
                let iface_idx = *edge_pos - 1;
                if let Some(&iface) = cls.interfaces.get(iface_idx) {
                    *edge_pos += 1;
                    Some(iface)
                } else {
                    None
                }
            };
            if let Some(target_cid) = next_super {
                let target_idx = target_cid.index();
                if target_idx < num_classes {
                    match class_color[target_idx] {
                        0 => {
                            class_color[target_idx] = 1;
                            class_dfs.push((target_idx, 0));
                        }
                        1 => {
                            report
                                .errors
                                .push(module_err(VerifyErrorKind::ClassInheritanceCycle(
                                    target_cid,
                                )));
                        }
                        _ => {}
                    }
                }
            } else {
                class_color[cur] = 2;
                class_dfs.pop();
            }
        }
    }

    // Iterative `O(V + E)` 3-color acyclic effective `StaticClassType`
    // (`FixedArray`, `Union`, `PrimitiveReflect`) verification (`0 = unvisited`,
    // `1 = on active DFS stack`, `2 = verified acyclic`, zero recursion).
    // Non-canonical duplicate-descriptor aliases redirect to their canonical
    // representative `desc_canon[cls_idx]` in `O(1)` without duplicating union slices.
    let mut static_ty_color = vec![0u8; num_classes];
    let mut static_ty_dfs: Vec<(usize, Vec<ClassId>, usize)> = Vec::new();
    let is_nominal_non_alias = |cls_idx: usize| -> bool {
        effective_static.desc_canon[cls_idx].index() == cls_idx
            && matches!(
                effective_static.raw_types[cls_idx],
                StaticClassType::Nominal(_)
            )
    };
    let collect_structural_static_ty_deps = |cls_idx: usize| -> Vec<ClassId> {
        let rep = effective_static.desc_canon[cls_idx];
        if rep.index() != cls_idx {
            return vec![rep];
        }
        let mut deps = Vec::new();
        match &effective_static.raw_types[cls_idx] {
            StaticClassType::Nominal(_) => {}
            StaticClassType::FixedArray { elem } | StaticClassType::PrimitiveReflect(elem) => {
                elem.for_each_class_id(|c| deps.push(c));
            }
            StaticClassType::Union { members } => {
                for m in members {
                    m.for_each_class_id(|c| deps.push(c));
                }
            }
        }
        deps
    };
    for start in 0..num_classes {
        if static_ty_color[start] != 0 {
            continue;
        }
        if is_nominal_non_alias(start) {
            static_ty_color[start] = 2;
            continue;
        }
        static_ty_color[start] = 1;
        static_ty_dfs.push((start, collect_structural_static_ty_deps(start), 0));
        while let Some((cur_ref, deps, edge_pos)) = static_ty_dfs.last_mut() {
            if let Some(&target_cid) = deps.get(*edge_pos) {
                *edge_pos += 1;
                let target_idx = target_cid.index();
                if target_idx < num_classes {
                    match static_ty_color[target_idx] {
                        0 => {
                            if is_nominal_non_alias(target_idx) {
                                static_ty_color[target_idx] = 2;
                            } else {
                                static_ty_color[target_idx] = 1;
                                let child_deps = collect_structural_static_ty_deps(target_idx);
                                static_ty_dfs.push((target_idx, child_deps, 0));
                            }
                        }
                        1 => {
                            report
                                .errors
                                .push(module_err(VerifyErrorKind::StaticTypeCycle(target_cid)));
                        }
                        _ => {}
                    }
                }
            } else {
                let cur = *cur_ref;
                static_ty_color[cur] = 2;
                static_ty_dfs.pop();
            }
        }
    }

    for (mri, rec) in module.module_records.iter().enumerate() {
        let mrid = ModuleRecordId::new(mri as u32);
        check_sym(rec.name, None, &mut report.errors);
        if let Some(owner_cid) = rec.owner_class {
            match module.class(owner_cid) {
                None => report
                    .errors
                    .push(module_err(VerifyErrorKind::ClassOutOfRange(owner_cid))),
                Some(cls) if cls.module_record != Some(mrid) => {
                    report
                        .errors
                        .push(module_err(VerifyErrorKind::ModuleRecordOwnerMismatch {
                            class: owner_cid,
                            module_record: mrid,
                            class_record: cls.module_record,
                            record_owner: Some(owner_cid),
                        }));
                }
                Some(_) => {}
            }
        }
        if let Some(entry_fid) = rec.entry_func {
            match module.func(entry_fid) {
                None => {
                    report
                        .errors
                        .push(module_err(VerifyErrorKind::FuncOutOfRange(entry_fid)));
                }
                Some(entry_fn) => {
                    if let Some(owner_cid) = rec.owner_class
                        && module.class(owner_cid).is_some()
                        && entry_fn.class_id != owner_cid
                    {
                        report.errors.push(module_err(
                            VerifyErrorKind::ModuleRecordEntryClassMismatch {
                                module_record: mrid,
                                owner_class: owner_cid,
                                entry_func: entry_fid,
                                actual_class: entry_fn.class_id,
                            },
                        ));
                    }
                }
            }
        }
        match &rec.kind {
            ModuleRecordKind::Esm(esm) => verify_es_module(module, esm, &mut report.errors),
            ModuleRecordKind::Cjs { module_id: _ } | ModuleRecordKind::Metro { module_id: _ } => {}
        }
    }

    verify_es_decls(
        module,
        &module.imports,
        &module.exports,
        &module.module_requests,
        &mut report.errors,
    );

    let num_funcs = module.functions.len();
    let block_limit = module.blocks.len();
    let inst_limit = module.insts.len();
    let value_limit = module.values.len();
    let effective_par = exec.parallelism().min(MAX_VERIFY_PARALLELISM);
    let layout = chunk_layout(num_funcs, effective_par, PARALLEL_VERIFY_MIN_CHUNK_FUNCS);

    if effective_par > 1 && num_funcs >= PARALLEL_VERIFY_MIN_FUNCS && layout.num_chunks > 1 {
        let max_leases = effective_par.min(layout.num_chunks).max(1);
        let capped_exec = CappedExec {
            inner: exec,
            par: effective_par,
        };
        let scratch_pool = BoundedScratchPool::new(max_leases);
        let chunks: Vec<Vec<SparseFuncFindings>> = map_chunks_ordered(
            &capped_exec,
            num_funcs,
            PARALLEL_VERIFY_MIN_CHUNK_FUNCS,
            |range| {
                let mut lease = scratch_pool.acquire(module);
                let scratch = lease.get_mut();
                let mut findings: Vec<SparseFuncFindings> = Vec::new();
                let mut fn_header_errors: Vec<VerifyError> = Vec::new();
                let mut fn_body_report = VerifyReport::default();

                for fi in range {
                    let fid = FuncId::new(fi as u32);
                    let func = &module.functions[fi];
                    verify_func_module_header(
                        module,
                        fid,
                        func,
                        method_claimed_by[fi].is_none(),
                        &mut fn_header_errors,
                    );
                    scratch.probe_cross_func_disjointness(module, func);
                    verify_func_with_scratch(module, fid, scratch, &mut fn_body_report);

                    if !fn_header_errors.is_empty()
                        || !fn_body_report.errors.is_empty()
                        || !fn_body_report.warnings.is_empty()
                    {
                        findings.push(SparseFuncFindings {
                            func_idx: fi,
                            header_errors: std::mem::take(&mut fn_header_errors),
                            body_errors: std::mem::take(&mut fn_body_report.errors),
                            body_warnings: std::mem::take(&mut fn_body_report.warnings),
                        });
                    }
                }

                findings
            },
        );

        #[cfg(test)]
        debug_assert!(scratch_pool.allocated_count() <= max_leases);

        let mut pooled = scratch_pool.into_free_scratches();
        let mut any_collision_or_oob = pooled.iter().any(|s| s.needs_serial_dup_replay);
        if !any_collision_or_oob {
            let mut acc: Option<ChunkDupTracker> = None;
            for s in &mut pooled {
                let Some(tracker) = s.dup_tracker.take() else {
                    continue;
                };
                match &mut acc {
                    None => acc = Some(tracker),
                    Some(dst) => {
                        if merge_bitset_disjoint(&mut dst.blocks, &tracker.blocks)
                            || merge_bitset_disjoint(&mut dst.insts, &tracker.insts)
                            || merge_bitset_disjoint(&mut dst.values, &tracker.values)
                        {
                            any_collision_or_oob = true;
                            break;
                        }
                    }
                }
            }
        }
        for s in &mut pooled {
            s.dup_tracker = None;
        }

        if !any_collision_or_oob {
            drop(pooled);
            for chunk_findings in chunks {
                for item in chunk_findings {
                    report.errors.extend(item.header_errors);
                    report.errors.extend(item.body_errors);
                    report.warnings.extend(item.body_warnings);
                }
            }
        } else {
            let mut scratch = pooled
                .pop()
                .unwrap_or_else(|| VerifyScratch::for_module(module));
            drop(pooled);
            let mut globals = GlobalDupSets::new(block_limit, inst_limit, value_limit);
            let mut sparse_iter = chunks.into_iter().flatten().peekable();

            for (fi, func) in module.functions.iter().enumerate() {
                let fid = FuncId::new(fi as u32);
                let matched = sparse_iter.next_if(|item| item.func_idx == fi);
                if let Some(ref item) = matched {
                    report.errors.extend(item.header_errors.iter().cloned());
                }
                collect_func_cross_dup_errors(
                    module,
                    fid,
                    func,
                    &mut scratch,
                    &mut globals,
                    &mut report.errors,
                );
                if let Some(item) = matched {
                    report.errors.extend(item.body_errors);
                    report.warnings.extend(item.body_warnings);
                }
            }
        }
    } else {
        let mut globals = GlobalDupSets::new(block_limit, inst_limit, value_limit);
        let mut scratch = VerifyScratch::for_module(module);

        for (fi, func) in module.functions.iter().enumerate() {
            let fid = FuncId::new(fi as u32);
            verify_func_module_header(
                module,
                fid,
                func,
                method_claimed_by[fi].is_none(),
                &mut report.errors,
            );
            collect_func_cross_dup_errors(
                module,
                fid,
                func,
                &mut scratch,
                &mut globals,
                &mut report.errors,
            );
            verify_func_with_scratch(module, fid, &mut scratch, &mut report);
        }
    }

    for val in &module.values {
        check_ty_classes(module, &val.ty, &mut report.errors, None);
    }

    // Iterative ConstPool bounds + 3-color cycle detection (`0=unvisited, 1=visiting, 2=done`).
    let pool_len = module.consts.len();
    for ci in 0..pool_len {
        let cid = ConstId::new(ci as u32);
        let Some(c) = module.consts.get(cid) else {
            continue;
        };
        match c {
            ConstView::MethodRef { func, .. } if module.func(func).is_none() => {
                report
                    .errors
                    .push(module_err(VerifyErrorKind::FuncOutOfRange(func)));
            }
            ConstView::String(s) | ConstView::BigInt(s) => {
                check_sym(s, None, &mut report.errors);
            }
            ConstView::ArrayLiteral(items) | ConstView::TypedArrayLiteral { items, .. } => {
                for &child in items {
                    if module.consts.get(child).is_none() {
                        report
                            .errors
                            .push(module_err(VerifyErrorKind::ConstOutOfRange(child)));
                    }
                }
            }
            ConstView::ObjectLiteral(entries) => {
                for e in entries {
                    if module.consts.get(e.key).is_none() {
                        report
                            .errors
                            .push(module_err(VerifyErrorKind::ConstOutOfRange(e.key)));
                    }
                }
                for e in entries {
                    if module.consts.get(e.value).is_none() {
                        report
                            .errors
                            .push(module_err(VerifyErrorKind::ConstOutOfRange(e.value)));
                    }
                }
            }
            _ => {}
        }
    }

    let mut color = vec![0u8; pool_len];
    let mut dfs_stack: Vec<(usize, usize)> = Vec::new();
    for root in 0..pool_len {
        if color[root] != 0 {
            continue;
        }
        color[root] = 1;
        dfs_stack.push((root, 0));
        while let Some((ci, child_pos)) = dfs_stack.last_mut() {
            let cur = *ci;
            let next_child = match module.consts.get(ConstId::new(cur as u32)) {
                Some(
                    ConstView::ArrayLiteral(items) | ConstView::TypedArrayLiteral { items, .. },
                ) => items.get(*child_pos).copied(),
                Some(ConstView::ObjectLiteral(entries)) => {
                    let pos = *child_pos;
                    let n = entries.len();
                    if pos < n {
                        Some(entries[pos].key)
                    } else {
                        entries.get(pos - n).map(|e| e.value)
                    }
                }
                _ => None,
            };
            if let Some(child_id) = next_child {
                *child_pos += 1;
                let ch_idx = child_id.index();
                if ch_idx < pool_len {
                    match color[ch_idx] {
                        0 => {
                            color[ch_idx] = 1;
                            dfs_stack.push((ch_idx, 0));
                        }
                        1 => {
                            report
                                .errors
                                .push(module_err(VerifyErrorKind::ConstCycle(child_id)));
                        }
                        _ => {}
                    }
                }
            } else {
                color[cur] = 2;
                dfs_stack.pop();
            }
        }
    }

    report
}

#[cfg(test)]
mod tests;
