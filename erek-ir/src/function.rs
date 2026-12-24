//! Function graph: SSA bodies, basic blocks, CFG edges, structured try regions,
//! and source-level debug tables.

use crate::frame::FrameAbi;
use crate::id::{BlockId, ClassId, ConstId, InstId, Sym, ValueId};
use crate::module::{
    Annotation, Dialect, FuncRole, FunctionKind, Modifiers, Signature, StaticCallableRole,
};
use crate::op::Op;
use crate::ty::Ty;

/// A source location: line/column only. Instruction *offsets* are a
/// code-layout detail and are banned from the IR.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Loc {
    /// 1-based source line.
    pub line: u32,
    /// 1-based source column, when the source carried one.
    pub column: Option<u32>,
}

/// How an SSA value is defined.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ValueDef {
    /// A function parameter, by index into
    /// [`FunctionData::params`]. Parameters are entry-defined: they
    /// dominate every block of the function.
    Param(u16),
    /// The result of an instruction (including phis).
    Inst(InstId),
    /// A constant from the module pool; materializable anywhere, so it
    /// dominates everything.
    Const(ConstId),
    /// The exception object delivered by exception dispatch at a catch
    /// handler's entry (T5). Not an instruction: the exceptional edge
    /// itself is the definition point. Valid in the owning handler block
    /// and its exceptional-reachable downstream (see
    /// [`crate::verify`]).
    ExceptionParam(BlockId),
}

/// An SSA value: its definition and its type.
///
/// Under [`Dialect::DynamicEcma`], `ty` represents dynamic value-lattice
/// knowledge (`Ty::Any` / `Ty::DynPrim`, with optional `Ty::Static` declaration
/// hints). Under [`Dialect::StaticArkTS`], `ty` carries **binding execution
/// semantics** (`Ty::Static(StaticTy)` for fixed-width primitives, class/interface
/// references, and array classes; `Ty::Any` for `any` / `tagged`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Value {
    /// The definition point.
    pub def: ValueDef,
    /// The value's type (dynamic value lattice under [`Dialect::DynamicEcma`];
    /// binding static execution type under [`Dialect::StaticArkTS`]).
    pub ty: Ty,
}

/// One instruction: a semantic op, its SSA result, its home block, and
/// its source location.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Inst {
    /// The operation.
    pub op: Op,
    /// The SSA value this instruction defines, iff
    /// [`Op::has_result`]. Passes must keep the two in agreement.
    pub result: Option<ValueId>,
    /// The owning block.
    pub block: BlockId,
    /// Source location (`T8`): present whenever the source had line info.
    /// Passes propagate or drop it — never fabricate it.
    pub loc: Option<Loc>,
}

impl Inst {
    /// Visit the SSA definition produced by this instruction (`0` or `1` [`ValueId`]).
    #[inline]
    pub fn for_each_def<F: FnMut(ValueId)>(&self, mut f: F) {
        if let Some(res) = self.result {
            f(res);
        }
    }

    /// Visit the mutable SSA definition produced by this instruction (`0` or `1` [`ValueId`]).
    #[inline]
    pub fn for_each_def_mut<'a, F: FnMut(&'a mut ValueId)>(&'a mut self, mut f: F) {
        if let Some(res) = &mut self.result {
            f(res);
        }
    }
}

/// A CFG edge kind (T5): exception flow is a first-class edge, so IFDS
/// path edges and CFG analyses see it without consulting `TryRegion`s.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum EdgeKind {
    /// Ordinary control flow (terminator successor), carrying values defined
    /// through the end of the source block.
    Normal,
    /// Exception dispatch from a protected block to a catch handler. Only
    /// values dominating the protected block's first potentially throwing
    /// instruction (pre-throw entry point) are guaranteed available on an
    /// `Exceptional` edge (`R2-D1`, `R2-C1`).
    Exceptional,
}

/// A CFG edge into a block (stored on the successor side, in
/// [`Block::preds`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Edge {
    /// The source block.
    pub from: BlockId,
    /// The edge kind.
    pub kind: EdgeKind,
}

/// A basic block: phi nodes first, then instructions, ending in exactly
/// one terminator (verifier-checked). Successors are derived from the
/// terminator plus the function's [`TryRegion`]s.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Block {
    /// Instructions; leading [`Op::Phi`]s form the phi prefix.
    pub insts: Vec<InstId>,
    /// Incoming edges (both kinds).
    pub preds: Vec<Edge>,
}

/// A catch entry of a [`TryRegion`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Catch {
    /// The handler's entry block.
    pub handler: BlockId,
    /// The exception object value delivered at the handler entry. Its
    /// [`Value::def`] must be [`ValueDef::ExceptionParam`] of `handler`.
    pub exception: ValueId,
    /// The caught exception class in [`crate::Module::classes`] for a typed
    /// catch (`None` = catch-all; `#50`).
    pub type_class: Option<ClassId>,
}

/// A structured try region: both lexical coverage (for bytecode try-range
/// lowering and structured decompilation) and the source of
/// [`EdgeKind::Exceptional`] edges — every throwing protected block carries an
/// exceptional edge to every catch handler of the region, while non-throwing
/// blocks may stay in `protected` without dead exceptional edges (`#100`).
///
/// [`FunctionData::try_regions`] are ordered in **inner-first dispatch
/// priority** (`R2-M7`): when nested regions protect the same block, earlier
/// entries in `try_regions` take precedence at runtime before outer handlers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TryRegion {
    /// Blocks whose executing instructions are protected.
    pub protected: Vec<BlockId>,
    /// Catch handlers, in dispatch order.
    pub catches: Vec<Catch>,
}

/// Per-function debug information (program semantics — local names feed taint
/// and decompiler readability; line/column tables replay at lower per `#16`).
/// Tables key on [`InstId`], never on instruction offsets.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DebugData {
    /// Source file name, when known.
    pub source_file: Option<Sym>,
    /// Shared source code text (`R3-A6`, `#58` — `Arc<str>` avoids duplicating
    /// whole-file source text across functions in the same compilation unit;
    /// deliberately not interned into [`crate::symbol::SymbolTable`]).
    pub source_code: Option<std::sync::Arc<str>>,
    /// Instruction → source line table.
    pub line_table: Vec<LineEntry>,
    /// Instruction → source column table.
    pub column_table: Vec<ColumnEntry>,
    /// Local variable names (from the source's debug info).
    pub local_names: Vec<LocalName>,
    /// Parameter names, in parameter order (may be shorter than
    /// [`FunctionData::params`]).
    pub param_names: Vec<Sym>,
    /// The lexical scope-names constant of the function's home record, when
    /// present.
    pub scope_names: Option<ConstId>,
}

/// One line-table entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LineEntry {
    /// The instruction.
    pub inst: InstId,
    /// 1-based source line.
    pub line: u32,
}

/// One column-table entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ColumnEntry {
    /// The instruction.
    pub inst: InstId,
    /// 1-based source column.
    pub column: u32,
}

/// A named local variable.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LocalName {
    /// The local's source name.
    pub name: Sym,
    /// Its declared type, when the source carried one.
    pub ty: Option<Ty>,
    /// The source-level scope of the name (the debug info's `start`/`end`
    /// extents, mapped onto lifted instructions): `start` is the first
    /// lifted instruction whose source position is at-or-after the
    /// scope's start, `end` the last lifted instruction whose source
    /// position is at-or-before the scope's end. `None` when the source
    /// range covers no lifted instruction (e.g. the range only contained
    /// register moves, which have no IR presence).
    pub scope: Option<LocalScope>,
}

/// A local variable's scope extent over lifted instructions (inclusive
/// on both ends).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LocalScope {
    /// First in-scope instruction.
    pub start: InstId,
    /// Last in-scope instruction.
    pub end: InstId,
}

/// IR representation of one function/method.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FunctionData {
    /// The class this function belongs to (the module top-level is itself
    /// a class record, so every function has one).
    pub class_id: ClassId,
    /// Function name (display/lookup only — identity is the
    /// [`FuncId`](crate::id::FuncId)).
    pub name: Sym,
    /// Declared signature, when the source carried one (format fact #A7:
    /// absent on 12+/24). The IR reflects reality, so this is an `Option`.
    pub sig: Option<Signature>,
    /// Semantic function kind.
    pub kind: FunctionKind,
    /// Modifiers.
    pub modifiers: Modifiers,
    /// Per-function execution [`Dialect`] (`#107`, `ADR-26`).
    pub dialect: Dialect,
    /// Per-function calling-convention descriptor (`#107`, `ADR-26`).
    pub frame_abi: FrameAbi,
    /// Semantic execution role (`Normal`, `ModuleInit`, `ClassStaticInit`, or
    /// `SyntheticHarness`).
    pub role: FuncRole,
    /// Static callable role (`Regular`, `AccessorGetter`, `AccessorSetter`,
    /// `AsyncImpl`, `ClosureInvoke`, or `LambdaBody`; `#146`).
    pub static_role: StaticCallableRole,
    /// External/native attachment point (T6): the IR carries no native
    /// bodies; taint summaries register against `(name, arity)` keys
    /// outside the IR.
    pub is_external: bool,
    /// SSA values for the parameters, in calling-convention argument order
    /// (`T4`, `D6`, `ADR-26` — see [`crate::frame`]):
    ///
    /// - Leading implicit slots follow [`Self::frame_abi`]
    ///   (`params[0..H]` where `H = frame_abi.slots.implicit_count()`, e.g.
    ///   `H = 3` `[func][new.target][this]` under
    ///   [`FrameAbi::DYNAMIC_DEFAULT`], `H = 1` `[this]` under
    ///   [`FrameAbi::HERMES_DEFAULT`] or static ArkTS instance methods, and
    ///   `H = 0` on static ArkTS `static` methods), followed by declared source
    ///   formals at `params[H..]`.
    pub params: Vec<ValueId>,
    /// Per-function frame-initial constant values ([`ValueDef::Const`], e.g.
    /// `Undefined` for unread virtual registers and `Hole` for unread
    /// accumulator at entry), in creation order (#30).
    pub frame_init_consts: Vec<ValueId>,
    /// Blocks owned by this function; `blocks[0]` is the entry block.
    pub blocks: Vec<BlockId>,
    /// Structured try regions (inner-first dispatch order); also the source of
    /// exceptional CFG edges.
    pub try_regions: Vec<TryRegion>,
    /// Debug information.
    pub debug: Option<DebugData>,
    /// Annotations (single folded list).
    pub annotations: Vec<Annotation>,
}

impl FunctionData {
    /// A minimal [`Dialect::DynamicEcma`] function record with
    /// [`FrameAbi::DYNAMIC_DEFAULT`], [`FuncRole::Normal`], and no blocks.
    #[must_use]
    pub fn new(class_id: ClassId, name: Sym, kind: FunctionKind) -> Self {
        Self::with_dialect(class_id, name, kind, Dialect::DynamicEcma)
    }

    /// A minimal function record initialized for `dialect` (deriving the
    /// initial [`FrameAbi`] from `(dialect, Modifiers::NONE)`).
    #[must_use]
    pub fn with_dialect(
        class_id: ClassId,
        name: Sym,
        kind: FunctionKind,
        dialect: Dialect,
    ) -> Self {
        Self::with_dialect_and_modifiers(class_id, name, kind, dialect, Modifiers::NONE)
    }

    /// A minimal function record initialized for `(dialect, modifiers)`
    /// (deriving the initial [`FrameAbi`] via [`FrameAbi::for_dialect`]).
    #[must_use]
    pub fn with_dialect_and_modifiers(
        class_id: ClassId,
        name: Sym,
        kind: FunctionKind,
        dialect: Dialect,
        modifiers: Modifiers,
    ) -> Self {
        Self {
            class_id,
            name,
            sig: None,
            kind,
            modifiers,
            dialect,
            frame_abi: FrameAbi::for_dialect(dialect, modifiers),
            role: FuncRole::Normal,
            static_role: StaticCallableRole::Regular,
            is_external: modifiers.contains(Modifiers::EXTERNAL),
            params: Vec::new(),
            frame_init_consts: Vec::new(),
            blocks: Vec::new(),
            try_regions: Vec::new(),
            debug: None,
            annotations: Vec::new(),
        }
    }

    /// Update [`Self::modifiers`], synchronizing [`Self::is_external`] to
    /// `modifiers.contains(Modifiers::EXTERNAL)` (both setting and clearing)
    /// and, when [`Self::dialect`] is [`Dialect::StaticArkTS`], synchronizing
    /// [`Self::frame_abi`] to
    /// `FrameAbi::for_static_arkts(modifiers.contains(Modifiers::STATIC))`.
    pub fn set_modifiers(&mut self, modifiers: Modifiers) {
        self.modifiers = modifiers;
        self.is_external = modifiers.contains(Modifiers::EXTERNAL);
        if self.dialect == Dialect::StaticArkTS {
            self.frame_abi = FrameAbi::for_static_arkts(modifiers.contains(Modifiers::STATIC));
        }
    }

    /// Update external status on both [`Self::is_external`] and
    /// [`Modifiers::EXTERNAL`] in [`Self::modifiers`] so the two fields remain
    /// synchronized.
    pub fn set_external(&mut self, is_external: bool) {
        self.is_external = is_external;
        if is_external {
            self.modifiers = self.modifiers.union(Modifiers::EXTERNAL);
        } else {
            self.modifiers = self.modifiers.without(Modifiers::EXTERNAL);
        }
    }

    /// Whether this function is external (`self.is_external` or
    /// [`Modifiers::EXTERNAL`], carrying no body blocks in this compilation
    /// unit; T6).
    #[must_use]
    #[inline]
    pub const fn is_external(&self) -> bool {
        self.is_external || self.modifiers.contains(Modifiers::EXTERNAL)
    }

    /// Whether this function is a bodyless declaration (`self.is_external` or
    /// carrying any of [`Modifiers::EXTERNAL`], [`Modifiers::ABSTRACT`], or
    /// [`Modifiers::NATIVE`]).
    ///
    /// Local `ABSTRACT` (interface / abstract-class) and `NATIVE` (ANI) methods
    /// carry no IR body blocks (`is_bodyless() == true`) while keeping
    /// `!self.is_external()` so downstream passes distinguish local declarations
    /// from foreign imported stubs.
    #[must_use]
    #[inline]
    pub const fn is_bodyless(&self) -> bool {
        self.is_external
            || self.modifiers.intersects(
                Modifiers::EXTERNAL
                    .union(Modifiers::ABSTRACT)
                    .union(Modifiers::NATIVE),
            )
    }

    /// Whether this function carries [`Modifiers::SYNTHETIC`] (`ACC_SYNTHETIC`
    /// compiler-synthesized lambda, partial, or accessor callable).
    #[must_use]
    #[inline]
    pub const fn is_synthetic(&self) -> bool {
        self.modifiers.contains(Modifiers::SYNTHETIC)
    }

    /// The entry block (`blocks[0]`); `None` when the function has no
    /// blocks (e.g. an external function).
    #[must_use]
    pub fn entry(&self) -> Option<BlockId> {
        self.blocks.first().copied()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frame::FrameSlots;

    #[test]
    fn with_dialect_and_modifiers_and_set_modifiers_keep_static_arkts_frame_abi_in_sync() {
        let cid = ClassId::new(0);
        let fname = Sym::new(1);

        // 1. StaticArkTS static vs instance initialization.
        let mut s_fn = FunctionData::with_dialect_and_modifiers(
            cid,
            fname,
            FunctionKind::Function,
            Dialect::StaticArkTS,
            Modifiers::PUBLIC | Modifiers::STATIC,
        );
        assert_eq!(s_fn.dialect, Dialect::StaticArkTS);
        assert_eq!(s_fn.modifiers, Modifiers::PUBLIC | Modifiers::STATIC);
        assert_eq!(s_fn.frame_abi, FrameAbi::for_static_arkts(true));
        assert_eq!(s_fn.frame_abi.slots, FrameSlots::NONE);
        assert!(s_fn.frame_abi.explicit);

        // Dropping STATIC flips frame_abi to STATIC_INSTANCE; re-adding STATIC restores NONE.
        s_fn.set_modifiers(Modifiers::PUBLIC);
        assert_eq!(s_fn.modifiers, Modifiers::PUBLIC);
        assert_eq!(s_fn.frame_abi, FrameAbi::for_static_arkts(false));
        assert_eq!(s_fn.frame_abi.slots, FrameSlots::STATIC_INSTANCE);

        s_fn.set_modifiers(Modifiers::STATIC);
        assert_eq!(s_fn.frame_abi, FrameAbi::for_static_arkts(true));

        // 2. DynamicEcma preserves explicit or default frame_abi across set_modifiers.
        let mut d_fn = FunctionData::with_dialect_and_modifiers(
            cid,
            fname,
            FunctionKind::Function,
            Dialect::DynamicEcma,
            Modifiers::STATIC,
        );
        assert_eq!(d_fn.frame_abi, FrameAbi::DYNAMIC_DEFAULT);
        d_fn.frame_abi = FrameAbi::HERMES_DEFAULT;
        d_fn.set_modifiers(Modifiers::PUBLIC | Modifiers::CONCURRENT);
        assert_eq!(d_fn.modifiers, Modifiers::PUBLIC | Modifiers::CONCURRENT);
        assert_eq!(d_fn.frame_abi, FrameAbi::HERMES_DEFAULT);
        assert!(!d_fn.is_external());
        assert!(!d_fn.is_synthetic());

        // 3. FunctionData::is_external() and Modifiers::EXTERNAL stay synchronized
        //    across construction, set_modifiers (both setting and clearing!), and set_external.
        let mut ext_fn = FunctionData::with_dialect_and_modifiers(
            cid,
            fname,
            FunctionKind::Function,
            Dialect::StaticArkTS,
            Modifiers::PUBLIC | Modifiers::EXTERNAL | Modifiers::SYNTHETIC | Modifiers::VARARGS,
        );
        assert!(ext_fn.is_external);
        assert!(ext_fn.is_external());
        assert!(ext_fn.modifiers.contains(Modifiers::EXTERNAL));
        assert!(ext_fn.is_synthetic());

        // Clearing Modifiers::EXTERNAL via set_modifiers clears `is_external` too!
        ext_fn.set_modifiers(Modifiers::PUBLIC | Modifiers::STATIC);
        assert!(!ext_fn.is_external);
        assert!(!ext_fn.is_external());
        assert!(!ext_fn.modifiers.contains(Modifiers::EXTERNAL));
        assert!(!ext_fn.is_synthetic());
        assert_eq!(ext_fn.frame_abi, FrameAbi::for_static_arkts(true));

        // Re-adding via set_modifiers sets both again.
        ext_fn.set_modifiers(Modifiers::PUBLIC | Modifiers::EXTERNAL);
        assert!(ext_fn.is_external);
        assert!(ext_fn.is_external());
        assert!(ext_fn.modifiers.contains(Modifiers::EXTERNAL));
        assert_eq!(ext_fn.frame_abi, FrameAbi::for_static_arkts(false));

        // `set_external` updates both `is_external` and `Modifiers::EXTERNAL` in lockstep.
        ext_fn.set_external(false);
        assert!(!ext_fn.is_external);
        assert!(!ext_fn.is_external());
        assert!(!ext_fn.modifiers.contains(Modifiers::EXTERNAL));
        assert!(ext_fn.modifiers.contains(Modifiers::PUBLIC));

        ext_fn.set_external(true);
        assert!(ext_fn.is_external);
        assert!(ext_fn.is_external());
        assert!(ext_fn.is_bodyless());
        assert!(ext_fn.modifiers.contains(Modifiers::EXTERNAL));
        assert!(ext_fn.modifiers.contains(Modifiers::PUBLIC));

        // Local ABSTRACT and NATIVE declarations are bodyless without being external.
        let abs_fn = FunctionData::with_dialect_and_modifiers(
            cid,
            fname,
            FunctionKind::Function,
            Dialect::StaticArkTS,
            Modifiers::PUBLIC | Modifiers::ABSTRACT,
        );
        assert!(!abs_fn.is_external);
        assert!(!abs_fn.is_external());
        assert!(abs_fn.is_bodyless());

        let nat_fn = FunctionData::with_dialect_and_modifiers(
            cid,
            fname,
            FunctionKind::Function,
            Dialect::StaticArkTS,
            Modifiers::PUBLIC | Modifiers::STATIC | Modifiers::NATIVE,
        );
        assert!(!nat_fn.is_external);
        assert!(!nat_fn.is_external());
        assert!(nat_fn.is_bodyless());
        assert!(!s_fn.is_bodyless());
    }
}
