//! Three-way decompiled source anchors, half-open UTF-8 [`TextSpan`]s, and
//! total `O(N)` UTF-8 ↔ UTF-16 [`LineColIndex`] conversions (`#148`).
//!
//! When [`crate::EmitOptions::capture_anchors`] is enabled, Stage-C emission
//! records [`SourceAnchor`] entries linking half-open UTF-8 byte spans
//! `[start, end)` in the emitted JavaScript / TypeScript / static typed source
//! text back to their originating [`erek_ir::FuncId`] headers or
//! [`erek_ir::InstId`] SSA instructions (and, when
//! [`crate::EmitOptions::bytecode_provenance`] is supplied, directly to the
//! method-relative `[start_pc, end_pc)` [`erek_ir::BytecodeSpan`]).
//!
//! # Precision Contract
//!
//! - [`AnchorPrecision::Exact`]: single-instruction 1-to-1 statement or
//!   expression emission with no multi-instruction folding.
//! - [`AnchorPrecision::Folded`]: multi-instruction Stage-A or Stage-B desugar
//!   fold (for example, `for..of` / `for..in` iterator loops, short-circuit
//!   `&&` / `||` / `??` / `?.` / `?:` diamonds, object/array literal builders,
//!   tagged templates, coroutine state-machine folds, out-of-SSA phi lowering,
//!   block-scoped `let` reconstruction, or paired constructor allocation).
//!   Synthetic constructs with no originating SSA instruction emit zero
//!   instruction anchors rather than fabricating [`AnchorPrecision::Exact`].
//! - [`AnchorPrecision::FunctionHeader`]: function, method, constructor,
//!   accessor, arrow, or extension-emitted component declaration headers
//!   targeting [`AnchorTarget::Function`].

use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};
use std::fmt;

use erek_ir::id::{BlockId, FuncId, InstId, ValueId};
use erek_ir::op::{BinOp, CmpOp, UnOp};
use erek_ir::{BytecodeProvenance, BytecodeSpan};

use crate::expr::{Expr, IterOp};
use crate::folds::FoldStats;
use crate::recover::Stmt;

/// Half-open UTF-8 byte range `[start, end)` within an emitted source buffer
/// (`start <= end`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TextSpan {
    /// Inclusive UTF-8 start byte offset.
    pub start: u32,
    /// Exclusive UTF-8 end byte offset (`>= start`).
    pub end: u32,
}

impl TextSpan {
    /// Construct a half-open UTF-8 byte span `[start, end)`, clamping `end` to
    /// `>= start`.
    #[inline]
    #[must_use]
    pub const fn new(start: u32, end: u32) -> Self {
        let clamped_end = if end < start { start } else { end };
        Self {
            start,
            end: clamped_end,
        }
    }

    /// UTF-8 byte length of this span (`end - start`, saturating at `0`).
    #[inline]
    #[must_use]
    pub const fn len(self) -> u32 {
        self.end.saturating_sub(self.start)
    }

    /// Return `true` when this span covers zero bytes (`end <= start`).
    #[inline]
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.end <= self.start
    }

    /// Return `true` when `byte_offset` lies inside the half-open interval
    /// `[self.start, self.end)`.
    #[inline]
    #[must_use]
    pub const fn contains_offset(self, byte_offset: u32) -> bool {
        byte_offset >= self.start && byte_offset < self.end
    }

    /// Borrow `&text[self.start..self.end]` when both bounds lie on valid UTF-8
    /// character boundaries within `text`.
    #[inline]
    #[must_use]
    pub fn slice(self, text: &str) -> Option<&str> {
        let start = self.start as usize;
        let end = self.end as usize;
        (start <= end).then(|| text.get(start..end)).flatten()
    }
}

/// Capacity overflow error returned when anchor capture is enabled and an
/// emitted UTF-8 source buffer exceeds `u32::MAX` bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum AnchorOverflowError {
    /// Emitted UTF-8 source buffer exceeded the `u32::MAX` byte offset limit of
    /// [`TextSpan`].
    TextTooLarge {
        /// Actual UTF-8 byte length of the emitted buffer.
        byte_len: usize,
    },
}

impl fmt::Display for AnchorOverflowError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TextTooLarge { byte_len } => write!(
                f,
                "emitted source buffer of {byte_len} bytes exceeds u32::MAX TextSpan limit"
            ),
        }
    }
}

impl std::error::Error for AnchorOverflowError {}

/// Zero-based line and UTF-16 code-unit column position.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LineCol {
    /// Zero-based line index.
    pub line: u32,
    /// Zero-based UTF-16 code-unit column offset within `line`.
    pub utf16_col: u32,
}

impl LineCol {
    /// Construct a zero-based `(line, utf16_col)` coordinate.
    #[inline]
    #[must_use]
    pub const fn new(line: u32, utf16_col: u32) -> Self {
        Self { line, utf16_col }
    }
}

#[derive(Clone, Copy, Debug)]
struct LineMeta {
    start: u32,
    content_end: u32,
    ascii_only: bool,
}

/// Pre-indexed `O(N)` line table supporting total, panic-free bidirectional
/// conversions between UTF-8 byte offsets and zero-based UTF-16 `(line, col)`
/// coordinates.
#[derive(Clone, Debug)]
pub struct LineColIndex {
    lines: Box<[LineMeta]>,
}

impl LineColIndex {
    /// Build a [`LineColIndex`] in a single `O(N)` pass over `text`.
    ///
    /// Handles `\n` and `\r\n` line terminators (`\r` before `\n` is excluded
    /// from line content columns), trailing empty lines after a final `\n`,
    /// multi-byte UTF-8 scalars, and 4-byte supplementary scalars (`2` UTF-16
    /// code units).
    #[must_use]
    pub fn new(text: &str) -> Self {
        let clamped_len = clamp_char_boundary_down(text, text.len().min(u32::MAX as usize));
        let bytes = &text.as_bytes()[..clamped_len];
        let mut lines = Vec::new();
        let mut line_start = 0usize;
        let mut ascii_only = true;

        for (i, &b) in bytes.iter().enumerate() {
            if b == b'\n' {
                let content_end = if i > line_start && bytes[i - 1] == b'\r' {
                    i - 1
                } else {
                    i
                };
                lines.push(LineMeta {
                    start: line_start as u32,
                    content_end: content_end as u32,
                    ascii_only,
                });
                line_start = i + 1;
                ascii_only = true;
            } else if b >= 0x80 {
                ascii_only = false;
            }
        }

        lines.push(LineMeta {
            start: line_start as u32,
            content_end: clamped_len as u32,
            ascii_only,
        });

        Self {
            lines: lines.into_boxed_slice(),
        }
    }

    /// Number of logical lines indexed (always `>= 1`, including a trailing
    /// empty line when `text` ends with `'\n'`).
    #[inline]
    #[must_use]
    pub fn line_count(&self) -> usize {
        self.lines.len()
    }

    /// Convert a UTF-8 `byte_offset` into a zero-based [`LineCol`].
    ///
    /// Total and panic-free for all inputs:
    /// - `byte_offset >= text.len()` clamps to EOF (`text.len()`);
    /// - interior UTF-8 continuation offsets clamp down to the preceding scalar
    ///   boundary;
    /// - offsets landing on the `'\r'` or `'\n'` of a line terminator clamp to
    ///   the end of that line's content (`\r` in `\r\n` is not counted past the
    ///   line content).
    #[must_use]
    pub fn byte_offset_to_line_col(&self, text: &str, byte_offset: u32) -> LineCol {
        if self.lines.is_empty() {
            return LineCol::default();
        }
        let max_len = clamp_char_boundary_down(text, text.len().min(u32::MAX as usize));
        let clamped_off = clamp_char_boundary_down(text, (byte_offset as usize).min(max_len));
        let off_u32 = clamped_off as u32;

        let line_idx = match self.lines.binary_search_by_key(&off_u32, |m| m.start) {
            Ok(idx) => idx,
            Err(ins) => ins.saturating_sub(1),
        };
        let meta = self.lines[line_idx];
        let start = (meta.start as usize).min(max_len);
        let content_end = (meta.content_end as usize).clamp(start, max_len);
        let eff_end = clamped_off.clamp(start, content_end);

        if meta.ascii_only && text.is_char_boundary(start) && text.is_char_boundary(eff_end) {
            let slice = &text.as_bytes()[start..eff_end];
            if slice.iter().all(|&b| b < 0x80) {
                return LineCol {
                    line: line_idx as u32,
                    utf16_col: (eff_end - start) as u32,
                };
            }
        }

        let start_b = clamp_char_boundary_down(text, start);
        let end_b = clamp_char_boundary_down(text, eff_end).max(start_b);
        let utf16_col = text
            .get(start_b..end_b)
            .map_or(0u32, |s| s.chars().map(|c| c.len_utf16() as u32).sum());
        LineCol {
            line: line_idx as u32,
            utf16_col,
        }
    }

    /// Convert a zero-based [`LineCol`] into a UTF-8 byte offset within `text`.
    ///
    /// Total and panic-free for all inputs:
    /// - `pos.line >= self.line_count()` clamps to EOF;
    /// - `pos.utf16_col` past the end of `pos.line` clamps to the end of that
    ///   line's content (before `\r\n` or `\n`);
    /// - `pos.utf16_col` landing on the second UTF-16 code unit of a 4-byte
    ///   supplementary scalar (surrogate-pair interior) clamps deterministically
    ///   to the start byte of that scalar.
    #[must_use]
    pub fn line_col_to_byte_offset(&self, text: &str, pos: LineCol) -> u32 {
        let max_len = clamp_char_boundary_down(text, text.len().min(u32::MAX as usize));
        if self.lines.is_empty() {
            return 0;
        }
        let line_idx = pos.line as usize;
        if line_idx >= self.lines.len() {
            return max_len as u32;
        }
        let meta = self.lines[line_idx];
        let start = clamp_char_boundary_down(text, (meta.start as usize).min(max_len));
        let content_end =
            clamp_char_boundary_down(text, (meta.content_end as usize).min(max_len)).max(start);

        if meta.ascii_only {
            let slice = &text.as_bytes()[start..content_end];
            if slice.iter().all(|&b| b < 0x80) {
                let delta = (pos.utf16_col as usize).min(content_end - start);
                return (start + delta) as u32;
            }
        }

        let Some(line_str) = text.get(start..content_end) else {
            return start as u32;
        };
        let target_u16 = pos.utf16_col;
        let mut cur_u16 = 0u32;
        for (rel_byte, ch) in line_str.char_indices() {
            if cur_u16 == target_u16 {
                return (start + rel_byte) as u32;
            }
            let w = ch.len_utf16() as u32;
            if target_u16 < cur_u16.saturating_add(w) {
                // Target landed on the trailing surrogate unit of a 2-unit
                // supplementary scalar: clamp deterministically to `ch`'s start!
                return (start + rel_byte) as u32;
            }
            cur_u16 = cur_u16.saturating_add(w);
        }
        content_end as u32
    }
}

#[inline]
fn clamp_char_boundary_down(text: &str, mut idx: usize) -> usize {
    if idx >= text.len() {
        return text.len();
    }
    while idx > 0 && !text.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

/// Semantic IR entity targeted by a [`SourceAnchor`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AnchorTarget {
    /// Function, method, constructor, accessor, or arrow header.
    Function(FuncId),
    /// Emitted statement or expression attributed to `inst` inside `func`.
    Instruction {
        /// Owning [`FuncId`] in [`erek_ir::Module`].
        func: FuncId,
        /// Originating [`InstId`] in [`erek_ir::Module`].
        inst: InstId,
    },
}

impl AnchorTarget {
    /// Owning [`FuncId`] of this target.
    #[inline]
    #[must_use]
    pub const fn func_id(self) -> FuncId {
        match self {
            Self::Function(f) | Self::Instruction { func: f, .. } => f,
        }
    }

    /// Originating [`InstId`] when this target is [`Self::Instruction`].
    #[inline]
    #[must_use]
    pub const fn inst_id(self) -> Option<InstId> {
        match self {
            Self::Function(_) => None,
            Self::Instruction { inst, .. } => Some(inst),
        }
    }

    #[inline]
    const fn sort_key(self) -> (u8, u32, u32) {
        match self {
            Self::Instruction { func, inst } => (0, func.raw(), inst.raw()),
            Self::Function(func) => (1, func.raw(), 0),
        }
    }
}

/// Attribution fidelity of a [`SourceAnchor`].
///
/// Ordered from most specific to broadest (`Exact < Folded < FunctionHeader`)
/// so tie-breaking in [`resolve_offset_anchor`] prefers exact instruction
/// mappings over folded or header spans of identical byte width.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum AnchorPrecision {
    /// 1-to-1 single-instruction statement or expression mapping.
    Exact,
    /// Multi-instruction Stage-A or Stage-B desugared/folded construct.
    Folded,
    /// Function, method, constructor, accessor, or component declaration header.
    FunctionHeader,
}

/// Three-way mapping between an emitted UTF-8 [`TextSpan`], its semantic SSA IR
/// [`AnchorTarget`], and (when [`BytecodeProvenance`] is supplied) its
/// originating method-relative [`BytecodeSpan`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SourceAnchor {
    /// Half-open UTF-8 byte span `[start, end)` in the emitted text buffer.
    pub text_span: TextSpan,
    /// Semantic IR function or instruction target.
    pub target: AnchorTarget,
    /// Optional method-relative `[start_pc, end_pc)` bytecode range joined from
    /// [`BytecodeProvenance`].
    pub bytecode_span: Option<BytecodeSpan>,
    /// Attribution precision (`Exact`, `Folded`, or `FunctionHeader`).
    pub precision: AnchorPrecision,
}

/// Resolve the most specific [`SourceAnchor`] containing `byte_offset`.
///
/// Picks the anchor with the narrowest containing [`TextSpan::len`], breaking
/// ties by [`AnchorPrecision`] (`Exact < Folded < FunctionHeader`).
#[must_use]
pub fn resolve_offset_anchor(anchors: &[SourceAnchor], byte_offset: u32) -> Option<&SourceAnchor> {
    let mut best: Option<&SourceAnchor> = None;
    for anchor in anchors {
        if !anchor.text_span.contains_offset(byte_offset) {
            continue;
        }
        let replace = match best {
            None => true,
            Some(cur) => {
                (anchor.text_span.len(), anchor.precision) < (cur.text_span.len(), cur.precision)
            }
        };
        if replace {
            best = Some(anchor);
        }
    }
    best
}

/// Yield every [`SourceAnchor`] targeting instruction `inst`.
pub fn anchors_for_inst(
    anchors: &[SourceAnchor],
    inst: InstId,
) -> impl Iterator<Item = &SourceAnchor> {
    anchors
        .iter()
        .filter(move |a| matches!(a.target, AnchorTarget::Instruction { inst: i, .. } if i == inst))
}

/// Yield every [`SourceAnchor`] belonging to function `func` (both its
/// [`AnchorTarget::Function`] header and all [`AnchorTarget::Instruction`]s
/// inside `func`).
pub fn anchors_for_func(
    anchors: &[SourceAnchor],
    func: FuncId,
) -> impl Iterator<Item = &SourceAnchor> {
    anchors.iter().filter(move |a| a.target.func_id() == func)
}

/// Yield every [`SourceAnchor`] whose joined [`BytecodeSpan`] belongs to `func`
/// and covers method-relative bytecode offset `bc_offset`
/// (`start_pc <= bc_offset < end_pc`, or `start_pc == end_pc == bc_offset` for
/// zero-width PC markers).
pub fn anchors_for_bytecode_pc(
    anchors: &[SourceAnchor],
    func: FuncId,
    bc_offset: u32,
) -> impl Iterator<Item = &SourceAnchor> {
    anchors.iter().filter(move |a| {
        a.bytecode_span.is_some_and(|bs| {
            bs.function == func
                && bc_offset >= bs.start_pc
                && (bc_offset < bs.end_pc || (bs.start_pc == bs.end_pc && bc_offset == bs.start_pc))
        })
    })
}

// ── Internal Stage-A → Stage-B → Stage-C Provenance Ledger ───────────────────

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TrackedOrigin {
    pub(crate) inst: InstId,
    pub(crate) precision: AnchorPrecision,
}

impl TrackedOrigin {
    #[inline]
    pub(crate) const fn exact(inst: InstId) -> Self {
        Self {
            inst,
            precision: AnchorPrecision::Exact,
        }
    }

    #[inline]
    pub(crate) const fn folded(inst: InstId) -> Self {
        Self {
            inst,
            precision: AnchorPrecision::Folded,
        }
    }

    #[inline]
    pub(crate) const fn as_folded(self) -> Self {
        Self {
            inst: self.inst,
            precision: AnchorPrecision::Folded,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum StmtProvKind {
    Return,
    Throw,
    ThrowIfNotObject,
    StoreProp { name: String, own: bool },
    StoreIndex { own: bool },
    StoreDyn { own: bool },
    DefineMethod(String),
    StorePrivate { name: String, define: bool },
    StoreSuper(Option<String>),
    LexStore(String),
    GlobalStore(String),
    ModuleStore(u32),
    CondBranch,
    Switch,
    Debugger,
    Elided(&'static str),
    Fallback(&'static str),
    Expr,
}

impl StmtProvKind {
    pub(crate) fn of_stmt(stmt: &Stmt) -> Option<Self> {
        Some(match stmt {
            Stmt::Return(_) => Self::Return,
            Stmt::Throw(_) => Self::Throw,
            Stmt::ThrowIfNotObject { .. } => Self::ThrowIfNotObject,
            Stmt::StoreProp { name, own, .. } => Self::StoreProp {
                name: name.clone(),
                own: *own,
            },
            Stmt::StoreIndex { own, .. } => Self::StoreIndex { own: *own },
            Stmt::StoreDyn { own, .. } => Self::StoreDyn { own: *own },
            Stmt::DefineMethod { name, .. } => Self::DefineMethod(name.clone()),
            Stmt::StorePrivate { name, define, .. } => Self::StorePrivate {
                name: name.clone(),
                define: *define,
            },
            Stmt::StoreSuper { name, .. } => Self::StoreSuper(name.clone()),
            Stmt::LexStore { name, .. } => Self::LexStore(crate::legalize::sanitize(name)),
            Stmt::GlobalStore { name, .. } => Self::GlobalStore(name.clone()),
            Stmt::ModuleStore { index, .. } => Self::ModuleStore(*index),
            Stmt::CondBranch { .. } => Self::CondBranch,
            Stmt::Switch { .. } => Self::Switch,
            Stmt::Debugger => Self::Debugger,
            Stmt::Elided { op, .. } => Self::Elided(op),
            Stmt::Fallback { op, .. } => Self::Fallback(op),
            Stmt::Expr(_) => Self::Expr,
            Stmt::Declare { .. }
            | Stmt::PhiDecl { .. }
            | Stmt::PhiAssign { .. }
            | Stmt::Branch { .. }
            | Stmt::CatchBind { .. }
            | Stmt::ScopePush { .. }
            | Stmt::ScopePop
            | Stmt::PrivateNames { .. }
            | Stmt::Unreachable => return None,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum ExprProvKind {
    Binary(BinOp),
    Compare(CmpOp),
    Unary(UnOp),
    Call,
    PropName(String),
    PropIndex,
    PropDyn,
    PrivateLoad(String),
    PrivateTest(String),
    SuperProp(Option<String>),
    DynamicImport,
    Delete,
    RegExp,
    ObjectLit,
    ArrayLit,
    Yield,
    Await,
    TemplateObject,
    Iter(IterOp),
    CreateGenerator,
    GeneratorDriver,
    AsyncDriver,
    AsyncGeneratorResolve,
    CopyDataProps,
    SetObjectWithProto,
    ArraySpread,
    RestObject,
    DefineGetterSetter,
    ModuleNamespace(u32),
    Fallback(&'static str),
    TypeAs,
    NonNull,
    SynthConditional,
    StaticNewArray,
    EtsAsync,
    SelfFunction,
    NewTarget,
    GlobalThis,
    Arguments,
    RestArgs,
}

impl ExprProvKind {
    pub(crate) fn of_expr(expr: &Expr) -> Option<Self> {
        Some(match expr {
            Expr::Binary { op, .. } => Self::Binary(*op),
            Expr::Compare { op, .. } => Self::Compare(*op),
            Expr::Unary { op, .. } => Self::Unary(*op),
            Expr::Call { .. } => Self::Call,
            Expr::PropName { name, .. } => Self::PropName(name.clone()),
            Expr::PropIndex { .. } => Self::PropIndex,
            Expr::PropDyn { .. } => Self::PropDyn,
            Expr::PrivateLoad { name, .. } => Self::PrivateLoad(name.clone()),
            Expr::PrivateTest { name, .. } => Self::PrivateTest(name.clone()),
            Expr::SuperProp { name, .. } => Self::SuperProp(name.clone()),
            Expr::DynamicImport { .. } => Self::DynamicImport,
            Expr::Delete { .. } => Self::Delete,
            Expr::RegExp { .. } => Self::RegExp,
            Expr::ObjectLit { .. } | Expr::ObjectBuild { .. } => Self::ObjectLit,
            Expr::ArrayLit { .. } | Expr::ArrayBuild { .. } => Self::ArrayLit,
            Expr::Yield { .. } => Self::Yield,
            Expr::Await { .. } => Self::Await,
            Expr::TemplateObject { .. } => Self::TemplateObject,
            Expr::Iter { op, .. } => Self::Iter(*op),
            Expr::CreateGenerator { .. } => Self::CreateGenerator,
            Expr::GeneratorDriver { .. } => Self::GeneratorDriver,
            Expr::AsyncDriver { .. } => Self::AsyncDriver,
            Expr::AsyncGeneratorResolve { .. } => Self::AsyncGeneratorResolve,
            Expr::CopyDataProps { .. } => Self::CopyDataProps,
            Expr::SetObjectWithProto { .. } => Self::SetObjectWithProto,
            Expr::ArraySpread { .. } => Self::ArraySpread,
            Expr::RestObject { .. } => Self::RestObject,
            Expr::DefineGetterSetter { .. } => Self::DefineGetterSetter,
            Expr::ModuleNamespace { index } => Self::ModuleNamespace(*index),
            Expr::Fallback { op, .. } => Self::Fallback(op),
            Expr::TypeAs { .. } => Self::TypeAs,
            Expr::NonNull { .. } => Self::NonNull,
            Expr::StaticNewArray { .. } => Self::StaticNewArray,
            Expr::EtsAsync { .. } => Self::EtsAsync,
            Expr::SelfFunction(_) => Self::SelfFunction,
            Expr::NewTarget => Self::NewTarget,
            Expr::GlobalThis => Self::GlobalThis,
            Expr::Arguments => Self::Arguments,
            Expr::RestArgs { .. } => Self::RestArgs,
            // Handled via dedicated exact maps (`Temp`, `Closure`, `Class`, `Ident`)
            // or Stage-B folded expression paths (`TaggedTemplate`, `Logical`,
            // `Conditional`, `OptionalChain`, `YieldStar`), or pure scalar
            // literals / markers (`Lit`, `SuperMarker`).
            Expr::Lit(_)
            | Expr::Ident(_)
            | Expr::Temp { .. }
            | Expr::Closure { .. }
            | Expr::Class { .. }
            | Expr::SuperMarker
            | Expr::YieldStar { .. }
            | Expr::TaggedTemplate { .. }
            | Expr::IterResultObj { .. }
            | Expr::Logical { .. }
            | Expr::Conditional { .. }
            | Expr::OptionalChain { .. } => return None,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum ProvSlotTag {
    Expr(ExprProvKind),
    Ident(String),
}

#[derive(Clone, Debug)]
pub(crate) enum TrackedProvItem {
    Expr(ExprProvKind, Option<TrackedOrigin>),
    Ident(String, Option<TrackedOrigin>),
}

impl TrackedProvItem {
    #[inline]
    #[allow(
        dead_code,
        reason = "helper retained for DAG clone-retagging tests and synthetic wrapper queries"
    )]
    pub(crate) fn as_folded(&self, folded_orig: Option<TrackedOrigin>) -> Self {
        match self {
            Self::Expr(k, _) => Self::Expr(k.clone(), folded_orig),
            Self::Ident(s, _) => Self::Ident(s.clone(), folded_orig),
        }
    }
}

impl ProvSlotTag {
    #[inline]
    pub(crate) fn into_tracked(self, orig: Option<TrackedOrigin>) -> TrackedProvItem {
        match self {
            Self::Expr(k) => TrackedProvItem::Expr(k, orig),
            Self::Ident(s) => TrackedProvItem::Ident(s, orig),
        }
    }
}

/// Compact `u32` handle into a [`ProvArena`] provenance DAG (`W4-B4`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct ProvNodeId(u32);

impl ProvNodeId {
    /// Sentinel representing zero tracked provenance items.
    pub(crate) const EMPTY: Self = Self(u32::MAX);

    #[inline]
    pub(crate) const fn is_empty(self) -> bool {
        self.0 == u32::MAX
    }

    #[inline]
    const fn index(self) -> usize {
        self.0 as usize
    }
}

#[derive(Clone, Debug)]
enum ProvDagNode {
    Leaf(TrackedProvItem),
    Parent1 {
        item: TrackedProvItem,
        child: ProvNodeId,
    },
    Parent2 {
        item: TrackedProvItem,
        left: ProvNodeId,
        right: ProvNodeId,
    },
    Concat2(ProvNodeId, ProvNodeId),
    List {
        item: Option<TrackedProvItem>,
        start: u32,
        end: u32,
    },
}

/// `O(1)` arena-backed provenance DAG avoiding per-step AST subtree re-walks
/// and child-vector copying during Stage-A expression recovery (`W4-B4`).
///
/// Flattening ([`Self::flatten_into`] / [`Self::for_each_reachable`]) runs once
/// per root expression using an explicit heap workstack and a per-traversal
/// generation stamp (`visited_gen[node] == cur_gen`) so even diamond-shared DAGs
/// visit every reachable node at most once (`O(|V_reachable| + |E_reachable|)`).
#[derive(Clone, Debug, Default)]
pub(crate) struct ProvArena {
    nodes: Vec<ProvDagNode>,
    edges: Vec<ProvNodeId>,
    visited_gen: Vec<u32>,
    cur_gen: u32,
}

impl ProvArena {
    /// Construct an empty [`ProvArena`].
    #[inline]
    #[must_use]
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Reset arena nodes and edge lists while retaining backing capacity.
    #[inline]
    pub(crate) fn reset(&mut self) {
        self.nodes.clear();
        self.edges.clear();
    }

    #[inline]
    fn alloc(&mut self, node: ProvDagNode) -> ProvNodeId {
        if self.nodes.len() >= (u32::MAX as usize) {
            return ProvNodeId::EMPTY;
        }
        let id = ProvNodeId(self.nodes.len() as u32);
        self.nodes.push(node);
        id
    }

    /// Allocate a single-item leaf node (`O(1)`).
    #[inline]
    pub(crate) fn leaf(&mut self, item: TrackedProvItem) -> ProvNodeId {
        self.alloc(ProvDagNode::Leaf(item))
    }

    /// Wrap one child [`ProvNodeId`] under `item` in pre-order (`O(1)`).
    #[inline]
    pub(crate) fn parent1(&mut self, item: TrackedProvItem, child: ProvNodeId) -> ProvNodeId {
        if child.is_empty() {
            self.leaf(item)
        } else {
            self.alloc(ProvDagNode::Parent1 { item, child })
        }
    }

    /// Wrap two child [`ProvNodeId`]s under `item` in pre-order (`O(1)`).
    #[inline]
    pub(crate) fn parent2(
        &mut self,
        item: TrackedProvItem,
        left: ProvNodeId,
        right: ProvNodeId,
    ) -> ProvNodeId {
        match (left.is_empty(), right.is_empty()) {
            (true, true) => self.leaf(item),
            (false, true) => self.parent1(item, left),
            (true, false) => self.parent1(item, right),
            (false, false) => self.alloc(ProvDagNode::Parent2 { item, left, right }),
        }
    }

    /// Concatenate `left` then `right` without a parent item (`O(1)`).
    #[inline]
    pub(crate) fn concat2(&mut self, left: ProvNodeId, right: ProvNodeId) -> ProvNodeId {
        match (left.is_empty(), right.is_empty()) {
            (true, _) => right,
            (_, true) => left,
            (false, false) => self.alloc(ProvDagNode::Concat2(left, right)),
        }
    }

    /// Combine an optional parent `item` with an ordered slice of `children`
    /// (`O(children.len())`, zero child-subtree traversal).
    pub(crate) fn list(
        &mut self,
        item: Option<TrackedProvItem>,
        children: &[ProvNodeId],
    ) -> ProvNodeId {
        let mut c0 = ProvNodeId::EMPTY;
        let mut c1 = ProvNodeId::EMPTY;
        let mut non_empty = 0usize;
        for &ch in children {
            if !ch.is_empty() {
                if non_empty == 0 {
                    c0 = ch;
                } else if non_empty == 1 {
                    c1 = ch;
                }
                non_empty += 1;
            }
        }
        match non_empty {
            0 => match item {
                Some(it) => self.leaf(it),
                None => ProvNodeId::EMPTY,
            },
            1 => match item {
                Some(it) => self.parent1(it, c0),
                None => c0,
            },
            2 => match item {
                Some(it) => self.parent2(it, c0, c1),
                None => self.concat2(c0, c1),
            },
            _ => {
                let Some(end_usize) = self.edges.len().checked_add(non_empty) else {
                    return ProvNodeId::EMPTY;
                };
                if end_usize > (u32::MAX as usize) {
                    return ProvNodeId::EMPTY;
                }
                let start = self.edges.len() as u32;
                self.edges.reserve(non_empty);
                for &ch in children {
                    if !ch.is_empty() {
                        self.edges.push(ch);
                    }
                }
                let end = self.edges.len() as u32;
                self.alloc(ProvDagNode::List { item, start, end })
            }
        }
    }

    /// Build a [`ProvNodeId`] from a newly constructed leaf `Expr` (with zero
    /// inlined SSA subtrees).
    pub(crate) fn push_leaf_expr(
        &mut self,
        root: &Expr,
        step_origin: Option<TrackedOrigin>,
    ) -> ProvNodeId {
        let slots = collect_expr_prov_slots(root);
        if slots.is_empty() {
            return ProvNodeId::EMPTY;
        }
        let root_orig = if matches!(root, Expr::ObjectBuild { .. } | Expr::ArrayBuild { .. }) {
            step_origin.map(TrackedOrigin::as_folded)
        } else {
            step_origin
        };
        if slots.len() == 1 {
            let Some(only) = slots.into_iter().next() else {
                return ProvNodeId::EMPTY;
            };
            return self.leaf(only.into_tracked(root_orig));
        }
        let sub_orig = step_origin.map(TrackedOrigin::as_folded);
        let mut child_ids = Vec::with_capacity(slots.len());
        for (i, slot) in slots.into_iter().enumerate() {
            let orig = if i == 0 { root_orig } else { sub_orig };
            child_ids.push(self.leaf(slot.into_tracked(orig)));
        }
        self.list(None, &child_ids)
    }

    /// Build a [`ProvNodeId`] cloning every slot of a small leaf `Expr` tagged
    /// uniformly with `folded_orig` (used only when a synthetic multi-ref
    /// template duplicates an `O(1)` leaf operand in the AST).
    pub(crate) fn push_leaf_expr_all_folded(
        &mut self,
        root: &Expr,
        folded_orig: Option<TrackedOrigin>,
    ) -> ProvNodeId {
        let slots = collect_expr_prov_slots(root);
        if slots.is_empty() {
            return ProvNodeId::EMPTY;
        }
        let mut child_ids = Vec::with_capacity(slots.len());
        for slot in slots {
            child_ids.push(self.leaf(slot.into_tracked(folded_orig)));
        }
        self.list(None, &child_ids)
    }

    /// Build a [`ProvNodeId`] from a bounded shallow wrapper `template` whose
    /// operand slots are marked by `Expr::Temp { value: ValueId::new(idx), .. }`,
    /// splicing `children[idx]` in `O(1)` without descending into child ASTs.
    pub(crate) fn push_shallow_template(
        &mut self,
        template: &Expr,
        step_origin: Option<TrackedOrigin>,
        children: &[ProvNodeId],
        duplicate_fallbacks: &[ProvNodeId],
    ) -> ProvNodeId {
        let folded = step_origin.map(TrackedOrigin::as_folded);
        let mut used = vec![false; children.len()];
        let mut seq: Vec<ProvNodeId> = Vec::new();
        let mut is_first_slot = true;
        let mut stack = vec![template];
        while let Some(cur) = stack.pop() {
            if let Expr::Temp { value, .. } = cur {
                let ci = value.index();
                if ci < children.len() {
                    if !used[ci] {
                        used[ci] = true;
                        let ch = children[ci];
                        if !ch.is_empty() {
                            is_first_slot = false;
                            seq.push(ch);
                        }
                    } else if let Some(&dup) = duplicate_fallbacks.get(ci)
                        && !dup.is_empty()
                    {
                        is_first_slot = false;
                        seq.push(dup);
                    }
                }
                continue;
            }
            if let Expr::Ident(name) = cur {
                let orig = if is_first_slot {
                    is_first_slot = false;
                    step_origin
                } else {
                    folded
                };
                seq.push(self.leaf(TrackedProvItem::Ident(name.clone(), orig)));
                continue;
            }
            if let Some(kind) = ExprProvKind::of_expr(cur).or_else(|| {
                matches!(cur, Expr::Conditional { .. }).then_some(ExprProvKind::SynthConditional)
            }) {
                let orig = if is_first_slot {
                    is_first_slot = false;
                    step_origin
                } else {
                    folded
                };
                seq.push(self.leaf(TrackedProvItem::Expr(kind, orig)));
            }
            match cur {
                Expr::Closure { .. } => {}
                Expr::Class { heritage, .. } => {
                    if let Some(h) = heritage
                        && !matches!(h.as_ref(), Expr::Lit(crate::expr::Lit::Hole))
                    {
                        stack.push(h);
                    }
                }
                Expr::AsyncGeneratorResolve { value, .. } => {
                    stack.push(value);
                }
                _ => {
                    let chs = crate::folds::expr_children(cur);
                    for ch in chs.into_iter().rev() {
                        stack.push(ch);
                    }
                }
            }
        }
        self.list(None, &seq)
    }

    /// Cloning-retag every reachable item of `node` with `folded_orig` into a
    /// fresh distinct [`ProvNodeId`] chain (`O(|V_reachable|)`).
    #[allow(
        dead_code,
        reason = "helper retained for DAG clone-retagging tests and synthetic wrapper queries"
    )]
    pub(crate) fn clone_retagged_folded(
        &mut self,
        node: ProvNodeId,
        folded_orig: Option<TrackedOrigin>,
    ) -> ProvNodeId {
        let mut cloned = Vec::new();
        self.for_each_reachable(node, |it| {
            cloned.push(it.as_folded(folded_orig));
        });
        if cloned.is_empty() {
            return ProvNodeId::EMPTY;
        }
        let mut ids = Vec::with_capacity(cloned.len());
        for it in cloned {
            ids.push(self.leaf(it));
        }
        self.list(None, &ids)
    }

    /// Iteratively visit every reachable [`TrackedProvItem`] from `root` in
    /// deterministic left-to-right pre-order (`N20`), stamping each visited
    /// [`ProvNodeId`] with `cur_gen` so shared DAG nodes in diamond graphs are
    /// visited at most once (`O(|V_reachable| + |E_reachable|)`).
    pub(crate) fn for_each_reachable(
        &mut self,
        root: ProvNodeId,
        mut on_item: impl FnMut(&TrackedProvItem),
    ) {
        if root.is_empty() {
            return;
        }
        self.cur_gen = self.cur_gen.wrapping_add(1);
        if self.cur_gen == 0 {
            self.visited_gen.fill(0);
            self.cur_gen = 1;
        }
        if self.visited_gen.len() < self.nodes.len() {
            self.visited_gen.resize(self.nodes.len(), 0);
        }
        let cur_gen = self.cur_gen;
        let mut stack: Vec<ProvNodeId> = vec![root];
        while let Some(nid) = stack.pop() {
            if nid.is_empty() {
                continue;
            }
            let idx = nid.index();
            if idx >= self.nodes.len() || self.visited_gen[idx] == cur_gen {
                continue;
            }
            self.visited_gen[idx] = cur_gen;
            match &self.nodes[idx] {
                ProvDagNode::Leaf(item) => on_item(item),
                ProvDagNode::Parent1 { item, child } => {
                    on_item(item);
                    if !child.is_empty() {
                        stack.push(*child);
                    }
                }
                ProvDagNode::Parent2 { item, left, right } => {
                    on_item(item);
                    if !right.is_empty() {
                        stack.push(*right);
                    }
                    if !left.is_empty() {
                        stack.push(*left);
                    }
                }
                ProvDagNode::Concat2(left, right) => {
                    if !right.is_empty() {
                        stack.push(*right);
                    }
                    if !left.is_empty() {
                        stack.push(*left);
                    }
                }
                ProvDagNode::List { item, start, end } => {
                    if let Some(it) = item {
                        on_item(it);
                    }
                    let s = (*start as usize).min(self.edges.len());
                    let e = (*end as usize).clamp(s, self.edges.len());
                    for &ch in self.edges[s..e].iter().rev() {
                        if !ch.is_empty() {
                            stack.push(ch);
                        }
                    }
                }
            }
        }
    }

    /// Materialize all reachable [`TrackedProvItem`]s of `root` directly into
    /// `bp` in a single `O(|V_reachable| + |E_reachable|)` iterative pass.
    pub(crate) fn flatten_into(&mut self, root: ProvNodeId, bp: &mut BlockProvenance) {
        self.for_each_reachable(root, |item| match item {
            TrackedProvItem::Expr(k, orig) => bp.exprs.push((k.clone(), *orig)),
            TrackedProvItem::Ident(s, orig) => bp.ident_exprs.push((s.clone(), *orig)),
        });
    }
}

/// Collect pre-order [`ProvSlotTag`]s of `root` in exact Stage-C `Emitter`
/// traversal order without walking into `Expr::Closure` / `Expr::Class`
/// definitions (whose bodies are separate [`FuncId`]s).
pub(crate) fn collect_expr_prov_slots(root: &Expr) -> Vec<ProvSlotTag> {
    let mut out = Vec::new();
    let mut stack = vec![root];
    while let Some(cur) = stack.pop() {
        if let Expr::Ident(name) = cur {
            out.push(ProvSlotTag::Ident(name.clone()));
            continue;
        }
        if let Some(kind) = ExprProvKind::of_expr(cur).or_else(|| {
            matches!(cur, Expr::Conditional { .. }).then_some(ExprProvKind::SynthConditional)
        }) {
            out.push(ProvSlotTag::Expr(kind));
        }
        match cur {
            // `Emitter` prints inline function/class bodies via separate
            // `FuncId` cursors and drops `Closure::captures` and unused
            // `AsyncGeneratorResolve` operands (`genobj`, `done`).
            Expr::Closure { .. } => {}
            Expr::Class { heritage, .. } => {
                if let Some(h) = heritage
                    && !matches!(h.as_ref(), Expr::Lit(crate::expr::Lit::Hole))
                {
                    stack.push(h);
                }
            }
            Expr::AsyncGeneratorResolve { value, .. } => {
                stack.push(value);
            }
            _ => {
                let children = crate::folds::expr_children(cur);
                for ch in children.into_iter().rev() {
                    stack.push(ch);
                }
            }
        }
    }
    out
}

/// Whether `expr` was produced (or contains a root rewritten) by a
/// multi-instruction Stage-B desugaring fold.
#[must_use]
pub(crate) fn expr_is_stage_b_folded(expr: &Expr, fold_stats: &FoldStats) -> bool {
    match expr {
        Expr::ObjectBuild { .. }
        | Expr::ArrayBuild { .. }
        | Expr::TaggedTemplate { .. }
        | Expr::Logical { .. }
        | Expr::Conditional { .. }
        | Expr::OptionalChain { .. }
        | Expr::YieldStar { .. } => true,
        Expr::TypeAs { expr: inner, .. } if matches!(inner.as_ref(), Expr::ArrayBuild { .. }) => {
            true
        }
        Expr::Yield { .. } => fold_stats.gen_driver_sites > 0 || fold_stats.agen_yields > 0,
        Expr::Await { .. } => {
            fold_stats.async_machine_sites > 0
                || fold_stats.agen_awaits > 0
                || fold_stats.async_driver > 0
        }
        _ => false,
    }
}

#[derive(Clone, Debug, Default)]
pub(crate) struct StaticSyncedProvQueues {
    pub(crate) stmts: HashMap<StmtProvKind, VecDeque<Option<TrackedOrigin>>>,
    pub(crate) exprs: HashMap<ExprProvKind, VecDeque<Option<TrackedOrigin>>>,
    pub(crate) ident_exprs: HashMap<String, VecDeque<Option<TrackedOrigin>>>,
    pub(crate) closures: HashMap<FuncId, VecDeque<Option<TrackedOrigin>>>,
    pub(crate) short_circuit_exprs: VecDeque<Option<TrackedOrigin>>,
    pub(crate) lex_stores: HashMap<String, VecDeque<Option<InstId>>>,
    pub(crate) global_stores: HashMap<String, VecDeque<Option<InstId>>>,
    pub(crate) phi_targets_extra: HashMap<String, InstId>,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct BlockProvenance {
    pub(crate) stmts: Vec<(StmtProvKind, TrackedOrigin)>,
    pub(crate) exprs: Vec<(ExprProvKind, Option<TrackedOrigin>)>,
    pub(crate) ident_exprs: Vec<(String, Option<TrackedOrigin>)>,
    pub(crate) closures: Vec<(FuncId, TrackedOrigin)>,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct ClosureSlotRef {
    pub(crate) block: Option<BlockId>,
    pub(crate) index: usize,
}

/// Per-function flat instruction provenance table recorded in Stage A and
/// linearized along Stage B's block emission order (`#148`).
#[derive(Clone, Debug)]
pub(crate) struct FuncProvenance {
    pub(crate) func: FuncId,
    pub(crate) prov_arena: ProvArena,
    pub(crate) val_origins: HashMap<ValueId, TrackedOrigin>,
    pub(crate) phi_targets: HashMap<String, InstId>,
    pub(crate) unscoped_closures: Vec<(FuncId, TrackedOrigin)>,
    pub(crate) closure_inst_slots: HashMap<(FuncId, InstId), VecDeque<ClosureSlotRef>>,
    pub(crate) class_origins: HashMap<FuncId, TrackedOrigin>,
    pub(crate) per_block: HashMap<BlockId, BlockProvenance>,
    pub(crate) block_order: Vec<BlockId>,
    pub(crate) iter_insts: Vec<InstId>,
    pub(crate) prop_iter_insts: Vec<InstId>,
    pub(crate) rest_obj_insts: Vec<InstId>,
    pub(crate) lex_store_insts: HashMap<String, Vec<InstId>>,
    pub(crate) global_store_insts: HashMap<String, Vec<InstId>>,
    pub(crate) linearized_blocks: Option<Vec<BlockId>>,
    pub(crate) fold_stats: FoldStats,
    pub(crate) static_coro_folded: bool,
    pub(crate) yield_star_modes: VecDeque<crate::folds::YieldStarProvMode>,
    pub(crate) for_of_iter_vals: VecDeque<Option<ValueId>>,
    pub(crate) has_for_of_prov_queue: bool,
    pub(crate) hbc_legacy_gen_folded: bool,
    pub(crate) hbc_folded_yield_resumes: BTreeSet<ValueId>,
    pub(crate) hbc_plain_yield_vals: VecDeque<(Option<ValueId>, bool)>,
    pub(crate) hbc_expr_stmt_yield_vals: VecDeque<Option<ValueId>>,
    pub(crate) static_synced_queues: Option<StaticSyncedProvQueues>,
}

impl FuncProvenance {
    #[must_use]
    pub(crate) fn new(func: FuncId) -> Self {
        Self {
            func,
            prov_arena: ProvArena::new(),
            val_origins: HashMap::new(),
            phi_targets: HashMap::new(),
            unscoped_closures: Vec::new(),
            closure_inst_slots: HashMap::new(),
            class_origins: HashMap::new(),
            per_block: HashMap::new(),
            block_order: Vec::new(),
            iter_insts: Vec::new(),
            prop_iter_insts: Vec::new(),
            rest_obj_insts: Vec::new(),
            lex_store_insts: HashMap::new(),
            global_store_insts: HashMap::new(),
            linearized_blocks: None,
            fold_stats: FoldStats::default(),
            static_coro_folded: false,
            yield_star_modes: VecDeque::new(),
            for_of_iter_vals: VecDeque::new(),
            has_for_of_prov_queue: false,
            hbc_legacy_gen_folded: false,
            hbc_folded_yield_resumes: BTreeSet::new(),
            hbc_plain_yield_vals: VecDeque::new(),
            hbc_expr_stmt_yield_vals: VecDeque::new(),
            static_synced_queues: None,
        }
    }

    pub(crate) fn set_linearized_order(&mut self, emitted_blocks: Vec<BlockId>, folds: &FoldStats) {
        self.linearized_blocks = Some(emitted_blocks);
        self.fold_stats = folds.clone();
    }

    pub(crate) fn set_coro_fold_meta(&mut self, meta: &crate::folds::CoroFoldMeta) {
        self.yield_star_modes = meta.yield_star_modes.clone();
        self.for_of_iter_vals = meta.for_of_iter_vals.clone();
        self.has_for_of_prov_queue = meta.has_for_of_prov_queue;
        self.hbc_legacy_gen_folded = meta.hbc_legacy_gen_folded;
        self.hbc_folded_yield_resumes = meta.hbc_folded_yield_resumes.clone();
        self.hbc_plain_yield_vals = meta.hbc_plain_yield_vals.clone();
        self.hbc_expr_stmt_yield_vals = meta.hbc_expr_stmt_yield_vals.clone();
    }

    pub(crate) fn record_closure_origin(
        &mut self,
        blk: Option<BlockId>,
        body: FuncId,
        orig: TrackedOrigin,
    ) {
        let slot_idx = if let Some(b) = blk {
            let closures = &mut self.per_block.entry(b).or_default().closures;
            let idx = closures.len();
            closures.push((body, orig));
            idx
        } else {
            let idx = self.unscoped_closures.len();
            self.unscoped_closures.push((body, orig));
            idx
        };
        self.closure_inst_slots
            .entry((body, orig.inst))
            .or_default()
            .push_back(ClosureSlotRef {
                block: blk,
                index: slot_idx,
            });
    }

    pub(crate) fn upgrade_closure_origin(
        &mut self,
        blk: Option<BlockId>,
        body: FuncId,
        from_inst: InstId,
        new_orig: TrackedOrigin,
    ) {
        let popped_slot = if let Some(q) = self.closure_inst_slots.get_mut(&(body, from_inst)) {
            let res = q.pop_front();
            if q.is_empty() {
                self.closure_inst_slots.remove(&(body, from_inst));
            }
            res
        } else {
            None
        };
        if let Some(slot_ref) = popped_slot {
            let slot_opt = match slot_ref.block {
                Some(b) => self
                    .per_block
                    .get_mut(&b)
                    .and_then(|bp| bp.closures.get_mut(slot_ref.index)),
                None => self.unscoped_closures.get_mut(slot_ref.index),
            };
            if let Some((f, o)) = slot_opt
                && *f == body
                && o.inst == from_inst
            {
                *o = new_orig;
                self.closure_inst_slots
                    .entry((body, new_orig.inst))
                    .or_default()
                    .push_back(slot_ref);
                return;
            }
        }
        self.record_closure_origin(blk, body, new_orig);
    }

    #[must_use]
    pub(crate) fn cursor(&self) -> FuncAnchorCursor {
        let mut phi_targets = self.phi_targets.clone();
        let (
            stmts,
            mut exprs,
            ident_exprs,
            closure_origins,
            synced_sc_exprs,
            lex_stores,
            global_stores,
        ) = if let Some(synced) = &self.static_synced_queues {
            for (k, v) in &synced.phi_targets_extra {
                phi_targets.entry(k.clone()).or_insert(*v);
            }
            (
                synced.stmts.clone(),
                synced.exprs.clone(),
                synced.ident_exprs.clone(),
                synced.closures.clone(),
                Some(synced.short_circuit_exprs.clone()),
                synced.lex_stores.clone(),
                synced.global_stores.clone(),
            )
        } else {
            let mut stmts: HashMap<StmtProvKind, VecDeque<Option<TrackedOrigin>>> = HashMap::new();
            let mut exprs: HashMap<ExprProvKind, VecDeque<Option<TrackedOrigin>>> = HashMap::new();
            let mut ident_exprs: HashMap<String, VecDeque<Option<TrackedOrigin>>> = HashMap::new();
            let mut closure_origins: HashMap<FuncId, VecDeque<Option<TrackedOrigin>>> =
                HashMap::new();

            let mut push_block = |bid: BlockId| {
                if let Some(bp) = self.per_block.get(&bid) {
                    for (kind, orig) in &bp.stmts {
                        stmts
                            .entry(kind.clone())
                            .or_default()
                            .push_back(Some(*orig));
                    }
                    for (kind, orig) in &bp.exprs {
                        exprs.entry(kind.clone()).or_default().push_back(*orig);
                    }
                    for (name, orig) in &bp.ident_exprs {
                        ident_exprs
                            .entry(name.clone())
                            .or_default()
                            .push_back(*orig);
                    }
                    for (fid, orig) in &bp.closures {
                        closure_origins
                            .entry(*fid)
                            .or_default()
                            .push_back(Some(*orig));
                    }
                }
            };

            if let Some(emitted) = &self.linearized_blocks {
                for &bid in emitted {
                    push_block(bid);
                }
            } else {
                for &bid in &self.block_order {
                    push_block(bid);
                }
            }
            for (fid, orig) in &self.unscoped_closures {
                closure_origins
                    .entry(*fid)
                    .or_default()
                    .push_back(Some(*orig));
            }

            let lex_stores = self
                .lex_store_insts
                .iter()
                .map(|(k, v)| (k.clone(), v.iter().copied().map(Some).collect()))
                .collect();
            let global_stores = self
                .global_store_insts
                .iter()
                .map(|(k, v)| (k.clone(), v.iter().copied().map(Some).collect()))
                .collect();
            (
                stmts,
                exprs,
                ident_exprs,
                closure_origins,
                None,
                lex_stores,
                global_stores,
            )
        };

        let entry_yields = self.fold_stats.gen_driver_entry + self.fold_stats.agen_entry;
        if self.static_synced_queues.is_none()
            && !self.hbc_legacy_gen_folded
            && entry_yields > 0
            && let Some(yq) = exprs.get_mut(&ExprProvKind::Yield)
        {
            for _ in 0..entry_yields {
                let _ = yq.pop_front();
            }
        }

        let mut iter_inst_slots: Vec<Option<InstId>> = Vec::with_capacity(self.iter_insts.len());
        let mut iter_inst_index: HashMap<InstId, VecDeque<usize>> =
            HashMap::with_capacity(self.iter_insts.len());
        for (slot, &iid) in self.iter_insts.iter().enumerate() {
            iter_inst_slots.push(Some(iid));
            iter_inst_index.entry(iid).or_default().push_back(slot);
        }

        FuncAnchorCursor {
            func: self.func,
            val_origins: self.val_origins.clone(),
            phi_targets,
            closure_origins,
            class_origins: self.class_origins.clone(),
            stmts,
            exprs,
            ident_exprs,
            synced_sc_exprs,
            subst_assign_origins: HashMap::new(),
            temp_expr_queue: None,
            iter_inst_slots,
            iter_inst_cursor: 0,
            iter_inst_index,
            prop_iter_insts: self.prop_iter_insts.iter().copied().collect(),
            rest_obj_insts: self.rest_obj_insts.iter().copied().collect(),
            lex_stores,
            global_stores,
            fold_stats: self.fold_stats.clone(),
            static_coro_folded: self.static_coro_folded,
            yield_star_modes: self.yield_star_modes.clone(),
            for_of_iter_vals: self.for_of_iter_vals.clone(),
            has_for_of_prov_queue: self.has_for_of_prov_queue,
            hbc_legacy_gen_folded: self.hbc_legacy_gen_folded,
            hbc_folded_yield_resumes: self.hbc_folded_yield_resumes.clone(),
            hbc_plain_yield_vals: self.hbc_plain_yield_vals.clone(),
            hbc_expr_stmt_yield_vals: self.hbc_expr_stmt_yield_vals.clone(),
        }
    }
}

/// Action applied to each leading `Leaf` during [`FuncAnchorCursor::filter_and_extract_prefix_leaves`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PrefixLeafAction {
    /// Retain the leaf's provenance entries in place on the parent cursor.
    Keep,
    /// Consume and discard all provenance entries belonging to the leaf.
    Drop,
    /// Consume the store wrapper/receiver and extract a standalone sub-cursor for the store's RHS `Expr`.
    ExtractStoreRhs,
}

/// Active per-function cursor consumed during Stage-C emission when
/// [`crate::EmitOptions::capture_anchors`] is `true`.
#[derive(Clone, Debug)]
pub(crate) struct FuncAnchorCursor {
    pub(crate) func: FuncId,
    val_origins: HashMap<ValueId, TrackedOrigin>,
    phi_targets: HashMap<String, InstId>,
    closure_origins: HashMap<FuncId, VecDeque<Option<TrackedOrigin>>>,
    class_origins: HashMap<FuncId, TrackedOrigin>,
    stmts: HashMap<StmtProvKind, VecDeque<Option<TrackedOrigin>>>,
    exprs: HashMap<ExprProvKind, VecDeque<Option<TrackedOrigin>>>,
    ident_exprs: HashMap<String, VecDeque<Option<TrackedOrigin>>>,
    synced_sc_exprs: Option<VecDeque<Option<TrackedOrigin>>>,
    subst_assign_origins: HashMap<String, VecDeque<Option<TrackedOrigin>>>,
    temp_expr_queue: Option<VecDeque<Option<TrackedOrigin>>>,
    iter_inst_slots: Vec<Option<InstId>>,
    iter_inst_cursor: usize,
    iter_inst_index: HashMap<InstId, VecDeque<usize>>,
    prop_iter_insts: VecDeque<InstId>,
    rest_obj_insts: VecDeque<InstId>,
    lex_stores: HashMap<String, VecDeque<Option<InstId>>>,
    global_stores: HashMap<String, VecDeque<Option<InstId>>>,
    pub(crate) fold_stats: FoldStats,
    pub(crate) static_coro_folded: bool,
    yield_star_modes: VecDeque<crate::folds::YieldStarProvMode>,
    for_of_iter_vals: VecDeque<Option<ValueId>>,
    has_for_of_prov_queue: bool,
    hbc_legacy_gen_folded: bool,
    hbc_folded_yield_resumes: BTreeSet<ValueId>,
    hbc_plain_yield_vals: VecDeque<(Option<ValueId>, bool)>,
    hbc_expr_stmt_yield_vals: VecDeque<Option<ValueId>>,
}

enum SavedProvPop {
    Stmt(StmtProvKind, Option<TrackedOrigin>),
    Expr(ExprProvKind, Option<TrackedOrigin>),
    Ident(String, Option<TrackedOrigin>),
    Closure(FuncId, Option<TrackedOrigin>),
    SyncedScExpr(Option<TrackedOrigin>),
    SubstAssign(String, Option<TrackedOrigin>),
    TempExpr(Option<TrackedOrigin>),
    LexStore(String, Option<InstId>),
    GlobalStore(String, Option<InstId>),
    RestObj(InstId),
    IterIndexPop {
        iid: InstId,
        slot: usize,
        took_slot: bool,
    },
    IterNextPop {
        prev_cursor: usize,
        slot: usize,
        iid: InstId,
        popped_idx: Option<usize>,
    },
    IterCursorOnly {
        prev_cursor: usize,
    },
    YieldStarMode(crate::folds::YieldStarProvMode),
    HbcPlainYield((Option<ValueId>, bool)),
    HbcExprStmtYield(Option<ValueId>),
}

impl FuncAnchorCursor {
    fn pop_stmt_q(
        &mut self,
        kind: StmtProvKind,
        log: Option<&mut Vec<SavedProvPop>>,
    ) -> Option<TrackedOrigin> {
        let entry = self.stmts.get_mut(&kind)?.pop_front()?;
        if let Some(l) = log {
            l.push(SavedProvPop::Stmt(kind, entry));
        }
        entry
    }

    fn pop_expr_q(
        &mut self,
        kind: ExprProvKind,
        log: Option<&mut Vec<SavedProvPop>>,
    ) -> Option<TrackedOrigin> {
        let entry = self.exprs.get_mut(&kind)?.pop_front()?;
        if let Some(l) = log {
            l.push(SavedProvPop::Expr(kind, entry));
        }
        entry
    }

    fn pop_ident_q(
        &mut self,
        name: &str,
        log: Option<&mut Vec<SavedProvPop>>,
    ) -> Option<TrackedOrigin> {
        let entry = self.ident_exprs.get_mut(name)?.pop_front()?;
        if let Some(l) = log {
            l.push(SavedProvPop::Ident(name.to_string(), entry));
        }
        entry
    }

    fn pop_closure_q(
        &mut self,
        body: FuncId,
        log: Option<&mut Vec<SavedProvPop>>,
    ) -> Option<TrackedOrigin> {
        let entry = self.closure_origins.get_mut(&body)?.pop_front()?;
        if let Some(l) = log {
            l.push(SavedProvPop::Closure(body, entry));
        }
        entry
    }

    fn pop_synced_sc_expr_q(
        &mut self,
        log: Option<&mut Vec<SavedProvPop>>,
    ) -> Option<TrackedOrigin> {
        let entry = self.synced_sc_exprs.as_mut()?.pop_front()?;
        if let Some(l) = log {
            l.push(SavedProvPop::SyncedScExpr(entry));
        }
        entry
    }

    fn pop_lex_store_slot(
        &mut self,
        clean: &str,
        log: Option<&mut Vec<SavedProvPop>>,
    ) -> Option<Option<InstId>> {
        let entry = self.lex_stores.get_mut(clean)?.pop_front()?;
        if let Some(l) = log {
            l.push(SavedProvPop::LexStore(clean.to_string(), entry));
        }
        Some(entry)
    }

    fn pop_global_store_slot(
        &mut self,
        name: &str,
        log: Option<&mut Vec<SavedProvPop>>,
    ) -> Option<Option<InstId>> {
        let entry = self.global_stores.get_mut(name)?.pop_front()?;
        if let Some(l) = log {
            l.push(SavedProvPop::GlobalStore(name.to_string(), entry));
        }
        Some(entry)
    }

    fn restore_saved_pop(&mut self, entry: SavedProvPop) {
        match entry {
            SavedProvPop::Stmt(kind, orig) => {
                self.stmts.entry(kind).or_default().push_front(orig);
            }
            SavedProvPop::Expr(kind, orig) => {
                self.exprs.entry(kind).or_default().push_front(orig);
            }
            SavedProvPop::Ident(name, orig) => {
                self.ident_exprs.entry(name).or_default().push_front(orig);
            }
            SavedProvPop::Closure(body, orig) => {
                self.closure_origins
                    .entry(body)
                    .or_default()
                    .push_front(orig);
            }
            SavedProvPop::SyncedScExpr(orig) => {
                if let Some(q) = self.synced_sc_exprs.as_mut() {
                    q.push_front(orig);
                }
            }
            SavedProvPop::SubstAssign(target, orig) => {
                self.subst_assign_origins
                    .entry(target)
                    .or_default()
                    .push_front(orig);
            }
            SavedProvPop::TempExpr(orig) => {
                if let Some(q) = self.temp_expr_queue.as_mut() {
                    q.push_front(orig);
                }
            }
            SavedProvPop::LexStore(clean, iid) => {
                self.lex_stores.entry(clean).or_default().push_front(iid);
            }
            SavedProvPop::GlobalStore(name, iid) => {
                self.global_stores.entry(name).or_default().push_front(iid);
            }
            SavedProvPop::RestObj(iid) => {
                self.rest_obj_insts.push_front(iid);
            }
            SavedProvPop::IterIndexPop {
                iid,
                slot,
                took_slot,
            } => {
                if took_slot && let Some(cell) = self.iter_inst_slots.get_mut(slot) {
                    *cell = Some(iid);
                }
                self.iter_inst_index
                    .entry(iid)
                    .or_default()
                    .push_front(slot);
            }
            SavedProvPop::IterNextPop {
                prev_cursor,
                slot,
                iid,
                popped_idx,
            } => {
                if let Some(cell) = self.iter_inst_slots.get_mut(slot) {
                    *cell = Some(iid);
                }
                if let Some(pidx) = popped_idx {
                    self.iter_inst_index
                        .entry(iid)
                        .or_default()
                        .push_front(pidx);
                }
                self.iter_inst_cursor = prev_cursor;
            }
            SavedProvPop::IterCursorOnly { prev_cursor } => {
                self.iter_inst_cursor = prev_cursor;
            }
            SavedProvPop::YieldStarMode(mode) => {
                self.yield_star_modes.push_front(mode);
            }
            SavedProvPop::HbcPlainYield(item) => {
                self.hbc_plain_yield_vals.push_front(item);
            }
            SavedProvPop::HbcExprStmtYield(item) => {
                self.hbc_expr_stmt_yield_vals.push_front(item);
            }
        }
    }

    pub(crate) fn resolve_stmt(&mut self, stmt: &Stmt) -> Option<TrackedOrigin> {
        self.resolve_stmt_inner(stmt, None)
    }

    fn resolve_stmt_inner(
        &mut self,
        stmt: &Stmt,
        mut log: Option<&mut Vec<SavedProvPop>>,
    ) -> Option<TrackedOrigin> {
        match stmt {
            Stmt::Declare {
                value_id, value, ..
            } => {
                let mut orig = *self.val_origins.get(value_id)?;
                if self.hbc_legacy_gen_folded && matches!(value, Expr::Yield { .. }) {
                    if self.hbc_folded_yield_resumes.contains(value_id) {
                        orig = orig.as_folded();
                    }
                    return Some(orig);
                }
                if expr_is_stage_b_folded(value, &self.fold_stats)
                    || (self.static_coro_folded
                        && matches!(
                            value,
                            Expr::Await { .. } | Expr::Yield { .. } | Expr::YieldStar { .. }
                        ))
                {
                    orig = orig.as_folded();
                }
                Some(orig)
            }
            Stmt::PhiDecl { value_id, .. } => self
                .val_origins
                .get(value_id)
                .copied()
                .map(TrackedOrigin::as_folded),
            Stmt::PhiAssign { target, .. } => self
                .phi_targets
                .get(target)
                .copied()
                .map(TrackedOrigin::folded),
            Stmt::Return(_) => {
                let mut orig = self.pop_stmt_q(StmtProvKind::Return, log)?;
                if self.fold_stats.async_driver > 0
                    || self.fold_stats.agen_returns > 0
                    || self.static_coro_folded
                {
                    orig = orig.as_folded();
                }
                Some(orig)
            }
            Stmt::Throw(_) => {
                let mut orig = self.pop_stmt_q(StmtProvKind::Throw, log)?;
                if self.fold_stats.async_driver > 0 || self.static_coro_folded {
                    orig = orig.as_folded();
                }
                Some(orig)
            }
            Stmt::Expr(e) => {
                if self.hbc_legacy_gen_folded
                    && matches!(e, Expr::Yield { .. })
                    && let Some(popped) = self.hbc_expr_stmt_yield_vals.pop_front()
                {
                    if let Some(l) = log.as_deref_mut() {
                        l.push(SavedProvPop::HbcExprStmtYield(popped));
                    }
                    if let Some(vid) = popped
                        && let Some(&orig) = self.val_origins.get(&vid)
                    {
                        return Some(orig.as_folded());
                    }
                }
                if let Some(mut orig) = self.pop_stmt_q(StmtProvKind::Expr, log) {
                    if expr_is_stage_b_folded(e, &self.fold_stats) {
                        orig = orig.as_folded();
                    }
                    return Some(orig);
                }
                None
            }
            other => {
                let kind = StmtProvKind::of_stmt(other)?;
                if let Stmt::LexStore { name, .. } = other {
                    let _ = self
                        .pop_lex_store_slot(&crate::legalize::sanitize(name), log.as_deref_mut());
                }
                if let Stmt::GlobalStore { name, .. } = other {
                    let _ = self.pop_global_store_slot(name, log.as_deref_mut());
                }
                self.pop_stmt_q(kind, log)
            }
        }
    }

    pub(crate) fn pop_cond_branch(&mut self, folded: bool) -> Option<TrackedOrigin> {
        self.pop_cond_branch_inner(folded, None)
    }

    fn pop_cond_branch_inner(
        &mut self,
        folded: bool,
        log: Option<&mut Vec<SavedProvPop>>,
    ) -> Option<TrackedOrigin> {
        let orig = self.pop_stmt_q(StmtProvKind::CondBranch, log)?;
        Some(if folded { orig.as_folded() } else { orig })
    }

    pub(crate) fn pop_switch(&mut self) -> Option<TrackedOrigin> {
        if self.synced_sc_exprs.is_some() {
            return self.pop_stmt_q(StmtProvKind::Switch, None);
        }
        if let Some(orig) = self.pop_stmt_q(StmtProvKind::Switch, None) {
            return Some(orig);
        }
        self.pop_cond_branch(true)
    }

    fn consume_iter_inst(&mut self, iid: InstId) {
        self.consume_iter_inst_inner(iid, None);
    }

    fn consume_iter_inst_inner(&mut self, iid: InstId, log: Option<&mut Vec<SavedProvPop>>) {
        if let Some(q) = self.iter_inst_index.get_mut(&iid)
            && let Some(slot) = q.pop_front()
        {
            let took_slot = self
                .iter_inst_slots
                .get_mut(slot)
                .and_then(Option::take)
                .is_some();
            if let Some(l) = log {
                l.push(SavedProvPop::IterIndexPop {
                    iid,
                    slot,
                    took_slot,
                });
            }
        }
    }

    fn pop_next_iter_inst(&mut self) -> Option<InstId> {
        self.pop_next_iter_inst_inner(None)
    }

    fn pop_next_iter_inst_inner(&mut self, log: Option<&mut Vec<SavedProvPop>>) -> Option<InstId> {
        let prev_cursor = self.iter_inst_cursor;
        while self.iter_inst_cursor < self.iter_inst_slots.len() {
            let idx = self.iter_inst_cursor;
            self.iter_inst_cursor += 1;
            if let Some(iid) = self.iter_inst_slots[idx].take() {
                let popped_idx = self
                    .iter_inst_index
                    .get_mut(&iid)
                    .and_then(VecDeque::pop_front);
                if let Some(l) = log {
                    l.push(SavedProvPop::IterNextPop {
                        prev_cursor,
                        slot: idx,
                        iid,
                        popped_idx,
                    });
                }
                return Some(iid);
            }
        }
        if self.iter_inst_cursor != prev_cursor
            && let Some(l) = log
        {
            l.push(SavedProvPop::IterCursorOnly { prev_cursor });
        }
        None
    }

    pub(crate) fn pop_for_of(&mut self) -> Option<TrackedOrigin> {
        if self.has_for_of_prov_queue {
            let orig = self
                .for_of_iter_vals
                .pop_front()
                .flatten()
                .and_then(|vid| self.val_origins.get(&vid).copied())?;
            self.consume_iter_inst(orig.inst);
            return Some(orig.as_folded());
        }
        self.pop_next_iter_inst().map(TrackedOrigin::folded)
    }

    pub(crate) fn pop_for_in(&mut self) -> Option<TrackedOrigin> {
        self.prop_iter_insts.pop_front().map(TrackedOrigin::folded)
    }

    pub(crate) fn pop_rest_destructure(&mut self) -> Option<TrackedOrigin> {
        self.pop_rest_destructure_inner(None)
    }

    fn pop_rest_destructure_inner(
        &mut self,
        log: Option<&mut Vec<SavedProvPop>>,
    ) -> Option<TrackedOrigin> {
        let iid = self.rest_obj_insts.pop_front()?;
        if let Some(l) = log {
            l.push(SavedProvPop::RestObj(iid));
        }
        Some(TrackedOrigin::folded(iid))
    }

    pub(crate) fn pop_obj_destructure(&mut self, obj: &Expr) -> Option<TrackedOrigin> {
        if let Expr::Temp { value, .. } = obj
            && let Some(orig) = self.val_origins.get(value)
        {
            return Some(orig.as_folded());
        }
        None
    }

    pub(crate) fn pop_folded_decl(&mut self, name: &str) -> Option<TrackedOrigin> {
        self.pop_folded_decl_inner(name, None)
    }

    fn pop_folded_decl_inner(
        &mut self,
        name: &str,
        mut log: Option<&mut Vec<SavedProvPop>>,
    ) -> Option<TrackedOrigin> {
        let clean = crate::legalize::sanitize(name);
        if self.synced_sc_exprs.is_some() {
            if let Some(slot) = self.pop_lex_store_slot(&clean, log.as_deref_mut()) {
                let _ = self.pop_stmt_q(StmtProvKind::LexStore(clean), log);
                return slot.map(TrackedOrigin::folded);
            }
            if let Some(slot) = self.pop_global_store_slot(name, log.as_deref_mut()) {
                let _ = self.pop_stmt_q(StmtProvKind::GlobalStore(name.to_string()), log);
                return slot.map(TrackedOrigin::folded);
            }
            return None;
        }
        if let Some(Some(iid)) = self.pop_lex_store_slot(&clean, log.as_deref_mut()) {
            let _ = self.pop_stmt_q(StmtProvKind::LexStore(clean), log);
            return Some(TrackedOrigin::folded(iid));
        }
        if let Some(Some(iid)) = self.pop_global_store_slot(name, log.as_deref_mut()) {
            let _ = self.pop_stmt_q(StmtProvKind::GlobalStore(name.to_string()), log);
            return Some(TrackedOrigin::folded(iid));
        }
        None
    }

    pub(crate) fn pop_folded_assign(&mut self, target: &str) -> Option<TrackedOrigin> {
        self.pop_folded_assign_inner(target, None)
    }

    fn pop_folded_assign_inner(
        &mut self,
        target: &str,
        mut log: Option<&mut Vec<SavedProvPop>>,
    ) -> Option<TrackedOrigin> {
        if let Some(q) = self.subst_assign_origins.get_mut(target)
            && let Some(entry) = q.pop_front()
        {
            if let Some(l) = log {
                l.push(SavedProvPop::SubstAssign(target.to_string(), entry));
            }
            return entry;
        }
        if let Some(&phi_iid) = self.phi_targets.get(target) {
            return Some(TrackedOrigin::folded(phi_iid));
        }
        if self.synced_sc_exprs.is_some() {
            return None;
        }
        let clean = crate::legalize::sanitize(target);
        if let Some(Some(iid)) = self.pop_lex_store_slot(&clean, log.as_deref_mut()) {
            let _ = self.pop_stmt_q(StmtProvKind::LexStore(clean), log);
            return Some(TrackedOrigin::folded(iid));
        }
        None
    }

    pub(crate) fn resolve_expr(&mut self, expr: &Expr) -> Option<TrackedOrigin> {
        self.resolve_expr_inner(expr, None)
    }

    fn resolve_expr_inner(
        &mut self,
        expr: &Expr,
        mut log: Option<&mut Vec<SavedProvPop>>,
    ) -> Option<TrackedOrigin> {
        match expr {
            Expr::Temp { value, .. } => {
                if let Some(q) = self.temp_expr_queue.as_mut() {
                    let entry = q.pop_front()?;
                    if let Some(l) = log {
                        l.push(SavedProvPop::TempExpr(entry));
                    }
                    return entry;
                }
                self.val_origins.get(value).copied()
            }
            Expr::Closure { body, .. } => self.pop_closure_q(*body, log),
            Expr::Class { ctor, .. } => self.class_origins.get(ctor).copied(),
            Expr::Ident(name) => self.pop_ident_q(name, log),
            Expr::ObjectBuild { .. } => self
                .pop_expr_q(ExprProvKind::ObjectLit, log)
                .map(TrackedOrigin::as_folded),
            Expr::ArrayBuild { .. } => self
                .pop_expr_q(ExprProvKind::ArrayLit, log)
                .map(TrackedOrigin::as_folded),
            Expr::TaggedTemplate { .. } => self
                .pop_expr_q(ExprProvKind::Call, log)
                .map(TrackedOrigin::as_folded),
            Expr::Logical { .. } | Expr::OptionalChain { .. } => {
                if self.synced_sc_exprs.is_some() {
                    self.pop_synced_sc_expr_q(log)
                } else {
                    self.pop_cond_branch_inner(true, log)
                }
            }
            Expr::Conditional { .. } => {
                if self.synced_sc_exprs.is_some() {
                    self.pop_synced_sc_expr_q(log)
                } else if self
                    .exprs
                    .get(&ExprProvKind::SynthConditional)
                    .is_some_and(|q| !q.is_empty())
                {
                    self.pop_expr_q(ExprProvKind::SynthConditional, log)
                        .map(TrackedOrigin::as_folded)
                } else {
                    self.pop_cond_branch_inner(true, log)
                }
            }
            Expr::YieldStar { .. } => {
                let mode = self.yield_star_modes.pop_front();
                if let (Some(m), Some(l)) = (&mode, log.as_deref_mut()) {
                    l.push(SavedProvPop::YieldStarMode(*m));
                }
                match mode {
                    Some(crate::folds::YieldStarProvMode::FromIter {
                        iter_val,
                        internal_yields,
                    }) => {
                        for _ in 0..internal_yields {
                            let _ = self.pop_expr_q(ExprProvKind::Yield, log.as_deref_mut());
                        }
                        let orig = iter_val.and_then(|vid| self.val_origins.get(&vid).copied())?;
                        self.consume_iter_inst_inner(orig.inst, log);
                        Some(orig.as_folded())
                    }
                    Some(crate::folds::YieldStarProvMode::FromYieldsOnly {
                        primary_yield_val,
                        internal_yields,
                    }) => {
                        let mut first_yield_orig: Option<TrackedOrigin> = None;
                        let drain_cnt = internal_yields.max(1);
                        for k in 0..drain_cnt {
                            let popped = self.pop_expr_q(ExprProvKind::Yield, log.as_deref_mut());
                            if k == 0 {
                                first_yield_orig = popped;
                            }
                        }
                        primary_yield_val
                            .and_then(|vid| self.val_origins.get(&vid).copied())
                            .or(first_yield_orig)
                            .map(TrackedOrigin::as_folded)
                    }
                    None if self.has_for_of_prov_queue => None,
                    None => self
                        .pop_next_iter_inst_inner(log.as_deref_mut())
                        .map(TrackedOrigin::folded)
                        .or_else(|| {
                            self.pop_expr_q(ExprProvKind::Yield, log)
                                .map(TrackedOrigin::as_folded)
                        }),
                }
            }
            Expr::Yield { .. } => {
                if self.hbc_legacy_gen_folded {
                    let queued = self.pop_expr_q(ExprProvKind::Yield, log.as_deref_mut());
                    if let Some(item) = self.hbc_plain_yield_vals.pop_front() {
                        if let Some(l) = log.as_deref_mut() {
                            l.push(SavedProvPop::HbcPlainYield(item));
                        }
                        if let (Some(vid), is_folded) = item
                            && let Some(&orig) = self.val_origins.get(&vid)
                        {
                            return Some(if is_folded { orig.as_folded() } else { orig });
                        }
                    }
                    if let Some(orig) = queued {
                        return Some(orig);
                    }
                }
                let mut orig = self
                    .pop_expr_q(ExprProvKind::Yield, log.as_deref_mut())
                    .or_else(|| self.pop_expr_q(ExprProvKind::AsyncGeneratorResolve, log))?;
                if self.fold_stats.gen_driver_sites > 0 || self.fold_stats.agen_yields > 0 {
                    orig = orig.as_folded();
                }
                Some(orig)
            }
            Expr::Await { .. } => {
                let mut orig = self
                    .pop_expr_q(ExprProvKind::Await, log.as_deref_mut())
                    .or_else(|| self.pop_expr_q(ExprProvKind::EtsAsync, log))?;
                if self.fold_stats.async_machine_sites > 0
                    || self.fold_stats.agen_awaits > 0
                    || self.static_coro_folded
                {
                    orig = orig.as_folded();
                }
                Some(orig)
            }
            other => {
                let kind = ExprProvKind::of_expr(other)?;
                self.pop_expr_q(kind, log)
            }
        }
    }

    /// Filter Stage-C FIFO provenance entries across a leading prefix
    /// `prefix_leaves` according to `keep_mask` in exact emission ordinal order:
    /// kept leaves (`keep_mask[idx] == true`) temporarily pop and restore their
    /// exact entries around dropped leaves (`keep_mask[idx] == false`) so
    /// dropping an interior leaf (`i > 0`) never consumes a preceding kept
    /// leaf's FIFO slot (`#146`).
    pub(crate) fn filter_prefix_leaves(
        &mut self,
        prefix_leaves: &[crate::structure::Leaf],
        keep_mask: &[bool],
    ) {
        let len = prefix_leaves.len().min(keep_mask.len());
        if len == 0 || keep_mask[..len].iter().all(|&k| k) {
            return;
        }
        let actions: Vec<PrefixLeafAction> = keep_mask[..len]
            .iter()
            .map(|&k| {
                if k {
                    PrefixLeafAction::Keep
                } else {
                    PrefixLeafAction::Drop
                }
            })
            .collect();
        let _ = self.filter_and_extract_prefix_leaves(&prefix_leaves[..len], &actions);
    }

    /// Filter `prefix_leaves` according to `actions`, returning `(stmt_orig, rhs_cursor)`
    /// for each [`PrefixLeafAction::ExtractStoreRhs`] entry in order while preserving
    /// exact FIFO queue alignment for all [`PrefixLeafAction::Keep`] entries.
    pub(crate) fn filter_and_extract_prefix_leaves(
        &mut self,
        prefix_leaves: &[crate::structure::Leaf],
        actions: &[PrefixLeafAction],
    ) -> Vec<(Option<TrackedOrigin>, FuncAnchorCursor)> {
        let len = prefix_leaves.len().min(actions.len());
        if len == 0 || actions[..len].iter().all(|&a| a == PrefixLeafAction::Keep) {
            return Vec::new();
        }
        let mut extracted: Vec<(Option<TrackedOrigin>, FuncAnchorCursor)> = Vec::new();
        let mut saved: Vec<SavedProvPop> = Vec::new();
        for idx in 0..len {
            match actions[idx] {
                PrefixLeafAction::Keep => {
                    self.consume_leaf_with_log(&prefix_leaves[idx], Some(&mut saved));
                }
                PrefixLeafAction::Drop => {
                    self.consume_dropped_leaf(&prefix_leaves[idx]);
                }
                PrefixLeafAction::ExtractStoreRhs => {
                    extracted.push(self.extract_store_rhs_cursor(&prefix_leaves[idx]));
                }
            }
        }
        for entry in saved.into_iter().rev() {
            self.restore_saved_pop(entry);
        }
        extracted
    }

    fn empty_subcursor(&self) -> Self {
        Self {
            func: self.func,
            val_origins: HashMap::new(),
            phi_targets: HashMap::new(),
            closure_origins: HashMap::new(),
            class_origins: HashMap::new(),
            stmts: HashMap::new(),
            exprs: HashMap::new(),
            ident_exprs: HashMap::new(),
            synced_sc_exprs: self.synced_sc_exprs.as_ref().map(|_| VecDeque::new()),
            subst_assign_origins: HashMap::new(),
            temp_expr_queue: None,
            iter_inst_slots: Vec::new(),
            iter_inst_cursor: 0,
            iter_inst_index: HashMap::new(),
            prop_iter_insts: VecDeque::new(),
            rest_obj_insts: VecDeque::new(),
            lex_stores: HashMap::new(),
            global_stores: HashMap::new(),
            fold_stats: self.fold_stats.clone(),
            static_coro_folded: self.static_coro_folded,
            yield_star_modes: VecDeque::new(),
            for_of_iter_vals: VecDeque::new(),
            has_for_of_prov_queue: self.has_for_of_prov_queue,
            hbc_legacy_gen_folded: self.hbc_legacy_gen_folded,
            hbc_folded_yield_resumes: BTreeSet::new(),
            hbc_plain_yield_vals: VecDeque::new(),
            hbc_expr_stmt_yield_vals: VecDeque::new(),
        }
    }

    fn extract_store_rhs_cursor(
        &mut self,
        leaf: &crate::structure::Leaf,
    ) -> (Option<TrackedOrigin>, Self) {
        use crate::structure::Leaf;
        let mut sub = self.empty_subcursor();
        let mut rhs_log: Vec<SavedProvPop> = Vec::new();
        let stmt_orig = match leaf {
            Leaf::Raw(stmt @ Stmt::StoreProp { object, value, .. }) => {
                let orig = self.resolve_stmt_inner(stmt, None);
                self.consume_dropped_expr(object, None);
                self.consume_dropped_expr(value, Some(&mut rhs_log));
                orig.map(TrackedOrigin::as_folded)
            }
            Leaf::Raw(stmt @ Stmt::GlobalStore { value, .. }) => {
                let orig = self.resolve_stmt_inner(stmt, None);
                self.consume_dropped_expr(value, Some(&mut rhs_log));
                orig.map(TrackedOrigin::as_folded)
            }
            other => {
                self.consume_dropped_leaf(other);
                None
            }
        };
        for entry in rhs_log.into_iter().rev() {
            sub.restore_saved_pop(entry);
        }
        (stmt_orig, sub)
    }

    /// Consume all Stage-C FIFO provenance entries corresponding to a leading
    /// `Leaf` hoisted or elided by `emit/static_arkts.rs` prior to body emission.
    pub(crate) fn consume_dropped_leaf(&mut self, leaf: &crate::structure::Leaf) {
        self.consume_leaf_with_log(leaf, None);
    }

    fn consume_leaf_with_log(
        &mut self,
        leaf: &crate::structure::Leaf,
        mut log: Option<&mut Vec<SavedProvPop>>,
    ) {
        use crate::structure::Leaf;
        match leaf {
            Leaf::Raw(stmt) => {
                let _ = self.resolve_stmt_inner(stmt, log.as_deref_mut());
                for expr in crate::folds::stmt_exprs(stmt) {
                    self.consume_dropped_expr(expr, log.as_deref_mut());
                }
            }
            Leaf::Destructure { obj, .. } => {
                let _ = self.pop_rest_destructure_inner(log.as_deref_mut());
                self.consume_dropped_expr(obj, log);
            }
            Leaf::ObjDestructure { obj, .. } => {
                let _ = self.pop_obj_destructure(obj);
                self.consume_dropped_expr(obj, log);
            }
            Leaf::Decl { name, value, .. } => {
                let _ = self.pop_folded_decl_inner(name, log.as_deref_mut());
                if let Some(v) = value {
                    self.consume_dropped_expr(v, log);
                }
            }
            Leaf::Assign { target, value } => {
                let _ = self.pop_folded_assign_inner(target, log.as_deref_mut());
                self.consume_dropped_expr(value, log);
            }
        }
    }

    fn consume_dropped_expr(&mut self, root: &Expr, mut log: Option<&mut Vec<SavedProvPop>>) {
        use erek_ir::op::{CallKind, UnOp};
        let mut stack: Vec<&Expr> = vec![root];
        while let Some(cur) = stack.pop() {
            let _ = self.resolve_expr_inner(cur, log.as_deref_mut());
            match cur {
                Expr::Closure { .. } => {}
                Expr::Class { heritage, .. } => {
                    if let Some(h) = heritage
                        && !matches!(h.as_ref(), Expr::Lit(crate::expr::Lit::Hole))
                    {
                        stack.push(h);
                    }
                }
                Expr::EtsAsync {
                    kind: erek_ir::EtsAsyncKind::Dispatch,
                    ..
                } => {}
                Expr::Unary {
                    op:
                        UnOp::IsTrue | UnOp::JumpNez | UnOp::IsFalse | UnOp::JumpEqz | UnOp::LogicalNot,
                    operand,
                } => {
                    stack.push(crate::emit::peel_truthiness(operand));
                }
                Expr::ArraySpread { dst, src, .. } if matches!(dst.as_ref(), Expr::SuperMarker) => {
                    stack.push(src);
                }
                Expr::Call {
                    callee,
                    this,
                    args,
                    kind,
                } => {
                    for arg in args.iter().rev() {
                        if let Expr::ArraySpread { dst, src, .. } = arg
                            && matches!(dst.as_ref(), Expr::SuperMarker)
                        {
                            stack.push(src);
                        } else {
                            stack.push(arg);
                        }
                    }
                    match kind {
                        CallKind::Direct | CallKind::Dynamic => {
                            if let Some(t) = this.as_deref() {
                                match callee.as_ref() {
                                    Expr::PropName { object, .. } if object.as_ref() == t => {
                                        stack.push(t);
                                    }
                                    Expr::SuperProp { .. } if matches!(t, Expr::Ident(id) if id == "this") =>
                                    {
                                        stack.push(callee);
                                    }
                                    Expr::PropIndex { object, index: k }
                                    | Expr::PropDyn { object, key: k }
                                        if object.as_ref() == t =>
                                    {
                                        stack.push(k);
                                        stack.push(t);
                                    }
                                    _ => {
                                        stack.push(t);
                                        stack.push(callee);
                                    }
                                }
                            } else {
                                stack.push(callee);
                            }
                        }
                        CallKind::New | CallKind::NewSpread => {
                            stack.push(callee);
                        }
                        CallKind::Apply | CallKind::ClassInit => {
                            if let Some(t) = this {
                                stack.push(t);
                            }
                            stack.push(callee);
                        }
                        CallKind::Super
                        | CallKind::SuperArrow
                        | CallKind::SuperSpread
                        | CallKind::SuperForwardAllArgs => {}
                    }
                }
                Expr::AsyncGeneratorResolve { value, .. } => {
                    stack.push(value);
                }
                _ => {
                    let chs = crate::folds::expr_children(cur);
                    for ch in chs.into_iter().rev() {
                        stack.push(ch);
                    }
                }
            }
        }
    }
}

/// Specification of an arrow-body capture substitution / void-return rewrite
/// for synchronizing a [`FuncAnchorCursor`] in exact Stage-C emission order (`#146`).
pub(crate) struct ArrowSubstCursorSpec<'a> {
    pub(crate) alpha_renames: &'a HashMap<String, String>,
    pub(crate) carrier_this_aliases: &'a HashSet<String>,
    pub(crate) this_field_map: &'a HashMap<&'a str, &'a Expr>,
    pub(crate) param_name_map: &'a HashMap<&'a str, &'a Expr>,
    pub(crate) rewrite_void_returns: bool,
}

fn push_stage_c_expr_children<'a>(cur: &'a Expr, stack: &mut Vec<&'a Expr>) {
    use erek_ir::op::{CallKind, UnOp};
    match cur {
        Expr::Closure { .. } => {}
        Expr::Class { heritage, .. } => {
            if let Some(h) = heritage
                && !matches!(h.as_ref(), Expr::Lit(crate::expr::Lit::Hole))
            {
                stack.push(h);
            }
        }
        Expr::EtsAsync {
            kind: erek_ir::EtsAsyncKind::Dispatch,
            ..
        } => {}
        Expr::Unary {
            op: UnOp::IsTrue | UnOp::JumpNez | UnOp::IsFalse | UnOp::JumpEqz | UnOp::LogicalNot,
            operand,
        } => {
            stack.push(crate::emit::peel_truthiness(operand));
        }
        Expr::ArraySpread { dst, src, .. } if matches!(dst.as_ref(), Expr::SuperMarker) => {
            stack.push(src);
        }
        Expr::Call {
            callee,
            this,
            args,
            kind,
        } => {
            for arg in args.iter().rev() {
                if let Expr::ArraySpread { dst, src, .. } = arg
                    && matches!(dst.as_ref(), Expr::SuperMarker)
                {
                    stack.push(src);
                } else {
                    stack.push(arg);
                }
            }
            match kind {
                CallKind::Direct | CallKind::Dynamic => {
                    if let Some(t) = this.as_deref() {
                        match callee.as_ref() {
                            Expr::PropName { object, .. } if object.as_ref() == t => {
                                stack.push(t);
                            }
                            Expr::SuperProp { .. } if matches!(t, Expr::Ident(id) if id == "this") =>
                            {
                                stack.push(callee);
                            }
                            Expr::PropIndex { object, index: k }
                            | Expr::PropDyn { object, key: k }
                                if object.as_ref() == t =>
                            {
                                stack.push(k);
                                stack.push(t);
                            }
                            _ => {
                                stack.push(t);
                                stack.push(callee);
                            }
                        }
                    } else {
                        stack.push(callee);
                    }
                }
                CallKind::New | CallKind::NewSpread => {
                    stack.push(callee);
                }
                CallKind::Apply | CallKind::ClassInit => {
                    if let Some(t) = this {
                        stack.push(t);
                    }
                    stack.push(callee);
                }
                CallKind::Super
                | CallKind::SuperArrow
                | CallKind::SuperSpread
                | CallKind::SuperForwardAllArgs => {}
            }
        }
        Expr::AsyncGeneratorResolve { value, .. } => {
            stack.push(value);
        }
        _ => {
            let chs = crate::folds::expr_children(cur);
            for ch in chs.into_iter().rev() {
                stack.push(ch);
            }
        }
    }
}

fn push_replacement_expr_slots_to_cursor(
    rep_root: &Expr,
    mut first_orig: Option<TrackedOrigin>,
    dst: &mut FuncAnchorCursor,
) {
    let mut stack: Vec<&Expr> = vec![rep_root];
    while let Some(cur) = stack.pop() {
        match cur {
            Expr::Temp { .. } => {
                if let Some(q) = dst.temp_expr_queue.as_mut() {
                    q.push_back(first_orig.take());
                }
            }
            Expr::Closure { body, .. } => {
                dst.closure_origins
                    .entry(*body)
                    .or_default()
                    .push_back(first_orig.take());
            }
            Expr::Class { .. } => {}
            Expr::Ident(name) => {
                dst.ident_exprs
                    .entry(name.clone())
                    .or_default()
                    .push_back(first_orig.take());
            }
            Expr::ObjectBuild { .. } => {
                dst.exprs
                    .entry(ExprProvKind::ObjectLit)
                    .or_default()
                    .push_back(first_orig.take());
            }
            Expr::ArrayBuild { .. } => {
                dst.exprs
                    .entry(ExprProvKind::ArrayLit)
                    .or_default()
                    .push_back(first_orig.take());
            }
            Expr::TaggedTemplate { .. } => {
                dst.exprs
                    .entry(ExprProvKind::Call)
                    .or_default()
                    .push_back(first_orig.take());
            }
            Expr::Logical { .. } | Expr::OptionalChain { .. } => {
                let slot = first_orig.take();
                if let Some(q) = dst.synced_sc_exprs.as_mut() {
                    q.push_back(slot);
                } else {
                    dst.stmts
                        .entry(StmtProvKind::CondBranch)
                        .or_default()
                        .push_back(slot);
                }
            }
            Expr::Conditional { .. } => {
                let slot = first_orig.take();
                if let Some(q) = dst.synced_sc_exprs.as_mut() {
                    q.push_back(slot);
                } else {
                    dst.exprs
                        .entry(ExprProvKind::SynthConditional)
                        .or_default()
                        .push_back(slot);
                }
            }
            Expr::YieldStar { .. } => {}
            Expr::Yield { .. } => {
                dst.exprs
                    .entry(ExprProvKind::Yield)
                    .or_default()
                    .push_back(first_orig.take());
            }
            Expr::Await { .. } => {
                dst.exprs
                    .entry(ExprProvKind::Await)
                    .or_default()
                    .push_back(first_orig.take());
            }
            other => {
                if let Some(kind) = ExprProvKind::of_expr(other) {
                    dst.exprs
                        .entry(kind)
                        .or_default()
                        .push_back(first_orig.take());
                }
            }
        }
        push_stage_c_expr_children(cur, &mut stack);
    }
}

/// Rebuild a synchronized [`FuncAnchorCursor`] in `O(|AST|)` iterative Stage-C
/// pre-order after `rewrite_void_arrow_returns` rewrites `return undefined;`
/// statements to bare `return;`.
#[must_use]
pub(crate) fn rebuild_cursor_for_void_arrow_returns(
    orig_body: &[crate::structure::SNode],
    src: &FuncAnchorCursor,
) -> FuncAnchorCursor {
    let empty_renames = HashMap::new();
    let empty_aliases = HashSet::new();
    let empty_fields = HashMap::new();
    let empty_params = HashMap::new();
    let spec = ArrowSubstCursorSpec {
        alpha_renames: &empty_renames,
        carrier_this_aliases: &empty_aliases,
        this_field_map: &empty_fields,
        param_name_map: &empty_params,
        rewrite_void_returns: true,
    };
    rebuild_cursor_after_arrow_transform(orig_body, src, &spec)
}

/// Rebuild a synchronized [`FuncAnchorCursor`] in `O(|AST|)` iterative Stage-C
/// pre-order across static arrow capture substitution, `this` alias stripping,
/// capture field store rewriting, alpha-renaming, and optional void-return rewriting.
#[must_use]
pub(crate) fn rebuild_cursor_after_arrow_transform<'a>(
    orig_body: &[crate::structure::SNode],
    src: &FuncAnchorCursor,
    spec: &ArrowSubstCursorSpec<'a>,
) -> FuncAnchorCursor {
    use crate::structure::{Leaf, SNode};

    enum CursorWalkTask<'b> {
        Nodes(&'b [SNode]),
        Leaf(&'b Leaf),
        Expr(&'b Expr),
        OwnedNegatedCond(Expr),
    }

    let alpha_of = |s: &str| -> String {
        spec.alpha_renames
            .get(s)
            .cloned()
            .unwrap_or_else(|| s.to_string())
    };
    fn peel_type_as_ident(mut e: &Expr) -> Option<&str> {
        while let Expr::TypeAs { expr, .. } = e {
            e = expr;
        }
        match e {
            Expr::Ident(id) | Expr::Temp { name: id, .. } => Some(id.as_str()),
            _ => None,
        }
    }
    let is_orig_carrier_this_expr = |e: &Expr| -> bool {
        !spec.this_field_map.is_empty()
            && peel_type_as_ident(e).is_some_and(|id| {
                let mapped = spec.alpha_renames.get(id).map_or(id, String::as_str);
                spec.carrier_this_aliases.contains(mapped)
            })
    };
    let capture_replacement = |e: &Expr| -> Option<&'a Expr> {
        match e {
            Expr::PropName { object, name, .. } if is_orig_carrier_this_expr(object) => {
                spec.this_field_map.get(name.as_str()).copied()
            }
            Expr::Ident(name) | Expr::Temp { name, .. } => {
                let mapped = spec
                    .alpha_renames
                    .get(name)
                    .map_or(name.as_str(), String::as_str);
                spec.param_name_map.get(mapped).copied()
            }
            _ => None,
        }
    };

    let mut src_cur = src.clone();
    let mut remapped_phi_targets = HashMap::with_capacity(src.phi_targets.len());
    for (k, &iid) in &src.phi_targets {
        remapped_phi_targets.insert(alpha_of(k), iid);
    }
    let mut dst_cur = FuncAnchorCursor {
        func: src.func,
        val_origins: src.val_origins.clone(),
        phi_targets: remapped_phi_targets,
        closure_origins: HashMap::new(),
        class_origins: src.class_origins.clone(),
        stmts: HashMap::new(),
        exprs: HashMap::new(),
        ident_exprs: HashMap::new(),
        synced_sc_exprs: src.synced_sc_exprs.as_ref().map(|_| VecDeque::new()),
        subst_assign_origins: HashMap::new(),
        temp_expr_queue: Some(VecDeque::new()),
        iter_inst_slots: src.iter_inst_slots.clone(),
        iter_inst_cursor: src.iter_inst_cursor,
        iter_inst_index: src.iter_inst_index.clone(),
        prop_iter_insts: src.prop_iter_insts.clone(),
        rest_obj_insts: src.rest_obj_insts.clone(),
        lex_stores: HashMap::new(),
        global_stores: HashMap::new(),
        fold_stats: src.fold_stats.clone(),
        static_coro_folded: src.static_coro_folded,
        yield_star_modes: src.yield_star_modes.clone(),
        for_of_iter_vals: src.for_of_iter_vals.clone(),
        has_for_of_prov_queue: src.has_for_of_prov_queue,
        hbc_legacy_gen_folded: src.hbc_legacy_gen_folded,
        hbc_folded_yield_resumes: src.hbc_folded_yield_resumes.clone(),
        hbc_plain_yield_vals: src.hbc_plain_yield_vals.clone(),
        hbc_expr_stmt_yield_vals: src.hbc_expr_stmt_yield_vals.clone(),
    };

    let transfer_single_expr_step =
        |cur: &Expr, src_c: &mut FuncAnchorCursor, dst_c: &mut FuncAnchorCursor| match cur {
            Expr::Temp { .. } => {
                let orig = src_c.resolve_expr_inner(cur, None);
                if let Some(q) = dst_c.temp_expr_queue.as_mut() {
                    q.push_back(orig);
                }
            }
            Expr::Closure { body, .. } => {
                if let Some(entry) = src_c
                    .closure_origins
                    .get_mut(body)
                    .and_then(VecDeque::pop_front)
                {
                    dst_c
                        .closure_origins
                        .entry(*body)
                        .or_default()
                        .push_back(entry);
                }
            }
            Expr::Class { .. } => {}
            Expr::Ident(old_name) => {
                let new_name = alpha_of(old_name);
                if let Some(entry) = src_c
                    .ident_exprs
                    .get_mut(old_name)
                    .and_then(VecDeque::pop_front)
                {
                    dst_c
                        .ident_exprs
                        .entry(new_name)
                        .or_default()
                        .push_back(entry);
                }
            }
            Expr::ObjectBuild { .. } => {
                if let Some(entry) = src_c
                    .exprs
                    .get_mut(&ExprProvKind::ObjectLit)
                    .and_then(VecDeque::pop_front)
                {
                    dst_c
                        .exprs
                        .entry(ExprProvKind::ObjectLit)
                        .or_default()
                        .push_back(entry);
                }
            }
            Expr::ArrayBuild { .. } => {
                if let Some(entry) = src_c
                    .exprs
                    .get_mut(&ExprProvKind::ArrayLit)
                    .and_then(VecDeque::pop_front)
                {
                    dst_c
                        .exprs
                        .entry(ExprProvKind::ArrayLit)
                        .or_default()
                        .push_back(entry);
                }
            }
            Expr::TaggedTemplate { .. } => {
                if let Some(entry) = src_c
                    .exprs
                    .get_mut(&ExprProvKind::Call)
                    .and_then(VecDeque::pop_front)
                {
                    dst_c
                        .exprs
                        .entry(ExprProvKind::Call)
                        .or_default()
                        .push_back(entry);
                }
            }
            Expr::Logical { .. } | Expr::OptionalChain { .. } => {
                if let Some(sq) = src_c.synced_sc_exprs.as_mut() {
                    if let Some(entry) = sq.pop_front()
                        && let Some(dq) = dst_c.synced_sc_exprs.as_mut()
                    {
                        dq.push_back(entry);
                    }
                } else if let Some(entry) = src_c
                    .stmts
                    .get_mut(&StmtProvKind::CondBranch)
                    .and_then(VecDeque::pop_front)
                {
                    dst_c
                        .stmts
                        .entry(StmtProvKind::CondBranch)
                        .or_default()
                        .push_back(entry);
                }
            }
            Expr::Conditional { .. } => {
                if let Some(sq) = src_c.synced_sc_exprs.as_mut() {
                    if let Some(entry) = sq.pop_front()
                        && let Some(dq) = dst_c.synced_sc_exprs.as_mut()
                    {
                        dq.push_back(entry);
                    }
                } else if src_c
                    .exprs
                    .get(&ExprProvKind::SynthConditional)
                    .is_some_and(|q| !q.is_empty())
                {
                    if let Some(entry) = src_c
                        .exprs
                        .get_mut(&ExprProvKind::SynthConditional)
                        .and_then(VecDeque::pop_front)
                    {
                        dst_c
                            .exprs
                            .entry(ExprProvKind::SynthConditional)
                            .or_default()
                            .push_back(entry);
                    }
                } else if let Some(entry) = src_c
                    .stmts
                    .get_mut(&StmtProvKind::CondBranch)
                    .and_then(VecDeque::pop_front)
                {
                    dst_c
                        .stmts
                        .entry(StmtProvKind::CondBranch)
                        .or_default()
                        .push_back(entry);
                }
            }
            Expr::YieldStar { .. } => {}
            Expr::Yield { .. } => {
                if let Some(entry) = src_c
                    .exprs
                    .get_mut(&ExprProvKind::Yield)
                    .and_then(VecDeque::pop_front)
                {
                    dst_c
                        .exprs
                        .entry(ExprProvKind::Yield)
                        .or_default()
                        .push_back(entry);
                } else if let Some(entry) = src_c
                    .exprs
                    .get_mut(&ExprProvKind::AsyncGeneratorResolve)
                    .and_then(VecDeque::pop_front)
                {
                    dst_c
                        .exprs
                        .entry(ExprProvKind::AsyncGeneratorResolve)
                        .or_default()
                        .push_back(entry);
                }
            }
            Expr::Await { .. } => {
                if let Some(entry) = src_c
                    .exprs
                    .get_mut(&ExprProvKind::Await)
                    .and_then(VecDeque::pop_front)
                {
                    dst_c
                        .exprs
                        .entry(ExprProvKind::Await)
                        .or_default()
                        .push_back(entry);
                } else if let Some(entry) = src_c
                    .exprs
                    .get_mut(&ExprProvKind::EtsAsync)
                    .and_then(VecDeque::pop_front)
                {
                    dst_c
                        .exprs
                        .entry(ExprProvKind::EtsAsync)
                        .or_default()
                        .push_back(entry);
                }
            }
            other => {
                if let Some(kind) = ExprProvKind::of_expr(other)
                    && let Some(entry) = src_c.exprs.get_mut(&kind).and_then(VecDeque::pop_front)
                {
                    dst_c.exprs.entry(kind).or_default().push_back(entry);
                }
            }
        };

    let walk_expr_lockstep =
        |root_expr: &Expr, src_c: &mut FuncAnchorCursor, dst_c: &mut FuncAnchorCursor| {
            let mut estack: Vec<&Expr> = vec![root_expr];
            while let Some(cur) = estack.pop() {
                if let Some(rep_expr) = capture_replacement(cur) {
                    let root_orig = src_c
                        .resolve_expr_inner(cur, None)
                        .map(TrackedOrigin::as_folded);
                    let mut drop_chs: Vec<&Expr> = Vec::new();
                    push_stage_c_expr_children(cur, &mut drop_chs);
                    for ch in drop_chs.into_iter().rev() {
                        src_c.consume_dropped_expr(ch, None);
                    }
                    push_replacement_expr_slots_to_cursor(rep_expr, root_orig, dst_c);
                    continue;
                }
                transfer_single_expr_step(cur, src_c, dst_c);
                push_stage_c_expr_children(cur, &mut estack);
            }
        };

    let mut tasks: Vec<CursorWalkTask<'_>> = vec![CursorWalkTask::Nodes(orig_body)];
    while let Some(task) = tasks.pop() {
        match task {
            CursorWalkTask::Expr(e) => {
                walk_expr_lockstep(e, &mut src_cur, &mut dst_cur);
            }
            CursorWalkTask::OwnedNegatedCond(neg_e) => {
                let peeled = crate::emit::peel_truthiness(&neg_e);
                walk_expr_lockstep(peeled, &mut src_cur, &mut dst_cur);
            }
            CursorWalkTask::Nodes(slice) => {
                let Some((first, rest)) = slice.split_first() else {
                    continue;
                };
                if !rest.is_empty() {
                    tasks.push(CursorWalkTask::Nodes(rest));
                }
                match first {
                    SNode::Stmts(leaves) => {
                        for l in leaves.iter().rev() {
                            tasks.push(CursorWalkTask::Leaf(l));
                        }
                    }
                    SNode::Block(b) | SNode::Labeled { body: b, .. } => {
                        tasks.push(CursorWalkTask::Nodes(b));
                    }
                    SNode::If {
                        cond,
                        then,
                        otherwise,
                    } => {
                        if let Some(entry) = src_cur
                            .stmts
                            .get_mut(&StmtProvKind::CondBranch)
                            .and_then(VecDeque::pop_front)
                        {
                            dst_cur
                                .stmts
                                .entry(StmtProvKind::CondBranch)
                                .or_default()
                                .push_back(entry);
                        }
                        let negated = then.is_empty() && !otherwise.is_empty();
                        if negated {
                            tasks.push(CursorWalkTask::Nodes(otherwise));
                            if let Some(rep_expr) = capture_replacement(cond) {
                                let old_neg = crate::structure::negate(cond);
                                let old_peeled = crate::emit::peel_truthiness(&old_neg);
                                if matches!(
                                    old_peeled,
                                    Expr::Unary {
                                        op: erek_ir::op::UnOp::LogicalNot,
                                        ..
                                    }
                                ) {
                                    let _ = src_cur.pop_expr_q(
                                        ExprProvKind::Unary(erek_ir::op::UnOp::LogicalNot),
                                        None,
                                    );
                                }
                                let root_orig = src_cur
                                    .resolve_expr_inner(cond, None)
                                    .map(TrackedOrigin::as_folded);
                                let mut drop_chs: Vec<&Expr> = Vec::new();
                                push_stage_c_expr_children(cond, &mut drop_chs);
                                for ch in drop_chs.into_iter().rev() {
                                    src_cur.consume_dropped_expr(ch, None);
                                }
                                let new_neg = crate::structure::negate(rep_expr);
                                push_replacement_expr_slots_to_cursor(
                                    crate::emit::peel_truthiness(&new_neg),
                                    root_orig,
                                    &mut dst_cur,
                                );
                            } else {
                                tasks.push(CursorWalkTask::OwnedNegatedCond(
                                    crate::structure::negate(cond),
                                ));
                            }
                        } else {
                            if !otherwise.is_empty() {
                                tasks.push(CursorWalkTask::Nodes(otherwise));
                            }
                            tasks.push(CursorWalkTask::Nodes(then));
                            tasks.push(CursorWalkTask::Expr(crate::emit::peel_truthiness(cond)));
                        }
                    }
                    SNode::While { cond, body, .. } => {
                        if cond.is_some()
                            && let Some(entry) = src_cur
                                .stmts
                                .get_mut(&StmtProvKind::CondBranch)
                                .and_then(VecDeque::pop_front)
                        {
                            dst_cur
                                .stmts
                                .entry(StmtProvKind::CondBranch)
                                .or_default()
                                .push_back(entry);
                        }
                        tasks.push(CursorWalkTask::Nodes(body));
                        if let Some(c) = cond {
                            tasks.push(CursorWalkTask::Expr(crate::emit::peel_truthiness(c)));
                        }
                    }
                    SNode::DoWhile { body, cond, .. } => {
                        if let Some(entry) = src_cur
                            .stmts
                            .get_mut(&StmtProvKind::CondBranch)
                            .and_then(VecDeque::pop_front)
                        {
                            dst_cur
                                .stmts
                                .entry(StmtProvKind::CondBranch)
                                .or_default()
                                .push_back(entry);
                        }
                        tasks.push(CursorWalkTask::Expr(crate::emit::peel_truthiness(cond)));
                        tasks.push(CursorWalkTask::Nodes(body));
                    }
                    SNode::ForOf { iter, body, .. } => {
                        tasks.push(CursorWalkTask::Nodes(body));
                        tasks.push(CursorWalkTask::Expr(iter));
                    }
                    SNode::ForIn { obj, body, .. } => {
                        tasks.push(CursorWalkTask::Nodes(body));
                        tasks.push(CursorWalkTask::Expr(obj));
                    }
                    SNode::Try {
                        body,
                        catches,
                        finally,
                        ..
                    } => {
                        if let Some(fin) = finally {
                            tasks.push(CursorWalkTask::Nodes(fin));
                        }
                        for c in catches.iter().rev() {
                            tasks.push(CursorWalkTask::Nodes(&c.body));
                        }
                        tasks.push(CursorWalkTask::Nodes(body));
                    }
                    SNode::Switch { disc, cases } => {
                        if src_cur.synced_sc_exprs.is_some()
                            || src_cur
                                .stmts
                                .get(&StmtProvKind::Switch)
                                .is_some_and(|q| !q.is_empty())
                        {
                            if let Some(entry) = src_cur
                                .stmts
                                .get_mut(&StmtProvKind::Switch)
                                .and_then(VecDeque::pop_front)
                            {
                                dst_cur
                                    .stmts
                                    .entry(StmtProvKind::Switch)
                                    .or_default()
                                    .push_back(entry);
                            }
                        } else if let Some(entry) = src_cur
                            .stmts
                            .get_mut(&StmtProvKind::CondBranch)
                            .and_then(VecDeque::pop_front)
                        {
                            dst_cur
                                .stmts
                                .entry(StmtProvKind::CondBranch)
                                .or_default()
                                .push_back(entry);
                        }
                        for c in cases.iter().rev() {
                            tasks.push(CursorWalkTask::Nodes(&c.body));
                            for t in c.tests.iter().rev() {
                                tasks.push(CursorWalkTask::Expr(t));
                            }
                        }
                        tasks.push(CursorWalkTask::Expr(disc));
                    }
                    SNode::Break { .. } | SNode::Continue { .. } | SNode::Honest(_) => {}
                }
            }
            CursorWalkTask::Leaf(leaf) => {
                // 1. Check stripped `const alias = this;` declaration leaf.
                if !spec.this_field_map.is_empty()
                    && spec.carrier_this_aliases.len() > 1
                    && match leaf {
                        Leaf::Raw(Stmt::Declare {
                            name,
                            mutable: false,
                            value,
                            ..
                        })
                        | Leaf::Decl {
                            mutable: false,
                            name,
                            value: Some(value),
                        } => {
                            let post_n = spec
                                .alpha_renames
                                .get(name)
                                .map_or(name.as_str(), String::as_str);
                            post_n != "this"
                                && spec.carrier_this_aliases.contains(post_n)
                                && is_orig_carrier_this_expr(value)
                        }
                        _ => false,
                    }
                {
                    src_cur.consume_dropped_leaf(leaf);
                    continue;
                }

                // 2. Check capture-write `this.<capField> = rhs;` -> `target = new_rhs;`.
                if let Leaf::Raw(Stmt::StoreProp {
                    object,
                    name,
                    value,
                    own,
                    ..
                }) = leaf
                    && is_orig_carrier_this_expr(object)
                    && let Some(
                        Expr::Ident(target_ident)
                        | Expr::Temp {
                            name: target_ident, ..
                        },
                    ) = spec.this_field_map.get(name.as_str()).copied()
                {
                    let orig = src_cur
                        .stmts
                        .get_mut(&StmtProvKind::StoreProp {
                            name: name.clone(),
                            own: *own,
                        })
                        .and_then(VecDeque::pop_front)
                        .flatten()
                        .map(TrackedOrigin::as_folded);
                    src_cur.consume_dropped_expr(object, None);
                    dst_cur
                        .subst_assign_origins
                        .entry(target_ident.clone())
                        .or_default()
                        .push_back(orig);
                    walk_expr_lockstep(value, &mut src_cur, &mut dst_cur);
                    continue;
                }

                // 3. Check `return undefined;` -> `return;` rewrite.
                if spec.rewrite_void_returns
                    && let Leaf::Raw(Stmt::Return(Some(ret_e))) = leaf
                    && (matches!(ret_e, Expr::Lit(crate::expr::Lit::Undefined))
                        || matches!(
                            capture_replacement(ret_e),
                            Some(Expr::Lit(crate::expr::Lit::Undefined))
                        ))
                {
                    if let Some(entry) = src_cur
                        .stmts
                        .get_mut(&StmtProvKind::Return)
                        .and_then(VecDeque::pop_front)
                    {
                        dst_cur
                            .stmts
                            .entry(StmtProvKind::Return)
                            .or_default()
                            .push_back(entry);
                    }
                    src_cur.consume_dropped_expr(ret_e, None);
                    continue;
                }

                // 4. Untouched statement/leaf container: transfer stmt slot and walk child exprs.
                match leaf {
                    Leaf::Raw(stmt) => {
                        match stmt {
                            Stmt::Declare { .. }
                            | Stmt::PhiDecl { .. }
                            | Stmt::PhiAssign { .. } => {}
                            Stmt::LexStore { name, .. } => {
                                let old_clean = crate::legalize::sanitize(name);
                                let new_clean = crate::legalize::sanitize(&alpha_of(name));
                                if let Some(slot) = src_cur.pop_lex_store_slot(&old_clean, None) {
                                    dst_cur
                                        .lex_stores
                                        .entry(new_clean.clone())
                                        .or_default()
                                        .push_back(slot);
                                }
                                if let Some(entry) = src_cur
                                    .stmts
                                    .get_mut(&StmtProvKind::LexStore(old_clean))
                                    .and_then(VecDeque::pop_front)
                                {
                                    dst_cur
                                        .stmts
                                        .entry(StmtProvKind::LexStore(new_clean))
                                        .or_default()
                                        .push_back(entry);
                                }
                            }
                            Stmt::GlobalStore { name, .. } => {
                                if let Some(slot) = src_cur.pop_global_store_slot(name, None) {
                                    dst_cur
                                        .global_stores
                                        .entry(name.clone())
                                        .or_default()
                                        .push_back(slot);
                                }
                                if let Some(entry) = src_cur
                                    .stmts
                                    .get_mut(&StmtProvKind::GlobalStore(name.clone()))
                                    .and_then(VecDeque::pop_front)
                                {
                                    dst_cur
                                        .stmts
                                        .entry(StmtProvKind::GlobalStore(name.clone()))
                                        .or_default()
                                        .push_back(entry);
                                }
                            }
                            Stmt::Expr(e)
                                if src_cur.hbc_legacy_gen_folded
                                    && matches!(e, Expr::Yield { .. }) => {}
                            other => {
                                if let Some(kind) = StmtProvKind::of_stmt(other)
                                    && let Some(entry) =
                                        src_cur.stmts.get_mut(&kind).and_then(VecDeque::pop_front)
                                {
                                    dst_cur.stmts.entry(kind).or_default().push_back(entry);
                                }
                            }
                        }
                        for expr in crate::folds::stmt_exprs(stmt) {
                            walk_expr_lockstep(expr, &mut src_cur, &mut dst_cur);
                        }
                    }
                    Leaf::Destructure { obj, .. } | Leaf::ObjDestructure { obj, .. } => {
                        walk_expr_lockstep(obj, &mut src_cur, &mut dst_cur);
                    }
                    Leaf::Decl { name, value, .. } => {
                        let old_clean = crate::legalize::sanitize(name);
                        let new_name = alpha_of(name);
                        let new_clean = crate::legalize::sanitize(&new_name);
                        if let Some(slot) = src_cur.pop_lex_store_slot(&old_clean, None) {
                            dst_cur
                                .lex_stores
                                .entry(new_clean.clone())
                                .or_default()
                                .push_back(slot);
                            if let Some(entry) = src_cur
                                .stmts
                                .get_mut(&StmtProvKind::LexStore(old_clean))
                                .and_then(VecDeque::pop_front)
                            {
                                dst_cur
                                    .stmts
                                    .entry(StmtProvKind::LexStore(new_clean))
                                    .or_default()
                                    .push_back(entry);
                            }
                        } else if let Some(slot) = src_cur.pop_global_store_slot(name, None) {
                            dst_cur
                                .global_stores
                                .entry(new_name.clone())
                                .or_default()
                                .push_back(slot);
                            if let Some(entry) = src_cur
                                .stmts
                                .get_mut(&StmtProvKind::GlobalStore(name.clone()))
                                .and_then(VecDeque::pop_front)
                            {
                                dst_cur
                                    .stmts
                                    .entry(StmtProvKind::GlobalStore(new_name))
                                    .or_default()
                                    .push_back(entry);
                            }
                        }
                        if let Some(v) = value {
                            walk_expr_lockstep(v, &mut src_cur, &mut dst_cur);
                        }
                    }
                    Leaf::Assign { target, value } => {
                        if !src_cur.phi_targets.contains_key(target)
                            && src_cur.synced_sc_exprs.is_none()
                        {
                            let old_clean = crate::legalize::sanitize(target);
                            let new_clean = crate::legalize::sanitize(&alpha_of(target));
                            if let Some(slot) = src_cur.pop_lex_store_slot(&old_clean, None) {
                                dst_cur
                                    .lex_stores
                                    .entry(new_clean.clone())
                                    .or_default()
                                    .push_back(slot);
                                if let Some(entry) = src_cur
                                    .stmts
                                    .get_mut(&StmtProvKind::LexStore(old_clean))
                                    .and_then(VecDeque::pop_front)
                                {
                                    dst_cur
                                        .stmts
                                        .entry(StmtProvKind::LexStore(new_clean))
                                        .or_default()
                                        .push_back(entry);
                                }
                            }
                        }
                        walk_expr_lockstep(value, &mut src_cur, &mut dst_cur);
                    }
                }
            }
        }
    }

    dst_cur
}

/// Build a [`SourceAnchor`] from raw UTF-8 byte offsets `[start_byte, end_byte)`,
/// returning `Err(AnchorOverflowError::TextTooLarge)` if either offset exceeds
/// `u32::MAX`, or `Ok(None)` if `end_byte <= start_byte`.
pub(crate) fn build_source_anchor(
    start_byte: usize,
    end_byte: usize,
    target: AnchorTarget,
    precision: AnchorPrecision,
    provenance: Option<&BytecodeProvenance>,
) -> Result<Option<SourceAnchor>, AnchorOverflowError> {
    let start_u32 = u32::try_from(start_byte).map_err(|_| AnchorOverflowError::TextTooLarge {
        byte_len: start_byte.max(end_byte),
    })?;
    let end_u32 = u32::try_from(end_byte)
        .map_err(|_| AnchorOverflowError::TextTooLarge { byte_len: end_byte })?;
    if end_u32 <= start_u32 {
        return Ok(None);
    }
    let bytecode_span = match (target, provenance) {
        (AnchorTarget::Instruction { inst, .. }, Some(prov)) => prov.get(inst),
        _ => None,
    };
    Ok(Some(SourceAnchor {
        text_span: TextSpan::new(start_u32, end_u32),
        target,
        bytecode_span,
        precision,
    }))
}

/// Trim leading ASCII horizontal spaces/newlines and trailing whitespace/newlines
/// from `buf[local_start..local_end]`, returning `(trimmed_start, trimmed_end)`.
pub(crate) fn trim_anchor_range_in_buf(
    buf: &str,
    local_start: usize,
    local_end: usize,
) -> (usize, usize) {
    let len = buf.len();
    let mut s = local_start.min(len);
    let mut e = local_end.min(len).max(s);
    let bytes = buf.as_bytes();
    while s < e && matches!(bytes[s], b' ' | b'\t' | b'\r' | b'\n') {
        s += 1;
    }
    while e > s && matches!(bytes[e - 1], b' ' | b'\t' | b'\r' | b'\n') {
        e -= 1;
    }
    (s, e)
}

/// Sort `anchors` deterministically by
/// `(text_span.start, text_span.end, target.sort_key(), precision)` and
/// collapse identical `(text_span, target)` duplicates (`N20`), retaining the
/// highest-fidelity [`AnchorPrecision`] (`Exact < Folded < FunctionHeader`).
pub(crate) fn finalize_anchors(
    text_byte_len: usize,
    capture_enabled: bool,
    overflow_len: Option<usize>,
    mut anchors: Vec<SourceAnchor>,
) -> Result<Vec<SourceAnchor>, AnchorOverflowError> {
    if !capture_enabled {
        return Ok(Vec::new());
    }
    if let Some(byte_len) = overflow_len {
        return Err(AnchorOverflowError::TextTooLarge {
            byte_len: byte_len.max(text_byte_len),
        });
    }
    if u32::try_from(text_byte_len).is_err() {
        return Err(AnchorOverflowError::TextTooLarge {
            byte_len: text_byte_len,
        });
    }
    anchors.sort_by(|a, b| {
        (
            a.text_span.start,
            a.text_span.end,
            a.target.sort_key(),
            a.precision,
        )
            .cmp(&(
                b.text_span.start,
                b.text_span.end,
                b.target.sort_key(),
                b.precision,
            ))
    });
    anchors.dedup_by(|later, earlier| {
        if later.text_span == earlier.text_span && later.target == earlier.target {
            if earlier.bytecode_span.is_none() {
                earlier.bytecode_span = later.bytecode_span;
            }
            true
        } else {
            false
        }
    });
    Ok(anchors)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn line_col_index_is_send_and_sync() {
        assert_send_sync::<LineColIndex>();
        assert_send_sync::<SourceAnchor>();
    }

    #[test]
    fn text_span_half_open_invariants() {
        let s = TextSpan::new(10, 15);
        assert_eq!(s.len(), 5);
        assert!(!s.is_empty());
        assert!(!s.contains_offset(9));
        assert!(s.contains_offset(10));
        assert!(s.contains_offset(14));
        assert!(!s.contains_offset(15));

        let inverted = TextSpan::new(20, 8);
        assert_eq!(inverted, TextSpan { start: 20, end: 20 });
        assert_eq!(inverted.len(), 0);
        assert!(inverted.is_empty());
        assert!(!inverted.contains_offset(20));
    }

    #[test]
    fn line_col_index_utf8_utf16_astral_crlf_and_clamping() {
        // Line 0: "aé🦀b\r\n"
        //   'a'  : bytes 0..1, utf16 0..1
        //   'é'  : bytes 1..3, utf16 1..2
        //   '🦀' : bytes 3..7, utf16 2..4 (supplementary 4-byte UTF-8 = 2 UTF-16 units)
        //   'b'  : bytes 7..8, utf16 4..5
        //   "\r\n": bytes 8..10
        // Line 1: "中x\n"
        //   '中' : bytes 10..13, utf16 0..1
        //   'x'  : bytes 13..14, utf16 1..2
        //   '\n' : bytes 14..15
        // Line 2: "" (trailing empty line after final '\n', byte 15)
        let text = "aé🦀b\r\n中x\n";
        assert_eq!(text.len(), 15);
        let idx = LineColIndex::new(text);
        assert_eq!(idx.line_count(), 3);

        // Exact char boundaries on line 0
        assert_eq!(idx.byte_offset_to_line_col(text, 0), LineCol::new(0, 0));
        assert_eq!(idx.byte_offset_to_line_col(text, 1), LineCol::new(0, 1));
        assert_eq!(idx.byte_offset_to_line_col(text, 3), LineCol::new(0, 2));
        assert_eq!(idx.byte_offset_to_line_col(text, 7), LineCol::new(0, 4));

        // Non-char interior UTF-8 byte offsets clamp down to preceding scalar start
        assert_eq!(idx.byte_offset_to_line_col(text, 2), LineCol::new(0, 1)); // inside 'é'
        assert_eq!(idx.byte_offset_to_line_col(text, 4), LineCol::new(0, 2)); // inside '🦀'
        assert_eq!(idx.byte_offset_to_line_col(text, 5), LineCol::new(0, 2)); // inside '🦀'
        assert_eq!(idx.byte_offset_to_line_col(text, 6), LineCol::new(0, 2)); // inside '🦀'

        // CRLF '\r' (8) and '\n' (9) do not advance line 0 column past 'b' (col 5)
        assert_eq!(idx.byte_offset_to_line_col(text, 8), LineCol::new(0, 5));
        assert_eq!(idx.byte_offset_to_line_col(text, 9), LineCol::new(0, 5));

        // Line 1 and trailing empty line 2 + past-EOF clamping
        assert_eq!(idx.byte_offset_to_line_col(text, 10), LineCol::new(1, 0));
        assert_eq!(idx.byte_offset_to_line_col(text, 11), LineCol::new(1, 0)); // inside '中'
        assert_eq!(idx.byte_offset_to_line_col(text, 13), LineCol::new(1, 1));
        assert_eq!(idx.byte_offset_to_line_col(text, 14), LineCol::new(1, 2));
        assert_eq!(idx.byte_offset_to_line_col(text, 15), LineCol::new(2, 0)); // EOF on trailing empty line
        assert_eq!(idx.byte_offset_to_line_col(text, 999), LineCol::new(2, 0));

        // Reverse UTF-16 -> byte offset, including surrogate-pair interior clamping!
        assert_eq!(idx.line_col_to_byte_offset(text, LineCol::new(0, 0)), 0);
        assert_eq!(idx.line_col_to_byte_offset(text, LineCol::new(0, 1)), 1);
        assert_eq!(idx.line_col_to_byte_offset(text, LineCol::new(0, 2)), 3); // first surrogate unit of '🦀'
        assert_eq!(idx.line_col_to_byte_offset(text, LineCol::new(0, 3)), 3); // second surrogate unit of '🦀' clamps to 3!
        assert_eq!(idx.line_col_to_byte_offset(text, LineCol::new(0, 4)), 7); // 'b'
        assert_eq!(idx.line_col_to_byte_offset(text, LineCol::new(0, 5)), 8); // end of line 0 before "\r\n"
        assert_eq!(idx.line_col_to_byte_offset(text, LineCol::new(0, 99)), 8); // past EOL clamps before "\r\n"
        assert_eq!(idx.line_col_to_byte_offset(text, LineCol::new(1, 0)), 10);
        assert_eq!(idx.line_col_to_byte_offset(text, LineCol::new(1, 1)), 13);
        assert_eq!(idx.line_col_to_byte_offset(text, LineCol::new(2, 0)), 15);
        assert_eq!(idx.line_col_to_byte_offset(text, LineCol::new(50, 10)), 15);
    }

    #[test]
    fn resolve_offset_anchor_narrowest_and_precision_tie_break() {
        let f0 = FuncId::new(0);
        let anchors = vec![
            SourceAnchor {
                text_span: TextSpan::new(0, 40),
                target: AnchorTarget::Function(f0),
                bytecode_span: None,
                precision: AnchorPrecision::FunctionHeader,
            },
            SourceAnchor {
                text_span: TextSpan::new(18, 32),
                target: AnchorTarget::Instruction {
                    func: f0,
                    inst: InstId::new(2),
                },
                bytecode_span: Some(BytecodeSpan::new(f0, 4, 5)),
                precision: AnchorPrecision::Folded,
            },
            SourceAnchor {
                text_span: TextSpan::new(18, 32),
                target: AnchorTarget::Instruction {
                    func: f0,
                    inst: InstId::new(1),
                },
                bytecode_span: Some(BytecodeSpan::new(f0, 0, 4)),
                precision: AnchorPrecision::Exact,
            },
            SourceAnchor {
                text_span: TextSpan::new(25, 30),
                target: AnchorTarget::Instruction {
                    func: f0,
                    inst: InstId::new(0),
                },
                bytecode_span: Some(BytecodeSpan::new(f0, 0, 2)),
                precision: AnchorPrecision::Exact,
            },
        ];

        // Narrowest span wins at offset 26
        assert_eq!(
            resolve_offset_anchor(&anchors, 26).and_then(|a| a.target.inst_id()),
            Some(InstId::new(0)),
        );
        // Equal span [18, 32) breaks ties by Exact < Folded < FunctionHeader
        assert_eq!(
            resolve_offset_anchor(&anchors, 20).and_then(|a| a.target.inst_id()),
            Some(InstId::new(1)),
        );
        // Header-only offset 5 resolves to FunctionHeader
        assert_eq!(
            resolve_offset_anchor(&anchors, 5).map(|a| a.precision),
            Some(AnchorPrecision::FunctionHeader),
        );
        assert_eq!(resolve_offset_anchor(&anchors, 40), None);
        assert_eq!(anchors_for_func(&anchors, f0).count(), 4);
        assert_eq!(anchors_for_inst(&anchors, InstId::new(0)).count(), 1);
        assert_eq!(anchors_for_bytecode_pc(&anchors, f0, 1).count(), 2);
        assert_eq!(anchors_for_bytecode_pc(&anchors, f0, 4).count(), 1);
    }

    #[test]
    fn finalize_anchors_dedups_interleaved_targets_across_precisions_keeping_exact() {
        let f0 = FuncId::new(0);
        let span = TextSpan::new(10, 24);
        let target_a = AnchorTarget::Instruction {
            func: f0,
            inst: InstId::new(1),
        };
        let target_b = AnchorTarget::Instruction {
            func: f0,
            inst: InstId::new(2),
        };
        let raw = vec![
            SourceAnchor {
                text_span: span,
                target: target_a,
                bytecode_span: None,
                precision: AnchorPrecision::Folded,
            },
            SourceAnchor {
                text_span: span,
                target: target_b,
                bytecode_span: Some(BytecodeSpan::new(f0, 8, 12)),
                precision: AnchorPrecision::Exact,
            },
            SourceAnchor {
                text_span: span,
                target: target_a,
                bytecode_span: Some(BytecodeSpan::new(f0, 4, 8)),
                precision: AnchorPrecision::Exact,
            },
        ];

        let deduped = finalize_anchors(64, true, None, raw).expect("64 bytes fits u32");
        assert_eq!(deduped.len(), 2);
        let a_entries: Vec<&SourceAnchor> =
            deduped.iter().filter(|a| a.target == target_a).collect();
        assert_eq!(a_entries.len(), 1);
        assert_eq!(a_entries[0].precision, AnchorPrecision::Exact);
        assert_eq!(
            a_entries[0].bytecode_span,
            Some(BytecodeSpan::new(f0, 4, 8))
        );
        assert!(
            deduped
                .iter()
                .any(|a| a.target == target_b && a.precision == AnchorPrecision::Exact)
        );
    }

    #[test]
    fn cursor_resolves_200_for_of_and_200_from_iter_yield_star_sites_in_o_n() {
        use crate::expr::{Expr, Lit};
        use crate::folds::{CoroFoldMeta, YieldStarProvMode};
        use erek_ir::ValueId;

        let f0 = FuncId::new(0);
        let mut prov = FuncProvenance::new(f0);
        let mut meta = CoroFoldMeta::default();
        meta.has_for_of_prov_queue = true;

        // Interleave 200 `for-of` `GetIterator` instructions (even `InstId`s `0, 2, ..., 398`)
        // and 200 `yield*` `GetIterator` instructions (odd `InstId`s `1, 3, ..., 399`) in `iter_insts`,
        // then consume all 200 `for-of` sites followed by all 200 `FromIter` `yield*` sites.
        for k in 0..200u32 {
            let for_of_iid = InstId::new(k * 2);
            let for_of_vid = ValueId::new(k * 2);
            prov.iter_insts.push(for_of_iid);
            prov.val_origins
                .insert(for_of_vid, TrackedOrigin::exact(for_of_iid));
            meta.for_of_iter_vals.push_back(Some(for_of_vid));

            let ys_iid = InstId::new(k * 2 + 1);
            let ys_vid = ValueId::new(k * 2 + 1);
            prov.iter_insts.push(ys_iid);
            prov.val_origins
                .insert(ys_vid, TrackedOrigin::exact(ys_iid));
            meta.yield_star_modes
                .push_back(YieldStarProvMode::FromIter {
                    iter_val: Some(ys_vid),
                    internal_yields: 0,
                });
        }
        prov.set_coro_fold_meta(&meta);

        let mut cursor = prov.cursor();
        for k in 0..200u32 {
            let orig = cursor.pop_for_of().expect("for-of origin must resolve");
            assert_eq!(orig.inst, InstId::new(k * 2));
            assert_eq!(orig.precision, AnchorPrecision::Folded);
        }
        let ys_expr = Expr::YieldStar {
            value: Box::new(Expr::Lit(Lit::Undefined)),
        };
        for k in 0..200u32 {
            let orig = cursor
                .resolve_expr(&ys_expr)
                .expect("FromIter yield* origin must resolve");
            assert_eq!(orig.inst, InstId::new(k * 2 + 1));
            assert_eq!(orig.precision, AnchorPrecision::Folded);
        }
        // All 400 iterator instruction slots were marked consumed in O(1); sequential fallback is empty.
        assert_eq!(cursor.pop_next_iter_inst(), None);
    }

    #[test]
    fn prov_arena_diamond_dag_flattens_in_linear_time_on_256k_stack() {
        let handle = std::thread::Builder::new()
            .name("prov-arena-diamond-256k".to_string())
            .stack_size(256 * 1024)
            .spawn(|| {
                let mut arena = ProvArena::new();
                let mut cur = arena.leaf(TrackedProvItem::Ident(
                    "seed".to_string(),
                    Some(TrackedOrigin::exact(InstId::new(0))),
                ));
                let depth = 4_000u32;
                for step in 1..=depth {
                    cur = arena.parent2(
                        TrackedProvItem::Expr(
                            ExprProvKind::Binary(BinOp::Add),
                            Some(TrackedOrigin::exact(InstId::new(step))),
                        ),
                        cur,
                        cur,
                    );
                }

                // Exact O(N) arena allocation: 1 leaf + 4,000 Parent2 nodes, 0 spilled edge-list entries.
                assert_eq!(arena.nodes.len(), (depth + 1) as usize);
                assert_eq!(arena.edges.len(), 0);

                let mut visit_count = 0usize;
                arena.for_each_reachable(cur, |_| {
                    visit_count += 1;
                });
                let mut bp1 = BlockProvenance::default();
                arena.flatten_into(cur, &mut bp1);

                // Deterministic O(|V|) linear work: every node in the 4,000-level diamond DAG
                // (2^4000 paths if unmemoized) is visited once (4,001 items, 0 duplicate visits).
                assert_eq!(visit_count, (depth + 1) as usize);
                assert_eq!(bp1.exprs.len(), depth as usize);
                assert_eq!(bp1.ident_exprs.len(), 1);
                assert_eq!(bp1.ident_exprs[0].0, "seed");
                assert_eq!(
                    bp1.ident_exprs[0].1,
                    Some(TrackedOrigin::exact(InstId::new(0)))
                );
                for (idx, (_, orig)) in bp1.exprs.iter().enumerate() {
                    let expected_inst = InstId::new(depth - idx as u32);
                    assert_eq!(*orig, Some(TrackedOrigin::exact(expected_inst)));
                }

                // Second flatten advances generation stamp and yields identical deterministic order.
                let mut bp2 = BlockProvenance::default();
                arena.flatten_into(cur, &mut bp2);
                assert_eq!(bp1.exprs, bp2.exprs);
                assert_eq!(bp1.ident_exprs, bp2.ident_exprs);
            })
            .expect("spawn 256 KiB thread");
        handle.join().expect("256 KiB thread must succeed");
    }

    #[test]
    fn cross_block_upgrade_closure_origin_scales_in_o_1_and_preserves_fifo_order() {
        let mut prov = FuncProvenance::new(FuncId::new(0));
        let b0 = BlockId::new(0);
        let b1 = BlockId::new(1);
        prov.block_order = vec![b0, b1];

        let n = 512u32;
        for k in 0..n {
            // Pair odd/even slots onto shared `FuncId`s as well to verify `(FuncId, InstId)` keying.
            let body_fid = FuncId::new(10 + (k / 2));
            let def_iid = InstId::new(1_000 + k);
            prov.record_closure_origin(Some(b0), body_fid, TrackedOrigin::folded(def_iid));
        }
        prov.record_closure_origin(
            None,
            FuncId::new(999),
            TrackedOrigin::folded(InstId::new(50)),
        );

        for k in 0..n {
            let body_fid = FuncId::new(10 + (k / 2));
            let def_iid = InstId::new(1_000 + k);
            let alloc_iid = InstId::new(5_000 + k);
            prov.upgrade_closure_origin(
                Some(b1),
                body_fid,
                def_iid,
                TrackedOrigin::exact(alloc_iid),
            );
        }
        prov.upgrade_closure_origin(
            Some(b1),
            FuncId::new(999),
            InstId::new(50),
            TrackedOrigin::exact(InstId::new(6_000)),
        );
        assert_eq!(
            prov.closure_inst_slots.len(),
            (n as usize) + 1,
            "every upgraded closure slot must remain O(1)-indexed by its new InstId"
        );

        let b0_closures = &prov.per_block.get(&b0).expect("b0 provenance").closures;
        assert_eq!(b0_closures.len(), n as usize);
        assert!(
            prov.per_block
                .get(&b1)
                .is_none_or(|bp| bp.closures.is_empty()),
            "upgraded b0 slots must mutate in place rather than appending duplicates to b1"
        );
        for k in 0..n {
            let expected_fid = FuncId::new(10 + (k / 2));
            let expected_orig = TrackedOrigin::exact(InstId::new(5_000 + k));
            assert_eq!(b0_closures[k as usize], (expected_fid, expected_orig));
        }
        assert_eq!(
            prov.unscoped_closures,
            vec![(FuncId::new(999), TrackedOrigin::exact(InstId::new(6_000)))]
        );

        // Two closures sharing the exact same `(body_fid, def_iid)` upgrade in strict FIFO order.
        let shared_fid = FuncId::new(777);
        let shared_def = InstId::new(888);
        prov.record_closure_origin(Some(b0), shared_fid, TrackedOrigin::exact(shared_def));
        prov.record_closure_origin(Some(b1), shared_fid, TrackedOrigin::exact(shared_def));
        prov.upgrade_closure_origin(
            Some(b1),
            shared_fid,
            shared_def,
            TrackedOrigin::folded(InstId::new(9_001)),
        );
        prov.upgrade_closure_origin(
            Some(b1),
            shared_fid,
            shared_def,
            TrackedOrigin::folded(InstId::new(9_002)),
        );
        let b0_last = prov
            .per_block
            .get(&b0)
            .and_then(|bp| bp.closures.last())
            .copied();
        let b1_last = prov
            .per_block
            .get(&b1)
            .and_then(|bp| bp.closures.last())
            .copied();
        assert_eq!(
            b0_last,
            Some((shared_fid, TrackedOrigin::folded(InstId::new(9_001))))
        );
        assert_eq!(
            b1_last,
            Some((shared_fid, TrackedOrigin::folded(InstId::new(9_002))))
        );
    }
}
