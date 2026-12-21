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

use std::collections::{BTreeSet, HashMap, VecDeque};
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
    pub(crate) fn matches_tag(&self, tag: &ProvSlotTag) -> bool {
        match (self, tag) {
            (Self::Expr(a, _), ProvSlotTag::Expr(b)) => a == b,
            (Self::Ident(a, _), ProvSlotTag::Ident(b)) => a == b,
            _ => false,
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
        if let Some(kind) = ExprProvKind::of_expr(cur) {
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

/// Combine a newly built `parent` expression with the already-tracked
/// [`TrackedProvItem`] sequences of its popped `children` operands.
pub(crate) fn combine_step_prov_items(
    parent: &Expr,
    step_origin: Option<TrackedOrigin>,
    popped_children: Vec<Vec<TrackedProvItem>>,
) -> Vec<TrackedProvItem> {
    let slots = collect_expr_prov_slots(parent);
    if slots.is_empty() {
        return Vec::new();
    }
    if popped_children.is_empty() {
        let mut out = Vec::with_capacity(slots.len());
        let mut it = slots.into_iter();
        if let Some(first) = it.next() {
            let root_orig = if matches!(parent, Expr::ObjectBuild { .. } | Expr::ArrayBuild { .. })
            {
                step_origin.map(TrackedOrigin::as_folded)
            } else {
                step_origin
            };
            out.push(first.into_tracked(root_orig));
        }
        let sub_orig = step_origin.map(TrackedOrigin::as_folded);
        for rest in it {
            out.push(rest.into_tracked(sub_orig));
        }
        return out;
    }

    let total_child_items: usize = popped_children.iter().map(Vec::len).sum();
    let mut flat_children = Vec::with_capacity(total_child_items);
    for mut c in popped_children {
        flat_children.append(&mut c);
    }

    if slots.len() == flat_children.len() + 1 {
        let mut out = Vec::with_capacity(slots.len());
        let mut it = slots.into_iter();
        if let Some(first) = it.next() {
            out.push(first.into_tracked(step_origin));
        }
        out.extend(flat_children);
        return out;
    }
    if slots.len() == flat_children.len() {
        return flat_children;
    }

    // Multi-node synthetic wrapper (`BuildDeletePropDyn`, `BuildRequireModule`,
    // `BuildStaticMemberCall`, `BuildStaticCast`, `BuildStaticThreeWayCmp`, etc.):
    // greedily align `flat_children` in order and tag newly introduced wrapper
    // slots with `step_origin` (`Exact` on the outer root, `Folded` on synthetic
    // inner glue).
    let mut out = Vec::with_capacity(slots.len());
    let mut child_idx = 0usize;
    for (si, tag) in slots.into_iter().enumerate() {
        if child_idx < flat_children.len() && flat_children[child_idx].matches_tag(&tag) {
            out.push(flat_children[child_idx].clone());
            child_idx += 1;
        } else {
            let w_orig = if si == 0 {
                step_origin
            } else {
                step_origin.map(TrackedOrigin::as_folded)
            };
            out.push(tag.into_tracked(w_orig));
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
pub(crate) struct BlockProvenance {
    pub(crate) stmts: Vec<(StmtProvKind, TrackedOrigin)>,
    pub(crate) exprs: Vec<(ExprProvKind, Option<TrackedOrigin>)>,
    pub(crate) ident_exprs: Vec<(String, Option<TrackedOrigin>)>,
}

impl BlockProvenance {
    pub(crate) fn extend_tracked_items(&mut self, items: Vec<TrackedProvItem>) {
        for item in items {
            match item {
                TrackedProvItem::Expr(k, orig) => self.exprs.push((k, orig)),
                TrackedProvItem::Ident(s, orig) => self.ident_exprs.push((s, orig)),
            }
        }
    }
}

/// Per-function flat instruction provenance table recorded in Stage A and
/// linearized along Stage B's block emission order (`#148`).
#[derive(Clone, Debug)]
pub(crate) struct FuncProvenance {
    pub(crate) func: FuncId,
    pub(crate) val_origins: HashMap<ValueId, TrackedOrigin>,
    pub(crate) phi_targets: HashMap<String, InstId>,
    pub(crate) closure_origins: HashMap<FuncId, TrackedOrigin>,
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
}

impl FuncProvenance {
    #[must_use]
    pub(crate) fn new(func: FuncId) -> Self {
        Self {
            func,
            val_origins: HashMap::new(),
            phi_targets: HashMap::new(),
            closure_origins: HashMap::new(),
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

    #[must_use]
    pub(crate) fn cursor(&self) -> FuncAnchorCursor {
        let mut stmts: HashMap<StmtProvKind, VecDeque<TrackedOrigin>> = HashMap::new();
        let mut exprs: HashMap<ExprProvKind, VecDeque<Option<TrackedOrigin>>> = HashMap::new();
        let mut ident_exprs: HashMap<String, VecDeque<Option<TrackedOrigin>>> = HashMap::new();

        let mut push_block = |bid: BlockId| {
            if let Some(bp) = self.per_block.get(&bid) {
                for (kind, orig) in &bp.stmts {
                    stmts.entry(kind.clone()).or_default().push_back(*orig);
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

        let lex_stores = self
            .lex_store_insts
            .iter()
            .map(|(k, v)| (k.clone(), v.iter().copied().collect()))
            .collect();
        let global_stores = self
            .global_store_insts
            .iter()
            .map(|(k, v)| (k.clone(), v.iter().copied().collect()))
            .collect();

        let entry_yields = self.fold_stats.gen_driver_entry + self.fold_stats.agen_entry;
        if !self.hbc_legacy_gen_folded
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
            phi_targets: self.phi_targets.clone(),
            closure_origins: self.closure_origins.clone(),
            class_origins: self.class_origins.clone(),
            stmts,
            exprs,
            ident_exprs,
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

/// Active per-function cursor consumed during Stage-C emission when
/// [`crate::EmitOptions::capture_anchors`] is `true`.
#[derive(Clone, Debug)]
pub(crate) struct FuncAnchorCursor {
    pub(crate) func: FuncId,
    val_origins: HashMap<ValueId, TrackedOrigin>,
    phi_targets: HashMap<String, InstId>,
    closure_origins: HashMap<FuncId, TrackedOrigin>,
    class_origins: HashMap<FuncId, TrackedOrigin>,
    stmts: HashMap<StmtProvKind, VecDeque<TrackedOrigin>>,
    exprs: HashMap<ExprProvKind, VecDeque<Option<TrackedOrigin>>>,
    ident_exprs: HashMap<String, VecDeque<Option<TrackedOrigin>>>,
    iter_inst_slots: Vec<Option<InstId>>,
    iter_inst_cursor: usize,
    iter_inst_index: HashMap<InstId, VecDeque<usize>>,
    prop_iter_insts: VecDeque<InstId>,
    rest_obj_insts: VecDeque<InstId>,
    lex_stores: HashMap<String, VecDeque<InstId>>,
    global_stores: HashMap<String, VecDeque<InstId>>,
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

impl FuncAnchorCursor {
    pub(crate) fn resolve_stmt(&mut self, stmt: &Stmt) -> Option<TrackedOrigin> {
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
                let mut orig = self.stmts.get_mut(&StmtProvKind::Return)?.pop_front()?;
                if self.fold_stats.async_driver > 0
                    || self.fold_stats.agen_returns > 0
                    || self.static_coro_folded
                {
                    orig = orig.as_folded();
                }
                Some(orig)
            }
            Stmt::Throw(_) => {
                let mut orig = self.stmts.get_mut(&StmtProvKind::Throw)?.pop_front()?;
                if self.fold_stats.async_driver > 0 || self.static_coro_folded {
                    orig = orig.as_folded();
                }
                Some(orig)
            }
            Stmt::Expr(e) => {
                if self.hbc_legacy_gen_folded
                    && matches!(e, Expr::Yield { .. })
                    && let Some(Some(vid)) = self.hbc_expr_stmt_yield_vals.pop_front()
                    && let Some(&orig) = self.val_origins.get(&vid)
                {
                    return Some(orig.as_folded());
                }
                if let Some(mut orig) = self
                    .stmts
                    .get_mut(&StmtProvKind::Expr)
                    .and_then(VecDeque::pop_front)
                {
                    if expr_is_stage_b_folded(e, &self.fold_stats) {
                        orig = orig.as_folded();
                    }
                    return Some(orig);
                }
                None
            }
            other => {
                let kind = StmtProvKind::of_stmt(other)?;
                if let Stmt::LexStore { name, .. } = other
                    && let Some(q) = self.lex_stores.get_mut(&crate::legalize::sanitize(name))
                {
                    let _ = q.pop_front();
                }
                if let Stmt::GlobalStore { name, .. } = other
                    && let Some(q) = self.global_stores.get_mut(name)
                {
                    let _ = q.pop_front();
                }
                self.stmts.get_mut(&kind)?.pop_front()
            }
        }
    }

    pub(crate) fn pop_cond_branch(&mut self, folded: bool) -> Option<TrackedOrigin> {
        let orig = self
            .stmts
            .get_mut(&StmtProvKind::CondBranch)
            .and_then(VecDeque::pop_front)?;
        Some(if folded { orig.as_folded() } else { orig })
    }

    pub(crate) fn pop_switch(&mut self) -> Option<TrackedOrigin> {
        if let Some(orig) = self
            .stmts
            .get_mut(&StmtProvKind::Switch)
            .and_then(VecDeque::pop_front)
        {
            return Some(orig);
        }
        self.pop_cond_branch(true)
    }

    fn consume_iter_inst(&mut self, iid: InstId) {
        if let Some(q) = self.iter_inst_index.get_mut(&iid)
            && let Some(slot) = q.pop_front()
            && let Some(cell) = self.iter_inst_slots.get_mut(slot)
        {
            *cell = None;
        }
    }

    fn pop_next_iter_inst(&mut self) -> Option<InstId> {
        while self.iter_inst_cursor < self.iter_inst_slots.len() {
            let idx = self.iter_inst_cursor;
            self.iter_inst_cursor += 1;
            if let Some(iid) = self.iter_inst_slots[idx].take() {
                if let Some(q) = self.iter_inst_index.get_mut(&iid) {
                    let _ = q.pop_front();
                }
                return Some(iid);
            }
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
        self.rest_obj_insts.pop_front().map(TrackedOrigin::folded)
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
        let clean = crate::legalize::sanitize(name);
        if let Some(iid) = self
            .lex_stores
            .get_mut(&clean)
            .and_then(VecDeque::pop_front)
        {
            let _ = self
                .stmts
                .get_mut(&StmtProvKind::LexStore(clean))
                .and_then(VecDeque::pop_front);
            return Some(TrackedOrigin::folded(iid));
        }
        if let Some(iid) = self
            .global_stores
            .get_mut(name)
            .and_then(VecDeque::pop_front)
        {
            let _ = self
                .stmts
                .get_mut(&StmtProvKind::GlobalStore(name.to_string()))
                .and_then(VecDeque::pop_front);
            return Some(TrackedOrigin::folded(iid));
        }
        None
    }

    pub(crate) fn pop_folded_assign(&mut self, target: &str) -> Option<TrackedOrigin> {
        if let Some(&phi_iid) = self.phi_targets.get(target) {
            return Some(TrackedOrigin::folded(phi_iid));
        }
        let clean = crate::legalize::sanitize(target);
        if let Some(iid) = self
            .lex_stores
            .get_mut(&clean)
            .and_then(VecDeque::pop_front)
        {
            let _ = self
                .stmts
                .get_mut(&StmtProvKind::LexStore(clean))
                .and_then(VecDeque::pop_front);
            return Some(TrackedOrigin::folded(iid));
        }
        None
    }

    pub(crate) fn resolve_expr(&mut self, expr: &Expr) -> Option<TrackedOrigin> {
        match expr {
            Expr::Temp { value, .. } => self.val_origins.get(value).copied(),
            Expr::Closure { body, .. } => self.closure_origins.get(body).copied(),
            Expr::Class { ctor, .. } => self.class_origins.get(ctor).copied(),
            Expr::Ident(name) => self.ident_exprs.get_mut(name)?.pop_front().flatten(),
            Expr::ObjectBuild { .. } => self
                .exprs
                .get_mut(&ExprProvKind::ObjectLit)
                .and_then(VecDeque::pop_front)
                .flatten()
                .map(TrackedOrigin::as_folded),
            Expr::ArrayBuild { .. } => self
                .exprs
                .get_mut(&ExprProvKind::ArrayLit)
                .and_then(VecDeque::pop_front)
                .flatten()
                .map(TrackedOrigin::as_folded),
            Expr::TaggedTemplate { .. } => self
                .exprs
                .get_mut(&ExprProvKind::Call)
                .and_then(VecDeque::pop_front)
                .flatten()
                .map(TrackedOrigin::as_folded),
            Expr::Logical { .. } | Expr::Conditional { .. } | Expr::OptionalChain { .. } => {
                self.pop_cond_branch(true)
            }
            Expr::YieldStar { .. } => match self.yield_star_modes.pop_front() {
                Some(crate::folds::YieldStarProvMode::FromIter {
                    iter_val,
                    internal_yields,
                }) => {
                    if let Some(yq) = self.exprs.get_mut(&ExprProvKind::Yield) {
                        for _ in 0..internal_yields {
                            let _ = yq.pop_front();
                        }
                    }
                    let orig = iter_val.and_then(|vid| self.val_origins.get(&vid).copied())?;
                    self.consume_iter_inst(orig.inst);
                    Some(orig.as_folded())
                }
                Some(crate::folds::YieldStarProvMode::FromYieldsOnly {
                    primary_yield_val,
                    internal_yields,
                }) => {
                    let mut first_yield_orig: Option<TrackedOrigin> = None;
                    if let Some(yq) = self.exprs.get_mut(&ExprProvKind::Yield) {
                        let drain_cnt = internal_yields.max(1);
                        for k in 0..drain_cnt {
                            let popped = yq.pop_front().flatten();
                            if k == 0 {
                                first_yield_orig = popped;
                            }
                        }
                    }
                    primary_yield_val
                        .and_then(|vid| self.val_origins.get(&vid).copied())
                        .or(first_yield_orig)
                        .map(TrackedOrigin::as_folded)
                }
                None if self.has_for_of_prov_queue => None,
                None => self
                    .pop_next_iter_inst()
                    .map(TrackedOrigin::folded)
                    .or_else(|| {
                        self.exprs
                            .get_mut(&ExprProvKind::Yield)
                            .and_then(VecDeque::pop_front)
                            .flatten()
                            .map(TrackedOrigin::as_folded)
                    }),
            },
            Expr::Yield { .. } => {
                if self.hbc_legacy_gen_folded {
                    let queued = self
                        .exprs
                        .get_mut(&ExprProvKind::Yield)
                        .and_then(VecDeque::pop_front)
                        .flatten();
                    if let Some((Some(vid), is_folded)) = self.hbc_plain_yield_vals.pop_front()
                        && let Some(&orig) = self.val_origins.get(&vid)
                    {
                        return Some(if is_folded { orig.as_folded() } else { orig });
                    }
                    if let Some(orig) = queued {
                        return Some(orig);
                    }
                }
                let mut orig = self
                    .exprs
                    .get_mut(&ExprProvKind::Yield)
                    .and_then(VecDeque::pop_front)
                    .flatten()
                    .or_else(|| {
                        self.exprs
                            .get_mut(&ExprProvKind::AsyncGeneratorResolve)
                            .and_then(VecDeque::pop_front)
                            .flatten()
                    })?;
                if self.fold_stats.gen_driver_sites > 0 || self.fold_stats.agen_yields > 0 {
                    orig = orig.as_folded();
                }
                Some(orig)
            }
            Expr::Await { .. } => {
                let mut orig = self
                    .exprs
                    .get_mut(&ExprProvKind::Await)
                    .and_then(VecDeque::pop_front)
                    .flatten()
                    .or_else(|| {
                        self.exprs
                            .get_mut(&ExprProvKind::EtsAsync)
                            .and_then(VecDeque::pop_front)
                            .flatten()
                    })?;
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
                self.exprs.get_mut(&kind)?.pop_front().flatten()
            }
        }
    }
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
}
