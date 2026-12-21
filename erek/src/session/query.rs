//! Interactive inspection, tree navigation, search, on-demand decompilation,
//! 3-way GUI [`SelectionQuery`] resolution, IR inspection, and `O(deg)`
//! cross-reference queries for `erek::session::Session` (`#148`).

use std::sync::Arc;

use erek_analysis::callgraph::CallEdgeKind;
use erek_decompile::{
    AnchorPrecision, AnchorTarget, DecompileStats, LineCol, LineColIndex, SourceAnchor,
    SplitFileKind, TextSpan,
};
use erek_ir::{BytecodeSpan, Dialect, FuncId, InstId};
use serde::{Deserialize, Serialize};

use crate::error::{ErekError, ErrorCode, ErrorStage, Result};
use crate::pipeline::taint::{LocReport, loc_report};

use super::budget::MemorySnapshot;
use super::handles::{
    DocumentKind, DocumentRef, FuncRef, InstRef, ModuleIndex, ScanId, SnapshotId,
};
use super::jobs::JobStatus;
use super::snapshot::{DisplayOverlaySet, Snapshot, SnapshotModule, base_emit_options_for_kind};

/// Wire-serializable bytecode container format tag.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BytecodeFormatTag {
    /// OpenHarmony ArkCompiler `.abc` container.
    Abc,
    /// Execution-form Meta Hermes `.hbc` bundle (`v84`–`v99`).
    Hbc,
    /// Delta-form Meta Hermes `.hbc` bundle (`~HBC_MAGIC`).
    HbcDelta,
}

impl From<erek_pkg::BytecodeKind> for BytecodeFormatTag {
    fn from(kind: erek_pkg::BytecodeKind) -> Self {
        match kind {
            erek_pkg::BytecodeKind::Abc => Self::Abc,
            erek_pkg::BytecodeKind::Hbc => Self::Hbc,
            erek_pkg::BytecodeKind::HbcDelta => Self::HbcDelta,
        }
    }
}

/// Wire-serializable semantic IR dialect tag.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DialectTag {
    /// Dynamic ECMAScript / TypeScript / ArkTS 1.0–1.1 / Hermes JS.
    DynamicEcma,
    /// Statically typed OpenHarmony ArkTS 1.2 (`static_core`).
    StaticArkTs,
}

impl From<Dialect> for DialectTag {
    fn from(d: Dialect) -> Self {
        match d {
            Dialect::DynamicEcma => Self::DynamicEcma,
            Dialect::StaticArkTS => Self::StaticArkTs,
        }
    }
}

/// Summary metadata of one lifted module inside a [`SnapshotSummary`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModuleSummary {
    /// Zero-based module slot inside the owning snapshot.
    pub index: ModuleIndex,
    /// Sanitized module name.
    pub name: String,
    /// Wire container format (`abc` or `hbc`).
    pub format: BytecodeFormatTag,
    /// Lifted IR dialect (`dynamic_ecma` or `static_ark_ts`).
    pub dialect: DialectTag,
    /// File/container provenance chain.
    pub provenance: String,
    /// Original raw bytecode payload size in bytes (released immediately after lift).
    pub input_bytes: u64,
    /// Approximate retained IR + index heap footprint in bytes.
    pub approx_heap_bytes: u64,
    /// Number of IR classes/records in `Module::classes`.
    pub classes: usize,
    /// Number of IR functions in `Module::functions`.
    pub functions: usize,
    /// Number of basic blocks across all functions.
    pub blocks: usize,
    /// Number of SSA instructions across all functions.
    pub instructions: usize,
    /// Number of planned `--split-modules` virtual files.
    pub split_files: usize,
    /// Whether `InstId -> BytecodeSpan` provenance was captured during lift.
    pub has_bytecode_spans: bool,
    /// Default entry-point function handle, if discovered.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub entry_function: Option<FuncRef>,
    /// Default entry-point display name (reflecting active display overlay).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub entry_name: Option<String>,
    /// Count of forensic recovery warnings emitted during decode/lift.
    pub forensic_warnings: usize,
}

/// Summary metadata of an opened or derived immutable snapshot.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SnapshotSummary {
    /// Session-scoped snapshot handle.
    pub snapshot: SnapshotId,
    /// Parent snapshot ID when created via `Session::derive_restored_snapshot`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parent_snapshot: Option<SnapshotId>,
    /// Top-level input path or logical source name.
    pub source_name: String,
    /// `true` when this snapshot's `.abc` IR arenas were semantically restored
    /// via `NameCache::apply_to_module`.
    pub semantic_restored: bool,
    /// Monotonic epoch of the active zero-relift display [`erek_ir::SymbolOverlay`].
    pub display_overlay_epoch: u64,
    /// Whether an active non-empty display `NameCache` is attached.
    pub has_display_overlay: bool,
    /// Logical sum of per-module and display-overlay heap bytes for this
    /// snapshot view (`Arc`-shared modules or `NameCache` tables attached to
    /// multiple snapshots are reported in each snapshot's logical summary;
    /// consult [`SessionStatus::memory`] for deduplicated physical reservation).
    pub approx_heap_bytes: u64,
    /// Ordered module summaries in deterministic archive order.
    pub modules: Vec<ModuleSummary>,
}

/// Point-in-time status of an interactive [`super::Session`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionStatus {
    /// Soft-budget admission controller byte counters.
    pub memory: MemorySnapshot,
    /// Count of currently open snapshots.
    pub live_snapshots: usize,
    /// Count of currently retained completed taint scans.
    pub live_scans: usize,
    /// Count of asynchronous taint jobs currently in `Running` state.
    pub running_jobs: usize,
    /// Total background jobs tracked in the job table.
    pub total_jobs: usize,
    /// Summaries of all currently open snapshots in deterministic ID order.
    pub snapshots: Vec<SnapshotSummary>,
    /// Retained completed taint scan handles in deterministic ID order.
    pub scans: Vec<ScanId>,
    /// Current status of all tracked background jobs in deterministic ID order.
    pub jobs: Vec<JobStatus>,
}

/// Wire-serializable tag for [`SplitFileKind`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SplitFileKindTag {
    /// ECMAScript module record (`import` / `export` metadata present).
    Module,
    /// Script / CommonJS record without ES module metadata.
    Script,
    /// Bundled JSON asset record.
    Json,
}

impl From<SplitFileKind> for SplitFileKindTag {
    fn from(k: SplitFileKind) -> Self {
        match k {
            SplitFileKind::Module => Self::Module,
            SplitFileKind::Script => Self::Script,
            SplitFileKind::Json => Self::Json,
        }
    }
}

/// One virtual file entry in a module's `--split-modules` tree.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SplitEntrySummary {
    /// Stable virtual document handle (`entry_index` invariant under display overlays).
    pub document: DocumentRef,
    /// Safe POSIX relative path (reflecting active display overlay path restoration).
    pub rel_path: String,
    /// Record kind (`module`, `script`, or `json`).
    pub kind: SplitFileKindTag,
    /// Owning `ClassId` index in `Module::classes`.
    pub class_index: u32,
}

/// Summary of one function in a [`ClassSummary`] / [`ModuleTree`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FunctionSummary {
    /// Merge-safe function handle.
    pub func: FuncRef,
    /// Display name (symbolicated when a display overlay or semantic restoration is active).
    pub name: String,
    /// Raw IR symbol name in `FunctionData::name`.
    pub raw_name: String,
    /// Enclosing `ClassId` index.
    pub class_index: u32,
    /// Whether this function is an external (bodiless) declaration.
    pub is_external: bool,
    /// Number of basic blocks.
    pub blocks: usize,
    /// Number of SSA instructions across all blocks of this function.
    pub instructions: usize,
}

/// Summary of one class / module record and its member functions in [`ModuleTree`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClassSummary {
    /// Owning module index.
    pub module: ModuleIndex,
    /// `ClassId` index in `Module::classes`.
    pub class_index: u32,
    /// Class display name.
    pub name: String,
    /// Class descriptor (`L...;`).
    pub descriptor: String,
    /// Whether the class carries `Modifiers::EXTERNAL`.
    pub is_external: bool,
    /// Functions owned by this class in deterministic `FuncId` order.
    pub functions: Vec<FunctionSummary>,
}

/// Hierarchical navigation tree of one module inside a snapshot (`erek_tree`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModuleTree {
    /// Owning snapshot handle.
    pub snapshot: SnapshotId,
    /// Module index within `snapshot`.
    pub module: ModuleIndex,
    /// Sanitized module name.
    pub name: String,
    /// Display overlay epoch under which paths and function names were resolved.
    pub overlay_epoch: u64,
    /// Whole-module single-file document handle.
    pub single_document: DocumentRef,
    /// Planned `--split-modules` virtual files in deterministic class order.
    pub split_files: Vec<SplitEntrySummary>,
    /// IR classes and their owned functions in deterministic `ClassId` order.
    pub classes: Vec<ClassSummary>,
}

/// String matching mode for [`SearchQuery`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SearchMatchMode {
    /// ASCII/Unicode case-insensitive substring match (`pattern.to_lowercase()`).
    #[default]
    CaseInsensitiveSubstring,
    /// Case-sensitive substring match.
    Substring,
    /// Exact string equality.
    Exact,
}

/// Entity domain searched by [`SearchQuery`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SearchDomain {
    /// Function display and raw names.
    Functions,
    /// Class names and descriptors.
    Classes,
    /// Planned `--split-modules` relative file paths.
    SplitFiles,
    /// String constants in `Module::consts`.
    Strings,
    /// ES module `import` and `export` specifiers/bindings.
    ImportsExports,
}

/// Structured search request executed by [`super::Session::search`] (`erek_search`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SearchQuery {
    /// Non-empty search needle.
    pub pattern: String,
    /// String comparison mode (`CaseInsensitiveSubstring` by default).
    #[serde(default)]
    pub mode: SearchMatchMode,
    /// Optional single-module filter (`None` searches all modules in archive order).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub module: Option<ModuleIndex>,
    /// Domains to search (empty = search all [`SearchDomain`]s).
    #[serde(default)]
    pub domains: Vec<SearchDomain>,
    /// Maximum number of hits to return (`0` returns `0` hits; defaults to `200`).
    #[serde(default = "default_search_limit")]
    pub limit: usize,
}

const fn default_search_limit() -> usize {
    200
}

impl SearchQuery {
    /// Construct a default case-insensitive substring [`SearchQuery`] (`limit = 200`).
    #[must_use]
    pub fn new(pattern: impl Into<String>) -> Self {
        Self {
            pattern: pattern.into(),
            mode: SearchMatchMode::CaseInsensitiveSubstring,
            module: None,
            domains: Vec::new(),
            limit: default_search_limit(),
        }
    }
}

/// Entity category of one [`SearchHit`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SearchHitKind {
    /// Matched an IR function.
    Function,
    /// Matched an IR class / record.
    Class,
    /// Matched a planned `--split-modules` virtual file path.
    SplitFile,
    /// Matched a constant-pool string literal.
    StringConst,
    /// Matched an ES module import binding or specifier.
    ModuleImport,
    /// Matched an ES module export binding or specifier.
    ModuleExport,
}

/// One deterministic search match returned by [`super::Session::search`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SearchHit {
    /// Matched entity category.
    pub kind: SearchHitKind,
    /// Owning module index.
    pub module: ModuleIndex,
    /// Primary matched symbol, path, or literal string.
    pub label: String,
    /// Optional secondary context (e.g. raw obfuscated name, descriptor, or module specifier).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
    /// Target function handle when `kind == SearchHitKind::Function`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub func: Option<FuncRef>,
    /// Target virtual document handle when `kind == SearchHitKind::SplitFile`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub document: Option<DocumentRef>,
    /// Enclosing or matched `ClassId` index, when applicable.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub class_index: Option<u32>,
}

/// Per-render options for [`super::Session::decompile_document`] and
/// [`super::Session::decompile_function`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionDecompileOptions {
    /// Emit TypeScript annotations where IR signature metadata is present.
    #[serde(default)]
    pub ts: bool,
    /// Emit `// line N` comments before located statements.
    #[serde(default)]
    pub line_anchors: bool,
    /// Append a top-level entry-point invocation (`func_main_0.call(this);`).
    #[serde(default)]
    pub call_entry: bool,
    /// Enable OpenHarmony ArkUI `@Component struct` syntax sugar (`.abc` modules only).
    #[serde(default)]
    pub arkui: bool,
    /// Retain `/* elided ... */` diagnostic guard comments.
    #[serde(default)]
    pub guard_comments: bool,
    /// Capture 3-way [`ScopedAnchor`] spans (`true` by default for GUI/MCP navigation).
    #[serde(default = "default_true")]
    pub capture_anchors: bool,
    /// Apply the snapshot's active zero-relift display [`erek_ir::SymbolOverlay`] (`true` by default).
    #[serde(default = "default_true")]
    pub use_display_overlay: bool,
}

const fn default_true() -> bool {
    true
}

impl Default for SessionDecompileOptions {
    fn default() -> Self {
        Self {
            ts: false,
            line_anchors: false,
            call_entry: false,
            arkui: false,
            guard_comments: false,
            capture_anchors: true,
            use_display_overlay: true,
        }
    }
}

/// Wire-serializable mirror of [`AnchorPrecision`], ordered from most specific
/// (`Exact`) to broadest (`FunctionHeader`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AnchorPrecisionTag {
    /// 1-to-1 single-instruction statement or expression mapping.
    Exact,
    /// Multi-instruction Stage-A or Stage-B folded/desugared construct.
    Folded,
    /// Function, method, constructor, accessor, or component declaration header.
    FunctionHeader,
}

impl From<AnchorPrecision> for AnchorPrecisionTag {
    fn from(p: AnchorPrecision) -> Self {
        match p {
            AnchorPrecision::Exact => Self::Exact,
            AnchorPrecision::Folded => Self::Folded,
            AnchorPrecision::FunctionHeader => Self::FunctionHeader,
        }
    }
}

/// Merge-safe IR entity targeted by a [`ScopedAnchor`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ScopedAnchorTarget {
    /// Function, method, constructor, accessor, or component header.
    Function {
        /// Target function handle.
        func: FuncRef,
    },
    /// Statement or expression attributed to `inst`.
    Instruction {
        /// Target instruction handle (`func` + pre-merge `inst`).
        inst: InstRef,
    },
}

impl ScopedAnchorTarget {
    /// Enclosing [`FuncRef`] of this anchor target.
    #[must_use]
    #[inline]
    pub const fn func_ref(self) -> FuncRef {
        match self {
            Self::Function { func } => func,
            Self::Instruction { inst } => inst.func,
        }
    }
}

/// Merge-safe method-relative `[start_pc, end_pc)` bytecode range.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ScopedBytecodeSpan {
    /// Owning function handle.
    pub func: FuncRef,
    /// Inclusive method-relative start bytecode offset.
    pub start_pc: u32,
    /// Exclusive method-relative end bytecode offset (`>= start_pc`).
    pub end_pc: u32,
}

impl ScopedBytecodeSpan {
    pub(crate) const fn from_ir(
        snapshot: SnapshotId,
        module: ModuleIndex,
        bs: BytecodeSpan,
    ) -> Self {
        Self {
            func: FuncRef {
                snapshot,
                module,
                index: bs.function.raw(),
            },
            start_pc: bs.start_pc,
            end_pc: bs.end_pc,
        }
    }

    /// Return `true` when `pc` falls inside `[start_pc, end_pc)` (or equals a
    /// zero-width marker `start_pc == end_pc == pc`).
    #[must_use]
    #[inline]
    pub const fn covers_pc(self, func: FuncRef, pc: u32) -> bool {
        self.func.snapshot.0.get() == func.snapshot.0.get()
            && self.func.module.0 == func.module.0
            && self.func.index == func.index
            && pc >= self.start_pc
            && (pc < self.end_pc || (self.start_pc == self.end_pc && pc == self.start_pc))
    }
}

/// Wire-serializable UTF-8 byte span `[start, end)` paired with zero-based
/// UTF-16 `(line, utf16_col)` endpoints, [`ScopedAnchorTarget`], and optional
/// [`ScopedBytecodeSpan`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScopedAnchor {
    /// Inclusive UTF-8 start byte offset in [`RenderedDocument::text`].
    pub utf8_start: u32,
    /// Exclusive UTF-8 end byte offset in [`RenderedDocument::text`].
    pub utf8_end: u32,
    /// Zero-based UTF-16 `(line, utf16_col)` of `utf8_start`.
    pub start_line: u32,
    /// Zero-based UTF-16 column of `utf8_start`.
    pub start_utf16_col: u32,
    /// Zero-based UTF-16 `(line, utf16_col)` of `utf8_end`.
    pub end_line: u32,
    /// Zero-based UTF-16 column of `utf8_end`.
    pub end_utf16_col: u32,
    /// Merge-safe IR function or instruction target.
    pub target: ScopedAnchorTarget,
    /// Attribution precision (`exact`, `folded`, or `function_header`).
    pub precision: AnchorPrecisionTag,
    /// Optional method-relative bytecode PC range.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bytecode_span: Option<ScopedBytecodeSpan>,
}

impl ScopedAnchor {
    /// Borrow the half-open UTF-8 [`TextSpan`] `[utf8_start, utf8_end)`.
    #[must_use]
    #[inline]
    pub const fn text_span(&self) -> TextSpan {
        TextSpan::new(self.utf8_start, self.utf8_end)
    }

    /// Zero-based UTF-16 start [`LineCol`].
    #[must_use]
    #[inline]
    pub const fn start_line_col(&self) -> LineCol {
        LineCol::new(self.start_line, self.start_utf16_col)
    }

    /// Zero-based UTF-16 end [`LineCol`].
    #[must_use]
    #[inline]
    pub const fn end_line_col(&self) -> LineCol {
        LineCol::new(self.end_line, self.end_utf16_col)
    }
}

/// Decompiled virtual document or single-function view stamped with its
/// display-overlay epoch, pre-indexed UTF-16 [`LineColIndex`], and 3-way
/// [`ScopedAnchor`] table (`#148`).
#[derive(Clone, Debug, Serialize)]
pub struct RenderedDocument {
    /// Owning virtual document handle when rendered via [`super::Session::decompile_document`].
    #[serde(skip_serializing_if = "Option::is_none")]
    pub document: Option<DocumentRef>,
    /// Target function handle when rendered via [`super::Session::decompile_function`].
    #[serde(skip_serializing_if = "Option::is_none")]
    pub function: Option<FuncRef>,
    /// Relative POSIX path for split-file documents (reflecting active display overlay).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rel_path: Option<String>,
    /// Display-overlay epoch active when this document was rendered.
    pub overlay_epoch: u64,
    /// Emitted JavaScript / TypeScript / ArkTS / JSON text.
    pub text: String,
    #[serde(skip)]
    line_index: LineColIndex,
    /// Sorted 3-way source/IR/bytecode anchors within `text`.
    pub anchors: Vec<ScopedAnchor>,
    /// Count of fallback comments emitted (`DecompileStats::total_fallbacks()`).
    pub fallback_comments: usize,
    /// Count of elided runtime-guard markers (`DecompileStats::elided_comments`).
    pub elided_comments: usize,
}

/// Five-coordinate GUI / editor selection query resolved against a [`RenderedDocument`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SelectionQuery {
    /// Lookup by UTF-8 byte offset in [`RenderedDocument::text`].
    Utf8Offset {
        /// UTF-8 byte offset (clamped safely on out-of-range or interior bytes).
        byte_offset: u32,
    },
    /// Lookup by zero-based `(line, utf16_col)` editor cursor position.
    Utf16LineCol {
        /// Zero-based line index.
        line: u32,
        /// Zero-based UTF-16 code-unit column offset.
        utf16_col: u32,
    },
    /// Lookup all text/bytecode spans belonging to `func` (header preferred as `primary_anchor`).
    Function {
        /// Target function handle.
        func: FuncRef,
    },
    /// Lookup all text/bytecode spans attributed to `inst`.
    Instruction {
        /// Target instruction handle.
        inst: InstRef,
    },
    /// Lookup all text/IR spans covering method-relative bytecode `pc` in `func`.
    BytecodePc {
        /// Target function handle.
        func: FuncRef,
        /// Method-relative bytecode offset.
        pc: u32,
    },
}

/// Three-way selection resolution result returned by [`RenderedDocument::resolve_selection`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResolvedSelection {
    /// Display-overlay epoch of the [`RenderedDocument`] against which this selection resolved.
    pub overlay_epoch: u64,
    /// Canonical UTF-8 byte offset (cursor offset for text queries, or `primary_anchor.utf8_start`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub utf8_offset: Option<u32>,
    /// Canonical zero-based UTF-16 `(line, utf16_col)` corresponding to `utf8_offset`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub line: Option<u32>,
    /// Zero-based UTF-16 column corresponding to `utf8_offset`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub utf16_col: Option<u32>,
    /// Most specific matching [`ScopedAnchor`], if any.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub primary_anchor: Option<ScopedAnchor>,
    /// All matching [`ScopedAnchor`]s in document order (containing stack for
    /// text cursor queries, or all emitted sites for IR/PC queries).
    pub matching_anchors: Vec<ScopedAnchor>,
}

pub(crate) struct RenderOrigin {
    pub(crate) snapshot: SnapshotId,
    pub(crate) module: ModuleIndex,
    pub(crate) document: Option<DocumentRef>,
    pub(crate) function: Option<FuncRef>,
    pub(crate) rel_path: Option<String>,
    pub(crate) overlay_epoch: u64,
}

impl RenderedDocument {
    pub(crate) fn from_decompiled(
        origin: RenderOrigin,
        text: String,
        raw_anchors: &[SourceAnchor],
        stats: &DecompileStats,
    ) -> Self {
        let RenderOrigin {
            snapshot,
            module,
            document,
            function,
            rel_path,
            overlay_epoch,
        } = origin;
        let line_index = LineColIndex::new(&text);
        let anchors = raw_anchors
            .iter()
            .map(|a| {
                let start_lc = line_index.byte_offset_to_line_col(&text, a.text_span.start);
                let end_lc = line_index.byte_offset_to_line_col(&text, a.text_span.end);
                let target = match a.target {
                    AnchorTarget::Function(fid) => ScopedAnchorTarget::Function {
                        func: FuncRef {
                            snapshot,
                            module,
                            index: fid.raw(),
                        },
                    },
                    AnchorTarget::Instruction { func, inst } => ScopedAnchorTarget::Instruction {
                        inst: InstRef {
                            func: FuncRef {
                                snapshot,
                                module,
                                index: func.raw(),
                            },
                            inst: inst.raw(),
                        },
                    },
                };
                ScopedAnchor {
                    utf8_start: a.text_span.start,
                    utf8_end: a.text_span.end,
                    start_line: start_lc.line,
                    start_utf16_col: start_lc.utf16_col,
                    end_line: end_lc.line,
                    end_utf16_col: end_lc.utf16_col,
                    target,
                    precision: AnchorPrecisionTag::from(a.precision),
                    bytecode_span: a
                        .bytecode_span
                        .map(|bs| ScopedBytecodeSpan::from_ir(snapshot, module, bs)),
                }
            })
            .collect();
        let fallback_comments: usize = stats.fallback_comments.values().copied().sum();
        let elided_comments: usize = stats.elided_comments.values().copied().sum();
        Self {
            document,
            function,
            rel_path,
            overlay_epoch,
            text,
            line_index,
            anchors,
            fallback_comments,
            elided_comments,
        }
    }

    /// Borrow the pre-indexed `O(N)` UTF-8 ↔ UTF-16 [`LineColIndex`] of [`Self::text`].
    #[must_use]
    #[inline]
    pub fn line_index(&self) -> &LineColIndex {
        &self.line_index
    }

    /// Approximate retained heap byte footprint of this [`RenderedDocument`]
    /// (`text`, `anchors`, `rel_path`, and [`LineColIndex`] line metadata).
    #[must_use]
    pub fn approx_heap_bytes(&self) -> u64 {
        let text_bytes = self.text.capacity() as u64;
        let anchor_bytes = (self.anchors.capacity() as u64)
            .saturating_mul(std::mem::size_of::<ScopedAnchor>() as u64);
        let rel_bytes = self.rel_path.as_ref().map_or(0, |s| s.capacity() as u64);
        let line_bytes = (self.line_index.line_count() as u64).saturating_mul(12);
        text_bytes
            .saturating_add(anchor_bytes)
            .saturating_add(rel_bytes)
            .saturating_add(line_bytes)
    }

    /// Resolve a 5-way [`SelectionQuery`] (`Utf8Offset`, `Utf16LineCol`,
    /// `Function`, `Instruction`, or `BytecodePc`) across UTF-8/UTF-16 source
    /// coordinates, scoped IR handles, and bytecode PC spans.
    #[must_use]
    pub fn resolve_selection(&self, query: SelectionQuery) -> ResolvedSelection {
        match query {
            SelectionQuery::Utf8Offset { byte_offset } => self.resolve_byte_offset(byte_offset),
            SelectionQuery::Utf16LineCol { line, utf16_col } => {
                let off = self
                    .line_index
                    .line_col_to_byte_offset(&self.text, LineCol::new(line, utf16_col));
                self.resolve_byte_offset(off)
            }
            SelectionQuery::Function { func } => {
                let matching: Vec<ScopedAnchor> = self
                    .anchors
                    .iter()
                    .copied()
                    .filter(|a| a.target.func_ref() == func)
                    .collect();
                let primary = matching
                    .iter()
                    .copied()
                    .find(|a| matches!(a.target, ScopedAnchorTarget::Function { .. }))
                    .or_else(|| matching.first().copied());
                self.selection_from_primary(primary, matching)
            }
            SelectionQuery::Instruction { inst } => {
                let matching: Vec<ScopedAnchor> = self
                    .anchors
                    .iter()
                    .copied()
                    .filter(|a| {
                        matches!(a.target, ScopedAnchorTarget::Instruction { inst: i } if i == inst)
                    })
                    .collect();
                let primary = matching
                    .iter()
                    .copied()
                    .min_by_key(|a| (a.precision, a.text_span().len()));
                self.selection_from_primary(primary, matching)
            }
            SelectionQuery::BytecodePc { func, pc } => {
                let matching: Vec<ScopedAnchor> = self
                    .anchors
                    .iter()
                    .copied()
                    .filter(|a| a.bytecode_span.is_some_and(|bs| bs.covers_pc(func, pc)))
                    .collect();
                let primary = matching
                    .iter()
                    .copied()
                    .min_by_key(|a| (a.precision, a.text_span().len()));
                self.selection_from_primary(primary, matching)
            }
        }
    }

    fn resolve_byte_offset(&self, raw_offset: u32) -> ResolvedSelection {
        let lc = self
            .line_index
            .byte_offset_to_line_col(&self.text, raw_offset);
        let clamped_off = self.line_index.line_col_to_byte_offset(&self.text, lc);
        let matching: Vec<ScopedAnchor> = self
            .anchors
            .iter()
            .copied()
            .filter(|a| {
                a.text_span().contains_offset(raw_offset)
                    || a.text_span().contains_offset(clamped_off)
            })
            .collect();
        let primary = matching
            .iter()
            .copied()
            .min_by_key(|a| (a.text_span().len(), a.precision));
        ResolvedSelection {
            overlay_epoch: self.overlay_epoch,
            utf8_offset: Some(clamped_off),
            line: Some(lc.line),
            utf16_col: Some(lc.utf16_col),
            primary_anchor: primary,
            matching_anchors: matching,
        }
    }

    fn selection_from_primary(
        &self,
        primary: Option<ScopedAnchor>,
        matching: Vec<ScopedAnchor>,
    ) -> ResolvedSelection {
        match primary {
            Some(p) => ResolvedSelection {
                overlay_epoch: self.overlay_epoch,
                utf8_offset: Some(p.utf8_start),
                line: Some(p.start_line),
                utf16_col: Some(p.start_utf16_col),
                primary_anchor: Some(p),
                matching_anchors: matching,
            },
            None => ResolvedSelection {
                overlay_epoch: self.overlay_epoch,
                utf8_offset: None,
                line: None,
                utf16_col: None,
                primary_anchor: None,
                matching_anchors: matching,
            },
        }
    }
}

/// Structured SSA IR view of one function (`erek_inspect_ir`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FunctionIrView {
    /// Function handle.
    pub func: FuncRef,
    /// Display function name (reflecting active display overlay).
    pub name: String,
    /// Raw IR function name.
    pub raw_name: String,
    /// IR dialect (`dynamic_ecma` or `static_ark_ts`).
    pub dialect: DialectTag,
    /// Whether this function is an external declaration.
    pub is_external: bool,
    /// Parameter SSA value IDs (`v<N>`).
    pub params: Vec<u32>,
    /// Leading implicit frame slots (`[func][new.target][this]` / `[this]` / `[]`).
    pub implicit_param_slots: usize,
    /// Ordered basic blocks of this function.
    pub blocks: Vec<BlockIrView>,
}

/// Structured SSA IR view of one basic block inside [`FunctionIrView`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BlockIrView {
    /// `BlockId` arena index.
    pub block: u32,
    /// Normal + exceptional predecessor `BlockId` indices.
    pub preds: Vec<u32>,
    /// Normal + exceptional successor `BlockId` indices.
    pub succs: Vec<u32>,
    /// Ordered instructions inside this basic block.
    pub instructions: Vec<InstIrView>,
}

/// Structured SSA IR view of one instruction inside [`BlockIrView`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct InstIrView {
    /// Scoped instruction handle.
    pub inst: InstRef,
    /// Produced SSA result `ValueId` index (`None` for void/terminator instructions).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub result: Option<u32>,
    /// Rendered SSA operation text.
    pub op: String,
    /// Optional 1-based source location.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub location: Option<LocReport>,
    /// Optional method-relative bytecode PC span.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bytecode_span: Option<ScopedBytecodeSpan>,
}

/// Cross-reference edge classification in [`XrefSite`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum XrefKind {
    /// Direct static/known call edge (`CallEdgeKind::Direct`).
    DirectCall,
    /// Indirect/closure/virtual call resolved via value-flow (`CallEdgeKind::ResolvedValueFlow`).
    ResolvedIndirectCall,
    /// Unresolved dynamic call site (`CallEdgeKind::UnknownCallees`, outgoing `callees` only).
    UnknownCalleeCall,
    /// Constant-pool `ConstView::MethodRef` closure/class/object reference site.
    ConstMethodRef,
}

/// One incoming (`callers` / `const_refs`) or outgoing (`callees`) cross-reference site.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct XrefSite {
    /// Edge category.
    pub kind: XrefKind,
    /// Call or constant-reference instruction site.
    pub site: InstRef,
    /// Peer function (`caller` for incoming xrefs; `callee` for outgoing xrefs when known).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub peer_func: Option<FuncRef>,
    /// Peer function display name, when known.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub peer_name: Option<String>,
    /// Whether call-target resolution at `site` is complete.
    pub resolution_complete: bool,
    /// Optional 1-based source location of `site`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub location: Option<LocReport>,
    /// Optional bytecode PC span of `site`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bytecode_span: Option<ScopedBytecodeSpan>,
}

/// Bidirectional `O(deg)` cross-references for a target [`FuncRef`] (`erek_xrefs`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FunctionXrefs {
    /// Target function handle.
    pub target: FuncRef,
    /// Target function display name.
    pub target_name: String,
    /// Incoming call sites invoking `target` (direct and resolved value-flow).
    pub callers: Vec<XrefSite>,
    /// Incoming instruction sites referencing `target` via `ConstView::MethodRef`
    /// (closures, class method tables, literal buffers).
    pub method_refs: Vec<XrefSite>,
    /// Outgoing call sites inside `target`'s body.
    pub callees: Vec<XrefSite>,
}

// ── Query execution helpers (all run lock-free over `Arc<Snapshot>` + `Arc<DisplayOverlaySet>`) ──

pub(crate) fn build_snapshot_summary(
    snap: &Snapshot,
    overlay: &DisplayOverlaySet,
) -> SnapshotSummary {
    let modules = snap
        .modules
        .iter()
        .enumerate()
        .map(|(mi, m)| {
            let mod_idx = ModuleIndex::new(mi as u32);
            let split_files = overlay.module_view(mod_idx).map_or_else(
                || m.base_prepared.split_plan().len(),
                |v| v.prepared.split_plan().len(),
            );
            let entry_fid = m.entry_fid;
            let entry_function = entry_fid.map(|fid| FuncRef {
                snapshot: snap.id,
                module: mod_idx,
                index: fid.raw(),
            });
            let entry_name = entry_fid.map(|fid| overlay.func_display_name(mod_idx, m, fid));
            ModuleSummary {
                index: mod_idx,
                name: m.name.clone(),
                format: BytecodeFormatTag::from(m.kind),
                dialect: DialectTag::from(m.ir.dialect),
                provenance: m.provenance.clone(),
                input_bytes: m.input_bytes,
                approx_heap_bytes: m.approx_bytes,
                classes: m.ir.classes.len(),
                functions: m.ir.functions.len(),
                blocks: m.total_blocks,
                instructions: m.total_instructions,
                split_files,
                has_bytecode_spans: m.bytecode_spans.is_some(),
                entry_function,
                entry_name,
                forensic_warnings: m.forensic_warnings.len(),
            }
        })
        .collect();
    SnapshotSummary {
        snapshot: snap.id,
        parent_snapshot: snap.parent_snapshot,
        source_name: snap.source_name.clone(),
        semantic_restored: snap.semantic_restored,
        display_overlay_epoch: overlay.epoch,
        has_display_overlay: overlay.retained_nc.is_some(),
        approx_heap_bytes: snap
            .approx_heap_bytes()
            .saturating_add(overlay.approx_bytes),
        modules,
    }
}

pub(crate) fn build_module_tree(
    snap: &Snapshot,
    mod_idx: ModuleIndex,
    m: &SnapshotModule,
    overlay: &DisplayOverlaySet,
) -> ModuleTree {
    let prepared = overlay
        .module_view(mod_idx)
        .map_or(&m.base_prepared, |v| &v.prepared);
    let split_files = prepared
        .split_plan()
        .iter()
        .enumerate()
        .map(|(ei, pf)| SplitEntrySummary {
            document: DocumentRef {
                snapshot: snap.id,
                module: mod_idx,
                kind: DocumentKind::SplitEntry {
                    entry_index: ei as u32,
                },
            },
            rel_path: pf.rel_path.clone(),
            kind: SplitFileKindTag::from(pf.kind),
            class_index: pf.class_id.raw(),
        })
        .collect();

    let mut funcs_by_class: Vec<Vec<FunctionSummary>> = vec![Vec::new(); m.ir.classes.len()];
    for (fi, fd) in m.ir.functions.iter().enumerate() {
        let fid = FuncId::new(fi as u32);
        let raw_name = m.ir.sym.resolve(fd.name).unwrap_or("<unnamed>").to_owned();
        let name = overlay.func_display_name(mod_idx, m, fid);
        let instructions: usize = fd
            .blocks
            .iter()
            .filter_map(|&bid| m.ir.block(bid))
            .map(|bb| bb.insts.len())
            .sum();
        let summary = FunctionSummary {
            func: FuncRef {
                snapshot: snap.id,
                module: mod_idx,
                index: fid.raw(),
            },
            name,
            raw_name,
            class_index: fd.class_id.raw(),
            is_external: fd.is_external,
            blocks: fd.blocks.len(),
            instructions,
        };
        if let Some(bucket) = funcs_by_class.get_mut(fd.class_id.index()) {
            bucket.push(summary);
        }
    }

    let classes =
        m.ir.classes
            .iter()
            .enumerate()
            .zip(funcs_by_class)
            .map(|((ci, cls), functions)| ClassSummary {
                module: mod_idx,
                class_index: ci as u32,
                name: m.ir.sym.resolve(cls.name).unwrap_or("").to_owned(),
                descriptor: m.ir.sym.resolve(cls.descriptor).unwrap_or("").to_owned(),
                is_external: cls.modifiers.contains(erek_ir::Modifiers::EXTERNAL),
                functions,
            })
            .collect();

    ModuleTree {
        snapshot: snap.id,
        module: mod_idx,
        name: m.name.clone(),
        overlay_epoch: overlay.epoch,
        single_document: DocumentRef {
            snapshot: snap.id,
            module: mod_idx,
            kind: DocumentKind::SingleModule,
        },
        split_files,
        classes,
    }
}

struct Matcher {
    mode: SearchMatchMode,
    needle: String,
    needle_lower: String,
}

impl Matcher {
    fn new(pattern: &str, mode: SearchMatchMode) -> Self {
        let needle_lower = match mode {
            SearchMatchMode::CaseInsensitiveSubstring => pattern.to_lowercase(),
            SearchMatchMode::Substring | SearchMatchMode::Exact => String::new(),
        };
        Self {
            mode,
            needle: pattern.to_owned(),
            needle_lower,
        }
    }

    fn matches(&self, candidate: &str) -> bool {
        if self.needle.is_empty() {
            return false;
        }
        match self.mode {
            SearchMatchMode::Exact => candidate == self.needle,
            SearchMatchMode::Substring => candidate.contains(&self.needle),
            SearchMatchMode::CaseInsensitiveSubstring => {
                if self.needle.is_ascii() && candidate.is_ascii() {
                    candidate
                        .as_bytes()
                        .windows(self.needle.len())
                        .any(|w| w.eq_ignore_ascii_case(self.needle.as_bytes()))
                } else {
                    candidate.to_lowercase().contains(&self.needle_lower)
                }
            }
        }
    }
}

pub(crate) fn execute_search(
    snap: &Snapshot,
    overlay: &DisplayOverlaySet,
    query: &SearchQuery,
) -> Result<Vec<SearchHit>> {
    if let Some(mod_idx) = query.module {
        let _ = snap.module(mod_idx)?;
    }
    if query.limit == 0 || query.pattern.is_empty() {
        return Ok(Vec::new());
    }
    let all_domains = query.domains.is_empty();
    let want = |d: SearchDomain| all_domains || query.domains.contains(&d);
    let matcher = Matcher::new(&query.pattern, query.mode);
    let mut hits = Vec::new();

    for (mi, m) in snap.modules.iter().enumerate() {
        let mod_idx = ModuleIndex::new(mi as u32);
        if query.module.is_some_and(|only| only != mod_idx) {
            continue;
        }

        if want(SearchDomain::SplitFiles) {
            let prepared = overlay
                .module_view(mod_idx)
                .map_or(&m.base_prepared, |v| &v.prepared);
            for (ei, pf) in prepared.split_plan().iter().enumerate() {
                if matcher.matches(&pf.rel_path) {
                    hits.push(SearchHit {
                        kind: SearchHitKind::SplitFile,
                        module: mod_idx,
                        label: pf.rel_path.clone(),
                        detail: m
                            .ir
                            .class(pf.class_id)
                            .and_then(|c| m.ir.sym.resolve(c.descriptor))
                            .map(str::to_owned),
                        func: None,
                        document: Some(DocumentRef {
                            snapshot: snap.id,
                            module: mod_idx,
                            kind: DocumentKind::SplitEntry {
                                entry_index: ei as u32,
                            },
                        }),
                        class_index: Some(pf.class_id.raw()),
                    });
                    if hits.len() >= query.limit {
                        return Ok(hits);
                    }
                }
            }
        }

        if want(SearchDomain::Classes) {
            for (ci, cls) in m.ir.classes.iter().enumerate() {
                let name = m.ir.sym.resolve(cls.name).unwrap_or("");
                let desc = m.ir.sym.resolve(cls.descriptor).unwrap_or("");
                if matcher.matches(name) || matcher.matches(desc) {
                    hits.push(SearchHit {
                        kind: SearchHitKind::Class,
                        module: mod_idx,
                        label: if name.is_empty() {
                            desc.to_owned()
                        } else {
                            name.to_owned()
                        },
                        detail: (!desc.is_empty() && desc != name).then(|| desc.to_owned()),
                        func: None,
                        document: None,
                        class_index: Some(ci as u32),
                    });
                    if hits.len() >= query.limit {
                        return Ok(hits);
                    }
                }
            }
        }

        if want(SearchDomain::Functions) {
            for (fi, fd) in m.ir.functions.iter().enumerate() {
                let fid = FuncId::new(fi as u32);
                let raw = m.ir.sym.resolve(fd.name).unwrap_or("");
                let disp = overlay.func_display_name(mod_idx, m, fid);
                if matcher.matches(&disp) || (disp != raw && matcher.matches(raw)) {
                    hits.push(SearchHit {
                        kind: SearchHitKind::Function,
                        module: mod_idx,
                        label: disp.clone(),
                        detail: (disp != raw && !raw.is_empty()).then(|| raw.to_owned()),
                        func: Some(FuncRef {
                            snapshot: snap.id,
                            module: mod_idx,
                            index: fid.raw(),
                        }),
                        document: None,
                        class_index: Some(fd.class_id.raw()),
                    });
                    if hits.len() >= query.limit {
                        return Ok(hits);
                    }
                }
            }
        }

        if want(SearchDomain::ImportsExports) {
            let esm_sources =
                m.ir.module_records
                    .iter()
                    .filter_map(|rec| {
                        rec.as_esm().map(|esm| {
                            (
                                esm.imports.as_slice(),
                                esm.exports.as_slice(),
                                rec.owner_class.map(|c| c.raw()),
                            )
                        })
                    })
                    .chain(
                        (!m.ir.imports.is_empty() || !m.ir.exports.is_empty()).then_some((
                            m.ir.imports.as_slice(),
                            m.ir.exports.as_slice(),
                            None,
                        )),
                    );
            for (imports, exports, owner_class) in esm_sources {
                for imp in imports {
                    let (local_sym, import_sym, req_sym) = match *imp {
                        erek_ir::ImportDecl::Regular {
                            local_name,
                            import_name,
                            module_request,
                        } => (Some(local_name), Some(import_name), module_request),
                        erek_ir::ImportDecl::Namespace {
                            local_name,
                            module_request,
                        } => (Some(local_name), None, module_request),
                    };
                    let local = local_sym.and_then(|s| m.ir.sym.resolve(s)).unwrap_or("");
                    let imported = import_sym.and_then(|s| m.ir.sym.resolve(s)).unwrap_or("*");
                    let spec = m.ir.sym.resolve(req_sym).unwrap_or("");
                    if matcher.matches(local) || matcher.matches(imported) || matcher.matches(spec)
                    {
                        hits.push(SearchHit {
                            kind: SearchHitKind::ModuleImport,
                            module: mod_idx,
                            label: if local.is_empty() {
                                imported.to_owned()
                            } else {
                                local.to_owned()
                            },
                            detail: Some(format!("from {spec}")),
                            func: None,
                            document: None,
                            class_index: owner_class,
                        });
                        if hits.len() >= query.limit {
                            return Ok(hits);
                        }
                    }
                }
                for exp in exports {
                    let (exp_name, detail) = match *exp {
                        erek_ir::ExportDecl::Local {
                            export_name,
                            local_name,
                        } => (
                            m.ir.sym.resolve(export_name).unwrap_or(""),
                            m.ir.sym.resolve(local_name).map(str::to_owned),
                        ),
                        erek_ir::ExportDecl::Indirect {
                            export_name,
                            import_name,
                            module_request,
                        } => (
                            m.ir.sym.resolve(export_name).unwrap_or(""),
                            Some(format!(
                                "{} from {}",
                                m.ir.sym.resolve(import_name).unwrap_or(""),
                                m.ir.sym.resolve(module_request).unwrap_or("")
                            )),
                        ),
                        erek_ir::ExportDecl::Star { module_request } => (
                            "*",
                            Some(format!(
                                "from {}",
                                m.ir.sym.resolve(module_request).unwrap_or("")
                            )),
                        ),
                    };
                    if matcher.matches(exp_name)
                        || detail.as_deref().is_some_and(|d| matcher.matches(d))
                    {
                        hits.push(SearchHit {
                            kind: SearchHitKind::ModuleExport,
                            module: mod_idx,
                            label: exp_name.to_owned(),
                            detail,
                            func: None,
                            document: None,
                            class_index: owner_class,
                        });
                        if hits.len() >= query.limit {
                            return Ok(hits);
                        }
                    }
                }
            }
        }

        if want(SearchDomain::Strings) {
            for ci in 0..m.ir.consts.len() {
                let cid = erek_ir::ConstId::new(ci as u32);
                if let Some(erek_ir::ConstView::String(sym)) = m.ir.consts.get(cid)
                    && let Some(s) = m.ir.sym.resolve(sym)
                    && matcher.matches(s)
                {
                    hits.push(SearchHit {
                        kind: SearchHitKind::StringConst,
                        module: mod_idx,
                        label: s.to_owned(),
                        detail: Some(format!("const #{ci}")),
                        func: None,
                        document: None,
                        class_index: None,
                    });
                    if hits.len() >= query.limit {
                        return Ok(hits);
                    }
                }
            }
        }
    }
    Ok(hits)
}

fn build_session_emit_options(
    m: &SnapshotModule,
    mod_idx: ModuleIndex,
    overlay: &DisplayOverlaySet,
    opts: &SessionDecompileOptions,
) -> Result<(erek_decompile::EmitOptions, u64)> {
    if m.kind.is_hbc() && opts.arkui {
        return Err(ErekError::new(
            ErrorStage::Decompile,
            ErrorCode::InvalidArgument,
            "--arkui is only supported on OpenHarmony .abc inputs",
        ));
    }
    let mut emit_opts = base_emit_options_for_kind(m.kind, m.forensic);
    emit_opts.ts = opts.ts;
    emit_opts.line_anchors = opts.line_anchors;
    emit_opts.call_entry = opts.call_entry;
    emit_opts.suppress_elided_comments = !opts.guard_comments;
    if opts.arkui {
        let base_ext = erek_model_ohos::decompile::arkui_extension();
        emit_opts.extension = Some(base_ext);
        emit_opts = emit_opts.with_forensic(m.forensic);
    }
    emit_opts.capture_anchors = opts.capture_anchors;
    if opts.capture_anchors {
        emit_opts.bytecode_provenance = m.bytecode_spans.clone();
    }
    let epoch = if opts.use_display_overlay {
        if let Some(view) = overlay.module_view(mod_idx) {
            emit_opts.symbol_overlay = view.overlay.clone();
        }
        overlay.epoch
    } else {
        0
    };
    Ok((emit_opts, epoch))
}

pub(crate) fn render_document(
    snap: &Snapshot,
    doc: DocumentRef,
    overlay: &DisplayOverlaySet,
    opts: &SessionDecompileOptions,
) -> Result<RenderedDocument> {
    let m = snap.module(doc.module)?;
    let (emit_opts, epoch) = build_session_emit_options(m, doc.module, overlay, opts)?;
    let prepared = if opts.use_display_overlay {
        overlay
            .module_view(doc.module)
            .map_or(&m.base_prepared, |v| &v.prepared)
    } else {
        &m.base_prepared
    };

    match doc.kind {
        DocumentKind::SingleModule => {
            let dec = prepared
                .try_decompile_module(&m.ir, &emit_opts)
                .map_err(|e| {
                    ErekError::new(
                        ErrorStage::Decompile,
                        ErrorCode::AnchorOverflow,
                        e.to_string(),
                    )
                    .with_module(&m.name, &m.provenance)
                    .with_source(e)
                })?;
            Ok(RenderedDocument::from_decompiled(
                RenderOrigin {
                    snapshot: snap.id,
                    module: doc.module,
                    document: Some(doc),
                    function: None,
                    rel_path: None,
                    overlay_epoch: epoch,
                },
                dec.text,
                &dec.anchors,
                &dec.stats,
            ))
        }
        DocumentKind::SplitEntry { entry_index } => {
            let sf = prepared
                .decompile_split_entry(&m.ir, entry_index as usize, &emit_opts)
                .map_err(|e| {
                    ErekError::new(
                        ErrorStage::Decompile,
                        ErrorCode::AnchorOverflow,
                        e.to_string(),
                    )
                    .with_module(&m.name, &m.provenance)
                    .with_source(e)
                })?
                .ok_or_else(|| {
                    ErekError::new(
                        ErrorStage::Session,
                        ErrorCode::UnknownHandle,
                        format!(
                            "split entry index {entry_index} out of range for module {} ({} entries)",
                            m.name,
                            prepared.split_plan().len()
                        ),
                    )
                })?;
            Ok(RenderedDocument::from_decompiled(
                RenderOrigin {
                    snapshot: snap.id,
                    module: doc.module,
                    document: Some(doc),
                    function: None,
                    rel_path: Some(sf.rel_path),
                    overlay_epoch: epoch,
                },
                sf.text,
                &sf.anchors,
                &sf.stats,
            ))
        }
    }
}

pub(crate) fn render_function(
    snap: &Snapshot,
    func: FuncRef,
    overlay: &DisplayOverlaySet,
    opts: &SessionDecompileOptions,
) -> Result<RenderedDocument> {
    let m = snap.module(func.module)?;
    let fid = func.func_id();
    if m.ir.func(fid).is_none() {
        return Err(ErekError::new(
            ErrorStage::Session,
            ErrorCode::UnknownHandle,
            format!(
                "function index {} out of range for module {} ({} functions)",
                func.index,
                m.name,
                m.ir.functions.len()
            ),
        ));
    }
    let (emit_opts, epoch) = build_session_emit_options(m, func.module, overlay, opts)?;
    let prepared = if opts.use_display_overlay {
        overlay
            .module_view(func.module)
            .map_or(&m.base_prepared, |v| &v.prepared)
    } else {
        &m.base_prepared
    };
    let dec = prepared
        .decompile_function(&m.ir, fid, &emit_opts)
        .map_err(|e| {
            ErekError::new(
                ErrorStage::Decompile,
                ErrorCode::AnchorOverflow,
                e.to_string(),
            )
            .with_module(&m.name, &m.provenance)
            .with_source(e)
        })?;
    Ok(RenderedDocument::from_decompiled(
        RenderOrigin {
            snapshot: snap.id,
            module: func.module,
            document: None,
            function: Some(func),
            rel_path: None,
            overlay_epoch: epoch,
        },
        dec.text,
        &dec.anchors,
        &dec.stats,
    ))
}

pub(crate) fn build_function_ir_view(
    snap: &Snapshot,
    func: FuncRef,
    overlay: &DisplayOverlaySet,
) -> Result<FunctionIrView> {
    let m = snap.module(func.module)?;
    let fid = func.func_id();
    let fd = m.ir.func(fid).ok_or_else(|| {
        ErekError::new(
            ErrorStage::Session,
            ErrorCode::UnknownHandle,
            format!(
                "function index {} out of range for module {} ({} functions)",
                func.index,
                m.name,
                m.ir.functions.len()
            ),
        )
    })?;
    let raw_name = m.ir.sym.resolve(fd.name).unwrap_or("<unnamed>").to_owned();
    let name = overlay.func_display_name(func.module, m, fid);
    let params = fd.params.iter().map(|v| v.raw()).collect();
    let implicit_param_slots = fd.frame_abi.slots.formal_offset();

    let blocks = fd
        .blocks
        .iter()
        .filter_map(|&bid| {
            let bb = m.ir.block(bid)?;
            let preds = bb.preds.iter().map(|e| e.from.raw()).collect();
            let succs = erek_ir::cfg::block_succs(&m.ir, bid)
                .into_iter()
                .map(|b| b.raw())
                .collect();
            let instructions = bb
                .insts
                .iter()
                .filter_map(|&iid| {
                    let inst = m.ir.inst(iid)?;
                    let bytecode_span = m
                        .bytecode_spans
                        .as_ref()
                        .and_then(|sp| sp.get(iid))
                        .map(|bs| ScopedBytecodeSpan::from_ir(snap.id, func.module, bs));
                    Some(InstIrView {
                        inst: InstRef {
                            func,
                            inst: iid.raw(),
                        },
                        result: inst.result.map(|v| v.raw()),
                        op: format!("{:?}", inst.op),
                        location: inst.loc.map(loc_report),
                        bytecode_span,
                    })
                })
                .collect();
            Some(BlockIrView {
                block: bid.raw(),
                preds,
                succs,
                instructions,
            })
        })
        .collect();

    Ok(FunctionIrView {
        func,
        name,
        raw_name,
        dialect: DialectTag::from(fd.dialect),
        is_external: fd.is_external,
        params,
        implicit_param_slots,
        blocks,
    })
}

pub(crate) fn build_function_xrefs(
    snap: &Snapshot,
    target: FuncRef,
    overlay: &DisplayOverlaySet,
) -> Result<FunctionXrefs> {
    let m: &Arc<SnapshotModule> = snap.module(target.module)?;
    let fid = target.func_id();
    let fd = m.ir.func(fid).ok_or_else(|| {
        ErekError::new(
            ErrorStage::Session,
            ErrorCode::UnknownHandle,
            format!(
                "function index {} out of range for module {} ({} functions)",
                target.index,
                m.name,
                m.ir.functions.len()
            ),
        )
    })?;
    let target_name = overlay.func_display_name(target.module, m, fid);

    let site_meta = |iid: InstId| {
        let loc = m.ir.inst(iid).and_then(|i| i.loc).map(loc_report);
        let bs = m
            .bytecode_spans
            .as_ref()
            .and_then(|sp| sp.get(iid))
            .map(|b| ScopedBytecodeSpan::from_ir(snap.id, target.module, b));
        (loc, bs)
    };

    let mut callers = Vec::new();
    for &iid_raw in m.reverse_call_insts(fid) {
        let iid = InstId::new(iid_raw);
        let Some(caller_fid) = m.owning_func(iid) else {
            continue;
        };
        let caller_ref = FuncRef {
            snapshot: snap.id,
            module: target.module,
            index: caller_fid.raw(),
        };
        let Some(edge) = m.callgraph.edge_at(iid) else {
            continue;
        };
        let kind = match edge.edge_kind {
            CallEdgeKind::Direct => XrefKind::DirectCall,
            CallEdgeKind::ResolvedValueFlow => XrefKind::ResolvedIndirectCall,
            CallEdgeKind::UnknownCallees => XrefKind::UnknownCalleeCall,
        };
        let resolution_complete = edge.resolution_complete;
        let (location, bytecode_span) = site_meta(iid);
        callers.push(XrefSite {
            kind,
            site: InstRef {
                func: caller_ref,
                inst: iid_raw,
            },
            peer_func: Some(caller_ref),
            peer_name: Some(overlay.func_display_name(target.module, m, caller_fid)),
            resolution_complete,
            location,
            bytecode_span,
        });
    }

    let mut method_refs = Vec::new();
    for &iid_raw in m.const_ref_insts(fid) {
        let iid = InstId::new(iid_raw);
        let Some(owner_fid) = m.owning_func(iid) else {
            continue;
        };
        let owner_ref = FuncRef {
            snapshot: snap.id,
            module: target.module,
            index: owner_fid.raw(),
        };
        let (location, bytecode_span) = site_meta(iid);
        method_refs.push(XrefSite {
            kind: XrefKind::ConstMethodRef,
            site: InstRef {
                func: owner_ref,
                inst: iid_raw,
            },
            peer_func: Some(owner_ref),
            peer_name: Some(overlay.func_display_name(target.module, m, owner_fid)),
            resolution_complete: true,
            location,
            bytecode_span,
        });
    }

    let mut callees = Vec::new();
    for &bid in &fd.blocks {
        let Some(bb) = m.ir.block(bid) else {
            continue;
        };
        for &iid in &bb.insts {
            let Some(edge) = m.callgraph.edge_at(iid) else {
                continue;
            };
            let (location, bytecode_span) = site_meta(iid);
            match &edge.targets {
                erek_analysis::callgraph::CallTargets::Resolved(ts) => {
                    let xk = match edge.edge_kind {
                        CallEdgeKind::Direct => XrefKind::DirectCall,
                        CallEdgeKind::ResolvedValueFlow | CallEdgeKind::UnknownCallees => {
                            XrefKind::ResolvedIndirectCall
                        }
                    };
                    for &callee_fid in ts {
                        let callee_ref = FuncRef {
                            snapshot: snap.id,
                            module: target.module,
                            index: callee_fid.raw(),
                        };
                        callees.push(XrefSite {
                            kind: xk,
                            site: InstRef {
                                func: target,
                                inst: iid.raw(),
                            },
                            peer_func: Some(callee_ref),
                            peer_name: Some(overlay.func_display_name(
                                target.module,
                                m,
                                callee_fid,
                            )),
                            resolution_complete: edge.resolution_complete,
                            location,
                            bytecode_span,
                        });
                    }
                }
                erek_analysis::callgraph::CallTargets::UnknownCallees => {
                    callees.push(XrefSite {
                        kind: XrefKind::UnknownCalleeCall,
                        site: InstRef {
                            func: target,
                            inst: iid.raw(),
                        },
                        peer_func: None,
                        peer_name: None,
                        resolution_complete: false,
                        location,
                        bytecode_span,
                    });
                }
            }
        }
    }

    Ok(FunctionXrefs {
        target,
        target_name,
        callers,
        method_refs,
        callees,
    })
}
