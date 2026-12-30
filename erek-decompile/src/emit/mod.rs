//! Stage C — emission: precedence-correct
//! expression printing, statement emission with indentation, module /
//! class / function emission, and loud fallback comments (never silent).
//!
//! ## Precedence-correct printing
//!
//! [`Expr::precedence`] drives a standard parenthesization rule: a
//! child prints parenthesized when its precedence is strictly below the
//! context's; right operands of left-associative operators use
//! `prec + 1`. Special cases: `**` is right-associative and a unary
//! left operand of `**` is always parenthesized (JS syntax rule);
//! unary minus applied to a unary operand is parenthesized (`- -x`,
//! never `--x`); object literals parenthesize inside any operator
//! context and at statement position; `yield` parenthesizes inside any
//! operator.
//!
//! ## Fallback honesty
//!
//! Every [`Stmt::Fallback`]/[`Stmt::Elided`]/[`Expr::Fallback`] and
//! every hard-7 plumbing node prints as an annotated comment with the
//! op name and source location — never silently dropped.
//! [`DecompileStats::fallback_comments`] counts them per op for the
//! corpus gate.
//!
//! ## Emitter invariants
//!
//! - Lexical bindings that `folds::scope_fold` cannot prove single-run
//!   block-local hoist to function-top `let`/`var` declarations (`const`
//!   vs `let` requires cross-closure reassignment proofs).
//! - `SuperForwardAllArgs` prints `super(...arguments)`.
//! - Template literals emit backtick raw+cooked forms when both lists
//!   resolve, degrading loudly to cooked-only comments when raw arrays
//!   are absent.
//! - Multiple catch handlers per region (typed catches — no JS surface)
//!   merge into the single `catch` clause with explicit bindings.
//! - Vendor bigint inc/dec polymorphism (`5n--` → `4n`) has no corpus
//!   coverage under the pure `x - 1` form.
//! - `--ts` annotations reflect only what the format carries: signatures
//!   exist on ≤11-format files; 12+/24 functions keep bare parameter
//!   lists under the flag.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::io::Write;

use erek_ir::function::Loc;
use erek_ir::module::{ExportDecl, FunctionKind, ImportDecl, Module, Signature};
use erek_ir::op::{BinOp, CallKind, CmpOp, UnOp};
use erek_ir::ty::{DynPrim, StaticTy, Ty};
use erek_ir::{ClassId, FuncId, Op, ValueDef};
use rayon::prelude::*;

use crate::consts::{
    ConstMethodRefCache, lit_of, render_lit_m, render_pool_string, render_sym_string, sym_str,
};
use crate::expr::{ArrayElem, Expr, IterOp, Lit, NodeStatus, ObjEntry};
use crate::folds;
pub use crate::folds::FoldStats;
use crate::legalize::{Legalizer, is_legal_ident, sanitize, sanitize_cow};
use crate::names::{DecompileIndex, peel_closure_def_val};
use crate::recover::{
    RecoveredFunc, Stmt, recover_func_ex_with_static_names, recover_func_with_index,
};
pub use crate::structure::StructStats;
use crate::structure::{Leaf, SNode, structure_func_with_order};

mod decl;
mod expr;
mod orphans;
pub(crate) mod prepared;
pub(crate) mod static_arkts;

mod stmt;
#[cfg(test)]
mod tests;

use expr::fmt_loc;
pub(crate) use expr::peel_truthiness;

pub(crate) use orphans::{
    OrphanScopeTable, collect_orphans_in_prepared_batch_with_roots,
    collect_remaining_module_orphans, collect_root_init_decls, func_can_yield_unowned_orphan,
};
pub use prepared::PreparedDecompile;
pub(in crate::emit) use stmt::{InlineHeaderStyle, PrintRoot, PrintTask};
pub use stmt::{escaped_temps, lex_decls, stmt_exprs};

/// Formatted parameter list and optional return-type suffix returned by
/// [`Emitter::params_ret`] (`#148`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EmittedParamsRet {
    /// Comma-separated visible parameter list (without enclosing parentheses).
    pub params: String,
    /// Optional TypeScript / static `: RetTy` suffix (`""` when unannotated or
    /// omitted on constructors/setters).
    pub ret_annotation: String,
}

/// Top-level declaration naming result returned by
/// [`DecompileExtension::try_emit_top_level_func`] (`#148`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TopLevelSugarEmit {
    /// Legalized identifier minted and emitted into module scope.
    pub emitted_name: String,
    /// Raw function name from [`erek_ir::FunctionData::name`].
    pub raw_name: String,
}

/// Pluggable syntax-sugar extension for Stage-C emission and multi-module
/// `--split-modules` directory splitting.
///
/// Downstream framework model crates (under `feature = "decompile"`)
/// implement this trait to inspect pre-structured [`PreparedFunc`] bodies,
/// precompute nested component/class renderings into [`Emitter`]'s component
/// cache, and customize module-initializer emission without coupling
/// `erek-decompile` to platform frameworks.
pub trait DecompileExtension: std::fmt::Debug + Send + Sync {
    /// Optional default file extension (without leading dot, e.g. `Some("ets")`)
    /// used by [`crate::split::decompile_module_split`] when this extension is
    /// active.
    fn default_split_ext(&self) -> Option<&'static str> {
        None
    }

    /// Whether [`crate::split::decompile_module_split`] should omit the
    /// standard `// Decompiled by erek-decompile ...` comment preamble on split
    /// source files.
    fn suppress_split_preamble(&self) -> bool {
        false
    }

    /// Whether Stage-C emission should omit `/* elided ... */` guard comments
    /// from output text while still counting them in
    /// [`DecompileStats::elided_comments`].
    fn suppress_elided_comments(&self) -> bool {
        false
    }

    /// Whether inline closure and method [`PreparedFunc`] entries should be
    /// retained across lookups (`peek_prepared`) rather than consumed once from
    /// the per-batch map.
    fn retain_inline_prepared(&self) -> bool {
        false
    }

    /// Top-level declaration names emitted directly by
    /// [`Self::try_emit_module_init`] for `pre`, allowing `--split-modules` to
    /// suppress redundant `let <Name>;` module-slot predeclarations while still
    /// reserving `<Name>` in the scope legalizer.
    fn main_suppressed_let_names(&self, _pre: &PreparedFunc) -> BTreeSet<String> {
        BTreeSet::new()
    }

    /// Perform an optional once-per-module read-only pre-scan over `module` and
    /// `overlay`, returning shared extension metadata accessible via
    /// [`Emitter::extension_module_scan`] and passed into [`Self::analyze_func`]
    /// and [`Self::plan_func`].
    fn scan_module(
        &self,
        _module: &erek_ir::Module,
        _overlay: Option<&erek_ir::SymbolOverlay>,
    ) -> Option<std::sync::Arc<dyn std::any::Any + Send + Sync>> {
        None
    }

    /// Estimate the heap memory footprint (in bytes) of a module scan payload
    /// returned by [`Self::scan_module`], included in
    /// [`PreparedDecompile::approx_heap_bytes`].
    fn scan_approx_heap_bytes(&self, _scan: &(dyn std::any::Any + Send + Sync)) -> u64 {
        0
    }

    /// Compute an optional single-byte classification memo tag for `func` in
    /// parallel across each prepared function batch (`0` = unrecorded),
    /// automatically recorded into [`Emitter::ext_func_memo`].
    fn analyze_func(
        &self,
        _module: &erek_ir::Module,
        _scan: Option<&(dyn std::any::Any + Send + Sync)>,
        _func: FuncId,
        _pre: &PreparedFunc,
    ) -> u8 {
        0
    }

    /// Precompute an optional per-function emission plan for `func` in parallel
    /// across each prepared function batch (with read-only access to sibling
    /// [`PreparedFunc`]s in the batch via `lookup_prepared`), retrievable during
    /// Stage-C emission via [`Emitter::peek_ext_plan`] or
    /// [`Emitter::take_ext_plan`].
    fn plan_func<'a>(
        &self,
        _module: &'a erek_ir::Module,
        _scan: Option<&'a (dyn std::any::Any + Send + Sync)>,
        _func: FuncId,
        _pre: &'a PreparedFunc,
        _lookup_prepared: &dyn Fn(FuncId) -> Option<&'a PreparedFunc>,
    ) -> Option<Box<dyn std::any::Any + Send + Sync>> {
        None
    }

    /// Extract top-level declaration names emitted directly by
    /// [`Self::try_emit_module_init`] from a precomputed `plan` produced by
    /// [`Self::plan_func`] for `pre`, avoiding re-parsing `pre` during
    /// module-slot `let` predeclaration suppression.
    fn planned_suppressed_let_names(
        &self,
        _plan: &(dyn std::any::Any + Send + Sync),
        pre: &PreparedFunc,
    ) -> BTreeSet<String> {
        self.main_suppressed_let_names(pre)
    }

    /// Precompute any nested component/class syntax-sugar renderings reachable
    /// from `func` before `func` is emitted, registering results via
    /// [`Emitter::insert_sugar_component`].
    fn precompute_components(&self, _em: &mut Emitter<'_>, _func: FuncId) {}

    /// Attempt to emit a module-initializer function (`func_main_0` or
    /// `FuncRole::ModuleInit`) at module top level.
    ///
    /// Returns `true` when handled and written to `out`, or `false` to fall back
    /// to standard top-level function emission.
    fn try_emit_module_init(
        &self,
        _em: &mut Emitter<'_>,
        _func: FuncId,
        _out: &mut String,
    ) -> bool {
        false
    }

    /// Attempt to emit a top-level function `func` using extension-specific
    /// syntax sugar (such as custom declaration wrappers), returning
    /// `Some(TopLevelSugarEmit { emitted_name, raw_name })` when handled and
    /// written to `out`, or `None` to fall back to standard top-level function
    /// emission.
    fn try_emit_top_level_func(
        &self,
        _em: &mut Emitter<'_>,
        _func: FuncId,
        _out: &mut String,
    ) -> Option<TopLevelSugarEmit> {
        None
    }

    /// Whether `Dialect::StaticArkTS` emission should suppress the standalone
    /// declaration of `class_id` (for example, helper/synthetic classes folded
    /// into another construct by a platform model extension, `#68` §3.3).
    fn suppress_static_class(
        &self,
        _module: &erek_ir::Module,
        _class_id: erek_ir::ClassId,
    ) -> bool {
        false
    }

    /// Attempt to emit a `Dialect::StaticArkTS` `ClassRole::Normal` class
    /// `class_id` using extension-specific syntax sugar (such as static
    /// component `struct` blocks, `#68` §3.3).
    ///
    /// Returns `true` when handled and written to `out`, or `false` to fall
    /// back to standard typed ArkTS 1.2 class/interface emission.
    fn try_emit_static_class(
        &self,
        _em: &mut Emitter<'_>,
        _class_id: erek_ir::ClassId,
        _out: &mut String,
    ) -> bool {
        false
    }

    /// Whether forensic emission mode is active (`Dialect::StaticArkTS` retains
    /// compiler-synthesized `__partial_*` classes and internal runtime
    /// annotations instead of suppressing them for recompilation).
    fn forensic_mode(&self) -> bool {
        false
    }

    /// Whether this extension provides framework/component syntax sugar (as
    /// opposed to an internal options wrapper such as [`EmitOptions::with_forensic`]).
    fn is_sugar_extension(&self) -> bool {
        true
    }

    /// Unwrap an internal forensic wrapper back to its underlying extension,
    /// returning `None` for non-wrapper extensions.
    #[doc(hidden)]
    fn unwrap_forensic_inner(&self) -> Option<Option<std::sync::Arc<dyn DecompileExtension>>> {
        None
    }
}

struct ForensicExtensionWrapper {
    inner: Option<std::sync::Arc<dyn DecompileExtension>>,
}

impl std::fmt::Debug for ForensicExtensionWrapper {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ForensicExtensionWrapper")
            .field("has_inner", &self.inner.is_some())
            .finish()
    }
}

impl DecompileExtension for ForensicExtensionWrapper {
    fn default_split_ext(&self) -> Option<&'static str> {
        self.inner
            .as_deref()
            .and_then(DecompileExtension::default_split_ext)
    }

    fn suppress_split_preamble(&self) -> bool {
        self.inner
            .as_deref()
            .is_some_and(DecompileExtension::suppress_split_preamble)
    }

    fn suppress_elided_comments(&self) -> bool {
        self.inner
            .as_deref()
            .is_some_and(DecompileExtension::suppress_elided_comments)
    }

    fn retain_inline_prepared(&self) -> bool {
        self.inner
            .as_deref()
            .is_some_and(DecompileExtension::retain_inline_prepared)
    }

    fn main_suppressed_let_names(&self, pre: &PreparedFunc) -> BTreeSet<String> {
        self.inner
            .as_deref()
            .map(|e| e.main_suppressed_let_names(pre))
            .unwrap_or_default()
    }

    fn scan_module(
        &self,
        module: &erek_ir::Module,
        overlay: Option<&erek_ir::SymbolOverlay>,
    ) -> Option<std::sync::Arc<dyn std::any::Any + Send + Sync>> {
        self.inner
            .as_deref()
            .and_then(|e| e.scan_module(module, overlay))
    }

    fn scan_approx_heap_bytes(&self, scan: &(dyn std::any::Any + Send + Sync)) -> u64 {
        self.inner
            .as_deref()
            .map_or(0, |e| e.scan_approx_heap_bytes(scan))
    }

    fn analyze_func(
        &self,
        module: &erek_ir::Module,
        scan: Option<&(dyn std::any::Any + Send + Sync)>,
        func: FuncId,
        pre: &PreparedFunc,
    ) -> u8 {
        self.inner
            .as_deref()
            .map_or(0, |e| e.analyze_func(module, scan, func, pre))
    }

    fn plan_func<'a>(
        &self,
        module: &'a erek_ir::Module,
        scan: Option<&'a (dyn std::any::Any + Send + Sync)>,
        func: FuncId,
        pre: &'a PreparedFunc,
        lookup_prepared: &dyn Fn(FuncId) -> Option<&'a PreparedFunc>,
    ) -> Option<Box<dyn std::any::Any + Send + Sync>> {
        self.inner
            .as_deref()
            .and_then(|e| e.plan_func(module, scan, func, pre, lookup_prepared))
    }

    fn planned_suppressed_let_names(
        &self,
        plan: &(dyn std::any::Any + Send + Sync),
        pre: &PreparedFunc,
    ) -> BTreeSet<String> {
        self.inner
            .as_deref()
            .map(|e| e.planned_suppressed_let_names(plan, pre))
            .unwrap_or_default()
    }

    fn precompute_components(&self, em: &mut Emitter<'_>, func: FuncId) {
        if let Some(e) = self.inner.as_deref() {
            e.precompute_components(em, func);
        }
    }

    fn try_emit_module_init(&self, em: &mut Emitter<'_>, func: FuncId, out: &mut String) -> bool {
        self.inner
            .as_deref()
            .is_some_and(|e| e.try_emit_module_init(em, func, out))
    }

    fn try_emit_top_level_func(
        &self,
        em: &mut Emitter<'_>,
        func: FuncId,
        out: &mut String,
    ) -> Option<TopLevelSugarEmit> {
        self.inner
            .as_deref()
            .and_then(|e| e.try_emit_top_level_func(em, func, out))
    }

    fn suppress_static_class(&self, module: &erek_ir::Module, class_id: erek_ir::ClassId) -> bool {
        self.inner
            .as_deref()
            .is_some_and(|e| e.suppress_static_class(module, class_id))
    }

    fn try_emit_static_class(
        &self,
        em: &mut Emitter<'_>,
        class_id: erek_ir::ClassId,
        out: &mut String,
    ) -> bool {
        self.inner
            .as_deref()
            .is_some_and(|e| e.try_emit_static_class(em, class_id, out))
    }

    fn forensic_mode(&self) -> bool {
        true
    }

    fn is_sugar_extension(&self) -> bool {
        self.inner
            .as_deref()
            .is_some_and(DecompileExtension::is_sugar_extension)
    }

    fn unwrap_forensic_inner(&self) -> Option<Option<std::sync::Arc<dyn DecompileExtension>>> {
        Some(self.inner.clone())
    }
}

/// Emitter options.
#[derive(Clone, Debug, Default)]
pub struct EmitOptions {
    /// Print `// line N` anchors before statements whose SSA value
    /// carries a source location.
    pub line_anchors: bool,
    /// TypeScript annotations from the IR `Signature` metadata (d-P8).
    /// Honest scope: the file format carries signatures only on
    /// ≤11-format files (format fact #A7 — 12+/24 functions emit BARE
    /// parameter lists under this flag, never fabricated `any`s), and
    /// JS sources declare `any` everywhere, so on a JS corpus the flag
    /// only adds `: any` on ≤11 fixtures. Static (ArkTS) annotations —
    /// including `Reference` types resolved through the module's class
    /// table — render as their TS names when present.
    pub ts: bool,
    /// Append a `func_main_0.call(this);` call after the top-level
    /// functions so the module entry point actually executes (the d-P4
    /// recompile gate needs it: the abc entry is invoked by the VM, but
    /// JS source declares it). The `.call(this)` passes the emitted
    /// file's own top-level receiver — the VM binds a script main's
    /// `this` to the global object, and a plain call would rebind it to
    /// `undefined` under es2abc's strict functions (N74). Off by
    /// default — human-facing output stays clean.
    pub call_entry: bool,
    /// Omit `/* elided ... */` guard comments from emitted text while still
    /// counting every elided guard in [`DecompileStats::elided_comments`].
    pub suppress_elided_comments: bool,
    /// Optional syntax-sugar / component recovery extension implemented by
    /// downstream platform model crates.
    /// `None` by default so baseline emission stays pure ECMAScript/TypeScript.
    pub extension: Option<std::sync::Arc<dyn DecompileExtension>>,
    /// Optional path normalization and bundle specifier policy for
    /// `--split-modules` (`None` uses [`crate::split::SplitPathPolicy::STANDARD`]).
    pub split_policy: Option<crate::split::SplitPathPolicy>,
    /// Optional logical record-path restoration map for `--split-modules`
    /// (`None` keeps normalized container paths unchanged, or derives path
    /// restoration automatically from [`Self::symbol_overlay`] when non-empty).
    pub record_path_map: Option<std::sync::Arc<crate::split::RecordPathMap>>,
    /// Optional zero-mutation display symbolication overlay (`#148`).
    ///
    /// Restores function/method/class leaf names, class-scoped property names on
    /// covered [`erek_ir::ClassId`]s, and `--split-modules` logical record paths
    /// without mutating [`erek_ir::Module`] or [`erek_ir::SymbolTable`].
    pub symbol_overlay: Option<std::sync::Arc<erek_ir::SymbolOverlay>>,
    /// Capture three-way [`crate::anchor::SourceAnchor`] mappings (`TextSpan` ↔
    /// `FuncId` / `InstId` ↔ optional `BytecodeSpan`) during Stage-C emission
    /// (`false` by default).
    pub capture_anchors: bool,
    /// Optional [`erek_ir::BytecodeProvenance`] table joined onto captured
    /// instruction [`crate::anchor::SourceAnchor`]s when [`Self::capture_anchors`]
    /// is `true`.
    pub bytecode_provenance: Option<std::sync::Arc<erek_ir::BytecodeProvenance>>,
}

impl EmitOptions {
    /// Configure forensic emission mode (`true` retains compiler-synthesized
    /// `Dialect::StaticArkTS` `__partial_*` classes and internal annotations;
    /// `false` suppresses them for clean ArkTS 1.2 recompilation).
    #[must_use]
    pub fn with_forensic(mut self, forensic: bool) -> Self {
        if forensic {
            if !self.is_forensic() {
                self.extension = Some(std::sync::Arc::new(ForensicExtensionWrapper {
                    inner: self.extension.take(),
                }));
            }
        } else {
            while let Some(inner) = self
                .extension
                .as_deref()
                .and_then(DecompileExtension::unwrap_forensic_inner)
            {
                self.extension = inner;
            }
        }
        self
    }

    /// Whether forensic emission mode is active on these options.
    #[must_use]
    pub fn is_forensic(&self) -> bool {
        self.extension
            .as_deref()
            .is_some_and(DecompileExtension::forensic_mode)
    }

    pub(crate) fn has_sugar_extension(&self) -> bool {
        self.extension
            .as_deref()
            .is_some_and(DecompileExtension::is_sugar_extension)
    }

    pub(crate) fn unwrapped_sugar_extension(
        &self,
    ) -> Option<std::sync::Arc<dyn DecompileExtension>> {
        let mut cur = self.extension.clone()?;
        while let Some(inner_opt) = cur.unwrap_forensic_inner() {
            cur = inner_opt?;
        }
        cur.is_sugar_extension().then_some(cur)
    }

    #[inline]
    pub(crate) fn active_overlay(&self) -> Option<&erek_ir::SymbolOverlay> {
        crate::names::active_symbol_overlay(self.symbol_overlay.as_deref())
    }

    #[inline]
    pub(crate) fn active_overlay_arc(&self) -> Option<&std::sync::Arc<erek_ir::SymbolOverlay>> {
        self.symbol_overlay.as_ref().filter(|ov| !ov.is_empty())
    }
}

/// Emission counters (the corpus gate prints them verbatim).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DecompileStats {
    /// Functions decompiled.
    pub functions: usize,
    /// Functions containing at least one fallback comment.
    pub functions_with_fallbacks: usize,
    /// Fallback comments per op (includes hard-7 plumbing).
    pub fallback_comments: BTreeMap<&'static str, usize>,
    /// Elided-guard comments per op.
    pub elided_comments: BTreeMap<&'static str, usize>,
    /// Classes reconstructed.
    pub classes: usize,
    /// Class methods emitted.
    pub class_methods: usize,
    /// Closures emitted inline.
    pub closures: usize,
    /// Aggregate structuring counters.
    pub structure: StructStats,
    /// Aggregate fold firing counters.
    pub folds: FoldStats,
    /// Function BODIES emitted (top-level + closures + class members +
    /// ctors; handlers re-emitted for split try wrappers count again —
    /// this is ≥ the module's function count).
    pub function_bodies: usize,
}

/// A decompiled module.
#[derive(Clone, Debug)]
pub struct DecompiledModule {
    /// The JS text.
    pub text: String,
    /// The counters.
    pub stats: DecompileStats,
    /// Three-way source anchors sorted by `(text_span.start, text_span.end)` when
    /// [`EmitOptions::capture_anchors`] is `true` (empty otherwise).
    pub anchors: Vec<crate::anchor::SourceAnchor>,
}

/// Maximum total deduplicated instruction weight (`sum` of per-function
/// `block.insts.len().max(1)`) materialized as [`PreparedFunc`] ASTs in a
/// single parallel batch (`65,536`), preventing giant functions (`10k+`
/// instructions each) from pinning millions of AST nodes simultaneously while
/// allowing small getters/closures to batch efficiently up to
/// [`MAX_BATCH_PREPARED_FUNCS`].
pub(crate) const MAX_BATCH_PREPARED_INSTS: usize = 65_536;

/// Secondary cap on total deduplicated functions (roots + transitive inline
/// closures/methods) materialized as [`PreparedFunc`] ASTs in a single
/// parallel batch (`512`).
pub(crate) const MAX_BATCH_PREPARED_FUNCS: usize = 512;

/// Instruction-weight and function-count budget for parallel [`PreparedFunc`]
/// batching.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct BatchLimits {
    pub(crate) max_insts: usize,
    pub(crate) max_funcs: usize,
}

impl BatchLimits {
    #[cfg(test)]
    pub(crate) const fn unbounded() -> Self {
        Self {
            max_insts: usize::MAX,
            max_funcs: usize::MAX,
        }
    }
}

impl Default for BatchLimits {
    fn default() -> Self {
        Self {
            max_insts: MAX_BATCH_PREPARED_INSTS,
            max_funcs: MAX_BATCH_PREPARED_FUNCS,
        }
    }
}

/// Number of candidate functions scanned per parallel chunk during the
/// lightweight Stage-A orphan lexical-slot pass.
pub(crate) const ORPHAN_SCAN_BATCH: usize = 512;

/// Cap retained capacity of the reusable per-function string buffer (`1 MiB`)
/// so a single outlier function never pins a huge allocation across the run.
const MAX_RETAINED_FN_BUF: usize = 1024 * 1024;

/// Decompile a whole module to JS/TS/ArkTS source text.
///
/// When [`EmitOptions::capture_anchors`] is `true` and the emitted source
/// buffer exceeds `u32::MAX` UTF-8 bytes, [`DecompiledModule::anchors`]
/// degrades cleanly to empty while preserving `text` and `stats`; use
/// [`try_decompile_module`] to receive a typed
/// [`crate::anchor::AnchorOverflowError`] instead.
pub fn decompile_module(module: &Module, opts: &EmitOptions) -> DecompiledModule {
    decompile_module_infallible(module, opts, BatchLimits::default())
}

fn decompile_module_infallible(
    module: &Module,
    opts: &EmitOptions,
    limits: BatchLimits,
) -> DecompiledModule {
    let mut buf = Vec::new();
    let (stats, raw_anchors, overflow) =
        decompile_module_to_writer_capturing(module, opts, None, limits, &mut buf)
            .unwrap_or_default();
    let text = String::from_utf8(buf)
        .unwrap_or_else(|e| String::from_utf8_lossy(&e.into_bytes()).into_owned());
    let anchors =
        crate::anchor::finalize_anchors(text.len(), opts.capture_anchors, overflow, raw_anchors)
            .unwrap_or_default();
    DecompiledModule {
        text,
        stats,
        anchors,
    }
}

/// Fallibly decompile a whole module to JS/TS/ArkTS source text, returning
/// [`crate::anchor::AnchorOverflowError`] if [`EmitOptions::capture_anchors`] is
/// `true` and the emitted source buffer exceeds `u32::MAX` UTF-8 bytes (`#148`).
pub fn try_decompile_module(
    module: &Module,
    options: &EmitOptions,
) -> Result<DecompiledModule, crate::anchor::AnchorOverflowError> {
    try_decompile_module_with_prebuilt(module, options, None, BatchLimits::default())
}

pub(crate) struct PrebuiltModuleTables<'a> {
    pub(crate) index: &'a DecompileIndex,
    pub(crate) consumed: &'a BTreeSet<FuncId>,
    pub(crate) inst_weights: &'a [u32],
    pub(crate) static_names: Option<&'a std::sync::Arc<crate::static_folds::StaticNameTable>>,
    pub(crate) ext_scan: Option<&'a std::sync::Arc<dyn std::any::Any + Send + Sync>>,
}

pub(crate) fn compute_extension_module_scan(
    module: &Module,
    opts: &EmitOptions,
) -> Option<std::sync::Arc<dyn std::any::Any + Send + Sync>> {
    if !opts.has_sugar_extension() {
        return None;
    }
    opts.extension
        .as_deref()
        .and_then(|ext| ext.scan_module(module, opts.active_overlay()))
}

pub(crate) fn run_batch_extension_hooks(
    module: &Module,
    opts: &EmitOptions,
    ext_scan: Option<&(dyn std::any::Any + Send + Sync)>,
    batch: &BTreeMap<FuncId, PreparedFunc>,
    memo: &mut ExtFuncMemo,
    plans: &mut BTreeMap<FuncId, Box<dyn std::any::Any + Send + Sync>>,
) {
    run_batch_extension_hooks_with_cache(module, opts, ext_scan, batch, None, memo, plans);
}

pub(crate) fn run_batch_extension_hooks_with_cache(
    module: &Module,
    opts: &EmitOptions,
    ext_scan: Option<&(dyn std::any::Any + Send + Sync)>,
    batch: &BTreeMap<FuncId, PreparedFunc>,
    shared_cache: Option<&folds::SharedMultiRefCache>,
    memo: &mut ExtFuncMemo,
    plans: &mut BTreeMap<FuncId, Box<dyn std::any::Any + Send + Sync>>,
) {
    if batch.is_empty() || !opts.has_sugar_extension() {
        return;
    }
    let Some(ext) = opts.extension.as_deref() else {
        return;
    };
    let n_funcs = module.functions.len();
    let lookup = |fid: FuncId| -> Option<&PreparedFunc> {
        batch
            .get(&fid)
            .or_else(|| shared_cache.and_then(|sc| sc.get_prepared(fid)))
    };
    if batch.len() == 1 {
        if let Some((&fid, pre)) = batch.iter().next() {
            let tag = ext.analyze_func(module, ext_scan, fid, pre);
            if tag != 0 {
                memo.set(fid, tag, n_funcs);
            }
            if let Some(plan) = ext.plan_func(module, ext_scan, fid, pre, &lookup) {
                plans.insert(fid, plan);
            }
        }
        return;
    }
    struct BatchExtHookOut {
        fid: FuncId,
        tag: u8,
        plan: Option<Box<dyn std::any::Any + Send + Sync>>,
    }

    let items: Vec<(FuncId, &PreparedFunc)> = batch.iter().map(|(&fid, pre)| (fid, pre)).collect();
    let results: Vec<BatchExtHookOut> = items
        .par_iter()
        .map(|&(fid, pre)| BatchExtHookOut {
            fid,
            tag: ext.analyze_func(module, ext_scan, fid, pre),
            plan: ext.plan_func(module, ext_scan, fid, pre, &lookup),
        })
        .collect();
    for BatchExtHookOut { fid, tag, plan } in results {
        if tag != 0 {
            memo.set(fid, tag, n_funcs);
        }
        if let Some(plan) = plan {
            plans.insert(fid, plan);
        }
    }
}

struct InitComponent {
    funcs: Vec<FuncId>,
    init_funcs: Vec<FuncId>,
    inst_weight: usize,
}

struct InitComponentTable {
    comps: Vec<InitComponent>,
    comp_of_func: Vec<u32>,
    visited_in_init_tree: Vec<bool>,
    oob_comp_of_func: BTreeMap<FuncId, u32>,
}

impl InitComponentTable {
    fn uf_find(parent: &mut [u32], mut x: u32) -> u32 {
        let mut root = x;
        while parent[root as usize] != root {
            root = parent[root as usize];
        }
        while parent[x as usize] != root {
            let next = parent[x as usize];
            parent[x as usize] = root;
            x = next;
        }
        root
    }

    fn uf_union(parent: &mut [u32], a: u32, b: u32) {
        let ra = Self::uf_find(parent, a);
        let rb = Self::uf_find(parent, b);
        if ra != rb {
            let (lo, hi) = if ra < rb { (ra, rb) } else { (rb, ra) };
            parent[hi as usize] = lo;
        }
    }

    fn build(
        module: &Module,
        method_refs: &ConstMethodRefCache,
        inst_weights: &[u32],
        init_funcs: &[FuncId],
    ) -> Self {
        let n = module.functions.len();
        let k = init_funcs.len();
        let mut uf_parent: Vec<u32> = (0..k as u32).collect();
        let mut first_owner: Vec<u32> = vec![u32::MAX; n];
        let mut oob_first_owner: BTreeMap<FuncId, u32> = BTreeMap::new();
        let mut stack: Vec<FuncId> = Vec::new();

        let visit_target = |target: FuncId,
                            cur_init_idx: u32,
                            first_owner: &mut [u32],
                            oob_first_owner: &mut BTreeMap<FuncId, u32>,
                            uf_parent: &mut [u32],
                            stack: &mut Vec<FuncId>| {
            let ti = target.index();
            if ti < first_owner.len() {
                let prev = first_owner[ti];
                if prev == u32::MAX {
                    first_owner[ti] = cur_init_idx;
                    stack.push(target);
                } else if prev != cur_init_idx {
                    Self::uf_union(uf_parent, cur_init_idx, prev);
                }
            } else {
                match oob_first_owner.get(&target).copied() {
                    None => {
                        oob_first_owner.insert(target, cur_init_idx);
                        stack.push(target);
                    }
                    Some(prev) if prev != cur_init_idx => {
                        Self::uf_union(uf_parent, cur_init_idx, prev);
                    }
                    Some(_) => {}
                }
            }
        };

        for (idx, &init_f) in init_funcs.iter().enumerate() {
            let cur_idx = idx as u32;
            visit_target(
                init_f,
                cur_idx,
                &mut first_owner,
                &mut oob_first_owner,
                &mut uf_parent,
                &mut stack,
            );
            while let Some(fid) = stack.pop() {
                let Some(fd) = module.func(fid) else {
                    continue;
                };
                for &bid in &fd.blocks {
                    let Some(block) = module.block(bid) else {
                        continue;
                    };
                    for &iid in &block.insts {
                        let Some(inst) = module.inst(iid) else {
                            continue;
                        };
                        match &inst.op {
                            Op::DefineFunc { body, .. } => {
                                visit_target(
                                    *body,
                                    cur_idx,
                                    &mut first_owner,
                                    &mut oob_first_owner,
                                    &mut uf_parent,
                                    &mut stack,
                                );
                            }
                            Op::DefineClass(cls) | Op::DefineSendableClass(cls) => {
                                visit_target(
                                    cls.ctor,
                                    cur_idx,
                                    &mut first_owner,
                                    &mut oob_first_owner,
                                    &mut uf_parent,
                                    &mut stack,
                                );
                                for &m in method_refs.get(cls.members) {
                                    visit_target(
                                        m,
                                        cur_idx,
                                        &mut first_owner,
                                        &mut oob_first_owner,
                                        &mut uf_parent,
                                        &mut stack,
                                    );
                                }
                            }
                            Op::AllocObject { shape } => {
                                for &m in method_refs.get(*shape) {
                                    visit_target(
                                        m,
                                        cur_idx,
                                        &mut first_owner,
                                        &mut oob_first_owner,
                                        &mut uf_parent,
                                        &mut stack,
                                    );
                                }
                            }
                            Op::CreatePrivateNames { names, .. } => {
                                crate::names::for_each_private_method_in_const(
                                    module,
                                    *names,
                                    |m| {
                                        visit_target(
                                            m,
                                            cur_idx,
                                            &mut first_owner,
                                            &mut oob_first_owner,
                                            &mut uf_parent,
                                            &mut stack,
                                        );
                                    },
                                );
                            }
                            _ => {}
                        }
                    }
                }
            }
        }

        let mut rep_to_comp: Vec<u32> = vec![u32::MAX; k];
        let mut comps: Vec<InitComponent> = Vec::new();
        for (idx, &init_f) in init_funcs.iter().enumerate() {
            let rep = Self::uf_find(&mut uf_parent, idx as u32) as usize;
            let cid = if rep_to_comp[rep] == u32::MAX {
                let c = comps.len() as u32;
                rep_to_comp[rep] = c;
                comps.push(InitComponent {
                    funcs: Vec::new(),
                    init_funcs: Vec::new(),
                    inst_weight: 0,
                });
                c
            } else {
                rep_to_comp[rep]
            };
            comps[cid as usize].init_funcs.push(init_f);
        }

        let mut comp_of_func = vec![u32::MAX; n];
        let mut visited_in_init_tree = vec![false; n];
        for fi in 0..n {
            let owner = first_owner[fi];
            if owner != u32::MAX {
                let rep = Self::uf_find(&mut uf_parent, owner) as usize;
                let cid = rep_to_comp[rep];
                comp_of_func[fi] = cid;
                visited_in_init_tree[fi] = true;
                let fid = FuncId::new(fi as u32);
                let comp = &mut comps[cid as usize];
                comp.funcs.push(fid);
                comp.inst_weight = comp
                    .inst_weight
                    .saturating_add(cached_inst_weight(inst_weights, fid));
            }
        }
        let mut oob_comp_of_func = BTreeMap::new();
        for (fid, owner) in oob_first_owner {
            let rep = Self::uf_find(&mut uf_parent, owner) as usize;
            let cid = rep_to_comp[rep];
            oob_comp_of_func.insert(fid, cid);
            let comp = &mut comps[cid as usize];
            comp.funcs.push(fid);
            comp.inst_weight = comp
                .inst_weight
                .saturating_add(cached_inst_weight(inst_weights, fid));
        }

        Self {
            comps,
            comp_of_func,
            visited_in_init_tree,
            oob_comp_of_func,
        }
    }

    #[inline]
    fn comp_of(&self, fid: FuncId) -> Option<usize> {
        let fi = fid.index();
        if fi < self.comp_of_func.len() {
            let raw = self.comp_of_func[fi];
            (raw != u32::MAX).then_some(raw as usize)
        } else {
            self.oob_comp_of_func.get(&fid).map(|&c| c as usize)
        }
    }
}

fn func_has_any_inline_child(
    module: &Module,
    method_refs: &ConstMethodRefCache,
    fid: FuncId,
) -> bool {
    let Some(fd) = module.func(fid) else {
        return false;
    };
    for &bid in &fd.blocks {
        let Some(block) = module.block(bid) else {
            continue;
        };
        for &iid in &block.insts {
            let Some(inst) = module.inst(iid) else {
                continue;
            };
            match &inst.op {
                Op::DefineFunc { .. } | Op::DefineClass(_) | Op::DefineSendableClass(_) => {
                    return true;
                }
                Op::AllocObject { shape }
                | Op::AllocArray { shape: Some(shape) }
                | Op::LoadConst(shape)
                | Op::CreatePrivateNames { names: shape, .. }
                    if !method_refs.get(*shape).is_empty() =>
                {
                    return true;
                }
                _ => {}
            }
        }
    }
    false
}

/// Collect `ValueId`s of `Op::DefineFunc` results inside `init_fd` that can
/// possibly reach the `callee` position of an `Op::Call` inside `init_fd`
/// (directly across `Mov`/`AllocClosure` chains or via a local module slot,
/// lexical slot, or global symbol read by an `Op::Call` callee in `init_fd`).
fn collect_init_called_closure_defs(
    module: &Module,
    init_fd: &erek_ir::FunctionData,
) -> HashSet<erek_ir::ValueId> {
    let mut called_vals = HashSet::new();
    let mut called_local_mod_slots = HashSet::new();
    let mut called_lex_slots = HashSet::new();
    let mut called_global_syms = HashSet::new();

    for &bid in &init_fd.blocks {
        let Some(block) = module.block(bid) else {
            continue;
        };
        for &iid in &block.insts {
            let Some(inst) = module.inst(iid) else {
                continue;
            };
            if let Op::Call { callee, .. } = &inst.op {
                let root = peel_closure_def_val(module, *callee);
                called_vals.insert(root);
                if let Some(ValueDef::Inst(ciid)) = module.value(root).map(|vd| vd.def)
                    && let Some(cinst) = module.inst(ciid)
                {
                    match &cinst.op {
                        Op::LoadModuleVar {
                            index: sidx,
                            kind:
                                erek_ir::ModuleVarKind::Local | erek_ir::ModuleVarKind::SendableLocal,
                        } => {
                            called_local_mod_slots.insert(*sidx);
                        }
                        Op::GetLexVar { slot, .. } => {
                            called_lex_slots.insert(*slot);
                        }
                        Op::TryGetGlobal { name, .. } => {
                            called_global_syms.insert(*name);
                        }
                        _ => {}
                    }
                }
            }
        }
    }

    if !called_local_mod_slots.is_empty()
        || !called_lex_slots.is_empty()
        || !called_global_syms.is_empty()
    {
        for &bid in &init_fd.blocks {
            let Some(block) = module.block(bid) else {
                continue;
            };
            for &iid in &block.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                match &inst.op {
                    Op::StoreModuleVar { index: sidx, value }
                        if called_local_mod_slots.contains(sidx) =>
                    {
                        called_vals.insert(peel_closure_def_val(module, *value));
                    }
                    Op::PutLexVar { slot, value, .. } if called_lex_slots.contains(slot) => {
                        called_vals.insert(peel_closure_def_val(module, *value));
                    }
                    Op::StoreGlobal { name, value }
                    | Op::TryStoreGlobal { name, value }
                    | Op::StoreGlobalRecord { name, value, .. }
                        if called_global_syms.contains(name) =>
                    {
                        called_vals.insert(peel_closure_def_val(module, *value));
                    }
                    _ => {}
                }
            }
        }
    }

    called_vals
}

/// Build the Stage-1A Slim Set `(sorted_slim_fids, inst_weight)` for `comp`,
/// or return `None` when `comp` requires immediate Full Pass-1 preparation.
fn try_build_slim_init_set(
    module: &Module,
    index: &DecompileIndex,
    inst_weights: &[u32],
    comp: &InitComponent,
) -> Option<(Vec<FuncId>, usize)> {
    if comp.init_funcs.len() != 1 {
        return None;
    }
    let init_fid = comp.init_funcs[0];
    let Some(init_fd) = module.func(init_fid) else {
        return Some((Vec::new(), 0));
    };
    if module.func_dialect(init_fd) == erek_ir::Dialect::StaticArkTS {
        return None;
    }

    let is_static_method = init_fd.modifiers.contains(erek_ir::Modifiers::STATIC);
    let new_target_vid = if init_fd.frame_abi.explicit
        || (is_static_method && init_fd.params.len() >= init_fd.frame_abi.slots.implicit_count())
    {
        let slots = erek_ir::frame::FrameSlots::of(module, init_fd);
        if slots.new_target && init_fd.params.len() >= slots.implicit_count() {
            init_fd.params.get(usize::from(slots.func)).copied()
        } else {
            None
        }
    } else {
        None
    };

    let called_closure_defs = collect_init_called_closure_defs(module, init_fd);
    let mut slim_fids = vec![init_fid];
    for &bid in &init_fd.blocks {
        let Some(block) = module.block(bid) else {
            continue;
        };
        for &iid in &block.insts {
            let Some(inst) = module.inst(iid) else {
                continue;
            };
            if let Some(nt_v) = new_target_vid {
                let mut uses_nt = false;
                inst.op.for_each_operand(|op_v| {
                    if op_v == nt_v {
                        uses_nt = true;
                    }
                });
                if uses_nt {
                    return None;
                }
            }
            match &inst.op {
                Op::LoadNewTarget
                | Op::ThrowIfSuperNotCalled { .. }
                | Op::Call {
                    kind: CallKind::Super | CallKind::SuperSpread | CallKind::SuperForwardAllArgs,
                    ..
                } => {
                    return None;
                }
                Op::PutLexVar { value, .. } => {
                    let root_v = crate::recover::chase_mov(module, *value);
                    if module
                        .value(root_v)
                        .is_some_and(|vd| matches!(vd.def, ValueDef::Param(_)))
                    {
                        return None;
                    }
                }
                Op::DefineFunc {
                    body: child_fid, ..
                } => {
                    let is_called_in_init = inst
                        .result
                        .is_some_and(|res_v| called_closure_defs.contains(&res_v));
                    if !is_called_in_init {
                        continue;
                    }
                    if *child_fid == init_fid
                        || index.desugar_summary.total_inline_refs(*child_fid) > 1
                        || func_has_any_inline_child(module, &index.const_method_refs, *child_fid)
                        || module.func(*child_fid).is_some_and(|cfd| {
                            module.func_dialect(cfd) == erek_ir::Dialect::StaticArkTS
                        })
                    {
                        return None;
                    }
                    slim_fids.push(*child_fid);
                }
                _ => {}
            }
        }
    }

    slim_fids.sort_unstable();
    slim_fids.dedup();
    let weight = slim_fids.iter().fold(0usize, |acc, &f| {
        acc.saturating_add(cached_inst_weight(inst_weights, f))
    });
    Some((slim_fids, weight))
}

enum Pass1StageCUnit {
    FullComp {
        ci: usize,
    },
    Subtree {
        ci: usize,
        fids: Vec<FuncId>,
        inst_weight: usize,
    },
}

/// For a Slim component `ci` with Stage-1B candidates `failed_fids`, resolve
/// each candidate's highest non-`init_fid` ancestor `sub_root` and collect its
/// self-contained inline subtree `(sorted_fids, inst_weight)`. Returns `None`
/// if any subtree shares inline references outside itself, escalating `ci` to
/// Full Pass 1 instead.
fn try_collect_isolated_pass1_subtrees(
    module: &Module,
    index: &DecompileIndex,
    table: &InitComponentTable,
    inst_weights: &[u32],
    ci: usize,
    slim_set: &[FuncId],
    failed_fids: &[FuncId],
) -> Option<Vec<(Vec<FuncId>, usize)>> {
    let comp = &table.comps[ci];
    if comp.init_funcs.len() != 1 {
        return None;
    }
    let init_fid = comp.init_funcs[0];
    let summary = &index.desugar_summary;
    let max_hops = comp.funcs.len().saturating_add(1);
    let mut sub_roots = BTreeSet::new();

    for &fid in failed_fids {
        let mut cur = fid;
        let mut hops = 0usize;
        loop {
            if hops > max_hops
                || cur == init_fid
                || table.comp_of(cur) != Some(ci)
                || summary.total_inline_refs(cur) != 1
            {
                return None;
            }
            let parent = index.parent_of(cur)?;
            if parent == init_fid {
                sub_roots.insert(cur);
                break;
            }
            cur = parent;
            hops += 1;
        }
    }

    let method_refs = &index.const_method_refs;
    let mut subtrees: Vec<(Vec<FuncId>, usize)> = Vec::with_capacity(sub_roots.len());
    let mut union_subtree_fids = HashSet::new();

    for sub_root in sub_roots {
        let mut visited = BTreeSet::new();
        visited.insert(sub_root);
        let mut stack = vec![sub_root];
        let mut sub_weight = 0usize;

        while let Some(cur) = stack.pop() {
            if cur == init_fid
                || table.comp_of(cur) != Some(ci)
                || summary.total_inline_refs(cur) != 1
                || slim_set.binary_search(&cur).is_ok()
                || !union_subtree_fids.insert(cur)
            {
                return None;
            }
            let Some(fd) = module.func(cur) else {
                continue;
            };
            if module.func_dialect(fd) == erek_ir::Dialect::StaticArkTS {
                return None;
            }
            sub_weight = sub_weight.saturating_add(cached_inst_weight(inst_weights, cur));
            for &bid in &fd.blocks {
                let Some(block) = module.block(bid) else {
                    continue;
                };
                for &iid in &block.insts {
                    let Some(inst) = module.inst(iid) else {
                        continue;
                    };
                    match &inst.op {
                        Op::DefineFunc { body, .. } => {
                            if visited.insert(*body) {
                                stack.push(*body);
                            }
                        }
                        Op::DefineClass(cls) | Op::DefineSendableClass(cls) => {
                            if visited.insert(cls.ctor) {
                                stack.push(cls.ctor);
                            }
                            for &m in method_refs.get(cls.members) {
                                if visited.insert(m) {
                                    stack.push(m);
                                }
                            }
                        }
                        Op::AllocObject { shape }
                        | Op::AllocArray { shape: Some(shape) }
                        | Op::LoadConst(shape)
                        | Op::CreatePrivateNames { names: shape, .. } => {
                            for &m in method_refs.get(*shape) {
                                if visited.insert(m) {
                                    stack.push(m);
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
        subtrees.push((visited.into_iter().collect(), sub_weight));
    }

    Some(subtrees)
}

fn prepare_func_batch_map(
    module: &Module,
    index: &DecompileIndex,
    consumed: &BTreeSet<FuncId>,
    opts: &EmitOptions,
    static_names: Option<&crate::static_folds::StaticNameTable>,
    fids: Vec<FuncId>,
) -> BTreeMap<FuncId, PreparedFunc> {
    if fids.is_empty() {
        return BTreeMap::new();
    }
    if fids.len() == 1 {
        let f = fids[0];
        let mut out = BTreeMap::new();
        out.insert(
            f,
            prepare_func_ex_with_static_names(
                module,
                Some(index),
                f,
                !consumed.contains(&f),
                opts,
                static_names,
                Some(false),
            ),
        );
        return out;
    }
    let items: Vec<(FuncId, PreparedFunc)> = fids
        .into_par_iter()
        .map(|fid| {
            let top_level = !consumed.contains(&fid);
            (
                fid,
                prepare_func_ex_with_static_names(
                    module,
                    Some(index),
                    fid,
                    top_level,
                    opts,
                    static_names,
                    Some(false),
                ),
            )
        })
        .collect();
    items.into_iter().collect()
}

pub(crate) fn try_decompile_module_with_prebuilt(
    module: &Module,
    options: &EmitOptions,
    prebuilt: Option<PrebuiltModuleTables<'_>>,
    limits: BatchLimits,
) -> Result<DecompiledModule, crate::anchor::AnchorOverflowError> {
    let mut buf = Vec::new();
    let (stats, raw_anchors, overflow) =
        decompile_module_to_writer_capturing(module, options, prebuilt, limits, &mut buf)
            .unwrap_or_default();
    let text = String::from_utf8(buf)
        .unwrap_or_else(|e| String::from_utf8_lossy(&e.into_bytes()).into_owned());
    let anchors = crate::anchor::finalize_anchors(
        text.len(),
        options.capture_anchors,
        overflow,
        raw_anchors,
    )?;
    Ok(DecompiledModule {
        text,
        stats,
        anchors,
    })
}

/// Test-only helper exposing [`decompile_module`] with custom [`BatchLimits`].
#[cfg(test)]
pub(crate) fn decompile_module_with_limits(
    module: &Module,
    opts: &EmitOptions,
    limits: BatchLimits,
) -> DecompiledModule {
    try_decompile_module_with_prebuilt(module, opts, None, limits).unwrap_or_else(|_| {
        let mut no_anchors = opts.clone();
        no_anchors.capture_anchors = false;
        decompile_module_infallible(module, &no_anchors, limits)
    })
}

/// High-water `SharedMultiRefCache` diagnostics recorded across a multi-batch
/// module decompilation run (test scaling assertions).
#[cfg(test)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct SharedCacheAuditStats {
    pub(crate) peak_resident_ast_stmts: usize,
    pub(crate) peak_usage_dag_nodes: usize,
    pub(crate) peak_all_resident_fifo_len: usize,
    pub(crate) peak_prepared_funcs_len: usize,
}

/// Test-only helper exposing [`decompile_module`] with custom [`BatchLimits`]
/// and returning [`SharedCacheAuditStats`] across all batches.
#[cfg(test)]
pub(crate) fn decompile_module_with_limits_and_cache_audit(
    module: &Module,
    opts: &EmitOptions,
    limits: BatchLimits,
) -> (DecompiledModule, SharedCacheAuditStats) {
    let mut buf = Vec::new();
    let mut raw_audit = [0usize; 4];
    let (stats, raw_anchors, overflow) = decompile_module_to_writer_capturing_inner(
        module,
        opts,
        None,
        limits,
        false,
        Some(&mut raw_audit),
        &mut buf,
    )
    .unwrap_or_default();
    let text = String::from_utf8(buf)
        .unwrap_or_else(|e| String::from_utf8_lossy(&e.into_bytes()).into_owned());
    let anchors =
        crate::anchor::finalize_anchors(text.len(), opts.capture_anchors, overflow, raw_anchors)
            .unwrap_or_default();
    (
        DecompiledModule {
            text,
            stats,
            anchors,
        },
        SharedCacheAuditStats {
            peak_resident_ast_stmts: raw_audit[0],
            peak_usage_dag_nodes: raw_audit[1],
            peak_all_resident_fifo_len: raw_audit[2],
            peak_prepared_funcs_len: raw_audit[3],
        },
    )
}

/// Test-only helper exposing [`decompile_module`] with custom [`BatchLimits`]
/// and returning the high-water `SharedMultiRefCache` resident AST statement weight.
#[cfg(test)]
pub(crate) fn decompile_module_with_limits_and_cache_peak(
    module: &Module,
    opts: &EmitOptions,
    limits: BatchLimits,
) -> (DecompiledModule, usize) {
    let (out, audit) = decompile_module_with_limits_and_cache_audit(module, opts, limits);
    (out, audit.peak_resident_ast_stmts)
}

/// Test-only differential oracle running unpruned Full Pass 1 across all
/// connected init components (bypassing Stage 1A/1B Pass-1 pruning).
#[cfg(test)]
pub(crate) fn decompile_module_unpruned_pass1_with_limits(
    module: &Module,
    opts: &EmitOptions,
    limits: BatchLimits,
) -> DecompiledModule {
    let mut buf = Vec::new();
    let (stats, raw_anchors, overflow) =
        decompile_module_to_writer_capturing_with_mode(module, opts, None, limits, true, &mut buf)
            .unwrap_or_default();
    let text = String::from_utf8(buf)
        .unwrap_or_else(|e| String::from_utf8_lossy(&e.into_bytes()).into_owned());
    let anchors =
        crate::anchor::finalize_anchors(text.len(), opts.capture_anchors, overflow, raw_anchors)
            .unwrap_or_default();
    DecompiledModule {
        text,
        stats,
        anchors,
    }
}

pub(in crate::emit) struct CountingWriter<'a, W: ?Sized> {
    pub(in crate::emit) inner: &'a mut W,
    pub(in crate::emit) bytes_written: usize,
}

impl<W: Write + ?Sized> Write for CountingWriter<'_, W> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let n = self.inner.write(buf)?;
        self.bytes_written = self.bytes_written.saturating_add(n);
        Ok(n)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}

/// Stream a decompiled module directly to `out` without buffering all function
/// ASTs or the full module source text in memory.
///
/// Top-level functions and their transitive inline functions (closures, class
/// constructors/methods, object-shape methods, and extension-managed prototype
/// methods) are prepared in bounded parallel batches (`65,536` deduplicated
/// instructions / `512` functions), emitted in deterministic [`FuncId`] order,
/// written per function to `out`, and immediately dropped. Output bytes and
/// [`DecompileStats`] are 100% identical to [`decompile_module`].
pub fn decompile_module_to_writer<W: Write>(
    module: &Module,
    opts: &EmitOptions,
    out: &mut W,
) -> std::io::Result<DecompileStats> {
    decompile_module_to_writer_with_limits(module, opts, BatchLimits::default(), out)
}

pub(crate) fn decompile_module_to_writer_with_limits<W: Write>(
    module: &Module,
    opts: &EmitOptions,
    limits: BatchLimits,
    out: &mut W,
) -> std::io::Result<DecompileStats> {
    decompile_module_to_writer_capturing(module, opts, None, limits, out).map(|(stats, _, _)| stats)
}

pub(crate) fn decompile_module_to_writer_capturing<W: Write>(
    module: &Module,
    opts: &EmitOptions,
    prebuilt: Option<PrebuiltModuleTables<'_>>,
    limits: BatchLimits,
    raw_out: &mut W,
) -> std::io::Result<(
    DecompileStats,
    Vec<crate::anchor::SourceAnchor>,
    Option<usize>,
)> {
    decompile_module_to_writer_capturing_with_mode(module, opts, prebuilt, limits, false, raw_out)
}

fn decompile_module_to_writer_capturing_with_mode<W: Write>(
    module: &Module,
    opts: &EmitOptions,
    prebuilt: Option<PrebuiltModuleTables<'_>>,
    limits: BatchLimits,
    force_unpruned_pass1: bool,
    raw_out: &mut W,
) -> std::io::Result<(
    DecompileStats,
    Vec<crate::anchor::SourceAnchor>,
    Option<usize>,
)> {
    decompile_module_to_writer_capturing_inner(
        module,
        opts,
        prebuilt,
        limits,
        force_unpruned_pass1,
        None,
        raw_out,
    )
}

fn decompile_module_to_writer_capturing_inner<W: Write>(
    module: &Module,
    opts: &EmitOptions,
    prebuilt: Option<PrebuiltModuleTables<'_>>,
    limits: BatchLimits,
    force_unpruned_pass1: bool,
    cache_audit_out: Option<&mut [usize; 4]>,
    raw_out: &mut W,
) -> std::io::Result<(
    DecompileStats,
    Vec<crate::anchor::SourceAnchor>,
    Option<usize>,
)> {
    if module.dialect == erek_ir::Dialect::StaticArkTS {
        return static_arkts::decompile_static_module_to_writer_capturing_with_names(
            module,
            opts,
            prebuilt.as_ref().map(|p| p.index),
            prebuilt.as_ref().and_then(|p| p.static_names),
            prebuilt.as_ref().and_then(|p| p.ext_scan),
            limits,
            raw_out,
        );
    }
    let mut out_counter = CountingWriter {
        inner: raw_out,
        bytes_written: 0,
    };
    let out = &mut out_counter;

    // Consumed functions: closure bodies, class ctors, and every
    // MethodRef in the const pool (emitted inline, never top-level).
    let owned_index;
    let owned_consumed;
    let owned_weights;
    let (index, consumed, inst_weights, prebuilt_static_names, prebuilt_ext_scan) = match prebuilt {
        Some(p) => (
            p.index,
            p.consumed,
            p.inst_weights,
            p.static_names,
            p.ext_scan,
        ),
        None => {
            owned_index = DecompileIndex::build(module);
            owned_consumed = consumed_functions_cached(module, &owned_index.const_method_refs);
            owned_weights = precompute_func_inst_weights(module);
            (
                &owned_index,
                &owned_consumed,
                owned_weights.as_slice(),
                None,
                None,
            )
        }
    };
    let mixed_static_names: Option<std::sync::Arc<crate::static_folds::StaticNameTable>> =
        match prebuilt_static_names {
            Some(sn) => Some(std::sync::Arc::clone(sn)),
            None if crate::static_folds::StaticNameTable::module_has_any_static_func(module) => {
                Some(std::sync::Arc::new(
                    crate::static_folds::StaticNameTable::build(
                        module,
                        Some(&index.static_lambdas),
                        opts.active_overlay(),
                        None,
                        opts.is_forensic(),
                        crate::static_folds::StaticGlobalGrouping::PerClass,
                    ),
                ))
            }
            None => None,
        };
    let ext_module_scan: Option<std::sync::Arc<dyn std::any::Any + Send + Sync>> =
        match prebuilt_ext_scan {
            Some(scan) => Some(std::sync::Arc::clone(scan)),
            None => compute_extension_module_scan(module, opts),
        };

    let mut em = Emitter::new_internal(module, Some(index), opts, module.dialect);
    em.static_names = mixed_static_names.clone();
    em.ext_module_scan = ext_module_scan;
    out.write_all("// Decompiled by erek-decompile (erek) — Stage B + emission v1.\n".as_bytes())?;
    out.write_all(
        "// Fallback honesty: `/* fallback Op … */` marks unrecoverable ops; `/* elided … */` marks deliberately dropped compiler guards.\n"
            .as_bytes(),
    )?;
    if opts.ts {
        out.write_all(
            "// TypeScript mode: annotations come from IR signatures (≤11-format files only, format fact #A7); functions without signatures keep bare parameter lists.\n"
                .as_bytes(),
        )?;
    }

    let slot_names = &index.slot_names;
    let primary_cid = (0..module.classes.len())
        .map(|i| erek_ir::ClassId::new(i as u32))
        .find(|&cid| {
            module
                .class(cid)
                .is_some_and(|c| c.role.is_global() || sym_str(module, c.descriptor) == "L_GLOBAL;")
        })
        .unwrap_or_else(|| erek_ir::ClassId::new(0));
    let record_env = index.per_class_env.as_ref().and_then(|m| {
        m.get(&primary_cid)
            .or_else(|| m.get(&erek_ir::ClassId::new(0)))
    });
    let fallback_cls_esm = (module.imports.is_empty()
        && module.exports.is_empty()
        && module.module_requests.is_empty())
    .then(|| module.class_es_module(primary_cid))
    .flatten();
    let eff_imports = fallback_cls_esm
        .map(|e| e.imports.as_slice())
        .unwrap_or(&module.imports);
    let eff_exports = fallback_cls_esm
        .map(|e| e.exports.as_slice())
        .unwrap_or(&module.exports);
    let eff_requests = fallback_cls_esm
        .map(|e| e.module_requests.as_slice())
        .unwrap_or(&module.module_requests);

    // Imports (1:1 enum mapping, plus side-effect-only module requests in exact
    // `[[RequestedModules]]` index order).
    let mut import_buf = String::new();
    emit_esm_imports(
        module,
        eff_imports,
        eff_exports,
        eff_requests,
        record_env.map(|env| env.import_locals.as_slice()),
        &mut em.fn_names,
        &|spec| render_sym_string(module, spec),
        &mut import_buf,
    );
    out.write_all(import_buf.as_bytes())?;

    // Global-binding name RESERVATION (the hoist itself is now
    // module-only — see below): `StoreGlobal`/`StoreGlobalRecord`/
    // `TryStoreGlobal` names must not collide with minted temporaries.
    // Module outputs still hoist `var name;` per name: undeclared
    // stores are an early error under es2abc's module mode (d-P4 — the
    // recompile gate found this: ReferenceError on every global store).
    // N72-C4: record stores (source-level `let`/`const`/`class` at
    // global scope) share this story — the module-scope `var` shadows
    // the global object inside the emitted module exactly like the
    // lexical record did (recover.rs `Stmt::GlobalStore` fold).
    let is_hermes_abi = module
        .functions
        .first()
        .is_some_and(|f| f.frame_abi == erek_ir::FrameAbi::HERMES_DEFAULT);
    let mut globals = BTreeSet::new();
    let mut record_globals = BTreeSet::new();
    crate::names::for_each_live_inst(module, |inst| match &inst.op {
        Op::TryStoreGlobal { name, .. } => {
            let n = sanitize(&sym_str(module, *name));
            em.fn_names.reserve(&n);
            if is_hermes_abi {
                globals.insert(n);
            }
        }
        Op::StoreGlobal { name, .. } => {
            let n = sanitize(&sym_str(module, *name));
            em.fn_names.reserve(&n);
            if !is_hermes_abi {
                globals.insert(n);
            }
        }
        Op::StoreGlobalRecord { name, .. } => {
            let n = sanitize(&sym_str(module, *name));
            if record_globals.insert(n.clone()) {
                em.fn_names.reserve(&n);
            }
        }
        _ => {}
    });
    for g in &globals {
        em.module_predecls.insert(g.clone());
        writeln!(out, "var {g};")?;
    }
    // N74 residual (decl-lex-configurable-global): a name stored ONLY
    // via StoreGlobalRecord is a source-level LEXICAL global
    // (let/const/class at script top level). A `var` hoist lowers to
    // `stglobalvar` under es2abc script mode — a REAL store that
    // clobbers a same-named configurable global-object property
    // (ark_js_vm overwrites it: `var Array;` made `this.Array` read
    // undefined). Hoist as `let` instead: `sttoglobalrecord`, the
    // declarative record — the global object stays untouched.
    for g in record_globals.difference(&globals) {
        em.module_predecls.insert(g.clone());
        writeln!(out, "let {g};")?;
    }
    // N74-W4: the hoisted `var` initializes the binding at module
    // evaluation, destroying the undeclared-read/TDZ windows (a sloppy
    // store creates the global AT the store; es2abc compiles function
    // bodies STRICT, so an undeclared STORE is itself a ReferenceError
    // — the hoist cannot simply be dropped, probe probe2.js). The
    // window is instead restored per-binding by
    // [`folds::late_decl_fold`], which converts the first root-level
    // store into the declaration (a function-scope `let` shadowing the
    // module `var`: reads before it throw the same ReferenceError).

    // Module-slot predeclarations (gap G2: `module_slot_names` resolves
    // the slot↔binding-name correspondence from file evidence — TDZ
    // guard names and stored definitions; evidence-free slots keep the
    // synthetic `m{index}` fallback). Declaring them at module scope
    // keeps the output strict-mode-parseable AND gives the trailing
    // `export { name }` records a binding to reference.
    let mut local_slots = BTreeSet::new();
    let mut unresolved_ns_slots = BTreeSet::new();
    crate::names::for_each_live_inst(module, |inst| match &inst.op {
        Op::LoadModuleVar {
            index: sidx,
            kind: erek_ir::ModuleVarKind::Local | erek_ir::ModuleVarKind::SendableLocal,
        }
        | Op::StoreModuleVar { index: sidx, .. } => {
            local_slots.insert(*sidx);
        }
        Op::GetModuleNamespace { index: ns_idx }
            if record_env
                .and_then(|env| env.namespace_slots.get(ns_idx))
                .is_none() =>
        {
            unresolved_ns_slots.insert(*ns_idx);
        }
        _ => {}
    });
    // Top-level functions (computed ahead of local-slot predeclarations so an
    // active `DecompileExtension` or `--ts` enum hoist can suppress duplicate
    // `let <Name>;` hoists consistently with `--split-modules`).
    let top_funcs: Vec<FuncId> = (0..module.functions.len())
        .map(|i| FuncId::new(i as u32))
        .filter(|f| !consumed.contains(f))
        .collect();

    let mut suppressed_lets = BTreeSet::new();
    let mut unwrapped_inits = BTreeSet::new();
    let mut pass1_orphans = BTreeSet::new();
    let mut visited_in_init_tree: Vec<bool> = Vec::new();
    let enum_enabled = opts.ts || opts.has_sugar_extension();
    let ext_unwraps_init = !opts.call_entry && opts.has_sugar_extension();
    let init_funcs: Vec<FuncId> = if ext_unwraps_init || (enum_enabled && !local_slots.is_empty()) {
        top_funcs
            .iter()
            .copied()
            .filter(|&f| {
                module.func(f).is_some_and(|fd| {
                    fd.role.is_module_init() || sym_str(module, fd.name) == "func_main_0"
                })
            })
            .collect()
    } else {
        Vec::new()
    };
    if !init_funcs.is_empty() && ext_unwraps_init {
        unwrapped_inits.extend(init_funcs.iter().copied());
    }
    let scope_table = OrphanScopeTable::build(module, index, consumed, &unwrapped_inits);

    // Pass 1: Exact sound Two-Stage (`1A` Slim Set + `1B` `NameScopes` /
    // `OrphanScopeTable` prefilter escalation) bounded streaming pre-scan.
    // Pass 1's sole outputs are `suppressed_lets` and `pass1_orphans`.
    if !init_funcs.is_empty() {
        let table =
            InitComponentTable::build(module, &index.const_method_refs, inst_weights, &init_funcs);
        let num_comps = table.comps.len();
        let force_all_full = force_unpruned_pass1
            || is_hermes_abi
            || !index.hbc_create_gen_helpers.is_empty()
            || !index.hbc_spawn_async_helpers.is_empty();

        let mut immediate_full = vec![false; num_comps];
        let mut slim_sets: Vec<Vec<FuncId>> = vec![Vec::new(); num_comps];
        let mut slim_weights: Vec<usize> = vec![0usize; num_comps];
        let mut slim_comp_indices: Vec<usize> = Vec::new();
        for (ci, comp) in table.comps.iter().enumerate() {
            if force_all_full {
                immediate_full[ci] = true;
                continue;
            }
            match try_build_slim_init_set(module, index, inst_weights, comp) {
                Some((s_fids, s_weight)) => {
                    slim_sets[ci] = s_fids;
                    slim_weights[ci] = s_weight;
                    slim_comp_indices.push(ci);
                }
                None => {
                    immediate_full[ci] = true;
                }
            }
        }

        // Stage 1A: Bounded parallel streaming over Slim Sets (`init_fid` +
        // direct single-ref leaf `DefineFunc` children) to extract
        // `suppressed_lets`, `comp_root_decls`, and Slim-Set orphans.
        let mut comp_root_decls: Vec<HashSet<String>> = vec![HashSet::new(); num_comps];
        let mut slim_orphans_by_comp: Vec<BTreeSet<String>> = vec![BTreeSet::new(); num_comps];
        let empty_root_decls: HashSet<String> = HashSet::new();
        let mut slim_cursor = 0usize;
        while slim_cursor < slim_comp_indices.len() {
            let batch_start = slim_cursor;
            let mut batch_funcs_count = 0usize;
            let mut batch_inst_weight = 0usize;
            while slim_cursor < slim_comp_indices.len() {
                let ci = slim_comp_indices[slim_cursor];
                let c_len = slim_sets[ci].len();
                let c_weight = slim_weights[ci];
                if slim_cursor > batch_start
                    && (batch_funcs_count.saturating_add(c_len) > limits.max_funcs
                        || batch_inst_weight.saturating_add(c_weight) > limits.max_insts)
                {
                    break;
                }
                batch_funcs_count = batch_funcs_count.saturating_add(c_len);
                batch_inst_weight = batch_inst_weight.saturating_add(c_weight);
                slim_cursor += 1;
                if batch_funcs_count >= limits.max_funcs || batch_inst_weight >= limits.max_insts {
                    break;
                }
            }

            let mut batch_fids = Vec::with_capacity(batch_funcs_count);
            for &ci in &slim_comp_indices[batch_start..slim_cursor] {
                batch_fids.extend_from_slice(&slim_sets[ci]);
            }
            let mut slim_batch = prepare_func_batch_map(
                module,
                index,
                consumed,
                opts,
                mixed_static_names.as_deref(),
                batch_fids,
            );

            for &ci in &slim_comp_indices[batch_start..slim_cursor] {
                let init_fid = table.comps[ci].init_funcs[0];
                if slim_sets[ci].len() <= 1 {
                    if let Some(pre) = slim_batch.remove(&init_fid) {
                        if !local_slots.is_empty()
                            && ext_unwraps_init
                            && let Some(ext) = opts.extension.as_deref()
                        {
                            suppressed_lets.extend(ext.main_suppressed_let_names(&pre));
                        }
                        if unwrapped_inits.contains(&init_fid) {
                            comp_root_decls[ci] = collect_root_init_decls(&pre);
                        }
                        let rdecls_for_init = &comp_root_decls[ci];
                        let anc = scope_table.top_emitted_ancestor(module, index, init_fid);
                        let eff_rdecls = if anc == init_fid {
                            rdecls_for_init
                        } else {
                            &empty_root_decls
                        };
                        slim_orphans_by_comp[ci].extend(
                            scope_table.orphans_in_prepared_func(module, index, &pre, eff_rdecls),
                        );
                    }
                    continue;
                }

                let mut unit_map = BTreeMap::new();
                for &fid in &slim_sets[ci] {
                    if let Some(prep) = slim_batch.remove(&fid) {
                        unit_map.insert(fid, prep);
                    }
                }
                folds::desugar_hbc_v1_coroutines(module, Some(index), &mut unit_map);
                folds::desugar_lexical_this_and_new_target(
                    module,
                    Some(index),
                    &index.const_method_refs,
                    &mut unit_map,
                );
                let slim_enums = crate::ts_enum::desugar_ts_enums_in_batch(
                    module,
                    Some(&index.desugar_summary),
                    &index.const_method_refs,
                    &mut unit_map,
                );

                if !local_slots.is_empty()
                    && let Some(pre) = unit_map.get(&init_fid)
                {
                    if ext_unwraps_init && let Some(ext) = opts.extension.as_deref() {
                        suppressed_lets.extend(ext.main_suppressed_let_names(pre));
                        suppressed_lets.extend(crate::ts_enum::collect_emitted_enum_names(
                            &pre.body,
                            &slim_enums,
                        ));
                    } else {
                        suppressed_lets.extend(
                            crate::ts_enum::collect_root_module_stored_enum_names(
                                &pre.body,
                                &slim_enums,
                            ),
                        );
                    }
                }
                if unwrapped_inits.contains(&init_fid)
                    && let Some(pre) = unit_map.get(&init_fid)
                {
                    comp_root_decls[ci] = collect_root_init_decls(pre);
                }
                let rdecls_for_init = &comp_root_decls[ci];
                for (&fid, prep) in &unit_map {
                    let anc = scope_table.top_emitted_ancestor(module, index, fid);
                    let eff_rdecls = if anc == init_fid {
                        rdecls_for_init
                    } else {
                        &empty_root_decls
                    };
                    slim_orphans_by_comp[ci].extend(
                        scope_table.orphans_in_prepared_func(module, index, prep, eff_rdecls),
                    );
                }
            }
            // `slim_batch` drops immediately here before the next Slim batch!
        }

        // Stage 1B: Exact sound `NameScopes` + `OrphanScopeTable` parallel
        // prefilter over remaining component functions (`comp.funcs \ slim_set`),
        // escalating ONLY isolated ancestor/descendant subtrees when self-contained
        // (or the whole component when cross-referenced).
        let mut escalated_full = vec![false; num_comps];
        let mut escalated_subtrees_by_comp: Vec<Vec<(Vec<FuncId>, usize)>> =
            vec![Vec::new(); num_comps];
        if !slim_comp_indices.is_empty() {
            let has_fallback_slot = index_has_fallback_module_slot(index);
            let active_overlay = opts.active_overlay();
            let mut rem_tasks: Vec<(u32, FuncId)> = Vec::new();
            for &ci in &slim_comp_indices {
                let sset = &slim_sets[ci];
                for &fid in &table.comps[ci].funcs {
                    if sset.binary_search(&fid).is_err() {
                        rem_tasks.push((ci as u32, fid));
                    }
                }
            }
            let mut failed_by_comp: Vec<Vec<FuncId>> = vec![Vec::new(); num_comps];
            if !rem_tasks.is_empty() {
                let failed_pairs: Vec<(usize, FuncId)> = rem_tasks
                    .par_iter()
                    .filter_map(|&(ci_u32, fid)| {
                        let ci = ci_u32 as usize;
                        let init_fid = table.comps[ci].init_funcs[0];
                        let eff_root_decls = if !comp_root_decls[ci].is_empty()
                            && scope_table.top_emitted_ancestor(module, index, fid) == init_fid
                        {
                            &comp_root_decls[ci]
                        } else {
                            &empty_root_decls
                        };
                        func_can_yield_unowned_orphan(
                            module,
                            fid,
                            index,
                            active_overlay,
                            &scope_table,
                            eff_root_decls,
                            has_fallback_slot,
                        )
                        .then_some((ci, fid))
                    })
                    .collect();
                for (ci, fid) in failed_pairs {
                    failed_by_comp[ci].push(fid);
                }
            }
            for &ci in &slim_comp_indices {
                if failed_by_comp[ci].is_empty() {
                    pass1_orphans.extend(std::mem::take(&mut slim_orphans_by_comp[ci]));
                    continue;
                }
                match try_collect_isolated_pass1_subtrees(
                    module,
                    index,
                    &table,
                    inst_weights,
                    ci,
                    &slim_sets[ci],
                    &failed_by_comp[ci],
                ) {
                    Some(subtrees) => {
                        pass1_orphans.extend(std::mem::take(&mut slim_orphans_by_comp[ci]));
                        escalated_subtrees_by_comp[ci] = subtrees;
                    }
                    None => {
                        escalated_full[ci] = true;
                    }
                }
            }
        }

        // Stage 1C: Bounded parallel streaming ONLY for escalated subtrees and
        // full-fallback components (`immediate_full[ci] || escalated_full[ci]`).
        let mut stage1c_units: Vec<Pass1StageCUnit> = Vec::new();
        for ci in 0..num_comps {
            if immediate_full[ci] || escalated_full[ci] {
                stage1c_units.push(Pass1StageCUnit::FullComp { ci });
            } else {
                for (sub_fids, sub_w) in std::mem::take(&mut escalated_subtrees_by_comp[ci]) {
                    stage1c_units.push(Pass1StageCUnit::Subtree {
                        ci,
                        fids: sub_fids,
                        inst_weight: sub_w,
                    });
                }
            }
        }

        let mut precomputed_init_roots: HashMap<FuncId, HashSet<String>> = HashMap::new();
        for &ci in &slim_comp_indices {
            if !escalated_full[ci] && !comp_root_decls[ci].is_empty() {
                let init_fid = table.comps[ci].init_funcs[0];
                precomputed_init_roots.insert(init_fid, std::mem::take(&mut comp_root_decls[ci]));
            }
        }

        let mut unit_cursor = 0usize;
        while unit_cursor < stage1c_units.len() {
            let batch_start = unit_cursor;
            let mut batch_funcs_count = 0usize;
            let mut batch_inst_weight = 0usize;
            while unit_cursor < stage1c_units.len() {
                let (u_len, u_weight) = match &stage1c_units[unit_cursor] {
                    Pass1StageCUnit::FullComp { ci } => {
                        let c = &table.comps[*ci];
                        (c.funcs.len(), c.inst_weight)
                    }
                    Pass1StageCUnit::Subtree {
                        fids, inst_weight, ..
                    } => (fids.len(), *inst_weight),
                };
                if unit_cursor > batch_start
                    && (batch_funcs_count.saturating_add(u_len) > limits.max_funcs
                        || batch_inst_weight.saturating_add(u_weight) > limits.max_insts)
                {
                    break;
                }
                batch_funcs_count = batch_funcs_count.saturating_add(u_len);
                batch_inst_weight = batch_inst_weight.saturating_add(u_weight);
                unit_cursor += 1;
                if batch_funcs_count >= limits.max_funcs || batch_inst_weight >= limits.max_insts {
                    break;
                }
            }

            let mut batch_fids = Vec::with_capacity(batch_funcs_count);
            for unit in &stage1c_units[batch_start..unit_cursor] {
                match unit {
                    Pass1StageCUnit::FullComp { ci } => {
                        batch_fids.extend_from_slice(&table.comps[*ci].funcs);
                    }
                    Pass1StageCUnit::Subtree { fids, .. } => {
                        batch_fids.extend_from_slice(fids);
                    }
                }
            }
            let mut pass1_batch = prepare_func_batch_map(
                module,
                index,
                consumed,
                opts,
                mixed_static_names.as_deref(),
                batch_fids,
            );

            for unit in &stage1c_units[batch_start..unit_cursor] {
                let (ci, unit_fids): (usize, &[FuncId]) = match unit {
                    Pass1StageCUnit::FullComp { ci } => (*ci, &table.comps[*ci].funcs),
                    Pass1StageCUnit::Subtree { ci, fids, .. } => (*ci, fids),
                };
                let mut unit_map = BTreeMap::new();
                for &fid in unit_fids {
                    if let Some(prep) = pass1_batch.remove(&fid) {
                        unit_map.insert(fid, prep);
                    }
                }
                folds::desugar_hbc_v1_coroutines(module, Some(index), &mut unit_map);
                folds::desugar_lexical_this_and_new_target(
                    module,
                    Some(index),
                    &index.const_method_refs,
                    &mut unit_map,
                );
                let init_enums = crate::ts_enum::desugar_ts_enums_in_batch(
                    module,
                    Some(&index.desugar_summary),
                    &index.const_method_refs,
                    &mut unit_map,
                );

                if matches!(unit, Pass1StageCUnit::FullComp { .. })
                    && immediate_full[ci]
                    && !local_slots.is_empty()
                {
                    for &f in &table.comps[ci].init_funcs {
                        if let Some(pre) = unit_map.get(&f) {
                            if ext_unwraps_init && let Some(ext) = opts.extension.as_deref() {
                                suppressed_lets.extend(ext.main_suppressed_let_names(pre));
                                suppressed_lets.extend(crate::ts_enum::collect_emitted_enum_names(
                                    &pre.body,
                                    &init_enums,
                                ));
                            } else {
                                suppressed_lets.extend(
                                    crate::ts_enum::collect_root_module_stored_enum_names(
                                        &pre.body,
                                        &init_enums,
                                    ),
                                );
                            }
                        }
                    }
                }

                collect_orphans_in_prepared_batch_with_roots(
                    module,
                    index,
                    &scope_table,
                    &unwrapped_inits,
                    &precomputed_init_roots,
                    &unit_map,
                    &mut pass1_orphans,
                );
            }
            // `pass1_batch` drops immediately here before the next Stage-1C batch!
        }
        visited_in_init_tree = table.visited_in_init_tree;
    }
    for sname in &suppressed_lets {
        em.fn_names.reserve(sname);
    }

    let mut declared_module_locals = suppressed_lets;
    for s in &local_slots {
        let name = record_env
            .and_then(|env| env.local_slots.get(s))
            .or_else(|| slot_names.get(s))
            .cloned()
            .unwrap_or_else(|| crate::names::module_slot_fallback(*s));
        em.fn_names.reserve(&name);
        if declared_module_locals.insert(name.clone()) {
            em.module_predecls.insert(name.clone());
            writeln!(out, "let {name};")?;
        }
    }
    for ns_idx in &unresolved_ns_slots {
        let name = crate::names::namespace_fallback(*ns_idx);
        em.fn_names.reserve(&name);
        if declared_module_locals.insert(name.clone()) {
            em.module_predecls.insert(name.clone());
            writeln!(out, "let {name};")?;
        }
    }

    // Orphan lexical-slot predeclarations (G1; see `orphans.rs`), scanning only
    // functions not already covered by `init_tree` in Pass 1.
    let mut orphan_names = pass1_orphans;
    collect_remaining_module_orphans(
        module,
        index,
        &scope_table,
        &visited_in_init_tree,
        &mut orphan_names,
    );
    drop(visited_in_init_tree);
    for name in orphan_names {
        em.fn_names.reserve(&name);
        if !declared_module_locals.contains(&name)
            && !globals.contains(&name)
            && !record_globals.contains(&name)
        {
            em.module_predecls.insert(name.clone());
            writeln!(out, "let {name}; /* orphan lexenv slot (G1) */")?;
        }
    }

    // Pass 2: Emit top-level functions in bounded parallel batches with zero
    // cross-batch AST retention (`ModuleDesugarSummary` makes every batch 100%
    // invariant across `BatchLimits`).
    let can_cache_multi_ref = top_funcs.len() > 1
        && index.desugar_summary.has_any_multi_ref_inline_subtree()
        && index.hbc_create_gen_helpers.is_empty();
    let evict_at_top_ord: Vec<Vec<FuncId>> = if can_cache_multi_ref {
        compute_multi_ref_eviction_schedule(module, index, consumed, &top_funcs)
    } else {
        Vec::new()
    };

    let mut entry_call: Option<String> = None;
    let mut fn_buf = String::new();
    let mut cursor = 0usize;
    while cursor < top_funcs.len() {
        let prev_cursor = cursor;
        let (take, batch_fids) = next_bounded_top_batch_with_cache(
            module,
            &index.const_method_refs,
            inst_weights,
            &top_funcs[cursor..],
            limits,
            can_cache_multi_ref.then_some(&em.shared_inline_cache),
        );
        let chunk = &top_funcs[cursor..cursor + take];
        cursor += take;

        let mut pass2_batch = prepare_func_batch_map(
            module,
            index,
            consumed,
            opts,
            mixed_static_names.as_deref(),
            batch_fids,
        );
        folds::desugar_hbc_v1_coroutines(module, Some(index), &mut pass2_batch);
        let use_cache_this_batch =
            can_cache_multi_ref && (!em.shared_inline_cache.is_empty() || cursor < top_funcs.len());
        folds::desugar_lexical_this_and_new_target_with_cache(
            module,
            Some(index),
            &index.const_method_refs,
            &mut pass2_batch,
            use_cache_this_batch.then_some(&mut em.shared_inline_cache),
        );
        if opts.ts || opts.has_sugar_extension() {
            em.ts_enums
                .extend(crate::ts_enum::desugar_ts_enums_in_batch(
                    module,
                    Some(&index.desugar_summary),
                    &index.const_method_refs,
                    &mut pass2_batch,
                ));
        }

        em.prepared = pass2_batch;
        run_batch_extension_hooks_with_cache(
            module,
            opts,
            em.ext_module_scan.as_deref(),
            &em.prepared,
            can_cache_multi_ref.then_some(&em.shared_inline_cache),
            &mut em.ext_func_memo,
            &mut em.ext_plans,
        );

        for &f in chunk {
            fn_buf.clear();
            em.run_extension_precompute(f);
            em.base_byte_offset = out.bytes_written;
            let is_module_init = module.func(f).is_some_and(|fd| {
                fd.role.is_module_init() || sym_str(module, fd.name) == "func_main_0"
            });
            if !opts.call_entry
                && is_module_init
                && opts.has_sugar_extension()
                && em.try_emit_extension_module_init(f, &mut fn_buf)
            {
                em.sugar_components.clear();
                out.write_all(fn_buf.as_bytes())?;
                if fn_buf.capacity() > MAX_RETAINED_FN_BUF {
                    fn_buf = String::new();
                }
                continue;
            }
            let emitted = em.emit_top_level_function(f, &mut fn_buf);
            if opts.call_entry && is_module_init {
                entry_call = Some(emitted.emitted_name);
            }
            if opts.has_sugar_extension() {
                em.sugar_components.clear();
            }
            out.write_all(fn_buf.as_bytes())?;
            if fn_buf.capacity() > MAX_RETAINED_FN_BUF {
                fn_buf = String::new();
            }
        }
        if use_cache_this_batch {
            let mut dead_in_batch: HashSet<FuncId> = HashSet::new();
            for ord in prev_cursor..cursor {
                if let Some(evict_list) = evict_at_top_ord.get(ord) {
                    for &dead_fid in evict_list {
                        dead_in_batch.insert(dead_fid);
                        em.shared_inline_cache.evict(dead_fid, index);
                    }
                }
            }
            let finished_batch = std::mem::take(&mut em.prepared);
            if cursor >= top_funcs.len() {
                drop(finished_batch);
                em.shared_inline_cache.clear();
                em.ts_enums.clear();
                em.ext_plans.clear();
            } else {
                let mut candidates: BTreeMap<FuncId, PreparedFunc> = BTreeMap::new();
                for (fid, pre) in finished_batch {
                    if !pre.top_level
                        && !dead_in_batch.contains(&fid)
                        && !em.shared_inline_cache.has_prepared_ast(fid)
                        && index.desugar_summary.is_in_multi_ref_inline_subtree(fid)
                    {
                        candidates.insert(fid, pre);
                    }
                }
                if !candidates.is_empty() {
                    em.shared_inline_cache.store_prepared_batch(
                        module,
                        index,
                        candidates,
                        limits.max_insts,
                    );
                }
                em.ts_enums.retain(|efid, _| {
                    em.shared_inline_cache.has_prepared_ast(*efid)
                        && index
                            .parent_of(*efid)
                            .is_some_and(|p| em.shared_inline_cache.has_prepared_ast(p))
                });
                em.ext_plans
                    .retain(|pfid, _| em.shared_inline_cache.has_prepared_ast(*pfid));
            }
        } else {
            em.prepared.clear();
            em.ts_enums.clear();
            em.ext_plans.clear();
        }
        em.sugar_components.clear();
    }

    // The recompile gate: invoke the module entry point WITH the
    // script-level receiver. The VM binds a script main's `this` to
    // the global object at entry (ark sloppy script semantics; the
    // this-role frame slot, erek_ir::frame) — a plain call would give
    // the wrapper `undefined` under es2abc's strict functions (N74:
    // test262 dream-gate class `top-level-this-undefined`). The
    // emitted file's own top-level `this` is exactly that receiver:
    // globalThis in a script, undefined in a module (matching module
    // semantics — the plain call already behaved correctly there).
    if let Some(name) = entry_call {
        writeln!(out, "{name}.call(this);")?;
    }

    // Exports (1:1 enum mapping). The local side is a module-scope
    // binding (resolved G2 slot names included); the `as` side is a
    // ModuleExportName — an IdentifierName, reserved words legal.
    let export_index = ExportLocalIndex::build(module, eff_exports, record_env);
    for exp in eff_exports {
        match exp {
            ExportDecl::Local {
                local_name,
                export_name,
            } => {
                let local = export_index.resolve(&sym_str(module, *local_name));
                let export = module_facing_name(module, &sym_str(module, *export_name));
                if local == export {
                    writeln!(out, "export {{ {local} }};")?;
                } else {
                    writeln!(out, "export {{ {local} as {export} }};")?;
                }
            }
            ExportDecl::Indirect {
                export_name,
                import_name,
                module_request,
            } => {
                let import = module_facing_name(module, &sym_str(module, *import_name));
                let export = module_facing_name(module, &sym_str(module, *export_name));
                let spec = render_sym_string(module, *module_request);
                writeln!(out, "export {{ {import} as {export} }} from {spec};")?;
            }
            ExportDecl::Star { module_request } => {
                let spec = render_sym_string(module, *module_request);
                writeln!(out, "export * from {spec};")?;
            }
        }
    }

    out.flush()?;
    if opts.capture_anchors && u32::try_from(out.bytes_written).is_err() {
        em.anchor_overflow = Some(out.bytes_written);
    }
    if let Some(slot) = cache_audit_out {
        #[cfg(test)]
        {
            *slot = [
                em.shared_inline_cache.peak_resident_ast_stmts(),
                em.shared_inline_cache.peak_usage_dag_nodes(),
                em.shared_inline_cache.peak_all_resident_fifo_len(),
                em.shared_inline_cache.peak_prepared_funcs_len(),
            ];
        }
        #[cfg(not(test))]
        {
            let _ = slot;
        }
    }
    Ok((em.stats, em.anchors, em.anchor_overflow))
}

/// Emit ES `import` declarations and side-effect-only `import "spec";` requests
/// in exact `module_requests` (`[[RequestedModules]]`) evaluation order, using
/// `import_locals` to disambiguate any import bindings colliding with module-top
/// declarations (`import { foo as foo$1 }`).
#[allow(
    clippy::too_many_arguments,
    reason = "ESM import emitter coordinates module pool, import/export/request slices, disambiguated locals, legalizer, and specifier formatter"
)]
pub(crate) fn emit_esm_imports(
    module: &Module,
    imports: &[ImportDecl],
    exports: &[ExportDecl],
    module_requests: &[erek_ir::module::ModuleRequest],
    import_locals: Option<&[String]>,
    fn_names: &mut Legalizer,
    resolve_spec: &dyn Fn(erek_ir::Sym) -> String,
    out: &mut String,
) {
    let mut indirect_or_star = HashSet::new();
    for exp in exports {
        match exp {
            ExportDecl::Indirect { module_request, .. } | ExportDecl::Star { module_request } => {
                indirect_or_star.insert(*module_request);
            }
            ExportDecl::Local { .. } => {}
        }
    }

    let emit_one_import =
        |imp_idx: usize, imp: &ImportDecl, fn_names: &mut Legalizer, out: &mut String| match imp {
            ImportDecl::Regular {
                local_name,
                import_name,
                module_request,
            } => {
                let local = import_locals
                    .and_then(|v| v.get(imp_idx))
                    .cloned()
                    .unwrap_or_else(|| sanitize(&sym_str(module, *local_name)));
                let import = module_facing_name(module, &sym_str(module, *import_name));
                let spec = resolve_spec(*module_request);
                fn_names.reserve(&local);
                if import == "default" && is_legal_ident(&local) {
                    out.push_str(&format!("import {local} from {spec};\n"));
                } else if local == import && is_legal_ident(&local) {
                    out.push_str(&format!("import {{ {local} }} from {spec};\n"));
                } else {
                    out.push_str(&format!("import {{ {import} as {local} }} from {spec};\n"));
                }
            }
            ImportDecl::Namespace {
                local_name,
                module_request,
            } => {
                let local = import_locals
                    .and_then(|v| v.get(imp_idx))
                    .cloned()
                    .unwrap_or_else(|| sanitize(&sym_str(module, *local_name)));
                let spec = resolve_spec(*module_request);
                fn_names.reserve(&local);
                out.push_str(&format!("import * as {local} from {spec};\n"));
            }
        };

    let mut imports_by_req: HashMap<erek_ir::Sym, Vec<usize>> =
        HashMap::with_capacity(imports.len());
    for (imp_idx, imp) in imports.iter().enumerate() {
        let req_sym = match imp {
            ImportDecl::Regular { module_request, .. }
            | ImportDecl::Namespace { module_request, .. } => *module_request,
        };
        imports_by_req.entry(req_sym).or_default().push(imp_idx);
    }

    let mut emitted_imp = vec![false; imports.len()];
    let mut seen_req_specs = HashSet::new();
    for req in module_requests {
        if !seen_req_specs.insert(req.specifier) {
            continue;
        }
        if let Some(indices) = imports_by_req.get(&req.specifier) {
            for &imp_idx in indices {
                emitted_imp[imp_idx] = true;
                emit_one_import(imp_idx, &imports[imp_idx], fn_names, out);
            }
        } else if !indirect_or_star.contains(&req.specifier) {
            let spec = resolve_spec(req.specifier);
            out.push_str(&format!("import {spec};\n"));
        }
    }

    for (imp_idx, imp) in imports.iter().enumerate() {
        if !emitted_imp[imp_idx] {
            emit_one_import(imp_idx, imp, fn_names, out);
        }
    }
}

/// A module-facing name (`export { x as NAME }`, `import { NAME as x }`) is an
/// ES2022 `ModuleExportName` (`IdentifierName` or `StringLiteral`): reserved
/// words are legal unquoted (`as default`), and non-identifier names emit as
/// quoted string literals (`export { x as "a-b" }`) rather than mangling the
/// public export contract.
pub(crate) fn module_facing_name(module: &Module, raw: &str) -> String {
    if crate::legalize::is_ident_name(raw) {
        raw.to_string()
    } else {
        render_pool_string(module, raw)
    }
}

/// Pre-indexed `ExportDecl::Local` lookup table for one `EsModule` record
/// (`#103` `P3-DEC-1`), resolving each local export binding in `O(1)` amortized
/// (`O(|exports| + |local_slots|)` total) while preserving exact deterministic
/// emission order (`N20`).
///
/// When `raw_local` is a compiler-synthetic default export tag (such as
/// `*default*`) whose local module slot already resolved to a concrete binding
/// in `record_env`, resolves the export clause to that slot identifier instead
/// of declaring a second uninitialized `let _default_;`.
pub(crate) struct ExportLocalIndex<'a> {
    env: Option<&'a crate::names::RecordModuleEnv>,
    env_local_names: HashSet<&'a str>,
    slot_by_raw_local: HashMap<String, u32>,
    all_sanitized: HashSet<String>,
}

impl<'a> ExportLocalIndex<'a> {
    pub(crate) fn build(
        module: &Module,
        exports: &[ExportDecl],
        record_env: Option<&'a crate::names::RecordModuleEnv>,
    ) -> Self {
        let Some(env) = record_env else {
            return Self {
                env: None,
                env_local_names: HashSet::new(),
                slot_by_raw_local: HashMap::new(),
                all_sanitized: HashSet::new(),
            };
        };
        let env_local_names: HashSet<&'a str> =
            env.local_slots.values().map(String::as_str).collect();
        let mut slot_by_raw_local: HashMap<String, u32> = HashMap::new();
        let mut all_sanitized: HashSet<String> = HashSet::new();
        let mut next_slot: usize = 0;
        for exp in exports {
            if let ExportDecl::Local { local_name, .. } = exp {
                let r = sym_str(module, *local_name);
                all_sanitized.insert(sanitize(&r));
                if let std::collections::hash_map::Entry::Vacant(e) = slot_by_raw_local.entry(r) {
                    if let Ok(slot_u32) = u32::try_from(next_slot) {
                        e.insert(slot_u32);
                    }
                    next_slot = next_slot.saturating_add(1);
                }
            }
        }
        Self {
            env: Some(env),
            env_local_names,
            slot_by_raw_local,
            all_sanitized,
        }
    }

    #[inline]
    pub(crate) fn resolve(&self, raw_local: &str) -> String {
        let sanitized = sanitize(raw_local);
        let Some(env) = self.env else {
            return sanitized;
        };
        if self.env_local_names.contains(sanitized.as_str()) {
            return sanitized;
        }
        if let Some(&slot_idx) = self.slot_by_raw_local.get(raw_local)
            && let Some(resolved) = env.local_slots.get(&slot_idx)
            && !self.all_sanitized.contains(resolved.as_str())
        {
            return resolved.clone();
        }
        sanitized
    }
}

/// The functions a module emits INLINE (closure bodies, class ctors,
/// and MethodRefs in DefineClass member buffers) — everything else
/// emits top-level. Self-referential `DefineFunc(f)` inside `f` and
/// unreachable mutual `DefineFunc` cycles keep a deterministic cycle-entry
/// root top-level so no function is ever dropped (`#87.5`).
pub fn consumed_functions(module: &Module) -> std::collections::BTreeSet<FuncId> {
    let method_refs = ConstMethodRefCache::build(module);
    consumed_functions_cached(module, &method_refs)
}

#[cfg(test)]
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct ConsumedGraphStats {
    pub(crate) consumed: BTreeSet<FuncId>,
    pub(crate) total_vertices: usize,
    pub(crate) total_edges: usize,
}

pub(crate) fn consumed_functions_cached(
    module: &Module,
    method_refs: &ConstMethodRefCache,
) -> std::collections::BTreeSet<FuncId> {
    consumed_functions_bipartite_inner(module, method_refs).0
}

#[cfg(test)]
pub(crate) fn consumed_functions_with_graph_stats(
    module: &Module,
    method_refs: &ConstMethodRefCache,
) -> ConsumedGraphStats {
    let (consumed, total_vertices, total_edges) =
        consumed_functions_bipartite_inner(module, method_refs);
    ConsumedGraphStats {
        consumed,
        total_vertices,
        total_edges,
    }
}

fn consumed_functions_bipartite_inner(
    module: &Module,
    method_refs: &ConstMethodRefCache,
) -> (BTreeSet<FuncId>, usize, usize) {
    let n = module.functions.len();
    if n == 0 {
        return (BTreeSet::new(), 0, 0);
    }

    let n_consts = module.consts.len();
    let mut const_slot: Vec<u32> = vec![u32::MAX; n_consts];
    let mut oob_const_slot: BTreeMap<erek_ir::ConstId, usize> = BTreeMap::new();
    let mut active_consts: Vec<(erek_ir::ConstId, Vec<FuncId>)> = Vec::new();

    let mut priv_slot: Vec<u32> = Vec::new();
    let mut oob_priv_slot: BTreeMap<erek_ir::ConstId, usize> = BTreeMap::new();
    let mut active_priv_consts: Vec<(Vec<FuncId>, Vec<FuncId>)> = Vec::new();

    let mut direct_edges: Vec<(u32, u32)> = Vec::new();

    for (fi, fd) in module.functions.iter().enumerate() {
        let own = FuncId::new(fi as u32);
        for &bid in &fd.blocks {
            let Some(blk) = module.block(bid) else {
                continue;
            };
            for &iid in &blk.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                match &inst.op {
                    Op::DefineFunc { body, .. } => {
                        if *body != own && body.index() < n {
                            direct_edges.push((own.raw(), body.raw()));
                        }
                    }
                    Op::DefineClass(cls) | Op::DefineSendableClass(cls) => {
                        if cls.ctor != own && cls.ctor.index() < n {
                            direct_edges.push((own.raw(), cls.ctor.raw()));
                        }
                        let cid = cls.members;
                        if !method_refs.get(cid).is_empty() {
                            let aidx = if let Some(slot) = const_slot.get_mut(cid.index()) {
                                if *slot == u32::MAX {
                                    let next = active_consts.len();
                                    *slot = next as u32;
                                    active_consts.push((cid, Vec::new()));
                                    next
                                } else {
                                    *slot as usize
                                }
                            } else {
                                *oob_const_slot.entry(cid).or_insert_with(|| {
                                    let next = active_consts.len();
                                    active_consts.push((cid, Vec::new()));
                                    next
                                })
                            };
                            let owners = &mut active_consts[aidx].1;
                            if owners.last() != Some(&own) {
                                owners.push(own);
                            }
                        }
                    }
                    Op::AllocObject { shape } => {
                        let cid = *shape;
                        if !method_refs.get(cid).is_empty() {
                            let aidx = if let Some(slot) = const_slot.get_mut(cid.index()) {
                                if *slot == u32::MAX {
                                    let next = active_consts.len();
                                    *slot = next as u32;
                                    active_consts.push((cid, Vec::new()));
                                    next
                                } else {
                                    *slot as usize
                                }
                            } else {
                                *oob_const_slot.entry(cid).or_insert_with(|| {
                                    let next = active_consts.len();
                                    active_consts.push((cid, Vec::new()));
                                    next
                                })
                            };
                            let owners = &mut active_consts[aidx].1;
                            if owners.last() != Some(&own) {
                                owners.push(own);
                            }
                        }
                    }
                    Op::CreatePrivateNames { names, .. } => {
                        let cid = *names;
                        if priv_slot.is_empty() && n_consts > 0 {
                            priv_slot.resize(n_consts, u32::MAX);
                        }
                        let aidx = if let Some(slot) = priv_slot.get_mut(cid.index()) {
                            if *slot == u32::MAX {
                                let mut targets = Vec::new();
                                crate::names::for_each_private_method_in_const(
                                    module,
                                    cid,
                                    |target| {
                                        if target.index() < n {
                                            targets.push(target);
                                        }
                                    },
                                );
                                targets.sort_unstable();
                                targets.dedup();
                                let next = active_priv_consts.len();
                                *slot = next as u32;
                                active_priv_consts.push((targets, Vec::new()));
                                next
                            } else {
                                *slot as usize
                            }
                        } else {
                            *oob_priv_slot.entry(cid).or_insert_with(|| {
                                let mut targets = Vec::new();
                                crate::names::for_each_private_method_in_const(
                                    module,
                                    cid,
                                    |target| {
                                        if target.index() < n {
                                            targets.push(target);
                                        }
                                    },
                                );
                                targets.sort_unstable();
                                targets.dedup();
                                let next = active_priv_consts.len();
                                active_priv_consts.push((targets, Vec::new()));
                                next
                            })
                        };
                        let (targets, owners) = &mut active_priv_consts[aidx];
                        if !targets.is_empty() && owners.last() != Some(&own) {
                            owners.push(own);
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    let mut n_hubs = 0usize;
    for (cid, owners) in &active_consts {
        if owners.len() >= 2 && method_refs.get(*cid).iter().any(|t| t.index() < n) {
            n_hubs += 1;
        }
    }
    for (targets, owners) in &active_priv_consts {
        if owners.len() >= 2 && !targets.is_empty() {
            n_hubs += 1;
        }
    }

    let total_v = n + n_hubs;
    let mut deg = vec![0usize; total_v];
    for &(u, _) in &direct_edges {
        deg[u as usize] += 1;
    }
    let mut hub_cursor = n;
    for (cid, owners) in &active_consts {
        let targets = method_refs.get(*cid);
        if owners.len() == 1 {
            let only_own = owners[0];
            let oi = only_own.index();
            for &t in targets {
                if t != only_own && t.index() < n {
                    deg[oi] += 1;
                }
            }
        } else if owners.len() >= 2 {
            let valid_targets = targets.iter().filter(|t| t.index() < n).count();
            if valid_targets > 0 {
                let v_hub = hub_cursor;
                hub_cursor += 1;
                for &own in owners {
                    deg[own.index()] += 1;
                }
                deg[v_hub] += valid_targets;
            }
        }
    }
    for (targets, owners) in &active_priv_consts {
        if targets.is_empty() {
            continue;
        }
        if owners.len() == 1 {
            let only_own = owners[0];
            let oi = only_own.index();
            for &t in targets {
                if t != only_own {
                    deg[oi] += 1;
                }
            }
        } else if owners.len() >= 2 {
            let v_hub = hub_cursor;
            hub_cursor += 1;
            for &own in owners {
                deg[own.index()] += 1;
            }
            deg[v_hub] += targets.len();
        }
    }

    let mut offsets = Vec::with_capacity(total_v + 1);
    let mut running = 0usize;
    for &d in &deg {
        offsets.push(running);
        running += d;
    }
    offsets.push(running);

    let mut flat_targets = vec![0u32; running];
    let mut write_pos = offsets[..total_v].to_vec();

    for &(u, v) in &direct_edges {
        let pos = &mut write_pos[u as usize];
        flat_targets[*pos] = v;
        *pos += 1;
    }
    hub_cursor = n;
    for (cid, owners) in &active_consts {
        let targets = method_refs.get(*cid);
        if owners.len() == 1 {
            let only_own = owners[0];
            let oi = only_own.index();
            for &t in targets {
                if t != only_own && t.index() < n {
                    let pos = &mut write_pos[oi];
                    flat_targets[*pos] = t.raw();
                    *pos += 1;
                }
            }
        } else if owners.len() >= 2 && targets.iter().any(|t| t.index() < n) {
            let v_hub = hub_cursor;
            hub_cursor += 1;
            let v_hub_raw = v_hub as u32;
            for &own in owners {
                let pos = &mut write_pos[own.index()];
                flat_targets[*pos] = v_hub_raw;
                *pos += 1;
            }
            let hpos_base = &mut write_pos[v_hub];
            for &t in targets {
                if t.index() < n {
                    flat_targets[*hpos_base] = t.raw();
                    *hpos_base += 1;
                }
            }
        }
    }
    for (targets, owners) in &active_priv_consts {
        if targets.is_empty() {
            continue;
        }
        if owners.len() == 1 {
            let only_own = owners[0];
            let oi = only_own.index();
            for &t in targets {
                if t != only_own {
                    let pos = &mut write_pos[oi];
                    flat_targets[*pos] = t.raw();
                    *pos += 1;
                }
            }
        } else if owners.len() >= 2 {
            let v_hub = hub_cursor;
            hub_cursor += 1;
            let v_hub_raw = v_hub as u32;
            for &own in owners {
                let pos = &mut write_pos[own.index()];
                flat_targets[*pos] = v_hub_raw;
                *pos += 1;
            }
            let hpos_base = &mut write_pos[v_hub];
            for &t in targets {
                flat_targets[*hpos_base] = t.raw();
                *hpos_base += 1;
            }
        }
    }

    // Deduplicate outgoing CSR rows in-place in strict O(|V| + |E|) using a stamp array.
    let mut seen_stamp = vec![u32::MAX; total_v];
    let mut compact_write = 0usize;
    let mut compact_offsets = Vec::with_capacity(total_v + 1);
    for u in 0..total_v {
        compact_offsets.push(compact_write);
        let u_tag = u as u32;
        for idx in offsets[u]..offsets[u + 1] {
            let w = flat_targets[idx];
            let slot = &mut seen_stamp[w as usize];
            if *slot != u_tag {
                *slot = u_tag;
                flat_targets[compact_write] = w;
                compact_write += 1;
            }
        }
    }
    compact_offsets.push(compact_write);
    flat_targets.truncate(compact_write);

    // Iterative Tarjan SCC over `0..(n + n_hubs)`: every source SCC (`0` incoming
    // edges from outside the SCC) keeps its minimum `FuncId` (`< n`) top-level
    // (`!consumed`) while marking all remaining SCC members and all reachable
    // downstream functions `consumed` (`#87.5`).
    let mut disc = vec![0u32; total_v];
    let mut low = vec![0u32; total_v];
    let mut on_stack = vec![false; total_v];
    let mut scc_id = vec![u32::MAX; total_v];
    let mut tarjan_stack: Vec<u32> = Vec::with_capacity(total_v);
    let mut dfs_stack: Vec<(u32, usize)> = Vec::new();
    let mut timer: u32 = 0;
    let mut scc_min_func: Vec<u32> = Vec::new();

    for start in 0..total_v {
        if disc[start] != 0 {
            continue;
        }
        timer += 1;
        disc[start] = timer;
        low[start] = timer;
        on_stack[start] = true;
        tarjan_stack.push(start as u32);
        dfs_stack.push((start as u32, compact_offsets[start]));

        while let Some((u, edge_idx)) = dfs_stack.last_mut() {
            let u_idx = *u as usize;
            let end_idx = compact_offsets[u_idx + 1];
            if *edge_idx < end_idx {
                let w = flat_targets[*edge_idx];
                *edge_idx += 1;
                let w_idx = w as usize;
                if disc[w_idx] == 0 {
                    timer += 1;
                    disc[w_idx] = timer;
                    low[w_idx] = timer;
                    on_stack[w_idx] = true;
                    tarjan_stack.push(w);
                    dfs_stack.push((w, compact_offsets[w_idx]));
                } else if on_stack[w_idx] && disc[w_idx] < low[u_idx] {
                    low[u_idx] = disc[w_idx];
                }
            } else {
                let finished = *u;
                dfs_stack.pop();
                if let Some(&(parent, _)) = dfs_stack.last() {
                    let p_idx = parent as usize;
                    if low[u_idx] < low[p_idx] {
                        low[p_idx] = low[u_idx];
                    }
                }
                if low[u_idx] == disc[u_idx] {
                    let sid = scc_min_func.len() as u32;
                    let mut min_fn = u32::MAX;
                    while let Some(member) = tarjan_stack.pop() {
                        let m_idx = member as usize;
                        on_stack[m_idx] = false;
                        scc_id[m_idx] = sid;
                        if m_idx < n && member < min_fn {
                            min_fn = member;
                        }
                        if member == finished {
                            break;
                        }
                    }
                    scc_min_func.push(min_fn);
                }
            }
        }
    }

    let num_sccs = scc_min_func.len();
    let mut scc_has_in_edge = vec![false; num_sccs];
    for u in 0..total_v {
        let su = scc_id[u];
        for &w in &flat_targets[compact_offsets[u]..compact_offsets[u + 1]] {
            let sw = scc_id[w as usize];
            if su != sw {
                scc_has_in_edge[sw as usize] = true;
            }
        }
    }

    let mut consumed = BTreeSet::new();
    for (fi, &su) in scc_id.iter().enumerate().take(n) {
        let sid = su as usize;
        let fid_raw = fi as u32;
        if scc_has_in_edge[sid] || scc_min_func[sid] != fid_raw {
            consumed.insert(FuncId::new(fid_raw));
        }
    }

    (consumed, total_v, compact_write)
}

/// Test-only helper delegating single-root `MethodRef` extraction to
/// [`ConstMethodRefCache`].
#[cfg(test)]
pub(crate) fn collect_method_refs(
    module: &Module,
    root_cid: erek_ir::ConstId,
    out: &mut BTreeSet<FuncId>,
) {
    out.extend(
        ConstMethodRefCache::build(module)
            .get(root_cid)
            .iter()
            .copied(),
    );
}

/// Compute the instruction weight of `fid` (`sum` of `block.insts.len().max(1)`
/// across `fd.blocks`, minimum `1` for valid functions and `0` for foreign/invalid
/// [`FuncId`]s).
pub(crate) fn func_inst_weight(module: &Module, fid: FuncId) -> usize {
    let Some(fd) = module.func(fid) else {
        return 0;
    };
    let mut total = 0usize;
    for &bid in &fd.blocks {
        let w = module.block(bid).map_or(1, |b| b.insts.len().max(1));
        total = total.saturating_add(w);
    }
    total.max(1)
}

/// Precompute [`func_inst_weight`] for every function in `module` into a dense
/// `Vec<u32>` of length `module.functions.len()`.
pub(crate) fn precompute_func_inst_weights(module: &Module) -> Vec<u32> {
    (0..module.functions.len())
        .map(|i| func_inst_weight(module, FuncId::new(i as u32)).min(u32::MAX as usize) as u32)
        .collect()
}

#[inline]
fn cached_inst_weight(inst_weights: &[u32], fid: FuncId) -> usize {
    inst_weights.get(fid.index()).copied().unwrap_or(0) as usize
}

/// Try to insert `roots` and all inline functions transitively referenced from
/// them (`DefineFunc`, `DefineClass`/`DefineSendableClass` ctor & `MethodRef`
/// members, and `AllocObject` shape `MethodRef`s) into `visited` using an
/// explicit heap workstack and cycle guard, accumulating newly admitted
/// instruction weights from `inst_weights` into `batch_inst_weight`.
///
/// Functions already present in `visited` are skipped without re-walking their
/// bodies or double-counting their weight. When `abort_over` is `Some(limits)`
/// and `visited.len() > limits.max_funcs || *batch_inst_weight > limits.max_insts`,
/// rolls back every [`FuncId`] added by this call, restores `*batch_inst_weight`,
/// and returns `false` (leaving `visited` and `*batch_inst_weight` untouched).
pub(crate) fn try_extend_batch_funcs_cached(
    module: &Module,
    method_refs: &ConstMethodRefCache,
    inst_weights: &[u32],
    roots: &[FuncId],
    visited: &mut BTreeSet<FuncId>,
    batch_inst_weight: &mut usize,
    abort_over: Option<BatchLimits>,
) -> bool {
    try_extend_batch_funcs_split_cached(
        module,
        method_refs,
        inst_weights,
        roots,
        visited,
        batch_inst_weight,
        abort_over,
        &BTreeSet::new(),
    )
}

#[allow(
    clippy::too_many_arguments,
    reason = "split batch extender threads module, cached method refs, instruction weights, roots, visited set, budget, and foreign record-entry barrier set"
)]
pub(crate) fn try_extend_batch_funcs_split_cached(
    module: &Module,
    method_refs: &ConstMethodRefCache,
    inst_weights: &[u32],
    roots: &[FuncId],
    visited: &mut BTreeSet<FuncId>,
    batch_inst_weight: &mut usize,
    abort_over: Option<BatchLimits>,
    stop_at: &BTreeSet<FuncId>,
) -> bool {
    try_extend_batch_funcs_split_with_cache(
        module,
        method_refs,
        inst_weights,
        roots,
        visited,
        batch_inst_weight,
        abort_over,
        stop_at,
        None,
    )
}

#[allow(
    clippy::too_many_arguments,
    reason = "split batch extender threads module, cached method refs, instruction weights, roots, visited set, budget, foreign record-entry barrier set, and cross-batch multi-ref cache"
)]
fn try_extend_batch_funcs_split_with_cache(
    module: &Module,
    method_refs: &ConstMethodRefCache,
    inst_weights: &[u32],
    roots: &[FuncId],
    visited: &mut BTreeSet<FuncId>,
    batch_inst_weight: &mut usize,
    abort_over: Option<BatchLimits>,
    stop_at: &BTreeSet<FuncId>,
    shared_cache: Option<&folds::SharedMultiRefCache>,
) -> bool {
    let orig_weight = *batch_inst_weight;
    let mut added_weight = 0usize;
    let mut added: Vec<FuncId> = Vec::new();
    let mut stack: Vec<FuncId> = Vec::new();

    let exceeds = |visited_len: usize, cur_weight: usize| -> bool {
        abort_over.is_some_and(|lim| visited_len > lim.max_funcs || cur_weight > lim.max_insts)
    };

    for &r in roots {
        if visited.insert(r) {
            added.push(r);
            stack.push(r);
            added_weight = added_weight.saturating_add(cached_inst_weight(inst_weights, r));
            let cur_weight = orig_weight.saturating_add(added_weight);
            if exceeds(visited.len(), cur_weight) {
                for f in added {
                    visited.remove(&f);
                }
                *batch_inst_weight = orig_weight;
                return false;
            }
        }
    }

    while let Some(fid) = stack.pop() {
        let Some(fd) = module.func(fid) else {
            continue;
        };
        for &bid in &fd.blocks {
            let Some(block) = module.block(bid) else {
                continue;
            };
            for &iid in &block.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                match &inst.op {
                    Op::DefineFunc { body, .. } => {
                        if !stop_at.is_empty()
                            && stop_at.contains(body)
                            && module.func(*body).map(|f| f.class_id) != Some(fd.class_id)
                        {
                            continue;
                        }
                        if shared_cache.is_some_and(|sc| sc.has_prepared_ast(*body)) {
                            continue;
                        }
                        if visited.insert(*body) {
                            added.push(*body);
                            stack.push(*body);
                            added_weight = added_weight
                                .saturating_add(cached_inst_weight(inst_weights, *body));
                        }
                    }
                    Op::DefineClass(cls) | Op::DefineSendableClass(cls) => {
                        if !shared_cache.is_some_and(|sc| sc.has_prepared_ast(cls.ctor))
                            && visited.insert(cls.ctor)
                        {
                            added.push(cls.ctor);
                            stack.push(cls.ctor);
                            added_weight = added_weight
                                .saturating_add(cached_inst_weight(inst_weights, cls.ctor));
                        }
                        if !shared_cache.is_some_and(|sc| sc.has_prepared_const(cls.members)) {
                            for &m in method_refs.get(cls.members) {
                                if !shared_cache.is_some_and(|sc| sc.has_prepared_ast(m))
                                    && visited.insert(m)
                                {
                                    added.push(m);
                                    stack.push(m);
                                    added_weight = added_weight
                                        .saturating_add(cached_inst_weight(inst_weights, m));
                                }
                            }
                        }
                    }
                    Op::AllocObject { shape } => {
                        if !shared_cache.is_some_and(|sc| sc.has_prepared_const(*shape)) {
                            for &m in method_refs.get(*shape) {
                                if !shared_cache.is_some_and(|sc| sc.has_prepared_ast(m))
                                    && visited.insert(m)
                                {
                                    added.push(m);
                                    stack.push(m);
                                    added_weight = added_weight
                                        .saturating_add(cached_inst_weight(inst_weights, m));
                                }
                            }
                        }
                    }
                    Op::CreatePrivateNames { names, .. } => {
                        crate::names::for_each_private_method_in_const(module, *names, |m| {
                            if !shared_cache.is_some_and(|sc| sc.has_prepared_ast(m))
                                && visited.insert(m)
                            {
                                added.push(m);
                                stack.push(m);
                                added_weight = added_weight
                                    .saturating_add(cached_inst_weight(inst_weights, m));
                            }
                        });
                    }
                    _ => {}
                }
                let cur_weight = orig_weight.saturating_add(added_weight);
                if exceeds(visited.len(), cur_weight) {
                    for f in added {
                        visited.remove(&f);
                    }
                    *batch_inst_weight = orig_weight;
                    return false;
                }
            }
        }
    }
    *batch_inst_weight = orig_weight.saturating_add(added_weight);
    true
}

#[cfg(test)]
pub(crate) fn try_extend_batch_funcs(
    module: &Module,
    inst_weights: &[u32],
    roots: &[FuncId],
    visited: &mut BTreeSet<FuncId>,
    batch_inst_weight: &mut usize,
    abort_over: Option<BatchLimits>,
) -> bool {
    let method_refs = ConstMethodRefCache::build(module);
    try_extend_batch_funcs_cached(
        module,
        &method_refs,
        inst_weights,
        roots,
        visited,
        batch_inst_weight,
        abort_over,
    )
}

/// Collect `roots` plus every inline [`FuncId`] transitively referenced from
/// them in deterministic ascending [`FuncId`] order.
#[cfg(test)]
pub(crate) fn collect_batch_funcs(module: &Module, roots: &[FuncId]) -> Vec<FuncId> {
    let method_refs = ConstMethodRefCache::build(module);
    let inst_weights = precompute_func_inst_weights(module);
    let mut visited = BTreeSet::new();
    let mut weight = 0usize;
    let _ = try_extend_batch_funcs_cached(
        module,
        &method_refs,
        &inst_weights,
        roots,
        &mut visited,
        &mut weight,
        None,
    );
    visited.into_iter().collect()
}

/// Select a non-empty prefix `&top_funcs[..take]` (`take >= 1` whenever
/// `!top_funcs.is_empty()`) whose deduplicated transitive function set stays
/// within `limits` (`max_insts` and `max_funcs`), always taking at least
/// `top_funcs[0]` even if that single root + its transitive inline closures
/// exceed `limits`, returning `(take, batch_fids)`.
#[cfg(test)]
pub(crate) fn next_bounded_top_batch_cached(
    module: &Module,
    method_refs: &ConstMethodRefCache,
    inst_weights: &[u32],
    top_funcs: &[FuncId],
    limits: BatchLimits,
) -> (usize, Vec<FuncId>) {
    next_bounded_top_batch_split_cached(
        module,
        method_refs,
        inst_weights,
        top_funcs,
        limits,
        &BTreeSet::new(),
    )
}

pub(crate) fn next_bounded_top_batch_split_cached(
    module: &Module,
    method_refs: &ConstMethodRefCache,
    inst_weights: &[u32],
    top_funcs: &[FuncId],
    limits: BatchLimits,
    stop_at: &BTreeSet<FuncId>,
) -> (usize, Vec<FuncId>) {
    let mut visited = BTreeSet::new();
    let mut batch_inst_weight = 0usize;
    let mut take = 0usize;
    for (idx, &root) in top_funcs.iter().enumerate() {
        let cap = (idx > 0).then_some(limits);
        let ok = if stop_at.is_empty() {
            try_extend_batch_funcs_cached(
                module,
                method_refs,
                inst_weights,
                &[root],
                &mut visited,
                &mut batch_inst_weight,
                cap,
            )
        } else {
            try_extend_batch_funcs_split_cached(
                module,
                method_refs,
                inst_weights,
                &[root],
                &mut visited,
                &mut batch_inst_weight,
                cap,
                stop_at,
            )
        };
        if !ok {
            break;
        }
        take = idx + 1;
        if visited.len() >= limits.max_funcs || batch_inst_weight >= limits.max_insts {
            break;
        }
    }
    (take, visited.into_iter().collect())
}

fn next_bounded_top_batch_with_cache(
    module: &Module,
    method_refs: &ConstMethodRefCache,
    inst_weights: &[u32],
    top_funcs: &[FuncId],
    limits: BatchLimits,
    shared_cache: Option<&folds::SharedMultiRefCache>,
) -> (usize, Vec<FuncId>) {
    let empty_stop = BTreeSet::new();
    let mut visited = BTreeSet::new();
    let mut batch_inst_weight = 0usize;
    let mut take = 0usize;
    for (idx, &root) in top_funcs.iter().enumerate() {
        let cap = (idx > 0).then_some(limits);
        let ok = try_extend_batch_funcs_split_with_cache(
            module,
            method_refs,
            inst_weights,
            &[root],
            &mut visited,
            &mut batch_inst_weight,
            cap,
            &empty_stop,
            shared_cache,
        );
        if !ok {
            break;
        }
        take = idx + 1;
        if visited.len() >= limits.max_funcs || batch_inst_weight >= limits.max_insts {
            break;
        }
    }
    (take, visited.into_iter().collect())
}

/// Compute exact last-use top-level index (`0..top_funcs.len()`) for every
/// inline function in `is_in_multi_ref_inline_subtree` in a single reverse
/// `O(|Module|)` bipartite `(FuncId ⊎ ConstId)` traversal.
fn compute_multi_ref_eviction_schedule(
    module: &Module,
    index: &DecompileIndex,
    consumed: &BTreeSet<FuncId>,
    top_funcs: &[FuncId],
) -> Vec<Vec<FuncId>> {
    let n_funcs = module.functions.len();
    let mut visited_dense = vec![false; n_funcs];
    let mut visited_oob: HashSet<FuncId> = HashSet::new();
    let mut visited_const: HashSet<erek_ir::ConstId> = HashSet::new();
    let mut schedule: Vec<Vec<FuncId>> = vec![Vec::new(); top_funcs.len()];
    let mut stack: Vec<FuncId> = Vec::new();

    let mark_func = |fid: FuncId,
                     dense: &mut [bool],
                     oob: &mut HashSet<FuncId>,
                     st: &mut Vec<FuncId>|
     -> bool {
        if let Some(slot) = dense.get_mut(fid.index()) {
            if !*slot {
                *slot = true;
                st.push(fid);
                return true;
            }
            false
        } else if oob.insert(fid) {
            st.push(fid);
            true
        } else {
            false
        }
    };

    for (ord, &root) in top_funcs.iter().enumerate().rev() {
        let _ = mark_func(root, &mut visited_dense, &mut visited_oob, &mut stack);
        while let Some(fid) = stack.pop() {
            if fid != root
                && consumed.contains(&fid)
                && index.desugar_summary.is_in_multi_ref_inline_subtree(fid)
            {
                schedule[ord].push(fid);
            }
            let Some(fd) = module.func(fid) else {
                continue;
            };
            for &bid in &fd.blocks {
                let Some(blk) = module.block(bid) else {
                    continue;
                };
                for &iid in &blk.insts {
                    let Some(inst) = module.inst(iid) else {
                        continue;
                    };
                    match &inst.op {
                        Op::DefineFunc { body, .. } => {
                            let _ =
                                mark_func(*body, &mut visited_dense, &mut visited_oob, &mut stack);
                        }
                        Op::DefineClass(cls) | Op::DefineSendableClass(cls) => {
                            let _ = mark_func(
                                cls.ctor,
                                &mut visited_dense,
                                &mut visited_oob,
                                &mut stack,
                            );
                            if !index.const_method_refs.get(cls.members).is_empty()
                                && visited_const.insert(cls.members)
                            {
                                for &m in index.const_method_refs.get(cls.members) {
                                    let _ = mark_func(
                                        m,
                                        &mut visited_dense,
                                        &mut visited_oob,
                                        &mut stack,
                                    );
                                }
                            }
                        }
                        Op::AllocObject { shape }
                        | Op::AllocArray { shape: Some(shape) }
                        | Op::LoadConst(shape) => {
                            if !index.const_method_refs.get(*shape).is_empty()
                                && visited_const.insert(*shape)
                            {
                                for &m in index.const_method_refs.get(*shape) {
                                    let _ = mark_func(
                                        m,
                                        &mut visited_dense,
                                        &mut visited_oob,
                                        &mut stack,
                                    );
                                }
                            }
                        }
                        Op::CreatePrivateNames { names, .. } => {
                            if visited_const.insert(*names) {
                                crate::names::for_each_private_method_in_const(
                                    module,
                                    *names,
                                    |m| {
                                        let _ = mark_func(
                                            m,
                                            &mut visited_dense,
                                            &mut visited_oob,
                                            &mut stack,
                                        );
                                    },
                                );
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
    }
    schedule
}

#[cfg(test)]
pub(crate) fn next_bounded_top_batch(
    module: &Module,
    inst_weights: &[u32],
    top_funcs: &[FuncId],
    limits: BatchLimits,
) -> (usize, Vec<FuncId>) {
    let method_refs = ConstMethodRefCache::build(module);
    next_bounded_top_batch_cached(module, &method_refs, inst_weights, top_funcs, limits)
}

#[derive(Clone, Debug)]
pub(crate) struct CachedSugarComponent {
    pub(crate) rendered: String,
    pub(crate) stats: DecompileStats,
    pub(crate) had_fallback: bool,
    pub(crate) anchors: Vec<crate::anchor::SourceAnchor>,
}

/// Adaptive sparse-to-dense per-function single-byte extension memo table
/// (`0` = unrecorded).
///
/// Starts in [`Self::Sparse`] with zero heap allocation so per-record or
/// small-touch passes only allocate `O(touched_funcs)` rather than
/// `O(|Module::functions|)`, and upgrades once to [`Self::Dense`] (`O(1)`
/// direct-index lookup) when at least `256` distinct functions (`>= 1/8` of
/// `n_funcs`) carry non-zero tags.
#[derive(Clone, Debug)]
pub(crate) enum ExtFuncMemo {
    Sparse(erek_ir::collections::DetHashMap<FuncId, u8>),
    Dense(Vec<u8>),
}

impl Default for ExtFuncMemo {
    #[inline]
    fn default() -> Self {
        Self::Sparse(erek_ir::collections::DetHashMap::default())
    }
}

impl ExtFuncMemo {
    pub(crate) const SPARSE_TO_DENSE_MIN_LEN: usize = 256;
    pub(crate) const SPARSE_TO_DENSE_INV_LOAD: usize = 8;

    #[inline]
    pub(crate) fn get(&self, func: FuncId, n_funcs: usize) -> u8 {
        let idx = func.index();
        if idx >= n_funcs {
            return 0;
        }
        match self {
            Self::Sparse(map) => map.get(&func).copied().unwrap_or(0),
            Self::Dense(slots) => slots.get(idx).copied().unwrap_or(0),
        }
    }

    #[inline]
    pub(crate) fn set(&mut self, func: FuncId, tag: u8, n_funcs: usize) {
        let idx = func.index();
        if idx >= n_funcs {
            return;
        }
        match self {
            Self::Sparse(map) => {
                if tag == 0 {
                    map.remove(&func);
                    return;
                }
                map.insert(func, tag);
                if map.len() >= Self::SPARSE_TO_DENSE_MIN_LEN
                    && map.len().saturating_mul(Self::SPARSE_TO_DENSE_INV_LOAD) >= n_funcs
                {
                    let mut dense = vec![0u8; n_funcs];
                    for (&k, &v) in map.iter() {
                        if let Some(slot) = dense.get_mut(k.index()) {
                            *slot = v;
                        }
                    }
                    *self = Self::Dense(dense);
                }
            }
            Self::Dense(slots) => {
                if slots.len() < n_funcs {
                    slots.resize(n_funcs, 0);
                }
                if let Some(slot) = slots.get_mut(idx) {
                    *slot = tag;
                }
            }
        }
    }
}

/// Stateful Stage-C source emitter shared across top-level functions, inline
/// closures/classes, and [`DecompileExtension`] syntax-sugar hooks.
pub struct Emitter<'m> {
    pub(crate) module: &'m Module,
    pub(crate) index: Option<&'m DecompileIndex>,
    pub(crate) opts: &'m EmitOptions,
    pub(crate) stats: DecompileStats,
    /// Module-scope name legalizer (top-level function names).
    pub(crate) fn_names: Legalizer,
    pub(crate) current_fn_has_fallback: bool,
    /// The kind of the function currently being emitted (`yield` is
    /// only printable inside generator kinds; in plain async functions
    /// the `SuspendGenerator` op is async machinery — R4).
    pub(crate) current_kind: FunctionKind,
    /// Execution dialect of the function currently being emitted (`#68`).
    pub(crate) current_dialect: erek_ir::Dialect,
    /// Indentation level of the statement currently being printed, used to
    /// align multi-line inline arrows under `Dialect::StaticArkTS`.
    pub(crate) current_stmt_indent: usize,
    /// Nesting depth of class-body emission (private names are only
    /// printable `#x` inside a class body; es2abc's out-of-class
    /// instance initializers print the loud string-key fallback).
    pub(crate) class_depth: usize,
    /// Temporaries of the CURRENT function whose uses escape their
    /// declaration's structured block.
    pub(crate) hoisted: BTreeSet<String>,
    /// Module-top `var` / `let` predeclaration names emitted ahead of top-level
    /// functions, preventing decorated classes in `func_main_0` from shadowing
    /// outer module bindings.
    pub(crate) module_predecls: BTreeSet<String>,
    /// Bounded batch of precomputed per-function Stage A + Stage B + Folds
    /// outputs. Entries are removed (never cloned) on first emission and
    /// dropped immediately after each function finishes emitting; the `< 0.1%`
    /// tail-duplicated inline closures re-run `prepare_func_ex` on demand.
    pub(crate) prepared: BTreeMap<FuncId, PreparedFunc>,
    /// Bounded cross-batch cache of shared multi-ref inline subtree functions.
    pub(crate) shared_inline_cache: folds::SharedMultiRefCache,
    /// Explicit split-mode flag propagated when preparing inline functions on demand.
    pub(crate) split_mode_override: Option<bool>,
    /// Active function emission stack to break cyclic `DefineFunc` / `MethodRef`
    /// inline chains without stack overflow (`#87.5`).
    pub(crate) emitting_funcs: HashSet<FuncId>,
    /// Precomputed component/class syntax-sugar outputs keyed by
    /// `(ctor, var_name)` so [`Emitter::step_start_class`] splices extension
    /// renderings without mutual call-graph cycles.
    pub(crate) sugar_components: HashMap<(FuncId, String), CachedSugarComponent>,
    /// Recovered TypeScript `enum` declarations keyed by their consumed IIFE
    /// helper [`FuncId`] (populated only when `opts.ts || opts.has_sugar_extension()`).
    pub(crate) ts_enums: BTreeMap<FuncId, crate::ts_enum::TsEnumDecl>,
    /// Active function-scope TypeScript `@Decorator` attachments keyed by class
    /// name (populated only when `opts.ts && !opts.has_sugar_extension()`).
    pub(crate) active_ts_decorators: BTreeMap<String, crate::decorators::ClassDecorators>,
    /// Active post-`DefineClass` computed/prototype methods and `static { ... }`
    /// blocks keyed by class constructor [`FuncId`].
    pub(crate) active_class_tails: BTreeMap<FuncId, Vec<decl::ClassTailItem>>,
    /// Constructor [`FuncId`]s of zero-field, capture-free sendable classes that
    /// emit `"use sendable";` as their prologue directive.
    pub(crate) sendable_directive_ctors: HashSet<FuncId>,
    /// Optional per-record `require(...)` specifier rewrite context active
    /// during `--split-modules` emission (`None` in single-file mode).
    pub(crate) split_rewrite: Option<crate::split_records::SplitRequireContext<'m>>,
    /// UTF-8 byte offset preceding the start of the active `out: &mut String` buffer.
    pub(crate) base_byte_offset: usize,
    /// Stack of active per-function anchor cursors during Stage-C emission.
    pub(crate) anchor_cursors: Vec<crate::anchor::FuncAnchorCursor>,
    /// Most recently extracted function cursor from [`Self::func_nodes`],
    /// automatically activated if a [`DecompileExtension`] calls
    /// [`Self::emit_nodes`] / [`Self::emit_node`] directly.
    pub(crate) pending_ext_cursor: Option<crate::anchor::FuncAnchorCursor>,
    /// Captured [`crate::anchor::SourceAnchor`]s for the current output file.
    pub(crate) anchors: Vec<crate::anchor::SourceAnchor>,
    /// Anchor mark recorded during [`DecompileExtension::precompute_components`]
    /// so [`Self::insert_sugar_component`] drains component-local anchors cleanly.
    pub(crate) precompute_anchor_mark: Option<usize>,
    /// First byte length exceeding `u32::MAX` encountered during anchor capture.
    pub(crate) anchor_overflow: Option<usize>,
    /// Non-zero while formatting scratch expressions via [`Self::estr`].
    pub(crate) anchor_capture_paused: usize,
    /// Stack of header byte offsets pushed by `PrintTask::MarkInlineHeader` immediately
    /// before class/method/constructor headers.
    pub(crate) pending_inline_header_starts: Vec<usize>,
    /// Precomputed `Dialect::StaticArkTS` legalized identifier table (`W4-B1`, `W4-B2`).
    pub(crate) static_names: Option<std::sync::Arc<crate::static_folds::StaticNameTable>>,
    /// Adaptive sparse-to-dense engine-neutral per-function single-byte extension
    /// memo table (`0` = unrecorded).
    pub(crate) ext_func_memo: ExtFuncMemo,
    /// Optional once-per-module extension scan payload returned by
    /// [`DecompileExtension::scan_module`].
    pub(crate) ext_module_scan: Option<std::sync::Arc<dyn std::any::Any + Send + Sync>>,
    /// Per-batch precomputed function extension plans returned by
    /// [`DecompileExtension::plan_func`].
    pub(crate) ext_plans: BTreeMap<FuncId, Box<dyn std::any::Any + Send + Sync>>,
}

/// Precomputed per-function Stage A → Stage B → desugar-folds bundle.
#[derive(Clone, Debug)]
pub struct PreparedFunc {
    /// Whether `late_decl_fold` prepared this body for top-level emission.
    pub top_level: bool,
    /// Stage-A recovered function metadata, parameters, and block statements.
    pub rf: RecoveredFunc,
    /// Stage-B structured and folded statement tree.
    pub body: Vec<SNode>,
    /// Structuring counters accumulated while building `body`.
    pub struct_stats: StructStats,
    /// Desugar-fold counters accumulated while folding `body`.
    pub fold_stats: FoldStats,
    /// Linearized instruction provenance populated when [`EmitOptions::capture_anchors`]
    /// is `true`.
    pub(crate) provenance: Option<Box<crate::anchor::FuncProvenance>>,
}

impl PreparedFunc {
    /// Borrow the Stage-A [`RecoveredFunc`] header and block statements.
    #[inline]
    #[must_use]
    pub fn rf(&self) -> &RecoveredFunc {
        &self.rf
    }

    /// Borrow the Stage-B structured and folded [`SNode`] sequence.
    #[inline]
    #[must_use]
    pub fn body(&self) -> &[SNode] {
        &self.body
    }
}

/// Whether `name` matches the synthetic unnamed-lexenv fallback shape
/// `v<digits>_<digits>`.
pub(crate) fn is_fallback_lexenv_name(name: &str) -> bool {
    let b = name.as_bytes();
    if !b.starts_with(b"v") {
        return false;
    }
    let rest = &name[1..];
    let Some((a, bb)) = rest.split_once('_') else {
        return false;
    };
    !a.is_empty()
        && !bb.is_empty()
        && a.bytes().all(|c| c.is_ascii_digit())
        && bb.bytes().all(|c| c.is_ascii_digit())
}

/// Whether any resolved module/namespace slot name in `index` happens to have
/// the `v<digits>_<digits>` shape.
pub(crate) fn index_has_fallback_module_slot(index: &DecompileIndex) -> bool {
    if index
        .slot_names
        .values()
        .any(|n| is_fallback_lexenv_name(n))
    {
        return true;
    }
    if let Some(per_cls) = &index.per_class_env {
        for env in per_cls.values() {
            if env
                .external_slots
                .values()
                .chain(env.local_slots.values())
                .chain(env.namespace_slots.values())
                .any(|n| is_fallback_lexenv_name(n))
            {
                return true;
            }
        }
    }
    false
}

/// Sound prefilter for [`orphan_lexenv_names_in_func`]: returns `false` only
/// when Stage A recovery of `func` cannot possibly emit a `Stmt::LexStore` or
/// `Expr::Ident` matching `v<digits>_<digits>`.
pub(crate) fn func_may_have_orphan_lexenv(
    module: &Module,
    func: FuncId,
    index: &DecompileIndex,
    has_fallback_module_slot: bool,
) -> bool {
    let Some(fd) = module.func(func) else {
        return false;
    };
    if let Some(dbg) = &fd.debug {
        for &psym in &dbg.param_names {
            if is_fallback_lexenv_name(&sanitize_cow(&sym_str(module, psym))) {
                return true;
            }
        }
        for ln in &dbg.local_names {
            if is_fallback_lexenv_name(&sanitize_cow(&sym_str(module, ln.name))) {
                return true;
            }
        }
    }
    let mut has_lexvar = false;
    for &bid in &fd.blocks {
        let Some(block) = module.block(bid) else {
            continue;
        };
        for &iid in &block.insts {
            let Some(inst) = module.inst(iid) else {
                continue;
            };
            match &inst.op {
                Op::GetLexVar { .. } | Op::PutLexVar { .. } => has_lexvar = true,
                Op::TryGetGlobal { name, .. }
                    if is_fallback_lexenv_name(&sanitize_cow(&sym_str(module, *name))) =>
                {
                    return true;
                }
                Op::LoadModuleVar { .. } | Op::GetModuleNamespace { .. }
                    if has_fallback_module_slot =>
                {
                    return true;
                }
                _ => {}
            }
        }
    }
    if !has_lexvar {
        return false;
    }
    let scopes = crate::names::NameScopes::build_with_index(module, func, Some(index));
    if scopes.has_fallback_lexenv_name() {
        return true;
    }
    for &bid in &fd.blocks {
        let Some(block) = module.block(bid) else {
            continue;
        };
        for &iid in &block.insts {
            if let Some(inst) = module.inst(iid)
                && matches!(inst.op, Op::GetLexVar { .. } | Op::PutLexVar { .. })
                && scopes.name_of(iid).is_none()
            {
                return true;
            }
        }
    }
    false
}

/// Collect orphan lexenv names across `fids` in bounded parallel chunks,
/// running only Stage A on candidate functions and dropping each
/// [`RecoveredFunc`] immediately inside the worker closure.
pub(crate) fn collect_orphans_for_funcs(
    module: &Module,
    index: &DecompileIndex,
    scope_table: &OrphanScopeTable,
    fids: &[FuncId],
    has_fallback_module_slot: bool,
) -> BTreeSet<String> {
    let candidates: Vec<FuncId> = fids
        .par_iter()
        .copied()
        .filter(|&fid| func_may_have_orphan_lexenv(module, fid, index, has_fallback_module_slot))
        .collect();
    let mut orphan_names = BTreeSet::new();
    for chunk in candidates.chunks(ORPHAN_SCAN_BATCH) {
        let sets: Vec<BTreeSet<String>> = chunk
            .par_iter()
            .map(|&fid| {
                let rf = recover_func_with_index(module, fid, index);
                scope_table.orphans_in_recovered_func(module, index, &rf)
            })
            .collect();
        for s in sets {
            orphan_names.extend(s);
        }
    }
    orphan_names
}

/// Collect orphan lexenv names across the entire module without retaining
/// recovered ASTs.
#[cfg(test)]
pub(crate) fn collect_module_orphan_lexenv_names(
    module: &Module,
    index: &DecompileIndex,
) -> BTreeSet<String> {
    let consumed = consumed_functions_cached(module, &index.const_method_refs);
    let scope_table = OrphanScopeTable::build(module, index, &consumed, &BTreeSet::new());
    let mut out = BTreeSet::new();
    collect_remaining_module_orphans(module, index, &scope_table, &[], &mut out);
    out
}

/// Orphan lexical bindings (IR gap G1): unnamed lexenv slots get
/// fallback names `v{level}_{slot}`; when the slot's OWNING function
/// never stores to it textually (write-only-from-inner-closure), no
/// `let` is ever emitted and the capture is a free reference (dream
/// gate: for-update-continue-1, "v2_1 is not defined"). Declaring the
/// fallback names at module top is sound under textual nesting:
/// functions that DO declare the name shadow it locally.
#[cfg(test)]
pub(crate) fn orphan_lexenv_names_in_func(rf: &RecoveredFunc) -> BTreeSet<String> {
    fn walk_expr(root: &Expr, out: &mut BTreeSet<String>) {
        let mut stack: Vec<&Expr> = vec![root];
        while let Some(e) = stack.pop() {
            if let Expr::Ident(name) = e
                && is_fallback_lexenv_name(name)
            {
                out.insert(name.clone());
            }
            crate::folds::push_expr_children_rev(e, &mut stack);
        }
    }
    let mut out = BTreeSet::new();
    for b in &rf.blocks {
        for st in &b.stmts {
            if let Stmt::LexStore { name, .. } = st {
                let clean = sanitize(name);
                if is_fallback_lexenv_name(&clean) {
                    out.insert(clean);
                }
            }
            for e in stmt_exprs(st) {
                walk_expr(e, &mut out);
            }
        }
    }
    out
}

fn finish_prepare(
    module: &Module,
    index: Option<&DecompileIndex>,
    mut rf: RecoveredFunc,
    mut provenance: Option<Box<crate::anchor::FuncProvenance>>,
    top_level: bool,
) -> PreparedFunc {
    let func_dialect = module
        .func(rf.func)
        .map_or(module.dialect, |fd| module.func_dialect(fd));
    if func_dialect == erek_ir::Dialect::StaticArkTS {
        let (mut structured, emitted_blocks) = structure_func_with_order(module, &rf);
        let mut fstats = FoldStats::default();
        let mut prov_tracker = provenance.as_deref().map(|prov| {
            crate::static_folds::StaticProvTracker::capture(&structured.body, &emitted_blocks, prov)
        });
        crate::static_folds::fold_static_func(
            module,
            index,
            rf.func,
            &rf.params,
            &mut structured.body,
            &mut fstats,
            prov_tracker.as_mut(),
        );
        folds::disambiguate_block_decls(&mut structured.body, &rf.params, rf.hidden_params, true);
        if let Some(prov) = provenance.as_mut() {
            prov.static_coro_folded = crate::static_folds::is_static_async_func_with_reg(
                module,
                index.map(|ix| &ix.static_lambdas),
                rf.func,
            );
            prov.set_linearized_order(emitted_blocks, &fstats);
            if let Some(tracker) = prov_tracker {
                prov.static_synced_queues =
                    Some(tracker.finish(&structured.body, &prov.phi_targets));
            }
        }
        return PreparedFunc {
            top_level,
            rf,
            body: structured.body,
            struct_stats: structured.stats,
            fold_stats: fstats,
            provenance,
        };
    }
    let (mut structured, emitted_blocks) = structure_func_with_order(module, &rf);
    let mut fstats = FoldStats::default();
    let mut coro_meta = folds::CoroFoldMeta::default();
    coro_meta.allow_try_finally_lit_return = rf.kind != FunctionKind::AsyncGenerator;
    folds::generator_machine_fold(&mut structured.body, rf.kind, &mut fstats);
    folds::hbc_legacy_gen_fold_with_meta(
        &mut structured.body,
        rf.kind,
        &mut fstats,
        &mut coro_meta,
    );
    folds::async_driver_fold(&mut structured.body, rf.kind, &mut fstats);
    folds::async_machine_fold(&mut structured.body, rf.kind, &mut fstats);
    folds::async_generator_machine_fold(&mut structured.body, rf.kind, &mut fstats);
    folds::yield_star_fold_with_meta(&mut structured.body, rf.kind, &mut fstats, &mut coro_meta);
    folds::fold_with_params_and_meta(
        &mut structured.body,
        &rf.params,
        &mut fstats,
        &mut coro_meta,
    );
    if folds::generator_remaining_sites_fold(&mut structured.body, rf.kind, &mut fstats) {
        folds::reinline_temps_with_params(&mut structured.body, &rf.params);
    }
    folds::ensure_all_phi_assign_targets_declared(&mut structured.body, &rf.params);
    folds::scope_fold(&mut structured.body, &rf.params, &mut fstats);
    let is_static_dialect = module
        .func(rf.func)
        .is_some_and(|fd| module.func_dialect(fd) == erek_ir::Dialect::StaticArkTS);
    let is_strict_or_hermes = module.func(rf.func).is_some_and(|fd| {
        fd.modifiers.contains(erek_ir::Modifiers::STRICT)
            || fd.frame_abi == erek_ir::FrameAbi::HERMES_DEFAULT
    });
    let has_global_obj = match index {
        Some(idx) => idx.has_load_global_object(),
        None => module
            .insts
            .iter()
            .any(|i| matches!(i.op, Op::LoadGlobalObject)),
    };
    let allow_lex_global_let = top_level && !is_static_dialect && !is_strict_or_hermes;
    let allow_var_global_let = allow_lex_global_let && !has_global_obj;
    folds::late_decl_fold_with_var_global(
        &mut structured.body,
        &rf.params,
        allow_lex_global_let,
        allow_var_global_let,
        &mut fstats,
    );
    folds::fold_obj_destructure(&mut structured.body);
    folds::rest_param_fold(
        &mut structured.body,
        &mut rf.params,
        rf.hidden_params,
        &mut fstats,
    );
    folds::unnest_deep_abrupt_else_chains(&mut structured.body);
    folds::disambiguate_block_decls(&mut structured.body, &rf.params, rf.hidden_params, false);
    if let Some(prov) = provenance.as_mut() {
        prov.set_coro_fold_meta(&coro_meta);
        prov.set_linearized_order(emitted_blocks, &fstats);
    }
    PreparedFunc {
        top_level,
        rf,
        body: structured.body,
        struct_stats: structured.stats,
        fold_stats: fstats,
        provenance,
    }
}

/// Pure per-function pipeline: Stage A → Stage B → folds (without orphan scan).
#[cfg(test)]
pub(crate) fn prepare_func_only(
    module: &Module,
    index: Option<&DecompileIndex>,
    func: FuncId,
    top_level: bool,
) -> PreparedFunc {
    let default_opts = EmitOptions::default();
    prepare_func_ex(module, index, func, top_level, &default_opts, None)
}

#[cfg(test)]
pub(crate) fn prepare_func_ex(
    module: &Module,
    index: Option<&DecompileIndex>,
    func: FuncId,
    top_level: bool,
    opts: &EmitOptions,
    split_mode_override: Option<bool>,
) -> PreparedFunc {
    prepare_func_ex_with_static_names(
        module,
        index,
        func,
        top_level,
        opts,
        None,
        split_mode_override,
    )
}

pub(crate) fn prepare_func_ex_with_static_names(
    module: &Module,
    index: Option<&DecompileIndex>,
    func: FuncId,
    top_level: bool,
    opts: &EmitOptions,
    static_names: Option<&crate::static_folds::StaticNameTable>,
    split_mode_override: Option<bool>,
) -> PreparedFunc {
    #[cfg(test)]
    prepare_count_tracker::record(module, func, top_level);
    let (rf, prov) = recover_func_ex_with_static_names(
        module,
        func,
        index,
        opts.active_overlay(),
        static_names,
        split_mode_override,
        opts.capture_anchors,
    );
    finish_prepare(module, index, rf, prov, top_level)
}

/// Public state accessors and per-function Stage A → Stage B → folds helpers on [`Emitter`].
impl<'m> Emitter<'m> {
    pub(crate) fn new_internal(
        module: &'m Module,
        index: Option<&'m DecompileIndex>,
        opts: &'m EmitOptions,
        current_dialect: erek_ir::Dialect,
    ) -> Self {
        Self {
            module,
            index,
            opts,
            stats: DecompileStats::default(),
            fn_names: Legalizer::new(),
            current_fn_has_fallback: false,
            current_kind: FunctionKind::Function,
            current_dialect,
            current_stmt_indent: 0,
            class_depth: 0,
            hoisted: BTreeSet::new(),
            module_predecls: BTreeSet::new(),
            prepared: BTreeMap::new(),
            shared_inline_cache: folds::SharedMultiRefCache::default(),
            split_mode_override: None,
            emitting_funcs: HashSet::new(),
            sugar_components: HashMap::new(),
            ts_enums: BTreeMap::new(),
            active_ts_decorators: BTreeMap::new(),
            active_class_tails: BTreeMap::new(),
            sendable_directive_ctors: HashSet::new(),
            split_rewrite: None,
            base_byte_offset: 0,
            anchor_cursors: Vec::new(),
            pending_ext_cursor: None,
            anchors: Vec::new(),
            precompute_anchor_mark: None,
            anchor_overflow: None,
            anchor_capture_paused: 0,
            pending_inline_header_starts: Vec::new(),
            static_names: None,
            ext_func_memo: ExtFuncMemo::default(),
            ext_module_scan: None,
            ext_plans: BTreeMap::new(),
        }
    }

    #[inline]
    pub(crate) fn capturing_anchors(&self) -> bool {
        self.opts.capture_anchors && self.anchor_capture_paused == 0
    }

    pub(crate) fn record_anchor_in_buf(
        &mut self,
        buf: &str,
        local_start: usize,
        local_end: usize,
        target: crate::anchor::AnchorTarget,
        precision: crate::anchor::AnchorPrecision,
        trim_whitespace: bool,
    ) {
        if !self.capturing_anchors() {
            return;
        }
        let (s, e) = if trim_whitespace {
            crate::anchor::trim_anchor_range_in_buf(buf, local_start, local_end)
        } else {
            let s = local_start.min(buf.len());
            let e = local_end.min(buf.len()).max(s);
            (s, e)
        };
        if e <= s {
            return;
        }
        let global_start = self.base_byte_offset.saturating_add(s);
        let global_end = self.base_byte_offset.saturating_add(e);
        match crate::anchor::build_source_anchor(
            global_start,
            global_end,
            target,
            precision,
            self.opts.bytecode_provenance.as_deref(),
        ) {
            Ok(Some(a)) => self.anchors.push(a),
            Ok(None) => {}
            Err(crate::anchor::AnchorOverflowError::TextTooLarge { byte_len }) => {
                if self.anchor_overflow.is_none() {
                    self.anchor_overflow = Some(byte_len);
                }
            }
        }
    }

    /// Record a [`crate::anchor::AnchorPrecision::FunctionHeader`] anchor on the
    /// first non-comment declaration header line of `&buf[local_start..]` when an
    /// active [`DecompileExtension`] hook emitted custom header text for `func`
    /// without recording its own `FunctionHeader` anchor.
    pub(crate) fn ensure_extension_header_anchor(
        &mut self,
        buf: &str,
        local_start: usize,
        anchors_mark: usize,
        func: FuncId,
    ) {
        if !self.capturing_anchors() || local_start >= buf.len() {
            return;
        }
        let has_hdr = self.anchors[anchors_mark..].iter().any(|a| {
            a.target == crate::anchor::AnchorTarget::Function(func)
                && a.precision == crate::anchor::AnchorPrecision::FunctionHeader
        });
        if has_hdr {
            return;
        }
        let tail = &buf[local_start..];
        let mut cursor = 0usize;
        let mut hdr_start: Option<usize> = None;
        let mut last_non_comment_end: usize = local_start;
        for line in tail.split_inclusive('\n') {
            let trimmed = line.trim();
            if !trimmed.is_empty() && !trimmed.starts_with("//") && !trimmed.starts_with("/*") {
                let line_start = local_start + cursor;
                let line_end = line_start + line.len();
                if hdr_start.is_none() {
                    hdr_start = Some(line_start);
                }
                last_non_comment_end = line_end;
                if !trimmed.starts_with('@') || trimmed.ends_with('{') {
                    self.record_anchor_in_buf(
                        buf,
                        hdr_start.unwrap_or(line_start),
                        line_end,
                        crate::anchor::AnchorTarget::Function(func),
                        crate::anchor::AnchorPrecision::FunctionHeader,
                        true,
                    );
                    return;
                }
            }
            cursor += line.len();
        }
        if let Some(start) = hdr_start {
            self.record_anchor_in_buf(
                buf,
                start,
                last_non_comment_end,
                crate::anchor::AnchorTarget::Function(func),
                crate::anchor::AnchorPrecision::FunctionHeader,
                true,
            );
        }
    }

    pub(crate) fn run_extension_precompute(&mut self, func: FuncId) {
        if !self.opts.has_sugar_extension() {
            return;
        }
        let Some(ext) = self.opts.extension.clone() else {
            return;
        };
        let saved_base = self.base_byte_offset;
        let saved_mark = self.precompute_anchor_mark;
        self.base_byte_offset = 0;
        self.precompute_anchor_mark = Some(self.anchors.len());
        ext.precompute_components(self, func);
        if let Some(mark) = self.precompute_anchor_mark.take()
            && mark < self.anchors.len()
        {
            self.anchors.truncate(mark);
        }
        self.precompute_anchor_mark = saved_mark;
        self.base_byte_offset = saved_base;
    }

    pub(crate) fn try_emit_extension_module_init(
        &mut self,
        func: FuncId,
        out: &mut String,
    ) -> bool {
        let Some(ext) = self.opts.extension.clone() else {
            return false;
        };
        let start = out.len();
        let mark = self.anchors.len();
        if ext.try_emit_module_init(self, func, out) {
            if out.len() > start {
                self.ensure_extension_header_anchor(out, start, mark, func);
            }
            true
        } else {
            false
        }
    }

    /// Underlying [`Module`] being emitted.
    #[inline]
    #[must_use]
    pub fn module(&self) -> &'m Module {
        self.module
    }

    /// Optional prebuilt module-wide [`DecompileIndex`].
    #[inline]
    #[must_use]
    pub fn index(&self) -> Option<&'m DecompileIndex> {
        self.index
    }

    /// Functions belonging to `class_id` (`fd.class_id == class_id`) in strictly
    /// ascending [`FuncId`] order.
    ///
    /// Borrows directly in `O(1)` from [`DecompileIndex::class_funcs`] when an
    /// index is present, or falls back to collecting matching [`FuncId`]s from
    /// `self.module.functions` when unindexed (returning an empty slice if
    /// `class_id` is out of bounds).
    #[must_use]
    pub fn class_funcs(&self, class_id: ClassId) -> Cow<'_, [FuncId]> {
        match self.index {
            Some(idx) => Cow::Borrowed(idx.class_funcs(class_id)),
            None => {
                if class_id.index() >= self.module.classes.len() {
                    return Cow::Owned(Vec::new());
                }
                let funcs = self
                    .module
                    .functions
                    .iter()
                    .enumerate()
                    .filter_map(|(fi, fd)| {
                        (fd.class_id == class_id).then_some(FuncId::new(fi as u32))
                    })
                    .collect();
                Cow::Owned(funcs)
            }
        }
    }

    /// Read the engine-neutral per-function single-byte extension memo slot for
    /// `func` (`0` when unrecorded or when `func` is out of bounds).
    ///
    /// Backed by an adaptive sparse-to-dense table (`0` initial heap allocation)
    /// that stays sparse (`O(touched_funcs)`) for small/per-record working sets
    /// and upgrades to a dense `O(1)` byte table once at least `256` distinct
    /// functions (`>= 1/8` of `self.module.functions.len()`) carry non-zero
    /// tags.
    #[must_use]
    #[inline]
    pub fn ext_func_memo(&self, func: FuncId) -> u8 {
        self.ext_func_memo.get(func, self.module.functions.len())
    }

    /// Record a single-byte extension memo `tag` for `func` (`0` clears any
    /// previously recorded entry), safely ignoring out-of-bounds [`FuncId`]s.
    ///
    /// Stores non-zero tags in a sparse map initially (keeping memory
    /// proportional to touched functions during split emission) and upgrades to
    /// a dense `self.module.functions.len()`-byte table once at least `256`
    /// distinct functions (`>= 1/8` of `self.module.functions.len()`) carry
    /// non-zero tags.
    #[inline]
    pub fn set_ext_func_memo(&mut self, func: FuncId, tag: u8) {
        self.ext_func_memo
            .set(func, tag, self.module.functions.len());
    }

    /// Borrow the module-wide extension scan payload produced by
    /// [`DecompileExtension::scan_module`], if any.
    #[inline]
    #[must_use]
    pub fn extension_module_scan(&self) -> Option<&(dyn std::any::Any + Send + Sync)> {
        self.ext_module_scan.as_deref()
    }

    /// Borrow the precomputed per-function extension plan produced by
    /// [`DecompileExtension::plan_func`] for `func` without removing it from the
    /// active batch cache.
    #[inline]
    #[must_use]
    pub fn peek_ext_plan(&self, func: FuncId) -> Option<&(dyn std::any::Any + Send + Sync)> {
        self.ext_plans.get(&func).map(Box::as_ref)
    }

    /// Remove and return the precomputed per-function extension plan produced by
    /// [`DecompileExtension::plan_func`] for `func` from the active batch cache.
    #[inline]
    pub fn take_ext_plan(&mut self, func: FuncId) -> Option<Box<dyn std::any::Any + Send + Sync>> {
        self.ext_plans.remove(&func)
    }

    /// Active [`EmitOptions`] governing this emission pass.
    #[inline]
    #[must_use]
    pub fn opts(&self) -> &'m EmitOptions {
        self.opts
    }

    /// Immutable view of the accumulated [`DecompileStats`].
    #[inline]
    #[must_use]
    pub fn stats(&self) -> &DecompileStats {
        &self.stats
    }

    /// Mutable access to the module-scope top-level function name legalizer.
    #[inline]
    pub fn fn_names_mut(&mut self) -> &mut Legalizer {
        &mut self.fn_names
    }

    /// Mutable access to the accumulated [`DecompileStats`].
    #[inline]
    pub fn stats_mut(&mut self) -> &mut DecompileStats {
        &mut self.stats
    }

    /// Whether the function currently being emitted recorded at least one
    /// fallback comment.
    #[inline]
    #[must_use]
    pub fn current_fn_has_fallback(&self) -> bool {
        self.current_fn_has_fallback
    }

    /// Update whether the function currently being emitted recorded a fallback.
    #[inline]
    pub fn set_current_fn_has_fallback(&mut self, v: bool) {
        self.current_fn_has_fallback = v;
    }

    /// [`FunctionKind`] of the function currently being emitted.
    #[inline]
    #[must_use]
    pub fn current_kind(&self) -> FunctionKind {
        self.current_kind
    }

    /// Set the [`FunctionKind`] of the function currently being emitted.
    #[inline]
    pub fn set_current_kind(&mut self, k: FunctionKind) {
        self.current_kind = k;
    }

    /// Current nesting depth of class-body emission (`> 0` enables `#private`
    /// syntax).
    #[inline]
    #[must_use]
    pub fn class_depth(&self) -> usize {
        self.class_depth
    }

    /// Set the current nesting depth of class-body emission.
    #[inline]
    pub fn set_class_depth(&mut self, d: usize) {
        self.class_depth = d;
    }

    /// Escaped temporary names hoisted to `var` in the active function scope.
    #[inline]
    #[must_use]
    pub fn hoisted(&self) -> &BTreeSet<String> {
        &self.hoisted
    }

    /// Mutable access to the escaped temporary names hoisted in the active
    /// function scope.
    #[inline]
    pub fn hoisted_mut(&mut self) -> &mut BTreeSet<String> {
        &mut self.hoisted
    }

    /// Return `true` if a precomputed syntax-sugar component rendering is
    /// already cached for `(ctor, name)`.
    #[inline]
    #[must_use]
    pub fn has_sugar_component(&self, ctor: FuncId, name: &str) -> bool {
        self.sugar_components
            .contains_key(&(ctor, name.to_string()))
    }

    /// Register a precomputed syntax-sugar component rendering for `(ctor, name)`
    /// so subsequent non-sendable `Expr::Class` declarations splice `rendered`
    /// and fold `stats` / `had_fb` into this [`Emitter`].
    #[inline]
    pub fn insert_sugar_component(
        &mut self,
        ctor: FuncId,
        name: String,
        rendered: String,
        stats: DecompileStats,
        had_fb: bool,
    ) {
        let comp_anchors = match self.precompute_anchor_mark {
            Some(mark) if mark <= self.anchors.len() => self.anchors.drain(mark..).collect(),
            _ => Vec::new(),
        };
        self.pending_ext_cursor = None;
        self.sugar_components.insert(
            (ctor, name),
            CachedSugarComponent {
                rendered,
                stats,
                had_fallback: had_fb,
                anchors: comp_anchors,
            },
        );
    }

    /// Inspect (or prepare on-demand) `func` without consuming its batch slot.
    pub fn peek_prepared(&mut self, func: FuncId, top_level: bool) -> Cow<'_, PreparedFunc> {
        if !top_level
            && !self.prepared.contains_key(&func)
            && let Some(p) = self.shared_inline_cache.get_prepared(func)
        {
            if let Some(ctx) = &self.split_rewrite
                && crate::split_records::nodes_have_require_call(&p.body)
            {
                let mut owned = p.clone();
                crate::split_records::rewrite_split_prepared_func(ctx, &mut owned);
                return Cow::Owned(owned);
            }
            return Cow::Borrowed(p);
        }
        if !self.prepared.contains_key(&func) {
            let pre = prepare_func_ex_with_static_names(
                self.module,
                self.index,
                func,
                top_level,
                self.opts,
                self.static_names.as_deref(),
                self.split_mode_override,
            );
            self.prepared.insert(func, pre);
        }
        if let Some(p) = self.prepared.get(&func)
            && p.top_level == top_level
        {
            if let Some(ctx) = &self.split_rewrite
                && crate::split_records::nodes_have_require_call(&p.body)
            {
                let mut owned = p.clone();
                crate::split_records::rewrite_split_prepared_func(ctx, &mut owned);
                return Cow::Owned(owned);
            }
            return Cow::Borrowed(p);
        }
        let mut owned = prepare_func_ex_with_static_names(
            self.module,
            self.index,
            func,
            top_level,
            self.opts,
            self.static_names.as_deref(),
            self.split_mode_override,
        );
        if let Some(ctx) = &self.split_rewrite {
            crate::split_records::rewrite_split_prepared_func(ctx, &mut owned);
        }
        Cow::Owned(owned)
    }

    /// Consume the precomputed Stage A → Stage B → folds output (retaining
    /// `!top_level` inline entries across repeated lookups when
    /// [`DecompileExtension::retain_inline_prepared`] or cross-batch multi-ref
    /// sharing applies, and otherwise removing single-use entries from
    /// `self.prepared` so their ASTs are freed immediately after emission).
    pub fn func_nodes(&mut self, func: FuncId, top_level: bool) -> (RecoveredFunc, Vec<SNode>) {
        let (rf, body, cursor) = self.take_func_nodes_and_cursor(func, top_level);
        self.pending_ext_cursor = cursor;
        (rf, body)
    }

    pub(crate) fn take_func_nodes_and_cursor(
        &mut self,
        func: FuncId,
        top_level: bool,
    ) -> (
        RecoveredFunc,
        Vec<SNode>,
        Option<crate::anchor::FuncAnchorCursor>,
    ) {
        self.stats.function_bodies += 1;
        let retain_inline = !top_level
            && (self
                .opts
                .extension
                .as_deref()
                .is_some_and(DecompileExtension::retain_inline_prepared)
                || self
                    .index
                    .is_some_and(|idx| idx.desugar_summary.is_in_multi_ref_inline_subtree(func)));
        let mut p = if retain_inline {
            self.peek_prepared(func, false).into_owned()
        } else {
            match self.prepared.remove(&func) {
                Some(pre) if pre.top_level == top_level => pre,
                Some(other) => {
                    self.prepared.insert(func, other);
                    prepare_func_ex_with_static_names(
                        self.module,
                        self.index,
                        func,
                        top_level,
                        self.opts,
                        self.static_names.as_deref(),
                        self.split_mode_override,
                    )
                }
                None => {
                    if !top_level && let Some(cached) = self.shared_inline_cache.get_prepared(func)
                    {
                        cached.clone()
                    } else {
                        prepare_func_ex_with_static_names(
                            self.module,
                            self.index,
                            func,
                            top_level,
                            self.opts,
                            self.static_names.as_deref(),
                            self.split_mode_override,
                        )
                    }
                }
            }
        };
        if !retain_inline && let Some(ctx) = &self.split_rewrite {
            crate::split_records::rewrite_split_prepared_func(ctx, &mut p);
        }
        self.stats.structure =
            merge_struct_stats(std::mem::take(&mut self.stats.structure), &p.struct_stats);
        self.stats.folds = merge_fold_stats(std::mem::take(&mut self.stats.folds), &p.fold_stats);
        let cursor = p.provenance.as_ref().map(|prov| prov.cursor());
        (p.rf, p.body, cursor)
    }
}

pub(crate) fn accumulate_decompile_stats(dst: &mut DecompileStats, src: &DecompileStats) {
    dst.functions += src.functions;
    dst.functions_with_fallbacks += src.functions_with_fallbacks;
    for (&k, &v) in &src.fallback_comments {
        *dst.fallback_comments.entry(k).or_insert(0) += v;
    }
    for (&k, &v) in &src.elided_comments {
        *dst.elided_comments.entry(k).or_insert(0) += v;
    }
    dst.classes += src.classes;
    dst.class_methods += src.class_methods;
    dst.closures += src.closures;
    dst.structure = merge_struct_stats(std::mem::take(&mut dst.structure), &src.structure);
    dst.folds = merge_fold_stats(std::mem::take(&mut dst.folds), &src.folds);
    dst.function_bodies += src.function_bodies;
}

pub(crate) fn merge_struct_stats(mut a: StructStats, b: &StructStats) -> StructStats {
    a.ifs += b.ifs;
    a.switches += b.switches;
    a.loops_while += b.loops_while;
    a.loops_do_while += b.loops_do_while;
    a.loops_while_true += b.loops_while_true;
    a.labeled_exits += b.labeled_exits;
    a.alternates += b.alternates;
    a.irreducible_fallbacks += b.irreducible_fallbacks;
    a.state_machine_blocks += b.state_machine_blocks;
    a.try_catches += b.try_catches;
    a.try_cuts += b.try_cuts;
    a.try_splits += b.try_splits;
    a.multi_catch += b.multi_catch;
    a.handler_shims += b.handler_shims;
    a.try_join_hoists += b.try_join_hoists;
    a.exit_phi_after_loop += b.exit_phi_after_loop;
    a.cross_arm_notes += b.cross_arm_notes;
    a.cross_arm_folds += b.cross_arm_folds;
    a.cross_arm_dup_blocks += b.cross_arm_dup_blocks;
    a.break_target_notes += b.break_target_notes;
    a.handler_tail_dups += b.handler_tail_dups;
    a.handler_tail_dup_blocks += b.handler_tail_dup_blocks;
    a.tower_deabsorbs += b.tower_deabsorbs;
    a.deabsorb_bails += b.deabsorb_bails;
    a.deabsorb_join_blocks += b.deabsorb_join_blocks;
    a.loop_cut_rewrites += b.loop_cut_rewrites;
    a.loop_cut_bails += b.loop_cut_bails;
    a
}

pub(crate) fn merge_fold_stats(mut a: FoldStats, b: &FoldStats) -> FoldStats {
    a.for_of += b.for_of;
    a.for_await_of += b.for_await_of;
    a.for_in += b.for_in;
    a.object_lit += b.object_lit;
    a.array_lit += b.array_lit;
    a.rest += b.rest;
    a.switch += b.switch;
    a.finally_fold += b.finally_fold;
    a.scope_fold += b.scope_fold;
    a.late_decl += b.late_decl;
    a.rest_param += b.rest_param;
    a.gen_driver_sites += b.gen_driver_sites;
    a.gen_driver_entry += b.gen_driver_entry;
    a.gen_driver_bound += b.gen_driver_bound;
    a.async_driver += b.async_driver;
    a.async_machine_sites += b.async_machine_sites;
    a.async_machine_bound += b.async_machine_bound;
    a.agen_entry += b.agen_entry;
    a.agen_yields += b.agen_yields;
    a.agen_bound += b.agen_bound;
    a.agen_awaits += b.agen_awaits;
    a.agen_await_bound += b.agen_await_bound;
    a.agen_returns += b.agen_returns;
    a.yield_star_sites += b.yield_star_sites;
    a.yield_star_bound += b.yield_star_bound;
    a.dead_exit_throw += b.dead_exit_throw;
    a
}

#[cfg(test)]
pub(in crate::emit) mod prepare_count_tracker {
    use std::collections::{BTreeMap, HashMap};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Mutex, OnceLock};

    use erek_ir::FuncId;
    use erek_ir::module::Module;

    type TrackedCounts = HashMap<usize, BTreeMap<(FuncId, bool), usize>>;

    static ACTIVE: AtomicUsize = AtomicUsize::new(0);
    static TRACKED: OnceLock<Mutex<TrackedCounts>> = OnceLock::new();

    fn table() -> &'static Mutex<TrackedCounts> {
        TRACKED.get_or_init(|| Mutex::new(HashMap::new()))
    }

    pub(in crate::emit) fn record(module: &Module, func: FuncId, top_level: bool) {
        if ACTIVE.load(Ordering::Acquire) == 0 {
            return;
        }
        let key = std::ptr::from_ref(module) as usize;
        if let Ok(mut guard) = table().lock()
            && let Some(counts) = guard.get_mut(&key)
        {
            *counts.entry((func, top_level)).or_insert(0) += 1;
        }
    }

    pub(in crate::emit) fn measure<R>(
        module: &Module,
        f: impl FnOnce() -> R,
    ) -> (R, BTreeMap<(FuncId, bool), usize>) {
        let key = std::ptr::from_ref(module) as usize;
        if let Ok(mut guard) = table().lock() {
            guard.insert(key, BTreeMap::new());
        }
        ACTIVE.fetch_add(1, Ordering::AcqRel);
        let result = f();
        ACTIVE.fetch_sub(1, Ordering::AcqRel);
        let counts = table()
            .lock()
            .ok()
            .and_then(|mut guard| guard.remove(&key))
            .unwrap_or_default();
        (result, counts)
    }
}
