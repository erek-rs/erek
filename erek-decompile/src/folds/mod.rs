//! Stage-B desugar fold rules: tree
//! rewrites over the structured [`SNode`] tree, run AFTER structuring —
//! pattern-matching here is safe by design (it post-processes a
//! correctly structured tree; it does not drive structuring).
//!
//! Landed folds:
//!
//! 1. **Object/array literal builders** (`AllocObject`/`AllocArray`
//!    shape + the consecutive own-store/spread/proto/method sequence
//!    the Stage-A [`crate::recover::builder_hook`] exposes) →
//!    [`Expr::ObjectBuild`]/[`Expr::ArrayBuild`] literals with spreads.
//! 2. **Rest destructuring**: `CreateObjectWithExcludedKeys` + the
//!    sibling excluded-key loads → `const {a, b, ...rest} = obj`.
//! 3. **Iterator loops → `for…of` / `for await…of`**: the es2abc
//!    shape (probe-verified on the corpus, stable across all 6 es2abc
//!    versions): pre-header `it = GetIterator(obj)` + `next = it.next`,
//!    header phis, `res = next()`, `done = res.done` test, body
//!    `v = res.value`, back-edge self-assigns — plus the optional
//!    iterator-cleanup try/catch (the `it.return()` protocol), which is
//!    dropped when the handler is cleanup-shaped.
//! 4. **`GetPropIterator`+`NextPropName` → `for…in`** (same probe).
//! 5. **Compare/branch chains → `switch`** (cosmetic re-detection; the
//!    IR lowers switch cascades to compare/branch chains by design).
//! 6. **Generator driver machinery → plain `yield` bodies** (d-P11,
//!    R4): [`generator_machine_fold`] eliminates the es2abc generator
//!    state-machine plumbing (`CreateGenerator` + entry
//!    `SuspendGenerator(undefined)` + per-yield
//!    `CreateIterResultObj(v,false)` wrap + the
//!    `ResumeGenerator`/`GetResumeMode` completion pair + the
//!    resume-mode dispatch `if mode==RETURN return v; if mode==THROW
//!    throw v;`) back into the source-level `function*` body.
//!
//! `SuspendGenerator`→`yield` and `Await*`→`await` landed in Stage A
//! ([`Expr::Yield`]/[`Expr::Await`]); the emitter prints them.
//!
//! 7. **Async driver completion → `return`/`throw`** (N68/G6, R4):
//!    [`async_driver_fold`] rewrites the es2abc async-completion pair —
//!    `t = AsyncResolve(v); return t;` becomes `return v` (async
//!    completion IS the source-level return of an async body) and
//!    `t = AsyncReject(v); return t;` becomes `throw v` (the catch-all
//!    rejection wrapper IS the source-level uncaught throw). Sound
//!    since N68: the modern `asyncfunctionawaituncaught`/
//!    `asyncfunctionresolve`/`asyncfunctionreject` bytecodes carry the
//!    value in the ACCUMULATOR (isa.yaml `acc: inout:top`; runtime
//!    `ecmascript/interpreter/interpreter-inl.cpp`
//!    `ASYNCFUNCTIONAWAITUNCAUGHT_V8` :5357-5366,
//!    `ASYNCFUNCTIONRESOLVE_V8` :6577-6589, `ASYNCFUNCTIONREJECT_V8`
//!    :6605-6617) and the lift now models both operands
//!    (`Op::AwaitUncaught`/`AsyncResolve`/`AsyncReject` carry `funcobj`
//!    + `value`). Non-adjacent shapes keep the loud hard-fallback.
//! 8. **Async suspend/resume machinery → plain `await` control flow**
//!    (N68 remainder, R4): [`async_machine_fold`] eliminates the es2abc
//!    async-body state-machine plumbing (the entry `AsyncFunctionEnter`
//!    protocol + per-await `AsyncFunctionAwaitUncaught` +
//!    `SuspendGenerator` + the `ResumeGenerator`/`GetResumeMode`
//!    completion pair + the `mode == THROW → throw` dispatch — the
//!    ASYNC `HandleCompletion` kind, THROW test only) back into the
//!    source-level `await`: the resumption value binds at the await
//!    site (`const t = await v`) when used, the dispatch dissolves, and
//!    the funcObj temp is swept once nothing but dead catch-region phi
//!    assigns reference it. All-or-nothing per function, gated on the
//!    entry protocol; `AsyncGenerator` kinds are a no-op here (their
//!    `CreateGeneratorObj`/`AsyncGeneratorResolve` lowering is fold 9).
//! 9. **Async-generator machinery → plain `async function*` bodies**
//!    (d-P14, R4): [`async_generator_machine_fold`] eliminates the
//!    es2abc async-generator state-machine plumbing — the
//!    `CreateAsyncGeneratorObj` entry protocol (the entry suspend, NOT
//!    `AsyncFunctionEnter`), the per-yield pre-await (`yield v` awaits
//!    `v` first), the `AsyncGeneratorResolve(gen, awaited, false)`
//!    yield point, the THREE-way resume-mode dispatch (`RETURN(0)`:
//!    await the resume value and complete; `THROW(1)`: throw it;
//!    `NEXT(2)`: the yield's result value), source-level awaits
//!    (`HandleCompletion`, THROW-only like d-P13), the
//!    `AsyncGeneratorResolve(gen, v, true)` completions (explicit and
//!    implicit returns), and the catch-all `AsyncGeneratorReject`
//!    (folded by [`async_driver_fold`]) — back into the source-level
//!    `async function*` body. All-or-nothing per function, gated on
//!    the entry protocol; non-matching sites keep their loud
//!    fallbacks.
//! 10. **YieldStar driver loops → `yield* <expr>`** (d-P15, R4):
//!     [`yield_star_fold`] eliminates the es2abc yield-delegation
//!     machinery (`FunctionBuilder::YieldStar`): the
//!     `GetIterator`/`GetAsyncIterator` setup, the resume-mode
//!     dispatch (`NEXT`/`THROW`/`RETURN` with the delegate `throw`/
//!     `return` method lookups and the IteratorClose plumbing), the
//!     `method.call(iter, received)`, the pass-through suspend (the
//!     delegate's result object yields AS-IS — no iter-result wrap),
//!     the `done` test, and the completion dispatch (the delegation
//!     value vs the `.return()` propagation) — back into
//!     `yield* <expr>` (`const ret = yield* <expr>` when the
//!     delegate's completion value is used). Async (`async function*`)
//!     carries awaits around every protocol step and keeps the
//!     completion dispatch inside the loop's done arm. All-or-nothing
//!     per site; non-matching shapes keep their loud fallbacks.
//! 11. **Plain-async `for await` driver loops → literal `for await
//!    (const x of …)`** (d-P17, N70 residual 1):
//!     `match_for_await_driver` extends fold 3's iterator-loop
//!     recovery to the post-N70 driver shape — the header's folded
//!     dispatch await temp, the `next.call(it)` phi call, the
//!     break-routed `if (done) { TAIL; break } else { body; continue }`
//!     dispatch whose done arm absorbed the post-loop tail (re-homed
//!     AFTER the loop), and loop-carried bookkeeping phis collapsed to
//!     their invariant sources by substitution. The companion sweep
//!     `sweep_dead_loop_exit_throws` (N70 residual 2) removes the
//!     dead after-loop `throw <resume temp>` the break-routed dispatch
//!     left behind, under a whole-node unreachability proof (any doubt
//!     keeps it).

use crate::expr::{ArrayElem, Expr, IterOp, Lit, ObjEntry};
use crate::recover::Stmt;
use crate::structure::{Leaf, SNode, SwitchCase};
use erek_ir::id::ValueId;
use erek_ir::module::FunctionKind;
use erek_ir::op::{CmpOp, UnOp};
use std::collections::{BTreeMap, BTreeSet};

mod abrupt_chains;
mod calls_and_this;
mod control;
mod for_await;
mod literals;
mod loops;
pub(crate) mod machines;
mod scope;
mod short_circuit;

#[cfg(test)]
mod tests;

use calls_and_this::fold_calls_and_leftmost_temps_with_params;
pub(crate) use control::ensure_all_phi_assign_targets_declared;
use control::{
    FinallyEscapeCtx, SeqNameSpanCtx, coalesce_split_trys_tree_with_opts, compute_name_euler_spans,
    fold_finally_with_ctx, fold_switches, normalize_trys_in_seq_with_opts,
    reconcile_ys_return_cleanups,
};
use literals::fold_tagged_templates;
use loops::{fold_loops_with_meta, fold_single_pass_for_ins, sweep_dead_loop_exit_throws};
use short_circuit::{fold_short_circuit_and_optional, fold_short_circuit_and_optional_with_prov};

pub use abrupt_chains::unnest_deep_abrupt_else_chains;
#[cfg(test)]
pub(crate) use calls_and_this::prepared_ast_stmt_weight_for_test;
pub(crate) use calls_and_this::{
    SharedMultiRefCache, desugar_lexical_this_and_new_target,
    desugar_lexical_this_and_new_target_with_cache,
    fold_calls_and_leftmost_temps_with_params as reinline_temps_with_params,
};
pub(crate) use literals::fold_obj_destructure;
pub(crate) use machines::async_fn::precompute_abrupt_seqs;
pub use machines::{
    async_driver_fold, async_generator_machine_fold, async_machine_fold, generator_machine_fold,
};
pub(crate) use machines::{
    desugar_hbc_v1_coroutines, generator_remaining_sites_fold, hbc_legacy_gen_fold_with_meta,
    yield_star_fold_with_meta,
};
pub(crate) use scope::{ScopePathTree, disambiguate_block_decls};
pub use scope::{late_decl_fold_with_var_global, rest_param_fold, scope_fold};

/// Fold firing counters (the corpus gate prints them verbatim).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FoldStats {
    /// `for…of` loops folded.
    pub for_of: usize,
    /// `for await…of` loops folded.
    pub for_await_of: usize,
    /// `for…in` loops folded.
    pub for_in: usize,
    /// Object literals completed from builder sequences.
    pub object_lit: usize,
    /// Array literals completed from builder sequences.
    pub array_lit: usize,
    /// Rest destructurings folded.
    pub rest: usize,
    /// Compare/branch chains re-detected as `switch`.
    pub switch: usize,
    /// Duplicated-finally idioms re-factored into `finally { … }` (d-P8).
    pub finally_fold: usize,
    /// Lexenv slot initializations reconstructed as block-scoped
    /// `let` declarations (d-P8).
    pub scope_fold: usize,
    /// Late declaration-site reconstructions (N74-W4): a binding whose
    /// textually first store sits in a root-level statement run becomes
    /// `let n = v;` AT that store, restoring the TDZ/undeclared window
    /// the function-top hoisted `let`/`var` destroyed.
    pub late_decl: usize,
    /// Rest-parameter reconstructions (N74-W4): `CopyRestArgs` → a real
    /// `...rest` parameter.
    pub rest_param: usize,
    /// Generator resume-mode dispatch sites folded away (d-P11, R4;
    /// includes the entry site).
    pub gen_driver_sites: usize,
    /// Generator entry protocol suspends elided (d-P11).
    pub gen_driver_entry: usize,
    /// Yield results bound to a temp (`x = yield v` — the resume value
    /// has real uses; d-P11).
    pub gen_driver_bound: usize,
    /// Async-completion pairs folded to `return v` / `throw v`
    /// (N68/G6, R4).
    pub async_driver: usize,
    /// Async suspend/resume sites folded back to plain `await`
    /// control flow (N68 remainder, R4).
    pub async_machine_sites: usize,
    /// Async resumption values bound to a temp (`const t = await v` —
    /// the resumed value has real uses; N68 remainder).
    pub async_machine_bound: usize,
    /// Async-generator entry protocol suspends elided (d-P14).
    pub agen_entry: usize,
    /// Async-generator yield sites folded back to plain `yield`
    /// (d-P14).
    pub agen_yields: usize,
    /// Async-generator yield results bound to a temp (`x = yield v` —
    /// the resumption value has real uses; d-P14).
    pub agen_bound: usize,
    /// Async-generator source-level await sites folded back to plain
    /// `await` control flow (d-P14).
    pub agen_awaits: usize,
    /// Async-generator await resumption values bound to a temp
    /// (`const t = await v`; d-P14).
    pub agen_await_bound: usize,
    /// Async-generator completions folded to `return v` (d-P14;
    /// includes the explicit-return await sites).
    pub agen_returns: usize,
    /// YieldStar driver loops folded back to `yield* <expr>` (d-P15,
    /// R4; one per delegation site).
    pub yield_star_sites: usize,
    /// Delegation results bound to a temp (`const ret = yield* f()` —
    /// the delegate's completion value has real uses; d-P15).
    pub yield_star_bound: usize,
    /// Dead loop-exit dispatch throws swept (d-P17, N70 residual 2):
    /// the after-loop `throw <resume temp>` the async machine fold's
    /// break-routed dispatch left behind, removed only after a
    /// whole-node unreachability proof (`sweep_dead_loop_exit_throws`).
    pub dead_exit_throw: usize,
}

/// Whether `e` evaluates in JS to a Property Reference Record (`obj.prop`,
/// `obj[k]`, `obj.#priv`, `super.prop`, or an `OptionalChain` whose final step
/// is a property lookup), so invoking it directly as `e(args)` or `e?.(args)`
/// (even parenthesized `(e)(args)`) binds `this` instead of `undefined`.
pub(in crate::folds) fn expr_is_property_ref(e: &Expr) -> bool {
    match e {
        Expr::PropName { .. }
        | Expr::PropIndex { .. }
        | Expr::PropDyn { .. }
        | Expr::PrivateLoad { .. }
        | Expr::SuperProp { .. } => true,
        Expr::OptionalChain { steps, .. } => matches!(
            steps.last(),
            Some(
                crate::expr::OptionalStep::PropName { .. }
                    | crate::expr::OptionalStep::PropDyn { .. }
            )
        ),
        _ => false,
    }
}

/// Synthetic `SNode::Honest` marker prefix attached right before a folded
/// `yield*` statement whose `.return()` propagation path carried an explicit
/// cleanup `<C>` to be reconciled after `fold_loops` and `fold_finally`.
pub(crate) const YS_CLEANUP_MARKER_PREFIX: &str = "__erek_ys_ret_cleanup:";

/// Synthetic `SNode::Honest` marker prefix carrying the folded site ID for
/// `Expr::YieldStar` provenance until `finalize_coro_provenance_in_emission_order`
/// builds `yield_star_modes` in exact Stage-C emission order (#147).
pub(crate) const YS_PROV_MARKER_PREFIX: &str = "__erek_ys_prov:";

/// Synthetic `SNode::Honest` marker prefix placed at the head of a folded
/// `SNode::ForOf` body carrying its per-loop iterator alias set and matched
/// `GetIterator`/`GetAsyncIterator` `ValueId` (#147) until
/// `finalize_coro_provenance_in_emission_order` strips it.
pub(crate) const FOR_OF_META_MARKER_PREFIX: &str = "__erek_for_of_meta:";

/// Bounded-width suffix handle attached to `SNode::Try.note` (and transferred
/// to dissolved-rethrow `SNode::Honest` comments) during `StaticProvTracker`
/// generic-fold reconciliation (`\0#erek_try_h=<u32>`, where [`TryProvId`] is a
/// fixed-width 32-bit handle encoded as a `1..=10`-digit decimal suffix).
pub(crate) const PROV_TRY_HANDLE_MARKER: &str = "\0#erek_try_h=";

/// 1-based handle into [`TryProvArena`] (`0` = none).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TryProvId(pub(crate) u32);

/// Exact token-consumption step over a pre-`fold_short_circuit` `SNode` slice
/// during `StaticProvTracker` `finally` reconciliation (`#146`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ProvConsumeStep {
    WholeStmts,
    PartialLeaves(u32),
    AtomIfPresent,
    DissolvedTry(TryProvId),
    TryNode(TryProvId),
    WholeNode,
}

/// Exact structural layout of a `post_try_fold_at_with_ctx` match (`#146`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum PostTryFinallyLayout {
    GuardedIf {
        take_then: bool,
        before_rethrow: Vec<ProvConsumeStep>,
        rethrow_normal_arm: Option<bool>,
    },
    GuardedIfTailDup {
        take_then: bool,
        fin_steps: Vec<ProvConsumeStep>,
        before_rethrow: Vec<ProvConsumeStep>,
        rethrow_normal_arm: Option<bool>,
    },
    GuardedSwitch {
        case_idx: usize,
        popped_trailing_break: bool,
        before_rethrow: Vec<ProvConsumeStep>,
        rethrow_normal_arm: Option<bool>,
    },
    Unguarded {
        fin_steps: Vec<ProvConsumeStep>,
        rethrow_normal_arm: Option<bool>,
    },
}

/// Single spine navigation step down `outer_try.body` for [`TryProvOp::HoistBuriedTail`].
#[allow(
    clippy::enum_variant_names,
    reason = "explicit Last* spine step names match buried-tail navigation semantics"
)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BuriedSpineStep {
    LastBlock,
    LastIfArm { take_then: bool },
}

/// Target location inside `outer_try.body` where [`TryProvOp::HoistBuriedTail`] splits.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum HoistBuriedTarget {
    /// Case B / phi-join spine walk (`Block` / `If` arms).
    Spine(Vec<BuriedSpineStep>),
    /// Case A sole/trailing inner `Try` whose handle is materialized before splitting.
    CaseAInnerTry {
        before_inner_steps: Vec<ProvConsumeStep>,
        inner_hid: Option<TryProvId>,
    },
}

/// Structural `Try` provenance DAG operation recorded during generic folds.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum TryProvOp {
    Orig(u32),
    HoistOutOfLabeled {
        inner: TryProvId,
    },
    Coalesce {
        left: TryProvId,
        right: TryProvId,
        keep_right_catches: bool,
    },
    UnwrapInner {
        outer: TryProvId,
        unwrapped: TryProvId,
    },
    FtFinally {
        outer: TryProvId,
        inner: Option<TryProvId>,
        consumed_tail: Vec<ProvConsumeStep>,
    },
    PostTryFinally {
        outer: TryProvId,
        inner: Option<TryProvId>,
        before_fin: Vec<ProvConsumeStep>,
        layout: PostTryFinallyLayout,
    },
    HoistBuriedTail {
        inner: TryProvId,
        target: HoistBuriedTarget,
        before_split_steps: Vec<ProvConsumeStep>,
        /// Number of `Stmt::PhiDecl` leaves (`PLeaf` with `stmt_orig.is_none() && store_iid.is_none() && exprs.is_empty()`)
        /// in `ls[..end_li]` when `end_li < ls.len()`, or `None` when `end_li == ls.len()`.
        split_at_empty_pleaf_ord: Option<u32>,
        /// `end_li - trunc_li` (`0` unless `detach_hole_leaf` is `true`, in which case `>= 1` transitional leaves before `end_li` are detached onto `outer_pb`).
        detached_mid_leaves: u32,
        /// Fallback kept leaf count `trunc_li` when `end_li == ls.len()`.
        kept_head_leaves_when_no_tail_split: u32,
    },
}

#[derive(Clone, Debug, Default)]
pub(crate) struct TryProvArena {
    pub(crate) ops: Vec<TryProvOp>,
    pub(crate) folded_phi_diamond_sc_delta: std::collections::HashMap<ValueId, isize>,
    pub(crate) has_short_circuit_prov: bool,
}

impl TryProvArena {
    pub(crate) fn push(&mut self, op: TryProvOp) -> TryProvId {
        let Ok(idx1) = u32::try_from(self.ops.len().saturating_add(1)) else {
            return TryProvId(0);
        };
        self.ops.push(op);
        TryProvId(idx1)
    }

    pub(crate) fn get(&self, id: TryProvId) -> Option<&TryProvOp> {
        let idx = usize::try_from(id.0.checked_sub(1)?).ok()?;
        self.ops.get(idx)
    }
}

pub(crate) fn summarize_snode_tok_range(
    nodes: &[SNode],
    start_tok: usize,
    tok_len: usize,
) -> Vec<ProvConsumeStep> {
    if tok_len == 0 {
        return Vec::new();
    }
    let end_tok = start_tok.saturating_add(tok_len);
    let mut cur_tok = 0usize;
    let mut out = Vec::new();
    for node in nodes {
        if cur_tok >= end_tok {
            break;
        }
        match node {
            SNode::Stmts(ls) => {
                let n = ls.len();
                let next_tok = cur_tok + n;
                if next_tok > start_tok && n > 0 {
                    let lo = start_tok.saturating_sub(cur_tok);
                    let hi = end_tok.min(next_tok) - cur_tok;
                    if hi >= n {
                        out.push(ProvConsumeStep::WholeStmts);
                    } else if hi > lo {
                        let cnt = u32::try_from(hi - lo).unwrap_or(u32::MAX);
                        out.push(ProvConsumeStep::PartialLeaves(cnt));
                    }
                }
                cur_tok = next_tok;
            }
            SNode::Honest(h) => {
                if cur_tok >= start_tok {
                    if let Some((_, hid)) = split_prov_try_handle(h) {
                        out.push(ProvConsumeStep::DissolvedTry(hid));
                    } else {
                        out.push(ProvConsumeStep::AtomIfPresent);
                    }
                }
                cur_tok += 1;
            }
            SNode::Break { .. } | SNode::Continue { .. } => {
                if cur_tok >= start_tok {
                    out.push(ProvConsumeStep::AtomIfPresent);
                }
                cur_tok += 1;
            }
            SNode::Try { note, .. } => {
                if cur_tok >= start_tok {
                    if let Some(hid) = extract_prov_try_handle(note) {
                        out.push(ProvConsumeStep::TryNode(hid));
                    } else {
                        out.push(ProvConsumeStep::WholeNode);
                    }
                }
                cur_tok += 1;
            }
            _ => {
                if cur_tok >= start_tok {
                    out.push(ProvConsumeStep::WholeNode);
                }
                cur_tok += 1;
            }
        }
    }
    out
}

pub(crate) fn strip_top_level_prov_handles(nodes: &mut [SNode]) {
    for node in nodes {
        match node {
            SNode::Honest(h) => {
                if let Some((pref, _)) = split_prov_try_handle(h) {
                    let n = pref.len();
                    h.truncate(n);
                }
            }
            SNode::Try { note, .. } => {
                *note = strip_prov_try_handle_prefix(note);
            }
            _ => {}
        }
    }
}

#[inline]
pub(crate) fn leaf_is_empty_pleaf(l: &Leaf) -> bool {
    matches!(
        l,
        Leaf::Decl { value: None, .. }
            | Leaf::Raw(
                Stmt::PhiDecl { .. }
                    | Stmt::Branch { .. }
                    | Stmt::CatchBind { .. }
                    | Stmt::ScopePush { .. }
                    | Stmt::ScopePop
                    | Stmt::PrivateNames { .. }
                    | Stmt::Unreachable
            )
    )
}

pub(crate) fn split_prov_try_handle(text: &str) -> Option<(&str, TryProvId)> {
    let pos = text.rfind(PROV_TRY_HANDLE_MARKER)?;
    let digits = &text[pos + PROV_TRY_HANDLE_MARKER.len()..];
    if digits.is_empty() || digits.len() > 10 || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let raw = digits.parse::<u32>().ok().filter(|&v| v != 0)?;
    Some((&text[..pos], TryProvId(raw)))
}

pub(crate) fn extract_prov_try_handle(note: &Option<String>) -> Option<TryProvId> {
    note.as_deref()
        .and_then(split_prov_try_handle)
        .map(|(_, id)| id)
}

pub(crate) fn strip_prov_try_handle_prefix(note: &Option<String>) -> Option<String> {
    let s = note.as_deref()?;
    let pref = split_prov_try_handle(s).map_or(s, |(p, _)| p);
    (!pref.is_empty()).then(|| pref.to_string())
}

pub(crate) fn set_prov_try_handle_on_note(note: &mut Option<String>, id: TryProvId) {
    let pref = note
        .as_deref()
        .map_or("", |s| split_prov_try_handle(s).map_or(s, |(p, _)| p));
    if id.0 == 0 {
        *note = (!pref.is_empty()).then(|| pref.to_string());
    } else {
        *note = Some(format!("{pref}{PROV_TRY_HANDLE_MARKER}{}", id.0));
    }
}

pub(crate) fn transfer_prov_try_handle_to_honest(msg: &mut String, try_note: &Option<String>) {
    if let Some(id) = extract_prov_try_handle(try_note)
        && id.0 != 0
    {
        use std::fmt::Write;
        let _ = write!(msg, "{PROV_TRY_HANDLE_MARKER}{}", id.0);
    }
}

/// Loop-internal exact `false` and truthiness-derived falsy `done` flag sets (#147).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct LoopDoneFlags {
    /// Temps proven to hold exact `Lit::Bool(false)` inside the loop body
    /// (`const flag = false;` or `false`-invariant loop phis + pure copy aliases),
    /// seeded as `CloseVal::Bool(false)` when not locally written.
    pub(crate) exact_false: BTreeSet<String>,
    /// Temps proven falsy inside the loop body via `!done` loop-entry polarity
    /// (`const done = res.done;` + pure copy aliases), seeded as `CloseVal::FalsyUnknown`
    /// when not locally written (`!done` is `Bool(true)`, whereas `done === false` is `Unknown`).
    pub(crate) falsy: BTreeSet<String>,
}

/// Per-loop metadata recorded when folding an iterator loop into `SNode::ForOf`.
#[derive(Clone, Debug)]
pub(crate) struct ForOfFoldInfo {
    /// True when the folded loop is `for await..of`, false for sync `for..of` (#147).
    #[allow(
        dead_code,
        reason = "stored alongside per-loop metadata for async vs sync IteratorClose consumers"
    )]
    pub(crate) is_await: bool,
    /// SSA `ValueId` of the loop's matched `GetIterator` / `GetAsyncIterator` declaration.
    pub(crate) iter_val: Option<ValueId>,
    /// Transitive pure-copy iterator temp aliases belonging exclusively to this loop.
    pub(crate) iter_aliases: BTreeSet<String>,
    /// Loop-internal exact-`false` and falsy `done` temp aliases (#147).
    pub(crate) done_flags: LoopDoneFlags,
}

/// Per-site provenance resolution mode for a folded `Expr::YieldStar`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum YieldStarProvMode {
    /// Dynamic `.abc` `yield*`: seeded by `Op::GetIterator` / `Op::GetAsyncIterator`
    /// (`iter_val` + `iter_insts`) and consuming `internal_yields` internal `SuspendGenerator`s.
    FromIter {
        iter_val: Option<ValueId>,
        internal_yields: usize,
    },
    /// Hermes `v84`–`v96` `yield*`: uses `delegate[Symbol.iterator]()` (`0` `iter_insts`
    /// entries) and consumes `internal_yields` internal `Op::Yield` instructions.
    FromYieldsOnly {
        primary_yield_val: Option<ValueId>,
        internal_yields: usize,
    },
}

/// Cross-pass coroutine metadata threaded between generator/`yield*` folds,
/// `fold_loops`, `fold_finally`, and `SourceAnchor` cursor construction.
#[derive(Clone, Debug, Default)]
pub(crate) struct CoroFoldMeta {
    /// Pending `.return()` cleanup slices `<C>` keyed by synthetic marker ID.
    pub(crate) pending_ys_cleanups: BTreeMap<u32, Vec<SNode>>,
    /// Pre-folded `.return()` cleanup previews keyed by synthetic marker ID,
    /// populated once before `fold_seq_core` so `try_body_blocks_finally_synthesis`
    /// never calls back into `fold_seq_core` (`AGENTS.md` §3.1 zero mutual recursion).
    pub(in crate::folds) folded_ys_cleanup_previews: BTreeMap<u32, Vec<SNode>>,
    next_cleanup_id: u32,
    /// Per-site `YieldStar` provenance modes keyed by synthetic marker ID.
    pub(crate) ys_prov_by_id: BTreeMap<u32, YieldStarProvMode>,
    next_ys_prov_id: u32,
    /// Per-loop `ForOf` metadata keyed by synthetic marker ID (#147).
    pub(crate) for_of_by_id: BTreeMap<u32, ForOfFoldInfo>,
    next_for_of_id: u32,
    /// True only when the enclosing function is known NOT to be `FunctionKind::AsyncGenerator`
    /// (`async function*` awaits `return <expr>` before running `finally` or outer `catch`,
    /// forbidding unawaited-return `Try` coalescing and unwrapping; #147).
    pub(crate) allow_try_finally_lit_return: bool,
    /// Per-loop `ForOf` `GetIterator`/`GetAsyncIterator` `ValueId`s in Stage-C emission order.
    pub(crate) for_of_iter_vals: std::collections::VecDeque<Option<ValueId>>,
    /// True once `finalize_coro_provenance_in_emission_order` populated `for_of_iter_vals`.
    pub(crate) has_for_of_prov_queue: bool,
    /// Per-site `YieldStar` provenance modes in final Stage-C emission order.
    pub(crate) yield_star_modes: std::collections::VecDeque<YieldStarProvMode>,
    /// True when Hermes Legacy (`v84`–`v96`) generator folding ran on this function.
    pub(crate) hbc_legacy_gen_folded: bool,
    /// `ValueId`s of plain `Op::Yield` temps whose `.return()` guard folded in `hbc_legacy_gen`.
    pub(crate) hbc_folded_yield_resumes: BTreeSet<ValueId>,
    /// All surviving `Expr::Yield` `(Option<ValueId>, is_folded)` entries in Stage-C emission order.
    pub(crate) hbc_plain_yield_vals: std::collections::VecDeque<(Option<ValueId>, bool)>,
    /// All surviving `Stmt::Expr(Expr::Yield)` `Option<ValueId>` entries (`Some(vid)` when downgraded
    /// from `Stmt::Declare`, `None` when originally `Stmt::Expr`) in Stage-C emission order.
    pub(crate) hbc_expr_stmt_yield_vals: std::collections::VecDeque<Option<ValueId>>,
    /// Formal parameter names of the enclosing function (recorded for collision-free
    /// synthetic flag/temp minting during coroutine cleanup reconciliation; #147).
    pub(crate) param_names: BTreeSet<String>,
    /// Optional `O(1)` arena tracking `SNode::Try` fold transformations for `StaticProvTracker`.
    pub(crate) try_prov: Option<TryProvArena>,
}

impl CoroFoldMeta {
    /// Register a `.return()` cleanup slice `<C>` and return its marker `SNode`.
    pub(crate) fn register_ys_cleanup(&mut self, cleanup: Vec<SNode>) -> SNode {
        let id = self.next_cleanup_id;
        self.next_cleanup_id += 1;
        self.pending_ys_cleanups.insert(id, cleanup);
        SNode::Honest(format!("{YS_CLEANUP_MARKER_PREFIX}{id}"))
    }

    /// Parse a synthetic `.return()` cleanup marker `SNode`.
    pub(crate) fn parse_ys_cleanup_marker(node: &SNode) -> Option<u32> {
        let SNode::Honest(s) = node else {
            return None;
        };
        s.strip_prefix(YS_CLEANUP_MARKER_PREFIX)?
            .parse::<u32>()
            .ok()
    }

    /// Register a folded `YieldStar` provenance mode and return its marker `SNode`.
    pub(crate) fn register_ys_prov(&mut self, mode: YieldStarProvMode) -> SNode {
        let id = self.next_ys_prov_id;
        self.next_ys_prov_id += 1;
        self.ys_prov_by_id.insert(id, mode);
        SNode::Honest(format!("{YS_PROV_MARKER_PREFIX}{id}"))
    }

    /// Parse a synthetic `YieldStar` provenance marker `SNode`.
    pub(crate) fn parse_ys_prov_marker(node: &SNode) -> Option<u32> {
        let SNode::Honest(s) = node else {
            return None;
        };
        s.strip_prefix(YS_PROV_MARKER_PREFIX)?.parse::<u32>().ok()
    }

    /// Register per-loop `ForOf` metadata (without `done_flags`) and return its marker.
    #[cfg(test)]
    pub(crate) fn register_for_of(
        &mut self,
        iter_val: Option<ValueId>,
        iter_aliases: BTreeSet<String>,
    ) -> SNode {
        self.register_for_of_with_flags(false, iter_val, iter_aliases, LoopDoneFlags::default())
    }

    fn clear_transient_preview_state(&mut self) {
        self.pending_ys_cleanups.clear();
        self.folded_ys_cleanup_previews.clear();
        self.next_cleanup_id = 0;
        self.ys_prov_by_id.clear();
        self.next_ys_prov_id = 0;
        self.for_of_by_id.clear();
        self.next_for_of_id = 0;
        self.for_of_iter_vals.clear();
        self.has_for_of_prov_queue = false;
        self.yield_star_modes.clear();
        self.hbc_plain_yield_vals.clear();
        self.hbc_expr_stmt_yield_vals.clear();
    }

    /// Register per-loop `ForOf` metadata and return its synthetic body-head marker.
    pub(crate) fn register_for_of_with_flags(
        &mut self,
        is_await: bool,
        iter_val: Option<ValueId>,
        iter_aliases: BTreeSet<String>,
        done_flags: LoopDoneFlags,
    ) -> SNode {
        let id = self.next_for_of_id;
        self.next_for_of_id += 1;
        self.for_of_by_id.insert(
            id,
            ForOfFoldInfo {
                is_await,
                iter_val,
                iter_aliases,
                done_flags,
            },
        );
        SNode::Honest(format!("{FOR_OF_META_MARKER_PREFIX}{id}"))
    }

    /// Parse a synthetic `ForOf` metadata marker `SNode`.
    pub(crate) fn parse_for_of_marker(node: &SNode) -> Option<u32> {
        let SNode::Honest(s) = node else {
            return None;
        };
        s.strip_prefix(FOR_OF_META_MARKER_PREFIX)?
            .parse::<u32>()
            .ok()
    }
}

/// True when `node` is a diagnostic `SNode::Honest` comment (excluding all
/// synthetic internal cleanup/provenance markers so intermediate passes never
/// drop live markers).
#[inline]
pub(in crate::folds) fn is_non_marker_honest(node: &SNode) -> bool {
    matches!(
        node,
        SNode::Honest(s)
            if !s.starts_with(YS_CLEANUP_MARKER_PREFIX)
                && !s.starts_with(YS_PROV_MARKER_PREFIX)
                && !s.starts_with(FOR_OF_META_MARKER_PREFIX)
    )
}

/// True when `node` is either a diagnostic `SNode::Honest` comment or a
/// non-semantic provenance/scope-metadata marker (`__erek_ys_prov:*`,
/// `__erek_for_of_meta:*`) that structural comparisons (`finally` matching,
/// canonicalization) should ignore without dropping from the live AST.
#[inline]
pub(in crate::folds) fn is_ignorable_honest_or_prov_marker(node: &SNode) -> bool {
    matches!(
        node,
        SNode::Honest(s) if !s.starts_with(YS_CLEANUP_MARKER_PREFIX)
    )
}

/// Run every fold over a structured body.
pub fn fold(nodes: &mut Vec<SNode>, stats: &mut FoldStats) {
    fold_with_params(nodes, &[], stats);
}

/// Run every fold over a structured body with formal parameter names `params`.
pub(crate) fn fold_with_params(nodes: &mut Vec<SNode>, params: &[String], stats: &mut FoldStats) {
    let mut meta = CoroFoldMeta::default();
    fold_with_params_and_meta(nodes, params, stats, &mut meta);
}

/// Run every fold over a structured body with formal parameter names `params`
/// and shared coroutine metadata `meta`.
pub(crate) fn fold_with_params_and_meta(
    nodes: &mut Vec<SNode>,
    params: &[String],
    stats: &mut FoldStats,
    meta: &mut CoroFoldMeta,
) {
    meta.param_names.extend(params.iter().cloned());
    fold_seq_inner(nodes, stats, true, meta);
    fold_tagged_templates(nodes);
    fold_short_circuit_and_optional(nodes);
    fold_calls_and_leftmost_temps_with_params(nodes, params);
    literals::fold_inlined_tagged_templates(nodes);
    finalize_coro_provenance_in_emission_order(nodes, stats, meta);
}

fn scan_expr_coro_preorder(
    root: &Expr,
    prov_ids: &mut std::collections::VecDeque<u32>,
    top_yield_info: &mut Option<(Option<ValueId>, bool)>,
    meta: &mut CoroFoldMeta,
) {
    let mut stack = vec![root];
    while let Some(cur) = stack.pop() {
        match cur {
            Expr::YieldStar { .. } => {
                let default_mode = if meta.hbc_legacy_gen_folded {
                    YieldStarProvMode::FromYieldsOnly {
                        primary_yield_val: None,
                        internal_yields: 1,
                    }
                } else {
                    YieldStarProvMode::FromIter {
                        iter_val: None,
                        internal_yields: 1,
                    }
                };
                let mode = prov_ids
                    .pop_front()
                    .and_then(|id| meta.ys_prov_by_id.get(&id).copied())
                    .unwrap_or(default_mode);
                meta.yield_star_modes.push_back(mode);
            }
            Expr::Yield { .. } if meta.hbc_legacy_gen_folded => {
                let info = top_yield_info.take().unwrap_or((None, false));
                meta.hbc_plain_yield_vals.push_back(info);
            }
            _ => {}
        }
        match cur {
            Expr::Closure { .. } => {}
            Expr::Class { heritage, .. } => {
                if let Some(h) = heritage
                    && !matches!(h.as_ref(), Expr::Lit(Lit::Hole))
                {
                    stack.push(h);
                }
            }
            Expr::AsyncGeneratorResolve { value, .. } => {
                stack.push(value);
            }
            _ => {
                push_expr_children_rev(cur, &mut stack);
            }
        }
    }
}

/// Strip synthetic `__erek_ys_prov:*` markers, downgrade 0-use folded Hermes
/// `const r = yield v;` declarations to `Stmt::Expr(Expr::Yield)` AFTER
/// `fold_finally` has stripped duplicated `finally` copies, and populate
/// `meta.yield_star_modes`, `meta.hbc_plain_yield_vals`, and
/// `meta.hbc_expr_stmt_yield_vals` in exact Stage-C `Emitter` pre-order (#147).
pub(crate) fn finalize_coro_provenance_in_emission_order(
    nodes: &mut Vec<SNode>,
    stats: &mut FoldStats,
    meta: &mut CoroFoldMeta,
) {
    meta.for_of_iter_vals.clear();
    if !meta.hbc_legacy_gen_folded
        && meta.ys_prov_by_id.is_empty()
        && meta.yield_star_modes.is_empty()
        && meta.for_of_by_id.is_empty()
        && stats.for_of == 0
        && stats.for_await_of == 0
    {
        meta.has_for_of_prov_queue = false;
        return;
    }
    meta.has_for_of_prov_queue =
        !meta.for_of_by_id.is_empty() || stats.for_of > 0 || stats.for_await_of > 0;
    let mut uses: BTreeMap<ValueId, usize> = BTreeMap::new();
    if meta.hbc_legacy_gen_folded {
        count_temp_uses(nodes, &mut uses);
    }
    meta.yield_star_modes.clear();
    meta.hbc_plain_yield_vals.clear();
    meta.hbc_expr_stmt_yield_vals.clear();

    enum FinalizeTask {
        EnterSeq(Vec<SNode>),
        StartSeq,
        StepNode {
            node: SNode,
            prov_ids: std::collections::VecDeque<u32>,
        },
        ScanExprs(Vec<Expr>),
        FinishNode {
            shell: SNode,
            child_count: usize,
            scan_dowhile_cond: bool,
        },
        FinishSeq,
    }

    let mut tasks = vec![FinalizeTask::EnterSeq(std::mem::take(nodes))];
    let mut seq_marks: Vec<usize> = Vec::new();
    let mut done_seqs: Vec<Vec<SNode>> = Vec::new();
    let mut done_nodes: Vec<SNode> = Vec::new();

    while let Some(task) = tasks.pop() {
        match task {
            FinalizeTask::StartSeq => seq_marks.push(done_nodes.len()),
            FinalizeTask::ScanExprs(exprs) => {
                let mut empty_prov = std::collections::VecDeque::new();
                for e in &exprs {
                    let mut no_top = None;
                    scan_expr_coro_preorder(e, &mut empty_prov, &mut no_top, meta);
                }
            }
            FinalizeTask::EnterSeq(seq) => {
                let mut pending_pids: std::collections::VecDeque<u32> =
                    std::collections::VecDeque::new();
                let mut prov_by_idx: BTreeMap<usize, std::collections::VecDeque<u32>> =
                    BTreeMap::new();
                let mut clean_seq: Vec<SNode> = Vec::with_capacity(seq.len());
                for node in seq {
                    if let Some(pid) = CoroFoldMeta::parse_ys_prov_marker(&node) {
                        pending_pids.push_back(pid);
                        continue;
                    }
                    if !is_non_marker_honest(&node) && !pending_pids.is_empty() {
                        prov_by_idx.insert(clean_seq.len(), std::mem::take(&mut pending_pids));
                    }
                    clean_seq.push(node);
                }
                tasks.push(FinalizeTask::FinishSeq);
                for (idx, node) in clean_seq.into_iter().enumerate().rev() {
                    let prov_ids = prov_by_idx.remove(&idx).unwrap_or_default();
                    tasks.push(FinalizeTask::StepNode { node, prov_ids });
                }
                tasks.push(FinalizeTask::StartSeq);
            }
            FinalizeTask::StepNode {
                mut node,
                mut prov_ids,
            } => match &mut node {
                SNode::Stmts(leaves) => {
                    for leaf in leaves.iter_mut() {
                        let mut top_yield_info: Option<(Option<ValueId>, bool)> = None;
                        if meta.hbc_legacy_gen_folded {
                            enum YieldLeafAction {
                                Downgrade(ValueId),
                                KeepBound(ValueId),
                                KeepUnfolded(ValueId),
                                ExistingExprStmt,
                                Other,
                            }
                            let action = match &*leaf {
                                Leaf::Raw(Stmt::Declare {
                                    value: Expr::Yield { .. },
                                    value_id,
                                    ..
                                }) => {
                                    let vid = *value_id;
                                    if meta.hbc_folded_yield_resumes.contains(&vid) {
                                        if uses.get(&vid).copied().unwrap_or(0) == 0 {
                                            YieldLeafAction::Downgrade(vid)
                                        } else {
                                            YieldLeafAction::KeepBound(vid)
                                        }
                                    } else {
                                        YieldLeafAction::KeepUnfolded(vid)
                                    }
                                }
                                Leaf::Raw(Stmt::Expr(Expr::Yield { .. })) => {
                                    YieldLeafAction::ExistingExprStmt
                                }
                                _ => YieldLeafAction::Other,
                            };
                            match action {
                                YieldLeafAction::Downgrade(vid) => {
                                    let mut old =
                                        std::mem::replace(leaf, Leaf::Raw(Stmt::Unreachable));
                                    if let Leaf::Raw(Stmt::Declare {
                                        value: Expr::Yield { value },
                                        ..
                                    }) = &mut old
                                    {
                                        let inner = std::mem::replace(
                                            value,
                                            Box::new(Expr::Lit(Lit::Undefined)),
                                        );
                                        *leaf = Leaf::Raw(Stmt::Expr(Expr::Yield { value: inner }));
                                    }
                                    meta.hbc_expr_stmt_yield_vals.push_back(Some(vid));
                                    top_yield_info = Some((Some(vid), true));
                                }
                                YieldLeafAction::KeepBound(vid) => {
                                    stats.gen_driver_bound += 1;
                                    top_yield_info = Some((Some(vid), true));
                                }
                                YieldLeafAction::KeepUnfolded(vid) => {
                                    top_yield_info = Some((Some(vid), false));
                                }
                                YieldLeafAction::ExistingExprStmt => {
                                    meta.hbc_expr_stmt_yield_vals.push_back(None);
                                    top_yield_info = Some((None, false));
                                }
                                YieldLeafAction::Other => {}
                            }
                        }
                        for e in leaf_exprs(leaf) {
                            scan_expr_coro_preorder(e, &mut prov_ids, &mut top_yield_info, meta);
                        }
                    }
                    done_nodes.push(node);
                }
                SNode::If {
                    cond,
                    then,
                    otherwise,
                } => {
                    let mut no_top = None;
                    scan_expr_coro_preorder(cond, &mut prov_ids, &mut no_top, meta);
                    let t = std::mem::take(then);
                    let o = std::mem::take(otherwise);
                    tasks.push(FinalizeTask::FinishNode {
                        shell: node,
                        child_count: 2,
                        scan_dowhile_cond: false,
                    });
                    tasks.push(FinalizeTask::EnterSeq(o));
                    tasks.push(FinalizeTask::EnterSeq(t));
                }
                SNode::While { cond, body, .. } => {
                    if let Some(c) = cond.as_ref() {
                        let mut no_top = None;
                        scan_expr_coro_preorder(c, &mut prov_ids, &mut no_top, meta);
                    }
                    let b = std::mem::take(body);
                    tasks.push(FinalizeTask::FinishNode {
                        shell: node,
                        child_count: 1,
                        scan_dowhile_cond: false,
                    });
                    tasks.push(FinalizeTask::EnterSeq(b));
                }
                SNode::DoWhile { body, .. } => {
                    let b = std::mem::take(body);
                    tasks.push(FinalizeTask::FinishNode {
                        shell: node,
                        child_count: 1,
                        scan_dowhile_cond: true,
                    });
                    tasks.push(FinalizeTask::EnterSeq(b));
                }
                SNode::ForOf { iter, body, .. } => {
                    let mut for_of_iter_val: Option<ValueId> = None;
                    let mut bk = 0usize;
                    while bk < body.len() {
                        if let Some(fid) = CoroFoldMeta::parse_for_of_marker(&body[bk]) {
                            body.remove(bk);
                            if for_of_iter_val.is_none() {
                                for_of_iter_val =
                                    meta.for_of_by_id.get(&fid).and_then(|info| info.iter_val);
                            }
                            continue;
                        }
                        if is_non_marker_honest(&body[bk]) {
                            bk += 1;
                            continue;
                        }
                        break;
                    }
                    if meta.has_for_of_prov_queue {
                        meta.for_of_iter_vals.push_back(for_of_iter_val);
                    }
                    let mut no_top = None;
                    scan_expr_coro_preorder(iter, &mut prov_ids, &mut no_top, meta);
                    let b = std::mem::take(body);
                    tasks.push(FinalizeTask::FinishNode {
                        shell: node,
                        child_count: 1,
                        scan_dowhile_cond: false,
                    });
                    tasks.push(FinalizeTask::EnterSeq(b));
                }
                SNode::ForIn { obj, body, .. } => {
                    let mut no_top = None;
                    scan_expr_coro_preorder(obj, &mut prov_ids, &mut no_top, meta);
                    let b = std::mem::take(body);
                    tasks.push(FinalizeTask::FinishNode {
                        shell: node,
                        child_count: 1,
                        scan_dowhile_cond: false,
                    });
                    tasks.push(FinalizeTask::EnterSeq(b));
                }
                SNode::Block(body) | SNode::Labeled { body, .. } => {
                    let b = std::mem::take(body);
                    tasks.push(FinalizeTask::FinishNode {
                        shell: node,
                        child_count: 1,
                        scan_dowhile_cond: false,
                    });
                    tasks.push(FinalizeTask::EnterSeq(b));
                }
                SNode::Try {
                    body,
                    catches,
                    finally,
                    ..
                } => {
                    let b = std::mem::take(body);
                    let mut c_seqs: Vec<Vec<SNode>> = catches
                        .iter_mut()
                        .map(|c| std::mem::take(&mut c.body))
                        .collect();
                    let f_opt = finally.as_mut().map(std::mem::take);
                    let child_count = 1 + c_seqs.len() + usize::from(f_opt.is_some());
                    tasks.push(FinalizeTask::FinishNode {
                        shell: node,
                        child_count,
                        scan_dowhile_cond: false,
                    });
                    if let Some(fseq) = f_opt {
                        tasks.push(FinalizeTask::EnterSeq(fseq));
                    }
                    while let Some(cseq) = c_seqs.pop() {
                        tasks.push(FinalizeTask::EnterSeq(cseq));
                    }
                    tasks.push(FinalizeTask::EnterSeq(b));
                }
                SNode::Switch { disc, cases } => {
                    let mut no_top = None;
                    scan_expr_coro_preorder(disc, &mut prov_ids, &mut no_top, meta);
                    let mut case_pairs: Vec<(Vec<Expr>, Vec<SNode>)> = cases
                        .iter_mut()
                        .map(|c| (c.tests.clone(), std::mem::take(&mut c.body)))
                        .collect();
                    let child_count = case_pairs.len();
                    tasks.push(FinalizeTask::FinishNode {
                        shell: node,
                        child_count,
                        scan_dowhile_cond: false,
                    });
                    while let Some((tests, cseq)) = case_pairs.pop() {
                        tasks.push(FinalizeTask::EnterSeq(cseq));
                        if !tests.is_empty() {
                            tasks.push(FinalizeTask::ScanExprs(tests));
                        }
                    }
                }
                SNode::Break { .. } | SNode::Continue { .. } | SNode::Honest(_) => {
                    done_nodes.push(node);
                }
            },
            FinalizeTask::FinishNode {
                mut shell,
                child_count,
                scan_dowhile_cond,
            } => {
                if child_count > 0 {
                    let mut children = done_seqs.split_off(done_seqs.len() - child_count);
                    let mut it = children.drain(..);
                    match &mut shell {
                        SNode::If {
                            then, otherwise, ..
                        } => {
                            *then = it.next().unwrap_or_default();
                            *otherwise = it.next().unwrap_or_default();
                        }
                        SNode::Block(body)
                        | SNode::While { body, .. }
                        | SNode::DoWhile { body, .. }
                        | SNode::Labeled { body, .. }
                        | SNode::ForOf { body, .. }
                        | SNode::ForIn { body, .. } => {
                            *body = it.next().unwrap_or_default();
                        }
                        SNode::Try {
                            body,
                            catches,
                            finally,
                            ..
                        } => {
                            *body = it.next().unwrap_or_default();
                            for c in catches.iter_mut() {
                                c.body = it.next().unwrap_or_default();
                            }
                            if let Some(fin) = finally.as_mut() {
                                *fin = it.next().unwrap_or_default();
                            }
                        }
                        SNode::Switch { cases, .. } => {
                            for c in cases.iter_mut() {
                                c.body = it.next().unwrap_or_default();
                            }
                        }
                        _ => {}
                    }
                }
                if scan_dowhile_cond && let SNode::DoWhile { ref cond, .. } = shell {
                    let mut empty_prov = std::collections::VecDeque::new();
                    let mut no_top = None;
                    scan_expr_coro_preorder(cond, &mut empty_prov, &mut no_top, meta);
                }
                done_nodes.push(shell);
            }
            FinalizeTask::FinishSeq => {
                let mark = seq_marks.pop().unwrap_or(0);
                done_seqs.push(done_nodes.split_off(mark));
            }
        }
    }
    *nodes = done_seqs.pop().unwrap_or_default();
}

/// Run structural folds for `Dialect::StaticArkTS` without converting `if (x === c)`
/// chains into `switch` (preserving `ets2panda` smart-cast narrowing and nullish guards).
pub(crate) fn fold_with_params_for_static_with_prov(
    nodes: &mut Vec<SNode>,
    params: &[String],
    stats: &mut FoldStats,
    mut try_prov: Option<&mut TryProvArena>,
) {
    let mut meta = CoroFoldMeta {
        param_names: params.iter().cloned().collect(),
        try_prov: try_prov.as_deref_mut().map(std::mem::take),
        ..CoroFoldMeta::default()
    };
    fold_seq_inner(nodes, stats, false, &mut meta);
    if let (Some(dst), Some(updated)) = (try_prov.as_deref_mut(), meta.try_prov.take()) {
        *dst = updated;
    }
    fold_tagged_templates(nodes);
    fold_short_circuit_and_optional_with_prov(nodes, try_prov);
    fold_calls_and_leftmost_temps_with_params(nodes, params);
    literals::fold_inlined_tagged_templates(nodes);
}

/// Visit every `SNode::Stmts` leaf run in exact left-to-right DFS pre-order
/// (matching `scope_fold` Pass 1 and `Emitter`) using an explicit heap stack.
pub(crate) fn walk_stmts_runs_mut(nodes: &mut [SNode], mut f: impl FnMut(&mut Vec<Leaf>)) {
    let mut stack: Vec<&mut [SNode]> = vec![nodes];
    while let Some(slice) = stack.pop() {
        let Some((first, rest)) = slice.split_first_mut() else {
            continue;
        };
        if !rest.is_empty() {
            stack.push(rest);
        }
        match first {
            SNode::Stmts(leaves) => f(leaves),
            SNode::If {
                then, otherwise, ..
            } => {
                stack.push(otherwise);
                stack.push(then);
            }
            SNode::Block(body)
            | SNode::While { body, .. }
            | SNode::DoWhile { body, .. }
            | SNode::Labeled { body, .. }
            | SNode::ForOf { body, .. }
            | SNode::ForIn { body, .. } => stack.push(body),
            SNode::Try {
                body,
                catches,
                finally,
                ..
            } => {
                if let Some(fin) = finally {
                    stack.push(fin);
                }
                for c in catches.iter_mut().rev() {
                    stack.push(&mut c.body);
                }
                stack.push(body);
            }
            SNode::Switch { cases, .. } => {
                for c in cases.iter_mut().rev() {
                    stack.push(&mut c.body);
                }
            }
            SNode::Break { .. } | SNode::Continue { .. } | SNode::Honest(_) => {}
        }
    }
}

/// Apply `f` to every `Vec<SNode>` sequence in left-to-right depth-first
/// post-order (children before their enclosing sequence) without call-stack
/// recursion.
pub(crate) fn fold_snode_vecs_postorder(
    nodes: &mut Vec<SNode>,
    mut f: impl FnMut(&mut Vec<SNode>),
) {
    let _ = fold_snode_vecs_postorder_with_seq_id(nodes, |seq, _seq_id| f(seq));
}

/// Apply `f(seq, seq_id)` to every `Vec<SNode>` sequence in left-to-right
/// depth-first post-order (children before their enclosing sequence) without
/// call-stack recursion, passing each sequence's deterministic pre-mutation
/// preorder `seq_id: u32` matching [`control::compute_name_euler_spans`] in
/// `O(|AST|)` time and memory (`0` per-sequence path allocations; `#147`).
pub(crate) fn fold_snode_vecs_postorder_with_seq_id(
    nodes: &mut Vec<SNode>,
    mut f: impl FnMut(&mut Vec<SNode>, u32),
) -> u32 {
    enum PostTask {
        EnterSeq(Vec<SNode>),
        FinishNode { shell: SNode, child_count: usize },
        FinishSeq { len: usize, seq_id: u32 },
    }
    let mut next_seq_id: u32 = 0;
    let mut tasks = vec![PostTask::EnterSeq(std::mem::take(nodes))];
    let mut done_seqs: Vec<Vec<SNode>> = Vec::new();
    let mut done_nodes: Vec<SNode> = Vec::new();

    while let Some(task) = tasks.pop() {
        match task {
            PostTask::EnterSeq(mut seq) => {
                let seq_id = next_seq_id;
                next_seq_id = next_seq_id.saturating_add(1);
                let has_compound = seq.iter().any(|n| {
                    !matches!(
                        n,
                        SNode::Stmts(_)
                            | SNode::Break { .. }
                            | SNode::Continue { .. }
                            | SNode::Honest(_)
                    )
                });
                if !has_compound {
                    f(&mut seq, seq_id);
                    done_seqs.push(seq);
                    continue;
                }
                let seq_len = seq.len();
                let mut child_pushes: Vec<PostTask> = Vec::new();
                for mut n in seq.into_iter().rev() {
                    match &mut n {
                        SNode::Stmts(_)
                        | SNode::Break { .. }
                        | SNode::Continue { .. }
                        | SNode::Honest(_) => {
                            child_pushes.push(PostTask::FinishNode {
                                shell: n,
                                child_count: 0,
                            });
                        }
                        SNode::If {
                            then, otherwise, ..
                        } => {
                            let t = std::mem::take(then);
                            let o = std::mem::take(otherwise);
                            child_pushes.push(PostTask::FinishNode {
                                shell: n,
                                child_count: 2,
                            });
                            child_pushes.push(PostTask::EnterSeq(o));
                            child_pushes.push(PostTask::EnterSeq(t));
                        }
                        SNode::Block(body)
                        | SNode::While { body, .. }
                        | SNode::DoWhile { body, .. }
                        | SNode::Labeled { body, .. }
                        | SNode::ForOf { body, .. }
                        | SNode::ForIn { body, .. } => {
                            let b = std::mem::take(body);
                            child_pushes.push(PostTask::FinishNode {
                                shell: n,
                                child_count: 1,
                            });
                            child_pushes.push(PostTask::EnterSeq(b));
                        }
                        SNode::Try {
                            body,
                            catches,
                            finally,
                            ..
                        } => {
                            let b = std::mem::take(body);
                            let mut c_seqs: Vec<Vec<SNode>> = catches
                                .iter_mut()
                                .map(|c| std::mem::take(&mut c.body))
                                .collect();
                            let fin = finally.as_mut().map(std::mem::take);
                            let num_catches = c_seqs.len();
                            let child_count = 1 + num_catches + usize::from(fin.is_some());
                            child_pushes.push(PostTask::FinishNode {
                                shell: n,
                                child_count,
                            });
                            if let Some(fseq) = fin {
                                child_pushes.push(PostTask::EnterSeq(fseq));
                            }
                            while let Some(cseq) = c_seqs.pop() {
                                child_pushes.push(PostTask::EnterSeq(cseq));
                            }
                            child_pushes.push(PostTask::EnterSeq(b));
                        }
                        SNode::Switch { cases, .. } => {
                            let mut c_seqs: Vec<Vec<SNode>> = cases
                                .iter_mut()
                                .map(|c| std::mem::take(&mut c.body))
                                .collect();
                            let child_count = c_seqs.len();
                            child_pushes.push(PostTask::FinishNode {
                                shell: n,
                                child_count,
                            });
                            while let Some(cseq) = c_seqs.pop() {
                                child_pushes.push(PostTask::EnterSeq(cseq));
                            }
                        }
                    }
                }
                tasks.push(PostTask::FinishSeq {
                    len: seq_len,
                    seq_id,
                });
                tasks.extend(child_pushes);
            }
            PostTask::FinishNode {
                mut shell,
                child_count,
            } => {
                if child_count > 0 {
                    let mut children = done_seqs.split_off(done_seqs.len() - child_count);
                    let mut it = children.drain(..);
                    match &mut shell {
                        SNode::If {
                            then, otherwise, ..
                        } => {
                            *then = it.next().unwrap_or_default();
                            *otherwise = it.next().unwrap_or_default();
                        }
                        SNode::Block(body)
                        | SNode::While { body, .. }
                        | SNode::DoWhile { body, .. }
                        | SNode::Labeled { body, .. }
                        | SNode::ForOf { body, .. }
                        | SNode::ForIn { body, .. } => {
                            *body = it.next().unwrap_or_default();
                        }
                        SNode::Try {
                            body,
                            catches,
                            finally,
                            ..
                        } => {
                            *body = it.next().unwrap_or_default();
                            for c in catches.iter_mut() {
                                c.body = it.next().unwrap_or_default();
                            }
                            if let Some(fin) = finally.as_mut() {
                                *fin = it.next().unwrap_or_default();
                            }
                        }
                        SNode::Switch { cases, .. } => {
                            for c in cases.iter_mut() {
                                c.body = it.next().unwrap_or_default();
                            }
                        }
                        _ => {}
                    }
                }
                done_nodes.push(shell);
            }
            PostTask::FinishSeq { len, seq_id } => {
                let mut seq = done_nodes.split_off(done_nodes.len() - len);
                f(&mut seq, seq_id);
                done_seqs.push(seq);
            }
        }
    }
    *nodes = done_seqs.pop().unwrap_or_default();
    next_seq_id
}

fn fold_all_rest_destructure(
    nodes: &mut [SNode],
    escaped: &BTreeSet<String>,
    stats: &mut FoldStats,
) {
    walk_stmts_runs_mut(nodes, |leaves| {
        literals::fold_rest_destructure_with_escaped(leaves, escaped, stats);
    });
}

fn fold_seq_inner(
    nodes: &mut Vec<SNode>,
    stats: &mut FoldStats,
    enable_switch_fold: bool,
    meta: &mut CoroFoldMeta,
) {
    let escaped = crate::emit::escaped_temps(nodes);
    fold_all_rest_destructure(nodes, &escaped, stats);
    let mut use_counts = BTreeMap::new();
    count_temp_uses(nodes, &mut use_counts);
    fold_seq_with_uses(
        nodes,
        Some(&use_counts),
        &escaped,
        stats,
        enable_switch_fold,
        meta,
    );
}

fn fold_seq_core(
    nodes: &mut Vec<SNode>,
    global_uses: Option<&BTreeMap<ValueId, usize>>,
    escaped: &BTreeSet<String>,
    stats: &mut FoldStats,
    enable_switch_fold: bool,
    meta: &mut CoroFoldMeta,
) {
    walk_stmts_runs_mut(nodes, |leaves| {
        literals::fold_leaves_with_uses(leaves, global_uses, escaped, stats);
    });
    let allow_unawaited_return = meta.allow_try_finally_lit_return;
    let mut try_prov = meta.try_prov.take();
    coalesce_split_trys_tree_with_opts(nodes, allow_unawaited_return, try_prov.as_mut());
    let name_spans = compute_name_euler_spans(nodes);
    let visited_seqs = fold_snode_vecs_postorder_with_seq_id(nodes, |seq, seq_id| {
        dissolve_rethrow_trys(seq, try_prov.as_mut());
        normalize_trys_in_seq_with_opts(seq, allow_unawaited_return, try_prov.as_mut());
        sweep_dead_loop_exit_throws(seq, stats);
        fold_loops_with_meta(seq, stats, meta);
        fold_single_pass_for_ins(seq, stats);
        if enable_switch_fold {
            fold_switches(seq, stats);
        }
        let esc_ctx = FinallyEscapeCtx {
            escaped: Some(escaped),
            name_spans: Some(SeqNameSpanCtx {
                spans: &name_spans,
                seq_id,
            }),
            coro_meta: Some(meta),
        };
        fold_finally_with_ctx(seq, esc_ctx, stats, try_prov.as_mut());
    });
    meta.try_prov = try_prov;
    debug_assert_eq!(visited_seqs as usize, name_spans.seq_count());
}

fn fold_single_ys_cleanup_seq(
    cleanup: &mut Vec<SNode>,
    enable_switch_fold: bool,
    meta: &mut CoroFoldMeta,
) {
    let clean_esc = crate::emit::escaped_temps(cleanup);
    let mut clean_stats = FoldStats::default();
    fold_all_rest_destructure(cleanup, &clean_esc, &mut clean_stats);
    let mut clean_uses = BTreeMap::new();
    count_temp_uses(cleanup, &mut clean_uses);
    fold_seq_core(
        cleanup,
        Some(&clean_uses),
        &clean_esc,
        &mut clean_stats,
        enable_switch_fold,
        meta,
    );
}

fn fold_seq_with_uses(
    nodes: &mut Vec<SNode>,
    global_uses: Option<&BTreeMap<ValueId, usize>>,
    escaped: &BTreeSet<String>,
    stats: &mut FoldStats,
    enable_switch_fold: bool,
    meta: &mut CoroFoldMeta,
) {
    meta.folded_ys_cleanup_previews.clear();
    if !meta.pending_ys_cleanups.is_empty() {
        let mut scratch_meta = CoroFoldMeta {
            allow_try_finally_lit_return: meta.allow_try_finally_lit_return,
            hbc_legacy_gen_folded: meta.hbc_legacy_gen_folded,
            hbc_folded_yield_resumes: meta.hbc_folded_yield_resumes.clone(),
            param_names: meta.param_names.clone(),
            ..CoroFoldMeta::default()
        };
        let mut previews: BTreeMap<u32, Vec<SNode>> = BTreeMap::new();
        for (&cid, raw_cleanup) in &meta.pending_ys_cleanups {
            let mut preview = raw_cleanup.clone();
            scratch_meta.clear_transient_preview_state();
            fold_single_ys_cleanup_seq(&mut preview, enable_switch_fold, &mut scratch_meta);
            previews.insert(cid, preview);
        }
        meta.folded_ys_cleanup_previews = previews;
    }
    fold_seq_core(nodes, global_uses, escaped, stats, enable_switch_fold, meta);
    meta.folded_ys_cleanup_previews.clear();
    if !meta.pending_ys_cleanups.is_empty() {
        let mut pending_cleanups = std::mem::take(&mut meta.pending_ys_cleanups);
        for cleanup in pending_cleanups.values_mut() {
            fold_single_ys_cleanup_seq(cleanup, enable_switch_fold, meta);
        }
        for (cid, cseq) in std::mem::take(&mut meta.pending_ys_cleanups) {
            pending_cleanups.insert(cid, cseq);
        }
        meta.pending_ys_cleanups = pending_cleanups;
        reconcile_ys_return_cleanups(nodes, meta);
    }
}

/// Dissolve `try { X } catch (e) { throw e; }` wrappers — a semantic
/// no-op es2abc emits around protected entry sequences (probe-verified;
/// the handler is a bare rethrow).
pub(in crate::folds) fn dissolve_rethrow_trys(
    nodes: &mut Vec<SNode>,
    _try_prov: Option<&mut TryProvArena>,
) {
    let mut i = 0;
    while i < nodes.len() {
        let dissolve = match &nodes[i] {
            SNode::Try {
                body,
                catches,
                finally: None,
                ..
            } => {
                !body.is_empty()
                    && !catches.is_empty()
                    && catches.iter().all(|c| {
                        let binding = c.binding.clone().unwrap_or_default();
                        let mut saw_rethrow = false;
                        c.body.iter().all(|n| match n {
                            SNode::Honest(_) => true,
                            SNode::Stmts(leaves) => leaves.iter().all(|l| match l {
                                Leaf::Raw(Stmt::Throw(e))
                                    if temp_name(e) == Some(binding.as_str()) =>
                                {
                                    saw_rethrow = true;
                                    true
                                }
                                Leaf::Raw(Stmt::Unreachable | Stmt::CatchBind { .. }) => true,
                                Leaf::Raw(Stmt::Elided { op, .. })
                                    if *op == "SetGeneratorState" =>
                                {
                                    true
                                }
                                _ => false,
                            }),
                            _ => false,
                        }) && saw_rethrow
                    })
            }
            _ => false,
        };
        if dissolve {
            let mut removed = nodes.remove(i);
            let SNode::Try { body, note, .. } = &mut removed else {
                continue;
            };
            let mut msg = "rethrow-only try/catch dissolved (semantic no-op)".to_string();
            transfer_prov_try_handle_to_honest(&mut msg, note);
            let mut replacement: Vec<SNode> = vec![SNode::Honest(msg)];
            replacement.extend(std::mem::take(body));
            nodes.splice(i..i, replacement);
            i += 1;
        } else {
            i += 1;
        }
    }
}

// ── Shared matching helpers ──────────────────────────────────────────

/// The name a plain value-reference expression refers to (a Stage-A
/// temp, or an identifier — catch bindings print as [`Expr::Ident`]).
pub(in crate::folds) fn temp_name(e: &Expr) -> Option<&str> {
    match e {
        Expr::Temp { name, .. } | Expr::Ident(name) => Some(name),
        _ => None,
    }
}

/// Strict Stage-A SSA temp name (`Expr::Temp` only, rejecting `Expr::Ident`, #147).
#[inline]
pub(in crate::folds) fn pure_temp_name(e: &Expr) -> Option<&str> {
    match e {
        Expr::Temp { name, .. } => Some(name.as_str()),
        _ => None,
    }
}

/// The temp VALUE id an expression refers to.
pub(in crate::folds) fn temp_value(e: &Expr) -> Option<erek_ir::ValueId> {
    match e {
        Expr::Temp { value, .. } => Some(*value),
        _ => None,
    }
}

/// Whether the expression mentions a temp with SSA value `vid` (iterative).
pub(in crate::folds) fn expr_uses_value(e: &Expr, vid: erek_ir::ValueId) -> bool {
    let mut stack = vec![e];
    while let Some(cur) = stack.pop() {
        if temp_value(cur) == Some(vid) {
            return true;
        }
        push_expr_children(cur, &mut stack);
    }
    false
}

/// Whether any leaf in the list mentions a temp named `name`.
pub(in crate::folds) fn leaves_use_name(leaves: &[Leaf], name: &str) -> bool {
    leaves.iter().any(|l| leaf_uses_name(l, name))
}

pub(in crate::folds) fn leaf_uses_name(l: &Leaf, name: &str) -> bool {
    match l {
        Leaf::Raw(s) => stmt_uses_name(s, name),
        Leaf::Destructure { obj, .. } => expr_uses_name(obj, name),
        Leaf::ObjDestructure { obj, keys, .. } => {
            keys.iter().any(|(_, t)| t == name) || expr_uses_name(obj, name)
        }
        Leaf::Decl { value, .. } => value.as_ref().is_some_and(|v| expr_uses_name(v, name)),
        Leaf::Assign { value, target } => target == name || expr_uses_name(value, name),
    }
}

pub(in crate::folds) fn stmt_uses_name(s: &Stmt, name: &str) -> bool {
    match s {
        Stmt::Declare { value, name: n, .. } => n == name || expr_uses_name(value, name),
        Stmt::PhiDecl { name: n, .. } => n == name,
        Stmt::PhiAssign { target, value, .. } => target == name || expr_uses_name(value, name),
        Stmt::Expr(e) | Stmt::Throw(e) | Stmt::ThrowIfNotObject { value: e, .. } => {
            expr_uses_name(e, name)
        }
        Stmt::Return(Some(e)) => expr_uses_name(e, name),
        Stmt::StoreProp { object, value, .. } => {
            expr_uses_name(object, name) || expr_uses_name(value, name)
        }
        Stmt::StoreIndex {
            object,
            index,
            value,
            ..
        } => {
            expr_uses_name(object, name)
                || expr_uses_name(index, name)
                || expr_uses_name(value, name)
        }
        Stmt::StoreDyn {
            object, key, value, ..
        } => {
            expr_uses_name(object, name) || expr_uses_name(key, name) || expr_uses_name(value, name)
        }
        Stmt::DefineMethod { object, func, .. } => {
            expr_uses_name(object, name) || expr_uses_name(func, name)
        }
        Stmt::StorePrivate { object, value, .. } => {
            expr_uses_name(object, name) || expr_uses_name(value, name)
        }
        Stmt::StoreSuper { key, value, .. } => {
            key.as_ref().is_some_and(|k| expr_uses_name(k, name)) || expr_uses_name(value, name)
        }
        Stmt::LexStore { value, name: n, .. } => n == name || expr_uses_name(value, name),
        Stmt::GlobalStore { value, .. } | Stmt::ModuleStore { value, .. } => {
            expr_uses_name(value, name)
        }
        Stmt::CondBranch { cond, .. } => expr_uses_name(cond, name),
        Stmt::Switch { disc, cases, .. } => {
            expr_uses_name(disc, name) || cases.iter().any(|(e, _)| expr_uses_name(e, name))
        }
        _ => false,
    }
}

/// Whether an expression mentions a temp/ident with `name` (iterative).
pub(in crate::folds) fn expr_uses_name(e: &Expr, name: &str) -> bool {
    let mut stack = vec![e];
    while let Some(cur) = stack.pop() {
        match cur {
            Expr::Temp { name: n, .. } | Expr::Ident(n) | Expr::SelfFunction(n) if n == name => {
                return true;
            }
            Expr::GlobalThis if name == "globalThis" => return true,
            _ => push_expr_children(cur, &mut stack),
        }
    }
    false
}

/// Push all direct child expressions of `e` onto `out` in left-to-right source
/// order without allocating when `out` has capacity.
pub fn push_expr_children<'a>(e: &'a Expr, out: &mut Vec<&'a Expr>) {
    match e {
        Expr::PropName { object, .. } => out.push(object),
        Expr::PropIndex { object, index } => {
            out.push(object);
            out.push(index);
        }
        Expr::PropDyn { object, key } => {
            out.push(object);
            out.push(key);
        }
        Expr::PrivateLoad { object, .. } | Expr::PrivateTest { object, .. } => out.push(object),
        Expr::SuperProp { key: Some(k), .. } => out.push(k),
        Expr::Call {
            callee, this, args, ..
        } => {
            out.push(callee);
            if let Some(t) = this {
                out.push(t);
            }
            out.extend(args.iter());
        }
        Expr::TaggedTemplate { tag, exprs, .. } => {
            out.push(tag);
            out.extend(exprs.iter());
        }
        Expr::DynamicImport { specifier } => out.push(specifier),
        Expr::Unary { operand, .. } => out.push(operand),
        Expr::Delete { target } => out.push(target),
        Expr::Binary { left, right, .. } | Expr::Compare { left, right, .. } => {
            out.push(left);
            out.push(right);
        }
        Expr::Yield { value } | Expr::YieldStar { value } | Expr::Await { value, .. } => {
            out.push(value)
        }
        Expr::IterResultObj { value, done } => {
            out.push(value);
            out.push(done);
        }
        Expr::Iter { obj, .. } => out.push(obj),
        Expr::CreateGenerator { func } => out.push(func),
        Expr::GeneratorDriver { genobj, .. } => out.push(genobj),
        Expr::AsyncDriver { value, .. } => out.push(value),
        Expr::AsyncGeneratorResolve {
            genobj,
            value,
            done,
        } => {
            out.push(genobj);
            out.push(value);
            out.push(done);
        }
        Expr::CopyDataProps { dst, src } => {
            out.push(dst);
            out.push(src);
        }
        Expr::SetObjectWithProto { obj, proto } => {
            out.push(obj);
            out.push(proto);
        }
        Expr::ArraySpread { dst, index, src } => {
            out.push(dst);
            out.push(index);
            out.push(src);
        }
        Expr::RestObject { obj, excluded } => {
            out.push(obj);
            out.extend(excluded.iter());
        }
        Expr::DefineGetterSetter {
            obj,
            key,
            getter,
            setter,
        } => {
            out.push(obj);
            out.push(key);
            out.push(getter);
            out.push(setter);
        }
        Expr::Closure { captures, .. } => out.extend(captures.iter().map(|(_, v)| v)),
        Expr::Class {
            heritage: Some(h), ..
        } => out.push(h),
        Expr::ObjectBuild { entries } => {
            for e in entries {
                match e {
                    ObjEntry::KeyValue(_, v) => out.push(v),
                    ObjEntry::Computed(k, v) => {
                        out.push(k);
                        out.push(v);
                    }
                    ObjEntry::Spread(s) | ObjEntry::Proto(s) => out.push(s),
                    ObjEntry::Method(_, f) => out.push(f),
                    ObjEntry::Getter(k, f) | ObjEntry::Setter(k, f) => {
                        if let crate::expr::ObjKey::Computed(c) = k {
                            out.push(c);
                        }
                        out.push(f);
                    }
                }
            }
        }
        Expr::ArrayBuild { elements } => {
            for e in elements {
                match e {
                    ArrayElem::Item(i) | ArrayElem::Spread(i) => out.push(i),
                }
            }
        }
        Expr::Fallback { operands, .. } => out.extend(operands.iter()),
        Expr::Logical { left, right, .. } => {
            out.push(left);
            out.push(right);
        }
        Expr::Conditional {
            cond,
            then_expr,
            else_expr,
        } => {
            out.push(cond);
            out.push(then_expr);
            out.push(else_expr);
        }
        Expr::OptionalChain { base, steps } => {
            out.push(base);
            for st in steps {
                match st {
                    crate::expr::OptionalStep::PropName { .. } => {}
                    crate::expr::OptionalStep::PropDyn { key, .. } => out.push(key),
                    crate::expr::OptionalStep::Call { args, .. } => out.extend(args.iter()),
                }
            }
        }
        Expr::TypeAs { expr: inner, .. }
        | Expr::NonNull { expr: inner }
        | Expr::StaticNewArray { len: inner, .. }
        | Expr::EtsAsync { arg: inner, .. } => out.push(inner),
        _ => {}
    }
}

/// Push all direct child expressions of `e` onto `out` in exact reverse order
/// of [`push_expr_children`] / [`expr_children`] (without allocating when `out`
/// has capacity), so LIFO `Vec<&Expr>` workstacks pop children in left-to-right
/// pre-order.
#[inline]
pub fn push_expr_children_rev<'a>(e: &'a Expr, out: &mut Vec<&'a Expr>) {
    let start = out.len();
    push_expr_children(e, out);
    out[start..].reverse();
}

/// All direct child expressions (for the name walker and syntax-sugar passes).
pub fn expr_children(e: &Expr) -> Vec<&Expr> {
    let mut out: Vec<&Expr> = Vec::new();
    push_expr_children(e, &mut out);
    out
}

/// Strip `istrue`/`isfalse`/`!` wrappers from a condition; returns the
/// core expression (parity irrelevant for the fold patterns here).
pub(in crate::folds) fn strip_cond(mut e: &Expr) -> &Expr {
    loop {
        match e {
            Expr::Unary {
                op:
                    erek_ir::op::UnOp::IsTrue
                    | erek_ir::op::UnOp::IsFalse
                    | erek_ir::op::UnOp::JumpNez
                    | erek_ir::op::UnOp::JumpEqz
                    | erek_ir::op::UnOp::LogicalNot,
                operand,
            } => e = operand,
            _ => return e,
        }
    }
}

/// Mutable references to all direct child expressions of `e` (for iterative AST
/// rewrites).
pub fn expr_children_mut(e: &mut Expr) -> Vec<&mut Expr> {
    let mut out: Vec<&mut Expr> = Vec::new();
    match e {
        Expr::PropName { object, .. } => out.push(object),
        Expr::PropIndex { object, index } => {
            out.push(object);
            out.push(index);
        }
        Expr::PropDyn { object, key } => {
            out.push(object);
            out.push(key);
        }
        Expr::PrivateLoad { object, .. } | Expr::PrivateTest { object, .. } => out.push(object),
        Expr::SuperProp { key: Some(k), .. } => out.push(k),
        Expr::Call {
            callee, this, args, ..
        } => {
            out.push(callee);
            if let Some(t) = this {
                out.push(t);
            }
            out.extend(args.iter_mut());
        }
        Expr::TaggedTemplate { tag, exprs, .. } => {
            out.push(tag);
            out.extend(exprs.iter_mut());
        }
        Expr::DynamicImport { specifier } => out.push(specifier),
        Expr::Unary { operand, .. } => out.push(operand),
        Expr::Delete { target } => out.push(target),
        Expr::Binary { left, right, .. } | Expr::Compare { left, right, .. } => {
            out.push(left);
            out.push(right);
        }
        Expr::Yield { value } | Expr::YieldStar { value } | Expr::Await { value, .. } => {
            out.push(value)
        }
        Expr::IterResultObj { value, done } => {
            out.push(value);
            out.push(done);
        }
        Expr::Iter { obj, .. } => out.push(obj),
        Expr::CreateGenerator { func } => out.push(func),
        Expr::GeneratorDriver { genobj, .. } => out.push(genobj),
        Expr::AsyncDriver { value, .. } => out.push(value),
        Expr::AsyncGeneratorResolve {
            genobj,
            value,
            done,
        } => {
            out.push(genobj);
            out.push(value);
            out.push(done);
        }
        Expr::CopyDataProps { dst, src } => {
            out.push(dst);
            out.push(src);
        }
        Expr::SetObjectWithProto { obj, proto } => {
            out.push(obj);
            out.push(proto);
        }
        Expr::ArraySpread { dst, index, src } => {
            out.push(dst);
            out.push(index);
            out.push(src);
        }
        Expr::RestObject { obj, excluded } => {
            out.push(obj);
            out.extend(excluded.iter_mut());
        }
        Expr::DefineGetterSetter {
            obj,
            key,
            getter,
            setter,
        } => {
            out.push(obj);
            out.push(key);
            out.push(getter);
            out.push(setter);
        }
        Expr::Closure { captures, .. } => out.extend(captures.iter_mut().map(|(_, v)| v)),
        Expr::Class {
            heritage: Some(h), ..
        } => out.push(h),
        Expr::ObjectBuild { entries } => {
            for e in entries {
                match e {
                    ObjEntry::KeyValue(_, v) => out.push(v),
                    ObjEntry::Computed(k, v) => {
                        out.push(k);
                        out.push(v);
                    }
                    ObjEntry::Spread(s) | ObjEntry::Proto(s) => out.push(s),
                    ObjEntry::Method(_, f) => out.push(f),
                    ObjEntry::Getter(k, f) | ObjEntry::Setter(k, f) => {
                        if let crate::expr::ObjKey::Computed(c) = k {
                            out.push(c);
                        }
                        out.push(f);
                    }
                }
            }
        }
        Expr::ArrayBuild { elements } => {
            for e in elements {
                match e {
                    ArrayElem::Item(i) | ArrayElem::Spread(i) => out.push(i),
                }
            }
        }
        Expr::Fallback { operands, .. } => out.extend(operands.iter_mut()),
        Expr::Logical { left, right, .. } => {
            out.push(left);
            out.push(right);
        }
        Expr::Conditional {
            cond,
            then_expr,
            else_expr,
        } => {
            out.push(cond);
            out.push(then_expr);
            out.push(else_expr);
        }
        Expr::OptionalChain { base, steps } => {
            out.push(base);
            for st in steps {
                match st {
                    crate::expr::OptionalStep::PropName { .. } => {}
                    crate::expr::OptionalStep::PropDyn { key, .. } => out.push(key),
                    crate::expr::OptionalStep::Call { args, .. } => out.extend(args.iter_mut()),
                }
            }
        }
        Expr::TypeAs { expr: inner, .. }
        | Expr::NonNull { expr: inner }
        | Expr::StaticNewArray { len: inner, .. }
        | Expr::EtsAsync { arg: inner, .. } => out.push(inner),
        _ => {}
    }
    out
}

/// Walk every leaf of a structured tree in pre-order (iterative).
pub(in crate::folds) fn walk_leaves(nodes: &[SNode], f: &mut impl FnMut(&Leaf)) {
    let mut stack: Vec<&[SNode]> = vec![nodes];
    while let Some(slice) = stack.pop() {
        if slice.is_empty() {
            continue;
        }
        let n = &slice[0];
        let rest = &slice[1..];
        if !rest.is_empty() {
            stack.push(rest);
        }
        match n {
            SNode::Stmts(run) => run.iter().for_each(&mut *f),
            SNode::If {
                then, otherwise, ..
            } => {
                stack.push(otherwise);
                stack.push(then);
            }
            SNode::Block(body)
            | SNode::While { body, .. }
            | SNode::DoWhile { body, .. }
            | SNode::Labeled { body, .. }
            | SNode::ForOf { body, .. }
            | SNode::ForIn { body, .. } => stack.push(body),
            SNode::Try {
                body,
                catches,
                finally,
                ..
            } => {
                if let Some(fin) = finally {
                    stack.push(fin);
                }
                for c in catches.iter().rev() {
                    stack.push(&c.body);
                }
                stack.push(body);
            }
            SNode::Switch { cases, .. } => {
                for c in cases.iter().rev() {
                    stack.push(&c.body);
                }
            }
            SNode::Break { .. } | SNode::Continue { .. } | SNode::Honest(_) => {}
        }
    }
}

/// Does any expression in the tree reference the given temp value? (iterative)
pub(in crate::folds) fn nodes_use_temp(nodes: &[SNode], id: ValueId) -> bool {
    let mut stack: Vec<&[SNode]> = vec![nodes];
    while let Some(slice) = stack.pop() {
        for n in slice {
            match n {
                SNode::Stmts(run) => {
                    if run
                        .iter()
                        .any(|l| leaf_exprs(l).iter().any(|e| expr_uses_value(e, id)))
                    {
                        return true;
                    }
                }
                SNode::If {
                    cond,
                    then,
                    otherwise,
                } => {
                    if expr_uses_value(cond, id) {
                        return true;
                    }
                    stack.push(otherwise);
                    stack.push(then);
                }
                SNode::While { cond, body, .. } => {
                    if cond.as_ref().is_some_and(|c| expr_uses_value(c, id)) {
                        return true;
                    }
                    stack.push(body);
                }
                SNode::DoWhile { body, cond, .. } => {
                    if expr_uses_value(cond, id) {
                        return true;
                    }
                    stack.push(body);
                }
                SNode::Labeled { body, .. } | SNode::Block(body) => stack.push(body),
                SNode::ForOf { iter, body, .. } => {
                    if expr_uses_value(iter, id) {
                        return true;
                    }
                    stack.push(body);
                }
                SNode::ForIn { obj, body, .. } => {
                    if expr_uses_value(obj, id) {
                        return true;
                    }
                    stack.push(body);
                }
                SNode::Try {
                    body,
                    catches,
                    finally,
                    ..
                } => {
                    if let Some(fin) = finally {
                        stack.push(fin);
                    }
                    for c in catches.iter().rev() {
                        stack.push(&c.body);
                    }
                    stack.push(body);
                }
                SNode::Switch { disc, cases } => {
                    if expr_uses_value(disc, id) {
                        return true;
                    }
                    for c in cases.iter().rev() {
                        if c.tests.iter().any(|t| expr_uses_value(t, id)) {
                            return true;
                        }
                        stack.push(&c.body);
                    }
                }
                SNode::Break { .. } | SNode::Continue { .. } | SNode::Honest(_) => {}
            }
        }
    }
    false
}

/// Count temp references over the whole `SNode` tree, including all control
/// header expressions (`If.cond`, `While.cond`, `DoWhile.cond`, `ForOf.iter`,
/// `ForIn.obj`, `Switch.disc`, `SwitchCase.tests`), `Try.{body, catches, finally}`,
/// and `Leaf` expressions (`#87.1`, iterative with zero recursion).
pub(crate) fn count_temp_uses(nodes: &[SNode], uses: &mut BTreeMap<ValueId, usize>) {
    fn count_expr<'a>(
        root: &'a Expr,
        estack: &mut Vec<&'a Expr>,
        uses: &mut BTreeMap<ValueId, usize>,
    ) {
        estack.push(root);
        while let Some(e) = estack.pop() {
            if let Expr::Temp { value, .. } = e {
                *uses.entry(*value).or_insert(0) += 1;
            }
            push_expr_children(e, estack);
        }
    }
    let mut estack: Vec<&Expr> = Vec::new();
    let mut nstack: Vec<&[SNode]> = vec![nodes];
    while let Some(slice) = nstack.pop() {
        for n in slice {
            match n {
                SNode::Stmts(leaves) => {
                    for l in leaves {
                        for e in leaf_exprs(l) {
                            count_expr(e, &mut estack, uses);
                        }
                    }
                }
                SNode::If {
                    cond,
                    then,
                    otherwise,
                } => {
                    count_expr(cond, &mut estack, uses);
                    nstack.push(otherwise);
                    nstack.push(then);
                }
                SNode::While { cond, body, .. } => {
                    if let Some(c) = cond {
                        count_expr(c, &mut estack, uses);
                    }
                    nstack.push(body);
                }
                SNode::DoWhile { body, cond, .. } => {
                    count_expr(cond, &mut estack, uses);
                    nstack.push(body);
                }
                SNode::ForOf { iter, body, .. } => {
                    count_expr(iter, &mut estack, uses);
                    nstack.push(body);
                }
                SNode::ForIn { obj, body, .. } => {
                    count_expr(obj, &mut estack, uses);
                    nstack.push(body);
                }
                SNode::Labeled { body, .. } | SNode::Block(body) => nstack.push(body),
                SNode::Try {
                    body,
                    catches,
                    finally,
                    ..
                } => {
                    if let Some(fin) = finally {
                        nstack.push(fin);
                    }
                    for c in catches {
                        nstack.push(&c.body);
                    }
                    nstack.push(body);
                }
                SNode::Switch { disc, cases } => {
                    count_expr(disc, &mut estack, uses);
                    for c in cases {
                        for t in &c.tests {
                            count_expr(t, &mut estack, uses);
                        }
                        nstack.push(&c.body);
                    }
                }
                SNode::Break { .. } | SNode::Continue { .. } | SNode::Honest(_) => {}
            }
        }
    }
}

/// Remove `Declare` leaves whose SSA value is in `dead` (callers prove
/// zero remaining uses first).
pub(crate) fn sweep_dead_decls(nodes: &mut [SNode], dead: &BTreeSet<ValueId>) {
    walk_stmts_runs_mut(nodes, |run| {
        run.retain(|l| {
            !matches!(
                l,
                Leaf::Raw(Stmt::Declare { value_id, .. }) if dead.contains(value_id)
            )
        });
    });
}

/// All expression positions of a Stage-A [`Stmt`] without cloning into [`Leaf`].
pub(crate) fn stmt_exprs(s: &Stmt) -> Vec<&Expr> {
    scope::stmt_exprs_of(s)
}

/// The expressions a leaf carries (for temp-use and inline-function walks).
pub fn leaf_exprs(l: &Leaf) -> Vec<&Expr> {
    match l {
        Leaf::Raw(s) => match s {
            Stmt::Declare { value, .. } | Stmt::PhiAssign { value, .. } => vec![value],
            Stmt::Expr(e) => vec![e],
            Stmt::StoreProp { object, value, .. } => vec![object, value],
            Stmt::StoreIndex {
                object,
                index,
                value,
                ..
            } => vec![object, index, value],
            Stmt::StoreDyn {
                object, key, value, ..
            } => vec![object, key, value],
            Stmt::DefineMethod { object, func, .. } => vec![object, func],
            Stmt::StorePrivate { object, value, .. } => vec![object, value],
            Stmt::StoreSuper { key, value, .. } => {
                key.iter().chain(std::iter::once(value)).collect()
            }
            Stmt::LexStore { value, .. }
            | Stmt::GlobalStore { value, .. }
            | Stmt::ModuleStore { value, .. } => vec![value],
            Stmt::Throw(e) | Stmt::ThrowIfNotObject { value: e, .. } => vec![e],
            Stmt::Return(Some(e)) => vec![e],
            Stmt::CondBranch { cond, .. } => vec![cond],
            Stmt::Switch { disc, cases, .. } => std::iter::once(disc)
                .chain(cases.iter().map(|(e, _)| e))
                .collect(),
            _ => Vec::new(),
        },
        Leaf::Destructure { obj, .. } | Leaf::ObjDestructure { obj, .. } => vec![obj],
        Leaf::Decl { value, .. } => value.iter().collect(),
        Leaf::Assign { value, .. } => vec![value],
    }
}
