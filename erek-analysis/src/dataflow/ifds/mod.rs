//! The IFDS tabulation solver (`N20`): Reps–Horwitz–Sagiv interprocedural
//! finite distributive subset tabulation (POPL'95) with Naeem–Lhoták–Rodriguez
//! practical extensions (CC'10), specialized to the binary reachability
//! lattice.
//!
//! ## Core tabulation design
//!
//! - **Start-anchored path-edge triples** `(source fact, target node, target fact)`:
//!   the source statement is omitted because it is always the entry
//!   instruction of the anchor function. Every tuple element is a compact
//!   integer/newtype, hashed via a deterministic 64-bit integer mixer (`#99`).
//! - **The `incoming`/`end_summary` pair** keyed by `(start point, fact)`
//!   with second-arriver replay: whichever of call-site entry or callee exit
//!   arrives second replays the other's table. Context sensitivity
//!   (same-level-realizable interprocedural paths) falls out of summary
//!   tabulation directly without maintaining per-edge call stacks.
//! - **Two-phase balanced-first / unbalanced-second scheduling (`#99`)**:
//!   Phase 1 drains all intraprocedural, balanced call/return, and uncaught
//!   exception worklists to a complete balanced fixed point; Phase 2 then pops
//!   one pending unbalanced `Zero`-anchored exit from a seeded or previously
//!   unbalanced-reached function, propagates it to callers lacking a balanced
//!   `(call_site, Zero)` entry (subject to [`IfdsProblem::allow_unbalanced_return`]
//!   and [`IfdsProblem::retain_returned_fact`]), and loops back to Phase 1 so
//!   downstream balanced helper calls execute in full context sensitivity
//!   without leaking balanced-only callees across unseeded callers.
//! - **TOP-as-absent / sparse-by-default**: the jump-function table IS
//!   the path-edge set; an edge that was never propagated is absent.
//!   Over the binary lattice the edge function is degenerate, so edge
//!   existence carries the entire lattice value.
//! - **The worklist + dedup chokepoint** (`TabulationState::propagate`):
//!   an edge is (re-)processed iff it is new — idempotency, scheduling,
//!   and summary storage come from one mechanism.
//! - **Dispatch rule**: a call node gets `process_call` only
//!   (call-to-return edges carry caller-local bypass flow); an exit node
//!   gets `process_exit` AND, when it has intraprocedural successors, normal
//!   flow too — an `Op::Throw` in a protected block is both a function exit
//!   and an intraprocedural exceptional-dispatch source.
//!
//! ## SSA IR supergraph representation
//!
//! - Nodes are [`InstId`]s; function identity is recovered via a
//!   block→function index. Facts are client-defined and should be
//!   newtypes over interned ids (`ValueId`-keyed) so path-edge hashing and
//!   equality reduce to integer comparisons.
//! - Exceptional flow is first-class: every may-throw instruction in
//!   a protected block has an exceptional successor (the handler entry), and
//!   a call's return sites form a COLLECTION (normal continuation +
//!   handler entries) so callee-thrown values flow to caller catch handlers
//!   via return-flow edges. Function exits are `Return` terminators and
//!   `Op::Throw` instructions; conditional runtime throws in unprotected
//!   blocks construct engine errors carrying no user SSA values, so they are
//!   not modeled as value-carrying exits (handlers still observe them via
//!   `ExceptionParam` when protected).
//! - Determinism (N20): FIFO worklist + insertion-ordered compact sets
//!   (`CompactU32Set`) and dense `ExitVId` / `CallSiteId` slices everywhere the
//!   solver iterates; `HashMap`s and `HashTable`s are lookup-only and never iterated.

mod factored;
mod global_lane;
mod solver;
mod sparse;
mod summaries;

pub use self::global_lane::GlobalOrigin;

use std::collections::hash_map::RandomState;
use std::hash::{BuildHasher, Hash};
use std::sync::OnceLock;

use erek_ir::{FuncId, InstId, Module};
use hashbrown::HashTable;

use crate::dataflow::pta::HybridBitSet;
use crate::execution::{CancelToken, ExecutionError, Outcome, check_cancel};

use factored::{CompactAnchors, EdgeCsr, FuncAnchorTable, NodeCsr};
use solver::{DetHashMap, Supergraph, TabulationState};

/// Local `AnchorId` always assigned to [`IfdsProblem::zero`] (`fact_id == 0`; `#99`).
pub(super) const ZERO_ANCHOR_ID: u32 = 0;

/// The call-graph seam the solver consumes (consuming call edges strictly
/// through query methods keeps batch vs on-the-fly call graphs swappable).
/// Implemented by [`crate::callgraph::CallGraph`].
pub trait CallGraphOracle {
    /// The resolved callees of a call instruction; empty when the site is
    /// unresolved ([`crate::callgraph::CallTargets::UnknownCallees`]).
    fn callees_of_call_at(&self, call: InstId) -> &[FuncId];

    /// The call sites that may call `func` (for unbalanced returns).
    fn callers_of(&self, func: FuncId) -> &[InstId];
}

/// Interned solver fact identifier (`0` is always [`IfdsProblem::zero`]; `D6`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct FactId(pub u32);

/// One transfer-function emission: either an allocation-free identity
/// passthrough of the input fact (`PassThrough`) or a newly constructed fact.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FlowOut<F> {
    /// Reuse the incoming [`FactId`] directly without cloning or hashing `F`.
    PassThrough,
    /// Intern and emit `F`.
    Fact(F),
}

/// Zero-allocation transfer-function output buffer (`D6`, `#94`).
///
/// Calling [`Self::pass_through`] records an `O(1)` boolean flag so
/// [`IfdsSolver`] propagates the incoming [`FactId`] directly with **zero**
/// `Fact` clones, **zero** `Vec` allocations, and **zero** `HashMap` lookups.
#[derive(Debug)]
pub struct FlowSink<F> {
    pub(super) pass_through: bool,
    pub(super) extra_ids: Vec<FactId>,
    pub(super) facts: Vec<F>,
}

impl<F> Default for FlowSink<F> {
    fn default() -> Self {
        Self::new()
    }
}

impl<F> FlowSink<F> {
    /// Construct an empty sink.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            pass_through: false,
            extra_ids: Vec::new(),
            facts: Vec::new(),
        }
    }

    /// Clear all recorded emissions while retaining allocated buffer capacity.
    #[inline]
    pub fn clear(&mut self) {
        self.pass_through = false;
        self.extra_ids.clear();
        self.facts.clear();
    }

    /// Propagate the incoming fact unchanged (`d2 -> d2`) without cloning or
    /// hashing `F`.
    #[inline]
    pub fn pass_through(&mut self) {
        self.pass_through = true;
    }

    /// Whether [`Self::pass_through`] was requested on this step.
    #[must_use]
    #[inline]
    pub const fn has_pass_through(&self) -> bool {
        self.pass_through
    }

    /// Emit a newly constructed or transformed fact.
    #[inline]
    pub fn emit(&mut self, fact: F) {
        self.facts.push(fact);
    }

    /// Emit a known [`FactId`] directly without cloning or hashing `F`.
    #[inline]
    pub fn emit_id(&mut self, id: FactId) {
        self.extra_ids.push(id);
    }

    /// Emit a [`FlowOut`] item.
    #[inline]
    pub fn emit_flow(&mut self, out: FlowOut<F>) {
        match out {
            FlowOut::PassThrough => self.pass_through(),
            FlowOut::Fact(fact) => self.emit(fact),
        }
    }

    /// Emit every fact from `iter`.
    #[inline]
    pub fn extend<I: IntoIterator<Item = F>>(&mut self, iter: I) {
        self.facts.extend(iter);
    }

    /// Mutable access to the materialized-fact buffer (used by default
    /// backward-compatible `*_out` adapters).
    #[inline]
    pub fn facts_mut(&mut self) -> &mut Vec<F> {
        &mut self.facts
    }
}

/// The client problem: fact type + the flow functions + seeds.
///
/// Clients may implement either the classic `Vec`-emitting methods
/// (`normal_flow`, `call_flow`, `return_flow`, `call_to_return_flow`,
/// `call_uncaught_exit_flow`) OR the zero-copy [`FlowSink`] methods
/// (`normal_flow_out`, `call_flow_out`, `return_flow_out`,
/// `call_to_return_flow_out`, `call_uncaught_exit_flow_out`), which default to
/// delegating to their `Vec`-based counterparts (`D6`).
pub trait IfdsProblem {
    /// The data-flow fact.
    type Fact: Clone + Eq + Hash + std::fmt::Debug;

    /// The zero (Λ) fact — the tautological fact from which new facts can be generated.
    fn zero(&self) -> Self::Fact;

    /// Initial seeds: `(function, fact)` pairs, planted at the function's
    /// start point (anchoring at function entry points keeps the callee
    /// self-loop summary discipline uniform).
    fn initial_seeds(&self) -> Vec<(FuncId, Self::Fact)>;

    /// Intraprocedural edge, including exceptional edges and phi-entry
    /// edges (`succ` may be a phi instruction; the incoming edge is
    /// recoverable from `curr`'s block). `succ` is passed so
    /// branch-sensitive analyses can split on the outgoing edge.
    fn normal_flow(
        &self,
        _module: &Module,
        _curr: InstId,
        _succ: InstId,
        _source: &Self::Fact,
        _out: &mut Vec<Self::Fact>,
    ) {
    }

    /// Zero-copy intraprocedural transfer (`D6`): defaults to [`Self::normal_flow`].
    fn normal_flow_out(
        &self,
        module: &Module,
        curr: InstId,
        succ: InstId,
        _source_id: FactId,
        source: &Self::Fact,
        out: &mut FlowSink<Self::Fact>,
    ) {
        self.normal_flow(module, curr, succ, source, out.facts_mut());
    }

    /// Call edge into one concrete callee (call-graph resolution is the
    /// oracle's job, not the flow function's).
    fn call_flow(
        &self,
        _module: &Module,
        _call: InstId,
        _callee: FuncId,
        _source: &Self::Fact,
        _out: &mut Vec<Self::Fact>,
    ) {
    }

    /// Zero-copy call transfer (`D6`): defaults to [`Self::call_flow`].
    fn call_flow_out(
        &self,
        module: &Module,
        call: InstId,
        callee: FuncId,
        _source_id: FactId,
        source: &Self::Fact,
        out: &mut FlowSink<Self::Fact>,
    ) {
        self.call_flow(module, call, callee, source, out.facts_mut());
    }

    /// Return edge out of `callee`'s `exit` instruction back to the call
    /// site. `call_site`/`return_site` are `None` under unbalanced
    /// returns of caller-less functions (the flow function is still invoked
    /// — it may record an external-return sink — and must tolerate `None`
    /// call/return sites).
    #[expect(
        clippy::too_many_arguments,
        reason = "distinct IFDS return-flow inputs"
    )]
    fn return_flow(
        &self,
        _module: &Module,
        _call_site: Option<InstId>,
        _callee: FuncId,
        _exit: InstId,
        _return_site: Option<InstId>,
        _source: &Self::Fact,
        _out: &mut Vec<Self::Fact>,
    ) {
    }

    /// Zero-copy return transfer (`D6`): defaults to [`Self::return_flow`].
    #[expect(
        clippy::too_many_arguments,
        reason = "distinct IFDS return-flow inputs"
    )]
    fn return_flow_out(
        &self,
        module: &Module,
        call_site: Option<InstId>,
        callee: FuncId,
        exit: InstId,
        return_site: Option<InstId>,
        _source_id: FactId,
        source: &Self::Fact,
        out: &mut FlowSink<Self::Fact>,
    ) {
        self.return_flow(
            module,
            call_site,
            callee,
            exit,
            return_site,
            source,
            out.facts_mut(),
        );
    }

    /// The call-to-return bypass edge: facts the callee cannot affect
    /// (locals not passed in, zero propagation) skip the call along it.
    fn call_to_return_flow(
        &self,
        _module: &Module,
        _call: InstId,
        _return_site: InstId,
        _source: &Self::Fact,
        _out: &mut Vec<Self::Fact>,
    ) {
    }

    /// Zero-copy call-to-return transfer (`D6`): defaults to [`Self::call_to_return_flow`].
    fn call_to_return_flow_out(
        &self,
        module: &Module,
        call: InstId,
        return_site: InstId,
        _source_id: FactId,
        source: &Self::Fact,
        out: &mut FlowSink<Self::Fact>,
    ) {
        self.call_to_return_flow(module, call, return_site, source, out.facts_mut());
    }

    /// Uncaught-exception propagation out of `callee`'s `callee_exit` when
    /// `call_site` is not covered by a catch-all handler in its caller
    /// (`#79` `R4-D3`).
    fn call_uncaught_exit_flow(
        &self,
        _module: &Module,
        _call_site: InstId,
        _callee: FuncId,
        _callee_exit: InstId,
        _source: &Self::Fact,
        _out: &mut Vec<Self::Fact>,
    ) {
    }

    /// Zero-copy uncaught-exception exit transfer (`D6`): defaults to
    /// [`Self::call_uncaught_exit_flow`].
    #[expect(
        clippy::too_many_arguments,
        reason = "distinct IFDS uncaught-exit flow inputs"
    )]
    fn call_uncaught_exit_flow_out(
        &self,
        module: &Module,
        call_site: InstId,
        callee: FuncId,
        callee_exit: InstId,
        _source_id: FactId,
        source: &Self::Fact,
        out: &mut FlowSink<Self::Fact>,
    ) {
        self.call_uncaught_exit_flow(
            module,
            call_site,
            callee,
            callee_exit,
            source,
            out.facts_mut(),
        );
    }

    /// Whether the tautological zero fact (`Λ`) should propagate as `Λ -> Λ`
    /// across `call` into `callee`. Defaults to `true`.
    fn propagate_zero_to_callee(&self, _call: InstId, _callee: FuncId) -> bool {
        true
    }

    /// Whether an unbalanced exit `(callee, exit, source)` may return past its
    /// seed into `call_site` (`None` when `callee` has zero callers) during
    /// Phase-2 unbalanced tabulation (`#99`). Defaults to `true`.
    fn allow_unbalanced_return(
        &self,
        _module: &Module,
        _call_site: Option<InstId>,
        _callee: FuncId,
        _exit: InstId,
        _source_id: FactId,
        _source: &Self::Fact,
    ) -> bool {
        true
    }

    /// Whether a caller-side fact `fact` produced by [`Self::return_flow_out`]
    /// at `(call_site, callee, return_site)` should be propagated into the
    /// caller (`#99`). Checked in both balanced and unbalanced return paths
    /// (the tautological `zero` fact is always retained when emitted).
    /// Defaults to `true`.
    fn retain_returned_fact(
        &self,
        _module: &Module,
        _call_site: InstId,
        _callee: FuncId,
        _return_site: InstId,
        _fact_id: FactId,
        _fact: &Self::Fact,
    ) -> bool {
        true
    }

    /// Whether transitive uncaught `Op::Call` exits inside the same function
    /// can be coalesced to at most one summary per `(start_point, d1, d2)`
    /// (`#99`). Defaults to `false`.
    ///
    /// When `true`, the problem guarantees that for any two uncaught `Op::Call`
    /// exits `c1`, `c2` (`!is_exit`, i.e. transitive call-site exits pushed via
    /// [`Self::call_uncaught_exit_flow_out`]) inside the same `callee`,
    /// [`Self::return_flow_out`], [`Self::call_uncaught_exit_flow_out`],
    /// [`Self::allow_unbalanced_return`], [`Self::can_unbalanced_exit_return`],
    /// and [`Self::can_exit_fact_affect_any_caller`] depend only on
    /// `(callee, d2)` and the fact that the exit is an `Op::Call` (never on
    /// which specific `Op::Call` instruction in `callee` unwound).
    /// `TabulationState` still records `(d1, call_site, d2)` in `ordered_edges`
    /// and `uncaught_edge_table` for every throwing call site so per-instruction
    /// [`IfdsResult::facts_at`] and path edges stay complete, while scheduling
    /// `exit_worklist`, `end_summary`, and `pending_unbalanced_exits` at most
    /// once per `(start_point, d1, d2)`.
    fn coalesce_uncaught_call_exits(&self) -> bool {
        false
    }

    /// Caller-independent pre-filter checked once in `enqueue_unbalanced_exit`
    /// before inserting `(callee, exit, source)` into
    /// `enqueued_unbalanced_exits` / `pending_unbalanced_exits` during
    /// [`IfdsConfig::follow_returns_past_seeds`] tabulation (`#99`). Defaults
    /// to `true`.
    ///
    /// Returning `false` certifies that `(callee, exit, source)` can never emit
    /// any fact via [`Self::return_flow_out`] or
    /// [`Self::call_uncaught_exit_flow_out`] at any caller (nor needs top-level
    /// `None` invocation).
    fn can_unbalanced_exit_return(
        &self,
        _module: &Module,
        _callee: FuncId,
        _exit: InstId,
        _source_id: FactId,
        _source: &Self::Fact,
    ) -> bool {
        true
    }

    /// Whether an identity summary `(fact, exit, fact)` at `callee`'s `exit` is
    /// completely subsumed by [`Self::call_to_return_flow_out`] at `call_site`
    /// whenever the caller entered `(callee, fact)` from `(call_site, fact)`
    /// (`d_call == d_entry == d_exit == fact_id`; `#99`).
    ///
    /// Returning `true` certifies that [`Self::return_flow_out`] at
    /// `(Some(call_site), callee, exit, Some(rs))` can never emit any fact not
    /// already emitted by [`Self::call_to_return_flow_out`] at `(call_site, rs)`
    /// for `fact`, and [`Self::call_uncaught_exit_flow_out`] at
    /// `(call_site, callee, exit)` emits nothing for `fact`. Defaults to `false`.
    fn is_identity_return_subsumed_by_ctr(
        &self,
        _module: &Module,
        _call_site: InstId,
        _callee: FuncId,
        _exit: InstId,
        _fact_id: FactId,
        _fact: &Self::Fact,
    ) -> bool {
        false
    }

    /// Whether an identity summary `(fact, exit, fact)` at `callee`'s `exit`
    /// (`d_call == d_entry == d_exit == fact_id`) has its catch-handler return
    /// flow subsumed by [`Self::call_to_return_flow_out`] while its uncaught
    /// exit flow [`Self::call_uncaught_exit_flow_out`] still propagates
    /// uncaught unwinding (`#99`).
    ///
    /// When `true` (and [`Self::is_identity_return_subsumed_by_ctr`] is `false`),
    /// [`Self::return_flow_out`] at `(Some(call_site), callee, exit, Some(rs))`
    /// is skipped completely (catch handlers at `call_site` already received
    /// `fact` via `call_to_return_flow_out`), while uncaught exit propagation
    /// (`propagate_uncaught_exit`) still runs across all caller anchors when
    /// `call_site` may throw uncaught and [`Self::has_uncaught_exit_observers`]
    /// holds on the caller. Defaults to `false`.
    fn is_identity_uncaught_subsumed_by_ctr(
        &self,
        _module: &Module,
        _call_site: InstId,
        _callee: FuncId,
        _exit: InstId,
        _fact_id: FactId,
        _fact: &Self::Fact,
    ) -> bool {
        false
    }

    /// Whether uncaught-exception exits of `func` have any caller or analysis
    /// observer (`#99`).
    ///
    /// Returning `false` (for example on a callerless synthetic root harness
    /// such as `__erek_lifecycle_harness__`) suppresses `call_may_throw_uncaught`
    /// inside `func` across `process_call`, `process_exit`, and
    /// `process_unbalanced_exit` while keeping `Op::Return` exits intact.
    /// Defaults to `true`.
    fn has_uncaught_exit_observers(&self, _func: FuncId) -> bool {
        true
    }

    /// Caller-independent gate checked at the entry of `process_exit` before
    /// recording `(exit, fact)` in `end_summary`, scheduling Phase-2 unbalanced
    /// returns, or iterating `incoming` callers (`#99`).
    ///
    /// Returning `false` certifies that `(callee, exit, fact)` is guaranteed to
    /// produce empty [`Self::return_flow_out`] (including top-level
    /// `call_site: None, return_site: None`) and empty
    /// [`Self::call_uncaught_exit_flow_out`] for **every** possible caller.
    /// Defaults to `true`.
    fn can_exit_fact_affect_any_caller(
        &self,
        _module: &Module,
        _callee: FuncId,
        _exit: InstId,
        _fact_id: FactId,
        _fact: &Self::Fact,
    ) -> bool {
        true
    }

    /// Whether non-`Op::Return` exits (`Op::Throw` and transitive uncaught
    /// `Op::Call` exits) only produce caller facts at call sites with an
    /// enclosing exception handler (`return_flow_out`) or an uncaught exit
    /// observer (`call_uncaught_exit_flow_out`) (`#99`). Defaults to `false`.
    fn uncaught_exit_requires_handler_or_observer(&self) -> bool {
        false
    }

    /// Whether an `Op::Return` exit `(callee, exit, fact)` has transfer semantics
    /// (`return_flow_out`, `call_uncaught_exit_flow_out`,
    /// `allow_unbalanced_return`, `can_unbalanced_exit_return`, and
    /// `can_exit_fact_affect_any_caller`) identical across all `Op::Return`
    /// instructions of `callee` (`#99`). Defaults to `false`.
    fn is_exit_invariant_return(
        &self,
        _module: &Module,
        _callee: FuncId,
        _exit: InstId,
        _fact_id: FactId,
        _fact: &Self::Fact,
    ) -> bool {
        false
    }

    /// Caller-side pre-classification at `process_call` when `(call_site, fact)`
    /// enters `(callee, fact)` as an identity entry (`d_call == d_entry == fact_id`):
    /// returns `(subsumes_all_return_exits, subsumes_all_non_return_exits)` when
    /// [`Self::is_identity_return_subsumed_by_ctr`] holds uniformly across all
    /// `Op::Return` exits (respectively, all non-`Op::Return` exits) of `callee`
    /// (`#99`).
    ///
    /// Defaults to `(false, false)` (preserving per-exit queries).
    fn classify_identity_ctr_subsumption(
        &self,
        _module: &Module,
        _call_site: InstId,
        _callee: FuncId,
        _fact_id: FactId,
        _fact: &Self::Fact,
    ) -> (bool, bool) {
        (false, false)
    }

    /// Whether intraprocedural sparse next-relevant propagation (`SparseDroid`,
    /// ASE'19 Theorem 1) is enabled for non-zero facts (`#99`).
    ///
    /// Defaults to `false` (dense intraprocedural tabulation).
    fn sparse_enabled(&self) -> bool {
        false
    }

    /// Optional equivalence-class key for caching sparse next-relevant CFG jumps
    /// inside `func` across distinct facts that share the exact same set of
    /// relevant instructions in `func` (for example, all state facts that have
    /// zero matching loads, stores, or admitting calls in `func` share one
    /// exits-only class; `#99`).
    ///
    /// Returning `None` caches per [`FactId`].
    fn sparse_fact_class(
        &self,
        _module: &Module,
        _func: FuncId,
        _fact_id: FactId,
        _fact: &Self::Fact,
    ) -> Option<u64> {
        None
    }

    /// Whether non-exit instruction `inst` inside `func` is relevant for
    /// non-zero `fact` under sparse tabulation (`#99`).
    ///
    /// Function exit instructions (`Op::Return` / uncaught `Op::Throw`) and
    /// [`Self::zero`] are always treated as relevant by the solver without
    /// calling this method.
    ///
    /// Returning `false` certifies a strict one-sided soundness contract:
    /// 1. If `inst` is **not** an `Op::Call` node: for every intraprocedural CFG
    ///    successor `succ` of `inst` (both normal and exceptional, including
    ///    block-entry `Op::Phi`s), [`Self::normal_flow_out`] on
    ///    `(module, inst, succ, fact_id, fact)` produces **exact identity
    ///    `{ fact }`** (neither killing `fact` nor emitting any other fact nor
    ///    mutating problem side-tables).
    /// 2. If `inst` **is** an `Op::Call` node:
    ///    - [`Self::call_flow_out`] on `(module, inst, callee, fact_id, fact)`
    ///      is **empty** for every resolved callee of `inst`, **and**
    ///    - [`Self::call_to_return_flow_out`] on
    ///      `(module, inst, ret_site, fact_id, fact)` produces **exact identity
    ///      `{ fact }`** for every return site `ret_site` of `inst` (normal
    ///      continuation and any catch handler entries), with no problem
    ///      side-effects.
    ///
    /// Defaults to `true` (every instruction relevant).
    fn is_sparse_relevant(
        &self,
        _module: &Module,
        _func: FuncId,
        _inst: InstId,
        _fact_id: FactId,
        _fact: &Self::Fact,
    ) -> bool {
        true
    }

    /// Whether `fact` (`fact_id`) routes through the monotone global state-channel
    /// lane instead of intraprocedural CFG walks and interprocedural `call_flow` /
    /// `return_flow` conduits (`#99`).
    ///
    /// Active only when both [`IfdsConfig::follow_returns_past_seeds`] and
    /// [`Self::sparse_enabled`] are `true`. Defaults to `false`.
    fn is_global_channel_fact(&self, _fact_id: FactId, _fact: &Self::Fact) -> bool {
        false
    }

    /// Classify the visibility scope key of publishing `fact` (`fact_id`) at `publisher` (`#99`).
    ///
    /// Returning `None` certifies that this publication has zero valid readers and can be
    /// ignored immediately. Returning `Some(scope_key)` deduplicates publications strictly
    /// on exact `(fact_id, scope_key)`, invoking [`Self::collect_global_fact_readers`] at
    /// most once per distinct `(fact_id, scope_key)` pair. Defaults to `Some(0)`.
    fn classify_global_publication(
        &self,
        _module: &Module,
        _publisher: InstId,
        _fact_id: FactId,
        _fact: &Self::Fact,
    ) -> Option<u32> {
        Some(0)
    }

    /// Append direct reader/observer instructions for `(fact_id, fact)` under `(publisher, scope_key)` (`#99`).
    fn collect_global_fact_readers(
        &self,
        _module: &Module,
        _publisher: InstId,
        _scope_key: u32,
        _fact_id: FactId,
        _fact: &Self::Fact,
        _out: &mut Vec<InstId>,
    ) {
    }

    /// Optional secondary global-channel projections `(projected_fact, scope_key)`
    /// co-published whenever `(fact_id, fact)` is newly published at `(publisher, scope_key)` (`#99`).
    ///
    /// Enables clients to factor wildcard observer fan-out across concrete channel keys
    /// onto a canonical wildcard key per reachable scope while preserving first-publication
    /// [`GlobalOrigin`] provenance. Defaults to no-op.
    fn collect_global_channel_projections(
        &self,
        _module: &Module,
        _publisher: InstId,
        _scope_key: u32,
        _fact_id: FactId,
        _fact: &Self::Fact,
        _out: &mut Vec<(Self::Fact, u32)>,
    ) {
    }

    /// Fast guard at an `Op::Call` reader vertex `call_site` for a global channel fact:
    /// returning `false` certifies [`Self::call_flow_out`] at `call_site` cannot emit any
    /// non-identity callee entry fact (`d3 != fact_id`), skipping the `callees` loop (`#99`).
    /// Defaults to `true`.
    fn can_global_fact_derive_callee_entry(
        &self,
        _module: &Module,
        _call_site: InstId,
        _fact_id: FactId,
        _fact: &Self::Fact,
    ) -> bool {
        true
    }

    /// Drain functions whose Phase-2 unbalanced-return admission widened after
    /// earlier exits were already processed (`#99`). Defaults to no-op.
    fn take_reopened_unbalanced_funcs(&self, _out: &mut Vec<FuncId>) {}
}

/// Solver configuration.
#[derive(Clone, Debug, Default)]
pub struct IfdsConfig {
    /// Follow returns past seeds: when a callee was seeded (or reached via an
    /// earlier unbalanced return), its `Zero`-anchored exit facts return in
    /// Phase 2 to every call site not already balanced on `(call_site, Zero)` —
    /// and when it has no callers at all, the return flow function is invoked
    /// once with `None` call/return sites.
    pub follow_returns_past_seeds: bool,
    /// Optional propagation-step cap (`#99`). When `Some(limit)` is reached
    /// while unprocessed work remains, tabulation terminates deterministically
    /// with [`IfdsResult::is_capped`] returning `true`.
    pub step_budget: Option<usize>,
    /// Optional cooperative [`CancelToken`] polled by [`IfdsSolver::try_solve`]
    /// and [`IfdsSolver::try_solve_with_block_func`].
    pub cancel: Option<CancelToken>,
}

/// Compact interned path-edge triple `(source_fact_id, target_node, target_fact_id)`.
///
/// The source instruction is omitted because it is always the start point of
/// the anchor function owning `target_node`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RawPathEdge {
    /// Interned `u32` fact ID holding at the procedure-entry anchor.
    pub source_fact_id: u32,
    /// Reached instruction node.
    pub target_node: InstId,
    /// Interned `u32` fact ID holding at `target_node`.
    pub target_fact_id: u32,
}

/// Zero-copy borrowed view of a propagated path edge returned by
/// [`IfdsResult::edge_at`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PathEdgeRef<'a, D> {
    /// Borrowed client fact at the procedure-entry anchor.
    pub source_fact: &'a D,
    /// Reached instruction node.
    pub target_node: InstId,
    /// Borrowed client fact at `target_node`.
    pub target_fact: &'a D,
}

/// A path edge: `(source fact, target node, target fact)`. The source
/// statement is omitted by design — it is always the start point of the
/// fact's anchor function.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct PathEdge<D> {
    /// The fact at the anchor function's start point.
    pub source_fact: D,
    /// The instruction the edge reaches.
    pub target_node: InstId,
    /// The fact at the target.
    pub target_fact: D,
}

/// The solver's result: everything tabulation computed, queryable.
pub struct IfdsResult<D> {
    /// Interned fact ID → client fact.
    facts: Vec<D>,
    /// Client fact → interned `u32` index into `facts` (lookup-only SipHash index; `N20`).
    fact_table: HashTable<u32>,
    /// Per-solver randomized SipHash state backing `fact_table`.
    fact_hasher: RandomState,
    /// Per-function local `AnchorId` bijection (`AnchorId(0)` is always `zero`; `#99`).
    anchors: FuncAnchorTable,
    /// Owning `FuncId::raw()` (`u32::MAX` if `None`) per entry in `node_facts` (`#99`).
    node_funcs: Box<[u32]>,
    /// Reached `(target_node, target_fact_id)` vertices in deterministic first-arrival order (`#99`).
    node_facts: Vec<(InstId, u32)>,
    /// Merged `d1` local `AnchorId` 8-byte compact sets per entry in `node_facts` (`v_anchors ∪ unc_anchors`; `#99`).
    node_anchors: Vec<CompactAnchors>,
    /// Shared spilled `HybridBitSet` slab indexed by `node_anchors` entries exceeding local `AnchorId` `62`.
    anchor_slab: Vec<HybridBitSet>,
    /// Precomputed total number of `(source_id, target_node, target_id)` path edges (`#99`).
    total_path_edges: usize,
    /// Packed `InstId::index()` bitset of `Op::Call` nodes bypassed by sparse jumps (`#99`).
    sparse_bypassed_calls: Box<[u64]>,
    /// First-publication provenance of monotone global channel facts in publication order (`#99`).
    global_origins: Box<[(u32, GlobalOrigin)]>,
    /// Lookup-only `fact_id -> GlobalOrigin` index (`#99`).
    global_origin_lookup: DetHashMap<u32, GlobalOrigin>,
    /// Shared lazy target-node CSR index over `node_facts` (`#99`).
    node_csr: OnceLock<NodeCsr>,
    /// Lazily materialized [`RawPathEdge`] slice (`#99`).
    ordered_edges: OnceLock<Vec<RawPathEdge>>,
    /// Shared lazy target-node CSR index over `ordered_edges` (`#78`).
    csr: OnceLock<EdgeCsr>,
    /// Lazily materialized `PathEdge<D>` slice, in deterministic order.
    path_edges: OnceLock<Vec<PathEdge<D>>>,
    /// Number of tabulation dispatch steps executed (`#99`).
    steps_taken: usize,
    /// Whether `step_budget` terminated tabulation while work remained (`#99`).
    capped: bool,
}

impl<D: core::fmt::Debug> core::fmt::Debug for IfdsResult<D> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("IfdsResult")
            .field("facts", &self.facts)
            .field("fact_table_len", &self.fact_table.len())
            .field("anchors", &self.anchors)
            .field("node_funcs", &self.node_funcs)
            .field("node_facts", &self.node_facts)
            .field("node_anchors", &self.node_anchors)
            .field("anchor_slab", &self.anchor_slab)
            .field("total_path_edges", &self.total_path_edges)
            .field("sparse_bypassed_calls", &self.sparse_bypassed_calls)
            .field("global_origins", &self.global_origins)
            .field("global_origin_lookup", &self.global_origin_lookup)
            .field("node_csr", &self.node_csr)
            .field("ordered_edges", &self.ordered_edges)
            .field("csr", &self.csr)
            .field("path_edges", &self.path_edges)
            .field("steps_taken", &self.steps_taken)
            .field("capped", &self.capped)
            .finish()
    }
}

impl<D: Clone> Clone for IfdsResult<D> {
    fn clone(&self) -> Self {
        let node_csr = match self.node_csr.get() {
            Some(nc) => OnceLock::from(nc.clone()),
            None => OnceLock::new(),
        };
        let ordered_edges = match self.ordered_edges.get() {
            Some(oe) => OnceLock::from(oe.clone()),
            None => OnceLock::new(),
        };
        let csr = match self.csr.get() {
            Some(c) => OnceLock::from(c.clone()),
            None => OnceLock::new(),
        };
        let path_edges = match self.path_edges.get() {
            Some(edges) => OnceLock::from(edges.clone()),
            None => OnceLock::new(),
        };
        Self {
            facts: self.facts.clone(),
            fact_table: self.fact_table.clone(),
            fact_hasher: self.fact_hasher.clone(),
            anchors: self.anchors.clone(),
            node_funcs: self.node_funcs.clone(),
            node_facts: self.node_facts.clone(),
            node_anchors: self.node_anchors.clone(),
            anchor_slab: self.anchor_slab.clone(),
            total_path_edges: self.total_path_edges,
            sparse_bypassed_calls: self.sparse_bypassed_calls.clone(),
            global_origins: self.global_origins.clone(),
            global_origin_lookup: self.global_origin_lookup.clone(),
            node_csr,
            ordered_edges,
            csr,
            path_edges,
            steps_taken: self.steps_taken,
            capped: self.capped,
        }
    }
}

impl<D> IfdsResult<D> {
    #[inline]
    fn try_ensure_node_csr(&self) -> Result<&NodeCsr, ExecutionError> {
        if let Some(nc) = self.node_csr.get() {
            return Ok(nc);
        }
        let nc = NodeCsr::try_build(&self.node_facts)?;
        let _ = self.node_csr.set(nc);
        match self.node_csr.get() {
            Some(nc) => Ok(nc),
            None => unreachable!("OnceLock was just initialized"),
        }
    }

    #[inline]
    fn ensure_node_csr(&self) -> &NodeCsr {
        self.try_ensure_node_csr().unwrap_or_else(|e| {
            panic!("IfdsResult NodeCsr exceeded resource limit (use try_has_any_fact_at): {e}")
        })
    }

    #[inline(always)]
    fn raw_func_opt(raw: u32) -> Option<FuncId> {
        (raw != u32::MAX).then_some(FuncId::new(raw))
    }

    fn try_populate_ordered_edges(
        &self,
        edges: &mut Vec<RawPathEdge>,
    ) -> Result<(), ExecutionError> {
        #[inline]
        fn push_raw_edge(
            edges: &mut Vec<RawPathEdge>,
            edge: RawPathEdge,
        ) -> Result<(), ExecutionError> {
            if edges.len() == edges.capacity() {
                edges
                    .try_reserve(1)
                    .map_err(|err| ExecutionError::ResourceLimit {
                        stage: "ifds",
                        detail: format!("failed to reserve raw path edge slot: {err}"),
                    })?;
            }
            edges.push(edge);
            Ok(())
        }

        if self.global_origins.is_empty() {
            for (idx, (&(inst, dst_id), anchors)) in self
                .node_facts
                .iter()
                .zip(self.node_anchors.iter())
                .enumerate()
            {
                let func = Self::raw_func_opt(self.node_funcs[idx]);
                anchors.try_for_each(&self.anchor_slab, |aid| {
                    push_raw_edge(
                        edges,
                        RawPathEdge {
                            source_fact_id: self.anchors.fact_of(func, aid),
                            target_node: inst,
                            target_fact_id: dst_id,
                        },
                    )
                })?;
            }
        } else {
            let mut seen_in_node_facts = Vec::new();
            seen_in_node_facts
                .try_reserve_exact(self.facts.len())
                .map_err(|err| ExecutionError::ResourceLimit {
                    stage: "ifds",
                    detail: format!(
                        "failed to reserve seen_in_node_facts ({}): {err}",
                        self.facts.len()
                    ),
                })?;
            seen_in_node_facts.resize(self.facts.len(), false);
            for (idx, (&(inst, dst_id), anchors)) in self
                .node_facts
                .iter()
                .zip(self.node_anchors.iter())
                .enumerate()
            {
                if let Some(slot) = seen_in_node_facts.get_mut(dst_id as usize) {
                    *slot = true;
                }
                let func = Self::raw_func_opt(self.node_funcs[idx]);
                anchors.try_for_each(&self.anchor_slab, |aid| {
                    push_raw_edge(
                        edges,
                        RawPathEdge {
                            source_fact_id: self.anchors.fact_of(func, aid),
                            target_node: inst,
                            target_fact_id: dst_id,
                        },
                    )
                })?;
            }
            for &(fact_id, origin) in self.global_origins.iter() {
                if !seen_in_node_facts
                    .get(fact_id as usize)
                    .copied()
                    .unwrap_or(false)
                {
                    push_raw_edge(
                        edges,
                        RawPathEdge {
                            source_fact_id: origin.pred_fact_id,
                            target_node: origin.publisher,
                            target_fact_id: fact_id,
                        },
                    )?;
                }
            }
        }
        Ok(())
    }

    fn try_ensure_ordered_edges(&self) -> Result<&[RawPathEdge], ExecutionError> {
        if let Some(edges) = self.ordered_edges.get() {
            if edges.len() > u32::MAX as usize {
                return Err(ExecutionError::ResourceLimit {
                    stage: "ifds",
                    detail: format!(
                        "raw path edge count ({}) exceeds u32::MAX ({})",
                        edges.len(),
                        u32::MAX
                    ),
                });
            }
            return Ok(edges);
        }
        if self.total_path_edges > u32::MAX as usize {
            return Err(ExecutionError::ResourceLimit {
                stage: "ifds",
                detail: format!(
                    "raw path edge count ({}) exceeds u32::MAX ({})",
                    self.total_path_edges,
                    u32::MAX
                ),
            });
        }
        let mut edges = Vec::new();
        edges
            .try_reserve(self.total_path_edges)
            .map_err(|err| ExecutionError::ResourceLimit {
                stage: "ifds",
                detail: format!(
                    "failed to reserve {} raw path edges: {err}",
                    self.total_path_edges
                ),
            })?;
        self.try_populate_ordered_edges(&mut edges)?;
        if edges.len() > u32::MAX as usize {
            return Err(ExecutionError::ResourceLimit {
                stage: "ifds",
                detail: format!(
                    "materialized raw path edge count ({}) exceeds u32::MAX ({})",
                    edges.len(),
                    u32::MAX
                ),
            });
        }
        let _ = self.ordered_edges.set(edges);
        match self.ordered_edges.get() {
            Some(slice) => Ok(slice),
            None => unreachable!("OnceLock was just initialized"),
        }
    }

    #[inline]
    fn ensure_ordered_edges(&self) -> &[RawPathEdge] {
        self.try_ensure_ordered_edges().unwrap_or_else(|err| {
            panic!(
                "IfdsResult::raw_path_edges exceeded internal resource limit (use try_raw_path_edges to handle): {err}"
            )
        })
    }

    #[inline]
    fn try_ensure_csr(&self) -> Result<&EdgeCsr, ExecutionError> {
        if let Some(csr) = self.csr.get() {
            return Ok(csr);
        }
        let ordered_edges = self.try_ensure_ordered_edges()?;
        let csr = EdgeCsr::try_build(ordered_edges)?;
        let _ = self.csr.set(csr);
        match self.csr.get() {
            Some(csr) => Ok(csr),
            None => unreachable!("OnceLock was just initialized"),
        }
    }

    /// Look up the first-publication [`GlobalOrigin`] provenance of an interned
    /// monotone global channel `fact_id`, if published via the global lane (`#99`).
    #[must_use]
    #[inline]
    pub fn global_fact_origin(&self, fact_id: u32) -> Option<GlobalOrigin> {
        self.global_origin_lookup.get(&fact_id).copied()
    }

    /// All published `(fact_id, GlobalOrigin)` pairs in deterministic
    /// first-publication order (`#99`, `N20`).
    #[must_use]
    #[inline]
    pub fn global_origins(&self) -> &[(u32, GlobalOrigin)] {
        &self.global_origins
    }

    /// Number of tabulation dispatch steps executed (`#99`).
    #[must_use]
    #[inline]
    pub fn steps_taken(&self) -> usize {
        self.steps_taken
    }

    /// Whether tabulation stopped early because [`IfdsConfig::step_budget`]
    /// was reached while unprocessed work remained (`#99`).
    #[must_use]
    #[inline]
    pub fn is_capped(&self) -> bool {
        self.capped
    }

    /// Total number of propagated path edges, without materializing [`PathEdge`]
    /// clones or flat `(source_id, target_node, target_id)` triples (`#99`).
    #[must_use]
    #[inline]
    pub fn path_edge_count(&self) -> usize {
        self.total_path_edges
    }

    /// All reached `(target_node, target_fact_id)` vertices in deterministic
    /// first-arrival order, without materializing anchor triples (`#99`).
    #[must_use]
    #[inline]
    pub fn reached_node_facts(&self) -> &[(InstId, u32)] {
        &self.node_facts
    }

    /// Whether `(source_fact_id, node, target_fact_id)` was reached during
    /// tabulation, queried in `O(log K)` over factored anchor bitsets without
    /// materializing `raw_path_edges` (`#99`).
    ///
    /// # Panics
    ///
    /// Panics if building the lazy target-node CSR index exceeds
    /// [`ExecutionError::ResourceLimit`]. Resource-bounded callers can
    /// pre-check via [`Self::try_has_any_fact_at`].
    #[must_use]
    pub fn has_anchor_at(&self, node: InstId, target_fact_id: u32, source_fact_id: u32) -> bool {
        if (source_fact_id as usize) >= self.facts.len() {
            return false;
        }
        let sidxs = self.ensure_node_csr().sorted_indices_at(node);
        let Some(&first_ni) = sidxs.first() else {
            return false;
        };
        let func = Self::raw_func_opt(self.node_funcs[first_ni as usize]);
        let Some(aid) = self.anchors.lookup(func, source_fact_id) else {
            return false;
        };
        let pos = sidxs.partition_point(|&ni| self.node_facts[ni as usize].1 < target_fact_id);
        for &ni in &sidxs[pos..] {
            let idx = ni as usize;
            if self.node_facts[idx].1 != target_fact_id {
                break;
            }
            if self.node_anchors[idx].contains(&self.anchor_slab, aid) {
                return true;
            }
        }
        false
    }

    /// Visit every `source_fact_id` (`d1` anchor) reaching `(node, target_fact_id)`
    /// in `O(log K + A)` deterministic ascending anchor order without materializing
    /// `raw_path_edges` (`#99`).
    ///
    /// # Panics
    ///
    /// Panics if building the lazy target-node CSR index exceeds
    /// [`ExecutionError::ResourceLimit`]. Fallible or cancellable callers
    /// should use [`Self::try_for_each_anchor_at`].
    pub fn for_each_anchor_at(&self, node: InstId, target_fact_id: u32, mut f: impl FnMut(u32)) {
        let sidxs = self.ensure_node_csr().sorted_indices_at(node);
        if sidxs.is_empty() {
            return;
        }
        let pos = sidxs.partition_point(|&ni| self.node_facts[ni as usize].1 < target_fact_id);
        for &ni in &sidxs[pos..] {
            let idx = ni as usize;
            if self.node_facts[idx].1 != target_fact_id {
                break;
            }
            let func = Self::raw_func_opt(self.node_funcs[idx]);
            self.node_anchors[idx].for_each(&self.anchor_slab, |aid| {
                f(self.anchors.fact_of(func, aid));
            });
        }
    }

    /// Fallibly visit every `source_fact_id` (`d1` anchor) reaching
    /// `(node, target_fact_id)` in `O(log K + A)` deterministic ascending
    /// anchor order (`N20`, `#99`) without materializing `raw_path_edges`,
    /// polling `cancel` cooperatively and short-circuiting immediately when `f`
    /// returns `Err(...)`.
    ///
    /// # Errors
    ///
    /// - Returns [`ExecutionError::Cancelled`] if `cancel` is triggered before
    ///   or during enumeration.
    /// - Returns [`ExecutionError::ResourceLimit`] (`stage: "ifds"`) if
    ///   building the lazy target-node CSR index exceeds `u32` index bounds or
    ///   memory reservation limits, leaving the lazy CSR cache uninitialized.
    /// - Propagates any [`ExecutionError`] returned by `f` immediately,
    ///   short-circuiting the remainder of the scan.
    pub fn try_for_each_anchor_at(
        &self,
        node: InstId,
        target_fact_id: u32,
        cancel: Option<&CancelToken>,
        mut f: impl FnMut(u32) -> Result<(), ExecutionError>,
    ) -> Result<(), ExecutionError> {
        check_cancel(cancel)?;
        let node_csr = self.try_ensure_node_csr()?;
        check_cancel(cancel)?;
        let sidxs = node_csr.sorted_indices_at(node);
        if sidxs.is_empty() {
            return Ok(());
        }
        let pos = sidxs.partition_point(|&ni| self.node_facts[ni as usize].1 < target_fact_id);
        for (row_step, &ni) in sidxs[pos..].iter().enumerate() {
            if (row_step & 1023) == 0 {
                check_cancel(cancel)?;
            }
            let idx = ni as usize;
            if self.node_facts[idx].1 != target_fact_id {
                break;
            }
            let func = Self::raw_func_opt(self.node_funcs[idx]);
            let mut bit_step = 0usize;
            self.node_anchors[idx].try_for_each(&self.anchor_slab, |aid| {
                if (bit_step & 1023) == 0 {
                    check_cancel(cancel)?;
                }
                bit_step += 1;
                f(self.anchors.fact_of(func, aid))
            })?;
        }
        Ok(())
    }

    /// Whether at least one reached fact at `node` carries `source_fact_id` as a
    /// `d1` procedure-entry anchor, checked in a single pass with one `O(1)` local
    /// anchor lookup (`#99`).
    ///
    /// # Panics
    ///
    /// Panics if building the lazy target-node CSR index exceeds
    /// [`ExecutionError::ResourceLimit`]. Fallible or cancellable callers
    /// should use [`Self::try_has_any_fact_with_anchor_at`].
    #[must_use]
    pub fn has_any_fact_with_anchor_at(&self, node: InstId, source_fact_id: u32) -> bool {
        if (source_fact_id as usize) >= self.facts.len() {
            return false;
        }
        let nidxs = self.ensure_node_csr().indices_at(node);
        let Some(&first_ni) = nidxs.first() else {
            return false;
        };
        let func = Self::raw_func_opt(self.node_funcs[first_ni as usize]);
        let Some(aid) = self.anchors.lookup(func, source_fact_id) else {
            return false;
        };
        nidxs
            .iter()
            .any(|&ni| self.node_anchors[ni as usize].contains(&self.anchor_slab, aid))
    }

    /// Fallibly check whether at least one reached fact at `node` carries
    /// `source_fact_id` as a `d1` procedure-entry anchor (`#99`), polling
    /// `cancel` cooperatively on entry and every `1,024` scanned rows at `node`
    /// (including non-matching rows) and returning `Ok(true)` immediately on
    /// the first matching row.
    ///
    /// # Errors
    ///
    /// - Returns [`ExecutionError::Cancelled`] if `cancel` is triggered before
    ///   or during the scan (including across runs of non-matching rows at
    ///   `node`).
    /// - Returns [`ExecutionError::ResourceLimit`] (`stage: "ifds"`) if
    ///   building the lazy target-node CSR index exceeds `u32` index bounds or
    ///   memory reservation limits, leaving the lazy CSR cache uninitialized.
    pub fn try_has_any_fact_with_anchor_at(
        &self,
        node: InstId,
        source_fact_id: u32,
        cancel: Option<&CancelToken>,
    ) -> Result<bool, ExecutionError> {
        check_cancel(cancel)?;
        let node_csr = self.try_ensure_node_csr()?;
        check_cancel(cancel)?;
        if (source_fact_id as usize) >= self.facts.len() {
            return Ok(false);
        }
        let nidxs = node_csr.indices_at(node);
        let Some(&first_ni) = nidxs.first() else {
            return Ok(false);
        };
        let func = Self::raw_func_opt(self.node_funcs[first_ni as usize]);
        let Some(aid) = self.anchors.lookup(func, source_fact_id) else {
            return Ok(false);
        };
        for (row_step, &ni) in nidxs.iter().enumerate() {
            if (row_step & 1023) == 0 {
                check_cancel(cancel)?;
            }
            let idx = ni as usize;
            if self.node_anchors[idx].contains(&self.anchor_slab, aid) {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Visit every `target_fact_id` reached at `node` under `d1` anchor
    /// `source_fact_id`, in deterministic first-arrival order (`N20`, `#99`).
    ///
    /// # Panics
    ///
    /// Panics if building the lazy target-node CSR index exceeds
    /// [`ExecutionError::ResourceLimit`]. Fallible or cancellable callers
    /// should use [`Self::try_for_each_fact_with_anchor_at`].
    pub fn for_each_fact_with_anchor_at(
        &self,
        node: InstId,
        source_fact_id: u32,
        mut f: impl FnMut(u32),
    ) {
        if (source_fact_id as usize) >= self.facts.len() {
            return;
        }
        let nidxs = self.ensure_node_csr().indices_at(node);
        let Some(&first_ni) = nidxs.first() else {
            return;
        };
        let func = Self::raw_func_opt(self.node_funcs[first_ni as usize]);
        let Some(aid) = self.anchors.lookup(func, source_fact_id) else {
            return;
        };
        for &ni in nidxs {
            let idx = ni as usize;
            if self.node_anchors[idx].contains(&self.anchor_slab, aid) {
                f(self.node_facts[idx].1);
            }
        }
    }

    /// Fallibly visit every `target_fact_id` reached at `node` under `d1`
    /// anchor `source_fact_id` in deterministic first-arrival order (`N20`,
    /// `#99`), polling `cancel` cooperatively across all scanned rows
    /// (including non-matching rows) and short-circuiting immediately when `f`
    /// returns `Err(...)`.
    ///
    /// # Errors
    ///
    /// - Returns [`ExecutionError::Cancelled`] if `cancel` is triggered before
    ///   or during the scan (including across runs of non-matching rows at
    ///   `node` where `f` is never invoked).
    /// - Returns [`ExecutionError::ResourceLimit`] (`stage: "ifds"`) if
    ///   building the lazy target-node CSR index exceeds `u32` index bounds or
    ///   memory reservation limits, leaving the lazy CSR cache uninitialized.
    /// - Propagates any [`ExecutionError`] returned by `f` immediately,
    ///   short-circuiting the remainder of the scan.
    pub fn try_for_each_fact_with_anchor_at(
        &self,
        node: InstId,
        source_fact_id: u32,
        cancel: Option<&CancelToken>,
        mut f: impl FnMut(u32) -> Result<(), ExecutionError>,
    ) -> Result<(), ExecutionError> {
        check_cancel(cancel)?;
        let node_csr = self.try_ensure_node_csr()?;
        check_cancel(cancel)?;
        if (source_fact_id as usize) >= self.facts.len() {
            return Ok(());
        }
        let nidxs = node_csr.indices_at(node);
        let Some(&first_ni) = nidxs.first() else {
            return Ok(());
        };
        let func = Self::raw_func_opt(self.node_funcs[first_ni as usize]);
        let Some(aid) = self.anchors.lookup(func, source_fact_id) else {
            return Ok(());
        };
        for (row_step, &ni) in nidxs.iter().enumerate() {
            if (row_step & 1023) == 0 {
                check_cancel(cancel)?;
            }
            let idx = ni as usize;
            if self.node_anchors[idx].contains(&self.anchor_slab, aid) {
                f(self.node_facts[idx].1)?;
            }
        }
        Ok(())
    }

    /// Raw `64`-bit word bitset (`InstId::index()`) of `Op::Call` instructions
    /// bypassed by sparse intraprocedural jumps for at least one non-zero fact (`#99`).
    #[must_use]
    #[inline]
    pub fn sparse_bypassed_call_words(&self) -> &[u64] {
        &self.sparse_bypassed_calls
    }

    /// Visit every `Op::Call` [`InstId`] bypassed by sparse intraprocedural
    /// jumps in strictly ascending [`InstId`] order (`#99`, `N20`).
    #[inline]
    pub fn for_each_sparse_bypassed_call(&self, mut f: impl FnMut(InstId)) {
        for (wi, &word) in self.sparse_bypassed_calls.iter().enumerate() {
            let mut m = word;
            if m == 0 {
                continue;
            }
            let base = (wi as u32) << 6;
            while m != 0 {
                let tz = m.trailing_zeros();
                m &= m - 1;
                f(InstId::new(base | tz));
            }
        }
    }

    /// Fallibly materialize and borrow the flat [`RawPathEdge`] slice,
    /// enforcing the `u32::MAX` CSR edge-index ceiling and checking
    /// [`Vec::try_reserve`] against `self.path_edge_count()` (and any global
    /// publication origin tables) before initializing the lazy `OnceLock` cache.
    ///
    /// # Errors
    ///
    /// Returns [`ExecutionError::ResourceLimit`] with `stage: "ifds"` if the
    /// materialized edge count exceeds `u32::MAX` or if reserving memory for
    /// [`RawPathEdge`] elements or `seen_in_node_facts` fails, leaving the lazy
    /// cache uninitialized.
    pub fn try_raw_path_edges(&self) -> Result<&[RawPathEdge], ExecutionError> {
        self.try_ensure_ordered_edges()
    }

    /// Compact propagated [`RawPathEdge`] triples.
    ///
    /// # Panics
    ///
    /// Panics if materializing the underlying [`RawPathEdge`] slice exceeds
    /// [`ExecutionError::ResourceLimit`]. Fallible callers should use
    /// [`Self::try_raw_path_edges`].
    #[must_use]
    pub fn raw_path_edges(&self) -> &[RawPathEdge] {
        self.ensure_ordered_edges()
    }

    /// Look up the [`RawPathEdge`] at `edge_idx`.
    ///
    /// # Panics
    ///
    /// Panics if materializing the underlying [`RawPathEdge`] slice exceeds
    /// [`ExecutionError::ResourceLimit`]. Resource-bounded callers can
    /// pre-check via [`Self::try_raw_path_edges`] or
    /// [`Self::try_edge_indices_at`].
    #[must_use]
    #[inline]
    pub fn raw_edge_at(&self, edge_idx: u32) -> Option<RawPathEdge> {
        self.ensure_ordered_edges().get(edge_idx as usize).copied()
    }

    /// Borrow a [`PathEdgeRef`] for `edge_idx` directly without cloning `D` (`#78`).
    ///
    /// # Panics
    ///
    /// Panics if materializing the underlying [`RawPathEdge`] slice exceeds
    /// [`ExecutionError::ResourceLimit`]. Resource-bounded callers can
    /// pre-check via [`Self::try_raw_path_edges`] or
    /// [`Self::try_edge_indices_at`].
    #[must_use]
    #[inline]
    pub fn edge_at(&self, edge_idx: u32) -> Option<PathEdgeRef<'_, D>> {
        let raw = self.ensure_ordered_edges().get(edge_idx as usize)?;
        Some(PathEdgeRef {
            source_fact: self.facts.get(raw.source_fact_id as usize)?,
            target_node: raw.target_node,
            target_fact: self.facts.get(raw.target_fact_id as usize)?,
        })
    }

    /// Fallibly look up the indices into [`Self::try_raw_path_edges`] /
    /// [`Self::raw_path_edges`] / [`Self::edge_at`] targeting `node` (`N20`, `#78`),
    /// leaving lazy `OnceLock` caches uninitialized on error.
    ///
    /// # Errors
    ///
    /// Returns [`ExecutionError::ResourceLimit`] (`stage: "ifds"`) if
    /// materializing the underlying [`RawPathEdge`] table or target-node CSR
    /// index exceeds `u32` index bounds or memory reservation limits.
    #[inline]
    pub fn try_edge_indices_at(&self, node: InstId) -> Result<&[u32], ExecutionError> {
        Ok(self.try_ensure_csr()?.indices_at(node))
    }

    /// Indices into [`Self::raw_path_edges`] / [`Self::edge_at`] targeting `node` (`N20`, `#78`).
    ///
    /// # Panics
    ///
    /// Panics if materializing the underlying [`RawPathEdge`] table or lazy
    /// target-node CSR index exceeds [`ExecutionError::ResourceLimit`]. Fallible
    /// callers should use [`Self::try_edge_indices_at`].
    #[must_use]
    #[inline]
    pub fn edge_indices_at(&self, node: InstId) -> &[u32] {
        self.try_edge_indices_at(node)
            .unwrap_or_else(|e| panic!("IfdsResult::edge_indices_at exceeded resource limit: {e}"))
    }

    /// Fallibly check whether any path edge (including `zero`) reached `node`,
    /// queried without materializing `raw_path_edges` (`#78`, `#99`) and
    /// leaving the lazy node-CSR `OnceLock` uninitialized on error.
    ///
    /// # Errors
    ///
    /// Returns [`ExecutionError::ResourceLimit`] (`stage: "ifds"`) if building
    /// the lazy target-node CSR index over [`Self::reached_node_facts`] exceeds
    /// `u32` index bounds or memory reservation limits.
    #[inline]
    pub fn try_has_any_fact_at(&self, node: InstId) -> Result<bool, ExecutionError> {
        Ok(!self.try_ensure_node_csr()?.indices_at(node).is_empty())
    }

    /// Whether any path edge (including `zero`) reached `node`, queried without
    /// materializing `raw_path_edges` (`#78`, `#99`).
    ///
    /// # Panics
    ///
    /// Panics if building the lazy target-node CSR index exceeds
    /// [`ExecutionError::ResourceLimit`]. Fallible callers should use
    /// [`Self::try_has_any_fact_at`].
    #[must_use]
    #[inline]
    pub fn has_any_fact_at(&self, node: InstId) -> bool {
        self.try_has_any_fact_at(node)
            .unwrap_or_else(|e| panic!("IfdsResult::has_any_fact_at exceeded resource limit: {e}"))
    }

    /// Look up a client fact by its interned `u32` ID.
    #[must_use]
    pub fn fact_by_id(&self, id: u32) -> Option<&D> {
        self.facts.get(id as usize)
    }
}

impl<D: Clone + Eq + Hash> IfdsResult<D> {
    /// Look up the interned `u32` ID of `fact`, if `fact` was interned during tabulation.
    #[must_use]
    pub fn id_of_fact(&self, fact: &D) -> Option<u32> {
        let hash = self.fact_hasher.hash_one(fact);
        self.fact_table
            .find(hash, |&idx| self.facts[idx as usize] == *fact)
            .copied()
    }

    /// Whether at least one non-`zero` fact reached `node`, queried without
    /// materializing `raw_path_edges` (`#78`, `#99`).
    ///
    /// # Panics
    ///
    /// Panics if building the lazy target-node CSR index exceeds
    /// [`ExecutionError::ResourceLimit`]. Resource-bounded callers can
    /// pre-check via [`Self::try_has_any_fact_at`].
    #[must_use]
    pub fn has_non_zero_fact_at(&self, node: InstId, zero: &D) -> bool {
        let nidxs = self.ensure_node_csr().indices_at(node);
        if nidxs.is_empty() {
            return false;
        }
        let zero_id = self.id_of_fact(zero);
        nidxs
            .iter()
            .any(|&ni| Some(self.node_facts[ni as usize].1) != zero_id)
    }

    /// The facts holding at `node` (zero excluded), in first-arrival order (`#99`).
    ///
    /// # Panics
    ///
    /// Panics if building the lazy target-node CSR index exceeds
    /// [`ExecutionError::ResourceLimit`]. Resource-bounded callers can
    /// pre-check via [`Self::try_has_any_fact_at`].
    #[must_use]
    pub fn facts_at(&self, node: InstId, zero: &D) -> Vec<D> {
        let nidxs = self.ensure_node_csr().indices_at(node);
        if nidxs.is_empty() {
            return Vec::new();
        }
        let zero_id = self.id_of_fact(zero);
        let mut out = Vec::with_capacity(nidxs.len());
        for &ni in nidxs {
            let dst_id = self.node_facts[ni as usize].1;
            if Some(dst_id) != zero_id
                && let Some(fact) = self.facts.get(dst_id as usize)
            {
                out.push(fact.clone());
            }
        }
        out
    }

    /// Whether `fact` was propagated to `node` (zero included), queried in
    /// `O(log K)` without materializing `raw_path_edges` (`#99`).
    ///
    /// # Panics
    ///
    /// Panics if building the lazy target-node CSR index exceeds
    /// [`ExecutionError::ResourceLimit`]. Resource-bounded callers can
    /// pre-check via [`Self::try_has_any_fact_at`].
    #[must_use]
    pub fn is_reached(&self, node: InstId, fact: &D) -> bool {
        let Some(id) = self.id_of_fact(fact) else {
            return false;
        };
        let sidxs = self.ensure_node_csr().sorted_indices_at(node);
        let pos = sidxs.partition_point(|&ni| self.node_facts[ni as usize].1 < id);
        sidxs
            .get(pos)
            .is_some_and(|&ni| self.node_facts[ni as usize].1 == id)
    }

    /// Every propagated path edge.
    ///
    /// # Panics
    ///
    /// Panics if materializing the underlying [`RawPathEdge`] slice exceeds
    /// [`ExecutionError::ResourceLimit`]. Resource-bounded callers can
    /// pre-check via [`Self::try_raw_path_edges`].
    pub fn path_edges(&self) -> &[PathEdge<D>] {
        self.path_edges.get_or_init(|| {
            self.ensure_ordered_edges()
                .iter()
                .map(|raw| PathEdge {
                    source_fact: self.facts[raw.source_fact_id as usize].clone(),
                    target_node: raw.target_node,
                    target_fact: self.facts[raw.target_fact_id as usize].clone(),
                })
                .collect()
        })
    }
}

/// The solver. Construct over a module + problem + call-graph oracle,
/// then [`IfdsSolver::solve`] or [`IfdsSolver::solve_with_block_func`].
pub struct IfdsSolver<'m, 'p, P: IfdsProblem, C: CallGraphOracle> {
    module: &'m Module,
    problem: &'p P,
    callgraph: &'p C,
    config: IfdsConfig,
    shared_block_func: Option<&'m [Option<FuncId>]>,
    /// Interned facts table (`u32` id → `P::Fact`).
    facts: Vec<P::Fact>,
    /// Reverse interning index (`P::Fact` hash → `u32` id into `facts`; lookup-only).
    fact_table: HashTable<u32>,
    /// Per-solver randomized SipHash state backing `fact_table`.
    fact_hasher: RandomState,
    /// Interned ID of `problem.zero()` (always `0`).
    zero_id: u32,
}

impl<'m, 'p, P: IfdsProblem, C: CallGraphOracle> IfdsSolver<'m, 'p, P, C> {
    /// Construct a solver over `module`; supergraph slices materialize lazily
    /// per visited function during [`Self::solve`] / [`Self::solve_with_block_func`].
    pub fn new(module: &'m Module, problem: &'p P, callgraph: &'p C, config: IfdsConfig) -> Self {
        let zero = problem.zero();
        let fact_hasher = RandomState::new();
        let zero_hash = fact_hasher.hash_one(&zero);
        let mut facts = Vec::with_capacity(1);
        let mut fact_table = HashTable::with_capacity(1);
        facts.push(zero);
        fact_table.insert_unique(zero_hash, 0, |&idx| {
            fact_hasher.hash_one(&facts[idx as usize])
        });
        IfdsSolver {
            module,
            problem,
            callgraph,
            config,
            shared_block_func: None,
            facts,
            fact_table,
            fact_hasher,
            zero_id: 0,
        }
    }

    /// Attach a prebuilt `BlockId::index() -> Option<FuncId>` slice (such as
    /// [`crate::module_link::ModuleLinkTable::block_func_slice`]) to avoid
    /// rebuilding `block_func` (`#78`).
    #[must_use]
    pub fn with_block_func(mut self, block_func: &'m [Option<FuncId>]) -> Self {
        self.shared_block_func = Some(block_func);
        self
    }

    /// Run tabulation to the fixed point and return the reachability result,
    /// executing **uncancelled** (`config.cancel` is forced to `None`).
    ///
    /// Use [`Self::try_solve`] when cooperative [`CancelToken`] cancellation
    /// or checked [`ExecutionError::ResourceLimit`] handling is needed.
    ///
    /// # Panics
    ///
    /// Panics only if internal `u32` solver arenas overflow
    /// ([`ExecutionError::ResourceLimit`]). Fallible callers should use
    /// [`Self::try_solve`].
    #[must_use]
    pub fn solve(self) -> IfdsResult<P::Fact> {
        let shared = self.shared_block_func;
        self.solve_with_block_func(shared)
    }

    /// Run tabulation sharing an optional prebuilt `block_func` slice (`#78`),
    /// executing **uncancelled** (`config.cancel` is forced to `None`).
    ///
    /// Use [`Self::try_solve`] (after [`Self::with_block_func`]) or
    /// [`Self::try_solve_with_block_func`] when cooperative [`CancelToken`]
    /// cancellation or checked [`ExecutionError::ResourceLimit`] handling is
    /// needed.
    ///
    /// # Panics
    ///
    /// Panics only if internal `u32` solver arenas overflow
    /// ([`ExecutionError::ResourceLimit`]). Fallible callers should use
    /// [`Self::try_solve`] or [`Self::try_solve_with_block_func`].
    #[must_use]
    pub fn solve_with_block_func(
        mut self,
        block_func: Option<&[Option<FuncId>]>,
    ) -> IfdsResult<P::Fact> {
        self.config.cancel = None;
        match self.try_solve_with_block_func(block_func) {
            Ok(outcome) => outcome.into_value(),
            Err(err) => panic!(
                "IfdsSolver::solve exceeded internal resource limit (use try_solve to handle): {err}"
            ),
        }
    }

    /// Fallible, cancellable IFDS entrypoint returning [`Outcome::budget_exceeded`]
    /// when [`IfdsResult::is_capped`] is `true` and [`Outcome::complete`]
    /// otherwise.
    ///
    /// Polls `config.cancel` at solver entry, across Phase-1 balanced worklists,
    /// global-lane replay, summary/return joins, and Phase-2 unbalanced return
    /// worklists (including when [`Self::with_block_func`] is attached).
    ///
    /// # Errors
    ///
    /// - [`ExecutionError::Cancelled`] if `config.cancel` is triggered.
    /// - [`ExecutionError::ResourceLimit`] (`stage: "ifds"`) if any internal
    ///   `u32` vertex, anchor, fact, or CSR arena overflows.
    pub fn try_solve(self) -> Result<Outcome<IfdsResult<P::Fact>>, ExecutionError> {
        let shared = self.shared_block_func;
        self.try_solve_with_block_func(shared)
    }

    /// Fallible, cancellable counterpart to [`Self::solve_with_block_func`].
    ///
    /// # Errors
    ///
    /// Returns [`ExecutionError::Cancelled`] if `config.cancel` is triggered,
    /// or [`ExecutionError::ResourceLimit`] (`stage: "ifds"`) on internal
    /// `u32` arena overflow.
    pub fn try_solve_with_block_func(
        self,
        block_func: Option<&[Option<FuncId>]>,
    ) -> Result<Outcome<IfdsResult<P::Fact>>, ExecutionError> {
        check_cancel(self.config.cancel.as_ref())?;
        let chosen_bf = block_func.or(self.shared_block_func);
        let graph = Supergraph::try_new(self.module, chosen_bf, self.config.cancel.as_ref())?;
        let state = TabulationState::new(
            self.module,
            self.problem,
            self.callgraph,
            self.config,
            graph,
            self.facts,
            self.fact_table,
            self.fact_hasher,
            self.zero_id,
        );
        let res = state.try_run()?;
        if res.is_capped() {
            let steps = res.steps_taken();
            Ok(Outcome::budget_exceeded(res, steps))
        } else {
            Ok(Outcome::complete(res))
        }
    }
}

#[cfg(test)]
mod anchor_and_csr_tests;
#[cfg(test)]
mod factored_tests;
#[cfg(test)]
mod global_lane_tests;
#[cfg(test)]
mod join_replay_tests;
#[cfg(test)]
mod quotient_tests;
#[cfg(test)]
mod sparse_tests;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod two_phase_tests;
