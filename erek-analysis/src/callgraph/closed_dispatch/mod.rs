//! Whole-module closed class, method, object-singleton, lexical-scope, and
//! reactive reactive state dispatch index (`#84`, `#97`).
//!
//! Precomputes in strictly monotone, non-recursive passes — followed by
//! fixed-point deflationary verification — which call sites in [`CallGraph`]
//! have a provably closed, un-monkey-patched internal callee set.

mod eval;
mod harvest;
mod param_flow;
mod pta_sealing;
mod reactive_sealing;
mod sealing;
#[cfg(test)]
mod tests;

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use erek_ir::collections::BitSet;
use erek_ir::op::SuperKey;
use erek_ir::query::{ConstPropKey, const_id_of, resolve_const_prop_key};
use erek_ir::usedef::ModuleUses;
use erek_ir::{CallKind, ClassId, FuncId, InstId, LexEnvKind, Module, Op, Sym, ValueDef, ValueId};

use self::eval::{
    ClosedClassInfo, ClosedEvalCtx, ClosedEvalMemo, ClosedProvItem, ClosedSelfSlot, ClosedSuperRef,
    MAX_CLASS_HIERARCHY, MAX_CLOSED_PROV, SdkBaseKind, TrackedClosedCalls,
    edge_is_pruned_exceptional, eval_closed_prov_iter, is_clean_external_base_val,
    is_fresh_plain_alloc_val, is_nullish_const_val, is_subclass_or_eq, merge_closed_prov_set,
    peel_closure_func_val, plain_alloc_inst_id,
};
pub use self::eval::{func_or_lit_defines_prop, is_closed_local_cb_arg};
use self::harvest::{
    ClosedHarvest, PlainContainerEntry, WrapperEscapeSite, unique_home_owner,
    unique_inst_or_ctor_class,
};
use crate::callgraph::CallGraph;
use crate::callgraph::reactive::{ReactiveModelIndex, ReactiveWrapperKind, WrapperMethodOp};
use crate::control::CoroutineIndex;
use crate::dataflow::alias::Rung1AliasOracle;
use crate::dataflow::callable::{ParamBinding, definitely_not_callable, param_binding};
use crate::dataflow::heap::{AllocSiteSet, Rung0AliasOracle, peel_movs};
use crate::dataflow::ifds::CallGraphOracle;
use crate::dataflow::lex_env::StaticLexEnvIndex;
use crate::dataflow::pta::Rung2AliasOracle;
use crate::execution::{CancelToken, ExecutionError, SolverBudget, check_cancel};
use crate::module_link::{ModuleLinkTable, ModuleSlotRef};

/// Default safety step budget for [`ClosedDispatchIndex`] sparse fixed-point
/// sub-solvers (`50,000,000` steps — roughly two orders of magnitude above
/// large `58,000+`-function bundles while defending against pathological bombs).
pub const DEFAULT_CLOSED_DISPATCH_STEP_BUDGET: usize = 50_000_000;

/// Convergence and budget status recorded on a [`ClosedDispatchIndex`] (`#166`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ClosedDispatchStatus {
    /// Initial placeholder state before solver execution finishes.
    #[default]
    NotBuilt,
    /// All sparse fixed-point sub-solvers converged within the configured budget.
    Converged,
    /// The step budget was exceeded; unmodeled call reopening and parameter-flow
    /// summaries degraded conservatively to their sound fallback floors.
    BudgetFallback {
        /// Total solver steps charged when the budget fallback triggered.
        steps: usize,
    },
    /// Deflationary provenance verification exhausted its fixed iteration cap
    /// before reaching a verified fixed point and fell back conservatively to
    /// `base_closed_callees`.
    RoundLimitFallback,
}

impl ClosedDispatchStatus {
    /// Return `true` when [`ClosedDispatchIndex`] converged completely
    /// ([`Self::Converged`]).
    #[must_use]
    #[inline]
    pub const fn is_converged(&self) -> bool {
        matches!(self, Self::Converged)
    }

    /// Return `true` when [`ClosedDispatchIndex`] degraded at its step budget
    /// ([`Self::BudgetFallback`]).
    #[must_use]
    #[inline]
    pub const fn is_budget_fallback(&self) -> bool {
        matches!(self, Self::BudgetFallback { .. })
    }

    /// Return `true` when [`ClosedDispatchIndex`] hit its fixed provenance
    /// verification round cap and fell back conservatively to
    /// `base_closed_callees` ([`Self::RoundLimitFallback`]).
    #[must_use]
    #[inline]
    pub const fn is_round_limit_fallback(&self) -> bool {
        matches!(self, Self::RoundLimitFallback)
    }

    /// Return `true` when [`ClosedDispatchIndex`] degraded conservatively due
    /// to either step-budget exhaustion ([`Self::BudgetFallback`]) or fixed
    /// round-limit truncation ([`Self::RoundLimitFallback`]).
    #[must_use]
    #[inline]
    pub const fn is_fallback(&self) -> bool {
        matches!(self, Self::BudgetFallback { .. } | Self::RoundLimitFallback)
    }

    /// Return `Some(steps)` when [`Self::BudgetFallback`], or `None` otherwise.
    #[must_use]
    #[inline]
    pub const fn fallback_steps(&self) -> Option<usize> {
        match *self {
            Self::BudgetFallback { steps } => Some(steps),
            Self::NotBuilt | Self::Converged | Self::RoundLimitFallback => None,
        }
    }
}

/// Step-budget configuration passed to [`ClosedDispatchIndex::try_build`] and
/// [`ClosedDispatchIndex::try_build_with_reactive`] (`#166`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ClosedDispatchBudget {
    /// Maximum solver steps before degrading conservatively to
    /// [`ClosedDispatchStatus::BudgetFallback`] (`None` = unbounded).
    pub max_steps: Option<usize>,
}

/// Point-aware allocation-site oracle consumed by [`ClosedDispatchIndex`] (`#97`).
pub trait ClosedDispatchOracle {
    /// Return the allocation-site set of `value` at `at` ONLY when the answer
    /// is complete, balanced, and free of unknown aliases (`precise_for_keying`).
    fn precise_sites_at(&self, value: ValueId, at: InstId) -> Option<AllocSiteSet>;

    /// Return the may-alias allocation-site set of `value` at `at` when complete
    /// modulo the recorded call graph (`complete_for_resolution`).
    fn may_sites_at(&self, value: ValueId, at: InstId) -> Option<AllocSiteSet> {
        self.precise_sites_at(value, at)
    }

    /// Whether objects allocated at `site` may escape to the host / external callers
    /// (`Some(false)` when whole-module uncapped PTA proves `site` never escapes
    /// to external code; `None` when unavailable).
    fn site_may_escape_to_host(&self, _site: InstId) -> Option<bool> {
        None
    }

    /// Return the concrete keyed allocation sites that `value` at `at` may point
    /// to across all reachable activations, ignoring `has_unknown` when whole-module
    /// uncapped PTA covered the owning function (`None` when unavailable).
    fn known_sites_ignoring_unknown(&self, _value: ValueId, _at: InstId) -> Option<AllocSiteSet> {
        None
    }

    /// Whether all site queries on `self` ignore `at: InstId` and depend solely
    /// on `value: ValueId`, allowing callers to memoize answers per [`ValueId`].
    fn is_location_independent(&self) -> bool {
        false
    }
}

/// Zero-state [`ClosedDispatchOracle`] implementation when no alias oracle has
/// been constructed.
#[derive(Clone, Copy, Debug, Default)]
pub struct NoAliasOracle;

impl ClosedDispatchOracle for NoAliasOracle {
    fn precise_sites_at(&self, _value: ValueId, _at: InstId) -> Option<AllocSiteSet> {
        None
    }

    fn may_sites_at(&self, _value: ValueId, _at: InstId) -> Option<AllocSiteSet> {
        None
    }

    fn is_location_independent(&self) -> bool {
        true
    }
}

impl ClosedDispatchOracle for Rung0AliasOracle<'_> {
    fn precise_sites_at(&self, value: ValueId, _at: InstId) -> Option<AllocSiteSet> {
        let info = self.resolve(value);
        (!info.has_unknown && !info.sites.is_empty()).then_some(info.sites)
    }

    fn may_sites_at(&self, value: ValueId, _at: InstId) -> Option<AllocSiteSet> {
        let info = self.resolve(value);
        (!info.has_unknown).then_some(info.sites)
    }

    fn is_location_independent(&self) -> bool {
        true
    }
}

impl ClosedDispatchOracle for Rung1AliasOracle<'_> {
    fn precise_sites_at(&self, value: ValueId, at: InstId) -> Option<AllocSiteSet> {
        let ans = self.query(value, at);
        (ans.precise_for_keying() && !ans.sites.is_empty()).then_some(ans.sites)
    }

    fn may_sites_at(&self, value: ValueId, at: InstId) -> Option<AllocSiteSet> {
        let ans = self.query(value, at);
        ans.complete_for_resolution().then_some(ans.sites)
    }
}

impl ClosedDispatchOracle for Rung2AliasOracle<'_> {
    fn precise_sites_at(&self, value: ValueId, at: InstId) -> Option<AllocSiteSet> {
        let ans = self.query(value, at);
        (ans.precise_for_keying() && !ans.sites.is_empty()).then_some(ans.sites)
    }

    fn may_sites_at(&self, value: ValueId, at: InstId) -> Option<AllocSiteSet> {
        let ans = self.query(value, at);
        ans.complete_for_resolution().then_some(ans.sites)
    }

    fn site_may_escape_to_host(&self, site: InstId) -> Option<bool> {
        self.rung2_site_may_escape_to_host(site)
    }

    fn known_sites_ignoring_unknown(&self, value: ValueId, _at: InstId) -> Option<AllocSiteSet> {
        self.rung2_known_sites_ignoring_unknown(value)
    }

    fn is_location_independent(&self) -> bool {
        true
    }
}

/// Whole-module closed class/method/singleton/reactive dispatch index (`#84`, `#97`).
#[derive(Clone)]
pub struct ClosedDispatchIndex {
    closed_calls: Box<[u64]>,
    resolved_callees: BTreeMap<InstId, Vec<FuncId>>,
    lex_explicit_readers: HashMap<(InstId, u16), Vec<(FuncId, ValueId)>>,
    unsealed_lex_env_sites: HashSet<InstId>,
    has_pta_unmodeled_hazard: bool,
    pta_unmodeled_reopened_calls: BitSet,
    reopened_call_count: usize,
    steps_taken: usize,
    status: ClosedDispatchStatus,
    bound_static_tables: crate::callgraph::BoundStaticTypeTables,
}

impl std::fmt::Debug for ClosedDispatchIndex {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ClosedDispatchIndex")
            .field("closed_calls", &self.closed_calls)
            .field("resolved_callees", &self.resolved_callees)
            .field("lex_explicit_readers", &self.lex_explicit_readers)
            .field("unsealed_lex_env_sites", &self.unsealed_lex_env_sites)
            .field("has_pta_unmodeled_hazard", &self.has_pta_unmodeled_hazard)
            .field(
                "pta_unmodeled_reopened_calls",
                &self.pta_unmodeled_reopened_calls,
            )
            .field("reopened_call_count", &self.reopened_call_count)
            .field("steps_taken", &self.steps_taken)
            .field("status", &self.status)
            .finish()
    }
}

impl PartialEq for ClosedDispatchIndex {
    fn eq(&self, other: &Self) -> bool {
        self.closed_calls == other.closed_calls
            && self.resolved_callees == other.resolved_callees
            && self.lex_explicit_readers == other.lex_explicit_readers
            && self.unsealed_lex_env_sites == other.unsealed_lex_env_sites
            && self.has_pta_unmodeled_hazard == other.has_pta_unmodeled_hazard
            && self.pta_unmodeled_reopened_calls == other.pta_unmodeled_reopened_calls
            && self.steps_taken == other.steps_taken
            && self.status == other.status
    }
}

impl Eq for ClosedDispatchIndex {}

impl ClosedDispatchIndex {
    /// Convenience constructor building [`StaticLexEnvIndex`], [`CoroutineIndex`],
    /// [`ReactiveModelIndex`], and `has_dyn_global_store` automatically (`#97`).
    /// Convenience constructor building [`StaticLexEnvIndex`], [`CoroutineIndex`],
    /// and `has_dyn_global_store` automatically while accepting a caller-supplied
    /// [`ReactiveModelIndex`].
    #[must_use]
    pub fn build_default_with_reactive(
        module: &Module,
        links: &ModuleLinkTable,
        reactive: &ReactiveModelIndex,
        callgraph: &CallGraph,
        oracle: &dyn ClosedDispatchOracle,
        harness_fid: Option<FuncId>,
    ) -> Self {
        let static_lex_env = StaticLexEnvIndex::build(module, links);
        let coroutine_idx = CoroutineIndex::build(module);
        let has_dyn_global_store = scan_has_dyn_global_store(module);
        Self::build_with_reactive(
            module,
            links,
            &static_lex_env,
            &coroutine_idx,
            reactive,
            callgraph,
            oracle,
            harness_fid,
            has_dyn_global_store,
        )
    }

    /// Build [`ClosedDispatchIndex`] using default ECMAScript accessor harvesting
    /// ([`ReactiveModelIndex::from_es_accessors_with_links_and_lex_env`]).
    #[must_use]
    pub fn build_default(
        module: &Module,
        links: &ModuleLinkTable,
        callgraph: &CallGraph,
        oracle: &dyn ClosedDispatchOracle,
        harness_fid: Option<FuncId>,
    ) -> Self {
        let static_lex_env = StaticLexEnvIndex::build(module, links);
        let coroutine_idx = CoroutineIndex::build(module);
        let reactive = ReactiveModelIndex::from_es_accessors_with_links_and_lex_env(
            module,
            links,
            &static_lex_env,
        );
        let has_dyn_global_store = scan_has_dyn_global_store(module);
        Self::build_with_reactive(
            module,
            links,
            &static_lex_env,
            &coroutine_idx,
            &reactive,
            callgraph,
            oracle,
            harness_fid,
            has_dyn_global_store,
        )
    }

    /// Build [`ClosedDispatchIndex`] reusing caller-supplied [`StaticLexEnvIndex`]
    /// and [`CoroutineIndex`] (`#97`).
    #[expect(
        clippy::too_many_arguments,
        reason = "canonical pre-indexed analysis tables shared with erek-taint and PTA"
    )]
    #[must_use]
    pub fn build(
        module: &Module,
        links: &ModuleLinkTable,
        static_lex_env: &StaticLexEnvIndex,
        coroutine_idx: &CoroutineIndex,
        callgraph: &CallGraph,
        oracle: &dyn ClosedDispatchOracle,
        harness_fid: Option<FuncId>,
        has_dyn_global_store: bool,
    ) -> Self {
        let reactive = ReactiveModelIndex::from_es_accessors_with_links_and_lex_env(
            module,
            links,
            static_lex_env,
        );
        Self::build_with_reactive(
            module,
            links,
            static_lex_env,
            coroutine_idx,
            &reactive,
            callgraph,
            oracle,
            harness_fid,
            has_dyn_global_store,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "canonical pre-indexed analysis tables shared with erek-taint and PTA"
    )]
    /// Fallible, cancellable constructor building [`ClosedDispatchIndex`] using
    /// default ECMAScript accessor harvesting while enforcing `budget` and
    /// cooperative `cancel` polling (`#166`).
    ///
    /// # Errors
    ///
    /// Returns [`ExecutionError::Cancelled`] immediately if `cancel` triggers.
    pub fn try_build(
        module: &Module,
        links: &ModuleLinkTable,
        static_lex_env: &StaticLexEnvIndex,
        coroutine_idx: &CoroutineIndex,
        callgraph: &CallGraph,
        oracle: &dyn ClosedDispatchOracle,
        harness_fid: Option<FuncId>,
        has_dyn_global_store: bool,
        budget: ClosedDispatchBudget,
        cancel: Option<&CancelToken>,
    ) -> Result<Self, ExecutionError> {
        check_cancel(cancel)?;
        let reactive = ReactiveModelIndex::from_es_accessors_with_links_and_lex_env(
            module,
            links,
            static_lex_env,
        );
        Self::try_build_with_reactive(
            module,
            links,
            static_lex_env,
            coroutine_idx,
            &reactive,
            callgraph,
            oracle,
            harness_fid,
            has_dyn_global_store,
            budget,
            cancel,
        )
    }

    /// Build [`ClosedDispatchIndex`] reusing precomputed [`StaticLexEnvIndex`],
    /// [`CoroutineIndex`], and [`ReactiveModelIndex`] tables (`#97`).
    #[expect(
        clippy::too_many_arguments,
        reason = "canonical pre-indexed analysis tables shared with erek-taint and PTA"
    )]
    #[must_use]
    pub fn build_with_reactive(
        module: &Module,
        links: &ModuleLinkTable,
        static_lex_env: &StaticLexEnvIndex,
        coroutine_idx: &CoroutineIndex,
        reactive: &ReactiveModelIndex,
        callgraph: &CallGraph,
        oracle: &dyn ClosedDispatchOracle,
        harness_fid: Option<FuncId>,
        has_dyn_global_store: bool,
    ) -> Self {
        Self::build_with_reactive_and_static_tables(
            module,
            links,
            static_lex_env,
            coroutine_idx,
            reactive,
            callgraph,
            oracle,
            harness_fid,
            has_dyn_global_store,
            None,
        )
    }

    /// Fallible, cancellable constructor building [`ClosedDispatchIndex`] reusing
    /// precomputed [`StaticLexEnvIndex`], [`CoroutineIndex`], and
    /// [`ReactiveModelIndex`] tables while enforcing `budget` and cooperative
    /// `cancel` polling (`#166`).
    ///
    /// # Errors
    ///
    /// Returns [`ExecutionError::Cancelled`] immediately if `cancel` triggers.
    #[expect(
        clippy::too_many_arguments,
        reason = "canonical pre-indexed analysis tables shared with erek-taint and PTA"
    )]
    pub fn try_build_with_reactive(
        module: &Module,
        links: &ModuleLinkTable,
        static_lex_env: &StaticLexEnvIndex,
        coroutine_idx: &CoroutineIndex,
        reactive: &ReactiveModelIndex,
        callgraph: &CallGraph,
        oracle: &dyn ClosedDispatchOracle,
        harness_fid: Option<FuncId>,
        has_dyn_global_store: bool,
        budget: ClosedDispatchBudget,
        cancel: Option<&CancelToken>,
    ) -> Result<Self, ExecutionError> {
        Self::try_build_with_reactive_and_static_tables(
            module,
            links,
            static_lex_env,
            coroutine_idx,
            reactive,
            callgraph,
            oracle,
            harness_fid,
            has_dyn_global_store,
            None,
            None,
            budget,
            cancel,
        )
    }

    /// Uncancelled convenience wrapper around [`Self::try_build_with_facts`]
    /// using [`ClosedDispatchBudget::default`].
    #[must_use]
    pub fn build_with_facts(
        module: &Module,
        facts: &crate::facts::ModuleFacts,
        reactive_override: Option<&ReactiveModelIndex>,
        callgraph: &CallGraph,
        oracle: &dyn ClosedDispatchOracle,
        harness_fid: Option<FuncId>,
        has_dyn_global_store: bool,
    ) -> Self {
        Self::try_build_with_facts(
            module,
            facts,
            reactive_override,
            callgraph,
            oracle,
            harness_fid,
            has_dyn_global_store,
            ClosedDispatchBudget::default(),
            None,
        )
        .unwrap_or_else(|e| unreachable!("uncancelled ClosedDispatchIndex build returned {e}"))
    }

    /// Fallible, cancellable constructor building [`ClosedDispatchIndex`] from
    /// pre-indexed [`crate::bridge::ModuleFacts`].
    ///
    /// When `facts.matches_module(module)` holds, reuses `facts.links()`,
    /// `facts.uses()`, `facts.static_lex_env()`, `facts.coroutines()`, and
    /// `reactive_override.or_else(|| facts.reactive_model().map(Arc::as_ref))`
    /// directly without rebuilding whole-module tables; when `facts` was built
    /// for a different [`crate::bridge::ModuleShape`], falls back cleanly to
    /// constructing fresh tables for `module`.
    ///
    /// # Errors
    ///
    /// Returns [`ExecutionError::Cancelled`] immediately if `cancel` triggers.
    #[expect(
        clippy::too_many_arguments,
        reason = "canonical pre-indexed analysis tables shared with erek-taint and PTA"
    )]
    pub fn try_build_with_facts(
        module: &Module,
        facts: &crate::facts::ModuleFacts,
        reactive_override: Option<&ReactiveModelIndex>,
        callgraph: &CallGraph,
        oracle: &dyn ClosedDispatchOracle,
        harness_fid: Option<FuncId>,
        has_dyn_global_store: bool,
        budget: ClosedDispatchBudget,
        cancel: Option<&CancelToken>,
    ) -> Result<Self, ExecutionError> {
        check_cancel(cancel)?;
        if facts.matches_module(module)
            && facts.links().matches_requested_harness(module, harness_fid)
        {
            let links = facts.links();
            let static_lex_env = facts.static_lex_env().as_ref();
            let coroutine_idx = facts.coroutines().as_ref();
            let scoped_uses = facts.scoped_uses_for_validated_module(module);
            let owned_reactive;
            let reactive: &ReactiveModelIndex = match reactive_override
                .or_else(|| facts.reactive_model().map(std::sync::Arc::as_ref))
            {
                Some(r) => r,
                None => {
                    owned_reactive = ReactiveModelIndex::from_es_accessors_with_links_and_lex_env(
                        module,
                        links,
                        static_lex_env,
                    );
                    check_cancel(cancel)?;
                    &owned_reactive
                }
            };
            let built = Self::try_build_with_reactive_and_static_tables(
                module,
                links,
                static_lex_env,
                coroutine_idx,
                reactive,
                callgraph,
                oracle,
                harness_fid,
                has_dyn_global_store,
                None,
                scoped_uses.as_uses(),
                budget,
                cancel,
            )?;
            scoped_uses.commit();
            return Ok(built);
        }

        let links =
            ModuleLinkTable::build_with_policy_chain(module, harness_fid, facts.policy_chain());
        check_cancel(cancel)?;
        let static_lex_env = StaticLexEnvIndex::build(module, &links);
        check_cancel(cancel)?;
        let coroutine_idx = CoroutineIndex::build(module);
        check_cancel(cancel)?;
        let owned_reactive;
        let reactive: &ReactiveModelIndex = match reactive_override {
            Some(r) => r,
            None => {
                owned_reactive = ReactiveModelIndex::from_es_accessors_with_links_and_lex_env(
                    module,
                    &links,
                    &static_lex_env,
                );
                check_cancel(cancel)?;
                &owned_reactive
            }
        };
        Self::try_build_with_reactive_and_static_tables(
            module,
            &links,
            &static_lex_env,
            &coroutine_idx,
            reactive,
            callgraph,
            oracle,
            harness_fid,
            has_dyn_global_store,
            None,
            None,
            budget,
            cancel,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal constructor reusing an already-validated SharedStaticTypeTables snapshot"
    )]
    #[must_use]
    pub(crate) fn build_with_reactive_and_static_tables(
        module: &Module,
        links: &ModuleLinkTable,
        static_lex_env: &StaticLexEnvIndex,
        coroutine_idx: &CoroutineIndex,
        reactive: &ReactiveModelIndex,
        callgraph: &CallGraph,
        oracle: &dyn ClosedDispatchOracle,
        harness_fid: Option<FuncId>,
        has_dyn_global_store: bool,
        prevalidated_static_tables: Option<
            std::sync::Arc<crate::callgraph::SharedStaticTypeTables>,
        >,
    ) -> Self {
        Self::try_build_with_reactive_and_static_tables(
            module,
            links,
            static_lex_env,
            coroutine_idx,
            reactive,
            callgraph,
            oracle,
            harness_fid,
            has_dyn_global_store,
            prevalidated_static_tables,
            None,
            ClosedDispatchBudget::default(),
            None,
        )
        .unwrap_or_else(|e| unreachable!("uncancelled ClosedDispatchIndex build returned {e}"))
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal fallible constructor reusing an already-validated SharedStaticTypeTables snapshot"
    )]
    pub(crate) fn try_build_with_reactive_and_static_tables(
        module: &Module,
        links: &ModuleLinkTable,
        static_lex_env: &StaticLexEnvIndex,
        coroutine_idx: &CoroutineIndex,
        reactive: &ReactiveModelIndex,
        callgraph: &CallGraph,
        oracle: &dyn ClosedDispatchOracle,
        harness_fid: Option<FuncId>,
        mut has_dyn_global_store: bool,
        prevalidated_static_tables: Option<
            std::sync::Arc<crate::callgraph::SharedStaticTypeTables>,
        >,
        prebuilt_uses: Option<&ModuleUses>,
        budget: ClosedDispatchBudget,
        cancel: Option<&CancelToken>,
    ) -> Result<Self, ExecutionError> {
        check_cancel(cancel)?;
        let mut solver_budget = SolverBudget::new(budget.max_steps, cancel);
        let _ = solver_budget.tick()?;
        let owned_uses;
        let uses: &ModuleUses = match prebuilt_uses {
            Some(u) => u,
            None => {
                owned_uses = ModuleUses::build(module);
                &owned_uses
            }
        };
        check_cancel(cancel)?;

        let n_insts = module.insts.len();
        let harness_fid = harness_fid.or_else(|| {
            (0..module.functions.len())
                .map(|fi| FuncId::new(fi as u32))
                .find(|&fid| crate::module_link::is_synthetic_harness_func(module, fid, None))
        });
        let mut harvest = ClosedHarvest::build(
            module,
            uses,
            links,
            static_lex_env,
            coroutine_idx,
            reactive,
            callgraph,
            oracle,
            harness_fid,
            has_dyn_global_store,
            &mut solver_budget,
        )?;
        has_dyn_global_store |= harvest.has_dyn_global_store;
        let has_pta_unmodeled_hazard = !harvest.pta_unmodeled_unsealed_ctors.is_empty();
        harvest.pta_unmodeled_reopened_calls = param_flow::compute_pta_unmodeled_reopened_calls(
            module,
            uses,
            links,
            static_lex_env,
            callgraph,
            oracle,
            harness_fid,
            &harvest.pta_unmodeled_unsealed_ctors,
            &mut solver_budget,
        )?;
        let classes = std::mem::take(&mut harvest.classes);
        let static_tables =
            prevalidated_static_tables.unwrap_or_else(|| callgraph.shared_static_tables(module));
        let mut round_state =
            RoundState::new(module, uses, harvest_ref(&harvest), classes, static_tables);

        let mut base_closed_callees: BTreeMap<InstId, Vec<FuncId>> = BTreeMap::new();
        let mut base_closed_bits = BitSet::new(n_insts);
        for (call_iid, edge) in callgraph.sites() {
            let pre_complete = edge.resolution_complete
                && !harvest
                    .pta_unmodeled_reopened_calls
                    .contains(call_iid.index());
            if pre_complete {
                let callees = callgraph.callees_of_call_at(call_iid);
                if !callees.is_empty()
                    && callees.iter().all(|&f| {
                        module
                            .func(f)
                            .is_some_and(|fd| !fd.is_external && !fd.blocks.is_empty())
                    })
                {
                    base_closed_bits.set(call_iid.index());
                    base_closed_callees.insert(call_iid, callees.to_vec());
                }
            }
        }
        let mut call_closed_callees = base_closed_callees.clone();
        let mut call_closed_bits = base_closed_bits.clone();

        // Phase 1: Monotone outer rounds stabilizing closed provenance + candidate call sites.
        let mut phase1_converged = false;
        let mut prev_prov_converged = false;
        if !solver_budget.is_exhausted() {
            for _round in 0..8 {
                if !solver_budget.charge(callgraph.site_count().max(1))? {
                    break;
                }
                let prov_converged = if _round > 0 && prev_prov_converged {
                    let mut ticks_ok = true;
                    for _ in 0..round_state.last_prov_iters {
                        if !solver_budget.tick()? {
                            ticks_ok = false;
                            break;
                        }
                    }
                    ticks_ok
                } else {
                    round_state.stabilize_provenance(
                        module,
                        uses,
                        links,
                        static_lex_env,
                        coroutine_idx,
                        reactive,
                        callgraph,
                        oracle,
                        harness_fid,
                        has_dyn_global_store,
                        &harvest,
                        &call_closed_callees,
                        &call_closed_bits,
                        &mut solver_budget,
                    )?
                };
                if solver_budget.is_exhausted() {
                    break;
                }
                let (next_calls, next_bits) = round_state.certify_all_calls(
                    module,
                    uses,
                    links,
                    static_lex_env,
                    coroutine_idx,
                    reactive,
                    callgraph,
                    oracle,
                    harness_fid,
                    &harvest,
                    &base_closed_callees,
                    &base_closed_bits,
                    &call_closed_callees,
                    &call_closed_bits,
                );
                if prov_converged && next_calls == call_closed_callees {
                    phase1_converged = true;
                    break;
                }
                round_state.memo.borrow_mut().clear();
                prev_prov_converged = prov_converged
                    && round_state
                        .can_reuse_stabilized_provenance(&call_closed_callees, &next_calls);
                call_closed_callees = next_calls;
                call_closed_bits = next_bits;
            }
        }

        // Phase 2: Post-deflation grounded fixed-point verification (`#97(b)`).
        // Recomputes all provenance tables from scratch (`reset_derived_provenance`)
        // to fixed point for the current `call_closed_callees` before re-certifying
        // every provisionally closed call site, repeating until no call is withdrawn.
        // When Phase 1 already converged (`phase1_converged`), `round_state` was already
        // stabilized from scratch for `call_closed_callees` and every non-base call site
        // certified identically, so Phase 2 is already satisfied.
        let mut verified = phase1_converged && !solver_budget.is_exhausted();
        if !phase1_converged && !solver_budget.is_exhausted() {
            for _verify_round in 0..8 {
                if !solver_budget.charge(callgraph.site_count().max(1))? {
                    break;
                }
                let prov_converged = round_state.stabilize_provenance(
                    module,
                    uses,
                    links,
                    static_lex_env,
                    coroutine_idx,
                    reactive,
                    callgraph,
                    oracle,
                    harness_fid,
                    has_dyn_global_store,
                    &harvest,
                    &call_closed_callees,
                    &call_closed_bits,
                    &mut solver_budget,
                )?;
                if solver_budget.is_exhausted() {
                    break;
                }
                let eval_ctx = round_state.eval_ctx(
                    module,
                    uses,
                    links,
                    static_lex_env,
                    coroutine_idx,
                    reactive,
                    callgraph,
                    oracle,
                    harness_fid,
                    &harvest,
                    TrackedClosedCalls::new(&call_closed_callees, &call_closed_bits, None),
                );
                let mut next_verified = base_closed_callees.clone();
                let mut next_verified_bits = base_closed_bits.clone();
                let mut shrunk = false;
                for (&call_iid, prev_callees) in &call_closed_callees {
                    if base_closed_bits.contains(call_iid.index()) {
                        continue;
                    }
                    if harvest
                        .pta_unmodeled_reopened_calls
                        .contains(call_iid.index())
                    {
                        shrunk = true;
                        continue;
                    }
                    let Some(edge) = callgraph.edge_at(call_iid) else {
                        shrunk = true;
                        continue;
                    };
                    let base_cals = callgraph.callees_of_call_at(call_iid);
                    match certify_call_site_callees(&eval_ctx, call_iid, edge.caller, base_cals) {
                        Some(certified) if certified == *prev_callees => {
                            next_verified_bits.set(call_iid.index());
                            next_verified.insert(call_iid, certified);
                        }
                        _ => {
                            shrunk = true;
                        }
                    }
                }
                call_closed_callees = next_verified;
                call_closed_bits = next_verified_bits;
                if prov_converged && !shrunk {
                    verified = true;
                    break;
                }
            }
        }
        if !verified {
            call_closed_callees = base_closed_callees;
        }
        if solver_budget.is_exhausted() && has_pta_unmodeled_hazard {
            param_flow::reopen_all_non_harness_calls(
                module,
                harness_fid,
                &mut harvest.pta_unmodeled_reopened_calls,
            );
            call_closed_callees.retain(|call_iid, _| {
                !harvest
                    .pta_unmodeled_reopened_calls
                    .contains(call_iid.index())
            });
        }

        let mut closed_calls = vec![0u64; n_insts.div_ceil(64)].into_boxed_slice();
        for &call_iid in call_closed_callees.keys() {
            let idx = call_iid.index();
            if let Some(w) = closed_calls.get_mut(idx >> 6) {
                *w |= 1u64 << (idx & 63);
            }
        }

        let reopened_call_count = harvest.pta_unmodeled_reopened_calls.count_ones();
        let steps_taken = solver_budget.steps_taken();
        let status = if solver_budget.is_exhausted() {
            ClosedDispatchStatus::BudgetFallback { steps: steps_taken }
        } else if !verified {
            ClosedDispatchStatus::RoundLimitFallback
        } else {
            ClosedDispatchStatus::Converged
        };

        let bound_static_tables =
            crate::callgraph::BoundStaticTypeTables::new(module, round_state.static_tables);
        check_cancel(cancel)?;

        Ok(Self {
            closed_calls,
            resolved_callees: call_closed_callees,
            lex_explicit_readers: harvest.lex_explicit_readers,
            unsealed_lex_env_sites: harvest.unsealed_lex_env_sites,
            has_pta_unmodeled_hazard,
            pta_unmodeled_reopened_calls: harvest.pta_unmodeled_reopened_calls,
            reopened_call_count,
            steps_taken,
            status,
            bound_static_tables,
        })
    }

    /// Whether `call` has a certified closed internal callee set.
    #[must_use]
    #[inline]
    pub fn is_call_closed(&self, call: InstId) -> bool {
        let idx = call.index();
        self.closed_calls
            .get(idx >> 6)
            .is_some_and(|w| ((w >> (idx & 63)) & 1) != 0)
    }

    /// Internal callees proven for `call` when [`Self::is_call_closed`] holds
    /// (including callees newly resolved through reactive reactive bridges or `@Observed`
    /// even when `base` recorded `CallTargets::UnknownCallees`).
    #[must_use]
    #[inline]
    pub fn resolved_callees(&self, call: InstId) -> Option<&[FuncId]> {
        self.resolved_callees.get(&call).map(Vec::as_slice)
    }

    /// `NewLexEnv` / `NewLexEnvWithName` sites located in functions that perform
    /// unmapped lexical reads.
    #[must_use]
    #[inline]
    pub fn unsealed_lex_env_sites(&self) -> &HashSet<InstId> {
        &self.unsealed_lex_env_sites
    }

    /// Explicit `(reader_func, result_val)` pairs reading `(env_site, slot)`.
    #[must_use]
    #[inline]
    pub fn lex_explicit_readers(&self, env_site: InstId, slot: u16) -> &[(FuncId, ValueId)] {
        self.lex_explicit_readers
            .get(&(env_site, slot))
            .map_or(&[], Vec::as_slice)
    }

    /// Convergence vs. budget-fallback status of this [`ClosedDispatchIndex`] build.
    #[must_use]
    #[inline]
    pub const fn status(&self) -> ClosedDispatchStatus {
        self.status
    }

    /// Number of call sites reopened due to PTA-unmodeled unsealed constructor
    /// property reads (or conservative budget fallback).
    #[must_use]
    #[inline]
    pub const fn reopened_call_count(&self) -> usize {
        self.reopened_call_count
    }

    /// Total abstract solver steps charged while building this
    /// [`ClosedDispatchIndex`], available regardless of whether [`Self::status`]
    /// converged or fell back (`#166`).
    #[must_use]
    #[inline]
    pub const fn steps_taken(&self) -> usize {
        self.steps_taken
    }

    #[must_use]
    #[inline]
    pub(crate) fn has_pta_unmodeled_hazard(&self) -> bool {
        self.has_pta_unmodeled_hazard
    }

    #[must_use]
    #[inline]
    pub(crate) fn should_reopen_pta_prop_call(&self, call_iid: InstId) -> bool {
        !self.is_call_closed(call_iid)
            && self.pta_unmodeled_reopened_calls.contains(call_iid.index())
    }

    #[must_use]
    #[inline]
    pub(crate) fn shared_static_tables(
        &self,
    ) -> &std::sync::Arc<crate::callgraph::SharedStaticTypeTables> {
        &self.bound_static_tables.tables
    }

    #[must_use]
    #[inline]
    pub(crate) fn bound_static_tables(&self) -> &crate::callgraph::BoundStaticTypeTables {
        &self.bound_static_tables
    }
}

#[inline]
const fn harvest_ref(harvest: &ClosedHarvest) -> &ClosedHarvest {
    harvest
}

struct RoundState {
    classes: Vec<ClosedClassInfo>,
    base_class_obj_sealed: Vec<bool>,
    static_tables: std::sync::Arc<crate::callgraph::SharedStaticTypeTables>,
    base_class_inst_sealed: Vec<bool>,
    initial_open_callable_written: HashSet<Sym>,
    method_this_open: Vec<bool>,
    open_callable_written: HashSet<Sym>,
    inst_callable_written: Vec<HashSet<Sym>>,
    lex_slot_prov: BTreeMap<(u32, u16), BTreeSet<ClosedProvItem>>,
    mod_slot_prov: BTreeMap<ModuleSlotRef, BTreeSet<ClosedProvItem>>,
    static_field_prov: BTreeMap<(u32, Sym), BTreeSet<ClosedProvItem>>,
    inst_field_prov: BTreeMap<(u32, Sym), BTreeSet<ClosedProvItem>>,
    obj_lit_prop_prov: BTreeMap<(InstId, Sym), BTreeSet<ClosedProvItem>>,
    param_prov: BTreeMap<ValueId, BTreeSet<ClosedProvItem>>,
    wrapper_prov: BTreeMap<InstId, BTreeSet<ClosedProvItem>>,
    provide_prov: BTreeMap<Sym, BTreeSet<ClosedProvItem>>,
    func_ret_prov: Vec<Option<BTreeSet<ClosedProvItem>>>,
    func_needs_cand_calls: BitSet,
    memo: std::cell::RefCell<ClosedEvalMemo>,
    queried_unclosed_calls: std::cell::RefCell<BitSet>,
    queried_closed_caller_funcs: std::cell::RefCell<BitSet>,
    last_prov_iters: usize,
}

impl RoundState {
    fn new(
        module: &Module,
        uses: &ModuleUses,
        harvest: &ClosedHarvest,
        classes: Vec<ClosedClassInfo>,
        static_tables: std::sync::Arc<crate::callgraph::SharedStaticTypeTables>,
    ) -> Self {
        let n_classes = classes.len();
        let n_funcs = module.functions.len();
        let n_insts = module.insts.len();
        let mut func_needs_cand_calls = BitSet::new(n_funcs);
        for (fi, fd) in module.functions.iter().enumerate() {
            if fd.is_external || fd.blocks.is_empty() {
                continue;
            }
            let fid = FuncId::new(fi as u32);
            if let ParamBinding::Precise { formal_base, .. } = param_binding(module, fid)
                && fd
                    .params
                    .get(formal_base..)
                    .is_some_and(|ps| ps.iter().any(|&p| !uses.all_user_insts(p).is_empty()))
            {
                func_needs_cand_calls.set(fi);
                continue;
            }
            let has_super_fwd = fd.blocks.iter().any(|&bid| {
                module.block(bid).is_some_and(|bb| {
                    bb.insts.iter().any(|&iid| {
                        matches!(
                            module.inst(iid).map(|i| &i.op),
                            Some(Op::Call {
                                kind: CallKind::SuperForwardAllArgs,
                                ..
                            })
                        )
                    })
                })
            });
            if has_super_fwd {
                func_needs_cand_calls.set(fi);
            }
        }
        let base_class_obj_sealed = classes.iter().map(|c| c.class_obj_sealed).collect();
        let base_class_inst_sealed = classes.iter().map(|c| c.class_inst_sealed).collect();
        let mut initial_open_callable_written = harvest.open_callable_written_base.clone();
        for &(_sfid, sobj, sname, sval) in &harvest.all_named_stores {
            if !is_fresh_plain_alloc_val(module, sobj) && !definitely_not_callable(module, sval) {
                initial_open_callable_written.insert(sname);
            }
        }
        let open_callable_written = initial_open_callable_written.clone();
        Self {
            classes,
            base_class_obj_sealed,
            static_tables,
            base_class_inst_sealed,
            initial_open_callable_written,
            method_this_open: harvest.base_method_this_open.clone(),
            open_callable_written,
            inst_callable_written: vec![HashSet::new(); n_classes],
            lex_slot_prov: BTreeMap::new(),
            mod_slot_prov: BTreeMap::new(),
            static_field_prov: BTreeMap::new(),
            inst_field_prov: BTreeMap::new(),
            obj_lit_prop_prov: BTreeMap::new(),
            param_prov: BTreeMap::new(),
            wrapper_prov: BTreeMap::new(),
            provide_prov: BTreeMap::new(),
            func_ret_prov: vec![None; n_funcs],
            func_needs_cand_calls,
            memo: std::cell::RefCell::new(ClosedEvalMemo::default()),
            queried_unclosed_calls: std::cell::RefCell::new(BitSet::new(n_insts)),
            queried_closed_caller_funcs: std::cell::RefCell::new(BitSet::new(n_funcs)),
            last_prov_iters: 0,
        }
    }

    fn reset_derived_provenance(&mut self, module: &Module, harvest: &ClosedHarvest) {
        self.method_this_open
            .clone_from(&harvest.base_method_this_open);
        self.open_callable_written
            .clone_from(&self.initial_open_callable_written);
        for s in &mut self.inst_callable_written {
            s.clear();
        }
        self.lex_slot_prov.clear();
        self.mod_slot_prov.clear();
        self.static_field_prov.clear();
        self.inst_field_prov.clear();
        self.obj_lit_prop_prov.clear();
        self.param_prov.clear();
        self.wrapper_prov.clear();
        self.provide_prov.clear();
        self.func_ret_prov.fill(None);
        self.memo.borrow_mut().clear();
        *self.queried_unclosed_calls.borrow_mut() = BitSet::new(module.insts.len());
        *self.queried_closed_caller_funcs.borrow_mut() = BitSet::new(module.functions.len());
        self.last_prov_iters = 0;
    }

    fn can_reuse_stabilized_provenance(
        &self,
        prev_closed: &BTreeMap<InstId, Vec<FuncId>>,
        next_closed: &BTreeMap<InstId, Vec<FuncId>>,
    ) -> bool {
        if next_closed.len() < prev_closed.len() {
            return false;
        }
        for (iid, prev_cals) in prev_closed {
            if next_closed.get(iid) != Some(prev_cals) {
                return false;
            }
        }
        let queried_unclosed = self.queried_unclosed_calls.borrow();
        let queried_caller_funcs = self.queried_closed_caller_funcs.borrow();
        for (iid, new_cals) in next_closed {
            if prev_closed.contains_key(iid) {
                continue;
            }
            if queried_unclosed.contains(iid.index())
                || new_cals
                    .iter()
                    .any(|cf| queried_caller_funcs.contains(cf.index()))
            {
                return false;
            }
        }
        true
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "computes grounded fixed-point provenance from scratch for call_closed_callees"
    )]
    fn stabilize_provenance(
        &mut self,
        module: &Module,
        uses: &ModuleUses,
        links: &ModuleLinkTable,
        static_lex_env: &StaticLexEnvIndex,
        coroutines: &CoroutineIndex,
        reactive: &ReactiveModelIndex,
        callgraph: &CallGraph,
        oracle: &dyn ClosedDispatchOracle,
        harness_fid: Option<FuncId>,
        has_dyn_global_store: bool,
        harvest: &ClosedHarvest,
        call_closed_callees: &BTreeMap<InstId, Vec<FuncId>>,
        call_closed_bits: &BitSet,
        solver_budget: &mut SolverBudget<'_>,
    ) -> Result<bool, ExecutionError> {
        self.reset_derived_provenance(module, harvest);
        let mut clean_steps = 0usize;
        for iter in 0..16 {
            if !solver_budget.tick()? {
                return Ok(false);
            }
            self.last_prov_iters += 1;
            let (changed, converged_mid_round) = self.compute_provenance_from_calls(
                module,
                uses,
                links,
                static_lex_env,
                coroutines,
                reactive,
                callgraph,
                oracle,
                harness_fid,
                has_dyn_global_store,
                harvest,
                call_closed_callees,
                call_closed_bits,
                iter > 0,
                &mut clean_steps,
            );
            if converged_mid_round || !changed {
                return Ok(true);
            }
        }
        Ok(false)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "borrows immutable module tables alongside current round state"
    )]
    fn eval_ctx<'a>(
        &'a self,
        module: &'a Module,
        uses: &'a ModuleUses,
        links: &'a ModuleLinkTable,
        static_lex_env: &'a StaticLexEnvIndex,
        coroutines: &'a CoroutineIndex,
        reactive: &'a ReactiveModelIndex,
        callgraph: &'a CallGraph,
        oracle: &'a dyn ClosedDispatchOracle,
        harness_fid: Option<FuncId>,
        harvest: &'a ClosedHarvest,
        call_closed_callees: TrackedClosedCalls<'a>,
    ) -> ClosedEvalCtx<'a> {
        ClosedEvalCtx {
            module,
            uses,
            links,
            static_lex_env,
            coroutines,
            reactive,
            callgraph,
            static_tables: &self.static_tables,
            oracle,
            harness_fid,
            harvest,
            classes: &self.classes,
            method_this_open: &self.method_this_open,
            open_callable_written: &self.open_callable_written,
            inst_callable_written: &self.inst_callable_written,
            lex_slot_prov: &self.lex_slot_prov,
            mod_slot_prov: &self.mod_slot_prov,
            static_field_prov: &self.static_field_prov,
            inst_field_prov: &self.inst_field_prov,
            obj_lit_prop_prov: &self.obj_lit_prop_prov,
            param_prov: &self.param_prov,
            wrapper_prov: &self.wrapper_prov,
            func_ret_prov: &self.func_ret_prov,
            call_closed_callees,
            memo: &self.memo,
            in_heritage_eval: false,
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "executes one full provenance round over precomputed harvest tables"
    )]
    fn compute_provenance_from_calls(
        &mut self,
        module: &Module,
        uses: &ModuleUses,
        links: &ModuleLinkTable,
        static_lex_env: &StaticLexEnvIndex,
        coroutines: &CoroutineIndex,
        reactive: &ReactiveModelIndex,
        callgraph: &CallGraph,
        oracle: &dyn ClosedDispatchOracle,
        harness_fid: Option<FuncId>,
        has_dyn_global_store: bool,
        harvest: &ClosedHarvest,
        raw_call_closed_callees: &BTreeMap<InstId, Vec<FuncId>>,
        call_closed_bits: &BitSet,
        allow_early_stop: bool,
        clean_steps: &mut usize,
    ) -> (bool, bool) {
        let mut changed = false;
        let n_funcs = module.functions.len();
        let n_classes = self.classes.len();
        let call_closed_callees = TrackedClosedCalls::new(
            raw_call_closed_callees,
            call_closed_bits,
            Some(&self.queried_unclosed_calls),
        );

        // 0. Update `method_this_open` from `CallKind::Apply` receiver provenance (`#97(b)`).
        {
            let ctx = self.eval_ctx(
                module,
                uses,
                links,
                static_lex_env,
                coroutine_idx_ref(coroutines),
                reactive,
                callgraph,
                oracle,
                harness_fid,
                harvest,
                call_closed_callees,
            );
            let mut next_open = harvest.base_method_this_open.clone();
            for ac in &harvest.apply_calls {
                let cal_prov = eval_closed_prov_iter(&ctx, None, ac.caller, ac.callee);
                let this_prov = ac
                    .this
                    .and_then(|tv| eval_closed_prov_iter(&ctx, None, ac.caller, tv));
                let mut target_methods: Vec<FuncId> =
                    callgraph.callees_of_call_at(ac.call_iid).to_vec();
                if let Some(ref cp) = cal_prov {
                    for item in cp {
                        if let ClosedProvItem::Callable(mf) = *item
                            && !target_methods.contains(&mf)
                        {
                            target_methods.push(mf);
                        }
                    }
                } else {
                    if let Some(df) = peel_closure_func_val(module, ac.callee)
                        && !target_methods.contains(&df)
                    {
                        target_methods.push(df);
                    }
                    let pcal = peel_movs(module, ac.callee);
                    if let Some(ValueDef::Inst(ciid)) = module.value(pcal).map(|v| v.def)
                        && let Some(Op::LoadProp { name, .. }) = module.inst(ciid).map(|i| &i.op)
                        && let Some(mfs) = harvest.methods_by_sym.get(name)
                    {
                        for &mf in mfs {
                            if !target_methods.contains(&mf) {
                                target_methods.push(mf);
                            }
                        }
                    }
                }
                for mf in target_methods {
                    let m_own = harvest
                        .method_owner
                        .get(mf.index())
                        .copied()
                        .unwrap_or_default();
                    let c_own = harvest
                        .ctor_owner
                        .get(mf.index())
                        .copied()
                        .unwrap_or_default();
                    if m_own.is_any() || c_own.is_any() {
                        let recv_ok = unique_home_owner(
                            &harvest.ctor_owner,
                            &harvest.method_owner,
                            mf.index(),
                        )
                        .is_some_and(|(owner_cidx, is_static)| {
                            cal_prov.is_some()
                                && this_prov.as_ref().is_some_and(|tp| {
                                    !tp.is_empty()
                                        && tp.iter().all(|it| {
                                            receiver_item_matches_owner(
                                                &self.classes,
                                                *it,
                                                owner_cidx,
                                                is_static,
                                            )
                                        })
                                })
                        });
                        if !recv_ok && let Some(slot) = next_open.get_mut(mf.index()) {
                            *slot = true;
                        }
                    }
                }
            }
            if next_open != self.method_this_open {
                changed = true;
                self.method_this_open = next_open;
                self.memo.borrow_mut().clear();
                *clean_steps = 0;
            } else {
                *clean_steps += 1;
                if allow_early_stop && *clean_steps >= 8 {
                    return (changed, true);
                }
            }
        }

        // 1. Sealed object literal properties.
        {
            let ctx = self.eval_ctx(
                module,
                uses,
                links,
                static_lex_env,
                coroutines,
                reactive,
                callgraph,
                oracle,
                harness_fid,
                harvest,
                call_closed_callees,
            );
            let mut next_obj_lit_prop_prov = BTreeMap::new();
            for (&lit_iid, lit) in &harvest.obj_lits {
                if !lit.sealed {
                    continue;
                }
                let mut all_props: BTreeSet<Sym> = BTreeSet::new();
                all_props.extend(lit.methods.keys().copied());
                all_props.extend(lit.stores.keys().copied());
                for prop in all_props {
                    if lit.invalid_props.contains(&prop) {
                        continue;
                    }
                    let mut acc: Option<BTreeSet<ClosedProvItem>> = Some(BTreeSet::new());
                    let mut any_non_null = false;
                    if let Some(mfuncs) = lit.methods.get(&prop) {
                        for &mf in mfuncs {
                            any_non_null = true;
                            if let Some(s) = acc.as_mut() {
                                s.insert(ClosedProvItem::Callable(mf));
                                if s.len() > MAX_CLOSED_PROV {
                                    acc = None;
                                }
                            }
                        }
                    }
                    if acc.is_some()
                        && let Some(stores) = lit.stores.get(&prop)
                    {
                        for &(sfid, sval) in stores {
                            if is_nullish_const_val(module, sval) {
                                continue;
                            }
                            let p = eval_closed_prov_iter(&ctx, None, sfid, sval);
                            if let Some(ref ps) = p
                                && ps.is_empty()
                            {
                                continue;
                            }
                            any_non_null = true;
                            if !merge_closed_prov_set(&mut acc, p.as_ref()) {
                                break;
                            }
                        }
                    }
                    if any_non_null
                        && let Some(s) = acc
                        && !s.is_empty()
                    {
                        next_obj_lit_prop_prov.insert((lit_iid, prop), s);
                    }
                }
            }
            if next_obj_lit_prop_prov != self.obj_lit_prop_prov {
                changed = true;
                self.obj_lit_prop_prov = next_obj_lit_prop_prov;
                self.memo.borrow_mut().clear();
                *clean_steps = 0;
            } else {
                *clean_steps += 1;
                if allow_early_stop && *clean_steps >= 8 {
                    return (changed, true);
                }
            }
        }

        // 2. Closed lexical slots.
        {
            let ctx = self.eval_ctx(
                module,
                uses,
                links,
                static_lex_env,
                coroutines,
                reactive,
                callgraph,
                oracle,
                harness_fid,
                harvest,
                call_closed_callees,
            );
            let mut next_lex_slot_prov = BTreeMap::new();
            for (&key, stores) in &harvest.lex_stores {
                let any_unmapped_cls = stores.iter().any(|&(sfid, _)| {
                    links
                        .func_class(sfid)
                        .is_some_and(|cid| harvest.unmapped_lex_put_classes.contains(&cid))
                });
                if any_unmapped_cls {
                    continue;
                }
                let mut acc: Option<BTreeSet<ClosedProvItem>> = Some(BTreeSet::new());
                let mut any_non_null = false;
                for &(sfid, sval) in stores {
                    if is_nullish_const_val(module, sval) {
                        continue;
                    }
                    let p = eval_closed_prov_iter(
                        &ctx,
                        Some(ClosedSelfSlot::Lex(key.0, key.1)),
                        sfid,
                        sval,
                    );
                    if let Some(ref ps) = p
                        && ps.is_empty()
                    {
                        continue;
                    }
                    any_non_null = true;
                    if !merge_closed_prov_set(&mut acc, p.as_ref()) {
                        break;
                    }
                }
                if any_non_null
                    && let Some(s) = acc
                    && !s.is_empty()
                {
                    next_lex_slot_prov.insert(key, s);
                }
            }
            if next_lex_slot_prov != self.lex_slot_prov {
                changed = true;
                self.lex_slot_prov = next_lex_slot_prov;
                self.memo.borrow_mut().clear();
                *clean_steps = 0;
            } else {
                *clean_steps += 1;
                if allow_early_stop && *clean_steps >= 8 {
                    return (changed, true);
                }
            }
        }

        // 3. Closed ES module slots.
        {
            let ctx = self.eval_ctx(
                module,
                uses,
                links,
                static_lex_env,
                coroutines,
                reactive,
                callgraph,
                oracle,
                harness_fid,
                harvest,
                call_closed_callees,
            );
            let mut next_mod_slot_prov = BTreeMap::new();
            if links.has_multi_record_esm() {
                for &sr in &harvest.mod_slot_keys {
                    let stores = links.stored_values(sr);
                    if stores.is_empty() {
                        continue;
                    }
                    let mut acc: Option<BTreeSet<ClosedProvItem>> = Some(BTreeSet::new());
                    let mut any_non_null = false;
                    for &(sfid, sval) in stores {
                        if is_nullish_const_val(module, sval) {
                            continue;
                        }
                        let p =
                            eval_closed_prov_iter(&ctx, Some(ClosedSelfSlot::Mod(sr)), sfid, sval);
                        if let Some(ref ps) = p
                            && ps.is_empty()
                        {
                            continue;
                        }
                        any_non_null = true;
                        if !merge_closed_prov_set(&mut acc, p.as_ref()) {
                            break;
                        }
                    }
                    if any_non_null
                        && let Some(s) = acc
                        && !s.is_empty()
                    {
                        next_mod_slot_prov.insert(sr, s);
                    }
                }
            }
            if next_mod_slot_prov != self.mod_slot_prov {
                changed = true;
                self.mod_slot_prov = next_mod_slot_prov;
                self.memo.borrow_mut().clear();
                *clean_steps = 0;
            } else {
                *clean_steps += 1;
                if allow_early_stop && *clean_steps >= 8 {
                    return (changed, true);
                }
            }
        }

        // 4. Class heritage, subclass graph, ctor_chain_well_behaved, and sealing.
        let prev_classes_snap: Vec<(ClosedSuperRef, Vec<u32>, bool, bool, bool, bool)> = self
            .classes
            .iter()
            .map(|c| {
                (
                    c.super_ref,
                    c.sub_classes.clone(),
                    c.class_obj_sealed,
                    c.class_inst_sealed,
                    c.ctor_chain_well_behaved,
                    c.all_subclasses_sealed,
                )
            })
            .collect();
        for (cidx_u, cls) in self.classes.iter_mut().enumerate() {
            cls.sub_classes.clear();
            cls.class_obj_sealed = self.base_class_obj_sealed[cidx_u];
            cls.class_inst_sealed = self.base_class_inst_sealed[cidx_u];
        }
        if self.classes.iter().any(|c| c.heritage.is_some()) {
            let heritage_memo = std::cell::RefCell::new(ClosedEvalMemo::default());
            let resolved_supers: Vec<ClosedSuperRef> = {
                let mut ctx = self.eval_ctx(
                    module,
                    uses,
                    links,
                    static_lex_env,
                    coroutines,
                    reactive,
                    callgraph,
                    oracle,
                    harness_fid,
                    harvest,
                    call_closed_callees,
                );
                ctx.memo = &heritage_memo;
                ctx.in_heritage_eval = true;
                (0..n_classes)
                    .map(|cidx_u| {
                        let cidx = cidx_u as u32;
                        let cls = &self.classes[cidx_u];
                        match cls.heritage {
                            None => ClosedSuperRef::Root,
                            Some(hv) => eval_closed_prov_iter(&ctx, None, cls.enclosing_func, hv)
                                .and_then(|set| {
                                    if set.len() == 1
                                        && let Some(&ClosedProvItem::ClassObj(sup)) =
                                            set.iter().next()
                                        && sup != cidx
                                    {
                                        Some(ClosedSuperRef::Internal(sup))
                                    } else {
                                        None
                                    }
                                })
                                .unwrap_or_else(|| {
                                    if reactive.is_direct_sdk_view_class(cls.def_inst) {
                                        ClosedSuperRef::KnownSdkBase(SdkBaseKind::ReactiveView)
                                    } else if reactive.is_direct_sdk_lifecycle_class(cls.def_inst) {
                                        ClosedSuperRef::KnownSdkBase(SdkBaseKind::HostLifecycle)
                                    } else if !has_dyn_global_store
                                        && is_clean_external_base_val(
                                            module,
                                            links,
                                            &harvest.global_written_syms,
                                            cls.enclosing_func,
                                            hv,
                                        )
                                    {
                                        ClosedSuperRef::ExternalBase
                                    } else {
                                        ClosedSuperRef::Unresolved
                                    }
                                }),
                        }
                    })
                    .collect()
            };
            for (cidx_u, resolved_sup) in resolved_supers.into_iter().enumerate() {
                if self.classes[cidx_u].super_ref != resolved_sup {
                    self.classes[cidx_u].super_ref = resolved_sup;
                    changed = true;
                }
            }
        } else {
            for cls in &mut self.classes {
                if cls.super_ref != ClosedSuperRef::Root {
                    cls.super_ref = ClosedSuperRef::Root;
                    changed = true;
                }
            }
        }
        for cidx_u in 0..n_classes {
            let cidx = cidx_u as u32;
            if let ClosedSuperRef::Internal(sup) = self.classes[cidx_u].super_ref
                && let Some(sup_cls) = self.classes.get_mut(sup as usize)
                && !sup_cls.sub_classes.contains(&cidx)
            {
                sup_cls.sub_classes.push(cidx);
            }
        }
        let mut dyn_sub_wl: Vec<u32> = Vec::new();
        let mut dyn_sub_vis = BitSet::new(n_classes);
        for cls in &self.classes {
            if !matches!(cls.super_ref, ClosedSuperRef::Internal(_)) {
                for &c in &cls.heritage_carrier_classes {
                    if (c as usize) < n_classes && dyn_sub_vis.set(c as usize) {
                        dyn_sub_wl.push(c);
                    }
                }
            }
        }
        while let Some(cur) = dyn_sub_wl.pop() {
            let cur_u = cur as usize;
            self.classes[cur_u].class_obj_sealed = false;
            self.classes[cur_u].class_inst_sealed = false;
            for &sc in &self.classes[cur_u].sub_classes {
                if (sc as usize) < n_classes && dyn_sub_vis.set(sc as usize) {
                    dyn_sub_wl.push(sc);
                }
            }
        }
        let mut seal_changed = true;
        while seal_changed {
            seal_changed = false;
            for cidx_u in 0..n_classes {
                if !self.classes[cidx_u].class_obj_sealed
                    && let ClosedSuperRef::Internal(sup) = self.classes[cidx_u].super_ref
                    && self.classes[sup as usize].class_obj_sealed
                {
                    self.classes[sup as usize].class_obj_sealed = false;
                    seal_changed = true;
                }
                if !self.classes[cidx_u].class_inst_sealed
                    && let ClosedSuperRef::Internal(sup) = self.classes[cidx_u].super_ref
                    && self.classes[sup as usize].class_inst_sealed
                {
                    self.classes[sup as usize].class_inst_sealed = false;
                    seal_changed = true;
                }
            }
        }
        for cidx_u in 0..n_classes {
            let mut cur = cidx_u as u32;
            let mut visited = HashSet::new();
            let mut ok = true;
            loop {
                if visited.len() >= MAX_CLASS_HIERARCHY || !visited.insert(cur) {
                    ok = false;
                    break;
                }
                let cls = &self.classes[cur as usize];
                if !cls.ctor_self_well_behaved {
                    ok = false;
                    break;
                }
                match cls.super_ref {
                    ClosedSuperRef::Internal(sup) => cur = sup,
                    ClosedSuperRef::Root
                    | ClosedSuperRef::KnownSdkBase(_)
                    | ClosedSuperRef::ExternalBase => break,
                    ClosedSuperRef::Unresolved => {
                        ok = false;
                        break;
                    }
                }
            }
            self.classes[cidx_u].ctor_chain_well_behaved = ok;
        }
        for cidx_u in 0..n_classes {
            let mut subs = vec![cidx_u as u32];
            let mut qi = 0usize;
            let mut ok = true;
            while qi < subs.len() {
                if subs.len() > MAX_CLASS_HIERARCHY {
                    ok = false;
                    break;
                }
                let cur = subs[qi];
                qi += 1;
                let cls = &self.classes[cur as usize];
                if !cls.class_obj_sealed || !cls.ctor_chain_well_behaved || !cls.class_inst_sealed {
                    ok = false;
                    break;
                }
                for &sc in &cls.sub_classes {
                    if !subs.contains(&sc) {
                        subs.push(sc);
                    }
                }
            }
            self.classes[cidx_u].all_subclasses_sealed = ok;
        }
        let classes_any_changed = self
            .classes
            .iter()
            .zip(&prev_classes_snap)
            .any(|(c, prev)| {
                c.super_ref != prev.0
                    || c.sub_classes != prev.1
                    || c.class_obj_sealed != prev.2
                    || c.class_inst_sealed != prev.3
                    || c.ctor_chain_well_behaved != prev.4
                    || c.all_subclasses_sealed != prev.5
            });
        if classes_any_changed {
            self.memo.borrow_mut().clear();
            *clean_steps = 0;
        } else {
            *clean_steps += 1;
            if allow_early_stop && *clean_steps >= 8 {
                return (changed, true);
            }
        }

        // 4b. Closed formal parameter provenance across closed non-escaping call sites.
        {
            let mut unclosed_prop_calls: HashSet<Sym> = HashSet::new();
            for &(ciid, psym) in &harvest.all_prop_calls {
                if !call_closed_callees.contains_key(&ciid) {
                    unclosed_prop_calls.insert(psym);
                }
            }
            let mut cand_calls: Vec<Option<Vec<InstId>>> = vec![None; n_funcs];
            for (fi, fd) in module.functions.iter().enumerate() {
                if !self.func_needs_cand_calls.contains(fi) {
                    continue;
                }
                let fid = FuncId::new(fi as u32);
                if Some(fid) == harness_fid
                    || fd.is_external
                    || fd.blocks.is_empty()
                    || harvest.func_has_variadic[fi]
                    || harvest.func_escaped_as_val.get(fi)
                {
                    continue;
                }
                let cg_callers = callgraph.callers_of(fid);
                if cg_callers.iter().any(|&ciid| {
                    links.inst_func(module, ciid) != harness_fid
                        && !call_closed_callees.contains_key(&ciid)
                }) {
                    continue;
                }
                let mut calls = cg_callers.to_vec();
                let ok = if harvest.ctor_owner[fi].is_conflict()
                    || harvest.method_owner[fi].is_conflict()
                    || (harvest.ctor_owner[fi].is_any() && harvest.method_owner[fi].is_any())
                {
                    false
                } else if let Some(cidx) = harvest.ctor_owner[fi].unique() {
                    let cls = &self.classes[cidx as usize];
                    let ctor_prop_ok = harvest.ctor_sym.is_none_or(|cs| {
                        !harvest.torn_off_prop_syms.contains(&cs)
                            && !unclosed_prop_calls.contains(&cs)
                    });
                    if !cls.class_obj_sealed || !cls.class_inst_sealed || !ctor_prop_ok {
                        false
                    } else {
                        let mut all_ok = true;
                        for &nc in &harvest.ctor_new_calls[cidx as usize] {
                            if !call_closed_callees.contains_key(&nc) {
                                all_ok = false;
                                break;
                            }
                            if !calls.contains(&nc) {
                                calls.push(nc);
                            }
                        }
                        if all_ok {
                            for &sub in &cls.sub_classes {
                                for &sc in &harvest.ctor_super_calls[sub as usize] {
                                    if !call_closed_callees.contains_key(&sc) {
                                        all_ok = false;
                                        break;
                                    }
                                    if !calls.contains(&sc) {
                                        calls.push(sc);
                                    }
                                }
                                if !all_ok {
                                    break;
                                }
                            }
                        }
                        all_ok
                    }
                } else if let Some((cidx, is_static)) = harvest.method_owner[fi].unique() {
                    if let [msym] = harvest.method_syms_of[fi].as_slice() {
                        !harvest.torn_off_prop_syms.contains(msym)
                            && !unclosed_prop_calls.contains(msym)
                            && if is_static {
                                self.classes[cidx as usize].class_obj_sealed
                                    && !harvest.static_written[cidx as usize].contains(msym)
                            } else {
                                self.classes[cidx as usize].class_obj_sealed
                                    && self.classes[cidx as usize].class_inst_sealed
                                    && !self.open_callable_written.contains(msym)
                                    && !self.inst_callable_written[cidx as usize].contains(msym)
                            }
                    } else {
                        false
                    }
                } else if harvest.obj_lit_method_funcs.get(fi) {
                    false
                } else {
                    let mut all_ok = true;
                    if let Some(dcs) = harvest.direct_func_calls.get(&fid) {
                        for &dc in dcs {
                            if !call_closed_callees.contains_key(&dc) {
                                all_ok = false;
                                break;
                            }
                            if !calls.contains(&dc) {
                                calls.push(dc);
                            }
                        }
                    }
                    all_ok
                };
                if ok && !calls.is_empty() {
                    cand_calls[fi] = Some(calls);
                }
            }

            let ctx = self.eval_ctx(
                module,
                uses,
                links,
                static_lex_env,
                coroutines,
                reactive,
                callgraph,
                oracle,
                harness_fid,
                harvest,
                call_closed_callees,
            );
            let mut next_param_prov = BTreeMap::new();
            for (fi, fd) in module.functions.iter().enumerate() {
                let Some(base_calls) = cand_calls[fi].as_ref() else {
                    continue;
                };
                let fid = FuncId::new(fi as u32);
                let ParamBinding::Precise { formal_base, .. } = param_binding(module, fid) else {
                    continue;
                };
                for (arg_i, &p_val) in fd.params.iter().skip(formal_base).enumerate() {
                    let mut acc: Option<BTreeSet<ClosedProvItem>> = Some(BTreeSet::new());
                    let mut any_non_null = false;
                    let mut call_stack: Vec<InstId> = base_calls.clone();
                    let mut vis_fwd: HashSet<FuncId> = HashSet::from([fid]);
                    while let Some(ciid) = call_stack.pop() {
                        if reactive.is_indirect_callback_call(ciid) {
                            acc = None;
                            break;
                        }
                        let Some(caller_fid) = links.inst_func(module, ciid) else {
                            acc = None;
                            break;
                        };
                        if Some(caller_fid) == harness_fid {
                            match module.inst(ciid).map(|i| &i.op) {
                                Some(Op::Call {
                                    args,
                                    kind: CallKind::New,
                                    ..
                                }) => {
                                    if let Some(&av) = args.get(arg_i)
                                        && !is_nullish_const_val(module, av)
                                    {
                                        // Allow `LifecycleHarness`'s empty `{}` `params` object ONLY on
                                        // `arg_i == 1` of non-escaped `reactive component` constructors (`CallKind::New`).
                                        let pv = peel_movs(module, av);
                                        if arg_i == 1
                                            && let Some(ValueDef::Inst(aiid)) =
                                                module.value(pv).map(|v| v.def)
                                            && harvest
                                                .obj_lits
                                                .get(&aiid)
                                                .is_some_and(|lit| lit.sealed)
                                        {
                                            any_non_null = true;
                                            let single =
                                                BTreeSet::from([ClosedProvItem::ObjLit(aiid)]);
                                            if !merge_closed_prov_set(&mut acc, Some(&single)) {
                                                break;
                                            }
                                        } else {
                                            acc = None;
                                            break;
                                        }
                                    }
                                    continue;
                                }
                                Some(Op::Call {
                                    args,
                                    kind: CallKind::Direct | CallKind::Dynamic,
                                    ..
                                }) => {
                                    if args
                                        .get(arg_i)
                                        .is_some_and(|&av| !is_nullish_const_val(module, av))
                                    {
                                        acc = None;
                                        break;
                                    }
                                    continue;
                                }
                                _ => {
                                    acc = None;
                                    break;
                                }
                            }
                        }
                        match module.inst(ciid).map(|i| &i.op) {
                            Some(Op::Call {
                                args,
                                kind:
                                    CallKind::Direct
                                    | CallKind::Dynamic
                                    | CallKind::New
                                    | CallKind::Super
                                    | CallKind::SuperArrow
                                    | CallKind::ClassInit,
                                ..
                            }) => {
                                if let Some(&av) = args.get(arg_i) {
                                    if is_nullish_const_val(module, av) {
                                        continue;
                                    }
                                    let p = eval_closed_prov_iter(&ctx, None, caller_fid, av);
                                    if let Some(ref ps) = p
                                        && ps.is_empty()
                                    {
                                        continue;
                                    }
                                    any_non_null = true;
                                    if !merge_closed_prov_set(&mut acc, p.as_ref()) {
                                        break;
                                    }
                                }
                            }
                            Some(Op::Call {
                                kind: CallKind::SuperForwardAllArgs,
                                ..
                            }) => {
                                let Some(fwd_calls) = cand_calls[caller_fid.index()].as_ref()
                                else {
                                    acc = None;
                                    break;
                                };
                                if vis_fwd.insert(caller_fid) {
                                    call_stack.extend(fwd_calls.iter().copied());
                                }
                            }
                            _ => {
                                acc = None;
                                break;
                            }
                        }
                    }
                    if any_non_null
                        && let Some(s) = acc
                        && !s.is_empty()
                    {
                        next_param_prov.insert(p_val, s);
                    }
                }
            }
            if next_param_prov != self.param_prov {
                changed = true;
                self.param_prov = next_param_prov;
                self.memo.borrow_mut().clear();
                *clean_steps = 0;
            } else {
                *clean_steps += 1;
                if allow_early_stop && *clean_steps >= 8 {
                    return (changed, true);
                }
            }
        }

        // 5. Static & instance fields (plus bridged reactive setter writes).
        let mut step5_and_5b_changed = false;
        let mut bridged_setter_writes: Vec<(u32, Sym, Option<BTreeSet<ClosedProvItem>>)> =
            Vec::new();
        let mut open_written_props: HashSet<Sym> = HashSet::new();
        {
            let ctx = self.eval_ctx(
                module,
                uses,
                links,
                static_lex_env,
                coroutines,
                reactive,
                callgraph,
                oracle,
                harness_fid,
                harvest,
                call_closed_callees,
            );
            let mut static_acc: BTreeMap<(u32, Sym), Option<BTreeSet<ClosedProvItem>>> =
                BTreeMap::new();
            let mut inst_acc: BTreeMap<(u32, Sym), Option<BTreeSet<ClosedProvItem>>> =
                BTreeMap::new();
            let mut next_open_callable = harvest.open_callable_written_base.clone();
            let mut next_inst_callable: Vec<HashSet<Sym>> = vec![HashSet::new(); n_classes];

            for &(sfid, sobj, sname, sval) in &harvest.all_named_stores {
                let may_be_callable = !definitely_not_callable(module, sval);
                let Some(obj_prov) = eval_closed_prov_iter(&ctx, None, sfid, sobj) else {
                    if !is_fresh_plain_alloc_val(module, sobj) {
                        open_written_props.insert(sname);
                        if may_be_callable {
                            next_open_callable.insert(sname);
                        }
                    }
                    continue;
                };
                if may_be_callable {
                    for item in &obj_prov {
                        match *item {
                            ClosedProvItem::ClassInstExact(cidx)
                            | ClosedProvItem::ClassInstSubtree(cidx) => {
                                let has_own_prop_override =
                                    harvest.func_own_prop_names.contains(&(sfid, sname));
                                for rc in related_class_family(&self.classes, cidx) {
                                    let cls_def = self.classes[rc as usize].def_inst;
                                    if has_own_prop_override
                                        || reactive.bridge_for(cls_def, sname).is_none()
                                        || reactive.bridge_may_be_overridden_on(cls_def, sname)
                                    {
                                        next_inst_callable[rc as usize].insert(sname);
                                    }
                                }
                            }
                            ClosedProvItem::Callable(_)
                            | ClosedProvItem::ModuleNs(_)
                            | ClosedProvItem::ReactiveWrapper(_) => {
                                next_open_callable.insert(sname);
                            }
                            ClosedProvItem::ClassObj(_) | ClosedProvItem::ObjLit(_) => {}
                        }
                    }
                }
                if n_classes == 0 || is_nullish_const_val(module, sval) {
                    continue;
                }
                let val_prov = eval_closed_prov_iter(&ctx, None, sfid, sval);
                if let Some(ref ps) = val_prov
                    && ps.is_empty()
                {
                    continue;
                }
                for item in obj_prov {
                    match item {
                        ClosedProvItem::ClassObj(cidx) => {
                            let entry = static_acc
                                .entry((cidx, sname))
                                .or_insert_with(|| Some(BTreeSet::new()));
                            let _ = merge_closed_prov_set(entry, val_prov.as_ref());
                        }
                        ClosedProvItem::ClassInstExact(cidx)
                        | ClosedProvItem::ClassInstSubtree(cidx) => {
                            for rc in related_class_family(&self.classes, cidx) {
                                let cls_def = self.classes[rc as usize].def_inst;
                                let bridge_opt = reactive.bridge_for(cls_def, sname);
                                if let Some(bridge) = bridge_opt
                                    && bridge.setter.is_some()
                                {
                                    bridged_setter_writes.push((
                                        rc,
                                        bridge.backing_prop,
                                        val_prov.clone(),
                                    ));
                                }
                                if bridge_opt.is_none()
                                    || reactive.bridge_may_be_overridden_on(cls_def, sname)
                                {
                                    let entry = inst_acc
                                        .entry((rc, sname))
                                        .or_insert_with(|| Some(BTreeSet::new()));
                                    let _ = merge_closed_prov_set(entry, val_prov.as_ref());
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
            let mut step5_changed = false;
            if next_open_callable != self.open_callable_written {
                step5_changed = true;
                self.open_callable_written = next_open_callable;
            }
            if next_inst_callable != self.inst_callable_written {
                step5_changed = true;
                self.inst_callable_written = next_inst_callable;
            }

            let mut next_static_field_prov = BTreeMap::new();
            let mut next_inst_field_prov = BTreeMap::new();
            if n_classes > 0 {
                for ((cidx, sname), opt_set) in static_acc {
                    let cls = &self.classes[cidx as usize];
                    if cls.class_obj_sealed
                        && cls.sub_classes.is_empty()
                        && !cls.static_accessors.contains(&sname)
                        && !cls.static_methods.contains_key(&sname)
                        && let Some(s) = opt_set
                        && !s.is_empty()
                    {
                        next_static_field_prov.insert((cidx, sname), s);
                    }
                }
                for ((cidx, sname), opt_set) in inst_acc {
                    let is_host_prop = reactive.is_host_injected_inst_prop(sname);
                    let cls = &self.classes[cidx as usize];
                    if !is_host_prop
                        && !open_written_props.contains(&sname)
                        && cls.class_inst_sealed
                        && !cls.instance_accessors.contains(&sname)
                        && !cls.instance_methods.contains_key(&sname)
                        && let Some(s) = opt_set
                        && !s.is_empty()
                    {
                        next_inst_field_prov.insert((cidx, sname), s);
                    }
                }
            }
            if next_static_field_prov != self.static_field_prov {
                step5_changed = true;
                self.static_field_prov = next_static_field_prov;
            }
            if next_inst_field_prov != self.inst_field_prov {
                step5_changed = true;
                self.inst_field_prov = next_inst_field_prov;
            }
            if step5_changed {
                changed = true;
                step5_and_5b_changed = true;
                self.memo.borrow_mut().clear();
            }
        }

        // 5b. Reactive wrapper & `@Link` / `@Provide` / `@Consume` undirected connected-component
        //     semilattice provenance (`#97(a)`, `S10.5`).
        {
            #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
            enum ReactiveSyncNode {
                Wrapper(InstId),
                Alias(Sym),
            }

            let ctx = self.eval_ctx(
                module,
                uses,
                links,
                static_lex_env,
                coroutines,
                reactive,
                callgraph,
                oracle,
                harness_fid,
                harvest,
                call_closed_callees,
            );
            let unwrap_items = |raw: Option<BTreeSet<ClosedProvItem>>,
                                cur_wp: &BTreeMap<InstId, BTreeSet<ClosedProvItem>>|
             -> Option<BTreeSet<ClosedProvItem>> {
                let set = raw?;
                if set.is_empty() {
                    return Some(set);
                }
                let mut out = BTreeSet::new();
                for it in set {
                    match it {
                        ClosedProvItem::ReactiveWrapper(wiid) => {
                            let inner = cur_wp.get(&wiid)?;
                            out.extend(inner.iter().copied());
                        }
                        other => {
                            out.insert(other);
                        }
                    }
                    if out.len() > MAX_CLOSED_PROV {
                        return None;
                    }
                }
                Some(out)
            };

            let mut round_unsealed_wrappers: HashSet<InstId> = harvest.unsealed_wrappers.clone();
            let mut escaped_view_cidxs: HashSet<u32> = self
                .classes
                .iter()
                .enumerate()
                .filter_map(|(cidx_u, cls)| {
                    (!cls.all_subclasses_sealed || reactive.is_view_class_escaped(cls.def_inst))
                        .then_some(cidx_u as u32)
                })
                .collect();

            if !harvest.wrapper_escape_sites.is_empty() {
                #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
                enum EscapeDemand {
                    Direct { inst_escapes: bool },
                    NamedProp { prop: Sym, inst_escapes: bool },
                    AllProps { inst_escapes: bool },
                }

                impl EscapeDemand {
                    #[inline]
                    const fn inst_escapes(self) -> bool {
                        match self {
                            Self::Direct { inst_escapes }
                            | Self::NamedProp { inst_escapes, .. }
                            | Self::AllProps { inst_escapes } => inst_escapes,
                        }
                    }
                }

                let push_plain_container_entries =
                    |stack: &mut Vec<(FuncId, ValueId, EscapeDemand)>,
                     alloc_iid: InstId,
                     demand: EscapeDemand| {
                        let Some(entries) = harvest.plain_container_entries.get(&alloc_iid) else {
                            return;
                        };
                        for &entry in entries {
                            match entry {
                                PlainContainerEntry::Named { func, prop, value } => {
                                    if let EscapeDemand::NamedProp {
                                        prop: req_prop,
                                        inst_escapes,
                                    } = demand
                                    {
                                        if prop == req_prop {
                                            stack.push((
                                                func,
                                                value,
                                                EscapeDemand::Direct { inst_escapes },
                                            ));
                                        }
                                    } else {
                                        stack.push((
                                            func,
                                            value,
                                            EscapeDemand::Direct { inst_escapes: true },
                                        ));
                                    }
                                }
                                PlainContainerEntry::ElemOrDyn { func, value } => {
                                    stack.push((
                                        func,
                                        value,
                                        EscapeDemand::Direct { inst_escapes: true },
                                    ));
                                }
                                PlainContainerEntry::SpreadProps { func, src } => {
                                    let next_demand = match demand {
                                        EscapeDemand::NamedProp { prop, inst_escapes } => {
                                            EscapeDemand::NamedProp { prop, inst_escapes }
                                        }
                                        EscapeDemand::Direct { .. }
                                        | EscapeDemand::AllProps { .. } => {
                                            EscapeDemand::AllProps { inst_escapes: true }
                                        }
                                    };
                                    stack.push((func, src, next_demand));
                                }
                            }
                        }
                    };

                let inspect_prov_items =
                    |fset: &BTreeSet<ClosedProvItem>,
                     inst_escapes: bool,
                     stack: &mut Vec<(FuncId, ValueId, EscapeDemand)>,
                     unsealed: &mut HashSet<InstId>,
                     escaped_cidxs: &mut HashSet<u32>,
                     changed_flag: &mut bool| {
                        for &fit in fset {
                            match fit {
                                ClosedProvItem::ReactiveWrapper(w_iid) => {
                                    unsealed.insert(w_iid);
                                }
                                ClosedProvItem::ClassInstExact(fc)
                                | ClosedProvItem::ClassInstSubtree(fc)
                                    if inst_escapes =>
                                {
                                    for frc in related_class_family(&self.classes, fc) {
                                        *changed_flag |= escaped_cidxs.insert(frc);
                                    }
                                }
                                ClosedProvItem::ObjLit(nli) if inst_escapes => {
                                    if let Some(info) = harvest.obj_lits.get(&nli) {
                                        for stores in info.stores.values() {
                                            for &(sfid, sval) in stores {
                                                stack.push((
                                                    sfid,
                                                    sval,
                                                    EscapeDemand::Direct { inst_escapes },
                                                ));
                                            }
                                        }
                                    }
                                    push_plain_container_entries(
                                        stack,
                                        nli,
                                        EscapeDemand::Direct { inst_escapes },
                                    );
                                }
                                _ => {}
                            }
                        }
                    };

                let mut closed_callers_of: HashMap<FuncId, Vec<InstId>> = HashMap::new();
                for (&ciid, cals) in raw_call_closed_callees {
                    for &cf in cals {
                        closed_callers_of.entry(cf).or_default().push(ciid);
                    }
                }

                struct Step5bStoreBuckets {
                    none_obj_stores: Vec<(FuncId, ValueId)>,
                    inst_cls_stores: HashMap<u32, Vec<(FuncId, ValueId)>>,
                    static_cls_stores: HashMap<u32, Vec<(FuncId, ValueId)>>,
                }

                impl Step5bStoreBuckets {
                    fn build(
                        ctx: &ClosedEvalCtx<'_>,
                        all_named_stores: &[(FuncId, ValueId, Sym, ValueId)],
                    ) -> Self {
                        let mut none_obj_stores = Vec::new();
                        let mut inst_cls_stores: HashMap<u32, Vec<(FuncId, ValueId)>> =
                            HashMap::new();
                        let mut static_cls_stores: HashMap<u32, Vec<(FuncId, ValueId)>> =
                            HashMap::new();
                        for &(sfid, sobj, _sname, sval) in all_named_stores {
                            match eval_closed_prov_iter(ctx, None, sfid, sobj) {
                                None => {
                                    none_obj_stores.push((sfid, sval));
                                }
                                Some(oset) => {
                                    for oit in oset {
                                        match oit {
                                            ClosedProvItem::ClassInstExact(sc)
                                            | ClosedProvItem::ClassInstSubtree(sc) => {
                                                let dst = inst_cls_stores.entry(sc).or_default();
                                                if dst.last().copied() != Some((sfid, sval)) {
                                                    dst.push((sfid, sval));
                                                }
                                            }
                                            ClosedProvItem::ClassObj(c) => {
                                                let dst = static_cls_stores.entry(c).or_default();
                                                if dst.last().copied() != Some((sfid, sval)) {
                                                    dst.push((sfid, sval));
                                                }
                                            }
                                            _ => {}
                                        }
                                    }
                                }
                            }
                        }
                        Self {
                            none_obj_stores,
                            inst_cls_stores,
                            static_cls_stores,
                        }
                    }
                }

                let mut workstack: Vec<(FuncId, ValueId, EscapeDemand)> = Vec::new();
                let mut seen: HashSet<(FuncId, ValueId, EscapeDemand)> = HashSet::new();
                let mut pending_named_stores: Vec<(BTreeSet<ClosedProvItem>, FuncId, ValueId)> =
                    Vec::new();

                for &site in &harvest.wrapper_escape_sites {
                    match site {
                        WrapperEscapeSite::Direct { func, value } => {
                            workstack.push((
                                func,
                                value,
                                EscapeDemand::Direct { inst_escapes: true },
                            ));
                        }
                        WrapperEscapeSite::AllProps { func, value } => {
                            workstack.push((
                                func,
                                value,
                                EscapeDemand::AllProps { inst_escapes: true },
                            ));
                        }
                        WrapperEscapeSite::NamedStore {
                            func,
                            object,
                            value,
                        } => match eval_closed_prov_iter(&ctx, None, func, object) {
                            Some(obj_set)
                                if !obj_set.is_empty()
                                    && obj_set.iter().all(|it| match *it {
                                        ClosedProvItem::ObjLit(li) => {
                                            harvest.obj_lits.get(&li).is_some_and(|l| l.sealed)
                                        }
                                        ClosedProvItem::ClassInstExact(c)
                                        | ClosedProvItem::ClassInstSubtree(c) => {
                                            !escaped_view_cidxs.contains(&c)
                                                && self
                                                    .classes
                                                    .get(c as usize)
                                                    .is_some_and(|cls| cls.all_subclasses_sealed)
                                        }
                                        _ => false,
                                    }) =>
                            {
                                if obj_set.iter().any(|it| {
                                    matches!(
                                        *it,
                                        ClosedProvItem::ClassInstExact(_)
                                            | ClosedProvItem::ClassInstSubtree(_)
                                    )
                                }) {
                                    pending_named_stores.push((obj_set, func, value));
                                }
                            }
                            _ => {
                                workstack.push((
                                    func,
                                    value,
                                    EscapeDemand::Direct { inst_escapes: true },
                                ));
                            }
                        },
                        WrapperEscapeSite::CallOperand {
                            func,
                            call_iid,
                            operand,
                            inst_escapes,
                        } => {
                            if !call_closed_callees.contains_key(&call_iid) {
                                workstack.push((
                                    func,
                                    operand,
                                    EscapeDemand::Direct { inst_escapes },
                                ));
                            }
                        }
                        WrapperEscapeSite::ReturnVal { func, value } => {
                            let callers = callgraph.callers_of(func);
                            self.queried_closed_caller_funcs
                                .borrow_mut()
                                .set(func.index());
                            let closed_callers =
                                closed_callers_of.get(&func).map_or(&[][..], Vec::as_slice);
                            let ret_escapes = harvest.func_escaped_as_val.get(func.index())
                                || (callers.is_empty() && closed_callers.is_empty())
                                || callers.iter().any(|&ci| {
                                    links.inst_func(module, ci) != harness_fid
                                        && !call_closed_callees.contains_key(&ci)
                                });
                            if !ret_escapes {
                                continue;
                            }
                            let non_ctor_inst_esc = !harvest
                                .ctor_owner
                                .get(func.index())
                                .is_some_and(|c| c.is_any())
                                && !reactive.is_route_factory_func(func);
                            workstack.push((
                                func,
                                value,
                                EscapeDemand::Direct {
                                    inst_escapes: non_ctor_inst_esc,
                                },
                            ));
                        }
                    }
                }

                let mut store_buckets: Option<Step5bStoreBuckets> = None;
                let mut pushed_all_named_stores = [false; 2];
                let mut pushed_all_for_prop: [HashSet<Sym>; 2] = [HashSet::new(), HashSet::new()];
                let mut pushed_inst_prop: [HashSet<(u32, Sym)>; 2] =
                    [HashSet::new(), HashSet::new()];
                let mut pushed_static_prop: [HashSet<(u32, Sym)>; 2] =
                    [HashSet::new(), HashSet::new()];
                let mut pushed_none_obj = [false; 2];
                let mut pushed_inst_cls: [HashSet<u32>; 2] = [HashSet::new(), HashSet::new()];
                let mut pushed_static_cls: [HashSet<u32>; 2] = [HashSet::new(), HashSet::new()];

                let mut esc_iters = 0usize;
                let max_esc_iters = self.classes.len().saturating_add(2);

                while !workstack.is_empty() && esc_iters < max_esc_iters {
                    let mut esc_changed = false;
                    esc_iters += 1;

                    while let Some((func, cur_v, demand)) = workstack.pop() {
                        let pv = peel_movs(module, cur_v);
                        if !seen.insert((func, pv, demand)) || is_nullish_const_val(module, pv) {
                            continue;
                        }
                        match eval_closed_prov_iter(&ctx, None, func, pv) {
                            Some(pset) => match demand {
                                EscapeDemand::Direct { inst_escapes } => {
                                    inspect_prov_items(
                                        &pset,
                                        inst_escapes,
                                        &mut workstack,
                                        &mut round_unsealed_wrappers,
                                        &mut escaped_view_cidxs,
                                        &mut esc_changed,
                                    );
                                }
                                EscapeDemand::NamedProp { prop, inst_escapes } => {
                                    let idx = usize::from(inst_escapes);
                                    for item in pset {
                                        match item {
                                            ClosedProvItem::ClassInstExact(c)
                                            | ClosedProvItem::ClassInstSubtree(c) => {
                                                let family = related_class_family(&self.classes, c);
                                                for &rc in &family {
                                                    if let Some(fset) =
                                                        self.inst_field_prov.get(&(rc, prop))
                                                    {
                                                        inspect_prov_items(
                                                            fset,
                                                            inst_escapes,
                                                            &mut workstack,
                                                            &mut round_unsealed_wrappers,
                                                            &mut escaped_view_cidxs,
                                                            &mut esc_changed,
                                                        );
                                                    }
                                                }
                                                let any_unsealed = family.iter().any(|&rc| {
                                                    !self.classes[rc as usize].class_inst_sealed
                                                });
                                                if any_unsealed {
                                                    if !pushed_all_named_stores[idx]
                                                        && pushed_all_for_prop[idx].insert(prop)
                                                        && let Some(stores) =
                                                            harvest.named_stores_by_prop.get(&prop)
                                                    {
                                                        for &(sfid, _sobj, sval) in stores {
                                                            workstack.push((
                                                                sfid,
                                                                sval,
                                                                EscapeDemand::Direct {
                                                                    inst_escapes,
                                                                },
                                                            ));
                                                        }
                                                    }
                                                } else if !pushed_all_named_stores[idx]
                                                    && !pushed_all_for_prop[idx].contains(&prop)
                                                    && family.iter().any(|&rc| {
                                                        !self
                                                            .inst_field_prov
                                                            .contains_key(&(rc, prop))
                                                    })
                                                    && pushed_inst_prop[idx].insert((c, prop))
                                                    && let Some(stores) =
                                                        harvest.named_stores_by_prop.get(&prop)
                                                {
                                                    for &(sfid, sobj, sval) in stores {
                                                        if eval_closed_prov_iter(
                                                            &ctx, None, sfid, sobj,
                                                        )
                                                        .is_none_or(|oset| {
                                                            oset.iter().any(|oit| {
                                                                matches!(
                                                                    *oit,
                                                                    ClosedProvItem::ClassInstExact(sc)
                                                                        | ClosedProvItem::ClassInstSubtree(sc)
                                                                        if family.contains(&sc)
                                                                )
                                                            })
                                                        }) {
                                                            workstack.push((
                                                                sfid,
                                                                sval,
                                                                EscapeDemand::Direct {
                                                                    inst_escapes,
                                                                },
                                                            ));
                                                        }
                                                    }
                                                }
                                            }
                                            ClosedProvItem::ObjLit(li) => {
                                                if let Some(lset) =
                                                    self.obj_lit_prop_prov.get(&(li, prop))
                                                {
                                                    inspect_prov_items(
                                                        lset,
                                                        inst_escapes,
                                                        &mut workstack,
                                                        &mut round_unsealed_wrappers,
                                                        &mut escaped_view_cidxs,
                                                        &mut esc_changed,
                                                    );
                                                }
                                                if let Some(st) = harvest
                                                    .obj_lits
                                                    .get(&li)
                                                    .and_then(|o| o.stores.get(&prop))
                                                {
                                                    for &(sfid, sval) in st {
                                                        workstack.push((
                                                            sfid,
                                                            sval,
                                                            EscapeDemand::Direct { inst_escapes },
                                                        ));
                                                    }
                                                }
                                                push_plain_container_entries(
                                                    &mut workstack,
                                                    li,
                                                    demand,
                                                );
                                            }
                                            ClosedProvItem::ClassObj(c) => {
                                                if let Some(fset) =
                                                    self.static_field_prov.get(&(c, prop))
                                                {
                                                    inspect_prov_items(
                                                        fset,
                                                        inst_escapes,
                                                        &mut workstack,
                                                        &mut round_unsealed_wrappers,
                                                        &mut escaped_view_cidxs,
                                                        &mut esc_changed,
                                                    );
                                                }
                                                if (!self.classes[c as usize].class_obj_sealed
                                                    || !self
                                                        .static_field_prov
                                                        .contains_key(&(c, prop)))
                                                    && !pushed_all_named_stores[idx]
                                                    && !pushed_all_for_prop[idx].contains(&prop)
                                                    && pushed_static_prop[idx].insert((c, prop))
                                                    && let Some(stores) =
                                                        harvest.named_stores_by_prop.get(&prop)
                                                {
                                                    for &(sfid, sobj, sval) in stores {
                                                        if eval_closed_prov_iter(
                                                            &ctx, None, sfid, sobj,
                                                        )
                                                        .is_none_or(|oset| {
                                                            oset.contains(
                                                                &ClosedProvItem::ClassObj(c),
                                                            )
                                                        }) {
                                                            workstack.push((
                                                                sfid,
                                                                sval,
                                                                EscapeDemand::Direct {
                                                                    inst_escapes,
                                                                },
                                                            ));
                                                        }
                                                    }
                                                }
                                            }
                                            _ => {}
                                        }
                                    }
                                }
                                EscapeDemand::AllProps { inst_escapes } => {
                                    let idx = usize::from(inst_escapes);
                                    for item in pset {
                                        match item {
                                            ClosedProvItem::ClassInstExact(c)
                                            | ClosedProvItem::ClassInstSubtree(c) => {
                                                let family = related_class_family(&self.classes, c);
                                                for &rc in &family {
                                                    for (_, fset) in self.inst_field_prov.range(
                                                        (rc, Sym::new(0))
                                                            ..=(rc, Sym::new(u32::MAX)),
                                                    ) {
                                                        inspect_prov_items(
                                                            fset,
                                                            inst_escapes,
                                                            &mut workstack,
                                                            &mut round_unsealed_wrappers,
                                                            &mut escaped_view_cidxs,
                                                            &mut esc_changed,
                                                        );
                                                    }
                                                }
                                                for &(w_iid, store_fi) in
                                                    &harvest.wrapper_this_store_funcs
                                                {
                                                    let hits_family = unique_inst_or_ctor_class(
                                                        &harvest.ctor_owner,
                                                        &harvest.method_owner,
                                                        store_fi,
                                                    )
                                                    .is_none_or(|oc| family.contains(&oc))
                                                        || harvest
                                                            .all_owner_classes_of
                                                            .get(store_fi)
                                                            .is_some_and(|ocs| {
                                                                ocs.iter()
                                                                    .any(|oc| family.contains(oc))
                                                            });
                                                    if hits_family {
                                                        round_unsealed_wrappers.insert(w_iid);
                                                    }
                                                }
                                                let any_unsealed = family.iter().any(|&rc| {
                                                    !self.classes[rc as usize].class_inst_sealed
                                                });
                                                if any_unsealed {
                                                    if !pushed_all_named_stores[idx] {
                                                        pushed_all_named_stores[idx] = true;
                                                        for &(sfid, _sobj, _sname, sval) in
                                                            &harvest.all_named_stores
                                                        {
                                                            workstack.push((
                                                                sfid,
                                                                sval,
                                                                EscapeDemand::Direct {
                                                                    inst_escapes,
                                                                },
                                                            ));
                                                        }
                                                    }
                                                } else if !pushed_all_named_stores[idx] {
                                                    let buckets =
                                                        store_buckets.get_or_insert_with(|| {
                                                            Step5bStoreBuckets::build(
                                                                &ctx,
                                                                &harvest.all_named_stores,
                                                            )
                                                        });
                                                    if !pushed_none_obj[idx] {
                                                        pushed_none_obj[idx] = true;
                                                        for &(sfid, sval) in
                                                            &buckets.none_obj_stores
                                                        {
                                                            workstack.push((
                                                                sfid,
                                                                sval,
                                                                EscapeDemand::Direct {
                                                                    inst_escapes,
                                                                },
                                                            ));
                                                        }
                                                    }
                                                    for &sc in &family {
                                                        if pushed_inst_cls[idx].insert(sc)
                                                            && let Some(stores) =
                                                                buckets.inst_cls_stores.get(&sc)
                                                        {
                                                            for &(sfid, sval) in stores {
                                                                workstack.push((
                                                                    sfid,
                                                                    sval,
                                                                    EscapeDemand::Direct {
                                                                        inst_escapes,
                                                                    },
                                                                ));
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                            ClosedProvItem::ObjLit(li) => {
                                                if let Some(info) = harvest.obj_lits.get(&li) {
                                                    for stores in info.stores.values() {
                                                        for &(sfid, sval) in stores {
                                                            workstack.push((
                                                                sfid,
                                                                sval,
                                                                EscapeDemand::Direct {
                                                                    inst_escapes,
                                                                },
                                                            ));
                                                        }
                                                    }
                                                }
                                                push_plain_container_entries(
                                                    &mut workstack,
                                                    li,
                                                    demand,
                                                );
                                            }
                                            ClosedProvItem::ClassObj(c) => {
                                                for (_, fset) in self.static_field_prov.range(
                                                    (c, Sym::new(0))..=(c, Sym::new(u32::MAX)),
                                                ) {
                                                    inspect_prov_items(
                                                        fset,
                                                        inst_escapes,
                                                        &mut workstack,
                                                        &mut round_unsealed_wrappers,
                                                        &mut escaped_view_cidxs,
                                                        &mut esc_changed,
                                                    );
                                                }
                                                if !self.classes[c as usize].class_obj_sealed {
                                                    if !pushed_all_named_stores[idx] {
                                                        pushed_all_named_stores[idx] = true;
                                                        for &(sfid, _sobj, _sname, sval) in
                                                            &harvest.all_named_stores
                                                        {
                                                            workstack.push((
                                                                sfid,
                                                                sval,
                                                                EscapeDemand::Direct {
                                                                    inst_escapes,
                                                                },
                                                            ));
                                                        }
                                                    }
                                                } else if !pushed_all_named_stores[idx] {
                                                    let buckets =
                                                        store_buckets.get_or_insert_with(|| {
                                                            Step5bStoreBuckets::build(
                                                                &ctx,
                                                                &harvest.all_named_stores,
                                                            )
                                                        });
                                                    if !pushed_none_obj[idx] {
                                                        pushed_none_obj[idx] = true;
                                                        for &(sfid, sval) in
                                                            &buckets.none_obj_stores
                                                        {
                                                            workstack.push((
                                                                sfid,
                                                                sval,
                                                                EscapeDemand::Direct {
                                                                    inst_escapes,
                                                                },
                                                            ));
                                                        }
                                                    }
                                                    if pushed_static_cls[idx].insert(c)
                                                        && let Some(stores) =
                                                            buckets.static_cls_stores.get(&c)
                                                    {
                                                        for &(sfid, sval) in stores {
                                                            workstack.push((
                                                                sfid,
                                                                sval,
                                                                EscapeDemand::Direct {
                                                                    inst_escapes,
                                                                },
                                                            ));
                                                        }
                                                    }
                                                }
                                            }
                                            _ => {}
                                        }
                                    }
                                }
                            },
                            None => match module.value(pv).map(|v| v.def) {
                                None | Some(ValueDef::Const(_)) => {}
                                Some(ValueDef::Param(_) | ValueDef::ExceptionParam(_)) => {
                                    if harvest.this_param_of.get(func.index()).copied().flatten()
                                        == Some(pv)
                                        && let Some(ocs) =
                                            harvest.all_owner_classes_of.get(func.index())
                                    {
                                        for &oc in ocs {
                                            for rc in related_class_family(&self.classes, oc) {
                                                esc_changed |= escaped_view_cidxs.insert(rc);
                                            }
                                        }
                                    }
                                    if let Some(fd) = module.func(func)
                                        && let Some(pos) = fd.params.iter().position(|&p| p == pv)
                                    {
                                        self.queried_closed_caller_funcs
                                            .borrow_mut()
                                            .set(func.index());
                                        let binding = param_binding(module, func);
                                        let caller_iter = callgraph
                                            .callers_of(func)
                                            .iter()
                                            .copied()
                                            .chain(
                                                harvest
                                                    .direct_func_calls
                                                    .get(&func)
                                                    .into_iter()
                                                    .flatten()
                                                    .copied(),
                                            )
                                            .chain(
                                                closed_callers_of
                                                    .get(&func)
                                                    .into_iter()
                                                    .flatten()
                                                    .copied(),
                                            );
                                        for ciid in caller_iter {
                                            let Some(cf) = links.inst_func(module, ciid) else {
                                                continue;
                                            };
                                            let Some(Op::Call {
                                                this, args, kind, ..
                                            }) = module.inst(ciid).map(|i| &i.op)
                                            else {
                                                continue;
                                            };
                                            match binding {
                                                ParamBinding::Precise {
                                                    this_slot,
                                                    formal_base,
                                                } => {
                                                    if Some(pos) == this_slot {
                                                        if let Some(t) = *this {
                                                            workstack.push((cf, t, demand));
                                                        }
                                                    } else if let Some(arg_i) =
                                                        pos.checked_sub(formal_base)
                                                    {
                                                        match kind {
                                                            CallKind::Direct
                                                            | CallKind::Dynamic
                                                            | CallKind::New
                                                            | CallKind::Super
                                                            | CallKind::SuperArrow => {
                                                                if let Some(&av) = args.get(arg_i) {
                                                                    workstack
                                                                        .push((cf, av, demand));
                                                                }
                                                            }
                                                            CallKind::Apply
                                                            | CallKind::NewSpread
                                                            | CallKind::SuperSpread => {
                                                                if let Some(&arr_v) = args.first() {
                                                                    workstack.push((
                                                                        cf,
                                                                        arr_v,
                                                                        EscapeDemand::AllProps {
                                                                            inst_escapes: true,
                                                                        },
                                                                    ));
                                                                }
                                                            }
                                                            CallKind::SuperForwardAllArgs
                                                            | CallKind::ClassInit => {}
                                                        }
                                                    }
                                                }
                                                ParamBinding::OverApproxAll => {
                                                    if let Some(t) = *this {
                                                        workstack.push((cf, t, demand));
                                                    }
                                                    for &av in args {
                                                        workstack.push((cf, av, demand));
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                                Some(ValueDef::Inst(def_iid)) => {
                                    match module.inst(def_iid).map(|i| &i.op) {
                                        Some(
                                            Op::Mov { src }
                                            | Op::AllocClosure { func: src }
                                            | Op::Await { value: src }
                                            | Op::AwaitUncaught { value: src, .. },
                                        ) => {
                                            workstack.push((func, *src, demand));
                                        }
                                        Some(Op::ResumeGenerator { .. }) => {
                                            if !coroutines.is_pairing_incomplete(def_iid) {
                                                for &av in coroutines.awaited_values(def_iid) {
                                                    workstack.push((func, av, demand));
                                                }
                                            }
                                        }
                                        Some(Op::Phi { entries }) => {
                                            for entry in entries {
                                                if !edge_is_pruned_exceptional(module, &entry.edge)
                                                {
                                                    workstack.push((func, entry.value, demand));
                                                }
                                            }
                                        }
                                        Some(Op::LoadProp { object, name })
                                        | Some(Op::LoadSuper {
                                            this_value: object,
                                            key: SuperKey::Name(name),
                                            ..
                                        }) => {
                                            let prop_demand = EscapeDemand::NamedProp {
                                                prop: *name,
                                                inst_escapes: demand.inst_escapes(),
                                            };
                                            workstack.push((func, *object, prop_demand));
                                            if let Some(ai) = plain_alloc_inst_id(module, *object) {
                                                push_plain_container_entries(
                                                    &mut workstack,
                                                    ai,
                                                    prop_demand,
                                                );
                                            }
                                        }
                                        Some(Op::LoadSuper {
                                            this_value: object,
                                            key: SuperKey::Dynamic(_),
                                            ..
                                        }) => {
                                            workstack.push((
                                                func,
                                                *object,
                                                EscapeDemand::AllProps { inst_escapes: true },
                                            ));
                                        }
                                        Some(Op::LoadPropDyn { object, key }) => {
                                            let resolved = const_id_of(module, *key)
                                                .map_or(ConstPropKey::Opaque, |cid| {
                                                    resolve_const_prop_key(module, cid)
                                                });
                                            match resolved {
                                                ConstPropKey::Sym(sym) => {
                                                    let prop_demand = EscapeDemand::NamedProp {
                                                        prop: sym,
                                                        inst_escapes: demand.inst_escapes(),
                                                    };
                                                    workstack.push((func, *object, prop_demand));
                                                    if let Some(ai) =
                                                        plain_alloc_inst_id(module, *object)
                                                    {
                                                        push_plain_container_entries(
                                                            &mut workstack,
                                                            ai,
                                                            prop_demand,
                                                        );
                                                    }
                                                }
                                                ConstPropKey::UninternedScalar
                                                | ConstPropKey::Opaque => {
                                                    workstack.push((
                                                        func,
                                                        *object,
                                                        EscapeDemand::AllProps {
                                                            inst_escapes: true,
                                                        },
                                                    ));
                                                }
                                            }
                                        }
                                        Some(Op::LoadPropIdx { object, .. }) => {
                                            workstack.push((
                                                func,
                                                *object,
                                                EscapeDemand::AllProps { inst_escapes: true },
                                            ));
                                        }
                                        Some(
                                            Op::CopyDataProps { src, .. }
                                            | Op::CreateObjectWithExcludedKeys { obj: src, .. },
                                        ) => {
                                            workstack.push((
                                                func,
                                                *src,
                                                EscapeDemand::AllProps { inst_escapes: true },
                                            ));
                                            push_plain_container_entries(
                                                &mut workstack,
                                                def_iid,
                                                demand,
                                            );
                                        }
                                        Some(Op::AllocArray { .. } | Op::AllocObject { .. }) => {
                                            push_plain_container_entries(
                                                &mut workstack,
                                                def_iid,
                                                demand,
                                            );
                                            if let Some(info) = harvest.obj_lits.get(&def_iid) {
                                                match demand {
                                                    EscapeDemand::NamedProp {
                                                        prop,
                                                        inst_escapes,
                                                    } => {
                                                        if let Some(st) = info.stores.get(&prop) {
                                                            for &(sfid, sval) in st {
                                                                workstack.push((
                                                                    sfid,
                                                                    sval,
                                                                    EscapeDemand::Direct {
                                                                        inst_escapes,
                                                                    },
                                                                ));
                                                            }
                                                        }
                                                    }
                                                    EscapeDemand::Direct { inst_escapes }
                                                    | EscapeDemand::AllProps { inst_escapes } => {
                                                        for stores in info.stores.values() {
                                                            for &(sfid, sval) in stores {
                                                                workstack.push((
                                                                    sfid,
                                                                    sval,
                                                                    EscapeDemand::Direct {
                                                                        inst_escapes,
                                                                    },
                                                                ));
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                        Some(Op::GetLexVar { slot, kind, .. }) => {
                                            let f_cid =
                                                links.func_class(func).unwrap_or_else(|| {
                                                    module
                                                        .func(func)
                                                        .map_or(ClassId::new(0), |fd| fd.class_id)
                                                });
                                            let eids = static_lex_env.env_ids_at(def_iid);
                                            if *kind != LexEnvKind::Patch
                                                && !harvest
                                                    .unmapped_lex_put_classes
                                                    .contains(&f_cid)
                                                && !eids.is_empty()
                                            {
                                                for &eid in eids {
                                                    if let Some(stores) =
                                                        harvest.lex_stores.get(&(eid, *slot))
                                                    {
                                                        for &(sfid, sval) in stores {
                                                            workstack.push((sfid, sval, demand));
                                                        }
                                                    }
                                                }
                                            } else if *kind != LexEnvKind::Patch {
                                                for (&(_, s), stores) in &harvest.lex_stores {
                                                    if s == *slot {
                                                        for &(sfid, sval) in stores {
                                                            let sf_cid = links
                                                                .func_class(sfid)
                                                                .unwrap_or_else(|| {
                                                                    module.func(sfid).map_or(
                                                                        ClassId::new(0),
                                                                        |fd| fd.class_id,
                                                                    )
                                                                });
                                                            if sf_cid == f_cid {
                                                                workstack
                                                                    .push((sfid, sval, demand));
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                        Some(Op::LoadModuleVar { index, kind })
                                            if links.has_multi_record_esm() =>
                                        {
                                            let f_cid =
                                                links.func_class(func).unwrap_or_else(|| {
                                                    module
                                                        .func(func)
                                                        .map_or(ClassId::new(0), |fd| fd.class_id)
                                                });
                                            if kind.is_local() {
                                                let sr = ModuleSlotRef {
                                                    class_id: f_cid,
                                                    slot: *index,
                                                };
                                                for &(sfid, sval) in links.stored_values(sr) {
                                                    workstack.push((sfid, sval, demand));
                                                }
                                            } else if let Some(t) =
                                                links.external_load(f_cid, *index)
                                                && !t.unresolved_external
                                            {
                                                for &sr in &t.slots {
                                                    for &(sfid, sval) in links.stored_values(sr) {
                                                        workstack.push((sfid, sval, demand));
                                                    }
                                                }
                                            }
                                        }
                                        Some(Op::Call { args, .. }) => {
                                            if let Some(raw_arg) =
                                                reactive.get_raw_object_arg(def_iid)
                                            {
                                                workstack.push((func, raw_arg, demand));
                                            } else if reactive.is_observed_decorator_call(def_iid)
                                                && let [arg0] = args.as_slice()
                                            {
                                                workstack.push((func, *arg0, demand));
                                            }
                                            let cal_iter = callgraph
                                                .callees_of_call_at(def_iid)
                                                .iter()
                                                .copied()
                                                .chain(
                                                    call_closed_callees
                                                        .get(&def_iid)
                                                        .into_iter()
                                                        .flatten()
                                                        .copied(),
                                                );
                                            for cf in cal_iter {
                                                if let Some(rets) =
                                                    harvest.func_sync_returns.get(cf.index())
                                                {
                                                    for &rv in rets {
                                                        workstack.push((cf, rv, demand));
                                                    }
                                                }
                                            }
                                        }
                                        _ => {}
                                    }
                                }
                            },
                        }
                    }

                    if esc_changed && esc_iters < max_esc_iters && !pending_named_stores.is_empty()
                    {
                        pending_named_stores.retain(|(obj_set, func, value)| {
                            let still_sealed = !obj_set.iter().any(|it| {
                                matches!(
                                    *it,
                                    ClosedProvItem::ClassInstExact(c)
                                        | ClosedProvItem::ClassInstSubtree(c)
                                        if escaped_view_cidxs.contains(&c)
                                )
                            });
                            if !still_sealed {
                                workstack.push((
                                    *func,
                                    *value,
                                    EscapeDemand::Direct { inst_escapes: true },
                                ));
                            }
                            still_sealed
                        });
                    }
                }
            }

            for &(w_iid, fi) in &harvest.wrapper_this_store_funcs {
                let owner_sealed =
                    unique_inst_or_ctor_class(&harvest.ctor_owner, &harvest.method_owner, fi)
                        .is_some_and(|cidx| {
                            !self.method_this_open.get(fi).copied().unwrap_or(true)
                                && !escaped_view_cidxs.contains(&cidx)
                                && self
                                    .classes
                                    .get(cidx as usize)
                                    .is_some_and(|cls| cls.all_subclasses_sealed)
                        });
                if !owner_sealed {
                    round_unsealed_wrappers.insert(w_iid);
                }
            }
            for (&(rc, _), fset) in &self.inst_field_prov {
                if escaped_view_cidxs.contains(&rc) {
                    for item in fset {
                        if let ClosedProvItem::ReactiveWrapper(w_iid) = *item {
                            round_unsealed_wrappers.insert(w_iid);
                        }
                    }
                }
            }

            let mut node_seeds: BTreeMap<ReactiveSyncNode, Option<BTreeSet<ClosedProvItem>>> =
                BTreeMap::new();
            let mut adj: BTreeMap<ReactiveSyncNode, BTreeSet<ReactiveSyncNode>> = BTreeMap::new();
            let has_dyn_provide = reactive.has_dynamic_provide_alias();
            let mut has_unresolved_twoway_source = false;

            let add_edge =
                |seeds: &mut BTreeMap<ReactiveSyncNode, Option<BTreeSet<ClosedProvItem>>>,
                 edges: &mut BTreeMap<ReactiveSyncNode, BTreeSet<ReactiveSyncNode>>,
                 u: ReactiveSyncNode,
                 v: ReactiveSyncNode| {
                    seeds.entry(u).or_insert_with(|| Some(BTreeSet::new()));
                    seeds.entry(v).or_insert_with(|| Some(BTreeSet::new()));
                    if u != v {
                        edges.entry(u).or_default().insert(v);
                        edges.entry(v).or_default().insert(u);
                    }
                };
            let insert_seed_item =
                |seeds: &mut BTreeMap<ReactiveSyncNode, Option<BTreeSet<ClosedProvItem>>>,
                 node: ReactiveSyncNode,
                 item: ClosedProvItem| {
                    let entry = seeds.entry(node).or_insert_with(|| Some(BTreeSet::new()));
                    if let Some(set) = entry {
                        set.insert(item);
                        if set.len() > MAX_CLOSED_PROV {
                            *entry = None;
                        }
                    }
                };

            for &uw in &round_unsealed_wrappers {
                node_seeds.insert(ReactiveSyncNode::Wrapper(uw), None);
            }

            for (w_iid, wcall) in reactive.wrapper_calls_iter() {
                let w_node = ReactiveSyncNode::Wrapper(w_iid);
                let is_unsealed = round_unsealed_wrappers.contains(&w_iid);
                if is_unsealed {
                    node_seeds.insert(w_node, None);
                }
                match wcall.kind {
                    ReactiveWrapperKind::ChannelBacked => {
                        node_seeds.insert(w_node, None);
                    }
                    ReactiveWrapperKind::ObservedLocal
                    | ReactiveWrapperKind::SynchedOneWay
                    | ReactiveWrapperKind::SynchedObjectLink => {
                        if is_unsealed {
                            continue;
                        }
                        node_seeds
                            .entry(w_node)
                            .or_insert_with(|| Some(BTreeSet::new()));
                        if let Some(init_v) = wcall.init_arg
                            && !is_nullish_const_val(module, init_v)
                        {
                            let raw = eval_closed_prov_iter(&ctx, None, wcall.func, init_v);
                            if let Some(ref raw_set) = raw
                                && raw_set.is_empty()
                            {
                                continue;
                            }
                            let unwrapped = unwrap_items(raw, &self.wrapper_prov);
                            let entry = node_seeds
                                .entry(w_node)
                                .or_insert_with(|| Some(BTreeSet::new()));
                            let _ = merge_closed_prov_set(entry, unwrapped.as_ref());
                        }
                    }
                    ReactiveWrapperKind::SynchedTwoWay => {
                        if !is_unsealed {
                            node_seeds
                                .entry(w_node)
                                .or_insert_with(|| Some(BTreeSet::new()));
                        }
                        match wcall.init_arg {
                            None => {
                                node_seeds.insert(w_node, None);
                                has_unresolved_twoway_source = true;
                            }
                            Some(init_v) if !is_nullish_const_val(module, init_v) => {
                                match eval_closed_prov_iter(&ctx, None, wcall.func, init_v) {
                                    None => {
                                        node_seeds.insert(w_node, None);
                                        has_unresolved_twoway_source = true;
                                    }
                                    Some(raw_set) => {
                                        for it in raw_set {
                                            match it {
                                                ClosedProvItem::ReactiveWrapper(src_w) => {
                                                    let src_node = ReactiveSyncNode::Wrapper(src_w);
                                                    add_edge(
                                                        &mut node_seeds,
                                                        &mut adj,
                                                        w_node,
                                                        src_node,
                                                    );
                                                    if round_unsealed_wrappers.contains(&src_w)
                                                        || reactive.wrapper_kind(src_w)
                                                            == Some(
                                                                ReactiveWrapperKind::ChannelBacked,
                                                            )
                                                        || reactive.wrapper_call(src_w).is_none()
                                                    {
                                                        node_seeds.insert(src_node, None);
                                                    }
                                                }
                                                other => {
                                                    insert_seed_item(
                                                        &mut node_seeds,
                                                        w_node,
                                                        other,
                                                    );
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            Some(_) => {}
                        }
                    }
                    ReactiveWrapperKind::ContextConsume { alias } => {
                        let alias_node = ReactiveSyncNode::Alias(alias);
                        add_edge(&mut node_seeds, &mut adj, w_node, alias_node);
                        if has_dyn_provide || !reactive.has_provider_for(alias) {
                            node_seeds.insert(alias_node, None);
                        }
                    }
                }
            }

            // Direct `.set(v)` / `.reset(v)` writes (skipping recognized bridge setter bodies
            // only on sealed classes whose setter `this` is closed).
            let bridge_setter_funcs: HashSet<FuncId> = self
                .classes
                .iter()
                .enumerate()
                .filter(|&(cidx_u, cls)| {
                    cls.all_subclasses_sealed && !escaped_view_cidxs.contains(&(cidx_u as u32))
                })
                .flat_map(|(_, cls)| reactive.bridges_of_class(cls.def_inst).iter())
                .filter_map(|b| b.setter)
                .filter(|&setter_fid| {
                    !self
                        .method_this_open
                        .get(setter_fid.index())
                        .copied()
                        .unwrap_or(true)
                })
                .collect();

            for (_call_iid, wsite) in reactive.wrapper_method_calls_iter() {
                let WrapperMethodOp::Set(val_arg) = wsite.op else {
                    continue;
                };
                if bridge_setter_funcs.contains(&wsite.func) {
                    continue;
                }
                if is_nullish_const_val(module, val_arg) {
                    continue;
                }
                let val_prov = unwrap_items(
                    eval_closed_prov_iter(&ctx, None, wsite.func, val_arg),
                    &self.wrapper_prov,
                );
                if let Some(ref ps) = val_prov
                    && ps.is_empty()
                {
                    continue;
                }
                if let Some(recv_prov) = eval_closed_prov_iter(&ctx, None, wsite.func, wsite.recv) {
                    for r_item in recv_prov {
                        if let ClosedProvItem::ReactiveWrapper(target_w) = r_item {
                            let entry = node_seeds
                                .entry(ReactiveSyncNode::Wrapper(target_w))
                                .or_insert_with(|| Some(BTreeSet::new()));
                            let _ = merge_closed_prov_set(entry, val_prov.as_ref());
                        }
                    }
                } else {
                    for (target_w, _) in reactive.wrapper_calls_iter() {
                        if !round_unsealed_wrappers.contains(&target_w) {
                            let entry = node_seeds
                                .entry(ReactiveSyncNode::Wrapper(target_w))
                                .or_insert_with(|| Some(BTreeSet::new()));
                            let _ = merge_closed_prov_set(entry, val_prov.as_ref());
                        }
                    }
                }
            }

            // Bridged `this.<prop> = val` writes and open-receiver poison on bridged props.
            for (rc, backing_prop, val_prov_raw) in bridged_setter_writes {
                let unwrapped = unwrap_items(val_prov_raw, &self.wrapper_prov);
                if let Some(ref us) = unwrapped
                    && us.is_empty()
                {
                    continue;
                }
                if let Some(bset) = self.inst_field_prov.get(&(rc, backing_prop)) {
                    for bitem in bset {
                        if let ClosedProvItem::ReactiveWrapper(target_w) = *bitem {
                            let entry = node_seeds
                                .entry(ReactiveSyncNode::Wrapper(target_w))
                                .or_insert_with(|| Some(BTreeSet::new()));
                            let _ = merge_closed_prov_set(entry, unwrapped.as_ref());
                        }
                    }
                }
            }
            for cls in &self.classes {
                for bridge in reactive.bridges_of_class(cls.def_inst) {
                    if open_written_props.contains(&bridge.prop)
                        && let Some(cidx) = harvest
                            .class_by_inst
                            .get(cls.def_inst.index())
                            .copied()
                            .flatten()
                        && let Some(bset) = self.inst_field_prov.get(&(cidx, bridge.backing_prop))
                    {
                        for bitem in bset {
                            if let ClosedProvItem::ReactiveWrapper(target_w) = *bitem {
                                node_seeds.insert(ReactiveSyncNode::Wrapper(target_w), None);
                            }
                        }
                    }
                }
            }

            // `@Provide` (`addProvidedVar(alias, wrapper_or_val)`) seeds & undirected edges.
            let mut unresolved_provider_aliases: HashSet<Sym> = HashSet::new();
            for (&alias, sites) in reactive.all_providers() {
                let alias_node = ReactiveSyncNode::Alias(alias);
                node_seeds
                    .entry(alias_node)
                    .or_insert_with(|| Some(BTreeSet::new()));
                if sites.is_empty() || has_dyn_provide {
                    node_seeds.insert(alias_node, None);
                }
                for psite in sites {
                    if is_nullish_const_val(module, psite.value) {
                        continue;
                    }
                    match eval_closed_prov_iter(&ctx, None, psite.func, psite.value) {
                        None => {
                            node_seeds.insert(alias_node, None);
                            unresolved_provider_aliases.insert(alias);
                        }
                        Some(raw_set) => {
                            for it in raw_set {
                                match it {
                                    ClosedProvItem::ReactiveWrapper(pw) => {
                                        let pw_node = ReactiveSyncNode::Wrapper(pw);
                                        add_edge(&mut node_seeds, &mut adj, pw_node, alias_node);
                                        if round_unsealed_wrappers.contains(&pw)
                                            || reactive.wrapper_kind(pw)
                                                == Some(ReactiveWrapperKind::ChannelBacked)
                                            || reactive.wrapper_call(pw).is_none()
                                        {
                                            node_seeds.insert(pw_node, None);
                                        }
                                    }
                                    other => {
                                        insert_seed_item(&mut node_seeds, alias_node, other);
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // Non-recursive LIFO workstack DFS connected-component join over `ReactiveSyncNode`.
            let mut next_wrapper_prov = BTreeMap::new();
            let mut next_provide_prov = BTreeMap::new();
            if !has_dyn_provide
                && unresolved_provider_aliases.is_empty()
                && !has_unresolved_twoway_source
            {
                let mut visited: BTreeSet<ReactiveSyncNode> = BTreeSet::new();
                let mut work: Vec<ReactiveSyncNode> = Vec::new();
                let mut comp_nodes: Vec<ReactiveSyncNode> = Vec::new();
                for &start in node_seeds.keys() {
                    if !visited.insert(start) {
                        continue;
                    }
                    comp_nodes.clear();
                    let mut comp_prov: Option<BTreeSet<ClosedProvItem>> = Some(BTreeSet::new());
                    work.push(start);
                    while let Some(cur) = work.pop() {
                        comp_nodes.push(cur);
                        match node_seeds.get(&cur) {
                            Some(Some(s)) if s.is_empty() => {}
                            Some(Some(s)) => {
                                let _ = merge_closed_prov_set(&mut comp_prov, Some(s));
                            }
                            Some(None) | None => {
                                comp_prov = None;
                            }
                        }
                        if let Some(neighbors) = adj.get(&cur) {
                            for &nb in neighbors {
                                if visited.insert(nb) {
                                    work.push(nb);
                                }
                            }
                        }
                    }
                    if let Some(union_set) = comp_prov
                        && !union_set.is_empty()
                    {
                        for &node in &comp_nodes {
                            match node {
                                ReactiveSyncNode::Wrapper(w) => {
                                    if !round_unsealed_wrappers.contains(&w)
                                        && reactive.wrapper_kind(w)
                                            != Some(ReactiveWrapperKind::ChannelBacked)
                                        && reactive.wrapper_call(w).is_some()
                                    {
                                        next_wrapper_prov.insert(w, union_set.clone());
                                    }
                                }
                                ReactiveSyncNode::Alias(a) => {
                                    next_provide_prov.insert(a, union_set.clone());
                                }
                            }
                        }
                    }
                }
            }

            if next_wrapper_prov != self.wrapper_prov {
                changed = true;
                step5_and_5b_changed = true;
                self.wrapper_prov = next_wrapper_prov;
                self.memo.borrow_mut().clear();
            }
            if next_provide_prov != self.provide_prov {
                changed = true;
                step5_and_5b_changed = true;
                self.provide_prov = next_provide_prov;
            }
            if step5_and_5b_changed {
                *clean_steps = 0;
            } else {
                *clean_steps += 1;
                if allow_early_stop && *clean_steps >= 8 {
                    return (changed, true);
                }
            }
        }

        // 6. Synchronous function return provenance.
        {
            let ctx = self.eval_ctx(
                module,
                uses,
                links,
                static_lex_env,
                coroutines,
                reactive,
                callgraph,
                oracle,
                harness_fid,
                harvest,
                call_closed_callees,
            );
            let mut ret_updates: Vec<(usize, Option<BTreeSet<ClosedProvItem>>)> = Vec::new();
            for &fid in &harvest.sync_return_funcs {
                let fi = fid.index();
                let rvs = &harvest.func_sync_returns[fi];
                let mut acc: Option<BTreeSet<ClosedProvItem>> = Some(BTreeSet::new());
                let mut any_non_null = false;
                for &rv in rvs {
                    if is_nullish_const_val(module, rv) {
                        continue;
                    }
                    let p = eval_closed_prov_iter(&ctx, None, fid, rv);
                    if let Some(ref ps) = p
                        && ps.is_empty()
                    {
                        continue;
                    }
                    any_non_null = true;
                    if !merge_closed_prov_set(&mut acc, p.as_ref()) {
                        break;
                    }
                }
                let next_val = acc.filter(|s| any_non_null && !s.is_empty());
                if self.func_ret_prov[fi] != next_val {
                    ret_updates.push((fi, next_val));
                }
            }
            if !ret_updates.is_empty() {
                changed = true;
                for (fi, next_val) in ret_updates {
                    self.func_ret_prov[fi] = next_val;
                }
                self.memo.borrow_mut().clear();
                *clean_steps = 0;
            } else {
                *clean_steps += 1;
                if allow_early_stop && *clean_steps >= 8 {
                    return (changed, true);
                }
            }
        }
        (changed, false)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "certifies all non-base-complete call sites against current round provenance"
    )]
    fn certify_all_calls(
        &self,
        module: &Module,
        uses: &ModuleUses,
        links: &ModuleLinkTable,
        static_lex_env: &StaticLexEnvIndex,
        coroutines: &CoroutineIndex,
        reactive: &ReactiveModelIndex,
        callgraph: &CallGraph,
        oracle: &dyn ClosedDispatchOracle,
        harness_fid: Option<FuncId>,
        harvest: &ClosedHarvest,
        base_closed_callees: &BTreeMap<InstId, Vec<FuncId>>,
        base_closed_bits: &BitSet,
        call_closed_callees: &BTreeMap<InstId, Vec<FuncId>>,
        call_closed_bits: &BitSet,
    ) -> (BTreeMap<InstId, Vec<FuncId>>, BitSet) {
        let eval_ctx = self.eval_ctx(
            module,
            uses,
            links,
            static_lex_env,
            coroutines,
            reactive,
            callgraph,
            oracle,
            harness_fid,
            harvest,
            TrackedClosedCalls::new(call_closed_callees, call_closed_bits, None),
        );
        let mut next = base_closed_callees.clone();
        let mut next_bits = base_closed_bits.clone();
        for (call_iid, edge) in callgraph.sites() {
            if base_closed_bits.contains(call_iid.index())
                || harvest
                    .pta_unmodeled_reopened_calls
                    .contains(call_iid.index())
            {
                continue;
            }
            let base_cals = callgraph.callees_of_call_at(call_iid);
            if let Some(certified) =
                certify_call_site_callees(&eval_ctx, call_iid, edge.caller, base_cals)
            {
                next_bits.set(call_iid.index());
                next.insert(call_iid, certified);
            }
        }
        (next, next_bits)
    }
}

#[inline]
fn coroutine_idx_ref(c: &CoroutineIndex) -> &CoroutineIndex {
    c
}

fn related_class_family(classes: &[ClosedClassInfo], cidx: u32) -> Vec<u32> {
    let mut rel = vec![cidx];
    let mut cur = cidx;
    let mut vis = HashSet::new();
    while vis.len() < MAX_CLASS_HIERARCHY
        && vis.insert(cur)
        && let ClosedSuperRef::Internal(sup) = classes[cur as usize].super_ref
    {
        if !rel.contains(&sup) {
            rel.push(sup);
        }
        cur = sup;
    }
    let mut qi = 0usize;
    while qi < rel.len() && rel.len() <= MAX_CLASS_HIERARCHY {
        let rc = rel[qi];
        qi += 1;
        for &sc in &classes[rc as usize].sub_classes {
            if !rel.contains(&sc) {
                rel.push(sc);
            }
        }
    }
    rel
}

fn receiver_item_matches_owner(
    classes: &[ClosedClassInfo],
    item: ClosedProvItem,
    owner_cidx: u32,
    is_static: bool,
) -> bool {
    if is_static {
        match item {
            ClosedProvItem::ClassObj(rc) => is_subclass_or_eq(classes, rc, owner_cidx),
            _ => false,
        }
    } else {
        match item {
            ClosedProvItem::ClassInstExact(rc) => is_subclass_or_eq(classes, rc, owner_cidx),
            ClosedProvItem::ClassInstSubtree(rc) => {
                is_subclass_or_eq(classes, rc, owner_cidx)
                    && classes
                        .get(rc as usize)
                        .is_some_and(|c| c.all_subclasses_sealed)
            }
            _ => false,
        }
    }
}

fn is_internal_body_func(module: &Module, f: FuncId) -> bool {
    module
        .func(f)
        .is_some_and(|fd| !fd.is_bodyless() && !fd.blocks.is_empty())
}

fn static_caller_has_closed_callers(ctx: &ClosedEvalCtx<'_>, caller: FuncId) -> bool {
    let fi = caller.index();
    if ctx.harvest.func_escaped_as_val.get(fi) {
        return false;
    }
    let Some(fd) = ctx.module.func(caller) else {
        return false;
    };
    if Some(caller) == ctx.harness_fid || crate::module_link::is_singleton_init_func(ctx.module, fd)
    {
        return true;
    }
    let cg_callers = ctx.callgraph.callers_of(caller);
    if cg_callers.is_empty() {
        return false;
    }
    if cg_callers.iter().any(|&ciid| {
        ctx.links.inst_func(ctx.module, ciid) != ctx.harness_fid
            && !ctx.call_closed_callees.contains_key(&ciid)
    }) {
        return false;
    }
    if fd.modifiers.contains(erek_ir::Modifiers::PRIVATE) {
        return true;
    }
    if let Some(cls) = ctx.module.class(fd.class_id) {
        let desc = ctx.module.sym.resolve(cls.descriptor).unwrap_or("");
        if crate::module_link::is_global_class(ctx.module, cls)
            || cls.role.is_module_record()
            || desc == "LETSGLOBAL;"
            || desc.ends_with("/ETSGLOBAL;")
        {
            return true;
        }
    }
    false
}

fn closed_static_receiver_sites(
    ctx: &ClosedEvalCtx<'_>,
    caller: FuncId,
    receiver: ValueId,
    call_iid: InstId,
) -> Option<AllocSiteSet> {
    if let Some(sites) = ctx.oracle.precise_sites_at(receiver, call_iid)
        && !sites.is_empty()
    {
        return Some(sites);
    }
    if static_caller_has_closed_callers(ctx, caller)
        && let Some(sites) = ctx.oracle.may_sites_at(receiver, call_iid)
        && !sites.is_empty()
    {
        return Some(sites);
    }
    None
}

fn certify_call_site_callees(
    ctx: &ClosedEvalCtx<'_>,
    call_iid: InstId,
    caller: FuncId,
    base_callees: &[FuncId],
) -> Option<Vec<FuncId>> {
    if base_callees
        .iter()
        .any(|&f| !is_internal_body_func(ctx.module, f))
    {
        return None;
    }
    let inst = ctx.module.inst(call_iid)?;
    match &inst.op {
        Op::CallVirt {
            callee, receiver, ..
        } => {
            let sites = closed_static_receiver_sites(ctx, caller, *receiver, call_iid)?;
            let tables = ctx.static_tables;
            let decl_owner_opt = ctx.module.func(*callee).map(|fd| {
                crate::callgraph::canonicalize_class_id_in(
                    fd.class_id,
                    &tables.canonical_static_record,
                )
            });
            let mut targets = BTreeSet::new();
            for site in sites.iter() {
                let site_inst = ctx.module.inst(site)?;
                let ocid = match &site_inst.op {
                    Op::NewObject { class }
                    | Op::NewArray {
                        array_class: class, ..
                    } => crate::callgraph::canonicalize_class_id_in(
                        *class,
                        &tables.canonical_static_record,
                    ),
                    Op::EtsNullValue => {
                        let null_cid = crate::callgraph::resolve_ets_null_value_class(
                            ctx.module,
                            site_inst.result,
                            &tables.static_types,
                            &tables.canonical_static_record,
                            tables.null_type_class,
                        )?;
                        if let Some(decl_owner) = decl_owner_opt
                            && !tables.static_types.is_class_subtype(
                                null_cid,
                                decl_owner,
                                erek_ir::ty::ArrayVariance::Covariant,
                            )
                        {
                            continue;
                        }
                        null_cid
                    }
                    _ => return None,
                };
                if ctx.module.class(ocid).is_none_or(|c| c.is_external()) {
                    return None;
                }
                let tfid = crate::callgraph::resolve_static_virtual_method_on_class_indexed(
                    ctx.module,
                    ocid,
                    *callee,
                    &tables.canonical_static_record,
                    &tables.static_types,
                )?;
                if !is_internal_body_func(ctx.module, tfid) {
                    return None;
                }
                targets.insert(tfid);
            }
            if targets.is_empty() {
                return None;
            }
            return Some(targets.into_iter().collect());
        }
        Op::EtsCallByName {
            receiver,
            method,
            args,
        } => {
            let sites = closed_static_receiver_sites(ctx, caller, *receiver, call_iid)?;
            let tables = ctx.static_tables;
            let mut targets = BTreeSet::new();
            for site in sites.iter() {
                let site_inst = ctx.module.inst(site)?;
                let ocid = match &site_inst.op {
                    Op::NewObject { class }
                    | Op::NewArray {
                        array_class: class, ..
                    } => crate::callgraph::canonicalize_class_id_in(
                        *class,
                        &tables.canonical_static_record,
                    ),
                    Op::EtsNullValue => crate::callgraph::resolve_ets_null_value_class(
                        ctx.module,
                        site_inst.result,
                        &tables.static_types,
                        &tables.canonical_static_record,
                        tables.null_type_class,
                    )?,
                    _ => return None,
                };
                if ctx.module.class(ocid).is_none_or(|c| c.is_external()) {
                    return None;
                }
                let tfid = crate::callgraph::resolve_static_named_method_on_class_indexed(
                    ctx.module,
                    ocid,
                    *method,
                    Some(args.len()),
                    &tables.canonical_static_record,
                    &tables.static_types,
                )?;
                if !is_internal_body_func(ctx.module, tfid) {
                    return None;
                }
                targets.insert(tfid);
            }
            if targets.is_empty() {
                return None;
            }
            return Some(targets.into_iter().collect());
        }
        _ => {}
    }
    let Op::Call {
        callee, this, kind, ..
    } = &inst.op
    else {
        return None;
    };
    match kind {
        CallKind::New => {
            let prov = eval_closed_prov_iter(ctx, None, caller, *callee)?;
            if prov.is_empty() {
                return None;
            }
            let mut targets = BTreeSet::new();
            for item in prov {
                let ClosedProvItem::ClassObj(cidx) = item else {
                    return None;
                };
                let cls = ctx.classes.get(cidx as usize)?;
                if !cls.ctor_chain_well_behaved || !is_internal_body_func(ctx.module, cls.ctor) {
                    return None;
                }
                targets.insert(cls.ctor);
            }
            if !base_callees.iter().all(|bc| targets.contains(bc)) {
                return None;
            }
            Some(targets.into_iter().collect())
        }
        CallKind::Super | CallKind::SuperForwardAllArgs => {
            let owner_cidx = unique_inst_or_ctor_class(
                &ctx.harvest.ctor_owner,
                &ctx.harvest.method_owner,
                caller.index(),
            )?;
            let ClosedSuperRef::Internal(sup) = ctx.classes.get(owner_cidx as usize)?.super_ref
            else {
                return None;
            };
            let scls = ctx.classes.get(sup as usize)?;
            if !scls.ctor_chain_well_behaved || !is_internal_body_func(ctx.module, scls.ctor) {
                return None;
            }
            if !base_callees.iter().all(|&bc| bc == scls.ctor) {
                return None;
            }
            Some(vec![scls.ctor])
        }
        CallKind::Direct | CallKind::Dynamic | CallKind::SuperArrow | CallKind::ClassInit => {
            let pcal = peel_movs(ctx.module, *callee);
            let recv_matches = match ctx.module.value(pcal).map(|v| v.def) {
                Some(ValueDef::Inst(ciid)) => match ctx.module.inst(ciid).map(|i| &i.op) {
                    Some(Op::LoadProp { object, .. }) => this
                        .is_none_or(|t| peel_movs(ctx.module, t) == peel_movs(ctx.module, *object)),
                    Some(Op::LoadSuper { this_value, .. }) => this.is_none_or(|t| {
                        peel_movs(ctx.module, t) == peel_movs(ctx.module, *this_value)
                    }),
                    _ => true,
                },
                _ => true,
            };
            if !recv_matches {
                return None;
            }
            let prov = eval_closed_prov_iter(ctx, None, caller, *callee)?;
            if prov.is_empty() {
                return None;
            }
            let mut targets = BTreeSet::new();
            for item in prov {
                let ClosedProvItem::Callable(mfid) = item else {
                    return None;
                };
                if !is_internal_body_func(ctx.module, mfid) {
                    return None;
                }
                targets.insert(mfid);
            }
            if !base_callees.iter().all(|bc| targets.contains(bc)) {
                return None;
            }
            Some(targets.into_iter().collect())
        }
        CallKind::Apply => {
            let prov = eval_closed_prov_iter(ctx, None, caller, *callee)?;
            if prov.is_empty() {
                return None;
            }
            let mut targets = BTreeSet::new();
            let mut this_prov_lazy: Option<Option<BTreeSet<ClosedProvItem>>> = None;
            for item in prov {
                let ClosedProvItem::Callable(mfid) = item else {
                    return None;
                };
                if !is_internal_body_func(ctx.module, mfid) {
                    return None;
                }
                let m_own = ctx
                    .harvest
                    .method_owner
                    .get(mfid.index())
                    .copied()
                    .unwrap_or_default();
                let c_own = ctx
                    .harvest
                    .ctor_owner
                    .get(mfid.index())
                    .copied()
                    .unwrap_or_default();
                if m_own.is_any() || c_own.is_any() {
                    let (owner_cidx, is_static) = unique_home_owner(
                        &ctx.harvest.ctor_owner,
                        &ctx.harvest.method_owner,
                        mfid.index(),
                    )?;
                    let t_val = (*this)?;
                    let tp_opt = this_prov_lazy
                        .get_or_insert_with(|| eval_closed_prov_iter(ctx, None, caller, t_val));
                    let tp = tp_opt.as_ref()?;
                    if tp.is_empty()
                        || !tp.iter().all(|it| {
                            receiver_item_matches_owner(ctx.classes, *it, owner_cidx, is_static)
                        })
                    {
                        return None;
                    }
                }
                targets.insert(mfid);
            }
            if !base_callees.iter().all(|bc| targets.contains(bc)) {
                return None;
            }
            Some(targets.into_iter().collect())
        }
        CallKind::NewSpread | CallKind::SuperSpread => None,
    }
}

pub(crate) fn scan_has_dyn_global_store(module: &Module) -> bool {
    for fd in &module.functions {
        if fd.blocks.is_empty() {
            continue;
        }
        let carriers = eval::collect_func_global_obj_carriers(module, fd);
        if !carriers.is_empty()
            && eval::scan_func_global_obj_carrier_writes(module, fd, &carriers, |_| {})
        {
            return true;
        }
    }
    false
}
