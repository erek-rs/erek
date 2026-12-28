//! The taint driver: source/sink configuration, the IFDS run over the
//! call graph + rung-selected alias oracle (default rung-2 PTA), and the taint-path report.
//!
//! ## Configuration
//!
//! Sources and sinks are NAME-keyed (the
//! registry and the config key on `Sym`; the driver interns spec strings
//! per module so one config serves every module — corpus reality is that
//! ~97% of call sites are `UnknownCallees`, so name matching through
//! the global-load chain, [`crate::names`], is the mechanism that makes
//! sinks like `print` fire at all):
//!
//! - [`SourceSpec::FunctionParams`] — parameters of a named function
//!   (the smoke seeds all params of `func_main_0`, the abc module entry
//!   point: every module has one and its params are the classic
//!   "environment input" stand-in).
//! - [`SourceSpec::GlobalLoad`] — every `TryGetGlobal(name)` result is a
//!   source (e.g. a host-provided global).
//! - [`SourceSpec::CallReturn`] — every matching call taints its return value
//!   (and trailing `(err, data)` / `(data)` callback data parameter).
//! - [`SourceSpec::ModuleImport`] — every matching ES module / `RequireModule`
//!   import binding is tainted at load.
//! - [`SourceSpec::CallbackParam`] — every matching call resolves the closure
//!   passed at `callback_arg` and seeds taint on its `tainted_params` formals.
//! - [`SinkSpec::Call`] — calls whose callee names resolve to `name`
//!   (through the global-load chain OR a resolved callee's
//!   [`erek_ir::FunctionData::name`]).
//!
//! ## The report
//!
//! [`TaintReport`] carries every sink hit with: the sink site + its
//! `Inst.loc` line/column (T8), the tainted argument position, the fact,
//! the seed it derived from, a best-effort propagation path (backward
//! BFS over the solver's path-edge set — deterministic; documented as
//! approximate across call/return anchor switches), the applied-summary
//! log, and the registry miss counters.

mod path_replay;

use std::borrow::Cow;
use std::sync::Arc;

pub use erek_analysis::callgraph::ClosedDispatchStatus;
use erek_analysis::callgraph::{CallGraph, ChannelCanaryPolicy, ReactiveModelIndex};
use erek_analysis::dataflow::heap::{DEFAULT_MAX_FIELD_CHAIN, Rung0AliasOracle};
use erek_analysis::dataflow::ifds::{CallGraphOracle, IfdsConfig, IfdsResult, IfdsSolver};
use erek_analysis::dataflow::pta::{
    AdaptivePtaStage, PtaConfig, PtaOutcome, PtaParts, PtaStats, Rung2AliasOracle,
    try_analyze_adaptive_with_links,
};
use erek_analysis::dataflow::{Rung1AliasOracle, StaticLexEnvIndex};
pub use erek_analysis::execution::{CancelToken, Completion, ExecutionError, Outcome};
use erek_analysis::lifecycle::{LifecycleHarness, plan_module_init_entries};
use erek_analysis::module_link::{ModuleLinkTable, SpecifierPolicyChain};
use erek_ir::{FuncId, InstId, Loc, Module, Op};

use crate::fact::{Fact, TaintFact};
use crate::gap::GapCallGraph;
use crate::names::{
    CallInstCandidateCtx, CallSiteView, ClassPropStores, call_inst_name_candidates_indexed,
    emit_static_class_method_candidates,
};
use crate::oracle::Oracle;
use crate::platform::{
    AnalysisPlatform, ModuleFacts, ModuleShape, PlatformNameRules, PrepareCtx, PrepareStatus,
    TaintPlatformModel,
};
use crate::problem::TaintProblem;
use crate::summary::{RegistryStats, SummaryRegistry, SummaryRule};

use self::path_replay::{PathIndex, op_tag, reconstruct_path};

#[inline]
pub(crate) fn check_cancel(cancel: Option<&CancelToken>) -> Result<(), ExecutionError> {
    cancel.map_or(Ok(()), CancelToken::check)
}

const CANCELLABLE_SORT_THRESHOLD: usize = 1024;
const CANCELLABLE_SORT_POLL_MASK: usize = 1023;

#[inline]
fn cmp_sink_hit(a: &SinkHit, b: &SinkHit) -> std::cmp::Ordering {
    (a.call, &a.position, &a.fact, &a.sink).cmp(&(b.call, &b.position, &b.fact, &b.sink))
}

#[inline]
fn empty_sink_hit() -> SinkHit {
    SinkHit {
        sink: String::new(),
        call: InstId::new(0),
        loc: None,
        position: String::new(),
        fact: TaintFact::local(erek_ir::ValueId::new(0)),
        seed: (FuncId::new(0), Fact::Zero),
        path: Vec::new(),
    }
}

/// Deterministic, stable, zero-recursion bottom-up merge sort polling `cancel`
/// every `1024` element comparisons/moves when `items.len() > 1024` (`W4-M1`, `N20`).
fn sort_vec_cancellable_by<T, E, F>(
    items: &mut Vec<T>,
    cancel: Option<&CancelToken>,
    mut make_empty: E,
    mut cmp: F,
) -> Result<(), ExecutionError>
where
    E: FnMut() -> T,
    F: FnMut(&T, &T) -> std::cmp::Ordering,
{
    check_cancel(cancel)?;
    let n = items.len();
    if n <= 1 {
        return Ok(());
    }
    if n <= CANCELLABLE_SORT_THRESHOLD {
        items.sort_by(cmp);
        check_cancel(cancel)?;
        return Ok(());
    }

    let mut scratch: Vec<T> = Vec::with_capacity(n);
    let mut width: usize = 1;
    let mut ops: usize = 0;
    while width < n {
        check_cancel(cancel)?;
        let mut start: usize = 0;
        while start < n {
            let mid = start.saturating_add(width).min(n);
            let end = mid.saturating_add(width).min(n);
            let mut left = start;
            let mut right = mid;
            while left < mid && right < end {
                if (ops & CANCELLABLE_SORT_POLL_MASK) == 0 {
                    check_cancel(cancel)?;
                }
                ops = ops.wrapping_add(1);
                if cmp(&items[left], &items[right]) != std::cmp::Ordering::Greater {
                    scratch.push(std::mem::replace(&mut items[left], make_empty()));
                    left += 1;
                } else {
                    scratch.push(std::mem::replace(&mut items[right], make_empty()));
                    right += 1;
                }
            }
            while left < mid {
                if (ops & CANCELLABLE_SORT_POLL_MASK) == 0 {
                    check_cancel(cancel)?;
                }
                ops = ops.wrapping_add(1);
                scratch.push(std::mem::replace(&mut items[left], make_empty()));
                left += 1;
            }
            while right < end {
                if (ops & CANCELLABLE_SORT_POLL_MASK) == 0 {
                    check_cancel(cancel)?;
                }
                ops = ops.wrapping_add(1);
                scratch.push(std::mem::replace(&mut items[right], make_empty()));
                right += 1;
            }
            start = end;
        }
        items.clear();
        std::mem::swap(items, &mut scratch);
        width = width.saturating_mul(2);
    }
    check_cancel(cancel)?;
    Ok(())
}

fn sort_hits_cancellable(
    hits: &mut Vec<SinkHit>,
    cancel: Option<&CancelToken>,
) -> Result<(), ExecutionError> {
    sort_vec_cancellable_by(hits, cancel, empty_sink_hit, cmp_sink_hit)
}

/// A taint source specification (name-keyed).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum SourceSpec {
    /// Parameters of every function with this name are tainted.
    /// `params: None` = all parameter slots (including the leading implicit
    /// `[func][new.target][this]` frame slots when present; see [`erek_ir::frame`]).
    FunctionParams {
        /// The function name (`func_main_0` for module entry points).
        name: String,
        /// Specific parameter indices; `None` = all.
        params: Option<Vec<u16>>,
    },
    /// Every `TryGetGlobal(name)` result is tainted.
    GlobalLoad {
        /// The global's name.
        name: String,
    },
    /// Every call whose callee-name candidates match `name` taints its return
    /// value (and, when invoked with a trailing `(err, data)` / `(data)`
    /// callback closure, enters taint onto the callback's data parameter).
    CallReturn {
        /// Canonical or qualified callee name (e.g. `"sdk.clipboard.getData"`).
        name: String,
    },
    /// Every ES module import binding from `specifier` (optionally restricted
    /// to `import_name`) is tainted at load.
    ModuleImport {
        /// Module specifier (e.g. `"@ext.deviceInfo"` or `"./secret"`).
        specifier: String,
        /// Exported binding name; `None` matches all bindings from `specifier`.
        import_name: Option<String>,
    },
    /// Every call whose callee-name candidates match `name` resolves the closure
    /// passed at `callback_arg` (`0`-indexed call argument) and seeds taint on
    /// the specified `0`-indexed visible formal parameters (`tainted_params`) of
    /// that callback without tainting the call's own return value.
    CallbackParam {
        /// Canonical or qualified callee name (e.g. `"sensor.subscribe"`).
        name: String,
        /// `0`-indexed call argument position holding the callback closure.
        callback_arg: usize,
        /// `0`-indexed visible formal parameter indices of the callback to taint.
        tainted_params: Vec<u16>,
    },
}

/// A taint sink specification (name-keyed).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum SinkSpec {
    /// A call whose callee-name candidates include `name`.
    Call {
        /// The callee name (bare global like `print`, or qualified like
        /// `console.log`).
        name: String,
    },
}

/// Driver configuration.
#[derive(Clone, Debug)]
pub struct TaintConfig {
    /// Sources.
    pub sources: Vec<SourceSpec>,
    /// Sinks.
    pub sinks: Vec<SinkSpec>,
    /// Register standard core ECMAScript builtin summaries (default `true`).
    ///
    /// When `false`, core ECMAScript builtins are disabled while framework summaries
    /// from an attached [`Self::platform_model`] remain active via
    /// [`SummaryRegistry::with_platform`].
    pub builtin_summaries: bool,
    /// Additional user summary rules.
    pub extra_summaries: Vec<SummaryRule>,
    /// Seed every function with the zero fact (dummy-main coverage:
    /// functions unreachable from the sources through the call graph are
    /// still analyzed for global-source tagging). Default `true`.
    pub seed_all_functions: bool,
    /// Propagate return flows past initial seeds (unbalanced returns). Default `true`.
    pub follow_returns_past_seeds: bool,
    /// The native/unknown fallback's identity heuristic: tainted
    /// operand ⇒ tainted return. Default `true`.
    pub native_identity: bool,
    /// The access-path k-limit (default [`DEFAULT_MAX_FIELD_CHAIN`] = 5).
    pub max_field_chain: usize,
    /// The alias-oracle rung: 0 = local
    /// def chains; 1 = the on-demand backward `points_to` engine
    /// (memoized, depth-capped, rung-0 fallback) plus the points_to-fed
    /// call-graph refinement; 2 = the whole-module context-sensitive
    /// PTA (1-call-site contexts, field-sensitive, on-the-fly
    /// call-graph co-evolution — the call graph the solver runs against
    /// is the PTA's own). Default 2; 0/1 stay selectable for A/B/C
    /// measurement in the probe runner.
    pub alias_rung: u8,
    /// Override for the rung-2 PTA's propagation-step budget
    /// ([`erek_analysis::dataflow::pta::PtaConfig::step_budget`]);
    /// `None` (the default) uses the engine default. A budget cut
    /// degrades the run to the rung-1 pipeline, recorded loudly in
    /// [`TaintReport::alias_rung_used`].
    pub pta_step_budget: Option<usize>,
    /// Synthesize steady-state component lifecycle and multi-record `func_main_0`
    /// entry harness when applicable (default `true`; no-op on plain single-module JS inputs).
    pub lifecycle_harness: bool,
    /// Optional pluggable [`TaintPlatformModel`] supplying SDK naming rules,
    /// specifier policy, lifecycle entry planning, and reactive taint indexing (`None` by default).
    pub platform_model: Option<Arc<dyn TaintPlatformModel>>,
    /// Optional bundle manifest JSON text for platform entry discovery.
    pub manifest_json: Option<String>,
    /// Optional IFDS tabulation step budget (`None` = unbounded, the default; `#99`).
    ///
    /// When reached with pending work remaining, [`TaintReport::ifds_capped`] is
    /// set to `true` ([`Completion::BudgetExceeded`] on `try_run_taint*`) and
    /// partial hits discovered so far are returned deterministically; an empty
    /// [`TaintReport::hits`] under `ifds_capped == true` is therefore an
    /// **inconclusive / partial negative result**, never proof of absence of flows.
    pub ifds_step_budget: Option<usize>,
    /// Optional cooperative [`CancelToken`] polled by [`PreparedModule::try_prepare_borrowed`],
    /// [`PreparedModule::try_prepare_shared`], [`PreparedModule::try_prepare_owned`],
    /// [`try_run_taint`], [`try_run_taint_full`], [`try_run_taint_prepared`], and
    /// [`try_run_taint_prepared_full`].
    pub cancel: Option<CancelToken>,
}

impl Default for TaintConfig {
    fn default() -> Self {
        TaintConfig {
            sources: Vec::new(),
            sinks: Vec::new(),
            builtin_summaries: true,
            extra_summaries: Vec::new(),
            seed_all_functions: true,
            follow_returns_past_seeds: true,
            native_identity: true,
            max_field_chain: DEFAULT_MAX_FIELD_CHAIN,
            alias_rung: 2,
            pta_step_budget: None,
            lifecycle_harness: true,
            platform_model: None,
            manifest_json: None,
            ifds_step_budget: None,
            cancel: None,
        }
    }
}

impl TaintConfig {
    #[inline]
    pub(crate) fn name_rules(&self) -> Option<&dyn PlatformNameRules> {
        self.platform_model
            .as_deref()
            .map(TaintPlatformModel::name_rules)
    }
}

/// One step of a reported taint path.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PathStep {
    /// The instruction.
    pub inst: InstId,
    /// Its source location (T8), when the source carried line info.
    pub loc: Option<Loc>,
    /// A short op-kind tag (the `Op` variant name).
    pub op: String,
}

/// One source→sink hit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SinkHit {
    /// The sink name that matched.
    pub sink: String,
    /// The sink call instruction.
    pub call: InstId,
    /// Its source location (T8).
    pub loc: Option<Loc>,
    /// Which call operand carried the taint (`arg N`, `this`, `base`,
    /// `callee`).
    pub position: String,
    /// The taint fact at the sink.
    pub fact: TaintFact,
    /// The seed the flow derived from `(anchor function, seed fact)`.
    pub seed: (FuncId, Fact),
    /// The propagation path, seed-first (best-effort; see module docs).
    pub path: Vec<PathStep>,
}

/// Execution and adaptive fallback outcome of the Rung-2 pointer-analysis stage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PtaExecutionStatus {
    /// Rung-2 PTA was skipped because [`TaintConfig::alias_rung`] was `0` or `1`.
    Skipped {
        /// Requested alias rung (`0` or `1`).
        alias_rung: u8,
    },
    /// Initial `1-CFA` Rung-2 PTA converged within budget.
    Converged1Cfa(PtaStats),
    /// Initial whole-module Rung-2 PTA executed directly in collapsed `0-CFA` mode
    /// ([`PtaStats::global_0cfa`]) and converged within budget.
    Converged0CfaInitial(PtaStats),
    /// Initial `1-CFA` hit the step budget and `0-CFA` retry converged within budget.
    Converged0CfaRetry {
        /// Budget-capped statistics from the initial `1-CFA` attempt.
        first_capped: PtaStats,
        /// Converged statistics from the `0-CFA` retry.
        final_stats: PtaStats,
    },
    /// Rung-2 PTA exhausted its step budget and fell back to Rung-1 points-to refinement.
    FellBackToRung1 {
        /// Budget-capped statistics from the final Rung-2 PTA attempt.
        capped_stats: PtaStats,
    },
}

/// The analysis result.
#[derive(Clone, Debug)]
pub struct TaintReport {
    /// Sink hits, in deterministic order (`InstId`, position, fact).
    pub hits: Vec<SinkHit>,
    /// The summary/fallback counters.
    pub stats: RegistryStats,
    /// `(call site, summary name)` in canonical `InstId` order (`N20`).
    pub summaries_applied: Vec<(InstId, String)>,
    /// Summary hits by NAME (resolved; aggregation-safe across modules).
    pub summary_hits: std::collections::BTreeMap<String, usize>,
    /// Named misses by NAME — the "report missing" backlog
    /// (aggregation-safe across modules).
    pub summary_misses: std::collections::BTreeMap<String, usize>,
    /// Total propagated path edges (solver work).
    pub path_edges: usize,
    /// Callback-gap counters: callback-summary call sites whose
    /// callback value resolved to user bodies (the full gap propagator
    /// entered them).
    pub gap_sites_resolved: usize,
    /// Callback-summary sites whose callback value did NOT resolve —
    /// the honest fallback (mini-gap tag only; `gap.rs` module docs).
    pub gap_sites_unresolved: usize,
    /// The alias rung the analysis actually ran at (rung 2 degrades to
    /// rung 1 when the PTA's step budget cuts — loud, never silent).
    pub alias_rung_used: u8,
    /// Execution and fallback telemetry of the Rung-2 pointer-analysis stage.
    pub pta_status: PtaExecutionStatus,
    /// Convergence vs. step-budget fallback telemetry of the
    /// [`erek_analysis::callgraph::ClosedDispatchIndex`] sub-solver (`#166`).
    ///
    /// Like [`Self::pta_status`], a budget-capped fallback here
    /// ([`ClosedDispatchStatus::BudgetFallback`]) degrades closed-call sealing and
    /// parameter-flow summaries conservatively to their sound fallback floors without
    /// setting [`Self::ifds_capped`] or changing [`Outcome::completion`] (which measure
    /// IFDS tabulation budget truncation exclusively).
    pub closed_dispatch_status: ClosedDispatchStatus,
    /// Whether the rung-2 PTA ran in demand-driven root-sliced mode (`false`
    /// under adaptive whole-module PTA; `#98`).
    pub pta_root_sliced: bool,
    /// Total IFDS solver dispatch steps executed (`#99`).
    pub ifds_steps: usize,
    /// Whether [`TaintConfig::ifds_step_budget`] stopped tabulation before fixed point (`#99`).
    ///
    /// When `true` ([`Completion::BudgetExceeded`] on `try_run_taint*`), [`Self::hits`]
    /// contains only partial flows discovered before the step cap; zero hits under
    /// `ifds_capped == true` is an **inconclusive / partial negative result** rather
    /// than proof of absence of flows.
    pub ifds_capped: bool,
}

fn build_default_reactive_model(
    module: &Module,
    links: &ModuleLinkTable,
    lex_env: &StaticLexEnvIndex,
) -> ReactiveModelIndex {
    ReactiveModelIndex::from_es_accessors_with_links_and_lex_env(module, links, lex_env)
}

#[derive(Clone, Debug)]
enum PreparedIr<'m> {
    Borrowed(&'m Module),
    Shared(Arc<Module>),
    Owned(Box<Module>),
}

impl PreparedIr<'_> {
    #[inline]
    fn as_ref(&self) -> &Module {
        match self {
            Self::Borrowed(m) => m,
            Self::Shared(m) => m,
            Self::Owned(m) => m,
        }
    }

    fn into_module(self) -> Module {
        match self {
            Self::Borrowed(m) => m.clone(),
            Self::Shared(m) => Arc::unwrap_or_clone(m),
            Self::Owned(m) => *m,
        }
    }

    fn into_owned_box(self) -> Box<Module> {
        match self {
            Self::Borrowed(m) => Box::new(m.clone()),
            Self::Shared(m) => Box::new(Arc::unwrap_or_clone(m)),
            Self::Owned(m) => m,
        }
    }
}

fn try_prepare_with_ctx<'m>(
    backing: PreparedIr<'m>,
    config: &TaintConfig,
    cancel: Option<&CancelToken>,
) -> Result<PreparedModule<'m>, ExecutionError> {
    check_cancel(cancel)?;
    let platform_model = config.platform_model.clone();
    let policy_chain = platform_model.as_deref().map_or(
        SpecifierPolicyChain::STANDARD,
        AnalysisPlatform::specifier_policy_chain,
    );
    let mut ctx = PrepareCtx::new(policy_chain);
    let mut backing = match (backing, platform_model.as_deref()) {
        (ir, None) => ir,
        (PreparedIr::Borrowed(m), Some(model)) => {
            let mut cow = Cow::Borrowed(m);
            let status = model.prepare_module_cow(&mut cow, &mut ctx);
            if status == PrepareStatus::Mutated {
                ctx.invalidate_after_in_place_mutation();
            }
            check_cancel(cancel)?;
            match cow {
                Cow::Owned(owned) => PreparedIr::Owned(Box::new(owned)),
                Cow::Borrowed(b) => {
                    if status == PrepareStatus::Mutated {
                        PreparedIr::Owned(Box::new(b.clone()))
                    } else {
                        PreparedIr::Borrowed(b)
                    }
                }
            }
        }
        (PreparedIr::Shared(arc_m), Some(model)) => {
            let mut cow = Cow::Borrowed(&*arc_m);
            let status = model.prepare_module_cow(&mut cow, &mut ctx);
            if status == PrepareStatus::Mutated {
                ctx.invalidate_after_in_place_mutation();
            }
            check_cancel(cancel)?;
            match cow {
                Cow::Owned(owned) => {
                    drop(arc_m);
                    PreparedIr::Owned(Box::new(owned))
                }
                Cow::Borrowed(_) => {
                    if status == PrepareStatus::Mutated {
                        PreparedIr::Owned(Box::new(Arc::unwrap_or_clone(arc_m)))
                    } else {
                        PreparedIr::Shared(arc_m)
                    }
                }
            }
        }
        (PreparedIr::Owned(m), Some(model)) => {
            let mut cow: Cow<'static, Module> = Cow::Owned(*m);
            let status = model.prepare_module_cow(&mut cow, &mut ctx);
            if status == PrepareStatus::Mutated {
                ctx.invalidate_after_in_place_mutation();
            }
            check_cancel(cancel)?;
            PreparedIr::Owned(Box::new(cow.into_owned()))
        }
    };
    check_cancel(cancel)?;
    let harness = if config.lifecycle_harness {
        let plan = match platform_model.as_deref() {
            Some(model) => model.plan_entry_with_ctx(
                backing.as_ref(),
                &mut ctx,
                config.manifest_json.as_deref(),
            ),
            None => {
                let links = ctx.ensure_links(backing.as_ref());
                plan_module_init_entries(backing.as_ref(), links)
            }
        };
        check_cancel(cancel)?;
        if plan.needs_harness() {
            let prev_shape = ctx
                .shape()
                .unwrap_or_else(|| ModuleShape::of(backing.as_ref()));
            let mut owned = backing.into_owned_box();
            let h = plan.append(&mut owned);
            ctx.extend_tail_appended(&owned, prev_shape);
            backing = PreparedIr::Owned(owned);
            Some(h)
        } else {
            Some(plan.into_noop_harness(backing.as_ref()))
        }
    } else {
        None
    };
    check_cancel(cancel)?;
    let reactive_model = Arc::new(match platform_model.as_deref() {
        Some(model) => model.build_reactive_model_for_taint(backing.as_ref(), &mut ctx),
        None => {
            let (links, lex_env) = ctx.ensure_links_and_lex_env(backing.as_ref());
            build_default_reactive_model(backing.as_ref(), links, lex_env)
        }
    });
    check_cancel(cancel)?;
    let facts = ctx.try_freeze(backing.as_ref(), Some(Arc::clone(&reactive_model)), cancel)?;
    if let PreparedIr::Owned(owned) = &mut backing {
        owned.consts.drop_index();
    }
    Ok(PreparedModule {
        module: backing,
        facts,
        harness,
        reactive_model,
        platform_model,
    })
}

/// Pre-linked, optionally lifecycle-augmented [`Module`] and frozen
/// [`ModuleFacts`] bundle ready for taint analysis (`#71`, `#74`).
///
/// Runs copy-on-first-write platform preparation ([`AnalysisPlatform::prepare_module_cow`]),
/// accumulates whole-module structural indexes and platform scan extensions inside
/// [`PrepareCtx`], appends the synthesized [`LifecycleHarness`] on first write when
/// `config.lifecycle_harness` discovers components or multi-record initializers
/// (updating cached tables in `O(Δ)` via [`PrepareCtx::extend_tail_appended`]),
/// freezes an immutable `Arc<ModuleFacts>` (containing [`ModuleLinkTable`],
/// [`StaticLexEnvIndex`], [`erek_analysis::control::CoroutineIndex`],
/// [`erek_ir::usedef::ModuleUses`], [`ReactiveModelIndex`], and platform scan
/// extensions), and drops the [`erek_ir::ConstPool`] deduplication hash table on
/// owned modules while retaining the [`erek_ir::SymbolTable`] reverse index so
/// downstream solver and platform reactive/view scans preserve `O(1)`
/// `module.sym.get(...)` symbol lookups before and during points-to and IFDS tabulation.
///
/// Rendering [`SinkHit::fact`] against [`Self::module`] preserves every symbol
/// interned during harness synthesis, preventing `<sym N>` fallback strings (`#74`).
#[derive(Clone, Debug)]
pub struct PreparedModule<'m> {
    module: PreparedIr<'m>,
    facts: Arc<ModuleFacts>,
    harness: Option<LifecycleHarness>,
    reactive_model: Arc<ReactiveModelIndex>,
    platform_model: Option<Arc<dyn TaintPlatformModel>>,
}

impl PreparedModule<'static> {
    /// Prepare an owned [`Module`] in-place with zero `Module::clone()`, executing
    /// **uncancelled** (`config.cancel` is forced to `None`).
    ///
    /// Use [`Self::try_prepare_owned`] when cooperative [`CancelToken`] cancellation
    /// is needed.
    #[must_use]
    pub fn owned(module: Module, config: &TaintConfig) -> Self {
        match try_prepare_with_ctx(PreparedIr::Owned(Box::new(module)), config, None) {
            Ok(prepared) => prepared,
            Err(_) => unreachable!("uncancelled PreparedModule::owned cannot fail"),
        }
    }

    /// Fallible, cancellable counterpart to [`Self::owned`] polling `config.cancel`
    /// across module preparation, linkage, lifecycle harness synthesis, lexical
    /// indexing, reactive-model construction, and [`ModuleFacts`] freezing.
    ///
    /// # Errors
    ///
    /// Returns [`ExecutionError::Cancelled`] immediately if `config.cancel` is triggered.
    pub fn try_prepare_owned(
        module: Module,
        config: &TaintConfig,
    ) -> Result<PreparedModule<'static>, ExecutionError> {
        try_prepare_with_ctx(
            PreparedIr::Owned(Box::new(module)),
            config,
            config.cancel.as_ref(),
        )
    }

    /// Prepare a shared [`Arc<Module>`] snapshot with copy-on-first-write semantics
    /// (retaining `Arc<Module>` with zero `Module::clone()` whenever platform
    /// preparation returns [`PrepareStatus::Unchanged`] and no lifecycle harness is
    /// appended), executing **uncancelled** (`config.cancel` is forced to `None`).
    ///
    /// Use [`Self::try_prepare_shared`] when cooperative [`CancelToken`] cancellation
    /// is needed.
    #[must_use]
    pub fn shared(module: Arc<Module>, config: &TaintConfig) -> Self {
        match try_prepare_with_ctx(PreparedIr::Shared(module), config, None) {
            Ok(prepared) => prepared,
            Err(_) => unreachable!("uncancelled PreparedModule::shared cannot fail"),
        }
    }

    /// Fallible, cancellable counterpart to [`Self::shared`] polling `config.cancel`
    /// across copy-on-first-write module preparation, linkage, lifecycle harness
    /// synthesis, reactive-model construction, and [`ModuleFacts`] freezing.
    ///
    /// Retains the shared `Arc<Module>` with zero `Module::clone()` when
    /// [`AnalysisPlatform::prepare_module_cow`] returns [`PrepareStatus::Unchanged`]
    /// and no lifecycle harness is appended, and clones on first write (via
    /// [`Arc::unwrap_or_clone`]) only when mutated.
    ///
    /// # Errors
    ///
    /// Returns [`ExecutionError::Cancelled`] immediately if `config.cancel` is triggered.
    pub fn try_prepare_shared(
        module: Arc<Module>,
        config: &TaintConfig,
    ) -> Result<PreparedModule<'static>, ExecutionError> {
        try_prepare_with_ctx(PreparedIr::Shared(module), config, config.cancel.as_ref())
    }
}

impl<'m> PreparedModule<'m> {
    /// Prepare a borrowed [`Module`], cloning ONLY when
    /// [`AnalysisPlatform::prepare_module_cow`] mutates `module` or
    /// `config.lifecycle_harness` requires synthesizing an entry harness, executing
    /// **uncancelled** (`config.cancel` is forced to `None`).
    ///
    /// Use [`Self::try_prepare_borrowed`] when cooperative [`CancelToken`]
    /// cancellation is needed.
    #[must_use]
    pub fn borrowed(module: &'m Module, config: &TaintConfig) -> Self {
        match try_prepare_with_ctx(PreparedIr::Borrowed(module), config, None) {
            Ok(prepared) => prepared,
            Err(_) => unreachable!("uncancelled PreparedModule::borrowed cannot fail"),
        }
    }

    /// Fallible, cancellable counterpart to [`Self::borrowed`] polling `config.cancel`
    /// across module linkage, lifecycle harness synthesis, lexical indexing,
    /// reactive-model construction, and [`ModuleFacts`] freezing.
    ///
    /// # Errors
    ///
    /// Returns [`ExecutionError::Cancelled`] immediately if `config.cancel` is triggered.
    pub fn try_prepare_borrowed(
        module: &'m Module,
        config: &TaintConfig,
    ) -> Result<PreparedModule<'m>, ExecutionError> {
        try_prepare_with_ctx(PreparedIr::Borrowed(module), config, config.cancel.as_ref())
    }

    /// Borrow the active [`Module`] (including any harness-interned symbols).
    #[must_use]
    #[inline]
    pub fn module(&self) -> &Module {
        self.module.as_ref()
    }

    /// Consume the prepared wrapper and return the active [`Module`].
    #[must_use]
    pub fn into_module(self) -> Module {
        self.module.into_module()
    }

    /// Borrow the frozen whole-module [`ModuleFacts`] bundle.
    #[must_use]
    #[inline]
    pub fn facts(&self) -> &Arc<ModuleFacts> {
        &self.facts
    }

    /// Return `true` when [`Self::module`] still borrows an unmutated caller
    /// `&Module` or `Arc<Module>` without having cloned into an owned copy.
    #[must_use]
    #[inline]
    pub fn is_shared_unmutated(&self) -> bool {
        matches!(self.module, PreparedIr::Borrowed(_) | PreparedIr::Shared(_))
    }

    /// Estimate the heap bytes owned exclusively by this [`PreparedModule`].
    ///
    /// Includes [`Module::approx_heap_bytes`] **only** when this wrapper owns a
    /// private [`Module`] copy (prepared via [`Self::owned`] or promoted on first
    /// write during platform preparation or lifecycle harness synthesis), plus
    /// [`ModuleFacts::approx_heap_bytes`] and optional
    /// [`LifecycleHarness::approx_heap_bytes`], avoiding double-charging shared
    /// session `Arc<Module>` snapshots.
    #[must_use]
    pub fn unshared_approx_heap_bytes(&self) -> u64 {
        let ir_bytes = match &self.module {
            PreparedIr::Owned(m) => m.approx_heap_bytes(),
            PreparedIr::Borrowed(_) | PreparedIr::Shared(_) => 0,
        };
        let harness_bytes = self
            .harness
            .as_ref()
            .map_or(0, LifecycleHarness::approx_heap_bytes);
        ir_bytes
            .saturating_add(self.facts.approx_heap_bytes())
            .saturating_add(harness_bytes)
    }

    /// Borrow the synthesized [`LifecycleHarness`] metadata, when `lifecycle_harness` ran.
    #[must_use]
    #[inline]
    pub fn harness(&self) -> Option<&LifecycleHarness> {
        self.harness.as_ref()
    }

    /// Borrow the prebuilt whole-module [`StaticLexEnvIndex`].
    #[must_use]
    #[inline]
    pub fn static_lex_env(&self) -> &Arc<StaticLexEnvIndex> {
        self.facts.static_lex_env()
    }

    /// Borrow the prebuilt whole-module [`ReactiveModelIndex`].
    #[must_use]
    #[inline]
    pub fn reactive_model(&self) -> &Arc<ReactiveModelIndex> {
        &self.reactive_model
    }

    /// Borrow the pinned [`TaintPlatformModel`], if one was attached during preparation.
    #[must_use]
    #[inline]
    pub fn platform_model(&self) -> Option<&Arc<dyn TaintPlatformModel>> {
        self.platform_model.as_ref()
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn is_borrowed(&self) -> bool {
        matches!(self.module, PreparedIr::Borrowed(_))
    }

    /// Borrow the prebuilt cross-module ES linkage index.
    #[must_use]
    #[inline]
    pub fn links(&self) -> &ModuleLinkTable {
        self.facts.links()
    }
}

#[inline]
fn wrap_taint_outcome<T>(ifds_capped: bool, ifds_steps: usize, value: T) -> Outcome<T> {
    if ifds_capped {
        Outcome::budget_exceeded(value, ifds_steps)
    } else {
        Outcome::complete(value)
    }
}

/// Convenience wrapper running taint analysis over `module` **uncancelled**
/// (`config.cancel` is forced to `None`).
///
/// Use [`try_run_taint`] when cooperative [`CancelToken`] cancellation,
/// [`Outcome`] budget-completion classification, or checked
/// [`ExecutionError::ResourceLimit`] handling is needed.
///
/// # Panics
///
/// Panics only on [`ExecutionError::ResourceLimit`] (`u32` IFDS arena or
/// path-edge capacity exhaustion). Fallible callers should use [`try_run_taint`].
pub fn run_taint(module: &Module, config: &TaintConfig) -> TaintReport {
    let prepared = PreparedModule::borrowed(module, config);
    run_taint_prepared(&prepared, config)
}

/// Convenience wrapper running taint analysis over a pre-linked [`PreparedModule`]
/// **uncancelled** (`config.cancel` is forced to `None`).
///
/// Use [`try_run_taint_prepared`] when cooperative [`CancelToken`] cancellation,
/// [`Outcome`] budget-completion classification, or checked
/// [`ExecutionError::ResourceLimit`] handling is needed.
///
/// # Panics
///
/// Panics only on [`ExecutionError::ResourceLimit`] (`u32` IFDS arena or
/// path-edge capacity exhaustion). Fallible callers should use
/// [`try_run_taint_prepared`].
pub fn run_taint_prepared(prepared: &PreparedModule<'_>, config: &TaintConfig) -> TaintReport {
    run_taint_prepared_full(prepared, config).0
}

/// Convenience wrapper running taint analysis over `module` **uncancelled**
/// (`config.cancel` is forced to `None`) and also returning the raw
/// [`IfdsResult`].
///
/// Use [`try_run_taint_full`] when cooperative [`CancelToken`] cancellation,
/// [`Outcome`] budget-completion classification, or checked
/// [`ExecutionError::ResourceLimit`] handling is needed.
///
/// # Panics
///
/// Panics only on [`ExecutionError::ResourceLimit`] (`u32` IFDS arena or
/// path-edge capacity exhaustion). Fallible callers should use
/// [`try_run_taint_full`].
pub fn run_taint_full(module: &Module, config: &TaintConfig) -> (TaintReport, IfdsResult<Fact>) {
    let prepared = PreparedModule::borrowed(module, config);
    run_taint_prepared_full(&prepared, config)
}

/// Convenience wrapper running taint analysis over a pre-linked [`PreparedModule`]
/// **uncancelled** (`config.cancel` is forced to `None`) and also returning the
/// raw [`IfdsResult`].
///
/// Use [`try_run_taint_prepared_full`] when cooperative [`CancelToken`]
/// cancellation, [`Outcome`] budget-completion classification, or checked
/// [`ExecutionError::ResourceLimit`] handling is needed.
///
/// # Panics
///
/// Panics only on [`ExecutionError::ResourceLimit`] (`u32` IFDS arena or
/// path-edge capacity exhaustion). Fallible callers should use
/// [`try_run_taint_prepared_full`].
pub fn run_taint_prepared_full(
    prepared: &PreparedModule<'_>,
    config: &TaintConfig,
) -> (TaintReport, IfdsResult<Fact>) {
    let mut uncancelled;
    let cfg = if config.cancel.is_some() {
        uncancelled = config.clone();
        uncancelled.cancel = None;
        &uncancelled
    } else {
        config
    };
    match try_run_taint_prepared_full_inner(prepared, cfg, false) {
        Ok(outcome) => outcome.into_value(),
        Err(err) => panic!(
            "run_taint_prepared_full exceeded internal resource limit (use try_run_taint_prepared_full to handle): {err}"
        ),
    }
}

/// Fallible, cancellable taint-analysis entrypoint over `module`.
///
/// [`Outcome::completion`] reflects **IFDS tabulation budget exhaustion only**
/// ([`Completion::BudgetExceeded`] iff [`TaintReport::ifds_capped`] is `true`,
/// [`Completion::Complete`] otherwise — including when Rung-2 PTA fell back to
/// Rung 1, which is recorded in [`TaintReport::pta_status`], or when
/// closed-dispatch indexing degraded at its step budget, which is recorded in
/// [`TaintReport::closed_dispatch_status`]). When
/// [`Outcome::completion`] is [`Completion::BudgetExceeded`], [`TaintReport::hits`]
/// holds deterministic partial findings discovered within budget, so an empty
/// `hits` vector is an inconclusive negative result rather than proof of absence
/// of flows.
///
/// # Errors
///
/// - [`ExecutionError::Cancelled`] immediately with zero retry, fallback, or
///   partial output if `config.cancel` is triggered at any phase.
/// - [`ExecutionError::ResourceLimit`] if an internal solver arena limit is exceeded.
pub fn try_run_taint(
    module: &Module,
    config: &TaintConfig,
) -> Result<Outcome<TaintReport>, ExecutionError> {
    check_cancel(config.cancel.as_ref())?;
    let prepared = PreparedModule::try_prepare_borrowed(module, config)?;
    try_run_taint_prepared(&prepared, config)
}

/// Fallible, cancellable taint-analysis entrypoint over `module`, returning both
/// [`TaintReport`] and [`IfdsResult`].
///
/// [`Outcome::completion`] reflects **IFDS tabulation budget exhaustion only**;
/// under [`Completion::BudgetExceeded`], zero [`TaintReport::hits`] is a
/// partial/inconclusive negative result rather than proof of absence of flows.
///
/// # Errors
///
/// Returns [`ExecutionError::Cancelled`] if `config.cancel` is triggered or
/// [`ExecutionError::ResourceLimit`] if an internal solver arena limit is exceeded.
pub fn try_run_taint_full(
    module: &Module,
    config: &TaintConfig,
) -> Result<Outcome<(TaintReport, IfdsResult<Fact>)>, ExecutionError> {
    check_cancel(config.cancel.as_ref())?;
    let prepared = PreparedModule::try_prepare_borrowed(module, config)?;
    try_run_taint_prepared_full(&prepared, config)
}

/// Fallible, cancellable taint-analysis entrypoint over a pre-linked [`PreparedModule`].
///
/// [`Outcome::completion`] reflects **IFDS tabulation budget exhaustion only**;
/// under [`Completion::BudgetExceeded`], zero [`TaintReport::hits`] is a
/// partial/inconclusive negative result rather than proof of absence of flows.
///
/// # Errors
///
/// Returns [`ExecutionError::Cancelled`] if `config.cancel` is triggered or
/// [`ExecutionError::ResourceLimit`] if an internal solver arena limit is exceeded.
pub fn try_run_taint_prepared(
    prepared: &PreparedModule<'_>,
    config: &TaintConfig,
) -> Result<Outcome<TaintReport>, ExecutionError> {
    try_run_taint_prepared_full(prepared, config).map(|out| out.map(|(rep, _)| rep))
}

/// Fallible, cancellable taint-analysis entrypoint over a pre-linked [`PreparedModule`],
/// returning both [`TaintReport`] and [`IfdsResult`].
///
/// [`Outcome::completion`] reflects **IFDS tabulation budget exhaustion only**;
/// under [`Completion::BudgetExceeded`], zero [`TaintReport::hits`] is a
/// partial/inconclusive negative result rather than proof of absence of flows.
///
/// # Errors
///
/// Returns [`ExecutionError::Cancelled`] if `config.cancel` is triggered or
/// [`ExecutionError::ResourceLimit`] if an internal solver arena limit is exceeded.
pub fn try_run_taint_prepared_full(
    prepared: &PreparedModule<'_>,
    config: &TaintConfig,
) -> Result<Outcome<(TaintReport, IfdsResult<Fact>)>, ExecutionError> {
    try_run_taint_prepared_full_inner(prepared, config, false)
}

#[cfg(test)]
pub(crate) fn run_taint_with_sparse_for_test(
    module: &Module,
    config: &TaintConfig,
    enable_sparse: bool,
) -> (TaintReport, IfdsResult<Fact>) {
    let mut uncancelled;
    let cfg = if config.cancel.is_some() {
        uncancelled = config.clone();
        uncancelled.cancel = None;
        &uncancelled
    } else {
        config
    };
    let prepared = PreparedModule::borrowed(module, cfg);
    match try_run_taint_prepared_full_inner(&prepared, cfg, !enable_sparse) {
        Ok(outcome) => outcome.into_value(),
        Err(err) => panic!("run_taint_with_sparse_for_test exceeded resource limit: {err}"),
    }
}

struct ConvergedRung2Stage {
    outcome: Box<PtaOutcome>,
    pta_status: PtaExecutionStatus,
}

enum ResolvedGraphStage<'b> {
    ConvergedRung2(ConvergedRung2Stage),
    BorrowedBase {
        refined_graph: Option<Box<CallGraph>>,
        oracle: Box<Oracle<'b>>,
        rung_used: u8,
        pta_status: PtaExecutionStatus,
    },
}

#[cfg(test)]
impl ResolvedGraphStage<'_> {
    const fn rung_used(&self) -> u8 {
        match self {
            Self::ConvergedRung2(_) => 2,
            Self::BorrowedBase { rung_used, .. } => *rung_used,
        }
    }

    const fn pta_status(&self) -> PtaExecutionStatus {
        match self {
            Self::ConvergedRung2(stage) => stage.pta_status,
            Self::BorrowedBase { pta_status, .. } => *pta_status,
        }
    }
}

#[derive(Clone, Copy)]
struct StageTelemetry {
    rung_used: u8,
    pta_status: PtaExecutionStatus,
    pta_root_sliced: bool,
}

struct UnpackedRung2Stage<'m> {
    graph: Box<CallGraph>,
    oracle: Box<Oracle<'m>>,
    telemetry: StageTelemetry,
}

#[inline(never)]
fn unpack_converged_rung2(
    work_mod: &Module,
    converged: ConvergedRung2Stage,
) -> UnpackedRung2Stage<'_> {
    let PtaParts {
        graph,
        tables,
        stats,
    } = converged.outcome.into_parts();
    let pta_root_sliced = stats.root_sliced;
    let oracle = Box::new(Oracle::rung2(Rung2AliasOracle::new(
        work_mod, tables, stats,
    )));
    UnpackedRung2Stage {
        graph: Box::new(graph),
        oracle,
        telemetry: StageTelemetry {
            rung_used: 2,
            pta_status: converged.pta_status,
            pta_root_sliced,
        },
    }
}

#[inline(never)]
fn resolve_effective_driver_config<'a>(
    prepared: &PreparedModule<'_>,
    config: &'a TaintConfig,
    slot: &'a mut Option<Box<TaintConfig>>,
) -> &'a TaintConfig {
    if config.platform_model.is_none()
        && let Some(pm) = prepared.platform_model()
    {
        let mut cloned = Box::new(config.clone());
        cloned.platform_model = Some(Arc::clone(pm));
        slot.insert(cloned)
    } else {
        config
    }
}

#[inline(never)]
fn build_driver_prop_stores(
    work_mod: &Module,
    links: &ModuleLinkTable,
    static_lex_env: &Arc<StaticLexEnvIndex>,
) -> Box<ClassPropStores> {
    Box::new(ClassPropStores::build_with_links_and_lex_env(
        work_mod,
        links,
        Some(Arc::clone(static_lex_env)),
    ))
}

#[inline(never)]
fn build_graph_stage<'m: 'b, 'b>(
    work_mod: &'m Module,
    links: &'m ModuleLinkTable,
    base_graph: &'b CallGraph,
    reactive_model: &Arc<ReactiveModelIndex>,
    facts: &Arc<ModuleFacts>,
    config: &TaintConfig,
    harness_fid: Option<FuncId>,
) -> Result<ResolvedGraphStage<'b>, ExecutionError> {
    build_graph_stage_with_retry(
        work_mod,
        links,
        base_graph,
        reactive_model,
        facts,
        config,
        harness_fid,
        config.pta_step_budget.is_none(),
    )
}

#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "internal Rung-2 PTA stage builder forwarding pre-indexed module tables"
)]
fn build_graph_stage_with_retry<'m: 'b, 'b>(
    work_mod: &'m Module,
    links: &'m ModuleLinkTable,
    base_graph: &'b CallGraph,
    reactive_model: &Arc<ReactiveModelIndex>,
    facts: &Arc<ModuleFacts>,
    config: &TaintConfig,
    harness_fid: Option<FuncId>,
    allow_0cfa_retry: bool,
) -> Result<ResolvedGraphStage<'b>, ExecutionError> {
    check_cancel(config.cancel.as_ref())?;
    if config.alias_rung == 2 {
        let canary_policy = config.platform_model.as_deref().map_or_else(
            ChannelCanaryPolicy::default,
            AnalysisPlatform::canary_policy,
        );
        let pta_config = PtaConfig {
            step_budget: config
                .pta_step_budget
                .unwrap_or(erek_analysis::dataflow::pta::DEFAULT_STEP_BUDGET),
            reactive_model: Some(Arc::clone(reactive_model)),
            facts: Some(Arc::clone(facts)),
            canary_policy,
            harness_func: harness_fid,
            cancel: config.cancel.clone(),
            ..PtaConfig::default()
        };
        let adaptive = try_analyze_adaptive_with_links(
            work_mod,
            links,
            base_graph,
            &pta_config,
            allow_0cfa_retry,
        )?;
        return Ok(match adaptive.into_value() {
            AdaptivePtaStage::Rung2 {
                outcome,
                retried_0cfa_from,
            } => {
                let stats = *outcome.stats();
                let pta_status = match (retried_0cfa_from, stats.global_0cfa) {
                    (Some(first_capped), _) => PtaExecutionStatus::Converged0CfaRetry {
                        first_capped,
                        final_stats: stats,
                    },
                    (None, true) => PtaExecutionStatus::Converged0CfaInitial(stats),
                    (None, false) => PtaExecutionStatus::Converged1Cfa(stats),
                };
                ResolvedGraphStage::ConvergedRung2(ConvergedRung2Stage {
                    outcome,
                    pta_status,
                })
            }
            AdaptivePtaStage::Rung1Fallback {
                graph,
                oracle,
                capped_stats,
            } => ResolvedGraphStage::BorrowedBase {
                refined_graph: Some(graph),
                oracle: Box::new(Oracle::rung1(*oracle)),
                rung_used: 1u8,
                pta_status: PtaExecutionStatus::FellBackToRung1 { capped_stats },
            },
        });
    }
    if config.alias_rung == 0 {
        check_cancel(config.cancel.as_ref())?;
        return Ok(ResolvedGraphStage::BorrowedBase {
            refined_graph: None,
            oracle: Box::new(Oracle::Rung0(Rung0AliasOracle::with_links_and_graph(
                work_mod,
                links,
                base_graph,
                harness_fid,
            ))),
            rung_used: 0u8,
            pta_status: PtaExecutionStatus::Skipped { alias_rung: 0 },
        });
    }
    let engine = Rung1AliasOracle::with_links(work_mod, base_graph, links, harness_fid);
    let refined = Box::new(CallGraph::try_refine_with_points_to(
        work_mod,
        base_graph,
        &engine,
        config.cancel.as_ref(),
    )?);
    Ok(ResolvedGraphStage::BorrowedBase {
        refined_graph: Some(refined),
        oracle: Box::new(Oracle::rung1(engine)),
        rung_used: 1u8,
        pta_status: PtaExecutionStatus::Skipped {
            alias_rung: config.alias_rung,
        },
    })
}

#[inline(never)]
fn build_driver_registry(config: &TaintConfig) -> Box<SummaryRegistry> {
    let mut registry = Box::new(if config.builtin_summaries {
        SummaryRegistry::with_builtins_and_platform(config.platform_model.clone())
    } else {
        SummaryRegistry::with_platform(config.platform_model.clone())
    });
    for rule in &config.extra_summaries {
        registry.register_rule(rule.clone());
    }
    registry
}

#[inline(never)]
fn solve_ifds_boxed<'m>(
    work_mod: &'m Module,
    links: &'m ModuleLinkTable,
    callgraph: &'m CallGraph,
    problem: &TaintProblem<'m>,
    config: &TaintConfig,
) -> Result<(Box<GapCallGraph<'m>>, Box<IfdsResult<Fact>>), ExecutionError> {
    check_cancel(config.cancel.as_ref())?;
    let gap_graph = Box::new(
        GapCallGraph::new(callgraph, problem.gap_edges())
            .with_extra_edges(problem.require_module_edges()),
    );
    let solver = IfdsSolver::new(
        work_mod,
        problem,
        &*gap_graph,
        IfdsConfig {
            follow_returns_past_seeds: config.follow_returns_past_seeds,
            step_budget: config.ifds_step_budget,
            cancel: config.cancel.clone(),
        },
    )
    .with_block_func(links.block_func_slice());
    let outcome = solver.try_solve()?;
    Ok((gap_graph, Box::new(outcome.into_value())))
}

#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "internal post-IFDS report/witness assembler isolated into its own small stack frame"
)]
fn assemble_taint_report(
    work_mod: &Module,
    links: &ModuleLinkTable,
    config: &TaintConfig,
    callgraph: &CallGraph,
    registry: &SummaryRegistry,
    mut problem: Box<TaintProblem<'_>>,
    gap_graph: Box<GapCallGraph<'_>>,
    result: &IfdsResult<Fact>,
    rung_used: u8,
    pta_status: PtaExecutionStatus,
    pta_root_sliced: bool,
    has_augmented: bool,
    orig_func_len: usize,
    orig_inst_len: usize,
) -> Result<TaintReport, ExecutionError> {
    let cancel = config.cancel.as_ref();
    check_cancel(cancel)?;
    problem.reconcile_sparse_skipped_calls(work_mod, result, cancel)?;
    check_cancel(cancel)?;
    let hits = collect_hits(
        work_mod,
        &problem,
        config,
        callgraph,
        result,
        orig_inst_len,
        cancel,
    )?;
    check_cancel(cancel)?;
    let raw_applied = problem.take_unsorted_applied_summaries();
    let mut applied = Vec::with_capacity(raw_applied.len());
    for (idx, (iid, name)) in raw_applied.into_iter().enumerate() {
        if (idx & 255) == 0 {
            check_cancel(cancel)?;
        }
        if iid.index() < orig_inst_len {
            applied.push((iid, name));
        }
    }
    sort_vec_cancellable_by(
        &mut applied,
        cancel,
        || (InstId::new(0), String::new()),
        |(lhs, _), (rhs, _)| lhs.cmp(rhs),
    )?;
    let (gap_sites_resolved, gap_sites_unresolved) = problem.gap_counts();
    let closed_dispatch_status = problem.closed_dispatch_status();
    let stats = registry.stats();
    let resolve_map = |m: &std::collections::BTreeMap<erek_ir::Sym, usize>| -> Result<
        std::collections::BTreeMap<String, usize>,
        ExecutionError,
    > {
        let mut out = std::collections::BTreeMap::new();
        for (idx, (&s, &n)) in m.iter().enumerate() {
            if (idx & 255) == 0 {
                check_cancel(cancel)?;
            }
            out.insert(registry.resolve(s).unwrap_or_default(), n);
        }
        Ok(out)
    };
    let summary_hits = resolve_map(&stats.hits)?;
    let summary_misses = resolve_map(&stats.misses_named)?;
    let mut report = TaintReport {
        hits,
        summary_hits,
        summary_misses,
        stats,
        summaries_applied: applied,
        path_edges: result.path_edge_count(),
        gap_sites_resolved,
        gap_sites_unresolved,
        alias_rung_used: rung_used,
        pta_status,
        closed_dispatch_status,
        pta_root_sliced,
        ifds_steps: result.steps_taken(),
        ifds_capped: result.is_capped(),
    };
    report.hits.retain(|h| h.call.index() < orig_inst_len);
    if report.hits.is_empty() {
        check_cancel(cancel)?;
        drop(gap_graph);
        drop(problem);
    } else {
        problem.shrink_for_path_replay(result, cancel)?;
        let path_index = PathIndex::build(work_mod, links, result, cancel)?;
        for hit in &mut report.hits {
            check_cancel(cancel)?;
            let (mut seed, mut path) = reconstruct_path(
                work_mod,
                &problem,
                &*gap_graph,
                result,
                &path_index,
                hit,
                cancel,
            )?;
            if has_augmented {
                path.retain(|step| step.inst.index() < orig_inst_len);
                if path.is_empty()
                    && let Some(inst) = work_mod.inst(hit.call)
                {
                    path.push(PathStep {
                        inst: hit.call,
                        loc: inst.loc,
                        op: op_tag(&inst.op),
                    });
                }
                if seed.0.index() >= orig_func_len {
                    let first_inst = path.first().map(|s| s.inst).unwrap_or(hit.call);
                    let user_func = path_index
                        .func_of_inst(work_mod, first_inst)
                        .filter(|f| f.index() < orig_func_len)
                        .unwrap_or(FuncId::new(0));
                    seed = (user_func, Fact::Zero);
                }
            }
            hit.seed = seed;
            hit.path = path;
        }
        drop(path_index);
        drop(gap_graph);
        drop(problem);
        sort_hits_cancellable(&mut report.hits, cancel)?;
    }
    check_cancel(cancel)?;
    Ok(report)
}

struct DriverRunCtx<'a, 'm> {
    work_mod: &'m Module,
    links: &'m ModuleLinkTable,
    config: &'a TaintConfig,
    facts: &'a Arc<ModuleFacts>,
    reactive_model: &'a Arc<ReactiveModelIndex>,
    static_lex_env: &'a Arc<StaticLexEnvIndex>,
    harness_fid: Option<FuncId>,
    has_augmented: bool,
    orig_func_len: usize,
    orig_inst_len: usize,
    disable_sparse_for_test: bool,
}

#[inline(never)]
fn finish_taint_with_stage<'m>(
    ctx: &DriverRunCtx<'_, 'm>,
    prop_stores: Box<ClassPropStores>,
    callgraph: &'m CallGraph,
    oracle: Box<Oracle<'m>>,
    telemetry: StageTelemetry,
) -> Result<Outcome<(TaintReport, IfdsResult<Fact>)>, ExecutionError> {
    let cancel = ctx.config.cancel.as_ref();
    let registry = build_driver_registry(ctx.config);
    check_cancel(cancel)?;

    let problem = TaintProblem::try_new_boxed_with_facts(
        ctx.work_mod,
        Cow::Borrowed(ctx.links),
        prop_stores,
        callgraph,
        oracle,
        &registry,
        ctx.config,
        ctx.harness_fid,
        Some(Arc::clone(ctx.reactive_model)),
        Some(Arc::clone(ctx.static_lex_env)),
        Some(Arc::clone(ctx.facts)),
        cancel,
    )?;
    check_cancel(cancel)?;
    #[cfg(test)]
    let mut problem = problem;
    #[cfg(test)]
    if ctx.disable_sparse_for_test {
        problem.set_disable_sparse_for_test(true);
    }
    #[cfg(not(test))]
    let _ = ctx.disable_sparse_for_test;

    let (gap_graph, result) =
        solve_ifds_boxed(ctx.work_mod, ctx.links, callgraph, &problem, ctx.config)?;
    let report = assemble_taint_report(
        ctx.work_mod,
        ctx.links,
        ctx.config,
        callgraph,
        &registry,
        problem,
        gap_graph,
        &result,
        telemetry.rung_used,
        telemetry.pta_status,
        telemetry.pta_root_sliced,
        ctx.has_augmented,
        ctx.orig_func_len,
        ctx.orig_inst_len,
    )?;
    check_cancel(cancel)?;
    let ifds_capped = report.ifds_capped;
    let ifds_steps = report.ifds_steps;
    Ok(wrap_taint_outcome(
        ifds_capped,
        ifds_steps,
        (report, *result),
    ))
}

struct EvictFactsUsesGuard<'a>(&'a ModuleFacts);

impl Drop for EvictFactsUsesGuard<'_> {
    fn drop(&mut self) {
        self.0.evict_uses();
    }
}

fn try_run_taint_prepared_full_inner(
    prepared: &PreparedModule<'_>,
    config: &TaintConfig,
    disable_sparse_for_test: bool,
) -> Result<Outcome<(TaintReport, IfdsResult<Fact>)>, ExecutionError> {
    let _evict_on_exit = EvictFactsUsesGuard(prepared.facts());
    check_cancel(config.cancel.as_ref())?;
    let mut effective_cfg_slot: Option<Box<TaintConfig>> = None;
    let config = resolve_effective_driver_config(prepared, config, &mut effective_cfg_slot);
    let cancel = config.cancel.as_ref();
    let work_mod = prepared.module();
    let links = prepared.links();
    let facts = prepared.facts();
    let harness = prepared.harness();
    let static_lex_env = prepared.static_lex_env();
    let reactive_model = prepared.reactive_model();
    let harness_fid = harness.and_then(|h| h.func).or_else(|| {
        work_mod
            .functions
            .iter()
            .position(|fd| fd.role == erek_ir::FuncRole::SyntheticHarness)
            .map(|i| FuncId::new(i as u32))
    });
    let has_augmented = harness_fid.is_some();
    let orig_func_len = harness.map_or(work_mod.functions.len(), |h| h.base_funcs);
    let orig_inst_len = harness.map_or(work_mod.insts.len(), |h| h.base_insts);
    let ctx = DriverRunCtx {
        work_mod,
        links,
        config,
        facts,
        reactive_model,
        static_lex_env,
        harness_fid,
        has_augmented,
        orig_func_len,
        orig_inst_len,
        disable_sparse_for_test,
    };

    let prop_stores = build_driver_prop_stores(work_mod, links, static_lex_env);
    check_cancel(cancel)?;
    let base_graph = Box::new(CallGraph::build_with_reactive(
        work_mod,
        links,
        reactive_model,
    ));
    check_cancel(cancel)?;
    let converged = {
        let _evict_uses = EvictFactsUsesGuard(facts);
        let stage = build_graph_stage(
            work_mod,
            links,
            &base_graph,
            reactive_model,
            facts,
            config,
            harness_fid,
        )?;
        check_cancel(cancel)?;
        match stage {
            ResolvedGraphStage::ConvergedRung2(converged) => converged,
            ResolvedGraphStage::BorrowedBase {
                refined_graph,
                oracle,
                rung_used,
                pta_status,
            } => {
                let callgraph: &CallGraph = refined_graph.as_deref().unwrap_or(&base_graph);
                let out = finish_taint_with_stage(
                    &ctx,
                    prop_stores,
                    callgraph,
                    oracle,
                    StageTelemetry {
                        rung_used,
                        pta_status,
                        pta_root_sliced: false,
                    },
                )?;
                drop(refined_graph);
                drop(base_graph);
                return Ok(out);
            }
        }
    };
    drop(base_graph);
    let UnpackedRung2Stage {
        graph,
        oracle,
        telemetry,
    } = unpack_converged_rung2(work_mod, converged);
    let out = finish_taint_with_stage(&ctx, prop_stores, &graph, oracle, telemetry)?;
    drop(graph);
    Ok(out)
}

/// Scan call sites for sink matches with tainted operands.
fn collect_hits(
    module: &Module,
    problem: &TaintProblem<'_>,
    config: &TaintConfig,
    callgraph: &CallGraph,
    result: &IfdsResult<Fact>,
    orig_inst_len: usize,
    cancel: Option<&CancelToken>,
) -> Result<Vec<SinkHit>, ExecutionError> {
    if config.sinks.is_empty() {
        check_cancel(cancel)?;
        return Ok(Vec::new());
    }
    check_cancel(cancel)?;
    // Fallibly pre-initialize `IfdsResult`'s lazy `NodeCsr` once so subsequent
    // `has_non_zero_fact_at` / `facts_at` / witness-replay queries propagate
    // `ExecutionError::ResourceLimit` cleanly instead of panicking.
    let _ = result.try_has_any_fact_at(InstId::new(0))?;
    let name_rules = config.name_rules();
    let static_dispatch = callgraph.static_dispatch_for(module);
    let zero = Fact::Zero;
    let mut hits = Vec::new();
    for (idx, (iid, edge)) in callgraph.sites().enumerate() {
        if (idx & 255) == 0 {
            check_cancel(cancel)?;
        }
        if iid.index() >= orig_inst_len
            || !problem.is_sink_call_site(iid)
            || !result.has_non_zero_fact_at(iid, &zero)
        {
            continue;
        }
        let Some(inst) = module.inst(iid) else {
            continue;
        };
        let Some(view) = CallSiteView::from_inst(module, inst) else {
            continue;
        };
        let mut names = call_inst_name_candidates_indexed(
            CallInstCandidateCtx {
                module,
                links: problem.links(),
                prop_stores: Some(problem.prop_stores()),
                static_dispatch: Some(&static_dispatch),
                name_rules,
            },
            edge.caller,
            inst,
            callgraph.callees_of_call_at(iid),
        );
        for (callee_idx, f) in callgraph.callees_of_call_at(iid).iter().enumerate() {
            if (callee_idx & 1023) == 0 {
                check_cancel(cancel)?;
            }
            if let Some(fd) = module.func(*f)
                && let Some(n) = module.sym.resolve(fd.name)
            {
                if fd.dialect == erek_ir::Dialect::StaticArkTS {
                    emit_static_class_method_candidates(
                        module,
                        fd.class_id,
                        n,
                        fd.modifiers.contains(erek_ir::Modifiers::STATIC),
                        fd.modifiers.contains(erek_ir::Modifiers::NATIVE),
                        name_rules,
                        &mut names,
                    );
                }
                if !names.iter().any(|x| x == n) {
                    names.push(n.to_owned());
                }
            }
        }
        if !config
            .sinks
            .iter()
            .any(|SinkSpec::Call { name }| names.iter().any(|n| n == name))
        {
            continue;
        }
        let facts = result.facts_at(iid, &zero);
        if facts.is_empty() {
            continue;
        }
        for (sink_idx, sink) in config.sinks.iter().enumerate() {
            if (sink_idx & 1023) == 0 {
                check_cancel(cancel)?;
            }
            let SinkSpec::Call { name } = sink;
            if !names.iter().any(|n| n == name) {
                continue;
            }
            let base = view.base_value(module, inst);
            for (fact_idx, fact) in facts.iter().enumerate() {
                if (fact_idx & 255) == 0 {
                    check_cancel(cancel)?;
                }
                let Fact::Taint(tf) = &fact else { continue };
                let position = if let Some(pos) = view
                    .explicit_args
                    .iter()
                    .position(|&a| problem.operand_matches_fact(a, tf, iid))
                {
                    format!("arg {pos}")
                } else if view
                    .this_arg
                    .is_some_and(|t| problem.operand_matches_fact(t, tf, iid))
                {
                    "this".to_owned()
                } else if base != view.this_arg
                    && base.is_some_and(|b| problem.operand_matches_fact(b, tf, iid))
                {
                    "base".to_owned()
                } else if view
                    .callee_val
                    .is_some_and(|cv| problem.operand_matches_fact(cv, tf, iid))
                {
                    "callee".to_owned()
                } else {
                    continue; // unrelated fact at the call node
                };
                hits.push(SinkHit {
                    sink: name.clone(),
                    call: iid,
                    loc: inst.loc,
                    position,
                    fact: tf.clone(),
                    seed: (FuncId::new(0), Fact::Zero), // filled by reconstruct
                    path: Vec::new(),                   // filled by reconstruct
                });
            }
        }
    }
    if config
        .sinks
        .iter()
        .any(|SinkSpec::Call { name }| name == "require")
    {
        for raw in 0..orig_inst_len {
            if (raw & 255) == 0 {
                check_cancel(cancel)?;
            }
            let iid = InstId::new(raw as u32);
            if !problem.is_sink_call_site(iid) || !result.has_non_zero_fact_at(iid, &zero) {
                continue;
            }
            let Some(inst) = module.inst(iid) else {
                continue;
            };
            let Op::RequireModule { specifier } = &inst.op else {
                continue;
            };
            let facts = result.facts_at(iid, &zero);
            for (fact_idx, fact) in facts.iter().enumerate() {
                if (fact_idx & 255) == 0 {
                    check_cancel(cancel)?;
                }
                let Fact::Taint(tf) = fact else { continue };
                if problem.operand_matches_fact(*specifier, tf, iid) {
                    hits.push(SinkHit {
                        sink: "require".to_owned(),
                        call: iid,
                        loc: inst.loc,
                        position: "arg 0".to_owned(),
                        fact: tf.clone(),
                        seed: (FuncId::new(0), Fact::Zero),
                        path: Vec::new(),
                    });
                }
            }
        }
    }
    check_cancel(cancel)?;
    Ok(hits)
}

#[cfg(test)]
mod tests;
