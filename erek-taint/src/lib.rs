//! # `erek-taint` — Engine-Neutral Interprocedural IFDS Taint Analysis on `erek-ir`
//!
//! Format- and framework-independent interprocedural taint-analysis engine built
//! as a client of [`erek_analysis::dataflow::ifds::IfdsProblem`] over
//! [`erek_ir::Module`].
//!
//! ## 1. Layering & Architectural Principles
//!
//! - **Pure Engine-Neutral Core**: `erek-taint` depends strictly on [`erek_ir`]
//!   and [`erek_analysis`] — never container decoders, bytecode ISAs,
//!   lifters/lowerers, optimizers, or OS/framework model crates. Platform SDK,
//!   specifier, component lifecycle, and reactive state rules plug in
//!   orthogonally through [`TaintPlatformModel`] and [`PlatformNameRules`].
//! - **Monomorphic Hot Loops (`0` `dyn Trait`)**: Platform hooks run strictly
//!   during cold module preparation, callee-name candidate indexing, and
//!   pre-tabulation setup to populate [`erek_analysis::callgraph::ReactiveModelIndex`]
//!   and [`ReactiveTaintIndex`]. Hot IFDS transfer, sparse jump, channel-observer,
//!   escape-cone, and witness-path replay loops are 100% monomorphic.
//! - **Iterative Stack Safety & Bit-Exact Determinism (`N20`)**: Every def-chain
//!   walk, SCC condensation, sparse index build, IFDS solver pass, and witness
//!   replay runs on explicit heap worklists with cycle guards (`256 KiB` thread
//!   stack safe) and deterministic ordering (`BTreeMap`/`BTreeSet` or dense arena
//!   indices), producing canonically sorted [`SinkHit`] reports.
//! - **Bounded Execution & Soundness Floor**: Fallible entrypoints
//!   ([`try_run_taint`], [`try_run_taint_full`], [`try_run_taint_prepared`],
//!   [`try_run_taint_prepared_full`]) accept cooperative [`CancelToken`]
//!   cancellation and `pta_step_budget` / `ifds_step_budget` caps, returning
//!   [`Outcome<TaintReport>`] ([`Completion::Complete`] vs.
//!   [`Completion::BudgetExceeded`], where zero hits under `BudgetExceeded` is an
//!   inconclusive partial negative result rather than proof of absence of flows)
//!   or [`ExecutionError::Cancelled`]. [`PtaExecutionStatus`] distinguishes
//!   initial `1-CFA`, initial whole-module `0-CFA`, `1-CFA` → `0-CFA` retry, and
//!   Rung-1 fallback while [`TaintReport::alias_rung_used`] reflects the active
//!   sound tier.
//!
//! ## 2. Subsystem Map
//!
//! - [`fact`] — [`Fact`] (`Zero` `Λ` or [`TaintFact`]), [`TaintBase`], [`HeapKey`],
//!   and [`UNCAUGHT_EXCEPTION_VALUE`].
//! - [`oracle`] — point-aware [`Oracle`] adapter over Alias Oracle Rungs `0`–`2`,
//!   closed-world virtual dispatch, and concrete-singleton strong-update gating.
//! - [`names`] — cycle-guarded, DAG-memoized callee-name candidate resolution across
//!   dynamic (`TryGetGlobal`, `LoadProp`, ESM/CJS/numeric-ID `ModuleRecord`s,
//!   `ModuleLinkTable`, `GetModuleNamespace`, `Op::RequireModule`) and static
//!   ([`erek_ir::Dialect::StaticArkTS`] `CallStatic` / `CallVirt` / `EtsCallByName`)
//!   call sites, parameterized on cold paths by [`PlatformNameRules`].
//! - [`summary`] — declarative [`SummaryRule`] + [`ArityMatch`] records, 3-tier
//!   [`SummaryRegistry`] (`user > platform framework > core JS & static stdlib`),
//!   [`Endpoint`] flows/clears, [`CallbackGap`], `returns_primitive` /
//!   `json_stringify_like` flags, `exclusive` call-edge kills, negative caching,
//!   and [`RegistryStats`] telemetry.
//! - [`gap`] — [`GapCallGraph`] higher-order callback-gap propagator materializing
//!   synthetic IFDS call edges into resolved closure, method, and static lambda
//!   bodies.
//! - [`prototype`] — DAG-memoized [`PrototypeResolver`] inferring receiver
//!   [`ProtoFamily`] sets from allocation ops, literal constants, global-store
//!   provenance, iterators, constructors, and `Promise`/`async` chains.
//! - [`platform`] and [`reactive`] — cold-path [`TaintPlatformModel`],
//!   [`PlatformNameRules`], [`CompositePlatform`], [`ChannelRegistry`], cross-VM
//!   [`CompositePlatform::link_bridge_modules`] wiring, and the 16-domain
//!   monomorphic [`ReactiveTaintIndex`].
//! - [`problem`] — [`TaintProblem`] IFDS normal, call, return, call-to-return, and
//!   uncaught-exception flow functions, sparse intraprocedural jumping, reactive &
//!   channel-observer transfers, sink-corridor pruning, and store-chain widening.
//! - [`driver`] — [`TaintConfig`], [`SourceSpec`], [`SinkSpec`], [`PreparedModule`]
//!   in-place lifecycle harness preparation, solver execution, and factored
//!   witness-path replay ([`TaintReport`], [`SinkHit`], [`PathStep`]).
//!
//! ## 3. Access-Path Fact Lattice & Transfer Semantics
//!
//! `erek-taint` instantiates [`erek_analysis::dataflow::ifds::IfdsProblem`] over
//! [`Fact`] `= Zero | Taint(`[`TaintFact`]`)`, where each [`TaintFact`] pairs a
//! `k`-capped `FieldChain` (default `max_field_chain = 5`, supporting `Named(Sym)`,
//! `AnyIndex`, `AnyDynamic`, and collision-free synthetic `#private` / lexical slot
//! symbols) with one of five [`TaintBase`] variants:
//!
//! 1. [`TaintBase::Local`]`(ValueId)` — function-local SSA value; rebased across
//!    `Mov`, multi-`Phi` block headers (including `Phi`-headed `catch` blocks),
//!    calls, and returns, and strong-killed only on `Normal` CFG edges when an
//!    exact named property on the same SSA receiver is overwritten (never on
//!    exceptional edges).
//! 2. [`TaintBase::Heap`]`(`[`HeapKey`]`)` — distributive single-site
//!    ([`HeapKey::Site`]` { site, weak }`) or wildcard ([`HeapKey::Unknown`])
//!    abstract heap locations resolved via the active alias rung (default
//!    `alias_rung = 2`). Concrete singletons (`weak == false`) admit flow-sensitive
//!    strong updates on `Normal` edges, while loop/multi-instance/unknown atoms
//!    perform monotone weak updates.
//! 3. [`TaintBase::Global`]`(Sym)` — global property/lexical bindings
//!    (`StoreGlobal*`, `TryGetGlobal`, `LoadGlobalObject` `globalThis.<name>`, and
//!    synthetic context/storage channel symbols), always weak-updated across
//!    scripts.
//! 4. [`TaintBase::ModuleVar`]`(ClassId, u32)` — per-record module slots and
//!    canonicalized static class fields bridged across `import`, `export`,
//!    `export *`, `GetModuleNamespace`, and `Op::RequireModule` via
//!    [`erek_analysis::module_link::ModuleLinkTable`].
//! 5. [`TaintBase::LexVar`]`(u32, u16)` — closure lexical slots `(scope_id, slot)`
//!    resolved across implicit and explicit SSA lexical environments at Rungs `0`–`1`
//!    and refined to `Heap(NewLexEnv)` environment sites when Rung `2` proves
//!    capture identity.
//!
//! Transfers cover container spread/rest/copy ops (`ArraySpread`, `CopyDataProps`,
//! `CreateObjectWithExcludedKeys`, `Apply`, `NewSpread`, `SuperSpread`,
//! `SuperForwardAllArgs`, `CopyRestArgs`, `GetUnmappedArgs`, `StoreSuper`,
//! `LoadGlobalObject`), heap-keyed sink operand matching, and multi-frame uncaught
//! `Op::Throw` unwinding via `IfdsProblem::call_uncaught_exit_flow`
//! ([`UNCAUGHT_EXCEPTION_VALUE`]).
//!
//! ## 4. Call Classification Ladder, Summaries, Callback Gaps & Prototypes
//!
//! Every call site is classified in strict 6-step precedence order:
//!
//! 1. **Direct-name user summary** ([`TaintConfig::extra_summaries`],
//!    [`SummaryRegistry::register`]) — overrides framework rules, builtins, and
//!    resolved bodies; `exclusive` rules kill the callee-body call edge while
//!    retaining non-cleared caller operand facts on `call_to_return_flow`.
//! 2. **Resolved non-external user body** — steps into concrete `FunctionData`
//!    bodies via IFDS call/return edges ahead of builtin/framework name shadowing;
//!    incomplete call targets (`!resolution_complete`) retain conservative caller
//!    bypass alongside resolved bodies unless sealed by `ClosedDispatchIndex`.
//! 3. **Direct-name platform framework & builtin summaries**
//!    ([`TaintPlatformModel::lookup_framework_summary`] /
//!    [`TaintPlatformModel::framework_summaries`] > [`builtin_summaries`],
//!    supporting variadic [`Endpoint::AnyParamFrom`] and zero-interning negative
//!    caching).
//! 4. **Receiver prototype summary** — [`PrototypeResolver`] applies
//!    `Family.prototype.method` **non-exclusively** (strictly additive, never
//!    killing incoming taint or callback edges on a may-typed receiver).
//! 5. **Named native keep** / **6. Unnamed unknown keep** — conservatively
//!    preserves incoming taint, applies optional `native_identity` operand-to-return
//!    propagation, and logs unresolved named candidates in
//!    [`RegistryStats::misses_named`].
//!
//! Summarized higher-order functions (`Array.prototype.{forEach,map,filter}`,
//! `String.prototype.replace`, `Promise.prototype.then`, and platform callback
//! summaries) materialize static [`GapCallGraph`] edges into resolved user
//! closures/lambdas, binding [`GapEnter`] endpoints with `N66` frame-slot discipline
//! ([`erek_analysis::frame::frame_slots_of`]) across dynamic and static frames and
//! routing callback returns back to the summary call result.
//!
//! ## 5. Pluggable Platform Models, Composite Bridging & Reactive Indexing
//!
//! [`TaintPlatformModel`] (extending [`AnalysisPlatform`]) and [`PlatformNameRules`]
//! inject cold-path specifier canonicalization (`SpecifierPolicyChain`),
//! factory/property handle return typing, callback payload formal resolution,
//! declarative `EntryPlan` lifecycle discovery, framework [`SummaryRule`]s,
//! cross-VM `BridgeSurface` extraction, and pre-indexed 16-domain
//! [`ReactiveTaintIndex`] component wrapper, accessor bridge, watch/render callback,
//! lazy iterator, and scoped/global channel tables, paired with
//! [`SourceSpec`]`::{GlobalLoad, ModuleImport, CallReturn, FunctionParams, CallbackParam}`
//! and [`SinkSpec`]. [`CompositePlatform`] + [`compose_taint_configs`] /
//! [`apply_taint_config`] flatten nested models, dynamically allocate disjoint
//! [`reactive::ChannelDomain`] slots via [`ChannelRegistry`], deduplicate framework
//! summaries in first-model-wins order, and wire cross-VM host/guest trampolines and
//! event listeners via [`CompositePlatform::link_bridge_modules`] with zero
//! cross-model crate coupling.
//!
//! ## 6. Two-Phase IFDS Scalability & Bounded Execution
//!
//! - **Zero-Clone `PreparedModule` & Shared `ModuleFacts`**: [`PreparedModule::owned`],
//!   [`PreparedModule::shared`], and [`PreparedModule::borrowed`] run
//!   copy-on-first-write platform preparation via [`platform::PrepareCtx`],
//!   synthesize the steady-state `EntryPlan` lifecycle harness
//!   (`__erek_lifecycle_harness__`) on first write without cloning
//!   [`erek_ir::Module`] when no mutation is required, drop cold `ConstPool` hash
//!   lookup indexes on owned copies before tabulation, and freeze an immutable
//!   `Arc<`[`platform::ModuleFacts`]`>` shared zero-copy across call-graph,
//!   Rung-2 PTA, closed-dispatch, and [`TaintProblem`].
//! - **Adaptive Whole-Module PTA & Demand-Driven Tabulation**: Whole-module Rung-2
//!   PTA delegates to [`erek_analysis::dataflow::pta::try_analyze_adaptive_with_links`]
//!   (`1-CFA` / initial whole-module `0-CFA` → `0-CFA` retry → Rung-1 fallback,
//!   surfaced on [`TaintReport::pta_status`]), while [`TaintProblem`] combines iterative Tarjan
//!   **Root-SCC `Zero` seeding**, `ChannelObserverIndex` global-lane postings and
//!   entry-order sticky prefix delivery, `StoreWidenIndex` cyclic Rung-2 store-chain
//!   SCC condensation, monomorphic [`ReactiveTaintIndex`] wrapper & thin-channel
//!   specialization, memoized `S_corridor_safe` sink-corridor pruning, and backward
//!   SSA `Local` taint-use liveness to scale Two-Phase IFDS across large multi-module
//!   bundles and reconstruct shortest [`PathStep`] witnesses without materializing
//!   path-edge triples.
//!
//! ## 7. Quick Start
//!
//! ```rust,no_run
//! use erek_ir::Module;
//! use erek_taint::{
//!     CancelToken, Completion, Endpoint, PreparedModule, SinkSpec, SourceSpec, Summary,
//!     SummaryRule, TaintConfig, try_run_taint_prepared,
//! };
//!
//! let module = Module::new();
//! let token = CancelToken::new();
//! let config = TaintConfig {
//!     sources: vec![SourceSpec::GlobalLoad {
//!         name: "HOST_INPUT".to_owned(),
//!     }],
//!     sinks: vec![SinkSpec::Call {
//!         name: "sendNetwork".to_owned(),
//!     }],
//!     extra_summaries: vec![SummaryRule::exact(
//!         "wrapPayload",
//!         1,
//!         Summary::new("param0 -> return").flow(Endpoint::Param(0), Endpoint::Return),
//!     )],
//!     cancel: Some(token),
//!     ..TaintConfig::default()
//! };
//!
//! let prepared = PreparedModule::try_prepare_owned(module, &config)?;
//! let outcome = try_run_taint_prepared(&prepared, &config)?;
//! assert_eq!(outcome.completion, Completion::Complete);
//! for hit in &outcome.value.hits {
//!     println!("{} (arg {}) at {:?}", hit.sink, hit.position, hit.loc);
//! }
//! # Ok::<(), erek_taint::ExecutionError>(())
//! ```

#![forbid(unsafe_code)]
#![deny(missing_docs)]
#![cfg_attr(not(test), deny(clippy::unwrap_used))]

pub mod driver;
pub mod fact;
pub mod gap;
pub mod names;
pub mod oracle;
pub mod platform;
pub mod problem;
pub mod prototype;
pub mod reactive;
pub mod summary;

pub use driver::{
    CancelToken, Completion, ExecutionError, Outcome, PathStep, PreparedModule, PtaExecutionStatus,
    SinkHit, SinkSpec, SourceSpec, TaintConfig, TaintReport, run_taint, run_taint_full,
    run_taint_prepared, run_taint_prepared_full, try_run_taint, try_run_taint_full,
    try_run_taint_prepared, try_run_taint_prepared_full,
};
pub use fact::{Fact, HeapKey, TaintBase, TaintFact, UNCAUGHT_EXCEPTION_VALUE};
pub use gap::GapCallGraph;
pub use oracle::Oracle;
pub use platform::{
    AnalysisPlatform, BridgeLinkReport, CallbackPayloadSlot, ChannelRegistry, CompositeNameRules,
    CompositePlatform, EmptyPlatformNameRules, JsBridgeRegistrationSpec, PlatformNameRules,
    ReactiveTaintBuildCtx, ReactiveTaintViewCtx, TaintPlatformModel, apply_taint_config,
    compose_taint_configs,
};
pub use problem::TaintProblem;
pub use prototype::{FamilyAnswer, ProtoFamily, PrototypeResolver};
pub use reactive::ReactiveTaintIndex;
pub use summary::{
    ArityMatch, CallbackGap, Endpoint, Flow, GapEnter, RegistryStats, Summary, SummaryRegistry,
    SummaryRule, builtin_summaries,
};
