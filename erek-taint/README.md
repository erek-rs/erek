# erek-taint — Engine-Neutral Interprocedural IFDS Taint Analysis on `erek-ir`

Format- and framework-independent interprocedural taint analysis, ECMA-262 built-in
summary modeling, pluggable `TaintPlatformModel` extension hooks, and zero-vtable
`ReactiveTaintIndex` channel/component tabulation for `erek`.

## 1. Purpose & Layering Contract

`erek-taint` implements whole-module taint tracking as a client of
`erek-analysis`'s [`IfdsProblem`](../erek-analysis/src/dataflow/ifds/mod.rs)
tabulation solver over `erek_ir::Module`:

- **Strict Crate Layering**: `[dependencies]` in [`Cargo.toml`](Cargo.toml) contain **only `erek-ir` and `erek-analysis`**. Format decoders, bytecode tables, lifters, optimizers, and platform-specific SDK/component rule packs (`erek-abc`, `erek-abc-ir`, `erek-hbc`, `erek-hbc-ir`, `erek-opt`, or external model crates) are never linked by the library; `erek-abc` and `erek-abc-ir` appear solely under `[dev-dependencies]` for synthetic bytecode-lifted test fixtures.
- **Zero-Vtable Hot Solver Path**: External platform models implement [`platform::TaintPlatformModel`] and [`platform::PlatformNameRules`], which execute strictly during cold module preparation, callee-name candidate indexing, and pre-tabulation setup to populate [`erek_analysis::callgraph::ReactiveModelIndex`] and [`reactive::ReactiveTaintIndex`]. Hot IFDS transfer, sparse jump, channel-observer, and escape-cone paths are 100% monomorphic (`0` `dyn Trait` dispatch).
- **Error Honesty, Zero Recursion & Documentation**: Non-test library code enforces `#![forbid(unsafe_code)]`, `#![deny(missing_docs)]`, and `#![cfg_attr(not(test), deny(clippy::unwrap_used))]`, with zero stdout/stderr output and bounded explicit heap-worklist traversals (`256 KiB` thread stack safe).

## 2. Architecture

| Module | Responsibility |
| :--- | :--- |
| [`fact`](src/fact.rs) | `Fact = Zero \| Taint(TaintFact)` access-path lattice (`TaintBase` + `k`-capped `FieldChain`, default `k = 5`). |
| [`platform`](src/platform.rs) | Cold-path platform extension traits (`TaintPlatformModel: AnalysisPlatform`, `PlatformNameRules`, `CallbackPayloadSlot`, `EmptyPlatformNameRules`), zero-allocation framework summary hooks (`lookup_framework_summary`, `has_any_framework_summary`, `has_framework_callback_leaf`), dynamic `ChannelRegistry` binding (`bind_channels`) & nested flattening (`leaf_models`), cross-VM composition (`CompositePlatform`, `CompositePlatform::link_bridge_modules`, `CompositeNameRules`), and config mergers (`apply_taint_config`, `compose_taint_configs`, `JsBridgeRegistrationSpec`, `ReactiveTaintBuildCtx`, `ReactiveTaintViewCtx`). |
| [`reactive`](src/reactive.rs) | Zero-vtable pre-indexed reactive component, cell wrapper, lazy iterator, render/watch callback, and 16-domain cross-component channel tables (`ReactiveTaintIndex` + `ReactiveTaintIndex::merge`, `ChannelDomain`, `ChannelHandleInfo`, `LazyIterCreateInfo`, `LazyIterPopInfo`, `DeclareWatchInfo`, `RenderClosureInfo`, `ForEachUpdateInfo`, `ParamSyncCallInfo`, synthetic channel `Sym` encoders `0xA000_0000` and 25-bit-stride `0xE000_0000..=0xFFFF_FFFB` across `16` `ChannelDomain` slots, `prune_pure_wrapper_channel_reads`, and generic thin-wrapper constant-key specialization). |
| [`names`](src/names.rs) | Cycle-guarded, DAG-memoized callee-name resolution across dynamic (`TryGetGlobal`, `LoadProp`, ES / CommonJS / numeric-ID bundled `ModuleRecord`s, `ModuleLinkTable`, `GetModuleNamespace`, `export * as ns`, `Op::RequireModule`) and static (`Dialect::StaticArkTS` `Op::CallStatic`, `Op::CallVirt`, `Op::EtsCallByName`, `ClassRole::Global` / `ETSGLOBAL`, `Modifiers::NATIVE`, and `PlatformNameRules::static_callee_candidates`) call sites, plus optional `PlatformNameRules` specifier/import/factory/property/callback-parameter/owned-global aliases (`TypeId`-keyed ZST-safe memo invalidation). |
| [`summary`](src/summary.rs) | Declarative `SummaryRule` + `ArityMatch` records and 3-tier `(Sym, Option<usize>)` summary registry (`user > platform framework > core JS & static stdlib builtins`, `SummaryRegistry::{with_platform, with_builtins_and_platform}`) with `Endpoint::parse` validation, endpoint flows, clears, `is_alias`, `exclusive` call-edge kills, declarative `returns_primitive` and `json_stringify_like` flags, per-arity platform negative caching, and miss telemetry. |
| [`gap`](src/gap.rs) | Eager callback-gap propagator (`GapCallGraph`) materializing synthetic IFDS call edges into user closures, `DefineMethod` / `MethodRef` callbacks, and `Dialect::StaticArkTS` `NewObject` lambda `invoke` methods passed to higher-order builtins and modeled reactive callbacks. |
| [`prototype`](src/prototype.rs) | DAG-memoized receiver prototype-family resolver (`Array`, `Object`, `RegExp`, `Function`, `String`, `Number`, `Boolean`, `Iterator`, `Promise`) backed by `erek_analysis::builtins::builtin_ctor_family` and optional `PlatformNameRules` async-Promise rules. |
| [`oracle`](src/oracle.rs) | Uniform point-aware adapter (`Oracle`) over Alias Oracle Rungs `0`, `1`, and `2`, `ClosedDispatchOracle`, and `SingletonSiteClassifier` concrete-singleton gating. |
| [`problem/`](src/problem/mod.rs) | Cohesive `TaintProblem` subsystem: `mod.rs` state & constructors, `reactive_transfer.rs` monomorphic reactive wrapper/bridge/channel/iterator IFDS transfer rules & thin-wrapper specialization, `channel.rs` / `channel_index.rs` / `channel_subsumption.rs` `StrongKillIndex` + `ChannelObserverIndex` monotone global state-channel routing & prefix subsumption, `sparse.rs` lazy `FuncSparseIndex` & non-materializing post-solve skipped-call reconciliation, `uncaught.rs` multi-frame exception-unwind gating, `corridor.rs` / `corridor_harness.rs` sink-corridor (`S_corridor_safe`) & iterative Tarjan Root-SCC `Zero` seeding, `cones.rs` / `cones_prop.rs` reader/writer/heap/property cones, `escape.rs` / `harness_escape.rs` local & lifecycle-harness escape gating (`erek_analysis::builtins` + `Summary::{returns_primitive, json_stringify_like}`), `dyn_key.rs` dynamic key sealing, `classify.rs` fallback ladder & return observation (`Op::Call` + `Op::RequireModule` + `Op::Switch`), `transfer.rs` load/store/summary/GAP rules, `store_widen.rs` iterative Tarjan SCC cyclic Rung-2 store-chain cut, `ifds.rs` zero-copy `IfdsProblem` flow functions, `lex_env.rs` synthetic `#private`/context/storage/lexical slots & `ExplicitLexEnvIndex` (`EnvBase::Value` + `Op::GetEnv`), `indexes.rs` source/guard/variadic/`RequireModule` indexes (`FuncRole`/`ClassRole`, default-import tainted property bags), and `liveness.rs` backward SSA liveness & `JsBridgeRegistrationSpec` proxy bridge seeds. |
| [`driver/`](src/driver/mod.rs) | Pipeline driver (`PreparedModule`, `run_taint*`, `try_run_taint*` with cooperative `CancelToken`, `Outcome<TaintReport>`, `Completion`, `ExecutionError`, `PtaExecutionStatus`, and `ClosedDispatchStatus`), in-place `EntryPlan` / `LifecycleHarness` synthesis, cached `Arc<ReactiveModelIndex>` and pinned `Option<Arc<dyn TaintPlatformModel>>`, sink matching, and `path_replay.rs` factored `EdgeKey` witness-path reconstruction over `IfdsResult` without triple materialization. |

### Access-Path Fact Model
Each `TaintFact` pairs a `FieldChain` (`Named(Sym)`, `AnyIndex`, `AnyDynamic`,
plus collision-free synthetic symbols for `#private` class slots and Rung 2
lexical slots) with one of five bases:
- `Local(ValueId)` — function-local SSA value; rebased across `Mov`/`Phi`/calls/returns,
  strong-killed on `Normal` edges when `v == object` overwrites an exact named
  property (never on `EdgeKind::Exceptional`), and preserved alongside `Heap(HeapKey)`
  when a store receiver has `has_unknown && !sites.is_empty()`.
- `Heap(HeapKey)` — atomic allocation-site-keyed heap state (`Unknown` or `Site { site, weak }`);
  monotone atoms (`Unknown`, `weak == true`, or singletons with no potential `D5` overwrite)
  route over the demand-driven global state channel (`GlobalLane`), while `D5`-killable
  concrete singletons (`weak == false`) execute flow-sensitive strong kills on `Normal`
  edges when `SiteInfo::as_concrete_singleton` proves a single-execution site.
- `Global(Sym)` — global property/lexical-record binding (`StoreGlobal*`, `TryGetGlobal`,
  `Mov`-peeled `LoadGlobalObject` `globalThis.<name>` accesses, and collision-free synthetic
  context/storage channel symbols in `0xA000_0000..=0xBFFF_FFFF` and `0xE000_0000..=0xFFFF_FFFB`), always weak-updated.
- `ModuleVar(ClassId, u32)` — per-record ES module slot (`LoadModuleVar` / `StoreModuleVar`)
  and canonicalized `Dialect::StaticArkTS` static class field slot (`LoadStaticField` /
  `StoreStaticField`, unified across inheritance and `EXTERNAL` class stubs via
  `ModuleLinkTable::static_class_by_descriptor`), bridged across `import`,
  `export`, `export *`, `export * as ns`, `GetModuleNamespace`, and `Op::RequireModule`
  (plus CommonJS / numeric-ID bundled `exports` / `module.exports`, `ModuleImport` sources, `SummaryRegistry`
  module summaries, and dynamic tainted specifiers) via `ModuleLinkTable`.
- `LexVar(u32, u16)` — closure lexical slot `(scope_id, slot)` resolved across both
  implicit (`EnvBase::Current`) and explicit SSA (`EnvBase::Value` + `Op::GetEnv`
  via `ExplicitLexEnvIndex`) lexical environments at Rungs `0` and `1` (handling nested
  `level` shifts) and refined at Rung `2` into `Heap(NewLexEnv)` environment sites.

### Fallback Ladder, Summaries, Callback Gaps & Receiver Prototype Resolver
Each call site is classified once in strict precedence order:
1. **Direct-name user summary** (`TaintConfig::extra_summaries`, `SummaryRegistry::register`) —
   overrides platform framework summaries, preloaded builtins, and resolved function bodies;
   `exclusive` summaries kill the callee-body call edge while preserving caller operand facts on
   `call_to_return_flow` unless explicitly listed in `Summary::clears`.
2. **Resolved user body** — steps into non-external `FunctionData` bodies via normal
   IFDS call/return edges (concrete user code takes precedence over platform framework summaries,
   preloaded builtin summaries, and receiver heuristics; incomplete or mixed external/body call
   edges additionally retain conservative caller bypass and `native_identity` flows unless sealed
   by `ClosedDispatchIndex`).
3. **Direct-name platform framework & builtin summaries** (`TaintPlatformModel::lookup_framework_summary` /
   `TaintPlatformModel::framework_summaries` / `SummaryRegistry::with_platform` > `SummaryRegistry::with_builtins`) —
   applies platform SDK propagation rules ahead of preloaded ECMA-262 builtin rules when no user
   summary or concrete body overrides the site.
4. **Receiver prototype summary** — `PrototypeResolver` infers receiver families from
   `Alloc*` ops, literal constants, global-store provenance, builtin `GetIterator`,
   `new` builtin constructors, and `Promise`/`async` chains to apply
   `Family.prototype.method` **additively**.
5. **Named native keep** / **6. Unnamed unknown keep** — conservatively retains
   incoming taint and (when `native_identity` is enabled) propagates tainted operands
   to the call result while recording named misses in `RegistryStats::misses_named`.

Higher-order summaries (`Array.prototype.{forEach,map,filter}`, `String.prototype.replace`, `Promise.prototype.then`, and platform callback summaries) pre-scan resolved closure arguments into static `GapCallGraph` edges, wiring `GapEnter` endpoints into callback formals and `return_to_result` chains back to the caller's result. Uncaught `Op::Throw` exceptions propagate across arbitrarily deep unprotected call chains via `IfdsProblem::call_uncaught_exit_flow` (`UNCAUGHT_EXCEPTION_VALUE`) into enclosing `catch` handlers without blinding normal or summary return flows inside `catch` blocks.

### Alias Oracle Rungs (`0` / `1` / `2`) & Pluggable Platform Models
- **Rung 0** (`Rung0AliasOracle`): intraprocedural SSA def-chain allocation-site walk (the universal sound fallback floor).
- **Rung 1** (`Rung1AliasOracle`): memoized demand-driven backward `points_to` with balanced call-site context stacks plus one-pass `CallGraph::refine_with_points_to`.
- **Rung 2** (`Rung2AliasOracle`, default `alias_rung = 2`): adaptive whole-module `1-CFA` / `0-CFA` Andersen PTA (collapsing high-fan-in callees above `DEFAULT_CONTEXT_COLLAPSE_THRESHOLD` into shared `0-CFA` activations, starting directly in whole-module `0-CFA` at `>= 16,384` functions as `PtaExecutionStatus::Converged0CfaInitial`, or retrying whole-module `0-CFA` on step-budget saturation before degrading to Rung 1) with on-the-fly call-graph co-evolution, `ClosedDispatchIndex::build_with_reactive` refinement, `ReactiveModelIndex` cell/bridge/channel resolution, `NewLexEnv` capture disambiguation, and fresh summary-container call-site keying. `TaintProblem` pairs whole-module PTA with `S_corridor_safe` sink-corridor gating, iterative Tarjan Root-SCC `Zero` seeding, continuation-observer return pruning, and `TaintConfig::ifds_step_budget` telemetry (`ifds_steps`, `ifds_capped`).
- **Pluggable Platform Models & `CompositePlatform` (`TaintConfig::platform_model` + `lifecycle_harness`)**: `TaintPlatformModel` extends `erek_analysis::bridge::AnalysisPlatform`; `PreparedModule` invokes `prepare_module` automatically on owned modules (and clones-then-prepares borrowed modules only when `needs_prepare_module` returns `true`), builds `ModuleLinkTable::build_with_policy_chain` using `model.specifier_policy_chain()`, synthesizes steady-state component lifecycle harnesses (`__erek_lifecycle_harness__`) via `EntryPlan` when `lifecycle_harness` is enabled, caches `Arc<ReactiveModelIndex>` once across call-graph, PTA, closed-dispatch, and `TaintProblem`, and runs cold-path 16-domain `ReactiveTaintIndex` harvesting plus thin channel-wrapper specialization before IFDS tabulation. `CompositePlatform` + `compose_taint_configs` / `apply_taint_config` iteratively flatten nested composites, dynamically bind disjoint `ChannelDomain` slots via `ChannelRegistry`, share a single `StaticLexEnvIndex` across child models, expose `CompositePlatform::link_bridge_modules`, and wire cross-VM `BridgeSurface` `BRIDGE_INIT_FUNC` ordering, `SharedPreamble` offset shifting, wired vs. unwired event-listener fallback scrubbing, exported bridge module steady-state scheduling, and host `BridgeEventEmitSite` → listener `DeclareWatchInfo` + `gap_edges` edges with zero cross-model crate coupling.

## 3. Soundness & Determinism Invariants

- **Non-Exclusive Prototype Summaries**: Receiver prototype inference is a may-analysis;
  prototype-dispatched summaries always force `exclusive = false` so flows are strictly
  additive and never kill incoming taint or user callback edges.
- **Sound `Rung0` Floor on Budget Cuts**: Incomplete or depth-capped Rung 1/2 queries
  fall back to `Rung0` local def-chains without fabricating must-alias kills. Whole-module
  Rung-2 PTA delegates to `erek_analysis::dataflow::pta::try_analyze_adaptive_with_links`
  (`1-CFA` / initial whole-module `0-CFA` → `0-CFA` retry → Rung-1 fallback, surfaced on
  `TaintReport::pta_status` via `PtaExecutionStatus`) so `Outcome::completion` remains
  `Completion::Complete` under Rung-1 fallback, whereas `TaintConfig::ifds_step_budget`
  saturation reports `Completion::BudgetExceeded { steps }` (returning deterministic partial
  hits, so zero hits under `BudgetExceeded` is an inconclusive negative result rather than
  proof of absence of flows) and cooperative `CancelToken` cancellation returns
  `Err(ExecutionError::Cancelled)`.
- **Frame-ABI Discipline (`N66`)**: Call, callback-gap, `CallReturn`, `CallbackParam`, and
  `JsBridgeRegistrationSpec` proxy-bridge parameter binding honors implicit
  `[func][new.target][this]` / `[this]` / static `H = 0` slots
  (`erek_analysis::frame::frame_slots_of`) as well as `Dialect::StaticArkTS`
  `FrameSlots::NONE` (`!Modifiers::STATIC` implicit `params[0] == this` vs.
  `Modifiers::STATIC` `params[0] == arg0`) and bidirectional `DynamicEcma` <-> `StaticArkTS`
  cross-dialect edges, over-approximating to all callee parameter slots
  when a non-static `DynamicEcma` function carries an implicit ABI.
- **Deterministic Reports (`N20`)**: Summary counters, gap edge tables, channel postings, and
  family sets use ordered maps/sets (`BTreeMap`/`BTreeSet`) or dense index order, and
  `TaintReport::hits` are canonically ordered by `(call, position, fact, sink)` with
  deterministic witness-path BFS.

## 4. Quick Start

```rust,no_run
use erek_ir::Module;
use erek_taint::{PreparedModule, SinkSpec, SourceSpec, TaintConfig, run_taint_prepared};

let module = Module::new();
let config = TaintConfig {
    sources: vec![SourceSpec::GlobalLoad {
        name: "HOST_INPUT".to_owned(),
    }],
    sinks: vec![SinkSpec::Call {
        name: "sendNetwork".to_owned(),
    }],
    ..TaintConfig::default()
};

let prepared = PreparedModule::owned(module, &config);
let report = run_taint_prepared(&prepared, &config);
for hit in &report.hits {
    println!("{} ({}) at {:?}", hit.sink, hit.position, hit.loc);
}
```

## 5. Verification

```sh
# Workspace zero-Docker L1 gate (inside 32 GiB erek.slice)
./scripts/test-local.sh full

# Package formatting, lints, rustdoc link gate, and unit + integration tests
./scripts/run-capped.sh bash -c 'find erek-taint -name "*.rs" -print0 | xargs -0 rustfmt --check --edition 2024'
./scripts/run-capped.sh cargo clippy -p erek-taint --no-deps --all-targets -- -D warnings
./scripts/run-capped.sh env RUSTDOCFLAGS="-D warnings" cargo doc -p erek-taint --no-deps
./scripts/run-capped.sh cargo test -p erek-taint --locked
```
