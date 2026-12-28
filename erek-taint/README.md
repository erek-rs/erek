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
| [`platform`](src/platform.rs) | Cold-path platform extension traits (`TaintPlatformModel: AnalysisPlatform`, `PlatformNameRules`, `CallbackPayloadSlot`, `EmptyPlatformNameRules`), re-exported `PrepareCtx` / `PrepareStatus` / `ModuleFacts` / `ModuleShape`, zero-allocation framework summary hooks (`lookup_framework_summary`, `has_any_framework_summary`, `has_framework_callback_leaf`), dynamic `ChannelRegistry` binding (`bind_channels`) & nested flattening (`leaf_models`), cross-VM composition (`CompositePlatform`, `CompositePlatform::link_bridge_modules`, `CompositeNameRules`), and config mergers (`apply_taint_config`, `compose_taint_configs`, `JsBridgeRegistrationSpec`, `ReactiveTaintBuildCtx`, `ReactiveTaintViewCtx`). |
| [`reactive`](src/reactive.rs) | Zero-vtable pre-indexed reactive component, cell wrapper, lazy iterator, render/watch callback, and 16-domain cross-component channel tables (`ReactiveTaintIndex` + `ReactiveTaintIndex::merge`, `ChannelDomain`, `ChannelHandleInfo`, `LazyIterCreateInfo`, `LazyIterPopInfo`, `DeclareWatchInfo`, `RenderClosureInfo`, `ForEachUpdateInfo`, `ParamSyncCallInfo`, synthetic channel `Sym` encoders, and generic thin-wrapper constant-key specialization). |
| [`names`](src/names.rs) | Cycle-guarded, DAG-memoized callee-name resolution across dynamic (`TryGetGlobal`, `LoadProp`, ES / CommonJS / numeric-ID bundled `ModuleRecord`s, `ModuleLinkTable`, `GetModuleNamespace`, `export * as ns`, `Op::RequireModule`) and static (`Dialect::StaticArkTS` `Op::CallStatic`, `Op::CallVirt`, `Op::EtsCallByName`, `ClassRole::Global` / `ETSGLOBAL`, `Modifiers::NATIVE`, and `PlatformNameRules::static_callee_candidates`) call sites. |
| [`summary`](src/summary.rs) | Declarative `SummaryRule` + `ArityMatch` records and 3-tier `(Sym, Option<usize>)` summary registry (`user > platform framework > core JS & static stdlib builtins`) with `Endpoint::parse` validation, endpoint flows, clears, `is_alias`, `exclusive` call-edge kills, declarative `returns_primitive` and `json_stringify_like` flags, negative caching, and miss telemetry. |
| [`gap`](src/gap.rs) | Eager callback-gap propagator (`GapCallGraph`) materializing synthetic IFDS call edges into user closures, `DefineMethod` / `MethodRef` callbacks, and `Dialect::StaticArkTS` `NewObject` lambda `invoke` methods passed to higher-order builtins and modeled reactive callbacks. |
| [`prototype`](src/prototype.rs) | DAG-memoized receiver prototype-family resolver (`Array`, `Object`, `RegExp`, `Function`, `String`, `Number`, `Boolean`, `Iterator`, `Promise`) backed by `erek_analysis::builtins::builtin_ctor_family` and optional `PlatformNameRules` async-Promise rules. |
| [`oracle`](src/oracle.rs) | Uniform point-aware adapter (`Oracle`) over Alias Oracle Rungs `0`, `1`, and `2`, `ClosedDispatchOracle`, and `SingletonSiteClassifier` concrete-singleton gating. |
| [`problem/`](src/problem/mod.rs) | Cohesive `TaintProblem` subsystem: monomorphic reactive/channel/iterator transfers, `StrongKillIndex` + `ChannelObserverIndex` monotone global state-channel routing & prefix subsumption, lazy `FuncSparseIndex` & post-solve skipped-call reconciliation, multi-frame exception-unwind gating, `S_corridor_safe` sink-corridor & iterative Tarjan Root-SCC `Zero` seeding, reader/writer/escape cones, dynamic key sealing, 6-step fallback ladder, iterative Tarjan SCC cyclic Rung-2 store-chain widening, `ExplicitLexEnvIndex`, and backward SSA liveness. |
| [`driver/`](src/driver/mod.rs) | Pipeline driver (`PreparedModule::{owned, shared, borrowed, try_prepare_owned, try_prepare_shared, try_prepare_borrowed}`, `run_taint*`, `try_run_taint*` with cooperative `CancelToken`, `Outcome<TaintReport>`, `Completion`, `ExecutionError`, `PtaExecutionStatus`, and `ClosedDispatchStatus`), copy-on-first-write `PrepareCtx` -> `Arc<ModuleFacts>` preparation and `O(Δ)` tail `LifecycleHarness` synthesis, sink matching, and `path_replay.rs` factored `EdgeKey` witness-path reconstruction. |

### Access-Path Fact Model
Each `TaintFact` pairs a `FieldChain` (`Named(Sym)`, `AnyIndex`, `AnyDynamic`, plus synthetic `#private` and Rung-2 lexical slot symbols) with one of five bases:
- `Local(ValueId)` — function-local SSA value; rebased across `Mov`/`Phi`/calls/returns and strong-killed only on `Normal` edges when `v == object` overwrites an exact named property.
- `Heap(HeapKey)` — allocation-site-keyed heap state (`Unknown` or `Site { site, weak }`); monotone atoms route over `GlobalLane`, while `D5`-killable concrete singletons (`weak == false`) execute flow-sensitive strong kills on `Normal` edges.
- `Global(Sym)` — global property/lexical-record binding (`StoreGlobal*`, `TryGetGlobal`, `globalThis.<name>`, and synthetic context/storage channel symbols), always weak-updated.
- `ModuleVar(ClassId, u32)` — per-record ES module slot and canonicalized `Dialect::StaticArkTS` static class field slot bridged across `import`, `export`, `export *`, `GetModuleNamespace`, and `Op::RequireModule` via `ModuleLinkTable`.
- `LexVar(u32, u16)` — closure lexical slot `(scope_id, slot)` resolved across implicit and explicit SSA (`EnvBase::Value` + `Op::GetEnv`) lexical environments at Rungs `0`–`1` and refined at Rung `2` into `Heap(NewLexEnv)` sites.

### Fallback Ladder, Summaries, Callback Gaps & Receiver Prototype Resolver
Each call site is classified once in strict precedence order:
1. **Direct-name user summary** (`TaintConfig::extra_summaries`, `SummaryRegistry::register`) — overrides framework rules, builtins, and resolved bodies (`exclusive` rules kill the callee-body call edge while preserving non-cleared caller operand facts).
2. **Resolved user body** — steps into non-external `FunctionData` bodies via IFDS call/return edges ahead of framework/builtin summaries (incomplete edges retain conservative caller bypass unless sealed by `ClosedDispatchIndex`).
3. **Direct-name platform framework & builtin summaries** (`TaintPlatformModel::lookup_framework_summary` / `framework_summaries` > core ECMAScript builtins).
4. **Receiver prototype summary** — `PrototypeResolver` infers receiver families (`Alloc*`, literals, global-store provenance, `GetIterator`, `new`, `Promise`/`async`) to apply `Family.prototype.method` **additively**.
5. **Named native keep** / **6. Unnamed unknown keep** — retains incoming taint, applies optional `native_identity` operand-to-return propagation, and logs named misses in `RegistryStats::misses_named`.

Higher-order summaries materialize static `GapCallGraph` edges into resolved user closures/lambdas, and uncaught `Op::Throw` exceptions unwind across unprotected call chains via `IfdsProblem::call_uncaught_exit_flow` (`UNCAUGHT_EXCEPTION_VALUE`).

### Alias Oracle Rungs (`0` / `1` / `2`) & Pluggable Platform Models
- **Rung 0** (`Rung0AliasOracle`): intraprocedural SSA def-chain allocation-site walk (the universal sound fallback floor).
- **Rung 1** (`Rung1AliasOracle`): memoized demand-driven backward `points_to` with balanced call-site context stacks plus one-pass `CallGraph::refine_with_points_to`.
- **Rung 2** (`Rung2AliasOracle`, default `alias_rung = 2`): adaptive whole-module `1-CFA` / `0-CFA` Andersen PTA (collapsing high-fan-in callees above `DEFAULT_CONTEXT_COLLAPSE_THRESHOLD`, starting directly in whole-module `0-CFA` at `>= 16,384` functions as `PtaExecutionStatus::Converged0CfaInitial`, or retrying whole-module `0-CFA` on step-budget saturation before degrading to Rung 1) with on-the-fly call-graph co-evolution, `ClosedDispatchIndex::try_build_with_facts` refinement, `ReactiveModelIndex` cell/bridge/channel resolution, `NewLexEnv` capture disambiguation, and shared `Arc<ModuleFacts>` reuse across PTA retries and `TaintProblem`.
- **Pluggable Platform Models & `CompositePlatform` (`TaintConfig::platform_model` + `lifecycle_harness`)**: `TaintPlatformModel` extends `erek_analysis::bridge::AnalysisPlatform`; `PreparedModule` (`owned`, `shared`, `borrowed`) runs copy-on-first-write `prepare_module_cow(&mut cow, &mut ctx)`, synthesizes steady-state component lifecycle harnesses (`__erek_lifecycle_harness__`) via `plan_entry_with_ctx` + `PrepareCtx::extend_tail_appended`, freezes `Arc<ModuleFacts>` (retaining `ModuleLinkTable`, `StaticLexEnvIndex`, `CoroutineIndex`, `ModuleUses`, `ReactiveModelIndex`, and reusable `platform_ext` scans) once across PTA, closed-dispatch, and `TaintProblem` (`ReactiveTaintBuildCtx::facts` / `ReactiveTaintViewCtx::facts()`), and builds the 16-domain `ReactiveTaintIndex` before IFDS tabulation. `CompositePlatform` flattens nested models, binds disjoint `ChannelDomain` slots via `ChannelRegistry`, shares `PrepareCtx` indexes across child models, and wires cross-VM `BridgeSurface` modules and events.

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
