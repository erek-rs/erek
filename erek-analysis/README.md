# erek-analysis — Engine-Neutral Static Analysis Infrastructure on `erek-ir`

Format- and framework-independent control-flow, ECMA-262 built-in semantics,
call-graph, cross-module linkage, declarative component lifecycle synthesis, and
interprocedural dataflow / pointer-analysis infrastructure for `erek`.

## 1. Purpose & Layering Contract

`erek-analysis` operates exclusively on the SSA intermediate representation
(`erek_ir::Module`). Its `Cargo.toml` `[dependencies]` table contains
**`erek-ir`, `hashbrown`, and `thiserror` only** — never `erek-abc`,
`erek-abc-ir`, `erek-hbc`, `erek-hbc-ir`, `erek-opt`, or framework-specific
model crates.

Container and lifter crates (`erek-abc`, `erek-abc-ir`) appear solely under
`[dev-dependencies]` so integration tests can decode and lift real `.abc`
fixtures end-to-end. Framework-specific SDK/component harvesters implement the
coarse-phase [`AnalysisPlatform`] adapter and populate declarative policy and
pre-indexed model structs (`module_link::SpecifierPolicy`,
`module_link::SpecifierPolicyChain`, `lifecycle::EntryPlan`,
`callgraph::ReactiveModelIndex`, `bridge::BridgeSurface`) with **zero `dyn Trait`
vtable dispatch** on hot solver paths; taint-specific fact lattices and
source/sink presets live in `erek-taint`, and JS/TS AST recovery lives in
`erek-decompile`.

## 2. Module & Precision-Ladder Architecture

| Module | Responsibility |
|---|---|
| `execution` | Cooperative `CancelToken`, partial/full `Completion` and `Outcome<T>` envelopes, and `ExecutionError` (`Cancelled`, `ResourceLimit`). |
| `builtins` | Canonical ECMA-262 built-in facts (`ProtoFamily`, `builtin_ctor_family`, `ArrayProtoMethodKind`, `classify_array_proto_method`, `FunctionProtoInvokeKind`, `classify_function_proto_method`, `is_object_proto_builtin_prop`, `is_primitive_return_ecma_builtin`, `is_pure_callback_gap_ecma_builtin`, `is_container_extract_ecma_builtin`, `is_console_telemetry_builtin`). |
| `control` | Normal (`normal_succs`, `NormalSuccs`, `block_succs`, `inst_succs`, including multi-way `Op::Switch`), exception-augmented (`augmented_succs`, `augmented_succs_with_map`, `augmented_succs_throwing`, `block_may_throw`), iterative reverse post-order (`compute_rpo`, `compute_rpo_with`), BFS reachability (`reachable_blocks`, `reachable_from`), iterative Semi-NCA `Dominators` and `PostDominators`, and natural-loop detection (`back_edges`, `back_edges_in_blocks`, `natural_loop`) delegated directly to `erek_ir::{cfg, dom, graph}`, plus linear-time coroutine/async resumption & polarity-verified synthetic-rethrow indexing (`CoroutineIndex`, `ResumeSiteInfo`). |
| `frame` | Frontend-neutral frame-ABI query (`frame_slots_of`) over `FunctionData::{dialect, frame_abi}` (`FrameAbi`, `FrameSlots`): uses canonical `StaticArkTS` (`H = 0` static / `H = 1` instance) frames on `Dialect::StaticArkTS`, honors `FrameAbi::explicit` (multi-slot `[func][new.target][this]` and single-receiver `THIS_ONLY`) plus `Modifiers::STATIC` on `Dialect::DynamicEcma`, and returns `None` for unannotated non-static `DynamicEcma` callees (`N66`, `#107`). |
| `dataflow::usedef` | Per-function `UseDefChains` (plain operand uses and edge-carrying SSA `Phi` uses, delegated directly to `erek_ir::usedef`). |
| `dataflow::ifds` | Binary-lattice Reps–Horwitz–Sagiv IFDS tabulation solver (`ifds/{mod,solver,factored,summaries,sparse,global_lane}`: `IfdsProblem`, `IfdsSolver`, `try_solve`, `IfdsResult`, `RawPathEdge`, `PathEdgeRef`, `FactId`, `FlowOut`, `FlowSink`, `GlobalOrigin`) over normal/exceptional/`Op::Switch` CFGs and `Op::Call` / `Op::RequireModule` call sites, with cooperative `CancelToken` polling, checked `u32` / `try_reserve` resource limits, factored `(InstId, FactId)` one-time vertex transfer expansion, per-function local `AnchorId` bijection (`FuncAnchorTable`), sparse `FactoredGraph` `v_delta` slab, factored `ExitVId` exit summaries, `(call_site, callee)` `CallSiteId` batched `O(K + M)` return joins, three-tier `HybridBitSet` (`Inline` / `Spilled` / `Dense`) anchor propagation (`#99`), two-phase balanced-first / unbalanced-second tabulation, `O(1)` CTR-subsumed identity exit fast-path, intraprocedural sparse next-relevant tabulation, opt-in monotone global state-channel routing, separated `VId` vs `UncVId` domains (`D6`), and zero-copy `FlowSink::pass_through()`. |
| `dataflow::heap` | Rung-0 allocation-site keying (`HeapRef`, inline-4/`Arc` `AllocSiteSet`, inline-5/`Arc` `FieldChain`, `UpdateKind`, `AliasOracle<F>`, `Rung0AliasOracle` / `with_links_and_graph`) and `O(1)` concrete-runtime-singleton classification (`SingletonSiteClassifier`, `is_concrete_singleton_site`, `update_kind_for` — `D5`, gating strong updates on `FuncRole` singleton-init roots and Tarjan-SCC loop-free blocks). |
| `dataflow::alias` | Rung-1 demand-driven backward alias queries (`Rung1AliasOracle` / `with_links` / `with_links_and_max_depth`, `QueryAnswer`, `AliasEngineStats`) with balanced-parentheses CFL-reachability, context-isolated cross-module `ModuleHop` transitions, bounds-checked arena queries, and concrete-singleton strong-update gating. |
| `dataflow::lex_env` | Whole-module exception-edge-aware static lexical-environment scope-chain index (`StaticLexEnvIndex`) covering implicit `EnvBase::Current` stacks (`NewLexEnv` / `NewLexEnvWithName` / `PopLexEnv`) as well as explicit SSA `EnvBase::Value(ValueId)` chains and `Op::GetEnv` hops across closure captures (`#97`, `#107`). |
| `dataflow::callable` | Canonical IR value/property/frame helpers (`definitely_not_callable`, `const_string_sym`, `classify_dyn_prop_key`, `call_base_value`, `ParamBinding`, `param_binding`, `FuncBitSet`) shared across closed-dispatch and taint analyses (`#97`). |
| `dataflow::const_strings` | Engine-neutral whole-module constant-string & pure-primitive SSA carrier resolver (`ConstStringAnalysis`, `Placement`, `AccessorKey`, `AccessorPair`, `is_definitely_pure_primitive_val`, `is_nullish_val`, `peel_movs_and_hole_checks`) across `Const::String`, immutable `ObjectLiteral` / class static fields, ESM `StoreModuleVar` / `LoadModuleVar` / `GetModuleNamespace` / dynamic-import carriers, post-dominating module-init CFG paths, and `StaticLexEnvIndex` slots. |
| `dataflow::pta` | Rung-2 whole-module and resumable demand-driven `k=1` context-sensitive subset pointer analysis (`analyze`, `try_analyze`, `analyze_with_links_and_roots`, `try_analyze_with_links_and_roots`, `AdaptivePtaStage`, `analyze_adaptive_with_links`, `try_analyze_adaptive_with_links`, `PtaSession`, `PtaConfig`, `PtaOutcome`, `PtaParts`, dense `PtrId`/`ObjId` + three-tier `HybridBitSet` word-level delta worklist core, adaptive `1-CFA -> 0-CFA` `PackedCtx::COLLAPSED` collapsing, per-`ObjLoc` receiver-class `FilterThis`, slot-preserving `CopyDataProps` / `Object.assign` / correlated `dst[k] = src[k]`, external `super(...)` constructor return, `Op::RequireModule` activation, zero-vtable `ReactiveModelIndex` cell/bridge/context-channel & thresholded `ChannelDomain(u8)` (`0..16`) / `ChannelCanaryPolicy` modeling, `env` lexical-environment pre-pass (`EnvAnswer`), sparse `Rung2Tables`, & `Rung2AliasOracle`). |
| `callgraph` | `CallGraph::build` / `build_with_links` / `build_with_reactive` (`callgraph/{mod,class_hierarchy,closed_init,reactive,closed_dispatch}`) backward callee-value resolution across `Mov` / `Phi` / `LoadConst(MethodRef)` / `AllocClosure` / `DefineFunc` / `DefineClass` plus synchronous `Op::RequireModule` (`ModuleRecord::entry_func`), static + dynamic `extends` `ClassHierarchyIndex` virtual/override (`Op::CallStatic`, `Op::CallVirt`, `Op::EtsCallByName`) & prototype accessor resolution, linear-time positive closed class-initialization & single-use `Object.defineProperty` descriptor classifiers (`ClosedClassInitFacts`, `ClosedDefinePropertyDescs`), pre-indexed `ReactiveModelIndex` (`ViewLifecycleEntry`, `LifecycleMethod`, `RecognizedReactiveGetter`, `ReactiveModelIndex::from_es_accessors`, `ReactiveModelIndex::merge`, dynamic 16-slot `ChannelDomain(u8)` & `ChannelRegistry`), `ClosedDispatchIndex` (`build_default` / `build_with_reactive` / `build_with_facts` / `try_build_with_facts`) + `CallGraph::refine_with_closed_dispatch` (`#97`), `CallGraph::refine_with_points_to` / `try_refine_with_points_to` (Rung 1), co-evolved PTA assembly (Rung 2), and explicit `CallTargets::UnknownCallees` retention. |
| `module_link` | `SpecifierPolicy`, `NormalizedBundleParts`, composable `SpecifierPolicyChain`, `ModuleLinkTable`, `merge_ir_modules` / `merge_ir_modules_owned`, and sentinel-checked `try_merge_ir_modules_with_origins` (`MergedIrModules`, `ModuleOriginMap`, `ClassOrigin`, `FuncOrigin`, `InstOrigin`): cross-record `ModuleRecord` linkage, ES `import` / `export` (`Local`, `Indirect`, Tarjan-SCC memoized cyclic `Star` with monotone `unresolved_external`), constant string/integer `Op::RequireModule` specifier resolution, POSIX/dot relative specifier resolution, bundled JSON asset imports, `ClassRole`/`FuncRole`-aware merging, compact `O(M)` bidirectional pre-merge ID provenance, and topological module-init ordering. |
| `lifecycle` | Declarative steady-state component lifecycle harness synthesis (`EntryPlan`, `LifecycleHarnessConfig`, `SharedPreambleInit`, `LifecycleArgSpec`, `ContextPropSpec`, `LifecycleHookCall`, `LifecycleComponentSpec`, `LifecycleHarness`, `plan_module_init_entries`): two-phase zero-clone in-place harness synthesis stamping `FuncRole::SyntheticHarness` with creation, balanced `while (*)` steady-state callback dispatch, and teardown phases (`#109`). |
| `bridge` | Engine-neutral cross-VM module/event bridge protocol, incremental `PrepareCtx` / frozen `Arc<ModuleFacts>` (`ModuleShape`, `PrepareStatus`) whole-module fact caching, and coarse-phase platform trait (`AnalysisPlatform`, `BridgeSurface`, `BridgeModuleExport`, `BridgeModuleImportSite`, `BridgeEventPayload`, `BridgeEventEmitSite`, `BridgeEventListenerSite`, `BridgeHostContextSpec`, `BridgeLinkReport`, `wire_bridge_surfaces`, `link_bridge_modules`, `const_u32_of`, `find_synthesized_array_elem_load`): synthesizes `__erek_bridge_init__` single/polymorphic method trampolines, rewrites cross-VM module imports in-place, and wires cross-VM event emitters and listeners over unified `erek_ir::Module` graphs (`#125`). |

### Heap & Call-Graph Precision Ladder

| Rung | Engine | Scope & Mechanism |
|---|---|---|
| **Rung 0** | `dataflow::heap::Rung0AliasOracle` | Intraprocedural SSA def-chain walk to keyed `AllocObject` / `AllocArray` / `AllocClosure` / `AllocRegExp` instructions, `k`-bounded field access paths (`FieldChain`), and single-site non-`Phi` strong updates. |
| **Rung 0.5** | `callgraph::{ReactiveModelIndex, ClosedDispatchIndex}` | Linear-time class/prototype hierarchy, monomorphic `ReactiveModelIndex` (`from_es_accessors` or pre-populated by a platform model), and whole-module `ClosedDispatchIndex` with post-deflation fixed-point verification (`CallGraph::refine_with_closed_dispatch`). |
| **Rung 1** | `dataflow::alias::Rung1AliasOracle` | Memoized demand-driven backward `points_to(base, at)` queries using balanced-parentheses CFL-reachability (call results push call sites; parameters pop via `frame_slots_of`), plus one-pass `CallGraph::try_refine_with_points_to` callback bridging. |
| **Rung 2** | `dataflow::pta::{Rung2AliasOracle, PtaSession, AdaptivePtaStage}` | Whole-module and root-sliced Andersen-style `k=1` / `0-CFA` context-sensitive subset PTA keyed by `(alloc InstId, Option<call InstId>)`, per-object `Named` / `Index` / `Dynamic` / `ReactiveCellVal` field buckets, two-half delta worklist propagation, on-the-fly `CallGraph` co-evolution, `NewLexEnv` capture-stack reconstruction (`lex_env_at`), and canonical job-local `try_analyze_adaptive_with_links` fallback. |

## 3. Core Soundness, Determinism & Stack-Safety Invariants

- **Zero Input-Depth Native Recursion**: Every graph, tree, SSA def-chain,
  literal, type, and module-export traversal (`Dominators`, `Rung0`/`Rung1`/`Rung2` resolvers,
  `CallGraph::build`, `ModuleLinkTable`, `lifecycle::EntryPlan`) executes on
  explicit heap stacks or flat worklists, guaranteeing bounded native
  call-stack usage on deeply nested inputs (verified on `256 KiB` threads).
- **Byte-Identical Determinism (`N20`)**: Worklists and iterated sets use
  deterministic ordering (`BTreeMap` / `BTreeSet`, dense `BlockId`-sorted
  `BitSet`s, RPO slices, or insertion-ordered compact sets); hash tables are
  lookup-only and never iterated to produce output.
- **Zero-Vtable Hot-Path Policies**: `Pta`, `ClosedDispatchIndex`,
  `ReactiveModelIndex`, `EntryPlan`, `SpecifierPolicy`, and `SpecifierPolicyChain`
  contain `0` `dyn Trait` objects — keeping hot propagation loops 100% monomorphic
  over dense indices and plain function pointers while [`AnalysisPlatform`] runs
  solely at coarse module-preparation, linking, and surface-extraction boundaries.
- **Frame-ABI Discipline (`N66` / `N67` / `#107`)**: Interprocedural parameter
  binding reads `FunctionData::{dialect, frame_abi}` directly (`frame_slots_of`),
  supporting `StaticArkTS`, multi-slot `[func][new.target][this]` (`0xF`), and
  single-receiver `[this]` (`THIS_ONLY`) conventions uniformly while falling back
  to conservative all-argument propagation when a non-static `DynamicEcma`
  function carries an implicit (`explicit == false`) ABI.
- **Monotonic Precision-Ladder Soundness**: Climbing from Rung 0 to Rung 1 or
  Rung 2 refines `AllocSiteSet` keys without changing fact representations.
  Whenever an answer encounters opaque operations, `Obj::Unknown`, unbalanced
  caller fan-out, `max_depth`, or `step_budget` (combined lexical-capture and
  propagated delta-fact budget), `site_info_at` degrades cleanly to the sound
  Rung-0 local def-chain floor — never silently dropping flows or fabricating
  must-alias proofs.

## 4. Quick Start

```rust,no_run
use erek_analysis::callgraph::CallGraph;
use erek_analysis::control::Dominators;
use erek_analysis::dataflow::pta::{PtaConfig, PtaParts, Rung2AliasOracle, analyze};
use erek_ir::{FuncId, InstId, Module, ValueId};

fn inspect_module(module: &Module, func: FuncId, ptr: ValueId, at: InstId) {
    let dom = Dominators::normal(module, func);
    assert!(!dom.rpo().is_empty());

    let base_cg = CallGraph::build(module);
    let PtaParts {
        graph: cg,
        tables,
        stats,
    } = analyze(module, &base_cg, &PtaConfig::default()).into_parts();
    let oracle = Rung2AliasOracle::new(module, tables, stats);
    let site_info = oracle.site_info_at(ptr, at);
    let _ = (cg.site_count(), site_info.is_single_precise());
}
```

## 5. Verification

```bash
# Workspace zero-Docker local gate (inside 32 GiB erek.slice)
./scripts/test-local.sh full

# Package unit + crafted integration suites, lints, and rustdoc link gate
./scripts/run-capped.sh cargo test -p erek-analysis
./scripts/run-capped.sh cargo clippy -p erek-analysis --all-targets -- -D warnings
RUSTDOCFLAGS="-D warnings" ./scripts/run-capped.sh cargo doc -p erek-analysis --no-deps
```
