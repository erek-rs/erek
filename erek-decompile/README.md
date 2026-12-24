# erek-decompile

Format-independent SSA IR → JavaScript / TypeScript / Static ArkTS 1.2 decompiler.

## Purpose, Layering & Pipeline Contract

`erek-decompile` consumes a lifted `erek_ir::Module` and emits readable, semantics-preserving JS/TS/ArkTS source code, with optional multi-module directory splitting (`--split-modules`), zero-mutation `erek_ir::SymbolOverlay` symbolication, three-way `SourceAnchor` provenance + UTF-16 `LineColIndex`, and snapshot-reusable `PreparedDecompile` on-demand rendering.

- **Strict crate-graph boundary**: the library depends **strictly** on `erek-ir` as its sole internal workspace dependency (`0` dependency on `erek-analysis`, plus `rayon` for deterministic parallel per-function preparation). It never depends on `erek-analysis`, container or ISA crates (`erek-abc`, `erek-hbc`, `erek-pkg`), nor on `erek-abc-ir`, `erek-hbc-ir`, or `erek-opt`.
- **Pipeline contract**: **never run `erek-opt::inline` before decompilation**. Function inlining erases source call boundaries — the primary structural unit readers rely on — and expression recovery expects pre-inlined SSA definitions and per-function `FunctionData::dialect` / `FunctionData::frame_abi` (`FrameAbi::DYNAMIC_DEFAULT` `[func][new.target][this]`, `FrameAbi::HERMES_DEFAULT` `[this]`, and `Dialect::StaticArkTS` typed frames).

## Three-Stage Pipeline & Presentation Modes

### Stage A — Expression Recovery (`src/recover/`)

- **Def-use expression building (`src/recover/mod.rs`, `src/recover/ops.rs`, `src/expr/`)**: folds single-use SSA definitions into expression trees across block-local instructions using $O(1)$ prefix-sum barrier checks plus fixed-point effect-commutativity and left-to-right JS evaluation-order validation (`D11`, `lhs OP rhs` on `Op::BinaryOp` / `Op::Compare`, `Op::RequireModule` → `require(...)`), refusing to inline coercing or effectful ops onto conditional or exceptional `PhiAssign` edges, prunes `SplitValueDom`-dominated redundant `Op::EtsNullCheck` guards and non-null covariant `Op::CheckCast` upcasts via `erek_ir::query::DominatedStaticCasts` and `erek_ir::ty::StaticTypeIndex`, and recovers all 28 typed `Dialect::StaticArkTS` ops (including paired 3-way comparisons, `NewObject` + `<ctor>` → `new ClassName(...)` / `super(...)` / `this(...)`, typed casts, non-null `!`, `%%get-*` / `%%set-*` / `%%property-*` conventions, functional `$_invoke` / `invoke*` calls, and `EtsAsyncOp` stackless coroutines) with zero fallback comments.
- **Per-function `FrameAbi` & out-of-SSA parallel-copy scheduling (`src/recover/mod.rs`, `src/recover/phi.rs`)**: decodes parameter frames directly from `FunctionData::frame_abi` / `FrameSlots::of(module, func)` (`DYNAMIC_DEFAULT`, `HERMES_DEFAULT`, explicit call-type masks, and `StaticArkTS`), deduplicates shared catch handler bindings, and schedules `(pred, to, exceptional)` `Op::Phi` parallel copies via a single shared topological / cycle-breaking solver.
- **Literal & template fidelity (`src/consts.rs`, `src/recover/ops.rs`)**: renders shortest round-trip `f64` literals, MUTF-8 / lone-surrogate UTF-16 strings, RegExp flags, and raw + cooked `GetTemplateObject` pairs.
- **Evidence-only naming & SSA lexical environments (`src/names.rs`, `src/legalize.rs`)**: resolves module-var slots from `ModuleRecord`s (`Module::class_es_module`), TDZ guards, and stored definitions (`DecompileIndex`), honors `ClassRole` (`Global`, `Metadata`) and `FuncRole` (`ModuleInit`), tracks SSA lexical environments across `EnvBase::{Current, Value}` and `Op::GetEnv` chains (`NameScopes`), disambiguates hopped-parent / sibling `EnvBase::Value` frames so nested closures never shadow inherited slots, propagates seeded parent lexical environments and enclosing `#private` names, and legalizes every emitted identifier.

### Stage B — Structuring & Desugaring (`src/structure/`, `src/folds/`, `src/classfold.rs`)

- **Region structuring (`src/structure/regions/`, `src/structure/xarm.rs`)**: owns the CFG region structurer (`structure_regions`, `structure_subgraph`), supporting first-class multi-way `Op::Switch` (`RegionNode::Switch` → `SNode::Switch` with shared multi-`case` targets, `default:`, cross-switch-arm terminal tail duplication, post-switch merges, and labeled loop breaks), single-pass iterative Tarjan SCC over `G \ back_edges` for irreducible-core discovery, $O(|U| + \sum |L_j|)$ natural-loop nesting, `TryPlan` forest projection (`RegionTree::try_plan_forest`), and **Ramsey (*ICFP* 2022) complete forward labeled-block merges** (`L$M: { … break L$M; }`) so unfolded cross-arm jumps and forward sequence skips never drop control-flow edges (`D4`).
- **Laminar `TryRegion` projection, cut-try hoisting & irreducible dispatch (`src/structure/try_project.rs`, `src/structure/try_cut.rs`, `src/structure/control.rs`)**: wraps protected regions, absorbs pure unprotected `Return` islands across non-contiguous `TryRegion` spans, de-absorbs shared handler continuations, flushes exceptional-edge phis prior to throwing or fallback statements, hoists unprotected joins out of cut `If` / `Seq` / `do..while` loop constructs, and preserves `TryRegion` routing, edge-partitioned `CondBranch` phis, and labeled `D$k` `continue` / `break` inside irreducible state-machine fallbacks.
- **State-machine & iterator folds (`src/folds/machines/`, `src/folds/loops.rs`, `src/folds/for_await.rs`)**: reverses `es2abc`, Hermes Legacy (`v84`–`v96` `CreateGenerator` + `GetResumeMode` + `[Symbol.iterator]` `yield*` + generator `try/finally` in `hbc_legacy_gen.rs`), and Hermes V1 (`__erek_hbc_create_generator` / `__erek_hbc_spawn_async` in `hbc_v1_coro.rs`) state machines back into `function*` (`yield`), `async` / `async (...) =>` (`await`), `async function*`, `yield*`, `for await..of`, `for..of`, and `for..in`, elides `Op::ThrowIfNotObject` when folded into `for..of` / `for await..of` / `yield*` while preserving a runtime `TypeError` guard when unfolded, and emits executable JS fallbacks for unfolded `GetPropIterator` / `NextPropName` and non-sequential coroutine CFGs.
- **Literals, short-circuit diamonds, scopes & classes (`src/folds/literals.rs`, `src/folds/short_circuit.rs`, `src/folds/calls_and_this.rs`, `src/folds/control.rs`, `src/folds/scope.rs`, `src/classfold.rs`, `src/ts_enum.rs`, `src/decorators.rs`, `src/static_folds.rs`)**: reconstructs object/array/spread/accessor literals (overwriting pure placeholder own-property slots in place and preserving `enumerable: true` on `DefineGetterSetterByValue`), guarded object rest destructuring and multi-field object destructuring (`Leaf::ObjDestructure`), 2-arm phi diamonds into `??` / `?.` / `&&` / `||` / `?:` (`Expr::Logical`, `Expr::OptionalChain`, `Expr::Conditional`), `.call`/`.bind` method syntax and lexical-`this` arrow closures, strict-equality (`===`) `switch` cascades, alpha-equivalent `finally` blocks, balanced `{ let … }` lexical scope blocks (`SNode::Block`), late-TDZ declarations, `...rest` parameters, ES/TS classes with private-field initializers, TypeScript `enum` IIFE recovery (`opts.ts || opts.has_sugar_extension()`), TypeScript `@Decorator` recovery (`opts.ts`), and isolated `Dialect::StaticArkTS` folds (`ets2panda` all-or-nothing closure-carrier classes → inline typed `(x: T): R => { … }` arrows backed by `erek_ir::ty::StaticTypeIndex` subtyping / invariant rest-array packing and `erek_ir::query::verify_static_erasure_bridge` interface-shadow verification, `ets.async.*` stackless coroutines → `async`/`await`, and `[e0, …]` array literals).

### Stage C — Emission, Splitting & Extension Hooks (`src/emit/`, `src/split.rs`, `src/sugar.rs`)

- **Precedence-exact JS/TS & typed ArkTS 1.2 printing (`src/emit/`, `src/emit/static_arkts.rs`)**: emits module imports/exports in exact `[[RequestedModules]]` evaluation order, quoted ES2022 `ModuleExportName`s, statement-parenthesized `function` / `async function` / `class` / `{` expressions, ECMA-262 `CoalesceExpression` (`??` vs `&&`/`||`) and short-circuit `OptionalChain` parenthesization (`(a?.b).c`, `new (a?.b)()`), per-call function-top `let` declarations for unwritten own `NewLexEnv` slots captured by child closures, `!!x` boolean coercions (peeled in pure boolean conditions), classes, closures, optional TypeScript signature annotations, `enum` declarations, `@Decorator` attachments (`EmitOptions::ts` / `--ts`), and—when `module.dialect == Dialect::StaticArkTS`—typed ArkTS 1.2 declarations (`import` headers, `@Anno(...)`, `interface`, `class` with `<cctor>` / `<ctor>` field-initializer hoisting & `static { … }`, `get`/`set` accessors, per-handler typed `catch (e: ErrorType)`, and `*ETSGLOBAL;` top-level declarations), preparing functions in bounded parallel batches (`65,536` deduplicated transitive instructions / `512` functions) across both buffered (`decompile_module`) and streaming (`decompile_module_to_writer`) entry points.
- **Multi-module bundle split (`src/split.rs`, `src/split_records.rs`, `--split-modules`)**: partitions owning record classes (`ClassRole::ModuleRecord` / `ModuleRecord` entry functions) into safe POSIX relative paths without cross-record AST bleed or duplicate bootstrap closure inlining, groups `Dialect::StaticArkTS` classes by JVM package prefix into `<pkg>.ets` files with relative cross-package `import` headers, isolates per-record ES module slots, rewrites intra-bundle `require(...)` (`Op::RequireModule`) numeric/string specifiers into relative POSIX paths, extracts `jsonFileContent` `.json` assets, normalizes descriptors via pluggable `SplitPathPolicy` (`SplitPathPolicy::STANDARD` by default), and chunks oversized records under the same deduplicated instruction-weight budget across both buffered (`decompile_module_split`) and streaming (`decompile_module_split_each`) APIs.
- **Pluggable component syntax-sugar (`src/sugar.rs`, `DecompileExtension`)**: exposes `DecompileExtension` (including `suppress_static_class` and `try_emit_static_class`), `Emitter` component-cache / AST printing hooks (`insert_sugar_component`, `peek_prepared`, `func_nodes`, `emit_node`, `emit_leaf`, `emit_stmt`, `emit_class_method`, `format_static_ty`, `format_static_class_ty`, `emit_static_method_body`, `estr`, `render_lit_js`), `extract_ts_decorators` (`ClassDecoratorPlan`, `ClassDecorators`, `DecoratedMemberKey`), and Stage-A/B walker helpers so downstream framework model crates (under `feature = "decompile"`) can reconstruct framework-specific component sugar with zero mutual call cycles and zero AST duplication.

## Module Map

| Path | Role |
|---|---|
| `src/expr/`, `src/consts.rs`, `src/fitness.rs` | Internal expression AST (`mod.rs`), iterative `Drop`/`Clone`/`Debug`/`PartialEq`/`Eq` (`traits.rs`), literal/MUTF-8 rendering, and per-op fitness / elision classification |
| `src/recover/`, `src/names.rs`, `src/legalize.rs`, `src/dump.rs` | Stage A def-use recovery (`mod.rs`), iterative op/literal builders (`ops.rs`), parallel-phi scheduler (`phi.rs`), naming index, identifier legalizer, and deterministic dumps |
| `src/structure/regions/`, `src/structure/{mod,ast,frame,control,xarm,try_project,try_cut}.rs` | Stage B Tarjan-SCC region tree builder (`regions/`), `SNode` AST (`ast.rs`), coverage frames (`frame.rs`), sequence/loop/irreducible structuring (`control.rs`), cross-arm & Ramsey merges (`xarm.rs`), de-absorbed `TryPlan` towers (`try_project.rs`), cut-try / loop-cut projection (`try_cut.rs`), and `StructTask` driver (`mod.rs`) |
| `src/folds/`, `src/classfold.rs`, `src/ts_enum.rs`, `src/decorators.rs`, `src/static_folds.rs` | Stage B state-machine (`machines/`), iterator-loop (`loops.rs`, `for_await.rs`), short-circuit / optional-chain (`short_circuit.rs`), method-call / lexical-`this` (`calls_and_this.rs`), strict-`switch` / `finally` (`control.rs`), literal/destructure (`literals.rs`), lexical-block (`scope.rs`), class-field, TypeScript `enum`, `@Decorator`, and `Dialect::StaticArkTS` closure-class / coroutine / array-literal folds |
| `src/emit/`, `src/split.rs`, `src/split_records.rs`, `src/sugar.rs` | Stage C module/batch driver (`emit/mod.rs`), `PrintTask` statement/decl/expr printers (`emit/{stmt,decl,expr}.rs`), typed ArkTS 1.2 printer (`emit/static_arkts.rs`), `SplitPathPolicy`-driven multi-module & `.ets` package splitter (`split.rs`, `split_records.rs`), and public `DecompileExtension` / `Emitter` sugar authoring facade (`sugar.rs`) |

## Fallback-Honesty & Engineering Invariants

Core invariants:

1. **Loud fallbacks, never silent omission**: unrecovered ops and unfolded state-machine residuals render as explicit `Expr::Fallback` / `Stmt::Fallback` comments naming the op and source location, counted in `DecompileStats::fallback_comments`. The nine fitness-class-`H` ops (`IteratorReturn`, `IteratorThrow`, `DefineSendableClass`, `ResumeGenerator`, `GetResumeMode`, `AsyncResolve`, `AsyncReject`, `AsyncGeneratorResolve`, `AsyncGeneratorReject`) and `ThrowDeleteSuperProperty` are never silently dropped; intentional `Throw*` / `AsyncFunctionEnter` guard elisions record `Stmt::Elided` markers (`DecompileStats::elided_comments`).
2. **Absolute zero recursion (`AGENTS.md` §3.1)**: zero direct call-stack recursion, zero mutual function-call cycles, and zero compiler-derived recursive traits (`Drop`, `Clone`, `PartialEq`, `Eq`, `PartialOrd`, `Ord`, `Hash`, `Debug`) on any recursive AST or region type (`Expr`, `OptionalStep`, `Lit`, `ObjEntry`, `ObjKey`, `ArrayElem`, `SNode`, `CatchClause`, `SwitchCase`, `CutSplit`, `ArmCut`, `TryPlan`). Enforced statically by `tests/zero_recursion_gate.rs` and verified dynamically on `256 KiB` thread stacks over `5,000`-depth trees.
3. **Byte-for-byte determinism (`N20`)**: ordered maps/sets (`BTreeMap` / `BTreeSet`), canonical tie-breaking, and index-ordered Rayon collection guarantee identical output across runs and thread counts.
4. **Zero panics & `#![forbid(unsafe_code)]`**: non-test library code enforces `#![forbid(unsafe_code)]`, `#![deny(missing_docs)]`, and `#![cfg_attr(not(test), deny(clippy::unwrap_used))]`, never writing to `stdout` or `stderr`.

## Quick Start

```rust,no_run
use erek_decompile::{EmitOptions, SplitPathPolicy, decompile_module, decompile_module_split};
use erek_ir::Module;

fn emit_sources(module: &Module) {
    let opts = EmitOptions {
        ts: false,
        extension: None,
        split_policy: Some(SplitPathPolicy::STANDARD),
        ..EmitOptions::default()
    };

    // Single-stream JS/TS output + fallback/fold statistics:
    let single = decompile_module(module, &opts);
    println!("{} ({} functions)", single.text, single.stats.functions);

    // Multi-file `--merge-abc` directory-tree split:
    let split = decompile_module_split(module, &opts);
    for file in &split.files {
        println!("{} ({:?}): {} bytes", file.rel_path, file.kind, file.text.len());
    }
}
```

## Local Verification

Run package-scoped formatting, unit/integration tests, Clippy, and rustdoc gates directly:

```sh
./scripts/run-capped.sh cargo fmt -p erek-decompile -- --check
./scripts/run-capped.sh cargo test -p erek-decompile
./scripts/run-capped.sh cargo clippy -p erek-decompile --all-targets -- -D warnings
RUSTDOCFLAGS="-D warnings" ./scripts/run-capped.sh cargo doc -p erek-decompile --no-deps
```

## License

Apache-2.0.
