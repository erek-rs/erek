//! # `erek-decompile` — Format-Neutral SSA IR → JS / TS / Static ArkTS Decompiler
//!
//! Translates an immutable lifted [`erek_ir::Module`] into readable,
//! syntactically valid JavaScript, TypeScript, or typed static ArkTS 1.2 source
//! code, with optional multi-module directory-tree splitting
//! ([`decompile_module_split`]), zero-mutation symbolication overlays
//! ([`erek_ir::SymbolOverlay`]), three-way source/IR/bytecode anchors
//! ([`SourceAnchor`]), and snapshot-reusable on-demand rendering
//! ([`PreparedDecompile`]).
//!
//! ## Architectural Rules
//!
//! 1. **Pure IR Consumer**: `erek-decompile` depends strictly on `erek-ir` (plus
//!    `rayon` for deterministic index-ordered parallel preparation) and remains
//!    100% container-, bundler-, and UI-framework-neutral. Platform-specific
//!    component syntax sugar and bundle URI policies plug in exclusively via
//!    [`DecompileExtension`] and [`SplitPathPolicy`] (authored against
//!    [`sugar`]).
//! 2. **Pipeline Ordering Contract**: **Never run function inlining before
//!    `erek-decompile`.** Inlining erases function and call boundaries — the
//!    structural unit human readers and source-level verification rely on — and
//!    Stage A expects pre-inlined SSA definitions together with per-function
//!    [`erek_ir::Dialect`] and [`erek_ir::FrameAbi`] metadata.
//! 3. **Fallback Honesty & Explicit Elisions**: Silent miscompilation is
//!    forbidden. Any IR operation or state-machine residual that cannot be
//!    proven equivalent to surface syntax emits an explicit
//!    [`sugar::Expr::Fallback`] / [`recover::Stmt::Fallback`] comment naming the
//!    operation (see [`fitness`]) and increments [`DecompileStats`]. Provably
//!    redundant compiler runtime guards (`Throw*`, coroutine entry markers) are
//!    recorded as [`recover::Stmt::Elided`] markers (`DecompileStats::elided_comments`).
//! 4. **Zero Recursion & Bit-Exact Determinism (`N20`)**: Every CFG region walk,
//!    AST fold, lexical-scope pass, and Stage-C statement/expression printer
//!    uses explicit heap workstacks (`256 KiB`-stack safe, zero derived
//!    recursive traits on AST/region types) and ordered collections for
//!    byte-identical output across runs and thread counts.
//!
//! ## Three-Stage Pipeline
//!
//! ### Stage A — Expression & Name Recovery ([`recover`])
//!
//! - **SSA Def-Use Inlining & Left-to-Right Evaluation Order**: Folds single-use
//!   SSA definitions into block-local expression trees across
//!   [`erek_ir::UseDefChains`] using `O(1)` prefix-sum effect barriers
//!   ([`erek_ir::Effects`]), fixed-point commutativity checks, and strict
//!   left-to-right operand evaluation monotonicity. Redundant TDZ / super-init
//!   guards pass through transparently without breaking def-use chains, whereas
//!   unconditional runtime throw operations materialize as executable `throw`
//!   statements.
//! - **Out-of-SSA Phi Scheduling & Pre-Throw Flushing**: Parallel [`erek_ir::Op::Phi`]
//!   copies on normal and exceptional CFG edges are topologically scheduled with
//!   `PhiDecl` cycle-breaking temporaries, flushing exceptional-edge phi
//!   assignments prior to the first potentially throwing statement in a block.
//! - **Dialect, `FrameAbi`, Constant & Zero-Mutation Overlay Fidelity**: Decodes
//!   parameter roles directly from [`erek_ir::FrameAbi`], formats `f64` values
//!   bit-exactly (`-0.0` preserved, shortest round-trip representation) and
//!   unpaired UTF-16 surrogates losslessly as `\uXXXX`, resolves lexical /
//!   private / per-record ES module slot names from IR and debug evidence,
//!   legalizes identifiers via [`sugar::Legalizer`], and applies optional
//!   [`EmitOptions::symbol_overlay`] overrides (function leaf names and
//!   class-scoped properties on covered [`erek_ir::ClassId`]s) without mutating
//!   [`erek_ir::Module`] or [`erek_ir::SymbolTable`].
//!
//! ### Stage B — Control-Flow Structuring & Desugaring ([`structure`])
//!
//! - **Pattern-Independent Region Structuring & Ramsey Forward Merges**:
//!   [`structure::regions::structure_regions`] builds single-pass iterative
//!   Tarjan-SCC `Seq` / `If` / `Loop` / `Switch` region trees, emitting clean
//!   `while` / `do...while` / `switch` / labeled `break` & `continue` ASTs and
//!   resolving cross-arm forward DAG joins via Ramsey (*ICFP* 2022) labeled
//!   blocks (`L$M: { ... break L$M; }`) with bounded tail duplication and a
//!   state-dispatch fallback for irreducible cores.
//! - **Laminar `TryRegion` Projection**: Projects bytecode-range `TryRegion`s
//!   onto structured [`SNode::Try`] nodes while keeping catch handlers outside
//!   the normal region tree, supporting cut-try join hoisting, loop-cut
//!   `do...while` tries, and shared handler continuation de-absorption.
//! - **Idiomatic JS / TS & Typed Static ArkTS 1.2 Desugaring**: Reverses
//!   compiler coroutine/iterator state machines back into `function*` (`yield`),
//!   `async` (`await`), `async function*`, `yield*`, `for await...of`,
//!   `for...of`, and `for...in`; reconstructs short-circuit `&&` / `||` / `??`,
//!   ternary `?:`, and optional-chaining `?.` expressions, lexical-`this` arrow
//!   closures, block-scoped `let` bindings, `...rest` parameters, object/array
//!   literals and destructuring, ES/TS classes, TypeScript `enum` IIFEs and
//!   `@Decorator` lowering (`EmitOptions::ts`), and—on
//!   [`erek_ir::Dialect::StaticArkTS`]—synthesized closure-carrier classes into
//!   typed `(x: T): R => { ... }` arrows, `%%get-*` / `%%set-*` accessors, and
//!   stackless `ets.async.*` coroutines.
//!
//! ### Stage C — Emission, Bundle Splitting, Anchors & Snapshot Reuse ([`emit`], [`split`], [`anchor`], [`sugar`])
//!
//! - **Precedence-Exact JS / TS & Typed Static ArkTS 1.2 Printing**:
//!   [`decompile_module`], [`try_decompile_module`], and streaming
//!   [`decompile_module_to_writer`] prepare functions in bounded parallel
//!   batches (`65,536` deduplicated transitive instructions / `512` functions).
//!   On [`erek_ir::Dialect::StaticArkTS`], emits typed `import` headers,
//!   annotations, `interface` / `class` declarations, typed fields with
//!   `<cctor>` / `<ctor>` initializer hoisting and `static { ... }` blocks,
//!   overloaded methods, typed `catch (e: T)` clauses, and top-level global
//!   declarations.
//! - **Multi-Module Directory Splitting (`--split-modules`)**:
//!   [`decompile_module_split`], [`try_decompile_module_split`], and streaming
//!   [`decompile_module_split_each`] partition multi-record dynamic bundles and
//!   package-grouped static `.ets` units into safe POSIX relative paths via
//!   [`SplitPathPolicy`], isolate per-record ES module slot spaces, rewrite
//!   intra-bundle imports and `require(...)` calls into relative paths, and
//!   restore obfuscated paths via [`RecordPathMap`] (explicit or derived
//!   automatically from [`EmitOptions::symbol_overlay`] via
//!   [`RecordPathMap::from_symbol_overlay`]).
//! - **Three-Way Source Anchors & UTF-16 Line/Column Indexing ([`anchor`])**:
//!   When [`EmitOptions::capture_anchors`] is `true`, Stage C records sorted
//!   UTF-8 byte [`TextSpan`]s ([`SourceAnchor`]) linking emitted headers,
//!   statements, and expressions back to [`AnchorTarget`] (`FuncId` / `InstId`)
//!   with explicit [`AnchorPrecision`] (`Exact`, `Folded`, `FunctionHeader`) and
//!   optional [`erek_ir::BytecodeProvenance`] [`erek_ir::BytecodeSpan`] joins,
//!   paired with total `O(N)` UTF-8 ↔ UTF-16 [`LineColIndex`] conversions.
//! - **Snapshot-Reusable On-Demand Rendering ([`PreparedDecompile`])**:
//!   [`PreparedDecompile::new`] builds the `Send + Sync` module-wide index and
//!   [`PlannedSplitFile`] plan once with zero resident ASTs, deriving overlay
//!   split views without duplicating the index via
//!   [`PreparedDecompile::replan_split`] and serving
//!   [`PreparedDecompile::decompile_function`] and
//!   [`PreparedDecompile::decompile_split_entry`] on demand across threads.
//!
//! ## Verification Gates
//!
//! End-to-end semantic fidelity is gated in workspace oracle suites by
//! recompiling emitted dynamic JS/TS, multi-record bundles, static ArkTS 1.2
//! `.ets` units, and bytecode-compiled scripts with upstream `es2abc`,
//! `ets2panda` + `ark_verifier`, and `hermesc`, comparing VM execution output
//! against the original binaries under two-way self-cleaning divergence ledgers
//! with zero silent fallbacks.

#![forbid(unsafe_code)]
#![deny(missing_docs)]
#![cfg_attr(not(test), deny(clippy::unwrap_used))]

pub mod anchor;
pub(crate) mod classfold;
pub(crate) mod consts;
pub(crate) mod decorators;
pub mod dump;
pub mod emit;
pub(crate) mod expr;
pub mod fitness;
pub(crate) mod folds;
pub(crate) mod ident_set_dag;
pub(crate) mod legalize;
pub(crate) mod names;
pub mod recover;
pub mod split;
pub(crate) mod split_records;
pub(crate) mod static_folds;
pub mod structure;
pub mod sugar;
pub(crate) mod ts_enum;

pub use anchor::{
    AnchorOverflowError, AnchorPrecision, AnchorTarget, LineCol, LineColIndex, SourceAnchor,
    TextSpan,
};
pub use emit::{
    DecompileExtension, DecompileStats, DecompiledModule, EmitOptions, EmittedParamsRet, Emitter,
    PreparedDecompile, PreparedFunc, TopLevelSugarEmit, decompile_module,
    decompile_module_to_writer, try_decompile_module,
};
pub use recover::{RecoveredFunc, recover_func};
pub use split::{
    PlannedSplitFile, RecordPathMap, SplitDecompiledModule, SplitFile, SplitFileKind,
    SplitPathPolicy, decompile_module_split, decompile_module_split_each, normalize_record_path,
    normalize_record_path_with_policy, try_decompile_module_split,
};
pub use structure::{SNode, Structured, structure_func};
