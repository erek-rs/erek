//! # `erek-analysis` — Engine-Neutral Static Analysis Infrastructure on `erek-ir`
//!
//! Format- and framework-independent control-flow, ECMA-262 built-in semantics,
//! call-graph construction, cross-module linkage, declarative component
//! lifecycle synthesis, and interprocedural dataflow / pointer-analysis
//! infrastructure over [`erek_ir::Module`].
//!
//! ## 1. Layering & Architectural Principles
//!
//! - **Pure Engine-Neutral Core**: `erek-analysis` depends strictly on
//!   [`erek_ir`], `hashbrown` (for compact index-only deduplication), and
//!   `thiserror` (for typed execution diagnostics) — never container codecs,
//!   bytecode ISAs, lifters/lowerers, optimizers, or OS/framework model crates.
//!   Domain-specific SDK, specifier, reactive, and lifecycle knowledge plugs in
//!   orthogonally through declarative policies and pre-indexed tables.
//! - **Monomorphic Hot Loops (`0` `dyn Trait`)**: Cold-path configuration and
//!   pre-indexing use [`AnalysisPlatform`], [`module_link::SpecifierPolicy`],
//!   [`module_link::SpecifierPolicyChain`], and [`lifecycle::EntryPlan`], while
//!   hot propagation loops in PTA, [`callgraph::ClosedDispatchIndex`], and IFDS
//!   tabulation read strictly from pre-indexed dense monomorphic tables such as
//!   [`callgraph::ReactiveModelIndex`].
//! - **Iterative Stack Safety & Bit-Exact Determinism (`N20`)**: Every graph,
//!   dominator, alias, PTA, IFDS, and module-link traversal runs on explicit
//!   heap workstacks with cycle guards (zero input-depth call-stack recursion)
//!   and deterministic iteration order (`BTreeMap`/`BTreeSet`, dense arena
//!   indices, `HybridBitSet` word scans, or insertion-ordered compact sets).
//! - **Bounded Execution & Soundness Floor**: Long-running whole-program
//!   solvers accept cooperative [`CancelToken`] cancellation and step budgets,
//!   returning structured [`Outcome`] / [`Completion`] envelopes and checked
//!   [`ExecutionError`] failures without panicking on resource limits. Whenever
//!   dynamic constructs, recursion-depth caps, or step budgets prevent exact
//!   resolution, queries degrade loudly to conservative sound approximations
//!   ([`heap::Rung0AliasOracle`] local def-chains or
//!   [`callgraph::CallTargets::UnknownCallees`]) — never silent drops.
//!
//! ## 2. Subsystem Map
//!
//! - [`execution`] — cooperative [`CancelToken`], partial/full [`Completion`]
//!   and [`Outcome<T>`] wrappers, and [`ExecutionError`] (`Cancelled`,
//!   `ResourceLimit`).
//! - [`control`] — normal (`block_succs`, `inst_succs`), structural
//!   exception-augmented (`augmented_succs`, `augmented_succs_with_map`), and
//!   throwing-only exception-augmented (`augmented_succs_throwing`) CFG
//!   relations, iterative reverse post-order (`compute_rpo`), Georgiadis
//!   Semi-NCA [`control::Dominators`] and [`control::PostDominators`] delegated
//!   to [`erek_ir::cfg`], natural-loop detection, and linear-time coroutine /
//!   async resumption & branch-polarity synthetic-rethrow indexing
//!   ([`control::CoroutineIndex`]).
//! - [`frame`] — frontend-neutral calling-convention adapter
//!   ([`frame::frame_slots_of`]) over [`erek_ir::Dialect`] and
//!   [`erek_ir::FrameAbi`] (`H = 0` static / `H = 1` instance static-typed
//!   frames and explicit dynamic frame slot layouts, returning `None` for
//!   unannotated non-static dynamic callees under `N66`).
//! - [`builtins`] — canonical ECMA-262 built-in constructor, prototype family
//!   ([`builtins::ProtoFamily`]), array/function prototype method,
//!   primitive-return, callback-gap, container-extraction, and `console.*`
//!   telemetry classifiers.
//! - [`dataflow`] — per-function SSA [`dataflow::UseDefChains`],
//!   exception-aware [`dataflow::StaticLexEnvIndex`] lexical scope-chain
//!   tracking, whole-module [`dataflow::ConstStringAnalysis`] constant-string
//!   and pure-primitive carrier resolution, factored two-phase Reps–Horwitz–Sagiv
//!   IFDS tabulation ([`dataflow::ifds`]), and the four-rung alias &
//!   pointer-analysis ladder ([`dataflow::heap`], [`dataflow::alias`],
//!   [`dataflow::pta`]).
//! - [`callgraph`] — [`callgraph::CallGraph`] construction across dynamic value
//!   flow, static OOP Class Hierarchy Analysis, [`callgraph::ReactiveModelIndex`]
//!   reactive wrappers/accessors/channels, and whole-module
//!   [`callgraph::ClosedDispatchIndex`] refinement.
//! - [`module_link`], [`lifecycle`], and [`bridge`] — multi-record ESM/CJS
//!   [`module_link::ModuleLinkTable`] resolution, checked multi-module IR
//!   combining with compact `O(M)` [`module_link::ModuleOriginMap`] provenance
//!   ([`module_link::try_merge_ir_modules_with_origins`]), steady-state
//!   `while (*)` [`lifecycle::EntryPlan`] harness synthesis, incremental
//!   [`bridge::PrepareCtx`] / frozen [`bridge::ModuleFacts`] whole-module fact
//!   caching, and cross-VM [`bridge::BridgeSurface`] trampoline/event wiring.
//!
//! ## 3. The Four-Rung Alias & Pointer-Analysis Ladder
//!
//! Fact keys ([`heap::AllocSiteSet`] + `k`-bounded [`heap::FieldChain`]) remain
//! invariant across every rung; climbing the ladder sharpens resolved site sets
//! and call targets without re-keying client dataflow facts:
//!
//! | Rung | Implementation | Mechanism & Trade-off |
//! | :--- | :--- | :--- |
//! | **Rung 0** | [`dataflow::heap::Rung0AliasOracle`] | Allocation-site keying (`InstId` of `AllocObject` / `AllocArray` / `AllocClosure` / `AllocRegExp`) + cycle-guarded local SSA def-chains ([`heap::peel_movs`]); strong update iff single concrete singleton site ([`heap::SingletonSiteClassifier`]) with no intervening `Phi` on concrete named properties. |
//! | **Rung 0.5** | [`callgraph::ReactiveModelIndex`], [`callgraph::ClosedDispatchIndex`] | Linear-time class/prototype hierarchy, monomorphic [`callgraph::ReactiveModelIndex`] (`from_es_accessors` by default or pre-populated by a platform model), and whole-module [`callgraph::ClosedDispatchIndex`] with post-deflation fixed-point verification ([`callgraph::CallGraph::refine_with_closed_dispatch`]). |
//! | **Rung 1** | [`dataflow::alias::Rung1AliasOracle`] | Demand-driven memoized backward `points_to(base, at)` queries (including implicit `CallKind::New` instance sites) with a balanced-parentheses call-site context stack across [`erek_ir::frame`] bindings (default depth cap `8`, degrading cleanly to Rung 0 on cuts) and one-pass [`callgraph::CallGraph::try_refine_with_points_to`]. |
//! | **Rung 2** | [`dataflow::pta::Rung2AliasOracle`], [`dataflow::pta::PtaSession`], [`dataflow::pta::AdaptivePtaStage`] | Adaptive `k=1` / `0-CFA` context-sensitive Andersen subset PTA (`PackedCtx::COLLAPSED` above [`dataflow::pta::PtaConfig::context_collapse_threshold`] with lossless retroactive caller replay, three-tier `HybridBitSet` + `WordAcc` delta propagation, keyed class/`New` site identity, closed-caller external-invocability bits, correlated `CopyProps` & constant `StorePropDyn` normalization, thresholded `ChannelDomain` canary modeling, **on-the-fly call-graph co-evolution**, resumable [`dataflow::pta::PtaSession`] root slicing, and canonical job-local [`dataflow::pta::try_analyze_adaptive_with_links`] `1-CFA` → `0-CFA` → Rung-1 fallback). |
//!
//! ## 4. Static Class Hierarchy & Virtual Dispatch (`Dialect::StaticArkTS`)
//!
//! Under [`erek_ir::Dialect::StaticArkTS`], internal class-hierarchy indexing
//! over [`erek_ir::ClassData::super_class`] and [`erek_ir::ClassData::interfaces`]
//! resolves [`erek_ir::Op::CallStatic`] directly and narrows
//! [`erek_ir::Op::CallVirt`] / [`erek_ir::Op::EtsCallByName`] targets via exact
//! Class Hierarchy Analysis ([`callgraph::is_static_subtype_of`],
//! [`callgraph::resolve_static_virtual_method_on_class`],
//! [`callgraph::resolve_static_named_method_on_class`]) combined with Rung-1
//! and Rung-2 receiver allocation-site and [`erek_ir::Op::CheckCast`] filtering
//! over [`erek_ir::Op::NewObject`] / [`erek_ir::Op::NewArray`], keeping
//! external or unsealed interface targets conservative as
//! [`callgraph::CallTargets::UnknownCallees`].

#![forbid(unsafe_code)]
#![deny(missing_docs)]
#![cfg_attr(not(test), deny(clippy::unwrap_used))]

pub mod bridge;
pub mod builtins;
pub mod callgraph;
pub mod control;
pub mod dataflow;
pub mod execution;
mod facts;
pub mod frame;
pub mod lifecycle;
pub mod module_link;

pub use bridge::AnalysisPlatform;
pub use dataflow::heap;
pub use execution::{CancelToken, Completion, ExecutionError, Outcome};

#[cfg(test)]
mod testutil;
