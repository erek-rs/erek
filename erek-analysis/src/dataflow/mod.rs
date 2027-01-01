//! Dataflow and pointer-analysis infrastructure.
//!
//! - [`usedef`] — per-function use-def chains in deterministic program order.
//! - [`ifds`] — the Reps–Horwitz–Sagiv IFDS tabulation solver (start-anchored
//!   path-edge worklist, `incoming`/`end_summary` tables with second-arriver
//!   replay, sparse TOP-as-absent jump-function set, deterministic iteration).
//! - [`heap`] — rung-0 allocation-site keying: heap facts keyed by
//!   `(AllocSite, field chain, k-capped)`, strong/weak updates, `Mov` peeling,
//!   and the [`heap::AliasOracle`] marker seam.
//! - [`alias`] — rung-1 demand-driven alias engine: memoized backward
//!   `points_to(base, at)` queries with Boomerang-style balanced-parentheses
//!   call-stack CFL-reachability, depth cap with rung-0 fallback, and
//!   [`alias::Rung1AliasOracle`].
//! - [`pta`] — rung-2 whole-module `k=1` context-sensitive Andersen-style
//!   subset pointer analysis: abstract objects keyed by
//!   `(alloc InstId, 1-call-site context)`, per-object field sensitivity,
//!   two-half delta worklist propagation, on-the-fly call-graph
//!   co-evolution, and lexical-environment stack identity
//!   ([`pta::Rung2AliasOracle`]).
//! - [`const_strings`] — whole-module static constant-string carrier and
//!   pure-primitive value analysis ([`ConstStringAnalysis`]).
//! - [`slot_flow`] — two-axis [`May`] reachability lattice (`Candidates` ×
//!   `Coverage`) and deterministic sparse cross-slot carrier propagation
//!   ([`SlotFlowBuilder`], [`SlotFlow`]).

pub mod alias;
pub mod callable;
pub mod const_strings;
pub mod heap;
pub mod ifds;
pub mod lex_env;
pub mod pta;
pub mod slot_flow;
pub mod usedef;

pub use alias::{AliasEngineStats, QueryAnswer, Rung1AliasOracle};
pub use callable::{
    FuncBitSet, ParamBinding, call_base_value, classify_dyn_prop_key, const_string_sym,
    definitely_not_callable, is_any_index_compatible_prop_str, param_binding,
};
pub use const_strings::{
    AccessorKey, AccessorPair, ConstStringAnalysis, Placement, is_definitely_pure_primitive_val,
};
pub use heap::{
    AliasOracle, AllocSiteSet, CanonicalEtsNullSite, FieldChain, FieldKey, HeapRef,
    Rung0AliasOracle, SingletonSiteClassifier, SiteInfo, Tribool, UpdateKind,
    is_concrete_singleton_site, is_keyed_alloc, key_may_alias, peel_movs, resolve_alloc_sites,
    resolve_alloc_sites_with_canonical_null, update_kind, update_kind_for, value_has_local_phi,
};
pub use ifds::{FactId, FlowOut, FlowSink, PathEdgeRef, RawPathEdge};
pub use lex_env::StaticLexEnvIndex;
pub use pta::{
    AdaptivePtaStage, EnvAnswer, PtaConfig, PtaOutcome, PtaParts, PtaSession, PtaStats,
    Rung2AliasOracle, Rung2Tables,
};
pub use slot_flow::{
    Candidates, Coverage, May, MayDomain, OpenFlags, OpenReason, SlotDomain, SlotFlow,
    SlotFlowBuilder, SlotFlowRuntime, SlotKey,
};
pub use usedef::UseDefChains;
