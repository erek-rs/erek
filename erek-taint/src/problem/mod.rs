//! The taint IFDS problem: the four flow functions of
//! [`erek_analysis::dataflow::ifds::IfdsProblem`] specialized to
//! [`Fact`].
//!
//! ## Design rule
//!
//! Flow functions are driven by `Op::operands()` + `Op::has_result()` —
//! the generic rule "a tainted operand taints the result" covers
//! `Mov`/binops/unops/compares/coercions/iterators — with explicit
//! per-family rules ONLY where semantics demand:
//!
//! - **LoadProp family** (`LoadProp`/`LoadPropIdx`/`LoadPropDyn`):
//!   access-path push/cut at the leading field key, matching heap facts by
//!   alloc-site intersection and local facts by positive-alias evidence.
//! - **StoreProp family** (incl. the `StoreOwnProp*` own-stores): the
//!   stored value's taint is re-keyed to a heap fact
//!   `(sites(object), key ++ fields)`; strong kills only under a single-site
//!   must-alias proof (`update_kind == Strong`), weak otherwise.
//! - **Calls** ([`erek_analysis::dataflow::ifds::IfdsProblem::call_flow`] /
//!   [`erek_analysis::dataflow::ifds::IfdsProblem::call_to_return_flow`]): N66 frame-slot arg→param
//!   mapping, summary application on the call-to-return edge, exclusive-kill
//!   of the call edge into the callee, and the fallback ladder.
//! - **Return wiring** ([`erek_analysis::dataflow::ifds::IfdsProblem::return_flow`]): return value →
//!   call result on the normal continuation; thrown value → the catch
//!   handler's `ExceptionParam` binding on handler return sites (T5).
//! - **Exception edges**: intraprocedural `Throw` → handler entry maps
//!   the thrown value's taint onto the catch binding
//!   ([`erek_ir::ValueDef::ExceptionParam`]) — "ExceptionParam taints the catch
//!   binding".
//!
//! Everything else is pass-through (facts survive) plus the generic
//! operand→result rule.

mod channel;
mod channel_index;
mod channel_subsumption;
mod classify;
mod cones;
mod cones_prop;
mod corridor;
mod corridor_harness;
mod dyn_key;
mod escape;
mod harness_escape;
mod ifds;
mod indexes;
mod lex_env;
mod liveness;
mod reactive_transfer;
mod reactive_wrappers;
mod sparse;
mod store_widen;
#[cfg(test)]
mod tests;
mod transfer;
mod uncaught;

use std::borrow::Cow;
use std::cell::{Ref, RefCell};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::rc::Rc;
use std::sync::Arc;

use erek_analysis::callgraph::{
    CallGraph, ClosedDispatchIndex, ReactiveModelIndex, StaticDispatchView,
};
use erek_analysis::control::CoroutineIndex;
use erek_analysis::dataflow::StaticLexEnvIndex;
use erek_analysis::dataflow::heap::{
    AllocSiteSet, FieldKey, Rung0AliasOracle, SingletonSiteClassifier,
};
use erek_analysis::dataflow::ifds::CallGraphOracle;
pub(crate) use erek_analysis::dataflow::{FuncBitSet, ParamBinding};
use erek_analysis::module_link::{ModuleLinkTable, SpecifierPolicyChain};
use erek_ir::{
    BlockId, ClassId, Dialect, FuncId, FuncRole, InstId, Modifiers, Module, Op, Sym, ValueId,
};

use crate::driver::{CancelToken, ExecutionError, SinkSpec, SourceSpec, TaintConfig, check_cancel};
use crate::fact::Fact;
use crate::gap;
pub(crate) use crate::names::effective_param_binding as param_binding;
use crate::names::{
    CallInstCandidateCtx, CallSiteView, ClassPropStores, call_inst_name_candidates_indexed,
    emit_static_class_method_candidates, normalize_specifier_with_rules,
    quick_callee_leaf_sym_with_rules, static_call_method_leaf_sym,
};
use crate::oracle::Oracle;
use crate::platform::{
    AnalysisPlatform, ModuleFacts, PlatformNameRules, ReactiveTaintBuildCtx, ReactiveTaintViewCtx,
};
use crate::prototype::FamilyAnswer;
use crate::reactive::ReactiveTaintIndex;
use crate::summary::SummaryRegistry;

pub(crate) use self::classify::quick_is_interop_prop_store;
use self::classify::{InteropPropAccess, quick_interop_load_receiver};
use self::cones::{GlobalReaderIndex, HeapSiteIndex, PropTouchIndex};
use self::corridor::CorridorState;
use self::dyn_key::DynKeyWriteIndex;
use self::harness_escape::HarnessHeapEscape;
#[cfg(test)]
use self::indexes::classify_dyn_prop_key;
use self::indexes::{
    HarnessGuard, build_exception_indexes, build_func_has_return,
    build_func_has_super_forward_args, build_func_is_main_0, build_global_stores_map,
    build_harness_guard, build_variadic_ops_index, const_string_sym, is_global_object,
    resolve_global_sources, resolve_module_import_sources, resolve_namespace_import_sources,
    resolve_require_module_info, resolve_require_module_sources,
};
pub(crate) use self::lex_env::is_synthetic_slot_sym;
use self::lex_env::{ExplicitLexEnvIndex, LexEnvReaderIndex, PrivateFieldIndex};
use self::liveness::{
    FuncAliasLoads, LocalLiveness, ValueAliasLoads, build_proxy_bridge_prop_index,
    collect_proxy_bridge_seeds,
};
use self::uncaught::UncaughtState;

/// How a call site is handled — the fallback ladder, memoized per site.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum SiteClass {
    /// A summary applies (registry hit), caching hot-path primitive/JSON flags.
    Summary {
        name: Rc<str>,
        exclusive: bool,
        returns_primitive: bool,
        json_stringify_like: bool,
    },
    /// No summary; at least one resolved callee has a body — normal
    /// IFDS steps into it.
    BodyStep,
    /// No summary; callees are external or the callee is unknown but
    /// named (a global we have not summarized) — conservative keep.
    NativeKeep,
    /// No summary and no resolvable name — conservative keep.
    UnknownKeep,
}

type ModuleSlotUsers = HashMap<(ClassId, u32), Vec<FuncId>>;
type ProxyBridgePropIndex = HashMap<ValueId, Vec<(Sym, ValueId)>>;
type VariadicOpsMap = DetHashMap<FuncId, Box<[(InstId, Option<u16>)]>>;

pub(crate) type DetHashMap<K, V> = erek_ir::collections::DetHashMap<K, V>;
pub(crate) type DetHashSet<K> = erek_ir::collections::DetHashSet<K>;

/// The taint problem over a module + call graph + the rung-selected
/// alias oracle ([`Oracle`]: rung-0 baseline, rung-1 demand-driven
/// engine, or rung-2 whole-module PTA) + summary registry + source/sink config.
pub struct TaintProblem<'m> {
    module: &'m Module,
    callgraph: &'m CallGraph,
    pub(super) static_dispatch: StaticDispatchView<'m>,
    links: Cow<'m, ModuleLinkTable>,
    prop_stores: Box<ClassPropStores>,
    global_stores: HashMap<Sym, Vec<ValueId>>,
    has_dyn_global_store: bool,
    /// Scoped `(FuncId, handler BlockId) -> exception ValueId` for intraprocedural
    /// and per-call exceptional dispatch.
    func_handler_exc: HashMap<(FuncId, BlockId), ValueId>,
    /// Protected-block -> handler-block pairs `(prot_block, handler_block)` (`T1`).
    protected_handler_edges: HashSet<(BlockId, BlockId)>,
    /// Packed `InstId::index() -> bool` bitset of `catch.handler` first instructions (`#99`).
    catch_entry_insts: FuncBitSet,
    /// Packed `BlockId::index() -> bool` bitset of blocks covered by at least one catch handler (`#99`).
    protected_blocks: FuncBitSet,
    /// Packed `BlockId::index() -> bool` bitset of blocks covered by an untyped catch-all handler (`#99`).
    catch_all_blocks: FuncBitSet,
    /// Concrete runtime singleton allocation-site classifier (`D5`); `None` when
    /// delegating directly to `Oracle::Rung2::singletons()`.
    singletons: Option<SingletonSiteClassifier>,
    /// Static lexical-environment scope table for Rung 0/1 `LexVar` `level` shift (`R10`).
    static_lex_env: Arc<StaticLexEnvIndex>,
    /// Whole-module explicit SSA lexical-environment index (`EnvBase::Value` + `Op::GetEnv`; `#107`).
    explicit_lex_env: Box<ExplicitLexEnvIndex>,
    /// Pre-indexed synthetic symbols for `#private` class fields (`LoadPrivate`/`StorePrivate`/`DefinePrivate`).
    private_fields: PrivateFieldIndex,
    /// Retained whole-module [`ReactiveModelIndex`] reused by [`Self::ensure_closed_dispatch`]
    /// and released by [`Self::shrink_for_path_replay`].
    reactive_model: Option<Arc<ReactiveModelIndex>>,
    /// Retained whole-module [`ModuleFacts`] bundle reused by [`Self::ensure_closed_dispatch`]
    /// and platform reactive/view hooks, released by [`Self::shrink_for_path_replay`].
    facts: Option<Arc<ModuleFacts>>,
    /// Pre-indexed monomorphic reactive property bridges, wrappers, and channel taint tables.
    reactive: Box<ReactiveTaintIndex>,
    /// Packed `FuncId::index() -> bool` bitset of functions containing at least one `Op::Return`.
    func_has_return: FuncBitSet,
    /// Packed `FuncId::index() -> bool` bitset of functions named `"func_main_0"`.
    func_is_main_0: FuncBitSet,
    /// Packed `FuncId::index() -> bool` bitset of functions containing `CallKind::SuperForwardAllArgs` (`#99`).
    func_has_super_forward_args: FuncBitSet,
    /// Per-function backward SSA local liveness for pruning dead `TaintBase::Local` facts.
    liveness: LocalLiveness,
    /// Lazy memo per `ValueId::index()`: `0 = unknown`, `1 = dead-prunable`,
    /// `2 = has aliasing property loads in its owning function`.
    value_keep_flag: RefCell<Vec<u8>>,
    /// Per-function lazy index of property loads with non-empty `site_info_at(object).sites`.
    func_alias_loads: RefCell<Vec<Option<Box<FuncAliasLoads>>>>,
    /// Cached `(func_idx, block_max_pos, word_masks)` for locals with `value_keep_flag == 2`.
    value_alias_loads: RefCell<DetHashMap<ValueId, ValueAliasLoads>>,
    oracle: Box<RefCell<Oracle<'m>>>,
    /// Compact `Op::Throw` operand site cache retained when `oracle` is dropped before path replay.
    throw_replay_sites: HashMap<(InstId, ValueId), AllocSiteSet>,
    registry: &'m SummaryRegistry,
    config: &'m TaintConfig,
    /// Final `.`-segment leaves of configured [`SinkSpec::Call`] targets.
    sink_leaves: HashSet<String>,
    /// Packed `InstId::index() -> bool` bitset of configured [`SinkSpec::Call`] sites (`#99`).
    sink_call_sites: FuncBitSet,
    /// Per-function `(InstId, Option<start_index>)` of `GetUnmappedArgs` (`None`)
    /// and `CopyRestArgs` (`Some(start_index)`) instructions.
    variadic_ops: VariadicOpsMap,
    /// `(func, param indices)` seeds, resolved from the config's
    /// function-name source specs, `CallbackParam` specs, and proxy bridge
    /// registrations at construction.
    param_seeds: Vec<(FuncId, Vec<ValueId>)>,
    /// Module-interned names whose `TryGetGlobal` / `globalThis.<name>` results are sources
    /// (`Sym -> wildcard_depth`).
    global_sources: HashMap<Sym, u8>,
    /// Call sites whose return values are tainted via `SourceSpec::CallReturn` (`N20` ordered).
    call_return_sources: BTreeSet<InstId>,
    /// Trailing `(err, data)` / `(data)` callback edges at `CallReturn` source sites.
    source_cb_edges: BTreeMap<InstId, Vec<FuncId>>,
    /// `(ClassId, ext_slot)` external imports tainted via `SourceSpec::ModuleImport`:
    /// `None` = whole-value taint, `Some(syms)` = field-sensitive namespace taint.
    module_import_sources: HashMap<(ClassId, u32), Option<Vec<Sym>>>,
    /// `(ClassId, req_idx)` `GetModuleNamespace` external imports tainted via `SourceSpec::ModuleImport`.
    namespace_import_sources: HashMap<(ClassId, u32), Option<Vec<Sym>>>,
    /// `Op::RequireModule` instructions tainted via `SourceSpec::ModuleImport` (`#107`).
    require_module_sources: HashMap<InstId, Option<Vec<Sym>>>,
    /// Resolved non-empty target module entry functions per `Op::RequireModule` instruction (`#107`).
    require_module_edges: BTreeMap<InstId, Vec<FuncId>>,
    /// Pre-indexed coroutine `ResumeGenerator` await pairings and synthetic rethrow sites (`#100`).
    coroutine_idx: Arc<CoroutineIndex>,
    /// Per-site fallback-ladder classification (memo).
    site_class: RefCell<DetHashMap<InstId, SiteClass>>,
    /// Counter-free peek fallback-ladder classification memo (`#99`).
    pub(super) peek_site_class: std::cell::RefCell<DetHashMap<InstId, SiteClass>>,
    /// Sites already counted (counters are per-site, not per-fact).
    counted: RefCell<HashSet<InstId>>,
    /// The applied-summary log: `(call site, summary name)` in
    /// application order — reported by the driver.
    applied: RefCell<Vec<(InstId, String)>>,
    /// Fast dedup set accompanying `applied` so logging stays `O(1)` per fact.
    applied_seen: RefCell<HashSet<InstId>>,
    /// Receiver-family memo (one entry per queried receiver
    /// value; engine answers are point-independent at rung 1).
    proto_memo: RefCell<HashMap<ValueId, FamilyAnswer>>,
    /// Callback-gap edges (eager scan, [`crate::gap`]): summary call
    /// site → resolved callback bodies. The driver layers them onto
    /// the solver's call graph (`GapCallGraph`); the flow functions
    /// consult them to recognize gap edges.
    gap_edges: BTreeMap<InstId, Vec<FuncId>>,
    /// `O(1)` membership set of call sites present in `gap_edges` (`#99`).
    gap_call_sites: DetHashSet<InstId>,
    /// Fresh-result memo ([`TaintProblem::fresh_result_site`]).
    fresh_memo: RefCell<DetHashMap<ValueId, Option<InstId>>>,
    /// Intraprocedural escape memo for non-interop `fresh_result_site` containers (`#142`).
    pub(super) fresh_site_escaped_memo: RefCell<DetHashMap<InstId, bool>>,
    /// Callback-gap counters: call
    /// sites whose callback summary applied AND the callback value
    /// resolved to at least one user body.
    gap_resolved: usize,
    /// Callback-gap sites whose callback value did NOT resolve —
    /// the honest fallback (mini-gap tag only; gap.rs module docs).
    gap_unresolved: usize,
    /// Packed `FuncId::index() -> bool` set of non-empty functions that directly
    /// contain a `0 -> d` source trigger (`#99`).
    direct_zero_sources: FuncBitSet,
    /// Packed `FuncId::index() -> bool` backward-then-forward reachable function set
    /// from `initial_seeds` (`direct_zero_sources ∪ param_seeds ∪ harness.fid`; `#98`).
    active_funcs: FuncBitSet,
    /// Packed `FuncId::index() -> bool` backward caller cone of functions that
    /// can generate `0 -> d` taint facts across `callgraph ∪ gap_edges`.
    zero_needed: FuncBitSet,
    /// Call-site instructions across which `call_flow_out` has transferred at least
    /// one `Fact::Taint` (activates `EntryRoot::UserCall` roots in `ChannelObserverIndex`).
    pub(super) pending_user_call_insts: RefCell<DetHashSet<InstId>>,
    /// Precomputed synthetic lifecycle harness call and allocation-site guard.
    harness: Box<HarnessGuard>,
    /// Reverse callback-gap caller index (`callee FuncId -> caller FuncIds`).
    rev_gap_callers: HashMap<FuncId, Vec<FuncId>>,
    /// Reverse callback-gap call-site index (`callee FuncId -> call InstIds`).
    rev_gap_call_insts: HashMap<FuncId, Vec<InstId>>,
    /// One-time lazy index `(src_cid, src_slot) -> Vec<FuncId>` of functions
    /// reading `TaintBase::ModuleVar(src_cid, src_slot)` directly or via ES links.
    module_slot_users: RefCell<Option<ModuleSlotUsers>>,
    /// Lazily memoized `(src_cid, src_slot) -> FuncBitSet` of functions that can
    /// transitively reach a module-variable reader of `(src_cid, src_slot)`.
    module_var_readers: RefCell<DetHashMap<(ClassId, u32), FuncBitSet>>,
    /// One-time lazy index of functions reading named or dynamic globals (`#78`).
    global_reader_index: RefCell<Option<GlobalReaderIndex>>,
    /// Lazily memoized `sym -> FuncBitSet` of functions that can transitively
    /// reach a global reader of `sym`.
    global_readers: RefCell<DetHashMap<Sym, FuncBitSet>>,
    /// One-time lazy heap-site dereference index across all rungs (`0`/`1`/`2`),
    /// with precomputed `O(1)` `unknown_deref_cone` and `imprecise_lex_cone`.
    heap_site_index: RefCell<Option<HeapSiteIndex>>,
    /// Lazily memoized `site_iid -> FuncBitSet` backward caller cone of `HeapSiteIndex::by_site`.
    heap_site_cone: RefCell<DetHashMap<InstId, FuncBitSet>>,
    /// Lazily memoized `site_iid -> FuncBitSet` backward caller cone of `HeapSiteIndex::sink_or_sum_by_site`.
    sink_or_sum_site_cone: RefCell<DetHashMap<InstId, FuncBitSet>>,
    /// Lazily memoized `site_iid -> FuncBitSet` backward caller cone stopping at `inst_func(site)`.
    outside_site_cone: RefCell<DetHashMap<InstId, FuncBitSet>>,
    /// One-time lazy `Op::GetLexVar` reader index over `active_funcs` (`#99`).
    lex_env_reader_index: RefCell<Option<LexEnvReaderIndex>>,
    /// Memoized transitive lexical-descendant bitsets per `owner: FuncId` (`#99`).
    lex_descendants_memo: RefCell<HashMap<FuncId, FuncBitSet>>,
    /// Memoized non-outliving local lexical-env downward call scope per `owner: FuncId` (`#99`).
    owner_local_env_scope_memo: RefCell<HashMap<FuncId, Option<FuncBitSet>>>,
    /// Lazily memoized `(site_iid, slot_opt) -> FuncBitSet` slot-aware lexical-env reader cone (`#99`).
    outside_env_slot_cone: RefCell<HashMap<(InstId, Option<u16>), FuncBitSet>>,
    /// One-time lazy escape index for non-harness `Heap(sites)` facts crossing the lifecycle harness.
    harness_heap_escape: RefCell<Option<HarnessHeapEscape>>,
    /// Lazily memoized `FuncBitSet` backward caller cone of `Op::GetLexVar` readers.
    lex_var_readers: RefCell<Option<FuncBitSet>>,
    /// One-time lazy index of functions touching named/dynamic properties.
    prop_touch_index: RefCell<Option<PropTouchIndex>>,
    /// Lazily memoized `prop_sym -> FuncBitSet` backward caller cone of `prop_touch_index`.
    prop_touch_cone: RefCell<DetHashMap<Sym, FuncBitSet>>,
    /// Lazily memoized `prop_sym -> FuncBitSet` backward caller cone of property readers.
    prop_read_cone: RefCell<DetHashMap<Sym, FuncBitSet>>,
    /// Lazily memoized `prop_sym -> FuncBitSet` backward caller cone of unknown-receiver named readers.
    prop_unknown_cone: RefCell<DetHashMap<Sym, FuncBitSet>>,
    /// Lazily memoized `prop_sym -> FuncBitSet` backward caller cone of named property writers.
    prop_write_cone: RefCell<DetHashMap<Sym, FuncBitSet>>,
    /// One-time lazy `FuncId::index() -> u16` bitmask of `this` (bit `0`) and positional
    /// formals `0..15` (bits `1..16`) that may return or escape (`#98`, `#99`).
    param_ret_or_esc: RefCell<Option<Box<[u16]>>>,
    /// One-time lazy `(to_json_sites, object_proto_has_to_json)` cache for `JSON.stringify`.
    to_json_hazard: RefCell<Option<(HashSet<InstId>, bool)>>,
    /// Lazily memoized `caller_fid -> (backward_caller_ancestors, reaches_harness)`.
    caller_ancestors: RefCell<HashMap<FuncId, (FuncBitSet, bool)>>,
    /// Memoized `(caller_fid, owner_callee_or_max, source_fact_id) -> observable` answers.
    caller_obs_memo: RefCell<DetHashMap<(FuncId, u32, u32), bool>>,
    /// Memoized `(callee_fid, source_fact_id) -> bool` callee-owned `Heap` exit blocks (`#99`).
    state_leave_owner_memo: RefCell<DetHashMap<(FuncId, u32), bool>>,
    /// Dense `InstId::index() -> u8` memo of intraprocedural SSA escape classification
    /// (`0 = uncomputed`, `1 = DirectOnly`, `2 = ContainerOnly`, `3 = Escapes`; `#99`).
    site_local_escape_memo: RefCell<Vec<u8>>,
    /// Dense `InstId::index() -> u8` memo of `site_can_exit_to_harness`
    /// (`0 = uncomputed`, `1 = false`, `2 = true`; `#99`).
    pub(super) site_exit_harness_memo: RefCell<Vec<u8>>,
    /// Lazily memoized upward/global escape classification per heap site (`#78`, `#84`).
    site_upward_escape_memo: RefCell<HashMap<InstId, bool>>,
    /// One-time lazy map `param_vid -> (owning FuncId, param_index)`.
    param_owner: RefCell<Option<DetHashMap<ValueId, (FuncId, usize)>>>,
    /// Memoized closed caller-argument site set for formal parameters (`#78`, `#84`).
    closed_param_memo: RefCell<DetHashMap<ValueId, Option<AllocSiteSet>>>,
    /// Lazily memoized sorted raw candidate heap sites written directly to each reactive channel `Sym`.
    raw_channel_write_sites_memo: RefCell<DetHashMap<Sym, Box<[InstId]>>>,
    /// Lazily memoized domain/context union heap sites for wildcard `want` (`channel_any_sym` / `CONTEXT_ANY_SYM`).
    channel_write_sites_memo: RefCell<DetHashMap<Sym, Box<[InstId]>>>,
    /// Memoized closed-caller-aware dynamic property-key classification (`#98`),
    /// retained across [`Self::shrink_for_path_replay`] for witness-replay exactness.
    dyn_key_memo: RefCell<DetHashMap<ValueId, FieldKey>>,
    /// Lazy whole-module write/sealing pre-index backing `classify_dyn_prop_key_precise` (`#98`).
    dyn_key_writes: RefCell<Option<DynKeyWriteIndex>>,
    /// Lazy whole-module closed class/method/singleton dispatch index (`#84`, `#97`, `#98`).
    closed_dispatch: RefCell<Option<Arc<ClosedDispatchIndex>>>,
    /// Lazy `G_store_all` Tarjan SCC + per-`(c_all, prop_sym)` store-widening index (`#98`, `#99`).
    store_widen_index: RefCell<Option<store_widen::StoreWidenIndex>>,
    /// Sink-corridor (`S_corridor_safe`), Root-SCC `Zero` seeds, and continuation memos (`#99`).
    corridor_state: Box<CorridorState>,
    /// Precomputed uncaught-exception observer cone and coroutine pairing helpers (`#99`, `#100`).
    uncaught_state: Box<UncaughtState>,
    /// Pre-looked-up `Sym` for `"value"` (used by `Iterator.prototype.{next,return}`; `#99`).
    iter_value_sym: Option<Sym>,
    /// Packed `(checked_bits, result_bits)` memo for `cannot_be_user_heap_site(ValueId)` (`#99`).
    non_heap_val_memo: RefCell<(Vec<u64>, Vec<u64>)>,
    /// Packed `2`-bit-per-`InstId` memo (`0 = unchecked`, `1 = false`, `2 = true`,
    /// `3 = per_callee`) for [`Self::suppress_body_for_exclusive_summary`] (`#99`).
    excl_summary_memo: RefCell<Vec<u64>>,
    /// Lazy per-function sparse relevance index (`#99`).
    func_sparse_index: RefCell<Vec<Option<Box<sparse::FuncSparseIndex>>>>,
    /// Lazy index of `(singleton_site, prop_sym)` pairs with potential `D5` overwrites (`#99`).
    strong_kill_index: RefCell<Option<channel::StrongKillIndex>>,
    /// Lazy whole-module monotone global state channel observer index (`#99`).
    channel_observer_index: RefCell<Option<Box<channel::ChannelObserverIndex>>>,
    /// Test-only toggle disabling sparse intraprocedural jumps for dense-vs-sparse L1 checks.
    disable_sparse_for_test: bool,
    /// `true` after [`Self::shrink_for_path_replay`] drops heavy cone indexes.
    in_path_replay: bool,
}

struct ProblemCoreTables {
    global_stores: HashMap<Sym, Vec<ValueId>>,
    has_dyn_global_store: bool,
    exc: indexes::ExceptionIndexes,
    singletons: Option<SingletonSiteClassifier>,
    static_lex_env: Arc<StaticLexEnvIndex>,
    explicit_lex_env: Box<ExplicitLexEnvIndex>,
    private_fields: PrivateFieldIndex,
    reactive_model: Arc<ReactiveModelIndex>,
    facts: Option<Arc<ModuleFacts>>,
    reactive: Box<ReactiveTaintIndex>,
    func_has_return: FuncBitSet,
    func_is_main_0: FuncBitSet,
    func_has_super_forward_args: FuncBitSet,
    variadic_ops: VariadicOpsMap,
    coroutine_idx: Arc<CoroutineIndex>,
    harness: Box<HarnessGuard>,
}

struct ProblemSourceSeeds {
    param_seeds: Vec<(FuncId, Vec<ValueId>)>,
    global_sources: HashMap<Sym, u8>,
    call_return_sources: BTreeSet<InstId>,
    source_cb_edges: BTreeMap<InstId, Vec<FuncId>>,
    module_import_sources: HashMap<(ClassId, u32), Option<Vec<Sym>>>,
    namespace_import_sources: HashMap<(ClassId, u32), Option<Vec<Sym>>>,
    require_module_sources: HashMap<InstId, Option<Vec<Sym>>>,
    require_module_edges: BTreeMap<InstId, Vec<FuncId>>,
    sink_leaves: HashSet<String>,
}

#[inline(never)]
fn empty_boxed_reactive() -> Box<ReactiveTaintIndex> {
    Box::default()
}

#[inline(never)]
fn clone_boxed_reactive(src: &ReactiveTaintIndex) -> Box<ReactiveTaintIndex> {
    Box::new(src.clone())
}

#[inline(never)]
fn wrap_boxed_oracle(oracle: Box<Oracle<'_>>) -> Box<RefCell<Oracle<'_>>> {
    Box::new(RefCell::new(*oracle))
}

struct DenseProblemMemoVecs {
    value_keep_flag: RefCell<Vec<u8>>,
    func_alias_loads: RefCell<Vec<Option<Box<FuncAliasLoads>>>>,
    site_local_escape_memo: RefCell<Vec<u8>>,
    non_heap_val_memo: RefCell<(Vec<u64>, Vec<u64>)>,
    excl_summary_memo: RefCell<Vec<u64>>,
    func_sparse_index: RefCell<Vec<Option<Box<sparse::FuncSparseIndex>>>>,
}

#[inline(never)]
fn build_dense_problem_memo_vecs(
    n_funcs: usize,
    n_vals: usize,
    n_insts: usize,
) -> Box<DenseProblemMemoVecs> {
    let mut alias_loads_init = Vec::with_capacity(n_funcs);
    alias_loads_init.resize_with(n_funcs, || None);
    let mut sparse_index_init = Vec::with_capacity(n_funcs);
    sparse_index_init.resize_with(n_funcs, || None);
    let value_words = n_vals.div_ceil(64);
    Box::new(DenseProblemMemoVecs {
        value_keep_flag: RefCell::new(vec![0u8; n_vals]),
        func_alias_loads: RefCell::new(alias_loads_init),
        site_local_escape_memo: RefCell::new(vec![0u8; n_insts]),
        non_heap_val_memo: RefCell::new((vec![0u64; value_words], vec![0u64; value_words])),
        excl_summary_memo: RefCell::new(vec![0u64; n_insts.div_ceil(32)]),
        func_sparse_index: RefCell::new(sparse_index_init),
    })
}

#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "internal cold reactive-taint builder keeping ReactiveTaintIndex off caller stack"
)]
fn build_boxed_reactive_taint(
    module: &Module,
    links: &ModuleLinkTable,
    prop_stores: &ClassPropStores,
    static_lex_env: &Arc<StaticLexEnvIndex>,
    reactive_model: &Arc<ReactiveModelIndex>,
    facts: Option<&ModuleFacts>,
    callgraph: &CallGraph,
    oracle: &Oracle<'_>,
    registry: &SummaryRegistry,
    global_stores: &HashMap<Sym, Vec<ValueId>>,
    has_dyn_global_store: bool,
    harness_func: Option<FuncId>,
    config: &TaintConfig,
) -> Box<ReactiveTaintIndex> {
    Box::new(match config.platform_model.as_deref() {
        Some(model) => model.build_reactive_taint(&ReactiveTaintBuildCtx {
            module,
            links,
            prop_stores,
            static_lex_env,
            reactive_model,
            facts,
            callgraph,
            oracle,
            registry,
            global_stores,
            has_dyn_global_store,
            harness_func,
        }),
        None => ReactiveTaintIndex::from_reactive_model_bridges(module, reactive_model),
    })
}

#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "internal cold table builder isolating pre-IFDS module indexes into a small frame"
)]
fn build_problem_core_tables(
    module: &Module,
    links: &ModuleLinkTable,
    prop_stores: &ClassPropStores,
    callgraph: &CallGraph,
    oracle: &Oracle<'_>,
    registry: &SummaryRegistry,
    config: &TaintConfig,
    harness_func: Option<FuncId>,
    reactive_model: Option<Arc<ReactiveModelIndex>>,
    static_lex_env: Option<Arc<StaticLexEnvIndex>>,
    facts: Option<Arc<ModuleFacts>>,
) -> Box<ProblemCoreTables> {
    let valid_facts = facts.filter(|f| f.matches_module(module));
    let (global_stores, has_dyn_global_store) = build_global_stores_map(module);
    let exc = build_exception_indexes(module);
    let singletons =
        match oracle {
            Oracle::Rung2(..) => None,
            Oracle::Rung0(_) | Oracle::Rung1(..) => Some(
                SingletonSiteClassifier::build_with_links(module, links, callgraph, harness_func),
            ),
        };
    let static_lex_env = static_lex_env
        .or_else(|| valid_facts.as_ref().map(|f| Arc::clone(f.static_lex_env())))
        .unwrap_or_else(|| Arc::new(StaticLexEnvIndex::build(module, links)));
    let explicit_lex_env = Box::new(ExplicitLexEnvIndex::build(module, links));
    let private_fields =
        PrivateFieldIndex::build(module, links, &static_lex_env, &explicit_lex_env);
    let reactive_model = reactive_model
        .or_else(|| {
            valid_facts
                .as_ref()
                .and_then(|f| f.reactive_model().cloned())
        })
        .unwrap_or_else(|| {
            Arc::new(match config.platform_model.as_deref() {
                Some(model) => {
                    model.build_reactive_model_with_lex_env(module, links, &static_lex_env)
                }
                None => ReactiveModelIndex::from_es_accessors_with_links_and_lex_env(
                    module,
                    links,
                    &static_lex_env,
                ),
            })
        });
    let reactive = build_boxed_reactive_taint(
        module,
        links,
        prop_stores,
        &static_lex_env,
        &reactive_model,
        valid_facts.as_deref(),
        callgraph,
        oracle,
        registry,
        &global_stores,
        has_dyn_global_store,
        harness_func,
        config,
    );
    let coroutine_idx = match valid_facts.as_ref() {
        Some(f) => Arc::clone(f.coroutines()),
        None => Arc::new(CoroutineIndex::build(module)),
    };
    Box::new(ProblemCoreTables {
        global_stores,
        has_dyn_global_store,
        exc,
        singletons,
        static_lex_env,
        explicit_lex_env,
        private_fields,
        reactive_model,
        facts: valid_facts,
        reactive,
        func_has_return: build_func_has_return(module),
        func_is_main_0: build_func_is_main_0(module),
        func_has_super_forward_args: build_func_has_super_forward_args(module),
        variadic_ops: build_variadic_ops_index(module),
        coroutine_idx,
        harness: Box::new(build_harness_guard(module, harness_func)),
    })
}

#[inline(never)]
fn build_problem_source_seeds(
    module: &Module,
    links: &ModuleLinkTable,
    prop_stores: &ClassPropStores,
    callgraph: &CallGraph,
    static_dispatch: &StaticDispatchView<'_>,
    oracle: &Oracle<'_>,
    config: &TaintConfig,
) -> Box<ProblemSourceSeeds> {
    let name_rules = config.name_rules();
    let mut param_seeds = Vec::new();
    let global_sources = resolve_global_sources(module, config);
    for spec in &config.sources {
        if let SourceSpec::FunctionParams { name, params } = spec {
            for (fi, f) in module.functions.iter().enumerate() {
                let fn_name_opt = module.sym.resolve(f.name);
                let matched = if name == "*" || fn_name_opt == Some(name.as_str()) {
                    true
                } else if f.dialect == Dialect::StaticArkTS
                    && let Some(fn_name) = fn_name_opt
                {
                    let mut fn_cands = Vec::new();
                    emit_static_class_method_candidates(
                        module,
                        f.class_id,
                        fn_name,
                        f.modifiers.contains(Modifiers::STATIC),
                        f.modifiers.contains(Modifiers::NATIVE),
                        name_rules,
                        &mut fn_cands,
                    );
                    fn_cands.iter().any(|c| c == name)
                } else {
                    false
                };
                if matched {
                    let implicit_this = if f.dialect == Dialect::StaticArkTS
                        && !f.modifiers.contains(Modifiers::STATIC)
                    {
                        1usize
                    } else {
                        0usize
                    };
                    let values: Vec<ValueId> = match params {
                        Some(indices) => indices
                            .iter()
                            .filter_map(|&i| f.params.get(implicit_this + usize::from(i)).copied())
                            .collect(),
                        None => f.params.clone(),
                    };
                    if !values.is_empty() {
                        param_seeds.push((FuncId::new(fi as u32), values));
                    }
                }
            }
        }
    }
    let module_import_sources = resolve_module_import_sources(module, links, config);
    let namespace_import_sources = resolve_namespace_import_sources(module, links, config);
    let require_module_sources = resolve_require_module_sources(module, config);
    let sink_leaves: HashSet<String> = config
        .sinks
        .iter()
        .map(|s| match s {
            SinkSpec::Call { name } => name.rsplit('.').next().unwrap_or(name).to_owned(),
        })
        .collect();

    let call_source_names: HashSet<&str> = config
        .sources
        .iter()
        .filter_map(|s| match s {
            SourceSpec::CallReturn { name } => Some(name.as_str()),
            _ => None,
        })
        .collect();

    let callback_param_specs: Vec<(&str, usize, &[u16])> = config
        .sources
        .iter()
        .filter_map(|s| match s {
            SourceSpec::CallbackParam {
                name,
                callback_arg,
                tainted_params,
            } if !tainted_params.is_empty() => {
                Some((name.as_str(), *callback_arg, tainted_params.as_slice()))
            }
            _ => None,
        })
        .collect();

    let registrars = if config.lifecycle_harness {
        name_rules.map_or(&[][..], PlatformNameRules::jsbridge_registrars)
    } else {
        &[][..]
    };

    let mut call_return_sources = BTreeSet::new();
    let mut source_cb_edges: BTreeMap<InstId, Vec<FuncId>> = BTreeMap::new();
    let mut proxy_bridge_props: Option<ProxyBridgePropIndex> = None;
    if !call_source_names.is_empty() || !callback_param_specs.is_empty() || !registrars.is_empty() {
        let mut wanted_leaves: HashSet<&str> = call_source_names
            .iter()
            .map(|s| s.rsplit('.').next().unwrap_or(s))
            .collect();
        for &(spec_name, _, _) in &callback_param_specs {
            wanted_leaves.insert(spec_name.rsplit('.').next().unwrap_or(spec_name));
        }
        for reg in registrars {
            wanted_leaves.insert(reg.leaf_name);
        }
        for (call, edge) in callgraph.sites() {
            let Some(inst) = module.inst(call) else {
                continue;
            };
            let Some(view) = CallSiteView::from_inst(module, inst) else {
                continue;
            };
            let args = view.explicit_args;
            let resolved_callees = callgraph.callees_of_call_at(call);
            if let Some(callee) = view.callee_val {
                if let Some(leaf_sym) = quick_callee_leaf_sym_with_rules(
                    module,
                    links,
                    prop_stores,
                    name_rules,
                    edge.caller,
                    callee,
                ) {
                    let direct_match = module
                        .sym
                        .resolve(leaf_sym)
                        .map(|s| s.rsplit('.').next().unwrap_or(s))
                        .is_some_and(|l| wanted_leaves.contains(l));
                    let resolved_match = !direct_match
                        && resolved_callees.iter().any(|f| {
                            module
                                .func(*f)
                                .and_then(|fd| module.sym.resolve(fd.name))
                                .map(|n| n.rsplit('.').next().unwrap_or(n))
                                .is_some_and(|l| wanted_leaves.contains(l))
                        });
                    if !direct_match && !resolved_match {
                        continue;
                    }
                }
            } else if name_rules.is_none()
                && let Some(leaf_sym) = static_call_method_leaf_sym(module, &inst.op)
            {
                let direct_match = module
                    .sym
                    .resolve(leaf_sym)
                    .map(|s| s.rsplit('.').next().unwrap_or(s))
                    .is_some_and(|l| wanted_leaves.contains(l));
                let resolved_match = !direct_match
                    && resolved_callees.iter().any(|f| {
                        module
                            .func(*f)
                            .and_then(|fd| module.sym.resolve(fd.name))
                            .map(|n| n.rsplit('.').next().unwrap_or(n))
                            .is_some_and(|l| wanted_leaves.contains(l))
                    });
                if !direct_match && !resolved_match {
                    continue;
                }
            }
            let mut cands: Vec<String> = call_inst_name_candidates_indexed(
                CallInstCandidateCtx {
                    module,
                    links,
                    prop_stores: Some(prop_stores),
                    static_dispatch: Some(static_dispatch),
                    name_rules,
                },
                edge.caller,
                inst,
                resolved_callees,
            );
            for f in resolved_callees {
                if let Some(fd) = module.func(*f)
                    && let Some(n) = module.sym.resolve(fd.name)
                {
                    if fd.dialect == Dialect::StaticArkTS {
                        emit_static_class_method_candidates(
                            module,
                            fd.class_id,
                            n,
                            fd.modifiers.contains(Modifiers::STATIC),
                            fd.modifiers.contains(Modifiers::NATIVE),
                            name_rules,
                            &mut cands,
                        );
                    }
                    if !cands.iter().any(|x| x == n) {
                        cands.push(n.to_owned());
                    }
                }
            }
            if !call_source_names.is_empty()
                && cands.iter().any(|c| call_source_names.contains(c.as_str()))
            {
                call_return_sources.insert(call);
                if let Some(&last_arg) = args.last() {
                    let cb_funcs = gap::resolve_callback_funcs(module, oracle, last_arg, call);
                    if !cb_funcs.is_empty() {
                        source_cb_edges.insert(call, cb_funcs);
                    }
                }
            }
            for &(spec_name, cb_arg_idx, tainted_params) in &callback_param_specs {
                if !cands.iter().any(|c| c == spec_name) {
                    continue;
                }
                let Some(&cb_val) = args.get(cb_arg_idx) else {
                    continue;
                };
                let mut cb_funcs = gap::resolve_callback_funcs(module, oracle, cb_val, call);
                cb_funcs.sort();
                cb_funcs.dedup();
                for cb_fid in cb_funcs {
                    let Some(fd) = module.func(cb_fid) else {
                        continue;
                    };
                    let formals: Vec<ValueId> = match param_binding(module, cb_fid) {
                        ParamBinding::Precise { formal_base, .. } => tainted_params
                            .iter()
                            .filter_map(|&p| fd.params.get(formal_base + usize::from(p)).copied())
                            .collect(),
                        ParamBinding::OverApproxAll => fd.params.clone(),
                    };
                    if !formals.is_empty() {
                        if let Some((_, existing)) =
                            param_seeds.iter_mut().find(|(f, _)| *f == cb_fid)
                        {
                            for v in formals {
                                if !existing.contains(&v) {
                                    existing.push(v);
                                }
                            }
                        } else {
                            let mut deduped = Vec::with_capacity(formals.len());
                            for v in formals {
                                if !deduped.contains(&v) {
                                    deduped.push(v);
                                }
                            }
                            param_seeds.push((cb_fid, deduped));
                        }
                    }
                }
            }
            for reg in registrars {
                if cands.iter().any(|c| c == reg.canonical_callee)
                    && let Some(&proxy_obj) = args.get(reg.proxy_obj_arg)
                {
                    let prop_idx = proxy_bridge_props
                        .get_or_insert_with(|| build_proxy_bridge_prop_index(module));
                    collect_proxy_bridge_seeds(
                        module,
                        oracle,
                        prop_idx,
                        proxy_obj,
                        reg.method_list_arg.and_then(|mi| args.get(mi).copied()),
                        call,
                        &mut param_seeds,
                    );
                }
            }
        }
    }

    let mut require_module_edges: BTreeMap<InstId, Vec<FuncId>> = BTreeMap::new();
    for fd in &module.functions {
        for &b in &fd.blocks {
            let Some(bb) = module.block(b) else { continue };
            for &iid in &bb.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                let Op::RequireModule { specifier } = &inst.op else {
                    continue;
                };
                let info = resolve_require_module_info(
                    module,
                    links,
                    Some(callgraph),
                    iid,
                    *specifier,
                    name_rules,
                );
                let mut cals: Vec<FuncId> = info
                    .entry_funcs
                    .iter()
                    .copied()
                    .filter(|&f| {
                        module
                            .func(f)
                            .is_some_and(|efd| !efd.is_external && !efd.blocks.is_empty())
                    })
                    .collect();
                cals.sort_unstable();
                cals.dedup();
                if !cals.is_empty() {
                    require_module_edges.insert(iid, cals);
                }
                if !call_source_names.is_empty() {
                    let matched_src = call_source_names.contains("require")
                        || info.spec_str.as_deref().is_some_and(|s| {
                            call_source_names.contains(s)
                                || call_source_names.contains(
                                    normalize_specifier_with_rules(s, name_rules).as_ref(),
                                )
                        })
                        || info.entry_funcs.iter().any(|&ef| {
                            module
                                .func(ef)
                                .and_then(|efd| module.sym.resolve(efd.name))
                                .is_some_and(|n| call_source_names.contains(n))
                        });
                    if matched_src {
                        call_return_sources.insert(iid);
                    }
                }
            }
        }
    }

    Box::new(ProblemSourceSeeds {
        param_seeds,
        global_sources,
        call_return_sources,
        source_cb_edges,
        module_import_sources,
        namespace_import_sources,
        require_module_sources,
        require_module_edges,
        sink_leaves,
    })
}

#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "internal boxed struct assembler isolated from pre/post-indexing frames"
)]
fn alloc_raw_boxed_problem<'m>(
    module: &'m Module,
    links: Cow<'m, ModuleLinkTable>,
    prop_stores: Box<ClassPropStores>,
    callgraph: &'m CallGraph,
    static_dispatch: StaticDispatchView<'m>,
    oracle: Box<Oracle<'m>>,
    registry: &'m SummaryRegistry,
    config: &'m TaintConfig,
    core: Box<ProblemCoreTables>,
    seeds: Box<ProblemSourceSeeds>,
) -> Box<TaintProblem<'m>> {
    let n_funcs = module.functions.len();
    let memos = build_dense_problem_memo_vecs(n_funcs, module.values.len(), module.insts.len());
    let oracle = wrap_boxed_oracle(oracle);

    Box::new(TaintProblem {
        module,
        callgraph,
        static_dispatch,
        links,
        prop_stores,
        global_stores: core.global_stores,
        has_dyn_global_store: core.has_dyn_global_store,
        func_handler_exc: core.exc.func_handler_exc,
        protected_handler_edges: core.exc.protected_handler_edges,
        catch_entry_insts: core.exc.catch_entry_insts,
        protected_blocks: core.exc.protected_blocks,
        catch_all_blocks: core.exc.catch_all_blocks,
        singletons: core.singletons,
        static_lex_env: core.static_lex_env,
        explicit_lex_env: core.explicit_lex_env,
        private_fields: core.private_fields,
        reactive_model: Some(core.reactive_model),
        facts: core.facts,
        reactive: core.reactive,
        func_has_return: core.func_has_return,
        func_is_main_0: core.func_is_main_0,
        func_has_super_forward_args: core.func_has_super_forward_args,
        liveness: LocalLiveness::new(n_funcs),
        value_keep_flag: memos.value_keep_flag,
        func_alias_loads: memos.func_alias_loads,
        value_alias_loads: RefCell::default(),
        oracle,
        throw_replay_sites: HashMap::new(),
        registry,
        config,
        sink_leaves: seeds.sink_leaves,
        sink_call_sites: FuncBitSet::default(),
        variadic_ops: core.variadic_ops,
        param_seeds: seeds.param_seeds,
        global_sources: seeds.global_sources,
        call_return_sources: seeds.call_return_sources,
        source_cb_edges: seeds.source_cb_edges,
        module_import_sources: seeds.module_import_sources,
        namespace_import_sources: seeds.namespace_import_sources,
        require_module_sources: seeds.require_module_sources,
        require_module_edges: seeds.require_module_edges,
        coroutine_idx: core.coroutine_idx,
        site_class: RefCell::default(),
        peek_site_class: RefCell::default(),
        counted: RefCell::default(),
        applied: RefCell::default(),
        applied_seen: RefCell::default(),
        proto_memo: RefCell::default(),
        gap_edges: BTreeMap::new(),
        gap_call_sites: DetHashSet::default(),
        fresh_memo: RefCell::default(),
        fresh_site_escaped_memo: RefCell::default(),
        gap_resolved: 0,
        gap_unresolved: 0,
        direct_zero_sources: FuncBitSet::default(),
        active_funcs: FuncBitSet::default(),
        zero_needed: FuncBitSet::default(),
        pending_user_call_insts: RefCell::default(),
        harness: core.harness,
        rev_gap_callers: HashMap::new(),
        rev_gap_call_insts: HashMap::new(),
        module_slot_users: RefCell::default(),
        module_var_readers: RefCell::default(),
        global_reader_index: RefCell::default(),
        global_readers: RefCell::default(),
        heap_site_index: RefCell::default(),
        heap_site_cone: RefCell::default(),
        sink_or_sum_site_cone: RefCell::default(),
        outside_site_cone: RefCell::default(),
        lex_env_reader_index: RefCell::default(),
        lex_descendants_memo: RefCell::default(),
        owner_local_env_scope_memo: RefCell::default(),
        outside_env_slot_cone: RefCell::default(),
        harness_heap_escape: RefCell::default(),
        lex_var_readers: RefCell::default(),
        prop_touch_index: RefCell::default(),
        prop_touch_cone: RefCell::default(),
        prop_read_cone: RefCell::default(),
        prop_unknown_cone: RefCell::default(),
        prop_write_cone: RefCell::default(),
        param_ret_or_esc: RefCell::default(),
        to_json_hazard: RefCell::default(),
        caller_ancestors: RefCell::default(),
        caller_obs_memo: RefCell::default(),
        state_leave_owner_memo: RefCell::default(),
        site_local_escape_memo: memos.site_local_escape_memo,
        site_exit_harness_memo: RefCell::default(),
        site_upward_escape_memo: RefCell::default(),
        param_owner: RefCell::default(),
        closed_param_memo: RefCell::default(),
        raw_channel_write_sites_memo: RefCell::default(),
        channel_write_sites_memo: RefCell::default(),
        dyn_key_memo: RefCell::default(),
        dyn_key_writes: RefCell::default(),
        closed_dispatch: RefCell::default(),
        store_widen_index: RefCell::default(),
        corridor_state: Box::default(),
        uncaught_state: Box::default(),
        iter_value_sym: module.sym.get("value"),
        non_heap_val_memo: memos.non_heap_val_memo,
        excl_summary_memo: memos.excl_summary_memo,
        func_sparse_index: memos.func_sparse_index,
        strong_kill_index: RefCell::default(),
        channel_observer_index: RefCell::default(),
        disable_sparse_for_test: false,
        in_path_replay: false,
    })
}

impl<'m> TaintProblem<'m> {
    /// Build the problem over `module`. Source specs that name functions
    /// are resolved against [`erek_ir::FunctionData::name`]; global-load
    /// source names are interned into the module's symbol table copy —
    /// interning is by string equality, so a spec for a name the module
    /// never mentions simply never fires (the local table internment is
    /// keyed on the same strings via a side table below).
    pub fn new(
        module: &'m Module,
        callgraph: &'m CallGraph,
        oracle: Oracle<'m>,
        registry: &'m SummaryRegistry,
        config: &'m TaintConfig,
    ) -> Self {
        let policy_chain = config.platform_model.as_deref().map_or(
            SpecifierPolicyChain::STANDARD,
            AnalysisPlatform::specifier_policy_chain,
        );
        let links = ModuleLinkTable::build_with_policy_chain(module, None, policy_chain);
        Self::new_with_links(module, links, callgraph, oracle, registry, config)
    }

    /// Build the problem reusing a precomputed [`ModuleLinkTable`].
    pub fn new_with_links(
        module: &'m Module,
        links: ModuleLinkTable,
        callgraph: &'m CallGraph,
        oracle: Oracle<'m>,
        registry: &'m SummaryRegistry,
        config: &'m TaintConfig,
    ) -> Self {
        Self::new_with_harness(module, links, callgraph, oracle, registry, config, None)
    }

    /// Build the problem reusing a precomputed [`ModuleLinkTable`] and an explicit
    /// [`erek_analysis::lifecycle::LifecycleHarness::func`] (`D3`).
    pub fn new_with_harness(
        module: &'m Module,
        links: ModuleLinkTable,
        callgraph: &'m CallGraph,
        oracle: Oracle<'m>,
        registry: &'m SummaryRegistry,
        config: &'m TaintConfig,
        harness_func: Option<FuncId>,
    ) -> Self {
        let static_lex_env = Arc::new(StaticLexEnvIndex::build(module, &links));
        let prop_stores = ClassPropStores::build_with_links_and_lex_env(
            module,
            &links,
            Some(Arc::clone(&static_lex_env)),
        );
        Self::new_with_indexed_reactive_and_lex_env(
            module,
            Cow::Owned(links),
            prop_stores,
            callgraph,
            oracle,
            registry,
            config,
            harness_func,
            None,
            Some(static_lex_env),
        )
    }

    /// Build the problem reusing [`ModuleLinkTable`], [`ClassPropStores`], and
    /// explicit `harness_func` (`D3`).
    #[cfg(test)]
    #[expect(
        clippy::too_many_arguments,
        reason = "internal constructor accepting prebuilt module indexes and harness handle"
    )]
    pub(crate) fn new_with_indexed(
        module: &'m Module,
        links: Cow<'m, ModuleLinkTable>,
        prop_stores: ClassPropStores,
        callgraph: &'m CallGraph,
        oracle: Oracle<'m>,
        registry: &'m SummaryRegistry,
        config: &'m TaintConfig,
        harness_func: Option<FuncId>,
    ) -> Self {
        Self::new_with_indexed_and_reactive(
            module,
            links,
            prop_stores,
            callgraph,
            oracle,
            registry,
            config,
            harness_func,
            None,
        )
    }

    /// Build the problem reusing [`ModuleLinkTable`], [`ClassPropStores`],
    /// `harness_func`, and an optional prebuilt [`ReactiveModelIndex`].
    #[cfg(test)]
    #[expect(
        clippy::too_many_arguments,
        reason = "internal constructor accepting prebuilt module indexes, harness handle, and reactive model"
    )]
    pub(crate) fn new_with_indexed_and_reactive(
        module: &'m Module,
        links: Cow<'m, ModuleLinkTable>,
        prop_stores: ClassPropStores,
        callgraph: &'m CallGraph,
        oracle: Oracle<'m>,
        registry: &'m SummaryRegistry,
        config: &'m TaintConfig,
        harness_func: Option<FuncId>,
        reactive_model: Option<Arc<ReactiveModelIndex>>,
    ) -> Self {
        Self::new_with_indexed_reactive_and_lex_env(
            module,
            links,
            prop_stores,
            callgraph,
            oracle,
            registry,
            config,
            harness_func,
            reactive_model,
            None,
        )
    }

    /// Build the problem reusing [`ModuleLinkTable`], [`ClassPropStores`],
    /// `harness_func`, [`ReactiveModelIndex`], and an optional shared [`StaticLexEnvIndex`].
    #[expect(
        clippy::too_many_arguments,
        reason = "internal constructor accepting prebuilt module indexes, harness handle, reactive model, and static lex env"
    )]
    pub(crate) fn new_with_indexed_reactive_and_lex_env(
        module: &'m Module,
        links: Cow<'m, ModuleLinkTable>,
        prop_stores: ClassPropStores,
        callgraph: &'m CallGraph,
        oracle: Oracle<'m>,
        registry: &'m SummaryRegistry,
        config: &'m TaintConfig,
        harness_func: Option<FuncId>,
        reactive_model: Option<Arc<ReactiveModelIndex>>,
        static_lex_env: Option<Arc<StaticLexEnvIndex>>,
    ) -> Self {
        *Self::new_boxed_with_indexed_reactive_and_lex_env(
            module,
            links,
            Box::new(prop_stores),
            callgraph,
            Box::new(oracle),
            registry,
            config,
            harness_func,
            reactive_model,
            static_lex_env,
        )
    }

    /// Heap-allocate [`TaintProblem`] directly without materializing a `50+ KiB`
    /// composite frame on the call stack in `-O0` debug builds.
    #[inline(never)]
    #[expect(
        clippy::too_many_arguments,
        reason = "internal boxed constructor accepting prebuilt module indexes, harness handle, reactive model, and static lex env"
    )]
    pub(crate) fn new_boxed_with_indexed_reactive_and_lex_env(
        module: &'m Module,
        links: Cow<'m, ModuleLinkTable>,
        prop_stores: Box<ClassPropStores>,
        callgraph: &'m CallGraph,
        oracle: Box<Oracle<'m>>,
        registry: &'m SummaryRegistry,
        config: &'m TaintConfig,
        harness_func: Option<FuncId>,
        reactive_model: Option<Arc<ReactiveModelIndex>>,
        static_lex_env: Option<Arc<StaticLexEnvIndex>>,
    ) -> Box<Self> {
        match Self::try_new_boxed_with_indexed_reactive_and_lex_env(
            module,
            links,
            prop_stores,
            callgraph,
            oracle,
            registry,
            config,
            harness_func,
            reactive_model,
            static_lex_env,
            None,
        ) {
            Ok(problem) => problem,
            Err(_) => unreachable!("uncancelled TaintProblem construction cannot fail"),
        }
    }

    /// Fallible, cancellable counterpart to [`Self::new_boxed_with_indexed_reactive_and_lex_env`].
    #[inline(never)]
    #[expect(
        clippy::too_many_arguments,
        reason = "internal boxed constructor accepting prebuilt module indexes, harness handle, reactive model, static lex env, and cancel token"
    )]
    pub(crate) fn try_new_boxed_with_indexed_reactive_and_lex_env(
        module: &'m Module,
        links: Cow<'m, ModuleLinkTable>,
        prop_stores: Box<ClassPropStores>,
        callgraph: &'m CallGraph,
        oracle: Box<Oracle<'m>>,
        registry: &'m SummaryRegistry,
        config: &'m TaintConfig,
        harness_func: Option<FuncId>,
        reactive_model: Option<Arc<ReactiveModelIndex>>,
        static_lex_env: Option<Arc<StaticLexEnvIndex>>,
        cancel: Option<&erek_analysis::CancelToken>,
    ) -> Result<Box<Self>, erek_analysis::ExecutionError> {
        Self::try_new_boxed_with_facts(
            module,
            links,
            prop_stores,
            callgraph,
            oracle,
            registry,
            config,
            harness_func,
            reactive_model,
            static_lex_env,
            None,
            cancel,
        )
    }

    /// Fallible, cancellable boxed constructor reusing a frozen [`ModuleFacts`]
    /// bundle across coroutine, lexical-environment, reactive, and closed-dispatch
    /// indexing.
    #[inline(never)]
    #[expect(
        clippy::too_many_arguments,
        reason = "internal boxed constructor accepting prebuilt module indexes, harness handle, reactive model, static lex env, module facts, and cancel token"
    )]
    pub(crate) fn try_new_boxed_with_facts(
        module: &'m Module,
        links: Cow<'m, ModuleLinkTable>,
        prop_stores: Box<ClassPropStores>,
        callgraph: &'m CallGraph,
        oracle: Box<Oracle<'m>>,
        registry: &'m SummaryRegistry,
        config: &'m TaintConfig,
        harness_func: Option<FuncId>,
        reactive_model: Option<Arc<ReactiveModelIndex>>,
        static_lex_env: Option<Arc<StaticLexEnvIndex>>,
        facts: Option<Arc<ModuleFacts>>,
        cancel: Option<&erek_analysis::CancelToken>,
    ) -> Result<Box<Self>, erek_analysis::ExecutionError> {
        crate::driver::check_cancel(cancel)?;
        let harness_func = harness_func.or_else(|| {
            module
                .functions
                .iter()
                .position(|fd| fd.role == FuncRole::SyntheticHarness)
                .map(|i| FuncId::new(i as u32))
        });
        let core = build_problem_core_tables(
            module,
            &links,
            &prop_stores,
            callgraph,
            &oracle,
            registry,
            config,
            harness_func,
            reactive_model,
            static_lex_env,
            facts,
        );
        crate::driver::check_cancel(cancel)?;
        let static_dispatch = callgraph.static_dispatch_for(module);
        let seeds = build_problem_source_seeds(
            module,
            &links,
            &prop_stores,
            callgraph,
            &static_dispatch,
            &oracle,
            config,
        );
        crate::driver::check_cancel(cancel)?;
        let mut problem = alloc_raw_boxed_problem(
            module,
            links,
            prop_stores,
            callgraph,
            static_dispatch,
            oracle,
            registry,
            config,
            core,
            seeds,
        );
        problem.try_finalize_boxed_problem(cancel)?;
        Ok(problem)
    }

    #[inline(never)]
    fn try_finalize_boxed_problem(
        &mut self,
        cancel: Option<&erek_analysis::CancelToken>,
    ) -> Result<(), erek_analysis::ExecutionError> {
        let module = self.module;
        let callgraph = self.callgraph;
        let config = self.config;
        // Eager gap scan (gap.rs): static edges, counter-free.
        let (mut edges, resolved, unresolved) = self.scan_gap_edges();
        crate::driver::check_cancel(cancel)?;
        for (call, cb_funcs) in &self.source_cb_edges {
            let entry = edges.entry(*call).or_default();
            for &f in cb_funcs {
                if !entry.contains(&f) {
                    entry.push(f);
                }
            }
            entry.sort();
        }
        let build_rev_gap = |edges_map: &BTreeMap<InstId, Vec<FuncId>>, links: &ModuleLinkTable| {
            let mut callers: HashMap<FuncId, Vec<FuncId>> = HashMap::new();
            let mut insts: HashMap<FuncId, Vec<InstId>> = HashMap::new();
            for (&call_iid, callees) in edges_map {
                if let Some(inst) = module.inst(call_iid)
                    && let Some(caller_fid) = links.func_of_block(inst.block)
                {
                    for &cb in callees {
                        callers.entry(cb).or_default().push(caller_fid);
                        insts.entry(cb).or_default().push(call_iid);
                    }
                }
            }
            (callers, insts)
        };
        {
            let mut reactive = std::mem::replace(&mut self.reactive, empty_boxed_reactive());
            reactive.prune_body_resolved_calls_with_completeness(
                self.reactive_model.as_deref(),
                |iid| self.call_has_body_callee(iid),
                |iid| {
                    self.callgraph.edge_at(iid).is_some_and(|edge| {
                        edge.resolution_complete
                            && self
                                .callgraph
                                .callees_of_call_at(iid)
                                .iter()
                                .chain(self.require_module_edges.get(&iid).into_iter().flatten())
                                .all(|&f| {
                                    self.module
                                        .func(f)
                                        .is_some_and(|fd| !fd.is_external && !fd.blocks.is_empty())
                                })
                    })
                },
            );
            reactive.rebuild_derived_channel_tables();
            reactive.rebuild_call_bits(module.insts.len());
            self.reactive = reactive;
        }
        if let Some(model) = config.platform_model.as_deref() {
            let (pre_callers, pre_insts) = build_rev_gap(&edges, &self.links);
            self.gap_call_sites = edges.keys().copied().collect();
            self.rev_gap_callers = pre_callers;
            self.rev_gap_call_insts = pre_insts;
            let mut next_reactive = clone_boxed_reactive(&self.reactive);
            let view_ctx = ReactiveTaintViewCtx::new(self);
            model.populate_reactive_view_edges(&view_ctx, &mut next_reactive, &mut edges);
            self.reactive = next_reactive;
        }
        let (rev_gap_callers, rev_gap_call_insts) = build_rev_gap(&edges, &self.links);
        self.harness
            .finalize_call_routing(module, &self.links, callgraph, &edges);
        self.gap_call_sites = edges.keys().copied().collect();
        self.gap_edges = edges;
        self.rev_gap_callers = rev_gap_callers;
        self.rev_gap_call_insts = rev_gap_call_insts;
        self.gap_resolved = resolved;
        self.gap_unresolved = unresolved;
        self.try_ensure_closed_dispatch(cancel)?;
        crate::driver::check_cancel(cancel)?;
        self.direct_zero_sources = self.compute_direct_zero_sources();
        self.specialize_thin_channel_wrappers();
        self.finalize_reactive_tables();
        crate::driver::check_cancel(cancel)?;
        {
            let mut nh_memo = self.non_heap_val_memo.borrow_mut();
            nh_memo.0.fill(0);
            nh_memo.1.fill(0);
            let mut excl_memo = self.excl_summary_memo.borrow_mut();
            excl_memo.fill(0);
            for &cs in &self.reactive.specialized_thin_channel_calls {
                let idx = cs.index();
                if let Some(w) = excl_memo.get_mut(idx >> 5) {
                    let shift = (idx & 31) * 2;
                    *w = (*w & !(3u64 << shift)) | (2u64 << shift);
                }
            }
        }
        self.active_funcs = self.compute_active_funcs();
        self.zero_needed = self.compute_zero_needed();
        self.sink_call_sites = self.build_sink_call_sites();
        crate::driver::check_cancel(cancel)?;
        self.init_uncaught_state();
        self.init_corridor_and_root_seeds();
        crate::driver::check_cancel(cancel)
    }

    #[inline]
    pub(crate) fn module(&self) -> &'m Module {
        self.module
    }

    #[inline]
    pub(crate) fn static_lex_env(&self) -> &StaticLexEnvIndex {
        &self.static_lex_env
    }

    #[inline]
    pub(crate) fn reactive_model(&self) -> Option<&ReactiveModelIndex> {
        self.reactive_model.as_deref()
    }

    #[inline]
    pub(crate) fn facts(&self) -> Option<&ModuleFacts> {
        self.facts.as_deref()
    }

    #[inline]
    pub(crate) fn callgraph(&self) -> &'m CallGraph {
        self.callgraph
    }

    #[inline]
    pub(crate) fn oracle_ref(&self) -> Ref<'_, Oracle<'m>> {
        self.oracle.borrow()
    }

    #[inline]
    pub(crate) fn registry(&self) -> &'m SummaryRegistry {
        self.registry
    }

    #[inline]
    pub(crate) fn global_stores(&self) -> &HashMap<Sym, Vec<ValueId>> {
        &self.global_stores
    }

    #[inline]
    pub(crate) fn harness_fid(&self) -> Option<FuncId> {
        self.harness.fid
    }

    #[inline]
    pub(super) fn name_rules(&self) -> Option<&'m dyn PlatformNameRules> {
        self.config.name_rules()
    }

    #[cfg(test)]
    pub(crate) fn set_disable_sparse_for_test(&mut self, disable: bool) {
        self.disable_sparse_for_test = disable;
    }

    #[cfg(test)]
    pub(crate) fn clear_closed_dispatch_for_test(&self) {
        *self.closed_dispatch.borrow_mut() = None;
    }

    #[inline]
    pub(crate) fn is_sink_call_site(&self, call: InstId) -> bool {
        self.sink_call_sites.get(call.index())
    }

    #[inline]
    pub(crate) fn is_modeled_reactive_call(&self, call: InstId) -> bool {
        self.reactive.is_modeled_reactive_call(call)
    }

    #[inline]
    pub(crate) fn require_module_edges(&self) -> &BTreeMap<InstId, Vec<FuncId>> {
        &self.require_module_edges
    }

    /// Release heavy points-to tables, liveness arrays, and cone caches prior to
    /// witness-path index construction (`#78`), retaining only compact replay state
    /// needed by [`Self::return_flow`] and [`Self::call_uncaught_exit_flow`].
    pub(crate) fn shrink_for_path_replay(
        &mut self,
        result: &erek_analysis::dataflow::ifds::IfdsResult<Fact>,
        cancel: Option<&CancelToken>,
    ) -> Result<(), ExecutionError> {
        check_cancel(cancel)?;
        let _ = result.try_has_any_fact_at(InstId::new(0))?;
        let mut reached = FuncBitSet::new(self.module.functions.len());
        let mut reached_list = Vec::new();
        for (idx, &(target_node, _)) in result.reached_node_facts().iter().enumerate() {
            if (idx & 1023) == 0 {
                check_cancel(cancel)?;
            }
            if let Some(inst) = self.module.inst(target_node)
                && let Some(fid) = self.links.func_of_block(inst.block)
                && reached.set(fid.index())
            {
                reached_list.push(fid);
            }
        }
        for (idx, &(_, origin)) in result.global_origins().iter().enumerate() {
            if (idx & 1023) == 0 {
                check_cancel(cancel)?;
            }
            if let Some(inst) = self.module.inst(origin.publisher)
                && let Some(fid) = self.links.func_of_block(inst.block)
                && reached.set(fid.index())
            {
                reached_list.push(fid);
            }
        }
        let zero = Fact::Zero;
        for fid in reached_list {
            check_cancel(cancel)?;
            let Some(fd) = self.module.func(fid) else {
                continue;
            };
            for &b in &fd.blocks {
                let Some(bb) = self.module.block(b) else {
                    continue;
                };
                for &iid in &bb.insts {
                    let Some(inst) = self.module.inst(iid) else {
                        continue;
                    };
                    match &inst.op {
                        op if crate::names::is_call_op(op)
                            || matches!(op, Op::RequireModule { .. }) =>
                        {
                            if !self.site_class.borrow().contains_key(&iid) {
                                let cls = self
                                    .peek_site_class
                                    .borrow()
                                    .get(&iid)
                                    .cloned()
                                    .unwrap_or_else(|| self.compute_class(iid, true).0);
                                self.site_class.borrow_mut().insert(iid, cls);
                            }
                        }
                        Op::LoadPropDyn { key, .. }
                        | Op::StorePropDyn { key, .. }
                        | Op::StoreOwnPropDyn { key, .. } => {
                            let _ = self.classify_dyn_prop_key_precise(*key);
                        }
                        Op::Throw { value }
                        | Op::EtsAsyncOp {
                            kind: erek_ir::op::EtsAsyncKind::Reject,
                            arg: Some(value),
                        } if result.has_non_zero_fact_at(iid, &zero) => {
                            let mut union_sites = self.oracle.borrow().known_sites_at(*value, iid);
                            if let Some(fs) = self.fresh_result_site(*value) {
                                union_sites.insert(fs);
                            }
                            self.throw_replay_sites.insert((iid, *value), union_sites);
                        }
                        _ => {}
                    }
                }
            }
        }
        for (idx, (iid, val)) in self.reactive.replay_operand_pairs().into_iter().enumerate() {
            if (idx & 255) == 0 {
                check_cancel(cancel)?;
            }
            if let Some(inst) = self.module.inst(iid)
                && self
                    .links
                    .func_of_block(inst.block)
                    .is_some_and(|f| reached.get(f.index()))
            {
                let mut union_sites = self.oracle.borrow().known_sites_at(val, iid);
                if let Some(fs) = self.fresh_result_site(val) {
                    union_sites.insert(fs);
                }
                if !union_sites.is_empty() {
                    self.throw_replay_sites.insert((iid, val), union_sites);
                }
            }
        }

        *self.oracle.borrow_mut() = Oracle::Rung0(Rung0AliasOracle::with_links_and_graph(
            self.module,
            &self.links,
            self.callgraph,
            self.harness.fid,
        ));
        self.singletons = None;
        *self.prop_stores = ClassPropStores::default();
        self.global_stores = HashMap::new();
        self.static_lex_env = Arc::new(StaticLexEnvIndex::empty());
        self.private_fields = PrivateFieldIndex::empty();
        self.reactive_model = None;
        self.facts = None;
        self.reactive.shrink_for_path_replay();
        self.coroutine_idx = Arc::new(CoroutineIndex::empty());
        self.variadic_ops = DetHashMap::default();
        self.func_has_super_forward_args = FuncBitSet::default();
        self.liveness.clear();
        *self.value_keep_flag.borrow_mut() = Vec::new();
        *self.non_heap_val_memo.borrow_mut() = (Vec::new(), Vec::new());
        *self.excl_summary_memo.borrow_mut() = Vec::new();
        *self.func_alias_loads.borrow_mut() = Vec::new();
        *self.value_alias_loads.borrow_mut() = DetHashMap::default();
        *self.module_slot_users.borrow_mut() = None;
        *self.module_var_readers.borrow_mut() = DetHashMap::default();
        *self.global_reader_index.borrow_mut() = None;
        *self.global_readers.borrow_mut() = DetHashMap::default();
        *self.heap_site_index.borrow_mut() = None;
        *self.heap_site_cone.borrow_mut() = DetHashMap::default();
        *self.sink_or_sum_site_cone.borrow_mut() = DetHashMap::default();
        *self.outside_site_cone.borrow_mut() = DetHashMap::default();
        *self.lex_env_reader_index.borrow_mut() = None;
        *self.lex_descendants_memo.borrow_mut() = HashMap::new();
        *self.owner_local_env_scope_memo.borrow_mut() = HashMap::new();
        *self.outside_env_slot_cone.borrow_mut() = HashMap::new();
        *self.harness_heap_escape.borrow_mut() = None;
        *self.lex_var_readers.borrow_mut() = None;
        *self.prop_touch_index.borrow_mut() = None;
        *self.prop_touch_cone.borrow_mut() = DetHashMap::default();
        *self.prop_read_cone.borrow_mut() = DetHashMap::default();
        *self.prop_unknown_cone.borrow_mut() = DetHashMap::default();
        *self.prop_write_cone.borrow_mut() = DetHashMap::default();
        *self.param_ret_or_esc.borrow_mut() = None;
        *self.to_json_hazard.borrow_mut() = None;
        *self.caller_ancestors.borrow_mut() = HashMap::new();
        *self.caller_obs_memo.borrow_mut() = DetHashMap::default();
        *self.state_leave_owner_memo.borrow_mut() = DetHashMap::default();
        *self.site_local_escape_memo.borrow_mut() = Vec::new();
        *self.site_exit_harness_memo.borrow_mut() = Vec::new();
        *self.site_upward_escape_memo.borrow_mut() = HashMap::new();
        *self.param_owner.borrow_mut() = None;
        *self.closed_param_memo.borrow_mut() = DetHashMap::default();
        *self.raw_channel_write_sites_memo.borrow_mut() = DetHashMap::default();
        *self.channel_write_sites_memo.borrow_mut() = DetHashMap::default();
        *self.dyn_key_writes.borrow_mut() = None;
        *self.closed_dispatch.borrow_mut() = None;
        *self.store_widen_index.borrow_mut() = None;
        self.corridor_state.clear_for_replay();
        self.uncaught_state.clear_for_replay();
        self.sink_call_sites = FuncBitSet::default();
        *self.func_sparse_index.borrow_mut() = Vec::new();
        *self.strong_kill_index.borrow_mut() = None;
        *self.channel_observer_index.borrow_mut() = None;
        self.protected_blocks = FuncBitSet::default();
        self.catch_all_blocks = FuncBitSet::default();
        self.harness.clear_for_replay();
        self.in_path_replay = true;
        *self.peek_site_class.borrow_mut() = DetHashMap::default();
        *self.proto_memo.borrow_mut() = HashMap::new();
        *self.fresh_memo.borrow_mut() = DetHashMap::default();
        *self.fresh_site_escaped_memo.borrow_mut() = DetHashMap::default();
        *self.counted.borrow_mut() = HashSet::new();
        *self.applied.borrow_mut() = Vec::new();
        *self.applied_seen.borrow_mut() = HashSet::new();
        self.rev_gap_callers = HashMap::new();
        self.direct_zero_sources = FuncBitSet::default();
        self.active_funcs = FuncBitSet::default();
        self.zero_needed = FuncBitSet::default();
        *self.pending_user_call_insts.borrow_mut() = DetHashSet::default();
        check_cancel(cancel)?;
        Ok(())
    }

    /// Compute the sound `FuncBitSet` of functions reachable in `IfdsSolver` from
    /// `initial_seeds` (`direct_zero_sources ∪ param_seeds ∪ harness.fid`), walking
    /// backward callers first (when `follow_returns_past_seeds || seed_all_functions`)
    /// and then forward callees across `callgraph ∪ gap_edges ∪ source_cb_edges` (`#98`).
    fn compute_active_funcs(&self) -> FuncBitSet {
        let n_funcs = self.module.functions.len();
        if self.direct_zero_sources.is_empty() && self.param_seeds.is_empty() {
            return FuncBitSet::new_all_set(n_funcs);
        }
        let mut active = FuncBitSet::new(n_funcs);
        if self.config.seed_all_functions {
            active.or_with(&self.direct_zero_sources);
        }
        for &(fid, _) in &self.param_seeds {
            if let Some(f) = self.module.func(fid)
                && !f.blocks.is_empty()
            {
                let _ = active.set(fid.index());
            }
        }
        if active.is_empty() {
            return FuncBitSet::new_all_set(n_funcs);
        }
        if let Some(hfid) = self.harness.fid
            && let Some(hf) = self.module.func(hfid)
            && !hf.blocks.is_empty()
        {
            let _ = active.set(hfid.index());
        }

        if self.config.follow_returns_past_seeds || self.config.seed_all_functions {
            let mut back_q: VecDeque<FuncId> = VecDeque::new();
            for fi in 0..n_funcs {
                if active.get(fi) {
                    back_q.push_back(FuncId::new(fi as u32));
                }
            }
            let mark_back = |fid: FuncId, act: &mut FuncBitSet, q: &mut VecDeque<FuncId>| {
                if let Some(f) = self.module.func(fid)
                    && !f.blocks.is_empty()
                    && act.set(fid.index())
                {
                    q.push_back(fid);
                }
            };
            while let Some(curr) = back_q.pop_front() {
                for &call_iid in self.callgraph.callers_of(curr) {
                    if let Some(inst) = self.module.inst(call_iid)
                        && let Some(cf) = self.links.func_of_block(inst.block)
                    {
                        mark_back(cf, &mut active, &mut back_q);
                    }
                }
                if let Some(gap_callers) = self.rev_gap_callers.get(&curr) {
                    for &cf in gap_callers {
                        mark_back(cf, &mut active, &mut back_q);
                    }
                }
                for (&req_iid, req_cals) in &self.require_module_edges {
                    if req_cals.contains(&curr)
                        && let Some(inst) = self.module.inst(req_iid)
                        && let Some(cf) = self.links.func_of_block(inst.block)
                    {
                        mark_back(cf, &mut active, &mut back_q);
                    }
                }
            }
        }

        let mut fwd_q: VecDeque<FuncId> = VecDeque::new();
        for fi in 0..n_funcs {
            if active.get(fi) {
                fwd_q.push_back(FuncId::new(fi as u32));
            }
        }
        let mark_fwd = |fid: FuncId, act: &mut FuncBitSet, q: &mut VecDeque<FuncId>| {
            if fid.index() < n_funcs
                && self.module.func(fid).is_some_and(|f| !f.blocks.is_empty())
                && act.set(fid.index())
            {
                q.push_back(fid);
            }
        };
        while let Some(u) = fwd_q.pop_front() {
            let Some(fd) = self.module.func(u) else {
                continue;
            };
            for &b in &fd.blocks {
                let Some(bb) = self.module.block(b) else {
                    continue;
                };
                for &iid in &bb.insts {
                    if !self.module.inst(iid).is_some_and(|i| {
                        crate::names::is_call_op(&i.op) || matches!(i.op, Op::RequireModule { .. })
                    }) {
                        continue;
                    }
                    for &v in self.callgraph.callees_of_call_at(iid) {
                        mark_fwd(v, &mut active, &mut fwd_q);
                    }
                    if let Some(r_cals) = self.require_module_edges.get(&iid) {
                        for &v in r_cals {
                            mark_fwd(v, &mut active, &mut fwd_q);
                        }
                    }
                    if let Some(g_cals) = self.gap_edges.get(&iid) {
                        for &v in g_cals {
                            mark_fwd(v, &mut active, &mut fwd_q);
                        }
                    }
                    if let Some(s_cals) = self.source_cb_edges.get(&iid) {
                        for &v in s_cals {
                            mark_fwd(v, &mut active, &mut fwd_q);
                        }
                    }
                }
            }
        }
        active
    }

    /// Compute the packed set of non-empty functions that directly contain an
    /// intraprocedural or call-site `0 -> d` (`d != Zero`) source trigger (`#99`).
    fn compute_direct_zero_sources(&self) -> FuncBitSet {
        let n_funcs = self.module.functions.len();
        let mut direct = FuncBitSet::new(n_funcs);
        let mut mark_func = |fid: FuncId| {
            if let Some(f) = self.module.func(fid)
                && !f.blocks.is_empty()
            {
                let _ = direct.set(fid.index());
            }
        };

        for &call_iid in &self.call_return_sources {
            if let Some(inst) = self.module.inst(call_iid)
                && let Some(fid) = self.links.func_of_block(inst.block)
            {
                mark_func(fid);
            }
        }
        for &call_iid in self.source_cb_edges.keys() {
            if let Some(inst) = self.module.inst(call_iid)
                && let Some(fid) = self.links.func_of_block(inst.block)
            {
                mark_func(fid);
            }
        }
        for (&req_iid, opt) in &self.require_module_sources {
            if opt.as_ref().is_none_or(|syms| !syms.is_empty())
                && let Some(inst) = self.module.inst(req_iid)
                && let Some(fid) = self.links.func_of_block(inst.block)
            {
                mark_func(fid);
            }
        }
        if !self.global_sources.is_empty()
            || !self.module_import_sources.is_empty()
            || !self.namespace_import_sources.is_empty()
        {
            for (fi, f) in self.module.functions.iter().enumerate() {
                if f.blocks.is_empty() || direct.get(fi) {
                    continue;
                }
                let fid = FuncId::new(fi as u32);
                'blocks: for &b in &f.blocks {
                    let Some(bb) = self.module.block(b) else {
                        continue;
                    };
                    for &iid in &bb.insts {
                        let Some(inst) = self.module.inst(iid) else {
                            continue;
                        };
                        let matched = match &inst.op {
                            Op::TryGetGlobal { name, .. } => {
                                inst.result.is_some() && self.global_sources.contains_key(name)
                            }
                            Op::LoadProp { object, name } => {
                                inst.result.is_some()
                                    && self.global_sources.contains_key(name)
                                    && is_global_object(self.module, *object)
                            }
                            Op::LoadPropDyn { object, key } => {
                                inst.result.is_some()
                                    && is_global_object(self.module, *object)
                                    && const_string_sym(self.module, *key)
                                        .is_some_and(|s| self.global_sources.contains_key(&s))
                            }
                            Op::LoadModuleVar { index, kind } => {
                                inst.result.is_some()
                                    && !kind.is_local()
                                    && self.links.inst_class(self.module, iid).is_some_and(|cid| {
                                        self.module_import_sources.get(&(cid, *index)).is_some_and(
                                            |opt| opt.as_ref().is_none_or(|syms| !syms.is_empty()),
                                        )
                                    })
                            }
                            Op::GetModuleNamespace { index } => {
                                inst.result.is_some()
                                    && self.links.inst_class(self.module, iid).is_some_and(|cid| {
                                        self.namespace_import_sources
                                            .get(&(cid, *index))
                                            .is_some_and(|opt| {
                                                opt.as_ref().is_none_or(|syms| !syms.is_empty())
                                            })
                                    })
                            }
                            _ => false,
                        };
                        if matched {
                            let _ = direct.set(fid.index());
                            break 'blocks;
                        }
                    }
                }
            }
        }

        direct
    }

    /// Compute the packed backward caller cone (`callgraph ∪ gap_edges`) of
    /// functions capable of generating `0 -> d` taint facts.
    fn compute_zero_needed(&self) -> FuncBitSet {
        let n_funcs = self.module.functions.len();
        if !self.config.seed_all_functions {
            return FuncBitSet::new_all_set(n_funcs);
        }
        let mut zero_needed = self.direct_zero_sources.clone();
        for &(fid, _) in &self.param_seeds {
            if let Some(f) = self.module.func(fid)
                && !f.blocks.is_empty()
            {
                let _ = zero_needed.set(fid.index());
            }
        }
        if self.config.follow_returns_past_seeds {
            return zero_needed;
        }

        let mut queue: VecDeque<FuncId> = VecDeque::new();
        for fi in 0..n_funcs {
            if zero_needed.get(fi) {
                queue.push_back(FuncId::new(fi as u32));
            }
        }
        let mark = |fid: FuncId, zn: &mut FuncBitSet, q: &mut VecDeque<FuncId>| {
            if let Some(f) = self.module.func(fid)
                && !f.blocks.is_empty()
                && zn.set(fid.index())
            {
                q.push_back(fid);
            }
        };

        while let Some(curr) = queue.pop_front() {
            for &call_iid in self.callgraph.callers_of(curr) {
                if let Some(inst) = self.module.inst(call_iid)
                    && let Some(caller_fid) = self.links.func_of_block(inst.block)
                {
                    mark(caller_fid, &mut zero_needed, &mut queue);
                }
            }
            if let Some(gap_callers) = self.rev_gap_callers.get(&curr) {
                for &caller_fid in gap_callers {
                    mark(caller_fid, &mut zero_needed, &mut queue);
                }
            }
            for (&req_iid, req_cals) in &self.require_module_edges {
                if req_cals.contains(&curr)
                    && let Some(inst) = self.module.inst(req_iid)
                    && let Some(caller_fid) = self.links.func_of_block(inst.block)
                {
                    mark(caller_fid, &mut zero_needed, &mut queue);
                }
            }
        }

        zero_needed
    }
}
