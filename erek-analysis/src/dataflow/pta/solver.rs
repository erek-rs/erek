//! Andersen `k=1` delta-worklist pointer-analysis solver state, statement-handler
//! firing cascade, N66 call/prototype/super wiring, adaptive `1-CFA -> 0-CFA`
//! context collapsing, and fixed-point `pump` loop (`#98`).

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::Arc;

use erek_ir::{
    CallKind, ClassId, EnvBase, FuncId, InstId, LexEnvKind, Module, Op, Sym, ValueDef, ValueId,
};

use crate::callgraph::reactive::ChannelDomain;
use crate::callgraph::{CallGraph, ReactiveModelIndex};
use crate::control::CoroutineIndex;
use crate::dataflow::ifds::CallGraphOracle;
use crate::dataflow::lex_env::StaticLexEnvIndex;
use crate::execution::{ExecutionError, check_cancel};
use crate::module_link::{ModuleLinkTable, ModuleSlotRef};

use super::channel_canary::StorageCanaryGroup;
use super::env::EnvState;
use super::escape::{PureBuiltinGuard, compute_seal_internal_esm_exports};
use super::graph::{DetHashMap, DetHashSet, HybridBitSet, ObjId, PtaGraph};
use super::scan::{
    ConstMethodRefMemo, SliceInit, class_named_methods, collect_active_harness_receivers_in,
    is_clean_external_heritage, is_load_const, is_numeric_prop_sym, is_static_scalar_val,
    is_super_call_kind, may_be_global_object_ctor,
};
use super::this_filter::ThisFilterIndex;
use super::{
    Handler, LexKindKey, MAX_SLICED_DYN_HOP, Obj, ObjLoc, PackedCtx, PtaConfig, PtaStats, Ptr,
    Read, Slot, WHOLE_MODULE_0CFA_FUNC_THRESHOLD,
};

/// Deferred step on the iterative handler-firing stack.
pub(super) enum FireStep {
    Fire(u32, Obj),
    FireId(u32, ObjId),
    AddEdge(Ptr, Ptr),
}

fn is_global_this_val(module: &Module, val: ValueId) -> bool {
    let root = crate::dataflow::heap::peel_movs(module, val);
    matches!(
        module.value(root).and_then(|v| match v.def {
            ValueDef::Inst(iid) => module.inst(iid).map(|i| &i.op),
            _ => None,
        }),
        Some(Op::LoadGlobalObject)
    )
}

/// Per-view map of registered `Read::Named(prop)` loads `(handler_id, result_ptr)` on a mega canary.
type MegaNamedLoadMap = BTreeMap<Sym, BTreeSet<(u32, Ptr)>>;

#[inline(never)]
fn boxed_slice_with<T>(len: usize, f: impl FnMut() -> T) -> Box<[T]> {
    std::iter::repeat_with(f).take(len).collect()
}

#[inline(never)]
fn default_reactive_model(
    module: &Module,
    links: &ModuleLinkTable,
    static_lex_env: &StaticLexEnvIndex,
) -> Arc<ReactiveModelIndex> {
    Arc::new(
        ReactiveModelIndex::from_es_accessors_with_links_and_lex_env(module, links, static_lex_env),
    )
}

/// The engine state.
pub(super) struct Pta<'m> {
    pub(super) module: &'m Module,
    pub(super) links: &'m ModuleLinkTable,
    pub(super) base: &'m CallGraph,
    pub(super) config: PtaConfig,
    pub(super) env_stack_at: Vec<Arc<EnvState>>,
    pub(super) coroutines: Arc<CoroutineIndex>,
    pub(super) static_lex_env: Arc<StaticLexEnvIndex>,
    pub(super) reactive: Arc<ReactiveModelIndex>,
    pub(super) global_dyn_written: bool,
    /// Demand-driven `(func, PackedCtx::NONE)` activation mode in whole-app `LifecycleHarness` runs.
    pub(super) demand_base_ctx: bool,
    /// Whether internal multi-record ESM exports are sealed against external callers.
    pub(super) seal_internal_esm_exports: bool,
    /// Object locations whose callables/fields must activate at `PackedCtx::NONE`.
    pub(super) activation_escaped_locs: DetHashSet<ObjLoc>,
    /// `(class_site, class_ctx)` pairs already activated via `activate_escaped_obj_deferred`.
    pub(super) escaped_class_sites: DetHashSet<(InstId, PackedCtx)>,
    /// Getter/setter `FuncId`s attached to `ObjLoc` for demand escape activation.
    pub(super) loc_accessor_funcs: DetHashMap<ObjLoc, Vec<FuncId>>,
    /// Root set when running in demand-driven / root-sliced mode (`None` =
    /// whole-module mode).
    pub(super) root_keep: Option<BTreeSet<FuncId>>,
    /// Bounded static forward-slice allowlist (`Some` iff `roots.is_some()`).
    pub(super) slice_allow: Option<Vec<bool>>,
    /// Per-function hop distance from roots in sliced mode (`u8::MAX` if unreached).
    pub(super) func_hop: Vec<u8>,
    /// Maximum dynamic closure / module-init / lex-owner hop distance in sliced mode.
    pub(super) max_dyn_hop: u8,
    /// Dense interned pointer-flow graph, per-node delta worklist, and handler bitsets (`#98`).
    pub(super) graph: PtaGraph,
    /// Activations requested so far.
    pub(super) activated: BTreeSet<(FuncId, PackedCtx)>,
    /// Activations requested but not yet scanned (pop min).
    pub(super) pending_activations: BTreeSet<(FuncId, PackedCtx)>,
    /// Activations already scanned.
    pub(super) scanned: BTreeSet<(FuncId, PackedCtx)>,
    /// Handlers in registration (scan) order — the id is the index.
    pub(super) handlers: Vec<(Ptr, Handler)>,
    /// Owning scanned function per registered handler (`None` when registered outside `Pta::scan`).
    pub(super) handler_caller: Vec<Option<FuncId>>,
    /// Currently active function inside `Pta::scan`.
    pub(super) active_scan_func: Option<FuncId>,
    /// Explicit LIFO workstack for iterative handler firing and re-arm cascades.
    pub(super) fire_stack: Vec<FireStep>,
    /// Dynamic-read / copy-src `(handler id, object)` pairs indexed by `ObjLoc`
    /// (lookup-only map; `BTreeSet` values preserve deterministic `(id, o)` order).
    pub(super) dyn_loads_by_obj: DetHashMap<ObjLoc, BTreeSet<(u32, Obj)>>,
    /// Buckets known per `ObjLoc` — a NEW bucket re-arms the dynamic reads /
    /// property copies / prototype delegations that already fired on the object.
    pub(super) buckets: BTreeMap<ObjLoc, BTreeSet<Slot>>,
    /// Object locations tainted via `TaintEscape` (`#98`).
    pub(super) tainted_locs: DetHashSet<ObjLoc>,
    /// Object locations receiving bulk property copies (`CopyDataProps` / `Object.assign`).
    pub(super) copied_locs: DetHashSet<ObjLoc>,
    /// Excluded constant string keys per `CopyProps` / `CopyFromSrc` handler.
    pub(super) copy_excluded: Vec<BTreeSet<Sym>>,
    /// Own named methods declared directly on `(ObjLoc, Slot)` so inherited
    /// superclass prototype/static methods do not overwrite subclass overrides.
    pub(super) own_class_members: DetHashSet<(ObjLoc, Slot)>,
    /// Own property slots written directly onto an `ObjLoc` via `Handler::Store`
    /// (excluding prototype delegation via `CopyFromSrc { respect_own_methods: true }`).
    pub(super) own_written_slots: DetHashMap<ObjLoc, BTreeSet<Slot>>,
    /// One-shot `FilterThis` waiters woken only on `Slot::Dynamic` / `copied_locs` / `tainted_locs`.
    pub(super) filter_this_wild_waiters: DetHashMap<ObjLoc, Vec<(u32, Obj)>>,
    /// One-shot `FilterThis` waiters woken only on own `Slot::Named(prop)` / `loc_accessors`.
    pub(super) filter_this_named_waiters: DetHashMap<(ObjLoc, Sym), Vec<(u32, Obj)>>,
    /// One-shot `FilterThis` waiters for numeric `prop` woken on own `Slot::Index`.
    pub(super) filter_this_index_waiters: DetHashMap<ObjLoc, Vec<(u32, Obj)>>,
    /// `DefineClass` / `DefineSendableClass` instruction sites.
    pub(super) class_sites: DetHashSet<InstId>,
    /// Whether `globalThis.Object` or `Object.assign` may be rebound/shadowed (`#98`).
    pub(super) object_assign_shadowed: bool,
    /// Precomputed shadowing guard for pure primitive ECMAScript builtins (`#98`).
    pub(super) pure_builtins: PureBuiltinGuard,
    /// `DefineClass` sites whose `heritage` is a clean external base class (`#98`).
    pub(super) external_super_class_sites: DetHashSet<InstId>,
    /// Constructors whose sole `DefineClass` site(s) extend a clean external base class (`#98`).
    pub(super) external_super_ctors: DetHashSet<FuncId>,
    /// Constructors whose `DefineClass` site(s) directly extend a reactive SDK view base class.
    pub(super) sdk_view_super_ctors: DetHashSet<FuncId>,
    /// Constructors whose `DefineClass` site(s) directly extend a host lifecycle base class.
    pub(super) sdk_lifecycle_super_ctors: DetHashSet<FuncId>,
    /// Whether `module` contains `func_main_0`, `<cctor>`, or an explicit `harness_func`.
    pub(super) has_named_main_or_harness: bool,
    /// Precomputed receiver-class `this` filter index for polymorphic instance method calls.
    pub(super) this_filter: ThisFilterIndex,
    /// Confirmed storage-handle instance `ObjLoc`s (`SharedHandle`, `NewHandle`, `view_channel_handle_loads`).
    pub(super) channel_handle_locs: DetHashMap<ObjLoc, ChannelDomain>,
    /// Two-way storage channel wrapper locations → `(channel, key, is_recorded)`.
    pub(super) storage_link_wrappers:
        DetHashMap<ObjLoc, BTreeSet<(ChannelDomain, Option<Sym>, bool)>>,
    /// Per-channel flag indicating whether `ObjLoc::WildcardChannel(ch, _)` uses the thresholded canary model.
    pub(super) mega_dyn_storage_channel: Box<[bool]>,
    /// Per-channel `[false, true]` flags indicating whether `ObjLoc::WildcardChannel(ch, _)` canary has been seeded.
    pub(super) mega_dyn_canary_seeded: Box<[[bool; 2]]>,
    /// Per-channel flag indicating whether `ObjLoc::ChannelCatchAll(ch, _)` is active.
    pub(super) dyn_storage_read_active: Box<[bool]>,
    /// Buffered non-mega `(val_ptr, is_recorded)` writes before `dyn_storage_read_active[ch]` flips.
    pub(super) pending_storage_all_edges: Box<[Vec<(Ptr, bool)>]>,
    pub(super) pending_storage_all_edges_seen: Box<[DetHashSet<(Ptr, bool)>]>,
    /// Buffered non-mega direct `(obj, is_recorded)` writes before `dyn_storage_read_active[ch]` flips.
    pub(super) pending_storage_all_objs: Box<[Vec<(Obj, bool)>]>,
    pub(super) pending_storage_all_objs_seen: Box<[DetHashSet<(Obj, bool)>]>,
    /// Mega-canary (`All(0..16)`, `Dyn(0..16)`) write pointers (`0..32`).
    pub(super) mega_storage_write_ptrs: Box<[Vec<Ptr>]>,
    pub(super) mega_storage_write_ptrs_seen: Box<[DetHashSet<Ptr>]>,
    pub(super) mega_storage_write_handlers_seen: Box<[DetHashSet<(Ptr, bool)>]>,
    /// Mega-canary direct `Obj` writes per canary group (`0..32`).
    pub(super) mega_storage_direct_objs: Box<[Vec<Obj>]>,
    pub(super) mega_storage_direct_objs_seen: Box<[DetHashSet<Obj>]>,
    /// Concrete `ObjLoc -> Obj` entries per `(StorageCanaryGroup, is_recorded)` view (`0..64`).
    pub(super) mega_storage_locs: Box<[BTreeMap<ObjLoc, Obj>]>,
    /// Per-view inverted postings: `prop -> BTreeSet<ObjLoc>` for named slots, getters, and bridges.
    pub(super) mega_view_by_named_prop: Box<[DetHashMap<Sym, BTreeSet<ObjLoc>>]>,
    /// Per-view `ObjLoc`s owning `Slot::Dynamic` in `buckets`.
    pub(super) mega_view_dynamic_locs: Box<[BTreeSet<ObjLoc>]>,
    /// Per-view `ObjLoc`s owning `Slot::Index` in `buckets`.
    pub(super) mega_view_index_locs: Box<[BTreeSet<ObjLoc>]>,
    /// Reverse 64-bit membership mask (`1u64 << view_idx`) for `O(1)` bucket/accessor re-arming.
    pub(super) mega_loc_membership: DetHashMap<ObjLoc, u64>,
    /// Mega-canary `ObjLoc`s directly associated with a `DefineClass` site (`inst_classes` or `class_sites`).
    pub(super) mega_class_dep_locs: DetHashMap<InstId, BTreeSet<ObjLoc>>,
    pub(super) mega_storage_has_global_this: Box<[bool]>,
    pub(super) mega_storage_downstream_views: Box<[u64]>,
    pub(super) mega_storage_upstream_groups: Box<[u32]>,
    pub(super) mega_storage_wrappers: Box<[BTreeSet<ObjLoc>]>,
    pub(super) mega_storage_wrapper_gets: Box<[BTreeSet<Ptr>]>,
    pub(super) mega_storage_named_loads: Box<[MegaNamedLoadMap]>,
    /// Numeric `Sym` keys currently present in `mega_storage_named_loads[vi]` (`N20`-sorted).
    pub(super) mega_storage_numeric_load_props: Box<[BTreeSet<Sym>]>,
    pub(super) mega_storage_index_loads: Box<[BTreeSet<Ptr>]>,
    pub(super) mega_storage_tainted: Box<[bool]>,
    pub(super) mega_storage_activated: Box<[bool]>,
    /// Incremental `JSON.stringify` hook summary over scanned functions (for `O(1)` mega-canary handling).
    pub(super) stringify_scanned_funcs: DetHashSet<FuncId>,
    pub(super) stringify_hook_funcs: BTreeSet<FuncId>,
    pub(super) stringify_to_json_getter_funcs: DetHashSet<FuncId>,
    pub(super) stringify_has_static_open_hazard: bool,
    pub(super) stringify_sliced_all_checked: bool,
    pub(super) dyn_slot_callables: BTreeSet<FuncId>,
    pub(super) mega_stringify_active: Box<[Option<(InstId, u32)>]>,
    pub(super) stringify_to_json_wired: DetHashSet<(u32, ObjLoc)>,
    pub(super) stringify_dyn_to_json_wired: DetHashSet<(u32, ObjLoc)>,
    /// Active `(class_site, class_ctx)` pairs per constructor `FuncId`.
    pub(super) ctor_class_activations: DetHashMap<FuncId, BTreeSet<(InstId, PackedCtx)>>,
    /// Static `DefineClass` sites per constructor `FuncId`.
    pub(super) ctor_class_sites: DetHashMap<FuncId, Vec<InstId>>,
    /// Internal superclass `DefineClass` link (`sub_site -> super_site`).
    pub(super) class_super_sites: DetHashMap<InstId, InstId>,
    /// Reverse subclass `DefineClass` adjacency (`super_site -> Vec<sub_site>`).
    pub(super) class_sub_sites: DetHashMap<InstId, Vec<InstId>>,
    /// Constructed instance `ObjLoc` → `DefineClass` sites (`#97`).
    pub(super) inst_classes: DetHashMap<ObjLoc, BTreeSet<InstId>>,
    /// Attached non-bridge `(getter, setter)` pairs on `(ObjLoc, prop)` (`#97`).
    pub(super) loc_accessors: DetHashMap<(ObjLoc, Sym), (Option<FuncId>, Option<FuncId>)>,
    /// Compact reverse index of `prop` keys attached to `ObjLoc` in `loc_accessors`.
    pub(super) loc_accessor_props: DetHashMap<ObjLoc, Vec<Sym>>,
    /// Property names referenced by any class accessor or constant `DefineGetterSetterByValue`.
    pub(super) accessor_props: DetHashSet<Sym>,
    /// Sorted subset of `accessor_props` satisfying `is_numeric_prop_sym` (`N20`).
    pub(super) numeric_accessor_props: Box<[Sym]>,
    /// Already-fired `Read::Named(prop)` loads per `(ObjLoc, prop)` for dynamic accessor re-arming.
    pub(super) named_loads_by_loc: DetHashMap<(ObjLoc, Sym), BTreeSet<(u32, Obj)>>,
    /// Already-fired non-own `Slot::Named(prop)` stores per `(ObjLoc, prop)` for dynamic setter re-arming.
    pub(super) named_stores_by_loc: DetHashMap<(ObjLoc, Sym), BTreeSet<(u32, Obj)>>,
    /// reactive reactive wrapper cell locations (reactive state wrapper, synced property wrapper, …).
    pub(super) wrapper_locs: DetHashSet<ObjLoc>,
    /// `@Consume(alias)` wrapper locations → `(alias, is_recorded)` for bidirectional provider sync.
    pub(super) consume_wrapper_aliases: DetHashMap<ObjLoc, (Sym, bool)>,
    /// Already-materialized canonical `ObjLoc::ModuleNs(ClassId)` records.
    pub(super) populated_module_ns: DetHashSet<ClassId>,
    /// Minimum dynamic hop distance already scanned for `ObjLoc::ModuleNs(ClassId)` in sliced mode.
    pub(super) module_ns_min_hop: DetHashMap<ClassId, u8>,
    /// Interned `Sym`s equal to `"prototype"` in `module.sym`.
    pub(super) proto_syms: Vec<Sym>,
    /// Interned `Sym`s equal to `"value"` in `module.sym` (for `CreateIterResultObj`).
    pub(super) value_syms: Vec<Sym>,
    /// Interned `Sym`s equal to `"toJSON"` in `module.sym` (for `JSON.stringify`).
    pub(super) to_json_syms: Vec<Sym>,
    /// Interned `Sym`s equal to `"length"` in `module.sym` (for exotic `Array.length`).
    pub(super) length_syms: Box<[Sym]>,
    /// Variadic argument sinks `(var_iid, skip_formals)` (`GetUnmappedArgs` /
    /// `CopyRestArgs`) per function `FuncId`.
    pub(super) variadic_sinks: DetHashMap<FuncId, Vec<(InstId, usize)>>,
    /// Writer functions per `(NewLexEnv InstId, slot)` pair, plus non-owner writers.
    pub(super) lex_writers: BTreeMap<(InstId, u16), BTreeSet<FuncId>>,
    /// `(NewLexEnv InstId, slot)` pairs written by at least one child closure (`func != owner_fn`)
    /// or conservatively marked due to an unknown-target `PutLexVar` (`P3-9`).
    pub(super) lex_captured_mutated: DetHashSet<(InstId, u16)>,
    /// Sorted `NewLexEnv*` sites per [`LexKindKey`] whose environment value may escape as an
    /// arbitrary SSA value or exceed `max_env_depth` (`P3-9`).
    pub(super) ssa_escaped_env_sites_by_kind: DetHashMap<LexKindKey, Box<[InstId]>>,
    /// `(NewLexEnv InstId, slot)` pairs hit by at least one scanned unknown-target `PutLexVar` (`P3-9`).
    pub(super) unknown_target_mutated_active: DetHashSet<(InstId, u16)>,
    /// Instance methods `(method_sym, mfid)` per constructor `FuncId`.
    pub(super) ctor_inst_methods: DetHashMap<FuncId, Vec<(Sym, FuncId)>>,
    /// Pass-wide `ConstPool` `MethodRef` reachability memo (`#104`).
    pub(super) const_method_refs: ConstMethodRefMemo,
    /// Callees currently collapsed into `PackedCtx::COLLAPSED` (`0-CFA`; `#98`).
    pub(super) collapsed_0cfa: Vec<bool>,
    /// Callees already counted in `stats.collapsed_0cfa_funcs` (`#98`).
    pub(super) counted_collapsed: Vec<bool>,
    /// Distinct call-site `InstId`s wired per non-collapsed callee (`#98`).
    pub(super) distinct_call_sites_by_callee: DetHashMap<FuncId, DetHashSet<InstId>>,
    /// Recorded `(call, caller_ctx)` pairs wired per non-collapsed callee for
    /// lossless retroactive replay upon `COLLAPSED` promotion (`#98`).
    pub(super) recorded_calls_by_callee: DetHashMap<FuncId, Vec<(InstId, PackedCtx)>>,
    /// Wired internal call edges `(call, caller ctx, callee)` (lookup-only set).
    pub(super) wired: DetHashSet<(InstId, PackedCtx, FuncId)>,
    /// Already-wired `New` / `NewSpread` `(call, caller ctx)` pairs per constructor `FuncId` (`#104`).
    pub(super) wired_news_by_ctor: DetHashMap<FuncId, Vec<(InstId, PackedCtx)>>,
    /// PTA-resolved call targets `(call, caller ctx)` → bodies.
    pub(super) call_targets: BTreeMap<(InstId, PackedCtx), BTreeSet<FuncId>>,
    /// Call-site activations whose callee set contained `Unknown`.
    pub(super) call_unknown: BTreeSet<(InstId, PackedCtx)>,
    /// Call sites where root-slicing / dynamic-hop caps skipped wiring a target.
    pub(super) hop_cut_calls: BTreeSet<InstId>,
    /// Non-call function activations `(caller_func, target_func, target_ctx)` skipped by sliced hop cap.
    pub(super) hop_cut_activations: BTreeSet<(FuncId, FuncId, PackedCtx)>,
    /// Implicit getter/setter `(handler_id, recv_obj)` firings skipped by sliced hop cap.
    pub(super) hop_cut_fires: BTreeSet<(u32, Obj)>,
    /// Scanned call activations `(call, caller ctx)` for multi-wave hop-cut replay.
    pub(super) scanned_calls: Vec<(InstId, PackedCtx)>,
    /// Scanned call activations not yet marked incomplete/escaped in `pump`.
    pub(super) untainted_calls: Vec<(InstId, PackedCtx)>,
    /// Scanned call activations already tainted for incomplete/external escape.
    pub(super) tainted_calls: BTreeSet<(InstId, PackedCtx)>,
    /// Load-result pointers (the empty-bucket post-pass).
    pub(super) load_results: Vec<Ptr>,
    /// Lazily populated `FuncId` → returned values (block/inst order).
    pub(super) returns_of: DetHashMap<FuncId, Vec<ValueId>>,
    /// Shared pre-indexed static nominal/union/array subtyping tables (`#146`),
    /// validated once upon constructing the solver.
    pub(super) static_tables: Arc<crate::callgraph::SharedStaticTypeTables>,
    pub(super) cancelled: bool,
    pub(super) cancel_poll_tick: u32,
    #[cfg(test)]
    pub(super) cancel_on_poll_tick: Option<u32>,
    pub(super) stats: PtaStats,
}

#[cfg(test)]
thread_local! {
    static TEST_PTA_TRY_NEW_COUNT: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static TEST_PTA_CANCEL_AFTER_CLOSED_DISPATCH: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
    static TEST_PTA_CANCEL_BEFORE_TRY_FINISH_RETURN: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
}

#[cfg(test)]
pub(super) fn reset_test_pta_try_new_count() {
    TEST_PTA_TRY_NEW_COUNT.with(|c| c.set(0));
}

#[cfg(test)]
pub(super) fn test_pta_try_new_count() -> usize {
    TEST_PTA_TRY_NEW_COUNT.with(std::cell::Cell::get)
}

#[cfg(test)]
pub(crate) fn arm_test_pta_cancel_after_closed_dispatch() {
    TEST_PTA_CANCEL_AFTER_CLOSED_DISPATCH.with(|c| c.set(true));
}

#[cfg(test)]
pub(super) fn take_test_pta_cancel_after_closed_dispatch() -> bool {
    TEST_PTA_CANCEL_AFTER_CLOSED_DISPATCH.with(|c| c.replace(false))
}

#[cfg(test)]
pub(crate) fn arm_test_pta_cancel_before_try_finish_return() {
    TEST_PTA_CANCEL_BEFORE_TRY_FINISH_RETURN.with(|c| c.set(true));
}

#[cfg(test)]
pub(super) fn take_test_pta_cancel_before_try_finish_return() -> bool {
    TEST_PTA_CANCEL_BEFORE_TRY_FINISH_RETURN.with(|c| c.replace(false))
}

impl<'m> Pta<'m> {
    #[inline]
    pub(super) fn check_cancelled(&mut self) -> Result<(), ExecutionError> {
        if self.cancelled {
            return Err(ExecutionError::Cancelled);
        }
        if let Some(tok) = &self.config.cancel
            && tok.is_cancelled()
        {
            self.cancelled = true;
            return Err(ExecutionError::Cancelled);
        }
        Ok(())
    }

    #[inline]
    pub(super) fn poll_cancelled_periodic(&mut self) -> Result<(), ExecutionError> {
        if self.cancelled {
            return Err(ExecutionError::Cancelled);
        }
        self.cancel_poll_tick = self.cancel_poll_tick.wrapping_add(1);
        #[cfg(test)]
        if self.cancel_on_poll_tick == Some(self.cancel_poll_tick)
            && let Some(tok) = &self.config.cancel
        {
            tok.cancel();
        }
        if (self.cancel_poll_tick & 63) == 0 {
            self.check_cancelled()?;
        }
        Ok(())
    }

    #[cfg(test)]
    #[inline(never)]
    pub(super) fn new_boxed(
        module: &'m Module,
        links: &'m ModuleLinkTable,
        base: &'m CallGraph,
        mut config: PtaConfig,
        env_stack_at: Vec<Arc<EnvState>>,
        slice_init: Option<SliceInit>,
        const_method_refs: ConstMethodRefMemo,
    ) -> Box<Self> {
        config.cancel = None;
        match Self::try_new_boxed(
            module,
            links,
            base,
            config,
            env_stack_at,
            slice_init,
            const_method_refs,
        ) {
            Ok(pta) => pta,
            Err(_) => unreachable!("uncancelled Pta::new_boxed cannot return ExecutionError"),
        }
    }

    #[inline(never)]
    pub(super) fn try_new_boxed(
        module: &'m Module,
        links: &'m ModuleLinkTable,
        base: &'m CallGraph,
        config: PtaConfig,
        env_stack_at: Vec<Arc<EnvState>>,
        slice_init: Option<SliceInit>,
        const_method_refs: ConstMethodRefMemo,
    ) -> Result<Box<Self>, ExecutionError> {
        #[cfg(test)]
        TEST_PTA_TRY_NEW_COUNT.with(|c| c.set(c.get() + 1));
        check_cancel(config.cancel.as_ref())?;
        let mut pta = Self::alloc_shell(
            module,
            links,
            base,
            config,
            env_stack_at,
            slice_init,
            const_method_refs,
        );
        pta.try_init_static_tables()?;
        Ok(pta)
    }

    #[inline(never)]
    fn alloc_shell(
        module: &'m Module,
        links: &'m ModuleLinkTable,
        base: &'m CallGraph,
        config: PtaConfig,
        env_stack_at: Vec<Arc<EnvState>>,
        slice_init: Option<SliceInit>,
        const_method_refs: ConstMethodRefMemo,
    ) -> Box<Self> {
        let (root_keep, slice_allow, func_hop, max_dyn_hop) = match slice_init {
            Some(s) => (
                Some(s.root_keep),
                Some(s.slice_allow),
                s.func_hop,
                s.max_dyn_hop,
            ),
            None => (
                None,
                None,
                vec![u8::MAX; module.functions.len()],
                MAX_SLICED_DYN_HOP,
            ),
        };
        let valid_facts = config.facts.as_deref().filter(|f| f.matches_module(module));
        let links_compatible_facts = valid_facts.filter(|f| {
            f.policy_chain() == *links.policy_chain()
                && f.links()
                    .matches_requested_harness(module, links.explicit_harness())
                && f.links()
                    .matches_requested_harness(module, config.harness_func)
        });
        let coroutines = valid_facts.map_or_else(
            || Arc::new(CoroutineIndex::build(module)),
            |f| Arc::clone(f.coroutines()),
        );
        let static_lex_env = valid_facts.map_or_else(
            || Arc::new(StaticLexEnvIndex::build(module, links)),
            |f| Arc::clone(f.static_lex_env()),
        );
        let reactive = config
            .reactive_model
            .clone()
            .or_else(|| links_compatible_facts.and_then(|f| f.reactive_model().cloned()))
            .unwrap_or_else(|| default_reactive_model(module, links, &static_lex_env));
        let static_tables = base.shared_static_tables(module);
        let n_funcs = module.functions.len();

        Box::new(Pta {
            module,
            links,
            base,
            config,
            env_stack_at,
            coroutines,
            static_lex_env,
            reactive,
            global_dyn_written: false,
            demand_base_ctx: false,
            seal_internal_esm_exports: false,
            activation_escaped_locs: DetHashSet::default(),
            escaped_class_sites: DetHashSet::default(),
            loc_accessor_funcs: DetHashMap::default(),
            root_keep,
            slice_allow,
            func_hop,
            max_dyn_hop,
            graph: PtaGraph::new(),
            activated: BTreeSet::new(),
            pending_activations: BTreeSet::new(),
            scanned: BTreeSet::new(),
            handlers: Vec::new(),
            handler_caller: Vec::new(),
            active_scan_func: None,
            fire_stack: Vec::new(),
            dyn_loads_by_obj: DetHashMap::default(),
            buckets: BTreeMap::new(),
            tainted_locs: DetHashSet::default(),
            copied_locs: DetHashSet::default(),
            copy_excluded: vec![BTreeSet::new()],
            own_class_members: DetHashSet::default(),
            own_written_slots: DetHashMap::default(),
            filter_this_wild_waiters: DetHashMap::default(),
            filter_this_named_waiters: DetHashMap::default(),
            filter_this_index_waiters: DetHashMap::default(),
            class_sites: DetHashSet::default(),
            object_assign_shadowed: false,
            pure_builtins: PureBuiltinGuard::default(),
            external_super_class_sites: DetHashSet::default(),
            external_super_ctors: DetHashSet::default(),
            sdk_view_super_ctors: DetHashSet::default(),
            sdk_lifecycle_super_ctors: DetHashSet::default(),
            has_named_main_or_harness: false,
            this_filter: ThisFilterIndex::default(),
            channel_handle_locs: DetHashMap::default(),
            storage_link_wrappers: DetHashMap::default(),
            mega_dyn_storage_channel: boxed_slice_with(ChannelDomain::COUNT, || false),
            mega_dyn_canary_seeded: boxed_slice_with(ChannelDomain::COUNT, || [false; 2]),
            dyn_storage_read_active: boxed_slice_with(ChannelDomain::COUNT, || false),
            pending_storage_all_edges: boxed_slice_with(ChannelDomain::COUNT, Vec::new),
            pending_storage_all_edges_seen: boxed_slice_with(
                ChannelDomain::COUNT,
                DetHashSet::default,
            ),
            pending_storage_all_objs: boxed_slice_with(ChannelDomain::COUNT, Vec::new),
            pending_storage_all_objs_seen: boxed_slice_with(
                ChannelDomain::COUNT,
                DetHashSet::default,
            ),
            mega_storage_write_ptrs: boxed_slice_with(StorageCanaryGroup::COUNT, Vec::new),
            mega_storage_write_ptrs_seen: boxed_slice_with(
                StorageCanaryGroup::COUNT,
                DetHashSet::default,
            ),
            mega_storage_write_handlers_seen: boxed_slice_with(
                StorageCanaryGroup::COUNT,
                DetHashSet::default,
            ),
            mega_storage_direct_objs: boxed_slice_with(StorageCanaryGroup::COUNT, Vec::new),
            mega_storage_direct_objs_seen: boxed_slice_with(
                StorageCanaryGroup::COUNT,
                DetHashSet::default,
            ),
            mega_storage_locs: boxed_slice_with(StorageCanaryGroup::VIEW_COUNT, BTreeMap::new),
            mega_view_by_named_prop: boxed_slice_with(
                StorageCanaryGroup::VIEW_COUNT,
                DetHashMap::default,
            ),
            mega_view_dynamic_locs: boxed_slice_with(StorageCanaryGroup::VIEW_COUNT, BTreeSet::new),
            mega_view_index_locs: boxed_slice_with(StorageCanaryGroup::VIEW_COUNT, BTreeSet::new),
            mega_loc_membership: DetHashMap::default(),
            mega_class_dep_locs: DetHashMap::default(),
            mega_storage_has_global_this: boxed_slice_with(StorageCanaryGroup::VIEW_COUNT, || {
                false
            }),
            mega_storage_downstream_views: boxed_slice_with(StorageCanaryGroup::VIEW_COUNT, || {
                0u64
            }),
            mega_storage_upstream_groups: boxed_slice_with(StorageCanaryGroup::COUNT, || 0u32),
            mega_storage_wrappers: boxed_slice_with(StorageCanaryGroup::VIEW_COUNT, BTreeSet::new),
            mega_storage_wrapper_gets: boxed_slice_with(
                StorageCanaryGroup::VIEW_COUNT,
                BTreeSet::new,
            ),
            mega_storage_named_loads: boxed_slice_with(
                StorageCanaryGroup::VIEW_COUNT,
                BTreeMap::new,
            ),
            mega_storage_numeric_load_props: boxed_slice_with(
                StorageCanaryGroup::VIEW_COUNT,
                BTreeSet::new,
            ),
            mega_storage_index_loads: boxed_slice_with(
                StorageCanaryGroup::VIEW_COUNT,
                BTreeSet::new,
            ),
            mega_storage_tainted: boxed_slice_with(StorageCanaryGroup::COUNT, || false),
            mega_storage_activated: boxed_slice_with(StorageCanaryGroup::COUNT, || false),
            stringify_scanned_funcs: DetHashSet::default(),
            stringify_hook_funcs: BTreeSet::new(),
            stringify_to_json_getter_funcs: DetHashSet::default(),
            stringify_has_static_open_hazard: false,
            stringify_sliced_all_checked: false,
            dyn_slot_callables: BTreeSet::new(),
            mega_stringify_active: boxed_slice_with(StorageCanaryGroup::COUNT, || None),
            stringify_to_json_wired: DetHashSet::default(),
            stringify_dyn_to_json_wired: DetHashSet::default(),
            ctor_class_activations: DetHashMap::default(),
            ctor_class_sites: DetHashMap::default(),
            class_super_sites: DetHashMap::default(),
            class_sub_sites: DetHashMap::default(),
            inst_classes: DetHashMap::default(),
            loc_accessors: DetHashMap::default(),
            loc_accessor_props: DetHashMap::default(),
            accessor_props: DetHashSet::default(),
            numeric_accessor_props: Box::new([]),
            named_loads_by_loc: DetHashMap::default(),
            named_stores_by_loc: DetHashMap::default(),
            wrapper_locs: DetHashSet::default(),
            consume_wrapper_aliases: DetHashMap::default(),
            populated_module_ns: DetHashSet::default(),
            module_ns_min_hop: DetHashMap::default(),
            proto_syms: Vec::new(),
            value_syms: Vec::new(),
            to_json_syms: Vec::new(),
            length_syms: Box::new([]),
            variadic_sinks: DetHashMap::default(),
            lex_writers: BTreeMap::new(),
            lex_captured_mutated: DetHashSet::default(),
            ssa_escaped_env_sites_by_kind: DetHashMap::default(),
            unknown_target_mutated_active: DetHashSet::default(),
            ctor_inst_methods: DetHashMap::default(),
            const_method_refs,
            collapsed_0cfa: vec![false; n_funcs],
            counted_collapsed: vec![false; n_funcs],
            distinct_call_sites_by_callee: DetHashMap::default(),
            recorded_calls_by_callee: DetHashMap::default(),
            wired: DetHashSet::default(),
            wired_news_by_ctor: DetHashMap::default(),
            call_targets: BTreeMap::new(),
            call_unknown: BTreeSet::new(),
            hop_cut_calls: BTreeSet::new(),
            hop_cut_activations: BTreeSet::new(),
            hop_cut_fires: BTreeSet::new(),
            scanned_calls: Vec::new(),
            untainted_calls: Vec::new(),
            tainted_calls: BTreeSet::new(),
            load_results: Vec::new(),
            returns_of: DetHashMap::default(),
            static_tables,
            cancelled: false,
            cancel_poll_tick: 0,
            #[cfg(test)]
            cancel_on_poll_tick: None,
            stats: PtaStats::default(),
        })
    }

    #[inline(never)]
    fn try_init_static_tables(&mut self) -> Result<(), ExecutionError> {
        self.check_cancelled()?;
        let module = self.module;
        let links = self.links;
        let base = self.base;
        let mut length_syms = Vec::new();
        for si in 0..module.sym.len() {
            let sym = Sym::new(si as u32);
            match module.sym.resolve(sym) {
                Some("prototype") => self.proto_syms.push(sym),
                Some("value") => self.value_syms.push(sym),
                Some("toJSON") => self.to_json_syms.push(sym),
                Some("length") => length_syms.push(sym),
                _ => {}
            }
        }
        self.length_syms = length_syms.into_boxed_slice();

        let mut env_sites_by_kind: Vec<(InstId, LexKindKey)> = Vec::new();
        let mut env_site_kind_map: DetHashMap<InstId, LexKindKey> = DetHashMap::default();
        let mut val_env_sites: DetHashMap<ValueId, BTreeSet<InstId>> = DetHashMap::default();
        let mut env_copy_outs: DetHashMap<ValueId, Vec<ValueId>> = DetHashMap::default();
        let mut unknown_mutated_lex_slots: DetHashSet<(LexKindKey, u16)> = DetHashSet::default();
        let mut depth_overflow_env_sites: BTreeSet<(InstId, LexKindKey)> = BTreeSet::new();
        let mut written_globals: BTreeSet<Sym> = BTreeSet::new();
        let mut raw_class_defs: Vec<(InstId, FuncId, FuncId, Option<ValueId>)> = Vec::new();

        for (fi, fd) in module.functions.iter().enumerate() {
            if (fi & 63) == 0 {
                self.check_cancelled()?;
            }
            if fd.is_bodyless() {
                continue;
            }
            let fid = FuncId::new(fi as u32);
            let mut func_env_sites: Vec<(InstId, LexKindKey)> = Vec::new();
            for &b in &fd.blocks {
                let Some(bb) = module.block(b) else { continue };
                for &iid in &bb.insts {
                    let Some(inst) = module.inst(iid) else {
                        continue;
                    };
                    match &inst.op {
                        Op::DefineClass(cls) | Op::DefineSendableClass(cls) => {
                            self.class_sites.insert(iid);
                            raw_class_defs.push((iid, fid, cls.ctor, cls.heritage));
                            let entry = self.ctor_inst_methods.entry(cls.ctor).or_default();
                            for m in class_named_methods(module, &inst.op) {
                                if !m.is_static
                                    && !m.is_accessor
                                    && !entry.contains(&(m.sym, m.func))
                                {
                                    entry.push((m.sym, m.func));
                                }
                            }
                        }
                        Op::StoreGlobal { name, .. }
                        | Op::StoreGlobalRecord { name, .. }
                        | Op::TryStoreGlobal { name, .. } => {
                            written_globals.insert(*name);
                            if module.sym.resolve(*name) == Some("Object") {
                                self.object_assign_shadowed = true;
                            }
                        }
                        Op::StoreProp { object, name, .. }
                        | Op::StoreOwnPropName { object, name, .. }
                        | Op::DefineMethod { object, name, .. } => {
                            if is_global_this_val(module, *object) {
                                written_globals.insert(*name);
                                if module.sym.resolve(*name) == Some("Object") {
                                    self.object_assign_shadowed = true;
                                }
                            } else if module.sym.resolve(*name) == Some("assign")
                                && may_be_global_object_ctor(module, *object)
                            {
                                self.object_assign_shadowed = true;
                            }
                        }
                        Op::StorePropDyn { object, .. }
                        | Op::StoreOwnPropDyn { object, .. }
                        | Op::StorePropIdx { object, .. }
                        | Op::StoreOwnPropIdx { object, .. }
                        | Op::CopyDataProps { dst: object, .. } => {
                            if is_global_this_val(module, *object) {
                                self.global_dyn_written = true;
                                self.object_assign_shadowed = true;
                            } else if may_be_global_object_ctor(module, *object) {
                                self.object_assign_shadowed = true;
                            }
                        }
                        Op::DefineGetterSetterByValue {
                            obj: object, key, ..
                        } => {
                            if let Some(prop_sym) =
                                crate::dataflow::callable::const_string_sym(module, *key)
                            {
                                self.accessor_props.insert(prop_sym);
                            }
                            if is_global_this_val(module, *object) {
                                self.global_dyn_written = true;
                                self.object_assign_shadowed = true;
                            } else if may_be_global_object_ctor(module, *object) {
                                self.object_assign_shadowed = true;
                            }
                        }
                        Op::GetUnmappedArgs => {
                            self.variadic_sinks.entry(fid).or_default().push((iid, 0));
                        }
                        Op::CopyRestArgs { start_index } => {
                            self.variadic_sinks
                                .entry(fid)
                                .or_default()
                                .push((iid, *start_index as usize));
                        }
                        Op::NewLexEnv { kind, .. } if *kind != LexEnvKind::Patch => {
                            let lkey = LexKindKey::from(*kind);
                            env_sites_by_kind.push((iid, lkey));
                            env_site_kind_map.insert(iid, lkey);
                            func_env_sites.push((iid, lkey));
                            if let Some(r) = inst.result {
                                val_env_sites.entry(r).or_default().insert(iid);
                            }
                        }
                        Op::NewLexEnvWithName { .. } => {
                            let lkey = LexKindKey::Plain;
                            env_sites_by_kind.push((iid, lkey));
                            env_site_kind_map.insert(iid, lkey);
                            func_env_sites.push((iid, lkey));
                            if let Some(r) = inst.result {
                                val_env_sites.entry(r).or_default().insert(iid);
                            }
                        }
                        Op::GetEnv { level, .. } => {
                            if let Some(r) = inst.result
                                && let Some(entry) = self
                                    .env_stack_at
                                    .get(iid.index())
                                    .and_then(|es| es.chain(LexEnvKind::Plain))
                                    .and_then(|ch| ch.at_level(*level))
                            {
                                val_env_sites
                                    .entry(r)
                                    .or_default()
                                    .extend(entry.sites.iter().copied());
                            }
                        }
                        Op::Mov { src } => {
                            if let Some(r) = inst.result {
                                env_copy_outs.entry(*src).or_default().push(r);
                            }
                        }
                        Op::Phi { entries } => {
                            if let Some(r) = inst.result {
                                for entry in entries {
                                    env_copy_outs.entry(entry.value).or_default().push(r);
                                }
                            }
                        }
                        Op::PutLexVar {
                            level, slot, kind, ..
                        } => {
                            let is_unknown_target = match self
                                .env_stack_at
                                .get(iid.index())
                                .and_then(|es| es.chain(*kind))
                                .and_then(|ch| ch.at_level(*level))
                            {
                                Some(entry) => {
                                    for &env_site in &entry.sites {
                                        self.lex_writers
                                            .entry((env_site, *slot))
                                            .or_default()
                                            .insert(fid);
                                        if links.inst_func(module, env_site) != Some(fid) {
                                            self.lex_captured_mutated.insert((env_site, *slot));
                                        }
                                    }
                                    entry.unknown || entry.sites.is_empty()
                                }
                                None => true,
                            };
                            if is_unknown_target && *kind != LexEnvKind::Patch {
                                unknown_mutated_lex_slots.insert((LexKindKey::from(*kind), *slot));
                            }
                        }
                        _ => {}
                    }
                }
            }
            if func_env_sites.len() > self.config.max_env_depth {
                depth_overflow_env_sites.extend(func_env_sites);
            }
        }

        if !unknown_mutated_lex_slots.is_empty() && !env_sites_by_kind.is_empty() {
            for &(env_site, lkey) in &env_sites_by_kind {
                for &(mut_lkey, mut_slot) in &unknown_mutated_lex_slots {
                    if mut_lkey == lkey {
                        self.lex_captured_mutated.insert((env_site, mut_slot));
                    }
                }
            }
            let mut escaped_by_kind: DetHashMap<LexKindKey, BTreeSet<InstId>> =
                DetHashMap::default();
            for (env_site, lkey) in depth_overflow_env_sites {
                escaped_by_kind.entry(lkey).or_default().insert(env_site);
            }
            if !val_env_sites.is_empty() {
                let mut wl: VecDeque<ValueId> = val_env_sites.keys().copied().collect();
                while let Some(v) = wl.pop_front() {
                    let Some(cur_sites) = val_env_sites.get(&v).cloned() else {
                        continue;
                    };
                    if let Some(outs) = env_copy_outs.get(&v) {
                        for &dst in outs {
                            let dst_set = val_env_sites.entry(dst).or_default();
                            let before = dst_set.len();
                            dst_set.extend(cur_sites.iter().copied());
                            if dst_set.len() > before {
                                wl.push_back(dst);
                            }
                        }
                    }
                }
                for fd in &module.functions {
                    if fd.is_external {
                        continue;
                    }
                    for &b in &fd.blocks {
                        let Some(bb) = module.block(b) else { continue };
                        for &iid in &bb.insts {
                            let Some(inst) = module.inst(iid) else {
                                continue;
                            };
                            inst.op.for_each_operand(|ov| {
                                let Some(sites) = val_env_sites.get(&ov) else {
                                    return;
                                };
                                let pure_env_base = match &inst.op {
                                    Op::Mov { .. } | Op::Phi { .. } => true,
                                    Op::NewLexEnv {
                                        parent: EnvBase::Value(ev),
                                        ..
                                    }
                                    | Op::NewLexEnvWithName {
                                        parent: EnvBase::Value(ev),
                                        ..
                                    }
                                    | Op::GetEnv {
                                        env: EnvBase::Value(ev),
                                        ..
                                    }
                                    | Op::GetLexVar {
                                        env: EnvBase::Value(ev),
                                        ..
                                    } => *ev == ov,
                                    Op::PutLexVar { env, value, .. } => {
                                        *env == EnvBase::Value(ov) && *value != ov
                                    }
                                    Op::DefineFunc { env, captures, .. } => {
                                        *env == EnvBase::Value(ov)
                                            && !captures.iter().any(|cap| cap.value == ov)
                                    }
                                    _ => false,
                                };
                                if !pure_env_base {
                                    for &es in sites {
                                        if let Some(&lkey) = env_site_kind_map.get(&es) {
                                            escaped_by_kind.entry(lkey).or_default().insert(es);
                                        }
                                    }
                                }
                            });
                        }
                    }
                }
            }
            for (lkey, set) in escaped_by_kind {
                self.ssa_escaped_env_sites_by_kind
                    .insert(lkey, set.into_iter().collect::<Vec<_>>().into_boxed_slice());
            }
        }
        drop((
            env_sites_by_kind,
            env_site_kind_map,
            val_env_sites,
            env_copy_outs,
        ));

        self.pure_builtins =
            PureBuiltinGuard::build(module, &written_globals, self.global_dyn_written);
        self.stringify_has_static_open_hazard = self.pure_builtins.has_proxy_mention;
        for acc in self.reactive.class_accessors() {
            self.accessor_props.insert(acc.prop);
        }
        let mut numeric_accessor_syms: Vec<Sym> = self
            .accessor_props
            .iter()
            .copied()
            .filter(|&p| is_numeric_prop_sym(module, p))
            .collect();
        numeric_accessor_syms.sort_unstable();
        self.numeric_accessor_props = numeric_accessor_syms.into_boxed_slice();

        let mut non_external_ctors: DetHashSet<FuncId> = DetHashSet::default();
        let mut non_sdk_view_ctors: DetHashSet<FuncId> = DetHashSet::default();
        let mut non_sdk_lifecycle_ctors: DetHashSet<FuncId> = DetHashSet::default();
        for &(cls_iid, in_func, ctor, heritage) in &raw_class_defs {
            let sites_entry = self.ctor_class_sites.entry(ctor).or_default();
            if !sites_entry.contains(&cls_iid) {
                sites_entry.push(cls_iid);
            }
            if self.reactive.is_direct_sdk_view_class(cls_iid) {
                self.external_super_class_sites.insert(cls_iid);
                non_external_ctors.insert(ctor);
                self.external_super_ctors.remove(&ctor);
                non_sdk_lifecycle_ctors.insert(ctor);
                self.sdk_lifecycle_super_ctors.remove(&ctor);
                if !non_sdk_view_ctors.contains(&ctor) {
                    self.sdk_view_super_ctors.insert(ctor);
                }
            } else if self.reactive.is_direct_sdk_lifecycle_class(cls_iid) {
                self.external_super_class_sites.insert(cls_iid);
                non_external_ctors.insert(ctor);
                self.external_super_ctors.remove(&ctor);
                non_sdk_view_ctors.insert(ctor);
                self.sdk_view_super_ctors.remove(&ctor);
                if !non_sdk_lifecycle_ctors.contains(&ctor) {
                    self.sdk_lifecycle_super_ctors.insert(ctor);
                }
            } else {
                non_sdk_view_ctors.insert(ctor);
                self.sdk_view_super_ctors.remove(&ctor);
                non_sdk_lifecycle_ctors.insert(ctor);
                self.sdk_lifecycle_super_ctors.remove(&ctor);
                let clean_ext = heritage.is_some_and(|h| {
                    is_clean_external_heritage(
                        module,
                        links,
                        in_func,
                        h,
                        &written_globals,
                        self.global_dyn_written,
                    )
                });
                if clean_ext {
                    self.external_super_class_sites.insert(cls_iid);
                    if !non_external_ctors.contains(&ctor) {
                        self.external_super_ctors.insert(ctor);
                    }
                } else {
                    non_external_ctors.insert(ctor);
                    self.external_super_ctors.remove(&ctor);
                }
            }
        }

        self.has_named_main_or_harness = self.config.harness_func.is_some()
            || module.functions.iter().any(|fd| {
                fd.role == erek_ir::FuncRole::SyntheticHarness
                    || crate::module_link::is_singleton_init_func(module, fd)
            });
        self.this_filter = ThisFilterIndex::build(
            module,
            links,
            base,
            &self.reactive,
            &self.env_stack_at,
            &self.lex_captured_mutated,
            &self.ctor_class_sites,
            &raw_class_defs,
        );

        if let Some(k) = self.config.context_collapse_threshold {
            for (fi, slot) in self.collapsed_0cfa.iter_mut().enumerate() {
                let fid = FuncId::new(fi as u32);
                if k == 0 || base.callers_of(fid).len() > k {
                    *slot = true;
                }
            }
        }

        for ch in ChannelDomain::ALL {
            let ci = ch.idx();
            self.mega_dyn_storage_channel[ci] = self.reactive.channel_write_site_count(ch)
                > self.config.canary_policy.max_exact_catchall_writes
                || self.reactive.dyn_channel_write_pressure(ch, base)
                    > self.config.canary_policy.max_exact_wildcard_writes;
            self.dyn_storage_read_active[ci] = self.reactive.has_any_dyn_channel_read(ch);
        }
        self.check_cancelled()
    }

    pub(super) fn is_base_slice_allowed(&self, callee: FuncId) -> bool {
        self.slice_allow
            .as_ref()
            .is_none_or(|allow| allow.get(callee.index()).copied().unwrap_or(false))
    }

    pub(super) fn try_record_dyn_hop(&mut self, callee: FuncId, next_hop: u8) -> bool {
        if self.slice_allow.is_none() {
            return true;
        }
        let Some(slot) = self.func_hop.get_mut(callee.index()) else {
            return false;
        };
        let updated = (*slot).min(next_hop);
        if updated > self.max_dyn_hop {
            return false;
        }
        *slot = updated;
        true
    }

    pub(super) fn activate_sliced(
        &mut self,
        caller_func: FuncId,
        target_fn: FuncId,
        target_ctx: PackedCtx,
        next_dyn_hop: u8,
    ) {
        if self.slice_allow.is_none() {
            return;
        }
        if self.try_record_dyn_hop(target_fn, next_dyn_hop) {
            self.activate(target_fn, target_ctx);
        } else {
            self.hop_cut_activations
                .insert((caller_func, target_fn, target_ctx));
        }
    }

    /// Promote an unseeded or previously sliced solver to whole-module mode (`#98`).
    pub(super) fn try_promote_to_whole_module(
        &mut self,
        steps: &mut usize,
    ) -> Result<(), ExecutionError> {
        self.check_cancelled()?;
        self.graph
            .enable_whole_module_local_cache(self.module.values.len());
        let had_sliced_scans = self.root_keep.is_some() && !self.scanned.is_empty();
        self.root_keep = None;
        self.slice_allow = None;

        if self.config.context_collapse_threshold.is_some()
            && self.module.functions.len() >= WHOLE_MODULE_0CFA_FUNC_THRESHOLD
        {
            self.config.context_collapse_threshold = Some(0);
            self.collapsed_0cfa.fill(true);
            self.distinct_call_sites_by_callee.clear();
            if !self.recorded_calls_by_callee.is_empty() {
                let mut prev_entries: Vec<(FuncId, Vec<(InstId, PackedCtx)>)> =
                    self.recorded_calls_by_callee.drain().collect();
                prev_entries.sort_unstable_by_key(|&(callee, _)| callee);
                for (callee, prev_pairs) in prev_entries {
                    let ci = callee.index();
                    if let Some(cnt) = self.counted_collapsed.get_mut(ci)
                        && !*cnt
                    {
                        *cnt = true;
                        self.stats.collapsed_0cfa_funcs += 1;
                    }
                    for (prev_call, prev_caller_ctx) in prev_pairs {
                        self.wire_call_into_ctx(
                            prev_call,
                            prev_caller_ctx,
                            callee,
                            PackedCtx::COLLAPSED,
                        );
                    }
                }
                self.drain_fires();
            }
        }
        if self.config.context_collapse_threshold == Some(0) {
            self.stats.global_0cfa = true;
        }

        if had_sliced_scans {
            let cut_calls = std::mem::take(&mut self.hop_cut_calls);
            if !cut_calls.is_empty() {
                let existing_calls = self.scanned_calls.clone();
                for (call, caller_ctx) in existing_calls {
                    if cut_calls.contains(&call) {
                        for &callee in self.base.callees_of_call_at(call) {
                            self.wire_call(call, caller_ctx, callee);
                        }
                        if let Some(pta_callees) =
                            self.call_targets.get(&(call, caller_ctx)).cloned()
                        {
                            for callee in pta_callees {
                                self.wire_call(call, caller_ctx, callee);
                            }
                        }
                    }
                }
            }
            for (_caller_fn, target_fn, target_ctx) in std::mem::take(&mut self.hop_cut_activations)
            {
                self.activate(target_fn, target_ctx);
            }
            let cut_fires: Vec<(u32, Obj)> = std::mem::take(&mut self.hop_cut_fires)
                .into_iter()
                .collect();
            for &(hid, obj) in &cut_fires {
                self.graph.clear_fired(hid, obj);
            }
            for (hid, obj) in cut_fires.into_iter().rev() {
                self.enqueue_fire(hid, obj);
            }
            if let Some(hfunc) = self.config.harness_func
                && self.scanned.contains(&(hfunc, PackedCtx::NONE))
            {
                self.rescan_harness_calls(hfunc, None);
            }
            self.drain_fires();
        }

        let harness_opt = self.config.harness_func.filter(|&hf| {
            self.module
                .func(hf)
                .is_some_and(|fd| !fd.is_bodyless() && !fd.blocks.is_empty())
        });
        if let Some(hfunc) = harness_opt {
            self.demand_base_ctx = true;
            self.seal_internal_esm_exports =
                compute_seal_internal_esm_exports(self.module, self.links, Some(hfunc), true);
            self.seed_demand_whole_module_roots(hfunc, had_sliced_scans);
        } else {
            self.demand_base_ctx = false;
            self.seal_internal_esm_exports = false;
            for fi in 0..self.module.functions.len() {
                self.activate(FuncId::new(fi as u32), PackedCtx::NONE);
            }
        }
        self.try_pump(steps)
    }

    /// Expand a demand-driven session with newly accumulated roots (`#98`).
    pub(super) fn try_expand_sliced(
        &mut self,
        accumulated_roots: &BTreeSet<FuncId>,
        new_allow: &[bool],
        new_hop: &[u8],
        new_roots: &[FuncId],
        steps: &mut usize,
    ) -> Result<(), ExecutionError> {
        self.check_cancelled()?;
        let had_previous_scans = !self.scanned.is_empty();
        self.root_keep = Some(accumulated_roots.clone());
        match &mut self.slice_allow {
            None => {
                self.slice_allow = Some(new_allow.to_vec());
            }
            Some(cur) => {
                for (slot, &na) in cur.iter_mut().zip(new_allow.iter()) {
                    *slot |= na;
                }
            }
        }
        for (slot, &nh) in self.func_hop.iter_mut().zip(new_hop.iter()) {
            *slot = (*slot).min(nh);
        }

        if had_previous_scans {
            // Re-wire any previously hop-cut call edges that are now within range.
            let prev_cuts: Vec<InstId> = self.hop_cut_calls.iter().copied().collect();
            for call in prev_cuts {
                let caller_fn = self
                    .base
                    .edge_at(call)
                    .map(|e| e.caller)
                    .or_else(|| self.links.inst_func(self.module, call));
                let next_hop = caller_fn
                    .and_then(|f| self.func_hop.get(f.index()).copied())
                    .unwrap_or(u8::MAX)
                    .saturating_add(1);
                let mut still_cut = false;
                let matching_ctxs: Vec<PackedCtx> = self
                    .scanned_calls
                    .iter()
                    .filter_map(|&(c, ctx)| (c == call).then_some(ctx))
                    .collect();
                for caller_ctx in matching_ctxs {
                    for &bc in self.base.callees_of_call_at(call) {
                        if self.is_base_slice_allowed(bc) {
                            self.wire_call(call, caller_ctx, bc);
                        } else {
                            still_cut = true;
                        }
                    }
                    if let Some(pta_callees) = self.call_targets.get(&(call, caller_ctx)).cloned() {
                        for pc in pta_callees {
                            if self.try_record_dyn_hop(pc, next_hop) {
                                self.wire_call(call, caller_ctx, pc);
                            } else {
                                still_cut = true;
                            }
                        }
                    }
                }
                if !still_cut {
                    self.hop_cut_calls.remove(&call);
                }
            }
            let prev_acts: Vec<(FuncId, FuncId, PackedCtx)> =
                self.hop_cut_activations.iter().copied().collect();
            for item @ (caller_fn, target_fn, target_ctx) in prev_acts {
                let next_hop = self
                    .func_hop
                    .get(caller_fn.index())
                    .copied()
                    .unwrap_or(u8::MAX)
                    .saturating_add(1);
                if self.is_base_slice_allowed(target_fn)
                    || self.try_record_dyn_hop(target_fn, next_hop)
                {
                    self.hop_cut_activations.remove(&item);
                    self.activate(target_fn, target_ctx);
                }
            }
            let prev_fires: Vec<(u32, Obj)> = std::mem::take(&mut self.hop_cut_fires)
                .into_iter()
                .collect();
            for &(hid, obj) in &prev_fires {
                self.graph.clear_fired(hid, obj);
            }
            for (hid, obj) in prev_fires.into_iter().rev() {
                self.enqueue_fire(hid, obj);
            }

            if let Some(hfunc) = self.config.harness_func
                && self.scanned.contains(&(hfunc, PackedCtx::NONE))
            {
                self.rescan_harness_calls(hfunc, Some(accumulated_roots));
            }
            self.drain_fires();
        }

        for &rf in new_roots {
            self.activate(rf, PackedCtx::NONE);
        }
        self.try_pump(steps)
    }

    fn rescan_harness_calls(&mut self, hfunc: FuncId, root_keep: Option<&BTreeSet<FuncId>>) {
        let Some(fd) = self.module.func(hfunc) else {
            return;
        };
        let blocks = fd.blocks.clone();
        let active_receivers = root_keep
            .map(|rk| collect_active_harness_receivers_in(self.module, self.base, &blocks, rk))
            .unwrap_or_default();
        let ctx = PackedCtx::NONE;
        let local = |v: ValueId| Ptr::Local(v, ctx);
        let already_scanned_calls: DetHashSet<InstId> = self
            .scanned_calls
            .iter()
            .filter_map(|&(c, c_ctx)| (c_ctx == ctx).then_some(c))
            .collect();

        for b in blocks {
            let Some(bb) = self.module.block(b) else {
                continue;
            };
            for &iid in &bb.insts {
                let Some(inst) = self.module.inst(iid) else {
                    continue;
                };
                if let Op::CallStatic { callee, args } = &inst.op {
                    let target_callee = *callee;
                    let has_non_const_arg = args.iter().any(|&a| !is_load_const(self.module, a));
                    let is_init = self.module.func(target_callee).is_some_and(|tfd| {
                        crate::module_link::is_singleton_init_func(self.module, tfd)
                    });
                    let keep_target = root_keep.is_none()
                        || is_init
                        || has_non_const_arg
                        || root_keep.is_some_and(|rk| rk.contains(&target_callee));
                    if keep_target {
                        if !already_scanned_calls.contains(&iid) {
                            self.scanned_calls.push((iid, ctx));
                            self.untainted_calls.push((iid, ctx));
                            if self
                                .call_targets
                                .entry((iid, ctx))
                                .or_default()
                                .insert(target_callee)
                            {
                                self.stats.call_edges_resolved += 1;
                            }
                        }
                        let _ = self.try_record_dyn_hop(target_callee, 1);
                        self.wire_call(iid, ctx, target_callee);
                    }
                    continue;
                }
                let Op::Call {
                    callee,
                    this,
                    args,
                    kind,
                } = &inst.op
                else {
                    continue;
                };
                let (callee_val, this, args, kind) = (*callee, *this, args.clone(), *kind);
                let has_non_const_arg =
                    kind != CallKind::New && args.iter().any(|&a| !is_load_const(self.module, a));
                let has_active_this = this.is_some_and(|t| active_receivers.contains(&t))
                    || inst.result.is_some_and(|r| active_receivers.contains(&r));
                let base_callees = self.base.callees_of_call_at(iid);
                let any_kept = root_keep.is_none()
                    || base_callees.is_empty()
                    || has_non_const_arg
                    || has_active_this
                    || root_keep.is_some_and(|rk| base_callees.iter().any(|c| rk.contains(c)));
                if !any_kept {
                    continue;
                }
                if !already_scanned_calls.contains(&iid) {
                    self.scanned_calls.push((iid, ctx));
                    self.untainted_calls.push((iid, ctx));
                    if matches!(
                        kind,
                        CallKind::Apply | CallKind::SuperSpread | CallKind::NewSpread
                    ) && let Some(&arr_val) = args.first()
                    {
                        let spread_ptr = Ptr::SpreadElem(iid, ctx);
                        self.load_results.push(spread_ptr);
                        self.register(
                            local(arr_val),
                            Handler::Load {
                                result: spread_ptr,
                                read: Read::Index,
                            },
                        );
                    }
                    self.register(
                        local(callee_val),
                        Handler::Call {
                            call: iid,
                            caller_ctx: ctx,
                        },
                    );
                }
                for &target_callee in base_callees {
                    let keep_target = root_keep.is_none()
                        || has_non_const_arg
                        || has_active_this
                        || root_keep.is_some_and(|rk| rk.contains(&target_callee));
                    if keep_target {
                        let _ = self.try_record_dyn_hop(target_callee, 1);
                        self.wire_call(iid, ctx, target_callee);
                    }
                }
            }
        }
    }

    /// Queue fact `o ∈ pts(p)`.
    #[inline]
    pub(super) fn add_fact(&mut self, p: Ptr, o: Obj) {
        self.graph.add_fact(p, o);
    }

    /// Add subset edge `s → t` (delta half two: a new edge catches up
    /// with everything in `s \ t` via bulk bitwise difference-union; `#98`).
    pub(super) fn add_edge(&mut self, s: Ptr, t: Ptr) {
        if self.graph.add_edge(s, t) {
            self.stats.flow_edges += 1;
        }
    }

    /// Push one `(handler_id, obj)` firing onto the deferred workstack.
    #[inline]
    pub(super) fn enqueue_fire(&mut self, id: u32, o: Obj) {
        self.fire_stack.push(FireStep::Fire(id, o));
    }

    /// ECMA-262 §10.4.2.4: whether `(o, loc)` is a concrete exotic `Array`
    /// allocation (`AllocArray`, `CopyRestArgs`, or `GetUnmappedArgs`) whose
    /// own `"length"` property is an unconfigurable `ToUint32` primitive `Number`.
    #[inline]
    pub(super) fn is_exotic_array_site(&self, o: Obj, loc: ObjLoc) -> bool {
        matches!(o, Obj::Site { .. })
            && matches!(loc, ObjLoc::Site(site, _) if matches!(
                self.module.inst(site).map(|i| &i.op),
                Some(
                    Op::AllocArray { .. }
                        | Op::NewArray { .. }
                        | Op::CopyRestArgs { .. }
                        | Op::GetUnmappedArgs
                )
            ))
    }

    /// Attach an already-allocated `handler_id` onto an additional `base` pointer
    /// and enqueue immediate catch-up firings onto `self.fire_stack`.
    pub(super) fn attach_existing_handler_deferred(&mut self, id: u32, base: Ptr) {
        self.graph
            .attach_handler_and_catch_up(id, base, &mut self.fire_stack);
    }

    #[inline]
    pub(super) fn handler_next_dyn_hop(&self, handler_id: u32) -> u8 {
        self.handler_caller
            .get(handler_id as usize)
            .copied()
            .flatten()
            .and_then(|f| self.func_hop.get(f.index()).copied())
            .map_or(1, |h| h.saturating_add(1))
    }

    /// Register a handler and enqueue immediate catch-up firings onto
    /// `self.fire_stack` without re-entering `drain_fires`.
    pub(super) fn register_deferred(&mut self, base: Ptr, handler: Handler) {
        let id = self.handlers.len() as u32;
        self.handlers.push((base, handler));
        self.handler_caller.push(self.active_scan_func);
        self.graph
            .register_handler_and_catch_up(id, base, &mut self.fire_stack);
    }

    /// Register a statement handler on a base pointer.
    pub(super) fn register(&mut self, base: Ptr, handler: Handler) {
        self.register_deferred(base, handler);
        self.drain_fires();
    }

    /// Iteratively drain all pending `FireStep`s on `self.fire_stack` without
    /// direct or mutual call-stack recursion.
    pub(super) fn drain_fires(&mut self) {
        if self.cancelled {
            self.fire_stack.clear();
            return;
        }
        while let Some(step) = self.fire_stack.pop() {
            if self.poll_cancelled_periodic().is_err() {
                self.fire_stack.clear();
                return;
            }
            let (id, oid, o) = match step {
                FireStep::AddEdge(s, t) => {
                    self.add_edge(s, t);
                    continue;
                }
                FireStep::Fire(id, o) => {
                    let oid = self.graph.intern_obj(o);
                    (id, oid, o)
                }
                FireStep::FireId(id, oid) => (id, oid, self.graph.obj(oid)),
            };
            if !self.graph.mark_fired(id, oid) {
                continue;
            }
            let (_, handler) = self.handlers[id as usize];
            match handler {
                Handler::Store {
                    value,
                    slot,
                    is_own_define,
                } => match o.loc() {
                    Some(loc) => {
                        if let Some(grp) = self.mega_canary_group(loc) {
                            self.taint_mega_canary_deferred(grp);
                            if !matches!(slot, Slot::Private(_)) {
                                self.register_deferred(value, Handler::TaintEscape);
                            }
                            continue;
                        }
                        if !is_own_define && let Obj::Site { site, .. } = o {
                            self.fire_static_arkts_store_accessor(id, o, site, slot, value);
                        }
                        if !is_own_define
                            && let Slot::Named(n) = slot
                            && self.fire_store_named_accessor(id, o, loc, n, value)
                        {
                            continue;
                        }
                        if !is_own_define
                            && matches!(slot, Slot::Index)
                            && !self.numeric_accessor_props.is_empty()
                        {
                            for i in 0..self.numeric_accessor_props.len() {
                                let p = self.numeric_accessor_props[i];
                                let _ = self.fire_store_named_accessor(id, o, loc, p, value);
                            }
                        }
                        if self.tainted_locs.contains(&loc) && !matches!(slot, Slot::Private(_)) {
                            self.register_deferred(value, Handler::TaintEscape);
                        }
                        if let Slot::Named(n) = slot
                            && self.length_syms.contains(&n)
                            && self.is_exotic_array_site(o, loc)
                        {
                            continue;
                        }
                        self.fire_stack
                            .push(FireStep::AddEdge(value, Ptr::Field(loc, slot)));
                        if !matches!(slot, Slot::Private(_) | Slot::ReactiveCellVal)
                            && self.own_written_slots.entry(loc).or_default().insert(slot)
                        {
                            match slot {
                                Slot::Named(n) => {
                                    self.drain_filter_this_named_waiters(loc, n);
                                }
                                Slot::Index => {
                                    self.drain_filter_this_index_waiters(loc);
                                }
                                Slot::Dynamic => {
                                    self.drain_filter_this_wild_waiters(loc);
                                }
                                Slot::Private(_) | Slot::ReactiveCellVal => {}
                            }
                        }
                        let rearm = self.note_bucket_rearms(loc, slot);
                        for (rid, ro) in rearm.into_iter().rev() {
                            self.fire_stack.push(FireStep::Fire(rid, ro));
                        }
                        if let Slot::Named(n) = slot
                            && is_numeric_prop_sym(self.module, n)
                        {
                            if self
                                .own_written_slots
                                .entry(loc)
                                .or_default()
                                .insert(Slot::Index)
                            {
                                self.drain_filter_this_index_waiters(loc);
                            }
                            self.fire_stack
                                .push(FireStep::AddEdge(value, Ptr::Field(loc, Slot::Index)));
                            let idx_rearm = self.note_bucket_rearms(loc, Slot::Index);
                            for (rid, ro) in idx_rearm.into_iter().rev() {
                                self.fire_stack.push(FireStep::Fire(rid, ro));
                            }
                        }
                    }
                    None => match o {
                        Obj::GlobalThis => match slot {
                            Slot::Named(name) => {
                                self.register_deferred(value, Handler::TaintEscape);
                                self.fire_stack
                                    .push(FireStep::AddEdge(value, Ptr::Global(name)));
                                if is_numeric_prop_sym(self.module, name) {
                                    self.fire_stack
                                        .push(FireStep::AddEdge(value, Ptr::GlobalDynamic));
                                }
                            }
                            Slot::Index | Slot::Dynamic => {
                                self.register_deferred(value, Handler::TaintEscape);
                                self.fire_stack
                                    .push(FireStep::AddEdge(value, Ptr::GlobalDynamic));
                            }
                            Slot::Private(_) => {
                                if self.demand_base_ctx {
                                    self.register_deferred(value, Handler::ActivateEscaped);
                                }
                            }
                            Slot::ReactiveCellVal => {}
                        },
                        Obj::Unknown => {
                            self.register_deferred(value, Handler::TaintEscape);
                        }
                        Obj::Site { .. } | Obj::Proto(_) => {}
                    },
                },
                Handler::Load { result, read } => match o.loc() {
                    Some(loc) => {
                        if self.is_mega_storage_canary_loc(loc) {
                            self.fire_mega_storage_load_deferred(id, loc, result, read);
                            continue;
                        }
                        if let Obj::Site { site, .. } = o {
                            self.fire_static_arkts_load_accessor(id, o, site, result, read);
                        }
                        if let Read::Named(n) = read {
                            if self.length_syms.contains(&n) && self.is_exotic_array_site(o, loc) {
                                continue;
                            }
                            self.fire_load_named_accessor(id, o, loc, n, result);
                        } else if matches!(read, Read::Index)
                            && !self.numeric_accessor_props.is_empty()
                        {
                            for i in 0..self.numeric_accessor_props.len() {
                                let p = self.numeric_accessor_props[i];
                                self.fire_load_named_accessor(id, o, loc, p, result);
                            }
                        }
                        let slots: Vec<Slot> = match read {
                            Read::Named(n) => {
                                if is_numeric_prop_sym(self.module, n) {
                                    vec![Slot::Named(n), Slot::Index, Slot::Dynamic]
                                } else {
                                    vec![Slot::Named(n), Slot::Dynamic]
                                }
                            }
                            Read::Index => vec![Slot::Index, Slot::Dynamic],
                            Read::Private(pslot) => vec![Slot::Private(pslot)],
                            Read::All => {
                                self.dyn_loads_by_obj
                                    .entry(loc)
                                    .or_default()
                                    .insert((id, o));
                                self.buckets
                                    .get(&loc)
                                    .map(|b| {
                                        b.iter()
                                            .copied()
                                            .filter(|s| {
                                                !matches!(
                                                    s,
                                                    Slot::Private(_) | Slot::ReactiveCellVal
                                                )
                                            })
                                            .collect()
                                    })
                                    .unwrap_or_default()
                            }
                        };
                        for slot in slots {
                            self.add_edge(Ptr::Field(loc, slot), result);
                        }
                    }
                    None => match o {
                        Obj::GlobalThis => match read {
                            Read::Named(name) => {
                                self.add_edge(Ptr::Global(name), result);
                                self.add_edge(Ptr::GlobalDynamic, result);
                            }
                            Read::Index | Read::All => {
                                self.add_edge(Ptr::GlobalDynamic, result);
                                self.add_fact(result, Obj::Unknown);
                            }
                            Read::Private(_) => {
                                self.add_fact(result, Obj::Unknown);
                            }
                        },
                        Obj::Unknown | Obj::Site { .. } | Obj::Proto(_) => {
                            self.add_fact(result, Obj::Unknown);
                        }
                    },
                },
                Handler::Call { call, caller_ctx } => {
                    self.resolve_call(call, caller_ctx, o);
                }
                Handler::CopyProps {
                    dst_base,
                    excl_idx,
                    invoke_accessors,
                } => match o.loc() {
                    Some(src_loc) => {
                        if let Some(grp) = self.mega_canary_group(src_loc) {
                            self.taint_mega_canary_deferred(grp);
                            self.register_deferred(dst_base, Handler::TaintEscape);
                            continue;
                        }
                        self.register_deferred(
                            dst_base,
                            Handler::CopyFromSrc {
                                src_loc,
                                excl_idx,
                                respect_own_methods: false,
                                invoke_accessors,
                            },
                        );
                    }
                    None => {
                        let from_global = matches!(o, Obj::GlobalThis);
                        self.register_deferred(dst_base, Handler::TaintDynamic { from_global });
                    }
                },
                Handler::CopyFromSrc {
                    src_loc,
                    excl_idx,
                    respect_own_methods,
                    invoke_accessors,
                } => {
                    if let Some(src_grp) = self.mega_canary_group(src_loc) {
                        self.taint_mega_canary_deferred(src_grp);
                        if o.loc().is_some() {
                            self.taint_escaped_obj_deferred(o);
                        } else if matches!(o, Obj::GlobalThis) {
                            self.add_fact(Ptr::GlobalDynamic, Obj::Unknown);
                        }
                        continue;
                    }
                    match o.loc() {
                        Some(dst_loc) => {
                            if let Some(dst_grp) = self.mega_canary_group(dst_loc) {
                                self.taint_mega_canary_deferred(dst_grp);
                                self.taint_escaped_obj_deferred(Obj::Proto(src_loc));
                                continue;
                            }
                            if src_loc == dst_loc {
                                continue;
                            }
                            self.dyn_loads_by_obj
                                .entry(src_loc)
                                .or_default()
                                .insert((id, o));
                            if !respect_own_methods {
                                if self.copied_locs.insert(dst_loc) {
                                    self.drain_filter_this_wild_waiters(dst_loc);
                                }
                                self.fire_copy_source_getters(
                                    id,
                                    src_loc,
                                    o,
                                    dst_loc,
                                    excl_idx,
                                    invoke_accessors,
                                );
                            }
                            let src_slots: Vec<Slot> = self
                                .buckets
                                .get(&src_loc)
                                .map(|b| {
                                    b.iter()
                                        .copied()
                                        .filter(|s| {
                                            !matches!(s, Slot::Private(_) | Slot::ReactiveCellVal)
                                        })
                                        .collect()
                                })
                                .unwrap_or_default();
                            for slot in src_slots {
                                if let Slot::Named(sym) = slot
                                    && self
                                        .copy_excluded
                                        .get(excl_idx as usize)
                                        .is_some_and(|ex| ex.contains(&sym))
                                {
                                    continue;
                                }
                                if respect_own_methods
                                    && self.own_class_members.contains(&(dst_loc, slot))
                                {
                                    continue;
                                }
                                if invoke_accessors
                                    && let Slot::Named(sym) = slot
                                    && self.fire_store_named_accessor(
                                        id,
                                        o,
                                        dst_loc,
                                        sym,
                                        Ptr::Field(src_loc, slot),
                                    )
                                {
                                    continue;
                                }
                                self.fire_stack.push(FireStep::AddEdge(
                                    Ptr::Field(src_loc, slot),
                                    Ptr::Field(dst_loc, slot),
                                ));
                                let rearm = self.note_bucket_rearms(dst_loc, slot);
                                for (rid, ro) in rearm.into_iter().rev() {
                                    self.fire_stack.push(FireStep::Fire(rid, ro));
                                }
                            }
                            if self.tainted_locs.contains(&src_loc) {
                                self.add_fact(Ptr::Field(dst_loc, Slot::Dynamic), Obj::Unknown);
                                let rearm = self.note_bucket_rearms(dst_loc, Slot::Dynamic);
                                for (rid, ro) in rearm.into_iter().rev() {
                                    self.fire_stack.push(FireStep::Fire(rid, ro));
                                }
                            }
                        }
                        None => {
                            if matches!(o, Obj::GlobalThis) {
                                self.dyn_loads_by_obj
                                    .entry(src_loc)
                                    .or_default()
                                    .insert((id, o));
                                let src_slots: Vec<Slot> = self
                                    .buckets
                                    .get(&src_loc)
                                    .map(|b| {
                                        b.iter()
                                            .copied()
                                            .filter(|s| !matches!(s, Slot::Private(_)))
                                            .collect()
                                    })
                                    .unwrap_or_default();
                                for slot in src_slots {
                                    match slot {
                                        Slot::Named(sym) => {
                                            if self
                                                .copy_excluded
                                                .get(excl_idx as usize)
                                                .is_some_and(|ex| ex.contains(&sym))
                                            {
                                                continue;
                                            }
                                            self.fire_stack.push(FireStep::AddEdge(
                                                Ptr::Field(src_loc, slot),
                                                Ptr::Global(sym),
                                            ));
                                            if is_numeric_prop_sym(self.module, sym) {
                                                self.fire_stack.push(FireStep::AddEdge(
                                                    Ptr::Field(src_loc, slot),
                                                    Ptr::GlobalDynamic,
                                                ));
                                            }
                                        }
                                        Slot::Index | Slot::Dynamic => {
                                            self.fire_stack.push(FireStep::AddEdge(
                                                Ptr::Field(src_loc, slot),
                                                Ptr::GlobalDynamic,
                                            ));
                                        }
                                        Slot::Private(_) | Slot::ReactiveCellVal => {}
                                    }
                                }
                                if self.tainted_locs.contains(&src_loc) {
                                    self.add_fact(Ptr::GlobalDynamic, Obj::Unknown);
                                }
                            } else if matches!(o, Obj::Unknown) {
                                self.taint_escaped_obj_deferred(Obj::Proto(src_loc));
                            }
                        }
                    }
                }
                Handler::InheritClass { sub_site, sub_ctx } => {
                    let sub_cls_loc = ObjLoc::Site(sub_site, sub_ctx);
                    let sub_proto_loc = ObjLoc::ClassProto(sub_site, sub_ctx);
                    let sub_super_proto = ObjLoc::SuperProto(sub_site, sub_ctx);
                    let sub_super_static = ObjLoc::SuperStatic(sub_site, sub_ctx);
                    match o {
                        Obj::Site {
                            site: base_site,
                            ctx: base_ctx,
                            callable,
                            ..
                        } => {
                            let base_cls_loc = ObjLoc::Site(base_site, base_ctx);
                            if callable.is_some() {
                                self.add_fact(Ptr::SuperCtor(sub_site, sub_ctx), o);
                            }
                            let st_id = self.handlers.len() as u32;
                            self.handlers.push((
                                Ptr::SuperCtor(sub_site, sub_ctx),
                                Handler::CopyFromSrc {
                                    src_loc: base_cls_loc,
                                    excl_idx: 0,
                                    respect_own_methods: true,
                                    invoke_accessors: false,
                                },
                            ));
                            self.fire_stack
                                .push(FireStep::Fire(st_id, Obj::Proto(sub_cls_loc)));

                            let sst_id = self.handlers.len() as u32;
                            self.handlers.push((
                                Ptr::SuperCtor(sub_site, sub_ctx),
                                Handler::CopyFromSrc {
                                    src_loc: base_cls_loc,
                                    excl_idx: 0,
                                    respect_own_methods: false,
                                    invoke_accessors: false,
                                },
                            ));
                            self.fire_stack
                                .push(FireStep::Fire(sst_id, Obj::Proto(sub_super_static)));

                            if self.class_sites.contains(&base_site) {
                                let prev_super = self.class_super_sites.insert(sub_site, base_site);
                                let subs = self.class_sub_sites.entry(base_site).or_default();
                                if !subs.contains(&sub_site) {
                                    subs.push(sub_site);
                                }
                                if prev_super != Some(base_site)
                                    && !self.mega_class_dep_locs.is_empty()
                                {
                                    self.rearm_mega_storage_class_super_deferred(sub_site);
                                }
                                let base_proto_loc = ObjLoc::ClassProto(base_site, base_ctx);
                                let pr_id = self.handlers.len() as u32;
                                self.handlers.push((
                                    Ptr::SuperCtor(sub_site, sub_ctx),
                                    Handler::CopyFromSrc {
                                        src_loc: base_proto_loc,
                                        excl_idx: 0,
                                        respect_own_methods: true,
                                        invoke_accessors: false,
                                    },
                                ));
                                self.fire_stack
                                    .push(FireStep::Fire(pr_id, Obj::Proto(sub_proto_loc)));

                                let spr_id = self.handlers.len() as u32;
                                self.handlers.push((
                                    Ptr::SuperCtor(sub_site, sub_ctx),
                                    Handler::CopyFromSrc {
                                        src_loc: base_proto_loc,
                                        excl_idx: 0,
                                        respect_own_methods: false,
                                        invoke_accessors: false,
                                    },
                                ));
                                self.fire_stack
                                    .push(FireStep::Fire(spr_id, Obj::Proto(sub_super_proto)));
                            } else {
                                let ps_list = self.proto_syms.clone();
                                for psym in ps_list {
                                    let base_proto_ptr =
                                        Ptr::Field(base_cls_loc, Slot::Named(psym));
                                    for target_loc in [sub_proto_loc, sub_super_proto] {
                                        self.register_deferred(
                                            base_proto_ptr,
                                            Handler::LinkProtoFromBase {
                                                child_loc: target_loc,
                                            },
                                        );
                                    }
                                }
                            }
                        }
                        Obj::Proto(parent_loc) => {
                            if let Some(grp) = self.mega_canary_group(parent_loc) {
                                self.taint_mega_canary_deferred(grp);
                                self.add_fact(Ptr::SuperCtor(sub_site, sub_ctx), Obj::Unknown);
                                for loc in [
                                    sub_cls_loc,
                                    sub_proto_loc,
                                    sub_super_proto,
                                    sub_super_static,
                                ] {
                                    self.add_fact(Ptr::Field(loc, Slot::Dynamic), Obj::Unknown);
                                    let rearm = self.note_bucket_rearms(loc, Slot::Dynamic);
                                    for (rid, ro) in rearm.into_iter().rev() {
                                        self.fire_stack.push(FireStep::Fire(rid, ro));
                                    }
                                }
                                continue;
                            }
                            let pr_id = self.handlers.len() as u32;
                            self.handlers.push((
                                Ptr::SuperCtor(sub_site, sub_ctx),
                                Handler::CopyFromSrc {
                                    src_loc: parent_loc,
                                    excl_idx: 0,
                                    respect_own_methods: true,
                                    invoke_accessors: false,
                                },
                            ));
                            self.fire_stack
                                .push(FireStep::Fire(pr_id, Obj::Proto(sub_proto_loc)));
                        }
                        Obj::Unknown | Obj::GlobalThis => {
                            self.add_fact(Ptr::SuperCtor(sub_site, sub_ctx), Obj::Unknown);
                            let clean_ext = matches!(o, Obj::Unknown)
                                && self.external_super_class_sites.contains(&sub_site);
                            let taint_locs: &[ObjLoc] = if clean_ext {
                                &[sub_super_proto, sub_super_static]
                            } else {
                                &[
                                    sub_cls_loc,
                                    sub_proto_loc,
                                    sub_super_proto,
                                    sub_super_static,
                                ]
                            };
                            for &loc in taint_locs {
                                self.add_fact(Ptr::Field(loc, Slot::Dynamic), Obj::Unknown);
                                let rearm = self.note_bucket_rearms(loc, Slot::Dynamic);
                                for (rid, ro) in rearm.into_iter().rev() {
                                    self.fire_stack.push(FireStep::Fire(rid, ro));
                                }
                            }
                        }
                    }
                }
                Handler::LinkProtoFromBase { child_loc } => {
                    if let Some(child_grp) = self.mega_canary_group(child_loc) {
                        self.taint_mega_canary_deferred(child_grp);
                        if o.loc().is_some() {
                            self.taint_escaped_obj_deferred(o);
                        }
                        continue;
                    }
                    match o.loc() {
                        Some(parent_loc) => {
                            if let Some(parent_grp) = self.mega_canary_group(parent_loc) {
                                self.taint_mega_canary_deferred(parent_grp);
                                self.add_fact(Ptr::Field(child_loc, Slot::Dynamic), Obj::Unknown);
                                let rearm = self.note_bucket_rearms(child_loc, Slot::Dynamic);
                                for (rid, ro) in rearm.into_iter().rev() {
                                    self.fire_stack.push(FireStep::Fire(rid, ro));
                                }
                                continue;
                            }
                            if parent_loc != child_loc {
                                let cp_id = self.handlers.len() as u32;
                                self.handlers.push((
                                    Ptr::Field(child_loc, Slot::Dynamic),
                                    Handler::CopyFromSrc {
                                        src_loc: parent_loc,
                                        excl_idx: 0,
                                        respect_own_methods: true,
                                        invoke_accessors: false,
                                    },
                                ));
                                self.fire_stack
                                    .push(FireStep::Fire(cp_id, Obj::Proto(child_loc)));
                            }
                        }
                        None => {
                            if matches!(o, Obj::Unknown | Obj::GlobalThis) {
                                self.add_fact(Ptr::Field(child_loc, Slot::Dynamic), Obj::Unknown);
                                let rearm = self.note_bucket_rearms(child_loc, Slot::Dynamic);
                                for (rid, ro) in rearm.into_iter().rev() {
                                    self.fire_stack.push(FireStep::Fire(rid, ro));
                                }
                            }
                        }
                    }
                }
                Handler::SetObjProto { proto_ptr } => {
                    if let Some(child_loc) = o.loc() {
                        if let Some(grp) = self.mega_canary_group(child_loc) {
                            self.taint_mega_canary_deferred(grp);
                            self.register_deferred(proto_ptr, Handler::TaintEscape);
                            continue;
                        }
                        if self.copied_locs.insert(child_loc) {
                            self.drain_filter_this_wild_waiters(child_loc);
                        }
                        self.register_deferred(proto_ptr, Handler::LinkProtoFromBase { child_loc });
                    }
                }
                Handler::TaintDynamic { from_global } => match o.loc() {
                    Some(loc) => {
                        if let Some(grp) = self.mega_canary_group(loc) {
                            self.taint_mega_canary_deferred(grp);
                            continue;
                        }
                        if from_global {
                            self.fire_stack.push(FireStep::AddEdge(
                                Ptr::GlobalDynamic,
                                Ptr::Field(loc, Slot::Dynamic),
                            ));
                        }
                        self.add_fact(Ptr::Field(loc, Slot::Dynamic), Obj::Unknown);
                        let rearm = self.note_bucket_rearms(loc, Slot::Dynamic);
                        for (rid, ro) in rearm.into_iter().rev() {
                            self.fire_stack.push(FireStep::Fire(rid, ro));
                        }
                    }
                    None => {
                        if matches!(o, Obj::GlobalThis) {
                            self.add_fact(Ptr::GlobalDynamic, Obj::Unknown);
                        }
                    }
                },
                Handler::TaintEscape => {
                    self.taint_escaped_obj_deferred(o);
                }
                Handler::TaintEscapeIndex => {
                    if let Some(loc) = o.loc() {
                        if let Some(grp) = self.mega_canary_group(loc) {
                            self.taint_mega_canary_deferred(grp);
                            continue;
                        }
                        self.add_fact(Ptr::Field(loc, Slot::Index), Obj::Unknown);
                        let rearm = self.note_bucket_rearms(loc, Slot::Index);
                        for (rid, ro) in rearm.into_iter().rev() {
                            self.fire_stack.push(FireStep::Fire(rid, ro));
                        }
                    }
                }
                Handler::ReactiveInitWrapper { .. }
                | Handler::ReactiveProvide { .. }
                | Handler::ReactiveUnwrapVal { .. }
                | Handler::ReactiveWriteThroughWrapper { .. }
                | Handler::ReactiveWrapperGet { .. }
                | Handler::ReactiveWrapperSet { .. }
                | Handler::AttachAccessor { .. }
                | Handler::ReactiveCall(_) => {
                    self.fire_reactive_handler(id, handler, o);
                }
                Handler::ActivateEscaped => {
                    self.activate_escaped_obj_deferred(o);
                }
                Handler::EscapeSrcIfOpenDst { src_ptr } => match o {
                    Obj::Unknown => {
                        self.register_deferred(src_ptr, Handler::TaintEscape);
                    }
                    Obj::GlobalThis if self.demand_base_ctx => {
                        self.register_deferred(src_ptr, Handler::ActivateEscaped);
                    }
                    _ => {}
                },
                Handler::ActivateSealedAccessorIfOpen {
                    getter_ptr,
                    setter_ptr,
                    getter_fn,
                    setter_fn,
                } => {
                    if self.demand_base_ctx && matches!(o, Obj::Unknown | Obj::GlobalThis) {
                        self.register_deferred(getter_ptr, Handler::ActivateEscaped);
                        self.register_deferred(setter_ptr, Handler::ActivateEscaped);
                        if let Some(g) = getter_fn.to_opt() {
                            self.activate(g, PackedCtx::NONE);
                        }
                        if let Some(s) = setter_fn.to_opt() {
                            self.activate(s, PackedCtx::NONE);
                        }
                    }
                }
                Handler::FilterThis { dst, prop, callee } => {
                    self.fire_filter_this_handler(id, dst, prop, callee, o);
                }
                Handler::ChannelInitObj { .. } | Handler::DynamicChannelHandleCall { .. } => {
                    self.fire_storage_handler(id, handler, o);
                }
                Handler::JsonStringifyVal {
                    call_site,
                    caller_ctx,
                } => {
                    self.fire_json_stringify_val(id, call_site, caller_ctx, o);
                }
                Handler::JsonStringifyToJson {
                    call_site,
                    caller_ctx,
                    recv_obj,
                    stringify_hid,
                } => {
                    self.fire_json_stringify_to_json(
                        id,
                        call_site,
                        caller_ctx,
                        recv_obj,
                        stringify_hid,
                        o,
                    );
                }
                Handler::RecordMegaStorageObj { group, is_recorded } => {
                    self.fire_record_mega_canary_obj(group, is_recorded, o);
                }
                Handler::CheckCastFilter { dst, target } => {
                    let allow = match o {
                        Obj::Site { site, .. } => match self.module.inst(site).map(|i| &i.op) {
                            Some(
                                Op::NewObject { class: scid }
                                | Op::NewArray {
                                    array_class: scid, ..
                                },
                            ) => self.shared_static_tables().static_types.is_class_subtype(
                                *scid,
                                target,
                                erek_ir::ty::ArrayVariance::Covariant,
                            ),
                            Some(Op::EtsNullValue) => match self.ets_null_class_of_inst(site) {
                                Some(null_cid) => {
                                    self.shared_static_tables().static_types.is_class_subtype(
                                        null_cid,
                                        target,
                                        erek_ir::ty::ArrayVariance::Covariant,
                                    )
                                }
                                None => true,
                            },
                            _ => true,
                        },
                        _ => true,
                    };
                    if allow {
                        self.add_fact(dst, o);
                    }
                }
                Handler::CallVirt {
                    call,
                    caller_ctx,
                    callee,
                } => {
                    self.resolve_call_virt_pta(call, caller_ctx, callee, o);
                }
                Handler::EtsCallByName {
                    call,
                    caller_ctx,
                    method,
                    explicit_arity,
                } => {
                    self.resolve_ets_call_by_name_pta(call, caller_ctx, method, explicit_arity, o);
                }
            }
        }
    }

    #[inline]
    pub(super) fn shared_static_tables(&self) -> &Arc<crate::callgraph::SharedStaticTypeTables> {
        &self.static_tables
    }

    #[inline]
    pub(super) fn ets_null_class_of_inst(&self, site: InstId) -> Option<ClassId> {
        let tables = self.shared_static_tables();
        let result_val = self.module.inst(site).and_then(|i| i.result);
        crate::callgraph::resolve_ets_null_value_class(
            self.module,
            result_val,
            &tables.static_types,
            &tables.canonical_static_record,
            tables.null_type_class,
        )
    }

    /// Record a bucket on `loc` and return any `(handler_id, obj)` dynamic
    /// reads / copies that need to re-fire (already cleared from `self.graph`).
    pub(super) fn note_bucket_rearms(&mut self, loc: ObjLoc, slot: Slot) -> Vec<(u32, Obj)> {
        if !self.buckets.entry(loc).or_default().insert(slot) {
            return Vec::new();
        }
        if slot == Slot::Dynamic {
            self.drain_filter_this_wild_waiters(loc);
        }
        if !self.mega_loc_membership.is_empty() {
            self.rearm_mega_storage_bucket_deferred(loc, slot);
        }
        let Some(loads) = self.dyn_loads_by_obj.get(&loc) else {
            return Vec::new();
        };
        let rearm: Vec<(u32, Obj)> = loads.iter().copied().collect();
        for &(id, o) in &rearm {
            self.graph.clear_fired(id, o);
        }
        rearm
    }

    /// Note a bucket on `loc` and enqueue re-arms onto `self.fire_stack`
    /// without re-entering `drain_fires`.
    pub(super) fn note_bucket_deferred(&mut self, loc: ObjLoc, slot: Slot) {
        let rearm = self.note_bucket_rearms(loc, slot);
        for (id, o) in rearm.into_iter().rev() {
            self.enqueue_fire(id, o);
        }
    }

    /// Note a bucket on `loc`; a NEW bucket re-arms the dynamic reads / copies
    /// that already fired on it.
    pub(super) fn note_bucket(&mut self, loc: ObjLoc, slot: Slot) {
        self.note_bucket_deferred(loc, slot);
        self.drain_fires();
    }

    /// Link `child_loc` to `parent_loc` and enqueue the initial firing onto
    /// `self.fire_stack` without re-entering `drain_fires`.
    pub(super) fn link_proto_locs_deferred(&mut self, child_loc: ObjLoc, parent_loc: ObjLoc) {
        if child_loc == parent_loc {
            return;
        }
        let id = self.handlers.len() as u32;
        self.handlers.push((
            Ptr::Field(child_loc, Slot::Dynamic),
            Handler::CopyFromSrc {
                src_loc: parent_loc,
                excl_idx: 0,
                respect_own_methods: true,
                invoke_accessors: false,
            },
        ));
        self.enqueue_fire(id, Obj::Proto(child_loc));
    }

    /// Link `child_loc` so it inherits public buckets from `parent_loc`
    /// (respecting `own_class_members` on `child_loc`).
    pub(super) fn link_proto_locs(&mut self, child_loc: ObjLoc, parent_loc: ObjLoc) {
        self.link_proto_locs_deferred(child_loc, parent_loc);
        self.drain_fires();
    }

    /// Queue an activation for scanning (idempotent; external/bodyless
    /// functions are ignored).
    pub(super) fn activate(&mut self, func: FuncId, ctx: PackedCtx) {
        let Some(fd) = self.module.func(func) else {
            return;
        };
        if fd.is_bodyless() || fd.blocks.is_empty() {
            return;
        };
        if self.activated.insert((func, ctx)) {
            self.pending_activations.insert((func, ctx));
        }
    }

    /// The main loop: activations (in `(FuncId, ctx)` order) and facts
    /// (FIFO) through one deterministic worklist, followed by empty-bucket
    /// and incomplete-call escape post-passes until quiescence or `step_budget`.
    pub(super) fn try_pump(&mut self, steps: &mut usize) -> Result<(), ExecutionError> {
        loop {
            self.check_cancelled()?;
            loop {
                if let Some((func, ctx)) = self.pending_activations.pop_first() {
                    self.poll_cancelled_periodic()?;
                    self.scanned.insert((func, ctx));
                    self.scan(func, ctx);
                    if self.cancelled {
                        return Err(ExecutionError::Cancelled);
                    }
                    continue;
                }
                let Some((pid, mut delta)) = self.graph.pop_worklist() else {
                    break;
                };
                self.poll_cancelled_periodic()?;
                let batch_len = delta.len();
                let remaining = self.config.step_budget.saturating_sub(*steps);
                if batch_len > remaining {
                    if remaining == 0 {
                        self.graph.requeue_front(pid, delta);
                        self.stats.capped = true;
                        return Ok(());
                    }
                    let Some(first_raw) = delta.pop_first() else {
                        continue;
                    };
                    self.graph.requeue_front(pid, delta);
                    let mut single = HybridBitSet::new();
                    single.insert(first_raw);
                    delta = single;
                    *steps = steps.saturating_add(1);
                } else {
                    *steps = steps.saturating_add(batch_len);
                }
                self.stats.facts += delta.len();
                self.graph.propagate_delta_to_edges(pid, &delta);

                let p = self.graph.ptr(pid);
                let is_dyn_field = matches!(p, Ptr::Field(_, Slot::Dynamic));
                let escapes_storage = match p {
                    Ptr::Global(_) | Ptr::GlobalDynamic | Ptr::UnknownLexVar(_, _, _) => true,
                    Ptr::Field(parent_loc, slot) => {
                        !matches!(slot, Slot::Private(_)) && self.tainted_locs.contains(&parent_loc)
                    }
                    _ => false,
                };
                let escapes_activation = !escapes_storage
                    && self.demand_base_ctx
                    && match p {
                        Ptr::ModuleVar(cid, slot) => {
                            !self.seal_internal_esm_exports
                                || self
                                    .links
                                    .is_module_slot_dynamically_imported(ModuleSlotRef {
                                        class_id: cid,
                                        slot,
                                    })
                        }
                        Ptr::Field(parent_loc, slot) => {
                            !matches!(slot, Slot::Private(_))
                                && self.activation_escaped_locs.contains(&parent_loc)
                        }
                        _ => false,
                    };
                let handler_len = self.graph.handlers_on(pid).len();
                if !is_dyn_field && !escapes_storage && !escapes_activation && handler_len == 0 {
                    self.graph.merge_into_settled_owned(pid, delta);
                    continue;
                }

                self.graph.merge_into_settled_ref(pid, &delta);
                for raw_oid in delta.iter() {
                    let oid = ObjId(raw_oid);
                    let o = self.graph.obj(oid);
                    if is_dyn_field
                        && let Obj::Site { callable, .. } = o
                        && let Some(cfid) = callable.to_opt()
                    {
                        self.note_dyn_slot_callable_deferred(cfid);
                        self.drain_fires();
                        if self.cancelled {
                            return Err(ExecutionError::Cancelled);
                        }
                    }
                    if escapes_storage {
                        self.taint_escaped_obj_deferred(o);
                        self.drain_fires();
                        if self.cancelled {
                            return Err(ExecutionError::Cancelled);
                        }
                    } else if escapes_activation {
                        self.activate_escaped_obj_deferred(o);
                        self.drain_fires();
                        if self.cancelled {
                            return Err(ExecutionError::Cancelled);
                        }
                    }
                    let cur_hlen = self.graph.handlers_on(pid).len();
                    for hi in 0..cur_hlen {
                        let Some(&hid) = self.graph.handlers_on(pid).get(hi) else {
                            break;
                        };
                        self.fire_stack.push(FireStep::FireId(hid, oid));
                        self.drain_fires();
                        if self.cancelled {
                            return Err(ExecutionError::Cancelled);
                        }
                    }
                }
            }
            self.check_cancelled()?;
            let mut empty_to_taint: Vec<Ptr> = Vec::new();
            let mut keep_loads: Vec<Ptr> = Vec::with_capacity(self.load_results.len());
            for &result in &self.load_results {
                if self.graph.pts_is_empty(result) {
                    keep_loads.push(result);
                    if !self.should_skip_empty_load_unknown(result) {
                        empty_to_taint.push(result);
                    }
                }
            }
            self.load_results = keep_loads;
            if !empty_to_taint.is_empty() {
                for result in empty_to_taint {
                    self.add_fact(result, Obj::Unknown);
                }
                continue;
            }
            let mut newly_incomplete: Vec<(InstId, PackedCtx)> = Vec::new();
            let mut keep_untainted: Vec<(InstId, PackedCtx)> =
                Vec::with_capacity(self.untainted_calls.len());
            for &(call, caller_ctx) in &self.untainted_calls {
                if self.tainted_calls.contains(&(call, caller_ctx)) {
                    continue;
                }
                if self.is_call_incomplete(call, caller_ctx) {
                    newly_incomplete.push((call, caller_ctx));
                } else {
                    keep_untainted.push((call, caller_ctx));
                }
            }
            self.untainted_calls = keep_untainted;
            if newly_incomplete.is_empty() {
                break;
            }
            for (call, caller_ctx) in newly_incomplete {
                self.tainted_calls.insert((call, caller_ctx));
                self.activate_incomplete_call_targets(call, caller_ctx);
                if let Some(inst) = self.module.inst(call) {
                    if let Some(r) = inst.result
                        && !is_static_scalar_val(self.module, r)
                    {
                        self.add_fact(Ptr::Local(r, caller_ctx), Obj::Unknown);
                    }
                    let op_cloned = inst.op.clone();
                    match &op_cloned {
                        Op::Call {
                            callee,
                            this,
                            args,
                            kind,
                        } => {
                            let (callee, this, kind, args) = (*callee, *this, *kind, args.clone());
                            if is_super_call_kind(kind) {
                                self.add_fact(Ptr::SuperCustomRet(call, caller_ctx), Obj::Unknown);
                            }
                            if let Some((recv, stores_args)) =
                                self.inherited_array_proto_call(callee, this, kind, caller_ctx)
                            {
                                let recv_ptr = Ptr::Local(recv, caller_ctx);
                                self.register(recv_ptr, Handler::TaintEscapeIndex);
                                if self.demand_base_ctx {
                                    self.register(recv_ptr, Handler::ActivateEscaped);
                                    for &a in &args {
                                        self.register(
                                            Ptr::Local(a, caller_ctx),
                                            Handler::ActivateEscaped,
                                        );
                                    }
                                }
                                if stores_args {
                                    if kind == CallKind::Apply {
                                        self.register(
                                            recv_ptr,
                                            Handler::Store {
                                                value: Ptr::SpreadElem(call, caller_ctx),
                                                slot: Slot::Index,
                                                is_own_define: false,
                                            },
                                        );
                                    } else {
                                        for a in args {
                                            self.register(
                                                recv_ptr,
                                                Handler::Store {
                                                    value: Ptr::Local(a, caller_ctx),
                                                    slot: Slot::Index,
                                                    is_own_define: false,
                                                },
                                            );
                                        }
                                    }
                                }
                            } else {
                                let mut escape_vals = args;
                                if let Some(t) = this {
                                    escape_vals.push(t);
                                }
                                for ev in escape_vals {
                                    self.register(Ptr::Local(ev, caller_ctx), Handler::TaintEscape);
                                }
                            }
                        }
                        Op::CallStatic { callee, args } => {
                            let caller_fn = self
                                .base
                                .edge_at(call)
                                .map(|e| e.caller)
                                .or_else(|| self.links.inst_func(self.module, call));
                            let skip_this = caller_fn.is_some_and(|cf| {
                                let tables = self.shared_static_tables();
                                crate::callgraph::is_clean_external_static_super_ctor_call(
                                    self.module,
                                    cf,
                                    *callee,
                                    args,
                                    &tables.static_types,
                                    &tables.canonical_static_record,
                                )
                            });
                            for (i, &a) in args.iter().enumerate() {
                                if !(skip_this && i == 0) && !is_static_scalar_val(self.module, a) {
                                    self.register(Ptr::Local(a, caller_ctx), Handler::TaintEscape);
                                }
                            }
                        }
                        Op::CallVirt { receiver, args, .. }
                        | Op::EtsCallByName { receiver, args, .. } => {
                            self.register(Ptr::Local(*receiver, caller_ctx), Handler::TaintEscape);
                            for &a in args.iter() {
                                if !is_static_scalar_val(self.module, a) {
                                    self.register(Ptr::Local(a, caller_ctx), Handler::TaintEscape);
                                }
                            }
                        }
                        _ => {}
                    }
                    if self.cancelled {
                        return Err(ExecutionError::Cancelled);
                    }
                }
            }
        }
        Ok(())
    }
}
