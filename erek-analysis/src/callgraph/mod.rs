//! The on-the-fly call graph and static class-hierarchy dispatch resolver.
//!
//! For dynamic calls whose targets are *values*, resolution is value flow:
//! [`CallGraph::build`] performs the rung-0/rung-1-shared resolution step — a
//! backward def-chain trace of the callee `ValueId` through `Mov` / `Phi` /
//! `LoadConst` / `AllocClosure` / `DefineFunc` to function bodies — while for
//! static-typed [`Op::CallStatic`], [`Op::CallVirt`], and [`Op::EtsCallByName`]
//! sites it combines exact Class Hierarchy Analysis over
//! [`erek_ir::ClassData::super_class`] and [`erek_ir::ClassData::interfaces`]
//! with receiver allocation narrowing (`Op::NewObject` / `Op::CheckCast`).
//! Every site that cannot be closed (global loads, dynamic property loads,
//! unsealed external interfaces, …) records an explicit
//! [`CallTargets::UnknownCallees`] marker. **Unresolved sites are never
//! silently dropped.**
//!
//! Because stored lambdas materialize as explicit `AllocClosure` /
//! `DefineFunc` instructions in SSA IR, backward def-chain tracing resolves
//! direct and local higher-order calls directly, and is then refined by the
//! same `points_to` mechanisms across the precision ladder. Co-evolution with a
//! points-to engine (rebuilding as rung-1/2 queries refine callee sets) is a
//! consumer-side discipline: the graph is an immutable snapshot keyed by
//! [`InstId`], cheap to rebuild.
//!
//! Determinism (`N20`): construction walks functions, blocks, and instructions
//! in arena order; target sets are sorted `BTreeSet`s; all maps are
//! `BTreeMap`s. Two builds over the same module are bit-exact equal.

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::sync::Arc;

use erek_ir::ty::ArrayVariance;
use erek_ir::{CallKind, ClassId, ConstView, FuncId, InstId, Module, Op, Sym, ValueDef, ValueId};

use crate::dataflow::alias::Rung1AliasOracle;
use crate::dataflow::heap::CanonicalEtsNullSite;
use crate::dataflow::ifds::CallGraphOracle;
use crate::execution::{CancelToken, ExecutionError, check_cancel};
use crate::module_link::{ModuleLinkTable, ModuleSlotRef};

mod class_hierarchy;
pub mod closed_dispatch;
mod closed_init;
pub mod reactive;

pub(crate) use class_hierarchy::{
    ClassHierarchyIndex, SharedStaticTypeTables, canonical_static_field_decl_and_key_with,
    canonical_static_field_key_with, canonicalize_class_id_in, compute_module_static_digest,
    is_clean_external_static_super_ctor_call, is_static_arkts_getter, is_static_arkts_setter,
    resolve_ets_null_value_class, resolve_field_sym, resolve_static_named_method_on_class_indexed,
    resolve_static_virtual_method_on_class_indexed,
};
#[cfg(test)]
pub(crate) use class_hierarchy::{
    MAX_CACHED_EXPANDED_UNION_ARMS, peak_pers_bitset_arena_nodes, peak_pers_bitset_memo_entries,
    peak_pers_min_key_arena_nodes, peak_pers_min_key_memo_entries, reset_pers_bitset_arena_stats,
};
pub use class_hierarchy::{
    is_static_subtype_of, resolve_static_named_method_on_class,
    resolve_static_virtual_method_on_class,
};
pub use closed_dispatch::{
    ClosedDispatchBudget, ClosedDispatchIndex, ClosedDispatchOracle, ClosedDispatchStatus,
    DEFAULT_CLOSED_DISPATCH_STEP_BUDGET, NoAliasOracle, func_or_lit_defines_prop,
    is_closed_local_cb_arg,
};
pub use closed_init::{
    ClosedClassInitFacts, ClosedDefinePropertyDescs, ClosedDescRawVal, ClosedSingleUseDesc,
    DefinePropertyCallSite, DescCandidateWrite,
};
pub use reactive::{
    AttachedClassAccessor, CandChannelHandleCall, CandChannelOp, ChannelApiCall,
    ChannelCanaryPolicy, ChannelDomain, ChannelRegistry, ContextProvideSite,
    DYNAMIC_CONTEXT_CHANNEL_SYM, DataSourceIterCall, DataSourceMethodKind, DeclareWatchCall,
    LifecycleMethod, ReactiveAccessorBridge, ReactiveMemberIndex, ReactiveModelIndex,
    ReactiveWrapperKind, RecognizedReactiveGetter, ViewLifecycleEntry, ViewParamSyncCall,
    ViewRenderCall, WrapperCallSite, WrapperMethodOp, WrapperMethodSite,
};

/// The targets of one call site.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CallTargets {
    /// Resolved to these functions (sorted, deduplicated). May be empty
    /// only via [`CallTargets::UnknownCallees`] — an empty resolved set
    /// is never produced.
    Resolved(Vec<FuncId>),
    /// The callee value could not be traced to any function body
    /// (global loads, property loads, call results, …). Explicit and
    /// counted — never silently dropped.
    UnknownCallees,
}

/// How a call site was resolved (or not) — the edge kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum CallEdgeKind {
    /// [`CallKind::Direct`]: the callee value traced to a function body
    /// under the statically bound call convention.
    Direct,
    /// A value-flow call (`Dynamic`, `Apply`, `New`, `Super*`) whose
    /// callee traced to function bodies through the def chain.
    ResolvedValueFlow,
    /// Resolution failed — the callee is a runtime value of unknown
    /// provenance.
    UnknownCallees,
}

/// One call site's record.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CallEdge {
    /// The function containing the call.
    pub caller: FuncId,
    /// The call's kind.
    pub kind: CallKind,
    /// The edge classification.
    pub edge_kind: CallEdgeKind,
    /// The resolved targets (or the explicit unknown marker).
    pub targets: CallTargets,
    /// Whether the callee trace was complete (no dead ends). A `false`
    /// on a `Resolved` edge means "these callees AND possibly others" —
    /// sound consumers must treat such edges like
    /// [`CallTargets::UnknownCallees`] for the missing part.
    pub resolution_complete: bool,
}

/// Resolution-rate histogram over a built graph.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ResolutionHistogram {
    /// Sites resolved to at least one internal (has-body) function.
    pub resolved_internal: usize,
    /// Sites resolved whose targets are ALL external or bodyless
    /// (`FunctionData::is_bodyless` — `EXTERNAL`, `NATIVE`, or `ABSTRACT`
    /// declarations; T6 attachment points).
    pub resolved_external: usize,
    /// Sites with mixed internal+external targets.
    pub resolved_mixed: usize,
    /// Sites explicitly unresolved.
    pub unknown: usize,
}

impl ResolutionHistogram {
    /// Total call sites.
    pub fn total(&self) -> usize {
        self.resolved_internal + self.resolved_external + self.resolved_mixed + self.unknown
    }
}

/// Pre-indexed [`SharedStaticTypeTables`] bound to the originating [`Module`]
/// snapshot (`u128` structural digest check, `#146`).
#[derive(Clone, Debug)]
pub(crate) struct BoundStaticTypeTables {
    pub(crate) tables: Arc<SharedStaticTypeTables>,
    classes_ptr: usize,
    classes_len: usize,
    insts_ptr: usize,
    insts_len: usize,
    sym_len: usize,
    module_digest: u128,
}

impl BoundStaticTypeTables {
    #[must_use]
    pub(crate) fn new(module: &Module, tables: Arc<SharedStaticTypeTables>) -> Self {
        let module_digest = tables.module_digest;
        Self {
            tables,
            classes_ptr: if module.classes.is_empty() {
                0
            } else {
                module.classes.as_ptr() as usize
            },
            classes_len: module.classes.len(),
            insts_ptr: if module.insts.is_empty() {
                0
            } else {
                module.insts.as_ptr() as usize
            },
            insts_len: module.insts.len(),
            sym_len: module.sym.len(),
            module_digest,
        }
    }

    #[inline]
    #[must_use]
    pub(crate) fn ptr_len_matches(&self, module: &Module) -> bool {
        let classes_ptr = if module.classes.is_empty() {
            0
        } else {
            module.classes.as_ptr() as usize
        };
        let insts_ptr = if module.insts.is_empty() {
            0
        } else {
            module.insts.as_ptr() as usize
        };
        classes_ptr == self.classes_ptr
            && module.classes.len() == self.classes_len
            && insts_ptr == self.insts_ptr
            && module.insts.len() == self.insts_len
            && module.sym.len() == self.sym_len
    }

    #[inline]
    #[must_use]
    pub(crate) fn matches_with_digest(&self, module: &Module, digest: u128) -> bool {
        self.ptr_len_matches(module) && digest == self.module_digest
    }

    #[inline]
    #[must_use]
    pub(crate) fn matches(&self, module: &Module) -> bool {
        self.ptr_len_matches(module) && compute_module_static_digest(module) == self.module_digest
    }
}

/// Borrow-checked static subtyping and virtual/named method dispatch view
/// bound to an immutable `&'a Module` snapshot (`#146`).
///
/// Constructed once per pass via [`CallGraph::static_dispatch_for`], which
/// validates `CallGraph`'s cached static type tables against `module`'s full
/// `u128` structural digest once (transparently rebuilding fresh tables when
/// `CallGraph` is unbound or `module` was mutated in place since
/// [`CallGraph::build`]). Because `StaticDispatchView<'a>` holds an active
/// shared borrow `&'a Module` and [`Module`] has zero interior mutability,
/// `module` cannot mutate during `'a`, so every query on this view runs
/// directly against pre-indexed tables with zero per-query digest checks.
#[derive(Clone, Debug)]
pub struct StaticDispatchView<'a> {
    module: &'a Module,
    tables: Arc<SharedStaticTypeTables>,
}

impl<'a> StaticDispatchView<'a> {
    /// Check whether `sub` is equal to or a static subtype of `sup` under
    /// covariant reference-array assignability (`#146`).
    #[inline]
    #[must_use]
    pub fn is_static_subtype_of(&self, sub: ClassId, sup: ClassId) -> bool {
        self.tables
            .static_types
            .is_class_subtype(sub, sup, ArrayVariance::Covariant)
    }

    /// Resolve the concrete virtual or default-interface method dispatched
    /// when invoking `callee` on an instance of `receiver_class` (`#146`).
    #[inline]
    #[must_use]
    pub fn resolve_virtual_method(
        &self,
        receiver_class: ClassId,
        callee: FuncId,
    ) -> Option<FuncId> {
        resolve_static_virtual_method_on_class_indexed(
            self.module,
            receiver_class,
            callee,
            &self.tables.canonical_static_record,
            &self.tables.static_types,
        )
    }

    /// Resolve the concrete instance or default-interface method matching
    /// `method_name` and optional `explicit_arity` on `receiver_class` (`#146`).
    #[inline]
    #[must_use]
    pub fn resolve_named_method(
        &self,
        receiver_class: ClassId,
        method_name: Sym,
        explicit_arity: Option<usize>,
    ) -> Option<FuncId> {
        resolve_static_named_method_on_class_indexed(
            self.module,
            receiver_class,
            method_name,
            explicit_arity,
            &self.tables.canonical_static_record,
            &self.tables.static_types,
        )
    }

    /// Return the module-bound canonical [`Op::EtsNullValue`] singleton site
    /// (the lowest-index [`Op::EtsNullValue`] instruction in `module.insts`,
    /// `#146`).
    #[inline]
    #[must_use]
    pub fn canonical_ets_null_site(&self) -> CanonicalEtsNullSite {
        self.tables.canonical_ets_null_site
    }
}

/// The call graph of a module: an immutable, deterministic snapshot.
///
/// Consumed by the IFDS solver through [`CallGraphOracle`] only so batch and
/// on-the-fly call-graph construction remain swappable.
#[derive(Clone, Default)]
pub struct CallGraph {
    /// Call instruction → edge.
    sites: BTreeMap<InstId, CallEdge>,
    /// Callee → call sites that target it (sorted by [`InstId`]).
    callers: BTreeMap<FuncId, Vec<InstId>>,
    /// Pre-indexed static type & canonical class tables bound to the originating
    /// [`Module`] snapshot (`None` on unbound graphs; `#146`).
    bound_static_tables: Option<BoundStaticTypeTables>,
}

impl std::fmt::Debug for CallGraph {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CallGraph")
            .field("sites", &self.sites)
            .field("callers", &self.callers)
            .finish()
    }
}

impl PartialEq for CallGraph {
    fn eq(&self, other: &Self) -> bool {
        self.sites == other.sites && self.callers == other.callers
    }
}

impl Eq for CallGraph {}

/// The result of tracing one callee value: the function bodies found and
/// whether the trace was complete (no dead ends).
#[derive(Clone, Debug)]
struct Resolution {
    funcs: BTreeSet<FuncId>,
    complete: bool,
}

impl CallGraph {
    /// Construct an empty, unbound call graph (`0` edges, no cached module tables).
    #[must_use]
    pub fn empty() -> CallGraph {
        Self::from_edges(BTreeMap::new())
    }

    /// Build the graph: every [`Op::Call`] in the module, resolved by
    /// backward callee-value tracing, in deterministic order.
    ///
    /// # Note
    ///
    /// Constructs an internal [`ModuleLinkTable`] with
    /// [`crate::module_link::SpecifierPolicy::STANDARD`]. Custom-specifier
    /// bundle callers should build a linkage table via
    /// [`ModuleLinkTable::build_with_policy`] and call [`Self::build_with_links`]
    /// or [`Self::build_with_reactive`].
    pub fn build(module: &Module) -> CallGraph {
        let links = ModuleLinkTable::build(module);
        Self::build_with_links(module, &links)
    }

    /// Build the graph using a precomputed [`ModuleLinkTable`] and standard ES accessors.
    #[must_use]
    pub fn build_with_links(module: &Module, links: &ModuleLinkTable) -> CallGraph {
        let lex_env = crate::dataflow::lex_env::StaticLexEnvIndex::build(module, links);
        let reactive = ReactiveModelIndex::from_es_accessors_only(module, links, &lex_env);
        Self::build_with_reactive(module, links, &reactive)
    }

    /// Build the graph using precomputed [`ModuleLinkTable`] and [`ReactiveModelIndex`].
    #[must_use]
    pub fn build_with_reactive(
        module: &Module,
        links: &ModuleLinkTable,
        reactive: &ReactiveModelIndex,
    ) -> CallGraph {
        let hierarchy = ClassHierarchyIndex::build_with_reactive(module, links, reactive);
        let mut graph = CallGraph {
            sites: BTreeMap::new(),
            callers: BTreeMap::new(),
            bound_static_tables: Some(BoundStaticTypeTables::new(
                module,
                Arc::clone(hierarchy.shared_static_tables()),
            )),
        };
        for (fi, f) in module.functions.iter().enumerate() {
            let caller = FuncId::new(fi as u32);
            for &b in &f.blocks {
                let Some(block) = module.block(b) else {
                    continue;
                };
                for &iid in &block.insts {
                    let Some(inst) = module.inst(iid) else {
                        continue;
                    };
                    let edge = match &inst.op {
                        Op::Call { callee, kind, .. } => {
                            let mut resolution =
                                resolve_callee(module, links, caller, *callee, *kind);
                            if !resolution.complete {
                                for h_target in hierarchy.resolve_call(caller, *callee, *kind) {
                                    resolution.funcs.insert(h_target);
                                }
                            }
                            if resolution.funcs.is_empty() {
                                CallEdge {
                                    caller,
                                    kind: *kind,
                                    edge_kind: CallEdgeKind::UnknownCallees,
                                    targets: CallTargets::UnknownCallees,
                                    resolution_complete: false,
                                }
                            } else {
                                let edge_kind = match kind {
                                    CallKind::Direct => CallEdgeKind::Direct,
                                    _ => CallEdgeKind::ResolvedValueFlow,
                                };
                                CallEdge {
                                    caller,
                                    kind: *kind,
                                    edge_kind,
                                    targets: CallTargets::Resolved(
                                        resolution.funcs.into_iter().collect(),
                                    ),
                                    resolution_complete: resolution.complete,
                                }
                            }
                        }
                        Op::CallStatic { callee, .. } => CallEdge {
                            caller,
                            kind: CallKind::Direct,
                            edge_kind: CallEdgeKind::Direct,
                            targets: CallTargets::Resolved(vec![*callee]),
                            resolution_complete: true,
                        },
                        Op::CallVirt {
                            callee, receiver, ..
                        } => hierarchy.resolve_call_virt(caller, *callee, *receiver),
                        Op::EtsCallByName {
                            receiver,
                            method,
                            args,
                        } => hierarchy.resolve_ets_call_by_name(
                            caller,
                            *receiver,
                            *method,
                            args.len(),
                        ),
                        Op::RequireModule { specifier } => {
                            let targets =
                                links.resolve_require_module(module, Some(caller), *specifier);
                            if targets.is_empty() {
                                CallEdge {
                                    caller,
                                    kind: CallKind::Direct,
                                    edge_kind: CallEdgeKind::UnknownCallees,
                                    targets: CallTargets::UnknownCallees,
                                    resolution_complete: false,
                                }
                            } else {
                                CallEdge {
                                    caller,
                                    kind: CallKind::Direct,
                                    edge_kind: CallEdgeKind::Direct,
                                    targets: CallTargets::Resolved(targets),
                                    resolution_complete: true,
                                }
                            }
                        }
                        _ => continue,
                    };
                    if let CallTargets::Resolved(targets) = &edge.targets {
                        for t in targets {
                            graph.callers.entry(*t).or_default().push(iid);
                        }
                    }
                    graph.sites.insert(iid, edge);
                }
            }
        }
        // Caller lists were built in deterministic walk order already, but
        // pin them sorted for a stable public contract.
        for v in graph.callers.values_mut() {
            v.sort();
            v.dedup();
        }
        graph
    }

    /// Assemble an unbound graph from a site table (`bound_static_tables: None`).
    #[must_use]
    pub(crate) fn from_edges(sites: BTreeMap<InstId, CallEdge>) -> CallGraph {
        Self::from_edges_with_bound_tables(sites, None)
    }

    /// Assemble a graph from a complete site table (the rung-2 PTA's
    /// co-evolution output, `crate::dataflow::pta`): the callers index is
    /// rebuilt from the edges, sorted and deduplicated — the same
    /// deterministic contract as [`CallGraph::build`].
    pub(crate) fn from_edges_with_bound_tables(
        sites: BTreeMap<InstId, CallEdge>,
        bound_static_tables: Option<BoundStaticTypeTables>,
    ) -> CallGraph {
        let mut callers: BTreeMap<FuncId, Vec<InstId>> = BTreeMap::new();
        for (iid, edge) in &sites {
            if let CallTargets::Resolved(targets) = &edge.targets {
                for t in targets {
                    callers.entry(*t).or_default().push(*iid);
                }
            }
        }
        for v in callers.values_mut() {
            v.sort();
            v.dedup();
        }
        CallGraph {
            sites,
            callers,
            bound_static_tables,
        }
    }

    /// Borrow `self`'s bound [`SharedStaticTypeTables`] iff `self` was built for
    /// the exact `module` snapshot (`O(|Module|)` structural digest validation
    /// with an `O(1)` pointer/length fast-reject on distinct modules, never
    /// mutating or caching onto unbound graphs; `#146`).
    #[inline]
    #[must_use]
    pub(crate) fn bound_static_tables_for(
        &self,
        module: &Module,
    ) -> Option<&Arc<SharedStaticTypeTables>> {
        let bound = self.bound_static_tables.as_ref()?;
        bound.matches(module).then_some(&bound.tables)
    }

    /// Ensure `self` carries [`BoundStaticTypeTables`] matching `module`
    /// (`O(|Module|)` structural digest validation or table build) and return
    /// the bound [`SharedStaticTypeTables`] directly without re-hashing (`#146`).
    pub(crate) fn ensure_bound_to(&mut self, module: &Module) -> Arc<SharedStaticTypeTables> {
        let digest = compute_module_static_digest(module);
        if let Some(bound) = self.bound_static_tables.as_ref()
            && bound.matches_with_digest(module, digest)
        {
            return Arc::clone(&bound.tables);
        }
        let tables = SharedStaticTypeTables::build_with_digest(module, digest);
        self.bound_static_tables = Some(BoundStaticTypeTables::new(module, Arc::clone(&tables)));
        tables
    }

    /// Return the [`SharedStaticTypeTables`] for `module`, cloning the bound
    /// `Arc` after `O(|Module|)` structural digest validation when `self`
    /// matches `module` and otherwise building a fresh snapshot using the
    /// already-computed digest without caching onto `self` (`#146`).
    #[must_use]
    pub(crate) fn shared_static_tables(&self, module: &Module) -> Arc<SharedStaticTypeTables> {
        let Some(bound) = self.bound_static_tables.as_ref() else {
            return SharedStaticTypeTables::build(module);
        };
        if !bound.ptr_len_matches(module) {
            return SharedStaticTypeTables::build(module);
        }
        let digest = compute_module_static_digest(module);
        if bound.matches_with_digest(module, digest) {
            Arc::clone(&bound.tables)
        } else {
            SharedStaticTypeTables::build_with_digest(module, digest)
        }
    }

    #[cfg(test)]
    #[must_use]
    pub(crate) fn static_types(&self, module: &Module) -> Arc<erek_ir::ty::StaticTypeIndex> {
        Arc::clone(&self.shared_static_tables(module).static_types)
    }

    /// Bind a borrow-checked [`StaticDispatchView`] for `module`, validating
    /// `self`'s cached static type tables against `module`'s `u128` structural
    /// digest once (or building fresh tables transparently if `self` is unbound
    /// or `module` was mutated since [`Self::build`]; `#146`).
    ///
    /// Multi-query loops should bind `let view = cg.static_dispatch_for(module);`
    /// once per pass so `O(|Module|)` digest validation runs once rather than
    /// once per query.
    #[must_use]
    pub fn static_dispatch_for<'a>(&'a self, module: &'a Module) -> StaticDispatchView<'a> {
        StaticDispatchView {
            module,
            tables: self.shared_static_tables(module),
        }
    }

    /// Check whether `sub` is equal to or a static subtype of `sup` under
    /// covariant reference-array assignability (`#146`).
    ///
    /// Validates `self`'s cached tables against `module`'s structural digest
    /// (`O(|Module|)`); multi-query loops should bind
    /// `let view = cg.static_dispatch_for(module);` once per pass instead of
    /// calling this one-shot convenience wrapper repeatedly.
    #[must_use]
    pub fn is_static_subtype_of(&self, module: &Module, sub: ClassId, sup: ClassId) -> bool {
        self.static_dispatch_for(module)
            .is_static_subtype_of(sub, sup)
    }

    /// Resolve the concrete virtual or default-interface method dispatched when
    /// invoking `declared_callee` on an instance of `concrete_class` (`#146`).
    ///
    /// Validates `self`'s cached tables against `module`'s structural digest
    /// (`O(|Module|)`); multi-query loops should bind
    /// `let view = cg.static_dispatch_for(module);` once per pass instead of
    /// calling this one-shot convenience wrapper repeatedly.
    #[must_use]
    pub fn resolve_static_virtual_method_on_class(
        &self,
        module: &Module,
        concrete_class: ClassId,
        declared_callee: FuncId,
    ) -> Option<FuncId> {
        self.static_dispatch_for(module)
            .resolve_virtual_method(concrete_class, declared_callee)
    }

    /// Resolve the concrete instance or default-interface method matching
    /// `method_name` and optional `explicit_arity` on `concrete_class` (`#146`).
    ///
    /// Validates `self`'s cached tables against `module`'s structural digest
    /// (`O(|Module|)`); multi-query loops should bind
    /// `let view = cg.static_dispatch_for(module);` once per pass instead of
    /// calling this one-shot convenience wrapper repeatedly.
    #[must_use]
    pub fn resolve_static_named_method_on_class(
        &self,
        module: &Module,
        concrete_class: ClassId,
        method_name: Sym,
        explicit_arity: Option<usize>,
    ) -> Option<FuncId> {
        self.static_dispatch_for(module).resolve_named_method(
            concrete_class,
            method_name,
            explicit_arity,
        )
    }

    /// Downgrade `resolution_complete` to `false` on any call edge matching
    /// `pred` (used by Rung-2 PTA post-solve soundness when a caller may run in
    /// an unscanned `PackedCtx::NONE` activation; `#104`).
    pub(crate) fn mark_edges_incomplete_where(
        &mut self,
        mut pred: impl FnMut(InstId, &CallEdge) -> bool,
    ) {
        for (&iid, edge) in &mut self.sites {
            if edge.resolution_complete && pred(iid, edge) {
                edge.resolution_complete = false;
            }
        }
    }

    /// The edge record of a call instruction.
    pub fn edge_at(&self, call: InstId) -> Option<&CallEdge> {
        self.sites.get(&call)
    }

    /// Every call site, in [`InstId`] order.
    pub fn sites(&self) -> impl Iterator<Item = (InstId, &CallEdge)> {
        self.sites.iter().map(|(i, e)| (*i, e))
    }

    /// Number of call sites (including unknown-callee ones).
    pub fn site_count(&self) -> usize {
        self.sites.len()
    }

    /// Approximate heap memory footprint of this [`CallGraph`] in bytes.
    ///
    /// Computes a 32-bit-safe `u64` saturating estimate across both `BTreeMap`
    /// indices (`sites` and `callers`) and all inner target/caller `Vec`
    /// capacities (`0` when empty).
    #[must_use]
    pub fn approx_heap_bytes(&self) -> u64 {
        let node_overhead = (2 * std::mem::size_of::<usize>()) as u64;
        let site_entry_bytes =
            (std::mem::size_of::<(InstId, CallEdge)>() as u64).saturating_add(node_overhead);
        let caller_entry_bytes =
            (std::mem::size_of::<(FuncId, Vec<InstId>)>() as u64).saturating_add(node_overhead);
        let func_id_bytes = std::mem::size_of::<FuncId>() as u64;
        let inst_id_bytes = std::mem::size_of::<InstId>() as u64;

        let mut total = (self.sites.len() as u64).saturating_mul(site_entry_bytes);
        for edge in self.sites.values() {
            if let CallTargets::Resolved(targets) = &edge.targets {
                total =
                    total.saturating_add((targets.capacity() as u64).saturating_mul(func_id_bytes));
            }
        }
        total =
            total.saturating_add((self.callers.len() as u64).saturating_mul(caller_entry_bytes));
        for caller_sites in self.callers.values() {
            total = total
                .saturating_add((caller_sites.capacity() as u64).saturating_mul(inst_id_bytes));
        }
        total
    }

    /// The resolution-rate histogram, with the external/internal split
    /// resolved against the module.
    pub fn histogram(&self, module: &Module) -> ResolutionHistogram {
        let mut h = ResolutionHistogram::default();
        for edge in self.sites.values() {
            match &edge.targets {
                CallTargets::UnknownCallees => h.unknown += 1,
                CallTargets::Resolved(targets) => {
                    let external = targets
                        .iter()
                        .filter(|t| module.func(**t).is_some_and(|f| f.is_bodyless()))
                        .count();
                    if external == 0 {
                        h.resolved_internal += 1;
                    } else if external == targets.len() {
                        h.resolved_external += 1;
                    } else {
                        h.resolved_mixed += 1;
                    }
                }
            }
        }
        h
    }

    /// Rung-1 refinement pass (one demand-driven query engine serving both
    /// alias keying and call resolution): re-resolve call sites the base trace
    /// marked [`CallTargets::UnknownCallees`] by asking the alias
    /// engine's `points_to` for the callee VALUE's allocation sites and
    /// mapping closure sites back to their function bodies
    /// (`AllocClosure`/`CreateGenerator` → their `DefineFunc` chain).
    /// For `register(cb) { cb(); }`, the inner call's
    /// callee is a parameter, opaque to the base trace, but the engine's
    /// caller fan-out traces it to the caller's `AllocClosure` site.
    ///
    /// Discipline:
    /// - ONE pass over the base graph, no fixed point (whole-module
    ///   call-graph/PTA co-evolution is handled at rung 2 in
    ///   [`crate::dataflow::pta`]; the rung-1 engine reads only `base`).
    /// - Only fully-unknown sites are candidates; resolved-but-partial
    ///   edges are left untouched (widening those needs edge merging,
    ///   deferred with the fixed point).
    /// - A bridged edge's `resolution_complete` is the engine answer's
    ///   may-completeness ([`crate::dataflow::alias::QueryAnswer::complete_for_resolution`] —
    ///   unbalanced fan-out is acceptable here: callee resolution is a
    ///   may-direction consumer; the answer is complete modulo the
    ///   recorded graph, the same contract the base graph has).
    /// - Sites whose query finds only non-closure allocations
    ///   (objects/arrays) or nothing stay explicitly unknown.
    ///
    /// Returns a fresh graph (the base is immutable).
    /// Uncancelled convenience wrapper around [`Self::try_refine_with_points_to`].
    ///
    /// Use [`Self::try_refine_with_points_to`] when cooperative [`CancelToken`]
    /// cancellation is required.
    pub fn refine_with_points_to(
        module: &Module,
        base: &CallGraph,
        oracle: &Rung1AliasOracle,
    ) -> CallGraph {
        Self::try_refine_with_points_to(module, base, oracle, None)
            .unwrap_or_else(|e| unreachable!("uncancelled refine_with_points_to returned {e}"))
    }

    /// Fallible Rung-1 points-to call-graph refinement polling an optional
    /// [`CancelToken`] across call sites.
    ///
    /// Re-resolves call sites that `base` marked [`CallTargets::UnknownCallees`]
    /// (plus incomplete static virtual/named dispatches) by querying `engine`
    /// for allocation sites and mapping closure/object sites back to function
    /// bodies. Returns `Err(ExecutionError::Cancelled)` immediately if `cancel`
    /// is triggered before or during refinement.
    pub fn try_refine_with_points_to(
        module: &Module,
        base: &CallGraph,
        engine: &Rung1AliasOracle<'_>,
        cancel: Option<&CancelToken>,
    ) -> Result<CallGraph, ExecutionError> {
        check_cancel(cancel)?;
        let tables = if std::ptr::eq(engine.module(), module) {
            Arc::clone(engine.shared_static_tables())
        } else {
            base.shared_static_tables(module)
        };
        let open_funcs = compute_open_caller_funcs(module, base, cancel)?;
        let mut sites = base.sites.clone();
        for (iid, edge) in base.sites() {
            check_cancel(cancel)?;
            let Some(inst) = module.inst(iid) else {
                continue;
            };
            match &inst.op {
                Op::Call { callee, kind, .. } => {
                    if edge.edge_kind != CallEdgeKind::UnknownCallees {
                        continue;
                    }
                    let answer = engine.query(*callee, iid);
                    let mut funcs = BTreeSet::new();
                    for site in answer.sites.iter() {
                        trace_alloc_site(module, site, &mut funcs);
                    }
                    if is_super_call(*kind) {
                        funcs.remove(&edge.caller);
                    }
                    if funcs.is_empty() {
                        continue;
                    }
                    let targets: Vec<FuncId> = funcs.into_iter().collect();
                    let caller_closed = !answer.unbalanced
                        || !open_funcs.get(edge.caller.index()).copied().unwrap_or(true);
                    sites.insert(
                        iid,
                        CallEdge {
                            caller: edge.caller,
                            kind: *kind,
                            edge_kind: CallEdgeKind::ResolvedValueFlow,
                            targets: CallTargets::Resolved(targets),
                            resolution_complete: answer.complete_for_resolution() && caller_closed,
                        },
                    );
                }
                Op::CallVirt {
                    callee, receiver, ..
                } => {
                    if edge.edge_kind != CallEdgeKind::UnknownCallees && edge.resolution_complete {
                        continue;
                    }
                    let answer = engine.query(*receiver, iid);
                    if answer.sites.is_empty() {
                        continue;
                    }
                    let decl_owner_opt = module.func(*callee).map(|fd| {
                        canonicalize_class_id_in(fd.class_id, &tables.canonical_static_record)
                    });
                    let mut funcs = BTreeSet::new();
                    let mut all_sites_internal = true;
                    for site in answer.sites.iter() {
                        let Some(site_inst) = module.inst(site) else {
                            all_sites_internal = false;
                            continue;
                        };
                        let ocid = match &site_inst.op {
                            Op::NewObject { class }
                            | Op::NewArray {
                                array_class: class, ..
                            } => canonicalize_class_id_in(*class, &tables.canonical_static_record),
                            Op::EtsNullValue => {
                                let Some(null_cid) = resolve_ets_null_value_class(
                                    module,
                                    site_inst.result,
                                    &tables.static_types,
                                    &tables.canonical_static_record,
                                    tables.null_type_class,
                                ) else {
                                    all_sites_internal = false;
                                    continue;
                                };
                                if let Some(decl_owner) = decl_owner_opt
                                    && !tables.static_types.is_class_subtype(
                                        null_cid,
                                        decl_owner,
                                        ArrayVariance::Covariant,
                                    )
                                {
                                    continue;
                                }
                                null_cid
                            }
                            _ => {
                                all_sites_internal = false;
                                continue;
                            }
                        };
                        if module.class(ocid).is_none_or(|c| c.is_external()) {
                            all_sites_internal = false;
                            continue;
                        }
                        let Some(tfid) = resolve_static_virtual_method_on_class_indexed(
                            module,
                            ocid,
                            *callee,
                            &tables.canonical_static_record,
                            &tables.static_types,
                        ) else {
                            all_sites_internal = false;
                            continue;
                        };
                        if !module.func(tfid).is_some_and(|fd| !fd.is_bodyless()) {
                            all_sites_internal = false;
                            continue;
                        }
                        funcs.insert(tfid);
                    }
                    if funcs.is_empty() {
                        continue;
                    }
                    let caller_closed = !answer.unbalanced
                        || !open_funcs.get(edge.caller.index()).copied().unwrap_or(true);
                    let complete =
                        all_sites_internal && answer.complete_for_resolution() && caller_closed;
                    if edge.edge_kind != CallEdgeKind::UnknownCallees && !complete {
                        continue;
                    }
                    sites.insert(
                        iid,
                        CallEdge {
                            caller: edge.caller,
                            kind: CallKind::Dynamic,
                            edge_kind: CallEdgeKind::ResolvedValueFlow,
                            targets: CallTargets::Resolved(funcs.into_iter().collect()),
                            resolution_complete: complete,
                        },
                    );
                }
                Op::EtsCallByName {
                    receiver,
                    method,
                    args,
                } => {
                    if edge.edge_kind != CallEdgeKind::UnknownCallees && edge.resolution_complete {
                        continue;
                    }
                    let answer = engine.query(*receiver, iid);
                    if answer.sites.is_empty() {
                        continue;
                    }
                    let mut funcs = BTreeSet::new();
                    let mut all_sites_internal = true;
                    for site in answer.sites.iter() {
                        let Some(site_inst) = module.inst(site) else {
                            all_sites_internal = false;
                            continue;
                        };
                        let ocid = match &site_inst.op {
                            Op::NewObject { class }
                            | Op::NewArray {
                                array_class: class, ..
                            } => canonicalize_class_id_in(*class, &tables.canonical_static_record),
                            Op::EtsNullValue => {
                                let Some(null_cid) = resolve_ets_null_value_class(
                                    module,
                                    site_inst.result,
                                    &tables.static_types,
                                    &tables.canonical_static_record,
                                    tables.null_type_class,
                                ) else {
                                    all_sites_internal = false;
                                    continue;
                                };
                                null_cid
                            }
                            _ => {
                                all_sites_internal = false;
                                continue;
                            }
                        };
                        if module.class(ocid).is_none_or(|c| c.is_external()) {
                            all_sites_internal = false;
                            continue;
                        }
                        let Some(tfid) = resolve_static_named_method_on_class_indexed(
                            module,
                            ocid,
                            *method,
                            Some(args.len()),
                            &tables.canonical_static_record,
                            &tables.static_types,
                        ) else {
                            all_sites_internal = false;
                            continue;
                        };
                        if !module.func(tfid).is_some_and(|fd| !fd.is_bodyless()) {
                            all_sites_internal = false;
                            continue;
                        }
                        funcs.insert(tfid);
                    }
                    if funcs.is_empty() {
                        continue;
                    }
                    let caller_closed = !answer.unbalanced
                        || !open_funcs.get(edge.caller.index()).copied().unwrap_or(true);
                    let complete =
                        all_sites_internal && answer.complete_for_resolution() && caller_closed;
                    if edge.edge_kind != CallEdgeKind::UnknownCallees && !complete {
                        continue;
                    }
                    sites.insert(
                        iid,
                        CallEdge {
                            caller: edge.caller,
                            kind: CallKind::Dynamic,
                            edge_kind: CallEdgeKind::ResolvedValueFlow,
                            targets: CallTargets::Resolved(funcs.into_iter().collect()),
                            resolution_complete: complete,
                        },
                    );
                }
                _ => {}
            }
        }
        check_cancel(cancel)?;
        Ok(Self::from_edges_with_bound_tables(
            sites,
            Some(BoundStaticTypeTables::new(module, tables)),
        ))
    }

    /// Refine `base` using whole-module closed class, singleton, lexical-scope,
    /// and reactive component state proofs from [`ClosedDispatchIndex`] (`#97`).
    ///
    /// Every call site certified closed by `closed` with at least one internal
    /// function body upgrades to [`CallTargets::Resolved`] with
    /// `resolution_complete == true` (narrowing any over-approximate CHA
    /// candidates on incomplete `base` edges to the certified closed target set).
    #[must_use]
    pub fn refine_with_closed_dispatch(
        module: &Module,
        links: &ModuleLinkTable,
        base: &CallGraph,
        closed: &ClosedDispatchIndex,
    ) -> CallGraph {
        let closed_bound = closed.bound_static_tables();
        let base_bound = base.bound_static_tables.as_ref();
        let tables = if closed_bound.ptr_len_matches(module)
            || base_bound.is_some_and(|b| b.ptr_len_matches(module))
        {
            let digest = compute_module_static_digest(module);
            if closed_bound.matches_with_digest(module, digest) {
                Arc::clone(closed.shared_static_tables())
            } else if let Some(b) = base_bound
                && b.matches_with_digest(module, digest)
            {
                Arc::clone(&b.tables)
            } else {
                SharedStaticTypeTables::build_with_digest(module, digest)
            }
        } else {
            SharedStaticTypeTables::build(module)
        };
        Self::refine_with_closed_dispatch_with_static_tables(module, links, base, closed, tables)
    }

    #[must_use]
    pub(crate) fn refine_with_closed_dispatch_with_static_tables(
        module: &Module,
        links: &ModuleLinkTable,
        base: &CallGraph,
        closed: &ClosedDispatchIndex,
        tables: Arc<SharedStaticTypeTables>,
    ) -> CallGraph {
        let _ = links;
        let mut sites: BTreeMap<InstId, CallEdge> = BTreeMap::new();
        for (iid, base_edge) in base.sites() {
            if !base_edge.resolution_complete
                && closed.is_call_closed(iid)
                && let Some(callees) = closed.resolved_callees(iid)
                && !callees.is_empty()
                && callees.iter().all(|&f| {
                    module
                        .func(f)
                        .is_some_and(|fd| !fd.is_bodyless() && !fd.blocks.is_empty())
                })
            {
                let mut uniq = BTreeSet::new();
                for &f in callees {
                    uniq.insert(f);
                }
                let edge_kind = match base_edge.kind {
                    CallKind::Direct => CallEdgeKind::Direct,
                    _ => CallEdgeKind::ResolvedValueFlow,
                };
                sites.insert(
                    iid,
                    CallEdge {
                        caller: base_edge.caller,
                        kind: base_edge.kind,
                        edge_kind,
                        targets: CallTargets::Resolved(uniq.into_iter().collect()),
                        resolution_complete: true,
                    },
                );
            } else {
                sites.insert(iid, base_edge.clone());
            }
        }
        Self::from_edges_with_bound_tables(sites, Some(BoundStaticTypeTables::new(module, tables)))
    }
}

/// Identify functions whose callers in `base` may be incomplete (escaped as
/// non-callee values, methods/constructors, or targeted by an incomplete call
/// edge), so unbalanced parameter fan-out inside them does not claim
/// `resolution_complete == true`.
fn compute_open_caller_funcs(
    module: &Module,
    base: &CallGraph,
    cancel: Option<&CancelToken>,
) -> Result<Vec<bool>, ExecutionError> {
    let n = module.functions.len();
    let mut open = vec![false; n];
    let mut val_funcs: Vec<BTreeSet<FuncId>> = vec![BTreeSet::new(); module.values.len()];
    let mut copy_edges: Vec<Vec<ValueId>> = vec![Vec::new(); module.values.len()];
    let mut q = std::collections::VecDeque::new();
    let mut visited_consts: HashSet<erek_ir::ConstId> = HashSet::new();

    for (fi, fd) in module.functions.iter().enumerate() {
        if matches!(
            fd.kind,
            erek_ir::FunctionKind::Constructor
                | erek_ir::FunctionKind::Getter
                | erek_ir::FunctionKind::Setter
                | erek_ir::FunctionKind::Generator
                | erek_ir::FunctionKind::AsyncGenerator
        ) || is_static_arkts_getter(module, fd)
            || is_static_arkts_setter(module, fd)
        {
            open[fi] = true;
        }
    }

    for (vi, v) in module.values.iter().enumerate() {
        if (vi & 255) == 0 {
            check_cancel(cancel)?;
        }
        if let ValueDef::Const(cid) = v.def
            && let Some(ConstView::MethodRef { func, .. }) = module.consts.get(cid)
        {
            val_funcs[vi].insert(func);
            q.push_back(ValueId::new(vi as u32));
        }
    }
    for (fi, fd) in module.functions.iter().enumerate() {
        if (fi & 63) == 0 {
            check_cancel(cancel)?;
        }
        let fid = FuncId::new(fi as u32);
        for &b in &fd.blocks {
            let Some(bb) = module.block(b) else { continue };
            for &iid in &bb.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                match &inst.op {
                    Op::DefineClass(cls) | Op::DefineSendableClass(cls) => {
                        if let Some(slot) = open.get_mut(cls.ctor.index()) {
                            *slot = true;
                        }
                        crate::dataflow::heap::mark_const_pool_funcs(
                            module,
                            cls.members,
                            &mut open,
                            &mut visited_consts,
                        );
                    }
                    Op::AllocObject { shape } => {
                        crate::dataflow::heap::mark_const_pool_funcs(
                            module,
                            *shape,
                            &mut open,
                            &mut visited_consts,
                        );
                    }
                    Op::AllocArray { shape: Some(shape) } => {
                        crate::dataflow::heap::mark_const_pool_funcs(
                            module,
                            *shape,
                            &mut open,
                            &mut visited_consts,
                        );
                    }
                    Op::DefineFunc { body, .. } => {
                        if let Some(r) = inst.result
                            && let Some(s) = val_funcs.get_mut(r.index())
                            && s.insert(*body)
                        {
                            q.push_back(r);
                        }
                    }
                    Op::LoadConst(cid) => {
                        if let Some(ConstView::MethodRef { func, .. }) = module.consts.get(*cid)
                            && let Some(r) = inst.result
                            && let Some(s) = val_funcs.get_mut(r.index())
                            && s.insert(func)
                        {
                            q.push_back(r);
                        }
                    }
                    Op::LoadFunction => {
                        if let Some(r) = inst.result
                            && let Some(s) = val_funcs.get_mut(r.index())
                            && s.insert(fid)
                        {
                            q.push_back(r);
                        }
                    }
                    Op::Mov { src } | Op::AllocClosure { func: src } => {
                        if let Some(r) = inst.result
                            && let Some(outs) = copy_edges.get_mut(src.index())
                        {
                            outs.push(r);
                        }
                    }
                    Op::Phi { entries } => {
                        if let Some(r) = inst.result {
                            for entry in entries {
                                if let Some(outs) = copy_edges.get_mut(entry.value.index()) {
                                    outs.push(r);
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    let mut pops = 0usize;
    while let Some(v) = q.pop_front() {
        if (pops & 63) == 0 {
            check_cancel(cancel)?;
        }
        pops = pops.wrapping_add(1);
        let cur = val_funcs.get(v.index()).cloned().unwrap_or_default();
        for dst in copy_edges.get(v.index()).cloned().unwrap_or_default() {
            if let Some(ds) = val_funcs.get_mut(dst.index()) {
                let before = ds.len();
                ds.extend(cur.iter().copied());
                if ds.len() > before {
                    q.push_back(dst);
                }
            }
        }
    }
    for (fi, fd) in module.functions.iter().enumerate() {
        if (fi & 63) == 0 {
            check_cancel(cancel)?;
        }
        for &b in &fd.blocks {
            let Some(bb) = module.block(b) else { continue };
            for &iid in &bb.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                match &inst.op {
                    Op::Mov { .. } | Op::AllocClosure { .. } | Op::Phi { .. } => {}
                    Op::Call {
                        callee, this, args, ..
                    } => {
                        let complete = base.edge_at(iid).is_some_and(|e| e.resolution_complete);
                        if !complete {
                            for &f in val_funcs.get(callee.index()).into_iter().flatten() {
                                if let Some(slot) = open.get_mut(f.index()) {
                                    *slot = true;
                                }
                            }
                        }
                        if let Some(t) = this {
                            for &f in val_funcs.get(t.index()).into_iter().flatten() {
                                if let Some(slot) = open.get_mut(f.index()) {
                                    *slot = true;
                                }
                            }
                        }
                        for &a in args {
                            for &f in val_funcs.get(a.index()).into_iter().flatten() {
                                if let Some(slot) = open.get_mut(f.index()) {
                                    *slot = true;
                                }
                            }
                        }
                    }
                    other => {
                        other.for_each_operand(|op_v| {
                            for &f in val_funcs.get(op_v.index()).into_iter().flatten() {
                                if let Some(slot) = open.get_mut(f.index()) {
                                    *slot = true;
                                }
                            }
                        });
                    }
                }
            }
        }
    }
    for (_, edge) in base.sites() {
        if !edge.resolution_complete
            && let CallTargets::Resolved(ts) = &edge.targets
        {
            for &t in ts {
                if let Some(slot) = open.get_mut(t.index()) {
                    *slot = true;
                }
            }
        }
    }
    Ok(open)
}

/// Map one allocation site found by the engine back to function bodies:
/// `AllocClosure`/`CreateGenerator`/`CreateAsyncGenerator` wrap a function
/// value whose own def chain leads to a `DefineFunc` body (T4). Other
/// allocation kinds are not callables.
fn trace_alloc_site(module: &Module, site: InstId, funcs: &mut BTreeSet<FuncId>) {
    let op = module.inst(site).map(|i| &i.op);
    let func_value = match op {
        Some(
            Op::AllocClosure { func }
            | Op::CreateGenerator { func }
            | Op::CreateAsyncGenerator { func },
        ) => *func,
        _ => return,
    };
    let mut visiting = HashSet::new();
    let mut current = func_value;
    loop {
        if !visiting.insert(current) {
            return;
        }
        let Some(v) = module.value(current) else {
            return;
        };
        let ValueDef::Inst(iid) = v.def else {
            return;
        };
        match module.inst(iid).map(|i| &i.op) {
            Some(Op::Mov { src }) => current = *src,
            Some(Op::DefineFunc { body, .. }) => {
                funcs.insert(*body);
                return;
            }
            _ => return,
        }
    }
}

impl CallGraphOracle for CallGraph {
    fn callees_of_call_at(&self, call: InstId) -> &[FuncId] {
        match self.sites.get(&call).map(|e| &e.targets) {
            Some(CallTargets::Resolved(targets)) => targets.as_slice(),
            _ => &[],
        }
    }

    fn callers_of(&self, func: FuncId) -> &[InstId] {
        self.callers.get(&func).map(Vec::as_slice).unwrap_or(&[])
    }
}

/// Trace a callee value backward to function bodies.
///
/// The trace walks: `Mov` (through), `Phi` (union of incoming values),
/// `LoadConst` of a [`ConstView::MethodRef`], `AllocClosure` → its
/// `DefineFunc` operand, `DefineFunc` → its body (T4), `CreateGenerator`
/// → its closure, and `LoadFunction` → the containing function
/// (self-recursion). Everything else (parameters, globals, property
/// loads, call results, constants of other kinds, exception params) is a
/// dead end. A site resolves iff at least one function body is found —
/// dead ends alongside found bodies do not downgrade the edge (the
/// resolved set is a sound under-approximation only when the trace is
/// complete; consumers needing soundness at partial sites must check
/// [`Resolution::complete`]… which is why partial traces currently count
/// as resolved-but-incomplete — see the module docs and README).
fn is_super_call(kind: CallKind) -> bool {
    matches!(
        kind,
        CallKind::Super
            | CallKind::SuperArrow
            | CallKind::SuperSpread
            | CallKind::SuperForwardAllArgs
    )
}

fn resolve_callee(
    module: &Module,
    links: &ModuleLinkTable,
    current: FuncId,
    callee: ValueId,
    call_kind: CallKind,
) -> Resolution {
    let mut funcs = BTreeSet::new();
    let mut visiting = HashSet::new();
    let mut complete = trace(
        module,
        links,
        current,
        callee,
        call_kind,
        &mut funcs,
        &mut visiting,
    );
    if is_super_call(call_kind) && funcs.remove(&current) {
        complete = false;
    }
    if funcs.is_empty() {
        complete = false;
    }
    Resolution { funcs, complete }
}

/// The trace worker; returns whether the trace was complete. Iterative
/// (explicit stack): the def-chain depth is input-driven, so this must
/// not recurse. The result is the AND of every visited leaf's
/// completeness and `funcs` is a set, so the visit order is
/// unobservable — the worklist reproduces the recursive walk exactly.
/// Maximum backward SSA/module-export trace steps per call site before
/// cutting with `resolution_complete = false`.
const MAX_TRACE_STEPS: usize = 4096;

fn trace(
    module: &Module,
    links: &ModuleLinkTable,
    initial_func: FuncId,
    value: ValueId,
    call_kind: CallKind,
    funcs: &mut BTreeSet<FuncId>,
    visiting: &mut HashSet<(FuncId, ValueId)>,
) -> bool {
    let mut complete = true;
    let mut steps = 0usize;
    let mut stack = vec![(initial_func, value)];
    while let Some((current, value)) = stack.pop() {
        if !visiting.insert((current, value)) {
            // Phi / re-export cycles: the value is already being traced; its
            // contribution arrives through the in-progress visit.
            // Complete.
            continue;
        }
        if steps >= MAX_TRACE_STEPS {
            complete = false;
            break;
        }
        steps += 1;
        let Some(v) = module.value(value) else {
            complete = false;
            continue;
        };
        match v.def {
            ValueDef::Param(_) | ValueDef::ExceptionParam(_) => complete = false,
            ValueDef::Const(c) => match module.consts.get(c) {
                Some(ConstView::MethodRef { func: f, .. }) => {
                    funcs.insert(f);
                }
                _ => complete = false,
            },
            ValueDef::Inst(iid) => match module.inst(iid).map(|i| &i.op) {
                Some(Op::Mov { src }) => stack.push((current, *src)),
                Some(Op::LoadConst(c)) => match module.consts.get(*c) {
                    // A pooled method reference is a function value (class
                    // member buffers use the same constant kind).
                    Some(ConstView::MethodRef { func: f, .. }) => {
                        funcs.insert(f);
                    }
                    _ => complete = false,
                },
                Some(Op::Phi { entries }) => {
                    for entry in entries {
                        stack.push((current, entry.value));
                    }
                }
                Some(Op::AllocClosure { func }) => stack.push((current, *func)),
                Some(Op::CreateGenerator { func } | Op::CreateAsyncGenerator { func }) => {
                    stack.push((current, *func));
                }
                Some(Op::DefineMethod { func, .. }) => stack.push((current, *func)),
                Some(Op::DefineFunc { body, .. }) => {
                    funcs.insert(*body);
                }
                Some(Op::DefineClass(cls) | Op::DefineSendableClass(cls))
                    if matches!(call_kind, CallKind::New | CallKind::NewSpread) =>
                {
                    funcs.insert(cls.ctor);
                }
                Some(Op::LoadFunction) => {
                    // Under `Super*`, `LoadFunction` produces the enclosing
                    // derived constructor whose `[[Prototype]]` superclass
                    // constructor is invoked — never self-recursion into `current`.
                    if is_super_call(call_kind) {
                        complete = false;
                    } else {
                        funcs.insert(current);
                    }
                }
                Some(Op::LoadModuleVar { index, kind }) => {
                    let Some(cid) = links.func_class(current) else {
                        complete = false;
                        continue;
                    };
                    if kind.is_local() {
                        if !links.has_multi_record_esm() {
                            complete = false;
                            continue;
                        }
                        let defs = links.stored_values(ModuleSlotRef {
                            class_id: cid,
                            slot: *index,
                        });
                        if defs.is_empty() {
                            complete = false;
                        } else {
                            for &(def_fn, def_val) in defs {
                                stack.push((def_fn, def_val));
                            }
                        }
                    } else if let Some(target) = links.external_load(cid, *index) {
                        if target.unresolved_external || target.slots.is_empty() {
                            complete = false;
                        }
                        for &slot_ref in &target.slots {
                            let defs = links.stored_values(slot_ref);
                            if defs.is_empty() {
                                complete = false;
                            } else {
                                for &(def_fn, def_val) in defs {
                                    stack.push((def_fn, def_val));
                                }
                            }
                        }
                    } else {
                        complete = false;
                    }
                }
                Some(Op::LoadProp { object, name }) => {
                    // Namespace member call: `import * as ns from "./sub"; ns.fn(...)`
                    // or `export * as ns from "./sub"; import { ns } from "./barrel"; ns.fn(...)`.
                    let obj_cur = crate::dataflow::heap::peel_movs(module, *object);
                    let Some(cid) = links.func_class(current) else {
                        complete = false;
                        continue;
                    };
                    match module.value(obj_cur).and_then(|ov| match ov.def {
                        ValueDef::Inst(oiid) => module.inst(oiid).map(|i| &i.op),
                        _ => None,
                    }) {
                        Some(Op::GetModuleNamespace { index }) => {
                            if links
                                .namespace_target(cid, *index)
                                .is_some_and(|tc| links.has_unresolved_star(tc))
                            {
                                complete = false;
                            }
                            if let Some(slots) = links.resolve_namespace_member(cid, *index, *name)
                                && !slots.is_empty()
                            {
                                for &slot_ref in slots {
                                    let defs = links.stored_values(slot_ref);
                                    if defs.is_empty() {
                                        complete = false;
                                    } else {
                                        for &(def_fn, def_val) in defs {
                                            stack.push((def_fn, def_val));
                                        }
                                    }
                                }
                            } else {
                                complete = false;
                            }
                        }
                        Some(Op::LoadModuleVar { index, kind }) if !kind.is_local() => {
                            if let Some(target) = links.external_load(cid, *index)
                                && !target.namespace_classes.is_empty()
                            {
                                if target.unresolved_external || !target.slots.is_empty() {
                                    complete = false;
                                }
                                let mut matched_any = false;
                                for &ns_cid in &target.namespace_classes {
                                    if links.has_unresolved_star(ns_cid) {
                                        complete = false;
                                    }
                                    if let Some(slots) =
                                        links.namespace_exports(ns_cid).and_then(|m| m.get(name))
                                        && !slots.is_empty()
                                    {
                                        matched_any = true;
                                        for &slot_ref in slots {
                                            let defs = links.stored_values(slot_ref);
                                            if defs.is_empty() {
                                                complete = false;
                                            } else {
                                                for &(def_fn, def_val) in defs {
                                                    stack.push((def_fn, def_val));
                                                }
                                            }
                                        }
                                    } else {
                                        complete = false;
                                    }
                                }
                                if !matched_any {
                                    complete = false;
                                }
                            } else {
                                complete = false;
                            }
                        }
                        _ => complete = false,
                    }
                }
                _ => complete = false,
            },
        }
    }
    complete
}

#[cfg(test)]
mod tests;
