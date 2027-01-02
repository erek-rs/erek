//! Prototype load tracking, `DefineClass` / `DefineGetterSetterByValue` accessor
//! extraction, and transitive `ViewPU` member-closure discovery.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use erek_analysis::callgraph::reactive::{
    AttachedClassAccessor, ViewLifecycleEntry, peel_callable_func,
};
use erek_analysis::dataflow::const_strings::{AccessorKey, Placement};
use erek_analysis::dataflow::{
    FieldKey, May, MayDomain, OpenFlags, SlotFlow, SlotFlowBuilder, SlotKey, StaticLexEnvIndex,
    classify_dyn_prop_key, const_string_sym,
};
use erek_analysis::module_link::{ModuleLinkTable, ModuleSlotRef};
use erek_ir::collections::{BitSet, DetHashMap, DetHashSet, Worklist};
use erek_ir::op::ClassMemberValue;
use erek_ir::query::{
    CarrierPolicy, ConstPropKey, ValueRoots, peel_closure_func_with_policy, resolve_const_prop_key,
};
use erek_ir::{
    CallKind, ClassId, ConstId, ConstView, EnvBase, FuncId, FuncRole, FunctionKind, InstId,
    LexEnvKind, Module, Op, Sym, ValueDef, ValueId,
};

use super::view_methods::classify_view_lifecycle_method_name;

/// Resolve a class member key [`ConstId`] (and optional pre-decoded [`Sym`])
/// to a three-state [`ConstPropKey`] via [`erek_ir::query::resolve_const_prop_key`].
#[must_use]
#[inline]
pub(crate) fn resolve_class_member_key(
    module: &Module,
    key_cid: ConstId,
    key_sym: Option<Sym>,
) -> ConstPropKey {
    key_sym.map_or_else(
        || resolve_const_prop_key(module, key_cid),
        ConstPropKey::Sym,
    )
}

const MAX_PROTO_MAY_SITES: usize = 32;
pub(super) const MAX_VIEW_FUNC_OWNERS: usize = 32;

/// Conservative may-target prototype set for a `ValueId` derived from `.prototype`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct ProtoMayFact {
    pub(crate) sites: Vec<InstId>,
    /// `true` when `> 32` internal `DefineClass` sites merged into this prototype value.
    pub(crate) saturated_classes: bool,
    /// `true` when this prototype value may originate from an untracked/unknown constructor
    /// (which can alias any `DefineClass` in `escaped_cls_sites`, never non-escaping classes).
    pub(crate) may_escaped_or_unknown: bool,
}

pub(crate) struct ProtoMaps {
    pub(crate) exact: HashMap<ValueId, InstId>,
    pub(crate) may: DetHashMap<ValueId, ProtoMayFact>,
}

/// Iterative `O(V)` path-compressed SSA copy/guard peel table (`0` recursion, `N20`).
pub(crate) struct PeeledVals {
    movs: ValueRoots,
    guards: ValueRoots,
}

impl PeeledVals {
    #[must_use]
    pub(crate) fn build(module: &Module) -> Self {
        let movs = ValueRoots::build(module, CarrierPolicy::MOVS);
        let guards = ValueRoots::build(module, CarrierPolicy::CHECK_CAST_AND_HOLE_GUARDS);
        Self { movs, guards }
    }

    /// Peel `Mov`, `CheckCast`, `ThrowUndefinedIfHole`, and `ThrowUndefinedIfHoleWithName` in `O(1)`.
    #[must_use]
    #[inline]
    pub(crate) fn get(&self, v: ValueId) -> ValueId {
        self.guards.peel(v)
    }

    /// Peel `Op::Mov` copies only in `O(1)`.
    #[must_use]
    #[inline]
    pub(crate) fn mov(&self, v: ValueId) -> ValueId {
        self.movs.peel(v)
    }

    /// Check whether `v` (peeled via `Op::Mov`) is `undefined`, `null`, `hole`, or `EtsNullValue` in `O(1)`.
    #[must_use]
    #[inline]
    pub(crate) fn is_nullish(&self, module: &Module, v: ValueId) -> bool {
        self.movs.is_nullish(module, v)
    }

    /// Borrow the `Op::Mov`-only [`ValueRoots`] (`CarrierPolicy::MOVS`).
    #[must_use]
    #[inline]
    #[allow(
        dead_code,
        reason = "exposes CarrierPolicy::MOVS ValueRoots alongside guard_roots on PeeledVals"
    )]
    pub(crate) const fn mov_roots(&self) -> &ValueRoots {
        &self.movs
    }

    /// Borrow the guard-inclusive [`ValueRoots`] (`CarrierPolicy::CHECK_CAST_AND_HOLE_GUARDS`).
    #[must_use]
    #[inline]
    pub(crate) const fn guard_roots(&self) -> &ValueRoots {
        &self.guards
    }
}

/// Factored escaped internal `DefineClass` / `DefineSendableClass` set (`N20`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct EscapedClasses {
    pub(crate) sites: DetHashSet<InstId>,
    pub(crate) all_escaped: bool,
}

impl EscapedClasses {
    #[must_use]
    #[inline]
    pub(crate) fn contains(&self, cls_site: InstId) -> bool {
        self.all_escaped || self.sites.contains(&cls_site)
    }

    #[must_use]
    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        !self.all_escaped && self.sites.is_empty()
    }
}

/// Factored unknown-constructor prototype writes (`O(1)` per store, zero Cartesian expansion).
#[derive(Clone, Debug, Default)]
pub(crate) struct EscapedProtoMutations {
    pub(crate) syms: DetHashSet<Sym>,
    pub(crate) opaque: bool,
}

#[must_use]
pub(crate) fn is_confirmed_non_class_ctor(
    peeled: &PeeledVals,
    module: &Module,
    v: ValueId,
) -> bool {
    let pv = peeled.get(v);
    if peeled.is_nullish(module, pv) {
        return true;
    }
    match module.value(pv).map(|val| val.def) {
        Some(ValueDef::Const(_)) => true,
        Some(ValueDef::Inst(iid)) => matches!(
            module.inst(iid).map(|i| &i.op),
            Some(
                Op::DefineFunc { .. }
                    | Op::AllocClosure { .. }
                    | Op::CreateGenerator { .. }
                    | Op::CreateAsyncGenerator { .. }
                    | Op::AllocObject { .. }
                    | Op::AllocArray { .. }
                    | Op::CreateObjectWithExcludedKeys { .. }
                    | Op::LoadGlobalObject
                    | Op::GetModuleNamespace { .. }
            )
        ),
        _ => false,
    }
}

struct ProtoSeed {
    val: ValueId,
    fact: May<InstId>,
}

#[must_use]
pub(crate) fn is_identity_returning_object_call(
    peeled: &PeeledVals,
    module: &Module,
    callee: ValueId,
) -> bool {
    let pcal = peeled.get(callee);
    let Some(ValueDef::Inst(ci)) = module.value(pcal).map(|vd| vd.def) else {
        return false;
    };
    let (recv, msym) = match module.inst(ci).map(|i| &i.op) {
        Some(Op::LoadProp { object, name }) => (*object, *name),
        Some(Op::LoadPropDyn { object, key }) => {
            let Some(ksym) = const_string_sym(module, peeled.mov(*key)) else {
                return false;
            };
            (*object, ksym)
        }
        _ => return false,
    };
    if !matches!(
        module.sym.resolve(msym),
        Some(
            "defineProperty"
                | "defineProperties"
                | "setPrototypeOf"
                | "assign"
                | "freeze"
                | "seal"
                | "preventExtensions"
        )
    ) {
        return false;
    }
    let precv = peeled.get(recv);
    let is_reflect_recv = match module.value(precv).map(|vd| vd.def) {
        Some(ValueDef::Inst(ri)) => match module.inst(ri).map(|i| &i.op) {
            Some(Op::TryGetGlobal { name, .. }) => module.sym.resolve(*name) == Some("Reflect"),
            Some(Op::LoadProp { name, .. }) => module.sym.resolve(*name) == Some("Reflect"),
            _ => false,
        },
        _ => false,
    };
    !is_reflect_recv
}

#[must_use]
#[expect(
    clippy::too_many_arguments,
    reason = "builds exact + conservative prototype maps across SSA, lexical, and module slots"
)]
pub(crate) fn build_proto_maps(
    peeled: &PeeledVals,
    module: &Module,
    links: &ModuleLinkTable,
    lex_env: &StaticLexEnvIndex,
    ns_carriers: &NamespaceCarrierIndex,
    val_cls: &HashMap<ValueId, Vec<InstId>>,
    saturated_val_cls: &HashSet<ValueId>,
    may_unknown_cls: &HashSet<ValueId>,
    skip_func: Option<FuncId>,
    skip_harness: bool,
) -> ProtoMaps {
    let mut proto_seed_list: Vec<ProtoSeed> = Vec::new();
    let mut proto_seed_set: DetHashSet<ValueId> = DetHashSet::default();
    let mut proto_carriers: Vec<(ClassId, InstId)> = Vec::new();

    let mut seed_proto_load = |r: ValueId, object: ValueId, force_unknown: bool| {
        let pobj = peeled.get(object);
        let sat = saturated_val_cls.contains(&object) || saturated_val_cls.contains(&pobj);
        let unk =
            force_unknown || may_unknown_cls.contains(&object) || may_unknown_cls.contains(&pobj);
        if let Some(cs) = val_cls
            .get(&object)
            .or_else(|| val_cls.get(&pobj))
            .filter(|v| !v.is_empty())
        {
            let mut fact = May::from_items_capped(
                cs.iter().copied(),
                MAX_PROTO_MAY_SITES,
                OpenFlags::OVERFLOW,
            );
            if sat {
                let _ = fact.widen_open(OpenFlags::OVERFLOW);
            }
            if unk {
                let _ = fact.widen_open(OpenFlags::ESCAPED | OpenFlags::EXTERNAL);
            }
            proto_seed_set.insert(r);
            proto_seed_list.push(ProtoSeed { val: r, fact });
        } else if sat {
            let mut fact = May::open(OpenFlags::OVERFLOW);
            if unk {
                let _ = fact.widen_open(OpenFlags::ESCAPED | OpenFlags::EXTERNAL);
            }
            proto_seed_set.insert(r);
            proto_seed_list.push(ProtoSeed { val: r, fact });
        } else if force_unknown || !is_confirmed_non_class_ctor(peeled, module, object) {
            proto_seed_set.insert(r);
            proto_seed_list.push(ProtoSeed {
                val: r,
                fact: May::open(OpenFlags::ESCAPED | OpenFlags::EXTERNAL),
            });
        }
    };

    for (fi, fd) in module.functions.iter().enumerate() {
        let fid = FuncId::new(fi as u32);
        if Some(fid) == skip_func
            || (skip_harness && fd.role == FuncRole::SyntheticHarness)
            || fd.blocks.is_empty()
        {
            continue;
        }
        let f_cid = links.func_class(fid).unwrap_or(fd.class_id);
        for &b in &fd.blocks {
            let Some(bb) = module.block(b) else { continue };
            for &iid in &bb.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                match &inst.op {
                    Op::LoadProp { object, name } => {
                        if let Some(r) = inst.result {
                            if ns_carriers
                                .resolve_export_lookup(peeled, module, links, &inst.op)
                                .is_some()
                            {
                                proto_carriers.push((f_cid, iid));
                            } else if ns_carriers.is_external_ns_object(peeled, *object) {
                                if module.sym.resolve(*name) == Some("prototype") {
                                    seed_proto_load(r, *object, true);
                                }
                            } else if module.sym.resolve(*name) == Some("prototype") {
                                seed_proto_load(r, *object, false);
                            }
                        }
                    }
                    Op::LoadPropDyn { object, key } => {
                        if let Some(r) = inst.result
                            && let Some(ksym) = const_string_sym(module, peeled.mov(*key))
                        {
                            if ns_carriers
                                .resolve_export_lookup(peeled, module, links, &inst.op)
                                .is_some()
                            {
                                proto_carriers.push((f_cid, iid));
                            } else if ns_carriers.is_external_ns_object(peeled, *object) {
                                if module.sym.resolve(ksym) == Some("prototype") {
                                    seed_proto_load(r, *object, true);
                                }
                            } else if module.sym.resolve(ksym) == Some("prototype") {
                                seed_proto_load(r, *object, false);
                            }
                        }
                    }
                    Op::Mov { .. }
                    | Op::CheckCast { .. }
                    | Op::ThrowUndefinedIfHole { .. }
                    | Op::ThrowUndefinedIfHoleWithName { .. }
                    | Op::LoadModuleVar { .. } => {
                        if inst.result.is_some() {
                            proto_carriers.push((f_cid, iid));
                        }
                    }
                    Op::Phi { entries } if !entries.is_empty() && inst.result.is_some() => {
                        proto_carriers.push((f_cid, iid));
                    }
                    Op::PutLexVar { kind, .. } if *kind != LexEnvKind::Patch => {
                        proto_carriers.push((f_cid, iid));
                    }
                    Op::GetLexVar { kind, .. }
                        if *kind != LexEnvKind::Patch && inst.result.is_some() =>
                    {
                        proto_carriers.push((f_cid, iid));
                    }
                    Op::StoreModuleVar { .. } => {
                        proto_carriers.push((f_cid, iid));
                    }
                    Op::Call {
                        callee,
                        args,
                        kind: CallKind::Direct | CallKind::Dynamic,
                        ..
                    } if inst.result.is_some()
                        && !args.is_empty()
                        && is_identity_returning_object_call(peeled, module, *callee) =>
                    {
                        proto_carriers.push((f_cid, iid));
                    }
                    _ => {}
                }
            }
        }
    }

    if proto_seed_list.is_empty() {
        return ProtoMaps {
            exact: HashMap::new(),
            may: DetHashMap::default(),
        };
    }

    let roots = peeled.guard_roots();
    let mut builder: SlotFlowBuilder<May<InstId>> = SlotFlowBuilder::new();
    for seed in proto_seed_list {
        builder.seed_base_value(seed.val, seed.fact);
    }

    for &(f_cid, iid) in &proto_carriers {
        let Some(inst) = module.inst(iid) else {
            continue;
        };
        match &inst.op {
            Op::Phi { entries } => {
                if let Some(r) = inst.result {
                    builder.add_phi(entries, r);
                    if !proto_seed_set.contains(&r)
                        && entries
                            .iter()
                            .any(|e| e.value != r && peeled.is_nullish(module, e.value))
                    {
                        builder.seed(SlotKey::Value(r), May::open(OpenFlags::NULLISH));
                    }
                }
            }
            Op::GetLexVar {
                env, slot, kind, ..
            } if *kind != LexEnvKind::Patch => {
                if let Some(r) = inst.result {
                    let eids = lex_env.env_ids_at(iid);
                    builder.add_lex_get_eids(
                        f_cid,
                        *kind,
                        *slot,
                        matches!(env, EnvBase::Value(_)),
                        r,
                        eids,
                    );
                    if eids.is_empty() && !proto_seed_set.contains(&r) {
                        builder.seed(SlotKey::Value(r), May::open(OpenFlags::NULLISH));
                    }
                }
            }
            Op::LoadProp { .. } | Op::LoadPropDyn { .. } => {
                if let Some(r) = inst.result {
                    if let Some(lu) =
                        ns_carriers.resolve_export_lookup(peeled, module, links, &inst.op)
                    {
                        builder.add_export_slots_load(lu.slots.as_slice(), lu.ext_unresolved, r);
                    } else if !proto_seed_set.contains(&r) {
                        builder.mark_derived_value(r);
                        builder.seed(SlotKey::Value(r), May::open(OpenFlags::ESCAPED));
                    }
                }
            }
            Op::Call { args, .. } => {
                if let (Some(r), Some(&target)) = (inst.result, args.first()) {
                    builder.add_copy(target, r);
                    if !proto_seed_set.contains(&r) {
                        builder.seed(SlotKey::Value(r), May::open(OpenFlags::ESCAPED));
                    }
                }
            }
            _ => {
                let _ = builder
                    .add_standard_inst(module, links, lex_env, roots, f_cid, iid, inst, false);
            }
        }
    }

    let domain: MayDomain<InstId> =
        MayDomain::closed_world(MAX_PROTO_MAY_SITES).with_external_flags(OpenFlags::ESCAPED);
    let flow = builder.solve(module, roots, &domain);

    let mut exact: HashMap<ValueId, InstId> = HashMap::new();
    let mut may: DetHashMap<ValueId, ProtoMayFact> = DetHashMap::default();
    for (v, fact) in flow.iter_values() {
        if let Some(cs) = fact.exact_copied() {
            exact.insert(v, cs);
        }
        if fact.has_any_candidate() || fact.has_external() {
            may.insert(
                v,
                ProtoMayFact {
                    sites: fact.known.as_slice().to_vec(),
                    saturated_classes: fact.has_overflow(),
                    may_escaped_or_unknown: fact.has_escaped(),
                },
            );
        }
    }

    ProtoMaps { exact, may }
}

pub(crate) enum NsExportSlots<'a> {
    Borrowed(&'a [ModuleSlotRef]),
    Combined(Vec<ModuleSlotRef>),
}

impl NsExportSlots<'_> {
    #[must_use]
    #[inline]
    pub(crate) fn as_slice(&self) -> &[ModuleSlotRef] {
        match self {
            Self::Borrowed(s) => s,
            Self::Combined(v) => v.as_slice(),
        }
    }
}

impl std::ops::Deref for NsExportSlots<'_> {
    type Target = [ModuleSlotRef];

    #[inline]
    fn deref(&self) -> &[ModuleSlotRef] {
        self.as_slice()
    }
}

pub(crate) struct NsExportLookup<'a> {
    pub(crate) slots: NsExportSlots<'a>,
    pub(crate) ext_unresolved: bool,
}

#[derive(Clone, Copy)]
struct NsPropLoad {
    prop: Sym,
    res: ValueId,
}

#[derive(Clone, Copy)]
struct RawNsPropLoad {
    object: ValueId,
    prop: Sym,
    res: ValueId,
}

#[inline]
fn ns_fact_is_clean_single_internal(fact: &May<ClassId>, expected: ClassId) -> bool {
    !fact.has_overflow()
        && fact.known.singleton() == Some(&expected)
        && !fact.has_escaped()
        && !fact.has_external()
}

#[inline]
fn ns_fact_has_conflict(fact: &May<ClassId>) -> bool {
    fact.has_overflow()
        || fact.known.len() >= 2
        || (!fact.known.is_empty() && (fact.has_escaped() || fact.has_external()))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct NsLexRecSlot {
    class_id: ClassId,
    kind: LexEnvKind,
    slot: u16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct NsLexEnvSlot {
    env_id: u32,
    slot: u16,
}

#[derive(Clone, Copy)]
struct NsAdjNode {
    target: u32,
    next: u32,
}

#[derive(Default)]
struct FlatAdjList {
    head: Vec<u32>,
    edges: Vec<NsAdjNode>,
}

impl FlatAdjList {
    #[inline]
    fn push(&mut self, src: usize, target: u32) {
        if src >= self.head.len() {
            self.head.resize(src + 1, u32::MAX);
        }
        let Ok(edge_idx) = u32::try_from(self.edges.len()) else {
            return;
        };
        let next = self.head[src];
        self.head[src] = edge_idx;
        self.edges.push(NsAdjNode { target, next });
    }

    #[inline]
    fn head_at(&self, src: usize) -> u32 {
        self.head.get(src).copied().unwrap_or(u32::MAX)
    }
}

#[derive(Clone, Copy)]
struct DeferredEnvPut {
    iid: InstId,
    slot: u16,
}

#[derive(Clone, Copy)]
struct DeferredEnvGet {
    iid: InstId,
    slot: u16,
    res: ValueId,
}

struct LazyEnvReaders {
    ids: HashMap<NsLexEnvSlot, u32>,
    readers: FlatAdjList,
    fired: BitSet,
}

impl LazyEnvReaders {
    fn build(gets: &[DeferredEnvGet], lex_env: &StaticLexEnvIndex) -> Self {
        let mut ids: HashMap<NsLexEnvSlot, u32> = HashMap::new();
        let mut readers = FlatAdjList::default();
        for get in gets {
            for &eid in lex_env.env_ids_at(get.iid) {
                let key = NsLexEnvSlot {
                    env_id: eid,
                    slot: get.slot,
                };
                let next_id = ids.len();
                let slot_id = match ids.get(&key) {
                    Some(&existing) => existing,
                    None => {
                        let Ok(fresh) = u32::try_from(next_id) else {
                            continue;
                        };
                        ids.insert(key, fresh);
                        fresh
                    }
                };
                readers.push(slot_id as usize, get.res.raw());
            }
        }
        let fired = BitSet::new(ids.len());
        Self {
            ids,
            readers,
            fired,
        }
    }
}

/// Linear `O(|Module|)` forward namespace-reachability pre-filter computing which
/// SSA [`ValueId`]s can transitively receive a module namespace object.
struct NsReachabilityBuilder {
    num_values: usize,
    multi_class: bool,
    seeds: Vec<ValueId>,
    val_to_val: FlatAdjList,
    lex_rec_ids: HashMap<NsLexRecSlot, u32>,
    lex_readers: FlatAdjList,
    val_to_lex: FlatAdjList,
    mod_slot_ids: HashMap<ModuleSlotRef, u32>,
    mod_readers: FlatAdjList,
    val_to_mod: FlatAdjList,
    val_to_env_put: FlatAdjList,
    env_puts: Vec<DeferredEnvPut>,
    env_gets: Vec<DeferredEnvGet>,
}

impl NsReachabilityBuilder {
    fn new(num_values: usize, multi_class: bool) -> Self {
        Self {
            num_values,
            multi_class,
            seeds: Vec::new(),
            val_to_val: FlatAdjList::default(),
            lex_rec_ids: HashMap::new(),
            lex_readers: FlatAdjList::default(),
            val_to_lex: FlatAdjList::default(),
            mod_slot_ids: HashMap::new(),
            mod_readers: FlatAdjList::default(),
            val_to_mod: FlatAdjList::default(),
            val_to_env_put: FlatAdjList::default(),
            env_puts: Vec::new(),
            env_gets: Vec::new(),
        }
    }

    #[inline]
    fn add_seed(&mut self, peeled: &PeeledVals, r: ValueId) {
        if r.index() < self.num_values {
            self.seeds.push(r);
        }
        let pr = peeled.get(r);
        if pr != r && pr.index() < self.num_values {
            self.seeds.push(pr);
        }
    }

    #[inline]
    fn add_val_edge(&mut self, peeled: &PeeledVals, src: ValueId, dst: ValueId) {
        if dst.index() >= self.num_values {
            return;
        }
        let dst_raw = dst.raw();
        if src != dst && src.index() < self.num_values {
            self.val_to_val.push(src.index(), dst_raw);
        }
        let psrc = peeled.get(src);
        if psrc != src && psrc != dst && psrc.index() < self.num_values {
            self.val_to_val.push(psrc.index(), dst_raw);
        }
    }

    fn intern_lex_rec_slot(&mut self, key: NsLexRecSlot) -> Option<u32> {
        if let Some(&id) = self.lex_rec_ids.get(&key) {
            return Some(id);
        }
        let id = u32::try_from(self.lex_rec_ids.len()).ok()?;
        self.lex_rec_ids.insert(key, id);
        Some(id)
    }

    fn intern_mod_slot(&mut self, sr: ModuleSlotRef) -> Option<u32> {
        if let Some(&id) = self.mod_slot_ids.get(&sr) {
            return Some(id);
        }
        let id = u32::try_from(self.mod_slot_ids.len()).ok()?;
        self.mod_slot_ids.insert(sr, id);
        Some(id)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "records both record-scoped and cross-class lexical environment writes in one pass"
    )]
    fn add_lex_put(
        &mut self,
        peeled: &PeeledVals,
        f_cid: ClassId,
        iid: InstId,
        kind: LexEnvKind,
        slot: u16,
        value: ValueId,
        has_eids: bool,
    ) {
        let pv = peeled.get(value);
        if let Some(lex_id) = self.intern_lex_rec_slot(NsLexRecSlot {
            class_id: f_cid,
            kind,
            slot,
        }) {
            if value.index() < self.num_values {
                self.val_to_lex.push(value.index(), lex_id);
            }
            if pv != value && pv.index() < self.num_values {
                self.val_to_lex.push(pv.index(), lex_id);
            }
        }
        if self.multi_class
            && has_eids
            && let Ok(put_id) = u32::try_from(self.env_puts.len())
        {
            self.env_puts.push(DeferredEnvPut { iid, slot });
            if value.index() < self.num_values {
                self.val_to_env_put.push(value.index(), put_id);
            }
            if pv != value && pv.index() < self.num_values {
                self.val_to_env_put.push(pv.index(), put_id);
            }
        }
    }

    fn add_lex_get(
        &mut self,
        f_cid: ClassId,
        iid: InstId,
        kind: LexEnvKind,
        slot: u16,
        res: ValueId,
    ) {
        if res.index() >= self.num_values {
            return;
        }
        if let Some(lex_id) = self.intern_lex_rec_slot(NsLexRecSlot {
            class_id: f_cid,
            kind,
            slot,
        }) {
            self.lex_readers.push(lex_id as usize, res.raw());
        }
        if self.multi_class {
            self.env_gets.push(DeferredEnvGet { iid, slot, res });
        }
    }

    fn add_mod_store(&mut self, peeled: &PeeledVals, sr: ModuleSlotRef, value: ValueId) {
        let Some(mod_id) = self.intern_mod_slot(sr) else {
            return;
        };
        if value.index() < self.num_values {
            self.val_to_mod.push(value.index(), mod_id);
        }
        let pv = peeled.get(value);
        if pv != value && pv.index() < self.num_values {
            self.val_to_mod.push(pv.index(), mod_id);
        }
    }

    fn add_mod_load(&mut self, sr: ModuleSlotRef, res: ValueId) {
        if res.index() >= self.num_values {
            return;
        }
        if let Some(mod_id) = self.intern_mod_slot(sr) {
            self.mod_readers.push(mod_id as usize, res.raw());
        }
    }

    fn finish(self, lex_env: &StaticLexEnvIndex) -> BitSet {
        let mut possible = BitSet::new(self.num_values);
        let mut worklist: Worklist<u32> = Worklist::with_domain(self.num_values);
        for v in self.seeds {
            let idx = v.index();
            if idx < self.num_values && possible.set(idx) {
                worklist.push(v.raw());
            }
        }

        let mut lex_fired = BitSet::new(self.lex_rec_ids.len());
        let mut mod_fired = BitSet::new(self.mod_slot_ids.len());
        let mut lazy_env: Option<LazyEnvReaders> = None;

        while let Some(v_raw) = worklist.pop() {
            let v_idx = v_raw as usize;

            let mut cur = self.val_to_val.head_at(v_idx);
            while cur != u32::MAX {
                let edge = self.val_to_val.edges[cur as usize];
                let dst_idx = edge.target as usize;
                if dst_idx < self.num_values && possible.set(dst_idx) {
                    worklist.push(edge.target);
                }
                cur = edge.next;
            }

            let mut lex_cur = self.val_to_lex.head_at(v_idx);
            while lex_cur != u32::MAX {
                let edge = self.val_to_lex.edges[lex_cur as usize];
                let lex_idx = edge.target as usize;
                if lex_fired.set(lex_idx) {
                    let mut r_cur = self.lex_readers.head_at(lex_idx);
                    while r_cur != u32::MAX {
                        let r_edge = self.lex_readers.edges[r_cur as usize];
                        let r_idx = r_edge.target as usize;
                        if r_idx < self.num_values && possible.set(r_idx) {
                            worklist.push(r_edge.target);
                        }
                        r_cur = r_edge.next;
                    }
                }
                lex_cur = edge.next;
            }

            let mut env_cur = self.val_to_env_put.head_at(v_idx);
            while env_cur != u32::MAX {
                let edge = self.val_to_env_put.edges[env_cur as usize];
                if let Some(put) = self.env_puts.get(edge.target as usize) {
                    let env_tbl = lazy_env
                        .get_or_insert_with(|| LazyEnvReaders::build(&self.env_gets, lex_env));
                    for &eid in lex_env.env_ids_at(put.iid) {
                        let key = NsLexEnvSlot {
                            env_id: eid,
                            slot: put.slot,
                        };
                        if let Some(&slot_id) = env_tbl.ids.get(&key)
                            && env_tbl.fired.set(slot_id as usize)
                        {
                            let mut r_cur = env_tbl.readers.head_at(slot_id as usize);
                            while r_cur != u32::MAX {
                                let r_edge = env_tbl.readers.edges[r_cur as usize];
                                let r_idx = r_edge.target as usize;
                                if r_idx < self.num_values && possible.set(r_idx) {
                                    worklist.push(r_edge.target);
                                }
                                r_cur = r_edge.next;
                            }
                        }
                    }
                }
                env_cur = edge.next;
            }

            let mut mod_cur = self.val_to_mod.head_at(v_idx);
            while mod_cur != u32::MAX {
                let edge = self.val_to_mod.edges[mod_cur as usize];
                let mod_idx = edge.target as usize;
                if mod_fired.set(mod_idx) {
                    let mut r_cur = self.mod_readers.head_at(mod_idx);
                    while r_cur != u32::MAX {
                        let r_edge = self.mod_readers.edges[r_cur as usize];
                        let r_idx = r_edge.target as usize;
                        if r_idx < self.num_values && possible.set(r_idx) {
                            worklist.push(r_edge.target);
                        }
                        r_cur = r_edge.next;
                    }
                }
                mod_cur = edge.next;
            }
        }

        possible
    }
}

/// Worklist-converged whole-module ESM namespace carrier and open-export escape index (`O(|Module|)`).
#[derive(Clone, Debug, Default)]
pub(crate) struct NamespaceCarrierIndex {
    val_ns: DetHashMap<ValueId, May<ClassId>>,
    open_namespace_slots: HashSet<ModuleSlotRef>,
}

impl NamespaceCarrierIndex {
    #[must_use]
    pub(crate) fn build(
        peeled: &PeeledVals,
        module: &Module,
        links: &ModuleLinkTable,
        lex_env: &StaticLexEnvIndex,
        skip_func: Option<FuncId>,
        skip_harness: bool,
    ) -> Self {
        let mut has_any_ns_seed = false;
        for (fi, fd) in module.functions.iter().enumerate() {
            let fid = FuncId::new(fi as u32);
            if Some(fid) == skip_func
                || (skip_harness && fd.role == FuncRole::SyntheticHarness)
                || fd.blocks.is_empty()
            {
                continue;
            }
            let f_cid = links.func_class(fid).unwrap_or(fd.class_id);
            for &b in &fd.blocks {
                let Some(bb) = module.block(b) else { continue };
                for &iid in &bb.insts {
                    let Some(inst) = module.inst(iid) else {
                        continue;
                    };
                    match &inst.op {
                        Op::GetModuleNamespace { .. } => {
                            has_any_ns_seed = true;
                            break;
                        }
                        Op::LoadModuleVar { index, kind }
                            if !kind.is_local()
                                && links
                                    .external_load(f_cid, *index)
                                    .is_some_and(|e| !e.namespace_classes.is_empty()) =>
                        {
                            has_any_ns_seed = true;
                            break;
                        }
                        _ => {}
                    }
                }
                if has_any_ns_seed {
                    break;
                }
            }
            if has_any_ns_seed {
                break;
            }
        }
        if !has_any_ns_seed {
            return Self::default();
        }

        let roots = peeled.guard_roots();
        let num_values = module.values.len();
        let mut builder: SlotFlowBuilder<May<ClassId>> = SlotFlowBuilder::new();
        let mut ns_seeds: DetHashSet<ValueId> = DetHashSet::default();
        let mut builder_tracked_vals = BitSet::new(num_values);
        let mut ns_reach = NsReachabilityBuilder::new(num_values, module.classes.len() > 1);
        let mut copy_and_phi_carriers: Vec<(ClassId, InstId)> = Vec::new();
        let mut get_lex_carriers: Vec<(ClassId, InstId)> = Vec::new();
        let mut mod_load_carriers: Vec<(ClassId, InstId)> = Vec::new();
        let mut raw_prop_loads: Vec<RawNsPropLoad> = Vec::new();
        let mut unk_put_rec: DetHashSet<(ClassId, LexEnvKind, u16)> = DetHashSet::default();
        let mut patch_rec: DetHashSet<(ClassId, u16)> = DetHashSet::default();
        let mut patch_lex: DetHashSet<(u32, u16)> = DetHashSet::default();
        let mut stored_mod: DetHashSet<ModuleSlotRef> = DetHashSet::default();

        for (fi, fd) in module.functions.iter().enumerate() {
            let fid = FuncId::new(fi as u32);
            if Some(fid) == skip_func
                || (skip_harness && fd.role == FuncRole::SyntheticHarness)
                || fd.blocks.is_empty()
            {
                continue;
            }
            let f_cid = links.func_class(fid).unwrap_or(fd.class_id);
            for &b in &fd.blocks {
                let Some(bb) = module.block(b) else { continue };
                for &iid in &bb.insts {
                    let Some(inst) = module.inst(iid) else {
                        continue;
                    };
                    match &inst.op {
                        Op::GetModuleNamespace { index } => {
                            if let Some(r) = inst.result {
                                ns_seeds.insert(r);
                                ns_reach.add_seed(peeled, r);
                                if r.index() < num_values {
                                    builder_tracked_vals.set(r.index());
                                }
                                let fact = match links.namespace_target(f_cid, *index) {
                                    Some(ns_cid) => May::singleton(ns_cid),
                                    None => May::open(OpenFlags::EXTERNAL),
                                };
                                builder.seed_base_value(r, fact);
                            }
                        }
                        Op::Mov { src }
                        | Op::CheckCast { val: src, .. }
                        | Op::ThrowUndefinedIfHole { value: src, .. }
                        | Op::ThrowUndefinedIfHoleWithName { value: src, .. } => {
                            if let Some(r) = inst.result {
                                ns_reach.add_val_edge(peeled, *src, r);
                                copy_and_phi_carriers.push((f_cid, iid));
                            }
                        }
                        Op::Phi { entries } if !entries.is_empty() => {
                            if let Some(r) = inst.result {
                                for entry in entries {
                                    ns_reach.add_val_edge(peeled, entry.value, r);
                                }
                                copy_and_phi_carriers.push((f_cid, iid));
                            }
                        }
                        Op::LoadModuleVar { index, kind } => {
                            if let Some(r) = inst.result {
                                if kind.is_local() {
                                    ns_reach.add_mod_load(
                                        ModuleSlotRef {
                                            class_id: f_cid,
                                            slot: *index,
                                        },
                                        r,
                                    );
                                } else if let Some(ext) = links.external_load(f_cid, *index) {
                                    if !ext.namespace_classes.is_empty() {
                                        ns_reach.add_seed(peeled, r);
                                    }
                                    for &sr in &ext.slots {
                                        ns_reach.add_mod_load(sr, r);
                                    }
                                }
                                mod_load_carriers.push((f_cid, iid));
                            }
                        }
                        Op::LoadProp { object, name } => {
                            if let Some(r) = inst.result {
                                ns_reach.add_val_edge(peeled, *object, r);
                                raw_prop_loads.push(RawNsPropLoad {
                                    object: *object,
                                    prop: *name,
                                    res: r,
                                });
                            }
                        }
                        Op::LoadPropDyn { object, key } => {
                            if let Some(r) = inst.result
                                && let Some(prop) = const_string_sym(module, peeled.mov(*key))
                            {
                                ns_reach.add_val_edge(peeled, *object, r);
                                raw_prop_loads.push(RawNsPropLoad {
                                    object: *object,
                                    prop,
                                    res: r,
                                });
                            }
                        }
                        Op::PutLexVar {
                            slot, value, kind, ..
                        } => {
                            let eids = lex_env.env_ids_at(iid);
                            if *kind == LexEnvKind::Patch {
                                if eids.is_empty() {
                                    patch_rec.insert((f_cid, *slot));
                                } else {
                                    for &eid in eids {
                                        patch_lex.insert((eid, *slot));
                                    }
                                }
                            } else if !peeled.is_nullish(module, *value) {
                                ns_reach.add_lex_put(
                                    peeled,
                                    f_cid,
                                    iid,
                                    *kind,
                                    *slot,
                                    *value,
                                    !eids.is_empty(),
                                );
                                builder.add_lex_put_eids(
                                    module, roots, f_cid, *kind, *slot, *value, eids,
                                );
                                if eids.is_empty() {
                                    unk_put_rec.insert((f_cid, *kind, *slot));
                                }
                            }
                        }
                        Op::GetLexVar { slot, kind, .. } if *kind != LexEnvKind::Patch => {
                            if let Some(r) = inst.result {
                                ns_reach.add_lex_get(f_cid, iid, *kind, *slot, r);
                                get_lex_carriers.push((f_cid, iid));
                            }
                        }
                        Op::StoreModuleVar { index, value }
                            if !peeled.is_nullish(module, *value) =>
                        {
                            let sr = ModuleSlotRef {
                                class_id: f_cid,
                                slot: *index,
                            };
                            ns_reach.add_mod_store(peeled, sr, *value);
                            builder.add_module_store(module, roots, f_cid, *index, *value);
                            stored_mod.insert(sr);
                        }
                        _ => {}
                    }
                }
            }
        }

        let possible_ns_vals = ns_reach.finish(lex_env);

        for &(f_cid, iid) in &copy_and_phi_carriers {
            if let Some(inst) = module.inst(iid) {
                if let Some(r) = inst.result
                    && r.index() < num_values
                {
                    builder_tracked_vals.set(r.index());
                }
                let _ = builder
                    .add_standard_inst(module, links, lex_env, roots, f_cid, iid, inst, false);
            }
        }

        for &(f_cid, iid) in &get_lex_carriers {
            let Some(inst) = module.inst(iid) else {
                continue;
            };
            let (
                Some(r),
                Op::GetLexVar {
                    env, slot, kind, ..
                },
            ) = (inst.result, &inst.op)
            else {
                continue;
            };
            if ns_seeds.contains(&r) {
                continue;
            }
            if r.index() < num_values {
                builder_tracked_vals.set(r.index());
            }
            let eids = lex_env.env_ids_at(iid);
            builder.add_lex_get_eids(
                f_cid,
                *kind,
                *slot,
                matches!(env, EnvBase::Value(_)),
                r,
                eids,
            );
            if eids.is_empty()
                || unk_put_rec.contains(&(f_cid, *kind, *slot))
                || patch_rec.contains(&(f_cid, *slot))
                || eids.iter().any(|&eid| patch_lex.contains(&(eid, *slot)))
            {
                builder.seed(SlotKey::Value(r), May::open(OpenFlags::ESCAPED));
            }
        }

        for &(f_cid, iid) in &mod_load_carriers {
            let Some(inst) = module.inst(iid) else {
                continue;
            };
            let (Some(r), Op::LoadModuleVar { index, kind }) = (inst.result, &inst.op) else {
                continue;
            };
            if ns_seeds.contains(&r) {
                continue;
            }
            if r.index() < num_values {
                builder_tracked_vals.set(r.index());
            }
            builder.mark_derived_value(r);
            if kind.is_local() {
                let sr = ModuleSlotRef {
                    class_id: f_cid,
                    slot: *index,
                };
                builder.add_edge(SlotKey::Module(sr), SlotKey::Value(r));
                if !stored_mod.contains(&sr) {
                    builder.seed(SlotKey::Value(r), May::open(OpenFlags::NULLISH));
                }
            } else if let Some(ext) = links.external_load(f_cid, *index) {
                for &ns_cid in &ext.namespace_classes {
                    builder.seed(SlotKey::Value(r), May::singleton(ns_cid));
                }
                for &sr in &ext.slots {
                    builder.add_edge(SlotKey::Module(sr), SlotKey::Value(r));
                    if !stored_mod.contains(&sr) {
                        builder.seed(SlotKey::Value(r), May::open(OpenFlags::NULLISH));
                    }
                }
                if ext.unresolved_external
                    || !ext.external_imports.is_empty()
                    || (ext.namespace_classes.is_empty() && ext.slots.is_empty())
                    || (!ext.namespace_classes.is_empty() && !ext.slots.is_empty())
                {
                    builder.seed(SlotKey::Value(r), May::open(OpenFlags::ESCAPED));
                }
            } else {
                builder.seed(SlotKey::Value(r), May::open(OpenFlags::ESCAPED));
            }
        }

        let mut ns_prop_load_objs: Vec<ValueId> = Vec::new();
        let mut ns_prop_loads_by_obj: DetHashMap<ValueId, Vec<NsPropLoad>> = DetHashMap::default();
        for load in raw_prop_loads {
            if ns_seeds.contains(&load.res) {
                continue;
            }
            let po = peeled.get(load.object);
            if po.index() < num_values && possible_ns_vals.contains(po.index()) {
                builder.seed(SlotKey::Value(load.res), May::empty());
                if load.res.index() < num_values {
                    builder_tracked_vals.set(load.res.index());
                }
                let loads = ns_prop_loads_by_obj.entry(po).or_default();
                if loads.is_empty() {
                    ns_prop_load_objs.push(po);
                }
                loads.push(NsPropLoad {
                    prop: load.prop,
                    res: load.res,
                });
            }
        }
        for &po in &ns_prop_load_objs {
            if (po.index() >= num_values || !builder_tracked_vals.contains(po.index()))
                && let Some(loads) = ns_prop_loads_by_obj.get(&po)
            {
                for &load in loads {
                    builder.seed(SlotKey::Value(load.res), May::open(OpenFlags::ESCAPED));
                }
            }
        }
        const NS_FALLBACK_SWEEP_SLOT: SlotKey = SlotKey::Custom(0);
        if !ns_prop_load_objs.is_empty() {
            builder.mark_derived_slot(NS_FALLBACK_SWEEP_SLOT);
        }

        let domain: MayDomain<ClassId> = MayDomain::closed_world(2)
            .with_nullish_flags(OpenFlags::NULLISH)
            .with_unstored_flags(OpenFlags::NULLISH)
            .with_ungrounded_flags(OpenFlags::NULLISH)
            .with_external_flags(OpenFlags::ESCAPED);
        let flow = builder.solve_with_hook(module, roots, &domain, |key, runtime| {
            if key == NS_FALLBACK_SWEEP_SLOT {
                for &po in &ns_prop_load_objs {
                    if runtime.get(SlotKey::Value(po)).is_bottom()
                        && let Some(loads) = ns_prop_loads_by_obj.get(&po)
                    {
                        for &load in loads {
                            let _ = runtime.join_into(
                                SlotKey::Value(load.res),
                                &May::open(OpenFlags::ESCAPED),
                            );
                        }
                    }
                }
                return;
            }
            let SlotKey::Value(po) = key else {
                return;
            };
            let Some(loads) = ns_prop_loads_by_obj.get(&po) else {
                return;
            };
            let outer_f = runtime.get(key).clone();
            let outer_uncertain = outer_f.exact_copied().is_none();
            for &load in loads {
                let dst = SlotKey::Value(load.res);
                if outer_f.has_escaped()
                    || outer_f.has_external()
                    || outer_f.has_overflow()
                    || outer_f.known.is_empty()
                {
                    let _ = runtime.join_into(dst, &May::open(OpenFlags::ESCAPED));
                }
                if outer_f.has_overflow() {
                    continue;
                }
                for &outer_ns in outer_f.known.as_slice() {
                    let subs = links
                        .namespace_submodules(outer_ns)
                        .and_then(|m| m.get(&load.prop))
                        .filter(|s| !s.is_empty());
                    let slots = links
                        .namespace_exports(outer_ns)
                        .and_then(|m| m.get(&load.prop))
                        .filter(|s| !s.is_empty());
                    let has_export = slots.is_some();
                    if let Some(sub_list) = subs {
                        let ambig = outer_uncertain
                            || sub_list.len() > 1
                            || links.has_unresolved_star(outer_ns)
                            || has_export;
                        for &inner_ns in sub_list {
                            let _ = runtime.join_into(dst, &May::singleton(inner_ns));
                        }
                        if ambig {
                            let _ = runtime.join_into(dst, &May::open(OpenFlags::ESCAPED));
                        }
                    }
                    if let Some(slot_list) = slots {
                        for &sr in slot_list {
                            let _ = runtime.add_edge(SlotKey::Module(sr), dst);
                            if !stored_mod.contains(&sr) {
                                let _ = runtime.join_into(dst, &May::open(OpenFlags::NULLISH));
                            }
                        }
                        if outer_uncertain || links.has_unresolved_star(outer_ns) {
                            let _ = runtime.join_into(dst, &May::open(OpenFlags::ESCAPED));
                        }
                    }
                    if subs.is_none() && slots.is_none() {
                        let _ = runtime.join_into(dst, &May::open(OpenFlags::ESCAPED));
                    }
                }
            }
        });

        let mut open_records: HashSet<ClassId> =
            flow.collect_items_reaching_overflow().into_iter().collect();
        let mut val_ns: DetHashMap<ValueId, May<ClassId>> = DetHashMap::default();
        let mut has_any_internal = false;
        for (slot_key, fact) in flow.iter_slots() {
            if ns_fact_has_conflict(fact) {
                for &cid in fact.known.as_slice() {
                    open_records.insert(cid);
                }
            }
            if let SlotKey::Value(v) = slot_key
                && (fact.has_any_candidate() || fact.has_external())
            {
                if fact.has_any_candidate() {
                    has_any_internal = true;
                }
                val_ns.insert(v, fact.clone());
            }
        }

        let mut ns_stored_in_slot: DetHashMap<ModuleSlotRef, Vec<ClassId>> = DetHashMap::default();
        if has_any_internal {
            for (fi, fd) in module.functions.iter().enumerate() {
                let fid = FuncId::new(fi as u32);
                if Some(fid) == skip_func
                    || (skip_harness && fd.role == FuncRole::SyntheticHarness)
                    || fd.blocks.is_empty()
                {
                    continue;
                }
                let f_cid = links.func_class(fid).unwrap_or(fd.class_id);
                for &b in &fd.blocks {
                    let Some(bb) = module.block(b) else { continue };
                    for &iid in &bb.insts {
                        let Some(inst) = module.inst(iid) else {
                            continue;
                        };
                        inst.op.for_each_operand(|ov| {
                            let pov = peeled.get(ov);
                            let Some(fact) = val_ns
                                .get(&ov)
                                .or_else(|| val_ns.get(&pov))
                                .filter(|f| f.has_any_candidate())
                            else {
                                return;
                            };
                            for &ns_cid in fact.known.as_slice() {
                                if open_records.contains(&ns_cid) {
                                    continue;
                                }
                                let safe = match &inst.op {
                                    Op::Mov { .. }
                                    | Op::CheckCast { .. }
                                    | Op::ThrowUndefinedIfHole { .. }
                                    | Op::ThrowUndefinedIfHoleWithName { .. }
                                    | Op::ThrowIfNotObject { .. }
                                    | Op::Compare { .. }
                                    | Op::UnaryOp { .. }
                                    | Op::BinaryOp { .. }
                                    | Op::TestProp { .. }
                                    | Op::CondBranch { .. }
                                    | Op::Branch { .. }
                                    | Op::Switch(_) => true,
                                    Op::Phi { .. } => {
                                        inst.result.and_then(|r| val_ns.get(&r)).is_some_and(|rf| {
                                            ns_fact_is_clean_single_internal(rf, ns_cid)
                                        })
                                    }
                                    Op::PutLexVar {
                                        slot, value, kind, ..
                                    } if *value == ov && *kind != LexEnvKind::Patch => {
                                        let eids = lex_env.env_ids_at(iid);
                                        let sk = (f_cid, *kind, *slot);
                                        !eids.is_empty()
                                            && !unk_put_rec.contains(&sk)
                                            && !patch_rec.contains(&(f_cid, *slot))
                                            && eids.iter().all(|&eid| {
                                                !patch_lex.contains(&(eid, *slot))
                                                    && flow
                                                        .get(SlotKey::Env {
                                                            env_id: eid,
                                                            slot: *slot,
                                                        })
                                                        .is_some_and(|lf| {
                                                            ns_fact_is_clean_single_internal(
                                                                lf, ns_cid,
                                                            )
                                                        })
                                            })
                                    }
                                    Op::StoreModuleVar { index, value } if *value == ov => {
                                        let sr = ModuleSlotRef {
                                            class_id: f_cid,
                                            slot: *index,
                                        };
                                        let ok = links.has_multi_record_esm()
                                            && !links.is_module_slot_dynamically_imported(sr)
                                            && flow.get(SlotKey::Module(sr)).is_some_and(|mf| {
                                                ns_fact_is_clean_single_internal(mf, ns_cid)
                                            });
                                        if ok {
                                            let list = ns_stored_in_slot.entry(sr).or_default();
                                            if !list.contains(&ns_cid) {
                                                list.push(ns_cid);
                                            }
                                        }
                                        ok
                                    }
                                    Op::LoadProp { object, name } if *object == ov => !matches!(
                                        module.sym.resolve(*name),
                                        Some("__proto__" | "constructor")
                                    ),
                                    Op::LoadPropDyn { object, key }
                                        if *object == ov && *key != ov =>
                                    {
                                        const_string_sym(module, peeled.mov(*key)).is_some_and(
                                            |ksym| {
                                                !matches!(
                                                    module.sym.resolve(ksym),
                                                    Some("__proto__" | "constructor")
                                                )
                                            },
                                        )
                                    }
                                    _ => false,
                                };
                                if !safe {
                                    open_records.insert(ns_cid);
                                }
                            }
                        });
                    }
                }
            }
        }

        let mut open_namespace_slots: HashSet<ModuleSlotRef> = HashSet::new();
        if !open_records.is_empty() {
            let mut open_stack: Vec<ClassId> = open_records.iter().copied().collect();
            open_stack.sort_unstable_by_key(|c| c.raw());
            while let Some(cur_ns) = open_stack.pop() {
                if let Some(subs) = links.namespace_submodules(cur_ns) {
                    for sub_list in subs.values() {
                        for &sub_cid in sub_list {
                            if open_records.insert(sub_cid) {
                                open_stack.push(sub_cid);
                            }
                        }
                    }
                }
                if let Some(exps) = links.namespace_exports(cur_ns) {
                    for slot_list in exps.values() {
                        for &sr in slot_list {
                            if open_namespace_slots.insert(sr)
                                && let Some(stored_ns) = ns_stored_in_slot.get(&sr)
                            {
                                for &inner_ns in stored_ns {
                                    if open_records.insert(inner_ns) {
                                        open_stack.push(inner_ns);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        Self {
            val_ns,
            open_namespace_slots,
        }
    }

    #[must_use]
    #[inline]
    pub(crate) fn is_open_exported_slot(&self, slot: ModuleSlotRef) -> bool {
        self.open_namespace_slots.contains(&slot)
    }

    #[must_use]
    pub(crate) fn clone_open_namespace_slots(&self) -> HashSet<ModuleSlotRef> {
        self.open_namespace_slots.clone()
    }

    #[must_use]
    #[inline]
    pub(crate) fn is_external_ns_object(&self, peeled: &PeeledVals, object: ValueId) -> bool {
        if self.val_ns.is_empty() {
            return false;
        }
        let po = peeled.get(object);
        self.val_ns
            .get(&object)
            .or_else(|| self.val_ns.get(&po))
            .is_some_and(|f| f.has_external() && !f.has_any_candidate())
    }

    #[must_use]
    pub(crate) fn resolve_export_lookup<'a>(
        &self,
        peeled: &PeeledVals,
        module: &Module,
        links: &'a ModuleLinkTable,
        op: &Op,
    ) -> Option<NsExportLookup<'a>> {
        if self.val_ns.is_empty() {
            return None;
        }
        let (object, prop_sym) = match op {
            Op::LoadProp { object, name } => (*object, *name),
            Op::LoadPropDyn { object, key } => {
                (*object, const_string_sym(module, peeled.mov(*key))?)
            }
            _ => return None,
        };
        let po = peeled.get(object);
        let fact = self.val_ns.get(&object).or_else(|| self.val_ns.get(&po))?;
        if fact.has_overflow() {
            return Some(NsExportLookup {
                slots: NsExportSlots::Borrowed(&[]),
                ext_unresolved: true,
            });
        }
        let ns_unk = fact.has_escaped() || fact.has_nullish() || fact.has_external();
        match fact.known.as_slice() {
            [ns_cid] => {
                let ns_cid = *ns_cid;
                let slots: &[ModuleSlotRef] = links
                    .namespace_exports(ns_cid)
                    .and_then(|m| m.get(&prop_sym))
                    .map_or(&[], Vec::as_slice);
                let has_sub_ns = links
                    .namespace_submodules(ns_cid)
                    .is_some_and(|m| m.contains_key(&prop_sym));
                let star_ambig = links.has_unresolved_star(ns_cid)
                    && !slots.iter().any(|sr| sr.class_id == ns_cid);
                Some(NsExportLookup {
                    slots: NsExportSlots::Borrowed(slots),
                    ext_unresolved: ns_unk || has_sub_ns || star_ambig || slots.is_empty(),
                })
            }
            [c0, c1] => {
                let mut combined: Vec<ModuleSlotRef> = Vec::new();
                let mut any_missing = false;
                for ns_cid in [*c0, *c1] {
                    let s = links
                        .namespace_exports(ns_cid)
                        .and_then(|m| m.get(&prop_sym))
                        .map_or(&[][..], Vec::as_slice);
                    if s.is_empty()
                        || links
                            .namespace_submodules(ns_cid)
                            .is_some_and(|m| m.contains_key(&prop_sym))
                        || (links.has_unresolved_star(ns_cid)
                            && !s.iter().any(|sr| sr.class_id == ns_cid))
                    {
                        any_missing = true;
                    }
                    for &sr in s {
                        if !combined.contains(&sr) {
                            combined.push(sr);
                        }
                    }
                }
                Some(NsExportLookup {
                    slots: NsExportSlots::Combined(combined),
                    ext_unresolved: ns_unk || any_missing,
                })
            }
            _ => None,
        }
    }
}

const MAX_CALLABLE_TARGETS: usize = 16;

#[inline]
fn is_definitely_non_class_return_val(peeled: &PeeledVals, module: &Module, rv: ValueId) -> bool {
    if is_confirmed_non_class_ctor(peeled, module, rv) {
        return true;
    }
    let pv = peeled.get(rv);
    let Some(ValueDef::Inst(iid)) = module.value(pv).map(|v| v.def) else {
        return false;
    };
    matches!(
        module.inst(iid).map(|i| &i.op),
        Some(
            Op::LoadConst(_)
                | Op::Compare { .. }
                | Op::UnaryOp { .. }
                | Op::BinaryOp { .. }
                | Op::TestProp { .. }
        )
    )
}

#[inline]
fn can_return_cls_candidate(peeled: &PeeledVals, module: &Module, fid: FuncId) -> bool {
    if !is_sync_body_func(module, fid) {
        return false;
    }
    let Some(fd) = module.func(fid) else {
        return false;
    };
    for &b in &fd.blocks {
        let Some(bb) = module.block(b) else { continue };
        for &iid in &bb.insts {
            if let Some(Op::Return { value: Some(rv) }) = module.inst(iid).map(|i| &i.op)
                && !is_definitely_non_class_return_val(peeled, module, *rv)
            {
                return true;
            }
        }
    }
    false
}

#[inline]
fn is_sync_body_func(module: &Module, fid: FuncId) -> bool {
    module.func(fid).is_some_and(|fd| {
        !fd.is_external
            && !fd.blocks.is_empty()
            && !matches!(
                fd.kind,
                FunctionKind::Generator
                    | FunctionKind::Async
                    | FunctionKind::AsyncGenerator
                    | FunctionKind::AsyncArrow
            )
    })
}

#[inline]
fn ctor_may_return_non_self(peeled: &PeeledVals, module: &Module, ctor_fid: FuncId) -> bool {
    let Some(fd) = module.func(ctor_fid) else {
        return false;
    };
    let this_param = match erek_analysis::dataflow::param_binding(module, ctor_fid) {
        erek_analysis::dataflow::ParamBinding::Precise {
            this_slot: Some(ts),
            ..
        } => fd.params.get(ts).copied(),
        _ => None,
    };
    for &b in &fd.blocks {
        let Some(bb) = module.block(b) else { continue };
        for &iid in &bb.insts {
            let Some(Op::Return { value: Some(rv) }) = module.inst(iid).map(|i| &i.op) else {
                continue;
            };
            if peeled.is_nullish(module, *rv) {
                continue;
            }
            let prv = peeled.get(*rv);
            if Some(prv) == this_param || Some(*rv) == this_param {
                continue;
            }
            match module.value(prv).map(|v| v.def) {
                Some(ValueDef::Inst(riid)) => {
                    if !matches!(
                        module.inst(riid).map(|i| &i.op),
                        Some(Op::Call {
                            kind: CallKind::Super
                                | CallKind::SuperSpread
                                | CallKind::SuperForwardAllArgs
                                | CallKind::SuperArrow,
                            ..
                        })
                    ) {
                        return true;
                    }
                }
                Some(ValueDef::Param(_) | ValueDef::Const(_) | ValueDef::ExceptionParam(_)) => {
                    return true;
                }
                None => {}
            }
        }
    }
    false
}

#[must_use]
pub(crate) fn compute_non_self_return_class_sites(
    peeled: &PeeledVals,
    module: &Module,
    class_sites_ordered: &[super::hierarchy::OrderedClassSite],
    class_super_site: &HashMap<InstId, InstId>,
    precomputed: Option<&BitSet>,
) -> HashSet<InstId> {
    let num_funcs = module.functions.len();
    let mut out = HashSet::new();
    for site in class_sites_ordered {
        let is_non_self = match precomputed {
            Some(bits) => site.ctor.index() < num_funcs && bits.contains(site.ctor.index()),
            None => ctor_may_return_non_self(peeled, module, site.ctor),
        };
        if is_non_self {
            out.insert(site.cls_site);
        }
    }
    if !out.is_empty() && !class_super_site.is_empty() {
        let sub_sites = super::hierarchy::build_class_sub_sites(class_super_site);
        let mut stack: Vec<InstId> = out.iter().copied().collect();
        stack.sort_unstable_by_key(|id| id.raw());
        while let Some(cur) = stack.pop() {
            if let Some(subs) = sub_sites.get(&cur) {
                for &sub in subs {
                    if out.insert(sub) {
                        stack.push(sub);
                    }
                }
            }
        }
    }
    out
}

#[derive(Clone, Copy)]
struct CarrierEnv<'a> {
    peeled: &'a PeeledVals,
    module: &'a Module,
    links: &'a ModuleLinkTable,
    lex_env: &'a StaticLexEnvIndex,
    ns_carriers: &'a NamespaceCarrierIndex,
}

#[derive(Clone)]
struct FuncSeed {
    val: ValueId,
    fact: May<FuncId>,
}

#[derive(Clone, Copy)]
struct CtorSeed {
    val: ValueId,
    ctor: FuncId,
}

fn solve_func_carrier_flow(
    env: CarrierEnv<'_>,
    seeds: &[FuncSeed],
    carriers: &[(ClassId, InstId)],
    has_dyn_glob: bool,
) -> SlotFlow<May<FuncId>> {
    let mut builder: SlotFlowBuilder<May<FuncId>> = SlotFlowBuilder::new();
    let mut has_cand = false;
    for seed in seeds {
        if seed.fact.has_any_candidate() {
            has_cand = true;
        }
        builder.seed_base_value(seed.val, seed.fact.clone());
    }
    if !has_cand {
        return SlotFlow::default();
    }
    builder.set_has_dynamic_global_store(has_dyn_glob);
    let roots = env.peeled.guard_roots();
    for &(cid, iid) in carriers {
        let Some(inst) = env.module.inst(iid) else {
            continue;
        };
        if builder.add_standard_inst(
            env.module,
            env.links,
            env.lex_env,
            roots,
            cid,
            iid,
            inst,
            true,
        ) {
            continue;
        }
        if matches!(inst.op, Op::LoadProp { .. } | Op::LoadPropDyn { .. })
            && let Some(r) = inst.result
            && let Some(lu) = env
                .ns_carriers
                .resolve_export_lookup(env.peeled, env.module, env.links, &inst.op)
        {
            builder.add_export_slots_load(lu.slots.as_slice(), lu.ext_unresolved, r);
        }
    }
    let domain: MayDomain<FuncId> =
        MayDomain::closed_world(MAX_CALLABLE_TARGETS).with_ungrounded_flags(OpenFlags::ESCAPED);
    builder.solve(env.module, roots, &domain)
}

/// Resolved synchronous callable targets for an SSA value in [`CallableCarrierIndex`].
pub(crate) struct ResolvedCallable<'a> {
    pub(crate) funcs: &'a [FuncId],
    pub(crate) saturated: bool,
}

/// Module-wide synchronous callable carrier & escaped-function index (`O(|Module|)`).
pub(crate) struct CallableCarrierIndex {
    val_fns: SlotFlow<May<FuncId>>,
    val_ret_fns: SlotFlow<May<FuncId>>,
    val_new_fns: SlotFlow<May<FuncId>>,
    pub(crate) ctor_may_ret_non_self: BitSet,
    pub(crate) can_ret_cls_cand: BitSet,
    saturated_all_carrier_funcs: std::sync::Arc<[FuncId]>,
    saturated_non_accessor_carrier_funcs: std::sync::Arc<[FuncId]>,
    pub(crate) saturated_ret_carrier_funcs: Vec<FuncId>,
    pub(crate) custom_ret_cls_ctors: Vec<FuncId>,
    pub(crate) has_custom_return_ctor: bool,
    pub(crate) escaped_funcs: HashSet<FuncId>,
    pub(crate) all_funcs_escaped: bool,
}

impl CallableCarrierIndex {
    #[must_use]
    pub(crate) fn resolve_any_callable(
        &self,
        peeled: &PeeledVals,
        val: ValueId,
    ) -> Option<ResolvedCallable<'_>> {
        let f = self
            .val_fns
            .value_peeled(peeled.guard_roots(), val)
            .filter(|f| f.has_any_candidate())?;
        Some(ResolvedCallable {
            funcs: f.known.as_slice(),
            saturated: f.has_overflow(),
        })
    }

    #[must_use]
    #[inline]
    pub(crate) fn saturated_all_funcs_arc(&self) -> &std::sync::Arc<[FuncId]> {
        &self.saturated_all_carrier_funcs
    }

    #[must_use]
    #[inline]
    pub(crate) fn saturated_non_accessor_funcs_arc(&self) -> &std::sync::Arc<[FuncId]> {
        &self.saturated_non_accessor_carrier_funcs
    }

    #[must_use]
    pub(crate) fn resolve_for_kind(
        &self,
        peeled: &PeeledVals,
        callee: ValueId,
        kind: CallKind,
    ) -> Option<(&[FuncId], bool, bool)> {
        let flow =
            if self.has_custom_return_ctor && matches!(kind, CallKind::New | CallKind::NewSpread) {
                &self.val_new_fns
            } else {
                &self.val_ret_fns
            };
        let f = flow
            .value_peeled(peeled.guard_roots(), callee)
            .filter(|f| f.has_any_candidate())?;
        Some((f.known.as_slice(), f.has_overflow(), f.has_escaped()))
    }

    #[must_use]
    pub(crate) fn build(
        peeled: &PeeledVals,
        module: &Module,
        links: &ModuleLinkTable,
        lex_env: &StaticLexEnvIndex,
        ns_carriers: &NamespaceCarrierIndex,
        skip_func: Option<FuncId>,
        skip_harness: bool,
    ) -> Self {
        let num_funcs = module.functions.len();
        let mut ctor_may_ret_non_self = BitSet::new(num_funcs);
        let mut can_ret_cls_cand = BitSet::new(num_funcs);
        for fi in 0..num_funcs {
            let fid = FuncId::new(fi as u32);
            if can_return_cls_candidate(peeled, module, fid) {
                can_ret_cls_cand.set(fi);
            }
            if ctor_may_return_non_self(peeled, module, fid) {
                ctor_may_ret_non_self.set(fi);
            }
        }
        let is_cls_cand = |f: FuncId| -> bool {
            let idx = f.index();
            idx < num_funcs && can_ret_cls_cand.contains(idx)
        };
        let is_non_self_ctor = |f: FuncId| -> bool {
            let idx = f.index();
            idx < num_funcs && ctor_may_ret_non_self.contains(idx)
        };

        let mut fn_seeds: Vec<FuncSeed> = Vec::new();
        let mut ret_seeds: Vec<FuncSeed> = Vec::new();
        let mut cls_ctor_seeds: Vec<CtorSeed> = Vec::new();
        let mut custom_ret_cls_ctors: Vec<FuncId> = Vec::new();
        let mut seen_custom_ret_ctors = BitSet::new(num_funcs);
        let mut has_custom_return_ctor = false;
        let mut carriers: Vec<(ClassId, InstId)> = Vec::new();
        let mut has_dyn_glob = false;

        for (vi, vdata) in module.values.iter().enumerate() {
            if let ValueDef::Const(cid) = vdata.def
                && let Some(ConstView::MethodRef { func, .. }) = module.consts.get(cid)
            {
                let vid = ValueId::new(vi as u32);
                let fact = if is_sync_body_func(module, func) {
                    May::singleton(func)
                } else {
                    May::open(OpenFlags::ESCAPED)
                };
                fn_seeds.push(FuncSeed { val: vid, fact });
                if is_cls_cand(func) {
                    ret_seeds.push(FuncSeed {
                        val: vid,
                        fact: May::singleton(func),
                    });
                }
            }
        }

        for (fi, fd) in module.functions.iter().enumerate() {
            let fid = FuncId::new(fi as u32);
            if Some(fid) == skip_func
                || (skip_harness && fd.role == FuncRole::SyntheticHarness)
                || fd.blocks.is_empty()
            {
                continue;
            }
            let f_cid = links.func_class(fid).unwrap_or(fd.class_id);
            for &b in &fd.blocks {
                let Some(bb) = module.block(b) else { continue };
                for &iid in &bb.insts {
                    let Some(inst) = module.inst(iid) else {
                        continue;
                    };
                    match &inst.op {
                        Op::DefineClass(cls) | Op::DefineSendableClass(cls) => {
                            if is_non_self_ctor(cls.ctor) {
                                has_custom_return_ctor = true;
                                let cidx = cls.ctor.index();
                                if cidx < num_funcs
                                    && !seen_custom_ret_ctors.contains(cidx)
                                    && is_cls_cand(cls.ctor)
                                {
                                    seen_custom_ret_ctors.set(cidx);
                                    custom_ret_cls_ctors.push(cls.ctor);
                                }
                            }
                            if let Some(r) = inst.result {
                                cls_ctor_seeds.push(CtorSeed {
                                    val: r,
                                    ctor: cls.ctor,
                                });
                            }
                        }
                        Op::DefineFunc { body, .. } => {
                            if let Some(r) = inst.result {
                                let fact = if is_sync_body_func(module, *body) {
                                    May::singleton(*body)
                                } else {
                                    May::open(OpenFlags::ESCAPED)
                                };
                                fn_seeds.push(FuncSeed { val: r, fact });
                                if is_cls_cand(*body) {
                                    ret_seeds.push(FuncSeed {
                                        val: r,
                                        fact: May::singleton(*body),
                                    });
                                }
                            }
                        }
                        Op::AllocClosure { func } => {
                            if let Some(r) = inst.result {
                                let fact = if let Some(bf) =
                                    peel_callable_func(module, peeled.get(*func))
                                    && is_sync_body_func(module, bf)
                                {
                                    if is_cls_cand(bf) {
                                        ret_seeds.push(FuncSeed {
                                            val: r,
                                            fact: May::singleton(bf),
                                        });
                                    }
                                    May::singleton(bf)
                                } else {
                                    May::open(OpenFlags::ESCAPED)
                                };
                                fn_seeds.push(FuncSeed { val: r, fact });
                            }
                        }
                        Op::LoadProp { .. } | Op::LoadPropDyn { .. } => {
                            if inst.result.is_some()
                                && ns_carriers
                                    .resolve_export_lookup(peeled, module, links, &inst.op)
                                    .is_some()
                            {
                                carriers.push((f_cid, iid));
                            }
                        }
                        Op::Mov { .. }
                        | Op::CheckCast { .. }
                        | Op::ThrowUndefinedIfHole { .. }
                        | Op::ThrowUndefinedIfHoleWithName { .. }
                        | Op::LoadModuleVar { .. }
                        | Op::TryGetGlobal { .. } => {
                            if inst.result.is_some() {
                                carriers.push((f_cid, iid));
                            }
                        }
                        Op::Phi { entries } if !entries.is_empty() && inst.result.is_some() => {
                            carriers.push((f_cid, iid));
                        }
                        Op::PutLexVar { kind, .. } if *kind != LexEnvKind::Patch => {
                            carriers.push((f_cid, iid));
                        }
                        Op::GetLexVar { kind, .. }
                            if *kind != LexEnvKind::Patch && inst.result.is_some() =>
                        {
                            carriers.push((f_cid, iid));
                        }
                        Op::StoreModuleVar { .. }
                        | Op::StoreGlobal { .. }
                        | Op::StoreGlobalRecord { .. }
                        | Op::TryStoreGlobal { .. } => {
                            carriers.push((f_cid, iid));
                        }
                        Op::StorePropDyn { object, key, .. }
                        | Op::StoreOwnPropDyn { object, key, .. }
                            if super::view_methods::is_global_obj_val(
                                module,
                                peeled.mov(*object),
                            ) && const_string_sym(module, peeled.mov(*key)).is_none() =>
                        {
                            has_dyn_glob = true;
                        }
                        _ => {}
                    }
                }
            }
        }

        let env = CarrierEnv {
            peeled,
            module,
            links,
            lex_env,
            ns_carriers,
        };
        let val_fns = solve_func_carrier_flow(env, &fn_seeds, &carriers, has_dyn_glob);
        let mut saturated_all_funcs: BTreeSet<FuncId> = val_fns
            .collect_items_reaching_overflow()
            .into_iter()
            .collect();

        let saturated_all_vec: Vec<FuncId> = saturated_all_funcs.iter().copied().collect();
        let saturated_non_acc_vec: Vec<FuncId> = saturated_all_vec
            .iter()
            .copied()
            .filter(|&f| {
                !matches!(
                    module.func(f).map(|fd| fd.kind),
                    Some(FunctionKind::Getter | FunctionKind::Setter)
                )
            })
            .collect();
        let saturated_all_carrier_funcs: std::sync::Arc<[FuncId]> =
            std::sync::Arc::from(saturated_all_vec);
        let saturated_non_accessor_carrier_funcs: std::sync::Arc<[FuncId]> =
            std::sync::Arc::from(saturated_non_acc_vec);

        let val_ret_fns = solve_func_carrier_flow(env, &ret_seeds, &carriers, has_dyn_glob);
        let mut saturated_ret_set: BTreeSet<FuncId> = val_ret_fns
            .collect_items_reaching_overflow()
            .into_iter()
            .collect();

        let val_new_fns = if has_custom_return_ctor {
            let mut new_seeds = ret_seeds;
            for cs in cls_ctor_seeds {
                let fact = if is_non_self_ctor(cs.ctor) && is_cls_cand(cs.ctor) {
                    May::singleton(cs.ctor)
                } else {
                    May::open(OpenFlags::ESCAPED)
                };
                new_seeds.push(FuncSeed { val: cs.val, fact });
            }
            let flow = solve_func_carrier_flow(env, &new_seeds, &carriers, has_dyn_glob);
            saturated_ret_set.extend(flow.collect_items_reaching_overflow());
            flow
        } else {
            SlotFlow::default()
        };

        saturated_all_funcs.extend(saturated_ret_set.iter().copied());
        let saturated_ret_carrier_funcs: Vec<FuncId> = saturated_ret_set.into_iter().collect();

        let escaped = collect_escaped_funcs(
            peeled,
            module,
            lex_env,
            &val_fns,
            saturated_all_funcs.into_iter().collect(),
            skip_func,
            skip_harness,
        );
        Self {
            val_fns,
            val_ret_fns,
            val_new_fns,
            ctor_may_ret_non_self,
            can_ret_cls_cand,
            saturated_all_carrier_funcs,
            saturated_non_accessor_carrier_funcs,
            saturated_ret_carrier_funcs,
            custom_ret_cls_ctors,
            has_custom_return_ctor,
            escaped_funcs: escaped.funcs,
            all_funcs_escaped: escaped.all_escaped,
        }
    }
}

struct EscapedFuncs {
    funcs: HashSet<FuncId>,
    all_escaped: bool,
}

fn collect_escaped_funcs(
    peeled: &PeeledVals,
    module: &Module,
    lex_env: &StaticLexEnvIndex,
    val_fns: &SlotFlow<May<FuncId>>,
    mut escaped: HashSet<FuncId>,
    skip_func: Option<FuncId>,
    skip_harness: bool,
) -> EscapedFuncs {
    let mut all_funcs_escaped = false;
    let roots = peeled.guard_roots();
    for rec in &module.module_records {
        if let Some(ef) = rec.entry_func {
            escaped.insert(ef);
        }
    }
    let const_methods = erek_ir::consts::ConstMethodIndex::build(&module.consts);
    let mut visited_consts = BitSet::new(module.consts.len());
    let mut expand_const_methods = |cid: ConstId, escaped: &mut HashSet<FuncId>| {
        let cidx = cid.index();
        if !visited_consts.contains(cidx) {
            visited_consts.set(cidx);
            for &mf in const_methods.get(cid) {
                escaped.insert(mf);
            }
        }
    };
    for (fi, fd) in module.functions.iter().enumerate() {
        let fid = FuncId::new(fi as u32);
        if Some(fid) == skip_func
            || (skip_harness && fd.role == FuncRole::SyntheticHarness)
            || fd.blocks.is_empty()
        {
            continue;
        }
        if fd.role == FuncRole::ModuleInit {
            escaped.insert(fid);
        }
        for &b in &fd.blocks {
            let Some(bb) = module.block(b) else { continue };
            for &iid in &bb.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                if let Op::DefineClass(cls) | Op::DefineSendableClass(cls) = &inst.op {
                    escaped.insert(cls.ctor);
                }
                inst.op.for_each_const_id(|cid| {
                    expand_const_methods(cid, &mut escaped);
                });
                inst.op.for_each_operand(|ov| {
                    if let Some(ValueDef::Const(cid)) = module.value(ov).map(|v| v.def)
                        && module.consts.is_composite(cid)
                    {
                        expand_const_methods(cid, &mut escaped);
                    }
                    let Some(fact) = val_fns
                        .value_peeled(roots, ov)
                        .filter(|f| f.has_any_candidate())
                    else {
                        return;
                    };
                    let safe = match &inst.op {
                        Op::Mov { .. }
                        | Op::CheckCast { .. }
                        | Op::Phi { .. }
                        | Op::ThrowUndefinedIfHole { .. }
                        | Op::ThrowUndefinedIfHoleWithName { .. }
                        | Op::Compare { .. }
                        | Op::UnaryOp { .. }
                        | Op::CondBranch { .. }
                        | Op::Branch { .. }
                        | Op::Switch(_) => true,
                        Op::PutLexVar { kind, .. } => {
                            *kind != LexEnvKind::Patch && !lex_env.env_ids_at(iid).is_empty()
                        }
                        Op::Call {
                            callee,
                            this,
                            args,
                            kind:
                                CallKind::Direct
                                | CallKind::Dynamic
                                | CallKind::New
                                | CallKind::NewSpread,
                        } => *callee == ov && this.is_none_or(|t| t != ov) && !args.contains(&ov),
                        _ => false,
                    };
                    if !safe {
                        for &f in fact.known.as_slice() {
                            escaped.insert(f);
                        }
                        if fact.has_overflow() {
                            all_funcs_escaped = true;
                        }
                    }
                });
            }
        }
    }
    EscapedFuncs {
        funcs: escaped,
        all_escaped: all_funcs_escaped,
    }
}

pub(crate) const MAX_RETURN_CLS_SITES: usize = 32;

/// Extracted `DefineClass` / `DefineSendableClass` reachability tables from a [`SlotFlow`].
#[derive(Default)]
pub(crate) struct SolvedClassCarriers {
    pub(crate) val_cls: HashMap<ValueId, Vec<InstId>>,
    pub(crate) saturated_val_cls: HashSet<ValueId>,
    pub(crate) may_unknown_cls: HashSet<ValueId>,
    pub(crate) overflow_cls_sites: Vec<InstId>,
}

impl SolvedClassCarriers {
    #[must_use]
    pub(crate) fn from_flow(flow: &SlotFlow<May<InstId>>) -> Self {
        let mut val_cls: HashMap<ValueId, Vec<InstId>> = HashMap::new();
        let mut saturated_val_cls: HashSet<ValueId> = HashSet::new();
        let mut may_unknown_cls: HashSet<ValueId> = HashSet::new();
        for (v, fact) in flow.iter_values() {
            if !fact.known.is_empty() {
                val_cls.insert(v, fact.known.as_slice().to_vec());
            }
            if fact.has_overflow() {
                saturated_val_cls.insert(v);
            }
            if fact.has_escaped() {
                may_unknown_cls.insert(v);
            }
        }
        let overflow_cls_sites = flow.collect_items_reaching_overflow();
        Self {
            val_cls,
            saturated_val_cls,
            may_unknown_cls,
            overflow_cls_sites,
        }
    }
}

struct CallReturnNode {
    call_res: ValueId,
    callees: Vec<FuncId>,
    callee_uncertain: bool,
    watches_overflow_pool: bool,
}

/// Event-driven bipartite `FuncId` return-hub propagating class carriers across
/// `Op::Return` -> `Op::Call` via [`SlotFlowBuilder::solve_with_hook`].
pub(crate) struct CallReturnClassHub {
    call_nodes: Vec<CallReturnNode>,
    target_fns: Vec<FuncId>,
    watch_callee_vals: Vec<ValueId>,
    watch_slot_to_calls: Vec<Vec<u32>>,
    ctor_may_ret_non_self: BitSet,
    can_ret_cls_cand: BitSet,
    num_funcs: usize,
    custom_ret_cls_ctors: Vec<FuncId>,
    has_custom_ret_cls_ctors: bool,
    all_custom_ctors_in_overflow_pool: bool,
    overflow_pool_fns: DetHashSet<FuncId>,
    overflow_watched_calls: Vec<u32>,
    overflow_pool_has_cls_return: bool,
}

impl CallReturnClassHub {
    #[must_use]
    pub(crate) fn build(
        peeled: &PeeledVals,
        module: &Module,
        callable_carriers: &CallableCarrierIndex,
        is_excluded_call: &dyn Fn(InstId) -> bool,
        skip_func: Option<FuncId>,
        skip_harness: bool,
    ) -> Self {
        let mut target_fn_set: BTreeSet<FuncId> = BTreeSet::new();
        let mut overflow_pool_fns: DetHashSet<FuncId> = DetHashSet::default();
        for &f in &callable_carriers.saturated_ret_carrier_funcs {
            overflow_pool_fns.insert(f);
            target_fn_set.insert(f);
        }
        for &f in &callable_carriers.custom_ret_cls_ctors {
            target_fn_set.insert(f);
        }

        let mut call_nodes: Vec<CallReturnNode> = Vec::new();
        let mut overflow_watched_calls: Vec<u32> = Vec::new();
        let mut watch_callee_vals: Vec<ValueId> = Vec::new();
        let mut watch_slot_to_calls: Vec<Vec<u32>> = Vec::new();
        let mut watch_callee_lookup: DetHashMap<ValueId, u32> = DetHashMap::default();

        let mut add_new_callee_watch = |callee: ValueId, cidx: u32| {
            let pcal = peeled.get(callee);
            let widx = if let Some(&existing) = watch_callee_lookup.get(&pcal) {
                existing
            } else {
                let Ok(id) = u32::try_from(watch_callee_vals.len()) else {
                    return;
                };
                watch_callee_vals.push(pcal);
                watch_slot_to_calls.push(Vec::new());
                watch_callee_lookup.insert(pcal, id);
                id
            };
            let list = &mut watch_slot_to_calls[widx as usize];
            if list.last() != Some(&cidx) {
                list.push(cidx);
            }
        };

        for (fi, fd) in module.functions.iter().enumerate() {
            let fid = FuncId::new(fi as u32);
            if Some(fid) == skip_func
                || (skip_harness && fd.role == FuncRole::SyntheticHarness)
                || fd.blocks.is_empty()
            {
                continue;
            }
            for &b in &fd.blocks {
                let Some(bb) = module.block(b) else { continue };
                for &iid in &bb.insts {
                    let Some(inst) = module.inst(iid) else {
                        continue;
                    };
                    let Some(call_res) = inst.result else {
                        continue;
                    };
                    if let Op::Call {
                        callee,
                        kind:
                            kind @ (CallKind::New
                            | CallKind::NewSpread
                            | CallKind::Direct
                            | CallKind::Dynamic),
                        ..
                    } = &inst.op
                        && !is_excluded_call(iid)
                    {
                        let is_new = matches!(kind, CallKind::New | CallKind::NewSpread);
                        let watch_new_cls = callable_carriers.has_custom_return_ctor
                            && is_new
                            && !is_confirmed_non_class_ctor(peeled, module, *callee);
                        let nullish_callee = watch_new_cls && peeled.is_nullish(module, *callee);
                        if let Some((fns, sat, unk)) =
                            callable_carriers.resolve_for_kind(peeled, *callee, *kind)
                            && (!fns.is_empty() || sat)
                            && let Ok(cidx) = u32::try_from(call_nodes.len())
                        {
                            let mut callees: Vec<FuncId> = Vec::with_capacity(fns.len());
                            for &f in fns {
                                if !callees.contains(&f) {
                                    callees.push(f);
                                    target_fn_set.insert(f);
                                }
                            }
                            if sat {
                                overflow_watched_calls.push(cidx);
                            }
                            call_nodes.push(CallReturnNode {
                                call_res,
                                callees,
                                callee_uncertain: sat || unk || nullish_callee,
                                watches_overflow_pool: sat,
                            });
                            if watch_new_cls {
                                add_new_callee_watch(*callee, cidx);
                            }
                        } else if watch_new_cls && let Ok(cidx) = u32::try_from(call_nodes.len()) {
                            call_nodes.push(CallReturnNode {
                                call_res,
                                callees: Vec::new(),
                                callee_uncertain: nullish_callee,
                                watches_overflow_pool: false,
                            });
                            add_new_callee_watch(*callee, cidx);
                        }
                    }
                }
            }
        }

        Self {
            call_nodes,
            target_fns: target_fn_set.into_iter().collect(),
            watch_callee_vals,
            watch_slot_to_calls,
            ctor_may_ret_non_self: callable_carriers.ctor_may_ret_non_self.clone(),
            can_ret_cls_cand: callable_carriers.can_ret_cls_cand.clone(),
            num_funcs: module.functions.len(),
            custom_ret_cls_ctors: callable_carriers.custom_ret_cls_ctors.clone(),
            has_custom_ret_cls_ctors: !callable_carriers.custom_ret_cls_ctors.is_empty(),
            all_custom_ctors_in_overflow_pool: false,
            overflow_pool_fns,
            overflow_watched_calls,
            overflow_pool_has_cls_return: false,
        }
    }

    #[must_use]
    pub(crate) fn solve_slot_flow(
        mut self,
        peeled: &PeeledVals,
        module: &Module,
        mut builder: SlotFlowBuilder<May<InstId>>,
    ) -> SlotFlow<May<InstId>> {
        let domain: MayDomain<InstId> =
            MayDomain::closed_world(MAX_RETURN_CLS_SITES).with_ungrounded_flags(OpenFlags::ESCAPED);
        let roots = peeled.guard_roots();
        if self.call_nodes.is_empty() {
            return builder.solve(module, roots, &domain);
        }

        for &tf in &self.target_fns {
            let tf_key = SlotKey::Custom(tf.raw());
            builder.mark_derived_slot(tf_key);
            let Some(tfd) = module.func(tf) else {
                builder.seed(tf_key, May::open(OpenFlags::ESCAPED));
                continue;
            };
            let mut has_empty_or_null = false;
            let mut saw_rv = false;
            for &b in &tfd.blocks {
                let Some(bb) = module.block(b) else { continue };
                for &iid in &bb.insts {
                    let Some(inst) = module.inst(iid) else {
                        continue;
                    };
                    if let Op::Return { value } = &inst.op {
                        match value {
                            None => has_empty_or_null = true,
                            Some(rv) if peeled.is_nullish(module, *rv) => has_empty_or_null = true,
                            Some(rv) => {
                                saw_rv = true;
                                builder.add_value_flow(*rv, tf_key);
                            }
                        }
                    }
                }
            }
            if has_empty_or_null || !saw_rv {
                builder.seed(tf_key, May::open(OpenFlags::ESCAPED));
            }
        }

        for node in &self.call_nodes {
            builder.mark_derived_value(node.call_res);
            if node.callee_uncertain {
                builder.seed(SlotKey::Value(node.call_res), May::open(OpenFlags::ESCAPED));
            }
            for &f in &node.callees {
                builder.add_edge(SlotKey::Custom(f.raw()), SlotKey::Value(node.call_res));
            }
        }

        let Ok(watch_base) = u32::try_from(self.num_funcs) else {
            return builder.solve(module, roots, &domain);
        };
        for (widx, &pcal) in self.watch_callee_vals.iter().enumerate() {
            if let Ok(wu) = u32::try_from(widx)
                && let Some(cid) = watch_base.checked_add(wu)
            {
                let w_key = SlotKey::Custom(cid);
                builder.mark_derived_slot(w_key);
                builder.add_value_flow(pcal, w_key);
            }
        }

        let sat_open_fact = May::open(OpenFlags::OVERFLOW | OpenFlags::ESCAPED);
        let esc_open_fact = May::open(OpenFlags::ESCAPED);

        builder.solve_with_hook(module, roots, &domain, |key, runtime| {
            let SlotKey::Custom(cid) = key else {
                return;
            };
            if cid < watch_base {
                let tf = FuncId::new(cid);
                if !self.overflow_pool_has_cls_return
                    && self.overflow_pool_fns.contains(&tf)
                    && runtime.get(key).has_any_candidate()
                {
                    self.overflow_pool_has_cls_return = true;
                    for &cidx in &self.overflow_watched_calls {
                        if let Some(node) = self.call_nodes.get(cidx as usize) {
                            let _ =
                                runtime.join_into(SlotKey::Value(node.call_res), &sat_open_fact);
                        }
                    }
                }
                return;
            }

            let widx = (cid - watch_base) as usize;
            let Some(cidxs) = self.watch_slot_to_calls.get(widx).cloned() else {
                return;
            };
            let fact = runtime.get(key).clone();
            let sat = fact.has_overflow();
            let unk = fact.has_escaped();
            let mut ctors: Vec<FuncId> = Vec::new();
            let mut non_custom_or_non_sync = false;
            for &cs in fact.known.as_slice() {
                if let Some(Op::DefineClass(cls) | Op::DefineSendableClass(cls)) =
                    module.inst(cs).map(|i| &i.op)
                {
                    let cidx = cls.ctor.index();
                    if cidx < self.num_funcs
                        && self.ctor_may_ret_non_self.contains(cidx)
                        && self.can_ret_cls_cand.contains(cidx)
                    {
                        if !ctors.contains(&cls.ctor) {
                            ctors.push(cls.ctor);
                        }
                    } else {
                        non_custom_or_non_sync = true;
                    }
                }
            }

            if sat && !self.all_custom_ctors_in_overflow_pool {
                self.all_custom_ctors_in_overflow_pool = true;
                let all_custom = std::mem::take(&mut self.custom_ret_cls_ctors);
                for f in all_custom {
                    if self.overflow_pool_fns.insert(f)
                        && !self.overflow_pool_has_cls_return
                        && runtime.get(SlotKey::Custom(f.raw())).has_any_candidate()
                    {
                        self.overflow_pool_has_cls_return = true;
                        for &oc in &self.overflow_watched_calls {
                            if let Some(node) = self.call_nodes.get(oc as usize) {
                                let _ = runtime
                                    .join_into(SlotKey::Value(node.call_res), &sat_open_fact);
                            }
                        }
                    }
                }
            }

            let mut newly_overflowed: Vec<FuncId> = Vec::new();
            for cidx in cidxs {
                let Some(node) = self.call_nodes.get_mut(cidx as usize) else {
                    continue;
                };
                let call_res = node.call_res;
                for &f in &ctors {
                    if !node.callees.contains(&f) {
                        if node.callees.len() < MAX_CALLABLE_TARGETS {
                            node.callees.push(f);
                            let _ = runtime
                                .add_edge(SlotKey::Custom(f.raw()), SlotKey::Value(call_res));
                        } else {
                            if !newly_overflowed.contains(&f) {
                                newly_overflowed.push(f);
                            }
                            if !node.watches_overflow_pool {
                                node.watches_overflow_pool = true;
                                self.overflow_watched_calls.push(cidx);
                                if self.overflow_pool_has_cls_return {
                                    let _ =
                                        runtime.join_into(SlotKey::Value(call_res), &sat_open_fact);
                                }
                            }
                            node.callee_uncertain = true;
                            let _ = runtime.join_into(SlotKey::Value(call_res), &esc_open_fact);
                        }
                    }
                }
                if sat && self.has_custom_ret_cls_ctors && !node.watches_overflow_pool {
                    node.watches_overflow_pool = true;
                    self.overflow_watched_calls.push(cidx);
                    if self.overflow_pool_has_cls_return {
                        let _ = runtime.join_into(SlotKey::Value(call_res), &sat_open_fact);
                    }
                }
                if unk || non_custom_or_non_sync || sat {
                    node.callee_uncertain = true;
                    let _ = runtime.join_into(SlotKey::Value(call_res), &esc_open_fact);
                }
            }

            for f in newly_overflowed {
                if self.overflow_pool_fns.insert(f)
                    && !self.overflow_pool_has_cls_return
                    && runtime.get(SlotKey::Custom(f.raw())).has_any_candidate()
                {
                    self.overflow_pool_has_cls_return = true;
                    for &oc in &self.overflow_watched_calls {
                        if let Some(node) = self.call_nodes.get(oc as usize) {
                            let _ =
                                runtime.join_into(SlotKey::Value(node.call_res), &sat_open_fact);
                        }
                    }
                }
            }
        })
    }
}

pub(crate) struct EscapedClsInputs<'a> {
    pub(crate) peeled: &'a PeeledVals,
    pub(crate) module: &'a Module,
    pub(crate) links: &'a ModuleLinkTable,
    pub(crate) lex_env: &'a StaticLexEnvIndex,
    pub(crate) ns_carriers: &'a NamespaceCarrierIndex,
    pub(crate) callable_carriers: &'a CallableCarrierIndex,
    pub(crate) val_cls: &'a HashMap<ValueId, Vec<InstId>>,
    pub(crate) saturated_val_cls: &'a HashSet<ValueId>,
    pub(crate) proto_may_cls: &'a DetHashMap<ValueId, ProtoMayFact>,
    pub(crate) safe_1arg_class_calls: &'a HashSet<InstId>,
    pub(crate) clean_tslib_2arg_calls: &'a BTreeMap<InstId, ValueId>,
    pub(crate) v2_bookkeeping_calls: &'a HashSet<InstId>,
    pub(crate) non_escaping_proto_calls: &'a HashSet<InstId>,
    pub(crate) v2_store_connects: &'a BTreeMap<InstId, super::arkui_v2::V2StoreConnectSpec>,
    pub(crate) skip_func: Option<FuncId>,
    pub(crate) skip_harness: bool,
}

#[must_use]
pub(crate) fn compute_escaped_cls_sites(inp: &EscapedClsInputs<'_>) -> EscapedClasses {
    let module = inp.module;
    let peeled = inp.peeled;
    let mut out = EscapedClasses::default();
    if inp.val_cls.is_empty() && inp.saturated_val_cls.is_empty() && inp.proto_may_cls.is_empty() {
        return out;
    }

    let mut obs_creation_written = false;
    let mut raw_obj_written = false;
    let mut mark_written_sym = |sym: Sym| {
        if let Some(s) = module.sym.resolve(sym) {
            if matches!(s, "observeComponentCreation" | "observeComponentCreation2") {
                obs_creation_written = true;
            }
            if matches!(
                s,
                "GetRawObject" | "makeObserved" | "getTarget" | "makeV1Observed"
            ) {
                raw_obj_written = true;
            }
        }
    };

    for (fi, fd) in module.functions.iter().enumerate() {
        let fid = FuncId::new(fi as u32);
        if Some(fid) == inp.skip_func
            || (inp.skip_harness && fd.role == FuncRole::SyntheticHarness)
            || fd.blocks.is_empty()
        {
            continue;
        }
        for &b in &fd.blocks {
            let Some(bb) = module.block(b) else { continue };
            for &iid in &bb.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                match &inst.op {
                    Op::DefineClass(_) | Op::DefineSendableClass(_) => {
                        inst.op.for_each_class_member(module, |m| {
                            if let ConstPropKey::Sym(sym) =
                                resolve_class_member_key(module, m.key, m.key_sym)
                            {
                                mark_written_sym(sym);
                            }
                        });
                    }
                    Op::StoreProp { name, .. }
                    | Op::StoreOwnPropName { name, .. }
                    | Op::DefineMethod { name, .. } => mark_written_sym(*name),
                    Op::StorePropDyn { key, .. }
                    | Op::StoreOwnPropDyn { key, .. }
                    | Op::DefineGetterSetterByValue { key, .. } => {
                        if let Some(ks) = const_string_sym(module, peeled.mov(*key)) {
                            mark_written_sym(ks);
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    for (fi, fd) in module.functions.iter().enumerate() {
        let fid = FuncId::new(fi as u32);
        if Some(fid) == inp.skip_func
            || (inp.skip_harness && fd.role == FuncRole::SyntheticHarness)
            || fd.blocks.is_empty()
        {
            continue;
        }
        let f_cid = inp.links.func_class(fid).unwrap_or(fd.class_id);
        for &b in &fd.blocks {
            let Some(bb) = module.block(b) else { continue };
            for &iid in &bb.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                inst.op.for_each_operand(|ov| {
                    let pov = peeled.get(ov);
                    let ov_sat =
                        inp.saturated_val_cls.contains(&ov) || inp.saturated_val_cls.contains(&pov);
                    let cs_opt = inp
                        .val_cls
                        .get(&ov)
                        .or_else(|| inp.val_cls.get(&pov))
                        .filter(|v| !v.is_empty());
                    if cs_opt.is_some() || ov_sat {
                        let safe = is_safe_cls_operand_use(
                            inp,
                            fid,
                            f_cid,
                            iid,
                            inst,
                            ov,
                            obs_creation_written,
                            raw_obj_written,
                        );
                        if !safe {
                            if let Some(cs_list) = cs_opt {
                                for &cs in cs_list {
                                    out.sites.insert(cs);
                                }
                            }
                            if ov_sat {
                                out.all_escaped = true;
                            }
                        }
                    }
                    if let Some(pf) = inp
                        .proto_may_cls
                        .get(&ov)
                        .or_else(|| inp.proto_may_cls.get(&pov))
                        .filter(|f| !f.sites.is_empty() || f.saturated_classes)
                    {
                        let safe = is_safe_proto_operand_use(inp, f_cid, iid, inst, ov);
                        if !safe {
                            for &cs in &pf.sites {
                                out.sites.insert(cs);
                            }
                            if pf.saturated_classes {
                                out.all_escaped = true;
                            }
                        }
                    }
                });
            }
        }
    }
    out
}

#[expect(
    clippy::too_many_arguments,
    reason = "checks class-carrier operand safety with enclosing record and pre-indexed write flags"
)]
fn is_safe_cls_operand_use(
    inp: &EscapedClsInputs<'_>,
    fid: FuncId,
    f_cid: ClassId,
    iid: InstId,
    inst: &erek_ir::function::Inst,
    ov: ValueId,
    obs_creation_written: bool,
    raw_obj_written: bool,
) -> bool {
    let module = inp.module;
    match &inst.op {
        Op::Mov { .. }
        | Op::CheckCast { .. }
        | Op::Phi { .. }
        | Op::ThrowUndefinedIfHole { .. }
        | Op::ThrowUndefinedIfHoleWithName { .. }
        | Op::ThrowIfNotObject { .. }
        | Op::Compare { .. }
        | Op::UnaryOp { .. }
        | Op::BinaryOp { .. }
        | Op::TestProp { .. }
        | Op::CondBranch { .. }
        | Op::Branch { .. }
        | Op::Switch(_) => true,
        Op::StoreModuleVar { index, .. } => {
            let sr = ModuleSlotRef {
                class_id: f_cid,
                slot: *index,
            };
            inp.links.has_multi_record_esm()
                && !inp.links.is_module_slot_dynamically_imported(sr)
                && !inp.ns_carriers.is_open_exported_slot(sr)
        }
        Op::PutLexVar { kind, .. } => {
            *kind != LexEnvKind::Patch && !inp.lex_env.env_ids_at(iid).is_empty()
        }
        Op::Return { value: Some(rv) } if *rv == ov => {
            !inp.callable_carriers.all_funcs_escaped
                && !inp.callable_carriers.escaped_funcs.contains(&fid)
        }
        Op::LoadProp { object, name } if *object == ov => {
            module.sym.resolve(*name) != Some("__proto__")
        }
        Op::LoadPropDyn { object, key } if *object == ov => {
            const_string_sym(module, inp.peeled.mov(*key)).and_then(|s| module.sym.resolve(s))
                == Some("prototype")
        }
        Op::StoreProp {
            object,
            name,
            value,
        }
        | Op::StoreOwnPropName {
            object,
            name,
            value,
            ..
        } if *object == ov && *value != ov => {
            !matches!(module.sym.resolve(*name), Some("prototype" | "__proto__"))
        }
        Op::DefineMethod {
            object,
            name,
            func: mval,
            ..
        } if *object == ov && *mval != ov => {
            !matches!(module.sym.resolve(*name), Some("prototype" | "__proto__"))
        }
        Op::DefineGetterSetterByValue {
            obj,
            key,
            getter,
            setter,
            ..
        } => *obj == ov && *key != ov && *getter != ov && *setter != ov,
        Op::DefineClass(sub) | Op::DefineSendableClass(sub) if sub.heritage == Some(ov) => true,
        Op::Call {
            callee,
            this,
            args,
            kind: CallKind::New,
        } => *callee == ov && this.is_none_or(|t| t != ov) && !args.contains(&ov),
        Op::Call {
            callee,
            this,
            args,
            kind: CallKind::Direct | CallKind::Dynamic,
        } => {
            if *callee == ov || *this == Some(ov) {
                return false;
            }
            if inp.safe_1arg_class_calls.contains(&iid) {
                return args.as_slice() == [ov];
            }
            if inp.clean_tslib_2arg_calls.get(&iid) == Some(&ov) {
                return args.first() != Some(&ov);
            }
            if inp.v2_bookkeeping_calls.contains(&iid) {
                return true;
            }
            if inp.non_escaping_proto_calls.contains(&iid) {
                return args.first() == Some(&ov) && args[1..].iter().all(|&a| a != ov);
            }
            if inp.v2_store_connects.contains_key(&iid) {
                return args.first() == Some(&ov) && args[1..].iter().all(|&a| a != ov);
            }
            let pcal = inp.peeled.mov(*callee);
            let Some(ValueDef::Inst(liid)) = module.value(pcal).map(|v| v.def) else {
                return false;
            };
            let Some(Op::LoadProp { name, .. }) = module.inst(liid).map(|i| &i.op) else {
                return false;
            };
            let Some(mname) = module.sym.resolve(*name) else {
                return false;
            };
            if !obs_creation_written
                && matches!(
                    mname,
                    "observeComponentCreation" | "observeComponentCreation2"
                )
                && args.len() == 2
                && args[0] != ov
                && args[1] == ov
            {
                return true;
            }
            !raw_obj_written
                && matches!(
                    mname,
                    "GetRawObject" | "makeObserved" | "getTarget" | "makeV1Observed"
                )
                && args.as_slice() == [ov]
        }
        _ => false,
    }
}

fn is_safe_proto_operand_use(
    inp: &EscapedClsInputs<'_>,
    f_cid: ClassId,
    iid: InstId,
    inst: &erek_ir::function::Inst,
    ov: ValueId,
) -> bool {
    let module = inp.module;
    match &inst.op {
        Op::Mov { .. }
        | Op::CheckCast { .. }
        | Op::Phi { .. }
        | Op::ThrowUndefinedIfHole { .. }
        | Op::ThrowUndefinedIfHoleWithName { .. }
        | Op::ThrowIfNotObject { .. }
        | Op::Compare { .. }
        | Op::UnaryOp { .. }
        | Op::BinaryOp { .. }
        | Op::TestProp { .. }
        | Op::CondBranch { .. }
        | Op::Branch { .. }
        | Op::Switch(_) => true,
        Op::StoreModuleVar { index, .. } => {
            let sr = ModuleSlotRef {
                class_id: f_cid,
                slot: *index,
            };
            inp.links.has_multi_record_esm()
                && !inp.links.is_module_slot_dynamically_imported(sr)
                && !inp.ns_carriers.is_open_exported_slot(sr)
        }
        Op::PutLexVar { kind, .. } => {
            *kind != LexEnvKind::Patch && !inp.lex_env.env_ids_at(iid).is_empty()
        }
        Op::LoadProp { object, name } if *object == ov => {
            !matches!(module.sym.resolve(*name), Some("__proto__" | "constructor"))
        }
        Op::StoreProp { object, value, .. }
        | Op::StoreOwnPropName { object, value, .. }
        | Op::DefineMethod {
            object,
            func: value,
            ..
        } => *object == ov && *value != ov,
        Op::StorePropDyn {
            object, key, value, ..
        }
        | Op::StoreOwnPropDyn {
            object, key, value, ..
        } => *object == ov && *key != ov && *value != ov,
        Op::StorePropIdx { object, value, .. } | Op::StoreOwnPropIdx { object, value, .. } => {
            *object == ov && *value != ov
        }
        Op::StoreElem { arr, idx, val, .. } => *arr == ov && *idx != ov && *val != ov,
        Op::CopyDataProps { dst, src } => *dst == ov && *src != ov,
        Op::SetObjectWithProto { obj, proto } => *obj == ov && *proto != ov,
        Op::DefineGetterSetterByValue {
            obj,
            key,
            getter,
            setter,
            ..
        } => *obj == ov && *key != ov && *getter != ov && *setter != ov,
        Op::DeleteProp { object, key } => *object == ov && *key != ov,
        Op::Call { callee, this, .. } if inp.v2_bookkeeping_calls.contains(&iid) => {
            *callee != ov && *this != Some(ov)
        }
        Op::Call {
            callee,
            this,
            args,
            kind: CallKind::Direct | CallKind::Dynamic,
        } if inp.non_escaping_proto_calls.contains(&iid) => {
            *callee != ov
                && *this != Some(ov)
                && args.first() == Some(&ov)
                && args[1..].iter().all(|&a| a != ov)
        }
        _ => false,
    }
}

pub(super) fn record_view_inst_owner(
    map: &mut HashMap<FuncId, Vec<InstId>>,
    saturated: &mut HashSet<FuncId>,
    fn_id: FuncId,
    cls_site: InstId,
) {
    if saturated.contains(&fn_id) {
        return;
    }
    let list = map.entry(fn_id).or_default();
    if list.contains(&cls_site) {
        return;
    }
    if list.len() < MAX_VIEW_FUNC_OWNERS {
        list.push(cls_site);
    } else {
        saturated.insert(fn_id);
    }
}

pub(super) struct CollectedAccessors {
    pub(super) class_accessors: Vec<AttachedClassAccessor>,
    pub(super) sealed_accessor_attach_insts: HashSet<InstId>,
    pub(super) definite_accessor_attach_insts: HashSet<InstId>,
    pub(super) own_non_bridge_inst_members: HashSet<(InstId, Sym)>,
    pub(super) may_own_non_bridge_inst_members: HashSet<(InstId, Sym)>,
    pub(super) global_own_non_bridge_inst_member_syms: HashSet<Sym>,
    pub(super) opaque_inst_member_classes: HashSet<InstId>,
    pub(super) global_opaque_inst_members: bool,
    pub(super) escaped_proto: EscapedProtoMutations,
    pub(super) view_related_funcs: HashSet<FuncId>,
    pub(super) view_inst_func_owners: HashMap<FuncId, Vec<InstId>>,
    pub(super) saturated_view_inst_funcs: HashSet<FuncId>,
    pub(super) view_lifecycle_methods: HashMap<InstId, Vec<ViewLifecycleEntry>>,
}

pub(super) fn collect_prototypes_and_accessors(
    peeled: &PeeledVals,
    module: &Module,
    v2_scan: &super::arkui_v2::ArkUiV2Scan,
) -> CollectedAccessors {
    let hier = &v2_scan.view_hierarchy;
    let proto_to_cls = &v2_scan.proto_to_cls;
    let proto_may_cls = &hier.proto_may_cls;
    let escaped_cls = &hier.escaped_cls;
    let view_class_sites = &hier.view_class_sites;
    let val_cls = &v2_scan.val_cls;
    let saturated_val_cls = &v2_scan.saturated_val_cls;
    let may_unknown_cls = &v2_scan.may_unknown_cls;

    let is_cls_uncertain = |v: ValueId, pv: ValueId| -> bool {
        saturated_val_cls.contains(&v)
            || saturated_val_cls.contains(&pv)
            || may_unknown_cls.contains(&v)
            || may_unknown_cls.contains(&pv)
    };

    let mut class_accessors: Vec<AttachedClassAccessor> = Vec::new();
    let mut inline_acc_ranges: DetHashMap<InstId, std::ops::Range<usize>> = DetHashMap::default();
    let mut class_accessor_funcs: HashSet<(InstId, FuncId)> = HashSet::new();
    let mut accessor_closure_define_methods: DetHashSet<InstId> = DetHashSet::default();
    let mut sealed_accessor_attach_insts: HashSet<InstId> = HashSet::new();
    let mut definite_accessor_attach_insts: HashSet<InstId> = HashSet::new();
    let mut own_non_bridge_inst_members: HashSet<(InstId, Sym)> = HashSet::new();
    let mut may_own_non_bridge_inst_members: HashSet<(InstId, Sym)> = HashSet::new();
    let mut global_own_non_bridge_inst_member_syms: HashSet<Sym> = HashSet::new();
    let mut opaque_inst_member_classes: HashSet<InstId> = hier.ambiguous_super_classes.clone();
    let mut global_opaque_inst_members = false;
    let mut escaped_proto = EscapedProtoMutations::default();
    let mut unsealed_named_by_cls: DetHashSet<AccessorKey> = DetHashSet::default();
    let mut unsealed_all_named: [HashSet<Sym>; 2] = [HashSet::new(), HashSet::new()];
    let mut unsealed_dyn_by_cls: HashSet<(InstId, bool)> = HashSet::new();
    let mut unsealed_all_dyn = [false; 2];
    let mut unseal_escaped_attach = false;
    let mut view_related_funcs: HashSet<FuncId> = HashSet::new();
    let mut view_inst_func_owners: HashMap<FuncId, Vec<InstId>> = HashMap::new();
    let mut saturated_view_inst_funcs: HashSet<FuncId> = HashSet::new();
    let mut view_lifecycle_methods: HashMap<InstId, Vec<ViewLifecycleEntry>> = HashMap::new();
    let record_view_lifecycle = |map: &mut HashMap<InstId, Vec<ViewLifecycleEntry>>,
                                 cls_site: InstId,
                                 sym: Sym,
                                 mfid: FuncId| {
        if let Some(takes_params) = module
            .sym
            .resolve(sym)
            .and_then(classify_view_lifecycle_method_name)
        {
            let list = map.entry(cls_site).or_default();
            if !list.iter().any(|e| e.prop == sym && e.func == mfid) {
                list.push(ViewLifecycleEntry {
                    prop: sym,
                    func: mfid,
                    takes_params_obj: takes_params,
                });
            }
        }
    };

    // 1. Accessors and own methods declared inside `DefineClass` / `DefineSendableClass` member arrays.
    for site in &hier.class_sites_ordered {
        let cls_site = site.cls_site;
        let ctor = site.ctor;
        let is_view_cls = view_class_sites.contains(&cls_site);
        if is_view_cls {
            view_related_funcs.insert(ctor);
            record_view_inst_owner(
                &mut view_inst_func_owners,
                &mut saturated_view_inst_funcs,
                ctor,
                cls_site,
            );
        }
        let Some(cls_inst) = module.inst(cls_site) else {
            continue;
        };
        if !matches!(cls_inst.op, Op::DefineClass(_) | Op::DefineSendableClass(_)) {
            continue;
        }
        let mut inline_getters: BTreeMap<(bool, Sym), FuncId> = BTreeMap::new();
        let mut inline_setters: BTreeMap<(bool, Sym), FuncId> = BTreeMap::new();
        cls_inst.op.for_each_class_member(module, |m| {
            if let ClassMemberValue::Method { func, .. } = m.value {
                if is_view_cls {
                    view_related_funcs.insert(func);
                }
                if is_view_cls && !m.is_static {
                    record_view_inst_owner(
                        &mut view_inst_func_owners,
                        &mut saturated_view_inst_funcs,
                        func,
                        cls_site,
                    );
                }
            }
            let name_sym = match resolve_class_member_key(module, m.key, m.key_sym) {
                ConstPropKey::UninternedScalar => return,
                ConstPropKey::Opaque => {
                    inline_getters.retain(|&(is_st, _), _| is_st != m.is_static);
                    inline_setters.retain(|&(is_st, _), _| is_st != m.is_static);
                    if !m.is_static {
                        opaque_inst_member_classes.insert(cls_site);
                    }
                    return;
                }
                ConstPropKey::Sym(name_sym) => name_sym,
            };
            match m.value {
                ClassMemberValue::Method { func, kind, .. } => match kind {
                    FunctionKind::Getter => {
                        inline_getters.insert((m.is_static, name_sym), func);
                        if !m.is_static
                            && is_view_cls
                            && let Some(list) = view_lifecycle_methods.get_mut(&cls_site)
                        {
                            list.retain(|e| e.prop != name_sym);
                        }
                    }
                    FunctionKind::Setter => {
                        inline_setters.insert((m.is_static, name_sym), func);
                        if !m.is_static
                            && is_view_cls
                            && let Some(list) = view_lifecycle_methods.get_mut(&cls_site)
                        {
                            list.retain(|e| e.prop != name_sym);
                        }
                    }
                    _ => {
                        inline_getters.remove(&(m.is_static, name_sym));
                        inline_setters.remove(&(m.is_static, name_sym));
                        if !m.is_static {
                            own_non_bridge_inst_members.insert((cls_site, name_sym));
                            if is_view_cls {
                                if let Some(list) = view_lifecycle_methods.get_mut(&cls_site) {
                                    list.retain(|e| e.prop != name_sym);
                                }
                                record_view_lifecycle(
                                    &mut view_lifecycle_methods,
                                    cls_site,
                                    name_sym,
                                    func,
                                );
                            }
                        }
                    }
                },
                ClassMemberValue::Value(val_cid) => {
                    if !matches!(
                        module.consts.get(val_cid),
                        Some(ConstView::AccessorPlaceholder)
                    ) {
                        inline_getters.remove(&(m.is_static, name_sym));
                        inline_setters.remove(&(m.is_static, name_sym));
                        if !m.is_static
                            && is_view_cls
                            && let Some(list) = view_lifecycle_methods.get_mut(&cls_site)
                        {
                            list.retain(|e| e.prop != name_sym);
                        }
                    }
                    if !m.is_static {
                        own_non_bridge_inst_members.insert((cls_site, name_sym));
                    }
                }
            }
        });
        let mut all_keys: BTreeSet<(bool, Sym)> = BTreeSet::new();
        all_keys.extend(inline_getters.keys().copied());
        all_keys.extend(inline_setters.keys().copied());
        let start_idx = class_accessors.len();
        for (is_static, prop) in all_keys {
            let gf = inline_getters.get(&(is_static, prop)).copied();
            let sf = inline_setters.get(&(is_static, prop)).copied();
            for fn_id in [gf, sf].into_iter().flatten() {
                class_accessor_funcs.insert((cls_site, fn_id));
            }
            class_accessors.push(AttachedClassAccessor {
                attach_inst: None,
                class_site: cls_site,
                is_static,
                prop,
                getter: gf,
                setter: sf,
            });
        }
        if class_accessors.len() > start_idx {
            inline_acc_ranges.insert(cls_site, start_idx..class_accessors.len());
        }
    }

    // 2. Index `Object.defineProperty` accessors/overrides and pre-scan `DefineGetterSetterByValue` closures.
    for &(cs, prop) in &v2_scan.define_property_static_overrides {
        unsealed_named_by_cls.insert(AccessorKey {
            class_site: cs,
            placement: Placement::Static,
            prop,
        });
    }
    let mut v2_def_prop_by_inst: DetHashMap<InstId, Vec<AttachedClassAccessor>> =
        DetHashMap::default();
    for acc in &v2_scan.define_property_accessors {
        for fn_id in [acc.getter, acc.setter].into_iter().flatten() {
            class_accessor_funcs.insert((acc.class_site, fn_id));
            if view_class_sites.contains(&acc.class_site) {
                view_related_funcs.insert(fn_id);
                if !acc.is_static {
                    record_view_inst_owner(
                        &mut view_inst_func_owners,
                        &mut saturated_view_inst_funcs,
                        fn_id,
                        acc.class_site,
                    );
                }
            }
        }
        if let Some(att_iid) = acc.attach_inst {
            v2_def_prop_by_inst.entry(att_iid).or_default().push(*acc);
        } else {
            class_accessors.push(*acc);
        }
    }
    for (&(cls_site, _), fids) in &v2_scan.define_property_methods {
        if view_class_sites.contains(&cls_site) {
            for &fn_id in fids {
                view_related_funcs.insert(fn_id);
                record_view_inst_owner(
                    &mut view_inst_func_owners,
                    &mut saturated_view_inst_funcs,
                    fn_id,
                    cls_site,
                );
            }
        }
    }
    for grp in &v2_scan.overflow_define_property_groups {
        for &ak in &grp.accessor_keys {
            unsealed_named_by_cls.insert(ak);
            if !ak.placement.is_static() {
                may_own_non_bridge_inst_members.insert((ak.class_site, ak.prop));
            }
        }
        let mut unique_inst_view_sites: Vec<InstId> = Vec::new();
        let mut has_inst_view_target = false;
        let mut inst_view_saturated = false;
        for t in &grp.inst_targets {
            if view_class_sites.contains(&t.class_site) {
                has_inst_view_target = true;
                if grp.is_saturated_carrier_group {
                    inst_view_saturated = true;
                    break;
                }
                if !inst_view_saturated
                    && unique_inst_view_sites.last() != Some(&t.class_site)
                    && !unique_inst_view_sites.contains(&t.class_site)
                {
                    if unique_inst_view_sites.len() < MAX_VIEW_FUNC_OWNERS {
                        unique_inst_view_sites.push(t.class_site);
                    } else {
                        inst_view_saturated = true;
                    }
                }
            }
        }
        let has_static_view_target = !has_inst_view_target
            && grp
                .static_targets
                .iter()
                .any(|t| view_class_sites.contains(&t.class_site));
        if has_inst_view_target || has_static_view_target {
            for &fn_id in grp.getters.iter().chain(grp.setters.iter()) {
                view_related_funcs.insert(fn_id);
                if inst_view_saturated {
                    saturated_view_inst_funcs.insert(fn_id);
                } else {
                    for &vcs in &unique_inst_view_sites {
                        record_view_inst_owner(
                            &mut view_inst_func_owners,
                            &mut saturated_view_inst_funcs,
                            fn_id,
                            vcs,
                        );
                    }
                }
            }
        }
        if has_inst_view_target {
            for &fn_id in grp.methods.iter() {
                view_related_funcs.insert(fn_id);
                if inst_view_saturated {
                    saturated_view_inst_funcs.insert(fn_id);
                } else {
                    for &vcs in &unique_inst_view_sites {
                        record_view_inst_owner(
                            &mut view_inst_func_owners,
                            &mut saturated_view_inst_funcs,
                            fn_id,
                            vcs,
                        );
                    }
                }
            }
        }
    }

    let mut v2_def_prop_data_by_inst: DetHashMap<
        InstId,
        Vec<super::arkui_v2::DefinePropInstOverride>,
    > = DetHashMap::default();
    for &ov in &v2_scan.define_property_inst_data_props {
        v2_def_prop_data_by_inst
            .entry(ov.call_iid)
            .or_default()
            .push(ov);
    }

    for fd in &module.functions {
        for &b in &fd.blocks {
            let Some(bb) = module.block(b) else { continue };
            for &iid in &bb.insts {
                if let Some(Op::DefineGetterSetterByValue {
                    obj,
                    key,
                    getter,
                    setter,
                    ..
                }) = module.inst(iid).map(|i| &i.op)
                {
                    for v in [*getter, *setter] {
                        let pv = peeled.get(v);
                        if let Some(ValueDef::Inst(dm_iid)) = module.value(pv).map(|vd| vd.def)
                            && matches!(
                                module.inst(dm_iid).map(|i| &i.op),
                                Some(Op::DefineMethod { .. })
                            )
                        {
                            accessor_closure_define_methods.insert(dm_iid);
                        }
                    }
                    let pobj = peeled.get(*obj);
                    let cls_opt = proto_to_cls
                        .get(obj)
                        .copied()
                        .or_else(|| proto_to_cls.get(&pobj).copied())
                        .or_else(|| {
                            (!is_cls_uncertain(*obj, pobj))
                                .then(|| val_cls.get(obj).or_else(|| val_cls.get(&pobj)))
                                .flatten()
                                .and_then(|cs| match cs.as_slice() {
                                    [c] => Some(*c),
                                    _ => None,
                                })
                        });
                    if let Some(cls_site) = cls_opt
                        && let FieldKey::Named(ksym) =
                            classify_dyn_prop_key(module, peeled.mov(*key))
                        && !matches!(module.sym.resolve(ksym), Some("__proto__" | "constructor"))
                    {
                        for &v in [getter, setter] {
                            if let Some(mfid) = peel_closure_func_with_policy(
                                module,
                                peeled.get(v),
                                CarrierPolicy::CALLABLE_NO_GENERATORS,
                            ) {
                                class_accessor_funcs.insert((cls_site, mfid));
                            }
                        }
                    }
                }
            }
        }
    }

    // 3. Single linear basic-block walk using `v2_scan.closed_init.inst_interrupts_class_init_dominance`.
    let mut uninterrupted_same_block_classes: HashSet<InstId> = HashSet::new();
    let mut same_block_acc_slots: DetHashMap<AccessorKey, Vec<usize>> = DetHashMap::default();
    let mut same_block_overwritten_props: DetHashSet<AccessorKey> = DetHashSet::default();
    let mut locked_non_cfg_props: DetHashSet<AccessorKey> = DetHashSet::default();
    let mut overwritten_closed_acc_indices: DetHashSet<usize> = DetHashSet::default();

    for fd in &module.functions {
        if fd.blocks.is_empty() {
            continue;
        }
        for &b in &fd.blocks {
            uninterrupted_same_block_classes.clear();
            same_block_acc_slots.clear();
            same_block_overwritten_props.clear();
            locked_non_cfg_props.clear();
            let Some(bb) = module.block(b) else { continue };
            for &iid in &bb.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };

                // Closed / non-closed `Object.defineProperty` calls pre-classified in `v2_scan`.
                if v2_def_prop_by_inst.contains_key(&iid)
                    || v2_def_prop_data_by_inst.contains_key(&iid)
                {
                    let is_closed_acc_call = v2_scan.decorator_bookkeeping_calls.contains(&iid)
                        && !v2_def_prop_data_by_inst.contains_key(&iid)
                        && v2_def_prop_by_inst.get(&iid).is_some_and(|accs| {
                            !accs.is_empty()
                                && accs.iter().all(|a| {
                                    uninterrupted_same_block_classes.contains(&a.class_site)
                                })
                        });
                    if is_closed_acc_call {
                        let mask = v2_scan
                            .closed_define_property_masks
                            .get(&iid)
                            .copied()
                            .unwrap_or(super::arkui_v2::ClosedDefinePropMask {
                                has_get: true,
                                has_set: true,
                            });
                        if let Some(accs) = v2_def_prop_by_inst.get(&iid) {
                            for &acc in accs {
                                let acc_key = AccessorKey {
                                    class_site: acc.class_site,
                                    placement: Placement::from_is_static(acc.is_static),
                                    prop: acc.prop,
                                };
                                if acc.is_static {
                                    same_block_overwritten_props.remove(&acc_key);
                                } else if let Some(indices) = same_block_acc_slots.get_mut(&acc_key)
                                {
                                    indices.retain(|&idx| {
                                        let prev = &mut class_accessors[idx];
                                        if mask.has_get {
                                            prev.getter = None;
                                        }
                                        if mask.has_set {
                                            prev.setter = None;
                                        }
                                        let alive = prev.getter.is_some() || prev.setter.is_some();
                                        if !alive {
                                            overwritten_closed_acc_indices.insert(idx);
                                            if let Some(prev_iid) = prev.attach_inst {
                                                sealed_accessor_attach_insts.remove(&prev_iid);
                                                definite_accessor_attach_insts.remove(&prev_iid);
                                            }
                                        }
                                        alive
                                    });
                                }
                                let new_idx = class_accessors.len();
                                class_accessors.push(acc);
                                sealed_accessor_attach_insts.insert(iid);
                                if !acc.is_static {
                                    same_block_acc_slots
                                        .entry(acc_key)
                                        .or_default()
                                        .push(new_idx);
                                    definite_accessor_attach_insts.insert(iid);
                                }
                            }
                        }
                        if let Some(&locked_key) = v2_scan.closed_non_configurable_calls.get(&iid) {
                            locked_non_cfg_props.insert(locked_key);
                        }
                        continue;
                    }

                    // Non-closed `Object.defineProperty` (`May-Add + Unseal`).
                    if !same_block_overwritten_props.is_empty() {
                        unsealed_named_by_cls.extend(same_block_overwritten_props.drain());
                    }
                    uninterrupted_same_block_classes.clear();
                    same_block_acc_slots.clear();
                    if let Some(accs) = v2_def_prop_by_inst.get(&iid) {
                        for &acc in accs {
                            class_accessors.push(acc);
                            unsealed_named_by_cls.insert(AccessorKey {
                                class_site: acc.class_site,
                                placement: Placement::from_is_static(acc.is_static),
                                prop: acc.prop,
                            });
                            if !acc.is_static {
                                may_own_non_bridge_inst_members.insert((acc.class_site, acc.prop));
                            }
                        }
                    }
                    if let Some(ovs) = v2_def_prop_data_by_inst.get(&iid) {
                        for &ov in ovs {
                            may_own_non_bridge_inst_members.insert((ov.class_site, ov.prop));
                            unsealed_named_by_cls.insert(AccessorKey {
                                class_site: ov.class_site,
                                placement: Placement::Instance,
                                prop: ov.prop,
                            });
                        }
                    }
                    continue;
                }

                if let Some(&locked_key) = v2_scan.closed_non_configurable_calls.get(&iid)
                    && uninterrupted_same_block_classes.contains(&locked_key.class_site)
                {
                    locked_non_cfg_props.insert(locked_key);
                }

                if !v2_scan.decorator_bookkeeping_calls.contains(&iid)
                    && v2_scan
                        .closed_init
                        .inst_interrupts_class_init_dominance(module, inst)
                {
                    if !same_block_overwritten_props.is_empty() {
                        unsealed_named_by_cls.extend(same_block_overwritten_props.drain());
                    }
                    uninterrupted_same_block_classes.clear();
                    same_block_acc_slots.clear();
                }
                if matches!(inst.op, Op::DefineClass(_) | Op::DefineSendableClass(_)) {
                    uninterrupted_same_block_classes.insert(iid);
                    if let Some(range) = inline_acc_ranges.get(&iid) {
                        for idx in range.clone() {
                            let acc = &class_accessors[idx];
                            if !acc.is_static {
                                same_block_acc_slots
                                    .entry(AccessorKey {
                                        class_site: iid,
                                        placement: Placement::Instance,
                                        prop: acc.prop,
                                    })
                                    .or_default()
                                    .push(idx);
                            }
                        }
                    }
                    continue;
                }

                match &inst.op {
                    Op::DefineMethod {
                        object,
                        name,
                        func: mval,
                        ..
                    }
                    | Op::StoreProp {
                        object,
                        name,
                        value: mval,
                    }
                    | Op::StoreOwnPropName {
                        object,
                        name,
                        value: mval,
                        ..
                    } => {
                        let is_own_def = matches!(
                            inst.op,
                            Op::DefineMethod { .. } | Op::StoreOwnPropName { .. }
                        );
                        let pobj = peeled.get(*object);
                        let exact_cls = proto_to_cls
                            .get(object)
                            .or_else(|| proto_to_cls.get(&pobj))
                            .copied();
                        let peeled_mfid = peel_closure_func_with_policy(
                            module,
                            peeled.get(*mval),
                            CarrierPolicy::CALLABLE_NO_GENERATORS,
                        );
                        let is_accessor_closure_def = matches!(inst.op, Op::DefineMethod { .. })
                            && (accessor_closure_define_methods.contains(&iid)
                                || exact_cls.is_some_and(|cls_site| {
                                    peeled_mfid.is_some_and(|mfid| {
                                        class_accessor_funcs.contains(&(cls_site, mfid))
                                    })
                                }));
                        if let Some(cls_site) = exact_cls {
                            if is_accessor_closure_def {
                                if view_class_sites.contains(&cls_site)
                                    && let Some(mfid) = peeled_mfid
                                {
                                    view_related_funcs.insert(mfid);
                                    record_view_inst_owner(
                                        &mut view_inst_func_owners,
                                        &mut saturated_view_inst_funcs,
                                        mfid,
                                        cls_site,
                                    );
                                }
                                continue;
                            }
                            let acc_key = AccessorKey {
                                class_site: cls_site,
                                placement: Placement::Instance,
                                prop: *name,
                            };
                            let hits_locked = locked_non_cfg_props.contains(&acc_key);
                            if hits_locked {
                                if !same_block_overwritten_props.is_empty() {
                                    unsealed_named_by_cls
                                        .extend(same_block_overwritten_props.drain());
                                }
                                uninterrupted_same_block_classes.clear();
                                same_block_acc_slots.clear();
                            }
                            let is_dominating_own_def = !hits_locked
                                && is_own_def
                                && uninterrupted_same_block_classes.contains(&cls_site);
                            if is_dominating_own_def {
                                if let Some(indices) = same_block_acc_slots.remove(&acc_key) {
                                    for idx in indices {
                                        overwritten_closed_acc_indices.insert(idx);
                                        if let Some(prev_iid) = class_accessors[idx].attach_inst {
                                            sealed_accessor_attach_insts.remove(&prev_iid);
                                            definite_accessor_attach_insts.remove(&prev_iid);
                                        }
                                        class_accessors[idx].getter = None;
                                        class_accessors[idx].setter = None;
                                    }
                                }
                                own_non_bridge_inst_members.insert((cls_site, *name));
                            } else {
                                may_own_non_bridge_inst_members.insert((cls_site, *name));
                                unsealed_named_by_cls.insert(acc_key);
                            }
                            if view_class_sites.contains(&cls_site)
                                && let Some(mfid) = peeled_mfid
                            {
                                view_related_funcs.insert(mfid);
                                record_view_inst_owner(
                                    &mut view_inst_func_owners,
                                    &mut saturated_view_inst_funcs,
                                    mfid,
                                    cls_site,
                                );
                                if !matches!(
                                    module.func(mfid).map(|f| f.kind),
                                    Some(FunctionKind::Getter | FunctionKind::Setter)
                                ) {
                                    record_view_lifecycle(
                                        &mut view_lifecycle_methods,
                                        cls_site,
                                        *name,
                                        mfid,
                                    );
                                }
                            }
                        } else {
                            let exact_single_static_cls = (!is_cls_uncertain(*object, pobj))
                                .then(|| val_cls.get(object).or_else(|| val_cls.get(&pobj)))
                                .flatten()
                                .and_then(|cs| match cs.as_slice() {
                                    [cls_site] => Some(*cls_site),
                                    _ => None,
                                });
                            if exact_single_static_cls.is_none() && !locked_non_cfg_props.is_empty()
                            {
                                if !same_block_overwritten_props.is_empty() {
                                    unsealed_named_by_cls
                                        .extend(same_block_overwritten_props.drain());
                                }
                                uninterrupted_same_block_classes.clear();
                                same_block_acc_slots.clear();
                            }
                            if let Some(cs_list) =
                                val_cls.get(object).or_else(|| val_cls.get(&pobj))
                            {
                                if is_accessor_closure_def {
                                    if let Some(cls_site) = exact_single_static_cls
                                        && view_class_sites.contains(&cls_site)
                                        && let Some(mfid) = peeled_mfid
                                    {
                                        view_related_funcs.insert(mfid);
                                    }
                                    continue;
                                }
                                let single_static_key = exact_single_static_cls
                                    .filter(|_| module.sym.resolve(*name) != Some("prototype"))
                                    .map(|cls_site| AccessorKey {
                                        class_site: cls_site,
                                        placement: Placement::Static,
                                        prop: *name,
                                    });
                                let hits_locked_static = match single_static_key {
                                    Some(ak) => locked_non_cfg_props.contains(&ak),
                                    None => {
                                        exact_single_static_cls.is_some()
                                            && is_own_def
                                            && module.sym.resolve(*name) == Some("prototype")
                                    }
                                };
                                if hits_locked_static {
                                    if !same_block_overwritten_props.is_empty() {
                                        unsealed_named_by_cls
                                            .extend(same_block_overwritten_props.drain());
                                    }
                                    uninterrupted_same_block_classes.clear();
                                    same_block_acc_slots.clear();
                                }
                                if let Some(acc_key) = single_static_key
                                    && !hits_locked_static
                                    && is_own_def
                                    && uninterrupted_same_block_classes
                                        .contains(&acc_key.class_site)
                                {
                                    same_block_overwritten_props.insert(acc_key);
                                } else {
                                    for &cs in cs_list {
                                        unsealed_named_by_cls.insert(AccessorKey {
                                            class_site: cs,
                                            placement: Placement::Static,
                                            prop: *name,
                                        });
                                    }
                                }
                                if let Some(cls_site) = exact_single_static_cls
                                    && view_class_sites.contains(&cls_site)
                                    && let Some(mfid) = peeled_mfid
                                {
                                    view_related_funcs.insert(mfid);
                                }
                            }
                            if saturated_val_cls.contains(object)
                                || saturated_val_cls.contains(&pobj)
                            {
                                unsealed_all_named[1].insert(*name);
                            }
                            if (may_unknown_cls.contains(object) || may_unknown_cls.contains(&pobj))
                                && !is_confirmed_non_class_ctor(peeled, module, *object)
                            {
                                unseal_escaped_attach = true;
                            }
                        }
                        if let Some(pf) = proto_may_cls
                            .get(object)
                            .or_else(|| proto_may_cls.get(&pobj))
                        {
                            let is_dunder_proto = module.sym.resolve(*name) == Some("__proto__");
                            for &cs in &pf.sites {
                                let is_dom_exact = is_own_def
                                    && exact_cls == Some(cs)
                                    && uninterrupted_same_block_classes.contains(&cs);
                                if !is_dom_exact {
                                    may_own_non_bridge_inst_members.insert((cs, *name));
                                    unsealed_named_by_cls.insert(AccessorKey {
                                        class_site: cs,
                                        placement: Placement::Instance,
                                        prop: *name,
                                    });
                                }
                                if is_dunder_proto {
                                    opaque_inst_member_classes.insert(cs);
                                    unsealed_dyn_by_cls.insert((cs, false));
                                }
                            }
                            if pf.may_escaped_or_unknown {
                                if escaped_cls.all_escaped {
                                    global_own_non_bridge_inst_member_syms.insert(*name);
                                    if is_dunder_proto {
                                        global_opaque_inst_members = true;
                                    }
                                } else if !escaped_cls.is_empty() {
                                    escaped_proto.syms.insert(*name);
                                    if is_dunder_proto {
                                        escaped_proto.opaque = true;
                                    }
                                }
                                if !pf.sites.is_empty() {
                                    global_own_non_bridge_inst_member_syms.insert(*name);
                                    if is_dunder_proto {
                                        global_opaque_inst_members = true;
                                    }
                                    unseal_escaped_attach = true;
                                } else if is_dunder_proto {
                                    unseal_escaped_attach = true;
                                }
                            }
                            if pf.saturated_classes {
                                global_own_non_bridge_inst_member_syms.insert(*name);
                                unsealed_all_named[0].insert(*name);
                                if is_dunder_proto {
                                    global_opaque_inst_members = true;
                                    unsealed_all_dyn[0] = true;
                                }
                            }
                        }
                        let prop_s = module.sym.resolve(*name);
                        if matches!(prop_s, Some("prototype" | "__proto__")) {
                            let sat = saturated_val_cls.contains(object)
                                || saturated_val_cls.contains(&pobj);
                            let unk =
                                may_unknown_cls.contains(object) || may_unknown_cls.contains(&pobj);
                            if let Some(cs_list) = val_cls
                                .get(object)
                                .or_else(|| val_cls.get(&pobj))
                                .filter(|v| !v.is_empty())
                            {
                                for &cs in cs_list {
                                    opaque_inst_member_classes.insert(cs);
                                    unsealed_dyn_by_cls.insert((cs, false));
                                }
                                if sat {
                                    global_opaque_inst_members = true;
                                    unsealed_all_dyn[0] = true;
                                } else if unk {
                                    global_opaque_inst_members = true;
                                    if !escaped_cls.is_empty() {
                                        escaped_proto.opaque = true;
                                    }
                                    unseal_escaped_attach = true;
                                }
                            } else if sat {
                                global_opaque_inst_members = true;
                                unsealed_all_dyn[0] = true;
                            } else if prop_s == Some("prototype")
                                && !is_confirmed_non_class_ctor(peeled, module, *object)
                            {
                                if escaped_cls.all_escaped {
                                    global_opaque_inst_members = true;
                                } else if !escaped_cls.is_empty() {
                                    escaped_proto.opaque = true;
                                }
                                unseal_escaped_attach = true;
                            }
                        }
                    }
                    Op::StorePropDyn { object, key, .. }
                    | Op::StoreOwnPropDyn { object, key, .. } => {
                        let pobj = peeled.get(*object);
                        let named_key_opt = match classify_dyn_prop_key(module, peeled.mov(*key)) {
                            FieldKey::Named(ksym) => Some(ksym),
                            _ => None,
                        };
                        if !locked_non_cfg_props.is_empty() {
                            let exact_inst = proto_to_cls
                                .get(object)
                                .or_else(|| proto_to_cls.get(&pobj))
                                .copied();
                            let exact_stat =
                                if exact_inst.is_none() && !is_cls_uncertain(*object, pobj) {
                                    val_cls.get(object).or_else(|| val_cls.get(&pobj)).and_then(
                                        |cs| match cs.as_slice() {
                                            [c] => Some(*c),
                                            _ => None,
                                        },
                                    )
                                } else {
                                    None
                                };
                            let may_hit_locked = match (exact_inst, exact_stat, named_key_opt) {
                                (Some(cs), _, Some(ksym)) => {
                                    locked_non_cfg_props.contains(&AccessorKey {
                                        class_site: cs,
                                        placement: Placement::Instance,
                                        prop: ksym,
                                    })
                                }
                                (None, Some(cs), Some(ksym)) => {
                                    module.sym.resolve(ksym) == Some("prototype")
                                        || locked_non_cfg_props.contains(&AccessorKey {
                                            class_site: cs,
                                            placement: Placement::Static,
                                            prop: ksym,
                                        })
                                }
                                _ => true,
                            };
                            if may_hit_locked {
                                if !same_block_overwritten_props.is_empty() {
                                    unsealed_named_by_cls
                                        .extend(same_block_overwritten_props.drain());
                                }
                                uninterrupted_same_block_classes.clear();
                                same_block_acc_slots.clear();
                            }
                        }
                        if let Some(pf) = proto_may_cls
                            .get(object)
                            .or_else(|| proto_may_cls.get(&pobj))
                        {
                            if let Some(ksym) = named_key_opt {
                                let is_dunder_proto = module.sym.resolve(ksym) == Some("__proto__");
                                for &cs in &pf.sites {
                                    may_own_non_bridge_inst_members.insert((cs, ksym));
                                    unsealed_named_by_cls.insert(AccessorKey {
                                        class_site: cs,
                                        placement: Placement::Instance,
                                        prop: ksym,
                                    });
                                    if is_dunder_proto {
                                        opaque_inst_member_classes.insert(cs);
                                        unsealed_dyn_by_cls.insert((cs, false));
                                    }
                                }
                                if pf.may_escaped_or_unknown {
                                    if escaped_cls.all_escaped {
                                        global_own_non_bridge_inst_member_syms.insert(ksym);
                                        if is_dunder_proto {
                                            global_opaque_inst_members = true;
                                        }
                                    } else if !escaped_cls.is_empty() {
                                        escaped_proto.syms.insert(ksym);
                                        if is_dunder_proto {
                                            escaped_proto.opaque = true;
                                        }
                                    }
                                    if !pf.sites.is_empty() {
                                        global_own_non_bridge_inst_member_syms.insert(ksym);
                                        if is_dunder_proto {
                                            global_opaque_inst_members = true;
                                        }
                                        unseal_escaped_attach = true;
                                    } else if is_dunder_proto {
                                        unseal_escaped_attach = true;
                                    }
                                }
                                if pf.saturated_classes {
                                    global_own_non_bridge_inst_member_syms.insert(ksym);
                                    unsealed_all_named[0].insert(ksym);
                                    if is_dunder_proto {
                                        global_opaque_inst_members = true;
                                        unsealed_all_dyn[0] = true;
                                    }
                                }
                            } else {
                                for &cs in &pf.sites {
                                    opaque_inst_member_classes.insert(cs);
                                    unsealed_dyn_by_cls.insert((cs, false));
                                }
                                if pf.may_escaped_or_unknown {
                                    if escaped_cls.all_escaped || !pf.sites.is_empty() {
                                        global_opaque_inst_members = true;
                                    }
                                    if !escaped_cls.is_empty() {
                                        escaped_proto.opaque = true;
                                    }
                                    unseal_escaped_attach = true;
                                }
                                if pf.saturated_classes {
                                    global_opaque_inst_members = true;
                                    unsealed_all_dyn[0] = true;
                                }
                            }
                        }
                        if let Some(cs) = val_cls.get(object).or_else(|| val_cls.get(&pobj)) {
                            for &cls_site in cs {
                                match named_key_opt {
                                    Some(ksym) => {
                                        unsealed_named_by_cls.insert(AccessorKey {
                                            class_site: cls_site,
                                            placement: Placement::Static,
                                            prop: ksym,
                                        });
                                    }
                                    None => {
                                        unsealed_dyn_by_cls.insert((cls_site, true));
                                    }
                                }
                            }
                        }
                        if saturated_val_cls.contains(object) || saturated_val_cls.contains(&pobj) {
                            match named_key_opt {
                                Some(ksym) => {
                                    unsealed_all_named[1].insert(ksym);
                                }
                                None => {
                                    unsealed_all_dyn[1] = true;
                                }
                            }
                        }
                        if (may_unknown_cls.contains(object) || may_unknown_cls.contains(&pobj))
                            && !is_confirmed_non_class_ctor(peeled, module, *object)
                        {
                            unseal_escaped_attach = true;
                        }
                    }
                    Op::StorePropIdx { object, .. }
                    | Op::StoreOwnPropIdx { object, .. }
                    | Op::CopyDataProps { dst: object, .. }
                    | Op::StoreElem { arr: object, .. }
                    | Op::SetObjectWithProto { obj: object, .. } => {
                        let pobj = peeled.get(*object);
                        if let Some(pf) = proto_may_cls
                            .get(object)
                            .or_else(|| proto_may_cls.get(&pobj))
                        {
                            for &cs in &pf.sites {
                                opaque_inst_member_classes.insert(cs);
                                unsealed_dyn_by_cls.insert((cs, false));
                            }
                            if pf.may_escaped_or_unknown {
                                if escaped_cls.all_escaped || !pf.sites.is_empty() {
                                    global_opaque_inst_members = true;
                                }
                                if !escaped_cls.is_empty() {
                                    escaped_proto.opaque = true;
                                }
                                unseal_escaped_attach = true;
                            }
                            if pf.saturated_classes {
                                global_opaque_inst_members = true;
                                unsealed_all_dyn[0] = true;
                            }
                        }
                        if let Some(cs) = val_cls.get(object).or_else(|| val_cls.get(&pobj)) {
                            for &cls_site in cs {
                                unsealed_dyn_by_cls.insert((cls_site, true));
                            }
                        }
                        if saturated_val_cls.contains(object) || saturated_val_cls.contains(&pobj) {
                            unsealed_all_dyn[1] = true;
                        }
                        if (may_unknown_cls.contains(object) || may_unknown_cls.contains(&pobj))
                            && !is_confirmed_non_class_ctor(peeled, module, *object)
                        {
                            unseal_escaped_attach = true;
                        }
                    }
                    Op::DefineGetterSetterByValue {
                        obj,
                        key,
                        getter,
                        setter,
                        ..
                    } => {
                        let pobj = peeled.get(*obj);
                        let proto_cls_opt = proto_to_cls
                            .get(obj)
                            .copied()
                            .or_else(|| proto_to_cls.get(&pobj).copied());
                        let static_cls_opt =
                            if proto_cls_opt.is_none() && !is_cls_uncertain(*obj, pobj) {
                                val_cls
                                    .get(obj)
                                    .or_else(|| val_cls.get(&pobj))
                                    .and_then(|cs| match cs.as_slice() {
                                        [c] => Some(*c),
                                        _ => None,
                                    })
                            } else {
                                None
                            };
                        let exact_target = proto_cls_opt
                            .map(|cs| (cs, false))
                            .or_else(|| static_cls_opt.map(|cs| (cs, true)));

                        if let Some((cls_site, is_static)) = exact_target
                            && view_class_sites.contains(&cls_site)
                        {
                            for &v in [getter, setter] {
                                if let Some(mfid) = peel_closure_func_with_policy(
                                    module,
                                    peeled.mov(v),
                                    CarrierPolicy::METHOD_OR_CLOSURE,
                                ) {
                                    view_related_funcs.insert(mfid);
                                    if !is_static {
                                        record_view_inst_owner(
                                            &mut view_inst_func_owners,
                                            &mut saturated_view_inst_funcs,
                                            mfid,
                                            cls_site,
                                        );
                                    }
                                }
                            }
                        }

                        if let FieldKey::Named(ksym) =
                            classify_dyn_prop_key(module, peeled.mov(*key))
                        {
                            let g_opt = if peeled.is_nullish(module, *getter) {
                                Some(None)
                            } else {
                                peel_closure_func_with_policy(
                                    module,
                                    peeled.get(*getter),
                                    CarrierPolicy::CALLABLE_NO_GENERATORS,
                                )
                                .map(Some)
                            };
                            let s_opt = if peeled.is_nullish(module, *setter) {
                                Some(None)
                            } else {
                                peel_closure_func_with_policy(
                                    module,
                                    peeled.get(*setter),
                                    CarrierPolicy::CALLABLE_NO_GENERATORS,
                                )
                                .map(Some)
                            };
                            if let Some((cls_site, is_static)) = exact_target {
                                let ks_str = module.sym.resolve(ksym);
                                if !is_static && ks_str == Some("__proto__") {
                                    opaque_inst_member_classes.insert(cls_site);
                                    unsealed_dyn_by_cls.insert((cls_site, false));
                                } else if !matches!(ks_str, Some("__proto__" | "constructor"))
                                    && !(is_static && ks_str == Some("prototype"))
                                {
                                    let acc_key = AccessorKey {
                                        class_site: cls_site,
                                        placement: Placement::from_is_static(is_static),
                                        prop: ksym,
                                    };
                                    let hits_locked = locked_non_cfg_props.contains(&acc_key);
                                    if hits_locked {
                                        if !same_block_overwritten_props.is_empty() {
                                            unsealed_named_by_cls
                                                .extend(same_block_overwritten_props.drain());
                                        }
                                        uninterrupted_same_block_classes.clear();
                                        same_block_acc_slots.clear();
                                    }
                                    let is_dom_same_block = !hits_locked
                                        && uninterrupted_same_block_classes.contains(&cls_site);
                                    if let (Some(gf), Some(sf)) = (g_opt, s_opt) {
                                        if is_dom_same_block {
                                            if is_static {
                                                same_block_overwritten_props.remove(&acc_key);
                                            }
                                            if gf.is_some() || sf.is_some() {
                                                if !is_static
                                                    && let Some(indices) =
                                                        same_block_acc_slots.get_mut(&acc_key)
                                                {
                                                    indices.retain(|&idx| {
                                                        let prev = &mut class_accessors[idx];
                                                        if gf.is_some() {
                                                            prev.getter = None;
                                                        }
                                                        if sf.is_some() {
                                                            prev.setter = None;
                                                        }
                                                        let alive = prev.getter.is_some()
                                                            || prev.setter.is_some();
                                                        if !alive {
                                                            overwritten_closed_acc_indices
                                                                .insert(idx);
                                                            if let Some(prev_iid) = prev.attach_inst
                                                            {
                                                                sealed_accessor_attach_insts
                                                                    .remove(&prev_iid);
                                                                definite_accessor_attach_insts
                                                                    .remove(&prev_iid);
                                                            }
                                                        }
                                                        alive
                                                    });
                                                }
                                                let new_idx = class_accessors.len();
                                                class_accessors.push(AttachedClassAccessor {
                                                    attach_inst: Some(iid),
                                                    class_site: cls_site,
                                                    is_static,
                                                    prop: ksym,
                                                    getter: gf,
                                                    setter: sf,
                                                });
                                                sealed_accessor_attach_insts.insert(iid);
                                                if !is_static {
                                                    same_block_acc_slots
                                                        .entry(acc_key)
                                                        .or_default()
                                                        .push(new_idx);
                                                    definite_accessor_attach_insts.insert(iid);
                                                }
                                            }
                                        } else {
                                            if gf.is_some() || sf.is_some() {
                                                class_accessors.push(AttachedClassAccessor {
                                                    attach_inst: Some(iid),
                                                    class_site: cls_site,
                                                    is_static,
                                                    prop: ksym,
                                                    getter: gf,
                                                    setter: sf,
                                                });
                                            }
                                            unsealed_named_by_cls.insert(acc_key);
                                            if !is_static {
                                                may_own_non_bridge_inst_members
                                                    .insert((cls_site, ksym));
                                            }
                                        }
                                    } else {
                                        let partial_g = g_opt.flatten();
                                        let partial_s = s_opt.flatten();
                                        if partial_g.is_some() || partial_s.is_some() {
                                            class_accessors.push(AttachedClassAccessor {
                                                attach_inst: Some(iid),
                                                class_site: cls_site,
                                                is_static,
                                                prop: ksym,
                                                getter: partial_g,
                                                setter: partial_s,
                                            });
                                        }
                                        unsealed_named_by_cls.insert(acc_key);
                                        if !is_static {
                                            may_own_non_bridge_inst_members
                                                .insert((cls_site, ksym));
                                        }
                                    }
                                } else if is_static && ks_str == Some("prototype") {
                                    if !same_block_overwritten_props.is_empty() {
                                        unsealed_named_by_cls
                                            .extend(same_block_overwritten_props.drain());
                                    }
                                    uninterrupted_same_block_classes.clear();
                                    same_block_acc_slots.clear();
                                }
                            } else {
                                if !locked_non_cfg_props.is_empty() {
                                    if !same_block_overwritten_props.is_empty() {
                                        unsealed_named_by_cls
                                            .extend(same_block_overwritten_props.drain());
                                    }
                                    uninterrupted_same_block_classes.clear();
                                    same_block_acc_slots.clear();
                                }
                                if let Some(pf) =
                                    proto_may_cls.get(obj).or_else(|| proto_may_cls.get(&pobj))
                                {
                                    for &cs in &pf.sites {
                                        may_own_non_bridge_inst_members.insert((cs, ksym));
                                        unsealed_named_by_cls.insert(AccessorKey {
                                            class_site: cs,
                                            placement: Placement::Instance,
                                            prop: ksym,
                                        });
                                    }
                                    if pf.may_escaped_or_unknown {
                                        if escaped_cls.all_escaped {
                                            global_own_non_bridge_inst_member_syms.insert(ksym);
                                        } else if !escaped_cls.is_empty() {
                                            escaped_proto.syms.insert(ksym);
                                        }
                                        if !pf.sites.is_empty() {
                                            global_own_non_bridge_inst_member_syms.insert(ksym);
                                            unseal_escaped_attach = true;
                                        }
                                    }
                                    if pf.saturated_classes {
                                        global_own_non_bridge_inst_member_syms.insert(ksym);
                                        unsealed_all_named[0].insert(ksym);
                                    }
                                }
                                if let Some(cs) = val_cls.get(obj).or_else(|| val_cls.get(&pobj)) {
                                    for &cls_site in cs {
                                        unsealed_named_by_cls.insert(AccessorKey {
                                            class_site: cls_site,
                                            placement: Placement::Static,
                                            prop: ksym,
                                        });
                                    }
                                }
                                if saturated_val_cls.contains(obj)
                                    || saturated_val_cls.contains(&pobj)
                                {
                                    unsealed_all_named[1].insert(ksym);
                                }
                                if (may_unknown_cls.contains(obj)
                                    || may_unknown_cls.contains(&pobj))
                                    && !is_confirmed_non_class_ctor(peeled, module, *obj)
                                {
                                    unseal_escaped_attach = true;
                                }
                            }
                        } else {
                            if !locked_non_cfg_props.is_empty() {
                                if !same_block_overwritten_props.is_empty() {
                                    unsealed_named_by_cls
                                        .extend(same_block_overwritten_props.drain());
                                }
                                uninterrupted_same_block_classes.clear();
                                same_block_acc_slots.clear();
                            }
                            if let Some((cls_site, is_static)) = exact_target {
                                unsealed_dyn_by_cls.insert((cls_site, is_static));
                                if !is_static {
                                    opaque_inst_member_classes.insert(cls_site);
                                }
                            }
                            if let Some(pf) =
                                proto_may_cls.get(obj).or_else(|| proto_may_cls.get(&pobj))
                            {
                                for &cs in &pf.sites {
                                    opaque_inst_member_classes.insert(cs);
                                    unsealed_dyn_by_cls.insert((cs, false));
                                }
                                if pf.may_escaped_or_unknown {
                                    if escaped_cls.all_escaped || !pf.sites.is_empty() {
                                        global_opaque_inst_members = true;
                                    }
                                    if !escaped_cls.is_empty() {
                                        escaped_proto.opaque = true;
                                    }
                                    unseal_escaped_attach = true;
                                }
                                if pf.saturated_classes {
                                    global_opaque_inst_members = true;
                                    unsealed_all_dyn[0] = true;
                                }
                            }
                            if let Some(cs) = val_cls.get(obj).or_else(|| val_cls.get(&pobj)) {
                                for &cls_site in cs {
                                    unsealed_dyn_by_cls.insert((cls_site, true));
                                }
                            }
                            if saturated_val_cls.contains(obj) || saturated_val_cls.contains(&pobj)
                            {
                                unsealed_all_dyn[1] = true;
                            }
                            if (may_unknown_cls.contains(obj) || may_unknown_cls.contains(&pobj))
                                && !is_confirmed_non_class_ctor(peeled, module, *obj)
                            {
                                unseal_escaped_attach = true;
                            }
                        }
                    }
                    _ => {}
                }
            }
            if !same_block_overwritten_props.is_empty() {
                unsealed_named_by_cls.extend(same_block_overwritten_props.drain());
            }
        }
    }

    {
        let mut cur_idx = 0usize;
        class_accessors.retain(|a| {
            let keep = !overwritten_closed_acc_indices.contains(&cur_idx)
                && (a.getter.is_some() || a.setter.is_some());
            cur_idx += 1;
            keep
        });
    }

    let mut live_attach_insts: DetHashSet<InstId> = DetHashSet::default();
    for a in &class_accessors {
        let Some(att_iid) = a.attach_inst else {
            continue;
        };
        live_attach_insts.insert(att_iid);
        let st_idx = usize::from(a.is_static);
        let ak = AccessorKey {
            class_site: a.class_site,
            placement: Placement::from_is_static(a.is_static),
            prop: a.prop,
        };
        let is_def = a.is_static || definite_accessor_attach_insts.contains(&att_iid);
        if !is_def
            || unsealed_all_dyn[st_idx]
            || unsealed_dyn_by_cls.contains(&(a.class_site, a.is_static))
            || unsealed_all_named[st_idx].contains(&a.prop)
            || unsealed_named_by_cls.contains(&ak)
            || (unseal_escaped_attach && escaped_cls.contains(a.class_site))
        {
            sealed_accessor_attach_insts.remove(&att_iid);
        }
    }
    sealed_accessor_attach_insts.retain(|iid| live_attach_insts.contains(iid));

    let mut view_fn_work: Vec<FuncId> = view_related_funcs.iter().copied().collect();
    view_fn_work.sort_unstable_by_key(|f| f.raw());
    close_view_related_funcs(peeled, module, &mut view_related_funcs, view_fn_work);

    let mut sorted_view_class_sites: Vec<InstId> = view_class_sites.iter().copied().collect();
    sorted_view_class_sites.sort_unstable_by_key(|id| id.raw());
    for view_cs in sorted_view_class_sites {
        let resolved = v2_scan.resolved_monitor_funcs(module, view_cs);
        if resolved.is_empty() {
            continue;
        }
        let list = view_lifecycle_methods.entry(view_cs).or_default();
        let mut seen_entries: DetHashSet<(Sym, FuncId)> =
            list.iter().map(|e| (e.prop, e.func)).collect();
        for (msym, mfid) in resolved {
            if seen_entries.insert((msym, mfid)) {
                list.push(ViewLifecycleEntry {
                    prop: msym,
                    func: mfid,
                    takes_params_obj: false,
                });
            }
        }
    }

    CollectedAccessors {
        class_accessors,
        sealed_accessor_attach_insts,
        definite_accessor_attach_insts,
        own_non_bridge_inst_members,
        may_own_non_bridge_inst_members,
        global_own_non_bridge_inst_member_syms,
        opaque_inst_member_classes,
        global_opaque_inst_members,
        escaped_proto,
        view_related_funcs,
        view_inst_func_owners,
        saturated_view_inst_funcs,
        view_lifecycle_methods,
    }
}

pub(crate) struct NonViewOwnerInputs<'a> {
    pub(crate) peeled: &'a PeeledVals,
    pub(crate) module: &'a Module,
    pub(crate) links: &'a ModuleLinkTable,
    pub(crate) lex_env: &'a StaticLexEnvIndex,
    pub(crate) ns_carriers: &'a NamespaceCarrierIndex,
    pub(crate) class_sites_ordered: &'a [super::hierarchy::OrderedClassSite],
    pub(crate) view_class_sites: &'a HashSet<InstId>,
    pub(crate) escaped_cls: &'a EscapedClasses,
    pub(crate) proto_to_cls: &'a HashMap<ValueId, InstId>,
    pub(crate) proto_may_cls: &'a DetHashMap<ValueId, ProtoMayFact>,
    pub(crate) val_cls: &'a HashMap<ValueId, Vec<InstId>>,
    pub(crate) saturated_val_cls: &'a HashSet<ValueId>,
    pub(crate) overflow_cls_sites: &'a [InstId],
    pub(crate) decorator_bookkeeping_calls: &'a HashSet<InstId>,
    pub(crate) non_escaping_define_property_calls: &'a HashSet<InstId>,
    pub(crate) define_property_accessors: &'a [AttachedClassAccessor],
    pub(crate) define_property_methods: &'a BTreeMap<(InstId, Sym), Vec<FuncId>>,
    pub(crate) overflow_define_property_groups:
        &'a [super::arkui_v2::OverflowDefinePropertyGroup],
    pub(crate) skip_func: Option<FuncId>,
}

/// Compute all View-attached [`FuncId`]s (and their nested lexical closures) that are
/// **also** attached to a non-View class/prototype/receiver or escape as a standalone
/// non-method callable (`O(|Module|)`, `0` recursion, `N20` deterministic).
#[must_use]
pub(crate) fn compute_non_view_owned_funcs(
    inp: &NonViewOwnerInputs<'_>,
) -> (HashSet<FuncId>, HashSet<FuncId>) {
    if inp.view_class_sites.is_empty() {
        return (HashSet::new(), HashSet::new());
    }
    let module = inp.module;
    let peeled = inp.peeled;
    let links = inp.links;
    let lex_env = inp.lex_env;
    let ns_carriers = inp.ns_carriers;
    let view_class_sites = inp.view_class_sites;
    let proto_to_cls = inp.proto_to_cls;
    let proto_may_cls = inp.proto_may_cls;
    let has_any_escaped_view = inp.escaped_cls.all_escaped
        || inp
            .escaped_cls
            .sites
            .iter()
            .any(|cs| view_class_sites.contains(cs));
    let has_overflow_view_cls = inp
        .overflow_cls_sites
        .iter()
        .any(|s| view_class_sites.contains(s));

    let is_dynamic_this_body_func = |fid: FuncId| -> bool {
        module.func(fid).is_some_and(|fd| {
            !fd.is_external
                && !fd.blocks.is_empty()
                && !matches!(fd.kind, FunctionKind::Arrow | FunctionKind::AsyncArrow)
        })
    };
    let is_strict_view_proto = |obj: ValueId| -> bool {
        let pobj = peeled.get(obj);
        let exact_view = proto_to_cls
            .get(&obj)
            .or_else(|| proto_to_cls.get(&pobj))
            .is_some_and(|cs| view_class_sites.contains(cs));
        exact_view
            && proto_may_cls
                .get(&obj)
                .or_else(|| proto_may_cls.get(&pobj))
                .is_none_or(|pf| {
                    !pf.may_escaped_or_unknown
                        && !pf.saturated_classes
                        && pf.sites.iter().all(|s| view_class_sites.contains(s))
                })
    };
    let may_touch_view_proto = |obj: ValueId| -> bool {
        let pobj = peeled.get(obj);
        if proto_to_cls
            .get(&obj)
            .or_else(|| proto_to_cls.get(&pobj))
            .is_some_and(|cs| view_class_sites.contains(cs))
        {
            return true;
        }
        if let Some(pf) = proto_may_cls.get(&obj).or_else(|| proto_may_cls.get(&pobj))
            && (pf.saturated_classes
                || (pf.may_escaped_or_unknown && has_any_escaped_view)
                || pf.sites.iter().any(|s| view_class_sites.contains(s)))
        {
            return true;
        }
        if has_overflow_view_cls
            && (inp.saturated_val_cls.contains(&obj) || inp.saturated_val_cls.contains(&pobj))
        {
            return true;
        }
        inp.val_cls
            .get(&obj)
            .or_else(|| inp.val_cls.get(&pobj))
            .is_some_and(|cs| cs.iter().any(|s| view_class_sites.contains(s)))
    };

    let mut direct_or_proto_view_funcs: HashSet<FuncId> = HashSet::new();
    let mut raw_non_view_funcs: HashSet<FuncId> = HashSet::new();
    let mut view_proto_methods: DetHashMap<(InstId, Sym), Vec<FuncId>> = DetHashMap::default();

    for site in inp.class_sites_ordered {
        let cls_site = site.cls_site;
        let ctor = site.ctor;
        let is_view_cls = view_class_sites.contains(&cls_site);
        if is_view_cls {
            direct_or_proto_view_funcs.insert(ctor);
        } else {
            raw_non_view_funcs.insert(ctor);
        }
        let Some(cls_inst) = module.inst(cls_site) else {
            continue;
        };
        cls_inst.op.for_each_class_member(module, |m| {
            let member_fid = match m.value {
                ClassMemberValue::Method { func, .. } => Some(func),
                ClassMemberValue::Value(cid) => match module.consts.get(cid) {
                    Some(ConstView::MethodRef { func, .. }) => Some(func),
                    _ => None,
                },
            };
            let Some(func) = member_fid else {
                return;
            };
            if is_view_cls && !m.is_static {
                direct_or_proto_view_funcs.insert(func);
                if let ConstPropKey::Sym(msym) = resolve_class_member_key(module, m.key, m.key_sym)
                {
                    view_proto_methods
                        .entry((cls_site, msym))
                        .or_default()
                        .push(func);
                }
            } else {
                if is_view_cls {
                    direct_or_proto_view_funcs.insert(func);
                }
                raw_non_view_funcs.insert(func);
            }
        });
    }

    for acc in inp.define_property_accessors {
        let is_view_inst = view_class_sites.contains(&acc.class_site) && !acc.is_static;
        for fn_id in [acc.getter, acc.setter].into_iter().flatten() {
            if is_view_inst {
                direct_or_proto_view_funcs.insert(fn_id);
            } else {
                if view_class_sites.contains(&acc.class_site) {
                    direct_or_proto_view_funcs.insert(fn_id);
                }
                raw_non_view_funcs.insert(fn_id);
            }
        }
    }
    for (&(cls_site, msym), fids) in inp.define_property_methods {
        let is_view_cls = view_class_sites.contains(&cls_site);
        for &fn_id in fids {
            if is_view_cls {
                direct_or_proto_view_funcs.insert(fn_id);
                view_proto_methods
                    .entry((cls_site, msym))
                    .or_default()
                    .push(fn_id);
            } else {
                raw_non_view_funcs.insert(fn_id);
            }
        }
    }
    let mut ov_dyn_methods: Vec<Box<[FuncId]>> =
        Vec::with_capacity(inp.overflow_define_property_groups.len());
    let mut ov_view_groups_by_sym: DetHashMap<Sym, Vec<usize>> = DetHashMap::default();
    for (gi, grp) in inp.overflow_define_property_groups.iter().enumerate() {
        let mut has_view_inst = false;
        let mut has_non_view_inst = false;
        for t in &grp.inst_targets {
            if view_class_sites.contains(&t.class_site) {
                has_view_inst = true;
            } else {
                has_non_view_inst = true;
            }
        }
        let has_view_static = grp
            .static_targets
            .iter()
            .any(|t| view_class_sites.contains(&t.class_site));
        let has_any_static = !grp.static_targets.is_empty();
        if has_view_inst || has_view_static {
            for &fn_id in grp.getters.iter().chain(grp.setters.iter()) {
                direct_or_proto_view_funcs.insert(fn_id);
            }
        }
        if has_non_view_inst || has_any_static {
            for &fn_id in grp.getters.iter().chain(grp.setters.iter()) {
                raw_non_view_funcs.insert(fn_id);
            }
        }
        if has_view_inst {
            for &fn_id in grp.methods.iter() {
                direct_or_proto_view_funcs.insert(fn_id);
            }
        }
        if has_non_view_inst || has_any_static {
            for &fn_id in grp.methods.iter() {
                raw_non_view_funcs.insert(fn_id);
            }
        }
        let dyn_ms: Box<[FuncId]> = if has_view_inst && !grp.methods.is_empty() {
            grp.methods
                .iter()
                .copied()
                .filter(|&f| is_dynamic_this_body_func(f))
                .collect::<Vec<FuncId>>()
                .into_boxed_slice()
        } else {
            Box::new([])
        };
        let active_view_methods = !dyn_ms.is_empty();
        if active_view_methods {
            for t in &grp.inst_targets {
                if view_class_sites.contains(&t.class_site) {
                    let list = ov_view_groups_by_sym.entry(t.prop).or_default();
                    if list.last() != Some(&gi) {
                        list.push(gi);
                    }
                }
            }
        }
        ov_dyn_methods.push(dyn_ms);
    }

    // Identify clean `Object.defineProperty(StrictView.prototype, "prop", desc)` descriptor objects.
    let mut clean_view_desc_objs: HashSet<ValueId> = HashSet::new();
    let mut clean_def_prop_calls: HashSet<InstId> = HashSet::new();
    for &iid in inp
        .decorator_bookkeeping_calls
        .iter()
        .chain(inp.non_escaping_define_property_calls.iter())
    {
        if let Some(Op::Call { args, .. }) = module.inst(iid).map(|i| &i.op)
            && args.len() >= 3
            && is_strict_view_proto(args[0])
        {
            let pdesc = peeled.get(args[2]);
            if matches!(
                module.value(pdesc).and_then(|v| match v.def {
                    ValueDef::Inst(di) => module.inst(di).map(|i| &i.op),
                    _ => None,
                }),
                Some(Op::AllocObject { .. })
            ) {
                clean_view_desc_objs.insert(pdesc);
                clean_def_prop_calls.insert(iid);
            }
        }
    }
    if !clean_view_desc_objs.is_empty() {
        for (fi, fd) in module.functions.iter().enumerate() {
            let fid = FuncId::new(fi as u32);
            if Some(fid) == inp.skip_func
                || fd.role == FuncRole::SyntheticHarness
                || fd.blocks.is_empty()
            {
                continue;
            }
            for &b in &fd.blocks {
                let Some(bb) = module.block(b) else { continue };
                for &iid in &bb.insts {
                    let Some(inst) = module.inst(iid) else {
                        continue;
                    };
                    inst.op.for_each_operand(|ov| {
                        let pov = peeled.get(ov);
                        if !clean_view_desc_objs.contains(&pov) {
                            return;
                        }
                        let desc_ok = match &inst.op {
                            Op::Mov { .. }
                            | Op::CheckCast { .. }
                            | Op::ThrowUndefinedIfHole { .. }
                            | Op::ThrowUndefinedIfHoleWithName { .. } => true,
                            Op::StoreProp {
                                object,
                                name,
                                value,
                            }
                            | Op::StoreOwnPropName {
                                object,
                                name,
                                value,
                                ..
                            }
                            | Op::DefineMethod {
                                object,
                                name,
                                func: value,
                                ..
                            } => {
                                peeled.get(*object) == pov
                                    && peeled.get(*value) != pov
                                    && matches!(
                                        module.sym.resolve(*name),
                                        Some(
                                            "get"
                                                | "set"
                                                | "value"
                                                | "enumerable"
                                                | "configurable"
                                                | "writable"
                                        )
                                    )
                            }
                            Op::Call {
                                callee, this, args, ..
                            } if clean_def_prop_calls.contains(&iid) => {
                                peeled.get(*callee) != pov
                                    && this.is_none_or(|t| peeled.get(t) != pov)
                                    && args
                                        .iter()
                                        .enumerate()
                                        .all(|(idx, &a)| idx == 2 || peeled.get(a) != pov)
                            }
                            _ => false,
                        };
                        if !desc_ok {
                            clean_view_desc_objs.remove(&pov);
                        }
                    });
                }
            }
        }
    }

    // Seed and propagate all dynamic-`this` callable carriers across the module (`O(|Module|)`).
    #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
    enum NonViewCallableItem {
        Func(FuncId),
        OverflowInstSym(Sym),
    }

    let mut fn_builder: SlotFlowBuilder<May<NonViewCallableItem>> = SlotFlowBuilder::new();
    let mut has_any_fn_seed = false;
    let mut carriers: Vec<(ClassId, InstId)> = Vec::new();
    let mut has_dyn_glob = false;

    for (vi, vdata) in module.values.iter().enumerate() {
        if let ValueDef::Const(cid) = vdata.def
            && let Some(ConstView::MethodRef { func, .. }) = module.consts.get(cid)
            && is_dynamic_this_body_func(func)
        {
            let vid = ValueId::new(vi as u32);
            has_any_fn_seed = true;
            fn_builder.seed_base_value(vid, May::singleton(NonViewCallableItem::Func(func)));
        }
    }

    // Pre-collect direct prototype method stores into `view_proto_methods` so `Plain.prototype.m = View.prototype.m`
    // is also tracked through `LoadProp(View.prototype, "m")`.
    for (fi, fd) in module.functions.iter().enumerate() {
        let fid = FuncId::new(fi as u32);
        if Some(fid) == inp.skip_func
            || fd.role == FuncRole::SyntheticHarness
            || fd.blocks.is_empty()
        {
            continue;
        }
        for &b in &fd.blocks {
            let Some(bb) = module.block(b) else { continue };
            for &iid in &bb.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                let prop_and_val = match &inst.op {
                    Op::DefineMethod {
                        object,
                        name,
                        func: mval,
                        ..
                    }
                    | Op::StoreProp {
                        object,
                        name,
                        value: mval,
                    }
                    | Op::StoreOwnPropName {
                        object,
                        name,
                        value: mval,
                        ..
                    } => Some((*object, *name, *mval)),
                    Op::StorePropDyn {
                        object,
                        key,
                        value: mval,
                    }
                    | Op::StoreOwnPropDyn {
                        object,
                        key,
                        value: mval,
                        ..
                    } => const_string_sym(module, peeled.mov(*key))
                        .map(|ksym| (*object, ksym, *mval)),
                    _ => None,
                };
                if let Some((object, name, mval)) = prop_and_val
                    && let Some(mfid) = peel_closure_func_with_policy(
                        module,
                        peeled.get(mval),
                        CarrierPolicy::METHOD_OR_CLOSURE,
                    )
                {
                    let pobj = peeled.get(object);
                    if let Some(&cs) = proto_to_cls
                        .get(&object)
                        .or_else(|| proto_to_cls.get(&pobj))
                        && view_class_sites.contains(&cs)
                    {
                        view_proto_methods.entry((cs, name)).or_default().push(mfid);
                    }
                    if let Some(pf) = proto_may_cls
                        .get(&object)
                        .or_else(|| proto_may_cls.get(&pobj))
                    {
                        for &cs in &pf.sites {
                            if view_class_sites.contains(&cs) {
                                view_proto_methods.entry((cs, name)).or_default().push(mfid);
                            }
                        }
                    }
                }
            }
        }
    }
    for list in view_proto_methods.values_mut() {
        list.retain(|&f| is_dynamic_this_body_func(f));
        list.sort_unstable_by_key(|f| f.raw());
        list.dedup();
    }
    let mut view_inst_methods_by_sym: DetHashMap<Sym, Vec<FuncId>> = DetHashMap::default();
    for (&(_, msym), fids) in &view_proto_methods {
        if !fids.is_empty() {
            view_inst_methods_by_sym
                .entry(msym)
                .or_default()
                .extend_from_slice(fids);
        }
    }
    for list in view_inst_methods_by_sym.values_mut() {
        list.sort_unstable_by_key(|f| f.raw());
        list.dedup();
    }
    let mut direct_inst_method_load_recv: DetHashMap<ValueId, ValueId> = DetHashMap::default();

    let build_prop_fn_seed =
        |funcs: &[FuncId], overflow_sym: Option<Sym>| -> May<NonViewCallableItem> {
            let mut fact: May<NonViewCallableItem> = May::empty();
            for &f in funcs {
                let _ = fact.insert_capped(
                    NonViewCallableItem::Func(f),
                    MAX_CALLABLE_TARGETS,
                    OpenFlags::OVERFLOW,
                );
            }
            if let Some(osym) = overflow_sym {
                let _ = fact.insert_capped(
                    NonViewCallableItem::OverflowInstSym(osym),
                    MAX_CALLABLE_TARGETS,
                    OpenFlags::OVERFLOW,
                );
            }
            fact
        };

    const MAX_SEED_FUNCS_PER_PROP_LOAD: usize = MAX_CALLABLE_TARGETS - 1;

    for (fi, fd) in module.functions.iter().enumerate() {
        let fid = FuncId::new(fi as u32);
        if Some(fid) == inp.skip_func
            || fd.role == FuncRole::SyntheticHarness
            || fd.blocks.is_empty()
        {
            continue;
        }
        let f_cid = links.func_class(fid).unwrap_or(fd.class_id);
        for &b in &fd.blocks {
            let Some(bb) = module.block(b) else { continue };
            for &iid in &bb.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                match &inst.op {
                    Op::DefineFunc { body, .. } => {
                        if let Some(r) = inst.result
                            && is_dynamic_this_body_func(*body)
                        {
                            has_any_fn_seed = true;
                            fn_builder.seed_base_value(
                                r,
                                May::singleton(NonViewCallableItem::Func(*body)),
                            );
                        }
                    }
                    Op::AllocClosure { func }
                    | Op::CreateGenerator { func }
                    | Op::CreateAsyncGenerator { func } => {
                        if let Some(r) = inst.result
                            && let Some(bf) = peel_callable_func(module, peeled.get(*func))
                            && is_dynamic_this_body_func(bf)
                        {
                            has_any_fn_seed = true;
                            fn_builder
                                .seed_base_value(r, May::singleton(NonViewCallableItem::Func(bf)));
                        }
                    }
                    Op::DefineMethod { func, .. } => {
                        if let Some(r) = inst.result
                            && let Some(bf) = peel_closure_func_with_policy(
                                module,
                                peeled.get(*func),
                                CarrierPolicy::METHOD_OR_CLOSURE,
                            )
                            && is_dynamic_this_body_func(bf)
                        {
                            has_any_fn_seed = true;
                            fn_builder
                                .seed_base_value(r, May::singleton(NonViewCallableItem::Func(bf)));
                        }
                    }
                    Op::LoadProp { object, name } => {
                        if let Some(r) = inst.result {
                            let pobj = peeled.get(*object);
                            let pf_opt = proto_may_cls
                                .get(object)
                                .or_else(|| proto_may_cls.get(&pobj));
                            let ov_gis = ov_view_groups_by_sym
                                .get(name)
                                .map_or(&[][..], Vec::as_slice);
                            let mut funcs: Vec<FuncId> = Vec::new();
                            let mut overflow_sym: Option<Sym> = None;
                            if let Some(pf) = pf_opt {
                                'pf_prop_loop: for &cs in &pf.sites {
                                    if let Some(fids) = view_proto_methods.get(&(cs, *name)) {
                                        for &f in fids {
                                            if funcs.contains(&f) {
                                                continue;
                                            }
                                            if funcs.len() < MAX_SEED_FUNCS_PER_PROP_LOAD {
                                                funcs.push(f);
                                            } else {
                                                overflow_sym = Some(*name);
                                                break 'pf_prop_loop;
                                            }
                                        }
                                    }
                                    if !ov_gis.is_empty() && view_class_sites.contains(&cs) {
                                        let target = super::arkui_v2::ClassPropTarget {
                                            class_site: cs,
                                            prop: *name,
                                        };
                                        for &gi in ov_gis {
                                            if inp.overflow_define_property_groups[gi]
                                                .inst_targets
                                                .binary_search(&target)
                                                .is_ok()
                                            {
                                                for &f in &ov_dyn_methods[gi] {
                                                    if funcs.contains(&f) {
                                                        continue;
                                                    }
                                                    if funcs.len() < MAX_SEED_FUNCS_PER_PROP_LOAD {
                                                        funcs.push(f);
                                                    } else {
                                                        overflow_sym = Some(*name);
                                                        break 'pf_prop_loop;
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            let is_strict_proto_only = (proto_to_cls.contains_key(object)
                                || proto_to_cls.contains_key(&pobj))
                                && pf_opt.is_none_or(|pf| {
                                    !pf.may_escaped_or_unknown && !pf.saturated_classes
                                });
                            let inst_fids = view_inst_methods_by_sym
                                .get(name)
                                .map_or(&[][..], Vec::as_slice);
                            if !is_strict_proto_only
                                && funcs.is_empty()
                                && overflow_sym.is_none()
                                && ns_carriers
                                    .resolve_export_lookup(peeled, module, links, &inst.op)
                                    .is_some()
                            {
                                carriers.push((f_cid, iid));
                            } else if !inst_fids.is_empty() || !ov_gis.is_empty() {
                                if pf_opt.is_none() {
                                    direct_inst_method_load_recv.insert(r, pobj);
                                }
                                if overflow_sym.is_none() {
                                    'inst_prop_loop: for f in inst_fids.iter().copied().chain(
                                        ov_gis
                                            .iter()
                                            .flat_map(|&gi| ov_dyn_methods[gi].iter().copied()),
                                    ) {
                                        if funcs.contains(&f) {
                                            continue;
                                        }
                                        if funcs.len() < MAX_SEED_FUNCS_PER_PROP_LOAD {
                                            funcs.push(f);
                                        } else {
                                            overflow_sym = Some(*name);
                                            break 'inst_prop_loop;
                                        }
                                    }
                                }
                            }
                            if !funcs.is_empty() || overflow_sym.is_some() {
                                has_any_fn_seed = true;
                                fn_builder
                                    .seed_base_value(r, build_prop_fn_seed(&funcs, overflow_sym));
                            }
                        }
                    }
                    Op::LoadPropDyn { object, key } => {
                        if let Some(r) = inst.result {
                            let pobj = peeled.get(*object);
                            let ksym_opt = const_string_sym(module, peeled.mov(*key));
                            let pf_opt = proto_may_cls
                                .get(object)
                                .or_else(|| proto_may_cls.get(&pobj));
                            let mut funcs: Vec<FuncId> = Vec::new();
                            let mut overflow_sym: Option<Sym> = None;
                            if let (Some(ksym), Some(pf)) = (ksym_opt, pf_opt) {
                                let ov_gis = ov_view_groups_by_sym
                                    .get(&ksym)
                                    .map_or(&[][..], Vec::as_slice);
                                'pf_dyn_loop: for &cs in &pf.sites {
                                    if let Some(fids) = view_proto_methods.get(&(cs, ksym)) {
                                        for &f in fids {
                                            if funcs.contains(&f) {
                                                continue;
                                            }
                                            if funcs.len() < MAX_SEED_FUNCS_PER_PROP_LOAD {
                                                funcs.push(f);
                                            } else {
                                                overflow_sym = Some(ksym);
                                                break 'pf_dyn_loop;
                                            }
                                        }
                                    }
                                    if !ov_gis.is_empty() && view_class_sites.contains(&cs) {
                                        let target = super::arkui_v2::ClassPropTarget {
                                            class_site: cs,
                                            prop: ksym,
                                        };
                                        for &gi in ov_gis {
                                            if inp.overflow_define_property_groups[gi]
                                                .inst_targets
                                                .binary_search(&target)
                                                .is_ok()
                                            {
                                                for &f in &ov_dyn_methods[gi] {
                                                    if funcs.contains(&f) {
                                                        continue;
                                                    }
                                                    if funcs.len() < MAX_SEED_FUNCS_PER_PROP_LOAD {
                                                        funcs.push(f);
                                                    } else {
                                                        overflow_sym = Some(ksym);
                                                        break 'pf_dyn_loop;
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            let is_strict_proto_only = ksym_opt.is_some()
                                && (proto_to_cls.contains_key(object)
                                    || proto_to_cls.contains_key(&pobj))
                                && pf_opt.is_none_or(|pf| {
                                    !pf.may_escaped_or_unknown && !pf.saturated_classes
                                });
                            if !is_strict_proto_only
                                && funcs.is_empty()
                                && overflow_sym.is_none()
                                && ns_carriers
                                    .resolve_export_lookup(peeled, module, links, &inst.op)
                                    .is_some()
                            {
                                carriers.push((f_cid, iid));
                            } else if let Some(ksym) = ksym_opt {
                                let inst_fids = view_inst_methods_by_sym
                                    .get(&ksym)
                                    .map_or(&[][..], Vec::as_slice);
                                let ov_gis = ov_view_groups_by_sym
                                    .get(&ksym)
                                    .map_or(&[][..], Vec::as_slice);
                                if !inst_fids.is_empty() || !ov_gis.is_empty() {
                                    if pf_opt.is_none() {
                                        direct_inst_method_load_recv.insert(r, pobj);
                                    }
                                    if overflow_sym.is_none() {
                                        'inst_dyn_loop: for f in inst_fids.iter().copied().chain(
                                            ov_gis
                                                .iter()
                                                .flat_map(|&gi| ov_dyn_methods[gi].iter().copied()),
                                        ) {
                                            if funcs.contains(&f) {
                                                continue;
                                            }
                                            if funcs.len() < MAX_SEED_FUNCS_PER_PROP_LOAD {
                                                funcs.push(f);
                                            } else {
                                                overflow_sym = Some(ksym);
                                                break 'inst_dyn_loop;
                                            }
                                        }
                                    }
                                }
                            }
                            if !funcs.is_empty() || overflow_sym.is_some() {
                                has_any_fn_seed = true;
                                fn_builder
                                    .seed_base_value(r, build_prop_fn_seed(&funcs, overflow_sym));
                            }
                        }
                    }
                    Op::Mov { .. }
                    | Op::CheckCast { .. }
                    | Op::ThrowUndefinedIfHole { .. }
                    | Op::ThrowUndefinedIfHoleWithName { .. }
                    | Op::LoadModuleVar { .. }
                    | Op::TryGetGlobal { .. } => {
                        if inst.result.is_some() {
                            carriers.push((f_cid, iid));
                        }
                    }
                    Op::Phi { entries } if !entries.is_empty() && inst.result.is_some() => {
                        carriers.push((f_cid, iid));
                    }
                    Op::PutLexVar { kind, .. } if *kind != LexEnvKind::Patch => {
                        carriers.push((f_cid, iid));
                    }
                    Op::GetLexVar { kind, .. }
                        if *kind != LexEnvKind::Patch && inst.result.is_some() =>
                    {
                        carriers.push((f_cid, iid));
                    }
                    Op::StoreModuleVar { .. }
                    | Op::StoreGlobal { .. }
                    | Op::StoreGlobalRecord { .. }
                    | Op::TryStoreGlobal { .. } => {
                        carriers.push((f_cid, iid));
                    }
                    Op::StorePropDyn { object, key, .. }
                    | Op::StoreOwnPropDyn { object, key, .. }
                        if super::view_methods::is_global_obj_val(module, peeled.mov(*object))
                            && const_string_sym(module, peeled.mov(*key)).is_none() =>
                    {
                        has_dyn_glob = true;
                    }
                    _ => {}
                }
            }
        }
    }

    let roots = peeled.guard_roots();
    let val_fns: SlotFlow<May<NonViewCallableItem>> = if !has_any_fn_seed {
        SlotFlow::default()
    } else {
        fn_builder.set_has_dynamic_global_store(has_dyn_glob);
        for &(cid, iid) in &carriers {
            let Some(inst) = module.inst(iid) else {
                continue;
            };
            if fn_builder.add_standard_inst(module, links, lex_env, roots, cid, iid, inst, true) {
                continue;
            }
            if matches!(inst.op, Op::LoadProp { .. } | Op::LoadPropDyn { .. })
                && let Some(r) = inst.result
                && let Some(lu) = ns_carriers.resolve_export_lookup(peeled, module, links, &inst.op)
            {
                fn_builder.add_export_slots_load(lu.slots.as_slice(), lu.ext_unresolved, r);
            }
        }
        let domain: MayDomain<NonViewCallableItem> =
            MayDomain::closed_world(MAX_CALLABLE_TARGETS).with_ungrounded_flags(OpenFlags::ESCAPED);
        fn_builder.solve(module, roots, &domain)
    };

    let expand_callable_item =
        |item: NonViewCallableItem,
         target: &mut HashSet<FuncId>,
         seen_syms: &mut DetHashSet<Sym>,
         seen_ov_groups: &mut BitSet| match item {
            NonViewCallableItem::Func(f) => {
                target.insert(f);
            }
            NonViewCallableItem::OverflowInstSym(osym) => {
                if seen_syms.insert(osym) {
                    if let Some(fids) = view_inst_methods_by_sym.get(&osym) {
                        target.extend(fids.iter().copied());
                    }
                    if let Some(gis) = ov_view_groups_by_sym.get(&osym) {
                        for &gi in gis {
                            if !seen_ov_groups.contains(gi) {
                                seen_ov_groups.set(gi);
                                target.extend(ov_dyn_methods[gi].iter().copied());
                            }
                        }
                    }
                }
            }
        };

    let mut expanded_overflow_syms: DetHashSet<Sym> = DetHashSet::default();
    let mut expanded_ov_groups = BitSet::new(ov_dyn_methods.len());
    let mut expanded_proto_view_syms: DetHashSet<Sym> = DetHashSet::default();
    let mut expanded_proto_view_ov_groups = BitSet::new(ov_dyn_methods.len());
    let mut seeded_overflow_proto_view_funcs = false;

    let overflow_items = val_fns.collect_items_reaching_overflow();
    for &item in &overflow_items {
        expand_callable_item(
            item,
            &mut raw_non_view_funcs,
            &mut expanded_overflow_syms,
            &mut expanded_ov_groups,
        );
    }

    let const_methods = erek_ir::consts::ConstMethodIndex::build(&module.consts);
    let mut visited_consts = BitSet::new(module.consts.len());
    let mut expand_const_methods = |cid: ConstId, non_view: &mut HashSet<FuncId>| {
        let cidx = cid.index();
        if !visited_consts.contains(cidx) {
            visited_consts.set(cidx);
            for &mf in const_methods.get(cid) {
                if is_dynamic_this_body_func(mf) {
                    non_view.insert(mf);
                }
            }
        }
    };

    for (fi, fd) in module.functions.iter().enumerate() {
        let fid = FuncId::new(fi as u32);
        if Some(fid) == inp.skip_func
            || fd.role == FuncRole::SyntheticHarness
            || fd.blocks.is_empty()
        {
            continue;
        }
        let f_cid = links.func_class(fid).unwrap_or(fd.class_id);
        for &b in &fd.blocks {
            let Some(bb) = module.block(b) else { continue };
            for &iid in &bb.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                if matches!(inst.op, Op::DefineClass(_) | Op::DefineSendableClass(_)) {
                    continue;
                }
                let is_clean_desc_alloc = matches!(inst.op, Op::AllocObject { .. })
                    && inst
                        .result
                        .is_some_and(|r| clean_view_desc_objs.contains(&peeled.get(r)));
                if !is_clean_desc_alloc {
                    inst.op.for_each_const_id(|cid| {
                        expand_const_methods(cid, &mut raw_non_view_funcs);
                    });
                }
                inst.op.for_each_operand(|ov| {
                    if !is_clean_desc_alloc
                        && let Some(ValueDef::Const(cid)) = module.value(ov).map(|v| v.def)
                        && module.consts.is_composite(cid)
                    {
                        expand_const_methods(cid, &mut raw_non_view_funcs);
                    }
                    let pov = peeled.get(ov);
                    let Some(fact) = val_fns
                        .value_peeled(roots, ov)
                        .filter(|f| f.has_any_candidate())
                    else {
                        return;
                    };
                    let touches_view_proto = match &inst.op {
                        Op::DefineMethod {
                            object, func: mval, ..
                        }
                        | Op::StoreProp {
                            object,
                            value: mval,
                            ..
                        }
                        | Op::StoreOwnPropName {
                            object,
                            value: mval,
                            ..
                        } => *mval == ov && *object != ov && may_touch_view_proto(*object),
                        Op::StorePropDyn {
                            object,
                            key,
                            value: mval,
                        }
                        | Op::StoreOwnPropDyn {
                            object,
                            key,
                            value: mval,
                            ..
                        } => {
                            *mval == ov
                                && *object != ov
                                && *key != ov
                                && may_touch_view_proto(*object)
                        }
                        Op::DefineGetterSetterByValue {
                            obj,
                            key,
                            getter,
                            setter,
                            ..
                        } => {
                            *obj != ov
                                && *key != ov
                                && (*getter == ov || *setter == ov)
                                && may_touch_view_proto(*obj)
                        }
                        _ => false,
                    };
                    if touches_view_proto {
                        for &item in fact.known.as_slice() {
                            expand_callable_item(
                                item,
                                &mut direct_or_proto_view_funcs,
                                &mut expanded_proto_view_syms,
                                &mut expanded_proto_view_ov_groups,
                            );
                        }
                        if fact.has_overflow() && !seeded_overflow_proto_view_funcs {
                            seeded_overflow_proto_view_funcs = true;
                            for &item in &overflow_items {
                                expand_callable_item(
                                    item,
                                    &mut direct_or_proto_view_funcs,
                                    &mut expanded_proto_view_syms,
                                    &mut expanded_proto_view_ov_groups,
                                );
                            }
                        }
                    }
                    let safe =
                        match &inst.op {
                            Op::Mov { .. }
                            | Op::CheckCast { .. }
                            | Op::Phi { .. }
                            | Op::ThrowUndefinedIfHole { .. }
                            | Op::ThrowUndefinedIfHoleWithName { .. }
                            | Op::ThrowIfNotObject { .. }
                            | Op::Compare { .. }
                            | Op::UnaryOp { .. }
                            | Op::BinaryOp { .. }
                            | Op::TestProp { .. }
                            | Op::CondBranch { .. }
                            | Op::Branch { .. }
                            | Op::Switch(_) => true,
                            Op::AllocClosure { func }
                            | Op::CreateGenerator { func }
                            | Op::CreateAsyncGenerator { func } => *func == ov,
                            Op::PutLexVar { value, kind, .. } => {
                                *value == ov && *kind != LexEnvKind::Patch
                            }
                            Op::StoreModuleVar { index, value } if *value == ov => {
                                let sr = ModuleSlotRef {
                                    class_id: f_cid,
                                    slot: *index,
                                };
                                links.has_multi_record_esm()
                                    && !links.is_module_slot_dynamically_imported(sr)
                                    && !ns_carriers.is_open_exported_slot(sr)
                            }
                            Op::DefineMethod {
                                object,
                                name,
                                func: mval,
                                ..
                            }
                            | Op::StoreProp {
                                object,
                                name,
                                value: mval,
                            }
                            | Op::StoreOwnPropName {
                                object,
                                name,
                                value: mval,
                                ..
                            } if *mval == ov && *object != ov => {
                                module.sym.resolve(*name) != Some("__proto__")
                                    && (is_strict_view_proto(*object)
                                        || clean_view_desc_objs.contains(&peeled.get(*object)))
                            }
                            Op::StorePropDyn {
                                object,
                                key,
                                value: mval,
                            }
                            | Op::StoreOwnPropDyn {
                                object,
                                key,
                                value: mval,
                                ..
                            } if *mval == ov && *object != ov && *key != ov => {
                                const_string_sym(module, peeled.mov(*key))
                                    .is_some_and(|ks| module.sym.resolve(ks) != Some("__proto__"))
                                    && is_strict_view_proto(*object)
                            }
                            Op::DefineGetterSetterByValue {
                                obj,
                                key,
                                getter,
                                setter,
                                ..
                            } if *obj != ov && *key != ov && (*getter == ov || *setter == ov) => {
                                const_string_sym(module, peeled.mov(*key))
                                    .is_some_and(|ks| module.sym.resolve(ks) != Some("__proto__"))
                                    && is_strict_view_proto(*obj)
                            }
                            Op::Call {
                                callee,
                                this: Some(t),
                                args,
                                kind: CallKind::Direct | CallKind::Dynamic | CallKind::Apply,
                            } if *callee == ov => direct_inst_method_load_recv
                                .get(&pov)
                                .is_some_and(|&expected_recv| {
                                    peeled.get(*t) == expected_recv
                                        && !args.iter().any(|&a| peeled.get(a) == pov)
                                }),
                            _ => false,
                        };
                    if !safe {
                        for &item in fact.known.as_slice() {
                            expand_callable_item(
                                item,
                                &mut raw_non_view_funcs,
                                &mut expanded_overflow_syms,
                                &mut expanded_ov_groups,
                            );
                        }
                    }
                });
            }
        }
    }

    let mut non_view_owned_funcs: HashSet<FuncId> = raw_non_view_funcs
        .iter()
        .copied()
        .filter(|f| direct_or_proto_view_funcs.contains(f))
        .collect();
    if !non_view_owned_funcs.is_empty() {
        let mut visited_closure_consts = BitSet::new(module.consts.len());
        let mut work: Vec<FuncId> = non_view_owned_funcs.iter().copied().collect();
        work.sort_unstable_by_key(|f| f.raw());
        let propagate_child =
            |nf: FuncId, non_view: &mut HashSet<FuncId>, work: &mut Vec<FuncId>| {
                let inherits_this = !direct_or_proto_view_funcs.contains(&nf)
                    || matches!(
                        module.func(nf).map(|f| f.kind),
                        Some(FunctionKind::Arrow | FunctionKind::AsyncArrow)
                    );
                if inherits_this && non_view.insert(nf) {
                    work.push(nf);
                }
            };
        let visit_const_children = |cid: ConstId,
                                    visited: &mut BitSet,
                                    non_view: &mut HashSet<FuncId>,
                                    work: &mut Vec<FuncId>| {
            let cidx = cid.index();
            if !visited.contains(cidx) {
                visited.set(cidx);
                for &nf in const_methods.get(cid) {
                    propagate_child(nf, non_view, work);
                }
            }
        };
        while let Some(pf) = work.pop() {
            let Some(pfd) = module.func(pf) else { continue };
            for &b in &pfd.blocks {
                let Some(bb) = module.block(b) else { continue };
                for &iid in &bb.insts {
                    let Some(inst) = module.inst(iid) else {
                        continue;
                    };
                    if !matches!(inst.op, Op::DefineClass(_) | Op::DefineSendableClass(_)) {
                        inst.op.for_each_const_id(|cid| {
                            visit_const_children(
                                cid,
                                &mut visited_closure_consts,
                                &mut non_view_owned_funcs,
                                &mut work,
                            );
                        });
                        inst.op.for_each_operand(|ov| {
                            if let Some(ValueDef::Const(cid)) = module.value(ov).map(|v| v.def) {
                                visit_const_children(
                                    cid,
                                    &mut visited_closure_consts,
                                    &mut non_view_owned_funcs,
                                    &mut work,
                                );
                            }
                        });
                    }
                    let inner_fid = match &inst.op {
                        Op::DefineFunc { body, .. } => Some(*body),
                        Op::AllocClosure { func }
                        | Op::CreateGenerator { func }
                        | Op::CreateAsyncGenerator { func } => {
                            peel_callable_func(module, peeled.get(*func))
                        }
                        _ => None,
                    };
                    if let Some(nf) = inner_fid {
                        propagate_child(nf, &mut non_view_owned_funcs, &mut work);
                    }
                }
            }
        }
    }

    (non_view_owned_funcs, raw_non_view_funcs)
}

pub(super) fn close_view_related_funcs(
    peeled: &PeeledVals,
    module: &Module,
    view_related_funcs: &mut HashSet<FuncId>,
    mut view_fn_work: Vec<FuncId>,
) {
    while let Some(vf) = view_fn_work.pop() {
        let Some(vfd) = module.func(vf) else { continue };
        for &b in &vfd.blocks {
            let Some(bb) = module.block(b) else { continue };
            for &iid in &bb.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                let inner_fid = match &inst.op {
                    Op::DefineFunc { body, .. } => Some(*body),
                    Op::AllocClosure { func }
                    | Op::CreateGenerator { func }
                    | Op::CreateAsyncGenerator { func } => {
                        peel_callable_func(module, peeled.get(*func))
                    }
                    _ => None,
                };
                if let Some(cfid) = inner_fid
                    && view_related_funcs.insert(cfid)
                {
                    view_fn_work.push(cfid);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use erek_analysis::callgraph::CallGraph;
    use erek_analysis::dataflow::const_strings::AccessorPair;
    use erek_analysis::dataflow::pta::{
        PtaConfig, PtaParts, Rung2AliasOracle, analyze_with_links_and_roots,
    };
    use erek_analysis::module_link::ModuleLinkTable;
    use erek_ir::consts::{Const, LitMethodKind};
    use erek_ir::function::{Block, FunctionData, Inst, Value};
    use erek_ir::id::{BlockId, ClassId};
    use erek_ir::module::{ClassData, FuncRole, Modifiers};
    use erek_ir::op::{CallKind, DefineClassData, StaticElemTy};
    use erek_ir::ty::Ty;
    use erek_ir::{ValueDef, verify_module};

    use crate::ohmurl::OHOS_SPECIFIER_POLICY;
    use crate::reactive::{OhosChannels, build_ohos_reactive_index};

    use super::*;

    fn add_js_fn(
        m: &mut Module,
        cid: ClassId,
        name: &str,
        kind: FunctionKind,
        params: u16,
    ) -> (FuncId, BlockId) {
        let sym = m.sym.intern(name);
        let fid = FuncId::new(m.functions.len() as u32);
        let mut fd = FunctionData::new(cid, sym, kind);
        fd.modifiers = Modifiers::PUBLIC.union(Modifiers::STATIC);
        if name == "func_main_0" {
            fd.role = FuncRole::ModuleInit;
        }
        let bid = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        fd.blocks.push(bid);
        for idx in 0..params {
            let vid = ValueId::new(m.values.len() as u32);
            m.values.push(Value {
                def: ValueDef::Param(idx),
                ty: Ty::Any,
            });
            fd.params.push(vid);
        }
        m.functions.push(fd);
        m.classes[cid.index()].methods.push(fid);
        (fid, bid)
    }

    fn emit_val(m: &mut Module, b: BlockId, op: Op) -> (InstId, ValueId) {
        let iid = InstId::new(m.insts.len() as u32);
        let vid = ValueId::new(m.values.len() as u32);
        m.insts.push(Inst {
            op,
            result: Some(vid),
            block: b,
            loc: None,
        });
        m.values.push(Value {
            def: ValueDef::Inst(iid),
            ty: Ty::Any,
        });
        m.blocks[b.index()].insts.push(iid);
        (iid, vid)
    }

    fn emit_void(m: &mut Module, b: BlockId, op: Op) {
        let iid = InstId::new(m.insts.len() as u32);
        m.insts.push(Inst {
            op,
            result: None,
            block: b,
            loc: None,
        });
        m.blocks[b.index()].insts.push(iid);
    }

    #[test]
    fn subclass_own_instance_data_members_shadow_inherited_accessors_and_bridges() {
        let mut m = Module::new();
        let g = m.sym.intern("_GLOBAL");
        m.classes.push(ClassData::new(g, g));
        let cid = ClassId::new(0);

        let s_bridged = m.sym.intern("bridgedTitle");
        let s_backing = m.sym.intern("__bridgedTitle");
        let s_cons_sh = m.sym.intern("__cons_sh");
        let s_random_dunder = m.sym.intern("__randomArbitrarySlot");
        let s_unwrapped_dunder = m.sym.intern("__unwrappedSlot");
        let s_declare_watch = m.sym.intern("declareWatch");
        let s_dunder_proto = m.sym.intern("__proto__");
        let s_local_storage_slot = m.sym.intern("__localStorage_");
        let s_shared_internal = m.sym.intern("__useSharedStorage__Internal");
        let s_obs_simple = m.sym.intern("ObservedPropertySimplePU");
        let s_get = m.sym.intern("get");
        let s_set = m.sym.intern("set");
        let s_named = m.sym.intern("namedProp");
        let s_zero = m.sym.intern("0");
        let s_unshadowed = m.sym.intern("unshadowedProp");
        let c_empty_obj = m.consts.push_object([]);

        // BaseView:
        // - `ReactiveAccessorBridge` on `bridgedTitle` (`this.__bridgedTitle.get()` / `.set(v)`)
        //   plus an `AccessorPlaceholder` in the literal buffer (ensuring `AccessorPlaceholder`
        //   on the defining class itself does not block its own bridge),
        // - non-bridge getter on `namedProp` (allocates `site_named`),
        // - non-bridge getter on `"0"` (allocates `site_zero`),
        // - non-bridge getter on `unshadowedProp` (allocates `site_unsh`).
        let (ctor_base, b_cbase) = add_js_fn(&mut m, cid, "BaseView", FunctionKind::Constructor, 3);
        let p_cbase_this = m.functions[ctor_base.index()].params[2];
        let v_obs_ctor = emit_val(
            &mut m,
            b_cbase,
            Op::TryGetGlobal {
                name: s_obs_simple,
                default: None,
            },
        )
        .1;
        let v_cons_wrap = emit_val(
            &mut m,
            b_cbase,
            Op::Call {
                callee: v_obs_ctor,
                this: None,
                args: Vec::new(),
                kind: CallKind::New,
            },
        )
        .1;
        let v_cons_wrap_mov = emit_val(&mut m, b_cbase, Op::Mov { src: v_cons_wrap }).1;
        emit_void(
            &mut m,
            b_cbase,
            Op::StoreProp {
                object: p_cbase_this,
                name: s_cons_sh,
                value: v_cons_wrap_mov,
            },
        );
        let v_plain_slot_obj = emit_val(&mut m, b_cbase, Op::AllocObject { shape: c_empty_obj }).1;
        emit_void(
            &mut m,
            b_cbase,
            Op::StoreProp {
                object: p_cbase_this,
                name: s_unwrapped_dunder,
                value: v_plain_slot_obj,
            },
        );
        emit_void(&mut m, b_cbase, Op::Return { value: None });

        let (f_br_get, b_bg) = add_js_fn(&mut m, cid, "get_bridgedTitle", FunctionKind::Getter, 3);
        let p_bg_this = m.functions[f_br_get.index()].params[2];
        let v_bg_back = emit_val(
            &mut m,
            b_bg,
            Op::LoadProp {
                object: p_bg_this,
                name: s_backing,
            },
        )
        .1;
        let v_bg_fn = emit_val(
            &mut m,
            b_bg,
            Op::LoadProp {
                object: v_bg_back,
                name: s_get,
            },
        )
        .1;
        let v_bg_ret = emit_val(
            &mut m,
            b_bg,
            Op::Call {
                callee: v_bg_fn,
                this: Some(v_bg_back),
                args: Vec::new(),
                kind: CallKind::Dynamic,
            },
        )
        .1;
        emit_void(
            &mut m,
            b_bg,
            Op::Return {
                value: Some(v_bg_ret),
            },
        );

        let (f_br_set, b_bs) = add_js_fn(&mut m, cid, "set_bridgedTitle", FunctionKind::Setter, 4);
        let p_bs_this = m.functions[f_br_set.index()].params[2];
        let p_bs_val = m.functions[f_br_set.index()].params[3];
        let v_bs_back = emit_val(
            &mut m,
            b_bs,
            Op::LoadProp {
                object: p_bs_this,
                name: s_backing,
            },
        )
        .1;
        let v_bs_fn = emit_val(
            &mut m,
            b_bs,
            Op::LoadProp {
                object: v_bs_back,
                name: s_set,
            },
        )
        .1;
        let _ = emit_val(
            &mut m,
            b_bs,
            Op::Call {
                callee: v_bs_fn,
                this: Some(v_bs_back),
                args: vec![p_bs_val],
                kind: CallKind::Dynamic,
            },
        );
        emit_void(&mut m, b_bs, Op::Return { value: None });

        let (f_named_get, b_ng) = add_js_fn(&mut m, cid, "get_namedProp", FunctionKind::Getter, 3);
        let (site_named, v_named_obj) =
            emit_val(&mut m, b_ng, Op::AllocObject { shape: c_empty_obj });
        emit_void(
            &mut m,
            b_ng,
            Op::Return {
                value: Some(v_named_obj),
            },
        );

        let (f_zero_get, b_zg) = add_js_fn(&mut m, cid, "get_zeroProp", FunctionKind::Getter, 3);
        let (site_zero, v_zero_obj) =
            emit_val(&mut m, b_zg, Op::AllocObject { shape: c_empty_obj });
        emit_void(
            &mut m,
            b_zg,
            Op::Return {
                value: Some(v_zero_obj),
            },
        );

        let (f_unsh_get, b_ug) =
            add_js_fn(&mut m, cid, "get_unshadowedProp", FunctionKind::Getter, 3);
        let (site_unsh, v_unsh_obj) =
            emit_val(&mut m, b_ug, Op::AllocObject { shape: c_empty_obj });
        emit_void(
            &mut m,
            b_ug,
            Op::Return {
                value: Some(v_unsh_obj),
            },
        );

        let c_k_bridged = m.consts.push(Const::String(s_bridged));
        let c_acc_placeholder = m.consts.push(Const::AccessorPlaceholder);
        let c_m_br_get = m.consts.push(Const::MethodRef {
            func: f_br_get,
            kind: LitMethodKind::Getter,
        });
        let c_m_br_set = m.consts.push(Const::MethodRef {
            func: f_br_set,
            kind: LitMethodKind::Setter,
        });
        let c_aff0 = m.consts.push(Const::MethodAffiliate(0));
        let c_aff1 = m.consts.push(Const::MethodAffiliate(1));
        let c_k_named = m.consts.push(Const::String(s_named));
        let c_m_named_get = m.consts.push(Const::MethodRef {
            func: f_named_get,
            kind: LitMethodKind::Getter,
        });
        let c_k_zero_str = m.consts.push(Const::String(s_zero));
        let c_m_zero_get = m.consts.push(Const::MethodRef {
            func: f_zero_get,
            kind: LitMethodKind::Getter,
        });
        let c_k_unsh = m.consts.push(Const::String(s_unshadowed));
        let c_m_unsh_get = m.consts.push(Const::MethodRef {
            func: f_unsh_get,
            kind: LitMethodKind::Getter,
        });
        let c_ns_base = m.consts.push(Const::Int32(6));
        let base_members = m.consts.push_array(vec![
            c_k_bridged,
            c_acc_placeholder,
            c_k_bridged,
            c_m_br_get,
            c_aff0,
            c_k_bridged,
            c_m_br_set,
            c_aff1,
            c_k_named,
            c_m_named_get,
            c_aff0,
            c_k_zero_str,
            c_m_zero_get,
            c_aff0,
            c_k_unsh,
            c_m_unsh_get,
            c_aff0,
            c_ns_base,
        ]);

        // SubView extends BaseView (`DefineSendableClass`):
        // - Pair 0 (instance data): `("bridgedTitle", String("ownTitle"))` -> shadows inherited bridge!
        // - Pair 1 (instance data): `("namedProp", Int32(7))` -> shadows inherited getter!
        // - Pair 2 (instance data, canonical scalar `Int32(0)` key): `(Int32(0), Int32(42))` -> shadows `"0"` getter!
        // - Pair 3 (STATIC data, `pair_index = 3 >= nonStaticNum = 3`): `("unshadowedProp", Int32(99))` -> MUST NOT shadow instance getter!
        let (ctor_sub, b_csub) = add_js_fn(&mut m, cid, "SubView", FunctionKind::Constructor, 3);
        let p_csub_fn = m.functions[ctor_sub.index()].params[0];
        let v_csub_this = emit_val(
            &mut m,
            b_csub,
            Op::Call {
                callee: p_csub_fn,
                this: None,
                args: Vec::new(),
                kind: CallKind::Super,
            },
        )
        .1;
        emit_void(
            &mut m,
            b_csub,
            Op::Return {
                value: Some(v_csub_this),
            },
        );

        let c_v_own_title = m.consts.push(Const::String(m.sym.intern("ownTitle")));
        let c_v_seven = m.consts.push(Const::Int32(7));
        let c_k_zero_i32 = m.consts.push(Const::Int32(0));
        let c_v_forty_two = m.consts.push(Const::Int32(42));
        let c_v_ninety_nine = m.consts.push(Const::Int32(99));
        let c_ns_sub = m.consts.push(Const::Int32(3));
        let c_layout = m.consts.push_array(vec![c_k_named, c_v_seven]);
        let sub_members = m.consts.push_array(vec![
            c_k_bridged,
            c_v_own_title,
            c_k_named,
            c_v_seven,
            c_k_zero_i32,
            c_v_forty_two,
            c_k_unsh,
            c_v_ninety_nine,
            c_ns_sub,
            c_layout,
        ]);

        let (_, b_main) = add_js_fn(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
        let s_view_pu = m.sym.intern("ViewPU");
        let view_pu = emit_val(
            &mut m,
            b_main,
            Op::TryGetGlobal {
                name: s_view_pu,
                default: None,
            },
        )
        .1;
        let (base_cls_site, base_cls_val) = emit_val(
            &mut m,
            b_main,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: ctor_base,
                heritage: Some(view_pu),
                members: base_members,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );
        let (sub_cls_site, sub_cls_val) = emit_val(
            &mut m,
            b_main,
            Op::DefineSendableClass(Box::new(DefineClassData {
                ctor: ctor_sub,
                heritage: Some(base_cls_val),
                members: sub_members,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );

        let sub_inst = emit_val(
            &mut m,
            b_main,
            Op::Call {
                callee: sub_cls_val,
                this: None,
                args: Vec::new(),
                kind: CallKind::New,
            },
        )
        .1;
        let (load_named_iid, v_sub_named) = emit_val(
            &mut m,
            b_main,
            Op::LoadProp {
                object: sub_inst,
                name: s_named,
            },
        );
        let (load_zero_iid, v_sub_zero) = emit_val(
            &mut m,
            b_main,
            Op::LoadProp {
                object: sub_inst,
                name: s_zero,
            },
        );
        let (load_unsh_iid, v_sub_unsh) = emit_val(
            &mut m,
            b_main,
            Op::LoadProp {
                object: sub_inst,
                name: s_unshadowed,
            },
        );
        emit_void(&mut m, b_main, Op::Return { value: None });

        assert!(verify_module(&m).is_ok());

        let links = ModuleLinkTable::build_with_policy(&m, None, OHOS_SPECIFIER_POLICY);
        let reactive = build_ohos_reactive_index(&m, &links);

        // `BaseView` retains its own `ReactiveAccessorBridge` despite the `AccessorPlaceholder` slot.
        assert!(reactive.bridge_on(base_cls_site, s_bridged).is_some());
        assert!(!reactive.has_own_non_bridge_inst_member(base_cls_site, s_bridged));
        assert!(reactive.is_reactive_view_setter_free_prop(s_backing));
        assert!(reactive.is_reactive_view_setter_free_prop(s_cons_sh));
        assert!(!reactive.is_reactive_view_setter_free_prop(s_random_dunder));
        assert!(!reactive.is_reactive_view_setter_free_prop(s_unwrapped_dunder));
        assert!(!reactive.is_reactive_view_setter_free_prop(s_declare_watch));
        assert!(!reactive.is_reactive_view_setter_free_prop(s_dunder_proto));
        assert!(!reactive.is_reactive_view_setter_free_prop(s_local_storage_slot));
        assert!(!reactive.is_reactive_view_setter_free_prop(s_shared_internal));

        // `SubView`'s own non-static data pairs (`"bridgedTitle"`, `"namedProp"`, `Int32(0)` -> `"0"`)
        // record own-member shadowing and stop `bridge_on` from walking up to `BaseView`,
        // whereas `SubView`'s static `"unshadowedProp"` data pair does not shadow instance lookup.
        assert!(reactive.has_own_non_bridge_inst_member(sub_cls_site, s_bridged));
        assert!(reactive.bridge_on(sub_cls_site, s_bridged).is_none());
        assert!(reactive.has_own_non_bridge_inst_member(sub_cls_site, s_named));
        assert!(reactive.has_own_non_bridge_inst_member(sub_cls_site, s_zero));
        assert!(!reactive.has_own_non_bridge_inst_member(sub_cls_site, s_unshadowed));

        // Verify Rung-2 PTA suppresses inherited getters on `sub.namedProp` and `sub["0"]`
        // while still firing the unshadowed inherited getter on `sub.unshadowedProp`.
        let pta_cfg = PtaConfig {
            reactive_model: Some(Arc::new(reactive)),
            canary_policy: OhosChannels::CANARY_POLICY,
            ..PtaConfig::default()
        };
        let base_cg =
            CallGraph::build_with_reactive(&m, &links, pta_cfg.reactive_model.as_ref().unwrap());
        let pta = analyze_with_links_and_roots(&m, &links, &base_cg, &pta_cfg, None);
        let PtaParts { tables, stats, .. } = pta.into_parts();
        assert!(!stats.capped);
        let oracle = Rung2AliasOracle::new(&m, tables, stats);

        assert!(
            !oracle
                .query(v_sub_named, load_named_iid)
                .sites
                .contains(site_named),
            "subclass own instance data member `namedProp` must shadow BaseView getter in PTA"
        );
        assert!(
            !oracle
                .query(v_sub_zero, load_zero_iid)
                .sites
                .contains(site_zero),
            "subclass own scalar-keyed instance data member `0` must shadow BaseView getter in PTA"
        );
        assert!(
            oracle
                .query(v_sub_unsh, load_unsh_iid)
                .sites
                .contains(site_unsh),
            "static subclass data member must not shadow inherited instance getter `unshadowedProp`"
        );
    }

    fn add_bridge_getter_setter(
        m: &mut Module,
        cid: ClassId,
        prefix: &str,
        backing_sym: Sym,
        get_sym: Sym,
        set_sym: Sym,
    ) -> (FuncId, FuncId) {
        let (fg, bg) = add_js_fn(m, cid, &format!("get_{prefix}"), FunctionKind::Getter, 3);
        let pg_this = m.functions[fg.index()].params[2];
        let vg_back = emit_val(
            m,
            bg,
            Op::LoadProp {
                object: pg_this,
                name: backing_sym,
            },
        )
        .1;
        let vg_fn = emit_val(
            m,
            bg,
            Op::LoadProp {
                object: vg_back,
                name: get_sym,
            },
        )
        .1;
        let vg_ret = emit_val(
            m,
            bg,
            Op::Call {
                callee: vg_fn,
                this: Some(vg_back),
                args: Vec::new(),
                kind: CallKind::Dynamic,
            },
        )
        .1;
        emit_void(
            m,
            bg,
            Op::Return {
                value: Some(vg_ret),
            },
        );

        let (fs, bs) = add_js_fn(m, cid, &format!("set_{prefix}"), FunctionKind::Setter, 4);
        let ps_this = m.functions[fs.index()].params[2];
        let ps_val = m.functions[fs.index()].params[3];
        let vs_back = emit_val(
            m,
            bs,
            Op::LoadProp {
                object: ps_this,
                name: backing_sym,
            },
        )
        .1;
        let vs_fn = emit_val(
            m,
            bs,
            Op::LoadProp {
                object: vs_back,
                name: set_sym,
            },
        )
        .1;
        let _ = emit_val(
            m,
            bs,
            Op::Call {
                callee: vs_fn,
                this: Some(vs_back),
                args: vec![ps_val],
                kind: CallKind::Dynamic,
            },
        );
        emit_void(m, bs, Op::Return { value: None });
        (fg, fs)
    }

    #[test]
    fn same_class_later_data_or_method_overwrites_inline_reactive_accessors_and_resolves_lit_null()
    {
        let mut m = Module::new();
        let g = m.sym.intern("_GLOBAL");
        m.classes.push(ClassData::new(g, g));
        let cid = ClassId::new(0);

        let s_get = m.sym.intern("get");
        let s_set = m.sym.intern("set");
        let s_data_prop = m.sym.intern("dataShadowed");
        let s_method_prop = m.sym.intern("methodShadowed");
        let s_null = m.sym.intern("null");
        let s_base_back_data = m.sym.intern("__baseDataShadowed");
        let s_base_back_method = m.sym.intern("__baseMethodShadowed");
        let s_sub_back_data = m.sym.intern("__subDataShadowed");
        let s_sub_back_method = m.sym.intern("__subMethodShadowed");
        let c_empty_obj = m.consts.push_object([]);
        let c_aff0 = m.consts.push(Const::MethodAffiliate(0));
        let c_aff1 = m.consts.push(Const::MethodAffiliate(1));

        // `BaseView extends ViewPU` defines reactive bridges on `dataShadowed` and
        // `methodShadowed`, plus a non-bridge getter on `"null"`.
        let (ctor_base, b_cbase) = add_js_fn(&mut m, cid, "BaseView", FunctionKind::Constructor, 3);
        emit_void(&mut m, b_cbase, Op::Return { value: None });

        let (f_base_dg, f_base_ds) =
            add_bridge_getter_setter(&mut m, cid, "base_data", s_base_back_data, s_get, s_set);
        let (f_base_mg, f_base_ms) =
            add_bridge_getter_setter(&mut m, cid, "base_method", s_base_back_method, s_get, s_set);
        let (f_null_get, b_ng) = add_js_fn(&mut m, cid, "get_nullProp", FunctionKind::Getter, 3);
        let (site_null_obj, v_null_obj) =
            emit_val(&mut m, b_ng, Op::AllocObject { shape: c_empty_obj });
        emit_void(
            &mut m,
            b_ng,
            Op::Return {
                value: Some(v_null_obj),
            },
        );

        let c_k_data = m.consts.push(Const::String(s_data_prop));
        let c_k_method = m.consts.push(Const::String(s_method_prop));
        let c_k_null_str = m.consts.push(Const::String(s_null));
        let c_m_base_dg = m.consts.push(Const::MethodRef {
            func: f_base_dg,
            kind: LitMethodKind::Getter,
        });
        let c_m_base_ds = m.consts.push(Const::MethodRef {
            func: f_base_ds,
            kind: LitMethodKind::Setter,
        });
        let c_m_base_mg = m.consts.push(Const::MethodRef {
            func: f_base_mg,
            kind: LitMethodKind::Getter,
        });
        let c_m_base_ms = m.consts.push(Const::MethodRef {
            func: f_base_ms,
            kind: LitMethodKind::Setter,
        });
        let c_m_null_get = m.consts.push(Const::MethodRef {
            func: f_null_get,
            kind: LitMethodKind::Getter,
        });
        let c_ns_base = m.consts.push(Const::Int32(5));
        let base_members = m.consts.push_array(vec![
            c_k_data,
            c_m_base_dg,
            c_aff0,
            c_k_data,
            c_m_base_ds,
            c_aff1,
            c_k_method,
            c_m_base_mg,
            c_aff0,
            c_k_method,
            c_m_base_ms,
            c_aff1,
            c_k_null_str,
            c_m_null_get,
            c_aff0,
            c_ns_base,
        ]);

        // `SubView extends BaseView`:
        // 1) Declares reactive-bridge-shaped `getter` + `setter` on `dataShadowed`, then
        //    overwrites `dataShadowed` in the SAME buffer with `Const::Int32(7)`.
        // 2) Declares reactive-bridge-shaped `getter` on `methodShadowed`, then overwrites
        //    `methodShadowed` in the SAME buffer with a plain method `f_plain_override`.
        // 3) Declares `(Const::Null, Const::Int32(42))` which resolves via
        //    `erek_ir::query::resolve_const_prop_key` to `"null"` and shadows `BaseView`'s getter.
        let (ctor_sub, b_csub) = add_js_fn(&mut m, cid, "SubView", FunctionKind::Constructor, 3);
        let p_csub_fn = m.functions[ctor_sub.index()].params[0];
        let v_csub_this = emit_val(
            &mut m,
            b_csub,
            Op::Call {
                callee: p_csub_fn,
                this: None,
                args: Vec::new(),
                kind: CallKind::Super,
            },
        )
        .1;
        emit_void(
            &mut m,
            b_csub,
            Op::Return {
                value: Some(v_csub_this),
            },
        );

        let (f_sub_dg, f_sub_ds) =
            add_bridge_getter_setter(&mut m, cid, "sub_data", s_sub_back_data, s_get, s_set);
        let (f_sub_mg, _f_sub_ms) =
            add_bridge_getter_setter(&mut m, cid, "sub_method", s_sub_back_method, s_get, s_set);
        let (f_plain_override, b_po) =
            add_js_fn(&mut m, cid, "methodShadowed", FunctionKind::Function, 3);
        emit_void(&mut m, b_po, Op::Return { value: None });

        let c_m_sub_dg = m.consts.push(Const::MethodRef {
            func: f_sub_dg,
            kind: LitMethodKind::Getter,
        });
        let c_m_sub_ds = m.consts.push(Const::MethodRef {
            func: f_sub_ds,
            kind: LitMethodKind::Setter,
        });
        let c_v_seven = m.consts.push(Const::Int32(7));
        let c_m_sub_mg = m.consts.push(Const::MethodRef {
            func: f_sub_mg,
            kind: LitMethodKind::Getter,
        });
        let c_m_plain = m.consts.push(Const::MethodRef {
            func: f_plain_override,
            kind: LitMethodKind::Method,
        });
        let c_k_lit_null = m.consts.push(Const::Null);
        let c_v_forty_two = m.consts.push(Const::Int32(42));
        let c_ns_sub = m.consts.push(Const::Int32(6));

        let sub_members = m.consts.push_array(vec![
            c_k_data,
            c_m_sub_dg,
            c_aff0,
            c_k_data,
            c_m_sub_ds,
            c_aff1,
            c_k_data,
            c_v_seven,
            c_k_method,
            c_m_sub_mg,
            c_aff0,
            c_k_method,
            c_m_plain,
            c_aff0,
            c_k_lit_null,
            c_v_forty_two,
            c_ns_sub,
        ]);

        let (_, b_main) = add_js_fn(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
        let s_view_pu = m.sym.intern("ViewPU");
        let view_pu = emit_val(
            &mut m,
            b_main,
            Op::TryGetGlobal {
                name: s_view_pu,
                default: None,
            },
        )
        .1;
        let (base_cls_site, base_cls_val) = emit_val(
            &mut m,
            b_main,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: ctor_base,
                heritage: Some(view_pu),
                members: base_members,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );
        let (sub_cls_site, sub_cls_val) = emit_val(
            &mut m,
            b_main,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: ctor_sub,
                heritage: Some(base_cls_val),
                members: sub_members,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );
        let sub_inst = emit_val(
            &mut m,
            b_main,
            Op::Call {
                callee: sub_cls_val,
                this: None,
                args: Vec::new(),
                kind: CallKind::New,
            },
        )
        .1;
        let (load_null_iid, v_sub_null) = emit_val(
            &mut m,
            b_main,
            Op::LoadProp {
                object: sub_inst,
                name: s_null,
            },
        );
        emit_void(&mut m, b_main, Op::Return { value: None });

        assert!(verify_module(&m).is_ok());

        let links = ModuleLinkTable::build_with_policy(&m, None, OHOS_SPECIFIER_POLICY);
        let reactive = build_ohos_reactive_index(&m, &links);

        // `BaseView` has active bridges on both properties and a non-bridge getter on `"null"`.
        assert!(reactive.bridge_for(base_cls_site, s_data_prop).is_some());
        assert!(reactive.bridge_for(base_cls_site, s_method_prop).is_some());
        assert_eq!(
            reactive.non_bridge_accessor_on(base_cls_site, false, s_null),
            Some(AccessorPair {
                getter: Some(f_null_get),
                setter: None,
            })
        );

        // `SubView` must expose zero stale `AttachedClassAccessor`s or `ReactiveAccessorBridge`s
        // for the overwritten properties, retain `own_non_bridge_inst_members` shadowing markers
        // so `BaseView`'s bridges do not leak through `bridge_for(sub_cls_site, ...)`, and
        // resolve `Const::Null` to `"null"`.
        assert!(
            reactive.accessors_of_class(sub_cls_site).is_empty(),
            "overwritten inline getters/setters must not emit stale AttachedClassAccessors"
        );
        assert!(
            !reactive
                .class_accessors
                .iter()
                .any(|a| a.class_site == sub_cls_site)
        );
        assert!(reactive.bridges_of_class(sub_cls_site).is_empty());
        assert!(reactive.bridge_for(sub_cls_site, s_data_prop).is_none());
        assert!(reactive.bridge_for(sub_cls_site, s_method_prop).is_none());
        assert!(reactive.has_own_non_bridge_inst_member(sub_cls_site, s_data_prop));
        assert!(reactive.has_own_non_bridge_inst_member(sub_cls_site, s_method_prop));
        assert!(reactive.has_own_non_bridge_inst_member(sub_cls_site, s_null));
        assert_eq!(
            resolve_class_member_key(&m, c_k_lit_null, None),
            ConstPropKey::Sym(s_null)
        );

        // Rung-2 PTA confirms `sub["null"]` does not invoke `BaseView`'s shadowed `"null"` getter.
        let pta_cfg = PtaConfig {
            reactive_model: Some(Arc::new(reactive)),
            canary_policy: OhosChannels::CANARY_POLICY,
            ..PtaConfig::default()
        };
        let base_cg =
            CallGraph::build_with_reactive(&m, &links, pta_cfg.reactive_model.as_ref().unwrap());
        let pta = analyze_with_links_and_roots(&m, &links, &base_cg, &pta_cfg, None);
        let PtaParts { tables, stats, .. } = pta.into_parts();
        assert!(!stats.capped);
        let oracle = Rung2AliasOracle::new(&m, tables, stats);
        assert!(
            !oracle
                .query(v_sub_null, load_null_iid)
                .sites
                .contains(site_null_obj),
            "Const::Null own instance data member must shadow BaseView `null` getter in PTA"
        );
    }

    #[test]
    fn opaque_vs_uninterned_scalar_keys_and_accessor_placeholder_preserve_soundness() {
        let mut m = Module::new();
        let g = m.sym.intern("_GLOBAL");
        m.classes.push(ClassData::new(g, g));
        let cid = ClassId::new(0);

        let s_get = m.sym.intern("get");
        let s_set = m.sym.intern("set");
        let s_one_dot_five = m.sym.intern("1.5");
        let s_kept = m.sym.intern("kept");
        let s_placeholder = m.sym.intern("withAccessorPlaceholder");
        let s_base_only = m.sym.intern("baseBridged");
        let s_back_15 = m.sym.intern("__back15");
        let s_back_kept = m.sym.intern("__backKept");
        let s_back_ph = m.sym.intern("__backPh");
        let s_back_base = m.sym.intern("__backBase");
        assert!(
            m.sym.lookup("88888").is_none(),
            "88888 must remain uninterned to exercise ConstPropKey::UninternedScalar"
        );

        let c_aff0 = m.consts.push(Const::MethodAffiliate(0));
        let c_aff1 = m.consts.push(Const::MethodAffiliate(1));
        let c_seven = m.consts.push(Const::Int32(7));
        let c_accessor_placeholder = m.consts.push(Const::AccessorPlaceholder);

        // 1. `StandaloneView extends ViewPU`:
        //    - `[String("1.5") -> bridge getter/setter, Number(1.5) -> Int32(7)]`
        //      (`Opaque` invalidates `"1.5"`'s earlier inline getter/setter and bridge)
        //    - `[String("kept") -> bridge getter/setter, Int32(88888) -> Int32(7)]`
        //      (`UninternedScalar` does NOT invalidate `"kept"`'s bridge)
        //    - `[String("withAccessorPlaceholder") -> bridge getter, AccessorPlaceholder]`
        //      (`AccessorPlaceholder` does NOT clear the preceding getter/bridge)
        let (ctor_standalone, b_cst) =
            add_js_fn(&mut m, cid, "StandaloneView", FunctionKind::Constructor, 3);
        emit_void(&mut m, b_cst, Op::Return { value: None });

        let (f_15_g, f_15_s) =
            add_bridge_getter_setter(&mut m, cid, "p15", s_back_15, s_get, s_set);
        let (f_kept_g, f_kept_s) =
            add_bridge_getter_setter(&mut m, cid, "kept", s_back_kept, s_get, s_set);
        let (f_ph_g, _f_ph_s) =
            add_bridge_getter_setter(&mut m, cid, "ph", s_back_ph, s_get, s_set);

        let c_k_str_15 = m.consts.push(Const::String(s_one_dot_five));
        let c_k_num_15 = m.consts.push(Const::number(1.5));
        let c_k_kept = m.consts.push(Const::String(s_kept));
        let c_k_uninterned = m.consts.push(Const::Int32(88_888));
        let c_k_ph = m.consts.push(Const::String(s_placeholder));

        let c_m_15_g = m.consts.push(Const::MethodRef {
            func: f_15_g,
            kind: LitMethodKind::Getter,
        });
        let c_m_15_s = m.consts.push(Const::MethodRef {
            func: f_15_s,
            kind: LitMethodKind::Setter,
        });
        let c_m_kept_g = m.consts.push(Const::MethodRef {
            func: f_kept_g,
            kind: LitMethodKind::Getter,
        });
        let c_m_kept_s = m.consts.push(Const::MethodRef {
            func: f_kept_s,
            kind: LitMethodKind::Setter,
        });
        let c_m_ph_g = m.consts.push(Const::MethodRef {
            func: f_ph_g,
            kind: LitMethodKind::Getter,
        });
        let c_ns_standalone = m.consts.push(Const::Int32(8));
        let standalone_members = m.consts.push_array(vec![
            c_k_str_15,
            c_m_15_g,
            c_aff0,
            c_k_str_15,
            c_m_15_s,
            c_aff1,
            c_k_num_15,
            c_seven,
            c_k_kept,
            c_m_kept_g,
            c_aff0,
            c_k_kept,
            c_m_kept_s,
            c_aff1,
            c_k_uninterned,
            c_seven,
            c_k_ph,
            c_m_ph_g,
            c_aff0,
            c_k_ph,
            c_accessor_placeholder,
            c_ns_standalone,
        ]);

        // 2. `BaseView extends ViewPU` + `SubView extends BaseView`:
        //    `SubView` contains `Number(1.5) -> Int32(7)` (`ConstPropKey::Opaque`),
        //    which must populate `opaque_inst_member_classes` and block inheritance
        //    of `BaseView`'s `baseBridged` bridge via `bridge_for(sub_cls_site, s_base_only)`.
        let (ctor_base, b_cbase) = add_js_fn(&mut m, cid, "BaseView", FunctionKind::Constructor, 3);
        emit_void(&mut m, b_cbase, Op::Return { value: None });
        let (f_base_g, f_base_s) =
            add_bridge_getter_setter(&mut m, cid, "baseOnly", s_back_base, s_get, s_set);
        let c_k_base_only = m.consts.push(Const::String(s_base_only));
        let c_m_base_g = m.consts.push(Const::MethodRef {
            func: f_base_g,
            kind: LitMethodKind::Getter,
        });
        let c_m_base_s = m.consts.push(Const::MethodRef {
            func: f_base_s,
            kind: LitMethodKind::Setter,
        });
        let c_ns_base = m.consts.push(Const::Int32(2));
        let base_members = m.consts.push_array(vec![
            c_k_base_only,
            c_m_base_g,
            c_aff0,
            c_k_base_only,
            c_m_base_s,
            c_aff1,
            c_ns_base,
        ]);

        let (ctor_sub, b_csub) = add_js_fn(&mut m, cid, "SubView", FunctionKind::Constructor, 3);
        emit_void(&mut m, b_csub, Op::Return { value: None });
        let c_ns_sub = m.consts.push(Const::Int32(1));
        let sub_members = m.consts.push_array(vec![c_k_num_15, c_seven, c_ns_sub]);

        let (_, b_main) = add_js_fn(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
        let s_view_pu = m.sym.intern("ViewPU");
        let view_pu = emit_val(
            &mut m,
            b_main,
            Op::TryGetGlobal {
                name: s_view_pu,
                default: None,
            },
        )
        .1;
        let (standalone_cls_site, _) = emit_val(
            &mut m,
            b_main,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: ctor_standalone,
                heritage: Some(view_pu),
                members: standalone_members,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );
        let (base_cls_site, base_cls_val) = emit_val(
            &mut m,
            b_main,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: ctor_base,
                heritage: Some(view_pu),
                members: base_members,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );
        let (sub_cls_site, _) = emit_val(
            &mut m,
            b_main,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: ctor_sub,
                heritage: Some(base_cls_val),
                members: sub_members,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );

        // 3. `DynProtoView` & `CleanProtoView`:
        //    Attach a named accessor on `DynProtoView.prototype` via `DefineGetterSetterByValue`
        //    (`att_iid`), then execute `Op::StoreElem` on `DynProtoView.prototype`, verifying
        //    both `accessors_of_class(dyn_cls_site)` and `is_sealed_accessor_attach(att_iid)`
        //    are invalidated (whereas `CleanProtoView`'s `clean_att_iid` stays sealed).
        let (ctor_dyn, b_cdyn) =
            add_js_fn(&mut m, cid, "DynProtoView", FunctionKind::Constructor, 3);
        emit_void(&mut m, b_cdyn, Op::Return { value: None });
        let (ctor_clean, b_cclean) =
            add_js_fn(&mut m, cid, "CleanProtoView", FunctionKind::Constructor, 3);
        emit_void(&mut m, b_cclean, Op::Return { value: None });
        let (f_att_get, b_attg) = add_js_fn(&mut m, cid, "get_attProp", FunctionKind::Getter, 3);
        emit_void(&mut m, b_attg, Op::Return { value: None });

        let c_ns_zero = m.consts.push(Const::Int32(0));
        let empty_cls_members = m.consts.push_array(vec![c_ns_zero]);
        let s_prototype = m.sym.intern("prototype");
        let s_att_prop = m.sym.intern("attProp");
        let s_dyn_idx_global = m.sym.intern("dynIdxGlobal");
        let c_att_key = m.consts.push(Const::String(s_att_prop));
        let c_null = m.consts.push(Const::Null);
        let c_false = m.consts.push(Const::Bool(false));

        let (dyn_cls_site, dyn_cls_val) = emit_val(
            &mut m,
            b_main,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: ctor_dyn,
                heritage: Some(view_pu),
                members: empty_cls_members,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );
        let (_, clean_cls_val) = emit_val(
            &mut m,
            b_main,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: ctor_clean,
                heritage: Some(view_pu),
                members: empty_cls_members,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );
        let dyn_proto = emit_val(
            &mut m,
            b_main,
            Op::LoadProp {
                object: dyn_cls_val,
                name: s_prototype,
            },
        )
        .1;
        let clean_proto = emit_val(
            &mut m,
            b_main,
            Op::LoadProp {
                object: clean_cls_val,
                name: s_prototype,
            },
        )
        .1;
        let v_att_key = emit_val(&mut m, b_main, Op::LoadConst(c_att_key)).1;
        let v_null = emit_val(&mut m, b_main, Op::LoadConst(c_null)).1;
        let v_false = emit_val(&mut m, b_main, Op::LoadConst(c_false)).1;
        let v_att_getter = emit_val(
            &mut m,
            b_main,
            Op::DefineFunc {
                body: f_att_get,
                env: erek_ir::EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
        )
        .1;
        let (clean_att_iid, _) = emit_val(
            &mut m,
            b_main,
            Op::DefineGetterSetterByValue {
                obj: clean_proto,
                key: v_att_key,
                getter: v_att_getter,
                setter: v_null,
                set_name: v_false,
            },
        );
        let (att_iid, _) = emit_val(
            &mut m,
            b_main,
            Op::DefineGetterSetterByValue {
                obj: dyn_proto,
                key: v_att_key,
                getter: v_att_getter,
                setter: v_null,
                set_name: v_false,
            },
        );
        let v_dyn_idx = emit_val(
            &mut m,
            b_main,
            Op::TryGetGlobal {
                name: s_dyn_idx_global,
                default: None,
            },
        )
        .1;
        emit_void(
            &mut m,
            b_main,
            Op::StoreElem {
                arr: dyn_proto,
                idx: v_dyn_idx,
                val: v_null,
                elem_ty: StaticElemTy::I32,
            },
        );
        emit_void(&mut m, b_main, Op::Return { value: None });

        assert!(verify_module(&m).is_ok());
        assert_eq!(
            resolve_class_member_key(&m, c_k_num_15, None),
            ConstPropKey::Opaque
        );
        assert_eq!(
            resolve_class_member_key(&m, c_k_uninterned, None),
            ConstPropKey::UninternedScalar
        );

        let links = ModuleLinkTable::build_with_policy(&m, None, OHOS_SPECIFIER_POLICY);
        let reactive = build_ohos_reactive_index(&m, &links);

        // `"1.5"` was declared before `Number(1.5)` (`Opaque`), so both its
        // `ReactiveAccessorBridge` and `AttachedClassAccessor` must be invalidated.
        assert!(
            reactive
                .bridge_for(standalone_cls_site, s_one_dot_five)
                .is_none()
        );
        assert!(
            !reactive
                .accessors_of_class(standalone_cls_site)
                .iter()
                .any(|a| a.prop == s_one_dot_five),
            "ConstPropKey::Opaque must invalidate earlier inline accessors on the same placement"
        );

        // `"kept"` was declared after `Number(1.5)` and followed by `Int32(88888)`
        // (`UninternedScalar`), so its bridge and accessor must remain intact.
        assert!(
            reactive.bridge_for(standalone_cls_site, s_kept).is_some(),
            "ConstPropKey::UninternedScalar must not invalidate preceding inline bridge"
        );
        assert!(
            reactive
                .accessors_of_class(standalone_cls_site)
                .iter()
                .any(|a| {
                    a.prop == s_kept && a.getter == Some(f_kept_g) && a.setter == Some(f_kept_s)
                })
        );

        // `[Getter, AccessorPlaceholder]` order must preserve the preceding getter and its bridge.
        assert!(
            reactive
                .bridge_for(standalone_cls_site, s_placeholder)
                .is_some(),
            "Const::AccessorPlaceholder must not wipe out preceding inline getter/bridge"
        );
        assert!(
            reactive
                .accessors_of_class(standalone_cls_site)
                .iter()
                .any(|a| a.prop == s_placeholder && a.getter == Some(f_ph_g))
        );

        // `SubView` is recorded in `opaque_inst_member_classes` (widening PTA via
        // `has_opaque_inst_member` / `may_override_inst_member`) while preserving
        // positive inherited `BaseView` bridge lookup.
        assert!(
            reactive
                .opaque_inst_member_classes
                .contains(&standalone_cls_site)
        );
        assert!(reactive.opaque_inst_member_classes.contains(&sub_cls_site));
        assert!(reactive.has_opaque_inst_member(sub_cls_site));
        assert!(reactive.may_override_inst_member(sub_cls_site, s_base_only));
        assert!(reactive.bridge_for(base_cls_site, s_base_only).is_some());
        assert!(
            reactive.bridge_for(sub_cls_site, s_base_only).is_some(),
            "opaque_inst_member_classes on SubView must preserve positive inherited bridge lookup while widening may_override_inst_member"
        );
        assert!(reactive.is_sealed_accessor_attach(clean_att_iid));
        assert!(
            !reactive.is_sealed_accessor_attach(att_iid),
            "dynamic write on Cls.prototype must unseal DefineGetterSetterByValue attach_inst without deleting AttachedClassAccessor"
        );
        assert_eq!(reactive.accessors_of_class(dyn_cls_site).len(), 1);
        assert!(reactive.has_opaque_inst_member(dyn_cls_site));
    }

    #[test]
    fn chained_non_namespace_prop_loads_do_not_suppress_namespace_escape() {
        use erek_ir::function::{Edge, EdgeKind};
        use erek_ir::module::{
            ClassRole, EsModule, ExportDecl, ModuleRecord, ModuleRecordKind, ModuleRequest,
        };
        use erek_ir::op::PhiInput;

        fn push_esm_record(
            m: &mut Module,
            desc: &str,
            name: &str,
            esm: EsModule,
        ) -> (ClassId, FuncId, BlockId) {
            let d_sym = m.sym.intern(desc);
            let n_sym = m.sym.intern(name);
            let cid = ClassId::new(m.classes.len() as u32);
            let mut cls = ClassData::new(d_sym, n_sym);
            cls.role = ClassRole::ModuleRecord;
            m.classes.push(cls);
            let (main_fid, main_bid) = add_js_fn(m, cid, "func_main_0", FunctionKind::Function, 3);
            m.add_module_record(ModuleRecord {
                name: n_sym,
                owner_class: Some(cid),
                entry_func: Some(main_fid),
                kind: ModuleRecordKind::Esm(esm),
            });
            (cid, main_fid, main_bid)
        }

        fn push_block(m: &mut Module, fid: FuncId) -> BlockId {
            let bid = BlockId::new(m.blocks.len() as u32);
            m.blocks.push(Block::default());
            m.functions[fid.index()].blocks.push(bid);
            bid
        }

        fn emit_branch(m: &mut Module, from: BlockId, dest: BlockId) {
            emit_void(m, from, Op::Branch { dest });
            m.blocks[dest.index()].preds.push(Edge {
                from,
                kind: EdgeKind::Normal,
            });
        }

        fn emit_cond_branch(
            m: &mut Module,
            from: BlockId,
            cond: ValueId,
            true_dest: BlockId,
            false_dest: BlockId,
        ) {
            emit_void(
                m,
                from,
                Op::CondBranch {
                    cond,
                    true_dest,
                    false_dest,
                },
            );
            m.blocks[true_dest.index()].preds.push(Edge {
                from,
                kind: EdgeKind::Normal,
            });
            m.blocks[false_dest.index()].preds.push(Edge {
                from,
                kind: EdgeKind::Normal,
            });
        }

        let mut m = Module::new();
        let s_x = m.sym.intern("x");
        let s_y = m.sym.intern("y");
        let s_z = m.sym.intern("z");
        let s_sub = m.sym.intern("sub");
        let s_foo = m.sym.intern("foo");
        let s_bar = m.sym.intern("bar");
        let s_sub_ns = m.sym.intern("subNs");
        let s_clean_val = m.sym.intern("cleanVal");
        let s_leaf = m.sym.intern("leaf");
        let s_rel_mod_a = m.sym.intern("./modA");
        let s_rel_mod_b = m.sym.intern("./modB");
        let s_rel_mod_c = m.sym.intern("./modC");
        let s_rel_mod_clean = m.sym.intern("./modClean");
        let s_rel_mod_sub_clean = m.sym.intern("./modSubClean");

        let c_one = m.consts.push(Const::Int32(1));

        // 1. `ModA`: exports slot 0 (`x`).
        let (c_mod_a, _, b_mod_a) = push_esm_record(
            &mut m,
            "L@bundle:com.app/entry/ets/modA;",
            "@bundle:com.app/entry/ets/modA",
            EsModule {
                imports: Vec::new(),
                exports: vec![ExportDecl::Local {
                    local_name: s_x,
                    export_name: s_x,
                }],
                module_requests: Vec::new(),
            },
        );
        let v_a_val = emit_val(&mut m, b_mod_a, Op::LoadConst(c_one)).1;
        emit_void(
            &mut m,
            b_mod_a,
            Op::StoreModuleVar {
                index: 0,
                value: v_a_val,
            },
        );
        emit_void(&mut m, b_mod_a, Op::Return { value: None });

        // 2. `ModB`: exports slot 0 (`y`).
        let (c_mod_b, _, b_mod_b) = push_esm_record(
            &mut m,
            "L@bundle:com.app/entry/ets/modB;",
            "@bundle:com.app/entry/ets/modB",
            EsModule {
                imports: Vec::new(),
                exports: vec![ExportDecl::Local {
                    local_name: s_y,
                    export_name: s_y,
                }],
                module_requests: Vec::new(),
            },
        );
        let v_b_val = emit_val(&mut m, b_mod_b, Op::LoadConst(c_one)).1;
        emit_void(
            &mut m,
            b_mod_b,
            Op::StoreModuleVar {
                index: 0,
                value: v_b_val,
            },
        );
        emit_void(&mut m, b_mod_b, Op::Return { value: None });

        // 3. `ModC`: exports slot 0 (`z`), testing lexical-slot merge with chained `LoadProp`.
        let (c_mod_c, _, b_mod_c) = push_esm_record(
            &mut m,
            "L@bundle:com.app/entry/ets/modC;",
            "@bundle:com.app/entry/ets/modC",
            EsModule {
                imports: Vec::new(),
                exports: vec![ExportDecl::Local {
                    local_name: s_z,
                    export_name: s_z,
                }],
                module_requests: Vec::new(),
            },
        );
        let v_c_val = emit_val(&mut m, b_mod_c, Op::LoadConst(c_one)).1;
        emit_void(
            &mut m,
            b_mod_c,
            Op::StoreModuleVar {
                index: 0,
                value: v_c_val,
            },
        );
        emit_void(&mut m, b_mod_c, Op::Return { value: None });

        // 4. `ModSubClean` & `ModClean`: positive control verifying clean multi-hop
        //    `GetModuleNamespace -> StoreModuleVar -> PutLexVar -> GetLexVar -> outer.subNs.leaf`
        //    remains closed and resolves exact exported `ModuleSlotRef`.
        let (c_mod_sub_clean, _, b_sub_clean) = push_esm_record(
            &mut m,
            "L@bundle:com.app/entry/ets/modSubClean;",
            "@bundle:com.app/entry/ets/modSubClean",
            EsModule {
                imports: Vec::new(),
                exports: vec![ExportDecl::Local {
                    local_name: s_leaf,
                    export_name: s_leaf,
                }],
                module_requests: Vec::new(),
            },
        );
        let v_leaf_val = emit_val(&mut m, b_sub_clean, Op::LoadConst(c_one)).1;
        emit_void(
            &mut m,
            b_sub_clean,
            Op::StoreModuleVar {
                index: 0,
                value: v_leaf_val,
            },
        );
        emit_void(&mut m, b_sub_clean, Op::Return { value: None });

        let (c_mod_clean, _, b_clean) = push_esm_record(
            &mut m,
            "L@bundle:com.app/entry/ets/modClean;",
            "@bundle:com.app/entry/ets/modClean",
            EsModule {
                imports: Vec::new(),
                exports: vec![
                    ExportDecl::Local {
                        local_name: s_sub_ns,
                        export_name: s_sub_ns,
                    },
                    ExportDecl::Local {
                        local_name: s_clean_val,
                        export_name: s_clean_val,
                    },
                ],
                module_requests: vec![ModuleRequest {
                    specifier: s_rel_mod_sub_clean,
                    lazy: false,
                }],
            },
        );
        let v_sub_clean_ns = emit_val(&mut m, b_clean, Op::GetModuleNamespace { index: 0 }).1;
        emit_void(
            &mut m,
            b_clean,
            Op::StoreModuleVar {
                index: 0,
                value: v_sub_clean_ns,
            },
        );
        let v_clean_num = emit_val(&mut m, b_clean, Op::LoadConst(c_one)).1;
        emit_void(
            &mut m,
            b_clean,
            Op::StoreModuleVar {
                index: 1,
                value: v_clean_num,
            },
        );
        emit_void(&mut m, b_clean, Op::Return { value: None });

        // 5. `ModMain`: imports `./modA` (0), `./modB` (1), `./modC` (2), `./modClean` (3).
        let (c_main, _, b_main) = push_esm_record(
            &mut m,
            "L@bundle:com.app/entry/ets/main;",
            "@bundle:com.app/entry/ets/main",
            EsModule {
                imports: Vec::new(),
                exports: Vec::new(),
                module_requests: vec![
                    ModuleRequest {
                        specifier: s_rel_mod_a,
                        lazy: false,
                    },
                    ModuleRequest {
                        specifier: s_rel_mod_b,
                        lazy: false,
                    },
                    ModuleRequest {
                        specifier: s_rel_mod_c,
                        lazy: false,
                    },
                    ModuleRequest {
                        specifier: s_rel_mod_clean,
                        lazy: false,
                    },
                ],
            },
        );
        let _ = emit_val(
            &mut m,
            b_main,
            Op::NewLexEnv {
                parent: EnvBase::Current,
                num_vars: 2,
                kind: LexEnvKind::Plain,
            },
        );
        let v_ns_clean = emit_val(&mut m, b_main, Op::GetModuleNamespace { index: 3 }).1;
        emit_void(
            &mut m,
            b_main,
            Op::PutLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 1,
                value: v_ns_clean,
                kind: LexEnvKind::Plain,
            },
        );
        let v_clean_lex = emit_val(
            &mut m,
            b_main,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 1,
                kind: LexEnvKind::Plain,
            },
        )
        .1;
        let v_nested_sub_ns = emit_val(
            &mut m,
            b_main,
            Op::LoadProp {
                object: v_clean_lex,
                name: s_sub_ns,
            },
        )
        .1;
        let op_clean_leaf = Op::LoadProp {
            object: v_nested_sub_ns,
            name: s_leaf,
        };
        let _ = emit_val(&mut m, b_main, op_clean_leaf.clone());
        emit_void(&mut m, b_main, Op::Return { value: None });

        // Counterexample 1 (`ModA`):
        // `v_ns = GetModuleNamespace(ModA)`, `v_sub = LoadProp(Param(0), "sub")`,
        // `v_foo = LoadProp(v_sub, "foo")` (chained load on `v_sub`),
        // `v_phi = Phi([v_ns, v_sub])` followed only by a safe property read `v_phi.x`.
        let (f_ce1, b_ce1_entry) = add_js_fn(
            &mut m,
            c_main,
            "ce1_chained_param_load",
            FunctionKind::Function,
            5,
        );
        let p0_ce1 = m.functions[f_ce1.index()].params[3];
        let p_cond_ce1 = m.functions[f_ce1.index()].params[4];
        let b_ce1_left = push_block(&mut m, f_ce1);
        let b_ce1_right = push_block(&mut m, f_ce1);
        let b_ce1_merge = push_block(&mut m, f_ce1);

        let v_sub = emit_val(
            &mut m,
            b_ce1_entry,
            Op::LoadProp {
                object: p0_ce1,
                name: s_sub,
            },
        )
        .1;
        let _v_foo = emit_val(
            &mut m,
            b_ce1_entry,
            Op::LoadProp {
                object: v_sub,
                name: s_foo,
            },
        )
        .1;
        emit_cond_branch(&mut m, b_ce1_entry, p_cond_ce1, b_ce1_left, b_ce1_right);
        let v_ns_a = emit_val(&mut m, b_ce1_left, Op::GetModuleNamespace { index: 0 }).1;
        emit_branch(&mut m, b_ce1_left, b_ce1_merge);
        emit_branch(&mut m, b_ce1_right, b_ce1_merge);
        let v_phi_a = emit_val(
            &mut m,
            b_ce1_merge,
            Op::Phi {
                entries: vec![
                    PhiInput::normal(b_ce1_left, v_ns_a),
                    PhiInput::normal(b_ce1_right, v_sub),
                ],
            },
        )
        .1;
        let _ = emit_val(
            &mut m,
            b_ce1_merge,
            Op::LoadProp {
                object: v_phi_a,
                name: s_x,
            },
        );
        emit_void(&mut m, b_ce1_merge, Op::Return { value: None });

        // Counterexample 2 (`ModB`):
        // `v_obj = Phi([Param(0), Param(1)])`, `v_sub2 = LoadProp(v_obj, "sub")`,
        // `v_phi2 = Phi([v_ns_b, v_sub2])` followed only by a safe property read `v_phi2.y`.
        let (f_ce2, b_ce2_entry) = add_js_fn(
            &mut m,
            c_main,
            "ce2_phi_param_load",
            FunctionKind::Function,
            6,
        );
        let p0_ce2 = m.functions[f_ce2.index()].params[3];
        let p1_ce2 = m.functions[f_ce2.index()].params[4];
        let p_cond_ce2 = m.functions[f_ce2.index()].params[5];
        let b_ce2_p0 = push_block(&mut m, f_ce2);
        let b_ce2_p1 = push_block(&mut m, f_ce2);
        let b_ce2_mid = push_block(&mut m, f_ce2);
        let b_ce2_ns = push_block(&mut m, f_ce2);
        let b_ce2_sub = push_block(&mut m, f_ce2);
        let b_ce2_merge = push_block(&mut m, f_ce2);

        emit_cond_branch(&mut m, b_ce2_entry, p_cond_ce2, b_ce2_p0, b_ce2_p1);
        emit_branch(&mut m, b_ce2_p0, b_ce2_mid);
        emit_branch(&mut m, b_ce2_p1, b_ce2_mid);
        let v_obj = emit_val(
            &mut m,
            b_ce2_mid,
            Op::Phi {
                entries: vec![
                    PhiInput::normal(b_ce2_p0, p0_ce2),
                    PhiInput::normal(b_ce2_p1, p1_ce2),
                ],
            },
        )
        .1;
        let v_sub2 = emit_val(
            &mut m,
            b_ce2_mid,
            Op::LoadProp {
                object: v_obj,
                name: s_sub,
            },
        )
        .1;
        emit_cond_branch(&mut m, b_ce2_mid, p_cond_ce2, b_ce2_ns, b_ce2_sub);
        let v_ns_b = emit_val(&mut m, b_ce2_ns, Op::GetModuleNamespace { index: 1 }).1;
        emit_branch(&mut m, b_ce2_ns, b_ce2_merge);
        emit_branch(&mut m, b_ce2_sub, b_ce2_merge);
        let v_phi2 = emit_val(
            &mut m,
            b_ce2_merge,
            Op::Phi {
                entries: vec![
                    PhiInput::normal(b_ce2_ns, v_ns_b),
                    PhiInput::normal(b_ce2_sub, v_sub2),
                ],
            },
        )
        .1;
        let _ = emit_val(
            &mut m,
            b_ce2_merge,
            Op::LoadProp {
                object: v_phi2,
                name: s_y,
            },
        );
        emit_void(&mut m, b_ce2_merge, Op::Return { value: None });

        // Counterexample 3 (`ModC`):
        // Lexical-slot merge (`PutLexVar` / `GetLexVar`) of `GetModuleNamespace(ModC)` with
        // `v_sub_c = LoadProp(Param(0), "sub")` after chained `LoadProp(v_sub_c, "bar")`.
        let (f_ce3, b_ce3_entry) =
            add_js_fn(&mut m, c_main, "ce3_lex_merge", FunctionKind::Function, 5);
        let p0_ce3 = m.functions[f_ce3.index()].params[3];
        let p_cond_ce3 = m.functions[f_ce3.index()].params[4];
        let b_ce3_left = push_block(&mut m, f_ce3);
        let b_ce3_right = push_block(&mut m, f_ce3);
        let b_ce3_merge = push_block(&mut m, f_ce3);

        let _ = emit_val(
            &mut m,
            b_ce3_entry,
            Op::NewLexEnv {
                parent: EnvBase::Current,
                num_vars: 1,
                kind: LexEnvKind::Plain,
            },
        );
        let v_sub_c = emit_val(
            &mut m,
            b_ce3_entry,
            Op::LoadProp {
                object: p0_ce3,
                name: s_sub,
            },
        )
        .1;
        let _ = emit_val(
            &mut m,
            b_ce3_entry,
            Op::LoadProp {
                object: v_sub_c,
                name: s_bar,
            },
        );
        emit_cond_branch(&mut m, b_ce3_entry, p_cond_ce3, b_ce3_left, b_ce3_right);
        let v_ns_c = emit_val(&mut m, b_ce3_left, Op::GetModuleNamespace { index: 2 }).1;
        emit_void(
            &mut m,
            b_ce3_left,
            Op::PutLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                value: v_ns_c,
                kind: LexEnvKind::Plain,
            },
        );
        emit_branch(&mut m, b_ce3_left, b_ce3_merge);
        emit_void(
            &mut m,
            b_ce3_right,
            Op::PutLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                value: v_sub_c,
                kind: LexEnvKind::Plain,
            },
        );
        emit_branch(&mut m, b_ce3_right, b_ce3_merge);
        let v_get_c = emit_val(
            &mut m,
            b_ce3_merge,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                kind: LexEnvKind::Plain,
            },
        )
        .1;
        let _ = emit_val(
            &mut m,
            b_ce3_merge,
            Op::LoadProp {
                object: v_get_c,
                name: s_z,
            },
        );
        emit_void(&mut m, b_ce3_merge, Op::Return { value: None });

        let rep = verify_module(&m);
        assert!(rep.is_ok(), "{rep:?}");

        let peeled = PeeledVals::build(&m);
        let links = ModuleLinkTable::build_with_policy(&m, None, OHOS_SPECIFIER_POLICY);
        let lex_env = StaticLexEnvIndex::build(&m, &links);
        let ns_carriers = NamespaceCarrierIndex::build(&peeled, &m, &links, &lex_env, None, false);

        assert!(
            ns_carriers.is_open_exported_slot(ModuleSlotRef {
                class_id: c_mod_a,
                slot: 0,
            }),
            "ModA slot 0 must be marked open when merged with LoadProp(Param(0), \"sub\") having a chained LoadProp"
        );
        assert!(
            ns_carriers.is_open_exported_slot(ModuleSlotRef {
                class_id: c_mod_b,
                slot: 0,
            }),
            "ModB slot 0 must be marked open when merged with LoadProp(Phi([Param(0), Param(1)]), \"sub\")"
        );
        assert!(
            ns_carriers.is_open_exported_slot(ModuleSlotRef {
                class_id: c_mod_c,
                slot: 0,
            }),
            "ModC slot 0 must be marked open when merged in a lexical slot with a chained non-namespace LoadProp"
        );

        // Clean namespaces (`ModClean` and its re-exported `ModSubClean`) must remain closed
        // and resolve exact multi-hop exported `ModuleSlotRef`s.
        assert!(!ns_carriers.is_open_exported_slot(ModuleSlotRef {
            class_id: c_mod_clean,
            slot: 0,
        }));
        assert!(!ns_carriers.is_open_exported_slot(ModuleSlotRef {
            class_id: c_mod_clean,
            slot: 1,
        }));
        assert!(!ns_carriers.is_open_exported_slot(ModuleSlotRef {
            class_id: c_mod_sub_clean,
            slot: 0,
        }));
        let lu = ns_carriers
            .resolve_export_lookup(&peeled, &m, &links, &op_clean_leaf)
            .expect("resolve multi-hop clean.subNs.leaf export lookup");
        assert!(!lu.ext_unresolved);
        assert_eq!(
            lu.slots.as_slice(),
            &[ModuleSlotRef {
                class_id: c_mod_sub_clean,
                slot: 0,
            }]
        );
    }
}
