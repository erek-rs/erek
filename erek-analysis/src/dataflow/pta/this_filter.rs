//! Receiver-class `this` filtering on polymorphic instance method calls
//! (`this.loadData()`, `recv.m()`, …) for Rung-2 PTA.
//!
//! When a base class method collapses to `0-CFA` (`PackedCtx::COLLAPSED`), its
//! `Ptr::Local(base_this, COLLAPSED)` legitimately holds instances of every
//! concrete subclass. Without receiver-class filtering on `this.m()`, wiring
//! all resolved `Sub#m` callees adds an unfiltered edge `base_this -> sub_this`,
//! cross-contaminating every subclass's `this` with sibling subclass instances.
//!
//! [`ThisFilterIndex`] precomputes conservative eligibility tables over static
//! class definitions, prototype attachments, constructors, and property stores so
//! [`Handler::FilterThis`] forwards only compatible receiver objects while
//! remaining 100% sound on `Obj::Unknown`, `super.m()`, getters, dynamic
//! `extends`, custom constructor returns, and monkey-patched properties.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use erek_ir::collections::{BitSet, DetKey, Worklist};
use erek_ir::{
    BlockId, CallKind, ClassId, ConstView, FuncId, FunctionKind, InstId, Module, Op, Sym, ValueDef,
    ValueId,
};

use crate::callgraph::{CallGraph, CallTargets, ReactiveModelIndex};
use crate::dataflow::callable::{classify_dyn_prop_key, const_string_sym, definitely_not_callable};
use crate::dataflow::heap::{FieldKey, peel_movs};
use crate::frame::frame_slots_of;
use crate::module_link::{ModuleLinkTable, ModuleSlotRef};

use super::env::EnvState;
use super::graph::{DetHashMap, DetHashSet};
use super::scan::{
    class_named_methods, is_numeric_prop_sym, is_pure_primitive_op, is_super_call_kind,
};
use super::solver::{FireStep, Pta};
use super::{LexKindKey, Obj, ObjLoc, Ptr};

/// Precomputed static eligibility and class-dispatch index for [`Handler::FilterThis`].
#[derive(Default)]
pub(super) struct ThisFilterIndex {
    has_dyn_super_or_proto_store: bool,
    has_dyn_named_accessor: bool,
    potentially_overwritten_method_syms: HashSet<Sym>,
    own_written_or_accessor_syms: HashSet<Sym>,
    clean_class_sites: HashSet<InstId>,
    new_site_to_class: HashMap<InstId, InstId>,
    class_super_site: HashMap<InstId, InstId>,
    class_inst_methods: HashMap<(InstId, Sym), Box<[FuncId]>>,
    class_inst_has_accessor: HashSet<(InstId, Sym)>,
    exclusive_inst_method_owners: HashMap<FuncId, Box<[InstId]>>,
}

/// Extract `prop_sym` when `Op::Call { callee: callee_val, this: Some(this_arg), kind }`
/// is an instance method call (`CallKind::Direct | CallKind::Dynamic`) whose
/// peeled `callee_val` is `LoadProp` or constant-string `LoadPropDyn` on
/// peeled `this_arg` (explicitly excluding `Op::LoadSuper`).
pub(super) fn extract_instance_method_call_prop(
    module: &Module,
    callee_val: ValueId,
    this_arg: ValueId,
    kind: CallKind,
) -> Option<Sym> {
    if !matches!(kind, CallKind::Direct | CallKind::Dynamic) {
        return None;
    }
    let pcal = peel_movs(module, callee_val);
    let ValueDef::Inst(load_iid) = module.value(pcal)?.def else {
        return None;
    };
    let this_root = peel_movs(module, this_arg);
    match &module.inst(load_iid)?.op {
        Op::LoadProp { object, name } => (peel_movs(module, *object) == this_root).then_some(*name),
        Op::LoadPropDyn { object, key } => (peel_movs(module, *object) == this_root)
            .then(|| const_string_sym(module, *key))
            .flatten(),
        _ => None,
    }
}

fn is_get_prototype_of_callee(module: &Module, callee: ValueId) -> bool {
    let pcal = peel_movs(module, callee);
    let Some(ValueDef::Inst(load_iid)) = module.value(pcal).map(|v| v.def) else {
        return false;
    };
    match module.inst(load_iid).map(|i| &i.op) {
        Some(Op::LoadProp { name, .. }) => module.sym.resolve(*name) == Some("getPrototypeOf"),
        Some(Op::LoadPropDyn { key, .. }) => {
            const_string_sym(module, *key).and_then(|s| module.sym.resolve(s))
                == Some("getPrototypeOf")
        }
        _ => false,
    }
}

fn is_nullish_const(module: &Module, v: ValueId) -> bool {
    let pv = peel_movs(module, v);
    let cid = match module.value(pv).map(|val| val.def) {
        Some(ValueDef::Const(c)) => Some(c),
        Some(ValueDef::Inst(iid)) => match module.inst(iid).map(|i| &i.op) {
            Some(Op::LoadConst(c)) => Some(*c),
            _ => None,
        },
        _ => None,
    };
    cid.is_some_and(|c| {
        matches!(
            module.consts.get(c),
            Some(ConstView::Undefined | ConstView::Null | ConstView::Hole)
        )
    })
}

fn ctor_has_no_custom_return(
    module: &Module,
    links: &ModuleLinkTable,
    env_stack_at: &[Arc<EnvState>],
    lex_captured_mutated: &DetHashSet<(InstId, u16)>,
    ctor: FuncId,
) -> bool {
    let Some(fd) = module.func(ctor) else {
        return false;
    };
    if fd.is_bodyless() || fd.blocks.is_empty() {
        return false;
    }
    let this_param = frame_slots_of(module, ctor)
        .filter(|slots| fd.params.len() >= slots.implicit_count())
        .and_then(|slots| slots.this_index())
        .and_then(|idx| fd.params.get(idx).copied());
    let block_set: HashSet<BlockId> = fd.blocks.iter().copied().collect();

    for &b in &fd.blocks {
        let Some(bb) = module.block(b) else {
            return false;
        };
        for &iid in &bb.insts {
            let Some(inst) = module.inst(iid) else {
                continue;
            };
            let Op::Return { value: Some(rv) } = &inst.op else {
                continue;
            };
            let mut stack = vec![*rv];
            let mut visited = HashSet::new();
            while let Some(cur) = stack.pop() {
                if !visited.insert(cur) {
                    continue;
                }
                if Some(cur) == this_param {
                    continue;
                }
                let Some(val) = module.value(cur) else {
                    return false;
                };
                match val.def {
                    ValueDef::Const(cid) => {
                        if !is_pure_primitive_op(module, &Op::LoadConst(cid)) {
                            return false;
                        }
                    }
                    ValueDef::Param(_) | ValueDef::ExceptionParam(_) => return false,
                    ValueDef::Inst(leaf_iid) => {
                        let Some(leaf_inst) = module.inst(leaf_iid) else {
                            return false;
                        };
                        match &leaf_inst.op {
                            Op::Mov { src } => stack.push(*src),
                            Op::Phi { entries } => {
                                if entries.is_empty() {
                                    return false;
                                }
                                for entry in entries {
                                    stack.push(entry.value);
                                }
                            }
                            op if is_pure_primitive_op(module, op) => {}
                            Op::Call {
                                this: sup_this,
                                args: sup_args,
                                kind: sup_kind,
                                ..
                            } if is_super_call_kind(*sup_kind)
                                && block_set.contains(&leaf_inst.block)
                                && this_param.is_some_and(|own_this| {
                                    let eff_this = sup_this
                                        .or_else(|| {
                                            (*sup_kind == CallKind::SuperForwardAllArgs)
                                                .then(|| sup_args.first().copied())
                                                .flatten()
                                        })
                                        .unwrap_or(own_this);
                                    peel_movs(module, eff_this) == own_this
                                }) => {}
                            Op::GetLexVar {
                                level, slot, kind, ..
                            } if block_set.contains(&leaf_inst.block) => {
                                let Some(entry) = env_stack_at
                                    .get(leaf_iid.index())
                                    .and_then(|es| es.chain(*kind))
                                    .and_then(|ch| ch.at_level(*level))
                                else {
                                    return false;
                                };
                                if entry.unknown
                                    || entry.sites.is_empty()
                                    || entry.sites.iter().any(|&es| {
                                        links.inst_func(module, es) != Some(ctor)
                                            || lex_captured_mutated.contains(&(es, *slot))
                                    })
                                {
                                    return false;
                                }
                                let mut found_put = false;
                                for &pb in &fd.blocks {
                                    let Some(pbb) = module.block(pb) else {
                                        return false;
                                    };
                                    for &piid in &pbb.insts {
                                        if let Some(pinst) = module.inst(piid)
                                            && let Op::PutLexVar {
                                                level: pl,
                                                slot: ps,
                                                value: pv,
                                                kind: pk,
                                                ..
                                            } = &pinst.op
                                            && *pk == *kind
                                            && *ps == *slot
                                        {
                                            let Some(p_entry) = env_stack_at
                                                .get(piid.index())
                                                .and_then(|es| es.chain(*pk))
                                                .and_then(|ch| ch.at_level(*pl))
                                            else {
                                                return false;
                                            };
                                            if p_entry.unknown || p_entry.sites.is_empty() {
                                                return false;
                                            }
                                            if p_entry.sites.iter().any(|s| entry.sites.contains(s))
                                            {
                                                found_put = true;
                                                stack.push(*pv);
                                            }
                                        }
                                    }
                                }
                                if !found_put {
                                    return false;
                                }
                            }
                            _ => return false,
                        }
                    }
                }
            }
        }
    }
    true
}

/// Grounded 3-point monotone class-carrier lattice (`Unreached < Exact(c) < Poisoned`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum MustClsState {
    #[default]
    Unreached,
    Exact(InstId),
    Poisoned,
}

impl MustClsState {
    #[inline]
    fn join(self, other: Self) -> Self {
        match (self, other) {
            (Self::Poisoned, _) | (_, Self::Poisoned) => Self::Poisoned,
            (Self::Unreached, x) | (x, Self::Unreached) => x,
            (Self::Exact(a), Self::Exact(b)) if a == b => Self::Exact(a),
            (Self::Exact(_), Self::Exact(_)) => Self::Poisoned,
        }
    }

    #[inline]
    fn join_from(&mut self, other: Self) -> bool {
        let merged = self.join(other);
        if merged != *self {
            *self = merged;
            true
        } else {
            false
        }
    }
}

struct ConsumerIndex<K> {
    edges: DetHashMap<K, Vec<u32>>,
}

impl<K: DetKey + Eq + std::hash::Hash> ConsumerIndex<K> {
    #[inline]
    fn new() -> Self {
        Self {
            edges: DetHashMap::default(),
        }
    }

    /// Record `consumer` in monotonically non-decreasing carrier-index order (`N20`).
    #[inline]
    fn add(&mut self, key: K, consumer: u32) {
        let list = self.edges.entry(key).or_default();
        if list.last() != Some(&consumer) {
            debug_assert!(list.last().is_none_or(|&prev| prev < consumer));
            list.push(consumer);
        }
    }

    #[inline]
    fn wake(&self, key: &K, worklist: &mut Worklist<u32>) {
        if let Some(consumers) = self.edges.get(key) {
            for &cn in consumers {
                worklist.push(cn);
            }
        }
    }
}

#[inline]
fn read_must_cls_state(states: &[MustClsState], v: ValueId) -> MustClsState {
    states
        .get(v.index())
        .copied()
        .unwrap_or(MustClsState::Poisoned)
}

fn eval_all_slots_exact(states: impl IntoIterator<Item = MustClsState>) -> MustClsState {
    let mut exact_cls: Option<InstId> = None;
    let mut saw_any = false;
    let mut saw_unreached = false;
    for st in states {
        saw_any = true;
        match st {
            MustClsState::Poisoned => return MustClsState::Poisoned,
            MustClsState::Unreached => saw_unreached = true,
            MustClsState::Exact(cs) => match exact_cls {
                None => exact_cls = Some(cs),
                Some(prev) if prev == cs => {}
                Some(_) => return MustClsState::Poisoned,
            },
        }
    }
    match (saw_any, saw_unreached, exact_cls) {
        (false, _, _) => MustClsState::Poisoned,
        (true, false, Some(cs)) => MustClsState::Exact(cs),
        _ => MustClsState::Unreached,
    }
}

pub(super) struct MustClsTables {
    pub(super) must_cls: DetHashMap<ValueId, InstId>,
    lex_cls: DetHashMap<(InstId, u16), MustClsState>,
    mod_cls: DetHashMap<ModuleSlotRef, MustClsState>,
}

pub(super) fn compute_must_cls(
    module: &Module,
    links: &ModuleLinkTable,
    reactive: &ReactiveModelIndex,
    env_stack_at: &[Arc<EnvState>],
) -> MustClsTables {
    let num_values = module.values.len();
    let mut val_state = vec![MustClsState::Poisoned; num_values];
    let mut seen_defs = BitSet::new(num_values);
    let mut is_base_cls_val = BitSet::new(num_values);
    let mut is_carrier_val = BitSet::new(num_values);
    let mut tracked_vals: Vec<ValueId> = Vec::new();
    let mut carrier_insts: Vec<(ClassId, InstId)> = Vec::new();
    let mut unknown_lex_puts: DetHashSet<(ClassId, LexKindKey, u16)> = DetHashSet::default();

    for fd in &module.functions {
        if fd.is_bodyless() || fd.blocks.is_empty() {
            continue;
        }
        for &b in &fd.blocks {
            let Some(bb) = module.block(b) else { continue };
            for &iid in &bb.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                let mut first_def = true;
                if let Some(r) = inst.result
                    && r.index() < num_values
                    && !seen_defs.set(r.index())
                {
                    first_def = false;
                    is_base_cls_val.clear(r.index());
                    is_carrier_val.clear(r.index());
                    val_state[r.index()] = MustClsState::Poisoned;
                }
                match &inst.op {
                    Op::DefineClass(_) | Op::DefineSendableClass(_) => {
                        if first_def
                            && let Some(r) = inst.result
                            && r.index() < num_values
                        {
                            is_base_cls_val.set(r.index());
                            val_state[r.index()] = MustClsState::Exact(iid);
                            tracked_vals.push(r);
                        }
                    }
                    Op::Call { .. } if !reactive.is_observed_decorator_call(iid) => {}
                    Op::Mov { .. }
                    | Op::ThrowUndefinedIfHole { .. }
                    | Op::ThrowUndefinedIfHoleWithName { .. }
                    | Op::Phi { .. }
                    | Op::GetLexVar { .. }
                    | Op::LoadModuleVar { .. }
                    | Op::Call { .. } => {
                        if first_def
                            && let Some(r) = inst.result
                            && r.index() < num_values
                        {
                            is_carrier_val.set(r.index());
                            val_state[r.index()] = MustClsState::Unreached;
                            tracked_vals.push(r);
                            carrier_insts.push((fd.class_id, iid));
                        }
                    }
                    Op::PutLexVar {
                        level,
                        slot,
                        value,
                        kind,
                        ..
                    } => {
                        let entry_opt = env_stack_at
                            .get(iid.index())
                            .and_then(|es| es.chain(*kind))
                            .and_then(|ch| ch.at_level(*level));
                        if entry_opt.is_none_or(|e| e.unknown || e.sites.is_empty()) {
                            unknown_lex_puts.insert((fd.class_id, LexKindKey::from(*kind), *slot));
                        } else if !is_nullish_const(module, *value) {
                            carrier_insts.push((fd.class_id, iid));
                        }
                    }
                    Op::StoreModuleVar { value, .. }
                        if links.has_multi_record_esm() && !is_nullish_const(module, *value) =>
                    {
                        carrier_insts.push((fd.class_id, iid));
                    }
                    _ => {}
                }
            }
        }
    }

    let mut val_consumers: ConsumerIndex<ValueId> = ConsumerIndex::new();
    let mut lex_consumers: ConsumerIndex<(InstId, u16)> = ConsumerIndex::new();
    let mut mod_consumers: ConsumerIndex<ModuleSlotRef> = ConsumerIndex::new();
    let mut multi_slot_load_carriers: Vec<u32> = Vec::new();
    let mut worklist: Worklist<u32> = Worklist::with_domain(carrier_insts.len());

    for (idx, &(class_id, iid)) in carrier_insts.iter().enumerate() {
        let Ok(cn) = u32::try_from(idx) else {
            continue;
        };
        if cn == u32::MAX {
            continue;
        }
        worklist.push(cn);
        let Some(inst) = module.inst(iid) else {
            continue;
        };
        match &inst.op {
            Op::Mov { src }
            | Op::ThrowUndefinedIfHole { value: src, .. }
            | Op::ThrowUndefinedIfHoleWithName { value: src, .. } => {
                if is_carrier_val.contains(src.index()) {
                    val_consumers.add(*src, cn);
                }
            }
            Op::Phi { entries } => {
                for entry in entries {
                    if !is_nullish_const(module, entry.value)
                        && is_carrier_val.contains(entry.value.index())
                    {
                        val_consumers.add(entry.value, cn);
                    }
                }
            }
            Op::Call { args, .. } if reactive.is_observed_decorator_call(iid) => {
                if let [arg0] = args.as_slice()
                    && is_carrier_val.contains(arg0.index())
                {
                    val_consumers.add(*arg0, cn);
                }
            }
            Op::PutLexVar { value, .. } | Op::StoreModuleVar { value, .. } => {
                if is_carrier_val.contains(value.index()) {
                    val_consumers.add(*value, cn);
                }
            }
            Op::GetLexVar {
                level, slot, kind, ..
            } => {
                let unk_key = (class_id, LexKindKey::from(*kind), *slot);
                if !unknown_lex_puts.contains(&unk_key)
                    && let Some(entry) = env_stack_at
                        .get(iid.index())
                        .and_then(|es| es.chain(*kind))
                        .and_then(|ch| ch.at_level(*level))
                    && !entry.unknown
                    && !entry.sites.is_empty()
                {
                    for &es in &entry.sites {
                        lex_consumers.add((es, *slot), cn);
                    }
                    if entry.sites.len() > 1 {
                        multi_slot_load_carriers.push(cn);
                    }
                }
            }
            Op::LoadModuleVar { index, kind } if links.has_multi_record_esm() => {
                if kind.is_local() {
                    mod_consumers.add(
                        ModuleSlotRef {
                            class_id,
                            slot: *index,
                        },
                        cn,
                    );
                } else if let Some(t) = links.external_load(class_id, *index)
                    && !t.unresolved_external
                    && t.namespace_classes.is_empty()
                    && !t.slots.is_empty()
                {
                    for &sr in &t.slots {
                        mod_consumers.add(sr, cn);
                    }
                    if t.slots.len() > 1 {
                        multi_slot_load_carriers.push(cn);
                    }
                }
            }
            _ => {}
        }
    }

    let mut lex_cls: DetHashMap<(InstId, u16), MustClsState> = DetHashMap::default();
    let mut mod_cls: DetHashMap<ModuleSlotRef, MustClsState> = DetHashMap::default();

    loop {
        while let Some(cn) = worklist.pop() {
            let (class_id, iid) = carrier_insts[cn as usize];
            let Some(inst) = module.inst(iid) else {
                continue;
            };
            match &inst.op {
                Op::PutLexVar {
                    level,
                    slot,
                    value,
                    kind,
                    ..
                } => {
                    let val_st = read_must_cls_state(&val_state, *value);
                    if val_st != MustClsState::Unreached
                        && let Some(entry) = env_stack_at
                            .get(iid.index())
                            .and_then(|es| es.chain(*kind))
                            .and_then(|ch| ch.at_level(*level))
                        && !entry.unknown
                    {
                        for &es in &entry.sites {
                            let key = (es, *slot);
                            if lex_cls.entry(key).or_default().join_from(val_st) {
                                lex_consumers.wake(&key, &mut worklist);
                            }
                        }
                    }
                    continue;
                }
                Op::StoreModuleVar { index, value } if links.has_multi_record_esm() => {
                    let val_st = read_must_cls_state(&val_state, *value);
                    if val_st != MustClsState::Unreached {
                        let sr = ModuleSlotRef {
                            class_id,
                            slot: *index,
                        };
                        if mod_cls.entry(sr).or_default().join_from(val_st) {
                            mod_consumers.wake(&sr, &mut worklist);
                        }
                    }
                    continue;
                }
                _ => {}
            }
            let Some(r) = inst.result else {
                continue;
            };
            if is_base_cls_val.contains(r.index()) {
                continue;
            }
            let next = match &inst.op {
                Op::Mov { src }
                | Op::ThrowUndefinedIfHole { value: src, .. }
                | Op::ThrowUndefinedIfHoleWithName { value: src, .. } => {
                    read_must_cls_state(&val_state, *src)
                }
                Op::Phi { entries } => {
                    let mut acc = MustClsState::Unreached;
                    let mut saw_non_nullish = false;
                    for entry in entries {
                        if is_nullish_const(module, entry.value) {
                            continue;
                        }
                        saw_non_nullish = true;
                        acc = acc.join(read_must_cls_state(&val_state, entry.value));
                        if acc == MustClsState::Poisoned {
                            break;
                        }
                    }
                    if saw_non_nullish {
                        acc
                    } else {
                        MustClsState::Poisoned
                    }
                }
                Op::Call { args, .. } if reactive.is_observed_decorator_call(iid) => {
                    match args.as_slice() {
                        [arg0] => read_must_cls_state(&val_state, *arg0),
                        _ => MustClsState::Poisoned,
                    }
                }
                Op::GetLexVar {
                    level, slot, kind, ..
                } => {
                    let unk_key = (class_id, LexKindKey::from(*kind), *slot);
                    if unknown_lex_puts.contains(&unk_key) {
                        MustClsState::Poisoned
                    } else if let Some(entry) = env_stack_at
                        .get(iid.index())
                        .and_then(|es| es.chain(*kind))
                        .and_then(|ch| ch.at_level(*level))
                        && !entry.unknown
                        && !entry.sites.is_empty()
                    {
                        eval_all_slots_exact(
                            entry
                                .sites
                                .iter()
                                .map(|&es| lex_cls.get(&(es, *slot)).copied().unwrap_or_default()),
                        )
                    } else {
                        MustClsState::Poisoned
                    }
                }
                Op::LoadModuleVar { index, kind } => {
                    let slot_st = |sr: ModuleSlotRef| {
                        if links.stored_values(sr).is_empty() {
                            MustClsState::Poisoned
                        } else {
                            mod_cls.get(&sr).copied().unwrap_or_default()
                        }
                    };
                    if !links.has_multi_record_esm() {
                        MustClsState::Poisoned
                    } else if kind.is_local() {
                        slot_st(ModuleSlotRef {
                            class_id,
                            slot: *index,
                        })
                    } else if let Some(t) = links.external_load(class_id, *index)
                        && !t.unresolved_external
                        && t.namespace_classes.is_empty()
                        && !t.slots.is_empty()
                    {
                        eval_all_slots_exact(t.slots.iter().copied().map(slot_st))
                    } else {
                        MustClsState::Poisoned
                    }
                }
                _ => continue,
            };
            if let Some(dst) = val_state.get_mut(r.index())
                && dst.join_from(next)
            {
                val_consumers.wake(&r, &mut worklist);
            }
        }

        // Promote multi-slot `GetLexVar` / `LoadModuleVar` loads that stay `Unreached`
        // at fixed point despite at least one `Exact(c)` slot (their remaining `Unreached`
        // slot(s) have zero grounded writers anywhere in the module).
        let mut promoted_mixed = false;
        for &cn in &multi_slot_load_carriers {
            let (class_id, iid) = carrier_insts[cn as usize];
            let Some(inst) = module.inst(iid) else {
                continue;
            };
            let Some(r) = inst.result else {
                continue;
            };
            if is_base_cls_val.contains(r.index())
                || read_must_cls_state(&val_state, r) != MustClsState::Unreached
            {
                continue;
            }
            let has_any_exact = match &inst.op {
                Op::GetLexVar {
                    level, slot, kind, ..
                } => env_stack_at
                    .get(iid.index())
                    .and_then(|es| es.chain(*kind))
                    .and_then(|ch| ch.at_level(*level))
                    .is_some_and(|entry| {
                        entry.sites.iter().any(|&es| {
                            matches!(lex_cls.get(&(es, *slot)), Some(MustClsState::Exact(_)))
                        })
                    }),
                Op::LoadModuleVar { index, kind }
                    if links.has_multi_record_esm() && !kind.is_local() =>
                {
                    links.external_load(class_id, *index).is_some_and(|t| {
                        t.slots
                            .iter()
                            .any(|sr| matches!(mod_cls.get(sr), Some(MustClsState::Exact(_))))
                    })
                }
                _ => false,
            };
            if has_any_exact
                && let Some(dst) = val_state.get_mut(r.index())
                && dst.join_from(MustClsState::Poisoned)
            {
                promoted_mixed = true;
                val_consumers.wake(&r, &mut worklist);
            }
        }
        if !promoted_mixed {
            break;
        }
    }

    let mut must_cls: DetHashMap<ValueId, InstId> = DetHashMap::default();
    for &r in &tracked_vals {
        if let MustClsState::Exact(cs) = read_must_cls_state(&val_state, r) {
            must_cls.insert(r, cs);
        }
    }

    MustClsTables {
        must_cls,
        lex_cls,
        mod_cls,
    }
}

fn compute_proto_to_cls(
    module: &Module,
    must_cls: &DetHashMap<ValueId, InstId>,
) -> DetHashMap<ValueId, InstId> {
    if must_cls.is_empty() {
        return DetHashMap::default();
    }
    let num_values = module.values.len();
    let mut seen_defs = BitSet::new(num_values);
    let mut dup_defs = BitSet::new(num_values);
    let mut proto_seeds: Vec<(ValueId, InstId)> = Vec::new();
    let mut proto_relays: Vec<InstId> = Vec::new();

    for fd in &module.functions {
        if fd.is_bodyless() || fd.blocks.is_empty() {
            continue;
        }
        for &b in &fd.blocks {
            let Some(bb) = module.block(b) else { continue };
            for &iid in &bb.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                if let Some(r) = inst.result
                    && r.index() < num_values
                    && !seen_defs.set(r.index())
                {
                    dup_defs.set(r.index());
                    continue;
                }
                match &inst.op {
                    Op::LoadProp { object, name }
                        if module.sym.resolve(*name) == Some("prototype") =>
                    {
                        let pobj = peel_movs(module, *object);
                        if let Some(r) = inst.result
                            && r.index() < num_values
                            && let Some(&cls_site) =
                                must_cls.get(object).or_else(|| must_cls.get(&pobj))
                        {
                            proto_seeds.push((r, cls_site));
                        }
                    }
                    Op::Mov { .. }
                    | Op::ThrowUndefinedIfHole { .. }
                    | Op::ThrowUndefinedIfHoleWithName { .. }
                    | Op::Phi { .. } => {
                        if let Some(r) = inst.result
                            && r.index() < num_values
                        {
                            proto_relays.push(iid);
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    if proto_seeds.is_empty() {
        return DetHashMap::default();
    }

    let mut proto_state = vec![MustClsState::Poisoned; num_values];
    let mut is_proto_seed = BitSet::new(num_values);
    let mut is_proto_relay_val = BitSet::new(num_values);
    let mut tracked_proto_vals: Vec<ValueId> = Vec::new();

    for &(val, cls_site) in &proto_seeds {
        let idx = val.index();
        if dup_defs.contains(idx) {
            is_proto_seed.clear(idx);
            proto_state[idx] = MustClsState::Poisoned;
        } else if is_proto_seed.set(idx) {
            proto_state[idx] = MustClsState::Exact(cls_site);
            tracked_proto_vals.push(val);
        }
    }

    for &iid in &proto_relays {
        if let Some(r) = module.inst(iid).and_then(|i| i.result)
            && !dup_defs.contains(r.index())
            && !is_proto_seed.contains(r.index())
            && is_proto_relay_val.set(r.index())
        {
            proto_state[r.index()] = MustClsState::Unreached;
            tracked_proto_vals.push(r);
        }
    }

    let mut proto_consumers: ConsumerIndex<ValueId> = ConsumerIndex::new();
    let mut proto_wl: Worklist<u32> = Worklist::with_domain(proto_relays.len());

    for (idx, &iid) in proto_relays.iter().enumerate() {
        let Ok(rn) = u32::try_from(idx) else {
            continue;
        };
        if rn == u32::MAX {
            continue;
        }
        proto_wl.push(rn);
        let Some(inst) = module.inst(iid) else {
            continue;
        };
        match &inst.op {
            Op::Mov { src }
            | Op::ThrowUndefinedIfHole { value: src, .. }
            | Op::ThrowUndefinedIfHoleWithName { value: src, .. } => {
                if is_proto_relay_val.contains(src.index()) {
                    proto_consumers.add(*src, rn);
                }
            }
            Op::Phi { entries } => {
                for entry in entries {
                    if is_proto_relay_val.contains(entry.value.index()) {
                        proto_consumers.add(entry.value, rn);
                    }
                }
            }
            _ => {}
        }
    }

    while let Some(rn) = proto_wl.pop() {
        let iid = proto_relays[rn as usize];
        let Some(inst) = module.inst(iid) else {
            continue;
        };
        let Some(r) = inst.result else {
            continue;
        };
        if is_proto_seed.contains(r.index()) {
            continue;
        }
        let next = match &inst.op {
            Op::Mov { src }
            | Op::ThrowUndefinedIfHole { value: src, .. }
            | Op::ThrowUndefinedIfHoleWithName { value: src, .. } => {
                read_must_cls_state(&proto_state, *src)
            }
            Op::Phi { entries } => {
                if entries.is_empty() {
                    MustClsState::Poisoned
                } else {
                    let mut acc = MustClsState::Unreached;
                    for entry in entries {
                        acc = acc.join(read_must_cls_state(&proto_state, entry.value));
                        if acc == MustClsState::Poisoned {
                            break;
                        }
                    }
                    acc
                }
            }
            _ => continue,
        };
        if let Some(dst) = proto_state.get_mut(r.index())
            && dst.join_from(next)
        {
            proto_consumers.wake(&r, &mut proto_wl);
        }
    }

    let mut proto_to_cls: DetHashMap<ValueId, InstId> = DetHashMap::default();
    for &r in &tracked_proto_vals {
        if let MustClsState::Exact(cs) = read_must_cls_state(&proto_state, r) {
            proto_to_cls.insert(r, cs);
        }
    }
    proto_to_cls
}

impl ThisFilterIndex {
    #[expect(
        clippy::too_many_arguments,
        reason = "builds static class/prototype/new-site eligibility index directly from Pta::new tables"
    )]
    pub(super) fn build(
        module: &Module,
        links: &ModuleLinkTable,
        base: &CallGraph,
        reactive: &ReactiveModelIndex,
        env_stack_at: &[Arc<EnvState>],
        lex_captured_mutated: &DetHashSet<(InstId, u16)>,
        ctor_class_sites: &DetHashMap<FuncId, Vec<InstId>>,
        raw_class_defs: &[(InstId, FuncId, FuncId, Option<ValueId>)],
    ) -> Self {
        if raw_class_defs.is_empty() {
            return Self::default();
        }

        // 1. Monotone sparse worklist single-class carrier analysis (`must_cls`)
        //    over `DefineClass`/`DefineSendableClass`, `Mov`, `ThrowUndefinedIfHole*`,
        //    `Phi`, `@Observed(Cls)`, `PutLexVar`->`GetLexVar`, and `StoreModuleVar`->`LoadModuleVar`.
        let MustClsTables {
            must_cls,
            lex_cls,
            mod_cls,
        } = compute_must_cls(module, links, reactive, env_stack_at);

        // 2. Order-independent worklist tracking of `Cls.prototype` SSA values
        //    (`proto_to_cls`) and static instance methods & accessors per `(cls_site, prop)`.
        let proto_to_cls = compute_proto_to_cls(module, &must_cls);

        let mut methods_tmp: HashMap<(InstId, Sym), Vec<FuncId>> = HashMap::new();
        let mut class_inst_has_accessor: HashSet<(InstId, Sym)> = HashSet::new();
        let mut method_owners_tmp: HashMap<FuncId, Vec<InstId>> = HashMap::new();
        let mut non_exclusive_funcs: HashSet<FuncId> = HashSet::new();
        let mut indexed_class_member_funcs: HashSet<(InstId, FuncId)> = HashSet::new();

        let push_unique_fn = |v: &mut Vec<FuncId>, f: FuncId| {
            if !v.contains(&f) {
                v.push(f);
            }
        };
        let push_unique_cls = |v: &mut Vec<InstId>, cs: InstId| {
            if !v.contains(&cs) {
                v.push(cs);
            }
        };

        for &(cls_site, _in_fn, ctor, _heritage) in raw_class_defs {
            non_exclusive_funcs.insert(ctor);
            if let Some(op @ (Op::DefineClass(_) | Op::DefineSendableClass(_))) =
                module.inst(cls_site).map(|i| &i.op)
            {
                for m in class_named_methods(module, op) {
                    indexed_class_member_funcs.insert((cls_site, m.func));
                    if m.is_static {
                        non_exclusive_funcs.insert(m.func);
                    } else if m.is_accessor {
                        class_inst_has_accessor.insert((cls_site, m.sym));
                        non_exclusive_funcs.insert(m.func);
                    } else {
                        push_unique_fn(methods_tmp.entry((cls_site, m.sym)).or_default(), m.func);
                        push_unique_cls(method_owners_tmp.entry(m.func).or_default(), cls_site);
                    }
                }
            }
            for bridge in reactive.bridges_of_class(cls_site) {
                class_inst_has_accessor.insert((cls_site, bridge.prop));
                non_exclusive_funcs.insert(bridge.getter);
                if let Some(sf) = bridge.setter {
                    non_exclusive_funcs.insert(sf);
                }
            }
            for acc in reactive.accessors_of_class(cls_site) {
                if !acc.is_static {
                    class_inst_has_accessor.insert((cls_site, acc.prop));
                }
                if let Some(gf) = acc.getter {
                    non_exclusive_funcs.insert(gf);
                }
                if let Some(sf) = acc.setter {
                    non_exclusive_funcs.insert(sf);
                }
            }
            for &prop in reactive.shared_inst_accessor_props_of_class(cls_site) {
                class_inst_has_accessor.insert((cls_site, prop));
            }
        }
        for grp in &reactive.const_strings.shared_accessor_groups {
            for &gf in grp.getters.iter() {
                non_exclusive_funcs.insert(gf);
            }
            for &sf in grp.setters.iter() {
                non_exclusive_funcs.insert(sf);
            }
        }

        // 3. Scan prototype method attachments, super/untracked-prototype stores
        //    (`potentially_overwritten_method_syms` / `has_dyn_super_or_proto_store`),
        //    and open/escaped prototypes. Own property mutations on individual
        //    instances (`inst.m = fn`, `inst[k] = fn`, `Object.assign(inst, ...)`)
        //    are checked per-`ObjLoc` dynamically in `fire_filter_this_handler`.
        let mut untracked_fn_proto_vals: HashSet<ValueId> = HashSet::new();
        let mut instance_proto_vals: HashSet<ValueId> = HashSet::new();
        let mut proto_copy_relays: Vec<InstId> = Vec::new();
        for fd in &module.functions {
            for &b in &fd.blocks {
                let Some(bb) = module.block(b) else { continue };
                for &iid in &bb.insts {
                    let Some(inst) = module.inst(iid) else {
                        continue;
                    };
                    let Some(r) = inst.result else { continue };
                    match &inst.op {
                        Op::LoadProp { name, .. } => match module.sym.resolve(*name) {
                            Some("prototype") if !proto_to_cls.contains_key(&r) => {
                                untracked_fn_proto_vals.insert(r);
                            }
                            Some("__proto__") if !proto_to_cls.contains_key(&r) => {
                                instance_proto_vals.insert(r);
                            }
                            _ => {}
                        },
                        Op::LoadPropDyn { key, .. } => {
                            match const_string_sym(module, *key).and_then(|s| module.sym.resolve(s))
                            {
                                Some("prototype") if !proto_to_cls.contains_key(&r) => {
                                    untracked_fn_proto_vals.insert(r);
                                }
                                Some("__proto__") if !proto_to_cls.contains_key(&r) => {
                                    instance_proto_vals.insert(r);
                                }
                                _ => {}
                            }
                        }
                        Op::Call {
                            callee,
                            kind: CallKind::Direct | CallKind::Dynamic,
                            ..
                        } if is_get_prototype_of_callee(module, *callee) => {
                            instance_proto_vals.insert(r);
                        }
                        Op::Mov { .. }
                        | Op::ThrowUndefinedIfHole { .. }
                        | Op::ThrowUndefinedIfHoleWithName { .. }
                        | Op::Phi { .. } => {
                            proto_copy_relays.push(iid);
                        }
                        _ => {}
                    }
                }
            }
        }
        if (!untracked_fn_proto_vals.is_empty() || !instance_proto_vals.is_empty())
            && !proto_copy_relays.is_empty()
        {
            let mut copy_consumers: ConsumerIndex<ValueId> = ConsumerIndex::new();
            let mut copy_wl: Worklist<u32> = Worklist::with_domain(proto_copy_relays.len());
            for (idx, &iid) in proto_copy_relays.iter().enumerate() {
                let Ok(rn) = u32::try_from(idx) else { continue };
                if rn == u32::MAX {
                    continue;
                }
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                let mut link_src = |src: ValueId| {
                    copy_consumers.add(src, rn);
                    if untracked_fn_proto_vals.contains(&src) || instance_proto_vals.contains(&src)
                    {
                        copy_wl.push(rn);
                    }
                };
                match &inst.op {
                    Op::Mov { src }
                    | Op::ThrowUndefinedIfHole { value: src, .. }
                    | Op::ThrowUndefinedIfHoleWithName { value: src, .. } => link_src(*src),
                    Op::Phi { entries } => entries.iter().for_each(|e| link_src(e.value)),
                    _ => {}
                }
            }
            while let Some(rn) = copy_wl.pop() {
                let Some(inst) = module.inst(proto_copy_relays[rn as usize]) else {
                    continue;
                };
                let Some(r) = inst.result else { continue };
                let (add_u, add_i) = match &inst.op {
                    Op::Mov { src }
                    | Op::ThrowUndefinedIfHole { value: src, .. }
                    | Op::ThrowUndefinedIfHoleWithName { value: src, .. } => (
                        untracked_fn_proto_vals.contains(src),
                        instance_proto_vals.contains(src),
                    ),
                    Op::Phi { entries } => (
                        entries
                            .iter()
                            .any(|e| untracked_fn_proto_vals.contains(&e.value)),
                        entries
                            .iter()
                            .any(|e| instance_proto_vals.contains(&e.value)),
                    ),
                    _ => continue,
                };
                if (add_u && untracked_fn_proto_vals.insert(r))
                    | (add_i && instance_proto_vals.insert(r))
                {
                    copy_consumers.wake(&r, &mut copy_wl);
                }
            }
        }

        let mut indexed_proto_stores: HashSet<InstId> = HashSet::new();
        let mut open_proto_classes: HashSet<InstId> = HashSet::new();
        let mut escaped_cls_sites: HashSet<InstId> = HashSet::new();
        let mut any_untracked_fn_proto_mutated = false;
        let mut has_dyn_super_or_proto_store = false;
        let mut has_dyn_named_accessor = false;
        let mut potentially_overwritten_method_syms: HashSet<Sym> = HashSet::new();
        let mut own_written_or_accessor_syms: HashSet<Sym> = HashSet::new();
        let mut proto_callable_defs: HashSet<InstId> = HashSet::new();

        for fd in &module.functions {
            for &b in &fd.blocks {
                let Some(bb) = module.block(b) else { continue };
                for &iid in &bb.insts {
                    let Some(inst) = module.inst(iid) else {
                        continue;
                    };
                    match &inst.op {
                        Op::StoreProp {
                            object,
                            name,
                            value: mval,
                        }
                        | Op::StoreOwnPropName {
                            object,
                            name,
                            value: mval,
                            ..
                        }
                        | Op::DefineMethod {
                            object,
                            name,
                            func: mval,
                            ..
                        }
                        | Op::EtsStoreByName {
                            obj: object,
                            field: name,
                            val: mval,
                        } => {
                            let pobj = peel_movs(module, *object);
                            if let Some(&cls_site) =
                                proto_to_cls.get(object).or_else(|| proto_to_cls.get(&pobj))
                            {
                                let prop_s = module.sym.resolve(*name);
                                if matches!(prop_s, Some("__proto__" | "constructor")) {
                                    if prop_s == Some("__proto__") {
                                        open_proto_classes.insert(cls_site);
                                    }
                                    continue;
                                }
                                if let Some(mfid) = erek_ir::query::peel_closure_func(module, *mval)
                                {
                                    indexed_proto_stores.insert(iid);
                                    if let Some(ValueDef::Inst(viid)) =
                                        module.value(peel_movs(module, *mval)).map(|v| v.def)
                                    {
                                        proto_callable_defs.insert(viid);
                                        if let Some(Op::AllocClosure { func: inner }) =
                                            module.inst(viid).map(|i| &i.op)
                                            && let Some(ValueDef::Inst(diid)) = module
                                                .value(peel_movs(module, *inner))
                                                .map(|v| v.def)
                                        {
                                            proto_callable_defs.insert(diid);
                                        }
                                    }
                                    if matches!(
                                        module.func(mfid).map(|f| f.kind),
                                        Some(FunctionKind::Getter | FunctionKind::Setter)
                                    ) {
                                        class_inst_has_accessor.insert((cls_site, *name));
                                        non_exclusive_funcs.insert(mfid);
                                    } else {
                                        push_unique_fn(
                                            methods_tmp.entry((cls_site, *name)).or_default(),
                                            mfid,
                                        );
                                        push_unique_cls(
                                            method_owners_tmp.entry(mfid).or_default(),
                                            cls_site,
                                        );
                                    }
                                } else {
                                    open_proto_classes.insert(cls_site);
                                    own_written_or_accessor_syms.insert(*name);
                                    if !definitely_not_callable(module, *mval) {
                                        potentially_overwritten_method_syms.insert(*name);
                                    }
                                }
                            } else {
                                own_written_or_accessor_syms.insert(*name);
                                if let Some(&cls_site) =
                                    must_cls.get(object).or_else(|| must_cls.get(&pobj))
                                    && matches!(
                                        module.sym.resolve(*name),
                                        Some("prototype" | "__proto__")
                                    )
                                {
                                    open_proto_classes.insert(cls_site);
                                }
                                if untracked_fn_proto_vals.contains(object)
                                    || untracked_fn_proto_vals.contains(&pobj)
                                {
                                    any_untracked_fn_proto_mutated = true;
                                }
                                if (instance_proto_vals.contains(object)
                                    || instance_proto_vals.contains(&pobj))
                                    && !definitely_not_callable(module, *mval)
                                {
                                    potentially_overwritten_method_syms.insert(*name);
                                }
                            }
                        }
                        Op::StorePropDyn { object, key, value }
                        | Op::StoreOwnPropDyn {
                            object, key, value, ..
                        } => {
                            let pobj = peel_movs(module, *object);
                            if let Some(sym) = const_string_sym(module, *key) {
                                own_written_or_accessor_syms.insert(sym);
                            }
                            if let FieldKey::Named(sym) = classify_dyn_prop_key(module, *key) {
                                own_written_or_accessor_syms.insert(sym);
                            }
                            if let Some(&cls_site) =
                                proto_to_cls.get(object).or_else(|| proto_to_cls.get(&pobj))
                            {
                                open_proto_classes.insert(cls_site);
                            }
                            if let Some(&cls_site) =
                                must_cls.get(object).or_else(|| must_cls.get(&pobj))
                            {
                                match classify_dyn_prop_key(module, *key) {
                                    FieldKey::Named(sym) => {
                                        if matches!(
                                            module.sym.resolve(sym),
                                            Some("prototype" | "__proto__")
                                        ) {
                                            open_proto_classes.insert(cls_site);
                                        }
                                    }
                                    FieldKey::AnyDynamic => {
                                        open_proto_classes.insert(cls_site);
                                    }
                                    FieldKey::AnyIndex => {}
                                }
                            }
                            if untracked_fn_proto_vals.contains(object)
                                || untracked_fn_proto_vals.contains(&pobj)
                            {
                                any_untracked_fn_proto_mutated = true;
                            }
                            if (instance_proto_vals.contains(object)
                                || instance_proto_vals.contains(&pobj))
                                && !definitely_not_callable(module, *value)
                            {
                                match classify_dyn_prop_key(module, *key) {
                                    FieldKey::Named(sym) => {
                                        potentially_overwritten_method_syms.insert(sym);
                                    }
                                    FieldKey::AnyIndex | FieldKey::AnyDynamic => {
                                        has_dyn_super_or_proto_store = true;
                                    }
                                }
                            }
                        }
                        Op::LoadPropDyn { object, key } => {
                            let pobj = peel_movs(module, *object);
                            if const_string_sym(module, *key).is_none()
                                && let Some(&cls_site) =
                                    must_cls.get(object).or_else(|| must_cls.get(&pobj))
                            {
                                escaped_cls_sites.insert(cls_site);
                            }
                        }
                        Op::DefineGetterSetterByValue { key, .. } => {
                            if !reactive.is_sealed_accessor_attach(iid) {
                                match const_string_sym(module, *key) {
                                    Some(sym) => {
                                        own_written_or_accessor_syms.insert(sym);
                                    }
                                    None => {
                                        has_dyn_named_accessor = true;
                                    }
                                }
                            }
                        }
                        Op::StoreSuper { key, value, .. } => {
                            if let erek_ir::SuperKey::Name(sym) = key {
                                own_written_or_accessor_syms.insert(*sym);
                            }
                            if !definitely_not_callable(module, *value) {
                                match key {
                                    erek_ir::SuperKey::Name(sym) => {
                                        potentially_overwritten_method_syms.insert(*sym);
                                    }
                                    erek_ir::SuperKey::Dynamic(_) => {
                                        has_dyn_super_or_proto_store = true;
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
        }

        // Check for escaped `Cls.prototype` / `Cls` values and standalone function uses.
        for fd in &module.functions {
            let class_id = fd.class_id;
            for &b in &fd.blocks {
                let Some(bb) = module.block(b) else { continue };
                for &iid in &bb.insts {
                    let Some(inst) = module.inst(iid) else {
                        continue;
                    };
                    match &inst.op {
                        Op::DefineFunc { body, .. } if !proto_callable_defs.contains(&iid) => {
                            if !reactive.is_sealed_accessor_attach(iid) {
                                non_exclusive_funcs.insert(*body);
                            }
                        }
                        Op::LoadConst(cid) if !proto_callable_defs.contains(&iid) => {
                            if let Some(ConstView::MethodRef { func: mfid, .. }) =
                                module.consts.get(*cid)
                            {
                                non_exclusive_funcs.insert(mfid);
                            }
                        }
                        _ => {}
                    }
                    inst.op.for_each_operand(|ov| {
                        if let Some(ValueDef::Const(cid)) = module.value(ov).map(|v| v.def)
                            && let Some(ConstView::MethodRef { func: mfid, .. }) =
                                module.consts.get(cid)
                        {
                            non_exclusive_funcs.insert(mfid);
                        }
                        if let Some(&cls_site) = proto_to_cls.get(&ov) {
                            let proto_safe = match &inst.op {
                                Op::Mov { .. }
                                | Op::ThrowUndefinedIfHole { .. }
                                | Op::ThrowUndefinedIfHoleWithName { .. } => inst
                                    .result
                                    .is_none_or(|r| proto_to_cls.get(&r) == Some(&cls_site)),
                                Op::Phi { .. } => inst
                                    .result
                                    .is_some_and(|r| proto_to_cls.get(&r) == Some(&cls_site)),
                                Op::StoreProp { object, value, .. }
                                | Op::StoreOwnPropName { object, value, .. } => {
                                    indexed_proto_stores.contains(&iid)
                                        && *object == ov
                                        && *value != ov
                                }
                                Op::DefineMethod {
                                    object, func: mval, ..
                                } => {
                                    indexed_proto_stores.contains(&iid)
                                        && *object == ov
                                        && *mval != ov
                                }
                                Op::DefineGetterSetterByValue {
                                    obj,
                                    getter,
                                    setter,
                                    ..
                                } => {
                                    reactive.is_sealed_accessor_attach(iid)
                                        && *obj == ov
                                        && *getter != ov
                                        && *setter != ov
                                }
                                _ => false,
                            };
                            if !proto_safe {
                                open_proto_classes.insert(cls_site);
                            }
                        }
                        if let Some(&cls_site) = must_cls.get(&ov) {
                            let cls_safe = match &inst.op {
                                Op::Mov { .. }
                                | Op::ThrowUndefinedIfHole { .. }
                                | Op::ThrowUndefinedIfHoleWithName { .. } => inst
                                    .result
                                    .is_none_or(|r| must_cls.get(&r) == Some(&cls_site)),
                                Op::Phi { .. } => inst
                                    .result
                                    .is_some_and(|r| must_cls.get(&r) == Some(&cls_site)),
                                Op::DefineClass(d) | Op::DefineSendableClass(d) => {
                                    d.heritage == Some(ov)
                                }
                                Op::Call {
                                    callee,
                                    args,
                                    kind: CallKind::New | CallKind::NewSpread,
                                    ..
                                } => *callee == ov && !args.contains(&ov),
                                Op::LoadProp { object, .. } => *object == ov,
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
                                } => {
                                    *object == ov
                                        && *value != ov
                                        && !matches!(
                                            module.sym.resolve(*name),
                                            Some("prototype" | "__proto__")
                                        )
                                }
                                Op::DefineMethod {
                                    object, func: mval, ..
                                } => *object == ov && *mval != ov,
                                Op::DefineGetterSetterByValue {
                                    obj,
                                    getter,
                                    setter,
                                    ..
                                } => {
                                    reactive.is_sealed_accessor_attach(iid)
                                        && *obj == ov
                                        && *getter != ov
                                        && *setter != ov
                                }
                                Op::PutLexVar {
                                    env,
                                    level,
                                    slot,
                                    value,
                                    kind,
                                } => {
                                    *value == ov
                                        && env.as_value() != Some(ov)
                                        && env_stack_at
                                            .get(iid.index())
                                            .and_then(|es| es.chain(*kind))
                                            .and_then(|ch| ch.at_level(*level))
                                            .is_some_and(|e| {
                                                !e.unknown
                                                    && !e.sites.is_empty()
                                                    && e.sites.iter().all(|&s| {
                                                        lex_cls.get(&(s, *slot))
                                                            == Some(&MustClsState::Exact(cls_site))
                                                    })
                                            })
                                }
                                Op::StoreModuleVar { index, value } => {
                                    *value == ov
                                        && mod_cls.get(&ModuleSlotRef {
                                            class_id,
                                            slot: *index,
                                        }) == Some(&MustClsState::Exact(cls_site))
                                }
                                _ => is_pure_primitive_op(module, &inst.op),
                            };
                            if !cls_safe {
                                escaped_cls_sites.insert(cls_site);
                            }
                        }
                        if untracked_fn_proto_vals.contains(&ov) {
                            let fn_proto_read_only = match &inst.op {
                                Op::Mov { .. }
                                | Op::ThrowUndefinedIfHole { .. }
                                | Op::ThrowUndefinedIfHoleWithName { .. }
                                | Op::Phi { .. } => true,
                                Op::LoadProp { object, .. }
                                | Op::LoadPropIdx { object, .. }
                                | Op::LoadPropDyn { object, .. } => *object == ov,
                                _ => is_pure_primitive_op(module, &inst.op),
                            };
                            if !fn_proto_read_only && !reactive.is_polyfill_reflect_set(iid) {
                                any_untracked_fn_proto_mutated = true;
                            }
                        }
                        if instance_proto_vals.contains(&ov) {
                            match &inst.op {
                                Op::DefineGetterSetterByValue { obj, key, .. } if *obj == ov => {
                                    if let Some(sym) = const_string_sym(module, *key) {
                                        potentially_overwritten_method_syms.insert(sym);
                                    } else {
                                        has_dyn_super_or_proto_store = true;
                                    }
                                }
                                Op::CopyDataProps { dst, .. }
                                | Op::SetObjectWithProto { obj: dst, .. }
                                    if *dst == ov =>
                                {
                                    has_dyn_super_or_proto_store = true;
                                }
                                Op::Call {
                                    callee,
                                    args,
                                    kind: CallKind::Direct | CallKind::Dynamic,
                                    ..
                                } if args.first() == Some(&ov) => {
                                    let pcal = peel_movs(module, *callee);
                                    if let Some(ValueDef::Inst(liid)) =
                                        module.value(pcal).map(|v| v.def)
                                        && let Some(Op::LoadProp { name, .. }) =
                                            module.inst(liid).map(|i| &i.op)
                                        && matches!(
                                            module.sym.resolve(*name),
                                            Some(
                                                "assign"
                                                    | "defineProperty"
                                                    | "defineProperties"
                                                    | "set"
                                                    | "setPrototypeOf"
                                            )
                                        )
                                    {
                                        has_dyn_super_or_proto_store = true;
                                    }
                                }
                                _ => {}
                            }
                        }
                    });
                }
            }
        }
        if any_untracked_fn_proto_mutated {
            open_proto_classes.extend(escaped_cls_sites);
        }

        // 4. Build clean static superclass map (`class_super_site`) and validate
        //    complete static chains with non-custom-returning constructors.
        let mut class_super_site: HashMap<InstId, InstId> = HashMap::new();
        let mut class_ctor_of: HashMap<InstId, FuncId> = HashMap::new();
        let mut unresolved_heritage_classes: HashSet<InstId> = HashSet::new();

        for &(cls_site, _in_fn, ctor, heritage) in raw_class_defs {
            class_ctor_of.insert(cls_site, ctor);
            let Some(hv) = heritage.filter(|&h| !is_nullish_const(module, h)) else {
                continue;
            };
            let phv = peel_movs(module, hv);
            if let Some(sup_site) = must_cls
                .get(&hv)
                .copied()
                .or_else(|| must_cls.get(&phv).copied())
                .or_else(|| reactive.class_super_of(cls_site))
                && sup_site != cls_site
            {
                class_super_site.insert(cls_site, sup_site);
            } else if !reactive.is_direct_sdk_base_class(cls_site) {
                unresolved_heritage_classes.insert(cls_site);
            }
        }

        let mut clean_ctor_cache: HashMap<FuncId, bool> = HashMap::new();
        let mut clean_class_sites: HashSet<InstId> = HashSet::new();
        for &(cls_site, ..) in raw_class_defs {
            let mut cur = cls_site;
            let mut visited = HashSet::new();
            let mut ok = true;
            loop {
                if visited.len() >= 64
                    || !visited.insert(cur)
                    || open_proto_classes.contains(&cur)
                    || unresolved_heritage_classes.contains(&cur)
                {
                    ok = false;
                    break;
                }
                let Some(&c_ctor) = class_ctor_of.get(&cur) else {
                    ok = false;
                    break;
                };
                let ctor_clean = *clean_ctor_cache.entry(c_ctor).or_insert_with(|| {
                    ctor_has_no_custom_return(
                        module,
                        links,
                        env_stack_at,
                        lex_captured_mutated,
                        c_ctor,
                    )
                });
                if !ctor_clean {
                    ok = false;
                    break;
                }
                match class_super_site.get(&cur).copied() {
                    Some(sup) => cur = sup,
                    None => break,
                }
            }
            if ok {
                clean_class_sites.insert(cls_site);
            }
        }

        // 5. Map `CallKind::New` sites to clean concrete `DefineClass` sites.
        let mut new_site_to_class: HashMap<InstId, InstId> = HashMap::new();
        if !clean_class_sites.is_empty() {
            for fd in &module.functions {
                for &b in &fd.blocks {
                    let Some(bb) = module.block(b) else { continue };
                    for &iid in &bb.insts {
                        let Some(Op::Call {
                            callee,
                            kind: CallKind::New | CallKind::NewSpread,
                            ..
                        }) = module.inst(iid).map(|i| &i.op)
                        else {
                            continue;
                        };
                        let pcal = peel_movs(module, *callee);
                        let base_edge = base.edge_at(iid);
                        if let Some(be) = base_edge
                            && let CallTargets::Resolved(ts) = &be.targets
                            && ts.len() > 1
                        {
                            continue;
                        }
                        let cls_opt = must_cls
                            .get(callee)
                            .copied()
                            .or_else(|| must_cls.get(&pcal).copied())
                            .or_else(|| {
                                let be = base_edge?;
                                if !be.resolution_complete {
                                    return None;
                                }
                                let CallTargets::Resolved(ts) = &be.targets else {
                                    return None;
                                };
                                let [ctor_fid] = ts.as_slice() else {
                                    return None;
                                };
                                let [cs] = ctor_class_sites.get(ctor_fid)?.as_slice() else {
                                    return None;
                                };
                                Some(*cs)
                            });
                        if let Some(cls_site) = cls_opt
                            && clean_class_sites.contains(&cls_site)
                        {
                            new_site_to_class.insert(iid, cls_site);
                        }
                    }
                }
            }
        }

        let class_inst_methods = methods_tmp
            .into_iter()
            .map(|(k, v)| (k, v.into_boxed_slice()))
            .collect();
        let exclusive_inst_method_owners = method_owners_tmp
            .into_iter()
            .filter(|(f, _)| !non_exclusive_funcs.contains(f))
            .map(|(f, v)| (f, v.into_boxed_slice()))
            .collect();

        Self {
            has_dyn_super_or_proto_store,
            has_dyn_named_accessor,
            potentially_overwritten_method_syms,
            own_written_or_accessor_syms,
            clean_class_sites,
            new_site_to_class,
            class_super_site,
            class_inst_methods,
            class_inst_has_accessor,
            exclusive_inst_method_owners,
        }
    }

    #[inline]
    pub(super) fn should_install_filter(&self, prop: Sym) -> bool {
        !self.has_dyn_super_or_proto_store
            && !self.new_site_to_class.is_empty()
            && !self.potentially_overwritten_method_syms.contains(&prop)
    }

    #[inline]
    pub(super) fn may_have_named_override(&self, prop: Sym) -> bool {
        self.has_dyn_named_accessor || self.own_written_or_accessor_syms.contains(&prop)
    }

    #[inline]
    pub(super) fn class_of_new_site(&self, new_site: InstId) -> Option<InstId> {
        self.new_site_to_class.get(&new_site).copied()
    }

    fn is_same_or_ancestor(&self, anc: InstId, mut cur: InstId) -> bool {
        let mut steps = 0usize;
        loop {
            if cur == anc {
                return true;
            }
            if steps >= 64 {
                return false;
            }
            match self.class_super_site.get(&cur) {
                Some(&sup) => {
                    cur = sup;
                    steps += 1;
                }
                None => return false,
            }
        }
    }

    pub(super) fn allows_concrete_class(
        &self,
        concrete_cls_site: InstId,
        prop: Sym,
        callee_fid: FuncId,
    ) -> bool {
        let mut cur = concrete_cls_site;
        let mut steps = 0usize;
        loop {
            if self.class_inst_has_accessor.contains(&(cur, prop)) {
                return true;
            }
            if let Some(methods) = self.class_inst_methods.get(&(cur, prop))
                && !methods.is_empty()
            {
                return methods.contains(&callee_fid);
            }
            if steps >= 64 {
                return true;
            }
            match self.class_super_site.get(&cur) {
                Some(&sup) => {
                    cur = sup;
                    steps += 1;
                }
                None => break,
            }
        }
        if let Some(def_sites) = self.exclusive_inst_method_owners.get(&callee_fid)
            && !def_sites.is_empty()
        {
            return def_sites
                .iter()
                .any(|&def_cls| self.is_same_or_ancestor(def_cls, concrete_cls_site));
        }
        true
    }

    /// Whether `call_iid` inside `caller` is a `this.<prop>(...)` call on
    /// `caller`'s own `this` parameter where `callee_fid` is an exclusive
    /// non-accessor instance method of clean static-chain class(es) and `<prop>`
    /// is never overwritten — so an unrecorded invocation of `caller` cannot
    /// dispatch `call_iid` to `callee_fid` unless `callee_fid` (or an owning
    /// class/instance) itself escaped into `escaped_objs`.
    pub(super) fn is_protected_from_unrecorded_this_dispatch(
        &self,
        module: &Module,
        caller: FuncId,
        call_iid: InstId,
        callee_fid: FuncId,
    ) -> bool {
        let Some(def_sites) = self.exclusive_inst_method_owners.get(&callee_fid) else {
            return false;
        };
        if def_sites.is_empty()
            || !def_sites
                .iter()
                .all(|cs| self.clean_class_sites.contains(cs))
        {
            return false;
        }
        let Some(Op::Call {
            callee: callee_val,
            this: Some(this_arg),
            kind,
            ..
        }) = module.inst(call_iid).map(|i| &i.op)
        else {
            return false;
        };
        let Some(prop_sym) =
            extract_instance_method_call_prop(module, *callee_val, *this_arg, *kind)
        else {
            return false;
        };
        if !self.should_install_filter(prop_sym) {
            return false;
        }
        let Some(caller_fd) = module.func(caller) else {
            return false;
        };
        let caller_this = frame_slots_of(module, caller)
            .filter(|slots| caller_fd.params.len() >= slots.implicit_count())
            .and_then(|slots| slots.this_index())
            .and_then(|idx| caller_fd.params.get(idx).copied());
        caller_this == Some(peel_movs(module, *this_arg))
    }
}

impl<'m> Pta<'m> {
    /// Execute one [`Handler::FilterThis`] step inside `drain_fires` without recursion.
    pub(super) fn fire_filter_this_handler(
        &mut self,
        handler_id: u32,
        dst: Ptr,
        prop: Sym,
        callee: FuncId,
        o: Obj,
    ) {
        match o {
            Obj::Unknown | Obj::GlobalThis | Obj::Proto(_) => {
                self.add_fact(dst, o);
            }
            Obj::Site {
                site: inst_site,
                ctx: inst_ctx,
                ..
            } => {
                let Some(concrete_cls_site) = self.this_filter.class_of_new_site(inst_site) else {
                    self.add_fact(dst, o);
                    return;
                };
                let inst_loc = ObjLoc::Site(inst_site, inst_ctx);
                let overridden_on_inst = self.locs.is_tainted(inst_loc)
                    || self.locs.is_copied(inst_loc)
                    || self.loc_accessors.contains_key(&(inst_loc, prop))
                    || self.locs.buckets(inst_loc).is_some_and(|b| b.has_dynamic())
                    || self.locs.own_written_slots(inst_loc).is_some_and(|ow| {
                        ow.has_named(prop)
                            || ow.has_dynamic()
                            || (is_numeric_prop_sym(self.module, prop) && ow.has_index())
                    });
                if overridden_on_inst
                    || self
                        .this_filter
                        .allows_concrete_class(concrete_cls_site, prop, callee)
                {
                    self.add_fact(dst, o);
                } else {
                    self.locs.push_wild_waiter(inst_loc, (handler_id, o));
                    if self.this_filter.may_have_named_override(prop) {
                        self.filter_this_named_waiters
                            .entry((inst_loc, prop))
                            .or_default()
                            .push((handler_id, o));
                    }
                    if is_numeric_prop_sym(self.module, prop) {
                        self.locs.push_index_waiter(inst_loc, (handler_id, o));
                    }
                }
            }
        }
    }

    /// One-shot drain of wildcard `FilterThis` waiters when `loc` permanently
    /// gains `Slot::Dynamic`, `copied_locs`, or `tainted_locs`.
    pub(super) fn drain_filter_this_wild_waiters(&mut self, loc: ObjLoc) {
        let waiters = self.locs.take_wild_waiters(loc);
        if !waiters.is_empty() {
            for &(id, o) in &waiters {
                self.graph.clear_fired(id, o);
            }
            for (id, o) in waiters.into_iter().rev() {
                self.fire_stack.push(FireStep::Fire(id, o));
            }
        }
    }

    /// One-shot drain of named `FilterThis` waiters when `loc` permanently gains
    /// an own property or accessor for `prop`.
    pub(super) fn drain_filter_this_named_waiters(&mut self, loc: ObjLoc, prop: Sym) {
        if let Some(waiters) = self.filter_this_named_waiters.remove(&(loc, prop)) {
            for &(id, o) in &waiters {
                self.graph.clear_fired(id, o);
            }
            for (id, o) in waiters.into_iter().rev() {
                self.fire_stack.push(FireStep::Fire(id, o));
            }
        }
    }

    /// One-shot drain of numeric-index `FilterThis` waiters when `loc` permanently
    /// gains an own `Slot::Index`.
    pub(super) fn drain_filter_this_index_waiters(&mut self, loc: ObjLoc) {
        let waiters = self.locs.take_index_waiters(loc);
        if !waiters.is_empty() {
            for &(id, o) in &waiters {
                self.graph.clear_fired(id, o);
            }
            for (id, o) in waiters.into_iter().rev() {
                self.fire_stack.push(FireStep::Fire(id, o));
            }
        }
    }
}
