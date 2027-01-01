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

use erek_ir::collections::BitSet;
use erek_ir::query::{CarrierPolicy, ValueRoots};
use erek_ir::{
    BlockId, CallKind, ConstView, FuncId, FunctionKind, InstId, LexEnvKind, Module, Op, Sym,
    ValueDef, ValueId,
};

use crate::callgraph::{CallGraph, CallTargets, ReactiveModelIndex};
use crate::dataflow::callable::{classify_dyn_prop_key, const_string_sym, definitely_not_callable};
use crate::dataflow::heap::{FieldKey, peel_movs};
use crate::dataflow::slot_flow::{May, MayDomain, OpenFlags, SlotFlow, SlotFlowBuilder, SlotKey};
use crate::frame::frame_slots_of;
use crate::module_link::{ModuleLinkTable, ModuleSlotRef};

use super::env::EnvState;
use super::graph::{DetHashMap, DetHashSet};
use super::scan::{
    class_named_methods, is_numeric_prop_sym, is_pure_primitive_op, is_super_call_kind,
};
use super::solver::{FireStep, Pta};
use super::{Obj, ObjLoc, Ptr};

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

pub(super) struct MustClsTables {
    pub(super) must_cls: DetHashMap<ValueId, InstId>,
    cls_flow: SlotFlow<May<InstId>>,
    roots: ValueRoots,
}

pub(super) fn compute_must_cls(
    module: &Module,
    links: &ModuleLinkTable,
    reactive: &ReactiveModelIndex,
    env_stack_at: &[Arc<EnvState>],
) -> MustClsTables {
    let num_values = module.values.len();
    let roots = ValueRoots::build(module, CarrierPolicy::HOLE_GUARDS);
    let mut seen_defs = BitSet::new(num_values);
    let mut builder: SlotFlowBuilder<May<InstId>> = SlotFlowBuilder::new();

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
                    builder.poison_duplicate_value(r, May::open(OpenFlags::ESCAPED));
                }
                match &inst.op {
                    Op::DefineClass(_) | Op::DefineSendableClass(_) => {
                        if first_def
                            && let Some(r) = inst.result
                            && r.index() < num_values
                        {
                            builder.seed_base_value(r, May::singleton(iid));
                        }
                    }
                    Op::Call { args, .. } => {
                        if reactive.is_observed_decorator_call(iid)
                            && first_def
                            && let Some(r) = inst.result
                            && r.index() < num_values
                        {
                            if let [arg0] = args.as_slice() {
                                builder.add_copy(*arg0, r);
                            } else {
                                builder.seed(SlotKey::Value(r), May::open(OpenFlags::ESCAPED));
                            }
                        }
                    }
                    Op::Mov { src }
                    | Op::ThrowUndefinedIfHole { value: src, .. }
                    | Op::ThrowUndefinedIfHoleWithName { value: src, .. } => {
                        if first_def
                            && let Some(r) = inst.result
                            && r.index() < num_values
                        {
                            builder.add_copy(*src, r);
                        }
                    }
                    Op::Phi { entries } => {
                        if first_def
                            && let Some(r) = inst.result
                            && r.index() < num_values
                        {
                            builder.add_phi(entries, r);
                        }
                    }
                    Op::PutLexVar {
                        level,
                        slot,
                        value,
                        kind,
                        ..
                    } => {
                        if *kind == LexEnvKind::Patch {
                            continue;
                        }
                        let entry_opt = env_stack_at
                            .get(iid.index())
                            .and_then(|es| es.chain(*kind))
                            .and_then(|ch| ch.at_level(*level));
                        if let Some(entry) = entry_opt.filter(|e| !e.unknown && !e.sites.is_empty())
                        {
                            let eids: Vec<u32> = entry.sites.iter().map(|s| s.raw()).collect();
                            builder.add_lex_put_eids(
                                module,
                                &roots,
                                fd.class_id,
                                *kind,
                                *slot,
                                *value,
                                &eids,
                            );
                        } else {
                            builder.add_lex_put_eids(
                                module,
                                &roots,
                                fd.class_id,
                                *kind,
                                *slot,
                                *value,
                                &[],
                            );
                            builder.seed(
                                SlotKey::UnmappedRecordPut {
                                    class_id: fd.class_id,
                                    kind: *kind,
                                    slot: *slot,
                                },
                                May::open(OpenFlags::ESCAPED),
                            );
                        }
                    }
                    Op::GetLexVar {
                        level, slot, kind, ..
                    } => {
                        if first_def
                            && let Some(r) = inst.result
                            && r.index() < num_values
                        {
                            let entry_opt = (*kind != LexEnvKind::Patch)
                                .then(|| {
                                    env_stack_at
                                        .get(iid.index())
                                        .and_then(|es| es.chain(*kind))
                                        .and_then(|ch| ch.at_level(*level))
                                })
                                .flatten()
                                .filter(|e| !e.unknown && !e.sites.is_empty());
                            if let Some(entry) = entry_opt {
                                let eids: Vec<u32> = entry.sites.iter().map(|s| s.raw()).collect();
                                builder.add_lex_get_eids(
                                    fd.class_id,
                                    *kind,
                                    *slot,
                                    false,
                                    r,
                                    &eids,
                                );
                            } else {
                                builder.seed(SlotKey::Value(r), May::open(OpenFlags::ESCAPED));
                            }
                        }
                    }
                    Op::StoreModuleVar { index, value } if links.has_multi_record_esm() => {
                        builder.add_module_store(module, &roots, fd.class_id, *index, *value);
                    }
                    Op::LoadModuleVar { index, kind } => {
                        if first_def
                            && let Some(r) = inst.result
                            && r.index() < num_values
                        {
                            if links.has_multi_record_esm() {
                                builder.add_module_load(
                                    links,
                                    fd.class_id,
                                    *index,
                                    kind.is_local(),
                                    r,
                                );
                            } else {
                                builder.seed(SlotKey::Value(r), May::open(OpenFlags::ESCAPED));
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    let domain: MayDomain<InstId> = MayDomain::closed_world(1);
    let cls_flow = builder.solve(module, &roots, &domain);
    let mut must_cls: DetHashMap<ValueId, InstId> = DetHashMap::default();
    for (r, fact) in cls_flow.iter_values() {
        if let Some(cs) = fact.exact_copied() {
            must_cls.insert(r, cs);
        }
    }

    MustClsTables {
        must_cls,
        cls_flow,
        roots,
    }
}

fn compute_proto_to_cls(
    module: &Module,
    roots: &ValueRoots,
    must_cls: &DetHashMap<ValueId, InstId>,
) -> DetHashMap<ValueId, InstId> {
    if must_cls.is_empty() {
        return DetHashMap::default();
    }
    let num_values = module.values.len();
    let mut seen_defs = BitSet::new(num_values);
    let mut builder: SlotFlowBuilder<May<InstId>> = SlotFlowBuilder::new();
    let mut has_proto_seed = false;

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
                    builder.poison_duplicate_value(r, May::open(OpenFlags::ESCAPED));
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
                            builder.seed_base_value(r, May::singleton(cls_site));
                            has_proto_seed = true;
                        }
                    }
                    Op::Mov { src }
                    | Op::ThrowUndefinedIfHole { value: src, .. }
                    | Op::ThrowUndefinedIfHoleWithName { value: src, .. } => {
                        if let Some(r) = inst.result
                            && r.index() < num_values
                        {
                            builder.add_copy(*src, r);
                        }
                    }
                    Op::Phi { entries } => {
                        if let Some(r) = inst.result
                            && r.index() < num_values
                        {
                            builder.add_phi(entries, r);
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    if !has_proto_seed {
        return DetHashMap::default();
    }

    let domain: MayDomain<InstId> =
        MayDomain::closed_world(1).with_nullish_flags(OpenFlags::NULLISH);
    let proto_flow = builder.solve(module, roots, &domain);
    let mut proto_to_cls: DetHashMap<ValueId, InstId> = DetHashMap::default();
    for (r, fact) in proto_flow.iter_values() {
        if let Some(cs) = fact.exact_copied() {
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
            cls_flow,
            roots,
        } = compute_must_cls(module, links, reactive, env_stack_at);

        // 2. Order-independent worklist tracking of `Cls.prototype` SSA values
        //    (`proto_to_cls`) and static instance methods & accessors per `(cls_site, prop)`.
        let proto_to_cls = compute_proto_to_cls(module, &roots, &must_cls);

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
        for grp in &reactive.member_index.shared_accessor_groups {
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
            let mut copy_builder: SlotFlowBuilder<May<u8>> = SlotFlowBuilder::new();
            let mut sorted_untracked: Vec<ValueId> =
                untracked_fn_proto_vals.iter().copied().collect();
            sorted_untracked.sort_unstable();
            for v in sorted_untracked {
                copy_builder.seed(SlotKey::Value(v), May::singleton(0u8));
            }
            let mut sorted_instance: Vec<ValueId> = instance_proto_vals.iter().copied().collect();
            sorted_instance.sort_unstable();
            for v in sorted_instance {
                copy_builder.seed(SlotKey::Value(v), May::singleton(1u8));
            }
            for &iid in &proto_copy_relays {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                let Some(r) = inst.result else {
                    continue;
                };
                match &inst.op {
                    Op::Mov { src }
                    | Op::ThrowUndefinedIfHole { value: src, .. }
                    | Op::ThrowUndefinedIfHoleWithName { value: src, .. } => {
                        copy_builder.add_copy(*src, r);
                    }
                    Op::Phi { entries } => {
                        copy_builder.add_phi(entries, r);
                    }
                    _ => {}
                }
            }
            let copy_domain: MayDomain<u8> = MayDomain::forward_only(2);
            let copy_flow = copy_builder.solve(module, &roots, &copy_domain);
            for (val, fact) in copy_flow.iter_values() {
                if fact.known.contains(&0u8) {
                    untracked_fn_proto_vals.insert(val);
                }
                if fact.known.contains(&1u8) {
                    instance_proto_vals.insert(val);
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
                                                        cls_flow
                                                            .get(SlotKey::Env {
                                                                env_id: s.raw(),
                                                                slot: *slot,
                                                            })
                                                            .and_then(May::exact_copied)
                                                            == Some(cls_site)
                                                    })
                                            })
                                }
                                Op::StoreModuleVar { index, value } => {
                                    *value == ov
                                        && cls_flow
                                            .get(SlotKey::Module(ModuleSlotRef {
                                                class_id,
                                                slot: *index,
                                            }))
                                            .and_then(May::exact_copied)
                                            == Some(cls_site)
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
