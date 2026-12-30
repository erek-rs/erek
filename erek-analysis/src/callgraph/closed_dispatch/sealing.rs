//! Carrier propagation, prototype/accessor attachment, mutator-cone instance
//! sealing, and callable/wrapper escape classification (Passes 2–4; `#97`).

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};

use erek_ir::collections::BitSet;
use erek_ir::op::SuperKey;
use erek_ir::query::{ConstPropKey, const_id_of, peel_closure_func, resolve_const_prop_key};
use erek_ir::usedef::ModuleUses;
use erek_ir::{
    CallKind, ClassId, ConstView, FuncId, FunctionKind, InstId, LexEnvKind, Module, Op, Sym,
    ValueDef, ValueId,
};

use super::ClosedDispatchOracle;
use super::eval::{
    ClosedClassInfo, ClosedObjLitInfo, MAX_CLOSED_PROV, callee_prop_load,
    collect_func_global_obj_carriers, edge_is_pruned_exceptional, is_definitely_primitive_val,
    is_fresh_plain_alloc_val, is_nullish_const_val, is_object_or_reflect_global, may_be_null_val,
    peel_closure_func_val, plain_alloc_inst_id,
};
use super::harvest::{
    AccessorAttachCand, ApplyCallSite, ClosedHarvest, MemberAttachCand, PlainContainerEntry,
    SingletonOwner, WrapperEscapeSite, push_unique_sym, push_unique_u32, unique_home_owner,
    unique_inst_or_ctor_class,
};
use super::param_flow::{FuncParamFlowSummaries, ParamFlowBuildEnv};
use super::pta_sealing::{OwnerSlices, compute_pta_mutated_sites, is_proxy_callee};
use super::reactive_sealing::{
    CallerEscape, CallerEscapeEnv, FuncUsesView, caller_escapes_call_result,
    certify_fresh_array_result_if_unshadowed, func_escaped_as_val_for_ret,
    is_accessor_or_open_define_method, is_bound_declare_watch_cb_operand,
    is_clean_builtin_member_sym, is_clean_plain_container_val, is_non_mutating_clean_builtin_call,
    is_non_mutating_reactive_call, is_provably_empty_plain_obj_source, is_reflective_mut_call,
    is_safe_own_builtin_carrier_recv_call, is_safe_view_render_class_arg,
    is_unshadowed_fresh_array_builtin_prop_load, is_unshadowed_fresh_array_method_call,
    may_reach_unclean_fresh_alloc_val, must_be_obj_lit_val, must_be_user_cls_or_sealed_proto,
    must_be_user_cls_val_with_carriers,
};
use crate::callgraph::CallGraph;
use crate::callgraph::reactive::{ReactiveModelIndex, ViewRenderCall};
use crate::control::CoroutineIndex;
use crate::dataflow::callable::{
    FuncBitSet, ParamBinding, classify_dyn_prop_key, definitely_not_callable, param_binding,
};
use crate::dataflow::heap::{FieldKey, peel_movs};
use crate::dataflow::ifds::CallGraphOracle;
use crate::dataflow::lex_env::StaticLexEnvIndex;
use crate::execution::{ExecutionError, SolverBudget};
use crate::module_link::{ModuleLinkTable, ModuleSlotRef};

struct CarrierGroundCtx<'a> {
    module: &'a Module,
    links: &'a ModuleLinkTable,
    static_lex_env: &'a StaticLexEnvIndex,
    reactive: &'a ReactiveModelIndex,
    lex_stores: &'a BTreeMap<(u32, u16), Vec<(FuncId, ValueId)>>,
    unsealed_lex_env_sites: &'a HashSet<InstId>,
    unmapped_lex_put_classes: &'a HashSet<ClassId>,
    class_by_inst: &'a [Option<u32>],
    this_param_func: &'a HashMap<ValueId, usize>,
    inst_or_ctor_classes_of: &'a [Vec<u32>],
    static_owner_classes_of: &'a [Vec<u32>],
    classes: &'a [ClosedClassInfo],
}

impl CarrierGroundCtx<'_> {
    fn incoming_preds(
        &self,
        v: ValueId,
        allow_observed_call: bool,
        out: &mut Vec<ValueId>,
    ) -> bool {
        let Some(ValueDef::Inst(iid)) = self.module.value(v).map(|val| val.def) else {
            return false;
        };
        let Some(inst) = self.module.inst(iid) else {
            return false;
        };
        match &inst.op {
            Op::Mov { src }
            | Op::ThrowUndefinedIfHole { value: src, .. }
            | Op::ThrowUndefinedIfHoleWithName { value: src, .. } => {
                out.push(*src);
                true
            }
            Op::Call { args, .. }
                if allow_observed_call && self.reactive.is_observed_decorator_call(iid) =>
            {
                if let [arg0] = args.as_slice() {
                    out.push(*arg0);
                    true
                } else {
                    false
                }
            }
            Op::Phi { entries } => {
                for entry in entries {
                    if !edge_is_pruned_exceptional(self.module, &entry.edge) {
                        out.push(entry.value);
                    }
                }
                !out.is_empty()
            }
            Op::GetLexVar { slot, kind, .. } => {
                if *kind == LexEnvKind::Patch {
                    return false;
                }
                let Some(owner_fid) = self.links.inst_func(self.module, iid) else {
                    return false;
                };
                let Some(owner_fd) = self.module.func(owner_fid) else {
                    return false;
                };
                let eids = self.static_lex_env.env_ids_at(iid);
                if self.unmapped_lex_put_classes.contains(&owner_fd.class_id)
                    || eids.is_empty()
                    || self
                        .static_lex_env
                        .explicit_sites_at(iid)
                        .iter()
                        .any(|es| self.unsealed_lex_env_sites.contains(es))
                {
                    return false;
                }
                for &eid in eids {
                    let Some(stores) = self.lex_stores.get(&(eid, *slot)) else {
                        return false;
                    };
                    if stores.is_empty() {
                        return false;
                    }
                    for &(_sf, sv) in stores {
                        out.push(sv);
                    }
                }
                !out.is_empty()
            }
            Op::LoadModuleVar { index, kind } => {
                let Some(owner_fid) = self.links.inst_func(self.module, iid) else {
                    return false;
                };
                let Some(owner_fd) = self.module.func(owner_fid) else {
                    return false;
                };
                if kind.is_local() {
                    let sr = ModuleSlotRef {
                        class_id: owner_fd.class_id,
                        slot: *index,
                    };
                    if self.links.is_module_slot_dynamically_imported(sr) {
                        return false;
                    }
                    let stores = self.links.stored_values(sr);
                    if stores.is_empty() {
                        return false;
                    }
                    for &(_sf, sv) in stores {
                        out.push(sv);
                    }
                    true
                } else if let Some(t) = self.links.external_load(owner_fd.class_id, *index) {
                    if t.unresolved_external
                        || t.slots.is_empty()
                        || !t.namespace_classes.is_empty()
                        || !t.json_consts.is_empty()
                    {
                        return false;
                    }
                    for &sr in &t.slots {
                        if self.links.is_module_slot_dynamically_imported(sr) {
                            return false;
                        }
                        let stores = self.links.stored_values(sr);
                        if stores.is_empty() {
                            return false;
                        }
                        for &(_sf, sv) in stores {
                            out.push(sv);
                        }
                    }
                    !out.is_empty()
                } else {
                    false
                }
            }
            _ => false,
        }
    }

    fn verify_all_paths(
        &self,
        raw_v: ValueId,
        allow_observed_call: bool,
        mut classify_leaf: impl FnMut(ValueId) -> Option<bool>,
    ) -> bool {
        let mut stack: Vec<ValueId> = vec![raw_v];
        let mut visited_set: HashSet<ValueId> = HashSet::from([raw_v]);
        let mut visited_order: Vec<ValueId> = vec![raw_v];
        let mut non_leaves: Vec<(ValueId, Vec<ValueId>)> = Vec::new();
        let mut grounded: HashSet<ValueId> = HashSet::new();

        while let Some(cur) = stack.pop() {
            match classify_leaf(cur) {
                Some(true) => {
                    grounded.insert(cur);
                    continue;
                }
                Some(false) => return false,
                None => {}
            }
            let mut preds = Vec::new();
            if !self.incoming_preds(cur, allow_observed_call, &mut preds) {
                return false;
            }
            for &p in &preds {
                if visited_set.insert(p) {
                    visited_order.push(p);
                    stack.push(p);
                }
            }
            non_leaves.push((cur, preds));
        }

        if grounded.is_empty() {
            return false;
        }

        let mut changed = true;
        while changed {
            changed = false;
            for (v, preds) in &non_leaves {
                if !grounded.contains(v) && preds.iter().any(|p| grounded.contains(p)) {
                    grounded.insert(*v);
                    changed = true;
                }
            }
        }

        grounded.len() == visited_order.len()
    }

    fn must_resolve_unique_user_cls(&self, raw_v: ValueId) -> Option<u32> {
        let mut unique_cidx: Option<u32> = None;
        let ok = self.verify_all_paths(raw_v, true, |v| {
            let leaf_cidx = match self.module.value(v).map(|val| val.def) {
                Some(ValueDef::Inst(iid)) => self.class_by_inst.get(iid.index()).copied().flatten(),
                Some(ValueDef::Param(_)) => self.this_param_func.get(&v).copied().and_then(|fi| {
                    if !self
                        .inst_or_ctor_classes_of
                        .get(fi)
                        .is_some_and(Vec::is_empty)
                    {
                        return None;
                    }
                    let [cidx] = self.static_owner_classes_of.get(fi)?.as_slice() else {
                        return None;
                    };
                    self.classes
                        .get(*cidx as usize)
                        .is_some_and(|c| c.class_obj_sealed)
                        .then_some(*cidx)
                }),
                _ => None,
            }?;
            match unique_cidx {
                None => {
                    unique_cidx = Some(leaf_cidx);
                    Some(true)
                }
                Some(prev) if prev == leaf_cidx => Some(true),
                Some(_) => Some(false),
            }
        });
        if ok { unique_cidx } else { None }
    }

    fn must_be_any_user_cls(&self, raw_v: ValueId) -> bool {
        self.verify_all_paths(raw_v, true, |v| {
            match self.module.value(v).map(|val| val.def) {
                Some(ValueDef::Inst(iid))
                    if self
                        .class_by_inst
                        .get(iid.index())
                        .copied()
                        .flatten()
                        .is_some() =>
                {
                    Some(true)
                }
                Some(ValueDef::Param(_)) => self.this_param_func.get(&v).copied().and_then(|fi| {
                    let scs = self.static_owner_classes_of.get(fi)?;
                    (!scs.is_empty()
                        && self
                            .inst_or_ctor_classes_of
                            .get(fi)
                            .is_some_and(Vec::is_empty)
                        && scs.iter().all(|&cidx| {
                            self.classes
                                .get(cidx as usize)
                                .is_some_and(|c| c.class_obj_sealed)
                        }))
                    .then_some(true)
                }),
                _ => None,
            }
        })
    }

    fn must_be_grounded_obj_lit(
        &self,
        obj_lits: &BTreeMap<InstId, ClosedObjLitInfo>,
        raw_v: ValueId,
    ) -> bool {
        must_be_obj_lit_val(self.module, raw_v)
            || self.verify_all_paths(raw_v, false, |v| {
                if let Some(ValueDef::Inst(iid)) = self.module.value(v).map(|val| val.def)
                    && (obj_lits.contains_key(&iid)
                        || matches!(
                            self.module.inst(iid).map(|i| &i.op),
                            Some(Op::AllocObject { .. })
                        ))
                {
                    Some(true)
                } else {
                    None
                }
            })
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal pipeline stage taking owned Pass-1 tables and returning ClosedHarvest"
)]
pub(super) fn seal_carriers_and_instances(
    module: &Module,
    uses: &ModuleUses,
    links: &ModuleLinkTable,
    static_lex_env: &StaticLexEnvIndex,
    _coroutines: &CoroutineIndex,
    reactive: &ReactiveModelIndex,
    callgraph: &CallGraph,
    oracle: &dyn ClosedDispatchOracle,
    harness_fid: Option<FuncId>,
    has_dyn_global_store: bool,
    solver_budget: &mut SolverBudget<'_>,
    func_entry_inst: Vec<Option<InstId>>,
    this_param_of: Vec<Option<ValueId>>,
    mut classes: Vec<ClosedClassInfo>,
    class_by_inst: Vec<Option<u32>>,
    mut method_owner: Vec<SingletonOwner<(u32, bool)>>,
    mut method_syms_of: Vec<Vec<Sym>>,
    ctor_owner: Vec<SingletonOwner<u32>>,
    mut inst_or_ctor_classes_of: Vec<Vec<u32>>,
    mut all_owner_classes_of: Vec<Vec<u32>>,
    mut static_owner_classes_of: Vec<Vec<u32>>,
    mut obj_lits: BTreeMap<InstId, ClosedObjLitInfo>,
    lex_stores: BTreeMap<(u32, u16), Vec<(FuncId, ValueId)>>,
    lex_explicit_readers: HashMap<(InstId, u16), Vec<(FuncId, ValueId)>>,
    unsealed_lex_env_sites: HashSet<InstId>,
    unmapped_lex_put_classes: HashSet<ClassId>,
    mod_slot_keys: BTreeSet<ModuleSlotRef>,
    global_written_syms: HashSet<Sym>,
    mut open_callable_written_base: HashSet<Sym>,
    mut all_named_stores: Vec<(FuncId, ValueId, Sym, ValueId)>,
    func_own_prop_names: HashSet<(FuncId, Sym)>,
    proto_loads_cand: Vec<(FuncId, InstId, ValueId, ValueId)>,
    mut member_attach_cands: Vec<MemberAttachCand>,
    mut accessor_attach_cands: Vec<AccessorAttachCand>,
    mut attached_accessor_funcs: Vec<FuncId>,
    func_sync_returns: Vec<Vec<ValueId>>,
    func_ret_nullish_only: Vec<bool>,
    func_is_async_or_gen: Vec<bool>,
    func_has_variadic: Vec<bool>,
    apply_calls: Vec<ApplyCallSite>,
) -> Result<ClosedHarvest, ExecutionError> {
    let n_funcs = module.functions.len();
    let n_classes = classes.len();

    let mut sealed_proto_loads: HashMap<InstId, u32> = HashMap::new();
    let mut class_attach_insts: HashSet<InstId> = HashSet::new();
    let mut static_written: Vec<HashSet<Sym>> = vec![HashSet::new(); n_classes];
    let mut ctor_new_calls: Vec<Vec<InstId>> = vec![Vec::new(); n_classes];
    let mut val_cls: HashMap<ValueId, Vec<u32>> = HashMap::new();
    let mut pta_unmodeled_unsealed_class_objs: HashSet<u32> = HashSet::new();

    if n_classes > 0 || !obj_lits.is_empty() {
        let mut this_param_func: HashMap<ValueId, usize> = HashMap::new();
        for (fi, &tp_opt) in this_param_of.iter().enumerate() {
            if let Some(tp) = tp_opt {
                this_param_func.entry(tp).or_insert(fi);
            }
        }
        let mut lex_cls: HashMap<(u32, u16), Vec<u32>> = HashMap::new();
        let mut mod_cls: HashMap<ModuleSlotRef, Vec<u32>> = HashMap::new();
        let mut val_lit: HashMap<ValueId, Vec<InstId>> = HashMap::new();
        let mut lex_lit: HashMap<(u32, u16), Vec<InstId>> = HashMap::new();
        let mut mod_lit: HashMap<ModuleSlotRef, Vec<InstId>> = HashMap::new();
        let mut lit_forwarded_call_args: HashSet<(InstId, usize)> = HashSet::new();
        let mut overflow_cls: HashSet<u32> = HashSet::new();
        let mut overflow_lit: HashSet<InstId> = HashSet::new();

        for (fi, scs) in static_owner_classes_of.iter().enumerate() {
            if !scs.is_empty()
                && let Some(tp) = this_param_of.get(fi).copied().flatten()
            {
                let dst = val_cls.entry(tp).or_default();
                for &cidx in scs {
                    if !dst.contains(&cidx) {
                        dst.push(cidx);
                    }
                }
            }
        }
        for (iid_idx, c_opt) in class_by_inst.iter().enumerate() {
            if let Some(cidx) = *c_opt
                && let Some(res) = module
                    .inst(InstId::new(iid_idx as u32))
                    .and_then(|i| i.result)
            {
                val_cls.entry(res).or_default().push(cidx);
            }
        }
        for &lit_iid in obj_lits.keys() {
            if let Some(res) = module.inst(lit_iid).and_then(|i| i.result) {
                val_lit.entry(res).or_default().push(lit_iid);
            }
        }

        let push_cls = |dst: &mut Vec<u32>, c: u32, ovf: &mut HashSet<u32>, changed: &mut bool| {
            if !dst.contains(&c) {
                if dst.len() < MAX_CLOSED_PROV {
                    dst.push(c);
                    *changed = true;
                } else if ovf.insert(c) {
                    *changed = true;
                }
            }
        };
        let push_lit =
            |dst: &mut Vec<InstId>, l: InstId, ovf: &mut HashSet<InstId>, changed: &mut bool| {
                if !dst.contains(&l) {
                    if dst.len() < MAX_CLOSED_PROV {
                        dst.push(l);
                        *changed = true;
                    } else if ovf.insert(l) {
                        *changed = true;
                    }
                }
            };

        let mut carrier_insts: Vec<(FuncId, InstId)> = Vec::new();
        for (fi, fd) in module.functions.iter().enumerate() {
            let fid = FuncId::new(fi as u32);
            if Some(fid) == harness_fid || fd.blocks.is_empty() {
                continue;
            }
            for &b in &fd.blocks {
                let Some(bb) = module.block(b) else { continue };
                for &iid in &bb.insts {
                    let Some(inst) = module.inst(iid) else {
                        continue;
                    };
                    let is_carrier = match &inst.op {
                        Op::Mov { .. } | Op::Phi { .. } | Op::LoadModuleVar { .. } => {
                            inst.result.is_some()
                        }
                        Op::GetLexVar { kind, .. } => {
                            *kind != LexEnvKind::Patch && inst.result.is_some()
                        }
                        Op::PutLexVar { kind, .. } => *kind != LexEnvKind::Patch,
                        Op::StoreModuleVar { .. } => true,
                        Op::Call {
                            args,
                            kind:
                                CallKind::Direct
                                | CallKind::Dynamic
                                | CallKind::New
                                | CallKind::Super
                                | CallKind::SuperArrow,
                            ..
                        } => !args.is_empty(),
                        _ => false,
                    };
                    if is_carrier {
                        carrier_insts.push((fid, iid));
                    }
                }
            }
        }

        const MAX_CARRIER_PASSES: usize = 64;
        let mut pass = 0usize;
        let mut carrier_capped = false;
        loop {
            let mut carrier_changed = false;
            for &(fid, iid) in &carrier_insts {
                let fi = fid.index();
                let Some(fd) = module.func(fid) else {
                    continue;
                };
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                match &inst.op {
                    Op::Mov { src } => {
                        if let Some(r) = inst.result {
                            if let Some(cs) = val_cls.get(src).cloned() {
                                let dst = val_cls.entry(r).or_default();
                                for c in cs {
                                    push_cls(dst, c, &mut overflow_cls, &mut carrier_changed);
                                }
                            }
                            if let Some(ls) = val_lit.get(src).cloned() {
                                let dst = val_lit.entry(r).or_default();
                                for l in ls {
                                    push_lit(dst, l, &mut overflow_lit, &mut carrier_changed);
                                }
                            }
                        }
                    }
                    Op::Phi { entries } => {
                        if let Some(r) = inst.result {
                            let mut c_acc = Vec::new();
                            let mut l_acc = Vec::new();
                            let mut dummy = false;
                            for entry in entries {
                                if edge_is_pruned_exceptional(module, &entry.edge) {
                                    continue;
                                }
                                if let Some(cs) = val_cls.get(&entry.value) {
                                    for &c in cs {
                                        push_cls(&mut c_acc, c, &mut overflow_cls, &mut dummy);
                                    }
                                }
                                if let Some(ls) = val_lit.get(&entry.value) {
                                    for &l in ls {
                                        push_lit(&mut l_acc, l, &mut overflow_lit, &mut dummy);
                                    }
                                }
                            }
                            if !c_acc.is_empty() {
                                let dst = val_cls.entry(r).or_default();
                                for c in c_acc {
                                    push_cls(dst, c, &mut overflow_cls, &mut carrier_changed);
                                }
                            }
                            if !l_acc.is_empty() {
                                let dst = val_lit.entry(r).or_default();
                                for l in l_acc {
                                    push_lit(dst, l, &mut overflow_lit, &mut carrier_changed);
                                }
                            }
                        }
                    }
                    Op::PutLexVar {
                        slot, value, kind, ..
                    } if *kind != LexEnvKind::Patch => {
                        for &eid in static_lex_env.env_ids_at(iid) {
                            if let Some(cs) = val_cls.get(value) {
                                let dst = lex_cls.entry((eid, *slot)).or_default();
                                for &c in cs {
                                    push_cls(dst, c, &mut overflow_cls, &mut carrier_changed);
                                }
                            }
                            if let Some(ls) = val_lit.get(value) {
                                let dst = lex_lit.entry((eid, *slot)).or_default();
                                for &l in ls {
                                    push_lit(dst, l, &mut overflow_lit, &mut carrier_changed);
                                }
                            }
                        }
                    }
                    Op::GetLexVar { slot, kind, .. } if *kind != LexEnvKind::Patch => {
                        if let Some(r) = inst.result {
                            for &eid in static_lex_env.env_ids_at(iid) {
                                if let Some(cs) = lex_cls.get(&(eid, *slot)) {
                                    let dst = val_cls.entry(r).or_default();
                                    for &c in cs {
                                        push_cls(dst, c, &mut overflow_cls, &mut carrier_changed);
                                    }
                                }
                                if let Some(ls) = lex_lit.get(&(eid, *slot)) {
                                    let dst = val_lit.entry(r).or_default();
                                    for &l in ls {
                                        push_lit(dst, l, &mut overflow_lit, &mut carrier_changed);
                                    }
                                }
                            }
                        }
                    }
                    Op::StoreModuleVar { index, value } => {
                        let sr = ModuleSlotRef {
                            class_id: fd.class_id,
                            slot: *index,
                        };
                        if let Some(cs) = val_cls.get(value) {
                            let dst = mod_cls.entry(sr).or_default();
                            for &c in cs {
                                push_cls(dst, c, &mut overflow_cls, &mut carrier_changed);
                            }
                        }
                        if let Some(ls) = val_lit.get(value) {
                            let dst = mod_lit.entry(sr).or_default();
                            for &l in ls {
                                push_lit(dst, l, &mut overflow_lit, &mut carrier_changed);
                            }
                        }
                    }
                    Op::LoadModuleVar { index, kind } => {
                        if let Some(r) = inst.result {
                            if kind.is_local() {
                                let sr = ModuleSlotRef {
                                    class_id: fd.class_id,
                                    slot: *index,
                                };
                                if let Some(cs) = mod_cls.get(&sr) {
                                    let dst = val_cls.entry(r).or_default();
                                    for &c in cs {
                                        push_cls(dst, c, &mut overflow_cls, &mut carrier_changed);
                                    }
                                }
                                if let Some(ls) = mod_lit.get(&sr) {
                                    let dst = val_lit.entry(r).or_default();
                                    for &l in ls {
                                        push_lit(dst, l, &mut overflow_lit, &mut carrier_changed);
                                    }
                                }
                            } else if let Some(t) = links.external_load(fd.class_id, *index) {
                                for sr in &t.slots {
                                    if let Some(cs) = mod_cls.get(sr) {
                                        let dst = val_cls.entry(r).or_default();
                                        for &c in cs {
                                            push_cls(
                                                dst,
                                                c,
                                                &mut overflow_cls,
                                                &mut carrier_changed,
                                            );
                                        }
                                    }
                                    if let Some(ls) = mod_lit.get(sr) {
                                        let dst = val_lit.entry(r).or_default();
                                        for &l in ls {
                                            push_lit(
                                                dst,
                                                l,
                                                &mut overflow_lit,
                                                &mut carrier_changed,
                                            );
                                        }
                                    }
                                }
                            }
                        }
                    }
                    Op::Call {
                        callee,
                        this,
                        args,
                        kind:
                            kind @ (CallKind::Direct
                            | CallKind::Dynamic
                            | CallKind::New
                            | CallKind::Super
                            | CallKind::SuperArrow),
                    } => {
                        if reactive.is_observed_decorator_call(iid)
                            && let Some(r) = inst.result
                            && let [arg0] = args.as_slice()
                            && let Some(cs) = val_cls.get(arg0).cloned()
                        {
                            let dst = val_cls.entry(r).or_default();
                            for c in cs {
                                push_cls(dst, c, &mut overflow_cls, &mut carrier_changed);
                            }
                        }
                        let mut resolved_cals: Vec<FuncId> =
                            callgraph.callees_of_call_at(iid).to_vec();
                        if resolved_cals.is_empty()
                            && *kind == CallKind::New
                            && let Some(cs) = val_cls.get(callee)
                            && !cs.is_empty()
                        {
                            for &c in cs {
                                if let Some(cls) = classes.get(c as usize)
                                    && !resolved_cals.contains(&cls.ctor)
                                {
                                    resolved_cals.push(cls.ctor);
                                }
                            }
                        }
                        let cals_internal_ok = !resolved_cals.is_empty()
                            && resolved_cals.iter().all(|&cf| {
                                Some(cf) != harness_fid
                                    && !func_has_variadic[cf.index()]
                                    && matches!(
                                        param_binding(module, cf),
                                        ParamBinding::Precise { .. }
                                    )
                                    && module.func(cf).is_some_and(|cfd| {
                                        !cfd.is_external && !cfd.blocks.is_empty()
                                    })
                            });
                        let call_target_closed = !reactive.is_indirect_callback_call(iid)
                            && cals_internal_ok
                            && (callgraph
                                .edge_at(iid)
                                .is_some_and(|e| e.resolution_complete)
                                || (*kind == CallKind::New
                                    && val_cls.get(callee).is_some_and(|cs| {
                                        !cs.is_empty()
                                            && cs.iter().all(|&c| {
                                                classes.get(c as usize).is_some_and(|cls| {
                                                    cls.ctor_self_well_behaved
                                                        && resolved_cals.contains(&cls.ctor)
                                                })
                                            })
                                    }))
                                || (matches!(kind, CallKind::Direct | CallKind::Dynamic)
                                    && this.is_some()
                                    && unique_home_owner(&ctor_owner, &method_owner, fi)
                                        .is_some()
                                    && resolved_cals.iter().all(|&cf| {
                                        unique_home_owner(&ctor_owner, &method_owner, cf.index())
                                            .is_some()
                                    })));
                        if call_target_closed {
                            for (ai, &av) in args.iter().enumerate() {
                                if *callee == av || *this == Some(av) {
                                    continue;
                                }
                                if let Some(ls) = val_lit.get(&av).cloned() {
                                    carrier_changed |= lit_forwarded_call_args.insert((iid, ai));
                                    for &cf in &resolved_cals {
                                        if let ParamBinding::Precise { formal_base, .. } =
                                            param_binding(module, cf)
                                            && let Some(cfd) = module.func(cf)
                                            && let Some(&fv) = cfd.params.get(formal_base + ai)
                                        {
                                            let dst = val_lit.entry(fv).or_default();
                                            for l in &ls {
                                                push_lit(
                                                    dst,
                                                    *l,
                                                    &mut overflow_lit,
                                                    &mut carrier_changed,
                                                );
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
            if !carrier_changed {
                break;
            }
            pass += 1;
            if pass >= MAX_CARRIER_PASSES {
                carrier_capped = true;
                break;
            }
        }
        if carrier_capped {
            for (cidx_u, cls) in classes.iter_mut().enumerate() {
                cls.class_obj_sealed = false;
                pta_unmodeled_unsealed_class_objs.insert(cidx_u as u32);
            }
            for lit in obj_lits.values_mut() {
                lit.sealed = false;
            }
        }
        for c in overflow_cls {
            if let Some(cls) = classes.get_mut(c as usize) {
                cls.class_obj_sealed = false;
                pta_unmodeled_unsealed_class_objs.insert(c);
            }
        }
        for l in overflow_lit {
            if let Some(lit) = obj_lits.get_mut(&l) {
                lit.sealed = false;
            }
        }

        let resolve_enclosing_cls = |val: ValueId,
                                     fn_id: FuncId,
                                     val_cls_map: &HashMap<ValueId, Vec<u32>>,
                                     cls_slice: &[ClosedClassInfo],
                                     inst_or_ctor_slice: &[Vec<u32>],
                                     static_owner_slice: &[Vec<u32>]|
         -> Option<u32> {
            let pv = peel_movs(module, val);
            if let Some(ValueDef::Inst(ciid)) = module.value(pv).map(|v| v.def)
                && let Some(cidx) = class_by_inst.get(ciid.index()).copied().flatten()
                && cls_slice.get(cidx as usize).map(|c| c.enclosing_func) == Some(fn_id)
            {
                return Some(cidx);
            }
            let gctx = CarrierGroundCtx {
                module,
                links,
                static_lex_env,
                reactive,
                lex_stores: &lex_stores,
                unsealed_lex_env_sites: &unsealed_lex_env_sites,
                unmapped_lex_put_classes: &unmapped_lex_put_classes,
                class_by_inst: &class_by_inst,
                this_param_func: &this_param_func,
                inst_or_ctor_classes_of: inst_or_ctor_slice,
                static_owner_classes_of: static_owner_slice,
                classes: cls_slice,
            };
            let cidx = gctx.must_resolve_unique_user_cls(val)?;
            if let Some(cs) = val_cls_map.get(&val).or_else(|| val_cls_map.get(&pv))
                && cs.as_slice() == [cidx]
                && cls_slice
                    .get(cidx as usize)
                    .is_some_and(|c| c.enclosing_func == fn_id && c.class_obj_sealed)
            {
                return Some(cidx);
            }
            None
        };

        for (pfid, piid, pobj, pres) in proto_loads_cand {
            let Some(cidx) = resolve_enclosing_cls(
                pobj,
                pfid,
                &val_cls,
                &classes,
                &inst_or_ctor_classes_of,
                &static_owner_classes_of,
            ) else {
                continue;
            };
            let Some(pfd) = module.func(pfid) else {
                continue;
            };
            let all_uses_attach = pfd.blocks.iter().all(|&ub| {
                module.block(ub).is_none_or(|ubb| {
                    ubb.insts.iter().all(|&ui| {
                        let Some(uinst) = module.inst(ui) else {
                            return true;
                        };
                        let mut uses_pres = false;
                        uinst.op.for_each_operand(|ov| {
                            if peel_movs(module, ov) == pres {
                                uses_pres = true;
                            }
                        });
                        if !uses_pres {
                            return true;
                        }
                        match &uinst.op {
                            Op::Mov { .. } => true,
                            Op::DefineMethod {
                                object,
                                name,
                                func: mv,
                                ..
                            }
                            | Op::StoreOwnPropName {
                                object,
                                name,
                                value: mv,
                                ..
                            }
                            | Op::StoreProp {
                                object,
                                name,
                                value: mv,
                            } => {
                                peel_movs(module, *object) == pres
                                    && peel_movs(module, *mv) != pres
                                    && !matches!(
                                        module.sym.resolve(*name),
                                        Some("__proto__" | "constructor")
                                    )
                                    && peel_closure_func(module, *mv).is_some()
                            }
                            Op::DefineGetterSetterByValue {
                                obj,
                                key,
                                getter,
                                setter,
                                set_name,
                            } => {
                                peel_movs(module, *obj) == pres
                                    && peel_movs(module, *key) != pres
                                    && peel_movs(module, *getter) != pres
                                    && peel_movs(module, *setter) != pres
                                    && peel_movs(module, *set_name) != pres
                                    && matches!(
                                        classify_dyn_prop_key(module, *key),
                                        FieldKey::Named(sname)
                                            if !matches!(
                                                module.sym.resolve(sname),
                                                Some("__proto__" | "constructor")
                                            )
                                    )
                                    && (is_nullish_const_val(module, *getter)
                                        || peel_closure_func(module, *getter).is_some())
                                    && (is_nullish_const_val(module, *setter)
                                        || peel_closure_func(module, *setter).is_some())
                            }
                            _ => false,
                        }
                    })
                })
            });
            if all_uses_attach {
                sealed_proto_loads.insert(piid, cidx);
            }
        }

        let mut new_static_method_this = false;
        for (iid, sfid, sobj, sname, sval, is_def_method) in
            std::mem::take(&mut member_attach_cands)
        {
            let po = peel_movs(module, sobj);
            let mut attached: Option<(u32, bool, FuncId)> = None;
            if let Some(mfid) = peel_closure_func(module, sval) {
                if let Some(cidx) = resolve_enclosing_cls(
                    sobj,
                    sfid,
                    &val_cls,
                    &classes,
                    &inst_or_ctor_classes_of,
                    &static_owner_classes_of,
                ) {
                    if !matches!(module.sym.resolve(sname), Some("prototype" | "__proto__")) {
                        attached = Some((cidx, true, mfid));
                    }
                } else if let Some(ValueDef::Inst(oiid)) = module.value(po).map(|v| v.def)
                    && let Some(&cidx) = sealed_proto_loads.get(&oiid)
                    && classes.get(cidx as usize).map(|c| c.enclosing_func) == Some(sfid)
                    && !matches!(module.sym.resolve(sname), Some("__proto__" | "constructor"))
                {
                    attached = Some((cidx, false, mfid));
                }
            }
            if let Some((cidx, is_static, mfid)) = attached {
                class_attach_insts.insert(iid);
                if let Some(mslot) = method_owner.get_mut(mfid.index()) {
                    mslot.record((cidx, is_static));
                }
                if let Some(sslot) = method_syms_of.get_mut(mfid.index()) {
                    push_unique_sym(sslot, sname);
                }
                if let Some(ac) = all_owner_classes_of.get_mut(mfid.index()) {
                    push_unique_u32(ac, cidx);
                }
                if is_static {
                    if let Some(sc) = static_owner_classes_of.get_mut(mfid.index()) {
                        push_unique_u32(sc, cidx);
                    }
                    if let Some(tp) = this_param_of.get(mfid.index()).copied().flatten() {
                        let dst = val_cls.entry(tp).or_default();
                        if !dst.contains(&cidx) {
                            dst.push(cidx);
                            new_static_method_this = true;
                        }
                    }
                } else if let Some(ic) = inst_or_ctor_classes_of.get_mut(mfid.index()) {
                    push_unique_u32(ic, cidx);
                }
                let mkind = module.func(mfid).map(|f| f.kind);
                if let Some(cls) = classes.get_mut(cidx as usize) {
                    match mkind {
                        Some(FunctionKind::Getter) => {
                            attached_accessor_funcs.push(mfid);
                            if is_static {
                                cls.static_accessors.insert(sname);
                                if cls.static_methods.contains_key(&sname) {
                                    cls.ambiguous_static.insert(sname);
                                }
                                if let Some(prev) = cls.static_getters.insert(sname, mfid)
                                    && prev != mfid
                                {
                                    cls.ambiguous_static.insert(sname);
                                }
                            } else {
                                cls.instance_accessors.insert(sname);
                                if cls.instance_methods.contains_key(&sname) {
                                    cls.ambiguous_instance.insert(sname);
                                }
                                if let Some(prev) = cls.instance_getters.insert(sname, mfid)
                                    && prev != mfid
                                {
                                    cls.ambiguous_instance.insert(sname);
                                }
                            }
                        }
                        Some(FunctionKind::Setter) => {
                            attached_accessor_funcs.push(mfid);
                            if is_static {
                                cls.static_accessors.insert(sname);
                                if cls.static_methods.contains_key(&sname) {
                                    cls.ambiguous_static.insert(sname);
                                }
                            } else {
                                cls.instance_accessors.insert(sname);
                                if cls.instance_methods.contains_key(&sname) {
                                    cls.ambiguous_instance.insert(sname);
                                }
                            }
                        }
                        _ => {
                            if is_static {
                                if cls.static_accessors.contains(&sname) {
                                    cls.ambiguous_static.insert(sname);
                                }
                                if let Some(prev) = cls.static_methods.insert(sname, mfid)
                                    && prev != mfid
                                {
                                    cls.ambiguous_static.insert(sname);
                                }
                            } else {
                                if cls.instance_accessors.contains(&sname) {
                                    cls.ambiguous_instance.insert(sname);
                                }
                                if let Some(prev) = cls.instance_methods.insert(sname, mfid)
                                    && prev != mfid
                                {
                                    cls.ambiguous_instance.insert(sname);
                                }
                            }
                        }
                    }
                }
            } else if is_def_method {
                if !is_fresh_plain_alloc_val(module, sobj) && !is_nullish_const_val(module, sobj) {
                    open_callable_written_base.insert(sname);
                }
            } else {
                all_named_stores.push((sfid, sobj, sname, sval));
            }
        }

        for (iid, afid, aobj, akey, agetter, asetter, aset_name) in
            std::mem::take(&mut accessor_attach_cands)
        {
            let po = peel_movs(module, aobj);
            let operands_disjoint = peel_movs(module, akey) != po
                && peel_movs(module, agetter) != po
                && peel_movs(module, asetter) != po
                && peel_movs(module, aset_name) != po;
            let getter_resolved = if is_nullish_const_val(module, agetter) {
                Some(None)
            } else {
                peel_closure_func(module, agetter).map(Some)
            };
            let setter_resolved = if is_nullish_const_val(module, asetter) {
                Some(None)
            } else {
                peel_closure_func(module, asetter).map(Some)
            };
            type AttachedAcc = (u32, bool, Sym, Option<FuncId>, Option<FuncId>);
            let mut attached: Option<AttachedAcc> = None;
            if operands_disjoint
                && let (Some(gf_opt), Some(sf_opt), FieldKey::Named(sname)) = (
                    getter_resolved,
                    setter_resolved,
                    classify_dyn_prop_key(module, akey),
                )
            {
                if let Some(cidx) = resolve_enclosing_cls(
                    aobj,
                    afid,
                    &val_cls,
                    &classes,
                    &inst_or_ctor_classes_of,
                    &static_owner_classes_of,
                ) {
                    if !matches!(module.sym.resolve(sname), Some("prototype" | "__proto__")) {
                        attached = Some((cidx, true, sname, gf_opt, sf_opt));
                    }
                } else if let Some(ValueDef::Inst(oiid)) = module.value(po).map(|v| v.def)
                    && let Some(&cidx) = sealed_proto_loads.get(&oiid)
                    && classes.get(cidx as usize).map(|c| c.enclosing_func) == Some(afid)
                    && !matches!(module.sym.resolve(sname), Some("__proto__" | "constructor"))
                {
                    attached = Some((cidx, false, sname, gf_opt, sf_opt));
                }
            }
            if let Some((cidx, is_static, sname, gf_opt, sf_opt)) = attached {
                class_attach_insts.insert(iid);
                if let Some(cls) = classes.get_mut(cidx as usize) {
                    if is_static {
                        cls.static_accessors.insert(sname);
                        if cls.static_methods.contains_key(&sname) {
                            cls.ambiguous_static.insert(sname);
                        }
                        if let Some(gfid) = gf_opt {
                            if let Some(prev) = cls.static_getters.insert(sname, gfid)
                                && prev != gfid
                            {
                                cls.ambiguous_static.insert(sname);
                            }
                        } else if cls.static_getters.contains_key(&sname) {
                            cls.ambiguous_static.insert(sname);
                            cls.static_getters.remove(&sname);
                        }
                    } else {
                        cls.instance_accessors.insert(sname);
                        if cls.instance_methods.contains_key(&sname) {
                            cls.ambiguous_instance.insert(sname);
                        }
                        if let Some(gfid) = gf_opt {
                            if let Some(prev) = cls.instance_getters.insert(sname, gfid)
                                && prev != gfid
                            {
                                cls.ambiguous_instance.insert(sname);
                            }
                        } else if cls.instance_getters.contains_key(&sname) {
                            cls.ambiguous_instance.insert(sname);
                            cls.instance_getters.remove(&sname);
                        }
                    }
                }
                for mfid in [gf_opt, sf_opt].into_iter().flatten() {
                    attached_accessor_funcs.push(mfid);
                    if let Some(mslot) = method_owner.get_mut(mfid.index()) {
                        mslot.record((cidx, is_static));
                    }
                    if let Some(sslot) = method_syms_of.get_mut(mfid.index()) {
                        push_unique_sym(sslot, sname);
                    }
                    if let Some(ac) = all_owner_classes_of.get_mut(mfid.index()) {
                        push_unique_u32(ac, cidx);
                    }
                    if is_static {
                        if let Some(sc) = static_owner_classes_of.get_mut(mfid.index()) {
                            push_unique_u32(sc, cidx);
                        }
                        if let Some(tp) = this_param_of.get(mfid.index()).copied().flatten() {
                            let dst = val_cls.entry(tp).or_default();
                            if !dst.contains(&cidx) {
                                dst.push(cidx);
                                new_static_method_this = true;
                            }
                        }
                    } else if let Some(ic) = inst_or_ctor_classes_of.get_mut(mfid.index()) {
                        push_unique_u32(ic, cidx);
                    }
                }
            } else if !is_fresh_plain_alloc_val(module, aobj)
                && let FieldKey::Named(sname) = classify_dyn_prop_key(module, akey)
            {
                open_callable_written_base.insert(sname);
            }
        }

        if new_static_method_this {
            for &(_fid, iid) in &carrier_insts {
                if let Some(inst) = module.inst(iid)
                    && let Op::Mov { src } = &inst.op
                    && let Some(r) = inst.result
                    && let Some(cs) = val_cls.get(src).cloned()
                {
                    let dst = val_cls.entry(r).or_default();
                    for c in cs {
                        if !dst.contains(&c) && dst.len() < MAX_CLOSED_PROV {
                            dst.push(c);
                        }
                    }
                }
            }
        }

        // Validate every instruction use of `val_cls` and `val_lit`.
        for (fi, fd) in module.functions.iter().enumerate() {
            let fid = FuncId::new(fi as u32);
            if Some(fid) == harness_fid || fd.blocks.is_empty() {
                continue;
            }
            for &b in &fd.blocks {
                let Some(bb) = module.block(b) else { continue };
                for &iid in &bb.insts {
                    let Some(inst) = module.inst(iid) else {
                        continue;
                    };
                    let mut op_vals = Vec::new();
                    inst.op.for_each_operand(|v| {
                        if (val_cls.contains_key(&v) || val_lit.contains_key(&v))
                            && !op_vals.contains(&v)
                        {
                            op_vals.push(v);
                        }
                    });
                    for v in op_vals {
                        if let Some(cs) = val_cls.get(&v) {
                            let ok = if class_attach_insts.contains(&iid) {
                                true
                            } else {
                                match &inst.op {
                                    Op::Mov { .. }
                                    | Op::Phi { .. }
                                    | Op::ThrowUndefinedIfHole { .. }
                                    | Op::ThrowUndefinedIfHoleWithName { .. }
                                    | Op::ThrowIfNotObject { .. }
                                    | Op::Compare { .. }
                                    | Op::BinaryOp { .. }
                                    | Op::UnaryOp { .. }
                                    | Op::TestProp { .. }
                                    | Op::CondBranch { .. }
                                    | Op::Branch { .. }
                                    | Op::Switch(_) => true,
                                    Op::PutLexVar { kind, .. } => {
                                        *kind != LexEnvKind::Patch
                                            && !unmapped_lex_put_classes.contains(&fd.class_id)
                                            && !static_lex_env.env_ids_at(iid).is_empty()
                                    }
                                    Op::AsyncResolve { funcobj, value }
                                    | Op::AsyncReject { funcobj, value }
                                        if *funcobj == v && *value != v =>
                                    {
                                        true
                                    }
                                    Op::StoreModuleVar { index, .. } => {
                                        links.has_multi_record_esm()
                                            && !links.is_module_slot_dynamically_imported(
                                                ModuleSlotRef {
                                                    class_id: fd.class_id,
                                                    slot: *index,
                                                },
                                            )
                                    }
                                    Op::LoadProp { object, name } if *object == v => {
                                        match module.sym.resolve(*name) {
                                            Some("prototype") => {
                                                sealed_proto_loads.contains_key(&iid)
                                            }
                                            Some("__proto__") => false,
                                            _ => true,
                                        }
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
                                    } if *object == v && *value != v => {
                                        let name_ok = !matches!(
                                            module.sym.resolve(*name),
                                            Some("prototype" | "__proto__")
                                        );
                                        if name_ok {
                                            for &c in cs {
                                                if let Some(sw) = static_written.get_mut(c as usize)
                                                {
                                                    sw.insert(*name);
                                                }
                                            }
                                        }
                                        name_ok
                                    }
                                    Op::DefineClass(sub) | Op::DefineSendableClass(sub)
                                        if sub.heritage == Some(v) =>
                                    {
                                        if let Some(sub_cidx) =
                                            class_by_inst.get(iid.index()).copied().flatten()
                                            && let Some(sub_cls) =
                                                classes.get_mut(sub_cidx as usize)
                                        {
                                            for &c in cs {
                                                if c != sub_cidx {
                                                    push_unique_u32(
                                                        &mut sub_cls.heritage_carrier_classes,
                                                        c,
                                                    );
                                                }
                                            }
                                            true
                                        } else {
                                            false
                                        }
                                    }
                                    Op::Call {
                                        callee,
                                        this,
                                        args,
                                        kind: CallKind::New,
                                    } => {
                                        let new_ok = *callee == v
                                            && this.is_none_or(|t| t != v)
                                            && !args.contains(&v);
                                        if new_ok {
                                            for &c in cs {
                                                if let Some(nc) = ctor_new_calls.get_mut(c as usize)
                                                    && !nc.contains(&iid)
                                                {
                                                    nc.push(iid);
                                                }
                                            }
                                        }
                                        new_ok
                                    }
                                    Op::Call {
                                        callee,
                                        this,
                                        args,
                                        kind: CallKind::Direct | CallKind::Dynamic,
                                    } if reactive.is_observed_decorator_call(iid)
                                        && *callee != v
                                        && *this != Some(v)
                                        && args.as_slice() == [v] =>
                                    {
                                        true
                                    }
                                    Op::Call {
                                        kind: CallKind::Direct | CallKind::Dynamic,
                                        ..
                                    } if is_safe_view_render_class_arg(
                                        module, reactive, iid, v,
                                    ) =>
                                    {
                                        true
                                    }
                                    Op::Call {
                                        callee,
                                        this: Some(t),
                                        args,
                                        kind: CallKind::Direct | CallKind::Dynamic | CallKind::Apply,
                                    } if *t == v && *callee != v && !args.contains(&v) => matches!(
                                        module.value(peel_movs(module, *callee)).map(|cv| cv.def),
                                        Some(ValueDef::Inst(ciid))
                                            if matches!(
                                                module.inst(ciid).map(|ci| &ci.op),
                                                Some(
                                                    Op::LoadProp { object, name }
                                                        | Op::DefineMethod { object, name, .. }
                                                ) if (peel_movs(module, *object)
                                                    == peel_movs(module, v)
                                                    || (val_cls.get(object) == Some(cs)
                                                        && (CarrierGroundCtx {
                                                            module,
                                                            links,
                                                            static_lex_env,
                                                            reactive,
                                                            lex_stores: &lex_stores,
                                                            unsealed_lex_env_sites:
                                                                &unsealed_lex_env_sites,
                                                            unmapped_lex_put_classes:
                                                                &unmapped_lex_put_classes,
                                                            class_by_inst: &class_by_inst,
                                                            this_param_func: &this_param_func,
                                                            inst_or_ctor_classes_of:
                                                                &inst_or_ctor_classes_of,
                                                            static_owner_classes_of:
                                                                &static_owner_classes_of,
                                                            classes: &classes,
                                                        })
                                                        .must_be_any_user_cls(*object)))
                                                    && module
                                                        .sym
                                                        .resolve(*name)
                                                        .is_none_or(|s| {
                                                            crate::builtins::classify_function_proto_method(s)
                                                                .is_none()
                                                                && !matches!(
                                                                    s,
                                                                    "__defineGetter__"
                                                                        | "__defineSetter__"
                                                                        | "__lookupGetter__"
                                                                        | "__lookupSetter__"
                                                                )
                                                        })
                                            )
                                    ),
                                    _ => false,
                                }
                            };
                            if !ok {
                                let is_mod_export_only =
                                    matches!(inst.op, Op::StoreModuleVar { .. });
                                for &c in cs {
                                    if let Some(cls) = classes.get_mut(c as usize) {
                                        cls.class_obj_sealed = false;
                                        if !is_mod_export_only {
                                            pta_unmodeled_unsealed_class_objs.insert(c);
                                        }
                                    }
                                }
                            }
                        }
                        if let Some(ls) = val_lit.get(&v) {
                            let ok = match &inst.op {
                                Op::Mov { .. }
                                | Op::Phi { .. }
                                | Op::ThrowUndefinedIfHole { .. }
                                | Op::ThrowUndefinedIfHoleWithName { .. }
                                | Op::ThrowIfNotObject { .. }
                                | Op::Compare { .. }
                                | Op::BinaryOp { .. }
                                | Op::UnaryOp { .. }
                                | Op::TestProp { .. }
                                | Op::CondBranch { .. }
                                | Op::Branch { .. }
                                | Op::Switch(_) => true,
                                Op::PutLexVar { kind, .. } => {
                                    *kind != LexEnvKind::Patch
                                        && !unmapped_lex_put_classes.contains(&fd.class_id)
                                        && !static_lex_env.env_ids_at(iid).is_empty()
                                }
                                Op::StoreModuleVar { index, .. } => {
                                    links.has_multi_record_esm()
                                        && !links.is_module_slot_dynamically_imported(
                                            ModuleSlotRef {
                                                class_id: fd.class_id,
                                                slot: *index,
                                            },
                                        )
                                }
                                Op::LoadProp { object, name } if *object == v => {
                                    module.sym.resolve(*name) != Some("__proto__")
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
                                } if *object == v && *value != v => {
                                    let name_ok = module.sym.resolve(*name) != Some("__proto__");
                                    if name_ok {
                                        for &l in ls {
                                            if let Some(lit) = obj_lits.get_mut(&l) {
                                                let list = lit.stores.entry(*name).or_default();
                                                if !list.contains(&(fid, *value)) {
                                                    list.push((fid, *value));
                                                }
                                            }
                                        }
                                    }
                                    name_ok
                                }
                                Op::DefineMethod {
                                    object,
                                    name,
                                    func: mval,
                                    ..
                                } if *object == v && *mval != v => {
                                    let name_ok = module.sym.resolve(*name) != Some("__proto__")
                                        && !is_accessor_or_open_define_method(module, *mval);
                                    if name_ok {
                                        for &l in ls {
                                            if let Some(lit) = obj_lits.get_mut(&l) {
                                                let list = lit.stores.entry(*name).or_default();
                                                if !list.contains(&(fid, *mval)) {
                                                    list.push((fid, *mval));
                                                }
                                            }
                                        }
                                    }
                                    name_ok
                                }
                                Op::Call {
                                    callee,
                                    this,
                                    args,
                                    kind:
                                        kind @ (CallKind::Direct
                                        | CallKind::Dynamic
                                        | CallKind::New
                                        | CallKind::Super
                                        | CallKind::SuperSpread
                                        | CallKind::SuperForwardAllArgs
                                        | CallKind::SuperArrow),
                                } if *callee != v
                                    && *this != Some(v)
                                    && ((matches!(
                                        *kind,
                                        CallKind::Super
                                            | CallKind::SuperSpread
                                            | CallKind::SuperForwardAllArgs
                                    ) && ctor_owner[fi]
                                        .unique()
                                        .filter(|&c| {
                                            unique_inst_or_ctor_class(
                                                &ctor_owner,
                                                &method_owner,
                                                fi,
                                            ) == Some(c)
                                        })
                                        .and_then(|c| classes.get(c as usize))
                                        .is_some_and(|cls| {
                                            reactive.is_sdk_base_subclass(cls.def_inst)
                                        }))
                                        || reactive.sdk_super_method_call(iid).is_some()
                                        || reactive.is_new_channel_handle_call(iid)
                                        || args.iter().enumerate().all(|(ai, &av)| {
                                            av != v || lit_forwarded_call_args.contains(&(iid, ai))
                                        })) =>
                                {
                                    true
                                }
                                Op::Call {
                                    callee,
                                    this: Some(t),
                                    args,
                                    kind: CallKind::Direct | CallKind::Dynamic | CallKind::Apply,
                                } if *t == v && *callee != v && !args.contains(&v) => matches!(
                                    module.value(peel_movs(module, *callee)).map(|cv| cv.def),
                                    Some(ValueDef::Inst(ciid))
                                        if matches!(
                                            module.inst(ciid).map(|ci| &ci.op),
                                            Some(
                                                Op::LoadProp { object, name }
                                                    | Op::DefineMethod { object, name, .. }
                                            ) if (peel_movs(module, *object)
                                                == peel_movs(module, v)
                                                || (val_lit.get(object) == Some(ls)
                                                    && (CarrierGroundCtx {
                                                        module,
                                                        links,
                                                        static_lex_env,
                                                        reactive,
                                                        lex_stores: &lex_stores,
                                                        unsealed_lex_env_sites:
                                                            &unsealed_lex_env_sites,
                                                        unmapped_lex_put_classes:
                                                            &unmapped_lex_put_classes,
                                                        class_by_inst: &class_by_inst,
                                                        this_param_func: &this_param_func,
                                                        inst_or_ctor_classes_of:
                                                            &inst_or_ctor_classes_of,
                                                        static_owner_classes_of:
                                                            &static_owner_classes_of,
                                                        classes: &classes,
                                                    })
                                                    .must_be_grounded_obj_lit(&obj_lits, *object)))
                                                && module
                                                    .sym
                                                    .resolve(*name)
                                                    .is_none_or(|s| {
                                                        crate::builtins::classify_function_proto_method(s)
                                                            .is_none()
                                                            && !matches!(
                                                                s,
                                                                "__defineGetter__"
                                                                    | "__defineSetter__"
                                                                    | "__lookupGetter__"
                                                                    | "__lookupSetter__"
                                                            )
                                                    })
                                        )
                                ),
                                _ => false,
                            };
                            if !ok {
                                for &l in ls {
                                    if let Some(lit) = obj_lits.get_mut(&l) {
                                        lit.sealed = false;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    for (_iid, sfid, sobj, sname, sval, is_def_method) in member_attach_cands {
        if is_def_method {
            if !is_fresh_plain_alloc_val(module, sobj) {
                open_callable_written_base.insert(sname);
            }
        } else {
            all_named_stores.push((sfid, sobj, sname, sval));
        }
    }
    for (_iid, _afid, aobj, akey, _agetter, _asetter, _aset_name) in accessor_attach_cands {
        if !is_fresh_plain_alloc_val(module, aobj)
            && let FieldKey::Named(sname) = classify_dyn_prop_key(module, akey)
        {
            open_callable_written_base.insert(sname);
        }
    }

    // Compute least-fixed-point MUST-be-user-class carriers (`must_cls_carriers`):
    // grounded in `DefineClass | DefineSendableClass` and closed only under operations
    // where *every* incoming value / *every* store to a sealed lexical or module slot
    // is already proven to be a user class.
    let mut must_cls_carriers: HashSet<ValueId> = HashSet::new();
    for (fi, scs) in static_owner_classes_of.iter().enumerate() {
        if !scs.is_empty()
            && inst_or_ctor_classes_of[fi].is_empty()
            && scs.iter().all(|&cidx| {
                classes
                    .get(cidx as usize)
                    .is_some_and(|cls| cls.class_obj_sealed)
            })
            && let Some(tp) = this_param_of.get(fi).copied().flatten()
        {
            must_cls_carriers.insert(tp);
        }
    }
    for fd in &module.functions {
        for &b in &fd.blocks {
            let Some(bb) = module.block(b) else { continue };
            for &iid in &bb.insts {
                if let Some(inst) = module.inst(iid)
                    && let Some(r) = inst.result
                    && matches!(inst.op, Op::DefineClass(_) | Op::DefineSendableClass(_))
                {
                    must_cls_carriers.insert(r);
                }
            }
        }
    }
    // Soundness of bounded `MAX_MUST_CLS_ROUNDS = 32` truncation (`#166`):
    // `must_cls_carriers` is a monotonically growing grounded under-approximation
    // seeded strictly by `DefineClass` / `DefineSendableClass` values and `this`
    // parameters of sealed static-only methods, admitting a derived value only
    // when *every* live incoming SSA / lexical / module-slot path is already in
    // `must_cls_carriers`. Downstream consumers (`is_must_user_cls`,
    // `is_non_fresh_open_target`) treat membership in `must_cls_carriers` as a
    // precision exemption proving a target is a sealed user class rather than an
    // open/shared object; omitting values beyond round 32 yields a strict subset
    // of the true grounded `must` fixed point and therefore degrades strictly in
    // the conservative direction (treating unreached values as potentially open).
    if !must_cls_carriers.is_empty() {
        const MAX_MUST_CLS_ROUNDS: usize = 32;
        for _ in 0..MAX_MUST_CLS_ROUNDS {
            let mut must_changed = false;
            for fd in &module.functions {
                if fd.blocks.is_empty() {
                    continue;
                }
                for &b in &fd.blocks {
                    let Some(bb) = module.block(b) else { continue };
                    for &iid in &bb.insts {
                        let Some(inst) = module.inst(iid) else {
                            continue;
                        };
                        let Some(r) = inst.result else {
                            continue;
                        };
                        if must_cls_carriers.contains(&r) {
                            continue;
                        }
                        let is_must = match &inst.op {
                            Op::Mov { src }
                            | Op::ThrowUndefinedIfHole { value: src, .. }
                            | Op::ThrowUndefinedIfHoleWithName { value: src, .. } => {
                                must_cls_carriers.contains(src)
                            }
                            Op::Phi { entries } => {
                                let mut non_pruned = 0usize;
                                let mut all_must = true;
                                for entry in entries {
                                    if edge_is_pruned_exceptional(module, &entry.edge) {
                                        continue;
                                    }
                                    non_pruned += 1;
                                    if !must_cls_carriers.contains(&entry.value) {
                                        all_must = false;
                                        break;
                                    }
                                }
                                non_pruned > 0 && all_must
                            }
                            Op::Call { args, .. } if reactive.is_observed_decorator_call(iid) => {
                                matches!(args.as_slice(), [arg0] if must_cls_carriers.contains(arg0))
                            }
                            Op::GetLexVar { slot, kind, .. } => {
                                let eids = static_lex_env.env_ids_at(iid);
                                *kind != LexEnvKind::Patch
                                    && !unmapped_lex_put_classes.contains(&fd.class_id)
                                    && !eids.is_empty()
                                    && !static_lex_env
                                        .explicit_sites_at(iid)
                                        .iter()
                                        .any(|es| unsealed_lex_env_sites.contains(es))
                                    && eids.iter().all(|&eid| {
                                        lex_stores.get(&(eid, *slot)).is_some_and(|stores| {
                                            !stores.is_empty()
                                                && stores.iter().all(|&(_sf, sv)| {
                                                    must_cls_carriers.contains(&sv)
                                                })
                                        })
                                    })
                            }
                            Op::LoadModuleVar { index, kind } => {
                                if kind.is_local() {
                                    let sr = ModuleSlotRef {
                                        class_id: fd.class_id,
                                        slot: *index,
                                    };
                                    let stores = links.stored_values(sr);
                                    !links.is_module_slot_dynamically_imported(sr)
                                        && !stores.is_empty()
                                        && stores
                                            .iter()
                                            .all(|&(_sf, sv)| must_cls_carriers.contains(&sv))
                                } else if let Some(t) = links.external_load(fd.class_id, *index) {
                                    !t.unresolved_external
                                        && !t.slots.is_empty()
                                        && t.slots.iter().all(|&sr| {
                                            let stores = links.stored_values(sr);
                                            !links.is_module_slot_dynamically_imported(sr)
                                                && !stores.is_empty()
                                                && stores.iter().all(|&(_sf, sv)| {
                                                    must_cls_carriers.contains(&sv)
                                                })
                                        })
                                } else {
                                    false
                                }
                            }
                            _ => false,
                        };
                        if is_must && must_cls_carriers.insert(r) {
                            must_changed = true;
                        }
                    }
                }
            }
            if !must_changed {
                break;
            }
        }
    }

    let is_clean_builtin_member_sym = |s: Sym| is_clean_builtin_member_sym(module, s);
    let is_must_user_cls =
        |v: ValueId| must_be_user_cls_val_with_carriers(module, &must_cls_carriers, v);
    let is_non_fresh_open_target = |t: ValueId| -> bool {
        !is_fresh_plain_alloc_val(module, t)
            && !must_be_user_cls_or_sealed_proto(module, &must_cls_carriers, &sealed_proto_loads, t)
    };
    let mut builtin_or_proto_carriers: HashSet<ValueId> = HashSet::new();
    for (fi, fd) in module.functions.iter().enumerate() {
        let fid = FuncId::new(fi as u32);
        if Some(fid) == harness_fid || fd.blocks.is_empty() {
            continue;
        }
        let mut func_has_carrier = false;
        for &b in &fd.blocks {
            let Some(bb) = module.block(b) else { continue };
            for &iid in &bb.insts {
                if class_attach_insts.contains(&iid) {
                    continue;
                }
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                let Some(res) = inst.result else {
                    continue;
                };
                let is_seed = match &inst.op {
                    Op::TryGetGlobal { name, .. } => matches!(
                        module.sym.resolve(*name),
                        Some(
                            "Array"
                                | "Object"
                                | "Function"
                                | "Boolean"
                                | "Number"
                                | "Date"
                                | "Math"
                                | "JSON"
                                | "console"
                                | "Reflect"
                        )
                    ),
                    Op::LoadProp { .. } | Op::LoadPropDyn { .. } => {
                        if let Some((obj, name)) = callee_prop_load(module, res) {
                            let pobj = peel_movs(module, obj);
                            let is_global_obj = matches!(
                                module.value(pobj).and_then(|v| match v.def {
                                    ValueDef::Inst(gi) => module.inst(gi).map(|i| &i.op),
                                    _ => None,
                                }),
                                Some(Op::LoadGlobalObject)
                            );
                            let is_user_cls = is_must_user_cls(obj);
                            match module.sym.resolve(name) {
                                Some(
                                    "Array" | "Object" | "Function" | "Boolean" | "Number" | "Date"
                                    | "Math" | "JSON" | "console" | "Reflect",
                                ) => is_global_obj,
                                Some("__proto__") => true,
                                Some("prototype") => {
                                    !is_user_cls && !sealed_proto_loads.contains_key(&iid)
                                }
                                Some("constructor") => !is_user_cls,
                                _ => false,
                            }
                        } else {
                            false
                        }
                    }
                    Op::Call { callee, .. } => {
                        callee_prop_load(module, *callee).is_some_and(|(_, name)| {
                            module.sym.resolve(name) == Some("getPrototypeOf")
                        })
                    }
                    _ => false,
                };
                if is_seed && builtin_or_proto_carriers.insert(res) {
                    func_has_carrier = true;
                }
            }
        }
        if func_has_carrier {
            let mut changed = true;
            while changed {
                changed = false;
                for &b in &fd.blocks {
                    let Some(bb) = module.block(b) else { continue };
                    for &iid in &bb.insts {
                        let Some(inst) = module.inst(iid) else {
                            continue;
                        };
                        let Some(res) = inst.result else {
                            continue;
                        };
                        let prop = match &inst.op {
                            Op::Mov { src } => builtin_or_proto_carriers.contains(src),
                            Op::Phi { entries } => entries
                                .iter()
                                .any(|e| builtin_or_proto_carriers.contains(&e.value)),
                            Op::LoadProp { object, name }
                                if builtin_or_proto_carriers.contains(object)
                                    && matches!(
                                        module.sym.resolve(*name),
                                        Some("prototype" | "__proto__" | "constructor")
                                    ) =>
                            {
                                true
                            }
                            Op::LoadPropDyn { object, key }
                                if builtin_or_proto_carriers.contains(object)
                                    && matches!(
                                        classify_dyn_prop_key(module, *key),
                                        FieldKey::AnyDynamic
                                    ) =>
                            {
                                true
                            }
                            _ => false,
                        };
                        if prop && builtin_or_proto_carriers.insert(res) {
                            changed = true;
                        }
                    }
                }
            }
        }
    }

    let mut shadowed_clean_builtin_props: HashSet<Sym> = HashSet::new();
    let mut all_clean_builtins_shadowed = false;
    let mut may_have_open_inherited_setter = false;
    let mut has_pta_unmodeled_proto_or_global_mut = false;
    let mut has_fresh_accessor_define_method = false;
    let has_init_root = module
        .functions
        .iter()
        .any(|fd| crate::module_link::is_singleton_init_func(module, fd));
    let mut func_may_execute = vec![!has_init_root; n_funcs];
    if has_init_root {
        let mut used_operands: HashSet<ValueId> = HashSet::new();
        for (fi, fd) in module.functions.iter().enumerate() {
            let fid = FuncId::new(fi as u32);
            if crate::module_link::is_singleton_init_func(module, fd)
                || !callgraph.callers_of(fid).is_empty()
                || !inst_or_ctor_classes_of[fi].is_empty()
            {
                func_may_execute[fi] = true;
            }
            for &b in &fd.blocks {
                let Some(bb) = module.block(b) else { continue };
                for &iid in &bb.insts {
                    if let Some(inst) = module.inst(iid) {
                        inst.op.for_each_operand(|ov| {
                            used_operands.insert(ov);
                        });
                    }
                }
            }
        }
        for &afid in &attached_accessor_funcs {
            if afid.index() < n_funcs {
                func_may_execute[afid.index()] = true;
            }
        }
        for lit in obj_lits.values() {
            for mfs in lit.methods.values() {
                for &mf in mfs {
                    if mf.index() < n_funcs {
                        func_may_execute[mf.index()] = true;
                    }
                }
            }
        }
        for &ov in &used_operands {
            if let Some(ValueDef::Const(cid)) = module.value(ov).map(|v| v.def)
                && let Some(ConstView::MethodRef { func, .. }) = module.consts.get(cid)
                && func.index() < n_funcs
            {
                func_may_execute[func.index()] = true;
            }
        }
        for fd in &module.functions {
            for &b in &fd.blocks {
                let Some(bb) = module.block(b) else { continue };
                for &iid in &bb.insts {
                    let Some(inst) = module.inst(iid) else {
                        continue;
                    };
                    match &inst.op {
                        Op::DefineFunc { body, .. } if body.index() < n_funcs => {
                            func_may_execute[body.index()] = true;
                        }
                        Op::LoadConst(cid)
                            if inst.result.is_some_and(|r| used_operands.contains(&r)) =>
                        {
                            if let Some(ConstView::MethodRef { func, .. }) = module.consts.get(*cid)
                                && func.index() < n_funcs
                            {
                                func_may_execute[func.index()] = true;
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
    }
    {
        for &(sfid, sobj, sname, _sval) in &all_named_stores {
            if !func_may_execute.get(sfid.index()).copied().unwrap_or(true) {
                continue;
            }
            if is_non_fresh_open_target(sobj)
                && (is_clean_builtin_member_sym(sname)
                    || builtin_or_proto_carriers.contains(&sobj)
                    || builtin_or_proto_carriers.contains(&peel_movs(module, sobj)))
            {
                shadowed_clean_builtin_props.insert(sname);
            }
        }
        for &sname in &open_callable_written_base {
            if is_clean_builtin_member_sym(sname) {
                shadowed_clean_builtin_props.insert(sname);
            }
        }
        let is_pure_noop_closure = |val: ValueId| -> bool {
            let Some(vf) = peel_closure_func(module, val) else {
                return false;
            };
            let Some(vfd) = module.func(vf) else {
                return false;
            };
            if !matches!(vfd.kind, FunctionKind::Function | FunctionKind::Arrow)
                || vfd.blocks.is_empty()
            {
                return false;
            }
            let mut undef_vals: HashSet<ValueId> = HashSet::new();
            for &vb in &vfd.blocks {
                let Some(vbb) = module.block(vb) else {
                    return false;
                };
                for &viid in &vbb.insts {
                    let Some(vinst) = module.inst(viid) else {
                        return false;
                    };
                    match &vinst.op {
                        Op::Return { value: None } => {}
                        Op::LoadConst(cid)
                            if matches!(module.consts.get(*cid), Some(ConstView::Undefined)) =>
                        {
                            if let Some(r) = vinst.result {
                                undef_vals.insert(r);
                            }
                        }
                        Op::Return { value: Some(rv) } if undef_vals.contains(rv) => {}
                        _ => return false,
                    }
                }
            }
            true
        };
        for (fi, fd) in module.functions.iter().enumerate() {
            let fid = FuncId::new(fi as u32);
            if Some(fid) == harness_fid || fd.blocks.is_empty() || !func_may_execute[fi] {
                continue;
            }
            let func_global_carriers = collect_func_global_obj_carriers(module, fd);
            for &b in &fd.blocks {
                let Some(bb) = module.block(b) else { continue };
                for &iid in &bb.insts {
                    if class_attach_insts.contains(&iid) || reactive.is_polyfill_reflect_set(iid) {
                        continue;
                    }
                    let Some(inst) = module.inst(iid) else {
                        continue;
                    };
                    match &inst.op {
                        Op::StoreGlobal { value, .. }
                        | Op::StoreGlobalRecord { value, .. }
                        | Op::TryStoreGlobal { value, .. }
                        | Op::PutLexVar { value, .. }
                        | Op::StoreModuleVar { value, .. }
                        | Op::ArraySpread { src: value, .. }
                        | Op::CreateObjectWithExcludedKeys { obj: value, .. }
                        | Op::Return { value: Some(value) }
                        | Op::AsyncResolve { value, .. } => {
                            if builtin_or_proto_carriers.contains(value) {
                                all_clean_builtins_shadowed = true;
                                may_have_open_inherited_setter = true;
                                has_pta_unmodeled_proto_or_global_mut = true;
                            }
                        }
                        Op::StorePropIdx { object, value, .. }
                        | Op::StoreOwnPropIdx { object, value, .. } => {
                            if builtin_or_proto_carriers.contains(value)
                                || builtin_or_proto_carriers.contains(object)
                                || builtin_or_proto_carriers.contains(&peel_movs(module, *object))
                            {
                                all_clean_builtins_shadowed = true;
                                may_have_open_inherited_setter = true;
                                has_pta_unmodeled_proto_or_global_mut = true;
                            }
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
                        } => {
                            if builtin_or_proto_carriers.contains(value) {
                                all_clean_builtins_shadowed = true;
                                may_have_open_inherited_setter = true;
                                has_pta_unmodeled_proto_or_global_mut = true;
                            }
                            if is_non_fresh_open_target(*object)
                                && module.sym.resolve(*name) == Some("__proto__")
                            {
                                all_clean_builtins_shadowed = true;
                                may_have_open_inherited_setter = true;
                                has_pta_unmodeled_proto_or_global_mut = true;
                            }
                        }
                        Op::DefineMethod {
                            object, name, func, ..
                        } => {
                            let is_acc_or_open = is_accessor_or_open_define_method(module, *func);
                            let is_proto_or_acc =
                                module.sym.resolve(*name) == Some("__proto__") || is_acc_or_open;
                            if is_non_fresh_open_target(*object) && is_proto_or_acc {
                                all_clean_builtins_shadowed = true;
                                may_have_open_inherited_setter = true;
                                has_pta_unmodeled_proto_or_global_mut = true;
                            } else if is_fresh_plain_alloc_val(module, *object) && is_proto_or_acc {
                                has_fresh_accessor_define_method = true;
                            }
                        }
                        Op::StorePropDyn { object, key, value }
                        | Op::StoreOwnPropDyn {
                            object, key, value, ..
                        } => {
                            if builtin_or_proto_carriers.contains(value) {
                                all_clean_builtins_shadowed = true;
                                may_have_open_inherited_setter = true;
                                has_pta_unmodeled_proto_or_global_mut = true;
                            }
                            if is_non_fresh_open_target(*object) {
                                let on_carrier = builtin_or_proto_carriers.contains(object)
                                    || builtin_or_proto_carriers
                                        .contains(&peel_movs(module, *object));
                                match classify_dyn_prop_key(module, *key) {
                                    FieldKey::Named(sname) => {
                                        if module.sym.resolve(sname) == Some("__proto__") {
                                            all_clean_builtins_shadowed = true;
                                            may_have_open_inherited_setter = true;
                                            has_pta_unmodeled_proto_or_global_mut = true;
                                        } else if is_clean_builtin_member_sym(sname) || on_carrier {
                                            shadowed_clean_builtin_props.insert(sname);
                                        }
                                    }
                                    FieldKey::AnyDynamic => {
                                        let is_global_obj_target = func_global_carriers
                                            .contains(object)
                                            || func_global_carriers
                                                .contains(&peel_movs(module, *object));
                                        if on_carrier
                                            || ((!definitely_not_callable(module, *value)
                                                || may_be_null_val(module, *value))
                                                && !is_pure_noop_closure(*value))
                                        {
                                            all_clean_builtins_shadowed = true;
                                            may_have_open_inherited_setter = true;
                                            if on_carrier || !is_global_obj_target {
                                                has_pta_unmodeled_proto_or_global_mut = true;
                                            }
                                        }
                                    }
                                    FieldKey::AnyIndex => {
                                        if on_carrier {
                                            all_clean_builtins_shadowed = true;
                                            may_have_open_inherited_setter = true;
                                            has_pta_unmodeled_proto_or_global_mut = true;
                                        }
                                    }
                                }
                            }
                        }
                        Op::DefineGetterSetterByValue { obj, .. }
                        | Op::SetObjectWithProto { obj, .. } => {
                            if is_non_fresh_open_target(*obj) {
                                all_clean_builtins_shadowed = true;
                                may_have_open_inherited_setter = true;
                                has_pta_unmodeled_proto_or_global_mut = true;
                            }
                        }
                        Op::CopyDataProps { dst, src } => {
                            if is_non_fresh_open_target(*dst)
                                || builtin_or_proto_carriers.contains(src)
                            {
                                all_clean_builtins_shadowed = true;
                                may_have_open_inherited_setter = true;
                                if builtin_or_proto_carriers.contains(dst)
                                    || builtin_or_proto_carriers.contains(&peel_movs(module, *dst))
                                    || builtin_or_proto_carriers.contains(src)
                                {
                                    has_pta_unmodeled_proto_or_global_mut = true;
                                }
                            }
                        }
                        Op::DeleteProp { object: obj, key } => {
                            if is_non_fresh_open_target(*obj) {
                                match classify_dyn_prop_key(module, *key) {
                                    FieldKey::Named(sname)
                                        if module.sym.resolve(sname) != Some("__proto__") =>
                                    {
                                        if is_clean_builtin_member_sym(sname)
                                            || builtin_or_proto_carriers.contains(obj)
                                        {
                                            shadowed_clean_builtin_props.insert(sname);
                                        }
                                    }
                                    _ => {
                                        all_clean_builtins_shadowed = true;
                                        has_pta_unmodeled_proto_or_global_mut = true;
                                    }
                                }
                            }
                        }
                        Op::Call {
                            callee,
                            this,
                            args,
                            kind,
                        } => {
                            let args0_open =
                                args.first().is_none_or(|&t| is_non_fresh_open_target(t));
                            let prop_load_opt = callee_prop_load(module, *callee);
                            let assign_noop_empty_srcs = args.len() >= 2
                                && prop_load_opt.is_some_and(|(_, m_sym)| {
                                    module.sym.resolve(m_sym) == Some("assign")
                                })
                                && args[1..].iter().all(|&s| {
                                    is_provably_empty_plain_obj_source(module, fd, s, iid)
                                });
                            if let Some((load_obj, m_sym)) = prop_load_opt {
                                let (refl_open, refl_pta_unmodeled) =
                                    match module.sym.resolve(m_sym) {
                                        Some(
                                            "defineProperty" | "defineProperties"
                                            | "setPrototypeOf",
                                        ) => (args0_open, args0_open),
                                        Some("__defineGetter__" | "__defineSetter__") => {
                                            let open = this.is_none_or(is_non_fresh_open_target);
                                            (open, open)
                                        }
                                        Some("set") => {
                                            let hit = args0_open
                                                && is_object_or_reflect_global(module, load_obj);
                                            (hit, hit)
                                        }
                                        Some("assign") => {
                                            let hit = args0_open
                                                && !assign_noop_empty_srcs
                                                && is_object_or_reflect_global(module, load_obj);
                                            (hit, hit)
                                        }
                                        _ => (false, false),
                                    };
                                if refl_open {
                                    all_clean_builtins_shadowed = true;
                                    may_have_open_inherited_setter = true;
                                }
                                if refl_pta_unmodeled {
                                    has_pta_unmodeled_proto_or_global_mut = true;
                                }
                            }
                            if args.iter().any(|av| builtin_or_proto_carriers.contains(av)) {
                                all_clean_builtins_shadowed = true;
                                may_have_open_inherited_setter = true;
                                has_pta_unmodeled_proto_or_global_mut = true;
                            } else if let Some(t) = *this
                                && builtin_or_proto_carriers.contains(&t)
                                && !is_safe_own_builtin_carrier_recv_call(
                                    module,
                                    &global_written_syms,
                                    &shadowed_clean_builtin_props,
                                    has_dyn_global_store,
                                    *callee,
                                    t,
                                    args.len(),
                                    *kind,
                                    args0_open,
                                    assign_noop_empty_srcs,
                                )
                            {
                                all_clean_builtins_shadowed = true;
                                may_have_open_inherited_setter = true;
                                has_pta_unmodeled_proto_or_global_mut = true;
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
    }
    let effective_dyn_global_or_proto_mut =
        has_dyn_global_store || all_clean_builtins_shadowed || may_have_open_inherited_setter;
    let mut has_pta_unmodeled_hazard =
        has_pta_unmodeled_proto_or_global_mut || has_fresh_accessor_define_method;
    let mut pta_unmodeled_unsealed_ctors = FuncBitSet::new(n_funcs);

    // Pass 3: `class_inst_sealed` via `inst_mutator_funcs` cone (recognizing reactive
    // wrappers, `loadDocument`, `registerNamedRoute`, and `finalizeConstruction` polyfill).
    if n_classes > 0 {
        let mut inst_mutator_funcs = FuncBitSet::new(n_funcs);
        let mut func_has_pta_unmodeled_mut = FuncBitSet::new(n_funcs);
        let mut fn_q = VecDeque::new();
        for (fi, fd) in module.functions.iter().enumerate() {
            let fid = FuncId::new(fi as u32);
            if Some(fid) == harness_fid || fd.blocks.is_empty() {
                continue;
            }
            let mut is_mut = false;
            let mut is_pta_unmodeled = false;
            let func_uses_view = FuncUsesView::new(uses, fid);
            for &b in &fd.blocks {
                let Some(bb) = module.block(b) else { continue };
                for &iid in &bb.insts {
                    if class_attach_insts.contains(&iid) || reactive.is_polyfill_reflect_set(iid) {
                        continue;
                    }
                    let Some(inst) = module.inst(iid) else {
                        continue;
                    };
                    match &inst.op {
                        Op::StoreGlobal { value, .. }
                        | Op::StoreGlobalRecord { value, .. }
                        | Op::TryStoreGlobal { value, .. }
                        | Op::PutLexVar { value, .. }
                        | Op::StoreModuleVar { value, .. }
                        | Op::ArraySpread { src: value, .. }
                        | Op::CreateObjectWithExcludedKeys { obj: value, .. }
                        | Op::Return { value: Some(value) }
                        | Op::AsyncResolve { value, .. } => {
                            if builtin_or_proto_carriers.contains(value) {
                                is_mut = true;
                                is_pta_unmodeled = true;
                            }
                        }
                        Op::StoreProp {
                            object,
                            name,
                            value,
                        } => {
                            if module.sym.resolve(*name) == Some("__proto__") {
                                is_mut = true;
                                if is_fresh_plain_alloc_val(module, *object) {
                                    is_pta_unmodeled = true;
                                }
                            }
                            if builtin_or_proto_carriers.contains(value)
                                || (is_clean_builtin_member_sym(*name)
                                    && (builtin_or_proto_carriers.contains(object)
                                        || builtin_or_proto_carriers
                                            .contains(&peel_movs(module, *object))))
                            {
                                is_mut = true;
                                is_pta_unmodeled = true;
                            }
                            if may_have_open_inherited_setter
                                && !is_definitely_primitive_val(module, *value)
                            {
                                is_mut = true;
                                if has_pta_unmodeled_proto_or_global_mut {
                                    is_pta_unmodeled = true;
                                }
                            }
                        }
                        Op::AllocObject { shape } => {
                            if let Some(ConstView::ObjectLiteral(entries)) =
                                module.consts.get(*shape)
                                && entries.iter().any(|entry| {
                                    matches!(
                                        module.consts.get(entry.value),
                                        Some(ConstView::AccessorPlaceholder)
                                    ) || matches!(
                                        resolve_const_prop_key(module, entry.key),
                                        ConstPropKey::Sym(s)
                                            if module.sym.resolve(s) == Some("__proto__")
                                    )
                                })
                            {
                                is_mut = true;
                                is_pta_unmodeled = true;
                            }
                        }
                        Op::StoreOwnPropName {
                            object,
                            name,
                            value,
                            ..
                        } => {
                            if module.sym.resolve(*name) == Some("__proto__") {
                                is_mut = true;
                                if is_fresh_plain_alloc_val(module, *object) {
                                    is_pta_unmodeled = true;
                                }
                            }
                            if builtin_or_proto_carriers.contains(value)
                                || (is_clean_builtin_member_sym(*name)
                                    && (builtin_or_proto_carriers.contains(object)
                                        || builtin_or_proto_carriers
                                            .contains(&peel_movs(module, *object))))
                            {
                                is_mut = true;
                                is_pta_unmodeled = true;
                            }
                        }
                        Op::DefineMethod {
                            object,
                            name,
                            func: value,
                            ..
                        } => {
                            if module.sym.resolve(*name) == Some("__proto__") {
                                is_mut = true;
                                if is_fresh_plain_alloc_val(module, *object) {
                                    is_pta_unmodeled = true;
                                }
                            }
                            if is_accessor_or_open_define_method(module, *value) {
                                is_mut = true;
                                is_pta_unmodeled = true;
                            }
                            if builtin_or_proto_carriers.contains(value)
                                || (is_clean_builtin_member_sym(*name)
                                    && (builtin_or_proto_carriers.contains(object)
                                        || builtin_or_proto_carriers
                                            .contains(&peel_movs(module, *object))))
                            {
                                is_mut = true;
                                is_pta_unmodeled = true;
                            }
                        }
                        Op::StorePropIdx { object, value, .. } => {
                            let carrier_hit = builtin_or_proto_carriers.contains(value)
                                || builtin_or_proto_carriers.contains(object)
                                || builtin_or_proto_carriers.contains(&peel_movs(module, *object));
                            if carrier_hit
                                || (may_have_open_inherited_setter
                                    && !is_definitely_primitive_val(module, *value))
                            {
                                is_mut = true;
                                if carrier_hit || has_pta_unmodeled_proto_or_global_mut {
                                    is_pta_unmodeled = true;
                                }
                            }
                        }
                        Op::StoreOwnPropIdx { object, value, .. } => {
                            if builtin_or_proto_carriers.contains(value)
                                || builtin_or_proto_carriers.contains(object)
                                || builtin_or_proto_carriers.contains(&peel_movs(module, *object))
                            {
                                is_mut = true;
                                is_pta_unmodeled = true;
                            }
                        }
                        Op::StorePropDyn { object, key, value }
                        | Op::StoreOwnPropDyn {
                            object, key, value, ..
                        } => {
                            let is_ordinary_set = matches!(inst.op, Op::StorePropDyn { .. });
                            let fk = classify_dyn_prop_key(module, *key);
                            let is_proto_key = matches!(
                                fk,
                                FieldKey::Named(name) if module.sym.resolve(name) == Some("__proto__")
                            );
                            let on_builtin_carrier = builtin_or_proto_carriers.contains(object)
                                || builtin_or_proto_carriers.contains(&peel_movs(module, *object));
                            let builtin_write = match fk {
                                FieldKey::Named(name) => {
                                    is_clean_builtin_member_sym(name) && on_builtin_carrier
                                }
                                FieldKey::AnyIndex | FieldKey::AnyDynamic => on_builtin_carrier,
                            };
                            let carrier_hit =
                                builtin_or_proto_carriers.contains(value) || builtin_write;
                            if carrier_hit
                                || (is_ordinary_set
                                    && may_have_open_inherited_setter
                                    && !is_definitely_primitive_val(module, *value))
                            {
                                is_mut = true;
                                if carrier_hit || has_pta_unmodeled_proto_or_global_mut {
                                    is_pta_unmodeled = true;
                                }
                            }
                            if is_proto_key
                                || (fk == FieldKey::AnyDynamic
                                    && (!definitely_not_callable(module, *value)
                                        || may_be_null_val(module, *value)))
                            {
                                is_mut = true;
                                if is_fresh_plain_alloc_val(module, *object) {
                                    is_pta_unmodeled = true;
                                }
                            }
                        }
                        Op::StoreSuper {
                            key: SuperKey::Dynamic(_),
                            value,
                            ..
                        } => {
                            if !definitely_not_callable(module, *value) {
                                is_mut = true;
                            }
                        }
                        Op::DefineGetterSetterByValue { obj: dst, .. }
                        | Op::SetObjectWithProto { obj: dst, .. } => {
                            is_mut = true;
                            if is_fresh_plain_alloc_val(module, *dst) {
                                is_pta_unmodeled = true;
                            }
                        }
                        Op::CopyDataProps { dst, src } => {
                            if !is_fresh_plain_alloc_val(module, *dst) {
                                is_mut = true;
                            }
                            if builtin_or_proto_carriers.contains(src) {
                                is_mut = true;
                                is_pta_unmodeled = true;
                            }
                        }
                        Op::Call {
                            callee,
                            this,
                            args,
                            kind,
                        } => {
                            if let Some(psc) = reactive.view_param_sync_call(iid)
                                && !reactive.is_uncertain_view_sdk_call(iid)
                            {
                                if psc.prop.is_none()
                                    && !definitely_not_callable(module, psc.value)
                                    && !is_fresh_plain_alloc_val(module, psc.recv)
                                {
                                    is_mut = true;
                                }
                                continue;
                            }
                            let args0_open =
                                args.first().is_none_or(|&t| is_non_fresh_open_target(t));
                            let assign_noop_empty_srcs = args.len() >= 2
                                && callee_prop_load(module, *callee).is_some_and(|(_, m_sym)| {
                                    module.sym.resolve(m_sym) == Some("assign")
                                })
                                && args[1..].iter().all(|&s| {
                                    is_provably_empty_plain_obj_source(module, fd, s, iid)
                                });
                            if args.iter().any(|av| builtin_or_proto_carriers.contains(av)) {
                                is_mut = true;
                                is_pta_unmodeled = true;
                            } else if let Some(t) = *this
                                && builtin_or_proto_carriers.contains(&t)
                                && !is_safe_own_builtin_carrier_recv_call(
                                    module,
                                    &global_written_syms,
                                    &shadowed_clean_builtin_props,
                                    has_dyn_global_store,
                                    *callee,
                                    t,
                                    args.len(),
                                    *kind,
                                    args0_open,
                                    assign_noop_empty_srcs,
                                )
                            {
                                is_mut = true;
                                is_pta_unmodeled = true;
                            }
                            let pcal = peel_movs(module, *callee);
                            if let Some(ValueDef::Inst(ciid)) = module.value(pcal).map(|v| v.def) {
                                let args0_fresh = args
                                    .first()
                                    .is_some_and(|&t| is_fresh_plain_alloc_val(module, t));
                                let prop_load = callee_prop_load(module, pcal);
                                match prop_load {
                                    Some((_, name))
                                        if matches!(
                                            module.sym.resolve(name),
                                            Some(
                                                "defineProperty"
                                                    | "defineProperties"
                                                    | "setPrototypeOf"
                                            )
                                        ) =>
                                    {
                                        is_mut = true;
                                        if args0_fresh {
                                            is_pta_unmodeled = true;
                                        }
                                    }
                                    Some((_, name))
                                        if matches!(
                                            module.sym.resolve(name),
                                            Some("__defineGetter__" | "__defineSetter__")
                                        ) =>
                                    {
                                        is_mut = true;
                                        if this.is_some_and(|t| is_fresh_plain_alloc_val(module, t))
                                        {
                                            is_pta_unmodeled = true;
                                        }
                                    }
                                    Some((object, name))
                                        if module.sym.resolve(name) == Some("set")
                                            && is_object_or_reflect_global(module, object) =>
                                    {
                                        is_mut = true;
                                        if args0_fresh {
                                            is_pta_unmodeled = true;
                                        }
                                    }
                                    Some((object, name))
                                        if module.sym.resolve(name) == Some("assign")
                                            && is_object_or_reflect_global(module, object) =>
                                    {
                                        let args0_clean = args.first().is_some_and(|&t| {
                                            is_clean_plain_container_val(
                                                module,
                                                &func_uses_view,
                                                t,
                                                iid,
                                            )
                                        });
                                        if !args0_clean {
                                            is_mut = true;
                                            if !assign_noop_empty_srcs
                                                && (args0_open || args0_fresh)
                                            {
                                                is_pta_unmodeled = true;
                                            }
                                        }
                                    }
                                    Some((object, name))
                                        if is_proxy_callee(module, object, name) =>
                                    {
                                        is_mut = true;
                                        if args0_fresh {
                                            is_pta_unmodeled = true;
                                        }
                                    }
                                    _ => {
                                        if matches!(
                                            module.inst(ciid).map(|i| &i.op),
                                            Some(Op::TryGetGlobal { name, .. })
                                                if module.sym.resolve(*name) == Some("Proxy")
                                        ) {
                                            is_mut = true;
                                            if args0_fresh {
                                                is_pta_unmodeled = true;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                    if is_mut && is_pta_unmodeled {
                        break;
                    }
                }
                if is_mut && is_pta_unmodeled {
                    break;
                }
            }
            if is_pta_unmodeled && func_may_execute[fi] {
                func_has_pta_unmodeled_mut.set(fi);
            }
            if is_mut && inst_mutator_funcs.set(fi) {
                fn_q.push_back(fid);
            }
        }
        if !func_has_pta_unmodeled_mut.is_empty() {
            has_pta_unmodeled_hazard = true;
        }

        let mut func_writes_shared_nonprim = vec![false; n_funcs];
        for (fi, fd) in module.functions.iter().enumerate() {
            let fid = FuncId::new(fi as u32);
            if Some(fid) == harness_fid || fd.blocks.is_empty() {
                continue;
            }
            'scan_sh: for &b in &fd.blocks {
                let Some(bb) = module.block(b) else { continue };
                for &iid in &bb.insts {
                    let Some(inst) = module.inst(iid) else {
                        continue;
                    };
                    match &inst.op {
                        Op::PutLexVar { value, .. }
                        | Op::StoreModuleVar { value, .. }
                        | Op::StoreGlobal { value, .. }
                        | Op::StoreGlobalRecord { value, .. }
                        | Op::TryStoreGlobal { value, .. }
                            if !is_definitely_primitive_val(module, *value)
                                && peel_closure_func(module, *value).is_none()
                                && !is_must_user_cls(*value) =>
                        {
                            func_writes_shared_nonprim[fi] = true;
                            break 'scan_sh;
                        }
                        _ => {}
                    }
                }
            }
        }

        while let Some(curr) = fn_q.pop_front() {
            let curr_pta_unmodeled = func_has_pta_unmodeled_mut.get(curr.index());
            for &ciid in callgraph.callers_of(curr) {
                let Some(cf) = links.inst_func(module, ciid) else {
                    continue;
                };
                if Some(cf) == harness_fid {
                    continue;
                }
                let already_mut = inst_mutator_funcs.get(cf.index());
                let already_unmodeled =
                    !curr_pta_unmodeled || func_has_pta_unmodeled_mut.get(cf.index());
                if already_mut && already_unmodeled {
                    continue;
                }
                let prim_only_call = !func_writes_shared_nonprim[cf.index()]
                    && match module.inst(ciid).map(|i| &i.op) {
                        Some(Op::Call {
                            this,
                            args,
                            kind:
                                CallKind::Direct | CallKind::Dynamic | CallKind::New | CallKind::Super,
                            ..
                        }) => {
                            let this_safe = this.is_none_or(|t| {
                                is_definitely_primitive_val(module, t)
                                    || (is_must_user_cls(t)
                                        && val_cls.get(&t).is_some_and(|cs| {
                                            !cs.is_empty()
                                                && cs.iter().all(|&c| {
                                                    classes
                                                        .get(c as usize)
                                                        .is_some_and(|cls| cls.class_obj_sealed)
                                                })
                                        }))
                            });
                            this_safe
                                && args.iter().all(|&a| is_definitely_primitive_val(module, a))
                        }
                        _ => false,
                    };
                if !prim_only_call {
                    let added_mut = inst_mutator_funcs.set(cf.index());
                    let added_unmod =
                        curr_pta_unmodeled && func_has_pta_unmodeled_mut.set(cf.index());
                    if added_mut || added_unmod {
                        fn_q.push_back(cf);
                    }
                }
            }
        }

        let pta_mutated_sites_opt = compute_pta_mutated_sites(
            module,
            links,
            reactive,
            callgraph,
            oracle,
            &class_attach_insts,
            &this_param_of,
            OwnerSlices {
                ctor_owner: &ctor_owner,
                method_owner: &method_owner,
                inst_or_ctor_classes_of: &inst_or_ctor_classes_of,
            },
            &func_sync_returns,
            &mut classes,
        );
        if let (Some(pta_mutated), Some(hfid)) = (&pta_mutated_sites_opt, harness_fid)
            && let Some(hfd) = module.func(hfid)
        {
            for &b in &hfd.blocks {
                if let Some(bb) = module.block(b) {
                    for &iid in &bb.insts {
                        if pta_mutated.contains(&iid)
                            && matches!(
                                module.inst(iid).map(|i| &i.op),
                                Some(Op::Call {
                                    kind: CallKind::New | CallKind::NewSpread,
                                    ..
                                })
                            )
                        {
                            for &cf in callgraph.callees_of_call_at(iid) {
                                if let Some(cs) = inst_or_ctor_classes_of.get(cf.index()) {
                                    for &cidx in cs {
                                        if let Some(cls) = classes.get_mut(cidx as usize) {
                                            cls.class_inst_sealed = false;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        if !inst_mutator_funcs.is_empty()
            || !shadowed_clean_builtin_props.is_empty()
            || effective_dyn_global_or_proto_mut
            || has_pta_unmodeled_hazard
        {
            let mut mutator_prop_syms: HashSet<Sym> = HashSet::new();
            for (fi, fd) in module.functions.iter().enumerate() {
                if inst_mutator_funcs.get(fi) {
                    mutator_prop_syms.insert(fd.name);
                    for &msym in &method_syms_of[fi] {
                        mutator_prop_syms.insert(msym);
                    }
                }
            }
            for &(_sfid, _sobj, sname, sval) in &all_named_stores {
                if let Some(mf) = peel_closure_func(module, sval)
                    && inst_mutator_funcs.get(mf.index())
                {
                    mutator_prop_syms.insert(sname);
                }
            }
            let mut method_by_sym: HashMap<Sym, Vec<FuncId>> = HashMap::new();
            for (fi, msyms) in method_syms_of.iter().enumerate() {
                let mfid = FuncId::new(fi as u32);
                for &msym in msyms {
                    let list = method_by_sym.entry(msym).or_default();
                    if !list.contains(&mfid) {
                        list.push(mfid);
                    }
                }
            }
            let param_flow = FuncParamFlowSummaries::build(
                &ParamFlowBuildEnv {
                    module,
                    links,
                    static_lex_env,
                    unsealed_lex_env_sites: &unsealed_lex_env_sites,
                    reactive,
                    callgraph,
                    harness_fid,
                    global_written_syms: &global_written_syms,
                    shadowed_clean_builtin_props: &shadowed_clean_builtin_props,
                    mutator_prop_syms: &mutator_prop_syms,
                    method_by_sym: &method_by_sym,
                    effective_dyn_global_or_proto_mut,
                    may_have_open_inherited_setter,
                    has_pta_unmodeled_proto_or_global_mut,
                    has_pta_unmodeled_hazard,
                    inst_mutator_funcs: &inst_mutator_funcs,
                    func_writes_shared_nonprim: &func_writes_shared_nonprim,
                    func_has_pta_unmodeled_mut: &func_has_pta_unmodeled_mut,
                },
                uses,
                solver_budget,
            )?;
            let need_pta_unmodeled_track =
                has_pta_unmodeled_hazard && pta_mutated_sites_opt.is_some();
            let ctor_needs_pass3_scan =
                |cf: FuncId,
                 classes: &[ClosedClassInfo],
                 pta_unmodeled_unsealed_ctors: &FuncBitSet| {
                    inst_or_ctor_classes_of.get(cf.index()).is_some_and(|cs| {
                        cs.iter().any(|&cidx| {
                            classes.get(cidx as usize).is_some_and(|cls| {
                                cls.class_inst_sealed
                                    || (need_pta_unmodeled_track
                                        && (!pta_unmodeled_unsealed_ctors.get(cf.index())
                                            || !pta_unmodeled_unsealed_ctors.get(cls.ctor.index())))
                            })
                        })
                    })
                };
            for (fi, fd) in module.functions.iter().enumerate() {
                let fid = FuncId::new(fi as u32);
                if Some(fid) == harness_fid || fd.blocks.is_empty() {
                    continue;
                }
                let mut new_sites: Vec<(InstId, ValueId, Vec<FuncId>)> = Vec::new();
                for &b in &fd.blocks {
                    let Some(bb) = module.block(b) else { continue };
                    for &iid in &bb.insts {
                        let Some(inst) = module.inst(iid) else {
                            continue;
                        };
                        if let Op::Call {
                            callee,
                            kind: CallKind::New | CallKind::NewSpread,
                            ..
                        } = &inst.op
                            && let Some(rv) = inst.result
                        {
                            let mut cals: Vec<FuncId> = callgraph.callees_of_call_at(iid).to_vec();
                            if cals.is_empty()
                                && let Some(cs) = val_cls.get(callee)
                            {
                                for &c in cs {
                                    if let Some(cls) = classes.get(c as usize)
                                        && !cals.contains(&cls.ctor)
                                    {
                                        cals.push(cls.ctor);
                                    }
                                }
                            }
                            if cals.iter().any(|&cf| {
                                ctor_needs_pass3_scan(cf, &classes, &pta_unmodeled_unsealed_ctors)
                            }) {
                                new_sites.push((iid, rv, cals));
                            }
                        }
                    }
                }
                if new_sites.is_empty() {
                    continue;
                }
                let mut caller_in_mut_cone: Option<CallerEscape> = None;
                let caller_esc_env = CallerEscapeEnv {
                    module,
                    links,
                    static_lex_env,
                    unsealed_lex_env_sites: &unsealed_lex_env_sites,
                    pta_active: pta_mutated_sites_opt.is_some(),
                    reactive,
                    callgraph,
                    global_written_syms: &global_written_syms,
                    shadowed_clean_builtin_props: &shadowed_clean_builtin_props,
                    has_dyn_global_store: effective_dyn_global_or_proto_mut,
                    may_have_open_inherited_setter,
                    has_pta_unmodeled_proto_or_global_mut,
                    has_pta_unmodeled_hazard,
                    inst_mutator_funcs: &inst_mutator_funcs,
                    func_writes_shared_nonprim: &func_writes_shared_nonprim,
                    func_has_pta_unmodeled_mut: &func_has_pta_unmodeled_mut,
                    param_flow: &param_flow,
                };
                let uses_of = FuncUsesView::new(uses, fid);
                for (iid, rv, new_cals) in new_sites {
                    if !new_cals.iter().any(|&cf| {
                        ctor_needs_pass3_scan(cf, &classes, &pta_unmodeled_unsealed_ctors)
                    }) {
                        continue;
                    }
                    let mut rv_aliases: HashSet<ValueId> = HashSet::from([rv]);
                    let mut rv_direct_aliases: HashSet<ValueId> = HashSet::from([rv]);
                    let mut rv_alias_list: Vec<ValueId> = vec![rv];
                    let mut local_containers: HashSet<ValueId> = HashSet::new();
                    let mut holds_direct: HashSet<ValueId> = HashSet::new();
                    let mut holds_container: HashSet<ValueId> = HashSet::new();
                    let mut unshadowed_fresh_arrays: HashSet<ValueId> = HashSet::new();
                    let mut not_unshadowed_arrays: HashSet<ValueId> = HashSet::new();
                    let mut vq: VecDeque<ValueId> = VecDeque::from([rv]);
                    while let Some(cur_v) = vq.pop_front() {
                        for &ai in uses_of.raw_all_users(cur_v) {
                            if !uses_of.owns_inst(ai) {
                                continue;
                            }
                            let Some(ainst) = module.inst(ai) else {
                                continue;
                            };
                            if let Some(ares) = ainst.result {
                                let mut new_direct = false;
                                let mut new_local_cont = false;
                                let mut new_hdir = false;
                                let mut new_hcont = false;
                                let hits = match &ainst.op {
                                    Op::Mov { src }
                                    | Op::ThrowUndefinedIfHole { value: src, .. }
                                    | Op::ThrowUndefinedIfHoleWithName { value: src, .. }
                                        if rv_aliases.contains(src) =>
                                    {
                                        if rv_direct_aliases.contains(src) {
                                            new_direct = rv_direct_aliases.insert(ares);
                                        }
                                        if local_containers.contains(src) {
                                            new_local_cont = local_containers.insert(ares);
                                        }
                                        if holds_direct.contains(src) {
                                            new_hdir = holds_direct.insert(ares);
                                        }
                                        if holds_container.contains(src) {
                                            new_hcont = holds_container.insert(ares);
                                        }
                                        true
                                    }
                                    Op::Phi { entries } => {
                                        let any_alias = entries
                                            .iter()
                                            .any(|entry| rv_aliases.contains(&entry.value));
                                        if entries
                                            .iter()
                                            .any(|entry| rv_direct_aliases.contains(&entry.value))
                                        {
                                            new_direct = rv_direct_aliases.insert(ares);
                                        }
                                        if entries
                                            .iter()
                                            .any(|entry| holds_direct.contains(&entry.value))
                                        {
                                            new_hdir = holds_direct.insert(ares);
                                        }
                                        if entries
                                            .iter()
                                            .any(|entry| holds_container.contains(&entry.value))
                                        {
                                            new_hcont = holds_container.insert(ares);
                                        }
                                        any_alias
                                    }
                                    Op::ArraySpread { src, .. } if rv_aliases.contains(src) => {
                                        if holds_direct.contains(src)
                                            || rv_direct_aliases.contains(src)
                                        {
                                            new_hdir = holds_direct.insert(ares);
                                        }
                                        if holds_container.contains(src) {
                                            new_hcont = holds_container.insert(ares);
                                        }
                                        true
                                    }
                                    Op::CreateObjectWithExcludedKeys { obj, .. }
                                        if rv_aliases.contains(obj) =>
                                    {
                                        new_local_cont = local_containers.insert(ares);
                                        if holds_direct.contains(obj) {
                                            new_hdir = holds_direct.insert(ares);
                                        }
                                        if holds_container.contains(obj) {
                                            new_hcont = holds_container.insert(ares);
                                        }
                                        true
                                    }
                                    Op::LoadProp { object, name } => {
                                        let pobj = peel_movs(module, *object);
                                        let is_builtin_arr_prop =
                                            is_unshadowed_fresh_array_builtin_prop_load(
                                                module,
                                                &uses_of,
                                                &global_written_syms,
                                                &shadowed_clean_builtin_props,
                                                effective_dyn_global_or_proto_mut,
                                                pobj,
                                                *name,
                                                &mut unshadowed_fresh_arrays,
                                                &mut not_unshadowed_arrays,
                                            );
                                        if !is_builtin_arr_prop {
                                            let hdir = holds_direct.contains(object)
                                                || holds_direct.contains(&pobj);
                                            let hcont = holds_container.contains(object)
                                                || holds_container.contains(&pobj);
                                            if hdir {
                                                new_direct = rv_direct_aliases.insert(ares);
                                            }
                                            if hcont {
                                                new_hdir = holds_direct.insert(ares);
                                                new_hcont = holds_container.insert(ares);
                                            }
                                            hdir || hcont
                                        } else {
                                            false
                                        }
                                    }
                                    Op::LoadPropIdx { object, .. }
                                    | Op::LoadPropDyn { object, .. } => {
                                        let pobj = peel_movs(module, *object);
                                        let hdir = holds_direct.contains(object)
                                            || holds_direct.contains(&pobj);
                                        let hcont = holds_container.contains(object)
                                            || holds_container.contains(&pobj);
                                        if hdir {
                                            new_direct = rv_direct_aliases.insert(ares);
                                        }
                                        if hcont {
                                            new_hdir = holds_direct.insert(ares);
                                            new_hcont = holds_container.insert(ares);
                                        }
                                        hdir || hcont
                                    }
                                    _ => false,
                                };
                                let new_alias = hits && rv_aliases.insert(ares);
                                if new_alias {
                                    rv_alias_list.push(ares);
                                }
                                if new_alias
                                    || new_direct
                                    || new_local_cont
                                    || new_hdir
                                    || new_hcont
                                {
                                    vq.push_back(ares);
                                }
                            }
                            match &ainst.op {
                                Op::StoreProp { object, value, .. }
                                | Op::StorePropIdx { object, value, .. }
                                | Op::StorePropDyn { object, value, .. }
                                    if !may_have_open_inherited_setter
                                        && rv_aliases.contains(value)
                                        && is_clean_plain_container_val(
                                            module, &uses_of, *object, ai,
                                        ) =>
                                {
                                    let v_dir = rv_direct_aliases.contains(value);
                                    let v_cont = holds_direct.contains(value)
                                        || holds_container.contains(value);
                                    let pobj = peel_movs(module, *object);
                                    for cand in [*object, pobj] {
                                        let c1 = local_containers.insert(cand);
                                        let c2 = (v_dir && holds_direct.insert(cand))
                                            || (v_cont && holds_container.insert(cand));
                                        let c3 = rv_aliases.insert(cand);
                                        if c3 {
                                            rv_alias_list.push(cand);
                                        }
                                        if c1 || c2 || c3 {
                                            vq.push_back(cand);
                                        }
                                    }
                                }
                                Op::StoreOwnPropName { object, value, .. }
                                | Op::StoreOwnPropIdx { object, value, .. }
                                | Op::StoreOwnPropDyn { object, value, .. }
                                    if rv_aliases.contains(value)
                                        && is_clean_plain_container_val(
                                            module, &uses_of, *object, ai,
                                        ) =>
                                {
                                    let v_dir = rv_direct_aliases.contains(value);
                                    let v_cont = holds_direct.contains(value)
                                        || holds_container.contains(value);
                                    let pobj = peel_movs(module, *object);
                                    for cand in [*object, pobj] {
                                        let c1 = local_containers.insert(cand);
                                        let c2 = (v_dir && holds_direct.insert(cand))
                                            || (v_cont && holds_container.insert(cand));
                                        let c3 = rv_aliases.insert(cand);
                                        if c3 {
                                            rv_alias_list.push(cand);
                                        }
                                        if c1 || c2 || c3 {
                                            vq.push_back(cand);
                                        }
                                    }
                                }
                                Op::ArraySpread {
                                    dst: object,
                                    src: value,
                                    ..
                                }
                                | Op::CopyDataProps {
                                    dst: object,
                                    src: value,
                                } if rv_aliases.contains(value)
                                    && is_clean_plain_container_val(
                                        module, &uses_of, *object, ai,
                                    ) =>
                                {
                                    let v_hdir = holds_direct.contains(value)
                                        || rv_direct_aliases.contains(value);
                                    let v_hcont = holds_container.contains(value);
                                    let pobj = peel_movs(module, *object);
                                    for cand in [*object, pobj] {
                                        let c1 = local_containers.insert(cand);
                                        let c2 = (v_hdir && holds_direct.insert(cand))
                                            || (v_hcont && holds_container.insert(cand));
                                        let c3 = rv_aliases.insert(cand);
                                        if c3 {
                                            rv_alias_list.push(cand);
                                        }
                                        if c1 || c2 || c3 {
                                            vq.push_back(cand);
                                        }
                                    }
                                }
                                Op::Call {
                                    callee,
                                    this,
                                    args,
                                    kind,
                                } => {
                                    if let Some(mname) = is_unshadowed_fresh_array_method_call(
                                        module,
                                        &uses_of,
                                        &global_written_syms,
                                        &shadowed_clean_builtin_props,
                                        effective_dyn_global_or_proto_mut,
                                        *callee,
                                        *this,
                                        args,
                                        *kind,
                                        &rv_aliases,
                                        &mut unshadowed_fresh_arrays,
                                        &mut not_unshadowed_arrays,
                                    ) && let Some(t) = *this
                                    {
                                        let pt = peel_movs(module, t);
                                        if matches!(mname, "push" | "unshift" | "splice")
                                            && args.iter().any(|a| rv_aliases.contains(a))
                                        {
                                            let any_dir =
                                                args.iter().any(|a| rv_direct_aliases.contains(a));
                                            let any_cont = args.iter().any(|a| {
                                                holds_direct.contains(a)
                                                    || holds_container.contains(a)
                                            });
                                            for cand in [t, pt] {
                                                let c1 = local_containers.insert(cand);
                                                let c2 = (any_dir && holds_direct.insert(cand))
                                                    || (any_cont && holds_container.insert(cand));
                                                let c3 = rv_aliases.insert(cand);
                                                if c3 {
                                                    rv_alias_list.push(cand);
                                                }
                                                if c1 || c2 || c3 {
                                                    vq.push_back(cand);
                                                }
                                            }
                                        }
                                        let t_hdir =
                                            holds_direct.contains(&t) || holds_direct.contains(&pt);
                                        let t_hcont = holds_container.contains(&t)
                                            || holds_container.contains(&pt);
                                        if (t_hdir || t_hcont)
                                            && let Some(ares) = ainst.result
                                            && matches!(mname, "pop" | "shift" | "slice" | "splice")
                                        {
                                            let mut c0 = false;
                                            let mut c1 = false;
                                            let mut c2 = false;
                                            if matches!(mname, "slice" | "splice") {
                                                c1 = local_containers.insert(ares);
                                                c2 = (t_hdir && holds_direct.insert(ares))
                                                    || (t_hcont && holds_container.insert(ares));
                                                certify_fresh_array_result_if_unshadowed(
                                                    module,
                                                    &uses_of,
                                                    ares,
                                                    &mut unshadowed_fresh_arrays,
                                                    &mut not_unshadowed_arrays,
                                                );
                                            } else {
                                                if t_hdir {
                                                    c0 = rv_direct_aliases.insert(ares);
                                                }
                                                if t_hcont {
                                                    c2 = holds_direct.insert(ares)
                                                        | holds_container.insert(ares);
                                                }
                                            }
                                            let c3 = rv_aliases.insert(ares);
                                            if c3 {
                                                rv_alias_list.push(ares);
                                            }
                                            if c0 || c1 || c2 || c3 {
                                                vq.push_back(ares);
                                            }
                                        }
                                    } else if ai != iid
                                        && let Some(ares) = ainst.result
                                        && !is_non_mutating_reactive_call(module, reactive, ai)
                                        && !is_non_mutating_clean_builtin_call(
                                            module,
                                            &global_written_syms,
                                            &shadowed_clean_builtin_props,
                                            effective_dyn_global_or_proto_mut,
                                            peel_movs(module, *callee),
                                            *kind,
                                            args.len(),
                                            &rv_aliases,
                                            *callee,
                                        )
                                        && callgraph
                                            .edge_at(ai)
                                            .is_some_and(|e| e.resolution_complete)
                                    {
                                        let cals = callgraph.callees_of_call_at(ai);
                                        if !cals.is_empty() {
                                            let mut any_cont_set = holds_direct.clone();
                                            any_cont_set.extend(holds_container.iter().copied());
                                            let (ret_dir, ret_cont) = param_flow
                                                .eval_call_return_passthrough(
                                                    cals,
                                                    *this,
                                                    args,
                                                    *kind,
                                                    &rv_direct_aliases,
                                                    &any_cont_set,
                                                );
                                            if ret_dir || ret_cont {
                                                let c0 = ret_dir && rv_direct_aliases.insert(ares);
                                                let c2 = ret_cont
                                                    && (holds_direct.insert(ares)
                                                        | holds_container.insert(ares));
                                                let c3 = rv_aliases.insert(ares);
                                                if c3 {
                                                    rv_alias_list.push(ares);
                                                }
                                                if c0 || c2 || c3 {
                                                    vq.push_back(ares);
                                                }
                                            }
                                        }
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                    let mut may_hold_container = holds_direct;
                    may_hold_container.extend(holds_container);
                    let is_local_cont = |v: ValueId| {
                        local_containers.contains(&v)
                            || local_containers.contains(&peel_movs(module, v))
                    };
                    let mut seen_ui: HashSet<InstId> = HashSet::new();
                    let mut escapes_to_mut = false;
                    let mut escapes_via_pta_unmodeled = false;
                    'check_esc: for &av in &rv_alias_list {
                        for &ui in uses_of.raw_all_users(av) {
                            if !uses_of.owns_inst(ui) {
                                continue;
                            }
                            if ui == iid
                                || !seen_ui.insert(ui)
                                || is_non_mutating_reactive_call(module, reactive, ui)
                            {
                                continue;
                            }
                            let hit = match module.inst(ui).map(|ins| &ins.op) {
                                Some(Op::Call {
                                    callee,
                                    this,
                                    args,
                                    kind,
                                }) => {
                                    let pcal = peel_movs(module, *callee);
                                    if is_unshadowed_fresh_array_method_call(
                                        module,
                                        &uses_of,
                                        &global_written_syms,
                                        &shadowed_clean_builtin_props,
                                        effective_dyn_global_or_proto_mut,
                                        *callee,
                                        *this,
                                        args,
                                        *kind,
                                        &rv_aliases,
                                        &mut unshadowed_fresh_arrays,
                                        &mut not_unshadowed_arrays,
                                    )
                                    .is_some()
                                    {
                                        false
                                    } else {
                                        let passes_rv = rv_aliases.contains(callee)
                                            || this.is_some_and(|t| rv_aliases.contains(&t))
                                            || args.iter().any(|a| rv_aliases.contains(a));
                                        if !passes_rv {
                                            false
                                        } else if is_reflective_mut_call(module, fd, ui, pcal, args)
                                        {
                                            escapes_via_pta_unmodeled = true;
                                            true
                                        } else if rv_aliases.contains(callee) {
                                            if has_pta_unmodeled_hazard
                                                || func_has_pta_unmodeled_mut.get(fi)
                                            {
                                                escapes_via_pta_unmodeled = true;
                                            }
                                            true
                                        } else {
                                            let cals = callgraph.callees_of_call_at(ui);
                                            let edge_complete = callgraph
                                                .edge_at(ui)
                                                .is_some_and(|e| e.resolution_complete);
                                            let is_self_nonmut_method_call = !args
                                                .iter()
                                                .any(|a| rv_aliases.contains(a))
                                                && this.is_some_and(|t| {
                                                    rv_direct_aliases.contains(&t)
                                                        && !may_hold_container.contains(&t)
                                                })
                                                && new_cals.iter().all(|&ncf| {
                                                    ctor_owner
                                                        .get(ncf.index())
                                                        .and_then(|c| c.unique())
                                                        .filter(|&cidx| {
                                                            unique_inst_or_ctor_class(
                                                                &ctor_owner,
                                                                &method_owner,
                                                                ncf.index(),
                                                            ) == Some(cidx)
                                                        })
                                                        .and_then(|cidx| classes.get(cidx as usize))
                                                        .is_some_and(|cls| cls.class_inst_sealed)
                                                })
                                                && match module.value(pcal).map(|v| v.def) {
                                                    Some(ValueDef::Inst(ci)) => matches!(
                                                        module.inst(ci).map(|i| &i.op),
                                                        Some(Op::LoadProp { object, name })
                                                            if rv_direct_aliases.contains(&peel_movs(module, *object))
                                                                && !mutator_prop_syms.contains(name)
                                                    ),
                                                    _ => false,
                                                };
                                            if !cals.is_empty()
                                                && (edge_complete || is_self_nonmut_method_call)
                                            {
                                                let (pf_esc, pf_unmod) = param_flow
                                                    .eval_call_operand_escape(
                                                        cals,
                                                        *this,
                                                        args,
                                                        *kind,
                                                        &rv_direct_aliases,
                                                        &may_hold_container,
                                                    );
                                                let cal_unmod = pf_unmod
                                                    || cals.iter().any(|&cf| {
                                                        func_has_pta_unmodeled_mut.get(cf.index())
                                                    });
                                                if cal_unmod {
                                                    escapes_via_pta_unmodeled = true;
                                                }
                                                pf_esc
                                                    || cal_unmod
                                                    || cals.iter().any(|&cf| {
                                                        inst_mutator_funcs.get(cf.index())
                                                            || func_writes_shared_nonprim
                                                                [cf.index()]
                                                    })
                                            } else {
                                                let not_clean = !is_non_mutating_clean_builtin_call(
                                                    module,
                                                    &global_written_syms,
                                                    &shadowed_clean_builtin_props,
                                                    effective_dyn_global_or_proto_mut,
                                                    pcal,
                                                    *kind,
                                                    args.len(),
                                                    &rv_aliases,
                                                    *callee,
                                                );
                                                if not_clean
                                                    && (has_pta_unmodeled_hazard
                                                        || func_has_pta_unmodeled_mut.get(fi))
                                                {
                                                    escapes_via_pta_unmodeled = true;
                                                }
                                                not_clean
                                            }
                                        }
                                    }
                                }
                                Some(
                                    Op::Return { value: Some(ret_v) }
                                    | Op::AsyncResolve { value: ret_v, .. },
                                ) => {
                                    if rv_aliases.contains(ret_v) {
                                        let cone_esc =
                                            *caller_in_mut_cone.get_or_insert_with(|| {
                                                if reactive.is_route_factory_func(fid) {
                                                    return CallerEscape::default();
                                                }
                                                if func_escaped_as_val_for_ret(
                                                    module, fid, callgraph,
                                                ) {
                                                    return CallerEscape {
                                                        escapes: true,
                                                        pta_unmodeled: has_pta_unmodeled_hazard,
                                                    };
                                                }
                                                let mut any_esc = CallerEscape::default();
                                                for &ciid in callgraph.callers_of(fid) {
                                                    if !callgraph
                                                        .edge_at(ciid)
                                                        .is_some_and(|e| e.resolution_complete)
                                                    {
                                                        any_esc.escapes = true;
                                                        if has_pta_unmodeled_hazard {
                                                            any_esc.pta_unmodeled = true;
                                                        }
                                                    } else if let Some(cf) =
                                                        links.inst_func(module, ciid)
                                                    {
                                                        let cf_unmod = func_has_pta_unmodeled_mut
                                                            .get(cf.index());
                                                        let cf_esc = caller_escapes_call_result(
                                                            &caller_esc_env,
                                                            cf,
                                                            ciid,
                                                            uses,
                                                        );
                                                        if inst_mutator_funcs.get(cf.index())
                                                            || func_writes_shared_nonprim
                                                                [cf.index()]
                                                            || cf_esc.escapes
                                                        {
                                                            any_esc.escapes = true;
                                                            if cf_unmod || cf_esc.pta_unmodeled {
                                                                any_esc.pta_unmodeled = true;
                                                            }
                                                        }
                                                    }
                                                    if any_esc.escapes && any_esc.pta_unmodeled {
                                                        break;
                                                    }
                                                }
                                                any_esc
                                            });
                                        if cone_esc.escapes && cone_esc.pta_unmodeled {
                                            escapes_via_pta_unmodeled = true;
                                        }
                                        cone_esc.escapes
                                    } else {
                                        false
                                    }
                                }
                                Some(
                                    Op::StoreGlobal { value, .. }
                                    | Op::StoreGlobalRecord { value, .. }
                                    | Op::TryStoreGlobal { value, .. }
                                    | Op::Throw { value },
                                ) => {
                                    let hit = rv_aliases.contains(value);
                                    if hit && has_pta_unmodeled_hazard {
                                        escapes_via_pta_unmodeled = true;
                                    }
                                    hit
                                }
                                Some(Op::PutLexVar {
                                    slot, value, kind, ..
                                }) => {
                                    let hit = rv_aliases.contains(value);
                                    if hit
                                        && has_pta_unmodeled_hazard
                                        && (oracle.site_may_escape_to_host(iid) != Some(false)
                                            || param_flow.put_lex_escapes_unmodeled(
                                                static_lex_env,
                                                &unsealed_lex_env_sites,
                                                fd.class_id,
                                                ui,
                                                *slot,
                                                *kind,
                                                rv_direct_aliases.contains(value),
                                                may_hold_container.contains(value),
                                            ))
                                    {
                                        escapes_via_pta_unmodeled = true;
                                    }
                                    hit
                                }
                                Some(Op::StoreModuleVar { index, value }) => {
                                    let hit = rv_aliases.contains(value);
                                    if hit
                                        && has_pta_unmodeled_hazard
                                        && (oracle.site_may_escape_to_host(iid) != Some(false)
                                            || param_flow.store_mod_escapes_unmodeled(
                                                links,
                                                fd.class_id,
                                                *index,
                                                rv_direct_aliases.contains(value),
                                                may_hold_container.contains(value),
                                            ))
                                    {
                                        escapes_via_pta_unmodeled = true;
                                    }
                                    hit
                                }
                                Some(Op::StoreProp {
                                    object,
                                    name,
                                    value,
                                }) => {
                                    let clean_cont =
                                        is_clean_plain_container_val(module, &uses_of, *object, ui);
                                    if rv_aliases.contains(value)
                                        && (has_pta_unmodeled_proto_or_global_mut
                                            || (!clean_cont
                                                && (has_pta_unmodeled_hazard
                                                    || may_reach_unclean_fresh_alloc_val(
                                                        module, &uses_of, *object, ui,
                                                    ))))
                                    {
                                        escapes_via_pta_unmodeled = true;
                                    }
                                    (rv_aliases.contains(value)
                                        && (may_have_open_inherited_setter
                                            || (!is_local_cont(*object) && !clean_cont)))
                                        || (rv_aliases.contains(object)
                                            && !is_local_cont(*object)
                                            && module.sym.resolve(*name) == Some("__proto__"))
                                }
                                Some(Op::StoreOwnPropName {
                                    object,
                                    name,
                                    value,
                                    ..
                                }) => {
                                    let clean_cont =
                                        is_clean_plain_container_val(module, &uses_of, *object, ui);
                                    if rv_aliases.contains(value)
                                        && !clean_cont
                                        && (has_pta_unmodeled_hazard
                                            || may_reach_unclean_fresh_alloc_val(
                                                module, &uses_of, *object, ui,
                                            ))
                                    {
                                        escapes_via_pta_unmodeled = true;
                                    }
                                    (rv_aliases.contains(value)
                                        && !is_local_cont(*object)
                                        && !clean_cont)
                                        || (rv_aliases.contains(object)
                                            && !is_local_cont(*object)
                                            && module.sym.resolve(*name) == Some("__proto__"))
                                }
                                Some(Op::DefineMethod { object, .. }) => {
                                    rv_aliases.contains(object) && !is_local_cont(*object)
                                }
                                Some(Op::StorePropIdx { object, value, .. }) => {
                                    let clean_cont =
                                        is_clean_plain_container_val(module, &uses_of, *object, ui);
                                    if rv_aliases.contains(value)
                                        && (has_pta_unmodeled_proto_or_global_mut
                                            || (!clean_cont
                                                && (has_pta_unmodeled_hazard
                                                    || may_reach_unclean_fresh_alloc_val(
                                                        module, &uses_of, *object, ui,
                                                    ))))
                                    {
                                        escapes_via_pta_unmodeled = true;
                                    }
                                    rv_aliases.contains(value)
                                        && (may_have_open_inherited_setter
                                            || (!is_local_cont(*object) && !clean_cont))
                                }
                                Some(Op::StoreOwnPropIdx { object, value, .. }) => {
                                    let clean_cont =
                                        is_clean_plain_container_val(module, &uses_of, *object, ui);
                                    if rv_aliases.contains(value)
                                        && !clean_cont
                                        && (has_pta_unmodeled_hazard
                                            || may_reach_unclean_fresh_alloc_val(
                                                module, &uses_of, *object, ui,
                                            ))
                                    {
                                        escapes_via_pta_unmodeled = true;
                                    }
                                    rv_aliases.contains(value)
                                        && !is_local_cont(*object)
                                        && !clean_cont
                                }
                                Some(Op::StorePropDyn { object, key, value }) => {
                                    let clean_cont =
                                        is_clean_plain_container_val(module, &uses_of, *object, ui);
                                    let fk = classify_dyn_prop_key(module, *key);
                                    let is_proto_key = matches!(
                                        fk,
                                        FieldKey::Named(sname)
                                            if module.sym.resolve(sname) == Some("__proto__")
                                    );
                                    if rv_aliases.contains(value)
                                        && (has_pta_unmodeled_proto_or_global_mut
                                            || (!clean_cont
                                                && (has_pta_unmodeled_hazard
                                                    || may_reach_unclean_fresh_alloc_val(
                                                        module, &uses_of, *object, ui,
                                                    ))))
                                    {
                                        escapes_via_pta_unmodeled = true;
                                    }
                                    (rv_aliases.contains(value)
                                        && (may_have_open_inherited_setter
                                            || (!is_local_cont(*object) && !clean_cont)))
                                        || (!is_local_cont(*object)
                                            && rv_aliases.contains(object)
                                            && (is_proto_key
                                                || (fk == FieldKey::AnyDynamic
                                                    && (!definitely_not_callable(module, *value)
                                                        || may_be_null_val(module, *value)))))
                                }
                                Some(Op::StoreOwnPropDyn {
                                    object, key, value, ..
                                }) => {
                                    if is_local_cont(*object) {
                                        false
                                    } else {
                                        let clean_cont = is_clean_plain_container_val(
                                            module, &uses_of, *object, ui,
                                        );
                                        if rv_aliases.contains(value)
                                            && !clean_cont
                                            && (has_pta_unmodeled_hazard
                                                || may_reach_unclean_fresh_alloc_val(
                                                    module, &uses_of, *object, ui,
                                                ))
                                        {
                                            escapes_via_pta_unmodeled = true;
                                        }
                                        let fk = classify_dyn_prop_key(module, *key);
                                        let is_proto_key = matches!(
                                            fk,
                                            FieldKey::Named(sname)
                                                if module.sym.resolve(sname) == Some("__proto__")
                                        );
                                        (rv_aliases.contains(object)
                                            && (is_proto_key
                                                || (fk == FieldKey::AnyDynamic
                                                    && (!definitely_not_callable(module, *value)
                                                        || may_be_null_val(module, *value)))))
                                            || (rv_aliases.contains(value) && !clean_cont)
                                    }
                                }
                                Some(Op::ArraySpread {
                                    dst: object,
                                    src: value,
                                    ..
                                }) => {
                                    let clean_cont =
                                        is_clean_plain_container_val(module, &uses_of, *object, ui);
                                    if rv_aliases.contains(value)
                                        && !clean_cont
                                        && (has_pta_unmodeled_hazard
                                            || may_reach_unclean_fresh_alloc_val(
                                                module, &uses_of, *object, ui,
                                            ))
                                    {
                                        escapes_via_pta_unmodeled = true;
                                    }
                                    rv_aliases.contains(value)
                                        && !is_local_cont(*object)
                                        && !clean_cont
                                }
                                Some(Op::CopyDataProps { dst, src }) => {
                                    let clean_cont =
                                        is_clean_plain_container_val(module, &uses_of, *dst, ui);
                                    if (rv_aliases.contains(dst) || rv_aliases.contains(src))
                                        && !clean_cont
                                        && (has_pta_unmodeled_hazard
                                            || may_reach_unclean_fresh_alloc_val(
                                                module, &uses_of, *dst, ui,
                                            ))
                                    {
                                        escapes_via_pta_unmodeled = true;
                                    }
                                    (rv_aliases.contains(dst) || rv_aliases.contains(src))
                                        && !is_local_cont(*dst)
                                        && !clean_cont
                                }
                                Some(
                                    Op::DefineGetterSetterByValue { obj: object, .. }
                                    | Op::SetObjectWithProto { obj: object, .. },
                                ) => {
                                    let hit = rv_aliases.contains(object);
                                    if hit && is_fresh_plain_alloc_val(module, *object) {
                                        escapes_via_pta_unmodeled = true;
                                    }
                                    hit
                                }
                                _ => false,
                            };
                            if hit {
                                escapes_to_mut = true;
                                if pta_mutated_sites_opt.is_none() || escapes_via_pta_unmodeled {
                                    break 'check_esc;
                                }
                            }
                        }
                    }
                    if escapes_to_mut {
                        if escapes_via_pta_unmodeled {
                            for &cf in &new_cals {
                                pta_unmodeled_unsealed_ctors.set(cf.index());
                                if let Some(cs) = inst_or_ctor_classes_of.get(cf.index()) {
                                    for &cidx in cs {
                                        if let Some(cls) = classes.get(cidx as usize) {
                                            pta_unmodeled_unsealed_ctors.set(cls.ctor.index());
                                        }
                                    }
                                }
                            }
                        }
                        let should_unseal = escapes_via_pta_unmodeled
                            || match &pta_mutated_sites_opt {
                                Some(pta_mutated) => {
                                    pta_mutated.contains(&iid)
                                        || oracle.site_may_escape_to_host(iid) != Some(false)
                                }
                                None => true,
                            };
                        if should_unseal {
                            for &cf in &new_cals {
                                if let Some(cs) = inst_or_ctor_classes_of.get(cf.index()) {
                                    for &cidx in cs {
                                        if let Some(cls) = classes.get_mut(cidx as usize) {
                                            cls.class_inst_sealed = false;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        if has_pta_unmodeled_hazard {
            let mut sub_stack: Vec<u32> = Vec::new();
            let mut sub_visited: HashSet<u32> = HashSet::new();
            for (cidx_u, cls) in classes.iter().enumerate() {
                let cidx = cidx_u as u32;
                if (pta_unmodeled_unsealed_class_objs.contains(&cidx)
                    || pta_unmodeled_unsealed_ctors.get(cls.ctor.index()))
                    && sub_visited.insert(cidx)
                {
                    sub_stack.push(cidx);
                }
            }
            while let Some(cur_cidx) = sub_stack.pop() {
                if let Some(cls) = classes.get(cur_cidx as usize) {
                    pta_unmodeled_unsealed_ctors.set(cls.ctor.index());
                    for &sub_cidx in &cls.sub_classes {
                        if sub_visited.insert(sub_cidx) {
                            sub_stack.push(sub_cidx);
                        }
                    }
                }
            }
        }
    }

    // Pass 4: escaped callables, torn-off property names, unsealed reactive wrappers,
    // and baseline `CallKind::Apply` open-`this` method flags.
    let mut func_escaped_as_val = FuncBitSet::new(n_funcs);
    for afid in attached_accessor_funcs {
        func_escaped_as_val.set(afid.index());
    }
    let mut obj_lit_method_funcs = FuncBitSet::new(n_funcs);
    for lit in obj_lits.values() {
        for mfs in lit.methods.values() {
            for &mf in mfs {
                obj_lit_method_funcs.set(mf.index());
                if !lit.sealed {
                    func_escaped_as_val.set(mf.index());
                }
            }
        }
    }

    let mut torn_off_prop_syms: HashSet<Sym> = HashSet::new();
    let mut all_prop_calls: Vec<(InstId, Sym)> = Vec::new();
    let mut ctor_super_calls: Vec<Vec<InstId>> = vec![Vec::new(); n_classes];
    let mut direct_func_calls: HashMap<FuncId, Vec<InstId>> = HashMap::new();
    let ctor_sym: Option<Sym> = module.sym.lookup("constructor");

    let has_reactive_wrappers = reactive.wrapper_calls_iter().next().is_some();
    let mut unsealed_wrappers: HashSet<InstId> = HashSet::new();
    let mut wrapper_this_store_funcs: Vec<(InstId, usize)> = Vec::new();
    let mut wrapper_escape_sites: Vec<WrapperEscapeSite> = Vec::new();
    let mut plain_container_entries: HashMap<InstId, Vec<PlainContainerEntry>> = HashMap::new();
    let mut wrapper_val_map: HashMap<ValueId, InstId> = HashMap::new();
    for (w_iid, _) in reactive.wrapper_calls_iter() {
        if let Some(r) = module.inst(w_iid).and_then(|i| i.result) {
            wrapper_val_map.insert(r, w_iid);
        }
    }

    for (fi, fd) in module.functions.iter().enumerate() {
        let fid = FuncId::new(fi as u32);
        if Some(fid) == harness_fid || fd.blocks.is_empty() {
            continue;
        }
        for &b in &fd.blocks {
            let Some(bb) = module.block(b) else { continue };
            for &iid in &bb.insts {
                if class_attach_insts.contains(&iid) {
                    continue;
                }
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                if has_reactive_wrappers {
                    match &inst.op {
                        Op::ArraySpread { dst, src, .. } => {
                            if let Some(alloc_iid) = plain_alloc_inst_id(module, *dst) {
                                plain_container_entries.entry(alloc_iid).or_default().push(
                                    PlainContainerEntry::ElemOrDyn {
                                        func: fid,
                                        value: *src,
                                    },
                                );
                            }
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
                        } => {
                            if let Some(alloc_iid) = plain_alloc_inst_id(module, *object) {
                                plain_container_entries.entry(alloc_iid).or_default().push(
                                    PlainContainerEntry::Named {
                                        func: fid,
                                        prop: *name,
                                        value: *value,
                                    },
                                );
                            }
                        }
                        Op::StorePropIdx { object, value, .. }
                        | Op::StoreOwnPropIdx { object, value, .. } => {
                            if let Some(alloc_iid) = plain_alloc_inst_id(module, *object) {
                                plain_container_entries.entry(alloc_iid).or_default().push(
                                    PlainContainerEntry::ElemOrDyn {
                                        func: fid,
                                        value: *value,
                                    },
                                );
                            }
                        }
                        Op::StorePropDyn { object, key, value }
                        | Op::StoreOwnPropDyn {
                            object, key, value, ..
                        } => {
                            if let Some(alloc_iid) = plain_alloc_inst_id(module, *object) {
                                let entry = match const_id_of(module, *key)
                                    .map(|cid| resolve_const_prop_key(module, cid))
                                {
                                    Some(ConstPropKey::Sym(sym)) => PlainContainerEntry::Named {
                                        func: fid,
                                        prop: sym,
                                        value: *value,
                                    },
                                    _ => PlainContainerEntry::ElemOrDyn {
                                        func: fid,
                                        value: *value,
                                    },
                                };
                                plain_container_entries
                                    .entry(alloc_iid)
                                    .or_default()
                                    .push(entry);
                            }
                        }
                        Op::CopyDataProps { dst, src } => {
                            if let Some(alloc_iid) = plain_alloc_inst_id(module, *dst) {
                                plain_container_entries.entry(alloc_iid).or_default().push(
                                    PlainContainerEntry::SpreadProps {
                                        func: fid,
                                        src: *src,
                                    },
                                );
                            } else {
                                wrapper_escape_sites.push(WrapperEscapeSite::AllProps {
                                    func: fid,
                                    value: *src,
                                });
                            }
                        }
                        Op::CreateObjectWithExcludedKeys { obj, .. } => {
                            plain_container_entries.entry(iid).or_default().push(
                                PlainContainerEntry::SpreadProps {
                                    func: fid,
                                    src: *obj,
                                },
                            );
                        }
                        Op::Call {
                            callee,
                            this: Some(t),
                            args,
                            ..
                        } => {
                            if let Some(alloc_iid) = plain_alloc_inst_id(module, *t) {
                                let pcal = peel_movs(module, *callee);
                                let method_sym = match module.value(pcal).and_then(|v| {
                                    match v.def {
                                        ValueDef::Inst(ci) => module.inst(ci).map(|i| &i.op),
                                        _ => None,
                                    }
                                }) {
                                    Some(Op::LoadProp { name, .. }) => Some(*name),
                                    Some(Op::LoadPropDyn { key, .. }) => const_id_of(module, *key)
                                        .and_then(|cid| {
                                            resolve_const_prop_key(module, cid).as_sym()
                                        }),
                                    _ => None,
                                };
                                if method_sym.is_some_and(|name| {
                                    matches!(
                                        module.sym.resolve(name),
                                        Some("push" | "unshift" | "splice")
                                    )
                                }) {
                                    let list =
                                        plain_container_entries.entry(alloc_iid).or_default();
                                    for &av in args {
                                        list.push(PlainContainerEntry::ElemOrDyn {
                                            func: fid,
                                            value: av,
                                        });
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                    match &inst.op {
                        Op::StoreGlobal { value, .. }
                        | Op::StoreGlobalRecord { value, .. }
                        | Op::TryStoreGlobal { value, .. }
                        | Op::Throw { value }
                        | Op::ArraySpread { src: value, .. } => {
                            wrapper_escape_sites.push(WrapperEscapeSite::Direct {
                                func: fid,
                                value: *value,
                            });
                        }
                        Op::StoreModuleVar { index, value, .. }
                            if !links.has_multi_record_esm()
                                || links.is_module_slot_dynamically_imported(ModuleSlotRef {
                                    class_id: fd.class_id,
                                    slot: *index,
                                }) =>
                        {
                            wrapper_escape_sites.push(WrapperEscapeSite::Direct {
                                func: fid,
                                value: *value,
                            });
                        }
                        Op::PutLexVar { value, kind, .. }
                            if *kind == LexEnvKind::Patch
                                || static_lex_env.env_ids_at(iid).is_empty()
                                || static_lex_env
                                    .explicit_sites_at(iid)
                                    .iter()
                                    .any(|es| unsealed_lex_env_sites.contains(es)) =>
                        {
                            wrapper_escape_sites.push(WrapperEscapeSite::Direct {
                                func: fid,
                                value: *value,
                            });
                        }
                        Op::StorePropIdx { value, .. }
                        | Op::StoreOwnPropIdx { value, .. }
                        | Op::StorePropDyn { value, .. }
                        | Op::StoreOwnPropDyn { value, .. } => {
                            wrapper_escape_sites.push(WrapperEscapeSite::Direct {
                                func: fid,
                                value: *value,
                            });
                        }
                        Op::StoreProp { object, value, .. } => {
                            if may_have_open_inherited_setter {
                                wrapper_escape_sites.push(WrapperEscapeSite::Direct {
                                    func: fid,
                                    value: *value,
                                });
                            } else {
                                wrapper_escape_sites.push(WrapperEscapeSite::NamedStore {
                                    func: fid,
                                    object: *object,
                                    value: *value,
                                });
                            }
                        }
                        Op::StoreOwnPropName { object, value, .. } => {
                            wrapper_escape_sites.push(WrapperEscapeSite::NamedStore {
                                func: fid,
                                object: *object,
                                value: *value,
                            });
                        }
                        Op::Call {
                            callee,
                            this,
                            args,
                            kind,
                        } if !is_non_mutating_reactive_call(module, reactive, iid)
                            && reactive.wrapper_method_call(iid).is_none() =>
                        {
                            let pcal = peel_movs(module, *callee);
                            let non_super = !matches!(
                                kind,
                                CallKind::Super
                                    | CallKind::SuperForwardAllArgs
                                    | CallKind::SuperSpread
                            );
                            wrapper_escape_sites.push(WrapperEscapeSite::CallOperand {
                                func: fid,
                                call_iid: iid,
                                operand: *callee,
                                inst_escapes: non_super,
                            });
                            if let Some(t) = *this {
                                let is_own_prop_load_recv = matches!(
                                    module.value(pcal).and_then(|v| match v.def {
                                        ValueDef::Inst(ci) => module.inst(ci).map(|i| &i.op),
                                        _ => None,
                                    }),
                                    Some(
                                        Op::LoadProp { object, .. }
                                            | Op::LoadSuper {
                                                this_value: object,
                                                ..
                                            }
                                    ) if peel_movs(module, *object) == peel_movs(module, t)
                                );
                                wrapper_escape_sites.push(WrapperEscapeSite::CallOperand {
                                    func: fid,
                                    call_iid: iid,
                                    operand: t,
                                    inst_escapes: non_super && !is_own_prop_load_recv,
                                });
                            }
                            for &av in args {
                                let av_set = HashSet::from([av, peel_movs(module, av)]);
                                let clean_builtin = is_non_mutating_clean_builtin_call(
                                    module,
                                    &global_written_syms,
                                    &shadowed_clean_builtin_props,
                                    effective_dyn_global_or_proto_mut,
                                    pcal,
                                    *kind,
                                    args.len(),
                                    &av_set,
                                    *callee,
                                );
                                wrapper_escape_sites.push(WrapperEscapeSite::CallOperand {
                                    func: fid,
                                    call_iid: iid,
                                    operand: av,
                                    inst_escapes: non_super && !clean_builtin,
                                });
                            }
                        }
                        Op::Return { value: Some(v) } | Op::AsyncResolve { value: v, .. } => {
                            wrapper_escape_sites.push(WrapperEscapeSite::ReturnVal {
                                func: fid,
                                value: *v,
                            });
                        }
                        _ => {}
                    }
                }
                if let Op::Mov { src } = &inst.op
                    && let Some(r) = inst.result
                    && let Some(&w_iid) = wrapper_val_map.get(src)
                {
                    wrapper_val_map.insert(r, w_iid);
                }
                inst.op.for_each_operand(|ov| {
                    if let Some(&w_iid) = wrapper_val_map.get(&ov) {
                        let safe_wrapper_use = match &inst.op {
                            Op::Mov { .. } => true,
                            Op::StoreProp { object, value, .. }
                            | Op::StoreOwnPropName { object, value, .. }
                                if *value == ov && *object != ov =>
                            {
                                // Stored onto `this.<__backing>` (including derived `super(...)`
                                // constructor result) or a sealed object literal.
                                let pobj = peel_movs(module, *object);
                                let is_ctor_super_this = matches!(
                                    module.value(pobj).and_then(|v| match v.def {
                                        ValueDef::Inst(si) => module.inst(si).map(|i| &i.op),
                                        _ => None,
                                    }),
                                    Some(Op::Call {
                                        kind: CallKind::Super
                                            | CallKind::SuperForwardAllArgs
                                            | CallKind::SuperSpread,
                                        ..
                                    })
                                );
                                if this_param_of[fi] == Some(pobj) || is_ctor_super_this {
                                    if !wrapper_this_store_funcs.contains(&(w_iid, fi)) {
                                        wrapper_this_store_funcs.push((w_iid, fi));
                                    }
                                    true
                                } else {
                                    obj_lits
                                        .get(&match module.value(pobj).map(|v| v.def) {
                                            Some(ValueDef::Inst(li)) => li,
                                            _ => InstId::new(u32::MAX),
                                        })
                                        .is_some_and(|l| l.sealed)
                                }
                            }
                            Op::LoadProp { object, .. } if *object == ov => true,
                            Op::Call { .. }
                                if reactive.provide_call(iid).is_some()
                                    || reactive.wrapper_call(iid).is_some()
                                    || reactive.wrapper_method_call(iid).is_some() =>
                            {
                                true
                            }
                            _ => false,
                        };
                        if !safe_wrapper_use {
                            unsealed_wrappers.insert(w_iid);
                        }
                    }
                });
                match &inst.op {
                    Op::Mov { .. } => {}
                    Op::AllocClosure { func: src } => {
                        let psrc = peel_movs(module, *src);
                        if let Some(ValueDef::Inst(siid)) = module.value(psrc).map(|v| v.def)
                            && !sealed_proto_loads.contains_key(&siid)
                            && let Some(
                                Op::LoadProp { name, .. }
                                | Op::LoadSuper {
                                    key: SuperKey::Name(name),
                                    ..
                                },
                            ) = module.inst(siid).map(|i| &i.op)
                        {
                            torn_off_prop_syms.insert(*name);
                        }
                    }
                    Op::Call {
                        callee,
                        this,
                        args,
                        kind,
                    } => {
                        if matches!(
                            kind,
                            CallKind::Super | CallKind::SuperForwardAllArgs | CallKind::SuperSpread
                        ) {
                            for &oc in &all_owner_classes_of[fi] {
                                ctor_super_calls[oc as usize].push(iid);
                            }
                        }
                        let pcal = peel_movs(module, *callee);
                        if let Some(ValueDef::Inst(ciid)) = module.value(pcal).map(|v| v.def)
                            && let Some(
                                Op::LoadProp { name, .. }
                                | Op::LoadSuper {
                                    key: SuperKey::Name(name),
                                    ..
                                },
                            ) = module.inst(ciid).map(|i| &i.op)
                        {
                            all_prop_calls.push((iid, *name));
                        }
                        if let Some(df) = peel_closure_func_val(module, *callee) {
                            direct_func_calls.entry(df).or_default().push(iid);
                        }
                        for ov in this.iter().copied().chain(args.iter().copied()) {
                            let pov = peel_movs(module, ov);
                            if let Some(ValueDef::Inst(oiid)) = module.value(pov).map(|v| v.def)
                                && !sealed_proto_loads.contains_key(&oiid)
                                && !is_bound_declare_watch_cb_operand(module, reactive, iid, ov)
                                && let Some(
                                    Op::LoadProp { name, .. }
                                    | Op::LoadSuper {
                                        key: SuperKey::Name(name),
                                        ..
                                    },
                                ) = module.inst(oiid).map(|i| &i.op)
                            {
                                torn_off_prop_syms.insert(*name);
                            }
                            if let Some(ef) = peel_closure_func_val(module, ov) {
                                func_escaped_as_val.set(ef.index());
                            }
                        }
                        if let Some(vrc) = reactive.view_render_call(iid) {
                            let render_cbs: &[ValueId] = match vrc {
                                ViewRenderCall::ObserveComponent { cb, .. }
                                | ViewRenderCall::IfElseBranch { cb } => std::slice::from_ref(cb),
                                ViewRenderCall::Callbacks { cbs } => cbs,
                                ViewRenderCall::ForEachUpdate { generators, .. }
                                | ViewRenderCall::ForEachWrappedUpdate { generators, .. } => {
                                    generators
                                }
                            };
                            for &cb_v in render_cbs {
                                let pcb = peel_movs(module, cb_v);
                                if let Some(ValueDef::Inst(oiid)) = module.value(pcb).map(|v| v.def)
                                    && !sealed_proto_loads.contains_key(&oiid)
                                    && let Some(
                                        Op::LoadProp { name, .. }
                                        | Op::LoadSuper {
                                            key: SuperKey::Name(name),
                                            ..
                                        },
                                    ) = module.inst(oiid).map(|i| &i.op)
                                {
                                    torn_off_prop_syms.insert(*name);
                                }
                                if let Some(ef) = peel_closure_func_val(module, cb_v) {
                                    func_escaped_as_val.set(ef.index());
                                }
                            }
                        }
                    }
                    _ => {
                        inst.op.for_each_operand(|ov| {
                            let pov = peel_movs(module, ov);
                            if let Some(ValueDef::Inst(oiid)) = module.value(pov).map(|v| v.def)
                                && !sealed_proto_loads.contains_key(&oiid)
                                && let Some(
                                    Op::LoadProp { name, .. }
                                    | Op::LoadSuper {
                                        key: SuperKey::Name(name),
                                        ..
                                    },
                                ) = module.inst(oiid).map(|i| &i.op)
                            {
                                torn_off_prop_syms.insert(*name);
                            }
                            if let Some(ef) = peel_closure_func_val(module, ov) {
                                func_escaped_as_val.set(ef.index());
                            }
                        });
                    }
                }
            }
        }
    }

    let mut methods_by_sym: HashMap<Sym, Vec<FuncId>> = HashMap::new();
    for (mfi, msyms) in method_syms_of.iter().enumerate() {
        let mf = FuncId::new(mfi as u32);
        for &sym in msyms {
            methods_by_sym.entry(sym).or_default().push(mf);
        }
    }

    // Baseline conservative `base_method_this_open`: any `CallKind::Apply` with
    // `this == None` or primitive/nullish `this` immediately opens its target methods'
    // `this`; per-round evaluation in `mod.rs` refines receiver provenance checks
    // for all `apply_calls`.
    let mut base_method_this_open = vec![false; n_funcs];
    for ac in &apply_calls {
        let clearly_invalid_this = ac.this.is_none_or(|t| {
            is_nullish_const_val(module, t) || is_definitely_primitive_val(module, t)
        });
        if clearly_invalid_this {
            for &cf in callgraph.callees_of_call_at(ac.call_iid) {
                if let Some(slot) = base_method_this_open.get_mut(cf.index()) {
                    *slot = true;
                }
            }
            if let Some(df) = peel_closure_func_val(module, ac.callee)
                && let Some(slot) = base_method_this_open.get_mut(df.index())
            {
                *slot = true;
            }
            let pcal = peel_movs(module, ac.callee);
            if let Some(ValueDef::Inst(ciid)) = module.value(pcal).map(|v| v.def)
                && let Some(Op::LoadProp { name, .. }) = module.inst(ciid).map(|i| &i.op)
                && let Some(mfs) = methods_by_sym.get(name)
            {
                for &mf in mfs {
                    base_method_this_open[mf.index()] = true;
                }
            }
        }
    }

    let mut named_stores_by_prop: HashMap<Sym, Vec<(FuncId, ValueId, ValueId)>> = HashMap::new();
    for &(sfid, sobj, sname, sval) in &all_named_stores {
        named_stores_by_prop
            .entry(sname)
            .or_default()
            .push((sfid, sobj, sval));
    }

    let sync_return_funcs: Vec<FuncId> = (0..n_funcs)
        .filter(|&fi| !func_is_async_or_gen[fi] && !func_sync_returns[fi].is_empty())
        .map(|fi| FuncId::new(fi as u32))
        .collect();

    Ok(ClosedHarvest {
        func_entry_inst,
        this_param_of,
        classes,
        class_by_inst,
        method_owner,
        method_syms_of,
        methods_by_sym,
        ctor_owner,
        all_owner_classes_of,
        obj_lit_method_funcs,
        all_prop_calls,
        ctor_sym,
        obj_lits,
        lex_stores,
        lex_explicit_readers,
        unsealed_lex_env_sites,
        unmapped_lex_put_classes,
        mod_slot_keys,
        has_dyn_global_store,
        pta_unmodeled_unsealed_ctors,
        pta_unmodeled_reopened_calls: BitSet::new(0),
        global_written_syms,
        open_callable_written_base,
        all_named_stores,
        named_stores_by_prop,
        func_own_prop_names,
        func_sync_returns,
        sync_return_funcs,
        func_ret_nullish_only,
        func_has_variadic,
        static_written,
        ctor_new_calls,
        func_escaped_as_val,
        torn_off_prop_syms,
        ctor_super_calls,
        direct_func_calls,
        apply_calls,
        base_method_this_open,
        unsealed_wrappers,
        wrapper_this_store_funcs,
        wrapper_escape_sites,
        plain_container_entries,
    })
}
