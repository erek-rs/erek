//! Whole-module structural harvest pass (Pass 1) for [`super::ClosedDispatchIndex`] (`#97`).
//!
//! Extracts class definitions, object literals, lexical/module stores, constructor
//! self-return shapes, `CallKind::Apply` sites, and reactive wrapper sealability,
//! then delegates carrier propagation and mutator-cone sealing to [`super::sealing`].

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use erek_ir::collections::BitSet;
use erek_ir::op::{ClassMemberValue, SuperKey};
use erek_ir::query::{ConstPropKey, resolve_const_prop_key};
use erek_ir::usedef::ModuleUses;
use erek_ir::{
    BlockId, CallKind, ClassId, ConstView, EdgeKind, FuncId, FunctionData, FunctionKind, Inst,
    InstId, LexEnvKind, LitMethodKind, Module, Op, Sym, ValueDef, ValueId,
};

use super::ClosedDispatchOracle;
use super::eval::{
    ClosedClassInfo, ClosedObjLitInfo, ClosedSuperRef, SdkBaseKind,
    collect_func_global_obj_carriers, edge_is_pruned_exceptional, is_clean_external_base_val,
    is_nullish_const_val, scan_func_global_obj_carrier_writes,
};
use super::sealing::seal_carriers_and_instances;
use crate::callgraph::CallGraph;
use crate::callgraph::reactive::ReactiveModelIndex;
use crate::control::{CoroutineIndex, block_succs};
use crate::dataflow::callable::{FuncBitSet, ParamBinding, classify_dyn_prop_key, param_binding};
use crate::dataflow::heap::{FieldKey, peel_movs};
use crate::dataflow::lex_env::StaticLexEnvIndex;
use crate::execution::{ExecutionError, SolverBudget};
use crate::module_link::{ModuleLinkTable, ModuleSlotRef};

pub(super) type MemberAttachCand = (InstId, FuncId, ValueId, Sym, ValueId, bool);
pub(super) type AccessorAttachCand = (InstId, FuncId, ValueId, ValueId, ValueId, ValueId, ValueId);

#[derive(Clone, Copy)]
pub(super) struct ApplyCallSite {
    pub(super) call_iid: InstId,
    pub(super) caller: FuncId,
    pub(super) callee: ValueId,
    pub(super) this: Option<ValueId>,
}

#[derive(Clone, Copy)]
pub(super) enum WrapperEscapeSite {
    Direct {
        func: FuncId,
        value: ValueId,
    },
    AllProps {
        func: FuncId,
        value: ValueId,
    },
    NamedStore {
        func: FuncId,
        object: ValueId,
        value: ValueId,
    },
    CallOperand {
        func: FuncId,
        call_iid: InstId,
        operand: ValueId,
        inst_escapes: bool,
    },
    ReturnVal {
        func: FuncId,
        value: ValueId,
    },
}

#[derive(Clone, Copy)]
pub(super) enum PlainContainerEntry {
    Named {
        func: FuncId,
        prop: Sym,
        value: ValueId,
    },
    ElemOrDyn {
        func: FuncId,
        value: ValueId,
    },
    SpreadProps {
        func: FuncId,
        src: ValueId,
    },
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum SingletonOwner<T: Copy + Eq> {
    #[default]
    Unset,
    Unique(T),
    Conflict,
}

impl<T: Copy + Eq> SingletonOwner<T> {
    #[inline]
    pub(super) fn record(&mut self, val: T) {
        *self = match *self {
            Self::Unset => Self::Unique(val),
            Self::Unique(prev) if prev == val => Self::Unique(prev),
            Self::Unique(_) | Self::Conflict => Self::Conflict,
        };
    }

    #[must_use]
    #[inline]
    pub(super) const fn unique(self) -> Option<T> {
        match self {
            Self::Unique(v) => Some(v),
            Self::Unset | Self::Conflict => None,
        }
    }

    #[must_use]
    #[inline]
    pub(super) const fn is_conflict(self) -> bool {
        matches!(self, Self::Conflict)
    }

    #[must_use]
    #[inline]
    pub(super) const fn is_any(self) -> bool {
        !matches!(self, Self::Unset)
    }
}

#[must_use]
#[inline]
pub(super) fn unique_home_owner(
    ctor_owner: &[SingletonOwner<u32>],
    method_owner: &[SingletonOwner<(u32, bool)>],
    fi: usize,
) -> Option<(u32, bool)> {
    let c_own = ctor_owner.get(fi).copied().unwrap_or_default();
    let m_own = method_owner.get(fi).copied().unwrap_or_default();
    if c_own.is_conflict() || m_own.is_conflict() {
        return None;
    }
    match (c_own.unique(), m_own.unique()) {
        (Some(c), Some((mc, false))) if c == mc => Some((c, false)),
        (Some(_), Some(_)) => None,
        (Some(c), None) => Some((c, false)),
        (None, Some(m)) => Some(m),
        (None, None) => None,
    }
}

#[must_use]
#[inline]
pub(super) fn unique_inst_or_ctor_class(
    ctor_owner: &[SingletonOwner<u32>],
    method_owner: &[SingletonOwner<(u32, bool)>],
    fi: usize,
) -> Option<u32> {
    match unique_home_owner(ctor_owner, method_owner, fi) {
        Some((c, false)) => Some(c),
        Some((_, true)) | None => None,
    }
}

#[inline]
pub(super) fn push_unique_u32(v: &mut Vec<u32>, x: u32) {
    if !v.contains(&x) {
        v.push(x);
    }
}

#[inline]
pub(super) fn push_unique_sym(v: &mut Vec<Sym>, x: Sym) {
    if !v.contains(&x) {
        v.push(x);
    }
}

#[inline]
fn is_super_ctor_call_op(op: &Op) -> bool {
    matches!(
        op,
        Op::Call {
            kind: CallKind::Super
                | CallKind::SuperForwardAllArgs
                | CallKind::SuperSpread
                | CallKind::SuperArrow,
            ..
        }
    )
}

struct CtorOwnPropGuarantees {
    unconditionally_calls_super: bool,
    clean_this_all_insts: bool,
    defined_own_props: HashSet<Sym>,
    assigned_props: HashSet<Sym>,
}

fn ctor_all_returns_pass_barrier(
    module: &Module,
    cfd: &FunctionData,
    func_blocks: &HashSet<BlockId>,
    exc_succs: &HashMap<BlockId, Vec<BlockId>>,
    mut is_barrier: impl FnMut(InstId, &Inst) -> bool,
    mut allow_pre_barrier_inst: impl FnMut(InstId, &Inst) -> bool,
) -> bool {
    let Some(&entry_bb) = cfd.blocks.first() else {
        return false;
    };
    let mut visited: HashSet<BlockId> = HashSet::new();
    let mut stack: Vec<BlockId> = vec![entry_bb];
    while let Some(bb_id) = stack.pop() {
        if !func_blocks.contains(&bb_id) || !visited.insert(bb_id) {
            continue;
        }
        let Some(bb) = module.block(bb_id) else {
            continue;
        };
        let mut hit_barrier = false;
        for &ci in &bb.insts {
            let Some(cinst) = module.inst(ci) else {
                continue;
            };
            if is_barrier(ci, cinst) {
                hit_barrier = true;
                break;
            }
            if matches!(cinst.op, Op::Return { .. }) || !allow_pre_barrier_inst(ci, cinst) {
                return false;
            }
        }
        if !hit_barrier {
            for &succ in &block_succs(module, bb_id) {
                if func_blocks.contains(&succ) && !visited.contains(&succ) {
                    stack.push(succ);
                }
            }
        }
        if let Some(handlers) = exc_succs.get(&bb_id) {
            for &h in handlers {
                if func_blocks.contains(&h) && !visited.contains(&h) {
                    stack.push(h);
                }
            }
        }
    }
    true
}

#[expect(
    clippy::too_many_arguments,
    reason = "borrows pre-indexed constructor lexical, reactive, and delete tables during Pass 1"
)]
fn compute_ctor_own_prop_guarantees(
    module: &Module,
    cls_def_inst: InstId,
    ctor_fid: FuncId,
    ctor_this: Option<ValueId>,
    cfd: &FunctionData,
    instance_getters: &BTreeMap<Sym, FuncId>,
    instance_accessors: &HashSet<Sym>,
    possible_internal_setter_props: &HashSet<Sym>,
    has_any_opaque_or_dyn_accessor: bool,
    reactive: &ReactiveModelIndex,
    static_lex_env: &StaticLexEnvIndex,
    lex_stores: &BTreeMap<(u32, u16), Vec<(FuncId, ValueId)>>,
    lex_explicit_readers: &HashMap<(InstId, u16), Vec<(FuncId, ValueId)>>,
    lex_readers_by_eid: &HashMap<(u32, u16), Vec<FuncId>>,
    unsealed_lex_env_sites: &HashSet<InstId>,
    unmapped_lex_put_classes: &HashSet<ClassId>,
    has_dyn_delete: bool,
    deleted_prop_syms: &HashSet<Sym>,
) -> CtorOwnPropGuarantees {
    let has_any_return = cfd.blocks.iter().any(|&cb| {
        module.block(cb).is_some_and(|cbb| {
            cbb.insts
                .iter()
                .any(|&ci| matches!(module.inst(ci).map(|i| &i.op), Some(Op::Return { .. })))
        })
    });
    if !has_any_return {
        return CtorOwnPropGuarantees {
            unconditionally_calls_super: false,
            clean_this_all_insts: false,
            defined_own_props: HashSet::new(),
            assigned_props: HashSet::new(),
        };
    }

    let mut strict_self_vals: HashSet<ValueId> = HashSet::new();
    if let Some(ct) = ctor_this {
        strict_self_vals.insert(ct);
    }
    for &cb in &cfd.blocks {
        let Some(cbb) = module.block(cb) else {
            continue;
        };
        for &ci in &cbb.insts {
            if let Some(cinst) = module.inst(ci)
                && let Some(cres) = cinst.result
                && is_super_ctor_call_op(&cinst.op)
            {
                strict_self_vals.insert(cres);
            }
        }
    }
    let mut ch = true;
    while ch {
        ch = false;
        for &cb in &cfd.blocks {
            let Some(cbb) = module.block(cb) else {
                continue;
            };
            for &ci in &cbb.insts {
                let Some(cinst) = module.inst(ci) else {
                    continue;
                };
                let Some(cres) = cinst.result else {
                    continue;
                };
                if strict_self_vals.contains(&cres) {
                    continue;
                }
                let is_strict_self = match &cinst.op {
                    Op::Mov { src }
                    | Op::ThrowUndefinedIfHole { value: src, .. }
                    | Op::ThrowUndefinedIfHoleWithName { value: src, .. } => {
                        strict_self_vals.contains(src)
                    }
                    Op::Phi { entries } => {
                        let mut saw_live = false;
                        entries.iter().all(|entry| {
                            if edge_is_pruned_exceptional(module, &entry.edge) {
                                true
                            } else {
                                saw_live = true;
                                strict_self_vals.contains(&entry.value)
                            }
                        }) && saw_live
                    }
                    Op::GetLexVar { slot, kind, .. }
                        if *kind != LexEnvKind::Patch
                            && !unmapped_lex_put_classes.contains(&cfd.class_id) =>
                    {
                        let eids = static_lex_env.env_ids_at(ci);
                        !eids.is_empty()
                            && eids.iter().all(|&eid| {
                                lex_stores.get(&(eid, *slot)).is_some_and(|st| {
                                    !st.is_empty()
                                        && st.iter().all(|&(sfid, sv)| {
                                            sfid == ctor_fid && strict_self_vals.contains(&sv)
                                        })
                                })
                            })
                    }
                    _ => false,
                };
                if is_strict_self {
                    ch |= strict_self_vals.insert(cres);
                }
            }
        }
    }

    let mut may_self_vals: HashSet<ValueId> = strict_self_vals.clone();
    let mut unmapped_ctor_self_slots: HashSet<u16> = HashSet::new();
    let mut may_ch = true;
    while may_ch {
        may_ch = false;
        for &cb in &cfd.blocks {
            let Some(cbb) = module.block(cb) else {
                continue;
            };
            for &ci in &cbb.insts {
                let Some(cinst) = module.inst(ci) else {
                    continue;
                };
                if let Op::PutLexVar {
                    slot, value, kind, ..
                } = &cinst.op
                    && *kind != LexEnvKind::Patch
                    && (may_self_vals.contains(value)
                        || may_self_vals.contains(&peel_movs(module, *value)))
                    && (unmapped_lex_put_classes.contains(&cfd.class_id)
                        || static_lex_env.env_ids_at(ci).is_empty())
                {
                    may_ch |= unmapped_ctor_self_slots.insert(*slot);
                }
                let Some(cres) = cinst.result else {
                    continue;
                };
                if may_self_vals.contains(&cres) {
                    continue;
                }
                let is_may_self = match &cinst.op {
                    Op::Mov { src }
                    | Op::ThrowUndefinedIfHole { value: src, .. }
                    | Op::ThrowUndefinedIfHoleWithName { value: src, .. } => {
                        may_self_vals.contains(src)
                    }
                    Op::Phi { entries } => entries.iter().any(|entry| {
                        !edge_is_pruned_exceptional(module, &entry.edge)
                            && may_self_vals.contains(&entry.value)
                    }),
                    Op::GetLexVar { slot, kind, .. } if *kind != LexEnvKind::Patch => {
                        let eids = static_lex_env.env_ids_at(ci);
                        let slot_has_may_self_in_any_env = || {
                            lex_stores.iter().any(|(&(_, s), st)| {
                                s == *slot
                                    && st.iter().any(|&(_, sv)| {
                                        may_self_vals.contains(&sv)
                                            || may_self_vals.contains(&peel_movs(module, sv))
                                    })
                            })
                        };
                        unmapped_ctor_self_slots.contains(slot)
                            || (unmapped_lex_put_classes.contains(&cfd.class_id)
                                && slot_has_may_self_in_any_env())
                            || (eids.is_empty() && slot_has_may_self_in_any_env())
                            || eids.iter().any(|&eid| {
                                lex_stores.get(&(eid, *slot)).is_some_and(|st| {
                                    st.iter().any(|&(_, sv)| {
                                        may_self_vals.contains(&sv)
                                            || may_self_vals.contains(&peel_movs(module, sv))
                                    })
                                })
                            })
                    }
                    _ => false,
                };
                if is_may_self {
                    may_ch |= may_self_vals.insert(cres);
                }
            }
        }
    }

    let is_strict_self_val = |v: ValueId| -> bool {
        strict_self_vals.contains(&v) || strict_self_vals.contains(&peel_movs(module, v))
    };
    let is_may_self_val = |v: ValueId| -> bool {
        may_self_vals.contains(&v) || may_self_vals.contains(&peel_movs(module, v))
    };
    let is_whitelisted_sdk_call = |ci: InstId, cinst: &Inst| -> bool {
        let recognized = is_super_ctor_call_op(&cinst.op)
            || reactive.wrapper_call(ci).is_some()
            || reactive.provide_calls_by_inst.contains_key(&ci)
            || reactive.is_view_this_bookkeeping_call(ci)
            || reactive.sdk_super_method_call(ci).is_some();
        if !recognized {
            return false;
        }
        let mut all_may_self_are_strict = true;
        cinst.op.for_each_operand(|ov| {
            if is_may_self_val(ov) && !is_strict_self_val(ov) {
                all_may_self_are_strict = false;
            }
        });
        all_may_self_are_strict
    };

    // Pre-index `LoadProp(this, sdkMethod)` instructions whose result is consumed
    // exclusively as the `callee` of a whitelisted SDK constructor helper call
    // (`this.initializeConsume(...)`, `this.addProvidedVar(...)`, bookkeeping calls).
    let mut cand_callee_loads: HashMap<ValueId, InstId> = HashMap::new();
    for &cb in &cfd.blocks {
        let Some(cbb) = module.block(cb) else {
            continue;
        };
        for &ci in &cbb.insts {
            let Some(cinst) = module.inst(ci) else {
                continue;
            };
            let Some(lres) = cinst.result else {
                continue;
            };
            if let Op::LoadProp { object, name } = &cinst.op
                && is_strict_self_val(*object)
                && !instance_getters.contains_key(name)
                && !instance_accessors.contains(name)
                && reactive.bridge_for(cls_def_inst, *name).is_none()
            {
                cand_callee_loads.insert(lres, ci);
            }
        }
    }
    let mut load_has_use: HashSet<InstId> = HashSet::new();
    let mut load_invalid: HashSet<InstId> = HashSet::new();
    if !cand_callee_loads.is_empty() {
        for &cb in &cfd.blocks {
            let Some(cbb) = module.block(cb) else {
                continue;
            };
            for &ci in &cbb.insts {
                let Some(cinst) = module.inst(ci) else {
                    continue;
                };
                if let Op::Mov { src } = &cinst.op {
                    let ps = peel_movs(module, *src);
                    if let Some(&liid) = cand_callee_loads.get(&ps)
                        && let Some(r) = cinst.result
                    {
                        cand_callee_loads.insert(r, liid);
                    }
                    continue;
                }
                cinst.op.for_each_operand(|ov| {
                    let pov = peel_movs(module, ov);
                    let Some(&liid) = cand_callee_loads.get(&pov) else {
                        return;
                    };
                    load_has_use.insert(liid);
                    let valid_callee_only = match &cinst.op {
                        Op::Call {
                            callee, this, args, ..
                        } if is_whitelisted_sdk_call(ci, cinst) => {
                            peel_movs(module, *callee) == pov
                                && this.is_none_or(|t| peel_movs(module, t) != pov)
                                && args.iter().all(|&a| peel_movs(module, a) != pov)
                        }
                        _ => false,
                    };
                    if !valid_callee_only {
                        load_invalid.insert(liid);
                    }
                });
            }
        }
    }
    let whitelisted_this_callee_loads: HashSet<InstId> = load_has_use
        .into_iter()
        .filter(|liid| !load_invalid.contains(liid))
        .collect();

    let ctor_inst_this_use_is_clean = |ci: InstId, cinst: &Inst| -> bool {
        let mut uses_may_self = false;
        cinst.op.for_each_operand(|ov| {
            if is_may_self_val(ov) {
                uses_may_self = true;
            }
        });
        if !uses_may_self {
            return true;
        }
        match &cinst.op {
            Op::Mov { .. }
            | Op::Phi { .. }
            | Op::ThrowUndefinedIfHole { .. }
            | Op::ThrowUndefinedIfHoleWithName { .. }
            | Op::Return { .. } => true,
            Op::StoreOwnPropName { object, value, .. } => {
                is_strict_self_val(*object) && !is_may_self_val(*value)
            }
            Op::StoreProp {
                object,
                name,
                value,
            } => {
                is_strict_self_val(*object)
                    && !is_may_self_val(*value)
                    && !has_any_opaque_or_dyn_accessor
                    && reactive.is_reactive_view_setter_free_prop(*name)
                    && !possible_internal_setter_props.contains(name)
            }
            Op::PutLexVar { slot, kind, .. }
                if *kind != LexEnvKind::Patch
                    && !unmapped_lex_put_classes.contains(&cfd.class_id) =>
            {
                let eids = static_lex_env.env_ids_at(ci);
                let explicit_sites = static_lex_env.explicit_sites_at(ci);
                !eids.is_empty()
                    && !explicit_sites.iter().any(|&es| {
                        unsealed_lex_env_sites.contains(&es)
                            || lex_explicit_readers
                                .get(&(es, *slot))
                                .is_some_and(|rs| rs.iter().any(|&(rfid, _)| rfid != ctor_fid))
                    })
                    && !eids.iter().any(|&eid| {
                        lex_readers_by_eid
                            .get(&(eid, *slot))
                            .is_some_and(|rs| rs.iter().any(|&rfid| rfid != ctor_fid))
                    })
            }
            _ => is_whitelisted_sdk_call(ci, cinst) || whitelisted_this_callee_loads.contains(&ci),
        }
    };

    let clean_this_all_insts = cfd.blocks.iter().all(|&cb| {
        module.block(cb).is_none_or(|cbb| {
            cbb.insts.iter().all(|&ci| {
                module
                    .inst(ci)
                    .is_none_or(|cinst| ctor_inst_this_use_is_clean(ci, cinst))
            })
        })
    });

    let func_blocks: HashSet<BlockId> = cfd.blocks.iter().copied().collect();
    let mut exc_succs: HashMap<BlockId, Vec<BlockId>> = HashMap::new();
    for region in &cfd.try_regions {
        for &prot in &region.protected {
            if !func_blocks.contains(&prot) {
                continue;
            }
            let dst = exc_succs.entry(prot).or_default();
            for catch in &region.catches {
                if func_blocks.contains(&catch.handler) && !dst.contains(&catch.handler) {
                    dst.push(catch.handler);
                }
            }
        }
    }
    for &cb in &cfd.blocks {
        if let Some(cbb) = module.block(cb) {
            for edge in &cbb.preds {
                if edge.kind == EdgeKind::Exceptional && func_blocks.contains(&edge.from) {
                    let dst = exc_succs.entry(edge.from).or_default();
                    if !dst.contains(&cb) {
                        dst.push(cb);
                    }
                }
            }
        }
    }

    let unconditionally_calls_super = ctor_all_returns_pass_barrier(
        module,
        cfd,
        &func_blocks,
        &exc_succs,
        |_ci, cinst| is_super_ctor_call_op(&cinst.op),
        |_ci, _cinst| true,
    );

    let mut defined_own_props: HashSet<Sym> = HashSet::new();
    let mut assigned_props: HashSet<Sym> = HashSet::new();
    if !has_dyn_delete && !strict_self_vals.is_empty() {
        let mut cand_own_props: Vec<Sym> = Vec::new();
        let mut cand_assigned_props: Vec<Sym> = Vec::new();
        for &cb in &cfd.blocks {
            let Some(cbb) = module.block(cb) else {
                continue;
            };
            for &ci in &cbb.insts {
                match module.inst(ci).map(|i| &i.op) {
                    Some(Op::StoreOwnPropName { object, name, .. })
                        if !deleted_prop_syms.contains(name) && is_strict_self_val(*object) =>
                    {
                        push_unique_sym(&mut cand_own_props, *name);
                        push_unique_sym(&mut cand_assigned_props, *name);
                    }
                    Some(Op::StoreProp { object, name, .. })
                        if !deleted_prop_syms.contains(name) && is_strict_self_val(*object) =>
                    {
                        push_unique_sym(&mut cand_assigned_props, *name);
                    }
                    _ => {}
                }
            }
        }
        let pre_barrier_clean_for = |prop: Sym, ci: InstId, cinst: &Inst| -> bool {
            let may_read_prop = match &cinst.op {
                Op::LoadProp { name, .. }
                | Op::LoadSuper {
                    key: SuperKey::Name(name),
                    ..
                } => *name == prop,
                Op::LoadPropDyn { .. }
                | Op::LoadPropIdx { .. }
                | Op::LoadElem { .. }
                | Op::LoadSuper {
                    key: SuperKey::Dynamic(_),
                    ..
                }
                | Op::GetPropIterator { .. }
                | Op::CopyDataProps { .. } => true,
                _ => false,
            };
            !may_read_prop && ctor_inst_this_use_is_clean(ci, cinst)
        };
        for prop in cand_own_props {
            if ctor_all_returns_pass_barrier(
                module,
                cfd,
                &func_blocks,
                &exc_succs,
                |_ci, cinst| {
                    matches!(
                        &cinst.op,
                        Op::StoreOwnPropName { object, name, .. }
                            if *name == prop && is_strict_self_val(*object)
                    )
                },
                |ci, cinst| pre_barrier_clean_for(prop, ci, cinst),
            ) {
                defined_own_props.insert(prop);
            }
        }
        for prop in cand_assigned_props {
            if defined_own_props.contains(&prop)
                || ctor_all_returns_pass_barrier(
                    module,
                    cfd,
                    &func_blocks,
                    &exc_succs,
                    |_ci, cinst| {
                        matches!(
                            &cinst.op,
                            Op::StoreProp { object, name, .. }
                                | Op::StoreOwnPropName { object, name, .. }
                                if *name == prop && is_strict_self_val(*object)
                        )
                    },
                    |ci, cinst| pre_barrier_clean_for(prop, ci, cinst),
                )
            {
                assigned_props.insert(prop);
            }
        }
    }

    CtorOwnPropGuarantees {
        unconditionally_calls_super,
        clean_this_all_insts,
        defined_own_props,
        assigned_props,
    }
}

pub(super) struct ClosedHarvest {
    pub(super) func_entry_inst: Vec<Option<InstId>>,
    pub(super) this_param_of: Vec<Option<ValueId>>,
    pub(super) classes: Vec<ClosedClassInfo>,
    pub(super) class_by_inst: Vec<Option<u32>>,
    pub(super) method_owner: Vec<SingletonOwner<(u32, bool)>>,
    pub(super) method_syms_of: Vec<Vec<Sym>>,
    pub(super) methods_by_sym: HashMap<Sym, Vec<FuncId>>,
    pub(super) ctor_owner: Vec<SingletonOwner<u32>>,
    pub(super) all_owner_classes_of: Vec<Vec<u32>>,
    pub(super) obj_lit_method_funcs: FuncBitSet,
    pub(super) all_prop_calls: Vec<(InstId, Sym)>,
    pub(super) ctor_sym: Option<Sym>,
    pub(super) obj_lits: BTreeMap<InstId, ClosedObjLitInfo>,
    pub(super) lex_stores: BTreeMap<(u32, u16), Vec<(FuncId, ValueId)>>,
    pub(super) lex_explicit_readers: HashMap<(InstId, u16), Vec<(FuncId, ValueId)>>,
    pub(super) unsealed_lex_env_sites: HashSet<InstId>,
    pub(super) unmapped_lex_put_classes: HashSet<ClassId>,
    pub(super) mod_slot_keys: BTreeSet<ModuleSlotRef>,
    pub(super) has_dyn_global_store: bool,
    pub(super) pta_unmodeled_unsealed_ctors: FuncBitSet,
    pub(super) pta_unmodeled_reopened_calls: BitSet,
    pub(super) global_written_syms: HashSet<Sym>,
    pub(super) open_callable_written_base: HashSet<Sym>,
    pub(super) all_named_stores: Vec<(FuncId, ValueId, Sym, ValueId)>,
    pub(super) named_stores_by_prop: HashMap<Sym, Vec<(FuncId, ValueId, ValueId)>>,
    pub(super) func_own_prop_names: HashSet<(FuncId, Sym)>,
    pub(super) func_sync_returns: Vec<Vec<ValueId>>,
    pub(super) sync_return_funcs: Vec<FuncId>,
    pub(super) func_ret_nullish_only: Vec<bool>,
    pub(super) func_has_variadic: Vec<bool>,
    pub(super) static_written: Vec<HashSet<Sym>>,
    pub(super) ctor_new_calls: Vec<Vec<InstId>>,
    pub(super) func_escaped_as_val: FuncBitSet,
    pub(super) torn_off_prop_syms: HashSet<Sym>,
    pub(super) ctor_super_calls: Vec<Vec<InstId>>,
    pub(super) direct_func_calls: HashMap<FuncId, Vec<InstId>>,
    pub(super) apply_calls: Vec<ApplyCallSite>,
    pub(super) base_method_this_open: Vec<bool>,
    pub(super) unsealed_wrappers: HashSet<InstId>,
    pub(super) wrapper_this_store_funcs: Vec<(InstId, usize)>,
    pub(super) wrapper_escape_sites: Vec<WrapperEscapeSite>,
    pub(super) plain_container_entries: HashMap<InstId, Vec<PlainContainerEntry>>,
}

impl ClosedHarvest {
    #[expect(
        clippy::too_many_arguments,
        reason = "internal constructor harvesting precomputed module-wide indexes"
    )]
    pub(super) fn build(
        module: &Module,
        uses: &ModuleUses,
        links: &ModuleLinkTable,
        static_lex_env: &StaticLexEnvIndex,
        coroutines: &CoroutineIndex,
        reactive: &ReactiveModelIndex,
        callgraph: &CallGraph,
        oracle: &dyn ClosedDispatchOracle,
        harness_fid: Option<FuncId>,
        mut has_dyn_global_store: bool,
        solver_budget: &mut SolverBudget<'_>,
    ) -> Result<Self, ExecutionError> {
        let n_funcs = module.functions.len();
        let n_insts = module.insts.len();

        let mut func_entry_inst = vec![None; n_funcs];
        let mut this_param_of = vec![None; n_funcs];
        for fi in 0..n_funcs {
            let fid = FuncId::new(fi as u32);
            if let Some(fd) = module.func(fid) {
                func_entry_inst[fi] = fd
                    .blocks
                    .first()
                    .and_then(|&b| module.block(b))
                    .and_then(|bb| bb.insts.first().copied());
            }
            if let ParamBinding::Precise {
                this_slot: Some(ts),
                ..
            } = param_binding(module, fid)
            {
                this_param_of[fi] = module.func(fid).and_then(|fd| fd.params.get(ts).copied());
            }
        }

        let mut classes: Vec<ClosedClassInfo> = Vec::new();
        let mut class_by_inst: Vec<Option<u32>> = vec![None; n_insts];
        let mut method_owner: Vec<SingletonOwner<(u32, bool)>> =
            vec![SingletonOwner::Unset; n_funcs];
        let mut method_syms_of: Vec<Vec<Sym>> = vec![Vec::new(); n_funcs];
        let mut ctor_owner: Vec<SingletonOwner<u32>> = vec![SingletonOwner::Unset; n_funcs];
        let mut inst_or_ctor_classes_of: Vec<Vec<u32>> = vec![Vec::new(); n_funcs];
        let mut all_owner_classes_of: Vec<Vec<u32>> = vec![Vec::new(); n_funcs];
        let mut static_owner_classes_of: Vec<Vec<u32>> = vec![Vec::new(); n_funcs];
        let mut obj_lits: BTreeMap<InstId, ClosedObjLitInfo> = BTreeMap::new();
        let mut lex_stores: BTreeMap<(u32, u16), Vec<(FuncId, ValueId)>> = BTreeMap::new();
        let mut lex_explicit_readers: HashMap<(InstId, u16), Vec<(FuncId, ValueId)>> =
            HashMap::new();
        let mut lex_readers_by_eid: HashMap<(u32, u16), Vec<FuncId>> = HashMap::new();
        let mut unsealed_lex_env_sites: HashSet<InstId> = HashSet::new();
        let mut unmapped_lex_put_classes: HashSet<ClassId> = HashSet::new();
        let mut mod_slot_keys: BTreeSet<ModuleSlotRef> = BTreeSet::new();
        let mut global_written_syms: HashSet<Sym> = HashSet::new();
        for (fi, fd) in module.functions.iter().enumerate() {
            let fid = FuncId::new(fi as u32);
            if Some(fid) == harness_fid || fd.blocks.is_empty() {
                continue;
            }
            let global_obj_carriers = collect_func_global_obj_carriers(module, fd);
            if !global_obj_carriers.is_empty() {
                has_dyn_global_store |=
                    scan_func_global_obj_carrier_writes(module, fd, &global_obj_carriers, |sym| {
                        global_written_syms.insert(sym);
                    });
            }
        }
        let open_callable_written_base: HashSet<Sym> = HashSet::new();
        let mut all_named_stores: Vec<(FuncId, ValueId, Sym, ValueId)> = Vec::new();
        let mut func_own_prop_names: HashSet<(FuncId, Sym)> = HashSet::new();
        let mut proto_loads_cand: Vec<(FuncId, InstId, ValueId, ValueId)> = Vec::new();
        let mut member_attach_cands: Vec<MemberAttachCand> = Vec::new();
        let mut accessor_attach_cands: Vec<AccessorAttachCand> = Vec::new();
        let mut attached_accessor_funcs: Vec<FuncId> = Vec::new();
        let mut func_sync_returns: Vec<Vec<ValueId>> = vec![Vec::new(); n_funcs];
        let mut func_is_async_or_gen = vec![false; n_funcs];
        let mut func_has_variadic = vec![false; n_funcs];
        let mut apply_calls: Vec<ApplyCallSite> = Vec::new();
        let mut has_dyn_delete = false;
        let mut deleted_prop_syms: HashSet<Sym> = HashSet::new();

        // Index ONLY empty `AllocObject` literals inside `LifecycleHarness` that are used
        // exclusively as `args[1]` (`params`) of `CallKind::New` (`new View(undefined, {})`),
        // never host `Want` / `lifecycle componentContext` placeholders passed to `onCreate` or `.context`.
        if let Some(hfid) = harness_fid
            && let Some(hfd) = module.func(hfid)
        {
            let mut cand_empty_allocs: HashMap<ValueId, InstId> = HashMap::new();
            let mut has_any_use: HashSet<InstId> = HashSet::new();
            let mut invalid_allocs: HashSet<InstId> = HashSet::new();
            for &b in &hfd.blocks {
                let Some(bb) = module.block(b) else { continue };
                for &iid in &bb.insts {
                    let Some(inst) = module.inst(iid) else {
                        continue;
                    };
                    if let Op::StoreOwnPropName { name, .. } = &inst.op {
                        func_own_prop_names.insert((hfid, *name));
                    }
                    if let Op::AllocObject { shape } = &inst.op
                        && let Some(res) = inst.result
                        && matches!(
                            module.consts.get(*shape),
                            Some(ConstView::ObjectLiteral([]))
                        )
                    {
                        cand_empty_allocs.insert(res, iid);
                    }
                }
            }
            for &b in &hfd.blocks {
                let Some(bb) = module.block(b) else { continue };
                for &iid in &bb.insts {
                    let Some(inst) = module.inst(iid) else {
                        continue;
                    };
                    if let Op::Mov { src } = &inst.op {
                        let ps = peel_movs(module, *src);
                        if let Some(&alloc_iid) = cand_empty_allocs.get(&ps)
                            && let Some(r) = inst.result
                        {
                            cand_empty_allocs.insert(r, alloc_iid);
                        }
                        continue;
                    }
                    inst.op.for_each_operand(|ov| {
                        let pov = peel_movs(module, ov);
                        let Some(&alloc_iid) = cand_empty_allocs.get(&pov) else {
                            return;
                        };
                        has_any_use.insert(alloc_iid);
                        let ok = match &inst.op {
                            Op::Call {
                                callee,
                                this,
                                args,
                                kind: CallKind::New,
                            } => {
                                peel_movs(module, *callee) != pov
                                    && this.is_none_or(|t| peel_movs(module, t) != pov)
                                    && args
                                        .iter()
                                        .enumerate()
                                        .all(|(ai, &av)| peel_movs(module, av) != pov || ai == 1)
                            }
                            _ => false,
                        };
                        if !ok {
                            invalid_allocs.insert(alloc_iid);
                        }
                    });
                }
            }
            for &alloc_iid in &has_any_use {
                if !invalid_allocs.contains(&alloc_iid) {
                    obj_lits.insert(
                        alloc_iid,
                        ClosedObjLitInfo {
                            sealed: true,
                            ..ClosedObjLitInfo::default()
                        },
                    );
                }
            }
        }

        for (fi, fd) in module.functions.iter().enumerate() {
            let fid = FuncId::new(fi as u32);
            if Some(fid) == harness_fid || fd.blocks.is_empty() {
                continue;
            }
            if matches!(
                fd.kind,
                FunctionKind::Async
                    | FunctionKind::AsyncArrow
                    | FunctionKind::Generator
                    | FunctionKind::AsyncGenerator
            ) {
                func_is_async_or_gen[fi] = true;
            }
            for &b in &fd.blocks {
                let Some(bb) = module.block(b) else { continue };
                for &iid in &bb.insts {
                    let Some(inst) = module.inst(iid) else {
                        continue;
                    };
                    match &inst.op {
                        Op::AsyncFunctionEnter
                        | Op::CreateGenerator { .. }
                        | Op::CreateAsyncGenerator { .. } => {
                            func_is_async_or_gen[fi] = true;
                        }
                        Op::GetUnmappedArgs | Op::CopyRestArgs { .. } => {
                            func_has_variadic[fi] = true;
                        }
                        Op::DefineClass(cls) | Op::DefineSendableClass(cls) => {
                            let cidx = classes.len() as u32;
                            if let Some(slot) = class_by_inst.get_mut(iid.index()) {
                                *slot = Some(cidx);
                            }
                            if let Some(cslot) = ctor_owner.get_mut(cls.ctor.index()) {
                                cslot.record(cidx);
                            }
                            if let Some(ic) = inst_or_ctor_classes_of.get_mut(cls.ctor.index()) {
                                push_unique_u32(ic, cidx);
                            }
                            if let Some(ac) = all_owner_classes_of.get_mut(cls.ctor.index()) {
                                push_unique_u32(ac, cidx);
                            }
                            let mut static_methods = BTreeMap::new();
                            let mut instance_methods = BTreeMap::new();
                            let mut static_getters = BTreeMap::new();
                            let mut instance_getters = BTreeMap::new();
                            let mut static_accessors = HashSet::new();
                            let mut instance_accessors = HashSet::new();
                            let mut ambiguous_static = HashSet::new();
                            let mut ambiguous_instance = HashSet::new();
                            let mut has_opaque_static_key = false;
                            let mut has_opaque_instance_key = false;

                            inst.op.for_each_class_member(module, |m| match m.value {
                                ClassMemberValue::Method {
                                    func: mfid,
                                    kind: mkind,
                                    ..
                                } => {
                                    if let Some(mslot) = method_owner.get_mut(mfid.index()) {
                                        mslot.record((cidx, m.is_static));
                                    }
                                    if let Some(ac) = all_owner_classes_of.get_mut(mfid.index()) {
                                        push_unique_u32(ac, cidx);
                                    }
                                    if m.is_static {
                                        if let Some(sc) =
                                            static_owner_classes_of.get_mut(mfid.index())
                                        {
                                            push_unique_u32(sc, cidx);
                                        }
                                    } else if let Some(ic) =
                                        inst_or_ctor_classes_of.get_mut(mfid.index())
                                    {
                                        push_unique_u32(ic, cidx);
                                    }
                                    if matches!(mkind, FunctionKind::Getter | FunctionKind::Setter)
                                    {
                                        attached_accessor_funcs.push(mfid);
                                    }
                                    match resolve_const_prop_key(module, m.key) {
                                        ConstPropKey::Sym(name_sym) => {
                                            if let Some(sslot) =
                                                method_syms_of.get_mut(mfid.index())
                                            {
                                                push_unique_sym(sslot, name_sym);
                                            }
                                            match mkind {
                                                FunctionKind::Getter => {
                                                    if m.is_static {
                                                        static_accessors.insert(name_sym);
                                                        if static_methods.contains_key(&name_sym) {
                                                            ambiguous_static.insert(name_sym);
                                                        }
                                                        if let Some(prev) =
                                                            static_getters.insert(name_sym, mfid)
                                                            && prev != mfid
                                                        {
                                                            ambiguous_static.insert(name_sym);
                                                        }
                                                    } else {
                                                        instance_accessors.insert(name_sym);
                                                        if instance_methods.contains_key(&name_sym)
                                                        {
                                                            ambiguous_instance.insert(name_sym);
                                                        }
                                                        if let Some(prev) =
                                                            instance_getters.insert(name_sym, mfid)
                                                            && prev != mfid
                                                        {
                                                            ambiguous_instance.insert(name_sym);
                                                        }
                                                    }
                                                }
                                                FunctionKind::Setter => {
                                                    if m.is_static {
                                                        static_accessors.insert(name_sym);
                                                        if static_methods.contains_key(&name_sym) {
                                                            ambiguous_static.insert(name_sym);
                                                        }
                                                    } else {
                                                        instance_accessors.insert(name_sym);
                                                        if instance_methods.contains_key(&name_sym)
                                                        {
                                                            ambiguous_instance.insert(name_sym);
                                                        }
                                                    }
                                                }
                                                _ => {
                                                    if m.is_static {
                                                        if static_accessors.contains(&name_sym) {
                                                            ambiguous_static.insert(name_sym);
                                                        }
                                                        if let Some(prev) =
                                                            static_methods.insert(name_sym, mfid)
                                                            && prev != mfid
                                                        {
                                                            ambiguous_static.insert(name_sym);
                                                        }
                                                    } else {
                                                        if instance_accessors.contains(&name_sym) {
                                                            ambiguous_instance.insert(name_sym);
                                                        }
                                                        if let Some(prev) =
                                                            instance_methods.insert(name_sym, mfid)
                                                            && prev != mfid
                                                        {
                                                            ambiguous_instance.insert(name_sym);
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                        ConstPropKey::UninternedScalar => {}
                                        ConstPropKey::Opaque => {
                                            if m.is_static {
                                                has_opaque_static_key = true;
                                            } else {
                                                has_opaque_instance_key = true;
                                            }
                                        }
                                    }
                                }
                                ClassMemberValue::Value(val_cid) => {
                                    let is_accessor_placeholder = matches!(
                                        module.consts.get(val_cid),
                                        Some(ConstView::AccessorPlaceholder)
                                    );
                                    match resolve_const_prop_key(module, m.key) {
                                        ConstPropKey::Sym(name_sym) => {
                                            if is_accessor_placeholder {
                                                if m.is_static {
                                                    static_accessors.insert(name_sym);
                                                    if static_methods.contains_key(&name_sym) {
                                                        ambiguous_static.insert(name_sym);
                                                    }
                                                } else {
                                                    instance_accessors.insert(name_sym);
                                                    if instance_methods.contains_key(&name_sym) {
                                                        ambiguous_instance.insert(name_sym);
                                                    }
                                                }
                                            } else if m.is_static {
                                                ambiguous_static.insert(name_sym);
                                            } else {
                                                ambiguous_instance.insert(name_sym);
                                            }
                                        }
                                        ConstPropKey::UninternedScalar => {}
                                        ConstPropKey::Opaque => {
                                            if m.is_static {
                                                has_opaque_static_key = true;
                                            } else {
                                                has_opaque_instance_key = true;
                                            }
                                        }
                                    }
                                }
                            });

                            let heritage_opt =
                                cls.heritage.filter(|&hv| !is_nullish_const_val(module, hv));
                            classes.push(ClosedClassInfo {
                                def_inst: iid,
                                ctor: cls.ctor,
                                enclosing_func: fid,
                                heritage: heritage_opt,
                                static_methods,
                                instance_methods,
                                static_getters,
                                instance_getters,
                                static_accessors,
                                instance_accessors,
                                ambiguous_static,
                                ambiguous_instance,
                                has_opaque_static_key,
                                has_opaque_instance_key,
                                ctor_self_well_behaved: false,
                                ctor_chain_well_behaved: false,
                                ctor_unconditionally_calls_super: false,
                                ctor_clean_this_all_insts: false,
                                ctor_defined_own_props: HashSet::new(),
                                ctor_assigned_props: HashSet::new(),
                                super_ref: if heritage_opt.is_none() {
                                    ClosedSuperRef::Root
                                } else {
                                    ClosedSuperRef::Unresolved
                                },
                                sub_classes: Vec::new(),
                                heritage_carrier_classes: Vec::new(),
                                class_obj_sealed: true,
                                all_subclasses_sealed: false,
                                class_inst_sealed: true,
                            });
                        }
                        Op::AllocObject { shape } => {
                            let mut lit = ClosedObjLitInfo {
                                sealed: true,
                                ..ClosedObjLitInfo::default()
                            };
                            if let Some(ConstView::ObjectLiteral(entries)) =
                                module.consts.get(*shape)
                            {
                                for entry in entries {
                                    match resolve_const_prop_key(module, entry.key) {
                                        ConstPropKey::Sym(ksym) => {
                                            match module.consts.get(entry.value) {
                                                Some(ConstView::MethodRef {
                                                    func: mfid,
                                                    kind: lit_kind,
                                                }) if !matches!(
                                                    lit_kind,
                                                    LitMethodKind::Getter | LitMethodKind::Setter
                                                ) =>
                                                {
                                                    lit.methods.entry(ksym).or_default().push(mfid);
                                                }
                                                _ => {
                                                    lit.invalid_props.insert(ksym);
                                                }
                                            }
                                        }
                                        ConstPropKey::UninternedScalar => {}
                                        ConstPropKey::Opaque => {
                                            lit.sealed = false;
                                        }
                                    }
                                }
                            }
                            obj_lits.insert(iid, lit);
                        }
                        Op::LoadProp { object, name }
                            if module.sym.resolve(*name) == Some("prototype") =>
                        {
                            if let Some(pres) = inst.result {
                                proto_loads_cand.push((fid, iid, *object, pres));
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
                            if matches!(inst.op, Op::StoreOwnPropName { .. }) {
                                func_own_prop_names.insert((fid, *name));
                            }
                            member_attach_cands.push((iid, fid, *object, *name, *value, false));
                            let po = peel_movs(module, *object);
                            if let Some(ValueDef::Inst(oiid)) = module.value(po).map(|v| v.def) {
                                if matches!(
                                    module.inst(oiid).map(|i| &i.op),
                                    Some(Op::LoadGlobalObject)
                                ) {
                                    global_written_syms.insert(*name);
                                }
                                if let Some(lit) = obj_lits.get_mut(&oiid) {
                                    lit.stores.entry(*name).or_default().push((fid, *value));
                                }
                            }
                        }
                        Op::DefineMethod {
                            object, name, func, ..
                        } => {
                            member_attach_cands.push((iid, fid, *object, *name, *func, true));
                            let po = peel_movs(module, *object);
                            if let Some(ValueDef::Inst(oiid)) = module.value(po).map(|v| v.def) {
                                if matches!(
                                    module.inst(oiid).map(|i| &i.op),
                                    Some(Op::LoadGlobalObject)
                                ) {
                                    global_written_syms.insert(*name);
                                }
                                if let Some(lit) = obj_lits.get_mut(&oiid) {
                                    lit.stores.entry(*name).or_default().push((fid, *func));
                                }
                            }
                        }
                        Op::DefineGetterSetterByValue {
                            obj,
                            key,
                            getter,
                            setter,
                            set_name,
                        } => {
                            accessor_attach_cands
                                .push((iid, fid, *obj, *key, *getter, *setter, *set_name));
                        }
                        Op::StoreSuper {
                            key: SuperKey::Name(name),
                            this_value,
                            value,
                        } => {
                            all_named_stores.push((fid, *this_value, *name, *value));
                        }
                        Op::StorePropDyn { object, key, value }
                        | Op::StoreOwnPropDyn {
                            object, key, value, ..
                        } => {
                            if let FieldKey::Named(name) = classify_dyn_prop_key(module, *key) {
                                all_named_stores.push((fid, *object, name, *value));
                            }
                        }
                        Op::Call {
                            kind: CallKind::Direct | CallKind::Dynamic,
                            ..
                        } if reactive
                            .view_param_sync_call(iid)
                            .is_some_and(|psc| psc.prop.is_some()) =>
                        {
                            if let Some(psc) = reactive.view_param_sync_call(iid)
                                && let Some(prop) = psc.prop
                            {
                                all_named_stores.push((fid, psc.recv, prop, psc.value));
                            }
                        }
                        Op::PutLexVar {
                            slot, value, kind, ..
                        } if *kind != LexEnvKind::Patch => {
                            let eids = static_lex_env.env_ids_at(iid);
                            if eids.is_empty() {
                                unmapped_lex_put_classes.insert(fd.class_id);
                            } else {
                                for &eid in eids {
                                    lex_stores
                                        .entry((eid, *slot))
                                        .or_default()
                                        .push((fid, *value));
                                }
                            }
                        }
                        Op::GetLexVar { slot, kind, .. } if *kind != LexEnvKind::Patch => {
                            let eids = static_lex_env.env_ids_at(iid);
                            if eids.is_empty() {
                                for &ub in &fd.blocks {
                                    if let Some(ubb) = module.block(ub) {
                                        for &ui in &ubb.insts {
                                            if matches!(
                                                module.inst(ui).map(|ins| &ins.op),
                                                Some(
                                                    Op::NewLexEnv { .. }
                                                        | Op::NewLexEnvWithName { .. }
                                                )
                                            ) {
                                                unsealed_lex_env_sites.insert(ui);
                                            }
                                        }
                                    }
                                }
                            } else if let Some(res_v) = inst.result {
                                for &eid in eids {
                                    let rlist = lex_readers_by_eid.entry((eid, *slot)).or_default();
                                    if !rlist.contains(&fid) {
                                        rlist.push(fid);
                                    }
                                }
                                for &es in static_lex_env.explicit_sites_at(iid) {
                                    lex_explicit_readers
                                        .entry((es, *slot))
                                        .or_default()
                                        .push((fid, res_v));
                                }
                            }
                        }
                        Op::StoreModuleVar { index, .. } => {
                            mod_slot_keys.insert(ModuleSlotRef {
                                class_id: fd.class_id,
                                slot: *index,
                            });
                        }
                        Op::StoreGlobal { name, .. }
                        | Op::StoreGlobalRecord { name, .. }
                        | Op::TryStoreGlobal { name, .. } => {
                            global_written_syms.insert(*name);
                        }
                        Op::Call {
                            callee,
                            this,
                            kind: CallKind::Apply,
                            ..
                        } => {
                            apply_calls.push(ApplyCallSite {
                                call_iid: iid,
                                caller: fid,
                                callee: *callee,
                                this: *this,
                            });
                        }
                        Op::DeleteProp { key, .. } => match classify_dyn_prop_key(module, *key) {
                            FieldKey::Named(sym) => {
                                deleted_prop_syms.insert(sym);
                            }
                            _ => {
                                has_dyn_delete = true;
                            }
                        },
                        Op::Return { value: Some(rv) } => {
                            func_sync_returns[fi].push(*rv);
                        }
                        _ => {}
                    }
                }
            }
        }

        let mut has_any_opaque_or_dyn_accessor = reactive.global_opaque_inst_members
            || !reactive.opaque_inst_member_classes.is_empty()
            || reactive.has_escaped_unknown_proto_opaque()
            || classes.iter().any(|c| c.has_opaque_instance_key);
        let mut possible_internal_setter_props: HashSet<Sym> = HashSet::new();
        for c in &classes {
            possible_internal_setter_props.extend(c.instance_accessors.iter().copied());
            possible_internal_setter_props.extend(c.ambiguous_instance.iter().copied());
        }
        for &(_iid, _sfid, _sobj, sname, sval, _is_def_method) in &member_attach_cands {
            if let Some(mfid) = erek_ir::query::peel_closure_func(module, sval)
                && matches!(
                    module.func(mfid).map(|f| f.kind),
                    Some(FunctionKind::Getter | FunctionKind::Setter)
                )
            {
                possible_internal_setter_props.insert(sname);
            }
        }
        for &(_iid, _afid, _aobj, akey, _agetter, _asetter, _aset_name) in &accessor_attach_cands {
            match classify_dyn_prop_key(module, akey) {
                FieldKey::Named(sym) => {
                    possible_internal_setter_props.insert(sym);
                }
                _ => {
                    has_any_opaque_or_dyn_accessor = true;
                }
            }
        }

        // Evaluate `ctor_self_well_behaved` and initial external-base `super_ref`
        // (treating dynamic global writes conservatively via `has_dyn_global_store`).
        for cls in &mut classes {
            let ctor_this = this_param_of.get(cls.ctor.index()).copied().flatten();
            let wb = module.func(cls.ctor).is_some_and(|cfd| {
                if cfd.is_external || cfd.blocks.is_empty() {
                    return false;
                }
                let mut self_vals: HashSet<ValueId> = HashSet::new();
                if let Some(ct) = ctor_this {
                    self_vals.insert(ct);
                }
                for &cb in &cfd.blocks {
                    let Some(cbb) = module.block(cb) else {
                        continue;
                    };
                    for &ci in &cbb.insts {
                        if let Some(cinst) = module.inst(ci)
                            && let Some(cres) = cinst.result
                            && matches!(
                                cinst.op,
                                Op::Call {
                                    kind: CallKind::Super
                                        | CallKind::SuperForwardAllArgs
                                        | CallKind::SuperSpread,
                                    ..
                                }
                            )
                        {
                            self_vals.insert(cres);
                        }
                    }
                }
                let mut ch = true;
                while ch {
                    ch = false;
                    for &cb in &cfd.blocks {
                        let Some(cbb) = module.block(cb) else {
                            continue;
                        };
                        for &ci in &cbb.insts {
                            let Some(cinst) = module.inst(ci) else {
                                continue;
                            };
                            let Some(cres) = cinst.result else {
                                continue;
                            };
                            if self_vals.contains(&cres) {
                                continue;
                            }
                            let is_self = match &cinst.op {
                                Op::Mov { src } => {
                                    self_vals.contains(src) || is_nullish_const_val(module, *src)
                                }
                                Op::Phi { entries } => {
                                    !entries.is_empty()
                                        && entries.iter().all(|entry| {
                                            self_vals.contains(&entry.value)
                                                || is_nullish_const_val(module, entry.value)
                                        })
                                }
                                Op::GetLexVar { slot, kind, .. }
                                    if *kind != LexEnvKind::Patch
                                        && !unmapped_lex_put_classes.contains(&cfd.class_id) =>
                                {
                                    let eids = static_lex_env.env_ids_at(ci);
                                    !eids.is_empty()
                                        && eids.iter().all(|&eid| {
                                            lex_stores.get(&(eid, *slot)).is_some_and(|st| {
                                                !st.is_empty()
                                                    && st.iter().all(|&(sfid, sv)| {
                                                        sfid == cls.ctor
                                                            && (self_vals.contains(&sv)
                                                                || is_nullish_const_val(module, sv))
                                                    })
                                            })
                                        })
                                }
                                _ => false,
                            };
                            if is_self {
                                ch |= self_vals.insert(cres);
                            }
                        }
                    }
                }
                cfd.blocks.iter().all(|&cb| {
                    module.block(cb).is_none_or(|cbb| {
                        cbb.insts
                            .iter()
                            .all(|&ci| match module.inst(ci).map(|ins| &ins.op) {
                                Some(Op::Return { value: Some(rv) }) => {
                                    let prv = peel_movs(module, *rv);
                                    self_vals.contains(rv)
                                        || self_vals.contains(&prv)
                                        || is_nullish_const_val(module, prv)
                                }
                                _ => true,
                            })
                    })
                })
            });
            if reactive.is_direct_sdk_view_class(cls.def_inst) {
                cls.super_ref = ClosedSuperRef::KnownSdkBase(SdkBaseKind::ReactiveView);
            } else if reactive.is_direct_sdk_lifecycle_class(cls.def_inst) {
                cls.super_ref = ClosedSuperRef::KnownSdkBase(SdkBaseKind::HostLifecycle);
            } else if !has_dyn_global_store
                && cls.heritage.is_some_and(|hv| {
                    is_clean_external_base_val(
                        module,
                        links,
                        &global_written_syms,
                        cls.enclosing_func,
                        hv,
                    )
                })
            {
                cls.super_ref = ClosedSuperRef::ExternalBase;
            }
            if wb && let Some(cfd) = module.func(cls.ctor) {
                let guarantees = compute_ctor_own_prop_guarantees(
                    module,
                    cls.def_inst,
                    cls.ctor,
                    ctor_this,
                    cfd,
                    &cls.instance_getters,
                    &cls.instance_accessors,
                    &possible_internal_setter_props,
                    has_any_opaque_or_dyn_accessor,
                    reactive,
                    static_lex_env,
                    &lex_stores,
                    &lex_explicit_readers,
                    &lex_readers_by_eid,
                    &unsealed_lex_env_sites,
                    &unmapped_lex_put_classes,
                    has_dyn_delete,
                    &deleted_prop_syms,
                );
                cls.ctor_unconditionally_calls_super = guarantees.unconditionally_calls_super;
                cls.ctor_clean_this_all_insts = guarantees.clean_this_all_insts;
                cls.ctor_defined_own_props = guarantees.defined_own_props;
                cls.ctor_assigned_props = guarantees.assigned_props;
            }
            cls.ctor_self_well_behaved = wb;
            cls.ctor_chain_well_behaved = wb
                && matches!(
                    cls.super_ref,
                    ClosedSuperRef::Root
                        | ClosedSuperRef::KnownSdkBase(_)
                        | ClosedSuperRef::ExternalBase
                );
        }

        let mut func_ret_nullish_only = vec![false; n_funcs];
        for (fi, fd) in module.functions.iter().enumerate() {
            let fid = FuncId::new(fi as u32);
            if Some(fid) != harness_fid
                && !fd.is_external
                && !fd.blocks.is_empty()
                && !func_is_async_or_gen[fi]
                && func_sync_returns[fi]
                    .iter()
                    .all(|&rv| is_nullish_const_val(module, rv))
            {
                func_ret_nullish_only[fi] = true;
            }
        }

        seal_carriers_and_instances(
            module,
            uses,
            links,
            static_lex_env,
            coroutines,
            reactive,
            callgraph,
            oracle,
            harness_fid,
            has_dyn_global_store,
            solver_budget,
            func_entry_inst,
            this_param_of,
            classes,
            class_by_inst,
            method_owner,
            method_syms_of,
            ctor_owner,
            inst_or_ctor_classes_of,
            all_owner_classes_of,
            static_owner_classes_of,
            obj_lits,
            lex_stores,
            lex_explicit_readers,
            unsealed_lex_env_sites,
            unmapped_lex_put_classes,
            mod_slot_keys,
            global_written_syms,
            open_callable_written_base,
            all_named_stores,
            func_own_prop_names,
            proto_loads_cand,
            member_attach_cands,
            accessor_attach_cands,
            attached_accessor_funcs,
            func_sync_returns,
            func_ret_nullish_only,
            func_is_async_or_gen,
            func_has_variadic,
            apply_calls,
        )
    }
}
