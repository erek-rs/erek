//! Interprocedural parameter escape / return-passthrough summaries and
//! tainted-callee propagation from `pta_unmodeled_unsealed_ctors` property reads.

use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};

use erek_ir::op::SuperKey;
use erek_ir::{
    CallKind, ClassId, ConstView, FuncId, InstId, LexEnvKind, Module, Op, Sym, ValueDef, ValueId,
};

use super::ClosedDispatchOracle;
use super::eval::{
    callee_prop_load, collect_func_global_obj_carriers, edge_is_pruned_exceptional,
    is_object_or_reflect_global, may_be_null_val, peel_closure_func_val,
};
use super::reactive_sealing::{
    CallerUsesMap, build_func_uses_map, certify_fresh_array_result_if_unshadowed,
    func_escaped_as_val_for_ret, is_clean_plain_container_val, is_non_mutating_clean_builtin_call,
    is_non_mutating_reactive_call, is_reflective_mut_call,
    is_unshadowed_fresh_array_builtin_prop_load, is_unshadowed_fresh_array_method_call,
    may_reach_unclean_fresh_alloc_val,
};
use crate::callgraph::CallGraph;
use crate::callgraph::reactive::ReactiveModelIndex;
use crate::dataflow::FuncBitSet;
use crate::dataflow::callable::{
    ParamBinding, classify_dyn_prop_key, definitely_not_callable, param_binding,
};
use crate::dataflow::heap::{FieldKey, peel_movs};
use crate::dataflow::ifds::CallGraphOracle;
use crate::dataflow::lex_env::StaticLexEnvIndex;
use crate::module_link::{ModuleLinkTable, ModuleSlotRef};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ParamRole {
    Direct,
    Container,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum CallArgPos {
    This,
    Arg(usize),
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct ParamSlotSummary {
    pub(super) escapes_to_mut: bool,
    pub(super) escapes_via_pta_unmodeled: bool,
    pub(super) returns_direct: bool,
    pub(super) returns_container: bool,
}

impl ParamSlotSummary {
    #[inline]
    pub(super) fn union_with(&mut self, other: Self) -> bool {
        let before = *self;
        self.escapes_to_mut |= other.escapes_to_mut;
        self.escapes_via_pta_unmodeled |= other.escapes_via_pta_unmodeled;
        self.returns_direct |= other.returns_direct;
        self.returns_container |= other.returns_container;
        *self != before
    }
}

struct FuncSlotLayout {
    binding: ParamBinding,
    /// Number of declared formal user parameters (`0` under `OverApproxAll`).
    num_formals: usize,
    /// Total summary slots for this function:
    /// - `Precise`: `1 (this) + num_formals + (1 if !rest_insts.is_empty() || !super_fwd_insts.is_empty() else 0)`
    ///   (allocating a variadic slot whenever explicit rest instructions or `CallKind::SuperForwardAllArgs` are present)
    /// - `OverApproxAll`: `2` (`0` = `this`, `1` = any positional/variadic arg), or `0` when completely parameterless
    num_slots: usize,
    has_variadic_slot: bool,
    /// `(result_val, start_formal_index)` for `GetUnmappedArgs` / `CopyRestArgs`.
    rest_insts: Vec<(ValueId, usize)>,
    /// `CallKind::SuperForwardAllArgs` call instructions inside this function.
    super_fwd_insts: Vec<InstId>,
}

pub(super) struct ParamFlowBuildEnv<'a> {
    pub(super) module: &'a Module,
    pub(super) links: &'a ModuleLinkTable,
    pub(super) static_lex_env: &'a StaticLexEnvIndex,
    pub(super) unsealed_lex_env_sites: &'a HashSet<InstId>,
    pub(super) reactive: &'a ReactiveModelIndex,
    pub(super) callgraph: &'a CallGraph,
    pub(super) harness_fid: Option<FuncId>,
    pub(super) global_written_syms: &'a HashSet<Sym>,
    pub(super) shadowed_clean_builtin_props: &'a HashSet<Sym>,
    pub(super) mutator_prop_syms: &'a HashSet<Sym>,
    pub(super) method_by_sym: &'a std::collections::HashMap<Sym, Vec<FuncId>>,
    pub(super) effective_dyn_global_or_proto_mut: bool,
    pub(super) may_have_open_inherited_setter: bool,
    pub(super) has_pta_unmodeled_proto_or_global_mut: bool,
    pub(super) has_pta_unmodeled_hazard: bool,
    pub(super) inst_mutator_funcs: &'a FuncBitSet,
    pub(super) func_writes_shared_nonprim: &'a [bool],
    pub(super) func_has_pta_unmodeled_mut: &'a FuncBitSet,
}

pub(super) struct FuncParamFlowSummaries {
    layouts: Vec<FuncSlotLayout>,
    /// Per-function `[slot * 2 + role_idx]` table (`role_idx`: `0` = `Direct`, `1` = `Container`).
    slots: Vec<Vec<ParamSlotSummary>>,
    has_pta_unmodeled_hazard: bool,
    unconverged_top: bool,
    unmodeled_lex_direct: HashSet<(u32, u16)>,
    unmodeled_lex_cont: HashSet<(u32, u16)>,
    unmodeled_unmapped_lex_direct: HashSet<(ClassId, u16)>,
    unmodeled_unmapped_lex_cont: HashSet<(ClassId, u16)>,
    unmodeled_mod_direct: HashSet<ModuleSlotRef>,
    unmodeled_mod_cont: HashSet<ModuleSlotRef>,
    namespace_imported_classes: HashSet<ClassId>,
}

impl FuncParamFlowSummaries {
    #[cfg(test)]
    pub(super) fn empty(n_funcs: usize) -> Self {
        let mut layouts = Vec::with_capacity(n_funcs);
        for _ in 0..n_funcs {
            layouts.push(FuncSlotLayout {
                binding: ParamBinding::Precise {
                    this_slot: None,
                    formal_base: 0,
                },
                num_formals: 0,
                num_slots: 0,
                has_variadic_slot: false,
                rest_insts: Vec::new(),
                super_fwd_insts: Vec::new(),
            });
        }
        Self {
            layouts,
            slots: vec![Vec::new(); n_funcs],
            has_pta_unmodeled_hazard: false,
            unconverged_top: false,
            unmodeled_lex_direct: HashSet::new(),
            unmodeled_lex_cont: HashSet::new(),
            unmodeled_unmapped_lex_direct: HashSet::new(),
            unmodeled_unmapped_lex_cont: HashSet::new(),
            unmodeled_mod_direct: HashSet::new(),
            unmodeled_mod_cont: HashSet::new(),
            namespace_imported_classes: HashSet::new(),
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "queries direct and container lexical slot unmodeled-escape summaries without intermediate tuple packing"
    )]
    pub(super) fn put_lex_escapes_unmodeled(
        &self,
        static_lex_env: &StaticLexEnvIndex,
        unsealed_lex_env_sites: &HashSet<InstId>,
        class_id: ClassId,
        put_iid: InstId,
        slot: u16,
        kind: LexEnvKind,
        is_direct: bool,
        is_cont: bool,
    ) -> bool {
        if !self.has_pta_unmodeled_hazard || (!is_direct && !is_cont) {
            return false;
        }
        if self.unconverged_top {
            return true;
        }
        if kind == LexEnvKind::Patch {
            return true;
        }
        let eids = static_lex_env.env_ids_at(put_iid);
        if eids.is_empty()
            || static_lex_env
                .explicit_sites_at(put_iid)
                .iter()
                .any(|es| unsealed_lex_env_sites.contains(es))
        {
            return true;
        }
        if is_direct
            && (self
                .unmodeled_unmapped_lex_direct
                .contains(&(class_id, slot))
                || eids
                    .iter()
                    .any(|&eid| self.unmodeled_lex_direct.contains(&(eid, slot))))
        {
            return true;
        }
        if is_cont
            && (self.unmodeled_unmapped_lex_cont.contains(&(class_id, slot))
                || eids
                    .iter()
                    .any(|&eid| self.unmodeled_lex_cont.contains(&(eid, slot))))
        {
            return true;
        }
        false
    }

    pub(super) fn store_mod_escapes_unmodeled(
        &self,
        links: &ModuleLinkTable,
        class_id: ClassId,
        slot: u32,
        is_direct: bool,
        is_cont: bool,
    ) -> bool {
        if !self.has_pta_unmodeled_hazard || (!is_direct && !is_cont) {
            return false;
        }
        if self.unconverged_top {
            return true;
        }
        let sr = ModuleSlotRef { class_id, slot };
        if links.is_module_slot_dynamically_imported(sr)
            || self.namespace_imported_classes.contains(&class_id)
        {
            return true;
        }
        (is_direct && self.unmodeled_mod_direct.contains(&sr))
            || (is_cont && self.unmodeled_mod_cont.contains(&sr))
    }

    pub(super) fn build(env: &ParamFlowBuildEnv<'_>) -> Self {
        let module = env.module;
        let n_funcs = module.functions.len();
        let mut layouts: Vec<FuncSlotLayout> = Vec::with_capacity(n_funcs);
        let mut slots: Vec<Vec<ParamSlotSummary>> = Vec::with_capacity(n_funcs);
        let mut uses_by_func: Vec<Option<CallerUsesMap>> = vec![None; n_funcs];

        for (fi, fd) in module.functions.iter().enumerate() {
            let fid = FuncId::new(fi as u32);
            if Some(fid) == env.harness_fid || fd.is_bodyless() || fd.blocks.is_empty() {
                layouts.push(FuncSlotLayout {
                    binding: ParamBinding::Precise {
                        this_slot: None,
                        formal_base: 0,
                    },
                    num_formals: 0,
                    num_slots: 0,
                    has_variadic_slot: false,
                    rest_insts: Vec::new(),
                    super_fwd_insts: Vec::new(),
                });
                slots.push(Vec::new());
                continue;
            }
            let mut rest_insts: Vec<(ValueId, usize)> = Vec::new();
            let mut super_fwd_insts: Vec<InstId> = Vec::new();
            for &b in &fd.blocks {
                let Some(bb) = module.block(b) else {
                    continue;
                };
                for &iid in &bb.insts {
                    let Some(inst) = module.inst(iid) else {
                        continue;
                    };
                    if matches!(
                        inst.op,
                        Op::Call {
                            kind: CallKind::SuperForwardAllArgs,
                            ..
                        }
                    ) {
                        super_fwd_insts.push(iid);
                    }
                    let Some(res) = inst.result else {
                        continue;
                    };
                    match &inst.op {
                        Op::GetUnmappedArgs => rest_insts.push((res, 0)),
                        Op::CopyRestArgs { start_index } => {
                            rest_insts.push((res, *start_index as usize));
                        }
                        _ => {}
                    }
                }
            }
            let binding = param_binding(module, fid);
            let (num_formals, has_variadic_slot, num_slots) = match binding {
                ParamBinding::Precise { formal_base, .. } => {
                    let nf = fd.params.len().saturating_sub(formal_base);
                    let hv = !rest_insts.is_empty() || !super_fwd_insts.is_empty();
                    let ns = 1 + nf + usize::from(hv);
                    (nf, hv, ns)
                }
                ParamBinding::OverApproxAll => {
                    let ns = if fd.params.is_empty()
                        && rest_insts.is_empty()
                        && super_fwd_insts.is_empty()
                    {
                        0
                    } else {
                        2
                    };
                    (0, ns > 0, ns)
                }
            };
            if num_slots > 0 {
                uses_by_func[fi] = Some(build_func_uses_map(module, fd));
            }
            layouts.push(FuncSlotLayout {
                binding,
                num_formals,
                num_slots,
                has_variadic_slot,
                rest_insts,
                super_fwd_insts,
            });
            slots.push(vec![ParamSlotSummary::default(); num_slots * 2]);
        }

        let mut lex_readers: Vec<(FuncId, InstId, u16, LexEnvKind, ValueId)> = Vec::new();
        let mut mod_readers: Vec<(FuncId, u32, erek_ir::op::ModuleVarKind, ValueId)> = Vec::new();
        let mut namespace_imported_classes: HashSet<ClassId> = HashSet::new();
        if env.has_pta_unmodeled_hazard {
            let mut ns_work: Vec<ClassId> = Vec::new();
            for (fi, fd) in module.functions.iter().enumerate() {
                let fid = FuncId::new(fi as u32);
                if Some(fid) == env.harness_fid || fd.is_bodyless() || fd.blocks.is_empty() {
                    continue;
                }
                let mut need_uses = false;
                for &b in &fd.blocks {
                    let Some(bb) = module.block(b) else { continue };
                    for &iid in &bb.insts {
                        let Some(inst) = module.inst(iid) else {
                            continue;
                        };
                        match &inst.op {
                            Op::GetLexVar { slot, kind, .. } => {
                                if let Some(r) = inst.result {
                                    lex_readers.push((fid, iid, *slot, *kind, r));
                                    need_uses = true;
                                }
                            }
                            Op::LoadModuleVar { index, kind } => {
                                if let Some(r) = inst.result {
                                    mod_readers.push((fid, *index, *kind, r));
                                    need_uses = true;
                                }
                                if !kind.is_local()
                                    && let Some(t) = env.links.external_load(fd.class_id, *index)
                                {
                                    ns_work.extend(t.namespace_classes.iter().copied());
                                }
                            }
                            Op::GetModuleNamespace { index } => {
                                if let Some(target_cid) =
                                    env.links.namespace_target(fd.class_id, *index)
                                {
                                    ns_work.push(target_cid);
                                }
                            }
                            Op::Call { .. } if inst.result.is_some() => {
                                need_uses = true;
                            }
                            _ => {}
                        }
                    }
                }
                if need_uses && uses_by_func[fi].is_none() {
                    uses_by_func[fi] = Some(build_func_uses_map(module, fd));
                }
            }
            while let Some(ncid) = ns_work.pop() {
                if namespace_imported_classes.insert(ncid)
                    && let Some(sub_map) = env.links.namespace_submodules(ncid)
                {
                    for sub_cids in sub_map.values() {
                        for &scid in sub_cids {
                            if !namespace_imported_classes.contains(&scid) {
                                ns_work.push(scid);
                            }
                        }
                    }
                }
            }
        }

        let mut summary = Self {
            layouts,
            slots,
            has_pta_unmodeled_hazard: env.has_pta_unmodeled_hazard,
            unconverged_top: false,
            unmodeled_lex_direct: HashSet::new(),
            unmodeled_lex_cont: HashSet::new(),
            unmodeled_unmapped_lex_direct: HashSet::new(),
            unmodeled_unmapped_lex_cont: HashSet::new(),
            unmodeled_mod_direct: HashSet::new(),
            unmodeled_mod_cont: HashSet::new(),
            namespace_imported_classes,
        };
        let mut func_ret_reaches_unmod_dir = FuncBitSet::new(n_funcs);
        let mut func_ret_reaches_unmod_cont = FuncBitSet::new(n_funcs);

        let max_rounds = n_funcs.clamp(32, 256);
        let mut converged = false;
        for round in 0..max_rounds {
            let mut changed = false;
            let rev = round % 2 == 1;
            if env.has_pta_unmodeled_hazard {
                for step in 0..n_funcs {
                    let fi = if rev { n_funcs - 1 - step } else { step };
                    let fd = &module.functions[fi];
                    let fid = FuncId::new(fi as u32);
                    if Some(fid) == env.harness_fid
                        || fd.is_bodyless()
                        || fd.blocks.is_empty()
                        || (func_ret_reaches_unmod_dir.get(fi)
                            && func_ret_reaches_unmod_cont.get(fi))
                        || env.reactive.is_route_factory_func(fid)
                    {
                        continue;
                    }
                    let mut reaches_dir = func_ret_reaches_unmod_dir.get(fi);
                    let mut reaches_cont = func_ret_reaches_unmod_cont.get(fi);
                    if func_escaped_as_val_for_ret(module, fid, env.callgraph) {
                        reaches_dir = true;
                        reaches_cont = true;
                    } else {
                        for &ciid in env.callgraph.callers_of(fid) {
                            if !env
                                .callgraph
                                .edge_at(ciid)
                                .is_some_and(|e| e.resolution_complete)
                            {
                                reaches_dir = true;
                                reaches_cont = true;
                                break;
                            }
                            let Some(cf) = env.links.inst_func(module, ciid) else {
                                reaches_dir = true;
                                reaches_cont = true;
                                break;
                            };
                            if env.func_has_pta_unmodeled_mut.get(cf.index()) {
                                reaches_dir = true;
                                reaches_cont = true;
                                break;
                            }
                            if let Some(cres) = module.inst(ciid).and_then(|i| i.result)
                                && let Some(cfd) = module.func(cf)
                                && let Some(cuses) = uses_by_func[cf.index()].as_ref()
                            {
                                if !reaches_dir {
                                    let cs = summary.eval_seeded_values(
                                        env,
                                        cf,
                                        cfd,
                                        cuses,
                                        &[(cres, true, false, false)],
                                        None,
                                    );
                                    if cs.escapes_via_pta_unmodeled
                                        || (cs.returns_direct
                                            && func_ret_reaches_unmod_dir.get(cf.index()))
                                        || (cs.returns_container
                                            && func_ret_reaches_unmod_cont.get(cf.index()))
                                    {
                                        reaches_dir = true;
                                    }
                                }
                                if !reaches_cont {
                                    let cs = summary.eval_seeded_values(
                                        env,
                                        cf,
                                        cfd,
                                        cuses,
                                        &[(cres, false, true, false)],
                                        None,
                                    );
                                    if cs.escapes_via_pta_unmodeled
                                        || (cs.returns_direct
                                            && func_ret_reaches_unmod_dir.get(cf.index()))
                                        || (cs.returns_container
                                            && func_ret_reaches_unmod_cont.get(cf.index()))
                                    {
                                        reaches_cont = true;
                                    }
                                }
                                if reaches_dir && reaches_cont {
                                    break;
                                }
                            }
                        }
                    }
                    if reaches_dir && func_ret_reaches_unmod_dir.set(fi) {
                        changed = true;
                    }
                    if reaches_cont && func_ret_reaches_unmod_cont.set(fi) {
                        changed = true;
                    }
                }
                let n_lex_r = lex_readers.len();
                for step in 0..n_lex_r {
                    let idx = if rev { n_lex_r - 1 - step } else { step };
                    let (rfid, riid, rslot, rkind, res_v) = lex_readers[idx];
                    let rfi = rfid.index();
                    let (Some(rfd), Some(ruses)) = (module.func(rfid), uses_by_func[rfi].as_ref())
                    else {
                        continue;
                    };
                    let eids = env.static_lex_env.env_ids_at(riid);
                    for (is_cont, seed) in [
                        (false, (res_v, true, false, false)),
                        (true, (res_v, false, true, false)),
                    ] {
                        let rs = summary.eval_seeded_values(env, rfid, rfd, ruses, &[seed], None);
                        if rs.escapes_via_pta_unmodeled
                            || (rs.returns_direct && func_ret_reaches_unmod_dir.get(rfi))
                            || (rs.returns_container && func_ret_reaches_unmod_cont.get(rfi))
                        {
                            if rkind == LexEnvKind::Patch || eids.is_empty() {
                                if is_cont {
                                    changed |= summary
                                        .unmodeled_unmapped_lex_cont
                                        .insert((rfd.class_id, rslot));
                                } else {
                                    changed |= summary
                                        .unmodeled_unmapped_lex_direct
                                        .insert((rfd.class_id, rslot));
                                }
                            }
                            for &eid in eids {
                                if is_cont {
                                    changed |= summary.unmodeled_lex_cont.insert((eid, rslot));
                                } else {
                                    changed |= summary.unmodeled_lex_direct.insert((eid, rslot));
                                }
                            }
                        }
                    }
                }
                let n_mod_r = mod_readers.len();
                for step in 0..n_mod_r {
                    let idx = if rev { n_mod_r - 1 - step } else { step };
                    let (rfid, rindex, rkind, res_v) = mod_readers[idx];
                    let rfi = rfid.index();
                    let (Some(rfd), Some(ruses)) = (module.func(rfid), uses_by_func[rfi].as_ref())
                    else {
                        continue;
                    };
                    for (is_cont, seed) in [
                        (false, (res_v, true, false, false)),
                        (true, (res_v, false, true, false)),
                    ] {
                        let rs = summary.eval_seeded_values(env, rfid, rfd, ruses, &[seed], None);
                        if rs.escapes_via_pta_unmodeled
                            || (rs.returns_direct && func_ret_reaches_unmod_dir.get(rfi))
                            || (rs.returns_container && func_ret_reaches_unmod_cont.get(rfi))
                        {
                            if rkind.is_local() {
                                let sr = ModuleSlotRef {
                                    class_id: rfd.class_id,
                                    slot: rindex,
                                };
                                if is_cont {
                                    changed |= summary.unmodeled_mod_cont.insert(sr);
                                } else {
                                    changed |= summary.unmodeled_mod_direct.insert(sr);
                                }
                            } else if let Some(t) = env.links.external_load(rfd.class_id, rindex) {
                                for &sr in &t.slots {
                                    if is_cont {
                                        changed |= summary.unmodeled_mod_cont.insert(sr);
                                    } else {
                                        changed |= summary.unmodeled_mod_direct.insert(sr);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            for step in 0..n_funcs {
                let fi = if rev { n_funcs - 1 - step } else { step };
                let fd = &module.functions[fi];
                let num_slots = summary.layouts[fi].num_slots;
                if num_slots == 0 {
                    continue;
                }
                let Some(uses_of) = uses_by_func[fi].as_ref() else {
                    continue;
                };
                let fid = FuncId::new(fi as u32);
                for slot_idx in 0..num_slots {
                    for (role_i, role) in
                        [(0usize, ParamRole::Direct), (1usize, ParamRole::Container)]
                    {
                        let computed =
                            summary.eval_single_slot(env, fid, fd, uses_of, slot_idx, role);
                        if summary.slots[fi][slot_idx * 2 + role_i].union_with(computed) {
                            changed = true;
                        }
                    }
                }
            }
            if !changed {
                converged = true;
                break;
            }
        }
        if !converged {
            let top = ParamSlotSummary {
                escapes_to_mut: true,
                escapes_via_pta_unmodeled: env.has_pta_unmodeled_hazard,
                returns_direct: true,
                returns_container: true,
            };
            for fn_slots in &mut summary.slots {
                fn_slots.fill(top);
            }
            summary.unconverged_top = true;
        }

        summary
    }

    #[inline]
    fn role_offset(role: ParamRole) -> usize {
        match role {
            ParamRole::Direct => 0,
            ParamRole::Container => 1,
        }
    }

    #[must_use]
    pub(super) fn query_call_operand(
        &self,
        callee: FuncId,
        pos: CallArgPos,
        kind: CallKind,
        role: ParamRole,
    ) -> ParamSlotSummary {
        let fi = callee.index();
        let Some(layout) = self.layouts.get(fi) else {
            return ParamSlotSummary::default();
        };
        if layout.num_slots == 0 {
            return ParamSlotSummary::default();
        }
        let ro = Self::role_offset(role);
        let is_spread = matches!(
            kind,
            CallKind::Apply | CallKind::NewSpread | CallKind::SuperSpread
        );
        let mut out = ParamSlotSummary::default();
        if kind == CallKind::SuperForwardAllArgs {
            if matches!(pos, CallArgPos::This | CallArgPos::Arg(0))
                && let Some(&s) = self.slots[fi].get(ro)
            {
                let _ = out.union_with(s);
            }
            return out;
        }
        match layout.binding {
            ParamBinding::OverApproxAll => match pos {
                CallArgPos::This => {
                    if let Some(&s) = self.slots[fi].get(ro) {
                        let _ = out.union_with(s);
                    }
                }
                CallArgPos::Arg(_) => {
                    if is_spread && role == ParamRole::Container {
                        if let Some(&sd) = self.slots[fi].get(2) {
                            let _ = out.union_with(sd);
                        }
                        if let Some(&sc) = self.slots[fi].get(3) {
                            let _ = out.union_with(sc);
                        }
                    } else if let Some(&s) = self.slots[fi].get(2 + ro) {
                        let _ = out.union_with(s);
                    }
                }
            },
            ParamBinding::Precise { .. } => match pos {
                CallArgPos::This => {
                    if let Some(&s) = self.slots[fi].get(ro) {
                        let _ = out.union_with(s);
                    }
                }
                CallArgPos::Arg(arg_idx) => {
                    if is_spread {
                        for slot_idx in 1..layout.num_slots {
                            match role {
                                ParamRole::Direct => {
                                    if let Some(&sd) = self.slots[fi].get(slot_idx * 2) {
                                        let _ = out.union_with(sd);
                                    }
                                    if layout.has_variadic_slot
                                        && slot_idx == 1 + layout.num_formals
                                        && let Some(&sc) = self.slots[fi].get(slot_idx * 2 + 1)
                                    {
                                        let _ = out.union_with(sc);
                                    }
                                }
                                ParamRole::Container => {
                                    if let Some(&sd) = self.slots[fi].get(slot_idx * 2) {
                                        let _ = out.union_with(sd);
                                    }
                                    if let Some(&sc) = self.slots[fi].get(slot_idx * 2 + 1) {
                                        let _ = out.union_with(sc);
                                    }
                                }
                            }
                        }
                    } else {
                        if arg_idx < layout.num_formals
                            && let Some(&s) = self.slots[fi].get((1 + arg_idx) * 2 + ro)
                        {
                            let _ = out.union_with(s);
                        }
                        if arg_idx >= layout.num_formals && layout.has_variadic_slot {
                            let var_slot = 1 + layout.num_formals;
                            if let Some(&s) = self.slots[fi].get(var_slot * 2 + ro) {
                                let _ = out.union_with(s);
                            }
                        }
                    }
                }
            },
        }
        out
    }

    /// Query unpacked positional arguments starting at `start_formal` on `callee`
    /// with per-element `role` (used for spread unpacking and `SuperForwardAllArgs`).
    #[must_use]
    fn query_slots_from(
        &self,
        callee: FuncId,
        start_formal: usize,
        role: ParamRole,
    ) -> ParamSlotSummary {
        let fi = callee.index();
        let Some(layout) = self.layouts.get(fi) else {
            return ParamSlotSummary::default();
        };
        if layout.num_slots == 0 {
            return ParamSlotSummary::default();
        }
        let ro = Self::role_offset(role);
        let mut out = ParamSlotSummary::default();
        match layout.binding {
            ParamBinding::OverApproxAll => {
                if let Some(&s) = self.slots[fi].get(2 + ro) {
                    let _ = out.union_with(s);
                }
                if role == ParamRole::Container
                    && let Some(&sd) = self.slots[fi].get(2)
                {
                    let _ = out.union_with(sd);
                }
            }
            ParamBinding::Precise { .. } => {
                for arg_i in start_formal..layout.num_formals {
                    if let Some(&s) = self.slots[fi].get((1 + arg_i) * 2 + ro) {
                        let _ = out.union_with(s);
                    }
                }
                if layout.has_variadic_slot {
                    let var_slot = 1 + layout.num_formals;
                    if let Some(&s) = self.slots[fi].get(var_slot * 2 + ro) {
                        let _ = out.union_with(s);
                    }
                }
            }
        }
        out
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "evaluates implicit formal, variadic, and receiver forwarding of SuperForwardAllArgs without intermediate struct allocation"
    )]
    fn eval_super_forward_on_callee(
        &self,
        fid: FuncId,
        fd: &erek_ir::FunctionData,
        callee: FuncId,
        this: Option<ValueId>,
        args: &[ValueId],
        may_be_direct: &HashSet<ValueId>,
        holds_direct: &HashSet<ValueId>,
        holds_container: &HashSet<ValueId>,
        excess_role: Option<ParamRole>,
    ) -> Option<ParamSlotSummary> {
        let mut active = false;
        let mut acc = ParamSlotSummary::default();
        for tv in this.into_iter().chain(args.first().copied()) {
            if may_be_direct.contains(&tv) {
                active = true;
                let _ = acc.union_with(self.query_call_operand(
                    callee,
                    CallArgPos::This,
                    CallKind::Super,
                    ParamRole::Direct,
                ));
            }
            if holds_direct.contains(&tv) || holds_container.contains(&tv) {
                active = true;
                let _ = acc.union_with(self.query_call_operand(
                    callee,
                    CallArgPos::This,
                    CallKind::Super,
                    ParamRole::Container,
                ));
            }
        }
        let caller_layout = &self.layouts[fid.index()];
        match caller_layout.binding {
            ParamBinding::Precise {
                formal_base: c_base,
                ..
            } => {
                for i in 0..caller_layout.num_formals {
                    if let Some(&pv) = fd.params.get(c_base + i) {
                        if may_be_direct.contains(&pv) {
                            active = true;
                            let _ = acc.union_with(self.query_call_operand(
                                callee,
                                CallArgPos::Arg(i),
                                CallKind::Super,
                                ParamRole::Direct,
                            ));
                        }
                        if holds_direct.contains(&pv) || holds_container.contains(&pv) {
                            active = true;
                            let _ = acc.union_with(self.query_call_operand(
                                callee,
                                CallArgPos::Arg(i),
                                CallKind::Super,
                                ParamRole::Container,
                            ));
                        }
                    }
                }
                for &(rv, skip) in &caller_layout.rest_insts {
                    if holds_direct.contains(&rv) {
                        active = true;
                        let _ =
                            acc.union_with(self.query_slots_from(callee, skip, ParamRole::Direct));
                    }
                    if holds_container.contains(&rv) {
                        active = true;
                        let _ = acc.union_with(self.query_slots_from(
                            callee,
                            skip,
                            ParamRole::Container,
                        ));
                    }
                }
                if let Some(erole) = excess_role {
                    active = true;
                    let _ = acc.union_with(self.query_slots_from(
                        callee,
                        caller_layout.num_formals,
                        erole,
                    ));
                }
            }
            ParamBinding::OverApproxAll => {
                for &pv in &fd.params {
                    if may_be_direct.contains(&pv) {
                        active = true;
                        let _ = acc.union_with(self.query_slots_from(callee, 0, ParamRole::Direct));
                    }
                    if holds_direct.contains(&pv) || holds_container.contains(&pv) {
                        active = true;
                        let _ =
                            acc.union_with(self.query_slots_from(callee, 0, ParamRole::Container));
                    }
                }
                for &(rv, skip) in &caller_layout.rest_insts {
                    if holds_direct.contains(&rv) {
                        active = true;
                        let _ =
                            acc.union_with(self.query_slots_from(callee, skip, ParamRole::Direct));
                    }
                    if holds_container.contains(&rv) {
                        active = true;
                        let _ = acc.union_with(self.query_slots_from(
                            callee,
                            skip,
                            ParamRole::Container,
                        ));
                    }
                }
                if let Some(erole) = excess_role {
                    active = true;
                    let _ = acc.union_with(self.query_slots_from(callee, 0, erole));
                }
            }
        }
        active.then_some(acc)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "checks whether any receiver, formal, rest, or excess input is active for an unresolved SuperForwardAllArgs call"
    )]
    fn has_active_super_forward_input(
        &self,
        fid: FuncId,
        fd: &erek_ir::FunctionData,
        this: Option<ValueId>,
        args: &[ValueId],
        alias_set: &HashSet<ValueId>,
        holds_direct: &HashSet<ValueId>,
        holds_container: &HashSet<ValueId>,
        excess_role: Option<ParamRole>,
    ) -> bool {
        if excess_role.is_some()
            || this
                .into_iter()
                .chain(args.first().copied())
                .any(|tv| alias_set.contains(&tv))
        {
            return true;
        }
        let caller_layout = &self.layouts[fid.index()];
        if caller_layout
            .rest_insts
            .iter()
            .any(|&(rv, _)| holds_direct.contains(&rv) || holds_container.contains(&rv))
        {
            return true;
        }
        match caller_layout.binding {
            ParamBinding::Precise {
                formal_base: c_base,
                ..
            } => (0..caller_layout.num_formals)
                .filter_map(|i| fd.params.get(c_base + i))
                .any(|pv| alias_set.contains(pv)),
            ParamBinding::OverApproxAll => fd.params.iter().any(|pv| alias_set.contains(pv)),
        }
    }

    fn eval_single_slot(
        &self,
        env: &ParamFlowBuildEnv<'_>,
        fid: FuncId,
        fd: &erek_ir::FunctionData,
        uses_of: &CallerUsesMap,
        slot_idx: usize,
        role: ParamRole,
    ) -> ParamSlotSummary {
        let module = env.module;
        let fi = fid.index();
        let layout = &self.layouts[fi];
        let (role_dir, role_cont) = match role {
            ParamRole::Direct => (true, false),
            ParamRole::Container => (false, true),
        };
        let mut seeds: Vec<(ValueId, bool, bool, bool)> = Vec::new();
        let mut excess_role: Option<ParamRole> = None;
        match layout.binding {
            ParamBinding::OverApproxAll => {
                for &pv in &fd.params {
                    seeds.push((pv, role_dir, role_cont, false));
                }
                if slot_idx == 1 {
                    excess_role = Some(role);
                    for &(rv, _) in &layout.rest_insts {
                        let clean_rest = is_clean_rest_array_val(module, uses_of, rv);
                        seeds.push((rv, false, true, clean_rest));
                    }
                }
            }
            ParamBinding::Precise {
                this_slot,
                formal_base,
            } => {
                if slot_idx == 0 {
                    if let Some(ts) = this_slot
                        && let Some(&pv) = fd.params.get(ts)
                    {
                        seeds.push((pv, role_dir, role_cont, false));
                    }
                } else if slot_idx <= layout.num_formals {
                    let arg_i = slot_idx - 1;
                    if let Some(&pv) = fd.params.get(formal_base + arg_i) {
                        seeds.push((pv, role_dir, role_cont, false));
                    }
                    for &(rv, start) in &layout.rest_insts {
                        if arg_i >= start {
                            let clean_rest = is_clean_rest_array_val(module, uses_of, rv);
                            seeds.push((rv, false, true, clean_rest));
                        }
                    }
                } else {
                    excess_role = Some(role);
                    for &(rv, _) in &layout.rest_insts {
                        let clean_rest = is_clean_rest_array_val(module, uses_of, rv);
                        seeds.push((rv, false, true, clean_rest));
                    }
                }
            }
        }
        self.eval_seeded_values(env, fid, fd, uses_of, &seeds, excess_role)
    }

    fn eval_seeded_values(
        &self,
        env: &ParamFlowBuildEnv<'_>,
        fid: FuncId,
        fd: &erek_ir::FunctionData,
        uses_of: &CallerUsesMap,
        seeds: &[(ValueId, bool, bool, bool)],
        excess_role: Option<ParamRole>,
    ) -> ParamSlotSummary {
        let module = env.module;
        let fi = fid.index();
        let mut alias_set: HashSet<ValueId> = HashSet::new();
        let mut alias_list: Vec<ValueId> = Vec::new();
        let mut may_be_direct: HashSet<ValueId> = HashSet::new();
        let mut holds_direct: HashSet<ValueId> = HashSet::new();
        let mut holds_container: HashSet<ValueId> = HashSet::new();
        let mut local_containers: HashSet<ValueId> = HashSet::new();
        let mut unshadowed_fresh_arrays: HashSet<ValueId> = HashSet::new();
        let mut not_unshadowed_arrays: HashSet<ValueId> = HashSet::new();
        let mut work_q: VecDeque<ValueId> = VecDeque::new();

        #[expect(
            clippy::too_many_arguments,
            reason = "updates disjoint parameter-trace worksets without holding a long-lived closure borrow"
        )]
        fn seed_trace_val(
            v: ValueId,
            as_direct: bool,
            as_holds_direct: bool,
            as_holds_cont: bool,
            as_local_cont: bool,
            alias_set: &mut HashSet<ValueId>,
            alias_list: &mut Vec<ValueId>,
            may_be_direct: &mut HashSet<ValueId>,
            holds_direct: &mut HashSet<ValueId>,
            holds_container: &mut HashSet<ValueId>,
            local_containers: &mut HashSet<ValueId>,
            work_q: &mut VecDeque<ValueId>,
        ) {
            let mut any_new = false;
            if alias_set.insert(v) {
                alias_list.push(v);
                any_new = true;
            }
            if as_direct && may_be_direct.insert(v) {
                any_new = true;
            }
            if as_holds_direct && holds_direct.insert(v) {
                any_new = true;
            }
            if as_holds_cont && holds_container.insert(v) {
                any_new = true;
            }
            if as_local_cont && local_containers.insert(v) {
                any_new = true;
            }
            if any_new {
                work_q.push_back(v);
            }
        }

        for &(sv, as_dir, as_cont, as_lcont) in seeds {
            seed_trace_val(
                sv,
                as_dir,
                as_cont,
                as_cont,
                as_lcont,
                &mut alias_set,
                &mut alias_list,
                &mut may_be_direct,
                &mut holds_direct,
                &mut holds_container,
                &mut local_containers,
                &mut work_q,
            );
        }

        if alias_list.is_empty()
            && (excess_role.is_none() || self.layouts[fi].super_fwd_insts.is_empty())
        {
            return ParamSlotSummary::default();
        }

        loop {
            while let Some(cur_v) = work_q.pop_front() {
                let Some(u_list) = uses_of.get(&cur_v) else {
                    continue;
                };
                for &ui in u_list {
                    let Some(inst) = module.inst(ui) else {
                        continue;
                    };
                    if let Some(ares) = inst.result {
                        let mut add_direct = false;
                        let mut add_holds_dir = false;
                        let mut add_holds_cont = false;
                        let mut add_local_cont = false;
                        match &inst.op {
                            Op::Mov { src }
                            | Op::ThrowUndefinedIfHole { value: src, .. }
                            | Op::ThrowUndefinedIfHoleWithName { value: src, .. }
                                if alias_set.contains(src) =>
                            {
                                add_direct = may_be_direct.contains(src);
                                add_holds_dir = holds_direct.contains(src);
                                add_holds_cont = holds_container.contains(src);
                                add_local_cont = local_containers.contains(src);
                            }
                            Op::Phi { entries } => {
                                for entry in entries {
                                    if edge_is_pruned_exceptional(module, &entry.edge) {
                                        continue;
                                    }
                                    if may_be_direct.contains(&entry.value) {
                                        add_direct = true;
                                    }
                                    if holds_direct.contains(&entry.value) {
                                        add_holds_dir = true;
                                    }
                                    if holds_container.contains(&entry.value) {
                                        add_holds_cont = true;
                                    }
                                }
                            }
                            Op::ArraySpread { src, .. } if alias_set.contains(src) => {
                                add_holds_dir =
                                    holds_direct.contains(src) || may_be_direct.contains(src);
                                add_holds_cont = holds_container.contains(src);
                            }
                            Op::CreateObjectWithExcludedKeys { obj, .. }
                                if alias_set.contains(obj) =>
                            {
                                add_local_cont = true;
                                add_holds_dir = holds_direct.contains(obj);
                                add_holds_cont = holds_container.contains(obj);
                            }
                            Op::LoadProp { object, name } => {
                                let pobj = peel_movs(module, *object);
                                let is_builtin_arr_prop =
                                    is_unshadowed_fresh_array_builtin_prop_load(
                                        module,
                                        uses_of,
                                        env.global_written_syms,
                                        env.shadowed_clean_builtin_props,
                                        env.effective_dyn_global_or_proto_mut,
                                        pobj,
                                        *name,
                                        &mut unshadowed_fresh_arrays,
                                        &mut not_unshadowed_arrays,
                                    );
                                if !is_builtin_arr_prop {
                                    if holds_direct.contains(object) || holds_direct.contains(&pobj)
                                    {
                                        add_direct = true;
                                    }
                                    if holds_container.contains(object)
                                        || holds_container.contains(&pobj)
                                    {
                                        add_holds_dir = true;
                                        add_holds_cont = true;
                                    }
                                }
                            }
                            Op::LoadPropIdx { object, .. } | Op::LoadPropDyn { object, .. } => {
                                let pobj = peel_movs(module, *object);
                                if holds_direct.contains(object) || holds_direct.contains(&pobj) {
                                    add_direct = true;
                                }
                                if holds_container.contains(object)
                                    || holds_container.contains(&pobj)
                                {
                                    add_holds_dir = true;
                                    add_holds_cont = true;
                                }
                            }
                            _ => {}
                        }
                        if add_direct || add_holds_dir || add_holds_cont || add_local_cont {
                            seed_trace_val(
                                ares,
                                add_direct,
                                add_holds_dir,
                                add_holds_cont,
                                add_local_cont,
                                &mut alias_set,
                                &mut alias_list,
                                &mut may_be_direct,
                                &mut holds_direct,
                                &mut holds_container,
                                &mut local_containers,
                                &mut work_q,
                            );
                        }
                    }
                    match &inst.op {
                        Op::StoreProp { object, value, .. }
                        | Op::StorePropIdx { object, value, .. }
                        | Op::StorePropDyn { object, value, .. }
                            if !env.may_have_open_inherited_setter
                                && alias_set.contains(value)
                                && is_clean_plain_container_val(module, uses_of, *object, ui) =>
                        {
                            let val_is_dir = may_be_direct.contains(value);
                            let val_is_cont =
                                holds_direct.contains(value) || holds_container.contains(value);
                            let pobj = peel_movs(module, *object);
                            for cand in [*object, pobj] {
                                seed_trace_val(
                                    cand,
                                    false,
                                    val_is_dir,
                                    val_is_cont,
                                    true,
                                    &mut alias_set,
                                    &mut alias_list,
                                    &mut may_be_direct,
                                    &mut holds_direct,
                                    &mut holds_container,
                                    &mut local_containers,
                                    &mut work_q,
                                );
                            }
                        }
                        Op::StoreOwnPropName { object, value, .. }
                        | Op::StoreOwnPropIdx { object, value, .. }
                        | Op::StoreOwnPropDyn { object, value, .. }
                            if alias_set.contains(value)
                                && is_clean_plain_container_val(module, uses_of, *object, ui) =>
                        {
                            let val_is_dir = may_be_direct.contains(value);
                            let val_is_cont =
                                holds_direct.contains(value) || holds_container.contains(value);
                            let pobj = peel_movs(module, *object);
                            for cand in [*object, pobj] {
                                seed_trace_val(
                                    cand,
                                    false,
                                    val_is_dir,
                                    val_is_cont,
                                    true,
                                    &mut alias_set,
                                    &mut alias_list,
                                    &mut may_be_direct,
                                    &mut holds_direct,
                                    &mut holds_container,
                                    &mut local_containers,
                                    &mut work_q,
                                );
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
                        } if alias_set.contains(value)
                            && is_clean_plain_container_val(module, uses_of, *object, ui) =>
                        {
                            let val_hdir =
                                holds_direct.contains(value) || may_be_direct.contains(value);
                            let val_hcont = holds_container.contains(value);
                            let pobj = peel_movs(module, *object);
                            for cand in [*object, pobj] {
                                seed_trace_val(
                                    cand,
                                    false,
                                    val_hdir,
                                    val_hcont,
                                    true,
                                    &mut alias_set,
                                    &mut alias_list,
                                    &mut may_be_direct,
                                    &mut holds_direct,
                                    &mut holds_container,
                                    &mut local_containers,
                                    &mut work_q,
                                );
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
                                uses_of,
                                env.global_written_syms,
                                env.shadowed_clean_builtin_props,
                                env.effective_dyn_global_or_proto_mut,
                                *callee,
                                *this,
                                args,
                                *kind,
                                &alias_set,
                                &mut unshadowed_fresh_arrays,
                                &mut not_unshadowed_arrays,
                            ) && let Some(t) = *this
                            {
                                let pt = peel_movs(module, t);
                                if matches!(mname, "push" | "unshift" | "splice")
                                    && args.iter().any(|a| alias_set.contains(a))
                                {
                                    let any_dir = args.iter().any(|a| may_be_direct.contains(a));
                                    let any_cont = args.iter().any(|a| {
                                        holds_direct.contains(a) || holds_container.contains(a)
                                    });
                                    for cand in [t, pt] {
                                        seed_trace_val(
                                            cand,
                                            false,
                                            any_dir,
                                            any_cont,
                                            true,
                                            &mut alias_set,
                                            &mut alias_list,
                                            &mut may_be_direct,
                                            &mut holds_direct,
                                            &mut holds_container,
                                            &mut local_containers,
                                            &mut work_q,
                                        );
                                    }
                                }
                                let t_hdir =
                                    holds_direct.contains(&t) || holds_direct.contains(&pt);
                                let t_hcont =
                                    holds_container.contains(&t) || holds_container.contains(&pt);
                                if (t_hdir || t_hcont)
                                    && let Some(ares) = inst.result
                                    && matches!(mname, "pop" | "shift" | "slice" | "splice")
                                {
                                    if matches!(mname, "slice" | "splice") {
                                        certify_fresh_array_result_if_unshadowed(
                                            module,
                                            uses_of,
                                            ares,
                                            &mut unshadowed_fresh_arrays,
                                            &mut not_unshadowed_arrays,
                                        );
                                        seed_trace_val(
                                            ares,
                                            false,
                                            t_hdir,
                                            t_hcont,
                                            true,
                                            &mut alias_set,
                                            &mut alias_list,
                                            &mut may_be_direct,
                                            &mut holds_direct,
                                            &mut holds_container,
                                            &mut local_containers,
                                            &mut work_q,
                                        );
                                    } else {
                                        seed_trace_val(
                                            ares,
                                            t_hdir,
                                            t_hcont,
                                            t_hcont,
                                            false,
                                            &mut alias_set,
                                            &mut alias_list,
                                            &mut may_be_direct,
                                            &mut holds_direct,
                                            &mut holds_container,
                                            &mut local_containers,
                                            &mut work_q,
                                        );
                                    }
                                }
                            } else if *kind != CallKind::SuperForwardAllArgs
                                && let Some(ares) = inst.result
                                && env
                                    .callgraph
                                    .edge_at(ui)
                                    .is_some_and(|e| e.resolution_complete)
                            {
                                let cals = env.callgraph.callees_of_call_at(ui);
                                if !cals.is_empty() {
                                    let is_spread = matches!(
                                        kind,
                                        CallKind::Apply
                                            | CallKind::NewSpread
                                            | CallKind::SuperSpread
                                    );
                                    let (ret_dir, ret_cont) = if is_spread {
                                        let mut rd = false;
                                        let mut rc = false;
                                        if let Some(t) = *this {
                                            for &cf in cals {
                                                if may_be_direct.contains(&t) {
                                                    let s = self.query_call_operand(
                                                        cf,
                                                        CallArgPos::This,
                                                        *kind,
                                                        ParamRole::Direct,
                                                    );
                                                    rd |= s.returns_direct;
                                                    rc |= s.returns_container;
                                                }
                                                if holds_direct.contains(&t)
                                                    || holds_container.contains(&t)
                                                {
                                                    let s = self.query_call_operand(
                                                        cf,
                                                        CallArgPos::This,
                                                        *kind,
                                                        ParamRole::Container,
                                                    );
                                                    rd |= s.returns_direct;
                                                    rc |= s.returns_container;
                                                }
                                            }
                                        }
                                        for &av in args {
                                            for &cf in cals {
                                                if may_be_direct.contains(&av)
                                                    || holds_direct.contains(&av)
                                                {
                                                    let s = self.query_slots_from(
                                                        cf,
                                                        0,
                                                        ParamRole::Direct,
                                                    );
                                                    rd |= s.returns_direct;
                                                    rc |= s.returns_container;
                                                }
                                                if holds_container.contains(&av) {
                                                    let s = self.query_slots_from(
                                                        cf,
                                                        0,
                                                        ParamRole::Container,
                                                    );
                                                    rd |= s.returns_direct;
                                                    rc |= s.returns_container;
                                                }
                                            }
                                        }
                                        (rd, rc)
                                    } else {
                                        let mut any_cont_set = holds_direct.clone();
                                        any_cont_set.extend(holds_container.iter().copied());
                                        self.eval_call_return_passthrough(
                                            cals,
                                            *this,
                                            args,
                                            *kind,
                                            &may_be_direct,
                                            &any_cont_set,
                                        )
                                    };
                                    if ret_dir || ret_cont {
                                        seed_trace_val(
                                            ares,
                                            ret_dir,
                                            ret_cont,
                                            ret_cont,
                                            false,
                                            &mut alias_set,
                                            &mut alias_list,
                                            &mut may_be_direct,
                                            &mut holds_direct,
                                            &mut holds_container,
                                            &mut local_containers,
                                            &mut work_q,
                                        );
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
            for &sup_iid in &self.layouts[fi].super_fwd_insts {
                let Some(sup_inst) = module.inst(sup_iid) else {
                    continue;
                };
                let Some(ares) = sup_inst.result else {
                    continue;
                };
                let Op::Call {
                    this,
                    args,
                    kind: CallKind::SuperForwardAllArgs,
                    ..
                } = &sup_inst.op
                else {
                    continue;
                };
                if !env
                    .callgraph
                    .edge_at(sup_iid)
                    .is_some_and(|e| e.resolution_complete)
                {
                    continue;
                }
                let mut ret_dir = false;
                let mut ret_cont = false;
                for &cf in env.callgraph.callees_of_call_at(sup_iid) {
                    if let Some(s) = self.eval_super_forward_on_callee(
                        fid,
                        fd,
                        cf,
                        *this,
                        args,
                        &may_be_direct,
                        &holds_direct,
                        &holds_container,
                        excess_role,
                    ) {
                        ret_dir |= s.returns_direct;
                        ret_cont |= s.returns_container;
                    }
                }
                if ret_dir || ret_cont {
                    seed_trace_val(
                        ares,
                        ret_dir,
                        ret_cont,
                        ret_cont,
                        false,
                        &mut alias_set,
                        &mut alias_list,
                        &mut may_be_direct,
                        &mut holds_direct,
                        &mut holds_container,
                        &mut local_containers,
                        &mut work_q,
                    );
                }
            }
            if work_q.is_empty() {
                break;
            }
        }

        let mut may_hold_container = holds_direct.clone();
        may_hold_container.extend(holds_container.iter().copied());

        let is_local_cont = |v: ValueId| {
            local_containers.contains(&v) || local_containers.contains(&peel_movs(module, v))
        };

        let mut out = ParamSlotSummary::default();
        let mut seen_ui: HashSet<InstId> = HashSet::new();
        for &av in &alias_list {
            let Some(u_list) = uses_of.get(&av) else {
                continue;
            };
            for &ui in u_list {
                if !seen_ui.insert(ui) || is_non_mutating_reactive_call(module, env.reactive, ui) {
                    continue;
                }
                let Some(inst) = module.inst(ui) else {
                    continue;
                };
                match &inst.op {
                    Op::Return { value: Some(rv) } | Op::AsyncResolve { value: rv, .. } => {
                        if may_be_direct.contains(rv) {
                            out.returns_direct = true;
                        }
                        if may_hold_container.contains(rv) {
                            out.returns_container = true;
                        }
                    }
                    Op::StoreGlobal { value, .. }
                    | Op::StoreGlobalRecord { value, .. }
                    | Op::TryStoreGlobal { value, .. }
                    | Op::Throw { value } => {
                        if alias_set.contains(value) {
                            out.escapes_to_mut = true;
                            if env.has_pta_unmodeled_hazard {
                                out.escapes_via_pta_unmodeled = true;
                            }
                        }
                    }
                    Op::PutLexVar {
                        slot, value, kind, ..
                    } => {
                        if alias_set.contains(value) {
                            out.escapes_to_mut = true;
                            if self.put_lex_escapes_unmodeled(
                                env.static_lex_env,
                                env.unsealed_lex_env_sites,
                                fd.class_id,
                                ui,
                                *slot,
                                *kind,
                                may_be_direct.contains(value),
                                may_hold_container.contains(value),
                            ) {
                                out.escapes_via_pta_unmodeled = true;
                            }
                        }
                    }
                    Op::StoreModuleVar { index, value } => {
                        if alias_set.contains(value) {
                            out.escapes_to_mut = true;
                            if self.store_mod_escapes_unmodeled(
                                env.links,
                                fd.class_id,
                                *index,
                                may_be_direct.contains(value),
                                may_hold_container.contains(value),
                            ) {
                                out.escapes_via_pta_unmodeled = true;
                            }
                        }
                    }
                    Op::StoreProp {
                        object,
                        name,
                        value,
                    } => {
                        let clean_cont = is_clean_plain_container_val(module, uses_of, *object, ui);
                        if alias_set.contains(value)
                            && (env.has_pta_unmodeled_proto_or_global_mut
                                || (!clean_cont
                                    && (env.has_pta_unmodeled_hazard
                                        || may_reach_unclean_fresh_alloc_val(
                                            module, uses_of, *object, ui,
                                        ))))
                        {
                            out.escapes_via_pta_unmodeled = true;
                        }
                        if (alias_set.contains(value)
                            && (env.may_have_open_inherited_setter
                                || (!is_local_cont(*object) && !clean_cont)))
                            || (alias_set.contains(object)
                                && !is_local_cont(*object)
                                && module.sym.resolve(*name) == Some("__proto__"))
                        {
                            out.escapes_to_mut = true;
                        }
                    }
                    Op::StoreOwnPropName {
                        object,
                        name,
                        value,
                        ..
                    } => {
                        let clean_cont = is_clean_plain_container_val(module, uses_of, *object, ui);
                        if alias_set.contains(value)
                            && !clean_cont
                            && (env.has_pta_unmodeled_hazard
                                || may_reach_unclean_fresh_alloc_val(module, uses_of, *object, ui))
                        {
                            out.escapes_via_pta_unmodeled = true;
                        }
                        if (alias_set.contains(value) && !is_local_cont(*object) && !clean_cont)
                            || (alias_set.contains(object)
                                && !is_local_cont(*object)
                                && module.sym.resolve(*name) == Some("__proto__"))
                        {
                            out.escapes_to_mut = true;
                        }
                    }
                    Op::DefineMethod { object, .. } => {
                        if alias_set.contains(object) && !is_local_cont(*object) {
                            out.escapes_to_mut = true;
                        }
                    }
                    Op::StorePropIdx { object, value, .. } => {
                        let clean_cont = is_clean_plain_container_val(module, uses_of, *object, ui);
                        if alias_set.contains(value)
                            && (env.has_pta_unmodeled_proto_or_global_mut
                                || (!clean_cont
                                    && (env.has_pta_unmodeled_hazard
                                        || may_reach_unclean_fresh_alloc_val(
                                            module, uses_of, *object, ui,
                                        ))))
                        {
                            out.escapes_via_pta_unmodeled = true;
                        }
                        if alias_set.contains(value)
                            && (env.may_have_open_inherited_setter
                                || (!is_local_cont(*object) && !clean_cont))
                        {
                            out.escapes_to_mut = true;
                        }
                    }
                    Op::StoreOwnPropIdx { object, value, .. }
                    | Op::ArraySpread {
                        dst: object,
                        src: value,
                        ..
                    } => {
                        let clean_cont = is_clean_plain_container_val(module, uses_of, *object, ui);
                        if alias_set.contains(value)
                            && !clean_cont
                            && (env.has_pta_unmodeled_hazard
                                || may_reach_unclean_fresh_alloc_val(module, uses_of, *object, ui))
                        {
                            out.escapes_via_pta_unmodeled = true;
                        }
                        if alias_set.contains(value) && !is_local_cont(*object) && !clean_cont {
                            out.escapes_to_mut = true;
                        }
                    }
                    Op::StorePropDyn { object, key, value } => {
                        let clean_cont = is_clean_plain_container_val(module, uses_of, *object, ui);
                        let fk = classify_dyn_prop_key(module, *key);
                        let is_proto_key = matches!(
                            fk,
                            FieldKey::Named(sname) if module.sym.resolve(sname) == Some("__proto__")
                        );
                        if alias_set.contains(value)
                            && (env.has_pta_unmodeled_proto_or_global_mut
                                || (!clean_cont
                                    && (env.has_pta_unmodeled_hazard
                                        || may_reach_unclean_fresh_alloc_val(
                                            module, uses_of, *object, ui,
                                        ))))
                        {
                            out.escapes_via_pta_unmodeled = true;
                        }
                        if (alias_set.contains(value)
                            && (env.may_have_open_inherited_setter
                                || (!is_local_cont(*object) && !clean_cont)))
                            || (!is_local_cont(*object)
                                && alias_set.contains(object)
                                && (is_proto_key
                                    || (fk == FieldKey::AnyDynamic
                                        && (!definitely_not_callable(module, *value)
                                            || may_be_null_val(module, *value)))))
                        {
                            out.escapes_to_mut = true;
                        }
                    }
                    Op::StoreOwnPropDyn {
                        object, key, value, ..
                    } => {
                        if !is_local_cont(*object) {
                            let clean_cont =
                                is_clean_plain_container_val(module, uses_of, *object, ui);
                            if alias_set.contains(value)
                                && !clean_cont
                                && (env.has_pta_unmodeled_hazard
                                    || may_reach_unclean_fresh_alloc_val(
                                        module, uses_of, *object, ui,
                                    ))
                            {
                                out.escapes_via_pta_unmodeled = true;
                            }
                            let fk = classify_dyn_prop_key(module, *key);
                            let is_proto_key = matches!(
                                fk,
                                FieldKey::Named(sname)
                                    if module.sym.resolve(sname) == Some("__proto__")
                            );
                            if (alias_set.contains(object)
                                && (is_proto_key
                                    || (fk == FieldKey::AnyDynamic
                                        && (!definitely_not_callable(module, *value)
                                            || may_be_null_val(module, *value)))))
                                || (alias_set.contains(value) && !clean_cont)
                            {
                                out.escapes_to_mut = true;
                            }
                        }
                    }
                    Op::CopyDataProps { dst, src } => {
                        let clean_cont = is_clean_plain_container_val(module, uses_of, *dst, ui);
                        if (alias_set.contains(src) || alias_set.contains(dst))
                            && !clean_cont
                            && (env.has_pta_unmodeled_hazard
                                || may_reach_unclean_fresh_alloc_val(module, uses_of, *dst, ui))
                        {
                            out.escapes_via_pta_unmodeled = true;
                        }
                        if (alias_set.contains(src) || alias_set.contains(dst))
                            && !is_local_cont(*dst)
                            && !clean_cont
                        {
                            out.escapes_to_mut = true;
                        }
                    }
                    Op::StoreSuper {
                        this_value,
                        key,
                        value,
                    } => {
                        if alias_set.contains(value) {
                            out.escapes_to_mut = true;
                            if env.has_pta_unmodeled_hazard {
                                out.escapes_via_pta_unmodeled = true;
                            }
                        }
                        if alias_set.contains(this_value)
                            && matches!(key, SuperKey::Dynamic(_))
                            && !definitely_not_callable(module, *value)
                        {
                            out.escapes_to_mut = true;
                        }
                    }
                    Op::DefineGetterSetterByValue { obj: object, .. }
                    | Op::SetObjectWithProto { obj: object, .. } => {
                        if alias_set.contains(object) {
                            out.escapes_to_mut = true;
                            out.escapes_via_pta_unmodeled = true;
                        }
                    }
                    Op::Call {
                        callee,
                        this,
                        args,
                        kind,
                    } => {
                        if *kind == CallKind::SuperForwardAllArgs {
                            continue;
                        }
                        if is_unshadowed_fresh_array_method_call(
                            module,
                            uses_of,
                            env.global_written_syms,
                            env.shadowed_clean_builtin_props,
                            env.effective_dyn_global_or_proto_mut,
                            *callee,
                            *this,
                            args,
                            *kind,
                            &alias_set,
                            &mut unshadowed_fresh_arrays,
                            &mut not_unshadowed_arrays,
                        )
                        .is_some()
                        {
                            continue;
                        }
                        let passes_alias = alias_set.contains(callee)
                            || this.is_some_and(|t| alias_set.contains(&t))
                            || args.iter().any(|a| alias_set.contains(a));
                        if !passes_alias {
                            continue;
                        }
                        let pcal = peel_movs(module, *callee);
                        if is_reflective_mut_call(module, fd, ui, pcal, args) {
                            out.escapes_to_mut = true;
                            out.escapes_via_pta_unmodeled = true;
                            continue;
                        }
                        if alias_set.contains(callee) {
                            out.escapes_to_mut = true;
                            if env.has_pta_unmodeled_hazard
                                || env.func_has_pta_unmodeled_mut.get(fi)
                            {
                                out.escapes_via_pta_unmodeled = true;
                            }
                            continue;
                        }
                        let cals = env.callgraph.callees_of_call_at(ui);
                        let edge_complete = env
                            .callgraph
                            .edge_at(ui)
                            .is_some_and(|e| e.resolution_complete);
                        let self_nonmut_method_sym = (!args.iter().any(|a| alias_set.contains(a))
                            && this.is_some_and(|t| {
                                may_be_direct.contains(&t) && !may_hold_container.contains(&t)
                            }))
                        .then(|| match module.value(pcal).map(|v| v.def) {
                            Some(ValueDef::Inst(ci)) => match module.inst(ci).map(|i| &i.op) {
                                Some(Op::LoadProp { object, name })
                                    if Some(peel_movs(module, *object))
                                        == this.map(|t| peel_movs(module, t))
                                        && !env.mutator_prop_syms.contains(name) =>
                                {
                                    Some(*name)
                                }
                                _ => None,
                            },
                            _ => None,
                        })
                        .flatten();
                        let eff_cals: &[FuncId] = if !cals.is_empty() {
                            cals
                        } else if let Some(msym) = self_nonmut_method_sym {
                            env.method_by_sym.get(&msym).map_or(&[], Vec::as_slice)
                        } else {
                            &[]
                        };
                        if !eff_cals.is_empty()
                            && (edge_complete || self_nonmut_method_sym.is_some())
                        {
                            let is_spread = matches!(
                                kind,
                                CallKind::Apply | CallKind::NewSpread | CallKind::SuperSpread
                            );
                            let (cal_esc, cal_unmod) = if is_spread {
                                let mut e = false;
                                let mut u = false;
                                if let Some(t) = *this {
                                    for &cf in eff_cals {
                                        if may_be_direct.contains(&t) {
                                            let s = self.query_call_operand(
                                                cf,
                                                CallArgPos::This,
                                                *kind,
                                                ParamRole::Direct,
                                            );
                                            e |= s.escapes_to_mut;
                                            u |= s.escapes_via_pta_unmodeled;
                                        }
                                        if holds_direct.contains(&t) || holds_container.contains(&t)
                                        {
                                            let s = self.query_call_operand(
                                                cf,
                                                CallArgPos::This,
                                                *kind,
                                                ParamRole::Container,
                                            );
                                            e |= s.escapes_to_mut;
                                            u |= s.escapes_via_pta_unmodeled;
                                        }
                                    }
                                }
                                for &av in args {
                                    for &cf in eff_cals {
                                        if may_be_direct.contains(&av) || holds_direct.contains(&av)
                                        {
                                            let s = self.query_slots_from(cf, 0, ParamRole::Direct);
                                            e |= s.escapes_to_mut;
                                            u |= s.escapes_via_pta_unmodeled;
                                        }
                                        if holds_container.contains(&av) {
                                            let s =
                                                self.query_slots_from(cf, 0, ParamRole::Container);
                                            e |= s.escapes_to_mut;
                                            u |= s.escapes_via_pta_unmodeled;
                                        }
                                    }
                                }
                                (e, u)
                            } else {
                                self.eval_call_operand_escape(
                                    eff_cals,
                                    *this,
                                    args,
                                    *kind,
                                    &may_be_direct,
                                    &may_hold_container,
                                )
                            };
                            if cal_esc
                                || eff_cals.iter().any(|&cf| {
                                    env.inst_mutator_funcs.get(cf.index())
                                        || env.func_writes_shared_nonprim[cf.index()]
                                })
                            {
                                out.escapes_to_mut = true;
                            }
                            if cal_unmod
                                || eff_cals
                                    .iter()
                                    .any(|&cf| env.func_has_pta_unmodeled_mut.get(cf.index()))
                            {
                                out.escapes_to_mut = true;
                                out.escapes_via_pta_unmodeled = true;
                            }
                        } else if !is_non_mutating_clean_builtin_call(
                            module,
                            env.global_written_syms,
                            env.shadowed_clean_builtin_props,
                            env.effective_dyn_global_or_proto_mut,
                            pcal,
                            *kind,
                            args.len(),
                            &alias_set,
                            *callee,
                        ) {
                            out.escapes_to_mut = true;
                            if env.has_pta_unmodeled_hazard
                                || env.func_has_pta_unmodeled_mut.get(fi)
                            {
                                out.escapes_via_pta_unmodeled = true;
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        for &sup_iid in &self.layouts[fi].super_fwd_insts {
            if is_non_mutating_reactive_call(module, env.reactive, sup_iid) {
                continue;
            }
            let Some(sup_inst) = module.inst(sup_iid) else {
                continue;
            };
            let Op::Call {
                callee,
                this,
                args,
                kind: CallKind::SuperForwardAllArgs,
            } = &sup_inst.op
            else {
                continue;
            };
            let callee_active = alias_set.contains(callee);
            let fwd_active = self.has_active_super_forward_input(
                fid,
                fd,
                *this,
                args,
                &alias_set,
                &holds_direct,
                &holds_container,
                excess_role,
            );
            if !callee_active && !fwd_active {
                continue;
            }
            if callee_active {
                out.escapes_to_mut = true;
                if env.has_pta_unmodeled_hazard || env.func_has_pta_unmodeled_mut.get(fi) {
                    out.escapes_via_pta_unmodeled = true;
                }
                continue;
            }
            let cals = env.callgraph.callees_of_call_at(sup_iid);
            let edge_complete = env
                .callgraph
                .edge_at(sup_iid)
                .is_some_and(|e| e.resolution_complete);
            if !cals.is_empty() && edge_complete {
                let mut cal_esc = false;
                let mut cal_unmod = false;
                for &cf in cals {
                    if let Some(s) = self.eval_super_forward_on_callee(
                        fid,
                        fd,
                        cf,
                        *this,
                        args,
                        &may_be_direct,
                        &holds_direct,
                        &holds_container,
                        excess_role,
                    ) {
                        cal_esc |= s.escapes_to_mut;
                        cal_unmod |= s.escapes_via_pta_unmodeled;
                    }
                }
                if cal_esc
                    || cals.iter().any(|&cf| {
                        env.inst_mutator_funcs.get(cf.index())
                            || env.func_writes_shared_nonprim[cf.index()]
                    })
                {
                    out.escapes_to_mut = true;
                }
                if cal_unmod
                    || cals
                        .iter()
                        .any(|&cf| env.func_has_pta_unmodeled_mut.get(cf.index()))
                {
                    out.escapes_to_mut = true;
                    out.escapes_via_pta_unmodeled = true;
                }
            } else {
                out.escapes_to_mut = true;
                if env.has_pta_unmodeled_hazard || env.func_has_pta_unmodeled_mut.get(fi) {
                    out.escapes_via_pta_unmodeled = true;
                }
            }
        }
        out
    }

    pub(super) fn eval_call_return_passthrough(
        &self,
        callees: &[FuncId],
        this: Option<ValueId>,
        args: &[ValueId],
        kind: CallKind,
        direct_aliases: &HashSet<ValueId>,
        container_aliases: &HashSet<ValueId>,
    ) -> (bool, bool) {
        let mut ret_dir = false;
        let mut ret_cont = false;
        let check_operand = |ov: ValueId, pos: CallArgPos| -> (bool, bool) {
            let is_cont = container_aliases.contains(&ov);
            let is_dir = direct_aliases.contains(&ov);
            if !is_dir && !is_cont {
                return (false, false);
            }
            let mut rd = false;
            let mut rc = false;
            for &cf in callees {
                if is_dir {
                    let s = self.query_call_operand(cf, pos, kind, ParamRole::Direct);
                    rd |= s.returns_direct;
                    rc |= s.returns_container;
                }
                if is_cont {
                    let s = self.query_call_operand(cf, pos, kind, ParamRole::Container);
                    rd |= s.returns_direct;
                    rc |= s.returns_container;
                }
            }
            (rd, rc)
        };
        if let Some(t) = this {
            let (rd, rc) = check_operand(t, CallArgPos::This);
            ret_dir |= rd;
            ret_cont |= rc;
        }
        if kind == CallKind::SuperForwardAllArgs {
            if let Some(&t0) = args.first() {
                let (rd, rc) = check_operand(t0, CallArgPos::This);
                ret_dir |= rd;
                ret_cont |= rc;
            }
        } else {
            for (i, &av) in args.iter().enumerate() {
                let (rd, rc) = check_operand(av, CallArgPos::Arg(i));
                ret_dir |= rd;
                ret_cont |= rc;
                if ret_dir && ret_cont {
                    break;
                }
            }
        }
        (ret_dir, ret_cont)
    }

    pub(super) fn eval_call_operand_escape(
        &self,
        callees: &[FuncId],
        this: Option<ValueId>,
        args: &[ValueId],
        kind: CallKind,
        direct_aliases: &HashSet<ValueId>,
        container_aliases: &HashSet<ValueId>,
    ) -> (bool, bool) {
        let mut esc = false;
        let mut unmod = false;
        let check_operand = |ov: ValueId, pos: CallArgPos| -> (bool, bool) {
            let is_cont = container_aliases.contains(&ov);
            let is_dir = direct_aliases.contains(&ov);
            if !is_dir && !is_cont {
                return (false, false);
            }
            let mut e = false;
            let mut u = false;
            for &cf in callees {
                if is_dir {
                    let s = self.query_call_operand(cf, pos, kind, ParamRole::Direct);
                    e |= s.escapes_to_mut;
                    u |= s.escapes_via_pta_unmodeled;
                }
                if is_cont {
                    let s = self.query_call_operand(cf, pos, kind, ParamRole::Container);
                    e |= s.escapes_to_mut;
                    u |= s.escapes_via_pta_unmodeled;
                }
            }
            (e, u)
        };
        if let Some(t) = this {
            let (e, u) = check_operand(t, CallArgPos::This);
            esc |= e;
            unmod |= u;
        }
        if kind == CallKind::SuperForwardAllArgs {
            if let Some(&t0) = args.first() {
                let (e, u) = check_operand(t0, CallArgPos::This);
                esc |= e;
                unmod |= u;
            }
        } else {
            for (i, &av) in args.iter().enumerate() {
                let (e, u) = check_operand(av, CallArgPos::Arg(i));
                esc |= e;
                unmod |= u;
                if esc && unmod {
                    break;
                }
            }
        }
        (esc, unmod)
    }
}

fn is_clean_rest_array_val(module: &Module, uses_of: &CallerUsesMap, root: ValueId) -> bool {
    let mut aliases: HashSet<ValueId> = HashSet::from([root]);
    let mut list: Vec<ValueId> = vec![root];
    let mut cursor = 0usize;
    while cursor < list.len() {
        let cur = list[cursor];
        cursor += 1;
        let Some(u_list) = uses_of.get(&cur) else {
            continue;
        };
        for &ui in u_list {
            let Some(inst) = module.inst(ui) else {
                continue;
            };
            let Some(r) = inst.result else {
                continue;
            };
            let forward = match &inst.op {
                Op::Mov { src }
                | Op::ThrowUndefinedIfHole { value: src, .. }
                | Op::ThrowUndefinedIfHoleWithName { value: src, .. } => aliases.contains(src),
                Op::Phi { entries } => entries.iter().any(|e| aliases.contains(&e.value)),
                _ => false,
            };
            if forward && aliases.insert(r) {
                list.push(r);
            }
        }
    }
    for &mv in &list {
        let Some(u_list) = uses_of.get(&mv) else {
            continue;
        };
        for &ui in u_list {
            let Some(inst) = module.inst(ui) else {
                continue;
            };
            match &inst.op {
                Op::StoreProp { object, name, .. }
                | Op::StoreOwnPropName { object, name, .. }
                | Op::DefineMethod { object, name, .. }
                    if aliases.contains(object)
                        && module.sym.resolve(*name) == Some("__proto__") =>
                {
                    return false;
                }
                Op::StorePropDyn { object, key, .. } | Op::StoreOwnPropDyn { object, key, .. }
                    if aliases.contains(object)
                        && !matches!(classify_dyn_prop_key(module, *key), FieldKey::AnyIndex) =>
                {
                    return false;
                }
                Op::SetObjectWithProto { obj, .. } | Op::DefineGetterSetterByValue { obj, .. }
                    if aliases.contains(obj) =>
                {
                    return false;
                }
                Op::Call {
                    callee, this, args, ..
                } => {
                    if let Some((_, name)) = callee_prop_load(module, *callee) {
                        let args0_hit = args.first().is_some_and(|a0| aliases.contains(a0));
                        if (args0_hit
                            && matches!(
                                module.sym.resolve(name),
                                Some("defineProperty" | "defineProperties" | "setPrototypeOf")
                            ))
                            || (this.is_some_and(|t| aliases.contains(&t))
                                && matches!(
                                    module.sym.resolve(name),
                                    Some("__defineGetter__" | "__defineSetter__")
                                ))
                        {
                            return false;
                        }
                    }
                }
                _ => {}
            }
        }
    }
    true
}

fn site_is_pta_unmodeled_unsealed_new(
    module: &Module,
    callgraph: &CallGraph,
    unsealed_ctors: &FuncBitSet,
    site_iid: InstId,
) -> bool {
    let Some(Op::Call {
        callee,
        kind: CallKind::New | CallKind::NewSpread,
        ..
    }) = module.inst(site_iid).map(|i| &i.op)
    else {
        return false;
    };
    if callgraph
        .callees_of_call_at(site_iid)
        .iter()
        .any(|&cf| unsealed_ctors.get(cf.index()))
    {
        return true;
    }
    let pcal = peel_movs(module, *callee);
    matches!(
        module.value(pcal).and_then(|v| match v.def {
            ValueDef::Inst(di) => module.inst(di).map(|i| &i.op),
            _ => None,
        }),
        Some(Op::DefineClass(cls) | Op::DefineSendableClass(cls))
            if unsealed_ctors.get(cls.ctor.index())
    )
}

fn receiver_may_hit_unsealed_ctor(
    module: &Module,
    callgraph: &CallGraph,
    oracle: &dyn ClosedDispatchOracle,
    unsealed_ctors: &FuncBitSet,
    tainted_inst_vals: &HashSet<ValueId>,
    recv: ValueId,
    at_iid: InstId,
) -> bool {
    let mut stack: Vec<ValueId> = vec![recv];
    let mut visited: HashSet<ValueId> = HashSet::new();
    while let Some(cur) = stack.pop() {
        if !visited.insert(cur) {
            continue;
        }
        if tainted_inst_vals.contains(&cur) {
            return true;
        }
        if let Some(ValueDef::Inst(site_iid)) = module.value(cur).map(|v| v.def)
            && site_is_pta_unmodeled_unsealed_new(module, callgraph, unsealed_ctors, site_iid)
        {
            return true;
        }
        if let Some(sites) = oracle
            .known_sites_ignoring_unknown(cur, at_iid)
            .or_else(|| oracle.may_sites_at(cur, at_iid))
            && sites
                .iter()
                .any(|s| site_is_pta_unmodeled_unsealed_new(module, callgraph, unsealed_ctors, s))
        {
            return true;
        }
        let Some(ValueDef::Inst(iid)) = module.value(cur).map(|v| v.def) else {
            continue;
        };
        match module.inst(iid).map(|i| &i.op) {
            Some(
                Op::Mov { src }
                | Op::ThrowUndefinedIfHole { value: src, .. }
                | Op::ThrowUndefinedIfHoleWithName { value: src, .. },
            ) => stack.push(*src),
            Some(Op::Phi { entries }) => {
                for entry in entries {
                    if !edge_is_pruned_exceptional(module, &entry.edge) {
                        stack.push(entry.value);
                    }
                }
            }
            _ => {}
        }
    }
    false
}

/// Compute all call sites whose callee may derive from a property load on an
/// instance of `unsealed_ctors` (across `Mov`, `Phi`, lexical/module/global
/// slots, containers, interprocedural argument/return forwarding, and
/// `Function.prototype.{call,apply,bind}` / `Reflect.apply`).
pub(super) fn compute_pta_unmodeled_reopened_calls(
    module: &Module,
    links: &ModuleLinkTable,
    static_lex_env: &StaticLexEnvIndex,
    callgraph: &CallGraph,
    oracle: &dyn ClosedDispatchOracle,
    harness_fid: Option<FuncId>,
    unsealed_ctors: &FuncBitSet,
) -> HashSet<InstId> {
    if unsealed_ctors.is_empty() {
        return HashSet::new();
    }

    type CallableSet = BTreeSet<(FuncId, bool)>;

    #[derive(Clone, Default)]
    struct ExcessArgTaint {
        tv: bool,
        ti: bool,
        tvc: bool,
        tic: bool,
        ns: BTreeSet<ClassId>,
        ns_conts: BTreeSet<ClassId>,
        elems: BTreeSet<ValueId>,
        callables: CallableSet,
    }

    struct ExpandedNsProps {
        any_val: bool,
        any_inst: bool,
        sub_ns: BTreeSet<ClassId>,
        callables: CallableSet,
        elems: BTreeSet<ValueId>,
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "internal helper expanding namespace exports and submodules across module-level taint sets"
    )]
    fn expand_ns_exports(
        cids: &BTreeSet<ClassId>,
        links: &ModuleLinkTable,
        tainted_mod_vals: &HashSet<ModuleSlotRef>,
        tainted_mod_val_conts: &HashSet<ModuleSlotRef>,
        tainted_mod_insts: &HashSet<ModuleSlotRef>,
        tainted_mod_inst_conts: &HashSet<ModuleSlotRef>,
        mod_ns: &HashMap<ModuleSlotRef, BTreeSet<ClassId>>,
        mod_ns_conts: &HashMap<ModuleSlotRef, BTreeSet<ClassId>>,
        mod_callables: &HashMap<ModuleSlotRef, CallableSet>,
        mod_elems: &HashMap<ModuleSlotRef, BTreeSet<ValueId>>,
    ) -> ExpandedNsProps {
        let mut out = ExpandedNsProps {
            any_val: false,
            any_inst: false,
            sub_ns: BTreeSet::new(),
            callables: BTreeSet::new(),
            elems: BTreeSet::new(),
        };
        for &ncid in cids {
            if let Some(exp_map) = links.namespace_exports(ncid) {
                for sr in exp_map.values().flatten() {
                    out.any_val |=
                        tainted_mod_vals.contains(sr) || tainted_mod_val_conts.contains(sr);
                    out.any_inst |=
                        tainted_mod_insts.contains(sr) || tainted_mod_inst_conts.contains(sr);
                    if let Some(mns) = mod_ns.get(sr) {
                        out.sub_ns.extend(mns.iter().copied());
                    }
                    if let Some(mnsc) = mod_ns_conts.get(sr) {
                        out.sub_ns.extend(mnsc.iter().copied());
                    }
                    if let Some(mcals) = mod_callables.get(sr) {
                        out.callables.extend(mcals.iter().copied());
                    }
                    if let Some(mels) = mod_elems.get(sr) {
                        out.elems.extend(mels.iter().copied());
                    }
                }
            }
            if let Some(sub_map) = links.namespace_submodules(ncid) {
                out.sub_ns.extend(sub_map.values().flatten().copied());
            }
        }
        out
    }

    #[inline]
    fn extend_vals(dst: &mut BTreeSet<ValueId>, src: &BTreeSet<ValueId>) -> bool {
        if src.is_empty() {
            return false;
        }
        let before = dst.len();
        dst.extend(src.iter().copied());
        dst.len() != before
    }

    #[inline]
    fn extend_callables(dst: &mut CallableSet, src: &CallableSet) -> bool {
        if src.is_empty() {
            return false;
        }
        let before = dst.len();
        dst.extend(src.iter().copied());
        dst.len() != before
    }

    fn inst_defined_func(module: &Module, iid: InstId) -> Option<FuncId> {
        let inst = module.inst(iid)?;
        match &inst.op {
            Op::DefineFunc { body, .. } => Some(*body),
            Op::AllocClosure { func } => peel_closure_func_val(module, *func),
            Op::DefineClass(cls) | Op::DefineSendableClass(cls) => Some(cls.ctor),
            Op::DefineMethod { func, .. } => peel_closure_func_val(module, *func),
            _ => inst.result.and_then(|r| peel_closure_func_val(module, r)),
        }
    }

    #[inline]
    fn extend_cids(dst: &mut BTreeSet<ClassId>, src: &BTreeSet<ClassId>) -> bool {
        if src.is_empty() {
            return false;
        }
        let before = dst.len();
        dst.extend(src.iter().copied());
        dst.len() != before
    }

    fn lookup_ns_cids(
        ns_vals: &HashMap<ValueId, BTreeSet<ClassId>>,
        module: &Module,
        v: ValueId,
    ) -> BTreeSet<ClassId> {
        let mut out = BTreeSet::new();
        if let Some(cids) = ns_vals.get(&v) {
            out.extend(cids.iter().copied());
        }
        let pv = peel_movs(module, v);
        if pv != v
            && let Some(cids) = ns_vals.get(&pv)
        {
            out.extend(cids.iter().copied());
        }
        out
    }

    let n_funcs = module.functions.len();
    let mut func_global_carriers: Vec<HashSet<ValueId>> = Vec::with_capacity(n_funcs);
    let mut func_rest_insts: Vec<Vec<(ValueId, usize)>> = Vec::with_capacity(n_funcs);
    let mut func_bindings: Vec<ParamBinding> = Vec::with_capacity(n_funcs);
    for (fi, fd) in module.functions.iter().enumerate() {
        let fid = FuncId::new(fi as u32);
        func_bindings.push(param_binding(module, fid));
        if fd.is_bodyless() || fd.blocks.is_empty() {
            func_global_carriers.push(HashSet::new());
            func_rest_insts.push(Vec::new());
            continue;
        }
        func_global_carriers.push(collect_func_global_obj_carriers(module, fd));
        let mut rests = Vec::new();
        for &b in &fd.blocks {
            let Some(bb) = module.block(b) else { continue };
            for &iid in &bb.insts {
                if let Some(inst) = module.inst(iid)
                    && let Some(r) = inst.result
                {
                    match &inst.op {
                        Op::GetUnmappedArgs => rests.push((r, 0)),
                        Op::CopyRestArgs { start_index } => {
                            rests.push((r, *start_index as usize));
                        }
                        _ => {}
                    }
                }
            }
        }
        func_rest_insts.push(rests);
    }

    let mut tainted_inst_vals: HashSet<ValueId> = HashSet::new();
    let mut tainted_vals: HashSet<ValueId> = HashSet::new();
    let mut val_containers: HashSet<ValueId> = HashSet::new();
    let mut val_pta_sites: HashSet<InstId> = HashSet::new();
    let mut inst_containers: HashSet<ValueId> = HashSet::new();
    let mut inst_pta_sites: HashSet<InstId> = HashSet::new();
    let mut tainted_lex_vals: HashSet<(u32, u16)> = HashSet::new();
    let mut tainted_lex_insts: HashSet<(u32, u16)> = HashSet::new();
    let mut tainted_lex_val_conts: HashSet<(u32, u16)> = HashSet::new();
    let mut tainted_lex_inst_conts: HashSet<(u32, u16)> = HashSet::new();
    let mut tainted_unmapped_lex_vals: HashSet<(ClassId, u16)> = HashSet::new();
    let mut tainted_unmapped_lex_insts: HashSet<(ClassId, u16)> = HashSet::new();
    let mut tainted_unmapped_lex_val_conts: HashSet<(ClassId, u16)> = HashSet::new();
    let mut tainted_unmapped_lex_inst_conts: HashSet<(ClassId, u16)> = HashSet::new();
    let mut tainted_mod_vals: HashSet<ModuleSlotRef> = HashSet::new();
    let mut tainted_mod_insts: HashSet<ModuleSlotRef> = HashSet::new();
    let mut tainted_mod_val_conts: HashSet<ModuleSlotRef> = HashSet::new();
    let mut tainted_mod_inst_conts: HashSet<ModuleSlotRef> = HashSet::new();
    let mut tainted_global_vals: HashSet<Sym> = HashSet::new();
    let mut tainted_global_insts: HashSet<Sym> = HashSet::new();
    let mut tainted_global_val_conts: HashSet<Sym> = HashSet::new();
    let mut tainted_global_inst_conts: HashSet<Sym> = HashSet::new();
    let mut all_globals_val_tainted = false;
    let mut all_globals_inst_tainted = false;
    let mut all_globals_val_cont_tainted = false;
    let mut all_globals_inst_cont_tainted = false;
    let mut ns_vals: HashMap<ValueId, BTreeSet<ClassId>> = HashMap::new();
    let mut ns_containers: HashMap<ValueId, BTreeSet<ClassId>> = HashMap::new();
    let mut ns_pta_sites: HashMap<InstId, BTreeSet<ClassId>> = HashMap::new();
    let mut lex_ns: HashMap<(u32, u16), BTreeSet<ClassId>> = HashMap::new();
    let mut lex_ns_conts: HashMap<(u32, u16), BTreeSet<ClassId>> = HashMap::new();
    let mut unmapped_lex_ns: HashMap<(ClassId, u16), BTreeSet<ClassId>> = HashMap::new();
    let mut unmapped_lex_ns_conts: HashMap<(ClassId, u16), BTreeSet<ClassId>> = HashMap::new();
    let mut mod_ns: HashMap<ModuleSlotRef, BTreeSet<ClassId>> = HashMap::new();
    let mut mod_ns_conts: HashMap<ModuleSlotRef, BTreeSet<ClassId>> = HashMap::new();
    let mut global_ns: HashMap<Sym, BTreeSet<ClassId>> = HashMap::new();
    let mut global_ns_conts: HashMap<Sym, BTreeSet<ClassId>> = HashMap::new();
    let mut all_globals_ns: BTreeSet<ClassId> = BTreeSet::new();
    let mut all_globals_ns_cont: BTreeSet<ClassId> = BTreeSet::new();
    let mut container_elems: HashMap<ValueId, BTreeSet<ValueId>> = HashMap::new();
    let mut site_elems: HashMap<InstId, BTreeSet<ValueId>> = HashMap::new();
    let mut lex_elems: HashMap<(u32, u16), BTreeSet<ValueId>> = HashMap::new();
    let mut unmapped_lex_elems: HashMap<(ClassId, u16), BTreeSet<ValueId>> = HashMap::new();
    let mut mod_elems: HashMap<ModuleSlotRef, BTreeSet<ValueId>> = HashMap::new();
    let mut global_elems: HashMap<Sym, BTreeSet<ValueId>> = HashMap::new();
    let mut all_globals_elems: BTreeSet<ValueId> = BTreeSet::new();
    let mut callable_vals: HashMap<ValueId, CallableSet> = HashMap::new();
    let mut container_callables: HashMap<ValueId, CallableSet> = HashMap::new();
    let mut site_callables: HashMap<InstId, CallableSet> = HashMap::new();
    let mut lex_callables: HashMap<(u32, u16), CallableSet> = HashMap::new();
    let mut unmapped_lex_callables: HashMap<(ClassId, u16), CallableSet> = HashMap::new();
    let mut mod_callables: HashMap<ModuleSlotRef, CallableSet> = HashMap::new();
    let mut global_callables: HashMap<Sym, CallableSet> = HashMap::new();
    let mut all_globals_callables: CallableSet = BTreeSet::new();
    let mut extra_callers: HashMap<FuncId, BTreeSet<InstId>> = HashMap::new();
    let mut func_excess_taint: Vec<ExcessArgTaint> = vec![ExcessArgTaint::default(); n_funcs];
    let mut reopened_calls: HashSet<InstId> = HashSet::new();

    for fd in &module.functions {
        for &b in &fd.blocks {
            let Some(bb) = module.block(b) else { continue };
            for &iid in &bb.insts {
                if site_is_pta_unmodeled_unsealed_new(module, callgraph, unsealed_ctors, iid)
                    && let Some(r) = module.inst(iid).and_then(|i| i.result)
                {
                    tainted_inst_vals.insert(r);
                }
            }
        }
    }

    let is_container_alloc_site = |site_iid: InstId| -> bool {
        matches!(
            module.inst(site_iid).map(|i| &i.op),
            Some(
                Op::AllocArray { .. }
                    | Op::AllocObject { .. }
                    | Op::NewObject { .. }
                    | Op::NewArray { .. }
                    | Op::CreateObjectWithExcludedKeys { .. }
                    | Op::GetUnmappedArgs
                    | Op::CopyRestArgs { .. }
            )
        )
    };

    let mark_container = |v: ValueId,
                          at_iid: InstId,
                          containers: &mut HashSet<ValueId>,
                          pta_sites: &mut HashSet<InstId>|
     -> bool {
        let mut ch = containers.insert(v);
        let pv = peel_movs(module, v);
        ch |= containers.insert(pv);
        if let Some(ValueDef::Inst(di)) = module.value(pv).map(|val| val.def)
            && is_container_alloc_site(di)
        {
            ch |= pta_sites.insert(di);
        }
        if let Some(sites) = oracle
            .known_sites_ignoring_unknown(v, at_iid)
            .or_else(|| oracle.may_sites_at(v, at_iid))
        {
            for s in sites.iter() {
                if is_container_alloc_site(s) {
                    ch |= pta_sites.insert(s);
                }
            }
        }
        ch
    };

    let is_container_tainted = |v: ValueId,
                                at_iid: InstId,
                                containers: &HashSet<ValueId>,
                                pta_sites: &HashSet<InstId>|
     -> bool {
        let pv = peel_movs(module, v);
        if containers.contains(&v) || containers.contains(&pv) {
            return true;
        }
        if pta_sites.is_empty() {
            return false;
        }
        if let Some(ValueDef::Inst(di)) = module.value(pv).map(|val| val.def)
            && pta_sites.contains(&di)
        {
            return true;
        }
        oracle
            .known_sites_ignoring_unknown(v, at_iid)
            .or_else(|| oracle.may_sites_at(v, at_iid))
            .is_some_and(|sites| sites.iter().any(|s| pta_sites.contains(&s)))
    };

    let mark_ns_container = |v: ValueId,
                             at_iid: InstId,
                             cids: &BTreeSet<ClassId>,
                             containers: &mut HashMap<ValueId, BTreeSet<ClassId>>,
                             pta_sites: &mut HashMap<InstId, BTreeSet<ClassId>>|
     -> bool {
        if cids.is_empty() {
            return false;
        }
        let mut ch = extend_cids(containers.entry(v).or_default(), cids);
        let pv = peel_movs(module, v);
        if pv != v {
            ch |= extend_cids(containers.entry(pv).or_default(), cids);
        }
        if let Some(ValueDef::Inst(di)) = module.value(pv).map(|val| val.def)
            && is_container_alloc_site(di)
        {
            ch |= extend_cids(pta_sites.entry(di).or_default(), cids);
        }
        if let Some(sites) = oracle
            .known_sites_ignoring_unknown(v, at_iid)
            .or_else(|| oracle.may_sites_at(v, at_iid))
        {
            for s in sites.iter() {
                if is_container_alloc_site(s) {
                    ch |= extend_cids(pta_sites.entry(s).or_default(), cids);
                }
            }
        }
        ch
    };

    let container_ns_cids = |v: ValueId,
                             at_iid: InstId,
                             containers: &HashMap<ValueId, BTreeSet<ClassId>>,
                             pta_sites: &HashMap<InstId, BTreeSet<ClassId>>|
     -> BTreeSet<ClassId> {
        let mut out = BTreeSet::new();
        let pv = peel_movs(module, v);
        if let Some(cids) = containers.get(&v) {
            out.extend(cids.iter().copied());
        }
        if pv != v
            && let Some(cids) = containers.get(&pv)
        {
            out.extend(cids.iter().copied());
        }
        if !pta_sites.is_empty() {
            if let Some(ValueDef::Inst(di)) = module.value(pv).map(|val| val.def)
                && let Some(cids) = pta_sites.get(&di)
            {
                out.extend(cids.iter().copied());
            }
            if let Some(sites) = oracle
                .known_sites_ignoring_unknown(v, at_iid)
                .or_else(|| oracle.may_sites_at(v, at_iid))
            {
                for s in sites.iter() {
                    if let Some(cids) = pta_sites.get(&s) {
                        out.extend(cids.iter().copied());
                    }
                }
            }
        }
        out
    };

    let mark_container_elems = |v: ValueId,
                                at_iid: InstId,
                                elems: &BTreeSet<ValueId>,
                                containers: &mut HashMap<ValueId, BTreeSet<ValueId>>,
                                pta_sites: &mut HashMap<InstId, BTreeSet<ValueId>>|
     -> bool {
        if elems.is_empty() {
            return false;
        }
        let mut ch = extend_vals(containers.entry(v).or_default(), elems);
        let pv = peel_movs(module, v);
        if pv != v {
            ch |= extend_vals(containers.entry(pv).or_default(), elems);
        }
        if let Some(ValueDef::Inst(di)) = module.value(pv).map(|val| val.def)
            && is_container_alloc_site(di)
        {
            ch |= extend_vals(pta_sites.entry(di).or_default(), elems);
        }
        if let Some(sites) = oracle
            .known_sites_ignoring_unknown(v, at_iid)
            .or_else(|| oracle.may_sites_at(v, at_iid))
        {
            for s in sites.iter() {
                if is_container_alloc_site(s) {
                    ch |= extend_vals(pta_sites.entry(s).or_default(), elems);
                }
            }
        }
        ch
    };

    let mark_single_elem = |v: ValueId,
                            at_iid: InstId,
                            elem: ValueId,
                            containers: &mut HashMap<ValueId, BTreeSet<ValueId>>,
                            pta_sites: &mut HashMap<InstId, BTreeSet<ValueId>>|
     -> bool {
        let mut s = BTreeSet::new();
        s.insert(elem);
        let pe = peel_movs(module, elem);
        if pe != elem {
            s.insert(pe);
        }
        mark_container_elems(v, at_iid, &s, containers, pta_sites)
    };

    let lookup_container_elems = |v: ValueId,
                                  at_iid: InstId,
                                  containers: &HashMap<ValueId, BTreeSet<ValueId>>,
                                  pta_sites: &HashMap<InstId, BTreeSet<ValueId>>|
     -> BTreeSet<ValueId> {
        let mut out = BTreeSet::new();
        let pv = peel_movs(module, v);
        if let Some(els) = containers.get(&v) {
            out.extend(els.iter().copied());
        }
        if pv != v
            && let Some(els) = containers.get(&pv)
        {
            out.extend(els.iter().copied());
        }
        if !pta_sites.is_empty() {
            if let Some(ValueDef::Inst(di)) = module.value(pv).map(|val| val.def)
                && let Some(els) = pta_sites.get(&di)
            {
                out.extend(els.iter().copied());
            }
            if let Some(sites) = oracle
                .known_sites_ignoring_unknown(v, at_iid)
                .or_else(|| oracle.may_sites_at(v, at_iid))
            {
                for s in sites.iter() {
                    if let Some(els) = pta_sites.get(&s) {
                        out.extend(els.iter().copied());
                    }
                }
            }
        }
        out
    };

    let mark_callable_container = |v: ValueId,
                                   at_iid: InstId,
                                   cals: &CallableSet,
                                   containers: &mut HashMap<ValueId, CallableSet>,
                                   pta_sites: &mut HashMap<InstId, CallableSet>|
     -> bool {
        if cals.is_empty() {
            return false;
        }
        let mut ch = extend_callables(containers.entry(v).or_default(), cals);
        let pv = peel_movs(module, v);
        if pv != v {
            ch |= extend_callables(containers.entry(pv).or_default(), cals);
        }
        if let Some(ValueDef::Inst(di)) = module.value(pv).map(|val| val.def)
            && is_container_alloc_site(di)
        {
            ch |= extend_callables(pta_sites.entry(di).or_default(), cals);
        }
        if let Some(sites) = oracle
            .known_sites_ignoring_unknown(v, at_iid)
            .or_else(|| oracle.may_sites_at(v, at_iid))
        {
            for s in sites.iter() {
                if is_container_alloc_site(s) {
                    ch |= extend_callables(pta_sites.entry(s).or_default(), cals);
                }
            }
        }
        ch
    };

    let mark_carrier = |v: ValueId, containers: &mut HashSet<ValueId>| -> bool {
        let mut ch = containers.insert(v);
        let pv = peel_movs(module, v);
        if pv != v {
            ch |= containers.insert(pv);
        }
        ch
    };

    let mark_ns_carrier = |v: ValueId,
                           cids: &BTreeSet<ClassId>,
                           containers: &mut HashMap<ValueId, BTreeSet<ClassId>>|
     -> bool {
        if cids.is_empty() {
            return false;
        }
        let mut ch = extend_cids(containers.entry(v).or_default(), cids);
        let pv = peel_movs(module, v);
        if pv != v {
            ch |= extend_cids(containers.entry(pv).or_default(), cids);
        }
        ch
    };

    let mark_elems_carrier = |v: ValueId,
                              elems: &BTreeSet<ValueId>,
                              containers: &mut HashMap<ValueId, BTreeSet<ValueId>>|
     -> bool {
        if elems.is_empty() {
            return false;
        }
        let mut ch = extend_vals(containers.entry(v).or_default(), elems);
        let pv = peel_movs(module, v);
        if pv != v {
            ch |= extend_vals(containers.entry(pv).or_default(), elems);
        }
        ch
    };

    let mark_callable_carrier =
        |v: ValueId, cals: &CallableSet, containers: &mut HashMap<ValueId, CallableSet>| -> bool {
            if cals.is_empty() {
                return false;
            }
            let mut ch = extend_callables(containers.entry(v).or_default(), cals);
            let pv = peel_movs(module, v);
            if pv != v {
                ch |= extend_callables(containers.entry(pv).or_default(), cals);
            }
            ch
        };

    let lookup_container_callables = |v: ValueId,
                                      at_iid: InstId,
                                      containers: &HashMap<ValueId, CallableSet>,
                                      pta_sites: &HashMap<InstId, CallableSet>|
     -> CallableSet {
        let mut out = BTreeSet::new();
        let pv = peel_movs(module, v);
        if let Some(cals) = containers.get(&v) {
            out.extend(cals.iter().copied());
        }
        if pv != v
            && let Some(cals) = containers.get(&pv)
        {
            out.extend(cals.iter().copied());
        }
        if !pta_sites.is_empty() {
            if let Some(ValueDef::Inst(di)) = module.value(pv).map(|val| val.def)
                && let Some(cals) = pta_sites.get(&di)
            {
                out.extend(cals.iter().copied());
            }
            if let Some(sites) = oracle
                .known_sites_ignoring_unknown(v, at_iid)
                .or_else(|| oracle.may_sites_at(v, at_iid))
            {
                for s in sites.iter() {
                    if let Some(cals) = pta_sites.get(&s) {
                        out.extend(cals.iter().copied());
                    }
                }
            }
        }
        out
    };

    let resolve_target_funcs = |v: ValueId,
                                at_iid: InstId,
                                callable_vals: &HashMap<ValueId, CallableSet>|
     -> CallableSet {
        let mut out = BTreeSet::new();
        if let Some(cals) = callable_vals.get(&v) {
            out.extend(cals.iter().copied());
        }
        let pv = peel_movs(module, v);
        if pv != v
            && let Some(cals) = callable_vals.get(&pv)
        {
            out.extend(cals.iter().copied());
        }
        if let Some(fid) = peel_closure_func_val(module, v) {
            out.insert((fid, false));
        }
        match module.value(pv).map(|val| val.def) {
            Some(ValueDef::Inst(di)) => {
                if let Some(fid) = inst_defined_func(module, di) {
                    out.insert((fid, false));
                }
            }
            Some(ValueDef::Const(mcid)) => {
                if let Some(ConstView::MethodRef { func, .. }) = module.consts.get(mcid) {
                    out.insert((func, false));
                }
            }
            _ => {}
        }
        if let Some(sites) = oracle
            .known_sites_ignoring_unknown(v, at_iid)
            .or_else(|| oracle.may_sites_at(v, at_iid))
        {
            for s in sites.iter() {
                if let Some(fid) = inst_defined_func(module, s) {
                    out.insert((fid, false));
                }
                if let Some(sr) = module.inst(s).and_then(|i| i.result)
                    && let Some(cals) = callable_vals.get(&sr)
                {
                    out.extend(cals.iter().copied());
                }
            }
        }
        out
    };

    let max_rounds = n_funcs.clamp(64, 512);
    let mut converged = false;
    for round in 0..max_rounds {
        let mut changed = false;
        let rev = round % 2 == 1;
        for step in 0..n_funcs {
            let fi = if rev { n_funcs - 1 - step } else { step };
            let fd = &module.functions[fi];
            if fd.is_bodyless() || fd.blocks.is_empty() {
                continue;
            }
            let fid = FuncId::new(fi as u32);
            let g_carriers = &func_global_carriers[fi];
            let is_gobj =
                |v: ValueId| g_carriers.contains(&v) || g_carriers.contains(&peel_movs(module, v));
            for &b in &fd.blocks {
                let Some(bb) = module.block(b) else { continue };
                for &iid in &bb.insts {
                    let Some(inst) = module.inst(iid) else {
                        continue;
                    };
                    match &inst.op {
                        Op::DefineFunc { body, .. } => {
                            if let Some(r) = inst.result {
                                changed |=
                                    callable_vals.entry(r).or_default().insert((*body, false));
                            }
                        }
                        Op::AllocClosure { func } => {
                            if let Some(r) = inst.result {
                                let mut cals = resolve_target_funcs(*func, iid, &callable_vals);
                                if let Some(fid) = peel_closure_func_val(module, r) {
                                    cals.insert((fid, false));
                                }
                                if !cals.is_empty() {
                                    changed |= extend_callables(
                                        callable_vals.entry(r).or_default(),
                                        &cals,
                                    );
                                }
                            }
                        }
                        Op::DefineClass(cls) | Op::DefineSendableClass(cls) => {
                            if let Some(r) = inst.result {
                                changed |= callable_vals
                                    .entry(r)
                                    .or_default()
                                    .insert((cls.ctor, false));
                            }
                        }
                        Op::DefineMethod { object, func, .. } => {
                            let cals = resolve_target_funcs(*func, iid, &callable_vals);
                            if !cals.is_empty() {
                                if let Some(r) = inst.result {
                                    changed |= extend_callables(
                                        callable_vals.entry(r).or_default(),
                                        &cals,
                                    );
                                }
                                changed |= mark_callable_container(
                                    *object,
                                    iid,
                                    &cals,
                                    &mut container_callables,
                                    &mut site_callables,
                                );
                            }
                            changed |= mark_single_elem(
                                *object,
                                iid,
                                *func,
                                &mut container_elems,
                                &mut site_elems,
                            );
                        }
                        Op::AllocObject { shape }
                        | Op::AllocArray {
                            shape: Some(shape), ..
                        } => {
                            if let Some(r) = inst.result {
                                let mut refs = Vec::new();
                                module.consts.collect_method_refs(*shape, &mut refs);
                                if !refs.is_empty() {
                                    let cals: CallableSet =
                                        refs.into_iter().map(|f| (f, false)).collect();
                                    changed |= mark_callable_container(
                                        r,
                                        iid,
                                        &cals,
                                        &mut container_callables,
                                        &mut site_callables,
                                    );
                                }
                            }
                        }
                        Op::GetModuleNamespace { index } => {
                            if let Some(r) = inst.result
                                && let Some(ncid) = links.namespace_target(fd.class_id, *index)
                            {
                                changed |= ns_vals.entry(r).or_default().insert(ncid);
                            }
                        }
                        Op::Mov { src }
                        | Op::ThrowUndefinedIfHole { value: src, .. }
                        | Op::ThrowUndefinedIfHoleWithName { value: src, .. } => {
                            if let Some(r) = inst.result {
                                if tainted_inst_vals.contains(src) {
                                    changed |= tainted_inst_vals.insert(r);
                                }
                                if tainted_vals.contains(src) {
                                    changed |= tainted_vals.insert(r);
                                }
                                if is_container_tainted(*src, iid, &val_containers, &val_pta_sites)
                                {
                                    changed |= val_containers.insert(r);
                                }
                                if is_container_tainted(
                                    *src,
                                    iid,
                                    &inst_containers,
                                    &inst_pta_sites,
                                ) {
                                    changed |= inst_containers.insert(r);
                                }
                                let src_ns = lookup_ns_cids(&ns_vals, module, *src);
                                if !src_ns.is_empty() {
                                    changed |= extend_cids(ns_vals.entry(r).or_default(), &src_ns);
                                }
                                let src_nsc =
                                    container_ns_cids(*src, iid, &ns_containers, &ns_pta_sites);
                                if !src_nsc.is_empty() {
                                    changed |=
                                        extend_cids(ns_containers.entry(r).or_default(), &src_nsc);
                                }
                                let src_el = lookup_container_elems(
                                    *src,
                                    iid,
                                    &container_elems,
                                    &site_elems,
                                );
                                if !src_el.is_empty() {
                                    changed |=
                                        extend_vals(container_elems.entry(r).or_default(), &src_el);
                                }
                                let src_cals = resolve_target_funcs(*src, iid, &callable_vals);
                                if !src_cals.is_empty() {
                                    changed |= extend_callables(
                                        callable_vals.entry(r).or_default(),
                                        &src_cals,
                                    );
                                }
                                let src_ccals = lookup_container_callables(
                                    *src,
                                    iid,
                                    &container_callables,
                                    &site_callables,
                                );
                                if !src_ccals.is_empty() {
                                    changed |= extend_callables(
                                        container_callables.entry(r).or_default(),
                                        &src_ccals,
                                    );
                                }
                            }
                        }
                        Op::Phi { entries } => {
                            if let Some(r) = inst.result {
                                let mut phi_ns = BTreeSet::new();
                                let mut phi_nsc = BTreeSet::new();
                                let mut phi_el = BTreeSet::new();
                                let mut phi_cals = BTreeSet::new();
                                let mut phi_ccals = BTreeSet::new();
                                for entry in entries {
                                    if edge_is_pruned_exceptional(module, &entry.edge) {
                                        continue;
                                    }
                                    if tainted_inst_vals.contains(&entry.value) {
                                        changed |= tainted_inst_vals.insert(r);
                                    }
                                    if tainted_vals.contains(&entry.value) {
                                        changed |= tainted_vals.insert(r);
                                    }
                                    if is_container_tainted(
                                        entry.value,
                                        iid,
                                        &val_containers,
                                        &val_pta_sites,
                                    ) {
                                        changed |= val_containers.insert(r);
                                    }
                                    if is_container_tainted(
                                        entry.value,
                                        iid,
                                        &inst_containers,
                                        &inst_pta_sites,
                                    ) {
                                        changed |= inst_containers.insert(r);
                                    }
                                    let ens = lookup_ns_cids(&ns_vals, module, entry.value);
                                    phi_ns.extend(ens);
                                    let ensc = container_ns_cids(
                                        entry.value,
                                        iid,
                                        &ns_containers,
                                        &ns_pta_sites,
                                    );
                                    phi_nsc.extend(ensc);
                                    phi_el.extend(lookup_container_elems(
                                        entry.value,
                                        iid,
                                        &container_elems,
                                        &site_elems,
                                    ));
                                    phi_cals.extend(resolve_target_funcs(
                                        entry.value,
                                        iid,
                                        &callable_vals,
                                    ));
                                    phi_ccals.extend(lookup_container_callables(
                                        entry.value,
                                        iid,
                                        &container_callables,
                                        &site_callables,
                                    ));
                                }
                                if !phi_ns.is_empty() {
                                    changed |= extend_cids(ns_vals.entry(r).or_default(), &phi_ns);
                                }
                                if !phi_nsc.is_empty() {
                                    changed |=
                                        extend_cids(ns_containers.entry(r).or_default(), &phi_nsc);
                                }
                                if !phi_el.is_empty() {
                                    changed |=
                                        extend_vals(container_elems.entry(r).or_default(), &phi_el);
                                }
                                if !phi_cals.is_empty() {
                                    changed |= extend_callables(
                                        callable_vals.entry(r).or_default(),
                                        &phi_cals,
                                    );
                                }
                                if !phi_ccals.is_empty() {
                                    changed |= extend_callables(
                                        container_callables.entry(r).or_default(),
                                        &phi_ccals,
                                    );
                                }
                            }
                        }
                        Op::LoadProp { object, name } => {
                            let Some(r) = inst.result else { continue };
                            let obj_ns = lookup_ns_cids(&ns_vals, module, *object);
                            for ncid in obj_ns {
                                if let Some(slots) =
                                    links.namespace_exports(ncid).and_then(|m| m.get(name))
                                {
                                    for sr in slots {
                                        if tainted_mod_vals.contains(sr) {
                                            changed |= tainted_vals.insert(r);
                                        }
                                        if tainted_mod_insts.contains(sr) {
                                            changed |= tainted_inst_vals.insert(r);
                                        }
                                        if tainted_mod_val_conts.contains(sr) {
                                            changed |= mark_container(
                                                r,
                                                iid,
                                                &mut val_containers,
                                                &mut val_pta_sites,
                                            );
                                        }
                                        if tainted_mod_inst_conts.contains(sr) {
                                            changed |= mark_container(
                                                r,
                                                iid,
                                                &mut inst_containers,
                                                &mut inst_pta_sites,
                                            );
                                        }
                                        if let Some(mns) = mod_ns.get(sr) {
                                            changed |=
                                                extend_cids(ns_vals.entry(r).or_default(), mns);
                                        }
                                        if let Some(mnsc) = mod_ns_conts.get(sr) {
                                            changed |= mark_ns_container(
                                                r,
                                                iid,
                                                mnsc,
                                                &mut ns_containers,
                                                &mut ns_pta_sites,
                                            );
                                        }
                                        if let Some(mcals) = mod_callables.get(sr) {
                                            changed |= extend_callables(
                                                callable_vals.entry(r).or_default(),
                                                mcals,
                                            );
                                        }
                                        if let Some(mels) = mod_elems.get(sr) {
                                            changed |= mark_container_elems(
                                                r,
                                                iid,
                                                mels,
                                                &mut container_elems,
                                                &mut site_elems,
                                            );
                                        }
                                    }
                                }
                                if let Some(sub_cids) =
                                    links.namespace_submodules(ncid).and_then(|m| m.get(name))
                                {
                                    let dst = ns_vals.entry(r).or_default();
                                    for &scid in sub_cids {
                                        changed |= dst.insert(scid);
                                    }
                                }
                            }
                            if receiver_may_hit_unsealed_ctor(
                                module,
                                callgraph,
                                oracle,
                                unsealed_ctors,
                                &tainted_inst_vals,
                                *object,
                                iid,
                            ) {
                                changed |= tainted_vals.insert(r);
                            }
                            if is_gobj(*object) {
                                if all_globals_val_tainted || tainted_global_vals.contains(name) {
                                    changed |= tainted_vals.insert(r);
                                }
                                if all_globals_inst_tainted || tainted_global_insts.contains(name) {
                                    changed |= tainted_inst_vals.insert(r);
                                }
                                if all_globals_val_cont_tainted
                                    || tainted_global_val_conts.contains(name)
                                {
                                    changed |= mark_container(
                                        r,
                                        iid,
                                        &mut val_containers,
                                        &mut val_pta_sites,
                                    );
                                }
                                if all_globals_inst_cont_tainted
                                    || tainted_global_inst_conts.contains(name)
                                {
                                    changed |= mark_container(
                                        r,
                                        iid,
                                        &mut inst_containers,
                                        &mut inst_pta_sites,
                                    );
                                }
                                if !all_globals_ns.is_empty() {
                                    changed |=
                                        extend_cids(ns_vals.entry(r).or_default(), &all_globals_ns);
                                }
                                if let Some(gns) = global_ns.get(name) {
                                    changed |= extend_cids(ns_vals.entry(r).or_default(), gns);
                                }
                                if !all_globals_ns_cont.is_empty() {
                                    changed |= mark_ns_container(
                                        r,
                                        iid,
                                        &all_globals_ns_cont,
                                        &mut ns_containers,
                                        &mut ns_pta_sites,
                                    );
                                }
                                if let Some(gnsc) = global_ns_conts.get(name) {
                                    changed |= mark_ns_container(
                                        r,
                                        iid,
                                        gnsc,
                                        &mut ns_containers,
                                        &mut ns_pta_sites,
                                    );
                                }
                                if !all_globals_callables.is_empty() {
                                    changed |= extend_callables(
                                        callable_vals.entry(r).or_default(),
                                        &all_globals_callables,
                                    );
                                }
                                if let Some(gcals) = global_callables.get(name) {
                                    changed |= extend_callables(
                                        callable_vals.entry(r).or_default(),
                                        gcals,
                                    );
                                }
                                if !all_globals_elems.is_empty() {
                                    changed |= mark_container_elems(
                                        r,
                                        iid,
                                        &all_globals_elems,
                                        &mut container_elems,
                                        &mut site_elems,
                                    );
                                }
                                if let Some(gels) = global_elems.get(name) {
                                    changed |= mark_container_elems(
                                        r,
                                        iid,
                                        gels,
                                        &mut container_elems,
                                        &mut site_elems,
                                    );
                                }
                            }
                            if is_container_tainted(*object, iid, &val_containers, &val_pta_sites) {
                                changed |= tainted_vals.insert(r);
                                changed |= val_containers.insert(r);
                            }
                            if is_container_tainted(*object, iid, &inst_containers, &inst_pta_sites)
                            {
                                changed |= tainted_inst_vals.insert(r);
                                changed |= inst_containers.insert(r);
                            }
                            let c_ns =
                                container_ns_cids(*object, iid, &ns_containers, &ns_pta_sites);
                            if !c_ns.is_empty() {
                                changed |= extend_cids(ns_vals.entry(r).or_default(), &c_ns);
                                changed |= extend_cids(ns_containers.entry(r).or_default(), &c_ns);
                            }
                            let c_cals = lookup_container_callables(
                                *object,
                                iid,
                                &container_callables,
                                &site_callables,
                            );
                            if !c_cals.is_empty() {
                                changed |=
                                    extend_callables(callable_vals.entry(r).or_default(), &c_cals);
                                changed |= extend_callables(
                                    container_callables.entry(r).or_default(),
                                    &c_cals,
                                );
                            }
                            let obj_els =
                                lookup_container_elems(*object, iid, &container_elems, &site_elems);
                            if !obj_els.is_empty() {
                                let mut nested_els = BTreeSet::new();
                                for ev in obj_els {
                                    nested_els.extend(lookup_container_elems(
                                        ev,
                                        iid,
                                        &container_elems,
                                        &site_elems,
                                    ));
                                }
                                if !nested_els.is_empty() {
                                    changed |= extend_vals(
                                        container_elems.entry(r).or_default(),
                                        &nested_els,
                                    );
                                }
                            }
                        }
                        Op::LoadPropDyn { object, key } => {
                            let Some(r) = inst.result else { continue };
                            let fk = classify_dyn_prop_key(module, *key);
                            let obj_ns = lookup_ns_cids(&ns_vals, module, *object);
                            for ncid in obj_ns {
                                match fk {
                                    FieldKey::Named(s) => {
                                        if let Some(slots) =
                                            links.namespace_exports(ncid).and_then(|m| m.get(&s))
                                        {
                                            for sr in slots {
                                                if tainted_mod_vals.contains(sr) {
                                                    changed |= tainted_vals.insert(r);
                                                }
                                                if tainted_mod_insts.contains(sr) {
                                                    changed |= tainted_inst_vals.insert(r);
                                                }
                                                if tainted_mod_val_conts.contains(sr) {
                                                    changed |= mark_container(
                                                        r,
                                                        iid,
                                                        &mut val_containers,
                                                        &mut val_pta_sites,
                                                    );
                                                }
                                                if tainted_mod_inst_conts.contains(sr) {
                                                    changed |= mark_container(
                                                        r,
                                                        iid,
                                                        &mut inst_containers,
                                                        &mut inst_pta_sites,
                                                    );
                                                }
                                                if let Some(mns) = mod_ns.get(sr) {
                                                    changed |= extend_cids(
                                                        ns_vals.entry(r).or_default(),
                                                        mns,
                                                    );
                                                }
                                                if let Some(mnsc) = mod_ns_conts.get(sr) {
                                                    changed |= mark_ns_container(
                                                        r,
                                                        iid,
                                                        mnsc,
                                                        &mut ns_containers,
                                                        &mut ns_pta_sites,
                                                    );
                                                }
                                                if let Some(mcals) = mod_callables.get(sr) {
                                                    changed |= extend_callables(
                                                        callable_vals.entry(r).or_default(),
                                                        mcals,
                                                    );
                                                }
                                                if let Some(mels) = mod_elems.get(sr) {
                                                    changed |= mark_container_elems(
                                                        r,
                                                        iid,
                                                        mels,
                                                        &mut container_elems,
                                                        &mut site_elems,
                                                    );
                                                }
                                            }
                                        }
                                        if let Some(sub_cids) =
                                            links.namespace_submodules(ncid).and_then(|m| m.get(&s))
                                        {
                                            let dst = ns_vals.entry(r).or_default();
                                            for &scid in sub_cids {
                                                changed |= dst.insert(scid);
                                            }
                                        }
                                    }
                                    FieldKey::AnyIndex | FieldKey::AnyDynamic => {
                                        if let Some(exp_map) = links.namespace_exports(ncid) {
                                            for sr in exp_map.values().flatten() {
                                                if tainted_mod_vals.contains(sr) {
                                                    changed |= tainted_vals.insert(r);
                                                }
                                                if tainted_mod_insts.contains(sr) {
                                                    changed |= tainted_inst_vals.insert(r);
                                                }
                                                if tainted_mod_val_conts.contains(sr) {
                                                    changed |= mark_container(
                                                        r,
                                                        iid,
                                                        &mut val_containers,
                                                        &mut val_pta_sites,
                                                    );
                                                }
                                                if tainted_mod_inst_conts.contains(sr) {
                                                    changed |= mark_container(
                                                        r,
                                                        iid,
                                                        &mut inst_containers,
                                                        &mut inst_pta_sites,
                                                    );
                                                }
                                                if let Some(mns) = mod_ns.get(sr) {
                                                    changed |= extend_cids(
                                                        ns_vals.entry(r).or_default(),
                                                        mns,
                                                    );
                                                }
                                                if let Some(mnsc) = mod_ns_conts.get(sr) {
                                                    changed |= mark_ns_container(
                                                        r,
                                                        iid,
                                                        mnsc,
                                                        &mut ns_containers,
                                                        &mut ns_pta_sites,
                                                    );
                                                }
                                                if let Some(mcals) = mod_callables.get(sr) {
                                                    changed |= extend_callables(
                                                        callable_vals.entry(r).or_default(),
                                                        mcals,
                                                    );
                                                }
                                                if let Some(mels) = mod_elems.get(sr) {
                                                    changed |= mark_container_elems(
                                                        r,
                                                        iid,
                                                        mels,
                                                        &mut container_elems,
                                                        &mut site_elems,
                                                    );
                                                }
                                            }
                                        }
                                        if let Some(sub_map) = links.namespace_submodules(ncid) {
                                            let dst = ns_vals.entry(r).or_default();
                                            for &scid in sub_map.values().flatten() {
                                                changed |= dst.insert(scid);
                                            }
                                        }
                                    }
                                }
                            }
                            if receiver_may_hit_unsealed_ctor(
                                module,
                                callgraph,
                                oracle,
                                unsealed_ctors,
                                &tainted_inst_vals,
                                *object,
                                iid,
                            ) {
                                changed |= tainted_vals.insert(r);
                            }
                            if is_gobj(*object) {
                                match fk {
                                    FieldKey::Named(s) => {
                                        if all_globals_val_tainted
                                            || tainted_global_vals.contains(&s)
                                        {
                                            changed |= tainted_vals.insert(r);
                                        }
                                        if all_globals_inst_tainted
                                            || tainted_global_insts.contains(&s)
                                        {
                                            changed |= tainted_inst_vals.insert(r);
                                        }
                                        if all_globals_val_cont_tainted
                                            || tainted_global_val_conts.contains(&s)
                                        {
                                            changed |= mark_container(
                                                r,
                                                iid,
                                                &mut val_containers,
                                                &mut val_pta_sites,
                                            );
                                        }
                                        if all_globals_inst_cont_tainted
                                            || tainted_global_inst_conts.contains(&s)
                                        {
                                            changed |= mark_container(
                                                r,
                                                iid,
                                                &mut inst_containers,
                                                &mut inst_pta_sites,
                                            );
                                        }
                                        if !all_globals_ns.is_empty() {
                                            changed |= extend_cids(
                                                ns_vals.entry(r).or_default(),
                                                &all_globals_ns,
                                            );
                                        }
                                        if let Some(gns) = global_ns.get(&s) {
                                            changed |=
                                                extend_cids(ns_vals.entry(r).or_default(), gns);
                                        }
                                        if !all_globals_ns_cont.is_empty() {
                                            changed |= mark_ns_container(
                                                r,
                                                iid,
                                                &all_globals_ns_cont,
                                                &mut ns_containers,
                                                &mut ns_pta_sites,
                                            );
                                        }
                                        if let Some(gnsc) = global_ns_conts.get(&s) {
                                            changed |= mark_ns_container(
                                                r,
                                                iid,
                                                gnsc,
                                                &mut ns_containers,
                                                &mut ns_pta_sites,
                                            );
                                        }
                                        if !all_globals_callables.is_empty() {
                                            changed |= extend_callables(
                                                callable_vals.entry(r).or_default(),
                                                &all_globals_callables,
                                            );
                                        }
                                        if let Some(gcals) = global_callables.get(&s) {
                                            changed |= extend_callables(
                                                callable_vals.entry(r).or_default(),
                                                gcals,
                                            );
                                        }
                                        if !all_globals_elems.is_empty() {
                                            changed |= mark_container_elems(
                                                r,
                                                iid,
                                                &all_globals_elems,
                                                &mut container_elems,
                                                &mut site_elems,
                                            );
                                        }
                                        if let Some(gels) = global_elems.get(&s) {
                                            changed |= mark_container_elems(
                                                r,
                                                iid,
                                                gels,
                                                &mut container_elems,
                                                &mut site_elems,
                                            );
                                        }
                                    }
                                    FieldKey::AnyIndex | FieldKey::AnyDynamic => {
                                        if all_globals_val_tainted
                                            || !tainted_global_vals.is_empty()
                                        {
                                            changed |= tainted_vals.insert(r);
                                        }
                                        if all_globals_inst_tainted
                                            || !tainted_global_insts.is_empty()
                                        {
                                            changed |= tainted_inst_vals.insert(r);
                                        }
                                        if all_globals_val_cont_tainted
                                            || !tainted_global_val_conts.is_empty()
                                        {
                                            changed |= mark_container(
                                                r,
                                                iid,
                                                &mut val_containers,
                                                &mut val_pta_sites,
                                            );
                                        }
                                        if all_globals_inst_cont_tainted
                                            || !tainted_global_inst_conts.is_empty()
                                        {
                                            changed |= mark_container(
                                                r,
                                                iid,
                                                &mut inst_containers,
                                                &mut inst_pta_sites,
                                            );
                                        }
                                        if !all_globals_ns.is_empty() || !global_ns.is_empty() {
                                            let dst = ns_vals.entry(r).or_default();
                                            changed |= extend_cids(dst, &all_globals_ns);
                                            for gns in global_ns.values() {
                                                changed |= extend_cids(dst, gns);
                                            }
                                        }
                                        if !all_globals_ns_cont.is_empty()
                                            || !global_ns_conts.is_empty()
                                        {
                                            let mut all_gnsc = all_globals_ns_cont.clone();
                                            for gnsc in global_ns_conts.values() {
                                                all_gnsc.extend(gnsc.iter().copied());
                                            }
                                            changed |= mark_ns_container(
                                                r,
                                                iid,
                                                &all_gnsc,
                                                &mut ns_containers,
                                                &mut ns_pta_sites,
                                            );
                                        }
                                        if !all_globals_callables.is_empty()
                                            || !global_callables.is_empty()
                                        {
                                            let dst = callable_vals.entry(r).or_default();
                                            changed |=
                                                extend_callables(dst, &all_globals_callables);
                                            for gcals in global_callables.values() {
                                                changed |= extend_callables(dst, gcals);
                                            }
                                        }
                                        if !all_globals_elems.is_empty() || !global_elems.is_empty()
                                        {
                                            let mut all_gels = all_globals_elems.clone();
                                            for gels in global_elems.values() {
                                                all_gels.extend(gels.iter().copied());
                                            }
                                            changed |= mark_container_elems(
                                                r,
                                                iid,
                                                &all_gels,
                                                &mut container_elems,
                                                &mut site_elems,
                                            );
                                        }
                                    }
                                }
                            }
                            if is_container_tainted(*object, iid, &val_containers, &val_pta_sites) {
                                changed |= tainted_vals.insert(r);
                                changed |= val_containers.insert(r);
                            }
                            if is_container_tainted(*object, iid, &inst_containers, &inst_pta_sites)
                            {
                                changed |= tainted_inst_vals.insert(r);
                                changed |= inst_containers.insert(r);
                            }
                            let c_ns =
                                container_ns_cids(*object, iid, &ns_containers, &ns_pta_sites);
                            if !c_ns.is_empty() {
                                changed |= extend_cids(ns_vals.entry(r).or_default(), &c_ns);
                                changed |= extend_cids(ns_containers.entry(r).or_default(), &c_ns);
                            }
                            let c_cals = lookup_container_callables(
                                *object,
                                iid,
                                &container_callables,
                                &site_callables,
                            );
                            if !c_cals.is_empty() {
                                changed |=
                                    extend_callables(callable_vals.entry(r).or_default(), &c_cals);
                                changed |= extend_callables(
                                    container_callables.entry(r).or_default(),
                                    &c_cals,
                                );
                            }
                            let obj_els =
                                lookup_container_elems(*object, iid, &container_elems, &site_elems);
                            if !obj_els.is_empty() {
                                let mut nested_els = BTreeSet::new();
                                for ev in obj_els {
                                    nested_els.extend(lookup_container_elems(
                                        ev,
                                        iid,
                                        &container_elems,
                                        &site_elems,
                                    ));
                                }
                                if !nested_els.is_empty() {
                                    changed |= extend_vals(
                                        container_elems.entry(r).or_default(),
                                        &nested_els,
                                    );
                                }
                            }
                        }
                        Op::LoadPropIdx { object, .. } => {
                            let Some(r) = inst.result else { continue };
                            let obj_ns = lookup_ns_cids(&ns_vals, module, *object);
                            for ncid in obj_ns {
                                if let Some(exp_map) = links.namespace_exports(ncid) {
                                    for sr in exp_map.values().flatten() {
                                        if tainted_mod_vals.contains(sr) {
                                            changed |= tainted_vals.insert(r);
                                        }
                                        if tainted_mod_insts.contains(sr) {
                                            changed |= tainted_inst_vals.insert(r);
                                        }
                                        if tainted_mod_val_conts.contains(sr) {
                                            changed |= mark_container(
                                                r,
                                                iid,
                                                &mut val_containers,
                                                &mut val_pta_sites,
                                            );
                                        }
                                        if tainted_mod_inst_conts.contains(sr) {
                                            changed |= mark_container(
                                                r,
                                                iid,
                                                &mut inst_containers,
                                                &mut inst_pta_sites,
                                            );
                                        }
                                        if let Some(mns) = mod_ns.get(sr) {
                                            changed |=
                                                extend_cids(ns_vals.entry(r).or_default(), mns);
                                        }
                                        if let Some(mnsc) = mod_ns_conts.get(sr) {
                                            changed |= mark_ns_container(
                                                r,
                                                iid,
                                                mnsc,
                                                &mut ns_containers,
                                                &mut ns_pta_sites,
                                            );
                                        }
                                        if let Some(mcals) = mod_callables.get(sr) {
                                            changed |= extend_callables(
                                                callable_vals.entry(r).or_default(),
                                                mcals,
                                            );
                                        }
                                        if let Some(mels) = mod_elems.get(sr) {
                                            changed |= mark_container_elems(
                                                r,
                                                iid,
                                                mels,
                                                &mut container_elems,
                                                &mut site_elems,
                                            );
                                        }
                                    }
                                }
                                if let Some(sub_map) = links.namespace_submodules(ncid) {
                                    let dst = ns_vals.entry(r).or_default();
                                    for &scid in sub_map.values().flatten() {
                                        changed |= dst.insert(scid);
                                    }
                                }
                            }
                            if receiver_may_hit_unsealed_ctor(
                                module,
                                callgraph,
                                oracle,
                                unsealed_ctors,
                                &tainted_inst_vals,
                                *object,
                                iid,
                            ) {
                                changed |= tainted_vals.insert(r);
                            }
                            if is_container_tainted(*object, iid, &val_containers, &val_pta_sites) {
                                changed |= tainted_vals.insert(r);
                                changed |= val_containers.insert(r);
                            }
                            if is_container_tainted(*object, iid, &inst_containers, &inst_pta_sites)
                            {
                                changed |= tainted_inst_vals.insert(r);
                                changed |= inst_containers.insert(r);
                            }
                            let c_ns =
                                container_ns_cids(*object, iid, &ns_containers, &ns_pta_sites);
                            if !c_ns.is_empty() {
                                changed |= extend_cids(ns_vals.entry(r).or_default(), &c_ns);
                                changed |= extend_cids(ns_containers.entry(r).or_default(), &c_ns);
                            }
                            let c_cals = lookup_container_callables(
                                *object,
                                iid,
                                &container_callables,
                                &site_callables,
                            );
                            if !c_cals.is_empty() {
                                changed |=
                                    extend_callables(callable_vals.entry(r).or_default(), &c_cals);
                                changed |= extend_callables(
                                    container_callables.entry(r).or_default(),
                                    &c_cals,
                                );
                            }
                            let obj_els =
                                lookup_container_elems(*object, iid, &container_elems, &site_elems);
                            if !obj_els.is_empty() {
                                let mut nested_els = BTreeSet::new();
                                for ev in obj_els {
                                    nested_els.extend(lookup_container_elems(
                                        ev,
                                        iid,
                                        &container_elems,
                                        &site_elems,
                                    ));
                                }
                                if !nested_els.is_empty() {
                                    changed |= extend_vals(
                                        container_elems.entry(r).or_default(),
                                        &nested_els,
                                    );
                                }
                            }
                        }
                        Op::LoadSuper { this_value, .. } => {
                            let Some(r) = inst.result else { continue };
                            if receiver_may_hit_unsealed_ctor(
                                module,
                                callgraph,
                                oracle,
                                unsealed_ctors,
                                &tainted_inst_vals,
                                *this_value,
                                iid,
                            ) {
                                changed |= tainted_vals.insert(r);
                            }
                        }
                        Op::PutLexVar {
                            slot, value, kind, ..
                        } => {
                            let tv = tainted_vals.contains(value);
                            let ti = tainted_inst_vals.contains(value);
                            let tvc =
                                is_container_tainted(*value, iid, &val_containers, &val_pta_sites);
                            let tic = is_container_tainted(
                                *value,
                                iid,
                                &inst_containers,
                                &inst_pta_sites,
                            );
                            let vns = lookup_ns_cids(&ns_vals, module, *value);
                            let vnsc =
                                container_ns_cids(*value, iid, &ns_containers, &ns_pta_sites);
                            let vcals = resolve_target_funcs(*value, iid, &callable_vals);
                            let vels =
                                lookup_container_elems(*value, iid, &container_elems, &site_elems);
                            if tv
                                || ti
                                || tvc
                                || tic
                                || !vns.is_empty()
                                || !vnsc.is_empty()
                                || !vcals.is_empty()
                                || !vels.is_empty()
                            {
                                let eids = static_lex_env.env_ids_at(iid);
                                if *kind == LexEnvKind::Patch || eids.is_empty() {
                                    if tv {
                                        changed |=
                                            tainted_unmapped_lex_vals.insert((fd.class_id, *slot));
                                    }
                                    if ti {
                                        changed |=
                                            tainted_unmapped_lex_insts.insert((fd.class_id, *slot));
                                    }
                                    if tvc {
                                        changed |= tainted_unmapped_lex_val_conts
                                            .insert((fd.class_id, *slot));
                                    }
                                    if tic {
                                        changed |= tainted_unmapped_lex_inst_conts
                                            .insert((fd.class_id, *slot));
                                    }
                                    if !vns.is_empty() {
                                        changed |= extend_cids(
                                            unmapped_lex_ns
                                                .entry((fd.class_id, *slot))
                                                .or_default(),
                                            &vns,
                                        );
                                    }
                                    if !vnsc.is_empty() {
                                        changed |= extend_cids(
                                            unmapped_lex_ns_conts
                                                .entry((fd.class_id, *slot))
                                                .or_default(),
                                            &vnsc,
                                        );
                                    }
                                    if !vcals.is_empty() {
                                        changed |= extend_callables(
                                            unmapped_lex_callables
                                                .entry((fd.class_id, *slot))
                                                .or_default(),
                                            &vcals,
                                        );
                                    }
                                    if !vels.is_empty() {
                                        changed |= extend_vals(
                                            unmapped_lex_elems
                                                .entry((fd.class_id, *slot))
                                                .or_default(),
                                            &vels,
                                        );
                                    }
                                } else {
                                    for &eid in eids {
                                        if tv {
                                            changed |= tainted_lex_vals.insert((eid, *slot));
                                        }
                                        if ti {
                                            changed |= tainted_lex_insts.insert((eid, *slot));
                                        }
                                        if tvc {
                                            changed |= tainted_lex_val_conts.insert((eid, *slot));
                                        }
                                        if tic {
                                            changed |= tainted_lex_inst_conts.insert((eid, *slot));
                                        }
                                        if !vns.is_empty() {
                                            changed |= extend_cids(
                                                lex_ns.entry((eid, *slot)).or_default(),
                                                &vns,
                                            );
                                        }
                                        if !vnsc.is_empty() {
                                            changed |= extend_cids(
                                                lex_ns_conts.entry((eid, *slot)).or_default(),
                                                &vnsc,
                                            );
                                        }
                                        if !vcals.is_empty() {
                                            changed |= extend_callables(
                                                lex_callables.entry((eid, *slot)).or_default(),
                                                &vcals,
                                            );
                                        }
                                        if !vels.is_empty() {
                                            changed |= extend_vals(
                                                lex_elems.entry((eid, *slot)).or_default(),
                                                &vels,
                                            );
                                        }
                                    }
                                }
                            }
                        }
                        Op::GetLexVar { slot, kind, .. } => {
                            let Some(r) = inst.result else { continue };
                            let eids = static_lex_env.env_ids_at(iid);
                            let unmapped = *kind == LexEnvKind::Patch || eids.is_empty();
                            let hit_val = tainted_unmapped_lex_vals.contains(&(fd.class_id, *slot))
                                || (unmapped && tainted_lex_vals.iter().any(|&(_, s)| s == *slot))
                                || eids
                                    .iter()
                                    .any(|&eid| tainted_lex_vals.contains(&(eid, *slot)));
                            let hit_inst = tainted_unmapped_lex_insts
                                .contains(&(fd.class_id, *slot))
                                || (unmapped && tainted_lex_insts.iter().any(|&(_, s)| s == *slot))
                                || eids
                                    .iter()
                                    .any(|&eid| tainted_lex_insts.contains(&(eid, *slot)));
                            let hit_val_cont = tainted_unmapped_lex_val_conts
                                .contains(&(fd.class_id, *slot))
                                || (unmapped
                                    && tainted_lex_val_conts.iter().any(|&(_, s)| s == *slot))
                                || eids
                                    .iter()
                                    .any(|&eid| tainted_lex_val_conts.contains(&(eid, *slot)));
                            let hit_inst_cont = tainted_unmapped_lex_inst_conts
                                .contains(&(fd.class_id, *slot))
                                || (unmapped
                                    && tainted_lex_inst_conts.iter().any(|&(_, s)| s == *slot))
                                || eids
                                    .iter()
                                    .any(|&eid| tainted_lex_inst_conts.contains(&(eid, *slot)));
                            if hit_val {
                                changed |= tainted_vals.insert(r);
                            }
                            if hit_inst {
                                changed |= tainted_inst_vals.insert(r);
                            }
                            if hit_val_cont {
                                changed |=
                                    mark_container(r, iid, &mut val_containers, &mut val_pta_sites);
                            }
                            if hit_inst_cont {
                                changed |= mark_container(
                                    r,
                                    iid,
                                    &mut inst_containers,
                                    &mut inst_pta_sites,
                                );
                            }
                            let mut hit_ns = BTreeSet::new();
                            if let Some(cids) = unmapped_lex_ns.get(&(fd.class_id, *slot)) {
                                hit_ns.extend(cids.iter().copied());
                            }
                            if unmapped {
                                for (&(_, s), cids) in &lex_ns {
                                    if s == *slot {
                                        hit_ns.extend(cids.iter().copied());
                                    }
                                }
                            }
                            for &eid in eids {
                                if let Some(cids) = lex_ns.get(&(eid, *slot)) {
                                    hit_ns.extend(cids.iter().copied());
                                }
                            }
                            if !hit_ns.is_empty() {
                                changed |= extend_cids(ns_vals.entry(r).or_default(), &hit_ns);
                            }
                            let mut hit_nsc = BTreeSet::new();
                            if let Some(cids) = unmapped_lex_ns_conts.get(&(fd.class_id, *slot)) {
                                hit_nsc.extend(cids.iter().copied());
                            }
                            if unmapped {
                                for (&(_, s), cids) in &lex_ns_conts {
                                    if s == *slot {
                                        hit_nsc.extend(cids.iter().copied());
                                    }
                                }
                            }
                            for &eid in eids {
                                if let Some(cids) = lex_ns_conts.get(&(eid, *slot)) {
                                    hit_nsc.extend(cids.iter().copied());
                                }
                            }
                            if !hit_nsc.is_empty() {
                                changed |= mark_ns_container(
                                    r,
                                    iid,
                                    &hit_nsc,
                                    &mut ns_containers,
                                    &mut ns_pta_sites,
                                );
                            }
                            let mut hit_cals = BTreeSet::new();
                            if let Some(cals) = unmapped_lex_callables.get(&(fd.class_id, *slot)) {
                                hit_cals.extend(cals.iter().copied());
                            }
                            if unmapped {
                                for (&(_, s), cals) in &lex_callables {
                                    if s == *slot {
                                        hit_cals.extend(cals.iter().copied());
                                    }
                                }
                            }
                            for &eid in eids {
                                if let Some(cals) = lex_callables.get(&(eid, *slot)) {
                                    hit_cals.extend(cals.iter().copied());
                                }
                            }
                            if !hit_cals.is_empty() {
                                changed |= extend_callables(
                                    callable_vals.entry(r).or_default(),
                                    &hit_cals,
                                );
                            }
                            let mut hit_els = BTreeSet::new();
                            if let Some(els) = unmapped_lex_elems.get(&(fd.class_id, *slot)) {
                                hit_els.extend(els.iter().copied());
                            }
                            if unmapped {
                                for (&(_, s), els) in &lex_elems {
                                    if s == *slot {
                                        hit_els.extend(els.iter().copied());
                                    }
                                }
                            }
                            for &eid in eids {
                                if let Some(els) = lex_elems.get(&(eid, *slot)) {
                                    hit_els.extend(els.iter().copied());
                                }
                            }
                            if !hit_els.is_empty() {
                                changed |= mark_container_elems(
                                    r,
                                    iid,
                                    &hit_els,
                                    &mut container_elems,
                                    &mut site_elems,
                                );
                            }
                        }
                        Op::StoreModuleVar { index, value } => {
                            let sr = ModuleSlotRef {
                                class_id: fd.class_id,
                                slot: *index,
                            };
                            let tvc =
                                is_container_tainted(*value, iid, &val_containers, &val_pta_sites);
                            let tic = is_container_tainted(
                                *value,
                                iid,
                                &inst_containers,
                                &inst_pta_sites,
                            );
                            if tainted_vals.contains(value) {
                                changed |= tainted_mod_vals.insert(sr);
                            }
                            if tainted_inst_vals.contains(value) {
                                changed |= tainted_mod_insts.insert(sr);
                            }
                            if tvc {
                                changed |= tainted_mod_val_conts.insert(sr);
                            }
                            if tic {
                                changed |= tainted_mod_inst_conts.insert(sr);
                            }
                            let vns = lookup_ns_cids(&ns_vals, module, *value);
                            if !vns.is_empty() {
                                changed |= extend_cids(mod_ns.entry(sr).or_default(), &vns);
                            }
                            let vnsc =
                                container_ns_cids(*value, iid, &ns_containers, &ns_pta_sites);
                            if !vnsc.is_empty() {
                                changed |= extend_cids(mod_ns_conts.entry(sr).or_default(), &vnsc);
                            }
                            let vcals = resolve_target_funcs(*value, iid, &callable_vals);
                            if !vcals.is_empty() {
                                changed |=
                                    extend_callables(mod_callables.entry(sr).or_default(), &vcals);
                            }
                            let vels =
                                lookup_container_elems(*value, iid, &container_elems, &site_elems);
                            if !vels.is_empty() {
                                changed |= extend_vals(mod_elems.entry(sr).or_default(), &vels);
                            }
                        }
                        Op::LoadModuleVar { index, kind } => {
                            let Some(r) = inst.result else { continue };
                            if kind.is_local() {
                                let sr = ModuleSlotRef {
                                    class_id: fd.class_id,
                                    slot: *index,
                                };
                                if tainted_mod_vals.contains(&sr) {
                                    changed |= tainted_vals.insert(r);
                                }
                                if tainted_mod_insts.contains(&sr) {
                                    changed |= tainted_inst_vals.insert(r);
                                }
                                if tainted_mod_val_conts.contains(&sr) {
                                    changed |= mark_container(
                                        r,
                                        iid,
                                        &mut val_containers,
                                        &mut val_pta_sites,
                                    );
                                }
                                if tainted_mod_inst_conts.contains(&sr) {
                                    changed |= mark_container(
                                        r,
                                        iid,
                                        &mut inst_containers,
                                        &mut inst_pta_sites,
                                    );
                                }
                                if let Some(mns) = mod_ns.get(&sr) {
                                    changed |= extend_cids(ns_vals.entry(r).or_default(), mns);
                                }
                                if let Some(mnsc) = mod_ns_conts.get(&sr) {
                                    changed |= mark_ns_container(
                                        r,
                                        iid,
                                        mnsc,
                                        &mut ns_containers,
                                        &mut ns_pta_sites,
                                    );
                                }
                                if let Some(mcals) = mod_callables.get(&sr) {
                                    changed |= extend_callables(
                                        callable_vals.entry(r).or_default(),
                                        mcals,
                                    );
                                }
                                if let Some(mels) = mod_elems.get(&sr) {
                                    changed |= mark_container_elems(
                                        r,
                                        iid,
                                        mels,
                                        &mut container_elems,
                                        &mut site_elems,
                                    );
                                }
                            } else if let Some(t) = links.external_load(fd.class_id, *index) {
                                if !t.namespace_classes.is_empty() {
                                    let dst = ns_vals.entry(r).or_default();
                                    for &ncid in &t.namespace_classes {
                                        changed |= dst.insert(ncid);
                                    }
                                }
                                for sr in &t.slots {
                                    if tainted_mod_vals.contains(sr) {
                                        changed |= tainted_vals.insert(r);
                                    }
                                    if tainted_mod_insts.contains(sr) {
                                        changed |= tainted_inst_vals.insert(r);
                                    }
                                    if tainted_mod_val_conts.contains(sr) {
                                        changed |= mark_container(
                                            r,
                                            iid,
                                            &mut val_containers,
                                            &mut val_pta_sites,
                                        );
                                    }
                                    if tainted_mod_inst_conts.contains(sr) {
                                        changed |= mark_container(
                                            r,
                                            iid,
                                            &mut inst_containers,
                                            &mut inst_pta_sites,
                                        );
                                    }
                                    if let Some(mns) = mod_ns.get(sr) {
                                        changed |= extend_cids(ns_vals.entry(r).or_default(), mns);
                                    }
                                    if let Some(mnsc) = mod_ns_conts.get(sr) {
                                        changed |= mark_ns_container(
                                            r,
                                            iid,
                                            mnsc,
                                            &mut ns_containers,
                                            &mut ns_pta_sites,
                                        );
                                    }
                                    if let Some(mcals) = mod_callables.get(sr) {
                                        changed |= extend_callables(
                                            callable_vals.entry(r).or_default(),
                                            mcals,
                                        );
                                    }
                                    if let Some(mels) = mod_elems.get(sr) {
                                        changed |= mark_container_elems(
                                            r,
                                            iid,
                                            mels,
                                            &mut container_elems,
                                            &mut site_elems,
                                        );
                                    }
                                }
                            }
                        }
                        Op::StoreGlobal { name, value }
                        | Op::StoreGlobalRecord { name, value, .. }
                        | Op::TryStoreGlobal { name, value } => {
                            let tvc =
                                is_container_tainted(*value, iid, &val_containers, &val_pta_sites);
                            let tic = is_container_tainted(
                                *value,
                                iid,
                                &inst_containers,
                                &inst_pta_sites,
                            );
                            if tainted_vals.contains(value) {
                                changed |= tainted_global_vals.insert(*name);
                            }
                            if tainted_inst_vals.contains(value) {
                                changed |= tainted_global_insts.insert(*name);
                            }
                            if tvc {
                                changed |= tainted_global_val_conts.insert(*name);
                            }
                            if tic {
                                changed |= tainted_global_inst_conts.insert(*name);
                            }
                            let vns = lookup_ns_cids(&ns_vals, module, *value);
                            if !vns.is_empty() {
                                changed |= extend_cids(global_ns.entry(*name).or_default(), &vns);
                            }
                            let vnsc =
                                container_ns_cids(*value, iid, &ns_containers, &ns_pta_sites);
                            if !vnsc.is_empty() {
                                changed |=
                                    extend_cids(global_ns_conts.entry(*name).or_default(), &vnsc);
                            }
                            let vcals = resolve_target_funcs(*value, iid, &callable_vals);
                            if !vcals.is_empty() {
                                changed |= extend_callables(
                                    global_callables.entry(*name).or_default(),
                                    &vcals,
                                );
                            }
                            let vels =
                                lookup_container_elems(*value, iid, &container_elems, &site_elems);
                            if !vels.is_empty() {
                                changed |=
                                    extend_vals(global_elems.entry(*name).or_default(), &vels);
                            }
                        }
                        Op::TryGetGlobal { name, .. } => {
                            if let Some(r) = inst.result {
                                if all_globals_val_tainted || tainted_global_vals.contains(name) {
                                    changed |= tainted_vals.insert(r);
                                }
                                if all_globals_inst_tainted || tainted_global_insts.contains(name) {
                                    changed |= tainted_inst_vals.insert(r);
                                }
                                if all_globals_val_cont_tainted
                                    || tainted_global_val_conts.contains(name)
                                {
                                    changed |= mark_container(
                                        r,
                                        iid,
                                        &mut val_containers,
                                        &mut val_pta_sites,
                                    );
                                }
                                if all_globals_inst_cont_tainted
                                    || tainted_global_inst_conts.contains(name)
                                {
                                    changed |= mark_container(
                                        r,
                                        iid,
                                        &mut inst_containers,
                                        &mut inst_pta_sites,
                                    );
                                }
                                if !all_globals_ns.is_empty() {
                                    changed |=
                                        extend_cids(ns_vals.entry(r).or_default(), &all_globals_ns);
                                }
                                if let Some(gns) = global_ns.get(name) {
                                    changed |= extend_cids(ns_vals.entry(r).or_default(), gns);
                                }
                                if !all_globals_ns_cont.is_empty() {
                                    changed |= mark_ns_container(
                                        r,
                                        iid,
                                        &all_globals_ns_cont,
                                        &mut ns_containers,
                                        &mut ns_pta_sites,
                                    );
                                }
                                if let Some(gnsc) = global_ns_conts.get(name) {
                                    changed |= mark_ns_container(
                                        r,
                                        iid,
                                        gnsc,
                                        &mut ns_containers,
                                        &mut ns_pta_sites,
                                    );
                                }
                                if !all_globals_callables.is_empty() {
                                    changed |= extend_callables(
                                        callable_vals.entry(r).or_default(),
                                        &all_globals_callables,
                                    );
                                }
                                if let Some(gcals) = global_callables.get(name) {
                                    changed |= extend_callables(
                                        callable_vals.entry(r).or_default(),
                                        gcals,
                                    );
                                }
                                if !all_globals_elems.is_empty() {
                                    changed |= mark_container_elems(
                                        r,
                                        iid,
                                        &all_globals_elems,
                                        &mut container_elems,
                                        &mut site_elems,
                                    );
                                }
                                if let Some(gels) = global_elems.get(name) {
                                    changed |= mark_container_elems(
                                        r,
                                        iid,
                                        gels,
                                        &mut container_elems,
                                        &mut site_elems,
                                    );
                                }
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
                            let tv = tainted_vals.contains(value);
                            let ti = tainted_inst_vals.contains(value);
                            let tvc =
                                is_container_tainted(*value, iid, &val_containers, &val_pta_sites);
                            let tic = is_container_tainted(
                                *value,
                                iid,
                                &inst_containers,
                                &inst_pta_sites,
                            );
                            let direct_ns = lookup_ns_cids(&ns_vals, module, *value);
                            let cont_ns =
                                container_ns_cids(*value, iid, &ns_containers, &ns_pta_sites);
                            let mut vns = direct_ns.clone();
                            vns.extend(cont_ns.iter().copied());
                            let direct_cals = resolve_target_funcs(*value, iid, &callable_vals);
                            let cont_cals = lookup_container_callables(
                                *value,
                                iid,
                                &container_callables,
                                &site_callables,
                            );
                            let mut vcals = direct_cals.clone();
                            vcals.extend(cont_cals.iter().copied());
                            let vels =
                                lookup_container_elems(*value, iid, &container_elems, &site_elems);
                            let obj_is_g = is_gobj(*object);
                            if obj_is_g {
                                if tv {
                                    changed |= tainted_global_vals.insert(*name);
                                }
                                if ti {
                                    changed |= tainted_global_insts.insert(*name);
                                }
                                if tvc {
                                    changed |= tainted_global_val_conts.insert(*name);
                                }
                                if tic {
                                    changed |= tainted_global_inst_conts.insert(*name);
                                }
                                if !direct_ns.is_empty() {
                                    changed |= extend_cids(
                                        global_ns.entry(*name).or_default(),
                                        &direct_ns,
                                    );
                                }
                                if !cont_ns.is_empty() {
                                    changed |= extend_cids(
                                        global_ns_conts.entry(*name).or_default(),
                                        &cont_ns,
                                    );
                                }
                                if !direct_cals.is_empty() {
                                    changed |= extend_callables(
                                        global_callables.entry(*name).or_default(),
                                        &direct_cals,
                                    );
                                }
                                if !vels.is_empty() {
                                    changed |=
                                        extend_vals(global_elems.entry(*name).or_default(), &vels);
                                }
                            } else {
                                changed |= mark_single_elem(
                                    *object,
                                    iid,
                                    *value,
                                    &mut container_elems,
                                    &mut site_elems,
                                );
                                if !vcals.is_empty() {
                                    changed |= mark_callable_container(
                                        *object,
                                        iid,
                                        &vcals,
                                        &mut container_callables,
                                        &mut site_callables,
                                    );
                                }
                            }
                            if tv || tvc {
                                changed |= mark_container(
                                    *object,
                                    iid,
                                    &mut val_containers,
                                    &mut val_pta_sites,
                                );
                            }
                            if ti || tic {
                                changed |= mark_container(
                                    *object,
                                    iid,
                                    &mut inst_containers,
                                    &mut inst_pta_sites,
                                );
                            }
                            if !vns.is_empty() {
                                changed |= mark_ns_container(
                                    *object,
                                    iid,
                                    &vns,
                                    &mut ns_containers,
                                    &mut ns_pta_sites,
                                );
                            }
                        }
                        Op::StorePropIdx { object, value, .. }
                        | Op::StoreOwnPropIdx { object, value, .. } => {
                            if tainted_vals.contains(value)
                                || is_container_tainted(
                                    *value,
                                    iid,
                                    &val_containers,
                                    &val_pta_sites,
                                )
                            {
                                changed |= mark_container(
                                    *object,
                                    iid,
                                    &mut val_containers,
                                    &mut val_pta_sites,
                                );
                            }
                            if tainted_inst_vals.contains(value)
                                || is_container_tainted(
                                    *value,
                                    iid,
                                    &inst_containers,
                                    &inst_pta_sites,
                                )
                            {
                                changed |= mark_container(
                                    *object,
                                    iid,
                                    &mut inst_containers,
                                    &mut inst_pta_sites,
                                );
                            }
                            let mut vns = lookup_ns_cids(&ns_vals, module, *value);
                            vns.extend(container_ns_cids(
                                *value,
                                iid,
                                &ns_containers,
                                &ns_pta_sites,
                            ));
                            if !vns.is_empty() {
                                changed |= mark_ns_container(
                                    *object,
                                    iid,
                                    &vns,
                                    &mut ns_containers,
                                    &mut ns_pta_sites,
                                );
                            }
                            let mut vcals = resolve_target_funcs(*value, iid, &callable_vals);
                            vcals.extend(lookup_container_callables(
                                *value,
                                iid,
                                &container_callables,
                                &site_callables,
                            ));
                            if !vcals.is_empty() {
                                changed |= mark_callable_container(
                                    *object,
                                    iid,
                                    &vcals,
                                    &mut container_callables,
                                    &mut site_callables,
                                );
                            }
                            changed |= mark_single_elem(
                                *object,
                                iid,
                                *value,
                                &mut container_elems,
                                &mut site_elems,
                            );
                        }
                        Op::ArraySpread { dst, src, .. } => {
                            let src_ns = lookup_ns_cids(&ns_vals, module, *src);
                            let exp = expand_ns_exports(
                                &src_ns,
                                links,
                                &tainted_mod_vals,
                                &tainted_mod_val_conts,
                                &tainted_mod_insts,
                                &tainted_mod_inst_conts,
                                &mod_ns,
                                &mod_ns_conts,
                                &mod_callables,
                                &mod_elems,
                            );
                            if exp.any_val
                                || tainted_vals.contains(src)
                                || is_container_tainted(*src, iid, &val_containers, &val_pta_sites)
                                || receiver_may_hit_unsealed_ctor(
                                    module,
                                    callgraph,
                                    oracle,
                                    unsealed_ctors,
                                    &tainted_inst_vals,
                                    *src,
                                    iid,
                                )
                            {
                                changed |= mark_container(
                                    *dst,
                                    iid,
                                    &mut val_containers,
                                    &mut val_pta_sites,
                                );
                            }
                            if exp.any_inst
                                || tainted_inst_vals.contains(src)
                                || is_container_tainted(
                                    *src,
                                    iid,
                                    &inst_containers,
                                    &inst_pta_sites,
                                )
                            {
                                changed |= mark_container(
                                    *dst,
                                    iid,
                                    &mut inst_containers,
                                    &mut inst_pta_sites,
                                );
                            }
                            let mut sns = src_ns;
                            sns.extend(exp.sub_ns);
                            sns.extend(container_ns_cids(*src, iid, &ns_containers, &ns_pta_sites));
                            if !sns.is_empty() {
                                changed |= mark_ns_container(
                                    *dst,
                                    iid,
                                    &sns,
                                    &mut ns_containers,
                                    &mut ns_pta_sites,
                                );
                            }
                            let mut scals = exp.callables;
                            scals.extend(lookup_container_callables(
                                *src,
                                iid,
                                &container_callables,
                                &site_callables,
                            ));
                            let sels =
                                lookup_container_elems(*src, iid, &container_elems, &site_elems);
                            for &el in &sels {
                                scals.extend(resolve_target_funcs(el, iid, &callable_vals));
                            }
                            if !scals.is_empty() {
                                changed |= mark_callable_container(
                                    *dst,
                                    iid,
                                    &scals,
                                    &mut container_callables,
                                    &mut site_callables,
                                );
                            }
                            let mut all_els = exp.elems;
                            all_els.extend(sels);
                            if !all_els.is_empty() {
                                changed |= mark_container_elems(
                                    *dst,
                                    iid,
                                    &all_els,
                                    &mut container_elems,
                                    &mut site_elems,
                                );
                            }
                        }
                        Op::StorePropDyn { object, key, value }
                        | Op::StoreOwnPropDyn {
                            object, key, value, ..
                        } => {
                            let tv = tainted_vals.contains(value);
                            let ti = tainted_inst_vals.contains(value);
                            let tvc =
                                is_container_tainted(*value, iid, &val_containers, &val_pta_sites);
                            let tic = is_container_tainted(
                                *value,
                                iid,
                                &inst_containers,
                                &inst_pta_sites,
                            );
                            let direct_ns = lookup_ns_cids(&ns_vals, module, *value);
                            let cont_ns =
                                container_ns_cids(*value, iid, &ns_containers, &ns_pta_sites);
                            let mut vns = direct_ns.clone();
                            vns.extend(cont_ns.iter().copied());
                            let direct_cals = resolve_target_funcs(*value, iid, &callable_vals);
                            let cont_cals = lookup_container_callables(
                                *value,
                                iid,
                                &container_callables,
                                &site_callables,
                            );
                            let mut vcals = direct_cals.clone();
                            vcals.extend(cont_cals.iter().copied());
                            let vels =
                                lookup_container_elems(*value, iid, &container_elems, &site_elems);
                            let obj_is_g = is_gobj(*object);
                            if obj_is_g {
                                match classify_dyn_prop_key(module, *key) {
                                    FieldKey::Named(s) => {
                                        if tv {
                                            changed |= tainted_global_vals.insert(s);
                                        }
                                        if ti {
                                            changed |= tainted_global_insts.insert(s);
                                        }
                                        if tvc {
                                            changed |= tainted_global_val_conts.insert(s);
                                        }
                                        if tic {
                                            changed |= tainted_global_inst_conts.insert(s);
                                        }
                                        if !direct_ns.is_empty() {
                                            changed |= extend_cids(
                                                global_ns.entry(s).or_default(),
                                                &direct_ns,
                                            );
                                        }
                                        if !cont_ns.is_empty() {
                                            changed |= extend_cids(
                                                global_ns_conts.entry(s).or_default(),
                                                &cont_ns,
                                            );
                                        }
                                        if !direct_cals.is_empty() {
                                            changed |= extend_callables(
                                                global_callables.entry(s).or_default(),
                                                &direct_cals,
                                            );
                                        }
                                        if !vels.is_empty() {
                                            changed |= extend_vals(
                                                global_elems.entry(s).or_default(),
                                                &vels,
                                            );
                                        }
                                    }
                                    FieldKey::AnyIndex | FieldKey::AnyDynamic => {
                                        if tv && !all_globals_val_tainted {
                                            all_globals_val_tainted = true;
                                            changed = true;
                                        }
                                        if ti && !all_globals_inst_tainted {
                                            all_globals_inst_tainted = true;
                                            changed = true;
                                        }
                                        if tvc && !all_globals_val_cont_tainted {
                                            all_globals_val_cont_tainted = true;
                                            changed = true;
                                        }
                                        if tic && !all_globals_inst_cont_tainted {
                                            all_globals_inst_cont_tainted = true;
                                            changed = true;
                                        }
                                        if !direct_ns.is_empty() {
                                            changed |= extend_cids(&mut all_globals_ns, &direct_ns);
                                        }
                                        if !cont_ns.is_empty() {
                                            changed |=
                                                extend_cids(&mut all_globals_ns_cont, &cont_ns);
                                        }
                                        if !direct_cals.is_empty() {
                                            changed |= extend_callables(
                                                &mut all_globals_callables,
                                                &direct_cals,
                                            );
                                        }
                                        if !vels.is_empty() {
                                            changed |= extend_vals(&mut all_globals_elems, &vels);
                                        }
                                    }
                                }
                            } else {
                                changed |= mark_single_elem(
                                    *object,
                                    iid,
                                    *value,
                                    &mut container_elems,
                                    &mut site_elems,
                                );
                                if !vcals.is_empty() {
                                    changed |= mark_callable_container(
                                        *object,
                                        iid,
                                        &vcals,
                                        &mut container_callables,
                                        &mut site_callables,
                                    );
                                }
                            }
                            if tv || tvc {
                                changed |= mark_container(
                                    *object,
                                    iid,
                                    &mut val_containers,
                                    &mut val_pta_sites,
                                );
                            }
                            if ti || tic {
                                changed |= mark_container(
                                    *object,
                                    iid,
                                    &mut inst_containers,
                                    &mut inst_pta_sites,
                                );
                            }
                            if !vns.is_empty() {
                                changed |= mark_ns_container(
                                    *object,
                                    iid,
                                    &vns,
                                    &mut ns_containers,
                                    &mut ns_pta_sites,
                                );
                            }
                        }
                        Op::CopyDataProps { dst, src } => {
                            let src_ns = lookup_ns_cids(&ns_vals, module, *src);
                            let mut exp = expand_ns_exports(
                                &src_ns,
                                links,
                                &tainted_mod_vals,
                                &tainted_mod_val_conts,
                                &tainted_mod_insts,
                                &tainted_mod_inst_conts,
                                &mod_ns,
                                &mod_ns_conts,
                                &mod_callables,
                                &mod_elems,
                            );
                            if exp.any_val
                                || is_container_tainted(*src, iid, &val_containers, &val_pta_sites)
                                || receiver_may_hit_unsealed_ctor(
                                    module,
                                    callgraph,
                                    oracle,
                                    unsealed_ctors,
                                    &tainted_inst_vals,
                                    *src,
                                    iid,
                                )
                            {
                                changed |= mark_container(
                                    *dst,
                                    iid,
                                    &mut val_containers,
                                    &mut val_pta_sites,
                                );
                            }
                            if exp.any_inst
                                || is_container_tainted(
                                    *src,
                                    iid,
                                    &inst_containers,
                                    &inst_pta_sites,
                                )
                            {
                                changed |= mark_container(
                                    *dst,
                                    iid,
                                    &mut inst_containers,
                                    &mut inst_pta_sites,
                                );
                            }
                            exp.sub_ns.extend(container_ns_cids(
                                *src,
                                iid,
                                &ns_containers,
                                &ns_pta_sites,
                            ));
                            if !exp.sub_ns.is_empty() {
                                changed |= mark_ns_container(
                                    *dst,
                                    iid,
                                    &exp.sub_ns,
                                    &mut ns_containers,
                                    &mut ns_pta_sites,
                                );
                            }
                            let mut scals = exp.callables;
                            scals.extend(lookup_container_callables(
                                *src,
                                iid,
                                &container_callables,
                                &site_callables,
                            ));
                            let sels =
                                lookup_container_elems(*src, iid, &container_elems, &site_elems);
                            for &el in &sels {
                                scals.extend(resolve_target_funcs(el, iid, &callable_vals));
                            }
                            if !scals.is_empty() {
                                changed |= mark_callable_container(
                                    *dst,
                                    iid,
                                    &scals,
                                    &mut container_callables,
                                    &mut site_callables,
                                );
                            }
                            let mut all_els = exp.elems;
                            all_els.extend(sels);
                            if !all_els.is_empty() {
                                changed |= mark_container_elems(
                                    *dst,
                                    iid,
                                    &all_els,
                                    &mut container_elems,
                                    &mut site_elems,
                                );
                            }
                        }
                        Op::CreateObjectWithExcludedKeys { obj, .. } => {
                            if let Some(r) = inst.result {
                                let obj_ns = lookup_ns_cids(&ns_vals, module, *obj);
                                let mut exp = expand_ns_exports(
                                    &obj_ns,
                                    links,
                                    &tainted_mod_vals,
                                    &tainted_mod_val_conts,
                                    &tainted_mod_insts,
                                    &tainted_mod_inst_conts,
                                    &mod_ns,
                                    &mod_ns_conts,
                                    &mod_callables,
                                    &mod_elems,
                                );
                                if exp.any_val
                                    || is_container_tainted(
                                        *obj,
                                        iid,
                                        &val_containers,
                                        &val_pta_sites,
                                    )
                                    || receiver_may_hit_unsealed_ctor(
                                        module,
                                        callgraph,
                                        oracle,
                                        unsealed_ctors,
                                        &tainted_inst_vals,
                                        *obj,
                                        iid,
                                    )
                                {
                                    changed |= mark_container(
                                        r,
                                        iid,
                                        &mut val_containers,
                                        &mut val_pta_sites,
                                    );
                                }
                                if exp.any_inst
                                    || is_container_tainted(
                                        *obj,
                                        iid,
                                        &inst_containers,
                                        &inst_pta_sites,
                                    )
                                {
                                    changed |= mark_container(
                                        r,
                                        iid,
                                        &mut inst_containers,
                                        &mut inst_pta_sites,
                                    );
                                }
                                exp.sub_ns.extend(container_ns_cids(
                                    *obj,
                                    iid,
                                    &ns_containers,
                                    &ns_pta_sites,
                                ));
                                if !exp.sub_ns.is_empty() {
                                    changed |= mark_ns_container(
                                        r,
                                        iid,
                                        &exp.sub_ns,
                                        &mut ns_containers,
                                        &mut ns_pta_sites,
                                    );
                                }
                                let mut ocals = exp.callables;
                                ocals.extend(lookup_container_callables(
                                    *obj,
                                    iid,
                                    &container_callables,
                                    &site_callables,
                                ));
                                let oels = lookup_container_elems(
                                    *obj,
                                    iid,
                                    &container_elems,
                                    &site_elems,
                                );
                                for &el in &oels {
                                    ocals.extend(resolve_target_funcs(el, iid, &callable_vals));
                                }
                                if !ocals.is_empty() {
                                    changed |= mark_callable_container(
                                        r,
                                        iid,
                                        &ocals,
                                        &mut container_callables,
                                        &mut site_callables,
                                    );
                                }
                                let mut all_els = exp.elems;
                                all_els.extend(oels);
                                if !all_els.is_empty() {
                                    changed |= mark_container_elems(
                                        r,
                                        iid,
                                        &all_els,
                                        &mut container_elems,
                                        &mut site_elems,
                                    );
                                }
                            }
                        }
                        Op::Call {
                            callee,
                            this,
                            args,
                            kind,
                        } => {
                            if tainted_vals.contains(callee) {
                                changed |= reopened_calls.insert(iid);
                            }
                            let mut is_handled_builtin_method = false;
                            if let Some((fn_obj, m_sym)) = callee_prop_load(module, *callee) {
                                let fn_tainted = tainted_vals.contains(&fn_obj)
                                    || this.is_some_and(|t| tainted_vals.contains(&t));
                                let mut extra_target_funcs: CallableSet = BTreeSet::new();
                                let mut extra_this_arg: Option<ValueId> = None;
                                let mut extra_args_list: Option<ValueId> = None;
                                let mut extra_pos_args: Option<&[ValueId]> = None;
                                let mut extra_spread_unpack_all: Vec<ValueId> = Vec::new();
                                let mut extra_spread_taints_this = false;
                                let mut is_reflect_construct = false;
                                let mut record_extra_caller = true;
                                match module.sym.resolve(m_sym) {
                                    Some("call" | "apply") => {
                                        is_handled_builtin_method = true;
                                        let is_apply = module.sym.resolve(m_sym) == Some("apply");
                                        let is_refl =
                                            is_apply && is_object_or_reflect_global(module, fn_obj);
                                        let refl_apply_tainted = if is_refl {
                                            if *kind == CallKind::Apply {
                                                for &a in args {
                                                    extra_target_funcs.extend(
                                                        lookup_container_callables(
                                                            a,
                                                            iid,
                                                            &container_callables,
                                                            &site_callables,
                                                        ),
                                                    );
                                                    for el in lookup_container_elems(
                                                        a,
                                                        iid,
                                                        &container_elems,
                                                        &site_elems,
                                                    ) {
                                                        extra_target_funcs.extend(
                                                            resolve_target_funcs(
                                                                el,
                                                                iid,
                                                                &callable_vals,
                                                            ),
                                                        );
                                                    }
                                                    let mut a_ns =
                                                        lookup_ns_cids(&ns_vals, module, a);
                                                    a_ns.extend(container_ns_cids(
                                                        a,
                                                        iid,
                                                        &ns_containers,
                                                        &ns_pta_sites,
                                                    ));
                                                    if !a_ns.is_empty() {
                                                        extra_target_funcs.extend(
                                                            expand_ns_exports(
                                                                &a_ns,
                                                                links,
                                                                &tainted_mod_vals,
                                                                &tainted_mod_val_conts,
                                                                &tainted_mod_insts,
                                                                &tainted_mod_inst_conts,
                                                                &mod_ns,
                                                                &mod_ns_conts,
                                                                &mod_callables,
                                                                &mod_elems,
                                                            )
                                                            .callables,
                                                        );
                                                    }
                                                }
                                                extra_spread_unpack_all.extend_from_slice(args);
                                                extra_spread_taints_this = true;
                                                args.iter().any(|&a| {
                                                    let mut a_ns =
                                                        lookup_ns_cids(&ns_vals, module, a);
                                                    a_ns.extend(container_ns_cids(
                                                        a,
                                                        iid,
                                                        &ns_containers,
                                                        &ns_pta_sites,
                                                    ));
                                                    tainted_vals.contains(&a)
                                                        || is_container_tainted(
                                                            a,
                                                            iid,
                                                            &val_containers,
                                                            &val_pta_sites,
                                                        )
                                                        || receiver_may_hit_unsealed_ctor(
                                                            module,
                                                            callgraph,
                                                            oracle,
                                                            unsealed_ctors,
                                                            &tainted_inst_vals,
                                                            a,
                                                            iid,
                                                        )
                                                        || (!a_ns.is_empty()
                                                            && expand_ns_exports(
                                                                &a_ns,
                                                                links,
                                                                &tainted_mod_vals,
                                                                &tainted_mod_val_conts,
                                                                &tainted_mod_insts,
                                                                &tainted_mod_inst_conts,
                                                                &mod_ns,
                                                                &mod_ns_conts,
                                                                &mod_callables,
                                                                &mod_elems,
                                                            )
                                                            .any_val)
                                                })
                                            } else {
                                                if let Some(&target_v) = args.first() {
                                                    extra_target_funcs.extend(
                                                        resolve_target_funcs(
                                                            target_v,
                                                            iid,
                                                            &callable_vals,
                                                        ),
                                                    );
                                                }
                                                extra_this_arg = args.get(1).copied();
                                                extra_args_list = args.get(2).copied();
                                                args.first()
                                                    .is_some_and(|a0| tainted_vals.contains(a0))
                                            }
                                        } else {
                                            extra_target_funcs.extend(resolve_target_funcs(
                                                fn_obj,
                                                iid,
                                                &callable_vals,
                                            ));
                                            if let Some(t) = *this {
                                                extra_target_funcs.extend(resolve_target_funcs(
                                                    t,
                                                    iid,
                                                    &callable_vals,
                                                ));
                                            }
                                            if *kind == CallKind::Apply {
                                                extra_spread_unpack_all.extend_from_slice(args);
                                                extra_spread_taints_this = true;
                                            } else {
                                                extra_this_arg = args.first().copied();
                                                if is_apply {
                                                    extra_args_list = args.get(1).copied();
                                                } else {
                                                    extra_pos_args = args.get(1..);
                                                }
                                            }
                                            false
                                        };
                                        if fn_tainted || refl_apply_tainted {
                                            changed |= reopened_calls.insert(iid);
                                        }
                                    }
                                    Some("construct") => {
                                        if is_object_or_reflect_global(module, fn_obj) {
                                            is_handled_builtin_method = true;
                                            is_reflect_construct = true;
                                            if *kind == CallKind::Apply {
                                                for &a in args {
                                                    extra_target_funcs.extend(
                                                        lookup_container_callables(
                                                            a,
                                                            iid,
                                                            &container_callables,
                                                            &site_callables,
                                                        ),
                                                    );
                                                    for el in lookup_container_elems(
                                                        a,
                                                        iid,
                                                        &container_elems,
                                                        &site_elems,
                                                    ) {
                                                        extra_target_funcs.extend(
                                                            resolve_target_funcs(
                                                                el,
                                                                iid,
                                                                &callable_vals,
                                                            ),
                                                        );
                                                    }
                                                    let mut a_ns =
                                                        lookup_ns_cids(&ns_vals, module, a);
                                                    a_ns.extend(container_ns_cids(
                                                        a,
                                                        iid,
                                                        &ns_containers,
                                                        &ns_pta_sites,
                                                    ));
                                                    if !a_ns.is_empty() {
                                                        extra_target_funcs.extend(
                                                            expand_ns_exports(
                                                                &a_ns,
                                                                links,
                                                                &tainted_mod_vals,
                                                                &tainted_mod_val_conts,
                                                                &tainted_mod_insts,
                                                                &tainted_mod_inst_conts,
                                                                &mod_ns,
                                                                &mod_ns_conts,
                                                                &mod_callables,
                                                                &mod_elems,
                                                            )
                                                            .callables,
                                                        );
                                                    }
                                                }
                                                extra_spread_unpack_all.extend_from_slice(args);
                                                let spread_tainted = args.iter().any(|&a| {
                                                    let mut a_ns =
                                                        lookup_ns_cids(&ns_vals, module, a);
                                                    a_ns.extend(container_ns_cids(
                                                        a,
                                                        iid,
                                                        &ns_containers,
                                                        &ns_pta_sites,
                                                    ));
                                                    tainted_vals.contains(&a)
                                                        || is_container_tainted(
                                                            a,
                                                            iid,
                                                            &val_containers,
                                                            &val_pta_sites,
                                                        )
                                                        || receiver_may_hit_unsealed_ctor(
                                                            module,
                                                            callgraph,
                                                            oracle,
                                                            unsealed_ctors,
                                                            &tainted_inst_vals,
                                                            a,
                                                            iid,
                                                        )
                                                        || (!a_ns.is_empty()
                                                            && expand_ns_exports(
                                                                &a_ns,
                                                                links,
                                                                &tainted_mod_vals,
                                                                &tainted_mod_val_conts,
                                                                &tainted_mod_insts,
                                                                &tainted_mod_inst_conts,
                                                                &mod_ns,
                                                                &mod_ns_conts,
                                                                &mod_callables,
                                                                &mod_elems,
                                                            )
                                                            .any_val)
                                                });
                                                if spread_tainted {
                                                    changed |= reopened_calls.insert(iid);
                                                }
                                            } else {
                                                if let Some(&target_v) = args.first() {
                                                    extra_target_funcs.extend(
                                                        resolve_target_funcs(
                                                            target_v,
                                                            iid,
                                                            &callable_vals,
                                                        ),
                                                    );
                                                }
                                                if let Some(&new_target_v) = args.get(2)
                                                    && let Some(r) = inst.result
                                                    && resolve_target_funcs(
                                                        new_target_v,
                                                        iid,
                                                        &callable_vals,
                                                    )
                                                    .iter()
                                                    .any(|&(nf, _)| unsealed_ctors.get(nf.index()))
                                                {
                                                    changed |= tainted_inst_vals.insert(r);
                                                }
                                                if args
                                                    .first()
                                                    .is_some_and(|a0| tainted_vals.contains(a0))
                                                    || args
                                                        .get(2)
                                                        .is_some_and(|a2| tainted_vals.contains(a2))
                                                {
                                                    changed |= reopened_calls.insert(iid);
                                                }
                                                extra_args_list = args.get(1).copied();
                                            }
                                        }
                                    }
                                    Some("bind") => {
                                        is_handled_builtin_method = true;
                                        record_extra_caller = false;
                                        let mut bind_targets =
                                            resolve_target_funcs(fn_obj, iid, &callable_vals);
                                        if let Some(t) = *this {
                                            bind_targets.extend(resolve_target_funcs(
                                                t,
                                                iid,
                                                &callable_vals,
                                            ));
                                        }
                                        if !bind_targets.is_empty()
                                            && let Some(r) = inst.result
                                        {
                                            let bound_set: CallableSet = bind_targets
                                                .iter()
                                                .map(|&(cf, _)| (cf, true))
                                                .collect();
                                            changed |= extend_callables(
                                                callable_vals.entry(r).or_default(),
                                                &bound_set,
                                            );
                                        }
                                        extra_target_funcs.extend(bind_targets);
                                        if *kind == CallKind::Apply {
                                            extra_spread_unpack_all.extend_from_slice(args);
                                            extra_spread_taints_this = true;
                                        } else {
                                            extra_this_arg = args.first().copied();
                                            extra_pos_args = args.get(1..);
                                        }
                                        let any_arg_tainted = args.iter().any(|&a| {
                                            let mut a_ns = lookup_ns_cids(&ns_vals, module, a);
                                            a_ns.extend(container_ns_cids(
                                                a,
                                                iid,
                                                &ns_containers,
                                                &ns_pta_sites,
                                            ));
                                            tainted_vals.contains(&a)
                                                || is_container_tainted(
                                                    a,
                                                    iid,
                                                    &val_containers,
                                                    &val_pta_sites,
                                                )
                                                || receiver_may_hit_unsealed_ctor(
                                                    module,
                                                    callgraph,
                                                    oracle,
                                                    unsealed_ctors,
                                                    &tainted_inst_vals,
                                                    a,
                                                    iid,
                                                )
                                                || (!a_ns.is_empty()
                                                    && expand_ns_exports(
                                                        &a_ns,
                                                        links,
                                                        &tainted_mod_vals,
                                                        &tainted_mod_val_conts,
                                                        &tainted_mod_insts,
                                                        &tainted_mod_inst_conts,
                                                        &mod_ns,
                                                        &mod_ns_conts,
                                                        &mod_callables,
                                                        &mod_elems,
                                                    )
                                                    .any_val)
                                        });
                                        if (fn_tainted || any_arg_tainted)
                                            && let Some(r) = inst.result
                                        {
                                            changed |= tainted_vals.insert(r);
                                        }
                                    }
                                    Some("assign") => {
                                        if is_object_or_reflect_global(module, fn_obj) {
                                            is_handled_builtin_method = true;
                                            if *kind == CallKind::Apply {
                                                let mut any_val = false;
                                                let mut any_inst = false;
                                                let mut any_ns_sub = BTreeSet::new();
                                                let mut any_cals = BTreeSet::new();
                                                let mut any_nested_elems = BTreeSet::new();
                                                let mut inner_dsts = BTreeSet::new();
                                                for &a0 in args {
                                                    let a_elems = lookup_container_elems(
                                                        a0,
                                                        iid,
                                                        &container_elems,
                                                        &site_elems,
                                                    );
                                                    let mut c_ns = container_ns_cids(
                                                        a0,
                                                        iid,
                                                        &ns_containers,
                                                        &ns_pta_sites,
                                                    );
                                                    for &ev in &a_elems {
                                                        c_ns.extend(lookup_ns_cids(
                                                            &ns_vals, module, ev,
                                                        ));
                                                        c_ns.extend(container_ns_cids(
                                                            ev,
                                                            iid,
                                                            &ns_containers,
                                                            &ns_pta_sites,
                                                        ));
                                                        any_cals.extend(
                                                            lookup_container_callables(
                                                                ev,
                                                                iid,
                                                                &container_callables,
                                                                &site_callables,
                                                            ),
                                                        );
                                                        any_nested_elems.extend(
                                                            lookup_container_elems(
                                                                ev,
                                                                iid,
                                                                &container_elems,
                                                                &site_elems,
                                                            ),
                                                        );
                                                        if is_container_tainted(
                                                            ev,
                                                            iid,
                                                            &val_containers,
                                                            &val_pta_sites,
                                                        ) || receiver_may_hit_unsealed_ctor(
                                                            module,
                                                            callgraph,
                                                            oracle,
                                                            unsealed_ctors,
                                                            &tainted_inst_vals,
                                                            ev,
                                                            iid,
                                                        ) {
                                                            any_val = true;
                                                        }
                                                        if is_container_tainted(
                                                            ev,
                                                            iid,
                                                            &inst_containers,
                                                            &inst_pta_sites,
                                                        ) {
                                                            any_val = true;
                                                            any_inst = true;
                                                        }
                                                    }
                                                    inner_dsts.extend(a_elems);
                                                    let mut a_ns =
                                                        lookup_ns_cids(&ns_vals, module, a0);
                                                    a_ns.extend(c_ns.iter().copied());
                                                    let exp = expand_ns_exports(
                                                        &a_ns,
                                                        links,
                                                        &tainted_mod_vals,
                                                        &tainted_mod_val_conts,
                                                        &tainted_mod_insts,
                                                        &tainted_mod_inst_conts,
                                                        &mod_ns,
                                                        &mod_ns_conts,
                                                        &mod_callables,
                                                        &mod_elems,
                                                    );
                                                    let a_ic = is_container_tainted(
                                                        a0,
                                                        iid,
                                                        &inst_containers,
                                                        &inst_pta_sites,
                                                    );
                                                    any_val |= exp.any_val
                                                        || a_ic
                                                        || is_container_tainted(
                                                            a0,
                                                            iid,
                                                            &val_containers,
                                                            &val_pta_sites,
                                                        )
                                                        || receiver_may_hit_unsealed_ctor(
                                                            module,
                                                            callgraph,
                                                            oracle,
                                                            unsealed_ctors,
                                                            &tainted_inst_vals,
                                                            a0,
                                                            iid,
                                                        );
                                                    any_inst |= exp.any_inst || a_ic;
                                                    any_ns_sub.extend(exp.sub_ns);
                                                    any_ns_sub.extend(c_ns);
                                                    any_cals.extend(exp.callables);
                                                    any_nested_elems.extend(exp.elems);
                                                }
                                                if any_val {
                                                    for &a0 in args {
                                                        changed |= mark_container(
                                                            a0,
                                                            iid,
                                                            &mut val_containers,
                                                            &mut val_pta_sites,
                                                        );
                                                    }
                                                    for &dst_v in &inner_dsts {
                                                        changed |= mark_container(
                                                            dst_v,
                                                            iid,
                                                            &mut val_containers,
                                                            &mut val_pta_sites,
                                                        );
                                                    }
                                                    if let Some(r) = inst.result {
                                                        changed |= mark_container(
                                                            r,
                                                            iid,
                                                            &mut val_containers,
                                                            &mut val_pta_sites,
                                                        );
                                                    }
                                                }
                                                if any_inst {
                                                    for &a0 in args {
                                                        changed |= mark_container(
                                                            a0,
                                                            iid,
                                                            &mut inst_containers,
                                                            &mut inst_pta_sites,
                                                        );
                                                    }
                                                    for &dst_v in &inner_dsts {
                                                        changed |= mark_container(
                                                            dst_v,
                                                            iid,
                                                            &mut inst_containers,
                                                            &mut inst_pta_sites,
                                                        );
                                                    }
                                                    if let Some(r) = inst.result {
                                                        changed |= mark_container(
                                                            r,
                                                            iid,
                                                            &mut inst_containers,
                                                            &mut inst_pta_sites,
                                                        );
                                                    }
                                                }
                                                if !any_ns_sub.is_empty() {
                                                    for &a0 in args {
                                                        changed |= mark_ns_container(
                                                            a0,
                                                            iid,
                                                            &any_ns_sub,
                                                            &mut ns_containers,
                                                            &mut ns_pta_sites,
                                                        );
                                                    }
                                                    for &dst_v in &inner_dsts {
                                                        changed |= mark_ns_container(
                                                            dst_v,
                                                            iid,
                                                            &any_ns_sub,
                                                            &mut ns_containers,
                                                            &mut ns_pta_sites,
                                                        );
                                                    }
                                                    if let Some(r) = inst.result {
                                                        changed |= mark_ns_container(
                                                            r,
                                                            iid,
                                                            &any_ns_sub,
                                                            &mut ns_containers,
                                                            &mut ns_pta_sites,
                                                        );
                                                    }
                                                }
                                                if !any_cals.is_empty() {
                                                    for &a0 in args {
                                                        changed |= mark_callable_container(
                                                            a0,
                                                            iid,
                                                            &any_cals,
                                                            &mut container_callables,
                                                            &mut site_callables,
                                                        );
                                                    }
                                                    for &dst_v in &inner_dsts {
                                                        changed |= mark_callable_container(
                                                            dst_v,
                                                            iid,
                                                            &any_cals,
                                                            &mut container_callables,
                                                            &mut site_callables,
                                                        );
                                                    }
                                                    if let Some(r) = inst.result {
                                                        changed |= mark_callable_container(
                                                            r,
                                                            iid,
                                                            &any_cals,
                                                            &mut container_callables,
                                                            &mut site_callables,
                                                        );
                                                    }
                                                }
                                                if !any_nested_elems.is_empty() {
                                                    for &dst_v in &inner_dsts {
                                                        changed |= mark_container_elems(
                                                            dst_v,
                                                            iid,
                                                            &any_nested_elems,
                                                            &mut container_elems,
                                                            &mut site_elems,
                                                        );
                                                    }
                                                    if let Some(r) = inst.result {
                                                        changed |= mark_container_elems(
                                                            r,
                                                            iid,
                                                            &any_nested_elems,
                                                            &mut container_elems,
                                                            &mut site_elems,
                                                        );
                                                    }
                                                }
                                            } else {
                                                let mut any_src_val = false;
                                                let mut any_src_inst = false;
                                                let mut any_src_ns_sub = BTreeSet::new();
                                                let mut any_src_cals = BTreeSet::new();
                                                let mut any_src_elems = BTreeSet::new();
                                                for &a in args.iter().skip(1) {
                                                    let a_ns = lookup_ns_cids(&ns_vals, module, a);
                                                    let exp = expand_ns_exports(
                                                        &a_ns,
                                                        links,
                                                        &tainted_mod_vals,
                                                        &tainted_mod_val_conts,
                                                        &tainted_mod_insts,
                                                        &tainted_mod_inst_conts,
                                                        &mod_ns,
                                                        &mod_ns_conts,
                                                        &mod_callables,
                                                        &mod_elems,
                                                    );
                                                    any_src_val |= exp.any_val
                                                        || is_container_tainted(
                                                            a,
                                                            iid,
                                                            &val_containers,
                                                            &val_pta_sites,
                                                        )
                                                        || receiver_may_hit_unsealed_ctor(
                                                            module,
                                                            callgraph,
                                                            oracle,
                                                            unsealed_ctors,
                                                            &tainted_inst_vals,
                                                            a,
                                                            iid,
                                                        );
                                                    any_src_inst |= exp.any_inst
                                                        || is_container_tainted(
                                                            a,
                                                            iid,
                                                            &inst_containers,
                                                            &inst_pta_sites,
                                                        );
                                                    any_src_ns_sub.extend(exp.sub_ns);
                                                    any_src_ns_sub.extend(container_ns_cids(
                                                        a,
                                                        iid,
                                                        &ns_containers,
                                                        &ns_pta_sites,
                                                    ));
                                                    any_src_cals.extend(exp.callables);
                                                    any_src_cals.extend(
                                                        lookup_container_callables(
                                                            a,
                                                            iid,
                                                            &container_callables,
                                                            &site_callables,
                                                        ),
                                                    );
                                                    let a_els = lookup_container_elems(
                                                        a,
                                                        iid,
                                                        &container_elems,
                                                        &site_elems,
                                                    );
                                                    for &el in &a_els {
                                                        any_src_cals.extend(resolve_target_funcs(
                                                            el,
                                                            iid,
                                                            &callable_vals,
                                                        ));
                                                    }
                                                    any_src_elems.extend(exp.elems);
                                                    any_src_elems.extend(a_els);
                                                }
                                                if any_src_val {
                                                    if let Some(&dst) = args.first() {
                                                        changed |= mark_container(
                                                            dst,
                                                            iid,
                                                            &mut val_containers,
                                                            &mut val_pta_sites,
                                                        );
                                                    }
                                                    if let Some(r) = inst.result {
                                                        changed |= mark_container(
                                                            r,
                                                            iid,
                                                            &mut val_containers,
                                                            &mut val_pta_sites,
                                                        );
                                                    }
                                                } else if let Some(&dst) = args.first()
                                                    && let Some(r) = inst.result
                                                    && is_container_tainted(
                                                        dst,
                                                        iid,
                                                        &val_containers,
                                                        &val_pta_sites,
                                                    )
                                                {
                                                    changed |= mark_container(
                                                        r,
                                                        iid,
                                                        &mut val_containers,
                                                        &mut val_pta_sites,
                                                    );
                                                }

                                                if any_src_inst {
                                                    if let Some(&dst) = args.first() {
                                                        changed |= mark_container(
                                                            dst,
                                                            iid,
                                                            &mut inst_containers,
                                                            &mut inst_pta_sites,
                                                        );
                                                    }
                                                    if let Some(r) = inst.result {
                                                        changed |= mark_container(
                                                            r,
                                                            iid,
                                                            &mut inst_containers,
                                                            &mut inst_pta_sites,
                                                        );
                                                    }
                                                } else if let Some(&dst) = args.first()
                                                    && let Some(r) = inst.result
                                                    && is_container_tainted(
                                                        dst,
                                                        iid,
                                                        &inst_containers,
                                                        &inst_pta_sites,
                                                    )
                                                {
                                                    changed |= mark_container(
                                                        r,
                                                        iid,
                                                        &mut inst_containers,
                                                        &mut inst_pta_sites,
                                                    );
                                                }

                                                if !any_src_ns_sub.is_empty() {
                                                    if let Some(&dst) = args.first() {
                                                        changed |= mark_ns_container(
                                                            dst,
                                                            iid,
                                                            &any_src_ns_sub,
                                                            &mut ns_containers,
                                                            &mut ns_pta_sites,
                                                        );
                                                    }
                                                    if let Some(r) = inst.result {
                                                        changed |= mark_ns_container(
                                                            r,
                                                            iid,
                                                            &any_src_ns_sub,
                                                            &mut ns_containers,
                                                            &mut ns_pta_sites,
                                                        );
                                                    }
                                                }
                                                if !any_src_cals.is_empty() {
                                                    if let Some(&dst) = args.first() {
                                                        changed |= mark_callable_container(
                                                            dst,
                                                            iid,
                                                            &any_src_cals,
                                                            &mut container_callables,
                                                            &mut site_callables,
                                                        );
                                                    }
                                                    if let Some(r) = inst.result {
                                                        changed |= mark_callable_container(
                                                            r,
                                                            iid,
                                                            &any_src_cals,
                                                            &mut container_callables,
                                                            &mut site_callables,
                                                        );
                                                    }
                                                }
                                                if !any_src_elems.is_empty() {
                                                    if let Some(&dst) = args.first() {
                                                        changed |= mark_container_elems(
                                                            dst,
                                                            iid,
                                                            &any_src_elems,
                                                            &mut container_elems,
                                                            &mut site_elems,
                                                        );
                                                    }
                                                    if let Some(r) = inst.result {
                                                        changed |= mark_container_elems(
                                                            r,
                                                            iid,
                                                            &any_src_elems,
                                                            &mut container_elems,
                                                            &mut site_elems,
                                                        );
                                                    }
                                                }
                                                if let Some(&dst) = args.first()
                                                    && let Some(r) = inst.result
                                                {
                                                    let dst_nsc = container_ns_cids(
                                                        dst,
                                                        iid,
                                                        &ns_containers,
                                                        &ns_pta_sites,
                                                    );
                                                    if !dst_nsc.is_empty() {
                                                        changed |= mark_ns_container(
                                                            r,
                                                            iid,
                                                            &dst_nsc,
                                                            &mut ns_containers,
                                                            &mut ns_pta_sites,
                                                        );
                                                    }
                                                    let dst_cals = lookup_container_callables(
                                                        dst,
                                                        iid,
                                                        &container_callables,
                                                        &site_callables,
                                                    );
                                                    if !dst_cals.is_empty() {
                                                        changed |= mark_callable_container(
                                                            r,
                                                            iid,
                                                            &dst_cals,
                                                            &mut container_callables,
                                                            &mut site_callables,
                                                        );
                                                    }
                                                    let dst_els = lookup_container_elems(
                                                        dst,
                                                        iid,
                                                        &container_elems,
                                                        &site_elems,
                                                    );
                                                    if !dst_els.is_empty() {
                                                        changed |= mark_container_elems(
                                                            r,
                                                            iid,
                                                            &dst_els,
                                                            &mut container_elems,
                                                            &mut site_elems,
                                                        );
                                                    }
                                                }
                                            }
                                        }
                                    }
                                    Some("push" | "unshift" | "splice") => {
                                        if let Some(t) = *this {
                                            if callgraph.callees_of_call_at(iid).is_empty() {
                                                is_handled_builtin_method = true;
                                            }
                                            if args.iter().any(|&a| {
                                                tainted_vals.contains(&a)
                                                    || is_container_tainted(
                                                        a,
                                                        iid,
                                                        &val_containers,
                                                        &val_pta_sites,
                                                    )
                                            }) {
                                                changed |= mark_container(
                                                    t,
                                                    iid,
                                                    &mut val_containers,
                                                    &mut val_pta_sites,
                                                );
                                            }
                                            if args.iter().any(|&a| {
                                                tainted_inst_vals.contains(&a)
                                                    || is_container_tainted(
                                                        a,
                                                        iid,
                                                        &inst_containers,
                                                        &inst_pta_sites,
                                                    )
                                            }) {
                                                changed |= mark_container(
                                                    t,
                                                    iid,
                                                    &mut inst_containers,
                                                    &mut inst_pta_sites,
                                                );
                                            }
                                            let mut pushed_ns = BTreeSet::new();
                                            let mut pushed_cals = BTreeSet::new();
                                            for &a in args {
                                                pushed_ns
                                                    .extend(lookup_ns_cids(&ns_vals, module, a));
                                                pushed_ns.extend(container_ns_cids(
                                                    a,
                                                    iid,
                                                    &ns_containers,
                                                    &ns_pta_sites,
                                                ));
                                                pushed_cals.extend(resolve_target_funcs(
                                                    a,
                                                    iid,
                                                    &callable_vals,
                                                ));
                                                pushed_cals.extend(lookup_container_callables(
                                                    a,
                                                    iid,
                                                    &container_callables,
                                                    &site_callables,
                                                ));
                                                if *kind == CallKind::Apply {
                                                    let a_els = lookup_container_elems(
                                                        a,
                                                        iid,
                                                        &container_elems,
                                                        &site_elems,
                                                    );
                                                    changed |= mark_container_elems(
                                                        t,
                                                        iid,
                                                        &a_els,
                                                        &mut container_elems,
                                                        &mut site_elems,
                                                    );
                                                } else {
                                                    changed |= mark_single_elem(
                                                        t,
                                                        iid,
                                                        a,
                                                        &mut container_elems,
                                                        &mut site_elems,
                                                    );
                                                }
                                            }
                                            if !pushed_ns.is_empty() {
                                                changed |= mark_ns_container(
                                                    t,
                                                    iid,
                                                    &pushed_ns,
                                                    &mut ns_containers,
                                                    &mut ns_pta_sites,
                                                );
                                            }
                                            if !pushed_cals.is_empty() {
                                                changed |= mark_callable_container(
                                                    t,
                                                    iid,
                                                    &pushed_cals,
                                                    &mut container_callables,
                                                    &mut site_callables,
                                                );
                                            }
                                            if module.sym.resolve(m_sym) == Some("splice")
                                                && let Some(r) = inst.result
                                            {
                                                if is_container_tainted(
                                                    t,
                                                    iid,
                                                    &val_containers,
                                                    &val_pta_sites,
                                                ) {
                                                    changed |= mark_container(
                                                        r,
                                                        iid,
                                                        &mut val_containers,
                                                        &mut val_pta_sites,
                                                    );
                                                }
                                                if is_container_tainted(
                                                    t,
                                                    iid,
                                                    &inst_containers,
                                                    &inst_pta_sites,
                                                ) {
                                                    changed |= mark_container(
                                                        r,
                                                        iid,
                                                        &mut inst_containers,
                                                        &mut inst_pta_sites,
                                                    );
                                                }
                                                let t_ns = container_ns_cids(
                                                    t,
                                                    iid,
                                                    &ns_containers,
                                                    &ns_pta_sites,
                                                );
                                                if !t_ns.is_empty() {
                                                    changed |= mark_ns_container(
                                                        r,
                                                        iid,
                                                        &t_ns,
                                                        &mut ns_containers,
                                                        &mut ns_pta_sites,
                                                    );
                                                }
                                                let t_cals = lookup_container_callables(
                                                    t,
                                                    iid,
                                                    &container_callables,
                                                    &site_callables,
                                                );
                                                if !t_cals.is_empty() {
                                                    changed |= mark_callable_container(
                                                        r,
                                                        iid,
                                                        &t_cals,
                                                        &mut container_callables,
                                                        &mut site_callables,
                                                    );
                                                }
                                                let t_els = lookup_container_elems(
                                                    t,
                                                    iid,
                                                    &container_elems,
                                                    &site_elems,
                                                );
                                                if !t_els.is_empty() {
                                                    changed |= mark_container_elems(
                                                        r,
                                                        iid,
                                                        &t_els,
                                                        &mut container_elems,
                                                        &mut site_elems,
                                                    );
                                                }
                                            }
                                        }
                                    }
                                    Some("pop" | "shift") => {
                                        if let Some(t) = *this {
                                            if callgraph.callees_of_call_at(iid).is_empty() {
                                                is_handled_builtin_method = true;
                                            }
                                            if let Some(r) = inst.result {
                                                if is_container_tainted(
                                                    t,
                                                    iid,
                                                    &val_containers,
                                                    &val_pta_sites,
                                                ) {
                                                    changed |= tainted_vals.insert(r);
                                                    changed |= val_containers.insert(r);
                                                }
                                                if is_container_tainted(
                                                    t,
                                                    iid,
                                                    &inst_containers,
                                                    &inst_pta_sites,
                                                ) {
                                                    changed |= tainted_inst_vals.insert(r);
                                                    changed |= inst_containers.insert(r);
                                                }
                                                let t_ns = container_ns_cids(
                                                    t,
                                                    iid,
                                                    &ns_containers,
                                                    &ns_pta_sites,
                                                );
                                                if !t_ns.is_empty() {
                                                    changed |= extend_cids(
                                                        ns_vals.entry(r).or_default(),
                                                        &t_ns,
                                                    );
                                                    changed |= extend_cids(
                                                        ns_containers.entry(r).or_default(),
                                                        &t_ns,
                                                    );
                                                }
                                                let t_cals = lookup_container_callables(
                                                    t,
                                                    iid,
                                                    &container_callables,
                                                    &site_callables,
                                                );
                                                if !t_cals.is_empty() {
                                                    changed |= extend_callables(
                                                        callable_vals.entry(r).or_default(),
                                                        &t_cals,
                                                    );
                                                    changed |= extend_callables(
                                                        container_callables.entry(r).or_default(),
                                                        &t_cals,
                                                    );
                                                }
                                                let t_els = lookup_container_elems(
                                                    t,
                                                    iid,
                                                    &container_elems,
                                                    &site_elems,
                                                );
                                                if !t_els.is_empty() {
                                                    let mut nested_els = BTreeSet::new();
                                                    for ev in t_els {
                                                        nested_els.extend(lookup_container_elems(
                                                            ev,
                                                            iid,
                                                            &container_elems,
                                                            &site_elems,
                                                        ));
                                                    }
                                                    if !nested_els.is_empty() {
                                                        changed |= extend_vals(
                                                            container_elems.entry(r).or_default(),
                                                            &nested_els,
                                                        );
                                                    }
                                                }
                                            }
                                        }
                                    }
                                    Some("slice" | "concat") => {
                                        if this.is_some()
                                            && callgraph.callees_of_call_at(iid).is_empty()
                                        {
                                            is_handled_builtin_method = true;
                                        }
                                        if let Some(r) = inst.result {
                                            let is_concat =
                                                module.sym.resolve(m_sym) == Some("concat");
                                            if this.is_some_and(|t| {
                                                is_container_tainted(
                                                    t,
                                                    iid,
                                                    &val_containers,
                                                    &val_pta_sites,
                                                )
                                            }) || args.iter().any(|&a| {
                                                (is_concat && tainted_vals.contains(&a))
                                                    || is_container_tainted(
                                                        a,
                                                        iid,
                                                        &val_containers,
                                                        &val_pta_sites,
                                                    )
                                            }) {
                                                changed |= mark_container(
                                                    r,
                                                    iid,
                                                    &mut val_containers,
                                                    &mut val_pta_sites,
                                                );
                                            }
                                            if this.is_some_and(|t| {
                                                is_container_tainted(
                                                    t,
                                                    iid,
                                                    &inst_containers,
                                                    &inst_pta_sites,
                                                )
                                            }) || args.iter().any(|&a| {
                                                (is_concat && tainted_inst_vals.contains(&a))
                                                    || is_container_tainted(
                                                        a,
                                                        iid,
                                                        &inst_containers,
                                                        &inst_pta_sites,
                                                    )
                                            }) {
                                                changed |= mark_container(
                                                    r,
                                                    iid,
                                                    &mut inst_containers,
                                                    &mut inst_pta_sites,
                                                );
                                            }
                                            let mut res_ns = BTreeSet::new();
                                            let mut res_cals = BTreeSet::new();
                                            let mut res_els = BTreeSet::new();
                                            if let Some(t) = *this {
                                                res_ns.extend(container_ns_cids(
                                                    t,
                                                    iid,
                                                    &ns_containers,
                                                    &ns_pta_sites,
                                                ));
                                                res_cals.extend(lookup_container_callables(
                                                    t,
                                                    iid,
                                                    &container_callables,
                                                    &site_callables,
                                                ));
                                                res_els.extend(lookup_container_elems(
                                                    t,
                                                    iid,
                                                    &container_elems,
                                                    &site_elems,
                                                ));
                                            }
                                            for &a in args {
                                                if is_concat {
                                                    res_ns.extend(lookup_ns_cids(
                                                        &ns_vals, module, a,
                                                    ));
                                                    res_cals.extend(resolve_target_funcs(
                                                        a,
                                                        iid,
                                                        &callable_vals,
                                                    ));
                                                    res_els.insert(a);
                                                    let pa = peel_movs(module, a);
                                                    if pa != a {
                                                        res_els.insert(pa);
                                                    }
                                                }
                                                res_ns.extend(container_ns_cids(
                                                    a,
                                                    iid,
                                                    &ns_containers,
                                                    &ns_pta_sites,
                                                ));
                                                res_cals.extend(lookup_container_callables(
                                                    a,
                                                    iid,
                                                    &container_callables,
                                                    &site_callables,
                                                ));
                                                if is_concat || *kind == CallKind::Apply {
                                                    res_els.extend(lookup_container_elems(
                                                        a,
                                                        iid,
                                                        &container_elems,
                                                        &site_elems,
                                                    ));
                                                }
                                            }
                                            if !res_ns.is_empty() {
                                                changed |= mark_ns_container(
                                                    r,
                                                    iid,
                                                    &res_ns,
                                                    &mut ns_containers,
                                                    &mut ns_pta_sites,
                                                );
                                            }
                                            if !res_cals.is_empty() {
                                                changed |= mark_callable_container(
                                                    r,
                                                    iid,
                                                    &res_cals,
                                                    &mut container_callables,
                                                    &mut site_callables,
                                                );
                                            }
                                            if !res_els.is_empty() {
                                                changed |= mark_container_elems(
                                                    r,
                                                    iid,
                                                    &res_els,
                                                    &mut container_elems,
                                                    &mut site_elems,
                                                );
                                            }
                                        }
                                    }
                                    _ => {}
                                }
                                if !extra_target_funcs.is_empty()
                                    || extra_this_arg.is_some()
                                    || extra_args_list.is_some()
                                    || extra_pos_args.is_some()
                                    || !extra_spread_unpack_all.is_empty()
                                {
                                    let cg_callees = callgraph.callees_of_call_at(iid);
                                    let mut reflective_targets = extra_target_funcs;
                                    for &cg_cf in cg_callees {
                                        if !reflective_targets.iter().any(|&(f, _)| f == cg_cf) {
                                            reflective_targets.insert((cg_cf, false));
                                        }
                                    }
                                    for (cf, cf_is_bound) in reflective_targets {
                                        if record_extra_caller && !cg_callees.contains(&cf) {
                                            changed |=
                                                extra_callers.entry(cf).or_default().insert(iid);
                                        }
                                        if is_reflect_construct
                                            && unsealed_ctors.get(cf.index())
                                            && let Some(r) = inst.result
                                        {
                                            changed |= tainted_inst_vals.insert(r);
                                        }
                                        let Some(cfd) = module.func(cf) else {
                                            continue;
                                        };
                                        let cfi = cf.index();
                                        let (this_slot, formal_base, is_over_approx) =
                                            match func_bindings[cfi] {
                                                ParamBinding::OverApproxAll => (None, 0, true),
                                                ParamBinding::Precise {
                                                    this_slot,
                                                    formal_base,
                                                } => (this_slot, formal_base, false),
                                            };
                                        if !cf_is_bound && let Some(ta) = extra_this_arg {
                                            let tv = tainted_vals.contains(&ta);
                                            let ti = tainted_inst_vals.contains(&ta);
                                            let tvc = is_container_tainted(
                                                ta,
                                                iid,
                                                &val_containers,
                                                &val_pta_sites,
                                            );
                                            let tic = is_container_tainted(
                                                ta,
                                                iid,
                                                &inst_containers,
                                                &inst_pta_sites,
                                            );
                                            let tns = lookup_ns_cids(&ns_vals, module, ta);
                                            let tnsc = container_ns_cids(
                                                ta,
                                                iid,
                                                &ns_containers,
                                                &ns_pta_sites,
                                            );
                                            let tcals =
                                                resolve_target_funcs(ta, iid, &callable_vals);
                                            let tccals = lookup_container_callables(
                                                ta,
                                                iid,
                                                &container_callables,
                                                &site_callables,
                                            );
                                            let tels = lookup_container_elems(
                                                ta,
                                                iid,
                                                &container_elems,
                                                &site_elems,
                                            );
                                            if tv
                                                || ti
                                                || tvc
                                                || tic
                                                || !tns.is_empty()
                                                || !tnsc.is_empty()
                                                || !tcals.is_empty()
                                                || !tccals.is_empty()
                                                || !tels.is_empty()
                                            {
                                                let targets: &[ValueId] = if is_over_approx {
                                                    &cfd.params
                                                } else if let Some(ts) = this_slot
                                                    && let Some(sl) = cfd.params.get(ts..=ts)
                                                {
                                                    sl
                                                } else {
                                                    &[]
                                                };
                                                for &pv in targets {
                                                    if tv {
                                                        changed |= tainted_vals.insert(pv);
                                                    }
                                                    if ti {
                                                        changed |= tainted_inst_vals.insert(pv);
                                                    }
                                                    if tvc {
                                                        changed |=
                                                            mark_carrier(pv, &mut val_containers);
                                                    }
                                                    if tic {
                                                        changed |=
                                                            mark_carrier(pv, &mut inst_containers);
                                                    }
                                                    if !tns.is_empty() {
                                                        changed |= extend_cids(
                                                            ns_vals.entry(pv).or_default(),
                                                            &tns,
                                                        );
                                                    }
                                                    if !tnsc.is_empty() {
                                                        changed |= mark_ns_carrier(
                                                            pv,
                                                            &tnsc,
                                                            &mut ns_containers,
                                                        );
                                                    }
                                                    if !tcals.is_empty() {
                                                        changed |= extend_callables(
                                                            callable_vals.entry(pv).or_default(),
                                                            &tcals,
                                                        );
                                                    }
                                                    if !tccals.is_empty() {
                                                        changed |= mark_callable_carrier(
                                                            pv,
                                                            &tccals,
                                                            &mut container_callables,
                                                        );
                                                    }
                                                    if !tels.is_empty() {
                                                        changed |= mark_elems_carrier(
                                                            pv,
                                                            &tels,
                                                            &mut container_elems,
                                                        );
                                                    }
                                                }
                                            }
                                        }
                                        if let Some(al) = extra_args_list {
                                            let al_ns = lookup_ns_cids(&ns_vals, module, al);
                                            let al_exp = expand_ns_exports(
                                                &al_ns,
                                                links,
                                                &tainted_mod_vals,
                                                &tainted_mod_val_conts,
                                                &tainted_mod_insts,
                                                &tainted_mod_inst_conts,
                                                &mod_ns,
                                                &mod_ns_conts,
                                                &mod_callables,
                                                &mod_elems,
                                            );
                                            let al_vc = tainted_vals.contains(&al)
                                                || is_container_tainted(
                                                    al,
                                                    iid,
                                                    &val_containers,
                                                    &val_pta_sites,
                                                )
                                                || receiver_may_hit_unsealed_ctor(
                                                    module,
                                                    callgraph,
                                                    oracle,
                                                    unsealed_ctors,
                                                    &tainted_inst_vals,
                                                    al,
                                                    iid,
                                                )
                                                || al_exp.any_val;
                                            let al_ic = tainted_inst_vals.contains(&al)
                                                || is_container_tainted(
                                                    al,
                                                    iid,
                                                    &inst_containers,
                                                    &inst_pta_sites,
                                                )
                                                || al_exp.any_inst;
                                            let mut al_nsc = container_ns_cids(
                                                al,
                                                iid,
                                                &ns_containers,
                                                &ns_pta_sites,
                                            );
                                            al_nsc.extend(al_exp.sub_ns);
                                            let mut al_cals = lookup_container_callables(
                                                al,
                                                iid,
                                                &container_callables,
                                                &site_callables,
                                            );
                                            al_cals.extend(al_exp.callables);
                                            let mut al_els = lookup_container_elems(
                                                al,
                                                iid,
                                                &container_elems,
                                                &site_elems,
                                            );
                                            al_els.extend(al_exp.elems);
                                            let mut al_nested_els = BTreeSet::new();
                                            for &el in &al_els {
                                                al_cals.extend(resolve_target_funcs(
                                                    el,
                                                    iid,
                                                    &callable_vals,
                                                ));
                                                al_nested_els.extend(lookup_container_elems(
                                                    el,
                                                    iid,
                                                    &container_elems,
                                                    &site_elems,
                                                ));
                                            }
                                            if al_vc
                                                || al_ic
                                                || !al_nsc.is_empty()
                                                || !al_cals.is_empty()
                                                || !al_els.is_empty()
                                                || !al_nested_els.is_empty()
                                            {
                                                let formals = if is_over_approx {
                                                    &cfd.params[..]
                                                } else {
                                                    cfd.params.get(formal_base..).unwrap_or(&[])
                                                };
                                                for &pv in formals {
                                                    if al_vc {
                                                        changed |= tainted_vals.insert(pv);
                                                        changed |=
                                                            mark_carrier(pv, &mut val_containers);
                                                    }
                                                    if al_ic {
                                                        changed |= tainted_inst_vals.insert(pv);
                                                        changed |=
                                                            mark_carrier(pv, &mut inst_containers);
                                                    }
                                                    if !al_nsc.is_empty() {
                                                        changed |= extend_cids(
                                                            ns_vals.entry(pv).or_default(),
                                                            &al_nsc,
                                                        );
                                                        changed |= mark_ns_carrier(
                                                            pv,
                                                            &al_nsc,
                                                            &mut ns_containers,
                                                        );
                                                    }
                                                    if !al_cals.is_empty() {
                                                        changed |= extend_callables(
                                                            callable_vals.entry(pv).or_default(),
                                                            &al_cals,
                                                        );
                                                        changed |= mark_callable_carrier(
                                                            pv,
                                                            &al_cals,
                                                            &mut container_callables,
                                                        );
                                                    }
                                                    if !al_nested_els.is_empty() {
                                                        changed |= mark_elems_carrier(
                                                            pv,
                                                            &al_nested_els,
                                                            &mut container_elems,
                                                        );
                                                    }
                                                }
                                                for &(rv, _) in &func_rest_insts[cfi] {
                                                    if al_vc {
                                                        changed |= mark_container(
                                                            rv,
                                                            iid,
                                                            &mut val_containers,
                                                            &mut val_pta_sites,
                                                        );
                                                    }
                                                    if al_ic {
                                                        changed |= mark_container(
                                                            rv,
                                                            iid,
                                                            &mut inst_containers,
                                                            &mut inst_pta_sites,
                                                        );
                                                    }
                                                    if !al_nsc.is_empty() {
                                                        changed |= mark_ns_container(
                                                            rv,
                                                            iid,
                                                            &al_nsc,
                                                            &mut ns_containers,
                                                            &mut ns_pta_sites,
                                                        );
                                                    }
                                                    if !al_cals.is_empty() {
                                                        changed |= mark_callable_container(
                                                            rv,
                                                            iid,
                                                            &al_cals,
                                                            &mut container_callables,
                                                            &mut site_callables,
                                                        );
                                                    }
                                                    if !al_els.is_empty() {
                                                        changed |= mark_container_elems(
                                                            rv,
                                                            iid,
                                                            &al_els,
                                                            &mut container_elems,
                                                            &mut site_elems,
                                                        );
                                                    }
                                                }
                                                let dst_ex = &mut func_excess_taint[cfi];
                                                if al_vc && (!dst_ex.tv || !dst_ex.tvc) {
                                                    dst_ex.tv = true;
                                                    dst_ex.tvc = true;
                                                    changed = true;
                                                }
                                                if al_ic && (!dst_ex.ti || !dst_ex.tic) {
                                                    dst_ex.ti = true;
                                                    dst_ex.tic = true;
                                                    changed = true;
                                                }
                                                changed |= extend_cids(&mut dst_ex.ns, &al_nsc);
                                                changed |=
                                                    extend_cids(&mut dst_ex.ns_conts, &al_nsc);
                                                changed |= extend_callables(
                                                    &mut dst_ex.callables,
                                                    &al_cals,
                                                );
                                                changed |= extend_vals(&mut dst_ex.elems, &al_els);
                                            }
                                        }
                                        if !extra_spread_unpack_all.is_empty() {
                                            let mut sp_vc = false;
                                            let mut sp_ic = false;
                                            let mut sp_nsc = BTreeSet::new();
                                            let mut sp_cals = BTreeSet::new();
                                            let mut sp_els_all = BTreeSet::new();
                                            for &sp_arr in &extra_spread_unpack_all {
                                                let sp_ns =
                                                    lookup_ns_cids(&ns_vals, module, sp_arr);
                                                let sp_exp = expand_ns_exports(
                                                    &sp_ns,
                                                    links,
                                                    &tainted_mod_vals,
                                                    &tainted_mod_val_conts,
                                                    &tainted_mod_insts,
                                                    &tainted_mod_inst_conts,
                                                    &mod_ns,
                                                    &mod_ns_conts,
                                                    &mod_callables,
                                                    &mod_elems,
                                                );
                                                sp_vc |= tainted_vals.contains(&sp_arr)
                                                    || is_container_tainted(
                                                        sp_arr,
                                                        iid,
                                                        &val_containers,
                                                        &val_pta_sites,
                                                    )
                                                    || receiver_may_hit_unsealed_ctor(
                                                        module,
                                                        callgraph,
                                                        oracle,
                                                        unsealed_ctors,
                                                        &tainted_inst_vals,
                                                        sp_arr,
                                                        iid,
                                                    )
                                                    || sp_exp.any_val;
                                                sp_ic |= tainted_inst_vals.contains(&sp_arr)
                                                    || is_container_tainted(
                                                        sp_arr,
                                                        iid,
                                                        &inst_containers,
                                                        &inst_pta_sites,
                                                    )
                                                    || sp_exp.any_inst;
                                                sp_nsc.extend(container_ns_cids(
                                                    sp_arr,
                                                    iid,
                                                    &ns_containers,
                                                    &ns_pta_sites,
                                                ));
                                                sp_nsc.extend(sp_exp.sub_ns);
                                                sp_cals.extend(lookup_container_callables(
                                                    sp_arr,
                                                    iid,
                                                    &container_callables,
                                                    &site_callables,
                                                ));
                                                sp_cals.extend(sp_exp.callables);
                                                let mut sp_els = lookup_container_elems(
                                                    sp_arr,
                                                    iid,
                                                    &container_elems,
                                                    &site_elems,
                                                );
                                                sp_els.extend(sp_exp.elems);
                                                for &el in &sp_els {
                                                    sp_vc |= tainted_vals.contains(&el)
                                                        || is_container_tainted(
                                                            el,
                                                            iid,
                                                            &val_containers,
                                                            &val_pta_sites,
                                                        )
                                                        || receiver_may_hit_unsealed_ctor(
                                                            module,
                                                            callgraph,
                                                            oracle,
                                                            unsealed_ctors,
                                                            &tainted_inst_vals,
                                                            el,
                                                            iid,
                                                        );
                                                    sp_ic |= tainted_inst_vals.contains(&el)
                                                        || is_container_tainted(
                                                            el,
                                                            iid,
                                                            &inst_containers,
                                                            &inst_pta_sites,
                                                        );
                                                    sp_nsc.extend(lookup_ns_cids(
                                                        &ns_vals, module, el,
                                                    ));
                                                    sp_nsc.extend(container_ns_cids(
                                                        el,
                                                        iid,
                                                        &ns_containers,
                                                        &ns_pta_sites,
                                                    ));
                                                    sp_cals.extend(resolve_target_funcs(
                                                        el,
                                                        iid,
                                                        &callable_vals,
                                                    ));
                                                    sp_cals.extend(lookup_container_callables(
                                                        el,
                                                        iid,
                                                        &container_callables,
                                                        &site_callables,
                                                    ));
                                                    sp_els_all.extend(lookup_container_elems(
                                                        el,
                                                        iid,
                                                        &container_elems,
                                                        &site_elems,
                                                    ));
                                                }
                                                sp_els_all.extend(sp_els);
                                            }
                                            if !sp_nsc.is_empty() {
                                                let inner_exp = expand_ns_exports(
                                                    &sp_nsc,
                                                    links,
                                                    &tainted_mod_vals,
                                                    &tainted_mod_val_conts,
                                                    &tainted_mod_insts,
                                                    &tainted_mod_inst_conts,
                                                    &mod_ns,
                                                    &mod_ns_conts,
                                                    &mod_callables,
                                                    &mod_elems,
                                                );
                                                sp_vc |= inner_exp.any_val;
                                                sp_ic |= inner_exp.any_inst;
                                                sp_nsc.extend(inner_exp.sub_ns);
                                                sp_cals.extend(inner_exp.callables);
                                                sp_els_all.extend(inner_exp.elems);
                                            }
                                            if sp_vc
                                                || sp_ic
                                                || !sp_nsc.is_empty()
                                                || !sp_cals.is_empty()
                                                || !sp_els_all.is_empty()
                                            {
                                                let mut target_params: Vec<ValueId> = Vec::new();
                                                if is_over_approx {
                                                    target_params.extend_from_slice(&cfd.params);
                                                } else {
                                                    if extra_spread_taints_this
                                                        && !cf_is_bound
                                                        && let Some(ts) = this_slot
                                                        && let Some(&tpv) = cfd.params.get(ts)
                                                    {
                                                        target_params.push(tpv);
                                                    }
                                                    if let Some(formals) =
                                                        cfd.params.get(formal_base..)
                                                    {
                                                        target_params.extend_from_slice(formals);
                                                    }
                                                }
                                                for pv in target_params {
                                                    if sp_vc {
                                                        changed |= tainted_vals.insert(pv);
                                                        changed |=
                                                            mark_carrier(pv, &mut val_containers);
                                                    }
                                                    if sp_ic {
                                                        changed |= tainted_inst_vals.insert(pv);
                                                        changed |=
                                                            mark_carrier(pv, &mut inst_containers);
                                                    }
                                                    if !sp_nsc.is_empty() {
                                                        changed |= extend_cids(
                                                            ns_vals.entry(pv).or_default(),
                                                            &sp_nsc,
                                                        );
                                                        changed |= mark_ns_carrier(
                                                            pv,
                                                            &sp_nsc,
                                                            &mut ns_containers,
                                                        );
                                                    }
                                                    if !sp_cals.is_empty() {
                                                        changed |= extend_callables(
                                                            callable_vals.entry(pv).or_default(),
                                                            &sp_cals,
                                                        );
                                                        changed |= mark_callable_carrier(
                                                            pv,
                                                            &sp_cals,
                                                            &mut container_callables,
                                                        );
                                                    }
                                                    if !sp_els_all.is_empty() {
                                                        changed |= mark_elems_carrier(
                                                            pv,
                                                            &sp_els_all,
                                                            &mut container_elems,
                                                        );
                                                    }
                                                }
                                                for &(rv, _) in &func_rest_insts[cfi] {
                                                    if sp_vc {
                                                        changed |= mark_container(
                                                            rv,
                                                            iid,
                                                            &mut val_containers,
                                                            &mut val_pta_sites,
                                                        );
                                                    }
                                                    if sp_ic {
                                                        changed |= mark_container(
                                                            rv,
                                                            iid,
                                                            &mut inst_containers,
                                                            &mut inst_pta_sites,
                                                        );
                                                    }
                                                    if !sp_nsc.is_empty() {
                                                        changed |= mark_ns_container(
                                                            rv,
                                                            iid,
                                                            &sp_nsc,
                                                            &mut ns_containers,
                                                            &mut ns_pta_sites,
                                                        );
                                                    }
                                                    if !sp_cals.is_empty() {
                                                        changed |= mark_callable_container(
                                                            rv,
                                                            iid,
                                                            &sp_cals,
                                                            &mut container_callables,
                                                            &mut site_callables,
                                                        );
                                                    }
                                                    if !sp_els_all.is_empty() {
                                                        changed |= mark_container_elems(
                                                            rv,
                                                            iid,
                                                            &sp_els_all,
                                                            &mut container_elems,
                                                            &mut site_elems,
                                                        );
                                                    }
                                                }
                                                let dst_ex = &mut func_excess_taint[cfi];
                                                if sp_vc && (!dst_ex.tv || !dst_ex.tvc) {
                                                    dst_ex.tv = true;
                                                    dst_ex.tvc = true;
                                                    changed = true;
                                                }
                                                if sp_ic && (!dst_ex.ti || !dst_ex.tic) {
                                                    dst_ex.ti = true;
                                                    dst_ex.tic = true;
                                                    changed = true;
                                                }
                                                changed |= extend_cids(&mut dst_ex.ns, &sp_nsc);
                                                changed |=
                                                    extend_cids(&mut dst_ex.ns_conts, &sp_nsc);
                                                changed |= extend_callables(
                                                    &mut dst_ex.callables,
                                                    &sp_cals,
                                                );
                                                changed |=
                                                    extend_vals(&mut dst_ex.elems, &sp_els_all);
                                            }
                                        }
                                        if let Some(pargs) = extra_pos_args {
                                            let callee_nf =
                                                cfd.params.len().saturating_sub(formal_base);
                                            for (k, &av) in pargs.iter().enumerate() {
                                                let tv = tainted_vals.contains(&av);
                                                let ti = tainted_inst_vals.contains(&av);
                                                let tvc = is_container_tainted(
                                                    av,
                                                    iid,
                                                    &val_containers,
                                                    &val_pta_sites,
                                                );
                                                let tic = is_container_tainted(
                                                    av,
                                                    iid,
                                                    &inst_containers,
                                                    &inst_pta_sites,
                                                );
                                                let ans = lookup_ns_cids(&ns_vals, module, av);
                                                let ansc = container_ns_cids(
                                                    av,
                                                    iid,
                                                    &ns_containers,
                                                    &ns_pta_sites,
                                                );
                                                let acals =
                                                    resolve_target_funcs(av, iid, &callable_vals);
                                                let accals = lookup_container_callables(
                                                    av,
                                                    iid,
                                                    &container_callables,
                                                    &site_callables,
                                                );
                                                let aels = lookup_container_elems(
                                                    av,
                                                    iid,
                                                    &container_elems,
                                                    &site_elems,
                                                );
                                                let has_flow = tv
                                                    || ti
                                                    || tvc
                                                    || tic
                                                    || !ans.is_empty()
                                                    || !ansc.is_empty()
                                                    || !acals.is_empty()
                                                    || !accals.is_empty()
                                                    || !aels.is_empty();
                                                if is_over_approx || cf_is_bound {
                                                    if has_flow {
                                                        let targets = if is_over_approx {
                                                            &cfd.params[..]
                                                        } else {
                                                            cfd.params
                                                                .get(formal_base..)
                                                                .unwrap_or(&[])
                                                        };
                                                        for &pv in targets {
                                                            if tv {
                                                                changed |= tainted_vals.insert(pv);
                                                            }
                                                            if ti {
                                                                changed |=
                                                                    tainted_inst_vals.insert(pv);
                                                            }
                                                            if tvc {
                                                                changed |= mark_carrier(
                                                                    pv,
                                                                    &mut val_containers,
                                                                );
                                                            }
                                                            if tic {
                                                                changed |= mark_carrier(
                                                                    pv,
                                                                    &mut inst_containers,
                                                                );
                                                            }
                                                            if !ans.is_empty() {
                                                                changed |= extend_cids(
                                                                    ns_vals.entry(pv).or_default(),
                                                                    &ans,
                                                                );
                                                            }
                                                            if !ansc.is_empty() {
                                                                changed |= mark_ns_carrier(
                                                                    pv,
                                                                    &ansc,
                                                                    &mut ns_containers,
                                                                );
                                                            }
                                                            if !acals.is_empty() {
                                                                changed |= extend_callables(
                                                                    callable_vals
                                                                        .entry(pv)
                                                                        .or_default(),
                                                                    &acals,
                                                                );
                                                            }
                                                            if !accals.is_empty() {
                                                                changed |= mark_callable_carrier(
                                                                    pv,
                                                                    &accals,
                                                                    &mut container_callables,
                                                                );
                                                            }
                                                            if !aels.is_empty() {
                                                                changed |= mark_elems_carrier(
                                                                    pv,
                                                                    &aels,
                                                                    &mut container_elems,
                                                                );
                                                            }
                                                        }
                                                    }
                                                    let dst_ex = &mut func_excess_taint[cfi];
                                                    if tv && !dst_ex.tv {
                                                        dst_ex.tv = true;
                                                        changed = true;
                                                    }
                                                    if ti && !dst_ex.ti {
                                                        dst_ex.ti = true;
                                                        changed = true;
                                                    }
                                                    if tvc && !dst_ex.tvc {
                                                        dst_ex.tvc = true;
                                                        changed = true;
                                                    }
                                                    if tic && !dst_ex.tic {
                                                        dst_ex.tic = true;
                                                        changed = true;
                                                    }
                                                    changed |= extend_cids(&mut dst_ex.ns, &ans);
                                                    changed |=
                                                        extend_cids(&mut dst_ex.ns_conts, &ansc);
                                                    changed |= extend_callables(
                                                        &mut dst_ex.callables,
                                                        &acals,
                                                    );
                                                    changed |= extend_callables(
                                                        &mut dst_ex.callables,
                                                        &accals,
                                                    );
                                                    changed |= dst_ex.elems.insert(av);
                                                    let pav = peel_movs(module, av);
                                                    if pav != av {
                                                        changed |= dst_ex.elems.insert(pav);
                                                    }
                                                } else if has_flow
                                                    && let Some(&pv) =
                                                        cfd.params.get(formal_base + k)
                                                {
                                                    if tv {
                                                        changed |= tainted_vals.insert(pv);
                                                    }
                                                    if ti {
                                                        changed |= tainted_inst_vals.insert(pv);
                                                    }
                                                    if tvc {
                                                        changed |=
                                                            mark_carrier(pv, &mut val_containers);
                                                    }
                                                    if tic {
                                                        changed |=
                                                            mark_carrier(pv, &mut inst_containers);
                                                    }
                                                    if !ans.is_empty() {
                                                        changed |= extend_cids(
                                                            ns_vals.entry(pv).or_default(),
                                                            &ans,
                                                        );
                                                    }
                                                    if !ansc.is_empty() {
                                                        changed |= mark_ns_carrier(
                                                            pv,
                                                            &ansc,
                                                            &mut ns_containers,
                                                        );
                                                    }
                                                    if !acals.is_empty() {
                                                        changed |= extend_callables(
                                                            callable_vals.entry(pv).or_default(),
                                                            &acals,
                                                        );
                                                    }
                                                    if !accals.is_empty() {
                                                        changed |= mark_callable_carrier(
                                                            pv,
                                                            &accals,
                                                            &mut container_callables,
                                                        );
                                                    }
                                                    if !aels.is_empty() {
                                                        changed |= mark_elems_carrier(
                                                            pv,
                                                            &aels,
                                                            &mut container_elems,
                                                        );
                                                    }
                                                } else if k >= callee_nf {
                                                    let dst_ex = &mut func_excess_taint[cfi];
                                                    if tv && !dst_ex.tv {
                                                        dst_ex.tv = true;
                                                        changed = true;
                                                    }
                                                    if ti && !dst_ex.ti {
                                                        dst_ex.ti = true;
                                                        changed = true;
                                                    }
                                                    if tvc && !dst_ex.tvc {
                                                        dst_ex.tvc = true;
                                                        changed = true;
                                                    }
                                                    if tic && !dst_ex.tic {
                                                        dst_ex.tic = true;
                                                        changed = true;
                                                    }
                                                    changed |= extend_cids(&mut dst_ex.ns, &ans);
                                                    changed |=
                                                        extend_cids(&mut dst_ex.ns_conts, &ansc);
                                                    changed |= extend_callables(
                                                        &mut dst_ex.callables,
                                                        &acals,
                                                    );
                                                    changed |= extend_callables(
                                                        &mut dst_ex.callables,
                                                        &accals,
                                                    );
                                                    changed |= dst_ex.elems.insert(av);
                                                    let pav = peel_movs(module, av);
                                                    if pav != av {
                                                        changed |= dst_ex.elems.insert(pav);
                                                    }
                                                }
                                                for &(rv, start) in &func_rest_insts[cfi] {
                                                    if is_over_approx || cf_is_bound || k >= start {
                                                        if tv || tvc {
                                                            changed |= mark_container(
                                                                rv,
                                                                iid,
                                                                &mut val_containers,
                                                                &mut val_pta_sites,
                                                            );
                                                        }
                                                        if ti || tic {
                                                            changed |= mark_container(
                                                                rv,
                                                                iid,
                                                                &mut inst_containers,
                                                                &mut inst_pta_sites,
                                                            );
                                                        }
                                                        let mut all_ns = ans.clone();
                                                        all_ns.extend(ansc.iter().copied());
                                                        if !all_ns.is_empty() {
                                                            changed |= mark_ns_container(
                                                                rv,
                                                                iid,
                                                                &all_ns,
                                                                &mut ns_containers,
                                                                &mut ns_pta_sites,
                                                            );
                                                        }
                                                        let mut all_cals = acals.clone();
                                                        all_cals.extend(accals.iter().copied());
                                                        if !all_cals.is_empty() {
                                                            changed |= mark_callable_container(
                                                                rv,
                                                                iid,
                                                                &all_cals,
                                                                &mut container_callables,
                                                                &mut site_callables,
                                                            );
                                                        }
                                                        changed |= mark_single_elem(
                                                            rv,
                                                            iid,
                                                            av,
                                                            &mut container_elems,
                                                            &mut site_elems,
                                                        );
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            if reopened_calls.contains(&iid)
                                && let Some(r) = inst.result
                            {
                                changed |= tainted_vals.insert(r);
                                changed |= tainted_inst_vals.insert(r);
                                changed |= val_containers.insert(r);
                                changed |= inst_containers.insert(r);
                            }

                            let is_spread = matches!(
                                kind,
                                CallKind::Apply | CallKind::NewSpread | CallKind::SuperSpread
                            );
                            let cg_callees = callgraph.callees_of_call_at(iid);
                            let mut direct_targets: CallableSet = if !is_handled_builtin_method {
                                resolve_target_funcs(*callee, iid, &callable_vals)
                            } else {
                                BTreeSet::new()
                            };
                            for &cg_cf in cg_callees {
                                if !direct_targets.iter().any(|&(f, _)| f == cg_cf) {
                                    direct_targets.insert((cg_cf, false));
                                }
                            }
                            for (cf, cf_is_bound) in direct_targets {
                                if !cg_callees.contains(&cf) {
                                    changed |= extra_callers.entry(cf).or_default().insert(iid);
                                }
                                if matches!(kind, CallKind::New | CallKind::NewSpread)
                                    && unsealed_ctors.get(cf.index())
                                    && let Some(r) = inst.result
                                {
                                    changed |= tainted_inst_vals.insert(r);
                                }
                                let Some(cfd) = module.func(cf) else {
                                    continue;
                                };
                                let cfi = cf.index();
                                if *kind == CallKind::SuperForwardAllArgs {
                                    let caller_formals: &[ValueId] = match func_bindings[fi] {
                                        ParamBinding::Precise {
                                            formal_base: c_base,
                                            ..
                                        } => fd.params.get(c_base..).unwrap_or(&[]),
                                        ParamBinding::OverApproxAll => &fd.params,
                                    };
                                    let ex_fi = func_excess_taint[fi].clone();
                                    match func_bindings[cfi] {
                                        ParamBinding::OverApproxAll => {
                                            let mut any_tv = ex_fi.tv;
                                            let mut any_ti = ex_fi.ti;
                                            let mut any_tvc = ex_fi.tvc;
                                            let mut any_tic = ex_fi.tic;
                                            let mut any_ns = ex_fi.ns.clone();
                                            let mut any_nsc = ex_fi.ns_conts.clone();
                                            let mut any_cals = ex_fi.callables.clone();
                                            let mut any_ccals = ex_fi.callables.clone();
                                            let mut any_els = ex_fi.elems.clone();
                                            for ov in this
                                                .iter()
                                                .copied()
                                                .chain(args.first().copied())
                                                .chain(caller_formals.iter().copied())
                                            {
                                                any_tv |= tainted_vals.contains(&ov);
                                                any_ti |= tainted_inst_vals.contains(&ov);
                                                any_tvc |= is_container_tainted(
                                                    ov,
                                                    iid,
                                                    &val_containers,
                                                    &val_pta_sites,
                                                );
                                                any_tic |= is_container_tainted(
                                                    ov,
                                                    iid,
                                                    &inst_containers,
                                                    &inst_pta_sites,
                                                );
                                                any_ns.extend(lookup_ns_cids(&ns_vals, module, ov));
                                                any_nsc.extend(container_ns_cids(
                                                    ov,
                                                    iid,
                                                    &ns_containers,
                                                    &ns_pta_sites,
                                                ));
                                                any_cals.extend(resolve_target_funcs(
                                                    ov,
                                                    iid,
                                                    &callable_vals,
                                                ));
                                                any_ccals.extend(lookup_container_callables(
                                                    ov,
                                                    iid,
                                                    &container_callables,
                                                    &site_callables,
                                                ));
                                                any_els.extend(lookup_container_elems(
                                                    ov,
                                                    iid,
                                                    &container_elems,
                                                    &site_elems,
                                                ));
                                            }
                                            for &(c_rv, _) in &func_rest_insts[fi] {
                                                let rv_vc = is_container_tainted(
                                                    c_rv,
                                                    iid,
                                                    &val_containers,
                                                    &val_pta_sites,
                                                );
                                                let rv_ic = is_container_tainted(
                                                    c_rv,
                                                    iid,
                                                    &inst_containers,
                                                    &inst_pta_sites,
                                                );
                                                any_tv |= rv_vc;
                                                any_tvc |= rv_vc;
                                                any_ti |= rv_ic;
                                                any_tic |= rv_ic;
                                                let rv_nsc = container_ns_cids(
                                                    c_rv,
                                                    iid,
                                                    &ns_containers,
                                                    &ns_pta_sites,
                                                );
                                                any_ns.extend(rv_nsc.iter().copied());
                                                any_nsc.extend(rv_nsc);
                                                let rv_cals = lookup_container_callables(
                                                    c_rv,
                                                    iid,
                                                    &container_callables,
                                                    &site_callables,
                                                );
                                                any_cals.extend(rv_cals.iter().copied());
                                                any_ccals.extend(rv_cals);
                                                any_els.extend(lookup_container_elems(
                                                    c_rv,
                                                    iid,
                                                    &container_elems,
                                                    &site_elems,
                                                ));
                                            }
                                            if any_tv
                                                || any_ti
                                                || any_tvc
                                                || any_tic
                                                || !any_ns.is_empty()
                                                || !any_nsc.is_empty()
                                                || !any_cals.is_empty()
                                                || !any_ccals.is_empty()
                                                || !any_els.is_empty()
                                            {
                                                for &pv in &cfd.params {
                                                    if any_tv {
                                                        changed |= tainted_vals.insert(pv);
                                                    }
                                                    if any_ti {
                                                        changed |= tainted_inst_vals.insert(pv);
                                                    }
                                                    if any_tvc {
                                                        changed |=
                                                            mark_carrier(pv, &mut val_containers);
                                                    }
                                                    if any_tic {
                                                        changed |=
                                                            mark_carrier(pv, &mut inst_containers);
                                                    }
                                                    if !any_ns.is_empty() {
                                                        changed |= extend_cids(
                                                            ns_vals.entry(pv).or_default(),
                                                            &any_ns,
                                                        );
                                                    }
                                                    if !any_nsc.is_empty() {
                                                        changed |= mark_ns_carrier(
                                                            pv,
                                                            &any_nsc,
                                                            &mut ns_containers,
                                                        );
                                                    }
                                                    if !any_cals.is_empty() {
                                                        changed |= extend_callables(
                                                            callable_vals.entry(pv).or_default(),
                                                            &any_cals,
                                                        );
                                                    }
                                                    if !any_ccals.is_empty() {
                                                        changed |= mark_callable_carrier(
                                                            pv,
                                                            &any_ccals,
                                                            &mut container_callables,
                                                        );
                                                    }
                                                    if !any_els.is_empty() {
                                                        changed |= mark_elems_carrier(
                                                            pv,
                                                            &any_els,
                                                            &mut container_elems,
                                                        );
                                                    }
                                                }
                                                let mut all_cals = any_cals.clone();
                                                all_cals.extend(any_ccals.iter().copied());
                                                for &(rv, _) in &func_rest_insts[cfi] {
                                                    if any_tv || any_tvc {
                                                        changed |= mark_container(
                                                            rv,
                                                            iid,
                                                            &mut val_containers,
                                                            &mut val_pta_sites,
                                                        );
                                                    }
                                                    if any_ti || any_tic {
                                                        changed |= mark_container(
                                                            rv,
                                                            iid,
                                                            &mut inst_containers,
                                                            &mut inst_pta_sites,
                                                        );
                                                    }
                                                    let mut all_ns = any_ns.clone();
                                                    all_ns.extend(any_nsc.iter().copied());
                                                    if !all_ns.is_empty() {
                                                        changed |= mark_ns_container(
                                                            rv,
                                                            iid,
                                                            &all_ns,
                                                            &mut ns_containers,
                                                            &mut ns_pta_sites,
                                                        );
                                                    }
                                                    if !all_cals.is_empty() {
                                                        changed |= mark_callable_container(
                                                            rv,
                                                            iid,
                                                            &all_cals,
                                                            &mut container_callables,
                                                            &mut site_callables,
                                                        );
                                                    }
                                                    if !any_els.is_empty() {
                                                        changed |= mark_container_elems(
                                                            rv,
                                                            iid,
                                                            &any_els,
                                                            &mut container_elems,
                                                            &mut site_elems,
                                                        );
                                                    }
                                                }
                                                let dst_ex = &mut func_excess_taint[cfi];
                                                if any_tv && !dst_ex.tv {
                                                    dst_ex.tv = true;
                                                    changed = true;
                                                }
                                                if any_ti && !dst_ex.ti {
                                                    dst_ex.ti = true;
                                                    changed = true;
                                                }
                                                if any_tvc && !dst_ex.tvc {
                                                    dst_ex.tvc = true;
                                                    changed = true;
                                                }
                                                if any_tic && !dst_ex.tic {
                                                    dst_ex.tic = true;
                                                    changed = true;
                                                }
                                                changed |= extend_cids(&mut dst_ex.ns, &any_ns);
                                                changed |=
                                                    extend_cids(&mut dst_ex.ns_conts, &any_nsc);
                                                changed |= extend_callables(
                                                    &mut dst_ex.callables,
                                                    &all_cals,
                                                );
                                                changed |= extend_vals(&mut dst_ex.elems, &any_els);
                                            }
                                        }
                                        ParamBinding::Precise {
                                            this_slot,
                                            formal_base,
                                        } => {
                                            if let Some(ts) = this_slot
                                                && let Some(&pv) = cfd.params.get(ts)
                                            {
                                                for t in this
                                                    .iter()
                                                    .copied()
                                                    .chain(args.first().copied())
                                                {
                                                    if tainted_vals.contains(&t) {
                                                        changed |= tainted_vals.insert(pv);
                                                    }
                                                    if tainted_inst_vals.contains(&t) {
                                                        changed |= tainted_inst_vals.insert(pv);
                                                    }
                                                    if is_container_tainted(
                                                        t,
                                                        iid,
                                                        &val_containers,
                                                        &val_pta_sites,
                                                    ) {
                                                        changed |=
                                                            mark_carrier(pv, &mut val_containers);
                                                    }
                                                    if is_container_tainted(
                                                        t,
                                                        iid,
                                                        &inst_containers,
                                                        &inst_pta_sites,
                                                    ) {
                                                        changed |=
                                                            mark_carrier(pv, &mut inst_containers);
                                                    }
                                                    let tns = lookup_ns_cids(&ns_vals, module, t);
                                                    if !tns.is_empty() {
                                                        changed |= extend_cids(
                                                            ns_vals.entry(pv).or_default(),
                                                            &tns,
                                                        );
                                                    }
                                                    let tnsc = container_ns_cids(
                                                        t,
                                                        iid,
                                                        &ns_containers,
                                                        &ns_pta_sites,
                                                    );
                                                    if !tnsc.is_empty() {
                                                        changed |= mark_ns_carrier(
                                                            pv,
                                                            &tnsc,
                                                            &mut ns_containers,
                                                        );
                                                    }
                                                    let tcals = resolve_target_funcs(
                                                        t,
                                                        iid,
                                                        &callable_vals,
                                                    );
                                                    if !tcals.is_empty() {
                                                        changed |= extend_callables(
                                                            callable_vals.entry(pv).or_default(),
                                                            &tcals,
                                                        );
                                                    }
                                                    let tccals = lookup_container_callables(
                                                        t,
                                                        iid,
                                                        &container_callables,
                                                        &site_callables,
                                                    );
                                                    if !tccals.is_empty() {
                                                        changed |= mark_callable_carrier(
                                                            pv,
                                                            &tccals,
                                                            &mut container_callables,
                                                        );
                                                    }
                                                    let tels = lookup_container_elems(
                                                        t,
                                                        iid,
                                                        &container_elems,
                                                        &site_elems,
                                                    );
                                                    if !tels.is_empty() {
                                                        changed |= mark_elems_carrier(
                                                            pv,
                                                            &tels,
                                                            &mut container_elems,
                                                        );
                                                    }
                                                }
                                            }
                                            let callee_nf =
                                                cfd.params.len().saturating_sub(formal_base);
                                            if matches!(
                                                func_bindings[fi],
                                                ParamBinding::OverApproxAll
                                            ) {
                                                let mut any_tv = ex_fi.tv;
                                                let mut any_ti = ex_fi.ti;
                                                let mut any_tvc = ex_fi.tvc;
                                                let mut any_tic = ex_fi.tic;
                                                let mut any_ns = ex_fi.ns.clone();
                                                let mut any_nsc = ex_fi.ns_conts.clone();
                                                let mut any_cals = ex_fi.callables.clone();
                                                let mut any_ccals = ex_fi.callables.clone();
                                                let mut any_els = ex_fi.elems.clone();
                                                for &ov in caller_formals {
                                                    any_tv |= tainted_vals.contains(&ov);
                                                    any_ti |= tainted_inst_vals.contains(&ov);
                                                    any_tvc |= is_container_tainted(
                                                        ov,
                                                        iid,
                                                        &val_containers,
                                                        &val_pta_sites,
                                                    );
                                                    any_tic |= is_container_tainted(
                                                        ov,
                                                        iid,
                                                        &inst_containers,
                                                        &inst_pta_sites,
                                                    );
                                                    any_ns.extend(lookup_ns_cids(
                                                        &ns_vals, module, ov,
                                                    ));
                                                    any_nsc.extend(container_ns_cids(
                                                        ov,
                                                        iid,
                                                        &ns_containers,
                                                        &ns_pta_sites,
                                                    ));
                                                    any_cals.extend(resolve_target_funcs(
                                                        ov,
                                                        iid,
                                                        &callable_vals,
                                                    ));
                                                    any_ccals.extend(lookup_container_callables(
                                                        ov,
                                                        iid,
                                                        &container_callables,
                                                        &site_callables,
                                                    ));
                                                    any_els.extend(lookup_container_elems(
                                                        ov,
                                                        iid,
                                                        &container_elems,
                                                        &site_elems,
                                                    ));
                                                }
                                                if any_tv
                                                    || any_ti
                                                    || any_tvc
                                                    || any_tic
                                                    || !any_ns.is_empty()
                                                    || !any_nsc.is_empty()
                                                    || !any_cals.is_empty()
                                                    || !any_ccals.is_empty()
                                                    || !any_els.is_empty()
                                                {
                                                    for &pv in cfd.params.iter().skip(formal_base) {
                                                        if any_tv {
                                                            changed |= tainted_vals.insert(pv);
                                                        }
                                                        if any_ti {
                                                            changed |= tainted_inst_vals.insert(pv);
                                                        }
                                                        if any_tvc {
                                                            changed |= mark_carrier(
                                                                pv,
                                                                &mut val_containers,
                                                            );
                                                        }
                                                        if any_tic {
                                                            changed |= mark_carrier(
                                                                pv,
                                                                &mut inst_containers,
                                                            );
                                                        }
                                                        if !any_ns.is_empty() {
                                                            changed |= extend_cids(
                                                                ns_vals.entry(pv).or_default(),
                                                                &any_ns,
                                                            );
                                                        }
                                                        if !any_nsc.is_empty() {
                                                            changed |= mark_ns_carrier(
                                                                pv,
                                                                &any_nsc,
                                                                &mut ns_containers,
                                                            );
                                                        }
                                                        if !any_cals.is_empty() {
                                                            changed |= extend_callables(
                                                                callable_vals
                                                                    .entry(pv)
                                                                    .or_default(),
                                                                &any_cals,
                                                            );
                                                        }
                                                        if !any_ccals.is_empty() {
                                                            changed |= mark_callable_carrier(
                                                                pv,
                                                                &any_ccals,
                                                                &mut container_callables,
                                                            );
                                                        }
                                                        if !any_els.is_empty() {
                                                            changed |= mark_elems_carrier(
                                                                pv,
                                                                &any_els,
                                                                &mut container_elems,
                                                            );
                                                        }
                                                    }
                                                    let mut all_cals = any_cals.clone();
                                                    all_cals.extend(any_ccals.iter().copied());
                                                    for &(rv, _) in &func_rest_insts[cfi] {
                                                        if any_tv || any_tvc {
                                                            changed |= mark_container(
                                                                rv,
                                                                iid,
                                                                &mut val_containers,
                                                                &mut val_pta_sites,
                                                            );
                                                        }
                                                        if any_ti || any_tic {
                                                            changed |= mark_container(
                                                                rv,
                                                                iid,
                                                                &mut inst_containers,
                                                                &mut inst_pta_sites,
                                                            );
                                                        }
                                                        let mut all_ns = any_ns.clone();
                                                        all_ns.extend(any_nsc.iter().copied());
                                                        if !all_ns.is_empty() {
                                                            changed |= mark_ns_container(
                                                                rv,
                                                                iid,
                                                                &all_ns,
                                                                &mut ns_containers,
                                                                &mut ns_pta_sites,
                                                            );
                                                        }
                                                        if !all_cals.is_empty() {
                                                            changed |= mark_callable_container(
                                                                rv,
                                                                iid,
                                                                &all_cals,
                                                                &mut container_callables,
                                                                &mut site_callables,
                                                            );
                                                        }
                                                        if !any_els.is_empty() {
                                                            changed |= mark_container_elems(
                                                                rv,
                                                                iid,
                                                                &any_els,
                                                                &mut container_elems,
                                                                &mut site_elems,
                                                            );
                                                        }
                                                    }
                                                    let dst_ex = &mut func_excess_taint[cfi];
                                                    if any_tv && !dst_ex.tv {
                                                        dst_ex.tv = true;
                                                        changed = true;
                                                    }
                                                    if any_ti && !dst_ex.ti {
                                                        dst_ex.ti = true;
                                                        changed = true;
                                                    }
                                                    if any_tvc && !dst_ex.tvc {
                                                        dst_ex.tvc = true;
                                                        changed = true;
                                                    }
                                                    if any_tic && !dst_ex.tic {
                                                        dst_ex.tic = true;
                                                        changed = true;
                                                    }
                                                    changed |= extend_cids(&mut dst_ex.ns, &any_ns);
                                                    changed |=
                                                        extend_cids(&mut dst_ex.ns_conts, &any_nsc);
                                                    changed |= extend_callables(
                                                        &mut dst_ex.callables,
                                                        &all_cals,
                                                    );
                                                    changed |=
                                                        extend_vals(&mut dst_ex.elems, &any_els);
                                                }
                                            } else {
                                                for (i, &av) in caller_formals.iter().enumerate() {
                                                    let tv = tainted_vals.contains(&av);
                                                    let ti = tainted_inst_vals.contains(&av);
                                                    let tvc = is_container_tainted(
                                                        av,
                                                        iid,
                                                        &val_containers,
                                                        &val_pta_sites,
                                                    );
                                                    let tic = is_container_tainted(
                                                        av,
                                                        iid,
                                                        &inst_containers,
                                                        &inst_pta_sites,
                                                    );
                                                    let ans = lookup_ns_cids(&ns_vals, module, av);
                                                    let ansc = container_ns_cids(
                                                        av,
                                                        iid,
                                                        &ns_containers,
                                                        &ns_pta_sites,
                                                    );
                                                    let acals = resolve_target_funcs(
                                                        av,
                                                        iid,
                                                        &callable_vals,
                                                    );
                                                    let accals = lookup_container_callables(
                                                        av,
                                                        iid,
                                                        &container_callables,
                                                        &site_callables,
                                                    );
                                                    let aels = lookup_container_elems(
                                                        av,
                                                        iid,
                                                        &container_elems,
                                                        &site_elems,
                                                    );
                                                    let has_flow = tv
                                                        || ti
                                                        || tvc
                                                        || tic
                                                        || !ans.is_empty()
                                                        || !ansc.is_empty()
                                                        || !acals.is_empty()
                                                        || !accals.is_empty()
                                                        || !aels.is_empty();
                                                    if has_flow
                                                        && let Some(&pv) =
                                                            cfd.params.get(formal_base + i)
                                                    {
                                                        if tv {
                                                            changed |= tainted_vals.insert(pv);
                                                        }
                                                        if ti {
                                                            changed |= tainted_inst_vals.insert(pv);
                                                        }
                                                        if tvc {
                                                            changed |= mark_carrier(
                                                                pv,
                                                                &mut val_containers,
                                                            );
                                                        }
                                                        if tic {
                                                            changed |= mark_carrier(
                                                                pv,
                                                                &mut inst_containers,
                                                            );
                                                        }
                                                        if !ans.is_empty() {
                                                            changed |= extend_cids(
                                                                ns_vals.entry(pv).or_default(),
                                                                &ans,
                                                            );
                                                        }
                                                        if !ansc.is_empty() {
                                                            changed |= mark_ns_carrier(
                                                                pv,
                                                                &ansc,
                                                                &mut ns_containers,
                                                            );
                                                        }
                                                        if !acals.is_empty() {
                                                            changed |= extend_callables(
                                                                callable_vals
                                                                    .entry(pv)
                                                                    .or_default(),
                                                                &acals,
                                                            );
                                                        }
                                                        if !accals.is_empty() {
                                                            changed |= mark_callable_carrier(
                                                                pv,
                                                                &accals,
                                                                &mut container_callables,
                                                            );
                                                        }
                                                        if !aels.is_empty() {
                                                            changed |= mark_elems_carrier(
                                                                pv,
                                                                &aels,
                                                                &mut container_elems,
                                                            );
                                                        }
                                                    } else if i >= callee_nf {
                                                        let dst_ex = &mut func_excess_taint[cfi];
                                                        if tv && !dst_ex.tv {
                                                            dst_ex.tv = true;
                                                            changed = true;
                                                        }
                                                        if ti && !dst_ex.ti {
                                                            dst_ex.ti = true;
                                                            changed = true;
                                                        }
                                                        if tvc && !dst_ex.tvc {
                                                            dst_ex.tvc = true;
                                                            changed = true;
                                                        }
                                                        if tic && !dst_ex.tic {
                                                            dst_ex.tic = true;
                                                            changed = true;
                                                        }
                                                        changed |=
                                                            extend_cids(&mut dst_ex.ns, &ans);
                                                        changed |= extend_cids(
                                                            &mut dst_ex.ns_conts,
                                                            &ansc,
                                                        );
                                                        changed |= extend_callables(
                                                            &mut dst_ex.callables,
                                                            &acals,
                                                        );
                                                        changed |= extend_callables(
                                                            &mut dst_ex.callables,
                                                            &accals,
                                                        );
                                                        changed |= dst_ex.elems.insert(av);
                                                        let pav = peel_movs(module, av);
                                                        if pav != av {
                                                            changed |= dst_ex.elems.insert(pav);
                                                        }
                                                    }
                                                    for &(rv, start) in &func_rest_insts[cfi] {
                                                        if i >= start {
                                                            if tv || tvc {
                                                                changed |= mark_container(
                                                                    rv,
                                                                    iid,
                                                                    &mut val_containers,
                                                                    &mut val_pta_sites,
                                                                );
                                                            }
                                                            if ti || tic {
                                                                changed |= mark_container(
                                                                    rv,
                                                                    iid,
                                                                    &mut inst_containers,
                                                                    &mut inst_pta_sites,
                                                                );
                                                            }
                                                            let mut all_ns = ans.clone();
                                                            all_ns.extend(ansc.iter().copied());
                                                            if !all_ns.is_empty() {
                                                                changed |= mark_ns_container(
                                                                    rv,
                                                                    iid,
                                                                    &all_ns,
                                                                    &mut ns_containers,
                                                                    &mut ns_pta_sites,
                                                                );
                                                            }
                                                            let mut all_cals = acals.clone();
                                                            all_cals.extend(accals.iter().copied());
                                                            if !all_cals.is_empty() {
                                                                changed |= mark_callable_container(
                                                                    rv,
                                                                    iid,
                                                                    &all_cals,
                                                                    &mut container_callables,
                                                                    &mut site_callables,
                                                                );
                                                            }
                                                            changed |= mark_single_elem(
                                                                rv,
                                                                iid,
                                                                av,
                                                                &mut container_elems,
                                                                &mut site_elems,
                                                            );
                                                        }
                                                    }
                                                }
                                                if ex_fi.tv
                                                    || ex_fi.ti
                                                    || ex_fi.tvc
                                                    || ex_fi.tic
                                                    || !ex_fi.ns.is_empty()
                                                    || !ex_fi.ns_conts.is_empty()
                                                    || !ex_fi.callables.is_empty()
                                                    || !ex_fi.elems.is_empty()
                                                {
                                                    let c_nf = caller_formals.len();
                                                    let mut nested_ex_els = BTreeSet::new();
                                                    for &ev in &ex_fi.elems {
                                                        nested_ex_els.extend(
                                                            lookup_container_elems(
                                                                ev,
                                                                iid,
                                                                &container_elems,
                                                                &site_elems,
                                                            ),
                                                        );
                                                    }
                                                    for &pv in
                                                        cfd.params.iter().skip(formal_base + c_nf)
                                                    {
                                                        if ex_fi.tv {
                                                            changed |= tainted_vals.insert(pv);
                                                        }
                                                        if ex_fi.ti {
                                                            changed |= tainted_inst_vals.insert(pv);
                                                        }
                                                        if ex_fi.tvc {
                                                            changed |= mark_carrier(
                                                                pv,
                                                                &mut val_containers,
                                                            );
                                                        }
                                                        if ex_fi.tic {
                                                            changed |= mark_carrier(
                                                                pv,
                                                                &mut inst_containers,
                                                            );
                                                        }
                                                        if !ex_fi.ns.is_empty() {
                                                            changed |= extend_cids(
                                                                ns_vals.entry(pv).or_default(),
                                                                &ex_fi.ns,
                                                            );
                                                        }
                                                        if !ex_fi.ns_conts.is_empty() {
                                                            changed |= mark_ns_carrier(
                                                                pv,
                                                                &ex_fi.ns_conts,
                                                                &mut ns_containers,
                                                            );
                                                        }
                                                        if !ex_fi.callables.is_empty() {
                                                            changed |= extend_callables(
                                                                callable_vals
                                                                    .entry(pv)
                                                                    .or_default(),
                                                                &ex_fi.callables,
                                                            );
                                                            changed |= mark_callable_carrier(
                                                                pv,
                                                                &ex_fi.callables,
                                                                &mut container_callables,
                                                            );
                                                        }
                                                        if !nested_ex_els.is_empty() {
                                                            changed |= mark_elems_carrier(
                                                                pv,
                                                                &nested_ex_els,
                                                                &mut container_elems,
                                                            );
                                                        }
                                                    }
                                                    let mut all_ex_ns = ex_fi.ns.clone();
                                                    all_ex_ns
                                                        .extend(ex_fi.ns_conts.iter().copied());
                                                    for &(rv, _) in &func_rest_insts[cfi] {
                                                        if ex_fi.tv || ex_fi.tvc {
                                                            changed |= mark_container(
                                                                rv,
                                                                iid,
                                                                &mut val_containers,
                                                                &mut val_pta_sites,
                                                            );
                                                        }
                                                        if ex_fi.ti || ex_fi.tic {
                                                            changed |= mark_container(
                                                                rv,
                                                                iid,
                                                                &mut inst_containers,
                                                                &mut inst_pta_sites,
                                                            );
                                                        }
                                                        if !all_ex_ns.is_empty() {
                                                            changed |= mark_ns_container(
                                                                rv,
                                                                iid,
                                                                &all_ex_ns,
                                                                &mut ns_containers,
                                                                &mut ns_pta_sites,
                                                            );
                                                        }
                                                        if !ex_fi.callables.is_empty() {
                                                            changed |= mark_callable_container(
                                                                rv,
                                                                iid,
                                                                &ex_fi.callables,
                                                                &mut container_callables,
                                                                &mut site_callables,
                                                            );
                                                        }
                                                        if !ex_fi.elems.is_empty() {
                                                            changed |= mark_container_elems(
                                                                rv,
                                                                iid,
                                                                &ex_fi.elems,
                                                                &mut container_elems,
                                                                &mut site_elems,
                                                            );
                                                        }
                                                    }
                                                    let dst_ex = &mut func_excess_taint[cfi];
                                                    if ex_fi.tv && !dst_ex.tv {
                                                        dst_ex.tv = true;
                                                        changed = true;
                                                    }
                                                    if ex_fi.ti && !dst_ex.ti {
                                                        dst_ex.ti = true;
                                                        changed = true;
                                                    }
                                                    if ex_fi.tvc && !dst_ex.tvc {
                                                        dst_ex.tvc = true;
                                                        changed = true;
                                                    }
                                                    if ex_fi.tic && !dst_ex.tic {
                                                        dst_ex.tic = true;
                                                        changed = true;
                                                    }
                                                    changed |=
                                                        extend_cids(&mut dst_ex.ns, &ex_fi.ns);
                                                    changed |= extend_cids(
                                                        &mut dst_ex.ns_conts,
                                                        &ex_fi.ns_conts,
                                                    );
                                                    changed |= extend_callables(
                                                        &mut dst_ex.callables,
                                                        &ex_fi.callables,
                                                    );
                                                    changed |= extend_vals(
                                                        &mut dst_ex.elems,
                                                        &ex_fi.elems,
                                                    );
                                                }
                                            }
                                            for &(c_rv, c_skip) in &func_rest_insts[fi] {
                                                let rv_vc = is_container_tainted(
                                                    c_rv,
                                                    iid,
                                                    &val_containers,
                                                    &val_pta_sites,
                                                );
                                                let rv_ic = is_container_tainted(
                                                    c_rv,
                                                    iid,
                                                    &inst_containers,
                                                    &inst_pta_sites,
                                                );
                                                let rv_nsc = container_ns_cids(
                                                    c_rv,
                                                    iid,
                                                    &ns_containers,
                                                    &ns_pta_sites,
                                                );
                                                let rv_cals = lookup_container_callables(
                                                    c_rv,
                                                    iid,
                                                    &container_callables,
                                                    &site_callables,
                                                );
                                                let rv_els = lookup_container_elems(
                                                    c_rv,
                                                    iid,
                                                    &container_elems,
                                                    &site_elems,
                                                );
                                                if !rv_vc
                                                    && !rv_ic
                                                    && rv_nsc.is_empty()
                                                    && rv_cals.is_empty()
                                                    && rv_els.is_empty()
                                                {
                                                    continue;
                                                }
                                                let mut rv_nested_els = BTreeSet::new();
                                                for &ev in &rv_els {
                                                    rv_nested_els.extend(lookup_container_elems(
                                                        ev,
                                                        iid,
                                                        &container_elems,
                                                        &site_elems,
                                                    ));
                                                }
                                                for &pv in
                                                    cfd.params.iter().skip(formal_base + c_skip)
                                                {
                                                    if rv_vc {
                                                        changed |= tainted_vals.insert(pv);
                                                        changed |=
                                                            mark_carrier(pv, &mut val_containers);
                                                    }
                                                    if rv_ic {
                                                        changed |= tainted_inst_vals.insert(pv);
                                                        changed |=
                                                            mark_carrier(pv, &mut inst_containers);
                                                    }
                                                    if !rv_nsc.is_empty() {
                                                        changed |= extend_cids(
                                                            ns_vals.entry(pv).or_default(),
                                                            &rv_nsc,
                                                        );
                                                        changed |= mark_ns_carrier(
                                                            pv,
                                                            &rv_nsc,
                                                            &mut ns_containers,
                                                        );
                                                    }
                                                    if !rv_cals.is_empty() {
                                                        changed |= extend_callables(
                                                            callable_vals.entry(pv).or_default(),
                                                            &rv_cals,
                                                        );
                                                        changed |= mark_callable_carrier(
                                                            pv,
                                                            &rv_cals,
                                                            &mut container_callables,
                                                        );
                                                    }
                                                    if !rv_nested_els.is_empty() {
                                                        changed |= mark_elems_carrier(
                                                            pv,
                                                            &rv_nested_els,
                                                            &mut container_elems,
                                                        );
                                                    }
                                                }
                                                for &(rv, _) in &func_rest_insts[cfi] {
                                                    if rv_vc {
                                                        changed |= mark_container(
                                                            rv,
                                                            iid,
                                                            &mut val_containers,
                                                            &mut val_pta_sites,
                                                        );
                                                    }
                                                    if rv_ic {
                                                        changed |= mark_container(
                                                            rv,
                                                            iid,
                                                            &mut inst_containers,
                                                            &mut inst_pta_sites,
                                                        );
                                                    }
                                                    if !rv_nsc.is_empty() {
                                                        changed |= mark_ns_container(
                                                            rv,
                                                            iid,
                                                            &rv_nsc,
                                                            &mut ns_containers,
                                                            &mut ns_pta_sites,
                                                        );
                                                    }
                                                    if !rv_cals.is_empty() {
                                                        changed |= mark_callable_container(
                                                            rv,
                                                            iid,
                                                            &rv_cals,
                                                            &mut container_callables,
                                                            &mut site_callables,
                                                        );
                                                    }
                                                    if !rv_els.is_empty() {
                                                        changed |= mark_container_elems(
                                                            rv,
                                                            iid,
                                                            &rv_els,
                                                            &mut container_elems,
                                                            &mut site_elems,
                                                        );
                                                    }
                                                }
                                                let dst_ex = &mut func_excess_taint[cfi];
                                                if rv_vc && (!dst_ex.tv || !dst_ex.tvc) {
                                                    dst_ex.tv = true;
                                                    dst_ex.tvc = true;
                                                    changed = true;
                                                }
                                                if rv_ic && (!dst_ex.ti || !dst_ex.tic) {
                                                    dst_ex.ti = true;
                                                    dst_ex.tic = true;
                                                    changed = true;
                                                }
                                                changed |= extend_cids(&mut dst_ex.ns, &rv_nsc);
                                                changed |=
                                                    extend_cids(&mut dst_ex.ns_conts, &rv_nsc);
                                                changed |= extend_callables(
                                                    &mut dst_ex.callables,
                                                    &rv_cals,
                                                );
                                                changed |= extend_vals(&mut dst_ex.elems, &rv_els);
                                            }
                                        }
                                    }
                                    continue;
                                }
                                match func_bindings[cfi] {
                                    ParamBinding::OverApproxAll => {
                                        let mut any_tv = false;
                                        let mut any_ti = false;
                                        let mut any_tvc = false;
                                        let mut any_tic = false;
                                        let mut any_ns = BTreeSet::new();
                                        let mut any_nsc = BTreeSet::new();
                                        let mut any_cals = BTreeSet::new();
                                        let mut any_ccals = BTreeSet::new();
                                        let mut any_els = BTreeSet::new();
                                        let mut rest_els = BTreeSet::new();
                                        for ov in this.iter().copied().chain(args.iter().copied()) {
                                            any_tv |= tainted_vals.contains(&ov);
                                            any_ti |= tainted_inst_vals.contains(&ov);
                                            any_tvc |= is_container_tainted(
                                                ov,
                                                iid,
                                                &val_containers,
                                                &val_pta_sites,
                                            );
                                            any_tic |= is_container_tainted(
                                                ov,
                                                iid,
                                                &inst_containers,
                                                &inst_pta_sites,
                                            );
                                            any_ns.extend(lookup_ns_cids(&ns_vals, module, ov));
                                            any_nsc.extend(container_ns_cids(
                                                ov,
                                                iid,
                                                &ns_containers,
                                                &ns_pta_sites,
                                            ));
                                            any_cals.extend(resolve_target_funcs(
                                                ov,
                                                iid,
                                                &callable_vals,
                                            ));
                                            any_ccals.extend(lookup_container_callables(
                                                ov,
                                                iid,
                                                &container_callables,
                                                &site_callables,
                                            ));
                                            any_els.extend(lookup_container_elems(
                                                ov,
                                                iid,
                                                &container_elems,
                                                &site_elems,
                                            ));
                                        }
                                        if is_spread {
                                            for &a in args {
                                                let a_ns = lookup_ns_cids(&ns_vals, module, a);
                                                let a_exp = expand_ns_exports(
                                                    &a_ns,
                                                    links,
                                                    &tainted_mod_vals,
                                                    &tainted_mod_val_conts,
                                                    &tainted_mod_insts,
                                                    &tainted_mod_inst_conts,
                                                    &mod_ns,
                                                    &mod_ns_conts,
                                                    &mod_callables,
                                                    &mod_elems,
                                                );
                                                any_tvc |= a_exp.any_val
                                                    || receiver_may_hit_unsealed_ctor(
                                                        module,
                                                        callgraph,
                                                        oracle,
                                                        unsealed_ctors,
                                                        &tainted_inst_vals,
                                                        a,
                                                        iid,
                                                    );
                                                any_tic |= a_exp.any_inst;
                                                any_ns.extend(container_ns_cids(
                                                    a,
                                                    iid,
                                                    &ns_containers,
                                                    &ns_pta_sites,
                                                ));
                                                any_ns.extend(a_exp.sub_ns);
                                                let a_ccals = lookup_container_callables(
                                                    a,
                                                    iid,
                                                    &container_callables,
                                                    &site_callables,
                                                );
                                                any_cals.extend(a_ccals.iter().copied());
                                                any_cals.extend(a_exp.callables.iter().copied());
                                                any_ccals.extend(a_exp.callables);
                                                let mut a_els = lookup_container_elems(
                                                    a,
                                                    iid,
                                                    &container_elems,
                                                    &site_elems,
                                                );
                                                a_els.extend(a_exp.elems);
                                                for &el in &a_els {
                                                    any_cals.extend(resolve_target_funcs(
                                                        el,
                                                        iid,
                                                        &callable_vals,
                                                    ));
                                                    any_els.extend(lookup_container_elems(
                                                        el,
                                                        iid,
                                                        &container_elems,
                                                        &site_elems,
                                                    ));
                                                }
                                                rest_els.extend(a_els);
                                            }
                                        } else {
                                            for &a in args {
                                                rest_els.insert(a);
                                                let pa = peel_movs(module, a);
                                                if pa != a {
                                                    rest_els.insert(pa);
                                                }
                                            }
                                        }
                                        if any_tv
                                            || any_ti
                                            || any_tvc
                                            || any_tic
                                            || !any_ns.is_empty()
                                            || !any_nsc.is_empty()
                                            || !any_cals.is_empty()
                                            || !any_ccals.is_empty()
                                            || !any_els.is_empty()
                                            || (!func_rest_insts[cfi].is_empty()
                                                && !rest_els.is_empty())
                                        {
                                            for &pv in &cfd.params {
                                                if any_tv || (is_spread && any_tvc) {
                                                    changed |= tainted_vals.insert(pv);
                                                }
                                                if any_ti || (is_spread && any_tic) {
                                                    changed |= tainted_inst_vals.insert(pv);
                                                }
                                                if any_tvc {
                                                    changed |=
                                                        mark_carrier(pv, &mut val_containers);
                                                }
                                                if any_tic {
                                                    changed |=
                                                        mark_carrier(pv, &mut inst_containers);
                                                }
                                                if !any_ns.is_empty() {
                                                    changed |= extend_cids(
                                                        ns_vals.entry(pv).or_default(),
                                                        &any_ns,
                                                    );
                                                }
                                                if !any_nsc.is_empty() {
                                                    changed |= mark_ns_carrier(
                                                        pv,
                                                        &any_nsc,
                                                        &mut ns_containers,
                                                    );
                                                }
                                                if !any_cals.is_empty() {
                                                    changed |= extend_callables(
                                                        callable_vals.entry(pv).or_default(),
                                                        &any_cals,
                                                    );
                                                }
                                                if !any_ccals.is_empty() {
                                                    changed |= mark_callable_carrier(
                                                        pv,
                                                        &any_ccals,
                                                        &mut container_callables,
                                                    );
                                                }
                                                if !any_els.is_empty() {
                                                    changed |= mark_elems_carrier(
                                                        pv,
                                                        &any_els,
                                                        &mut container_elems,
                                                    );
                                                }
                                            }
                                            let mut all_cals = any_cals.clone();
                                            all_cals.extend(any_ccals.iter().copied());
                                            for &(rv, _) in &func_rest_insts[cfi] {
                                                if any_tv || any_tvc {
                                                    changed |= mark_container(
                                                        rv,
                                                        iid,
                                                        &mut val_containers,
                                                        &mut val_pta_sites,
                                                    );
                                                }
                                                if any_ti || any_tic {
                                                    changed |= mark_container(
                                                        rv,
                                                        iid,
                                                        &mut inst_containers,
                                                        &mut inst_pta_sites,
                                                    );
                                                }
                                                let mut all_ns = any_ns.clone();
                                                all_ns.extend(any_nsc.iter().copied());
                                                if !all_ns.is_empty() {
                                                    changed |= mark_ns_container(
                                                        rv,
                                                        iid,
                                                        &all_ns,
                                                        &mut ns_containers,
                                                        &mut ns_pta_sites,
                                                    );
                                                }
                                                if !all_cals.is_empty() {
                                                    changed |= mark_callable_container(
                                                        rv,
                                                        iid,
                                                        &all_cals,
                                                        &mut container_callables,
                                                        &mut site_callables,
                                                    );
                                                }
                                                if !rest_els.is_empty() {
                                                    changed |= mark_container_elems(
                                                        rv,
                                                        iid,
                                                        &rest_els,
                                                        &mut container_elems,
                                                        &mut site_elems,
                                                    );
                                                }
                                            }
                                            let dst_ex = &mut func_excess_taint[cfi];
                                            if (any_tv || (is_spread && any_tvc)) && !dst_ex.tv {
                                                dst_ex.tv = true;
                                                changed = true;
                                            }
                                            if (any_ti || (is_spread && any_tic)) && !dst_ex.ti {
                                                dst_ex.ti = true;
                                                changed = true;
                                            }
                                            if any_tvc && !dst_ex.tvc {
                                                dst_ex.tvc = true;
                                                changed = true;
                                            }
                                            if any_tic && !dst_ex.tic {
                                                dst_ex.tic = true;
                                                changed = true;
                                            }
                                            changed |= extend_cids(&mut dst_ex.ns, &any_ns);
                                            changed |= extend_cids(&mut dst_ex.ns_conts, &any_nsc);
                                            changed |=
                                                extend_callables(&mut dst_ex.callables, &all_cals);
                                            changed |= extend_vals(&mut dst_ex.elems, &rest_els);
                                        }
                                    }
                                    ParamBinding::Precise {
                                        this_slot,
                                        formal_base,
                                    } => {
                                        if !cf_is_bound
                                            && let Some(t) = *this
                                            && let Some(ts) = this_slot
                                            && let Some(&pv) = cfd.params.get(ts)
                                        {
                                            if tainted_vals.contains(&t) {
                                                changed |= tainted_vals.insert(pv);
                                            }
                                            if tainted_inst_vals.contains(&t) {
                                                changed |= tainted_inst_vals.insert(pv);
                                            }
                                            if is_container_tainted(
                                                t,
                                                iid,
                                                &val_containers,
                                                &val_pta_sites,
                                            ) {
                                                changed |= mark_carrier(pv, &mut val_containers);
                                            }
                                            if is_container_tainted(
                                                t,
                                                iid,
                                                &inst_containers,
                                                &inst_pta_sites,
                                            ) {
                                                changed |= mark_carrier(pv, &mut inst_containers);
                                            }
                                            let tns = lookup_ns_cids(&ns_vals, module, t);
                                            if !tns.is_empty() {
                                                changed |= extend_cids(
                                                    ns_vals.entry(pv).or_default(),
                                                    &tns,
                                                );
                                            }
                                            let tnsc = container_ns_cids(
                                                t,
                                                iid,
                                                &ns_containers,
                                                &ns_pta_sites,
                                            );
                                            if !tnsc.is_empty() {
                                                changed |=
                                                    mark_ns_carrier(pv, &tnsc, &mut ns_containers);
                                            }
                                            let tcals =
                                                resolve_target_funcs(t, iid, &callable_vals);
                                            if !tcals.is_empty() {
                                                changed |= extend_callables(
                                                    callable_vals.entry(pv).or_default(),
                                                    &tcals,
                                                );
                                            }
                                            let tccals = lookup_container_callables(
                                                t,
                                                iid,
                                                &container_callables,
                                                &site_callables,
                                            );
                                            if !tccals.is_empty() {
                                                changed |= mark_callable_carrier(
                                                    pv,
                                                    &tccals,
                                                    &mut container_callables,
                                                );
                                            }
                                            let tels = lookup_container_elems(
                                                t,
                                                iid,
                                                &container_elems,
                                                &site_elems,
                                            );
                                            if !tels.is_empty() {
                                                changed |= mark_elems_carrier(
                                                    pv,
                                                    &tels,
                                                    &mut container_elems,
                                                );
                                            }
                                        }
                                        let callee_nf =
                                            cfd.params.len().saturating_sub(formal_base);
                                        if is_spread {
                                            let any_tv =
                                                args.iter().any(|a| tainted_vals.contains(a));
                                            let any_ti =
                                                args.iter().any(|a| tainted_inst_vals.contains(a));
                                            let mut any_tvc = false;
                                            let mut any_tic = false;
                                            let mut spread_ns = BTreeSet::new();
                                            let mut spread_cals = BTreeSet::new();
                                            let mut spread_els = BTreeSet::new();
                                            let mut spread_nested_els = BTreeSet::new();
                                            for &a in args {
                                                let a_ns = lookup_ns_cids(&ns_vals, module, a);
                                                let a_exp = expand_ns_exports(
                                                    &a_ns,
                                                    links,
                                                    &tainted_mod_vals,
                                                    &tainted_mod_val_conts,
                                                    &tainted_mod_insts,
                                                    &tainted_mod_inst_conts,
                                                    &mod_ns,
                                                    &mod_ns_conts,
                                                    &mod_callables,
                                                    &mod_elems,
                                                );
                                                any_tvc |= a_exp.any_val
                                                    || is_container_tainted(
                                                        a,
                                                        iid,
                                                        &val_containers,
                                                        &val_pta_sites,
                                                    )
                                                    || receiver_may_hit_unsealed_ctor(
                                                        module,
                                                        callgraph,
                                                        oracle,
                                                        unsealed_ctors,
                                                        &tainted_inst_vals,
                                                        a,
                                                        iid,
                                                    );
                                                any_tic |= a_exp.any_inst
                                                    || is_container_tainted(
                                                        a,
                                                        iid,
                                                        &inst_containers,
                                                        &inst_pta_sites,
                                                    );
                                                spread_ns.extend(container_ns_cids(
                                                    a,
                                                    iid,
                                                    &ns_containers,
                                                    &ns_pta_sites,
                                                ));
                                                spread_ns.extend(a_exp.sub_ns);
                                                spread_cals.extend(lookup_container_callables(
                                                    a,
                                                    iid,
                                                    &container_callables,
                                                    &site_callables,
                                                ));
                                                spread_cals.extend(a_exp.callables);
                                                let mut a_els = lookup_container_elems(
                                                    a,
                                                    iid,
                                                    &container_elems,
                                                    &site_elems,
                                                );
                                                a_els.extend(a_exp.elems);
                                                for &el in &a_els {
                                                    spread_cals.extend(resolve_target_funcs(
                                                        el,
                                                        iid,
                                                        &callable_vals,
                                                    ));
                                                    spread_nested_els.extend(
                                                        lookup_container_elems(
                                                            el,
                                                            iid,
                                                            &container_elems,
                                                            &site_elems,
                                                        ),
                                                    );
                                                }
                                                spread_els.extend(a_els);
                                            }
                                            if any_tv
                                                || any_ti
                                                || any_tvc
                                                || any_tic
                                                || !spread_ns.is_empty()
                                                || !spread_cals.is_empty()
                                                || !spread_els.is_empty()
                                                || !spread_nested_els.is_empty()
                                            {
                                                for &pv in cfd.params.iter().skip(formal_base) {
                                                    if any_tv || any_tvc {
                                                        changed |= tainted_vals.insert(pv);
                                                    }
                                                    if any_ti || any_tic {
                                                        changed |= tainted_inst_vals.insert(pv);
                                                    }
                                                    if any_tvc {
                                                        changed |=
                                                            mark_carrier(pv, &mut val_containers);
                                                    }
                                                    if any_tic {
                                                        changed |=
                                                            mark_carrier(pv, &mut inst_containers);
                                                    }
                                                    if !spread_ns.is_empty() {
                                                        changed |= extend_cids(
                                                            ns_vals.entry(pv).or_default(),
                                                            &spread_ns,
                                                        );
                                                        changed |= mark_ns_carrier(
                                                            pv,
                                                            &spread_ns,
                                                            &mut ns_containers,
                                                        );
                                                    }
                                                    if !spread_cals.is_empty() {
                                                        changed |= extend_callables(
                                                            callable_vals.entry(pv).or_default(),
                                                            &spread_cals,
                                                        );
                                                        changed |= mark_callable_carrier(
                                                            pv,
                                                            &spread_cals,
                                                            &mut container_callables,
                                                        );
                                                    }
                                                    if !spread_nested_els.is_empty() {
                                                        changed |= mark_elems_carrier(
                                                            pv,
                                                            &spread_nested_els,
                                                            &mut container_elems,
                                                        );
                                                    }
                                                }
                                                for &(rv, _) in &func_rest_insts[cfi] {
                                                    if any_tv || any_tvc {
                                                        changed |= mark_container(
                                                            rv,
                                                            iid,
                                                            &mut val_containers,
                                                            &mut val_pta_sites,
                                                        );
                                                    }
                                                    if any_ti || any_tic {
                                                        changed |= mark_container(
                                                            rv,
                                                            iid,
                                                            &mut inst_containers,
                                                            &mut inst_pta_sites,
                                                        );
                                                    }
                                                    if !spread_ns.is_empty() {
                                                        changed |= mark_ns_container(
                                                            rv,
                                                            iid,
                                                            &spread_ns,
                                                            &mut ns_containers,
                                                            &mut ns_pta_sites,
                                                        );
                                                    }
                                                    if !spread_cals.is_empty() {
                                                        changed |= mark_callable_container(
                                                            rv,
                                                            iid,
                                                            &spread_cals,
                                                            &mut container_callables,
                                                            &mut site_callables,
                                                        );
                                                    }
                                                    if !spread_els.is_empty() {
                                                        changed |= mark_container_elems(
                                                            rv,
                                                            iid,
                                                            &spread_els,
                                                            &mut container_elems,
                                                            &mut site_elems,
                                                        );
                                                    }
                                                }
                                                let dst_ex = &mut func_excess_taint[cfi];
                                                if (any_tv || any_tvc) && !dst_ex.tv {
                                                    dst_ex.tv = true;
                                                    changed = true;
                                                }
                                                if (any_ti || any_tic) && !dst_ex.ti {
                                                    dst_ex.ti = true;
                                                    changed = true;
                                                }
                                                if any_tvc && !dst_ex.tvc {
                                                    dst_ex.tvc = true;
                                                    changed = true;
                                                }
                                                if any_tic && !dst_ex.tic {
                                                    dst_ex.tic = true;
                                                    changed = true;
                                                }
                                                changed |= extend_cids(&mut dst_ex.ns, &spread_ns);
                                                changed |=
                                                    extend_cids(&mut dst_ex.ns_conts, &spread_ns);
                                                changed |= extend_callables(
                                                    &mut dst_ex.callables,
                                                    &spread_cals,
                                                );
                                                changed |=
                                                    extend_vals(&mut dst_ex.elems, &spread_els);
                                            }
                                        } else {
                                            for (k, &av) in args.iter().enumerate() {
                                                let tv = tainted_vals.contains(&av);
                                                let ti = tainted_inst_vals.contains(&av);
                                                let tvc = is_container_tainted(
                                                    av,
                                                    iid,
                                                    &val_containers,
                                                    &val_pta_sites,
                                                );
                                                let tic = is_container_tainted(
                                                    av,
                                                    iid,
                                                    &inst_containers,
                                                    &inst_pta_sites,
                                                );
                                                let ans = lookup_ns_cids(&ns_vals, module, av);
                                                let ansc = container_ns_cids(
                                                    av,
                                                    iid,
                                                    &ns_containers,
                                                    &ns_pta_sites,
                                                );
                                                let acals =
                                                    resolve_target_funcs(av, iid, &callable_vals);
                                                let accals = lookup_container_callables(
                                                    av,
                                                    iid,
                                                    &container_callables,
                                                    &site_callables,
                                                );
                                                let aels = lookup_container_elems(
                                                    av,
                                                    iid,
                                                    &container_elems,
                                                    &site_elems,
                                                );
                                                let has_flow = tv
                                                    || ti
                                                    || tvc
                                                    || tic
                                                    || !ans.is_empty()
                                                    || !ansc.is_empty()
                                                    || !acals.is_empty()
                                                    || !accals.is_empty()
                                                    || !aels.is_empty();
                                                if cf_is_bound {
                                                    if has_flow {
                                                        for &pv in
                                                            cfd.params.iter().skip(formal_base)
                                                        {
                                                            if tv {
                                                                changed |= tainted_vals.insert(pv);
                                                            }
                                                            if ti {
                                                                changed |=
                                                                    tainted_inst_vals.insert(pv);
                                                            }
                                                            if tvc {
                                                                changed |= mark_carrier(
                                                                    pv,
                                                                    &mut val_containers,
                                                                );
                                                            }
                                                            if tic {
                                                                changed |= mark_carrier(
                                                                    pv,
                                                                    &mut inst_containers,
                                                                );
                                                            }
                                                            if !ans.is_empty() {
                                                                changed |= extend_cids(
                                                                    ns_vals.entry(pv).or_default(),
                                                                    &ans,
                                                                );
                                                            }
                                                            if !ansc.is_empty() {
                                                                changed |= mark_ns_carrier(
                                                                    pv,
                                                                    &ansc,
                                                                    &mut ns_containers,
                                                                );
                                                            }
                                                            if !acals.is_empty() {
                                                                changed |= extend_callables(
                                                                    callable_vals
                                                                        .entry(pv)
                                                                        .or_default(),
                                                                    &acals,
                                                                );
                                                            }
                                                            if !accals.is_empty() {
                                                                changed |= mark_callable_carrier(
                                                                    pv,
                                                                    &accals,
                                                                    &mut container_callables,
                                                                );
                                                            }
                                                            if !aels.is_empty() {
                                                                changed |= mark_elems_carrier(
                                                                    pv,
                                                                    &aels,
                                                                    &mut container_elems,
                                                                );
                                                            }
                                                        }
                                                    }
                                                    let dst_ex = &mut func_excess_taint[cfi];
                                                    if tv && !dst_ex.tv {
                                                        dst_ex.tv = true;
                                                        changed = true;
                                                    }
                                                    if ti && !dst_ex.ti {
                                                        dst_ex.ti = true;
                                                        changed = true;
                                                    }
                                                    if tvc && !dst_ex.tvc {
                                                        dst_ex.tvc = true;
                                                        changed = true;
                                                    }
                                                    if tic && !dst_ex.tic {
                                                        dst_ex.tic = true;
                                                        changed = true;
                                                    }
                                                    changed |= extend_cids(&mut dst_ex.ns, &ans);
                                                    changed |=
                                                        extend_cids(&mut dst_ex.ns_conts, &ansc);
                                                    changed |= extend_callables(
                                                        &mut dst_ex.callables,
                                                        &acals,
                                                    );
                                                    changed |= extend_callables(
                                                        &mut dst_ex.callables,
                                                        &accals,
                                                    );
                                                    changed |= dst_ex.elems.insert(av);
                                                    let pav = peel_movs(module, av);
                                                    if pav != av {
                                                        changed |= dst_ex.elems.insert(pav);
                                                    }
                                                } else if has_flow
                                                    && let Some(&pv) =
                                                        cfd.params.get(formal_base + k)
                                                {
                                                    if tv {
                                                        changed |= tainted_vals.insert(pv);
                                                    }
                                                    if ti {
                                                        changed |= tainted_inst_vals.insert(pv);
                                                    }
                                                    if tvc {
                                                        changed |=
                                                            mark_carrier(pv, &mut val_containers);
                                                    }
                                                    if tic {
                                                        changed |=
                                                            mark_carrier(pv, &mut inst_containers);
                                                    }
                                                    if !ans.is_empty() {
                                                        changed |= extend_cids(
                                                            ns_vals.entry(pv).or_default(),
                                                            &ans,
                                                        );
                                                    }
                                                    if !ansc.is_empty() {
                                                        changed |= mark_ns_carrier(
                                                            pv,
                                                            &ansc,
                                                            &mut ns_containers,
                                                        );
                                                    }
                                                    if !acals.is_empty() {
                                                        changed |= extend_callables(
                                                            callable_vals.entry(pv).or_default(),
                                                            &acals,
                                                        );
                                                    }
                                                    if !accals.is_empty() {
                                                        changed |= mark_callable_carrier(
                                                            pv,
                                                            &accals,
                                                            &mut container_callables,
                                                        );
                                                    }
                                                    if !aels.is_empty() {
                                                        changed |= mark_elems_carrier(
                                                            pv,
                                                            &aels,
                                                            &mut container_elems,
                                                        );
                                                    }
                                                } else if k >= callee_nf {
                                                    let dst_ex = &mut func_excess_taint[cfi];
                                                    if tv && !dst_ex.tv {
                                                        dst_ex.tv = true;
                                                        changed = true;
                                                    }
                                                    if ti && !dst_ex.ti {
                                                        dst_ex.ti = true;
                                                        changed = true;
                                                    }
                                                    if tvc && !dst_ex.tvc {
                                                        dst_ex.tvc = true;
                                                        changed = true;
                                                    }
                                                    if tic && !dst_ex.tic {
                                                        dst_ex.tic = true;
                                                        changed = true;
                                                    }
                                                    changed |= extend_cids(&mut dst_ex.ns, &ans);
                                                    changed |=
                                                        extend_cids(&mut dst_ex.ns_conts, &ansc);
                                                    changed |= extend_callables(
                                                        &mut dst_ex.callables,
                                                        &acals,
                                                    );
                                                    changed |= extend_callables(
                                                        &mut dst_ex.callables,
                                                        &accals,
                                                    );
                                                    changed |= dst_ex.elems.insert(av);
                                                    let pav = peel_movs(module, av);
                                                    if pav != av {
                                                        changed |= dst_ex.elems.insert(pav);
                                                    }
                                                }
                                                for &(rv, start) in &func_rest_insts[cfi] {
                                                    if cf_is_bound || k >= start {
                                                        if tv || tvc {
                                                            changed |= mark_container(
                                                                rv,
                                                                iid,
                                                                &mut val_containers,
                                                                &mut val_pta_sites,
                                                            );
                                                        }
                                                        if ti || tic {
                                                            changed |= mark_container(
                                                                rv,
                                                                iid,
                                                                &mut inst_containers,
                                                                &mut inst_pta_sites,
                                                            );
                                                        }
                                                        let mut all_ns = ans.clone();
                                                        all_ns.extend(ansc.iter().copied());
                                                        if !all_ns.is_empty() {
                                                            changed |= mark_ns_container(
                                                                rv,
                                                                iid,
                                                                &all_ns,
                                                                &mut ns_containers,
                                                                &mut ns_pta_sites,
                                                            );
                                                        }
                                                        let mut all_cals = acals.clone();
                                                        all_cals.extend(accals.iter().copied());
                                                        if !all_cals.is_empty() {
                                                            changed |= mark_callable_container(
                                                                rv,
                                                                iid,
                                                                &all_cals,
                                                                &mut container_callables,
                                                                &mut site_callables,
                                                            );
                                                        }
                                                        changed |= mark_single_elem(
                                                            rv,
                                                            iid,
                                                            av,
                                                            &mut container_elems,
                                                            &mut site_elems,
                                                        );
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        Op::Return { value: Some(rv) } | Op::AsyncResolve { value: rv, .. } => {
                            let tv = tainted_vals.contains(rv);
                            let ti = tainted_inst_vals.contains(rv);
                            let tvc =
                                is_container_tainted(*rv, iid, &val_containers, &val_pta_sites);
                            let tic =
                                is_container_tainted(*rv, iid, &inst_containers, &inst_pta_sites);
                            let rns = lookup_ns_cids(&ns_vals, module, *rv);
                            let rnsc = container_ns_cids(*rv, iid, &ns_containers, &ns_pta_sites);
                            let rcals = resolve_target_funcs(*rv, iid, &callable_vals);
                            let rccals = lookup_container_callables(
                                *rv,
                                iid,
                                &container_callables,
                                &site_callables,
                            );
                            let rels =
                                lookup_container_elems(*rv, iid, &container_elems, &site_elems);
                            if tv
                                || ti
                                || tvc
                                || tic
                                || !rns.is_empty()
                                || !rnsc.is_empty()
                                || !rcals.is_empty()
                                || !rccals.is_empty()
                                || !rels.is_empty()
                            {
                                let all_callers = callgraph.callers_of(fid).iter().copied().chain(
                                    extra_callers
                                        .get(&fid)
                                        .into_iter()
                                        .flat_map(|s| s.iter().copied()),
                                );
                                for caller_iid in all_callers {
                                    if let Some(cres) =
                                        module.inst(caller_iid).and_then(|i| i.result)
                                    {
                                        if tv {
                                            changed |= tainted_vals.insert(cres);
                                        }
                                        if ti {
                                            changed |= tainted_inst_vals.insert(cres);
                                        }
                                        if tvc {
                                            changed |= mark_carrier(cres, &mut val_containers);
                                        }
                                        if tic {
                                            changed |= mark_carrier(cres, &mut inst_containers);
                                        }
                                        if !rns.is_empty() {
                                            changed |=
                                                extend_cids(ns_vals.entry(cres).or_default(), &rns);
                                        }
                                        if !rnsc.is_empty() {
                                            changed |=
                                                mark_ns_carrier(cres, &rnsc, &mut ns_containers);
                                        }
                                        if !rcals.is_empty() {
                                            changed |= extend_callables(
                                                callable_vals.entry(cres).or_default(),
                                                &rcals,
                                            );
                                        }
                                        if !rccals.is_empty() {
                                            changed |= mark_callable_carrier(
                                                cres,
                                                &rccals,
                                                &mut container_callables,
                                            );
                                        }
                                        if !rels.is_empty() {
                                            changed |= mark_elems_carrier(
                                                cres,
                                                &rels,
                                                &mut container_elems,
                                            );
                                        }
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
        if !changed {
            converged = true;
            break;
        }
    }

    if !converged {
        for (fi, fd) in module.functions.iter().enumerate() {
            let fid = FuncId::new(fi as u32);
            if Some(fid) == harness_fid || fd.is_bodyless() || fd.blocks.is_empty() {
                continue;
            }
            for &b in &fd.blocks {
                let Some(bb) = module.block(b) else { continue };
                for &iid in &bb.insts {
                    if matches!(module.inst(iid).map(|i| &i.op), Some(Op::Call { .. })) {
                        reopened_calls.insert(iid);
                    }
                }
            }
        }
    }

    reopened_calls
}
