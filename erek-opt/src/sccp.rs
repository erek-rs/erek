//! Sparse Conditional Constant Propagation (Wegman–Zadeck 1991; `ADR-04`,
//! `N23`, `N27`, `N37`–`N42`, `N47`, `#60`, `#100`, `#107`, `#137`).
//!
//! - **Three-point scalar lattice**: `Top → Constant(Const) → Bottom`, where
//!   [`erek_ir::Const::Number`] (`u64`) and [`erek_ir::Const::Float32`] (`u32`)
//!   compare raw IEEE-754 `to_bits()` representations so `meet(+0.0, -0.0)`
//!   produces `Bottom` (`N37`, `R3-H5`) while [`crate::const_eval::eval_strict_eq`]
//!   evaluates `+0.0 === -0.0` to `true` (`N40`). Non-scalar shapes and
//!   [`erek_ir::ConstView::Hole`] remain `Bottom`
//!   ([`crate::const_eval::is_sccp_lattice_const`]).
//! - **Exception-augmented dual worklist**: propagates reachability over kinded
//!   `(from, to, EdgeKind)` CFG edges paired with an SSA value-user worklist.
//!   Newly reached blocks immediately seed throwing-only
//!   [`erek_ir::EdgeKind::Exceptional`] handler edges via
//!   [`erek_ir::ExceptionHandlerMap::throwing_handlers_of`] (even when ending
//!   in [`erek_ir::Op::Return`] or [`erek_ir::Op::Unreachable`], `N38(i)`,
//!   `N47`, `#100`), entry terminators seed only live arms, and both
//!   [`erek_ir::ValueDef::ExceptionParam`] values and catch-handler leading
//!   [`erek_ir::Op::Phi`]s are forced to `Bottom` (`N38(ii)`).
//! - **Shared dynamic & static fold kernel**: all left-to-right `lhs OP rhs`
//!   dynamic ECMAScript ops (`!has_static_ty`) and fixed-width
//!   [`erek_ir::Dialect::StaticArkTS`] ops ([`erek_ir::Op::StaticUnary`],
//!   [`erek_ir::Op::StaticBinary`], [`erek_ir::Op::StaticCompare`],
//!   [`erek_ir::Op::StaticCast`], [`erek_ir::Op::EtsIsNullValue`], `#137`),
//!   [`erek_ir::Op::CondBranch`] truthiness, and IEEE-754 `===`
//!   [`erek_ir::Op::Switch`] resolution delegate to [`crate::const_eval`].
//!   Folded phis move out of the leading phi prefix in a single `O(|insts|)`
//!   pass per block (`R3-X7`), and folded terminators prune dropped
//!   predecessor edges and phi entries (`N23`, `N27`).

use std::collections::{HashSet, VecDeque};

use erek_ir::collections::{DetHashMap, DetHashSet};
use erek_ir::{
    BlockId, Const, ConstView, EdgeKind, ExceptionHandlerMap, FuncId, InstId, Module, Op, PhiInput,
    SwitchCase, ValueDef, ValueId, normal_succs,
};

use crate::const_eval::{
    SwitchEval, eval_binary_op, eval_compare_op, eval_ets_is_null_value, eval_static_binary_op,
    eval_static_cast_op, eval_static_compare_op, eval_static_unary_op, eval_switch,
    eval_truthiness, eval_unary_op, fold_terminator_to_jump, has_static_ty, is_sccp_lattice_const,
};
use crate::{
    FuncPass, clear_det_map_for_len, clear_det_set_for_len, clear_or_reset_deque,
    clear_or_reset_map, clear_or_reset_set, clear_or_reset_std_set, clear_or_reset_vec,
    clear_std_set_for_len,
};

const MAX_POOLED_USE_VECS: usize = 256;
const MAX_POOLED_USE_VEC_CAP: usize = 32;

/// Lattice value for SCCP. [`Const::Number`] stores raw IEEE-754 `u64` bits so
/// `meet()` compares bit-exactly (`meet(+0.0, -0.0) == Bottom`, `R3-H5` / `N37`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum LatticeVal {
    /// Unknown / not yet reached.
    Top,
    /// Known scalar constant.
    Constant(Const),
    /// Overdefined (multiple runtime values possible).
    Bottom,
}

/// A kinded CFG edge in the reachability worklist: `(from, to, kind)`.
type CfgEdge = (BlockId, BlockId, EdgeKind);

/// Reusable deterministic tables and worklists for [`Sccp`] (`N20`).
#[derive(Debug, Default)]
pub(crate) struct SccpScratch {
    blocks_buf: Vec<BlockId>,
    insts_buf: Vec<InstId>,
    folded_phis: Vec<InstId>,
    reordered_insts: Vec<InstId>,
    handler_blocks: DetHashSet<BlockId>,
    pub(crate) lattice: DetHashMap<ValueId, LatticeVal>,
    use_list: DetHashMap<ValueId, Vec<InstId>>,
    use_vec_pool: Vec<Vec<InstId>>,
    cfg_worklist: VecDeque<CfgEdge>,
    ssa_worklist: VecDeque<ValueId>,
    /// Lookup-only `(from, to, EdgeKind)` reachability set keyed with
    /// `RandomState` SipHash so attacker-chosen `(BlockId, BlockId)` branch
    /// pairs cannot induce quadratic fixed-seed collision chains (never
    /// iterated, `N20`).
    reachable_edges: HashSet<CfgEdge>,
    reachable_blocks: DetHashSet<BlockId>,
    folded_set: DetHashSet<InstId>,
}

impl SccpScratch {
    fn recycle_use_list(&mut self) {
        for (_, mut users) in self.use_list.drain() {
            if users.capacity() <= MAX_POOLED_USE_VEC_CAP
                && self.use_vec_pool.len() < MAX_POOLED_USE_VECS
            {
                users.clear();
                self.use_vec_pool.push(users);
            }
        }
    }

    pub(crate) fn trim(&mut self) {
        self.recycle_use_list();
        clear_or_reset_vec(&mut self.blocks_buf);
        clear_or_reset_vec(&mut self.insts_buf);
        clear_or_reset_vec(&mut self.folded_phis);
        clear_or_reset_vec(&mut self.reordered_insts);
        clear_or_reset_set(&mut self.handler_blocks);
        clear_or_reset_map(&mut self.lattice);
        clear_or_reset_map(&mut self.use_list);
        if self.use_vec_pool.capacity() > MAX_POOLED_USE_VECS {
            self.use_vec_pool.truncate(MAX_POOLED_USE_VECS);
            self.use_vec_pool.shrink_to(MAX_POOLED_USE_VECS);
        }
        clear_or_reset_deque(&mut self.cfg_worklist);
        clear_or_reset_deque(&mut self.ssa_worklist);
        clear_or_reset_std_set(&mut self.reachable_edges);
        clear_or_reset_set(&mut self.reachable_blocks);
        clear_or_reset_set(&mut self.folded_set);
    }

    #[cfg(test)]
    pub(crate) fn max_capacity(&self) -> usize {
        [
            self.blocks_buf.capacity(),
            self.insts_buf.capacity(),
            self.folded_phis.capacity(),
            self.reordered_insts.capacity(),
            self.handler_blocks.capacity(),
            self.lattice.capacity(),
            self.use_list.capacity(),
            self.use_vec_pool.capacity(),
            self.cfg_worklist.capacity(),
            self.ssa_worklist.capacity(),
            self.reachable_edges.capacity(),
            self.reachable_blocks.capacity(),
            self.folded_set.capacity(),
        ]
        .into_iter()
        .max()
        .unwrap_or(0)
    }
}

/// The SCCP pass.
pub struct Sccp;

impl FuncPass for Sccp {
    fn run(&self, module: &mut Module, func: FuncId) -> bool {
        let mut scratch = SccpScratch::default();
        self.run_with_scratch(module, func, &mut scratch)
    }
}

impl Sccp {
    pub(crate) fn run_with_scratch(
        &self,
        module: &mut Module,
        func: FuncId,
        scratch: &mut SccpScratch,
    ) -> bool {
        let Some(func_data) = module.func(func) else {
            return false;
        };
        let Some(entry) = func_data.entry() else {
            return false;
        };
        scratch.blocks_buf.clear();
        scratch.blocks_buf.extend_from_slice(&func_data.blocks);

        // N38(ii): catch-handler blocks. Exception dispatch transfers control
        // mid-block, so handler phis are forced to lattice Bottom.
        let has_try_regions = !func_data.try_regions.is_empty();
        let handler_count: usize = func_data.try_regions.iter().map(|r| r.catches.len()).sum();
        clear_det_set_for_len(&mut scratch.handler_blocks, handler_count);
        if has_try_regions {
            for region in &func_data.try_regions {
                for catch in &region.catches {
                    scratch.handler_blocks.insert(catch.handler);
                }
            }
        }
        let params_len = func_data.params.len();
        let total_insts: usize = scratch
            .blocks_buf
            .iter()
            .filter_map(|&bb| module.block(bb))
            .map(|b| b.insts.len())
            .sum();
        let est_vals = params_len.saturating_add(total_insts);
        let exc_map = if has_try_regions {
            let Some(map) = ExceptionHandlerMap::build(module, func) else {
                return false;
            };
            Some(map)
        } else {
            None
        };

        clear_det_map_for_len(&mut scratch.lattice, est_vals);
        for &val in module
            .func(func)
            .map(|f| f.params.as_slice())
            .unwrap_or(&[])
        {
            scratch.lattice.insert(val, LatticeVal::Bottom);
        }

        // Build use-list: Value → Vec<Inst> that use it.
        scratch.recycle_use_list();
        clear_det_map_for_len(&mut scratch.use_list, est_vals);
        {
            let use_list = &mut scratch.use_list;
            let use_vec_pool = &mut scratch.use_vec_pool;
            for &bb in &scratch.blocks_buf {
                let Some(block) = module.block(bb) else {
                    continue;
                };
                for &inst_id in &block.insts {
                    let Some(inst) = module.inst(inst_id) else {
                        continue;
                    };
                    inst.op.for_each_operand(|val| {
                        use_list
                            .entry(val)
                            .or_insert_with(|| use_vec_pool.pop().unwrap_or_default())
                            .push(inst_id);
                    });
                }
            }
        }

        scratch.cfg_worklist.clear();
        scratch.ssa_worklist.clear();
        let est_edges = scratch
            .blocks_buf
            .len()
            .saturating_mul(2)
            .saturating_add(handler_count);
        clear_std_set_for_len(&mut scratch.reachable_edges, est_edges);
        clear_det_set_for_len(&mut scratch.reachable_blocks, scratch.blocks_buf.len());

        // Seed entry block accurately: record `Exceptional` handler edges for
        // `entry`, evaluate its instructions in order, and seed outgoing Normal
        // edges via `add_cfg_edges` so an already-constant entry `CondBranch`
        // never marks its dead arm reachable.
        scratch.reachable_blocks.insert(entry);
        visit_block_first_time(
            module,
            entry,
            exc_map.as_ref(),
            &mut scratch.lattice,
            &mut scratch.ssa_worklist,
            &mut scratch.cfg_worklist,
            &scratch.reachable_edges,
            &scratch.handler_blocks,
            true,
        );

        loop {
            if scratch.cfg_worklist.is_empty() && scratch.ssa_worklist.is_empty() {
                break;
            }

            while let Some((from, to, kind)) = scratch.cfg_worklist.pop_front() {
                if !scratch.reachable_edges.insert((from, to, kind)) {
                    continue;
                }
                let first_time = scratch.reachable_blocks.insert(to);

                if let Some(to_block) = module.block(to) {
                    for &phi_id in &to_block.insts {
                        if !module.inst(phi_id).is_some_and(|i| i.op.is_phi()) {
                            break;
                        }
                        if let Some(new_val) = evaluate_phi(
                            module,
                            phi_id,
                            &scratch.lattice,
                            &scratch.reachable_edges,
                            &scratch.handler_blocks,
                        ) {
                            record_result(
                                module,
                                phi_id,
                                new_val,
                                &mut scratch.lattice,
                                &mut scratch.ssa_worklist,
                            );
                        }
                    }
                }

                if first_time {
                    visit_block_first_time(
                        module,
                        to,
                        exc_map.as_ref(),
                        &mut scratch.lattice,
                        &mut scratch.ssa_worklist,
                        &mut scratch.cfg_worklist,
                        &scratch.reachable_edges,
                        &scratch.handler_blocks,
                        false,
                    );
                }
            }

            while let Some(val) = scratch.ssa_worklist.pop_front() {
                let Some(users) = scratch.use_list.get(&val) else {
                    continue;
                };
                for &inst_id in users {
                    let Some(inst_block) = module.inst(inst_id).map(|i| i.block) else {
                        continue;
                    };
                    if !scratch.reachable_blocks.contains(&inst_block) {
                        continue;
                    }
                    let is_phi = module.inst(inst_id).is_some_and(|i| i.op.is_phi());
                    if is_phi {
                        if let Some(new_val) = evaluate_phi(
                            module,
                            inst_id,
                            &scratch.lattice,
                            &scratch.reachable_edges,
                            &scratch.handler_blocks,
                        ) {
                            record_result(
                                module,
                                inst_id,
                                new_val,
                                &mut scratch.lattice,
                                &mut scratch.ssa_worklist,
                            );
                        }
                    } else {
                        if let Some(new_val) = evaluate_inst(module, inst_id, &scratch.lattice) {
                            record_result(
                                module,
                                inst_id,
                                new_val,
                                &mut scratch.lattice,
                                &mut scratch.ssa_worklist,
                            );
                        }
                        add_cfg_edges(
                            module,
                            exc_map.as_ref(),
                            inst_id,
                            &scratch.lattice,
                            &mut scratch.cfg_worklist,
                        );
                    }
                }
            }
        }

        // Apply results: replace constants and fold dead or identical-target branches.
        let mut changed = false;

        for &bb in &scratch.blocks_buf {
            if !scratch.reachable_blocks.contains(&bb) {
                continue;
            }
            let Some(block) = module.block(bb) else {
                continue;
            };
            scratch.insts_buf.clear();
            scratch.insts_buf.extend_from_slice(&block.insts);
            scratch.folded_phis.clear();

            for &inst_id in &scratch.insts_buf {
                let Some(result) = module.inst(inst_id).and_then(|i| i.result) else {
                    continue;
                };
                if let Some(LatticeVal::Constant(c)) = scratch.lattice.get(&result) {
                    let view = c.as_view();
                    if inst_is_const(module, inst_id, view) {
                        continue;
                    }
                    let was_phi = module.inst(inst_id).is_some_and(|i| i.op.is_phi());
                    let cid = module.consts.intern_view(view);
                    if let Some(inst) = module.inst_mut(inst_id) {
                        inst.op = Op::LoadConst(cid);
                    }
                    if was_phi {
                        scratch.folded_phis.push(inst_id);
                    }
                    changed = true;
                }
            }

            // Batch-move all folded phis out of the leading phi prefix in a
            // single `O(|insts|)` pass per block (`R3-X7`).
            if !scratch.folded_phis.is_empty()
                && let Some(block) = module.block(bb)
            {
                clear_det_set_for_len(&mut scratch.folded_set, scratch.folded_phis.len());
                scratch
                    .folded_set
                    .extend(scratch.folded_phis.iter().copied());
                scratch.reordered_insts.clear();
                scratch.reordered_insts.reserve(block.insts.len());
                let mut tail_start = 0usize;
                for (idx, &iid) in block.insts.iter().enumerate() {
                    if scratch.folded_set.contains(&iid) {
                        tail_start = idx + 1;
                        continue;
                    }
                    if module.inst(iid).is_some_and(|inst| inst.op.is_phi()) {
                        scratch.reordered_insts.push(iid);
                        tail_start = idx + 1;
                    } else {
                        break;
                    }
                }
                scratch
                    .reordered_insts
                    .extend_from_slice(&scratch.folded_phis);
                for &iid in &block.insts[tail_start..] {
                    if !scratch.folded_set.contains(&iid) {
                        scratch.reordered_insts.push(iid);
                    }
                }
                if let Some(block) = module.block_mut(bb) {
                    block.insts.clear();
                    block.insts.extend_from_slice(&scratch.reordered_insts);
                }
            }

            // Fold CondBranch / Switch when all normal arms share one target or
            // when the condition / discriminant resolves statically (`R3-M6`,
            // `N23`, `#107`).
            let Some(&last) = module.block(bb).and_then(|b| b.insts.last()) else {
                continue;
            };
            let folded_target = match module.inst(last).map(|i| &i.op) {
                Some(&Op::CondBranch {
                    cond,
                    true_dest,
                    false_dest,
                }) => {
                    if true_dest == false_dest {
                        Some(true_dest)
                    } else {
                        let cond_lat = get_lattice(module, &scratch.lattice, cond);
                        let known_const = match &cond_lat {
                            LatticeVal::Constant(c) => Some(c.as_view()),
                            _ => None,
                        };
                        eval_truthiness(module, cond, known_const)
                            .map(|is_true| if is_true { true_dest } else { false_dest })
                    }
                }
                Some(op @ Op::Switch(data)) => {
                    if normal_succs(op).len() == 1 {
                        Some(data.default_dest)
                    } else {
                        let disc_lat = get_lattice(module, &scratch.lattice, data.discriminant);
                        match &disc_lat {
                            LatticeVal::Constant(disc_c) => {
                                match eval_switch(module, disc_c.as_view(), data) {
                                    SwitchEval::Resolved(target_bb) => Some(target_bb),
                                    SwitchEval::UnknownFrom(_) => None,
                                }
                            }
                            _ => None,
                        }
                    }
                }
                _ => None,
            };
            if let Some(target) = folded_target
                && fold_terminator_to_jump(module, entry, bb, last, target)
            {
                changed = true;
            }
        }

        changed
    }
}

#[inline]
fn throwing_handlers(exc_map: Option<&ExceptionHandlerMap>, bb: BlockId) -> &[BlockId] {
    match exc_map {
        Some(map) => map.throwing_handlers_of(bb),
        None => &[],
    }
}

/// Evaluate a newly reached block's instructions and seed its outgoing
/// normal and exceptional CFG edges.
#[expect(
    clippy::too_many_arguments,
    reason = "Wegman-Zadeck block visit threads module, exception map, lattice, and dual worklists"
)]
fn visit_block_first_time(
    module: &Module,
    bb: BlockId,
    exc_map: Option<&ExceptionHandlerMap>,
    lattice: &mut DetHashMap<ValueId, LatticeVal>,
    ssa_worklist: &mut VecDeque<ValueId>,
    cfg_worklist: &mut VecDeque<CfgEdge>,
    reachable_edges: &HashSet<CfgEdge>,
    handler_blocks: &DetHashSet<BlockId>,
    eval_leading_phis: bool,
) {
    // Seed implicit exception edges immediately when `bb` becomes reachable
    // (`N38(i)`, `N47`, `#100`) so catch handlers of throwing blocks are reached
    // even if `bb` ends in `Return`/`Unreachable` or lacks a terminator in
    // unverified IR, without seeding dead handlers of non-throwing blocks.
    for &handler in throwing_handlers(exc_map, bb) {
        cfg_worklist.push_back((bb, handler, EdgeKind::Exceptional));
    }

    let Some(block) = module.block(bb) else {
        return;
    };
    for &inst_id in &block.insts {
        let is_phi = module.inst(inst_id).is_some_and(|i| i.op.is_phi());
        if is_phi {
            if eval_leading_phis
                && let Some(new_val) =
                    evaluate_phi(module, inst_id, lattice, reachable_edges, handler_blocks)
            {
                record_result(module, inst_id, new_val, lattice, ssa_worklist);
            }
            continue;
        }
        if let Some(new_val) = evaluate_inst(module, inst_id, lattice) {
            record_result(module, inst_id, new_val, lattice, ssa_worklist);
        }
        add_cfg_edges(module, exc_map, inst_id, lattice, cfg_worklist);
    }
}

/// Meet `new_val` into the lattice entry of `inst_id`'s result, pushing
/// the result onto the SSA worklist when the entry changed.
fn record_result(
    module: &Module,
    inst_id: InstId,
    new_val: LatticeVal,
    lattice: &mut DetHashMap<ValueId, LatticeVal>,
    ssa_worklist: &mut VecDeque<ValueId>,
) {
    let Some(result) = module.inst(inst_id).and_then(|i| i.result) else {
        return;
    };
    let old = lattice.get(&result).cloned().unwrap_or(LatticeVal::Top);
    let met = meet(&old, &new_val);
    if met != old {
        lattice.insert(result, met);
        ssa_worklist.push_back(result);
    }
}

/// Lattice meet: `Top ⊓ x = x`, `x ⊓ x = x`, else `Bottom`.
fn meet(a: &LatticeVal, b: &LatticeVal) -> LatticeVal {
    match (a, b) {
        (LatticeVal::Top, x) | (x, LatticeVal::Top) => x.clone(),
        (LatticeVal::Constant(ca), LatticeVal::Constant(cb)) if ca == cb => a.clone(),
        _ => LatticeVal::Bottom,
    }
}

/// Evaluate a non-phi instruction to a lattice value via [`crate::const_eval`].
fn evaluate_inst(
    module: &Module,
    inst_id: InstId,
    lattice: &DetHashMap<ValueId, LatticeVal>,
) -> Option<LatticeVal> {
    let inst = module.inst(inst_id)?;
    inst.result?;

    match &inst.op {
        Op::LoadConst(cid) => match module.consts.get(*cid) {
            Some(c) if is_sccp_lattice_const(c) => Some(LatticeVal::Constant(c.to_owned_const())),
            _ => Some(LatticeVal::Bottom),
        },

        Op::StaticUnary { op, ty, src } => match get_lattice(module, lattice, *src) {
            LatticeVal::Top => None,
            LatticeVal::Bottom => Some(LatticeVal::Bottom),
            LatticeVal::Constant(sc) => Some(
                eval_static_unary_op(*op, *ty, sc.as_view())
                    .map_or(LatticeVal::Bottom, LatticeVal::Constant),
            ),
        },

        Op::StaticBinary { op, ty, lhs, rhs } => {
            let lv = get_lattice(module, lattice, *lhs);
            let rv = get_lattice(module, lattice, *rhs);
            match (&lv, &rv) {
                (LatticeVal::Bottom, _) | (_, LatticeVal::Bottom) => Some(LatticeVal::Bottom),
                (LatticeVal::Top, _) | (_, LatticeVal::Top) => None,
                (LatticeVal::Constant(lc), LatticeVal::Constant(rc)) => Some(
                    eval_static_binary_op(*op, *ty, lc.as_view(), rc.as_view())
                        .map_or(LatticeVal::Bottom, LatticeVal::Constant),
                ),
            }
        }

        Op::StaticCompare { op, ty, lhs, rhs } => {
            let lv = get_lattice(module, lattice, *lhs);
            let rv = get_lattice(module, lattice, *rhs);
            if ty.is_ref() {
                if matches!(lv, LatticeVal::Top) || matches!(rv, LatticeVal::Top) {
                    return None;
                }
                let lc = match &lv {
                    LatticeVal::Constant(c) => Some(c.as_view()),
                    _ => None,
                };
                let rc = match &rv {
                    LatticeVal::Constant(c) => Some(c.as_view()),
                    _ => None,
                };
                Some(
                    eval_static_compare_op(module, *op, *ty, *lhs, lc, *rhs, rc)
                        .map_or(LatticeVal::Bottom, LatticeVal::Constant),
                )
            } else {
                match (&lv, &rv) {
                    (LatticeVal::Bottom, _) | (_, LatticeVal::Bottom) => Some(LatticeVal::Bottom),
                    (LatticeVal::Top, _) | (_, LatticeVal::Top) => None,
                    (LatticeVal::Constant(lc), LatticeVal::Constant(rc)) => Some(
                        eval_static_compare_op(
                            module,
                            *op,
                            *ty,
                            *lhs,
                            Some(lc.as_view()),
                            *rhs,
                            Some(rc.as_view()),
                        )
                        .map_or(LatticeVal::Bottom, LatticeVal::Constant),
                    ),
                }
            }
        }

        Op::StaticCast { from, to, src } => match get_lattice(module, lattice, *src) {
            LatticeVal::Top => None,
            LatticeVal::Bottom => Some(LatticeVal::Bottom),
            LatticeVal::Constant(sc) => Some(
                eval_static_cast_op(*from, *to, sc.as_view())
                    .map_or(LatticeVal::Bottom, LatticeVal::Constant),
            ),
        },

        Op::EtsIsNullValue { val } => match get_lattice(module, lattice, *val) {
            LatticeVal::Top => None,
            LatticeVal::Constant(c) => Some(
                eval_ets_is_null_value(module, *val, Some(c.as_view()))
                    .map_or(LatticeVal::Bottom, LatticeVal::Constant),
            ),
            LatticeVal::Bottom => Some(
                eval_ets_is_null_value(module, *val, None)
                    .map_or(LatticeVal::Bottom, LatticeVal::Constant),
            ),
        },

        Op::BinaryOp { op, lhs, rhs } => {
            if has_static_ty(module, inst_id) {
                return Some(LatticeVal::Bottom);
            }
            let lv = get_lattice(module, lattice, *lhs);
            let rv = get_lattice(module, lattice, *rhs);
            match (&lv, &rv) {
                (LatticeVal::Bottom, _) | (_, LatticeVal::Bottom) => Some(LatticeVal::Bottom),
                (LatticeVal::Top, _) | (_, LatticeVal::Top) => None,
                (LatticeVal::Constant(lc), LatticeVal::Constant(rc)) => Some(
                    eval_binary_op(*op, lc.as_view(), rc.as_view())
                        .map_or(LatticeVal::Bottom, LatticeVal::Constant),
                ),
            }
        }

        Op::Compare { op, lhs, rhs } => {
            if has_static_ty(module, inst_id) {
                return Some(LatticeVal::Bottom);
            }
            let lv = get_lattice(module, lattice, *lhs);
            let rv = get_lattice(module, lattice, *rhs);
            match (&lv, &rv) {
                (LatticeVal::Bottom, _) | (_, LatticeVal::Bottom) => Some(LatticeVal::Bottom),
                (LatticeVal::Top, _) | (_, LatticeVal::Top) => None,
                (LatticeVal::Constant(lc), LatticeVal::Constant(rc)) => Some(
                    eval_compare_op(&module.sym, *op, lc.as_view(), rc.as_view())
                        .map_or(LatticeVal::Bottom, LatticeVal::Constant),
                ),
            }
        }

        Op::UnaryOp { op, operand } => {
            if has_static_ty(module, inst_id) {
                return Some(LatticeVal::Bottom);
            }
            match get_lattice(module, lattice, *operand) {
                LatticeVal::Top => None,
                LatticeVal::Constant(c) => Some(
                    eval_unary_op(module, *op, *operand, Some(c.as_view()))
                        .map_or(LatticeVal::Bottom, LatticeVal::Constant),
                ),
                LatticeVal::Bottom => Some(
                    eval_unary_op(module, *op, *operand, None)
                        .map_or(LatticeVal::Bottom, LatticeVal::Constant),
                ),
            }
        }

        // Everything else: if any operand is Bottom → Bottom, else if any is
        // Top → None, else Bottom (`R3-A5`: zero Vec allocation).
        _ => {
            let mut any_operand = false;
            let mut has_bottom = false;
            let mut has_top = false;
            inst.op.for_each_operand(|val| {
                any_operand = true;
                if !has_bottom {
                    match get_lattice(module, lattice, val) {
                        LatticeVal::Bottom => has_bottom = true,
                        LatticeVal::Top => has_top = true,
                        LatticeVal::Constant(_) => {}
                    }
                }
            });
            if !any_operand || has_bottom || !has_top {
                Some(LatticeVal::Bottom)
            } else {
                None
            }
        }
    }
}

/// Evaluate a phi node considering only reachable incoming edges (`N38(ii)`).
fn evaluate_phi(
    module: &Module,
    phi_id: InstId,
    lattice: &DetHashMap<ValueId, LatticeVal>,
    reachable_edges: &HashSet<CfgEdge>,
    handler_blocks: &DetHashSet<BlockId>,
) -> Option<LatticeVal> {
    let phi_block = module.inst(phi_id)?.block;
    if handler_blocks.contains(&phi_block) {
        return Some(LatticeVal::Bottom);
    }
    if let Op::Phi { entries } = &module.inst(phi_id)?.op {
        let mut result = LatticeVal::Top;
        for &PhiInput { edge, value: val } in entries {
            if !reachable_edges.contains(&(edge.from, phi_block, edge.kind)) {
                continue;
            }
            let v = get_lattice(module, lattice, val);
            result = meet(&result, &v);
        }
        Some(result)
    } else {
        None
    }
}

/// Add outgoing CFG edges from a terminator instruction based on lattice state,
/// plus protecting [`ExceptionHandlerMap`] edges (`N38(i)`, `N47`).
fn add_cfg_edges(
    module: &Module,
    exc_map: Option<&ExceptionHandlerMap>,
    inst_id: InstId,
    lattice: &DetHashMap<ValueId, LatticeVal>,
    cfg_worklist: &mut VecDeque<CfgEdge>,
) {
    let Some(inst) = module.inst(inst_id) else {
        return;
    };
    let block = inst.block;
    match &inst.op {
        Op::Branch { dest } => {
            cfg_worklist.push_back((block, *dest, EdgeKind::Normal));
        }
        Op::CondBranch {
            cond,
            true_dest,
            false_dest,
        } => {
            if *true_dest == *false_dest {
                cfg_worklist.push_back((block, *true_dest, EdgeKind::Normal));
            } else {
                let cond_lat = get_lattice(module, lattice, *cond);
                if matches!(cond_lat, LatticeVal::Top) && module.value(*cond).is_some() {
                    // Optimistic Wegman-Zadeck: wait until `cond` lowers from `Top`
                    // on `ssa_worklist` before seeding normal arms.
                } else {
                    let known_const = match &cond_lat {
                        LatticeVal::Constant(c) => Some(c.as_view()),
                        _ => None,
                    };
                    match eval_truthiness(module, *cond, known_const) {
                        Some(true) => {
                            cfg_worklist.push_back((block, *true_dest, EdgeKind::Normal));
                        }
                        Some(false) => {
                            cfg_worklist.push_back((block, *false_dest, EdgeKind::Normal));
                        }
                        None => {
                            cfg_worklist.push_back((block, *true_dest, EdgeKind::Normal));
                            cfg_worklist.push_back((block, *false_dest, EdgeKind::Normal));
                        }
                    }
                }
            }
        }
        op @ Op::Switch(data) => {
            let succs = normal_succs(op);
            if succs.len() == 1 {
                cfg_worklist.push_back((block, data.default_dest, EdgeKind::Normal));
            } else {
                let disc_lat = get_lattice(module, lattice, data.discriminant);
                match &disc_lat {
                    LatticeVal::Top if module.value(data.discriminant).is_some() => {
                        // Optimistic Wegman-Zadeck: wait until `discriminant` lowers
                        // from `Top` on `ssa_worklist` before seeding normal arms.
                    }
                    LatticeVal::Constant(disc_c) => {
                        match eval_switch(module, disc_c.as_view(), data) {
                            SwitchEval::Resolved(target_bb) => {
                                cfg_worklist.push_back((block, target_bb, EdgeKind::Normal));
                            }
                            SwitchEval::UnknownFrom(start_idx) => {
                                for &SwitchCase {
                                    target: target_bb, ..
                                } in &data.cases[start_idx..]
                                {
                                    cfg_worklist.push_back((block, target_bb, EdgeKind::Normal));
                                }
                                cfg_worklist.push_back((
                                    block,
                                    data.default_dest,
                                    EdgeKind::Normal,
                                ));
                            }
                        }
                    }
                    LatticeVal::Bottom | LatticeVal::Top => {
                        for &succ in succs.as_slice() {
                            cfg_worklist.push_back((block, succ, EdgeKind::Normal));
                        }
                    }
                }
            }
        }
        // Return / Unreachable: fall through so exception edges still seed (`N47`).
        _ if inst.op.is_terminator() => {}
        _ => return,
    }
    for &handler in throwing_handlers(exc_map, block) {
        cfg_worklist.push_back((block, handler, EdgeKind::Exceptional));
    }
}

/// Lattice lookup resolving `ValueDef::Const` and `ValueDef::ExceptionParam` on demand.
fn get_lattice(
    module: &Module,
    lattice: &DetHashMap<ValueId, LatticeVal>,
    val: ValueId,
) -> LatticeVal {
    if let Some(v) = lattice.get(&val) {
        return v.clone();
    }
    let Some(value) = module.value(val) else {
        return LatticeVal::Top;
    };
    match value.def {
        ValueDef::Const(cid) => match module.consts.get(cid) {
            Some(c) if is_sccp_lattice_const(c) => LatticeVal::Constant(c.to_owned_const()),
            _ => LatticeVal::Bottom,
        },
        ValueDef::ExceptionParam(_) => LatticeVal::Bottom,
        _ => LatticeVal::Top,
    }
}

/// Whether `inst_id` already loads a constant bit-identically equal to `c` (`N37`).
fn inst_is_const(module: &Module, inst_id: InstId, c: ConstView<'_>) -> bool {
    let Some(inst) = module.inst(inst_id) else {
        return false;
    };
    let Op::LoadConst(cid) = inst.op else {
        return false;
    };
    module.consts.get(cid) == Some(c)
}
