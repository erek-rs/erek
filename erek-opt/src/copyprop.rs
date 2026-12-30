//! Copy propagation ([`CopyProp`]): iteratively eliminate trivial
//! [`erek_ir::Op::Phi`] nodes and [`erek_ir::Op::Mov`] chains across SSA basic
//! blocks (`#29`, `#93`, `#100`).
//!
//! - **Trivial phi**: when all non-self incoming values of an
//!   [`erek_ir::Op::Phi`] resolve to a single function-owned [`erek_ir::ValueId`]
//!   with a compatible [`erek_ir::Ty`] (never widening narrower type proofs or
//!   mixing distinct [`erek_ir::Ty::Static`] scalar widths), [`CopyProp`]
//!   substitutes that value across the function and removes the phi. Phi inputs
//!   stay keyed on full kind-qualified [`erek_ir::Edge`]s, while triviality is
//!   decided on incoming values alone — a catch-handler phi whose normal and
//!   exceptional incoming edges all carry the same value is trivial and sound
//!   to fold.
//! - **Pure copy ([`erek_ir::Op::Mov`])**: resolves transitive `Mov` chains
//!   iteratively with a bounded cycle guard, verifies function ownership and
//!   [`erek_ir::Ty`] compatibility, applies all substitutions in one batched
//!   [`erek_ir::Op::for_each_operand_mut`] pass per iteration, and prunes
//!   [`erek_ir::DebugData`] instruction references once convergence is reached.

use erek_ir::collections::{DetHashMap, DetHashSet};
use erek_ir::{BlockId, FuncId, InstId, Module, Op, ValueId};

use crate::const_eval::{
    DebugPruneScratch, compatible_subst_ty, prune_func_debug_data_with_scratch,
    replace_uses_map_in_func, resolve_subst,
};
use crate::{
    FuncPass, clear_det_map_for_len, clear_det_set_for_len, clear_or_reset_map, clear_or_reset_set,
    clear_or_reset_vec,
};

/// Reusable deterministic tables and buffers for [`CopyProp`] (`N20`).
#[derive(Debug, Default)]
pub(crate) struct CopyPropScratch {
    blocks_buf: Vec<BlockId>,
    insts_buf: Vec<InstId>,
    pub(crate) owned_values: DetHashSet<ValueId>,
    subst: DetHashMap<ValueId, ValueId>,
    pub(crate) dead_insts: DetHashSet<InstId>,
}

impl CopyPropScratch {
    pub(crate) fn trim(&mut self) {
        clear_or_reset_vec(&mut self.blocks_buf);
        clear_or_reset_vec(&mut self.insts_buf);
        clear_or_reset_set(&mut self.owned_values);
        clear_or_reset_map(&mut self.subst);
        clear_or_reset_set(&mut self.dead_insts);
    }

    #[cfg(test)]
    pub(crate) fn max_capacity(&self) -> usize {
        [
            self.blocks_buf.capacity(),
            self.insts_buf.capacity(),
            self.owned_values.capacity(),
            self.subst.capacity(),
            self.dead_insts.capacity(),
        ]
        .into_iter()
        .max()
        .unwrap_or(0)
    }
}

/// The copy-propagation pass.
pub struct CopyProp;

impl FuncPass for CopyProp {
    fn run(&self, module: &mut Module, func: FuncId) -> bool {
        let mut scratch = CopyPropScratch::default();
        let mut debug_scratch = DebugPruneScratch::default();
        self.run_with_scratch(module, func, &mut scratch, &mut debug_scratch)
    }
}

impl CopyProp {
    pub(crate) fn run_with_scratch(
        &self,
        module: &mut Module,
        func: FuncId,
        scratch: &mut CopyPropScratch,
        debug_scratch: &mut DebugPruneScratch,
    ) -> bool {
        let mut changed = false;
        loop {
            if !propagate_copies_and_phis(module, func, scratch) {
                break;
            }
            changed = true;
        }
        if changed {
            let _ = prune_func_debug_data_with_scratch(module, func, debug_scratch);
        }
        changed
    }
}

/// Collect all valid `ValueId`s owned by `func` into `owned` so `Op::Mov` copy
/// propagation never substitutes a dangling or foreign `ValueId` on unverified IR.
fn collect_owned_values_into(module: &Module, func: FuncId, owned: &mut DetHashSet<ValueId>) {
    let Some(func_data) = module.func(func) else {
        clear_det_set_for_len(owned, 0);
        return;
    };
    let catch_vals: usize = func_data.try_regions.iter().map(|r| r.catches.len()).sum();
    let block_insts: usize = func_data
        .blocks
        .iter()
        .filter_map(|&bb| module.block(bb))
        .map(|b| b.insts.len())
        .sum();
    let est_vals = func_data
        .params
        .len()
        .saturating_add(func_data.frame_init_consts.len())
        .saturating_add(catch_vals)
        .saturating_add(block_insts);
    clear_det_set_for_len(owned, est_vals);
    for &v in func_data
        .params
        .iter()
        .chain(func_data.frame_init_consts.iter())
    {
        if module.value(v).is_some() {
            owned.insert(v);
        }
    }
    for region in &func_data.try_regions {
        for catch in &region.catches {
            if module.value(catch.exception).is_some() {
                owned.insert(catch.exception);
            }
        }
    }
    for &bb in &func_data.blocks {
        let Some(block) = module.block(bb) else {
            continue;
        };
        for &iid in &block.insts {
            if let Some(res) = module.inst(iid).and_then(|i| i.result)
                && module.value(res).is_some()
            {
                owned.insert(res);
            }
        }
    }
}

/// Find and eliminate trivial `Op::Phi`s and `Op::Mov` copies in one batched
/// substitution pass (`#29`, `#93`).
fn propagate_copies_and_phis(
    module: &mut Module,
    func: FuncId,
    scratch: &mut CopyPropScratch,
) -> bool {
    let Some(func_data) = module.func(func) else {
        return false;
    };
    scratch.blocks_buf.clear();
    scratch.blocks_buf.extend_from_slice(&func_data.blocks);
    collect_owned_values_into(module, func, &mut scratch.owned_values);
    clear_det_map_for_len(&mut scratch.subst, scratch.owned_values.len());

    for bi in 0..scratch.blocks_buf.len() {
        let bb = scratch.blocks_buf[bi];
        scratch.insts_buf.clear();
        if let Some(b) = module.block(bb) {
            scratch.insts_buf.extend_from_slice(&b.insts);
        }
        clear_det_set_for_len(&mut scratch.dead_insts, scratch.insts_buf.len());

        for ii in 0..scratch.insts_buf.len() {
            let inst_id = scratch.insts_buf[ii];
            let Some(inst) = module.inst(inst_id) else {
                continue;
            };
            let Some(result) = inst.result else {
                continue;
            };

            match &inst.op {
                Op::Phi { entries } => {
                    let mut unique: Option<ValueId> = None;
                    let mut is_trivial = true;
                    for entry in entries {
                        let resolved = resolve_subst(&scratch.subst, entry.value);
                        if resolved == result {
                            continue;
                        }
                        match unique {
                            None => unique = Some(resolved),
                            Some(u) if u == resolved => {}
                            _ => {
                                is_trivial = false;
                                break;
                            }
                        }
                    }
                    if is_trivial
                        && let Some(replacement) = unique
                        && scratch.owned_values.contains(&replacement)
                        && let (Some(res_ty), Some(rep_ty)) = (
                            module.value(result).map(|v| &v.ty),
                            module.value(replacement).map(|v| &v.ty),
                        )
                        && compatible_subst_ty(res_ty, rep_ty)
                    {
                        scratch.subst.insert(result, replacement);
                        scratch.dead_insts.insert(inst_id);
                    }
                }
                Op::Mov { src } => {
                    let resolved = resolve_subst(&scratch.subst, *src);
                    if resolved == result || !scratch.owned_values.contains(&resolved) {
                        continue;
                    }
                    let compatible_ty = match (
                        module.value(result).map(|v| &v.ty),
                        module.value(resolved).map(|v| &v.ty),
                    ) {
                        (Some(res_ty), Some(rep_ty)) => compatible_subst_ty(res_ty, rep_ty),
                        _ => false,
                    };
                    if compatible_ty {
                        scratch.subst.insert(result, resolved);
                        scratch.dead_insts.insert(inst_id);
                    }
                }
                _ => {}
            }
        }

        if !scratch.dead_insts.is_empty()
            && let Some(block) = module.block_mut(bb)
        {
            let dead_insts = &scratch.dead_insts;
            block.insts.retain(|id| !dead_insts.contains(id));
        }
    }

    if scratch.subst.is_empty() {
        return false;
    }
    replace_uses_map_in_func(module, func, &scratch.subst);
    true
}
