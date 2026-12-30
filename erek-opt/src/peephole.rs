//! Peephole optimization: local constant folding and conditional-branch /
//! [`erek_ir::Op::Switch`] folding backed by [`crate::const_eval`] (`N23`,
//! `N27`, `N37`–`N42`, `#60`, `#107`, `#137`).
//!
//! Key invariants:
//!
//! - Dynamic ECMAScript ([`erek_ir::Op::BinaryOp`], [`erek_ir::Op::Compare`],
//!   [`erek_ir::Op::UnaryOp`], strictly guarded by
//!   `!`[`crate::const_eval::has_static_ty`]) and fixed-width static ArkTS 1.2
//!   ([`erek_ir::Op::StaticUnary`], [`erek_ir::Op::StaticBinary`],
//!   [`erek_ir::Op::StaticCompare`], [`erek_ir::Op::StaticCast`],
//!   [`erek_ir::Op::EtsIsNullValue`]) folds delegate to [`crate::const_eval`]
//!   in canonical left-to-right `lhs OP rhs` operand order (`#107`, `#137`),
//!   preserving zero-divisor static `ArithmeticError` throws, `-0.0` bits
//!   (`N37`), canonical `f32`/`f64` `NaN` bit patterns (`#60`), FDLIBM
//!   [`crate::const_eval::ecma_pow`], nullish loose-equality non-coercion
//!   (`N38`/`N41`), IEEE-754 `===` (`N40`), and modular `ToInt32`/`ToUint32`
//!   (`N42`).
//! - Folded value instructions rewrite in place to [`erek_ir::Op::LoadConst`]
//!   of an interned [`erek_ir::Const`] (append-only [`erek_ir::ConstPool`];
//!   the instruction retains its result [`erek_ir::ValueId`], so no consumer
//!   use rewrites are needed).
//! - Block-ending [`erek_ir::Op::CondBranch`] and [`erek_ir::Op::Switch`]
//!   terminators fold to [`erek_ir::Op::Branch`] when all normal arms share a
//!   single unique target (`erek_ir::normal_succs(&op).len() == 1`), when
//!   `cond`'s static integer (`!= 0`) or ECMA-262 `ToBoolean` truthiness is
//!   locally known, or when `discriminant` is a local constant resolved in case
//!   declaration order under IEEE-754 `===`
//!   ([`crate::const_eval::eval_strict_eq`]), pruning dropped
//!   [`erek_ir::EdgeKind::Normal`] predecessor edges and matching leading
//!   [`erek_ir::Op::Phi`] inputs (`N23`, `N27`) while leaving any effectful
//!   producer instruction intact ahead of the jump.

use erek_ir::{BlockId, Const, FuncId, InstId, Module, Op, normal_succs};

use crate::const_eval::{
    SwitchEval, const_ref_of_value, eval_binary_op, eval_compare_op, eval_ets_is_null_value,
    eval_static_binary_op, eval_static_cast_op, eval_static_compare_op, eval_static_unary_op,
    eval_switch, eval_truthiness, eval_unary_op, fold_terminator_to_jump, has_static_ty,
};
use crate::{FuncPass, clear_or_reset_vec};

/// Reusable temporary buffers for [`Peephole`].
#[derive(Debug, Default)]
pub(crate) struct PeepholeScratch {
    blocks_buf: Vec<BlockId>,
    insts_buf: Vec<InstId>,
}

impl PeepholeScratch {
    pub(crate) fn trim(&mut self) {
        clear_or_reset_vec(&mut self.blocks_buf);
        clear_or_reset_vec(&mut self.insts_buf);
    }

    #[cfg(test)]
    pub(crate) fn max_capacity(&self) -> usize {
        self.blocks_buf.capacity().max(self.insts_buf.capacity())
    }
}

/// The peephole pass: local constant folding and branch/switch simplification.
pub struct Peephole;

impl FuncPass for Peephole {
    fn run(&self, module: &mut Module, func: FuncId) -> bool {
        let mut scratch = PeepholeScratch::default();
        self.run_with_scratch(module, func, &mut scratch)
    }
}

impl Peephole {
    pub(crate) fn run_with_scratch(
        &self,
        module: &mut Module,
        func: FuncId,
        scratch: &mut PeepholeScratch,
    ) -> bool {
        let mut changed = false;
        let Some(func_data) = module.func(func) else {
            return false;
        };
        let Some(entry) = func_data.entry() else {
            return false;
        };
        scratch.blocks_buf.clear();
        scratch.blocks_buf.extend_from_slice(&func_data.blocks);

        for &bb in &scratch.blocks_buf {
            let Some(block) = module.block(bb) else {
                continue;
            };
            scratch.insts_buf.clear();
            scratch.insts_buf.extend_from_slice(&block.insts);
            for &inst_id in &scratch.insts_buf {
                if let Some(folded) = try_fold(module, inst_id) {
                    let cid = module.consts.intern(folded);
                    if let Some(inst) = module.inst_mut(inst_id) {
                        inst.op = Op::LoadConst(cid);
                        changed = true;
                    }
                    continue;
                }
                if try_fold_terminator(module, entry, bb, inst_id) {
                    changed = true;
                }
            }
        }
        changed
    }
}

/// Try to fold a value-producing instruction into a scalar [`Const`].
fn try_fold(module: &Module, inst_id: InstId) -> Option<Const> {
    let inst = module.inst(inst_id)?;
    inst.result?;
    match &inst.op {
        Op::StaticUnary { op, ty, src } => {
            let sc = const_ref_of_value(module, *src)?;
            eval_static_unary_op(*op, *ty, sc)
        }
        Op::StaticBinary { op, ty, lhs, rhs } => {
            let lc = const_ref_of_value(module, *lhs)?;
            let rc = const_ref_of_value(module, *rhs)?;
            eval_static_binary_op(*op, *ty, lc, rc)
        }
        Op::StaticCompare { op, ty, lhs, rhs } => {
            let lc = const_ref_of_value(module, *lhs);
            let rc = const_ref_of_value(module, *rhs);
            eval_static_compare_op(module, *op, *ty, *lhs, lc, *rhs, rc)
        }
        Op::StaticCast { from, to, src } => {
            let sc = const_ref_of_value(module, *src)?;
            eval_static_cast_op(*from, *to, sc)
        }
        Op::EtsIsNullValue { val } => {
            let vc = const_ref_of_value(module, *val);
            eval_ets_is_null_value(module, *val, vc)
        }
        Op::BinaryOp { op, lhs, rhs } => {
            if has_static_ty(module, inst_id) {
                return None;
            }
            let lc = const_ref_of_value(module, *lhs)?;
            let rc = const_ref_of_value(module, *rhs)?;
            eval_binary_op(*op, lc, rc)
        }
        Op::Compare { op, lhs, rhs } => {
            if has_static_ty(module, inst_id) {
                return None;
            }
            let lc = const_ref_of_value(module, *lhs)?;
            let rc = const_ref_of_value(module, *rhs)?;
            eval_compare_op(&module.sym, *op, lc, rc)
        }
        Op::UnaryOp { op, operand } => {
            if has_static_ty(module, inst_id) {
                return None;
            }
            let oc = const_ref_of_value(module, *operand);
            eval_unary_op(module, *op, *operand, oc)
        }
        _ => None,
    }
}

/// Try to fold a `CondBranch` or `Switch` (single unique normal successor,
/// statically known `ToBoolean` condition, or constant `Switch` discriminant)
/// into an unconditional `Branch`.
fn try_fold_terminator(module: &mut Module, entry: BlockId, bb: BlockId, inst_id: InstId) -> bool {
    let target = {
        let Some(inst) = module.inst(inst_id) else {
            return false;
        };
        match &inst.op {
            Op::CondBranch {
                cond,
                true_dest,
                false_dest,
            } => {
                if *true_dest == *false_dest {
                    Some(*true_dest)
                } else {
                    let known_const = const_ref_of_value(module, *cond);
                    eval_truthiness(module, *cond, known_const)
                        .map(|is_true| if is_true { *true_dest } else { *false_dest })
                }
            }
            op @ Op::Switch(data) => {
                if normal_succs(op).len() == 1 {
                    Some(data.default_dest)
                } else if let Some(disc_c) = const_ref_of_value(module, data.discriminant) {
                    match eval_switch(module, disc_c, data) {
                        SwitchEval::Resolved(dest) => Some(dest),
                        SwitchEval::UnknownFrom(_) => None,
                    }
                } else {
                    None
                }
            }
            _ => None,
        }
    };
    let Some(target) = target else {
        return false;
    };
    fold_terminator_to_jump(module, entry, bb, inst_id, target)
}
