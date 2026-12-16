//! Pre-register-allocation instruction fusion analysis for `Dialect::StaticArkTS`
//! lowering (`design/static-core.md` §7.4).
//!
//! Identifies single-use intra-block expansion idioms so register allocation
//! allocates zero dead intermediate registers and instruction selection emits
//! compact `static_core` bytecodes:
//! 1. Single-use [`Op::StaticCompare`] feeding the same block's [`Op::CondBranch`]
//!    (plus a single-use zero/null [`Op::LoadConst`] `rhs` when encodable via
//!    `jeqz`/`jnez`/`jltz`/`jlez`/`jgtz`/`jgez` or `jeqz.obj`/`jnez.obj`).
//! 2. Single-use [`Op::LoadConst`] `rhs` feeding an immediate-form `I32`/`U32`
//!    [`Op::StaticBinary`] (`addi`, `subi`, `muli`, `divi`, `modi`, `andi`,
//!    `ori`, `xori`, `shli`, `shri`, `ashri`).
//! 3. Single-use [`Op::LoadProp`] feeding an immediately consuming
//!    [`Op::Call`] (`CallKind::Dynamic`) with matching `this: Some(object)`
//!    (`any.call.this.0` / `any.call.this.short` / `any.call.this.range`).
//! 4. Immediately adjacent [`Op::NewObject`] + [`Op::CallStatic`] targeting a
//!    non-static `<ctor>` on the same class (`initobj.short` / `initobj` /
//!    `initobj.range`).

use std::collections::{HashMap, HashSet};

use erek_ir::regalloc::RegAllocHooks;
use erek_ir::{
    BlockId, CallKind, ConstView, EdgeKind, FunctionKind, InstId, Modifiers, Module, Op, PhiInput,
    StaticBinOp, StaticCmpTy, StaticScalarTy, Sym, ValueDef, ValueId,
};

/// Result of pre-regalloc static fusion analysis for a single function.
#[derive(Debug, Default)]
pub(crate) struct StaticFusion {
    /// Instructions skipped during standalone emission and register allocation.
    pub(crate) suppressed_insts: HashSet<InstId>,
    /// SSA values skipped by register coloring (`use_count == 1`, consumed inline).
    pub(crate) suppressed_values: HashSet<ValueId>,
    /// `CondBranch` `InstId` → fused `StaticCompare` `InstId`.
    pub(crate) fused_cond_branches: HashMap<InstId, InstId>,
    /// `StaticBinary` `InstId` → immediate `i32` constant value of its suppressed `rhs`.
    pub(crate) fused_bin_imms: HashMap<InstId, i32>,
    /// `Op::Call` `InstId` → `(receiver, method_name)` for `any.call.this.*`.
    pub(crate) fused_any_call_this: HashMap<InstId, (ValueId, Sym)>,
    /// `NewObject` `InstId` → immediately following `<ctor>` `CallStatic` `InstId`.
    pub(crate) initobj_new_to_ctor: HashMap<InstId, InstId>,
    /// `<ctor>` `CallStatic` `InstId` → preceding `NewObject` `(InstId, Option<ValueId>)`.
    pub(crate) initobj_ctor_to_new: HashMap<InstId, (InstId, Option<ValueId>)>,
    /// True if any unfused `NewObject` or `NewArray` has an unused result (`0` uses),
    /// requiring a reserved low scratch destination register so live locals are untouched.
    pub(crate) has_dead_reg_dest_alloc: bool,
}

impl RegAllocHooks for StaticFusion {
    #[inline]
    fn skip_inst(&self, inst_id: InstId) -> bool {
        self.suppressed_insts.contains(&inst_id)
    }

    #[inline]
    fn skip_value(&self, val: ValueId) -> bool {
        self.suppressed_values.contains(&val)
    }

    #[inline]
    fn for_each_effective_operand(
        &self,
        module: &Module,
        inst_id: InstId,
        f: &mut dyn FnMut(ValueId),
    ) {
        if self.suppressed_insts.contains(&inst_id) {
            return;
        }
        let Some(inst) = module.inst(inst_id) else {
            return;
        };

        if let Some(&cmp_iid) = self.fused_cond_branches.get(&inst_id)
            && let Some(cmp_inst) = module.inst(cmp_iid)
            && let Op::StaticCompare { lhs, rhs, .. } = cmp_inst.op
        {
            if !self.suppressed_values.contains(&lhs) {
                f(lhs);
            }
            if !self.suppressed_values.contains(&rhs) {
                f(rhs);
            }
            return;
        }

        inst.op.for_each_operand(|v| {
            if !self.suppressed_values.contains(&v) {
                f(v);
            }
        });
    }
}

/// Analyze `blocks` of a static function and compute [`StaticFusion`].
pub(crate) fn analyze(module: &Module, blocks: &[BlockId]) -> StaticFusion {
    let mut use_counts: HashMap<ValueId, u32> = HashMap::new();
    let mut exc_phi_inputs: HashSet<ValueId> = HashSet::new();

    for &bb in blocks {
        let Some(blk) = module.block(bb) else {
            continue;
        };
        for &iid in &blk.insts {
            let Some(inst) = module.inst(iid) else {
                continue;
            };
            if let Op::Phi { entries } = &inst.op {
                for &PhiInput { edge, value: v } in entries {
                    *use_counts.entry(v).or_insert(0) += 1;
                    if edge.kind == EdgeKind::Exceptional {
                        exc_phi_inputs.insert(v);
                    }
                }
            } else {
                inst.op.for_each_operand(|v| {
                    *use_counts.entry(v).or_insert(0) += 1;
                });
            }
        }
    }

    let mut out = StaticFusion::default();

    for &bb in blocks {
        let Some(blk) = module.block(bb) else {
            continue;
        };
        let insts = &blk.insts;

        // 1. Fuse single-use `StaticCompare` in `bb` into `bb`'s `CondBranch`.
        if let Some(&term_iid) = insts.last()
            && let Some(term_inst) = module.inst(term_iid)
            && let Op::CondBranch { cond, .. } = term_inst.op
            && use_counts.get(&cond).copied() == Some(1)
            && !exc_phi_inputs.contains(&cond)
            && let Some(ValueDef::Inst(cmp_iid)) = module.value(cond).map(|v| v.def)
            && let Some(cmp_inst) = module.inst(cmp_iid)
            && cmp_inst.block == bb
            && let Op::StaticCompare { ty, lhs, rhs, .. } = cmp_inst.op
        {
            out.suppressed_insts.insert(cmp_iid);
            out.suppressed_values.insert(cond);
            out.fused_cond_branches.insert(term_iid, cmp_iid);

            // Also suppress a single-use zero (`I32`) or null (`Ref`) constant `rhs`
            // in the same block when `lhs != rhs` so `jeqz`/`jnez`/... and
            // `jeqz.obj`/`jnez.obj` materialize zero extra instructions.
            if lhs != rhs
                && use_counts.get(&rhs).copied() == Some(1)
                && !exc_phi_inputs.contains(&rhs)
                && let Some(ValueDef::Inst(rhs_iid)) = module.value(rhs).map(|v| v.def)
                && let Some(rhs_inst) = module.inst(rhs_iid)
                && rhs_inst.block == bb
                && let Op::LoadConst(cid) = rhs_inst.op
            {
                let can_fold_zero = matches!(
                    (ty, module.consts.get(cid)),
                    (
                        StaticCmpTy::I32,
                        Some(ConstView::Int32(0) | ConstView::Bool(false) | ConstView::Int8(0)),
                    ) | (StaticCmpTy::Ref, Some(ConstView::Null))
                );
                if can_fold_zero {
                    out.suppressed_insts.insert(rhs_iid);
                    out.suppressed_values.insert(rhs);
                }
            }
        }

        // 2. Scan block instructions for immediate binary ops, `any.call.this.*`,
        //    and adjacent `NewObject` + `<ctor>` `initobj*` pairs.
        let mut idx = 0usize;
        while idx < insts.len() {
            let iid = insts[idx];
            if out.suppressed_insts.contains(&iid) {
                idx += 1;
                continue;
            }
            let Some(inst) = module.inst(iid) else {
                idx += 1;
                continue;
            };

            match &inst.op {
                Op::StaticBinary { op, ty, lhs, rhs } => {
                    if *lhs != *rhs
                        && use_counts.get(rhs).copied() == Some(1)
                        && !exc_phi_inputs.contains(rhs)
                        && let Some(ValueDef::Inst(rhs_iid)) = module.value(*rhs).map(|v| v.def)
                        && !out.suppressed_insts.contains(&rhs_iid)
                        && let Some(rhs_inst) = module.inst(rhs_iid)
                        && rhs_inst.block == bb
                        && let Op::LoadConst(cid) = rhs_inst.op
                        && let Some(imm) = static_bin_imm_const(module, *op, *ty, cid)
                    {
                        out.suppressed_insts.insert(rhs_iid);
                        out.suppressed_values.insert(*rhs);
                        out.fused_bin_imms.insert(iid, imm);
                    }
                }
                Op::Call {
                    callee,
                    this: Some(recv),
                    args,
                    kind: CallKind::Dynamic,
                } => {
                    if *callee != *recv
                        && !args.contains(callee)
                        && use_counts.get(callee).copied() == Some(1)
                        && !exc_phi_inputs.contains(callee)
                        && let Some(ValueDef::Inst(prop_iid)) = module.value(*callee).map(|v| v.def)
                        && !out.suppressed_insts.contains(&prop_iid)
                        && let Some(prop_inst) = module.inst(prop_iid)
                        && prop_inst.block == bb
                        && idx > 0
                        && insts[idx - 1] == prop_iid
                        && let Op::LoadProp { object, name } = prop_inst.op
                        && object == *recv
                    {
                        out.suppressed_insts.insert(prop_iid);
                        out.suppressed_values.insert(*callee);
                        out.fused_any_call_this.insert(iid, (*recv, name));
                    }
                }
                Op::NewObject { class } => {
                    if let Some(obj) = inst.result
                        && !exc_phi_inputs.contains(&obj)
                        && let Some(&next_iid) = insts.get(idx + 1)
                        && let Some(next_inst) = module.inst(next_iid)
                        && let Op::CallStatic { callee, args } = &next_inst.op
                        && args.first().copied() == Some(obj)
                        && !args[1..].contains(&obj)
                        && next_inst
                            .result
                            .is_none_or(|r| use_counts.get(&r).copied().unwrap_or(0) == 0)
                        && is_matching_instance_ctor(module, *class, *callee)
                    {
                        out.initobj_new_to_ctor.insert(iid, next_iid);
                        out.initobj_ctor_to_new.insert(next_iid, (iid, Some(obj)));
                        idx += 2;
                        continue;
                    }
                }
                _ => {}
            }
            idx += 1;
        }

        for &iid in insts {
            if out.suppressed_insts.contains(&iid) || out.initobj_new_to_ctor.contains_key(&iid) {
                continue;
            }
            if let Some(inst) = module.inst(iid)
                && matches!(inst.op, Op::NewObject { .. } | Op::NewArray { .. })
                && inst
                    .result
                    .is_none_or(|r| use_counts.get(&r).copied().unwrap_or(0) == 0)
            {
                out.has_dead_reg_dest_alloc = true;
            }
        }
    }

    out
}

/// Check if `(op, ty)` has an immediate `StaticBytecode` form and `cid` is an
/// integer constant fitting that immediate's signed/shift range.
pub(crate) fn static_bin_imm_const(
    module: &Module,
    op: StaticBinOp,
    ty: StaticScalarTy,
    cid: erek_ir::ConstId,
) -> Option<i32> {
    let raw_i32 = match module.consts.get(cid)? {
        ConstView::Int32(n) => n as i32,
        ConstView::Int8(n) => i32::from(n as i8),
        ConstView::Bool(b) => i32::from(b),
        _ => return None,
    };

    match (op, ty) {
        (
            StaticBinOp::Add
            | StaticBinOp::Sub
            | StaticBinOp::Mul
            | StaticBinOp::Div
            | StaticBinOp::Rem,
            StaticScalarTy::I32 | StaticScalarTy::U32,
        ) => i8::try_from(raw_i32).ok().map(i32::from),
        (
            StaticBinOp::BitAnd | StaticBinOp::BitOr | StaticBinOp::BitXor,
            StaticScalarTy::I32 | StaticScalarTy::U32,
        ) => Some(raw_i32),
        (
            StaticBinOp::Shl | StaticBinOp::Shr | StaticBinOp::Ashr,
            StaticScalarTy::I32 | StaticScalarTy::U32,
        ) => {
            if (0..=31).contains(&raw_i32) {
                Some(raw_i32)
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Resolve an `any.call.this.*` `(receiver, method_name)` target for `Op::Call`
/// (`CallKind::Dynamic`), matching either a pre-fused single-use `LoadProp` or
/// a non-adjacent / multi-use `Op::LoadProp { object, name }` where `object == this`.
pub(crate) fn resolve_any_call_this_target(
    module: &Module,
    fusion: &StaticFusion,
    iid: InstId,
    callee: ValueId,
    this: Option<ValueId>,
) -> Option<(ValueId, Sym)> {
    if let Some(&pair) = fusion.fused_any_call_this.get(&iid) {
        return Some(pair);
    }
    let recv = this?;
    let ValueDef::Inst(def_iid) = module.value(callee)?.def else {
        return None;
    };
    if let Op::LoadProp { object, name } = module.inst(def_iid)?.op
        && object == recv
    {
        return Some((recv, name));
    }
    None
}

fn is_matching_instance_ctor(
    module: &Module,
    class: erek_ir::ClassId,
    callee: erek_ir::FuncId,
) -> bool {
    let Some(fd) = module.func(callee) else {
        return false;
    };
    if fd.class_id != class || fd.modifiers.contains(Modifiers::STATIC) {
        return false;
    }
    if fd.kind == FunctionKind::Constructor {
        return true;
    }
    module.sym.as_str(fd.name) == Some("<ctor>")
}
