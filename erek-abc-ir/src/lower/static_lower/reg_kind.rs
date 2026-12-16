//! Width-typed register storage classes (`RegKind`) for `Dialect::StaticArkTS`
//! lowering (`design/static-core.md` §7.4).
//!
//! Every SSA [`ValueId`] in a static-core function maps to one of four physical
//! register / accumulator transfer banks:
//! - [`RegKind::Bits32`] (`mov` / `lda` / `sta` / `return`) for `u1`, `i8`,
//!   `u8`, `i16`, `u16`, `i32`, `u32`, and `f32`;
//! - [`RegKind::Bits64`] (`mov.64` / `lda.64` / `sta.64` / `return.64`) for
//!   `i64`, `u64`, and `f64`;
//! - [`RegKind::Obj`] (`mov.obj` / `lda.obj` / `sta.obj` / `return.obj`) for
//!   object/array/union/nullish references, `ets.ldnullvalue`, `.catchall`
//!   exception parameters, `Type::Tagged` (`Any`) boxed values, and `0xeb`
//!   `any.*` interop reference results;
//! - [`RegKind::Dyn`] (`mov.dyn` / `lda.dyn` / `sta.dyn`) strictly for forensic
//!   dynamic-language (`SourceLang::EcmaScript`) values in a static `.abc`
//!   container produced by `ldai.dyn` / `fldai.dyn`.

use std::collections::{HashMap, HashSet};

use erek_abc::isa::{Reg, StaticBytecode};
use erek_ir::{
    CmpOp, ConstView, DynPrim, FuncId, Module, Op, PhiInput, StaticElemTy, StaticScalarTy,
    StaticTy, Ty, ValueDef, ValueId,
};

/// Physical storage bank for virtual-register moves, accumulator loads/stores,
/// and return instructions in `static_core`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum RegKind {
    /// 32-bit primitive bank (`u1`, `i8`, `u8`, `i16`, `u16`, `i32`, `u32`, `f32`).
    Bits32,
    /// 64-bit primitive bank (`i64`, `u64`, `f64`).
    Bits64,
    /// Managed reference bank (`Object`, arrays, strings, `null`, `ets.nullvalue`, `Any`).
    Obj,
    /// Legacy dynamic-context tagged bank (`mov.dyn` / `lda.dyn` / `sta.dyn`),
    /// valid only inside `SourceLang::EcmaScript` static-container methods.
    Dyn,
}

impl RegKind {
    /// Emit a register-to-register move (`dst <- src`) of this storage class.
    ///
    /// All four `Mov*` variants support `u16` register indices (`0..=65535`)
    /// with `acc: none` (never clobbering the accumulator).
    #[inline]
    pub(crate) const fn emit_mov(self, dst: u16, src: u16) -> StaticBytecode {
        match self {
            Self::Bits32 => StaticBytecode::Mov(Reg(dst), Reg(src)),
            Self::Bits64 => StaticBytecode::MovWide(Reg(dst), Reg(src)),
            Self::Obj => StaticBytecode::MovObj(Reg(dst), Reg(src)),
            Self::Dyn => StaticBytecode::MovDyn(Reg(dst), Reg(src)),
        }
    }

    /// Emit an accumulator load (`acc <- reg`) for `reg <= 255`.
    #[inline]
    pub(crate) const fn emit_lda_u8(self, src_u8: u16) -> StaticBytecode {
        match self {
            Self::Bits32 => StaticBytecode::Lda(Reg(src_u8)),
            Self::Bits64 => StaticBytecode::LdaWide(Reg(src_u8)),
            Self::Obj => StaticBytecode::LdaObj(Reg(src_u8)),
            Self::Dyn => StaticBytecode::LdaDyn(Reg(src_u8)),
        }
    }

    /// Emit an accumulator store (`reg <- acc`) for `reg <= 255`.
    #[inline]
    pub(crate) const fn emit_sta_u8(self, dst_u8: u16) -> StaticBytecode {
        match self {
            Self::Bits32 => StaticBytecode::Sta(Reg(dst_u8)),
            Self::Bits64 => StaticBytecode::StaWide(Reg(dst_u8)),
            Self::Obj => StaticBytecode::StaObj(Reg(dst_u8)),
            Self::Dyn => StaticBytecode::StaDyn(Reg(dst_u8)),
        }
    }

    /// Emit the value-returning terminator reading `acc` (`static_core` has no
    /// `return.dyn`; `Type::Tagged` returns via `return.obj`).
    #[inline]
    pub(crate) const fn emit_return(self) -> StaticBytecode {
        match self {
            Self::Bits32 => StaticBytecode::Return,
            Self::Bits64 => StaticBytecode::ReturnWide,
            Self::Obj | Self::Dyn => StaticBytecode::ReturnObj,
        }
    }
}

/// Map a [`StaticScalarTy`] to its 32-bit or 64-bit register bank.
#[inline]
pub(crate) const fn scalar_reg_kind(ty: StaticScalarTy) -> RegKind {
    match ty {
        StaticScalarTy::U1
        | StaticScalarTy::I8
        | StaticScalarTy::U8
        | StaticScalarTy::I16
        | StaticScalarTy::U16
        | StaticScalarTy::I32
        | StaticScalarTy::U32
        | StaticScalarTy::F32 => RegKind::Bits32,
        StaticScalarTy::I64 | StaticScalarTy::U64 | StaticScalarTy::F64 => RegKind::Bits64,
    }
}

/// Map a [`StaticElemTy`] array element kind to its register bank.
#[inline]
pub(crate) const fn elem_reg_kind(ty: StaticElemTy) -> RegKind {
    match ty {
        StaticElemTy::U1
        | StaticElemTy::I8
        | StaticElemTy::U8
        | StaticElemTy::I16
        | StaticElemTy::U16
        | StaticElemTy::I32
        | StaticElemTy::U32
        | StaticElemTy::F32 => RegKind::Bits32,
        StaticElemTy::I64 | StaticElemTy::U64 | StaticElemTy::F64 => RegKind::Bits64,
        StaticElemTy::Ref => RegKind::Obj,
    }
}

/// Map a non-void [`StaticTy`] to its register bank (`None` for [`StaticTy::Void`]).
#[inline]
pub(crate) const fn static_ty_reg_kind(sty: &StaticTy) -> Option<RegKind> {
    match sty {
        StaticTy::U1
        | StaticTy::I8
        | StaticTy::U8
        | StaticTy::I16
        | StaticTy::U16
        | StaticTy::I32
        | StaticTy::U32
        | StaticTy::F32 => Some(RegKind::Bits32),
        StaticTy::I64 | StaticTy::U64 | StaticTy::F64 => Some(RegKind::Bits64),
        StaticTy::Reference(_) => Some(RegKind::Obj),
        StaticTy::Void => None,
    }
}

/// Map an IR [`Ty`] directly when its width is unambiguous (`None` when
/// [`Ty::Any`] or [`DynPrim::Number`] requires inspecting the defining op).
#[inline]
pub(crate) const fn direct_ty_reg_kind(ty: &Ty) -> Option<RegKind> {
    match ty {
        Ty::Static(sty) => static_ty_reg_kind(sty),
        Ty::DynPrim(DynPrim::Bool) => Some(RegKind::Bits32),
        Ty::DynPrim(DynPrim::Null | DynPrim::String) => Some(RegKind::Obj),
        _ => None,
    }
}

/// Map a field/parameter/return [`Ty`] (where `Ty::Any` represents `Type::Tagged`
/// boxed reference in `static_core`) to its register bank (`None` for `Void`).
#[inline]
pub(crate) const fn abi_ty_reg_kind(ty: &Ty) -> Option<RegKind> {
    match ty {
        Ty::Static(sty) => static_ty_reg_kind(sty),
        Ty::DynPrim(DynPrim::Bool) => Some(RegKind::Bits32),
        _ => Some(RegKind::Obj),
    }
}

/// Per-function [`ValueId`] → [`RegKind`] classification table.
#[derive(Debug)]
pub(crate) struct RegKindMap {
    kinds: HashMap<ValueId, RegKind>,
}

impl RegKindMap {
    /// Classify every SSA value defined or referenced in `func_id`.
    ///
    /// Uses an explicit iterative fixed-point worklist over `Phi` / `Mov` edges
    /// (zero recursion) so untyped (`Ty::Any`) `Phi`s and `Mov`s inherit exact
    /// width information when fed by `.dyn` or scalar defs, defaulting to
    /// [`RegKind::Obj`] for `Type::Tagged` / `.catchall` / `ets.ldnullvalue`.
    pub(crate) fn compute(module: &Module, func_id: FuncId) -> Self {
        let Some(func) = module.func(func_id) else {
            return Self {
                kinds: HashMap::new(),
            };
        };

        // `static_lift` assigns `Ty::Static(I32 | F64)` to `ldai` / `fldai.64`
        // and `FuncBuilder` assigns `Ty::DynPrim(Number)` to `const_i32` / `const_f64`;
        // ONLY `ldai.dyn` / `fldai.dyn` produce `Op::LoadConst(Int32 | Number)` with
        // `Ty::Any`. Exclude values directly consumed as typed scalar operands so
        // hand-crafted untyped scalar constants still stay in `Bits32`/`Bits64`.
        let mut scalar_consumed: HashSet<ValueId> = HashSet::new();
        for &bb in &func.blocks {
            let Some(blk) = module.block(bb) else {
                continue;
            };
            for &iid in &blk.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                match &inst.op {
                    Op::StaticUnary { src, .. }
                    | Op::StaticCast { src, .. }
                    | Op::NewArray { len: src, .. } => {
                        scalar_consumed.insert(*src);
                    }
                    Op::StaticBinary { lhs, rhs, .. } => {
                        scalar_consumed.insert(*lhs);
                        scalar_consumed.insert(*rhs);
                    }
                    Op::StaticCompare { ty, lhs, rhs, .. } if *ty != erek_ir::StaticCmpTy::Ref => {
                        scalar_consumed.insert(*lhs);
                        scalar_consumed.insert(*rhs);
                    }
                    Op::LoadElem { idx, .. } => {
                        scalar_consumed.insert(*idx);
                    }
                    Op::StoreElem {
                        idx, val, elem_ty, ..
                    } => {
                        scalar_consumed.insert(*idx);
                        if *elem_ty != StaticElemTy::Ref {
                            scalar_consumed.insert(*val);
                        }
                    }
                    _ => {}
                }
            }
        }

        let mut kinds: HashMap<ValueId, RegKind> = HashMap::new();
        let mut unresolved_flow: Vec<(ValueId, Vec<ValueId>)> = Vec::new();

        // 1. Parameters.
        for (idx, &pval) in func.params.iter().enumerate() {
            let sig_ty = func
                .sig
                .as_ref()
                .and_then(|s| s.param_tys.get(idx))
                .or_else(|| module.value(pval).map(|v| &v.ty));
            let kind = sig_ty.and_then(abi_ty_reg_kind).unwrap_or(RegKind::Obj);
            kinds.insert(pval, kind);
        }

        // 2. Frame-init constants.
        for &cval in &func.frame_init_consts {
            let allow_dyn = !scalar_consumed.contains(&cval);
            let kind = classify_non_flow_value(module, cval, allow_dyn).unwrap_or(RegKind::Obj);
            kinds.insert(cval, kind);
        }

        // 3. Catch handler ExceptionParams (always `Obj`, including `.catchall`).
        for region in &func.try_regions {
            for catch in &region.catches {
                kinds.insert(catch.exception, RegKind::Obj);
            }
        }

        // 4. Block instructions + any out-of-line constant operands.
        for &bb in &func.blocks {
            let Some(blk) = module.block(bb) else {
                continue;
            };
            for &iid in &blk.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                inst.op.for_each_operand(|op_val| {
                    if !kinds.contains_key(&op_val)
                        && let Some(k) = classify_non_flow_value(
                            module,
                            op_val,
                            !scalar_consumed.contains(&op_val),
                        )
                    {
                        kinds.insert(op_val, k);
                    }
                });

                let Some(res) = inst.result else {
                    continue;
                };
                if let Some(val) = module.value(res)
                    && let Some(direct) = direct_ty_reg_kind(&val.ty)
                {
                    kinds.insert(res, direct);
                    continue;
                }

                match &inst.op {
                    Op::Phi { entries } => {
                        let srcs: Vec<ValueId> = entries
                            .iter()
                            .map(|&PhiInput { value: v, .. }| v)
                            .filter(|&v| v != res)
                            .collect();
                        unresolved_flow.push((res, srcs));
                    }
                    Op::Mov { src } => {
                        if *src != res {
                            unresolved_flow.push((res, vec![*src]));
                        } else {
                            kinds.insert(res, RegKind::Obj);
                        }
                    }
                    _ => {
                        let k = classify_inst_result(
                            module,
                            inst,
                            res,
                            !scalar_consumed.contains(&res),
                        );
                        kinds.insert(res, k);
                    }
                }
            }
        }

        // 5. Iterative fixed-point propagation across untyped `Phi` / `Mov` nodes.
        if !unresolved_flow.is_empty() {
            let mut changed = true;
            while changed {
                changed = false;
                for &(dst, ref srcs) in &unresolved_flow {
                    let mut inferred: Option<RegKind> = None;
                    for &s in srcs {
                        if let Some(&sk) = kinds.get(&s) {
                            inferred = Some(match inferred {
                                None => sk,
                                Some(prev) if prev == sk => prev,
                                // Symmetric mixed-bank untyped join (`a != b => Obj`).
                                Some(_) => RegKind::Obj,
                            });
                        }
                    }
                    if let Some(new_k) = inferred
                        && kinds.get(&dst).copied() != Some(new_k)
                    {
                        kinds.insert(dst, new_k);
                        changed = true;
                    }
                }
            }
            for (dst, _) in unresolved_flow {
                kinds.entry(dst).or_insert(RegKind::Obj);
            }
        }

        Self { kinds }
    }

    /// Look up the [`RegKind`] of `val` (defaulting to [`RegKind::Obj`] for any
    /// unindexed value).
    #[inline]
    pub(crate) fn of(&self, val: ValueId) -> RegKind {
        self.kinds.get(&val).copied().unwrap_or(RegKind::Obj)
    }
}

fn classify_non_flow_value(
    module: &Module,
    val_id: ValueId,
    has_dyn_const: bool,
) -> Option<RegKind> {
    let val = module.value(val_id)?;
    if let Some(direct) = direct_ty_reg_kind(&val.ty) {
        return Some(direct);
    }
    match val.def {
        ValueDef::ExceptionParam(_) => Some(RegKind::Obj),
        ValueDef::Const(cid) => Some(classify_const(
            module,
            cid,
            val.ty == Ty::Any,
            has_dyn_const,
        )),
        ValueDef::Param(_) => Some(abi_ty_reg_kind(&val.ty).unwrap_or(RegKind::Obj)),
        ValueDef::Inst(iid) => {
            let inst = module.inst(iid)?;
            match inst.op {
                Op::Phi { .. } | Op::Mov { .. } => None,
                _ => Some(classify_inst_result(module, inst, val_id, has_dyn_const)),
            }
        }
    }
}

fn classify_const(
    module: &Module,
    cid: erek_ir::ConstId,
    val_ty_is_any: bool,
    has_dyn_const: bool,
) -> RegKind {
    match module.consts.get(cid) {
        Some(ConstView::Bool(_) | ConstView::Int8(_) | ConstView::Float32(_)) => RegKind::Bits32,
        Some(ConstView::Int64(_) | ConstView::UInt64(_)) => RegKind::Bits64,
        Some(ConstView::Int32(_)) => {
            if has_dyn_const && val_ty_is_any {
                RegKind::Dyn
            } else {
                RegKind::Bits32
            }
        }
        Some(ConstView::Number(_)) => {
            if has_dyn_const && val_ty_is_any {
                RegKind::Dyn
            } else {
                RegKind::Bits64
            }
        }
        _ => RegKind::Obj,
    }
}

fn classify_inst_result(
    module: &Module,
    inst: &erek_ir::Inst,
    res: ValueId,
    has_dyn_const: bool,
) -> RegKind {
    let val_ty_opt = module.value(res).map(|v| &v.ty);
    if let Some(direct) = val_ty_opt.and_then(direct_ty_reg_kind) {
        return direct;
    }
    match &inst.op {
        Op::LoadConst(cid) => {
            let is_any = val_ty_opt.is_none_or(|t| *t == Ty::Any);
            classify_const(module, *cid, is_any, has_dyn_const)
        }
        Op::StaticUnary { ty, .. } => scalar_reg_kind(*ty),
        Op::StaticBinary { op, ty, .. } => scalar_reg_kind(op.result_ty(*ty)),
        Op::StaticCompare { .. }
        | Op::StaticInstanceOf { .. }
        | Op::ArrayLen { .. }
        | Op::EtsIsNullValue { .. }
        | Op::EtsEquals { .. }
        | Op::EtsIsTrue { .. }
        | Op::Compare {
            op: CmpOp::InstanceOf,
            ..
        } => RegKind::Bits32,
        Op::StaticCast { to, .. } => scalar_reg_kind(*to),
        Op::LoadElem { elem_ty, .. } => elem_reg_kind(*elem_ty),
        Op::LoadField { class, field, .. } | Op::LoadStaticField { class, field } => module
            .class(*class)
            .and_then(|c| c.fields.get(field.index()))
            .and_then(|f| abi_ty_reg_kind(&f.ty))
            .unwrap_or(RegKind::Obj),
        Op::CallStatic { callee, .. } | Op::CallVirt { callee, .. } => module
            .func(*callee)
            .and_then(|f| f.sig.as_ref())
            .and_then(|s| s.return_ty.as_ref())
            .and_then(abi_ty_reg_kind)
            .unwrap_or(RegKind::Obj),
        Op::NewObject { .. }
        | Op::NewArray { .. }
        | Op::AllocArray { .. }
        | Op::CheckCast { .. }
        | Op::LoadType { .. }
        | Op::EtsNullValue
        | Op::EtsTypeOf { .. }
        | Op::EtsAsyncOp { .. }
        | Op::EtsLoadByName { .. }
        | Op::EtsCallByName { .. }
        | Op::LoadProp { .. }
        | Op::LoadPropIdx { .. }
        | Op::LoadPropDyn { .. }
        | Op::Call { .. } => RegKind::Obj,
        _ => RegKind::Obj,
    }
}
