//! Hermetic integration tests for ArkTS 1.2 (`static_core`,
//! [`Dialect::StaticArkTS`]) fixed-width constant, conversion, comparison,
//! `ets.isnullvalue`, branch, and exception-edge folding (`#137`).

use erek_ir::{
    BinOp, Block, BlockId, CallKind, Catch, ClassData, ClassId, ClassRole, CmpOp, Const, ConstId,
    ConstView, Dialect, Edge, EdgeKind, FrameAbi, FuncId, FunctionData, FunctionKind, Inst, InstId,
    Modifiers, Module, Op, Signature, SourceLang, StaticBinOp, StaticCmpOp, StaticCmpTy,
    StaticScalarTy, StaticTy, StaticUnOp, TryRegion, Ty, UnOp, Value, ValueDef, ValueId,
    verify_module,
};
use erek_opt::const_eval::{CANONICAL_NAN_BITS, CANONICAL_NAN_F32_BITS};
use erek_opt::inline::{InlinePolicy, SkipReason, inline_module};
use erek_opt::peephole::Peephole;
use erek_opt::sccp::Sccp;
use erek_opt::{FuncPass, optimize_func, optimize_module};

struct StaticIrBuilder {
    module: Module,
    global_cls: ClassId,
    box_cls: ClassId,
    arr_cls: ClassId,
    err_cls: ClassId,
    str_cls: ClassId,
}

impl StaticIrBuilder {
    fn new() -> Self {
        let mut module = Module::new();
        module.dialect = Dialect::StaticArkTS;

        let global_cls = Self::push_class(&mut module, "LETSGLOBAL;", ClassRole::Global, false);
        let box_cls = Self::push_class(&mut module, "LBox;", ClassRole::Normal, false);
        let arr_cls = Self::push_class(&mut module, "[I", ClassRole::Normal, true);
        let err_cls = Self::push_class(
            &mut module,
            "Lstd/core/ArithmeticError;",
            ClassRole::Normal,
            true,
        );
        let str_cls = Self::push_class(&mut module, "Lstd/core/String;", ClassRole::Normal, true);

        Self {
            module,
            global_cls,
            box_cls,
            arr_cls,
            err_cls,
            str_cls,
        }
    }

    fn push_class(module: &mut Module, desc: &str, role: ClassRole, external: bool) -> ClassId {
        let sym = module.sym.intern(desc);
        let cid = ClassId::new(module.classes.len() as u32);
        let mut cls = ClassData::new(sym, sym);
        cls.role = role;
        cls.source_lang = SourceLang::ArkTS;
        if external {
            cls.modifiers |= Modifiers::EXTERNAL;
        }
        module.classes.push(cls);
        cid
    }

    fn new_static_func(
        &mut self,
        name: &str,
        param_tys: Vec<Ty>,
        return_ty: Ty,
    ) -> (FuncId, BlockId, Vec<ValueId>) {
        let sym = self.module.sym.intern(name);
        let fid = FuncId::new(self.module.functions.len() as u32);
        let mut f = FunctionData::new(self.global_cls, sym, FunctionKind::Function);
        f.dialect = Dialect::StaticArkTS;
        f.modifiers = Modifiers::PUBLIC | Modifiers::STATIC;
        f.frame_abi = FrameAbi::for_static_arkts(true);
        f.sig = Some(Signature {
            param_tys: param_tys.clone(),
            return_ty: Some(return_ty),
        });

        let mut params = Vec::with_capacity(param_tys.len());
        for (i, ty) in param_tys.into_iter().enumerate() {
            let vid = ValueId::new(self.module.values.len() as u32);
            self.module.values.push(Value {
                def: ValueDef::Param(i as u16),
                ty,
            });
            f.params.push(vid);
            params.push(vid);
        }

        let entry = BlockId::new(self.module.blocks.len() as u32);
        self.module.blocks.push(Block::default());
        f.blocks.push(entry);

        self.module.functions.push(f);
        self.module.classes[self.global_cls.index()]
            .methods
            .push(fid);
        (fid, entry, params)
    }

    fn new_external_static_func(
        &mut self,
        name: &str,
        param_tys: Vec<Ty>,
        return_ty: Ty,
    ) -> FuncId {
        let sym = self.module.sym.intern(name);
        let fid = FuncId::new(self.module.functions.len() as u32);
        let mut f = FunctionData::new(self.global_cls, sym, FunctionKind::Function);
        f.dialect = Dialect::StaticArkTS;
        f.modifiers = Modifiers::PUBLIC | Modifiers::STATIC | Modifiers::EXTERNAL;
        f.is_external = true;
        f.frame_abi = FrameAbi::for_static_arkts(true);
        f.sig = Some(Signature {
            param_tys: param_tys.clone(),
            return_ty: Some(return_ty),
        });
        for (i, ty) in param_tys.into_iter().enumerate() {
            let vid = ValueId::new(self.module.values.len() as u32);
            self.module.values.push(Value {
                def: ValueDef::Param(i as u16),
                ty,
            });
            f.params.push(vid);
        }
        self.module.functions.push(f);
        self.module.classes[self.global_cls.index()]
            .methods
            .push(fid);
        fid
    }

    fn create_block(&mut self, func: FuncId) -> BlockId {
        let bb = BlockId::new(self.module.blocks.len() as u32);
        self.module.blocks.push(Block::default());
        self.module.functions[func.index()].blocks.push(bb);
        bb
    }

    fn add_pred(&mut self, block: BlockId, from: BlockId, kind: EdgeKind) {
        self.module.blocks[block.index()]
            .preds
            .push(Edge { from, kind });
    }

    fn emit_val(&mut self, block: BlockId, op: Op, ty: Ty) -> (InstId, ValueId) {
        let iid = InstId::new(self.module.insts.len() as u32);
        let vid = ValueId::new(self.module.values.len() as u32);
        self.module.values.push(Value {
            def: ValueDef::Inst(iid),
            ty,
        });
        self.module.insts.push(Inst {
            op,
            result: Some(vid),
            block,
            loc: None,
        });
        self.module.blocks[block.index()].insts.push(iid);
        (iid, vid)
    }

    fn emit_void(&mut self, block: BlockId, op: Op) -> InstId {
        let iid = InstId::new(self.module.insts.len() as u32);
        self.module.insts.push(Inst {
            op,
            result: None,
            block,
            loc: None,
        });
        self.module.blocks[block.index()].insts.push(iid);
        iid
    }

    fn emit_const(&mut self, block: BlockId, c: Const, ty: Ty) -> ValueId {
        let cid: ConstId = self.module.consts.intern(c);
        self.emit_val(block, Op::LoadConst(cid), ty).1
    }

    fn assert_verified(&self, ctx: &str) {
        let rep = verify_module(&self.module);
        assert!(rep.is_ok(), "{ctx}: verify errors: {:?}", rep.errors);
    }
}

fn loaded_const(module: &Module, iid: InstId) -> Option<Const> {
    match &module.insts[iid.index()].op {
        Op::LoadConst(cid) => module.consts.get(*cid).map(ConstView::to_owned_const),
        _ => None,
    }
}

/// Parity check across both `Peephole` and `Sccp` for `StaticUnary`,
/// `StaticBinary` (including `/ 0` and `% 0` exception preservation vs `MIN / -1`),
/// `StaticCompare` (`I32`..`F64` + `Ref` null/alloc/self-eq), `EtsIsNullValue`,
/// and the `R3-A11` guard keeping dynamic JS ops untouched on `Ty::Static`.
#[test]
fn peephole_and_sccp_fold_static_ops_identically_and_preserve_zero_divisor_traps() {
    let i32_c = |v: i32| Const::Int32(v as u32);

    for run_sccp in [false, true] {
        let mut sb = StaticIrBuilder::new();
        let box_ref_ty = Ty::Static(StaticTy::Reference(sb.box_cls));
        let arr_ref_ty = Ty::Static(StaticTy::Reference(sb.arr_cls));
        let str_ref_ty = Ty::Static(StaticTy::Reference(sb.str_cls));

        let (fid, entry, params) = sb.new_static_func(
            "check_ops",
            vec![box_ref_ty.clone(), Ty::Any],
            Ty::Static(StaticTy::I32),
        );
        let p_ref = params[0];
        let p_any = params[1];

        let v_i32_zero = sb.emit_const(entry, i32_c(0), Ty::Static(StaticTy::I32));
        let v_i32_m1 = sb.emit_const(entry, i32_c(-1), Ty::Static(StaticTy::I32));
        let v_i32_min = sb.emit_const(entry, i32_c(i32::MIN), Ty::Static(StaticTy::I32));
        let v_i32_35 = sb.emit_const(entry, i32_c(35), Ty::Static(StaticTy::I32));
        let v_u32_max = sb.emit_const(entry, Const::Int32(u32::MAX), Ty::Static(StaticTy::U32));
        let v_u32_10 = sb.emit_const(entry, Const::Int32(10), Ty::Static(StaticTy::U32));
        let v_u32_0 = sb.emit_const(entry, Const::Int32(0), Ty::Static(StaticTy::U32));

        let v_i64_zero = sb.emit_const(entry, Const::Int64(0), Ty::Static(StaticTy::I64));
        let v_i64_m1 = sb.emit_const(entry, Const::Int64(-1), Ty::Static(StaticTy::I64));
        let v_i64_min = sb.emit_const(entry, Const::Int64(i64::MIN), Ty::Static(StaticTy::I64));
        let v_i64_67 = sb.emit_const(entry, Const::Int64(67), Ty::Static(StaticTy::I64));
        let v_u64_10 = sb.emit_const(entry, Const::Int64(10), Ty::Static(StaticTy::U64));

        let v_f32_p0 = sb.emit_const(entry, Const::float32(0.0), Ty::Static(StaticTy::F32));
        let v_f32_n0 = sb.emit_const(entry, Const::float32(-0.0), Ty::Static(StaticTy::F32));
        let v_f32_nan = sb.emit_const(entry, Const::float32(f32::NAN), Ty::Static(StaticTy::F32));
        let v_f32_3 = sb.emit_const(entry, Const::float32(3.5), Ty::Static(StaticTy::F32));
        let v_f32_2 = sb.emit_const(entry, Const::float32(2.0), Ty::Static(StaticTy::F32));

        let v_f64_p0 = sb.emit_const(entry, Const::number(0.0), Ty::Static(StaticTy::F64));
        let v_f64_n0 = sb.emit_const(entry, Const::number(-0.0), Ty::Static(StaticTy::F64));
        let v_f64_nan = sb.emit_const(entry, Const::number(f64::NAN), Ty::Static(StaticTy::F64));

        let v_null1 = sb.emit_const(
            entry,
            Const::Null,
            Ty::Static(StaticTy::Reference(sb.box_cls)),
        );
        let v_null2 = sb.emit_const(
            entry,
            Const::Null,
            Ty::Static(StaticTy::Reference(sb.box_cls)),
        );
        let hi_sym = sb.module.sym.intern("hello");
        let v_str = sb.emit_const(entry, Const::String(hi_sym), str_ref_ty);
        let (_, v_new_obj) = sb.emit_val(
            entry,
            Op::NewObject { class: sb.box_cls },
            box_ref_ty.clone(),
        );
        let (_, v_new_arr) = sb.emit_val(
            entry,
            Op::NewArray {
                array_class: sb.arr_cls,
                len: v_i32_35,
            },
            arr_ref_ty,
        );
        let (_, v_ld_type) = sb.emit_val(entry, Op::LoadType { class: sb.box_cls }, Ty::Any);
        let arr_shape = sb.module.consts.push_array(vec![]);
        let (_, v_alloc_arr) = sb.emit_val(
            entry,
            Op::AllocArray {
                shape: Some(arr_shape),
            },
            Ty::Any,
        );
        let (_, v_ets_null) = sb.emit_val(entry, Op::EtsNullValue, Ty::Any);

        // 1. StaticUnary
        let (i_neg32, v_neg32) = sb.emit_val(
            entry,
            Op::StaticUnary {
                op: StaticUnOp::Neg,
                ty: StaticScalarTy::I32,
                src: v_i32_35,
            },
            Ty::Static(StaticTy::I32),
        );
        let (i_not64, _) = sb.emit_val(
            entry,
            Op::StaticUnary {
                op: StaticUnOp::BitNot,
                ty: StaticScalarTy::I64,
                src: v_i64_zero,
            },
            Ty::Static(StaticTy::I64),
        );
        let (i_fneg32, _) = sb.emit_val(
            entry,
            Op::StaticUnary {
                op: StaticUnOp::FNeg,
                ty: StaticScalarTy::F32,
                src: v_f32_p0,
            },
            Ty::Static(StaticTy::F32),
        );
        let (i_fneg64, _) = sb.emit_val(
            entry,
            Op::StaticUnary {
                op: StaticUnOp::FNeg,
                ty: StaticScalarTy::F64,
                src: v_f64_n0,
            },
            Ty::Static(StaticTy::F64),
        );

        // 2. StaticBinary: shifts, MIN / -1, MIN % -1, UDiv/URem, Cmp/UCmp, Float, AND / 0 traps
        let (i_shl32, _) = sb.emit_val(
            entry,
            Op::StaticBinary {
                op: StaticBinOp::Shl,
                ty: StaticScalarTy::I32,
                lhs: v_i32_m1,
                rhs: v_i32_35, // 35 & 0x1f == 3 -> -8
            },
            Ty::Static(StaticTy::I32),
        );
        let (i_shr64, _) = sb.emit_val(
            entry,
            Op::StaticBinary {
                op: StaticBinOp::Shr,
                ty: StaticScalarTy::U64,
                lhs: v_i64_m1,
                rhs: v_i64_67, // 67 & 0x3f == 3 -> u64::MAX >> 3
            },
            Ty::Static(StaticTy::U64),
        );
        let (i_min_div, _) = sb.emit_val(
            entry,
            Op::StaticBinary {
                op: StaticBinOp::Div,
                ty: StaticScalarTy::I32,
                lhs: v_i32_min,
                rhs: v_i32_m1,
            },
            Ty::Static(StaticTy::I32),
        );
        let (i_min_rem64, _) = sb.emit_val(
            entry,
            Op::StaticBinary {
                op: StaticBinOp::Rem,
                ty: StaticScalarTy::I64,
                lhs: v_i64_min,
                rhs: v_i64_m1,
            },
            Ty::Static(StaticTy::I64),
        );
        let (i_udiv32, _) = sb.emit_val(
            entry,
            Op::StaticBinary {
                op: StaticBinOp::UDiv,
                ty: StaticScalarTy::U32,
                lhs: v_u32_max,
                rhs: v_u32_10,
            },
            Ty::Static(StaticTy::U32),
        );
        let (i_udiv64, _) = sb.emit_val(
            entry,
            Op::StaticBinary {
                op: StaticBinOp::UDiv,
                ty: StaticScalarTy::U64,
                lhs: v_i64_m1,
                rhs: v_u64_10,
            },
            Ty::Static(StaticTy::U64),
        );
        let (i_cmp64, _) = sb.emit_val(
            entry,
            Op::StaticBinary {
                op: StaticBinOp::Cmp,
                ty: StaticScalarTy::I64,
                lhs: v_i64_m1,
                rhs: v_i64_zero,
            },
            Ty::Static(StaticTy::I32),
        );
        let (i_ucmp64, _) = sb.emit_val(
            entry,
            Op::StaticBinary {
                op: StaticBinOp::UCmp,
                ty: StaticScalarTy::U64,
                lhs: v_i64_m1,
                rhs: v_i64_zero,
            },
            Ty::Static(StaticTy::I32),
        );
        let (i_fmod32, _) = sb.emit_val(
            entry,
            Op::StaticBinary {
                op: StaticBinOp::Rem,
                ty: StaticScalarTy::F32,
                lhs: v_f32_3,
                rhs: v_f32_2,
            },
            Ty::Static(StaticTy::F32),
        );
        let (i_fdiv_nan, _) = sb.emit_val(
            entry,
            Op::StaticBinary {
                op: StaticBinOp::Div,
                ty: StaticScalarTy::F32,
                lhs: v_f32_p0,
                rhs: v_f32_n0,
            },
            Ty::Static(StaticTy::F32),
        );
        let (i_fcmpl64, _) = sb.emit_val(
            entry,
            Op::StaticBinary {
                op: StaticBinOp::FCmpl,
                ty: StaticScalarTy::F64,
                lhs: v_f64_p0,
                rhs: v_f64_nan,
            },
            Ty::Static(StaticTy::I32),
        );
        let (i_fcmpg64, _) = sb.emit_val(
            entry,
            Op::StaticBinary {
                op: StaticBinOp::FCmpg,
                ty: StaticScalarTy::F64,
                lhs: v_f64_p0,
                rhs: v_f64_nan,
            },
            Ty::Static(StaticTy::I32),
        );

        // Zero-divisor traps MUST NOT fold!
        let (i_div0_32, _) = sb.emit_val(
            entry,
            Op::StaticBinary {
                op: StaticBinOp::Div,
                ty: StaticScalarTy::I32,
                lhs: v_i32_35,
                rhs: v_i32_zero,
            },
            Ty::Static(StaticTy::I32),
        );
        let (i_rem0_32, _) = sb.emit_val(
            entry,
            Op::StaticBinary {
                op: StaticBinOp::URem,
                ty: StaticScalarTy::U32,
                lhs: v_u32_10,
                rhs: v_u32_0,
            },
            Ty::Static(StaticTy::U32),
        );
        let (i_div0_64, _) = sb.emit_val(
            entry,
            Op::StaticBinary {
                op: StaticBinOp::UDiv,
                ty: StaticScalarTy::U64,
                lhs: v_u64_10,
                rhs: v_i64_zero,
            },
            Ty::Static(StaticTy::U64),
        );

        // 3. StaticCompare across scalar & Ref domains
        let (i_cmp_i32, _) = sb.emit_val(
            entry,
            Op::StaticCompare {
                op: StaticCmpOp::Lt,
                ty: StaticCmpTy::I32,
                lhs: v_i32_m1,
                rhs: v_i32_zero,
            },
            Ty::Static(StaticTy::U1),
        );
        let (i_cmp_u32, _) = sb.emit_val(
            entry,
            Op::StaticCompare {
                op: StaticCmpOp::Lt,
                ty: StaticCmpTy::U32,
                lhs: v_i32_m1,
                rhs: v_i32_zero,
            },
            Ty::Static(StaticTy::U1),
        );
        let (i_cmp_u64, _) = sb.emit_val(
            entry,
            Op::StaticCompare {
                op: StaticCmpOp::Gt,
                ty: StaticCmpTy::U64,
                lhs: v_i64_m1,
                rhs: v_u64_10,
            },
            Ty::Static(StaticTy::U1),
        );
        let (i_cmp_f32_zero, _) = sb.emit_val(
            entry,
            Op::StaticCompare {
                op: StaticCmpOp::Eq,
                ty: StaticCmpTy::F32,
                lhs: v_f32_p0,
                rhs: v_f32_n0,
            },
            Ty::Static(StaticTy::U1),
        );
        let (i_cmp_f32_nan_eq, _) = sb.emit_val(
            entry,
            Op::StaticCompare {
                op: StaticCmpOp::Eq,
                ty: StaticCmpTy::F32,
                lhs: v_f32_nan,
                rhs: v_f32_nan,
            },
            Ty::Static(StaticTy::U1),
        );
        let (i_cmp_f32_nan_ne, _) = sb.emit_val(
            entry,
            Op::StaticCompare {
                op: StaticCmpOp::Ne,
                ty: StaticCmpTy::F32,
                lhs: v_f32_nan,
                rhs: v_f32_nan,
            },
            Ty::Static(StaticTy::U1),
        );
        let (i_ref_null_eq, _) = sb.emit_val(
            entry,
            Op::StaticCompare {
                op: StaticCmpOp::Eq,
                ty: StaticCmpTy::Ref,
                lhs: v_null1,
                rhs: v_null2,
            },
            Ty::Static(StaticTy::U1),
        );
        let (i_ref_str_ne, _) = sb.emit_val(
            entry,
            Op::StaticCompare {
                op: StaticCmpOp::Ne,
                ty: StaticCmpTy::Ref,
                lhs: v_null1,
                rhs: v_str,
            },
            Ty::Static(StaticTy::U1),
        );
        let (i_ref_obj_eq, _) = sb.emit_val(
            entry,
            Op::StaticCompare {
                op: StaticCmpOp::Eq,
                ty: StaticCmpTy::Ref,
                lhs: v_new_obj,
                rhs: v_null1,
            },
            Ty::Static(StaticTy::U1),
        );
        let (i_ref_arr_ne, _) = sb.emit_val(
            entry,
            Op::StaticCompare {
                op: StaticCmpOp::Ne,
                ty: StaticCmpTy::Ref,
                lhs: v_new_arr,
                rhs: v_null1,
            },
            Ty::Static(StaticTy::U1),
        );
        let (i_ref_type_eq, _) = sb.emit_val(
            entry,
            Op::StaticCompare {
                op: StaticCmpOp::Eq,
                ty: StaticCmpTy::Ref,
                lhs: v_ld_type,
                rhs: v_null1,
            },
            Ty::Static(StaticTy::U1),
        );
        let (i_ref_alloc_arr_ne, _) = sb.emit_val(
            entry,
            Op::StaticCompare {
                op: StaticCmpOp::Ne,
                ty: StaticCmpTy::Ref,
                lhs: v_alloc_arr,
                rhs: v_null1,
            },
            Ty::Static(StaticTy::U1),
        );
        let (i_ref_self_eq, _) = sb.emit_val(
            entry,
            Op::StaticCompare {
                op: StaticCmpOp::Eq,
                ty: StaticCmpTy::Ref,
                lhs: p_ref,
                rhs: p_ref,
            },
            Ty::Static(StaticTy::U1),
        );

        // 4. EtsIsNullValue (`ets.nullvalue` vs `null` vs `String` vs `NewObject` vs unknown)
        let (i_is_ets_null, _) = sb.emit_val(
            entry,
            Op::EtsIsNullValue { val: v_ets_null },
            Ty::Static(StaticTy::U1),
        );
        let (i_is_raw_null, _) = sb.emit_val(
            entry,
            Op::EtsIsNullValue { val: v_null1 },
            Ty::Static(StaticTy::U1),
        );
        let (i_is_str, _) = sb.emit_val(
            entry,
            Op::EtsIsNullValue { val: v_str },
            Ty::Static(StaticTy::U1),
        );
        let (i_is_new_obj, _) = sb.emit_val(
            entry,
            Op::EtsIsNullValue { val: v_new_obj },
            Ty::Static(StaticTy::U1),
        );
        let (i_is_unk, _) = sb.emit_val(
            entry,
            Op::EtsIsNullValue { val: p_any },
            Ty::Static(StaticTy::U1),
        );

        // 5. R3-A11 guard: dynamic JS ops with `Ty::Static` operands MUST NOT fold!
        let (i_dyn_bin, _) = sb.emit_val(
            entry,
            Op::BinaryOp {
                op: BinOp::Add,
                lhs: v_i32_35,
                rhs: v_i32_m1,
            },
            Ty::Static(StaticTy::I32),
        );
        let (i_dyn_cmp, _) = sb.emit_val(
            entry,
            Op::Compare {
                op: CmpOp::StrictEq,
                lhs: v_i32_35,
                rhs: v_i32_35,
            },
            Ty::Static(StaticTy::U1),
        );
        let (i_dyn_un, _) = sb.emit_val(
            entry,
            Op::UnaryOp {
                op: UnOp::Minus,
                operand: v_i32_35,
            },
            Ty::Static(StaticTy::I32),
        );

        sb.emit_void(
            entry,
            Op::Return {
                value: Some(v_neg32),
            },
        );
        sb.assert_verified("pre-pass");

        let changed = if run_sccp {
            Sccp.run(&mut sb.module, fid)
        } else {
            Peephole.run(&mut sb.module, fid)
        };
        assert!(changed);
        sb.assert_verified("post-pass");

        let m = &sb.module;
        assert_eq!(loaded_const(m, i_neg32), Some(i32_c(-35)));
        assert_eq!(loaded_const(m, i_not64), Some(Const::Int64(-1)));
        assert_eq!(
            loaded_const(m, i_fneg32),
            Some(Const::Float32((-0.0f32).to_bits()))
        );
        assert_eq!(
            loaded_const(m, i_fneg64),
            Some(Const::Number(0.0f64.to_bits()))
        );

        assert_eq!(loaded_const(m, i_shl32), Some(i32_c(-8)));
        assert_eq!(
            loaded_const(m, i_shr64),
            Some(Const::Int64((u64::MAX >> 3) as i64))
        );
        assert_eq!(loaded_const(m, i_min_div), Some(i32_c(i32::MIN)));
        assert_eq!(loaded_const(m, i_min_rem64), Some(Const::Int64(0)));
        assert_eq!(loaded_const(m, i_udiv32), Some(Const::Int32(u32::MAX / 10)));
        assert_eq!(
            loaded_const(m, i_udiv64),
            Some(Const::Int64((u64::MAX / 10) as i64))
        );
        assert_eq!(loaded_const(m, i_cmp64), Some(i32_c(-1)));
        assert_eq!(loaded_const(m, i_ucmp64), Some(i32_c(1)));
        assert_eq!(loaded_const(m, i_fmod32), Some(Const::float32(1.5)));
        assert_eq!(
            loaded_const(m, i_fdiv_nan),
            Some(Const::Float32(CANONICAL_NAN_F32_BITS))
        );
        assert_eq!(loaded_const(m, i_fcmpl64), Some(i32_c(-1)));
        assert_eq!(loaded_const(m, i_fcmpg64), Some(i32_c(1)));

        // Zero-divisor ops stayed StaticBinary!
        assert!(matches!(
            m.insts[i_div0_32.index()].op,
            Op::StaticBinary { .. }
        ));
        assert!(matches!(
            m.insts[i_rem0_32.index()].op,
            Op::StaticBinary { .. }
        ));
        assert!(matches!(
            m.insts[i_div0_64.index()].op,
            Op::StaticBinary { .. }
        ));

        assert_eq!(loaded_const(m, i_cmp_i32), Some(Const::Bool(true)));
        assert_eq!(loaded_const(m, i_cmp_u32), Some(Const::Bool(false)));
        assert_eq!(loaded_const(m, i_cmp_u64), Some(Const::Bool(true)));
        assert_eq!(loaded_const(m, i_cmp_f32_zero), Some(Const::Bool(true)));
        assert_eq!(loaded_const(m, i_cmp_f32_nan_eq), Some(Const::Bool(false)));
        assert_eq!(loaded_const(m, i_cmp_f32_nan_ne), Some(Const::Bool(true)));
        assert_eq!(loaded_const(m, i_ref_null_eq), Some(Const::Bool(true)));
        assert_eq!(loaded_const(m, i_ref_str_ne), Some(Const::Bool(true)));
        assert_eq!(loaded_const(m, i_ref_obj_eq), Some(Const::Bool(false)));
        assert_eq!(loaded_const(m, i_ref_arr_ne), Some(Const::Bool(true)));
        assert_eq!(loaded_const(m, i_ref_type_eq), Some(Const::Bool(false)));
        assert_eq!(loaded_const(m, i_ref_alloc_arr_ne), Some(Const::Bool(true)));
        assert_eq!(loaded_const(m, i_ref_self_eq), Some(Const::Bool(true)));

        assert_eq!(loaded_const(m, i_is_ets_null), Some(Const::Bool(true)));
        assert_eq!(loaded_const(m, i_is_raw_null), Some(Const::Bool(false)));
        assert_eq!(loaded_const(m, i_is_str), Some(Const::Bool(false)));
        assert_eq!(loaded_const(m, i_is_new_obj), Some(Const::Bool(false)));
        assert!(matches!(
            m.insts[i_is_unk.index()].op,
            Op::EtsIsNullValue { .. }
        ));

        // Dynamic JS ops with Ty::Static operands untouched (R3-A11)
        assert!(matches!(m.insts[i_dyn_bin.index()].op, Op::BinaryOp { .. }));
        assert!(matches!(m.insts[i_dyn_cmp.index()].op, Op::Compare { .. }));
        assert!(matches!(m.insts[i_dyn_un.index()].op, Op::UnaryOp { .. }));
    }
}

/// Exhaustively verifies all 35 `static_core` `Op::StaticCast` pairs (plus
/// identity `from == to` casts) through both `Peephole` and `Sccp`, asserting
/// `verify_module` cleanliness and bit-exact outputs.
#[test]
fn all_35_static_core_casts_fold_identically_in_peephole_and_sccp() {
    use StaticScalarTy::*;
    let i32_c = |v: i32| Const::Int32(v as u32);

    let cases: Vec<(StaticScalarTy, StaticScalarTy, Const, Const)> = vec![
        // 1..=4: Int -> F32
        (I32, F32, i32_c(-42), Const::float32(-42.0)),
        (
            U32,
            F32,
            Const::Int32(4_000_000_000),
            Const::float32(4_000_000_000.0),
        ),
        (
            I64,
            F32,
            Const::Int64(-1_048_576),
            Const::float32(-1_048_576.0),
        ),
        (
            U64,
            F32,
            Const::Int64(((1u64 << 63) + (1u64 << 39) + 1) as i64),
            Const::Float32(0x5f00_0001),
        ),
        // 5..=8: Int -> F64
        (I32, F64, i32_c(i32::MIN), Const::number(-2_147_483_648.0)),
        (
            U32,
            F64,
            Const::Int32(u32::MAX),
            Const::number(4_294_967_295.0),
        ),
        (
            I64,
            F64,
            Const::Int64(i64::MIN),
            Const::number(-9_223_372_036_854_775_808.0),
        ),
        (
            U64,
            F64,
            Const::Int64(-1),
            Const::number(18_446_744_073_709_551_616.0),
        ),
        // 9..=10: F32 <-> F64
        (
            F32,
            F64,
            Const::float32(-0.0),
            Const::Number((-0.0f64).to_bits()),
        ),
        (
            F64,
            F32,
            Const::Number(0xfff8_0000_0000_0001),
            Const::Float32(CANONICAL_NAN_F32_BITS),
        ),
        // 11..=14: F32 -> I32/I64/U32/U64
        (F32, I32, Const::float32(2_147_483_648.0), i32_c(i32::MAX)),
        (
            F32,
            I64,
            Const::float32(9_223_372_036_854_775_808.0),
            Const::Int64(i64::MAX),
        ),
        (
            F32,
            U32,
            Const::float32(4_294_967_296.0),
            Const::Int32(u32::MAX),
        ),
        (
            F32,
            U64,
            Const::float32(f32::INFINITY),
            Const::Int64(u64::MAX as i64),
        ),
        // 15..=18: F64 -> I32/I64/U32/U64
        (F64, I32, Const::number(-2_147_483_649.0), i32_c(i32::MIN)),
        (F64, I64, Const::number(f64::NAN), Const::Int64(0)),
        (F64, U32, Const::number(-12.75), Const::Int32(0)),
        (
            F64,
            U64,
            Const::number(18_446_744_073_709_551_616.0),
            Const::Int64(u64::MAX as i64),
        ),
        // 19..=22: * -> U1
        (I32, U1, i32_c(-2), Const::Bool(true)),
        (I64, U1, Const::Int64(1i64 << 40), Const::Bool(true)),
        (U32, U1, Const::Int32(0), Const::Bool(false)),
        (U64, U1, Const::Int64(i64::MIN), Const::Bool(true)),
        // 23..=27: I32 -> I64/I16/U16/I8/U8
        (I32, I64, i32_c(-9), Const::Int64(-9)),
        (I32, I16, Const::Int32(0x0001_8001), i32_c(-32767)),
        (I32, U16, i32_c(-1), Const::Int32(65535)),
        (I32, I8, Const::Int32(0x180), i32_c(-128)),
        (I32, U8, i32_c(-2), Const::Int32(254)),
        // 28: I64 -> I32
        (
            I64,
            I32,
            Const::Int64(0x1234_5678_9abc_def0),
            Const::Int32(0x9abc_def0),
        ),
        // 29..=33: U32 -> I64/I16/U16/I8/U8
        (
            U32,
            I64,
            Const::Int32(u32::MAX),
            Const::Int64(4_294_967_295),
        ),
        (U32, I16, Const::Int32(0x0001_fffe), i32_c(-2)),
        (U32, U16, Const::Int32(0x0001_fffe), Const::Int32(0xfffe)),
        (U32, I8, Const::Int32(0x00ff), i32_c(-1)),
        (U32, U8, Const::Int32(0xffff_ff80), Const::Int32(0x80)),
        // 34..=35: U64 -> I32/U32
        (U64, I32, Const::Int64(-1), i32_c(-1)),
        (U64, U32, Const::Int64(0x1_0000_002a), Const::Int32(0x2a)),
        // Identity casts
        (U1, U1, Const::Bool(true), Const::Bool(true)),
        (I32, I32, i32_c(123), i32_c(123)),
        (U64, U64, Const::UInt64(u64::MAX), Const::Int64(-1)),
        (
            F64,
            F64,
            Const::Number(0xfff8_0000_0000_0007),
            Const::Number(CANONICAL_NAN_BITS),
        ),
    ];
    assert!(cases.len() >= 35);

    for pass in [&Peephole as &dyn FuncPass, &Sccp as &dyn FuncPass] {
        let mut sb = StaticIrBuilder::new();
        let (fid, entry, _) = sb.new_static_func("casts", vec![], Ty::Static(StaticTy::Void));
        let mut insts = Vec::with_capacity(cases.len());

        for &(from, to, ref input, ref want) in &cases {
            let src = sb.emit_const(entry, input.clone(), Ty::Static(from.to_static_ty()));
            let (iid, _) = sb.emit_val(
                entry,
                Op::StaticCast { from, to, src },
                Ty::Static(to.to_static_ty()),
            );
            insts.push((iid, from, to, want.clone()));
        }
        sb.emit_void(entry, Op::Return { value: None });
        sb.assert_verified("pre-cast-fold");

        assert!(pass.run(&mut sb.module, fid));
        sb.assert_verified("post-cast-fold");

        for (iid, from, to, want) in insts {
            assert_eq!(
                loaded_const(&sb.module, iid),
                Some(want),
                "StaticCast({from} -> {to}) mismatch"
            );
        }
    }
}

/// Multi-block `optimize_module` test on `Dialect::StaticArkTS`:
/// - `EtsNullValue` -> `EtsIsNullValue` -> `StaticCompare(Eq, I32, u1, 0)` -> `CondBranch`
///   (matching `static_lift`'s `ets.isnullvalue; jeqz` lowering!) folds the dead branch;
/// - Diamond `Phi` propagates `I64` constant into a natural loop with a loop-invariant
///   constant phi and signed `-0.0f32` vs `+0.0f32` loop phi (which meets to `Bottom`);
/// - Full `optimize_module` (`Peephole` + `Sccp` + `Adce` + `CfgSimplify` + `CopyProp`)
///   simplifies the CFG and passes `verify_module`.
#[test]
fn optimize_module_folds_static_branches_phis_loops_and_preserves_f32_signed_zero_meet() {
    let mut sb = StaticIrBuilder::new();
    let (fid, entry, params) = sb.new_static_func(
        "loop_and_diamond",
        vec![Ty::Static(StaticTy::I32)],
        Ty::Static(StaticTy::I64),
    );
    let p_n = params[0];

    let live_arm = sb.create_block(fid);
    let dead_arm = sb.create_block(fid);
    let join_bb = sb.create_block(fid);
    let loop_hdr = sb.create_block(fid);
    let loop_body = sb.create_block(fid);
    let exit_bb = sb.create_block(fid);

    sb.add_pred(live_arm, entry, EdgeKind::Normal);
    sb.add_pred(dead_arm, entry, EdgeKind::Normal);
    sb.add_pred(join_bb, live_arm, EdgeKind::Normal);
    sb.add_pred(join_bb, dead_arm, EdgeKind::Normal);
    sb.add_pred(loop_hdr, join_bb, EdgeKind::Normal);
    sb.add_pred(loop_hdr, loop_body, EdgeKind::Normal);
    sb.add_pred(loop_body, loop_hdr, EdgeKind::Normal);
    sb.add_pred(exit_bb, loop_hdr, EdgeKind::Normal);

    // entry: `ets.ldnullvalue; ets.isnullvalue; jeqz dead_arm` (takes false_dest = live_arm!)
    let (_, v_undef) = sb.emit_val(entry, Op::EtsNullValue, Ty::Any);
    let (_, is_undef) = sb.emit_val(
        entry,
        Op::EtsIsNullValue { val: v_undef },
        Ty::Static(StaticTy::U1),
    );
    let v_zero = sb.emit_const(entry, Const::Int32(0), Ty::Static(StaticTy::I32));
    let (_, jeqz_cond) = sb.emit_val(
        entry,
        Op::StaticCompare {
            op: StaticCmpOp::Eq,
            ty: StaticCmpTy::I32,
            lhs: is_undef,
            rhs: v_zero,
        },
        Ty::Static(StaticTy::U1),
    );
    sb.emit_void(
        entry,
        Op::CondBranch {
            cond: jeqz_cond,
            true_dest: dead_arm,
            false_dest: live_arm,
        },
    );

    // live_arm: 21i64
    let v_live_c = sb.emit_const(live_arm, Const::Int64(21), Ty::Static(StaticTy::I64));
    sb.emit_void(live_arm, Op::Branch { dest: join_bb });

    // dead_arm: 999i64
    let v_dead_c = sb.emit_const(dead_arm, Const::Int64(999), Ty::Static(StaticTy::I64));
    sb.emit_void(dead_arm, Op::Branch { dest: join_bb });

    // join_bb: phi(live=21, dead=999) * 2 = 42i64; plus +0.0f32 seed for loop
    let (_, v_join) = sb.emit_val(
        join_bb,
        Op::Phi {
            entries: vec![
                (
                    Edge {
                        from: live_arm,
                        kind: EdgeKind::Normal,
                    },
                    v_live_c,
                ),
                (
                    Edge {
                        from: dead_arm,
                        kind: EdgeKind::Normal,
                    },
                    v_dead_c,
                ),
            ],
        },
        Ty::Static(StaticTy::I64),
    );
    let v_two64 = sb.emit_const(join_bb, Const::Int64(2), Ty::Static(StaticTy::I64));
    let (_, v_42) = sb.emit_val(
        join_bb,
        Op::StaticBinary {
            op: StaticBinOp::Mul,
            ty: StaticScalarTy::I64,
            lhs: v_join,
            rhs: v_two64,
        },
        Ty::Static(StaticTy::I64),
    );
    let v_p0_f32 = sb.emit_const(join_bb, Const::float32(0.0), Ty::Static(StaticTy::F32));
    sb.emit_void(join_bb, Op::Branch { dest: loop_hdr });

    // loop_hdr:
    // - `inv_phi` joins `v_42` from `join_bb` and `v_42_back` (`42`) from `loop_body` -> folds to `42i64`!
    // - `zero_phi` joins `+0.0f32` and `-0.0f32` -> MUST stay `Phi` (`Bottom`), never collapsed to `+0.0f32`!
    // - `idx_phi` counts down from `p_n`
    let (i_inv_phi, v_inv_phi) = sb.emit_val(
        loop_hdr,
        Op::Phi { entries: vec![] },
        Ty::Static(StaticTy::I64),
    );
    let (i_zero_phi, v_zero_phi) = sb.emit_val(
        loop_hdr,
        Op::Phi { entries: vec![] },
        Ty::Static(StaticTy::F32),
    );
    let (i_idx_phi, v_idx_phi) = sb.emit_val(
        loop_hdr,
        Op::Phi { entries: vec![] },
        Ty::Static(StaticTy::I32),
    );
    let v_zero_hdr = sb.emit_const(loop_hdr, Const::Int32(0), Ty::Static(StaticTy::I32));
    let (_, loop_cmp) = sb.emit_val(
        loop_hdr,
        Op::StaticCompare {
            op: StaticCmpOp::Gt,
            ty: StaticCmpTy::I32,
            lhs: v_idx_phi,
            rhs: v_zero_hdr,
        },
        Ty::Static(StaticTy::U1),
    );
    sb.emit_void(
        loop_hdr,
        Op::CondBranch {
            cond: loop_cmp,
            true_dest: loop_body,
            false_dest: exit_bb,
        },
    );

    // loop_body: idx - 1, -0.0f32, inv_phi + 0
    let v_one32 = sb.emit_const(loop_body, Const::Int32(1), Ty::Static(StaticTy::I32));
    let (_, v_next_idx) = sb.emit_val(
        loop_body,
        Op::StaticBinary {
            op: StaticBinOp::Sub,
            ty: StaticScalarTy::I32,
            lhs: v_idx_phi,
            rhs: v_one32,
        },
        Ty::Static(StaticTy::I32),
    );
    let v_n0_f32 = sb.emit_const(loop_body, Const::float32(-0.0), Ty::Static(StaticTy::F32));
    let v_zero64 = sb.emit_const(loop_body, Const::Int64(0), Ty::Static(StaticTy::I64));
    let (_, v_inv_back) = sb.emit_val(
        loop_body,
        Op::StaticBinary {
            op: StaticBinOp::Add,
            ty: StaticScalarTy::I64,
            lhs: v_inv_phi,
            rhs: v_zero64,
        },
        Ty::Static(StaticTy::I64),
    );
    sb.emit_void(loop_body, Op::Branch { dest: loop_hdr });

    // Patch loop_hdr phis
    let e_join = Edge {
        from: join_bb,
        kind: EdgeKind::Normal,
    };
    let e_latch = Edge {
        from: loop_body,
        kind: EdgeKind::Normal,
    };
    if let Op::Phi { entries } = &mut sb.module.insts[i_inv_phi.index()].op {
        *entries = vec![(e_join, v_42), (e_latch, v_inv_back)];
    }
    if let Op::Phi { entries } = &mut sb.module.insts[i_zero_phi.index()].op {
        *entries = vec![(e_join, v_p0_f32), (e_latch, v_n0_f32)];
    }
    if let Op::Phi { entries } = &mut sb.module.insts[i_idx_phi.index()].op {
        *entries = vec![(e_join, p_n), (e_latch, v_next_idx)];
    }

    // exit_bb: combine inv_phi (42) + f32toi64(1.0f32 / zero_phi) so zero_phi stays live!
    let v_one_f32 = sb.emit_const(exit_bb, Const::float32(1.0), Ty::Static(StaticTy::F32));
    let (i_recip, v_recip) = sb.emit_val(
        exit_bb,
        Op::StaticBinary {
            op: StaticBinOp::Div,
            ty: StaticScalarTy::F32,
            lhs: v_one_f32,
            rhs: v_zero_phi,
        },
        Ty::Static(StaticTy::F32),
    );
    let (_, v_recip_i64) = sb.emit_val(
        exit_bb,
        Op::StaticCast {
            from: StaticScalarTy::F32,
            to: StaticScalarTy::I64,
            src: v_recip,
        },
        Ty::Static(StaticTy::I64),
    );
    let (_, v_ans) = sb.emit_val(
        exit_bb,
        Op::StaticBinary {
            op: StaticBinOp::BitXor,
            ty: StaticScalarTy::I64,
            lhs: v_inv_phi,
            rhs: v_recip_i64,
        },
        Ty::Static(StaticTy::I64),
    );
    sb.emit_void(exit_bb, Op::Return { value: Some(v_ans) });
    sb.assert_verified("pre-optimize-loop");

    assert!(optimize_module(&mut sb.module));
    sb.assert_verified("post-optimize-loop");

    // `dead_arm` was pruned, `inv_phi` folded to `Const::Int64(42)`, and `1.0f32 / zero_phi`
    // did NOT fold because `+0.0f32` and `-0.0f32` met to `Bottom`!
    assert!(!sb.module.functions[fid.index()].blocks.contains(&dead_arm));
    assert_eq!(loaded_const(&sb.module, i_inv_phi), Some(Const::Int64(42)));
    assert!(
        matches!(sb.module.insts[i_recip.index()].op, Op::StaticBinary { .. }),
        "phi(+0.0f32, -0.0f32) must meet to Bottom and keep 1.0f32 / zero_phi dynamic"
    );
}

/// Verifies `TryRegion` + `EdgeKind::Exceptional` interaction on static integer division:
/// 1) When `Sccp` proves a guarded divisor `d` is a non-zero constant (`7`),
///    `Op::StaticBinary(Div, I32, x, d)` refines to `Effects::PURE`, pruning the
///    dead `EdgeKind::Exceptional` edge and dead catch handler block!
/// 2) When `Sccp` proves a divisor `d` is `0`, `Op::StaticBinary(Div, I32, 10, d)`
///    is NOT folded, is NOT swept by `Adce` even when its result is unused, and
///    its `EdgeKind::Exceptional` edge + catch handler survive intact!
#[test]
fn static_div_try_region_prunes_proven_nonzero_handler_and_preserves_zero_divisor_handler() {
    let mut sb = StaticIrBuilder::new();
    let err_ty = Ty::Static(StaticTy::Reference(sb.err_cls));

    // ── Function 1: divisor proven non-zero (7) across a branch/phi -> handler pruned!
    let (f_safe, e_safe, params_safe) = sb.new_static_func(
        "div_proven_nonzero",
        vec![Ty::Static(StaticTy::I32)],
        Ty::Static(StaticTy::I32),
    );
    let x_param = params_safe[0];
    let arm_t = sb.create_block(f_safe);
    let arm_f = sb.create_block(f_safe);
    let try_bb = sb.create_block(f_safe);
    let catch_bb = sb.create_block(f_safe);
    let exit_bb = sb.create_block(f_safe);

    sb.add_pred(arm_t, e_safe, EdgeKind::Normal);
    sb.add_pred(arm_f, e_safe, EdgeKind::Normal);
    sb.add_pred(try_bb, arm_t, EdgeKind::Normal);
    sb.add_pred(try_bb, arm_f, EdgeKind::Normal);
    sb.add_pred(catch_bb, try_bb, EdgeKind::Exceptional);
    sb.add_pred(exit_bb, try_bb, EdgeKind::Normal);
    sb.add_pred(exit_bb, catch_bb, EdgeKind::Normal);

    let c_cond = sb.emit_const(e_safe, Const::Bool(true), Ty::Static(StaticTy::U1));
    sb.emit_void(
        e_safe,
        Op::CondBranch {
            cond: c_cond,
            true_dest: arm_t,
            false_dest: arm_f,
        },
    );
    let v_seven = sb.emit_const(arm_t, Const::Int32(7), Ty::Static(StaticTy::I32));
    sb.emit_void(arm_t, Op::Branch { dest: try_bb });
    let v_zero_dead = sb.emit_const(arm_f, Const::Int32(0), Ty::Static(StaticTy::I32));
    sb.emit_void(arm_f, Op::Branch { dest: try_bb });

    let (_, d_phi) = sb.emit_val(
        try_bb,
        Op::Phi {
            entries: vec![
                (
                    Edge {
                        from: arm_t,
                        kind: EdgeKind::Normal,
                    },
                    v_seven,
                ),
                (
                    Edge {
                        from: arm_f,
                        kind: EdgeKind::Normal,
                    },
                    v_zero_dead,
                ),
            ],
        },
        Ty::Static(StaticTy::I32),
    );
    let (_, q_val) = sb.emit_val(
        try_bb,
        Op::StaticBinary {
            op: StaticBinOp::Div,
            ty: StaticScalarTy::I32,
            lhs: x_param,
            rhs: d_phi,
        },
        Ty::Static(StaticTy::I32),
    );
    sb.emit_void(try_bb, Op::Branch { dest: exit_bb });

    let exc_safe = ValueId::new(sb.module.values.len() as u32);
    sb.module.values.push(Value {
        def: ValueDef::ExceptionParam(catch_bb),
        ty: err_ty.clone(),
    });
    sb.module.functions[f_safe.index()]
        .try_regions
        .push(TryRegion {
            protected: vec![try_bb],
            catches: vec![Catch {
                handler: catch_bb,
                exception: exc_safe,
                type_class: Some(sb.err_cls),
            }],
        });
    let v_fallback = sb.emit_const(
        catch_bb,
        Const::Int32((-1i32) as u32),
        Ty::Static(StaticTy::I32),
    );
    sb.emit_void(catch_bb, Op::Branch { dest: exit_bb });

    let (_, res_phi) = sb.emit_val(
        exit_bb,
        Op::Phi {
            entries: vec![
                (
                    Edge {
                        from: try_bb,
                        kind: EdgeKind::Normal,
                    },
                    q_val,
                ),
                (
                    Edge {
                        from: catch_bb,
                        kind: EdgeKind::Normal,
                    },
                    v_fallback,
                ),
            ],
        },
        Ty::Static(StaticTy::I32),
    );
    sb.emit_void(
        exit_bb,
        Op::Return {
            value: Some(res_phi),
        },
    );

    // ── Function 2: dead-result `10 / 0` inside TryRegion -> div & catch handler MUST survive!
    let (f_trap, e_trap, _) =
        sb.new_static_func("div_by_zero_traps", vec![], Ty::Static(StaticTy::I32));
    let try_trap = sb.create_block(f_trap);
    let catch_trap = sb.create_block(f_trap);
    let exit_trap = sb.create_block(f_trap);

    sb.add_pred(try_trap, e_trap, EdgeKind::Normal);
    sb.add_pred(catch_trap, try_trap, EdgeKind::Exceptional);
    sb.add_pred(exit_trap, try_trap, EdgeKind::Normal);
    sb.add_pred(exit_trap, catch_trap, EdgeKind::Normal);

    sb.emit_void(e_trap, Op::Branch { dest: try_trap });
    let v_ten = sb.emit_const(try_trap, Const::Int32(10), Ty::Static(StaticTy::I32));
    let v_z = sb.emit_const(try_trap, Const::Int32(0), Ty::Static(StaticTy::I32));
    let (i_trap_div, _unused_q) = sb.emit_val(
        try_trap,
        Op::StaticBinary {
            op: StaticBinOp::Div,
            ty: StaticScalarTy::I32,
            lhs: v_ten,
            rhs: v_z,
        },
        Ty::Static(StaticTy::I32),
    );
    let v_ok = sb.emit_const(try_trap, Const::Int32(1), Ty::Static(StaticTy::I32));
    sb.emit_void(try_trap, Op::Branch { dest: exit_trap });

    let exc_trap = ValueId::new(sb.module.values.len() as u32);
    sb.module.values.push(Value {
        def: ValueDef::ExceptionParam(catch_trap),
        ty: err_ty,
    });
    sb.module.functions[f_trap.index()]
        .try_regions
        .push(TryRegion {
            protected: vec![try_trap],
            catches: vec![Catch {
                handler: catch_trap,
                exception: exc_trap,
                type_class: Some(sb.err_cls),
            }],
        });
    let v_caught = sb.emit_const(catch_trap, Const::Int32(99), Ty::Static(StaticTy::I32));
    sb.emit_void(catch_trap, Op::Branch { dest: exit_trap });

    let (_, trap_res_phi) = sb.emit_val(
        exit_trap,
        Op::Phi {
            entries: vec![
                (
                    Edge {
                        from: try_trap,
                        kind: EdgeKind::Normal,
                    },
                    v_ok,
                ),
                (
                    Edge {
                        from: catch_trap,
                        kind: EdgeKind::Normal,
                    },
                    v_caught,
                ),
            ],
        },
        Ty::Static(StaticTy::I32),
    );
    sb.emit_void(
        exit_trap,
        Op::Return {
            value: Some(trap_res_phi),
        },
    );

    sb.assert_verified("pre-optimize-try");
    assert!(optimize_func(&mut sb.module, f_safe));
    let _ = optimize_func(&mut sb.module, f_trap);
    sb.assert_verified("post-optimize-try");

    // In `f_safe`, `catch_bb` was pruned as dead after `d_phi` folded to `7`!
    assert!(
        !sb.module.functions[f_safe.index()]
            .blocks
            .contains(&catch_bb),
        "catch handler of proven non-zero division must be pruned"
    );

    // In `f_trap`, `10 / 0` AND `catch_trap` MUST survive!
    assert!(
        sb.module.functions[f_trap.index()]
            .blocks
            .contains(&catch_trap),
        "catch handler of 10 / 0 must survive"
    );
    let trap_div_alive = sb.module.functions[f_trap.index()]
        .blocks
        .iter()
        .any(|&bb| sb.module.blocks[bb.index()].insts.contains(&i_trap_div));
    assert!(trap_div_alive, "dead-result 10 / 0 must survive Adce");
    assert!(matches!(
        sb.module.insts[i_trap_div.index()].op,
        Op::StaticBinary {
            op: StaticBinOp::Div,
            ..
        }
    ));
}

/// Verifies `inline_module` soundness on `Dialect::StaticArkTS` functions:
/// - `Op::CallStatic` records clean `SkipReason`s (`CalleeKind`, `SelfRecursive`,
///   `CalleeNoBody`) without splicing across static frames;
/// - `any.call*` (`Op::Call`) inside a `Dialect::StaticArkTS` caller is skipped cleanly;
/// - `module.consts` is not polluted with an unused `Const::Undefined`;
/// - `verify_module` passes with `0` errors.
#[test]
fn inline_module_handles_static_arkts_calls_cleanly_without_const_pollution() {
    let mut sb = StaticIrBuilder::new();
    let ext_fn = sb.new_external_static_func(
        "ext_helper",
        vec![Ty::Static(StaticTy::I32)],
        Ty::Static(StaticTy::I32),
    );
    let (helper_fn, helper_entry, helper_params) = sb.new_static_func(
        "helper",
        vec![Ty::Static(StaticTy::I32)],
        Ty::Static(StaticTy::I32),
    );
    sb.emit_void(
        helper_entry,
        Op::Return {
            value: Some(helper_params[0]),
        },
    );

    let (caller_fn, caller_entry, caller_params) = sb.new_static_func(
        "caller",
        vec![Ty::Static(StaticTy::I32), Ty::Any],
        Ty::Static(StaticTy::I32),
    );
    let x = caller_params[0];
    let dyn_fn = caller_params[1];

    let (_, r1) = sb.emit_val(
        caller_entry,
        Op::CallStatic {
            callee: helper_fn,
            args: vec![x].into_boxed_slice(),
        },
        Ty::Static(StaticTy::I32),
    );
    let (_, r2) = sb.emit_val(
        caller_entry,
        Op::CallStatic {
            callee: ext_fn,
            args: vec![r1].into_boxed_slice(),
        },
        Ty::Static(StaticTy::I32),
    );
    let (_, r3) = sb.emit_val(
        caller_entry,
        Op::CallStatic {
            callee: caller_fn,
            args: vec![r2, dyn_fn].into_boxed_slice(),
        },
        Ty::Static(StaticTy::I32),
    );
    let _ = sb.emit_val(
        caller_entry,
        Op::Call {
            callee: dyn_fn,
            this: None,
            args: vec![],
            kind: CallKind::Dynamic,
        },
        Ty::Any,
    );
    sb.emit_void(caller_entry, Op::Return { value: Some(r3) });

    sb.assert_verified("pre-inline-static");
    let consts_before = sb.module.consts.len();

    let rep = inline_module(&mut sb.module, &InlinePolicy::default());
    assert_eq!(rep.sites_inlined, 0);
    assert_eq!(rep.skips.get(&SkipReason::CalleeKind), Some(&1));
    assert_eq!(rep.skips.get(&SkipReason::CalleeNoBody), Some(&1));
    assert_eq!(rep.skips.get(&SkipReason::SelfRecursive), Some(&1));
    assert_eq!(rep.skips.get(&SkipReason::UnresolvedCallee), Some(&1));
    assert_eq!(
        sb.module.consts.len(),
        consts_before,
        "inline_module must not intern unused Const::Undefined when zero sites inline"
    );
    sb.assert_verified("post-inline-static");
}

/// Pins Wegman–Zadeck lattice monotonicity for `StaticCompare(Ref)` and
/// `EtsIsNullValue`:
/// - When a multi-arm `Phi` resolves to `Const::Null` on all reachable arms,
///   `NewObject == phi_null` folds to `false` and `EtsIsNullValue(phi_null)`
///   folds to `false`.
/// - When a second reachable arm lowers the `Phi` from `Constant(Null)` to
///   `Bottom` (an unknown parameter that could equal `ets.nullvalue` or an
///   aliased reference at runtime), both `StaticCompare(Ref)` and
///   `EtsIsNullValue` drop monotonically to `Bottom` and remain unfolded!
#[test]
fn sccp_ref_compare_and_ets_isnullvalue_stay_monotone_across_phi_lowering() {
    let mut sb = StaticIrBuilder::new();
    let box_ty = Ty::Static(StaticTy::Reference(sb.box_cls));
    let (fid, entry, params) = sb.new_static_func(
        "phi_monotone",
        vec![Ty::Static(StaticTy::U1), box_ty.clone(), Ty::Any],
        Ty::Static(StaticTy::U1),
    );
    let p_cond = params[0];
    let p_ref = params[1];
    let p_any = params[2];

    let arm_a = sb.create_block(fid);
    let arm_b = sb.create_block(fid);
    let join = sb.create_block(fid);

    sb.add_pred(arm_a, entry, EdgeKind::Normal);
    sb.add_pred(arm_b, entry, EdgeKind::Normal);
    sb.add_pred(join, arm_a, EdgeKind::Normal);
    sb.add_pred(join, arm_b, EdgeKind::Normal);

    sb.emit_void(
        entry,
        Op::CondBranch {
            cond: p_cond,
            true_dest: arm_a,
            false_dest: arm_b,
        },
    );

    let v_null_a = sb.emit_const(arm_a, Const::Null, box_ty.clone());
    sb.emit_void(arm_a, Op::Branch { dest: join });

    let v_null_b = sb.emit_const(arm_b, Const::Null, box_ty.clone());
    sb.emit_void(arm_b, Op::Branch { dest: join });

    let e_a = Edge {
        from: arm_a,
        kind: EdgeKind::Normal,
    };
    let e_b = Edge {
        from: arm_b,
        kind: EdgeKind::Normal,
    };
    let (_, phi_both_null) = sb.emit_val(
        join,
        Op::Phi {
            entries: vec![(e_a, v_null_a), (e_b, v_null_b)],
        },
        box_ty.clone(),
    );
    let (_, phi_mixed_ref) = sb.emit_val(
        join,
        Op::Phi {
            entries: vec![(e_a, v_null_a), (e_b, p_ref)],
        },
        box_ty.clone(),
    );
    let (_, phi_mixed_any) = sb.emit_val(
        join,
        Op::Phi {
            entries: vec![(e_a, v_null_a), (e_b, p_any)],
        },
        Ty::Any,
    );

    let (_, v_obj) = sb.emit_val(join, Op::NewObject { class: sb.box_cls }, box_ty);
    let (i_cmp_const, _) = sb.emit_val(
        join,
        Op::StaticCompare {
            op: StaticCmpOp::Eq,
            ty: StaticCmpTy::Ref,
            lhs: v_obj,
            rhs: phi_both_null,
        },
        Ty::Static(StaticTy::U1),
    );
    let (i_isnull_const, _) = sb.emit_val(
        join,
        Op::EtsIsNullValue { val: phi_both_null },
        Ty::Static(StaticTy::U1),
    );
    let (i_cmp_mixed, _) = sb.emit_val(
        join,
        Op::StaticCompare {
            op: StaticCmpOp::Eq,
            ty: StaticCmpTy::Ref,
            lhs: v_obj,
            rhs: phi_mixed_ref,
        },
        Ty::Static(StaticTy::U1),
    );
    let (i_isnull_mixed, v_ret) = sb.emit_val(
        join,
        Op::EtsIsNullValue { val: phi_mixed_any },
        Ty::Static(StaticTy::U1),
    );
    sb.emit_void(join, Op::Return { value: Some(v_ret) });
    sb.assert_verified("pre-sccp-monotone");

    assert!(Sccp.run(&mut sb.module, fid));
    sb.assert_verified("post-sccp-monotone");

    assert_eq!(
        loaded_const(&sb.module, i_cmp_const),
        Some(Const::Bool(false))
    );
    assert_eq!(
        loaded_const(&sb.module, i_isnull_const),
        Some(Const::Bool(false))
    );
    assert!(
        matches!(
            sb.module.insts[i_cmp_mixed.index()].op,
            Op::StaticCompare { .. }
        ),
        "mixed Null/param Ref phi must lower StaticCompare to Bottom"
    );
    assert!(
        matches!(
            sb.module.insts[i_isnull_mixed.index()].op,
            Op::EtsIsNullValue { .. }
        ),
        "mixed Null/param Any phi must lower EtsIsNullValue to Bottom"
    );
}
