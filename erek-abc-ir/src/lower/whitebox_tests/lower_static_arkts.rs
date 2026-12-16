//! Hermetic L1 integration tests for `Dialect::StaticArkTS` (`0.0.0.6`–`0.1.0.7`)
//! width-typed SSA lowering, `lower_module_bodies`, container-preserving
//! `rewrite_file_owned`, and standalone `lower_module` (`#137`).

use crate::lower::lower_function;
use crate::lower::method_body::to_method_body;
use crate::lower::static_lower::lower_static_function;
use crate::{
    LowerError, LowerOptions, lift_file, lift_static_file, lower_module, lower_module_bodies,
    rewrite_file, rewrite_file_owned,
};
use erek_abc::isa::{Imm, Label, Reg, StaticBytecode as S, Version, encode_static};
use erek_abc::static_builder::{
    StaticAbcBuilder, StaticAnnotationElem, StaticAnnotationValue, StaticCatchDef, StaticFieldInit,
    StaticMethodDebugDef, StaticTryDef, StaticType, StaticTypedArray,
};
use erek_abc::{AccessFlags, Builder, FileType, MethodCode, Type, decode, encode};
use erek_ir::build::FuncBuilder;
use erek_ir::op::{
    CallKind, CmpOp, EtsAsyncKind, StaticBinOp, StaticCmpOp, StaticCmpTy, StaticElemTy,
    StaticScalarTy, StaticUnOp,
};
use erek_ir::verify::verify_module;
use erek_ir::{
    Catch, ClassData, ClassId, ClassRole, Const, Dialect, Edge, EdgeKind, FieldData, FieldId,
    FrameAbi, FuncId, FunctionData, FunctionKind, Modifiers, Module, Op, PhiInput, Signature,
    SourceLang, StaticTy, SwitchCase, SwitchData, TryRegion, Ty,
};

fn roundtrip_rewrite_and_verify(base_bytes: &[u8]) -> (erek_abc::File, Module) {
    let base_file = decode(base_bytes).expect("decode static base .abc");
    let lifted = lift_static_file(&base_file).expect("lift_static_file");
    let vr1 = verify_module(&lifted);
    assert!(
        vr1.is_ok(),
        "initial lifted module failed verify: {:?}",
        vr1.errors
    );

    let bodies = lower_module_bodies(&lifted, &base_file, LowerOptions::default())
        .expect("lower_module_bodies on static module");
    assert_eq!(bodies.len(), lifted.functions.len());
    for (fi, fd) in lifted.functions.iter().enumerate() {
        if fd.blocks.is_empty() {
            assert!(bodies[fi].is_none());
        } else {
            let b = bodies[fi].as_ref().expect("defined static function body");
            assert!(matches!(b.code, MethodCode::Static(_)));
        }
    }

    let rewritten = rewrite_file_owned(&lifted, base_file, LowerOptions::default())
        .expect("rewrite_file_owned");
    assert_eq!(rewritten.file_type, FileType::Static);
    let encoded = encode(&rewritten).expect("encode rewritten static .abc");
    let redecoded = decode(&encoded).expect("decode rewritten static .abc");
    let relifted = lift_static_file(&redecoded).expect("relift rewritten static .abc");
    let vr2 = verify_module(&relifted);
    assert!(
        vr2.is_ok(),
        "rewritten+relifted static module failed verify: {:?}",
        vr2.errors
    );
    (redecoded, relifted)
}

fn find_static_func(module: &Module, class_desc: &str, method_name: &str) -> FuncId {
    let cid = module
        .classes
        .iter()
        .enumerate()
        .find(|(_, c)| module.sym.as_str(c.descriptor) == Some(class_desc))
        .map(|(i, _)| ClassId::new(i as u32))
        .unwrap_or_else(|| panic!("missing class {class_desc}"));
    module
        .functions
        .iter()
        .enumerate()
        .find(|(_, f)| f.class_id == cid && module.sym.as_str(f.name) == Some(method_name))
        .map(|(i, _)| FuncId::new(i as u32))
        .unwrap_or_else(|| panic!("missing method {class_desc}::{method_name}"))
}

#[test]
fn dialect_routing_and_mismatch_error_matrix() {
    // Build minimal static .abc + lifted static module.
    let mut sb = StaticAbcBuilder::with_version(Version::new(0, 1, 0, 7));
    let scls = sb.add_class("Lcom/example/ETSGLOBAL;", AccessFlags::PUBLIC);
    let p_void = sb.add_proto(StaticType::Void, &[]);
    let sm = sb.add_method(
        scls,
        "main",
        p_void,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
    );
    sb.method_set_body(sm, 0, 0, &[S::ReturnVoid]).unwrap();
    let ext_cls = sb.add_external_class("Lcom/example/Ext;");
    let _ext_m = sb.add_external_method(
        ext_cls,
        "extFn",
        p_void,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
    );
    let static_bytes = sb.finalize().unwrap();
    let static_file = decode(&static_bytes).unwrap();
    let static_mod = lift_static_file(&static_file).unwrap();

    let main_fid = find_static_func(&static_mod, "Lcom/example/ETSGLOBAL;", "main");
    let ext_fid = find_static_func(&static_mod, "Lcom/example/Ext;", "extFn");

    // Empty bodyless static function returns `LowerError::EmptyFunction`.
    assert!(matches!(
        lower_static_function(&static_mod, ext_fid),
        Err(LowerError::EmptyFunction(fid)) if fid == ext_fid
    ));

    // Dynamic function lowerer rejects static function/module.
    assert!(matches!(
        lower_function(&static_mod, main_fid),
        Err(LowerError::UnsupportedInstruction { func, .. }) if func == main_fid
    ));

    // Build minimal dynamic .abc + lifted dynamic module.
    let mut db = Builder::new();
    db.set_api(12, "");
    let g = db.add_global_class();
    let dp = db.create_proto(Type::Void, &[]);
    let dbc = erek_abc::isa::encode(&[erek_abc::isa::Bytecode::Returnundefined])
        .unwrap()
        .code;
    db.class_add_method(
        g,
        "func_main_0",
        dp,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
        &dbc,
        0,
        3,
    );
    let dyn_file = decode(&db.finalize().unwrap()).unwrap();
    let dyn_mod = lift_file(&dyn_file).unwrap();
    let dyn_fid = FuncId::new(0);
    let dyn_layout = lower_function(&dyn_mod, dyn_fid).unwrap();

    // `lower_static_function` rejects dynamic module/function.
    assert!(matches!(
        lower_static_function(&dyn_mod, dyn_fid),
        Err(LowerError::UnsupportedInstruction { func, .. }) if func == dyn_fid
    ));
    assert!(matches!(
        to_method_body(&dyn_mod, dyn_fid, &dyn_layout, &static_file),
        Err(LowerError::UnsupportedInstruction { func, .. }) if func == dyn_fid
    ));

    // Version & container dialect mismatches fail cleanly with `UnsupportedInstruction`.
    assert!(matches!(
        lower_module(&static_mod, Version::new(12, 0, 6, 0)),
        Err(LowerError::UnsupportedInstruction { .. })
    ));
    assert!(matches!(
        lower_module(&static_mod, Version::new(0, 0, 0, 5)),
        Err(LowerError::UnsupportedInstruction { .. })
    ));
    assert!(matches!(
        lower_module(&dyn_mod, Version::new(0, 1, 0, 7)),
        Err(LowerError::UnsupportedInstruction { .. })
    ));
    assert!(matches!(
        rewrite_file_owned(&static_mod, dyn_file.clone(), LowerOptions::default()),
        Err(LowerError::UnsupportedInstruction { .. })
    ));
    assert!(matches!(
        lower_module_bodies(&static_mod, &dyn_file, LowerOptions::default()),
        Err(LowerError::UnsupportedInstruction { .. })
    ));
    assert!(matches!(
        rewrite_file_owned(&dyn_mod, static_file.clone(), LowerOptions::default()),
        Err(LowerError::UnsupportedInstruction { .. })
    ));
    assert!(matches!(
        lower_module_bodies(&dyn_mod, &static_file, LowerOptions::default()),
        Err(LowerError::UnsupportedInstruction { .. })
    ));

    // Mixed-dialect modules (StaticArkTS module with DynamicEcma fn, and vice versa).
    let mut mixed_static = static_mod.clone();
    mixed_static.functions[main_fid.index()].dialect = Dialect::DynamicEcma;
    assert!(matches!(
        lower_static_function(&mixed_static, main_fid),
        Err(LowerError::UnsupportedInstruction { func, .. }) if func == main_fid
    ));
    assert!(matches!(
        lower_module(&mixed_static, Version::new(0, 1, 0, 7)),
        Err(LowerError::UnsupportedInstruction { func, .. }) if func == main_fid
    ));
    assert!(matches!(
        rewrite_file(&mixed_static, &static_file, LowerOptions::default()),
        Err(LowerError::UnsupportedInstruction { func, .. }) if func == main_fid
    ));
    assert!(matches!(
        lower_module_bodies(&mixed_static, &static_file, LowerOptions::default()),
        Err(LowerError::UnsupportedInstruction { func, .. }) if func == main_fid
    ));

    let mut mixed_dyn = dyn_mod.clone();
    mixed_dyn.functions[0].dialect = Dialect::StaticArkTS;
    assert!(matches!(
        lower_module(&mixed_dyn, Version::new(12, 0, 6, 0)),
        Err(LowerError::UnsupportedInstruction { func, .. }) if func == FuncId::new(0)
    ));
    assert!(matches!(
        rewrite_file(&mixed_dyn, &dyn_file, LowerOptions::default()),
        Err(LowerError::UnsupportedInstruction { func, .. }) if func == FuncId::new(0)
    ));
}

#[test]
fn static_primitives_negative_f32_noncommutative_arith_comparisons_and_all_35_casts() {
    let mut m = Module::with_dialect(Dialect::StaticArkTS);
    let cls_sym = m.sym.intern("Lcom/example/Arith;");
    let mut cls = ClassData::new(cls_sym, cls_sym);
    cls.modifiers = Modifiers::PUBLIC;
    cls.source_lang = SourceLang::ArkTS;
    cls.role = ClassRole::Global;
    let cid = ClassId::new(0);
    m.classes.push(cls);

    // 1. Negative `f32` (`-1.0f32 = 0xbf80_0000`, `-0.0f32 = 0x8000_0000`) +
    //    high-bit `u32` (`0xffff_fff0`) + non-commutative `Sub`, `Div`, `UDiv`,
    //    `Rem`, `URem`, `Shl`, `Shr`, `Ashr`.
    let fn_arith_sym = m.sym.intern("nonCommutativeAndFloats");
    let param_tys = [
        Ty::Static(StaticTy::I32),
        Ty::Static(StaticTy::I32),
        Ty::Static(StaticTy::U32),
        Ty::Static(StaticTy::I64),
        Ty::Static(StaticTy::F32),
        Ty::Static(StaticTy::F64),
    ];
    let mut fb = FuncBuilder::in_class(
        &mut m,
        cid,
        fn_arith_sym,
        FunctionKind::Function,
        Dialect::StaticArkTS,
        FrameAbi::for_static_arkts(true),
        &param_tys,
    );
    let p_a = fb.param(0).unwrap();
    let p_b = fb.param(1).unwrap();
    let p_u = fb.param(2).unwrap();
    let p_l = fb.param(3).unwrap();
    let p_f32 = fb.param(4).unwrap();
    let p_f64 = fb.param(5).unwrap();

    // Non-commutative: `p_a - p_b` (`acc` MUST be `p_a`, `v` MUST be `p_b`!).
    let diff = fb.emit_val(
        Op::StaticBinary {
            op: StaticBinOp::Sub,
            ty: StaticScalarTy::I32,
            lhs: p_a,
            rhs: p_b,
        },
        Ty::Static(StaticTy::I32),
    );
    let quot = fb.emit_val(
        Op::StaticBinary {
            op: StaticBinOp::Div,
            ty: StaticScalarTy::I32,
            lhs: diff,
            rhs: p_b,
        },
        Ty::Static(StaticTy::I32),
    );
    let c_high_u32 = fb.const_val(Const::Int32(0xFFFF_FFF0));
    let uq = fb.emit_val(
        Op::StaticBinary {
            op: StaticBinOp::UDiv,
            ty: StaticScalarTy::U32,
            lhs: p_u,
            rhs: c_high_u32,
        },
        Ty::Static(StaticTy::U32),
    );
    let ur = fb.emit_val(
        Op::StaticBinary {
            op: StaticBinOp::URem,
            ty: StaticScalarTy::U32,
            lhs: uq,
            rhs: p_u,
        },
        Ty::Static(StaticTy::U32),
    );
    let c_sh = fb.const_i32(3);
    let shl = fb.emit_val(
        Op::StaticBinary {
            op: StaticBinOp::Shl,
            ty: StaticScalarTy::I32,
            lhs: quot,
            rhs: c_sh,
        },
        Ty::Static(StaticTy::I32),
    );
    let ashr = fb.emit_val(
        Op::StaticBinary {
            op: StaticBinOp::Ashr,
            ty: StaticScalarTy::I32,
            lhs: shl,
            rhs: p_b,
        },
        Ty::Static(StaticTy::I32),
    );
    let shr_u = fb.emit_val(
        Op::StaticBinary {
            op: StaticBinOp::Shr,
            ty: StaticScalarTy::U32,
            lhs: ur,
            rhs: c_sh,
        },
        Ty::Static(StaticTy::U32),
    );

    // Negative `f32` sign-extended bit patterns (`-1.0f32` and `-0.0f32`).
    let neg_one_f32 = fb.const_val(Const::float32(-1.0f32));
    let neg_zero_f32 = fb.const_val(Const::float32(-0.0f32));
    let fsum = fb.emit_val(
        Op::StaticBinary {
            op: StaticBinOp::Add,
            ty: StaticScalarTy::F32,
            lhs: p_f32,
            rhs: neg_one_f32,
        },
        Ty::Static(StaticTy::F32),
    );
    let fdiff = fb.emit_val(
        Op::StaticBinary {
            op: StaticBinOp::Sub,
            ty: StaticScalarTy::F32,
            lhs: fsum,
            rhs: neg_zero_f32,
        },
        Ty::Static(StaticTy::F32),
    );
    let fneg = fb.emit_val(
        Op::StaticUnary {
            op: StaticUnOp::FNeg,
            ty: StaticScalarTy::F32,
            src: fdiff,
        },
        Ty::Static(StaticTy::F32),
    );
    let f64_from_f32 = fb.emit_val(
        Op::StaticCast {
            from: StaticScalarTy::F32,
            to: StaticScalarTy::F64,
            src: fneg,
        },
        Ty::Static(StaticTy::F64),
    );
    let f64_sum = fb.emit_val(
        Op::StaticBinary {
            op: StaticBinOp::Add,
            ty: StaticScalarTy::F64,
            lhs: f64_from_f32,
            rhs: p_f64,
        },
        Ty::Static(StaticTy::F64),
    );
    let l_from_f64 = fb.emit_val(
        Op::StaticCast {
            from: StaticScalarTy::F64,
            to: StaticScalarTy::I64,
            src: f64_sum,
        },
        Ty::Static(StaticTy::I64),
    );
    let l_not = fb.emit_val(
        Op::StaticUnary {
            op: StaticUnOp::BitNot,
            ty: StaticScalarTy::I64,
            src: p_l,
        },
        Ty::Static(StaticTy::I64),
    );
    let l_merged = fb.emit_val(
        Op::StaticBinary {
            op: StaticBinOp::Add,
            ty: StaticScalarTy::I64,
            lhs: l_from_f64,
            rhs: l_not,
        },
        Ty::Static(StaticTy::I64),
    );
    let back_i32 = fb.emit_val(
        Op::StaticCast {
            from: StaticScalarTy::I64,
            to: StaticScalarTy::I32,
            src: l_merged,
        },
        Ty::Static(StaticTy::I32),
    );
    let u_as_i32 = fb.emit_val(
        Op::StaticCast {
            from: StaticScalarTy::U32,
            to: StaticScalarTy::I32,
            src: shr_u,
        },
        Ty::Static(StaticTy::I32),
    );
    let out1 = fb.emit_val(
        Op::StaticBinary {
            op: StaticBinOp::Add,
            ty: StaticScalarTy::I32,
            lhs: ashr,
            rhs: back_i32,
        },
        Ty::Static(StaticTy::I32),
    );
    let out2 = fb.emit_val(
        Op::StaticBinary {
            op: StaticBinOp::BitXor,
            ty: StaticScalarTy::I32,
            lhs: out1,
            rhs: u_as_i32,
        },
        Ty::Static(StaticTy::I32),
    );
    fb.ret(Some(out2));
    let arith_fid = fb.finish();
    m.functions[arith_fid.index()].modifiers = Modifiers::PUBLIC | Modifiers::STATIC;
    m.functions[arith_fid.index()].sig = Some(Signature {
        return_ty: Some(Ty::Static(StaticTy::I32)),
        param_tys: param_tys.to_vec(),
    });

    // Verify operand order on `p_a - p_b`: `p_a` is param 0 (`num_vregs + 0`),
    // `p_b` is param 1 (`num_vregs + 1`). `Lda(p_a)` MUST precede `Sub2(p_b)`!
    let arith_layout = lower_static_function(&m, arith_fid).expect("lower arith_fid");
    assert_eq!(arith_layout.num_args, 6);
    assert!(encode_static(&arith_layout.bytecodes).is_ok());
    let pa_reg = (arith_layout.num_vregs) as u16;
    let pb_reg = (arith_layout.num_vregs + 1) as u16;
    let sub_pos = arith_layout
        .bytecodes
        .iter()
        .position(|bc| matches!(bc, S::Sub2(Reg(r)) if *r == pb_reg))
        .expect("Sub2 must take rhs p_b in register operand");
    assert!(
        arith_layout.bytecodes[..sub_pos]
            .iter()
            .any(|bc| matches!(bc, S::Lda(Reg(r)) if *r == pa_reg)),
        "Lda(p_a) must load lhs into acc before Sub2(p_b): {:?}",
        arith_layout.bytecodes
    );

    // 2. All comparison domains (`I32`, `U32`, `I64`, `U64`, `F32`, `F64`, `Ref`),
    //    both fused into `CondBranch` (verifying `Fcmpg` for `Lt`/`Le`/`Eq`/`Ne`
    //    and `Fcmpl` for `Gt`/`Ge`) and standalone boolean materialization.
    let obj_sym = m.sym.intern("Lstd/core/Object;");
    let mut obj_cls = ClassData::new(obj_sym, obj_sym);
    obj_cls.modifiers = Modifiers::EXTERNAL;
    obj_cls.source_lang = SourceLang::ArkTS;
    let obj_cid = ClassId::new(m.classes.len() as u32);
    m.classes.push(obj_cls);

    let cmp_sym = m.sym.intern("allComparisons");
    let cmp_params = [
        Ty::Static(StaticTy::I32),
        Ty::Static(StaticTy::U32),
        Ty::Static(StaticTy::I64),
        Ty::Static(StaticTy::U64),
        Ty::Static(StaticTy::F32),
        Ty::Static(StaticTy::F64),
        Ty::Static(StaticTy::Reference(obj_cid)),
    ];
    let mut cb = FuncBuilder::in_class(
        &mut m,
        cid,
        cmp_sym,
        FunctionKind::Function,
        Dialect::StaticArkTS,
        FrameAbi::for_static_arkts(true),
        &cmp_params,
    );
    let ci = cb.param(0).unwrap();
    let cu = cb.param(1).unwrap();
    let cl = cb.param(2).unwrap();
    let cqu = cb.param(3).unwrap();
    let cf = cb.param(4).unwrap();
    let cd = cb.param(5).unwrap();
    let co = cb.param(6).unwrap();

    // Standalone comparisons producing `u1`.
    let b1 = cb.emit_val(
        Op::StaticCompare {
            op: StaticCmpOp::Lt,
            ty: StaticCmpTy::U32,
            lhs: cu,
            rhs: cu,
        },
        Ty::Static(StaticTy::U1),
    );
    let b2 = cb.emit_val(
        Op::StaticCompare {
            op: StaticCmpOp::Ge,
            ty: StaticCmpTy::I64,
            lhs: cl,
            rhs: cl,
        },
        Ty::Static(StaticTy::U1),
    );
    let b3 = cb.emit_val(
        Op::StaticCompare {
            op: StaticCmpOp::Gt,
            ty: StaticCmpTy::U64,
            lhs: cqu,
            rhs: cqu,
        },
        Ty::Static(StaticTy::U1),
    );
    let b4 = cb.emit_val(
        Op::StaticCompare {
            op: StaticCmpOp::Lt,
            ty: StaticCmpTy::F32,
            lhs: cf,
            rhs: cf,
        },
        Ty::Static(StaticTy::U1),
    );
    let b5 = cb.emit_val(
        Op::StaticCompare {
            op: StaticCmpOp::Gt,
            ty: StaticCmpTy::F64,
            lhs: cd,
            rhs: cd,
        },
        Ty::Static(StaticTy::U1),
    );
    let cnull = cb.const_null();
    let b6 = cb.emit_val(
        Op::StaticCompare {
            op: StaticCmpOp::Ne,
            ty: StaticCmpTy::Ref,
            lhs: co,
            rhs: cnull,
        },
        Ty::Static(StaticTy::U1),
    );

    // Fused `CondBranch` chain testing `I32 == 0`, `F32 < cf` (`Fcmpg`), and `F64 >= cd` (`FcmplWide`).
    let bb_f32 = cb.new_block();
    let bb_f64 = cb.new_block();
    let bb_done = cb.new_block();
    let z0 = cb.const_i32(0);
    let c_iz = cb.emit_val(
        Op::StaticCompare {
            op: StaticCmpOp::Eq,
            ty: StaticCmpTy::I32,
            lhs: ci,
            rhs: z0,
        },
        Ty::Static(StaticTy::U1),
    );
    cb.cond_branch(c_iz, bb_f32, bb_f64);

    cb.switch_to_block(bb_f32);
    let c_flt = cb.emit_val(
        Op::StaticCompare {
            op: StaticCmpOp::Lt,
            ty: StaticCmpTy::F32,
            lhs: cf,
            rhs: cf,
        },
        Ty::Static(StaticTy::U1),
    );
    cb.cond_branch(c_flt, bb_done, bb_f64);

    cb.switch_to_block(bb_f64);
    let c_dge = cb.emit_val(
        Op::StaticCompare {
            op: StaticCmpOp::Ge,
            ty: StaticCmpTy::F64,
            lhs: cd,
            rhs: cd,
        },
        Ty::Static(StaticTy::U1),
    );
    cb.cond_branch(c_dge, bb_done, bb_done);

    cb.switch_to_block(bb_done);
    let mut acc_u1 = b1;
    for bit in [b2, b3, b4, b5, b6] {
        acc_u1 = cb.emit_val(
            Op::StaticBinary {
                op: StaticBinOp::BitXor,
                ty: StaticScalarTy::U32,
                lhs: acc_u1,
                rhs: bit,
            },
            Ty::Static(StaticTy::U1),
        );
    }
    cb.ret(Some(acc_u1));
    let cmp_fid = cb.finish();
    m.functions[cmp_fid.index()].modifiers = Modifiers::PUBLIC | Modifiers::STATIC;
    m.functions[cmp_fid.index()].sig = Some(Signature {
        return_ty: Some(Ty::Static(StaticTy::U1)),
        param_tys: cmp_params.to_vec(),
    });

    let cmp_layout = lower_static_function(&m, cmp_fid).expect("lower cmp_fid");
    // `Lt` on `F32` MUST emit `Fcmpg` (+1 on NaN), and `Gt`/`Ge` on `F64` MUST emit `FcmplWide` (-1 on NaN)!
    assert!(
        cmp_layout
            .bytecodes
            .iter()
            .any(|bc| matches!(bc, S::Fcmpg(_))),
        "F32 Lt must use Fcmpg for IEEE-754 NaN parity"
    );
    assert!(
        cmp_layout
            .bytecodes
            .iter()
            .any(|bc| matches!(bc, S::FcmplWide(_))),
        "F64 Gt/Ge must use FcmplWide for IEEE-754 NaN parity"
    );

    // 3. All 35 hardware `StaticCast` pairs in a dedicated function.
    let casts_sym = m.sym.intern("all35Casts");
    let cast_params = [
        Ty::Static(StaticTy::I32),
        Ty::Static(StaticTy::U32),
        Ty::Static(StaticTy::I64),
        Ty::Static(StaticTy::U64),
        Ty::Static(StaticTy::F32),
        Ty::Static(StaticTy::F64),
    ];
    let mut kb = FuncBuilder::in_class(
        &mut m,
        cid,
        casts_sym,
        FunctionKind::Function,
        Dialect::StaticArkTS,
        FrameAbi::for_static_arkts(true),
        &cast_params,
    );
    let ki32 = kb.param(0).unwrap();
    let ku32 = kb.param(1).unwrap();
    let ki64 = kb.param(2).unwrap();
    let ku64 = kb.param(3).unwrap();
    let kf32 = kb.param(4).unwrap();
    let kf64 = kb.param(5).unwrap();

    let hw_casts: &[(StaticScalarTy, StaticScalarTy, erek_ir::ValueId)] = &[
        (StaticScalarTy::I32, StaticScalarTy::F32, ki32),
        (StaticScalarTy::U32, StaticScalarTy::F32, ku32),
        (StaticScalarTy::I64, StaticScalarTy::F32, ki64),
        (StaticScalarTy::U64, StaticScalarTy::F32, ku64),
        (StaticScalarTy::F32, StaticScalarTy::F64, kf32),
        (StaticScalarTy::F32, StaticScalarTy::I32, kf32),
        (StaticScalarTy::F32, StaticScalarTy::I64, kf32),
        (StaticScalarTy::F32, StaticScalarTy::U32, kf32),
        (StaticScalarTy::F32, StaticScalarTy::U64, kf32),
        (StaticScalarTy::F64, StaticScalarTy::F32, kf64),
        (StaticScalarTy::I32, StaticScalarTy::F64, ki32),
        (StaticScalarTy::U32, StaticScalarTy::F64, ku32),
        (StaticScalarTy::I64, StaticScalarTy::F64, ki64),
        (StaticScalarTy::U64, StaticScalarTy::F64, ku64),
        (StaticScalarTy::F64, StaticScalarTy::I32, kf64),
        (StaticScalarTy::F64, StaticScalarTy::I64, kf64),
        (StaticScalarTy::F64, StaticScalarTy::U32, kf64),
        (StaticScalarTy::F64, StaticScalarTy::U64, kf64),
        (StaticScalarTy::I32, StaticScalarTy::U1, ki32),
        (StaticScalarTy::I64, StaticScalarTy::U1, ki64),
        (StaticScalarTy::U32, StaticScalarTy::U1, ku32),
        (StaticScalarTy::U64, StaticScalarTy::U1, ku64),
        (StaticScalarTy::I32, StaticScalarTy::I64, ki32),
        (StaticScalarTy::I32, StaticScalarTy::I16, ki32),
        (StaticScalarTy::I32, StaticScalarTy::U16, ki32),
        (StaticScalarTy::I32, StaticScalarTy::I8, ki32),
        (StaticScalarTy::I32, StaticScalarTy::U8, ki32),
        (StaticScalarTy::I64, StaticScalarTy::I32, ki64),
        (StaticScalarTy::U32, StaticScalarTy::I64, ku32),
        (StaticScalarTy::U32, StaticScalarTy::I16, ku32),
        (StaticScalarTy::U32, StaticScalarTy::U16, ku32),
        (StaticScalarTy::U32, StaticScalarTy::I8, ku32),
        (StaticScalarTy::U32, StaticScalarTy::U8, ku32),
        (StaticScalarTy::U64, StaticScalarTy::I32, ku64),
        (StaticScalarTy::U64, StaticScalarTy::U32, ku64),
    ];
    assert_eq!(hw_casts.len(), 35);

    let mut sink_i32 = ki32;
    for &(from, to, src) in hw_casts {
        let casted = kb.emit_val(
            Op::StaticCast { from, to, src },
            Ty::Static(to.to_static_ty()),
        );
        let as_i32 = kb.emit_val(
            Op::StaticCast {
                from: to,
                to: StaticScalarTy::I32,
                src: casted,
            },
            Ty::Static(StaticTy::I32),
        );
        sink_i32 = kb.emit_val(
            Op::StaticBinary {
                op: StaticBinOp::Add,
                ty: StaticScalarTy::I32,
                lhs: sink_i32,
                rhs: as_i32,
            },
            Ty::Static(StaticTy::I32),
        );
    }
    kb.ret(Some(sink_i32));
    let cast_fid = kb.finish();
    m.functions[cast_fid.index()].modifiers = Modifiers::PUBLIC | Modifiers::STATIC;
    m.functions[cast_fid.index()].sig = Some(Signature {
        return_ty: Some(Ty::Static(StaticTy::I32)),
        param_tys: cast_params.to_vec(),
    });

    assert!(verify_module(&m).is_ok());

    let cast_layout = lower_static_function(&m, cast_fid).expect("lower all 35 casts");
    for expected_bc in [
        S::I32tof32,
        S::U32tof32,
        S::I64tof32,
        S::U64tof32,
        S::F32tof64,
        S::F32toi32,
        S::F32toi64,
        S::F32tou32,
        S::F32tou64,
        S::F64tof32,
        S::I32tof64,
        S::U32tof64,
        S::I64tof64,
        S::U64tof64,
        S::F64toi32,
        S::F64toi64,
        S::F64tou32,
        S::F64tou64,
        S::I32tou1,
        S::I64tou1,
        S::U32tou1,
        S::U64tou1,
        S::I32toi64,
        S::I32toi16,
        S::I32tou16,
        S::I32toi8,
        S::I32tou8,
        S::I64toi32,
        S::U32toi64,
        S::U32toi16,
        S::U32tou16,
        S::U32toi8,
        S::U32tou8,
        S::U64toi32,
        S::U64tou32,
    ] {
        assert!(
            cast_layout.bytecodes.contains(&expected_bc),
            "missing hardware cast {expected_bc:?}"
        );
    }

    // Full standalone `lower_module` -> `encode` -> `decode` -> `lift_static_file` -> `verify_module`,
    // and confirm `-1.0f32` (`0xbf80_0000`) & `-0.0f32` (`0x8000_0000`) bit patterns survived!
    let file = lower_module(&m, Version::new(0, 1, 0, 7)).expect("lower_module 0.1.0.7");
    let bytes = encode(&file).expect("encode static .abc");
    let (_, relifted) = roundtrip_rewrite_and_verify(&bytes);
    assert!(
        (0..relifted.consts.len()).any(|i| {
            relifted.consts.get(erek_ir::ConstId::new(i as u32))
                == Some(erek_ir::ConstView::Float32((-1.0f32).to_bits()))
        }),
        "relifted module must preserve exact -1.0f32 bits"
    );
    assert!(
        (0..relifted.consts.len()).any(|i| {
            relifted.consts.get(erek_ir::ConstId::new(i as u32))
                == Some(erek_ir::ConstView::Float32((-0.0f32).to_bits()))
        }),
        "relifted module must preserve exact -0.0f32 bits"
    );
}

#[test]
fn static_loops_swap_phis_across_all_banks_and_switch_multiway() {
    let mut m = Module::with_dialect(Dialect::StaticArkTS);
    let cls_sym = m.sym.intern("Lcom/example/Loops;");
    let mut cls = ClassData::new(cls_sym, cls_sym);
    cls.modifiers = Modifiers::PUBLIC;
    cls.source_lang = SourceLang::ArkTS;
    cls.role = ClassRole::Global;
    let cid = ClassId::new(0);
    m.classes.push(cls);

    let str_sym = m.sym.intern("Lstd/core/String;");
    let mut str_cls = ClassData::new(str_sym, str_sym);
    str_cls.modifiers = Modifiers::EXTERNAL;
    str_cls.source_lang = SourceLang::ArkTS;
    let str_cid = ClassId::new(1);
    m.classes.push(str_cls);

    let fn_sym = m.sym.intern("swapLoopAndSwitch");
    let params = [
        Ty::Static(StaticTy::I32),
        Ty::Static(StaticTy::I32),
        Ty::Static(StaticTy::I64),
        Ty::Static(StaticTy::I64),
        Ty::Static(StaticTy::Reference(str_cid)),
        Ty::Static(StaticTy::Reference(str_cid)),
    ];
    let mut b = FuncBuilder::in_class(
        &mut m,
        cid,
        fn_sym,
        FunctionKind::Function,
        Dialect::StaticArkTS,
        FrameAbi::for_static_arkts(true),
        &params,
    );
    let entry = b.entry_block();
    let header = b.new_block();
    let body = b.new_block();
    let sw_bb = b.new_block();
    let case0_bb = b.new_block();
    let case1_bb = b.new_block();
    let def_bb = b.new_block();
    let exit_bb = b.new_block();

    let p0 = b.param(0).unwrap();
    let p1 = b.param(1).unwrap();
    let l0 = b.param(2).unwrap();
    let l1 = b.param(3).unwrap();
    let s0 = b.param(4).unwrap();
    let s1 = b.param(5).unwrap();
    b.branch(header);

    b.switch_to_block(header);
    let c_one = b.const_i32(1);
    let c_zero = b.const_i32(0);
    let cond = b.emit_val(
        Op::StaticCompare {
            op: StaticCmpOp::Gt,
            ty: StaticCmpTy::I32,
            lhs: p0,
            rhs: c_zero,
        },
        Ty::Static(StaticTy::U1),
    );
    // Defer phi wiring until `body` values exist; emit placeholders via `emit_phi`.
    b.cond_branch(cond, body, sw_bb);

    // Insert 7 loop-carried Phis (3 swap pairs across `Bits32`, `Bits64`, `Obj` + counter).
    b.switch_to_block(body);
    b.branch(header);

    // Populate `header` phis and rewrite `header`/`body` cleanly:
    let mut m2 = Module::with_dialect(Dialect::StaticArkTS);
    let cls_sym2 = m2.sym.intern("Lcom/example/Loops;");
    let mut cls2 = ClassData::new(cls_sym2, cls_sym2);
    cls2.modifiers = Modifiers::PUBLIC;
    cls2.source_lang = SourceLang::ArkTS;
    cls2.role = ClassRole::Global;
    m2.classes.push(cls2);
    let str_sym2 = m2.sym.intern("Lstd/core/String;");
    let mut str_cls2 = ClassData::new(str_sym2, str_sym2);
    str_cls2.modifiers = Modifiers::EXTERNAL;
    str_cls2.source_lang = SourceLang::ArkTS;
    let str_cid2 = ClassId::new(1);
    m2.classes.push(str_cls2);

    let fn_sym2 = m2.sym.intern("swapLoopAndSwitch");
    let params2 = [
        Ty::Static(StaticTy::I32),
        Ty::Static(StaticTy::I32),
        Ty::Static(StaticTy::I64),
        Ty::Static(StaticTy::I64),
        Ty::Static(StaticTy::Reference(str_cid2)),
        Ty::Static(StaticTy::Reference(str_cid2)),
    ];
    let mut fb = FuncBuilder::in_class(
        &mut m2,
        ClassId::new(0),
        fn_sym2,
        FunctionKind::Function,
        Dialect::StaticArkTS,
        FrameAbi::for_static_arkts(true),
        &params2,
    );
    let _ = (
        entry, c_one, case0_bb, case1_bb, def_bb, exit_bb, s0, s1, l0, l1, p1,
    );
    let e_bb = fb.entry_block();
    let h_bb = fb.new_block();
    let b_bb = fb.new_block();
    let s_bb = fb.new_block();
    let c0_bb = fb.new_block();
    let c7_bb = fb.new_block();
    let d_bb = fb.new_block();
    let x_bb = fb.new_block();

    let a_in = fb.param(0).unwrap();
    let b_in = fb.param(1).unwrap();
    let la_in = fb.param(2).unwrap();
    let lb_in = fb.param(3).unwrap();
    let sa_in = fb.param(4).unwrap();
    let sb_in = fb.param(5).unwrap();
    fb.branch(h_bb);

    // Wire `b_bb -> h_bb` edge first so `h_bb` Phis see both predecessors!
    fb.switch_to_block(h_bb);
    let phi_n = fb.emit_phi(vec![(e_bb, a_in)], Ty::Static(StaticTy::I32));
    let phi_a = fb.emit_phi(vec![(e_bb, a_in)], Ty::Static(StaticTy::I32));
    let phi_b = fb.emit_phi(vec![(e_bb, b_in)], Ty::Static(StaticTy::I32));
    let phi_la = fb.emit_phi(vec![(e_bb, la_in)], Ty::Static(StaticTy::I64));
    let phi_lb = fb.emit_phi(vec![(e_bb, lb_in)], Ty::Static(StaticTy::I64));
    let phi_sa = fb.emit_phi(
        vec![(e_bb, sa_in)],
        Ty::Static(StaticTy::Reference(str_cid2)),
    );
    let phi_sb = fb.emit_phi(
        vec![(e_bb, sb_in)],
        Ty::Static(StaticTy::Reference(str_cid2)),
    );
    let z = fb.const_i32(0);
    let loop_c = fb.emit_val(
        Op::StaticCompare {
            op: StaticCmpOp::Gt,
            ty: StaticCmpTy::I32,
            lhs: phi_n,
            rhs: z,
        },
        Ty::Static(StaticTy::U1),
    );
    fb.cond_branch(loop_c, b_bb, s_bb);

    fb.switch_to_block(b_bb);
    let one = fb.const_i32(1);
    let next_n = fb.emit_val(
        Op::StaticBinary {
            op: StaticBinOp::Sub,
            ty: StaticScalarTy::I32,
            lhs: phi_n,
            rhs: one,
        },
        Ty::Static(StaticTy::I32),
    );
    fb.branch(h_bb);

    // Switch on `phi_a` with cases `0` and `7`, merging into `x_bb` via phi!
    fb.switch_to_block(s_bb);
    let k0 = fb.module_mut().consts.intern(Const::Int32(0));
    let k7 = fb.module_mut().consts.intern(Const::Int32(7));
    let _ = fb.emit_void(Op::Switch(Box::new(SwitchData {
        discriminant: phi_a,
        cases: vec![SwitchCase::new(k0, c0_bb), SwitchCase::new(k7, c7_bb)],
        default_dest: d_bb,
    })));

    fb.switch_to_block(c0_bb);
    let r0 = fb.const_i32(100);
    fb.branch(x_bb);

    fb.switch_to_block(c7_bb);
    let la_i32 = fb.emit_val(
        Op::StaticCast {
            from: StaticScalarTy::I64,
            to: StaticScalarTy::I32,
            src: phi_la,
        },
        Ty::Static(StaticTy::I32),
    );
    fb.branch(x_bb);

    fb.switch_to_block(d_bb);
    let is_eq_s = fb.emit_val(
        Op::EtsEquals {
            strict: true,
            lhs: phi_sa,
            rhs: phi_sb,
        },
        Ty::Static(StaticTy::U1),
    );
    let eq_i32 = fb.emit_val(
        Op::StaticCast {
            from: StaticScalarTy::U1,
            to: StaticScalarTy::I32,
            src: is_eq_s,
        },
        Ty::Static(StaticTy::I32),
    );
    let d_res = fb.emit_val(
        Op::StaticBinary {
            op: StaticBinOp::Add,
            ty: StaticScalarTy::I32,
            lhs: phi_b,
            rhs: eq_i32,
        },
        Ty::Static(StaticTy::I32),
    );
    fb.branch(x_bb);

    fb.switch_to_block(x_bb);
    let final_phi = fb.emit_phi(
        vec![(c0_bb, r0), (c7_bb, la_i32), (d_bb, d_res)],
        Ty::Static(StaticTy::I32),
    );
    fb.ret(Some(final_phi));
    let fid = fb.finish();

    // Append the back-edge swap arms `(b_bb, swapped)` onto `h_bb`'s 7 phis!
    let back_edge = Edge {
        from: b_bb,
        kind: EdgeKind::Normal,
    };
    let h_insts = m2.blocks[h_bb.index()].insts.clone();
    let back_vals = [next_n, phi_b, phi_a, phi_lb, phi_la, phi_sb, phi_sa];
    for (idx, &back_v) in back_vals.iter().enumerate() {
        if let Op::Phi { entries } = &mut m2.insts[h_insts[idx].index()].op {
            entries.push(PhiInput::new(back_edge, back_v));
        }
    }

    m2.functions[fid.index()].modifiers = Modifiers::PUBLIC | Modifiers::STATIC;
    m2.functions[fid.index()].sig = Some(Signature {
        return_ty: Some(Ty::Static(StaticTy::I32)),
        param_tys: params2.to_vec(),
    });
    let vr = verify_module(&m2);
    assert!(vr.is_ok(), "verify swap loop: {:?}", vr.errors);

    let layout = lower_static_function(&m2, fid).expect("lower swap loop + switch");
    // Swap cycles across `Bits32`, `Bits64`, and `Obj` must emit typed `Mov`,
    // `MovWide`, and `MovObj` instructions!
    assert!(layout.bytecodes.iter().any(|bc| matches!(bc, S::Mov(..))));
    assert!(
        layout
            .bytecodes
            .iter()
            .any(|bc| matches!(bc, S::MovWide(..)))
    );
    assert!(
        layout
            .bytecodes
            .iter()
            .any(|bc| matches!(bc, S::MovObj(..)))
    );

    let file = lower_module(&m2, Version::new(0, 1, 0, 7)).unwrap();
    let bytes = encode(&file).unwrap();
    let _ = roundtrip_rewrite_and_verify(&bytes);
}

#[test]
fn static_oop_fields_initobj_fusion_arrays_literal_const_and_container_metadata_preservation() {
    let mut b = StaticAbcBuilder::with_version(Version::new(0, 1, 0, 7));

    let obj_cls = b.add_external_class("Lstd/core/Object;");
    let str_cls = b.add_external_class("Lstd/core/String;");
    let ann_cls = b.add_class(
        "Lcom/example/Tag;",
        AccessFlags::PUBLIC | AccessFlags::ANNOTATION,
    );
    let box_cls = b.add_class("Lcom/example/Box;", AccessFlags::PUBLIC);
    b.class_set_super(box_cls, obj_cls);
    let sf = b.intern_string("Box.ets");
    b.class_set_source_file(box_cls, sf);

    let glob_cls = b.add_class("Lcom/example/ETSGLOBAL;", AccessFlags::PUBLIC);
    b.add_exported_class(glob_cls);
    b.set_export_metadata(vec![0xAA, 0xBB, 0xCC, 0xDD]);

    let i32_arr_cls = b.add_region_only_external_class("[I");
    let f64_arr_cls = b.add_region_only_external_class("[D");
    let str_arr_cls = b.add_region_only_external_class("[Lstd/core/String;");

    // Annotations & static fields + instance fields across `Bits32`, `Bits64`, `Obj`, and literal array.
    let k_role = b.intern_string("role");
    let v_role = b.intern_string("domain");
    let ann = b.add_annotation(
        ann_cls,
        vec![StaticAnnotationElem {
            name: k_role,
            value: StaticAnnotationValue::String(v_role),
        }],
    );
    b.class_add_annotation(box_cls, ann);
    b.class_add_runtime_annotation(box_cls, ann);

    let lit_arr = b.add_typed_literal_array(StaticTypedArray::I32(vec![3, 1, 4, 1, 5]));
    let _f_table = b.add_field(
        glob_cls,
        "TABLE",
        StaticType::Reference(i32_arr_cls),
        AccessFlags::PUBLIC | AccessFlags::STATIC | AccessFlags::FINAL,
        Some(StaticFieldInit::LiteralArray(lit_arr)),
    );
    let f_count = b.add_field(
        glob_cls,
        "COUNT",
        StaticType::I32,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
        Some(StaticFieldInit::I32(0)),
    );
    let f_val32 = b.add_field(box_cls, "v32", StaticType::I32, AccessFlags::PUBLIC, None);
    let f_val64 = b.add_field(box_cls, "v64", StaticType::I64, AccessFlags::PUBLIC, None);
    let f_label = b.add_field(
        box_cls,
        "label",
        StaticType::Reference(str_cls),
        AccessFlags::PUBLIC,
        None,
    );

    // `Box.<ctor>(this, i32, i64, String): void`
    let p_ctor = b.add_proto(
        StaticType::Void,
        &[
            StaticType::I32,
            StaticType::I64,
            StaticType::Reference(str_cls),
        ],
    );
    let m_ctor = b.add_method(
        box_cls,
        "<ctor>",
        p_ctor,
        AccessFlags::PUBLIC | AccessFlags::CONSTRUCTOR,
    );
    // `num_vregs = 0`, `num_args = 4` (`v0=this, v1=v32, v2=v64, v3=label`).
    b.method_set_body(
        m_ctor,
        0,
        4,
        &[
            S::Lda(Reg(1)),
            S::Stobj(Reg(0), f_val32.entity_id()),
            S::LdaWide(Reg(2)),
            S::StobjWide(Reg(0), f_val64.entity_id()),
            S::LdaObj(Reg(3)),
            S::StobjObj(Reg(0), f_label.entity_id()),
            S::ReturnVoid,
        ],
    )
    .unwrap();

    // `ETSGLOBAL::exerciseOopAndArrays(n: i32): i32` exercising:
    // - `initobj` (`NewObject` + `<ctor>` fusion!),
    // - unfused `newobj` + intervening `ststatic` + `call <ctor>`,
    // - `lda.const` (`AllocArray`), `newarr`, `lenarr`, `ldarr*`, `starr*`,
    // - `checkcast`, `checkcast.nonnull`, `isinstance`, `lda.type` (class & primitive `i32`),
    // - `MethodDebugInfo` (`source_file`, `source_code`, `lines`, `columns`, `param_names`).
    let p_run = b.add_proto(StaticType::I32, &[StaticType::I32]);
    let m_run = b.add_method(
        glob_cls,
        "exerciseOopAndArrays",
        p_run,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
    );
    let s_hello = b.intern_string("hello");
    let p_n_name = b.intern_string("n");
    let src_code = b.intern_string("function exerciseOopAndArrays(n: int): int");
    b.method_set_debug_info(
        m_run,
        StaticMethodDebugDef {
            line_start: 10,
            source_file: Some(sf),
            source_code: Some(src_code),
            param_names: vec![p_n_name],
            lines: vec![(0, 10), (4, 12), (10, 15)],
            columns: vec![(0, 4), (4, 8)],
            locals: Vec::new(),
        },
    );
    // Frame: `num_vregs = 6` (`v0..v5`), `num_args = 1` (`v6 = n`).
    b.method_set_body(
        m_run,
        6,
        1,
        &[
            // 1) Fused `initobj` candidate:
            S::MoviWide(Reg(1), Imm(99)),
            S::LdaStr(s_hello.entity_id()),
            S::StaObj(Reg(2)),
            S::Initobj(m_ctor.entity_id(), Reg(6), Reg(1), Reg(2), Reg(0)),
            S::StaObj(Reg(0)),
            // 2) Unfused `newobj` with intervening `ststatic` before `<ctor>` call:
            S::Newobj(Reg(3), box_cls.entity_id()),
            S::Lda(Reg(6)),
            S::Ststatic(f_count.entity_id()),
            S::Call(m_ctor.entity_id(), Reg(3), Reg(6), Reg(1), Reg(2)),
            // 3) `lda.const`, `newarr` (`[I`, `[D`, `[String`), `starr*`, `ldarr*`, `lenarr`:
            S::LdaConst(Reg(4), lit_arr.entity_id()),
            S::Lenarr(Reg(4)),
            S::Sta(Reg(5)),
            S::Newarr(Reg(4), Reg(5), i32_arr_cls.entity_id()),
            S::Movi(Reg(5), Imm(0)),
            S::Lda(Reg(6)),
            S::Starr(Reg(4), Reg(5)),
            S::Newarr(Reg(3), Reg(5), f64_arr_cls.entity_id()),
            S::Newarr(Reg(3), Reg(5), str_arr_cls.entity_id()),
            // 4) `checkcast`, `checkcast.nonnull`, `isinstance`, `lda.type` (class + primitive):
            S::LdaType(StaticType::I32.entity_id().unwrap()),
            S::LdaType(box_cls.entity_id()),
            S::LdaObj(Reg(0)),
            S::Checkcast(box_cls.entity_id()),
            S::CheckcastNonnull(box_cls.entity_id()),
            S::Isinstance(box_cls.entity_id()),
            // 5) Read fields + array element and return:
            S::Ldobj(Reg(0), f_val32.entity_id()),
            S::Sta(Reg(3)),
            S::Ldstatic(f_count.entity_id()),
            S::Add2(Reg(3)),
            S::Return,
        ],
    )
    .unwrap();

    let base_bytes = b.finalize().unwrap();
    let base_decoded = decode(&base_bytes).unwrap();
    let lifted = lift_static_file(&base_decoded).unwrap();
    let run_fid = find_static_func(&lifted, "Lcom/example/ETSGLOBAL;", "exerciseOopAndArrays");
    let run_layout = lower_static_function(&lifted, run_fid).unwrap();

    // Adjacent `NewObject` + `<ctor>` MUST fuse back to `Initobj*`, while the
    // non-adjacent `NewObject` + `StoreStaticField` + `<ctor>` MUST emit `Newobj`!
    assert!(
        run_layout.bytecodes.iter().any(|bc| matches!(
            bc,
            S::Initobj(..) | S::InitobjShort(..) | S::InitobjRange(..)
        )),
        "adjacent NewObject + <ctor> must fuse to Initobj*: {:?}",
        run_layout.bytecodes
    );
    assert!(
        run_layout
            .bytecodes
            .iter()
            .any(|bc| matches!(bc, S::Newobj(..))),
        "intervening side effect between NewObject and <ctor> must keep Newobj"
    );

    let (redecoded, _) = roundtrip_rewrite_and_verify(&base_bytes);

    // Verify static container metadata on `StringPool` survived `rewrite_file_owned` -> `encode` -> `decode`!
    assert_eq!(
        redecoded.static_export_metadata(),
        Some(&[0xAA, 0xBB, 0xCC, 0xDD][..])
    );
    let exported = redecoded
        .static_exported_classes()
        .expect("exported classes preserved");
    assert_eq!(exported.len(), 1);
    assert_eq!(
        redecoded.strings.as_str(exported[0]),
        Some("Lcom/example/ETSGLOBAL;")
    );
    let i32_arr_sid = redecoded.strings.get("[I").expect("[I interned");
    assert!(redecoded.is_static_region_only_class(i32_arr_sid));
}

#[test]
fn static_calls_short_long_range_and_high_param_reg_range_promotion() {
    let mut m = Module::with_dialect(Dialect::StaticArkTS);
    let cls_sym = m.sym.intern("Lcom/example/Calls;");
    let mut cls = ClassData::new(cls_sym, cls_sym);
    cls.modifiers = Modifiers::PUBLIC;
    cls.source_lang = SourceLang::ArkTS;
    cls.role = ClassRole::Global;
    let cid = ClassId::new(0);
    m.classes.push(cls);

    // Callees with 0, 2, 4, and 6 args:
    let mut make_callee = |name: &str, arity: usize| -> FuncId {
        let sym = m.sym.intern(name);
        let ptys = vec![Ty::Static(StaticTy::I32); arity];
        let mut fb = FuncBuilder::in_class(
            &mut m,
            cid,
            sym,
            FunctionKind::Function,
            Dialect::StaticArkTS,
            FrameAbi::for_static_arkts(true),
            &ptys,
        );
        let res = if arity == 0 {
            fb.const_i32(1)
        } else {
            fb.param(arity - 1).unwrap()
        };
        fb.ret(Some(res));
        let fid = fb.finish();
        m.functions[fid.index()].modifiers = Modifiers::PUBLIC | Modifiers::STATIC;
        m.functions[fid.index()].sig = Some(Signature {
            return_ty: Some(Ty::Static(StaticTy::I32)),
            param_tys: ptys,
        });
        fid
    };
    let fn0 = make_callee("callee0", 0);
    let fn2 = make_callee("callee2", 2);
    let fn4 = make_callee("callee4", 4);
    let fn6 = make_callee("callee6", 6);

    // Caller with 18 incoming `i32` parameters (`params[16]` and `params[17]`
    // live at `num_vregs + 16 >= 16`!). Calling 2-arg `callee2(p16, p17)` MUST
    // automatically promote from `CallShort` (`u4`) to `CallRange` (`u8`)!
    let caller_sym = m.sym.intern("callerWith18Params");
    let caller_ptys = vec![Ty::Static(StaticTy::I32); 18];
    let mut cb = FuncBuilder::in_class(
        &mut m,
        cid,
        caller_sym,
        FunctionKind::Function,
        Dialect::StaticArkTS,
        FrameAbi::for_static_arkts(true),
        &caller_ptys,
    );
    let p0 = cb.param(0).unwrap();
    let p1 = cb.param(1).unwrap();
    let p2 = cb.param(2).unwrap();
    let p3 = cb.param(3).unwrap();
    let p4 = cb.param(4).unwrap();
    let p5 = cb.param(5).unwrap();
    let p16 = cb.param(16).unwrap();
    let p17 = cb.param(17).unwrap();

    let r0 = cb.emit_val(
        Op::CallStatic {
            callee: fn0,
            args: Box::new([]),
        },
        Ty::Static(StaticTy::I32),
    );
    // Small local args (< 16) -> `CallShort` / `Call`
    let c_a = cb.const_i32(11);
    let c_b = cb.const_i32(22);
    let r2_low = cb.emit_val(
        Op::CallStatic {
            callee: fn2,
            args: Box::new([c_a, c_b]),
        },
        Ty::Static(StaticTy::I32),
    );
    // High parameter args (`>= 16`) on a 2-arg call -> MUST promote to `CallRange`!
    let r2_high = cb.emit_val(
        Op::CallStatic {
            callee: fn2,
            args: Box::new([p16, p17]),
        },
        Ty::Static(StaticTy::I32),
    );
    // 4-arg call with high parameter args -> `CallRange`!
    let r4_high = cb.emit_val(
        Op::CallStatic {
            callee: fn4,
            args: Box::new([p0, p1, p2, p16]),
        },
        Ty::Static(StaticTy::I32),
    );
    // 6-arg call (`> 4`) -> `CallRange`!
    let r6 = cb.emit_val(
        Op::CallStatic {
            callee: fn6,
            args: Box::new([p0, p1, p2, p3, p4, p5]),
        },
        Ty::Static(StaticTy::I32),
    );

    let mut sum = r0;
    for v in [r2_low, r2_high, r4_high, r6] {
        sum = cb.emit_val(
            Op::StaticBinary {
                op: StaticBinOp::Add,
                ty: StaticScalarTy::I32,
                lhs: sum,
                rhs: v,
            },
            Ty::Static(StaticTy::I32),
        );
    }
    cb.ret(Some(sum));
    let caller_fid = cb.finish();
    m.functions[caller_fid.index()].modifiers = Modifiers::PUBLIC | Modifiers::STATIC;
    m.functions[caller_fid.index()].sig = Some(Signature {
        return_ty: Some(Ty::Static(StaticTy::I32)),
        param_tys: caller_ptys,
    });

    assert!(verify_module(&m).is_ok());

    let layout = lower_static_function(&m, caller_fid).expect("lower 18-param caller");
    assert_eq!(layout.num_args, 18);
    assert!(encode_static(&layout.bytecodes).is_ok());
    let range_count = layout
        .bytecodes
        .iter()
        .filter(|bc| matches!(bc, S::CallRange(..)))
        .count();
    assert!(
        range_count >= 3,
        "2-arg and 4-arg calls with param regs >= 16 plus 6-arg call must emit CallRange (got {range_count}): {:?}",
        layout.bytecodes
    );

    let file = lower_module(&m, Version::new(0, 1, 0, 7)).unwrap();
    let bytes = encode(&file).unwrap();
    let _ = roundtrip_rewrite_and_verify(&bytes);
}

#[test]
fn static_high_register_stress_over_260_live_values_with_u4_arrays_and_calls() {
    let mut m = Module::with_dialect(Dialect::StaticArkTS);
    let cls_sym = m.sym.intern("Lcom/example/HighRegs;");
    let mut cls = ClassData::new(cls_sym, cls_sym);
    cls.modifiers = Modifiers::PUBLIC;
    cls.source_lang = SourceLang::ArkTS;
    cls.role = ClassRole::Global;
    let cid = ClassId::new(0);
    m.classes.push(cls);

    let str_sym = m.sym.intern("Lstd/core/String;");
    let mut str_cls = ClassData::new(str_sym, str_sym);
    str_cls.modifiers = Modifiers::EXTERNAL;
    str_cls.source_lang = SourceLang::ArkTS;
    let str_cid = ClassId::new(1);
    m.classes.push(str_cls);

    let arr_sym = m.sym.intern("[I");
    let mut arr_cls = ClassData::new(arr_sym, arr_sym);
    arr_cls.modifiers = Modifiers::EXTERNAL;
    arr_cls.source_lang = SourceLang::ArkTS;
    let arr_cid = ClassId::new(2);
    m.classes.push(arr_cls);

    // Helper callee taking `(i32, i64, String) -> i32`.
    let helper_sym = m.sym.intern("helper");
    let helper_ptys = vec![
        Ty::Static(StaticTy::I32),
        Ty::Static(StaticTy::I64),
        Ty::Static(StaticTy::Reference(str_cid)),
    ];
    let mut hb = FuncBuilder::in_class(
        &mut m,
        cid,
        helper_sym,
        FunctionKind::Function,
        Dialect::StaticArkTS,
        FrameAbi::for_static_arkts(true),
        &helper_ptys,
    );
    let hp0 = hb.param(0).unwrap();
    hb.ret(Some(hp0));
    let helper_fid = hb.finish();
    m.functions[helper_fid.index()].modifiers = Modifiers::PUBLIC | Modifiers::STATIC;
    m.functions[helper_fid.index()].sig = Some(Signature {
        return_ty: Some(Ty::Static(StaticTy::I32)),
        param_tys: helper_ptys,
    });

    // Build a function with 270 simultaneously live values across `Bits32`,
    // `Bits64`, and `Obj`, then run `NewArray` (`u4`), `StoreElem` (`u4`),
    // `LoadElem` (`u8`), `EtsEquals` (`u4`), and `CallStatic` using values
    // colored above register `256`!
    let stress_sym = m.sym.intern("stress270");
    let stress_ptys = vec![
        Ty::Static(StaticTy::I32),
        Ty::Static(StaticTy::I64),
        Ty::Static(StaticTy::Reference(str_cid)),
    ];
    let mut sb = FuncBuilder::in_class(
        &mut m,
        cid,
        stress_sym,
        FunctionKind::Function,
        Dialect::StaticArkTS,
        FrameAbi::for_static_arkts(true),
        &stress_ptys,
    );
    let base_i32 = sb.param(0).unwrap();
    let base_i64 = sb.param(1).unwrap();
    let base_str = sb.param(2).unwrap();

    let mut live_i32 = Vec::with_capacity(180);
    let mut live_i64 = Vec::with_capacity(50);
    let mut live_obj = Vec::with_capacity(45);

    for i in 0..180i32 {
        let k = sb.const_i32(i + 1);
        let v = sb.emit_val(
            Op::StaticBinary {
                op: StaticBinOp::Add,
                ty: StaticScalarTy::I32,
                lhs: base_i32,
                rhs: k,
            },
            Ty::Static(StaticTy::I32),
        );
        live_i32.push(v);
    }
    for i in 0..50i64 {
        let k = sb.const_val(Const::Int64(i + 1));
        let v = sb.emit_val(
            Op::StaticBinary {
                op: StaticBinOp::Add,
                ty: StaticScalarTy::I64,
                lhs: base_i64,
                rhs: k,
            },
            Ty::Static(StaticTy::I64),
        );
        live_i64.push(v);
    }
    for i in 0..45usize {
        let s = sb.const_str(&format!("s_{i}"));
        live_obj.push(s);
    }

    // Use high-colored values (> 256) in `NewArray`, `StoreElem`, `LoadElem`,
    // `EtsEquals`, and `CallStatic` WHILE all 275 values remain live!
    let hi_len = *live_i32.last().unwrap();
    let hi_val = live_i32[170];
    let hi_i64 = *live_i64.last().unwrap();
    let hi_str1 = live_obj[43];
    let hi_str2 = live_obj[44];

    let arr = sb.emit_val(
        Op::NewArray {
            array_class: arr_cid,
            len: hi_len,
        },
        Ty::Static(StaticTy::Reference(arr_cid)),
    );
    let idx0 = live_i32[165];
    let _ = sb.emit_void(Op::StoreElem {
        arr,
        idx: idx0,
        val: hi_val,
        elem_ty: StaticElemTy::I32,
    });
    let loaded = sb.emit_val(
        Op::LoadElem {
            arr,
            idx: idx0,
            elem_ty: StaticElemTy::I32,
        },
        Ty::Static(StaticTy::I32),
    );
    let eq_b = sb.emit_val(
        Op::EtsEquals {
            strict: false,
            lhs: hi_str1,
            rhs: hi_str2,
        },
        Ty::Static(StaticTy::U1),
    );
    let eq_i32 = sb.emit_val(
        Op::StaticCast {
            from: StaticScalarTy::U1,
            to: StaticScalarTy::I32,
            src: eq_b,
        },
        Ty::Static(StaticTy::I32),
    );
    let called = sb.emit_val(
        Op::CallStatic {
            callee: helper_fid,
            args: Box::new([loaded, hi_i64, base_str]),
        },
        Ty::Static(StaticTy::I32),
    );

    // Consume all 275 live values so none die early!
    let mut acc = sb.emit_val(
        Op::StaticBinary {
            op: StaticBinOp::Add,
            ty: StaticScalarTy::I32,
            lhs: called,
            rhs: eq_i32,
        },
        Ty::Static(StaticTy::I32),
    );
    for v in live_i32 {
        acc = sb.emit_val(
            Op::StaticBinary {
                op: StaticBinOp::Add,
                ty: StaticScalarTy::I32,
                lhs: acc,
                rhs: v,
            },
            Ty::Static(StaticTy::I32),
        );
    }
    for v64 in live_i64 {
        let v32 = sb.emit_val(
            Op::StaticCast {
                from: StaticScalarTy::I64,
                to: StaticScalarTy::I32,
                src: v64,
            },
            Ty::Static(StaticTy::I32),
        );
        acc = sb.emit_val(
            Op::StaticBinary {
                op: StaticBinOp::Add,
                ty: StaticScalarTy::I32,
                lhs: acc,
                rhs: v32,
            },
            Ty::Static(StaticTy::I32),
        );
    }
    for vo in live_obj {
        let non_null = sb.emit_val(Op::EtsIsTrue { val: vo }, Ty::Static(StaticTy::U1));
        let nn32 = sb.emit_val(
            Op::StaticCast {
                from: StaticScalarTy::U1,
                to: StaticScalarTy::I32,
                src: non_null,
            },
            Ty::Static(StaticTy::I32),
        );
        acc = sb.emit_val(
            Op::StaticBinary {
                op: StaticBinOp::Add,
                ty: StaticScalarTy::I32,
                lhs: acc,
                rhs: nn32,
            },
            Ty::Static(StaticTy::I32),
        );
    }
    sb.ret(Some(acc));
    let stress_fid = sb.finish();
    m.functions[stress_fid.index()].modifiers = Modifiers::PUBLIC | Modifiers::STATIC;
    m.functions[stress_fid.index()].sig = Some(Signature {
        return_ty: Some(Ty::Static(StaticTy::I32)),
        param_tys: stress_ptys,
    });

    assert!(verify_module(&m).is_ok());

    let layout = lower_static_function(&m, stress_fid).expect("lower >260 high-reg stress");
    assert!(
        layout.num_vregs > 260,
        "expected > 260 vregs, got {}",
        layout.num_vregs
    );
    assert!(encode_static(&layout.bytecodes).is_ok());

    let file = lower_module(&m, Version::new(0, 1, 0, 7)).unwrap();
    let bytes = encode(&file).unwrap();
    let _ = roundtrip_rewrite_and_verify(&bytes);
}

#[test]
fn static_try_catch_catchall_and_n21_handler_phis_across_widths() {
    // 1. Round-trip a `StaticAbcBuilder` method with typed `catch` + `.catchall`
    //    and live variables modified across throwing calls.
    let mut sb = StaticAbcBuilder::with_version(Version::new(0, 1, 0, 7));
    let err_cls = sb.add_external_class("Lescompat/Error;");
    let glob_cls = sb.add_class("Lcom/example/ETSGLOBAL;", AccessFlags::PUBLIC);
    let p_step = sb.add_proto(StaticType::I32, &[StaticType::I32]);
    let m_step = sb.add_external_method(
        glob_cls,
        "mayThrow",
        p_step,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
    );
    let m_try = sb.add_method(
        glob_cls,
        "tryCatchAll",
        p_step,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
    );
    // `v0`: i32 state, `v1`: i64 state, `v2`: exc, `v3`: arg0.
    sb.method_set_body(
        m_try,
        3,
        1,
        &[
            S::Movi(Reg(0), Imm(10)),
            S::MoviWide(Reg(1), Imm(100)),
            // try start = 2
            S::CallShort(m_step.entity_id(), Reg(3), Reg(0)),
            S::Sta(Reg(0)),
            S::MoviWide(Reg(1), Imm(200)),
            S::CallShort(m_step.entity_id(), Reg(0), Reg(0)),
            S::Return,
            // handler 1 (typed `Lescompat/Error;`) at 7..10:
            S::StaObj(Reg(2)),
            S::Lda(Reg(0)),
            S::Return,
            // handler 2 (`.catchall`) at 10..15:
            S::StaObj(Reg(2)),
            S::JeqzObj(Label(13)),
            S::LdaWide(Reg(1)),
            S::I64toi32,
            S::Return,
        ],
    )
    .unwrap();
    use erek_abc::isa::Label;
    sb.method_add_try_block(
        m_try,
        StaticTryDef {
            start_insn: 2,
            end_insn: 7,
            catches: vec![
                StaticCatchDef {
                    type_class: Some(err_cls),
                    handler_insn: 7,
                    end_insn: 10,
                },
                StaticCatchDef {
                    type_class: None,
                    handler_insn: 10,
                    end_insn: 15,
                },
            ],
        },
    );
    let base_bytes = sb.finalize().unwrap();
    let _ = roundtrip_rewrite_and_verify(&base_bytes);

    // 2. Hand-built `N21` exceptional handler Phis across `Bits32`, `Bits64`, and `Obj`
    //    + `.catchall` `ExceptionParam` (`Ty::Any` -> MUST emit `StaObj` as the very
    //    first instruction of the catch handler!).
    let mut m = Module::with_dialect(Dialect::StaticArkTS);
    let cls_sym = m.sym.intern("Lcom/example/TryPhi;");
    let mut cls = ClassData::new(cls_sym, cls_sym);
    cls.modifiers = Modifiers::PUBLIC;
    cls.source_lang = SourceLang::ArkTS;
    cls.role = ClassRole::Global;
    let cid = ClassId::new(0);
    m.classes.push(cls);

    let str_sym = m.sym.intern("Lstd/core/String;");
    let mut str_cls = ClassData::new(str_sym, str_sym);
    str_cls.modifiers = Modifiers::EXTERNAL;
    str_cls.source_lang = SourceLang::ArkTS;
    let str_cid = ClassId::new(1);
    m.classes.push(str_cls);

    // External throwing helper.
    let ext_sym = m.sym.intern("risky");
    let mut ext_fd = FunctionData::with_dialect_and_modifiers(
        cid,
        ext_sym,
        FunctionKind::Function,
        Dialect::StaticArkTS,
        Modifiers::PUBLIC | Modifiers::STATIC | Modifiers::NATIVE,
    );
    ext_fd.frame_abi = FrameAbi::for_static_arkts(true);
    ext_fd.sig = Some(Signature {
        return_ty: Some(Ty::Static(StaticTy::I32)),
        param_tys: vec![Ty::Static(StaticTy::I32)],
    });
    let risky_fid = FuncId::new(0);
    m.functions.push(ext_fd);
    m.classes[0].methods.push(risky_fid);

    let fn_sym = m.sym.intern("runTry");
    let ptys = [Ty::Static(StaticTy::I32)];
    let mut fb = FuncBuilder::in_class(
        &mut m,
        cid,
        fn_sym,
        FunctionKind::Function,
        Dialect::StaticArkTS,
        FrameAbi::for_static_arkts(true),
        &ptys,
    );
    let entry = fb.entry_block();
    let prot1 = fb.new_block();
    let prot2 = fb.new_block();
    let handler = fb.new_block();

    let p0 = fb.param(0).unwrap();
    let i32_a = fb.const_i32(10);
    let i64_a = fb.const_val(Const::Int64(1000));
    let str_a = fb.const_str("phase1");
    fb.branch(prot1);

    fb.switch_to_block(prot1);
    let r1 = fb.emit_val(
        Op::CallStatic {
            callee: risky_fid,
            args: Box::new([p0]),
        },
        Ty::Static(StaticTy::I32),
    );
    let i64_b = fb.const_val(Const::Int64(2000));
    let str_b = fb.const_str("phase2");
    fb.branch(prot2);

    fb.switch_to_block(prot2);
    let r2 = fb.emit_val(
        Op::CallStatic {
            callee: risky_fid,
            args: Box::new([r1]),
        },
        Ty::Static(StaticTy::I32),
    );
    fb.ret(Some(r2));

    fb.switch_to_block(handler);
    // `.catchall` assigns `Ty::Any` to `ExceptionParam`!
    let exc = fb.exception_param(Ty::Any);
    fb.add_try_region(TryRegion {
        protected: vec![prot1, prot2],
        catches: vec![Catch {
            handler,
            exception: exc,
            type_class: None,
        }],
    });
    let e1 = Edge {
        from: prot1,
        kind: EdgeKind::Exceptional,
    };
    let e2 = Edge {
        from: prot2,
        kind: EdgeKind::Exceptional,
    };
    let h_i32 = fb.emit_phi_edges(
        vec![PhiInput::new(e1, i32_a), PhiInput::new(e2, r1)],
        Ty::Static(StaticTy::I32),
    );
    let h_i64 = fb.emit_phi_edges(
        vec![PhiInput::new(e1, i64_a), PhiInput::new(e2, i64_b)],
        Ty::Static(StaticTy::I64),
    );
    let h_str = fb.emit_phi_edges(
        vec![PhiInput::new(e1, str_a), PhiInput::new(e2, str_b)],
        Ty::Static(StaticTy::Reference(str_cid)),
    );
    let exc_ok = fb.emit_val(
        Op::EtsEquals {
            strict: false,
            lhs: exc,
            rhs: h_str,
        },
        Ty::Static(StaticTy::U1),
    );
    let exc_i32 = fb.emit_val(
        Op::StaticCast {
            from: StaticScalarTy::U1,
            to: StaticScalarTy::I32,
            src: exc_ok,
        },
        Ty::Static(StaticTy::I32),
    );
    let l_i32 = fb.emit_val(
        Op::StaticCast {
            from: StaticScalarTy::I64,
            to: StaticScalarTy::I32,
            src: h_i64,
        },
        Ty::Static(StaticTy::I32),
    );
    let sum1 = fb.emit_val(
        Op::StaticBinary {
            op: StaticBinOp::Add,
            ty: StaticScalarTy::I32,
            lhs: h_i32,
            rhs: l_i32,
        },
        Ty::Static(StaticTy::I32),
    );
    let sum2 = fb.emit_val(
        Op::StaticBinary {
            op: StaticBinOp::Add,
            ty: StaticScalarTy::I32,
            lhs: sum1,
            rhs: exc_i32,
        },
        Ty::Static(StaticTy::I32),
    );
    let _ = entry;
    fb.ret(Some(sum2));
    let try_fid = fb.finish();
    m.functions[try_fid.index()].modifiers = Modifiers::PUBLIC | Modifiers::STATIC;
    m.functions[try_fid.index()].sig = Some(Signature {
        return_ty: Some(Ty::Static(StaticTy::I32)),
        param_tys: ptys.to_vec(),
    });
    assert!(verify_module(&m).is_ok());

    let layout = lower_static_function(&m, try_fid).expect("lower N21 handler phis");
    assert_eq!(layout.try_blocks.len(), 1);
    let handler_pc = layout.block_offsets[handler.index()].expect("handler offset") as usize;
    assert_eq!(handler_pc, layout.try_blocks[0].catches[0].handler as usize);
    assert!(
        matches!(layout.bytecodes[handler_pc], S::StaObj(_)),
        ".catchall handler entry MUST begin with StaObj (never StaDyn!): got {:?}",
        layout.bytecodes[handler_pc]
    );

    let file = lower_module(&m, Version::new(0, 1, 0, 7)).unwrap();
    let bytes = encode(&file).unwrap();
    let _ = roundtrip_rewrite_and_verify(&bytes);
}

#[test]
fn static_ets_extended_ops_byname_synthesis_and_0xeb_any_interop() {
    let mut m = Module::with_dialect(Dialect::StaticArkTS);
    let cls_sym = m.sym.intern("Lcom/example/EtsAndAny;");
    let mut cls = ClassData::new(cls_sym, cls_sym);
    cls.modifiers = Modifiers::PUBLIC;
    cls.source_lang = SourceLang::ArkTS;
    cls.role = ClassRole::Global;
    let cid = ClassId::new(0);
    m.classes.push(cls);

    let obj_sym = m.sym.intern("Lstd/core/Object;");
    let mut obj_cls = ClassData::new(obj_sym, obj_sym);
    obj_cls.modifiers = Modifiers::EXTERNAL;
    obj_cls.source_lang = SourceLang::ArkTS;
    let obj_cid = ClassId::new(1);
    m.classes.push(obj_cls);

    let fn_sym = m.sym.intern("etsAndAnyOps");
    let obj_ty = Ty::Static(StaticTy::Reference(obj_cid));
    let ptys = [obj_ty.clone(), obj_ty.clone(), Ty::Static(StaticTy::I32)];
    let mut fb = FuncBuilder::in_class(
        &mut m,
        cid,
        fn_sym,
        FunctionKind::Async,
        Dialect::StaticArkTS,
        FrameAbi::for_static_arkts(true),
        &ptys,
    );
    let p_obj = fb.param(0).unwrap();
    let p_fn = fb.param(1).unwrap();
    let p_idx = fb.param(2).unwrap();

    // `ets.*` extended operations + structural `EtsLoadByName` / `EtsStoreByName` / `EtsCallByName`
    // WITHOUT pre-existing `#stdlib.%%union_prop-*` class (exercising deterministic
    // `L%%erek_byname;` synthesis!).
    let _ = fb.ets_async_op(EtsAsyncKind::Dispatch, None, Ty::Static(StaticTy::Void));
    let nv = fb.emit_val(Op::EtsNullValue, Ty::Any);
    let is_nv = fb.emit_val(Op::EtsIsNullValue { val: nv }, Ty::Static(StaticTy::U1));
    let _ = fb.emit_void(Op::EtsNullCheck { val: p_obj });
    let t_str = fb.emit_val(Op::EtsTypeOf { val: p_obj }, obj_ty.clone());
    let is_tr = fb.emit_val(Op::EtsIsTrue { val: t_str }, Ty::Static(StaticTy::U1));
    let eq_loose = fb.emit_val(
        Op::EtsEquals {
            strict: false,
            lhs: p_obj,
            rhs: nv,
        },
        Ty::Static(StaticTy::U1),
    );
    let eq_strict = fb.emit_val(
        Op::EtsEquals {
            strict: true,
            lhs: p_obj,
            rhs: t_str,
        },
        Ty::Static(StaticTy::U1),
    );

    let f_age = fb.module_mut().sym.intern("age");
    let f_score = fb.module_mut().sym.intern("score64");
    let f_tag = fb.module_mut().sym.intern("tagObj");
    let m_compute = fb.module_mut().sym.intern("computeUnion");

    let age = fb.emit_val(
        Op::EtsLoadByName {
            obj: p_obj,
            field: f_age,
        },
        Ty::Static(StaticTy::I32),
    );
    let _ = fb.emit_void(Op::EtsStoreByName {
        obj: p_obj,
        field: f_age,
        val: age,
    });
    let score = fb.emit_val(
        Op::EtsLoadByName {
            obj: p_obj,
            field: f_score,
        },
        Ty::Static(StaticTy::I64),
    );
    let _ = fb.emit_void(Op::EtsStoreByName {
        obj: p_obj,
        field: f_score,
        val: score,
    });
    let tag = fb.emit_val(
        Op::EtsLoadByName {
            obj: p_obj,
            field: f_tag,
        },
        obj_ty.clone(),
    );
    let _ = fb.emit_void(Op::EtsStoreByName {
        obj: p_obj,
        field: f_tag,
        val: tag,
    });
    let union_ret = fb.emit_val(
        Op::EtsCallByName {
            receiver: p_obj,
            method: m_compute,
            args: Box::new([age, score, tag]),
        },
        obj_ty.clone(),
    );

    // `0xeb` `any.*` interop operations:
    let prop_sym = fb.module_mut().sym.intern("dynProp");
    let mth_sym = fb.module_mut().sym.intern("dynMethod");
    let dyn_v = fb.emit_val(
        Op::LoadProp {
            object: p_obj,
            name: prop_sym,
        },
        Ty::Any,
    );
    let _ = fb.emit_void(Op::StoreProp {
        object: p_obj,
        name: prop_sym,
        value: dyn_v,
    });
    let by_idx = fb.emit_val(
        Op::LoadPropIdx {
            object: p_obj,
            index: p_idx,
        },
        Ty::Any,
    );
    let _ = fb.emit_void(Op::StorePropIdx {
        object: p_obj,
        index: p_idx,
        value: by_idx,
    });
    let by_val = fb.emit_val(
        Op::LoadPropDyn {
            object: p_obj,
            key: t_str,
        },
        Ty::Any,
    );
    let _ = fb.emit_void(Op::StorePropDyn {
        object: p_obj,
        key: t_str,
        value: by_val,
    });
    let c0 = fb.emit_val(
        Op::Call {
            callee: p_fn,
            this: None,
            args: vec![],
            kind: CallKind::Dynamic,
        },
        Ty::Any,
    );
    let c1 = fb.emit_val(
        Op::Call {
            callee: p_fn,
            this: None,
            args: vec![c0],
            kind: CallKind::Dynamic,
        },
        Ty::Any,
    );
    let c3 = fb.emit_val(
        Op::Call {
            callee: p_fn,
            this: None,
            args: vec![c0, c1, union_ret],
            kind: CallKind::Dynamic,
        },
        Ty::Any,
    );
    // Fused `LoadProp` + `Call(Dynamic, this: Some(p_obj))` -> `AnyCallThis*`:
    let this_callee = fb.emit_val(
        Op::LoadProp {
            object: p_obj,
            name: mth_sym,
        },
        Ty::Any,
    );
    let ct2 = fb.emit_val(
        Op::Call {
            callee: this_callee,
            this: Some(p_obj),
            args: vec![c1, c3],
            kind: CallKind::Dynamic,
        },
        Ty::Any,
    );
    let cn0 = fb.emit_val(
        Op::Call {
            callee: p_fn,
            this: None,
            args: vec![],
            kind: CallKind::New,
        },
        Ty::Any,
    );
    let cn2 = fb.emit_val(
        Op::Call {
            callee: p_fn,
            this: None,
            args: vec![cn0, ct2],
            kind: CallKind::New,
        },
        Ty::Any,
    );
    let _any_inst = fb.emit_val(
        Op::Compare {
            op: CmpOp::InstanceOf,
            lhs: cn2,
            rhs: p_fn,
        },
        Ty::Static(StaticTy::U1),
    );

    let awaited = fb
        .ets_async_op(EtsAsyncKind::Await, Some(cn2), obj_ty.clone())
        .unwrap();
    let unpacked = fb
        .ets_async_op(EtsAsyncKind::Unpack, Some(awaited), Ty::Any)
        .unwrap();

    // Branch on `is_nv` to an `Unreachable` block vs normal `Resolve` + `Return`.
    let ok_bb = fb.new_block();
    let unreach_bb = fb.new_block();
    let _ = (is_tr, eq_loose, eq_strict);
    fb.cond_branch(is_nv, ok_bb, unreach_bb);

    fb.switch_to_block(unreach_bb);
    let _ = fb.emit_void(Op::Unreachable);

    fb.switch_to_block(ok_bb);
    let resolved = fb
        .ets_async_op(EtsAsyncKind::Resolve, Some(unpacked), obj_ty.clone())
        .unwrap();
    fb.ret(Some(resolved));
    let fid = fb.finish();
    m.functions[fid.index()].modifiers = Modifiers::PUBLIC | Modifiers::STATIC;
    m.functions[fid.index()].sig = Some(Signature {
        return_ty: Some(obj_ty),
        param_tys: ptys.to_vec(),
    });

    let vr = verify_module(&m);
    assert!(vr.is_ok(), "verify ets+any module: {:?}", vr.errors);

    let layout = lower_static_function(&m, fid).expect("lower ets + any");
    assert!(
        layout
            .bytecodes
            .iter()
            .any(|bc| matches!(bc, S::AnyCallThisRange(..))),
        "LoadProp + Call(this) must fuse to AnyCallThisRange"
    );

    // Lower at both `0.1.0.7` and `0.0.0.6`!
    for ver in [Version::new(0, 1, 0, 7), Version::new(0, 0, 0, 6)] {
        let file = lower_module(&m, ver).expect("lower_module static version");
        assert_eq!(file.version, ver);
        assert_eq!(file.file_type, FileType::Static);
        let bytes = encode(&file).expect("encode static .abc");
        let (decoded, _) = roundtrip_rewrite_and_verify(&bytes);
        assert_eq!(decoded.version, ver);
    }
}

#[test]
fn ir_transformation_synthesizing_helper_method_string_and_literal_array_rewrites_cleanly() {
    let mut sb = StaticAbcBuilder::with_version(Version::new(0, 1, 0, 7));
    let str_cls = sb.add_external_class("Lstd/core/String;");
    let i32_arr_cls = sb.add_region_only_external_class("[I");
    let glob_cls = sb.add_class("Lcom/example/ETSGLOBAL;", AccessFlags::PUBLIC);
    sb.add_exported_class(glob_cls);

    let p_entry = sb.add_proto(StaticType::I32, &[StaticType::I32]);
    let m_entry = sb.add_method(
        glob_cls,
        "entry",
        p_entry,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
    );
    // Initial body: `return x + (20 + 22)` (`v0 = x`).
    sb.method_set_body(
        m_entry,
        2,
        1,
        &[
            S::Movi(Reg(0), Imm(20)),
            S::Lda(Reg(0)),
            S::Addi(Imm(22)),
            S::Add2(Reg(2)),
            S::Return,
        ],
    )
    .unwrap();
    // Keep external types referenced so lifted IR already knows `String` and `[I`.
    let p_tag = sb.add_proto(
        StaticType::Reference(str_cls),
        &[StaticType::Reference(i32_arr_cls)],
    );
    let _m_ext = sb.add_external_method(
        glob_cls,
        "formatArr",
        p_tag,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
    );

    let base_bytes = sb.finalize().unwrap();
    let base_file = decode(&base_bytes).unwrap();
    let mut ir = lift_static_file(&base_file).unwrap();

    let glob_cid = ClassId::new(
        ir.classes
            .iter()
            .position(|c| ir.sym.as_str(c.descriptor) == Some("Lcom/example/ETSGLOBAL;"))
            .unwrap() as u32,
    );
    let arr_cid = ClassId::new(
        ir.classes
            .iter()
            .position(|c| ir.sym.as_str(c.descriptor) == Some("[I"))
            .unwrap() as u32,
    );

    // Synthesize a brand-new static field + brand-new helper method + brand-new
    // MUTF-8 string (with embedded NUL + astral emoji) + brand-new `TypedArrayLiteral`!
    let c_i1 = ir.consts.intern(Const::Int32(7));
    let c_i2 = ir.consts.intern(Const::Int32(35));
    let new_lit_cid = ir.consts.intern(Const::TypedArrayLiteral {
        tag: erek_ir::TypedArrayTag::I32,
        items: vec![c_i1, c_i2],
    });
    let synth_field_sym = ir.sym.intern("SYNTH_BIAS");
    let synth_field_id = FieldId::new(ir.classes[glob_cid.index()].fields.len() as u32);
    ir.classes[glob_cid.index()].fields.push(FieldData {
        name: synth_field_sym,
        ty: Ty::Static(StaticTy::I32),
        modifiers: Modifiers::PUBLIC | Modifiers::STATIC,
        initial_value: Some(c_i2),
        annotations: Vec::new(),
    });

    let helper_sym = ir.sym.intern("synthHelper$1");
    let helper_ptys = [Ty::Static(StaticTy::I32)];
    let mut hb = FuncBuilder::in_class(
        &mut ir,
        glob_cid,
        helper_sym,
        FunctionKind::Function,
        Dialect::StaticArkTS,
        FrameAbi::for_static_arkts(true),
        &helper_ptys,
    );
    let hp = hb.param(0).unwrap();
    let new_str = hb.const_str("mutf8\0🚀");
    let str_ok = hb.emit_val(Op::EtsIsTrue { val: new_str }, Ty::Static(StaticTy::U1));
    let str_i32 = hb.emit_val(
        Op::StaticCast {
            from: StaticScalarTy::U1,
            to: StaticScalarTy::I32,
            src: str_ok,
        },
        Ty::Static(StaticTy::I32),
    );
    let lit_arr_v = hb.emit_val(
        Op::AllocArray {
            shape: Some(new_lit_cid),
        },
        Ty::Static(StaticTy::Reference(arr_cid)),
    );
    let arr_len = hb.emit_val(Op::ArrayLen { arr: lit_arr_v }, Ty::Static(StaticTy::I32));
    let bias = hb.emit_val(
        Op::LoadStaticField {
            class: glob_cid,
            field: synth_field_id,
        },
        Ty::Static(StaticTy::I32),
    );
    let folded_42 = hb.const_i32(42);
    let t1 = hb.emit_val(
        Op::StaticBinary {
            op: StaticBinOp::Add,
            ty: StaticScalarTy::I32,
            lhs: hp,
            rhs: folded_42,
        },
        Ty::Static(StaticTy::I32),
    );
    let t2 = hb.emit_val(
        Op::StaticBinary {
            op: StaticBinOp::Add,
            ty: StaticScalarTy::I32,
            lhs: t1,
            rhs: arr_len,
        },
        Ty::Static(StaticTy::I32),
    );
    let t3 = hb.emit_val(
        Op::StaticBinary {
            op: StaticBinOp::Add,
            ty: StaticScalarTy::I32,
            lhs: t2,
            rhs: bias,
        },
        Ty::Static(StaticTy::I32),
    );
    let t4 = hb.emit_val(
        Op::StaticBinary {
            op: StaticBinOp::Add,
            ty: StaticScalarTy::I32,
            lhs: t3,
            rhs: str_i32,
        },
        Ty::Static(StaticTy::I32),
    );
    hb.ret(Some(t4));
    let helper_fid = hb.finish();
    ir.functions[helper_fid.index()].modifiers = Modifiers::PUBLIC | Modifiers::STATIC;
    ir.functions[helper_fid.index()].sig = Some(Signature {
        return_ty: Some(Ty::Static(StaticTy::I32)),
        param_tys: helper_ptys.to_vec(),
    });

    // Rewrite `entry(x)` to call `synthHelper$1(x)`.
    let entry_fid = find_static_func(&ir, "Lcom/example/ETSGLOBAL;", "entry");
    let entry_bb = ir.functions[entry_fid.index()].blocks[0];
    let entry_param = ir.functions[entry_fid.index()].params[0];
    ir.functions[entry_fid.index()].blocks.truncate(1);
    ir.blocks[entry_bb.index()].insts.clear();
    let call_val = erek_ir::ValueId::new(ir.values.len() as u32);
    let call_iid = erek_ir::InstId::new(ir.insts.len() as u32);
    ir.values.push(erek_ir::Value {
        def: erek_ir::ValueDef::Inst(call_iid),
        ty: Ty::Static(StaticTy::I32),
    });
    ir.insts.push(erek_ir::Inst {
        op: Op::CallStatic {
            callee: helper_fid,
            args: Box::new([entry_param]),
        },
        result: Some(call_val),
        block: entry_bb,
        loc: None,
    });
    let ret_iid = erek_ir::InstId::new(ir.insts.len() as u32);
    ir.insts.push(erek_ir::Inst {
        op: Op::Return {
            value: Some(call_val),
        },
        result: None,
        block: entry_bb,
        loc: None,
    });
    ir.blocks[entry_bb.index()].insts.push(call_iid);
    ir.blocks[entry_bb.index()].insts.push(ret_iid);

    let vr = verify_module(&ir);
    assert!(
        vr.is_ok(),
        "transformed static IR failed verify: {:?}",
        vr.errors
    );

    let rewritten = rewrite_file_owned(&ir, base_file, LowerOptions::default()).unwrap();
    let encoded = encode(&rewritten).unwrap();
    let redecoded = decode(&encoded).unwrap();
    let relifted = lift_static_file(&redecoded).unwrap();
    assert!(verify_module(&relifted).is_ok());
    let _ = find_static_func(&relifted, "Lcom/example/ETSGLOBAL;", "synthHelper$1");
    assert!(
        relifted.sym.get("mutf8\0🚀").is_some(),
        "MUTF-8 NUL + astral string synthesized during IR pass must round-trip losslessly"
    );
}

#[test]
fn deep_2200_block_static_cfg_lowers_on_256_kib_stack_and_n20_parallel_determinism() {
    // 1. `256 KiB` thread stack test over a 2,200-block chained diamond/linear CFG
    //    proving zero call-stack recursion in static fusion, regalloc, isel, layout,
    //    and container lowering.
    let handle = std::thread::Builder::new()
        .name("static-lower-256k".into())
        .stack_size(256 * 1024)
        .spawn(|| {
            let mut m = Module::with_dialect(Dialect::StaticArkTS);
            let cls_sym = m.sym.intern("Lcom/example/Deep;");
            let mut cls = ClassData::new(cls_sym, cls_sym);
            cls.modifiers = Modifiers::PUBLIC;
            cls.source_lang = SourceLang::ArkTS;
            cls.role = ClassRole::Global;
            let cid = ClassId::new(0);
            m.classes.push(cls);

            let fn_sym = m.sym.intern("deep2200");
            let ptys = [Ty::Static(StaticTy::I32)];
            let mut fb = FuncBuilder::in_class(
                &mut m,
                cid,
                fn_sym,
                FunctionKind::Function,
                Dialect::StaticArkTS,
                FrameAbi::for_static_arkts(true),
                &ptys,
            );

            let mut cur_val = fb.param(0).unwrap();
            let mut prev_bb = fb.entry_block();
            for step in 0..2_200i32 {
                let next_bb = fb.new_block();
                let one = fb.const_i32(1);
                let inc = fb.emit_val(
                    Op::StaticBinary {
                        op: StaticBinOp::Add,
                        ty: StaticScalarTy::I32,
                        lhs: cur_val,
                        rhs: one,
                    },
                    Ty::Static(StaticTy::I32),
                );
                if step % 50 == 0 {
                    let alt_bb = fb.new_block();
                    let z = fb.const_i32(0);
                    let cmp = fb.emit_val(
                        Op::StaticCompare {
                            op: StaticCmpOp::Ge,
                            ty: StaticCmpTy::I32,
                            lhs: inc,
                            rhs: z,
                        },
                        Ty::Static(StaticTy::U1),
                    );
                    fb.cond_branch(cmp, next_bb, alt_bb);
                    let branch_bb = prev_bb;

                    fb.switch_to_block(alt_bb);
                    let two = fb.const_i32(2);
                    let dec = fb.emit_val(
                        Op::StaticBinary {
                            op: StaticBinOp::Sub,
                            ty: StaticScalarTy::I32,
                            lhs: inc,
                            rhs: two,
                        },
                        Ty::Static(StaticTy::I32),
                    );
                    fb.branch(next_bb);

                    fb.switch_to_block(next_bb);
                    cur_val = fb.emit_phi(
                        vec![(branch_bb, inc), (alt_bb, dec)],
                        Ty::Static(StaticTy::I32),
                    );
                } else {
                    fb.branch(next_bb);
                    fb.switch_to_block(next_bb);
                    cur_val = inc;
                }
                prev_bb = next_bb;
            }
            fb.ret(Some(cur_val));
            let fid = fb.finish();
            m.functions[fid.index()].modifiers = Modifiers::PUBLIC | Modifiers::STATIC;
            m.functions[fid.index()].sig = Some(Signature {
                return_ty: Some(Ty::Static(StaticTy::I32)),
                param_tys: ptys.to_vec(),
            });

            let layout =
                lower_static_function(&m, fid).expect("lower 2200-block static fn on 256K stack");
            assert!(layout.bytecodes.len() >= 2_200);
            let file =
                lower_module(&m, Version::new(0, 1, 0, 7)).expect("lower_module on 256K stack");
            let bytes = encode(&file).expect("encode 2200-block static .abc");
            assert!(!bytes.is_empty());
        })
        .expect("spawn 256 KiB thread");
    handle
        .join()
        .expect("256 KiB static lowering thread must not overflow stack");

    // 2. `N20` deterministic parallel batch lowering across a 64-function multi-class
    //    static module: repeated runs produce bit-identical `.abc` output.
    let mut pm = Module::with_dialect(Dialect::StaticArkTS);
    for ci in 0..4u32 {
        let d = pm.sym.intern(&format!("Lcom/example/Mod{ci};"));
        let mut c = ClassData::new(d, d);
        c.modifiers = Modifiers::PUBLIC;
        c.source_lang = SourceLang::ArkTS;
        if ci == 0 {
            c.role = ClassRole::Global;
        }
        pm.classes.push(c);
    }
    for fi in 0..64u32 {
        let owner = ClassId::new(fi % 4);
        let fname = pm.sym.intern(&format!("fn_{fi}"));
        let ptys = [Ty::Static(StaticTy::I32), Ty::Static(StaticTy::I64)];
        let mut fb = FuncBuilder::in_class(
            &mut pm,
            owner,
            fname,
            FunctionKind::Function,
            Dialect::StaticArkTS,
            FrameAbi::for_static_arkts(true),
            &ptys,
        );
        let p0 = fb.param(0).unwrap();
        let p1 = fb.param(1).unwrap();
        let _s = fb.const_str(&format!("tag_{fi}"));
        let p1_32 = fb.emit_val(
            Op::StaticCast {
                from: StaticScalarTy::I64,
                to: StaticScalarTy::I32,
                src: p1,
            },
            Ty::Static(StaticTy::I32),
        );
        let k = fb.const_i32(fi as i32);
        let a = fb.emit_val(
            Op::StaticBinary {
                op: StaticBinOp::Add,
                ty: StaticScalarTy::I32,
                lhs: p0,
                rhs: p1_32,
            },
            Ty::Static(StaticTy::I32),
        );
        let r = fb.emit_val(
            Op::StaticBinary {
                op: StaticBinOp::BitXor,
                ty: StaticScalarTy::I32,
                lhs: a,
                rhs: k,
            },
            Ty::Static(StaticTy::I32),
        );
        fb.ret(Some(r));
        let fid = fb.finish();
        pm.functions[fid.index()].modifiers = Modifiers::PUBLIC | Modifiers::STATIC;
        pm.functions[fid.index()].sig = Some(Signature {
            return_ty: Some(Ty::Static(StaticTy::I32)),
            param_tys: ptys.to_vec(),
        });
    }
    assert!(verify_module(&pm).is_ok());

    let reference_file = lower_module(&pm, Version::new(0, 1, 0, 7)).unwrap();
    let reference_bytes = encode(&reference_file).unwrap();
    let reference_decoded = decode(&reference_bytes).unwrap();
    let lifted_pm = lift_static_file(&reference_decoded).unwrap();
    assert!(verify_module(&lifted_pm).is_ok());
    let reference_rewritten_bytes =
        encode(&rewrite_file(&lifted_pm, &reference_decoded, LowerOptions::default()).unwrap())
            .unwrap();

    for _ in 0..4 {
        let f_standalone = lower_module(&pm, Version::new(0, 1, 0, 7)).unwrap();
        assert_eq!(encode(&f_standalone).unwrap(), reference_bytes);

        let f_rewritten =
            rewrite_file(&lifted_pm, &reference_decoded, LowerOptions::default()).unwrap();
        assert_eq!(encode(&f_rewritten).unwrap(), reference_rewritten_bytes);
    }
}

#[test]
fn virtual_calls_instance_proto_this_stripping_all_12_array_widths_and_union_prop_preference() {
    let mut m = Module::with_dialect(Dialect::StaticArkTS);

    let glob_sym = m.sym.intern("Lcom/example/ETSGLOBAL;");
    let mut glob_cls = ClassData::new(glob_sym, glob_sym);
    glob_cls.modifiers = Modifiers::PUBLIC;
    glob_cls.source_lang = SourceLang::ArkTS;
    glob_cls.role = ClassRole::Global;
    let glob_cid = ClassId::new(0);
    m.classes.push(glob_cls);

    // Instance class `Widget` with non-static `<ctor>` + 1-arg and 5-arg virtual methods!
    let w_sym = m.sym.intern("Lcom/example/Widget;");
    let mut w_cls = ClassData::new(w_sym, w_sym);
    w_cls.modifiers = Modifiers::PUBLIC;
    w_cls.source_lang = SourceLang::ArkTS;
    let w_cid = ClassId::new(1);
    m.classes.push(w_cls);

    // `#stdlib.%%union_prop-val` record (`EtsLoadByName` / `EtsStoreByName` / `EtsCallByName`
    // MUST prefer this union-prop owner without synthesizing `L%%erek_byname;`!).
    let u_sym = m.sym.intern("L#stdlib/%%union_prop-val;");
    let mut u_cls = ClassData::new(u_sym, u_sym);
    u_cls.modifiers = Modifiers::PUBLIC | Modifiers::ABSTRACT | Modifiers::EXTERNAL;
    u_cls.source_lang = SourceLang::ArkTS;
    let fld_uval = m.sym.intern("uval");
    u_cls.fields.push(FieldData {
        name: fld_uval,
        ty: Ty::Static(StaticTy::I32),
        modifiers: Modifiers::PUBLIC | Modifiers::EXTERNAL,
        initial_value: None,
        annotations: Vec::new(),
    });
    let u_cid = ClassId::new(2);
    m.classes.push(u_cls);

    let mth_uop = m.sym.intern("uop");
    let mut uop_fd = FunctionData::with_dialect_and_modifiers(
        u_cid,
        mth_uop,
        FunctionKind::Function,
        Dialect::StaticArkTS,
        Modifiers::PUBLIC | Modifiers::ABSTRACT | Modifiers::EXTERNAL,
    );
    uop_fd.frame_abi = FrameAbi::for_static_arkts(false);
    uop_fd.sig = Some(Signature {
        return_ty: Some(Ty::Static(StaticTy::I32)),
        param_tys: vec![
            Ty::Static(StaticTy::Reference(u_cid)),
            Ty::Static(StaticTy::I32),
        ],
    });
    let uop_fid = FuncId::new(0);
    m.functions.push(uop_fd);
    m.classes[u_cid.index()].methods.push(uop_fid);

    // Array classes for all 12 `StaticElemTy` element types:
    let elem_specs: &[(&str, StaticElemTy)] = &[
        ("[Z", StaticElemTy::U1),
        ("[B", StaticElemTy::I8),
        ("[H", StaticElemTy::U8),
        ("[S", StaticElemTy::I16),
        ("[C", StaticElemTy::U16),
        ("[I", StaticElemTy::I32),
        ("[U", StaticElemTy::U32),
        ("[J", StaticElemTy::I64),
        ("[Q", StaticElemTy::U64),
        ("[F", StaticElemTy::F32),
        ("[D", StaticElemTy::F64),
        ("[Lcom/example/Widget;", StaticElemTy::Ref),
    ];
    let mut arr_cids = Vec::with_capacity(elem_specs.len());
    for &(desc, _) in elem_specs {
        let s = m.sym.intern(desc);
        let mut ac = ClassData::new(s, s);
        ac.modifiers = Modifiers::EXTERNAL;
        ac.source_lang = SourceLang::ArkTS;
        let acid = ClassId::new(m.classes.len() as u32);
        m.classes.push(ac);
        arr_cids.push(acid);
    }

    // `Widget.<ctor>(this, x: i32): void` (non-static: `Proto.params` MUST strip `this` -> len 1,
    // while `MethodBody.num_args` MUST include `this` -> 2!).
    let ctor_sym = m.sym.intern("<ctor>");
    let ctor_ptys = [
        Ty::Static(StaticTy::Reference(w_cid)),
        Ty::Static(StaticTy::I32),
    ];
    let mut ctor_b = FuncBuilder::in_class(
        &mut m,
        w_cid,
        ctor_sym,
        FunctionKind::Constructor,
        Dialect::StaticArkTS,
        FrameAbi::for_static_arkts(false),
        &ctor_ptys,
    );
    ctor_b.ret(None);
    let ctor_fid = ctor_b.finish();
    m.functions[ctor_fid.index()].modifiers = Modifiers::PUBLIC;
    m.functions[ctor_fid.index()].sig = Some(Signature {
        return_ty: Some(Ty::Static(StaticTy::Void)),
        param_tys: ctor_ptys.to_vec(),
    });

    // `Widget::compute5(this, a: i32, b: i32, c: i32, d: i32, e: i32): i32` (6 total args -> `CallVirtRange`!).
    let v5_sym = m.sym.intern("compute5");
    let v5_ptys = [
        Ty::Static(StaticTy::Reference(w_cid)),
        Ty::Static(StaticTy::I32),
        Ty::Static(StaticTy::I32),
        Ty::Static(StaticTy::I32),
        Ty::Static(StaticTy::I32),
        Ty::Static(StaticTy::I32),
    ];
    let mut v5_b = FuncBuilder::in_class(
        &mut m,
        w_cid,
        v5_sym,
        FunctionKind::Function,
        Dialect::StaticArkTS,
        FrameAbi::for_static_arkts(false),
        &v5_ptys,
    );
    let vp1 = v5_b.param(1).unwrap();
    let vp5 = v5_b.param(5).unwrap();
    let vsum = v5_b.emit_val(
        Op::StaticBinary {
            op: StaticBinOp::Add,
            ty: StaticScalarTy::I32,
            lhs: vp1,
            rhs: vp5,
        },
        Ty::Static(StaticTy::I32),
    );
    v5_b.ret(Some(vsum));
    let v5_fid = v5_b.finish();
    m.functions[v5_fid.index()].modifiers = Modifiers::PUBLIC;
    m.functions[v5_fid.index()].sig = Some(Signature {
        return_ty: Some(Ty::Static(StaticTy::I32)),
        param_tys: v5_ptys.to_vec(),
    });

    // `ETSGLOBAL::driver(n: i32): i32` exercising all 12 array types, `Initobj`, `CallVirtRange`,
    // and `#stdlib.%%union_prop-val` resolution!
    let drv_sym = m.sym.intern("driver");
    let drv_ptys = [Ty::Static(StaticTy::I32)];
    let mut db = FuncBuilder::in_class(
        &mut m,
        glob_cid,
        drv_sym,
        FunctionKind::Function,
        Dialect::StaticArkTS,
        FrameAbi::for_static_arkts(true),
        &drv_ptys,
    );
    let n = db.param(0).unwrap();
    let w_obj = db.emit_val(
        Op::NewObject { class: w_cid },
        Ty::Static(StaticTy::Reference(w_cid)),
    );
    let _ = db.emit_val(
        Op::CallStatic {
            callee: ctor_fid,
            args: Box::new([w_obj, n]),
        },
        Ty::Static(StaticTy::Void),
    );
    let v_res = db.emit_val(
        Op::CallVirt {
            callee: v5_fid,
            receiver: w_obj,
            args: Box::new([n, n, n, n, n]),
        },
        Ty::Static(StaticTy::I32),
    );

    let idx0 = db.const_i32(0);
    let len1 = db.const_i32(1);
    let mut total = v_res;

    for (i, &(_, elem_ty)) in elem_specs.iter().enumerate() {
        let acid = arr_cids[i];
        let arr = db.emit_val(
            Op::NewArray {
                array_class: acid,
                len: len1,
            },
            Ty::Static(StaticTy::Reference(acid)),
        );
        let (store_val, load_ty) = match elem_ty {
            StaticElemTy::U1 => (db.const_bool(true), Ty::Static(StaticTy::U1)),
            StaticElemTy::I8 => (
                db.emit_val(
                    Op::StaticCast {
                        from: StaticScalarTy::I32,
                        to: StaticScalarTy::I8,
                        src: n,
                    },
                    Ty::Static(StaticTy::I8),
                ),
                Ty::Static(StaticTy::I8),
            ),
            StaticElemTy::U8 => (
                db.emit_val(
                    Op::StaticCast {
                        from: StaticScalarTy::I32,
                        to: StaticScalarTy::U8,
                        src: n,
                    },
                    Ty::Static(StaticTy::U8),
                ),
                Ty::Static(StaticTy::U8),
            ),
            StaticElemTy::I16 => (
                db.emit_val(
                    Op::StaticCast {
                        from: StaticScalarTy::I32,
                        to: StaticScalarTy::I16,
                        src: n,
                    },
                    Ty::Static(StaticTy::I16),
                ),
                Ty::Static(StaticTy::I16),
            ),
            StaticElemTy::U16 => (
                db.emit_val(
                    Op::StaticCast {
                        from: StaticScalarTy::I32,
                        to: StaticScalarTy::U16,
                        src: n,
                    },
                    Ty::Static(StaticTy::U16),
                ),
                Ty::Static(StaticTy::U16),
            ),
            StaticElemTy::I32 => (n, Ty::Static(StaticTy::I32)),
            StaticElemTy::U32 => (
                db.emit_val(
                    Op::StaticCast {
                        from: StaticScalarTy::I32,
                        to: StaticScalarTy::U32,
                        src: n,
                    },
                    Ty::Static(StaticTy::U32),
                ),
                Ty::Static(StaticTy::U32),
            ),
            StaticElemTy::I64 => (db.const_val(Const::Int64(9)), Ty::Static(StaticTy::I64)),
            StaticElemTy::U64 => (db.const_val(Const::UInt64(11)), Ty::Static(StaticTy::U64)),
            StaticElemTy::F32 => (db.const_val(Const::float32(2.5)), Ty::Static(StaticTy::F32)),
            StaticElemTy::F64 => (db.const_f64(4.5), Ty::Static(StaticTy::F64)),
            StaticElemTy::Ref => (w_obj, Ty::Static(StaticTy::Reference(w_cid))),
        };
        let _ = db.emit_void(Op::StoreElem {
            arr,
            idx: idx0,
            val: store_val,
            elem_ty,
        });
        let _loaded = db.emit_val(
            Op::LoadElem {
                arr,
                idx: idx0,
                elem_ty,
            },
            load_ty,
        );
    }

    let _ = db.emit_void(Op::EtsStoreByName {
        obj: w_obj,
        field: fld_uval,
        val: total,
    });
    let uv = db.emit_val(
        Op::EtsLoadByName {
            obj: w_obj,
            field: fld_uval,
        },
        Ty::Static(StaticTy::I32),
    );
    total = db.emit_val(
        Op::EtsCallByName {
            receiver: w_obj,
            method: mth_uop,
            args: Box::new([uv]),
        },
        Ty::Static(StaticTy::I32),
    );
    db.ret(Some(total));
    let drv_fid = db.finish();
    m.functions[drv_fid.index()].modifiers = Modifiers::PUBLIC | Modifiers::STATIC;
    m.functions[drv_fid.index()].sig = Some(Signature {
        return_ty: Some(Ty::Static(StaticTy::I32)),
        param_tys: drv_ptys.to_vec(),
    });

    let vr = verify_module(&m);
    assert!(vr.is_ok(), "verify virtual+arrays module: {:?}", vr.errors);

    let file = lower_module(&m, Version::new(0, 1, 0, 7)).unwrap();

    // Verify `Proto` stripped `this` on `<ctor>` (1 formal arg, `num_args = 2`)
    // and `compute5` (5 formal args, `num_args = 6`), AND that `L%%erek_byname;`
    // was NOT synthesized because `L#stdlib/%%union_prop-val;` matched!
    assert!(
        file.strings.get("L%%erek_byname;").is_none(),
        "existing %%union_prop-* class must satisfy Ets*ByName without fallback stub"
    );
    let w_sid = file.strings.get("Lcom/example/Widget;").unwrap();
    let w_file_cls = &file.classes[&w_sid];
    assert_eq!(w_file_cls.methods[0].arg_types.len(), 1);
    assert_eq!(w_file_cls.methods[0].body.as_ref().unwrap().num_args, 2);
    assert_eq!(w_file_cls.methods[1].arg_types.len(), 5);
    assert_eq!(w_file_cls.methods[1].body.as_ref().unwrap().num_args, 6);

    let bytes = encode(&file).unwrap();
    let _ = roundtrip_rewrite_and_verify(&bytes);
}

#[test]
fn forensic_dyn_bank_and_wide_string_switch_domains_roundtrip() {
    // 1. Forensic `.dyn` register bank (`LdaiDyn`, `FldaiDyn`, `StaDyn`, `MovDyn`, `LdaDyn`)
    //    inside a static `.abc` method round-trips through `RegKind::Dyn`!
    let mut sb = StaticAbcBuilder::with_version(Version::new(0, 1, 0, 7));
    let glob = sb.add_class("Lcom/example/ETSGLOBAL;", AccessFlags::PUBLIC);
    let p_any = sb.add_proto(StaticType::Tagged, &[StaticType::I32]);
    let m_dyn = sb.add_method(
        glob,
        "forensicDyn",
        p_any,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
    );
    use erek_abc::isa::Label;
    sb.method_set_body(
        m_dyn,
        2,
        1,
        &[
            S::Lda(Reg(2)),
            S::Jeqz(Label(5)),
            S::LdaiDyn(Imm(77)),
            S::StaDyn(Reg(0)),
            S::Jmp(Label(7)),
            S::FldaiDyn(Imm(2.5f64.to_bits() as i64)),
            S::StaDyn(Reg(0)),
            S::MovDyn(Reg(1), Reg(0)),
            S::LdaDyn(Reg(1)),
            S::ReturnObj,
        ],
    )
    .unwrap();
    let dyn_bytes = sb.finalize().unwrap();
    let dyn_file = decode(&dyn_bytes).unwrap();
    let lifted_dyn = lift_static_file(&dyn_file).unwrap();
    let dyn_fid = find_static_func(&lifted_dyn, "Lcom/example/ETSGLOBAL;", "forensicDyn");
    let dyn_layout = lower_static_function(&lifted_dyn, dyn_fid).unwrap();
    assert!(
        dyn_layout
            .bytecodes
            .iter()
            .any(|bc| matches!(bc, S::LdaiDyn(_))),
        "forensic LdaiDyn must lower back to LdaiDyn"
    );
    assert!(
        dyn_layout
            .bytecodes
            .iter()
            .any(|bc| matches!(bc, S::FldaiDyn(_))),
        "forensic FldaiDyn must lower back to FldaiDyn"
    );
    let _ = roundtrip_rewrite_and_verify(&dyn_bytes);

    // 2. `Op::Switch` across `Int64`, `Float64`, and `String` / `Null` discriminants!
    let mut m = Module::with_dialect(Dialect::StaticArkTS);
    let cls_sym = m.sym.intern("Lcom/example/SwitchDomains;");
    let mut cls = ClassData::new(cls_sym, cls_sym);
    cls.modifiers = Modifiers::PUBLIC;
    cls.source_lang = SourceLang::ArkTS;
    cls.role = ClassRole::Global;
    let cid = ClassId::new(0);
    m.classes.push(cls);

    let str_sym = m.sym.intern("Lstd/core/String;");
    let mut str_cls = ClassData::new(str_sym, str_sym);
    str_cls.modifiers = Modifiers::EXTERNAL;
    str_cls.source_lang = SourceLang::ArkTS;
    let str_cid = ClassId::new(1);
    m.classes.push(str_cls);

    let fn_sym = m.sym.intern("switchStringAndI64");
    let ptys = [
        Ty::Static(StaticTy::I64),
        Ty::Static(StaticTy::Reference(str_cid)),
    ];
    let mut fb = FuncBuilder::in_class(
        &mut m,
        cid,
        fn_sym,
        FunctionKind::Function,
        Dialect::StaticArkTS,
        FrameAbi::for_static_arkts(true),
        &ptys,
    );
    let p_i64 = fb.param(0).unwrap();
    let p_str = fb.param(1).unwrap();
    let c_a = fb.new_block();
    let c_b = fb.new_block();
    let str_sw = fb.new_block();
    let s_hit = fb.new_block();
    let s_null = fb.new_block();
    let s_def = fb.new_block();

    let k_i64_1 = fb.module_mut().consts.intern(Const::Int64(100_000_000_000));
    let k_i64_2 = fb.module_mut().consts.intern(Const::Int64(-42));
    let _ = fb.emit_void(Op::Switch(Box::new(SwitchData {
        discriminant: p_i64,
        cases: vec![SwitchCase::new(k_i64_1, c_a), SwitchCase::new(k_i64_2, c_b)],
        default_dest: str_sw,
    })));

    fb.switch_to_block(c_a);
    let ra = fb.const_i32(1);
    fb.ret(Some(ra));

    fb.switch_to_block(c_b);
    let rb = fb.const_i32(2);
    fb.ret(Some(rb));

    fb.switch_to_block(str_sw);
    let ok_sym = fb.module_mut().sym.intern("ok");
    let k_str = fb.module_mut().consts.intern(Const::String(ok_sym));
    let k_null = fb.module_mut().consts.intern(Const::Null);
    let _ = fb.emit_void(Op::Switch(Box::new(SwitchData {
        discriminant: p_str,
        cases: vec![
            SwitchCase::new(k_null, s_null),
            SwitchCase::new(k_str, s_hit),
        ],
        default_dest: s_def,
    })));

    fb.switch_to_block(s_null);
    let rn = fb.const_i32(0);
    fb.ret(Some(rn));

    fb.switch_to_block(s_hit);
    let rh = fb.const_i32(3);
    fb.ret(Some(rh));

    fb.switch_to_block(s_def);
    let rd = fb.const_i32(4);
    fb.ret(Some(rd));

    let sw_fid = fb.finish();
    m.functions[sw_fid.index()].modifiers = Modifiers::PUBLIC | Modifiers::STATIC;
    m.functions[sw_fid.index()].sig = Some(Signature {
        return_ty: Some(Ty::Static(StaticTy::I32)),
        param_tys: ptys.to_vec(),
    });
    assert!(verify_module(&m).is_ok());

    let file = lower_module(&m, Version::new(0, 1, 0, 7)).unwrap();
    let bytes = encode(&file).unwrap();
    let _ = roundtrip_rewrite_and_verify(&bytes);
}

#[test]
fn same_name_and_type_static_vs_instance_fields_do_not_collide_on_rewrite() {
    // Regression for `etsstdlib.abc` classes declaring both `static x: T` and
    // instance `x: T` on the same class: both `(static first, instance second)`
    // and `(instance first, static second)` orders must stay strictly distinct
    // across `lower_module`, `lower_module_bodies`, `rewrite_file_owned`,
    // `encode`, `decode`, and `lift_static_file` (`FieldStaticMismatch` guard).
    let mut b = StaticAbcBuilder::with_version(Version::new(0, 1, 0, 7));
    let dual_cls = b.add_class("Lcom/example/DualFields;", AccessFlags::PUBLIC);

    // Pair 1 (`x: i32`): static field declared FIRST, instance field SECOND.
    let f_x_static = b.add_field(
        dual_cls,
        "x",
        StaticType::I32,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
        Some(StaticFieldInit::I32(10)),
    );
    let f_x_inst = b.add_field(dual_cls, "x", StaticType::I32, AccessFlags::PUBLIC, None);

    // Pair 2 (`y: i64`): instance field declared FIRST, static field SECOND.
    let f_y_inst = b.add_field(dual_cls, "y", StaticType::I64, AccessFlags::PUBLIC, None);
    let f_y_static = b.add_field(
        dual_cls,
        "y",
        StaticType::I64,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
        Some(StaticFieldInit::I64(99)),
    );

    let p_ctor = b.add_proto(StaticType::Void, &[]);
    let m_ctor = b.add_method(
        dual_cls,
        "<ctor>",
        p_ctor,
        AccessFlags::PUBLIC | AccessFlags::CONSTRUCTOR,
    );
    b.method_set_body(m_ctor, 0, 1, &[S::ReturnVoid]).unwrap();

    let p_touch = b.add_proto(StaticType::I32, &[StaticType::I32, StaticType::I64]);
    let m_touch = b.add_method(dual_cls, "touchBoth", p_touch, AccessFlags::PUBLIC);
    // `num_vregs = 2` (`v0`, `v1`), `num_args = 3` (`v2 = this`, `v3 = dx`, `v4 = dy`).
    b.method_set_body(
        m_touch,
        2,
        3,
        &[
            // Read/write both `static x` and instance `this.x`:
            S::Ldstatic(f_x_static.entity_id()),
            S::Add2(Reg(3)),
            S::Ststatic(f_x_static.entity_id()),
            S::Stobj(Reg(2), f_x_inst.entity_id()),
            S::Ldobj(Reg(2), f_x_inst.entity_id()),
            S::Sta(Reg(0)),
            // Read/write both `static y` and instance `this.y`:
            S::LdstaticWide(f_y_static.entity_id()),
            S::Add2Wide(Reg(4)),
            S::StstaticWide(f_y_static.entity_id()),
            S::StobjWide(Reg(2), f_y_inst.entity_id()),
            S::LdobjWide(Reg(2), f_y_inst.entity_id()),
            S::I64toi32,
            S::Add2(Reg(0)),
            S::Return,
        ],
    )
    .unwrap();

    let base_bytes = b.finalize().unwrap();
    let (_, relifted) = roundtrip_rewrite_and_verify(&base_bytes);

    // Also verify standalone `lower_module` round-trips without field-static aliasing.
    let standalone_file = lower_module(&relifted, Version::new(0, 1, 0, 7)).unwrap();
    let standalone_bytes = encode(&standalone_file).unwrap();
    let _ = roundtrip_rewrite_and_verify(&standalone_bytes);
}

#[test]
fn cascading_call_window_and_low_scratch_shifts_do_not_clobber_live_locals() {
    // Regression for `etsstdlib.abc` `Lstd/core/Map;::rehash`:
    // 1. `rehashCascade`: Attempt 0 (`prefix = 0`) has a 2-arg call using parameter
    //    registers `>= 16` and a 3-arg call whose highest local argument sits at
    //    `v14` (`<= 15`), while `sentinel = 777` sits at the lowest colored local
    //    slot and stays live until `return`. Reserving a 2-slot window shifts `v14`
    //    to `v16`, promoting the 3-arg call to `CallRange`; the fixpoint allocator
    //    must expand `call_window_len` to `3` so `sentinel` is colored at `v3` and
    //    never clobbered by `v0..v3` window setup.
    // 2. `doubleCascade`: `(scratch=false, win=0) -> (false, 2) -> (true, 2) -> (true, 4)`:
    //    reserving the 2-slot window shifts a `StoreElem` `u4` operand across `16`
    //    (activating `low_scratch` `+3`), which in turn shifts a 4-arg call's `v11`
    //    operand across `16` (expanding `call_window_len` to `4`).
    // 3. `deadAllocPreservesLocals`: unused `NewObject` and `NewArray` results must
    //    target reserved low scratch `v0` without overwriting live locals or `len`.
    let mut m = Module::with_dialect(Dialect::StaticArkTS);
    let cls_sym = m.sym.intern("Lcom/example/RehashCascade;");
    let mut cls = ClassData::new(cls_sym, cls_sym);
    cls.modifiers = Modifiers::PUBLIC;
    cls.source_lang = SourceLang::ArkTS;
    cls.role = ClassRole::Global;
    let cid = ClassId::new(0);
    m.classes.push(cls);

    let box_sym = m.sym.intern("Lcom/example/DummyBox;");
    let mut box_cls = ClassData::new(box_sym, box_sym);
    box_cls.modifiers = Modifiers::PUBLIC;
    box_cls.source_lang = SourceLang::ArkTS;
    let box_cid = ClassId::new(1);
    m.classes.push(box_cls);

    let arr_sym = m.sym.intern("[I");
    let mut arr_cls = ClassData::new(arr_sym, arr_sym);
    arr_cls.modifiers = Modifiers::EXTERNAL;
    arr_cls.source_lang = SourceLang::ArkTS;
    let arr_cid = ClassId::new(2);
    m.classes.push(arr_cls);

    let make_void_helper = |m: &mut Module, name: &str, arity: usize| -> FuncId {
        let sym = m.sym.intern(name);
        let ptys = vec![Ty::Static(StaticTy::I32); arity];
        let mut hb = FuncBuilder::in_class(
            m,
            cid,
            sym,
            FunctionKind::Function,
            Dialect::StaticArkTS,
            FrameAbi::for_static_arkts(true),
            &ptys,
        );
        hb.ret(None);
        let fid = hb.finish();
        m.functions[fid.index()].modifiers = Modifiers::PUBLIC | Modifiers::STATIC;
        m.functions[fid.index()].sig = Some(Signature {
            return_ty: Some(Ty::Static(StaticTy::Void)),
            param_tys: ptys,
        });
        fid
    };

    let consume1 = make_void_helper(&mut m, "consume1", 1);
    let alloc_buckets2 = make_void_helper(&mut m, "allocDataAndBuckets", 2);
    let set_next3 = make_void_helper(&mut m, "setNextByIdx", 3);
    let link4 = make_void_helper(&mut m, "linkBucket4", 4);

    // ── Case 1: `Map::rehash` exact 2-arg -> 3-arg window cascade ────────────
    let rehash_sym = m.sym.intern("rehashCascade");
    let rehash_ptys = vec![Ty::Static(StaticTy::I32); 2];
    let mut rb = FuncBuilder::in_class(
        &mut m,
        cid,
        rehash_sym,
        FunctionKind::Function,
        Dialect::StaticArkTS,
        FrameAbi::for_static_arkts(true),
        &rehash_ptys,
    );
    let p0 = rb.param(0).unwrap();
    let p1 = rb.param(1).unwrap();

    // Colored first (right after any reserved prefix) and kept live until `ret`.
    let sentinel = rb.const_i32(777);

    // 15 more simultaneously live locals -> on Attempt 0 (`prefix = 0`),
    // `sentinel` = `v0`, `locals[0..15]` = `v1..v15`, `p0` = `v16`, `p1` = `v17`.
    let mut locals = Vec::with_capacity(15);
    for i in 0..15i32 {
        let imm = rb.const_i32(i + 1);
        let v = rb.emit_val(
            Op::StaticBinary {
                op: StaticBinOp::Add,
                ty: StaticScalarTy::I32,
                lhs: p0,
                rhs: imm,
            },
            Ty::Static(StaticTy::I32),
        );
        locals.push(v);
    }

    // 2-arg call with `p0 = v16, p1 = v17` (`>= 16` on Attempt 0).
    let _ = rb.emit_val(
        Op::CallStatic {
            callee: alloc_buckets2,
            args: Box::new([p0, p1]),
        },
        Ty::Static(StaticTy::Void),
    );

    // 3-arg call with `locals[13]` (`v14` on Attempt 0 -> shifts to `v16` after `+2` window!).
    let _ = rb.emit_val(
        Op::CallStatic {
            callee: set_next3,
            args: Box::new([locals[3], locals[9], locals[13]]),
        },
        Ty::Static(StaticTy::Void),
    );

    // Keep all 15 locals live across both calls.
    let mut sum = locals[0];
    for &v in &locals[1..] {
        sum = rb.emit_val(
            Op::StaticBinary {
                op: StaticBinOp::Add,
                ty: StaticScalarTy::I32,
                lhs: sum,
                rhs: v,
            },
            Ty::Static(StaticTy::I32),
        );
    }
    let _ = rb.emit_val(
        Op::CallStatic {
            callee: consume1,
            args: Box::new([sum]),
        },
        Ty::Static(StaticTy::Void),
    );
    rb.ret(Some(sentinel));
    let rehash_fid = rb.finish();
    m.functions[rehash_fid.index()].modifiers = Modifiers::PUBLIC | Modifiers::STATIC;
    m.functions[rehash_fid.index()].sig = Some(Signature {
        return_ty: Some(Ty::Static(StaticTy::I32)),
        param_tys: rehash_ptys,
    });

    // ── Case 2: 4-step cascade `(false, 0) -> (false, 2) -> (true, 2) -> (true, 4)` ─
    let dbl_sym = m.sym.intern("doubleCascade");
    let dbl_ptys = vec![
        Ty::Static(StaticTy::Reference(arr_cid)),
        Ty::Static(StaticTy::I32),
        Ty::Static(StaticTy::I32),
    ];
    let mut db = FuncBuilder::in_class(
        &mut m,
        cid,
        dbl_sym,
        FunctionKind::Function,
        Dialect::StaticArkTS,
        FrameAbi::for_static_arkts(true),
        &dbl_ptys,
    );
    let d_arr = db.param(0).unwrap();
    let d_p1 = db.param(1).unwrap();
    let d_p2 = db.param(2).unwrap();
    let d_sentinel = db.const_i32(888);

    let mut d_locals = Vec::with_capacity(15);
    for i in 0..15i32 {
        let imm = db.const_i32(i + 1);
        let v = db.emit_val(
            Op::StaticBinary {
                op: StaticBinOp::Add,
                ty: StaticScalarTy::I32,
                lhs: d_p1,
                rhs: imm,
            },
            Ty::Static(StaticTy::I32),
        );
        d_locals.push(v);
    }

    // Attempt 0 (`prefix = 0`): `d_p1, d_p2 >= 16` -> `win = 2`.
    let _ = db.emit_val(
        Op::CallStatic {
            callee: alloc_buckets2,
            args: Box::new([d_p1, d_p2]),
        },
        Ty::Static(StaticTy::Void),
    );
    // Attempt 1 (`prefix = 2`): `d_locals[13]` (`v14 -> v16`) in `StoreElem` (`u4`)
    // plus `d_arr >= 16` -> activates `low_scratch` (`+3`, `prefix = 5`).
    // Use `d_locals[13]` for `idx` on a local array so `d_arr` isn't already `>= 16` on Attempt 0!
    let small_len = db.const_i32(4);
    let local_arr = db.emit_val(
        Op::NewArray {
            array_class: arr_cid,
            len: small_len,
        },
        Ty::Static(StaticTy::Reference(arr_cid)),
    );
    let _ = db.emit_void(Op::StoreElem {
        arr: local_arr,
        idx: d_locals[12], // ~v14 on Attempt 0, >= 16 on Attempt 1!
        val: d_locals[0],
        elem_ty: StaticElemTy::I32,
    });
    // Attempt 2 (`prefix = 5`): `d_locals[10]` (`~v11` on Attempt 0, `~v13 < 16` on Attempt 1,
    // `>= 16` on Attempt 2!) in a 4-arg call -> expands `win` from `2` to `4`!
    let _ = db.emit_val(
        Op::CallStatic {
            callee: link4,
            args: Box::new([d_locals[1], d_locals[2], d_locals[3], d_locals[10]]),
        },
        Ty::Static(StaticTy::Void),
    );

    let mut d_sum = db.emit_val(Op::ArrayLen { arr: d_arr }, Ty::Static(StaticTy::I32));
    for &v in &d_locals {
        d_sum = db.emit_val(
            Op::StaticBinary {
                op: StaticBinOp::Add,
                ty: StaticScalarTy::I32,
                lhs: d_sum,
                rhs: v,
            },
            Ty::Static(StaticTy::I32),
        );
    }
    let _ = db.emit_val(
        Op::CallStatic {
            callee: consume1,
            args: Box::new([d_sum]),
        },
        Ty::Static(StaticTy::Void),
    );
    db.ret(Some(d_sentinel));
    let dbl_fid = db.finish();
    m.functions[dbl_fid.index()].modifiers = Modifiers::PUBLIC | Modifiers::STATIC;
    m.functions[dbl_fid.index()].sig = Some(Signature {
        return_ty: Some(Ty::Static(StaticTy::I32)),
        param_tys: dbl_ptys,
    });

    // ── Case 3: Unused `NewObject` / `NewArray` must not clobber live `v0` / `len` ─
    let dead_sym = m.sym.intern("deadAllocPreservesLocals");
    let dead_ptys = vec![Ty::Static(StaticTy::I32)];
    let mut ab = FuncBuilder::in_class(
        &mut m,
        cid,
        dead_sym,
        FunctionKind::Function,
        Dialect::StaticArkTS,
        FrameAbi::for_static_arkts(true),
        &dead_ptys,
    );
    let a_len = ab.param(0).unwrap();
    let a_sentinel = ab.const_i32(999);
    let _dead_obj = ab.emit_val(
        Op::NewObject { class: box_cid },
        Ty::Static(StaticTy::Reference(box_cid)),
    );
    let _dead_arr = ab.emit_val(
        Op::NewArray {
            array_class: arr_cid,
            len: a_len,
        },
        Ty::Static(StaticTy::Reference(arr_cid)),
    );
    let _ = ab.emit_val(
        Op::CallStatic {
            callee: consume1,
            args: Box::new([a_len]),
        },
        Ty::Static(StaticTy::Void),
    );
    ab.ret(Some(a_sentinel));
    let dead_fid = ab.finish();
    m.functions[dead_fid.index()].modifiers = Modifiers::PUBLIC | Modifiers::STATIC;
    m.functions[dead_fid.index()].sig = Some(Signature {
        return_ty: Some(Ty::Static(StaticTy::I32)),
        param_tys: dead_ptys,
    });

    assert!(verify_module(&m).is_ok());

    let rehash_layout = lower_static_function(&m, rehash_fid).expect("lower rehashCascade");
    assert!(encode_static(&rehash_layout.bytecodes).is_ok());
    // `rehashCascade` must emit `CallRange` for both `allocDataAndBuckets` (2 args)
    // and the promoted `setNextByIdx` (3 args), and the returned register loaded
    // right before `Return` must be `>= 3` (strictly outside `v0..v3` window!).
    let range_bases: Vec<u16> = rehash_layout
        .bytecodes
        .iter()
        .filter_map(|bc| match bc {
            S::CallRange(_, Reg(wb)) => Some(*wb),
            _ => None,
        })
        .collect();
    assert!(
        range_bases.len() >= 2,
        "expected >= 2 CallRange ops in rehashCascade, got {:?}",
        rehash_layout.bytecodes
    );
    let ret_lda_reg = rehash_layout
        .bytecodes
        .windows(2)
        .find_map(|w| match w {
            [S::Lda(Reg(r)), S::Return] => Some(*r),
            _ => None,
        })
        .expect("expected Lda(Reg(sentinel)); Return at end of rehashCascade");
    assert!(
        ret_lda_reg >= range_bases[0] + 3,
        "sentinel register v{ret_lda_reg} overlapped 3-arg call_window starting at v{}! bytecodes: {:?}",
        range_bases[0],
        rehash_layout.bytecodes
    );

    // Full container encode -> decode -> Braun-SSA relift -> verify_module:
    // if any call_window or dead-alloc scratch clobbered `sentinel`, Braun SSA
    // relifting would reconstruct the clobbering value instead of `777`/`888`/`999`!
    let file = lower_module(&m, Version::new(0, 1, 0, 7)).unwrap();
    let bytes = encode(&file).unwrap();
    let (_, relifted) = roundtrip_rewrite_and_verify(&bytes);

    let assert_returns_const_i32 = |name: &str, expected: i32| {
        let f = relifted
            .functions
            .iter()
            .find(|f| relifted.sym.resolve(f.name) == Some(name))
            .unwrap_or_else(|| panic!("missing relifted function {name}"));
        let mut found_ret = false;
        for &bb in &f.blocks {
            let blk = relifted.block(bb).unwrap();
            for &iid in &blk.insts {
                let inst = relifted.inst(iid).unwrap();
                if let Op::Return {
                    value: Some(ret_val),
                } = inst.op
                {
                    found_ret = true;
                    let cid = match relifted.value(ret_val).unwrap().def {
                        erek_ir::ValueDef::Const(c) => Some(c),
                        erek_ir::ValueDef::Inst(def_iid) => match relifted.inst(def_iid).unwrap().op
                        {
                            Op::LoadConst(c) => Some(c),
                            ref other => panic!(
                                "{name} return value was clobbered by {other:?} instead of Const({expected})!"
                            ),
                        },
                        other => panic!(
                            "{name} return value came from {other:?} instead of Const({expected})!"
                        ),
                    }
                    .unwrap();
                    assert_eq!(
                        relifted.consts.get(cid),
                        Some(erek_ir::ConstView::Int32(expected as u32)),
                        "{name} returned wrong constant after round-trip"
                    );
                }
            }
        }
        assert!(found_ret, "{name} had no Op::Return");
    };

    assert_returns_const_i32("rehashCascade", 777);
    assert_returns_const_i32("doubleCascade", 888);
    assert_returns_const_i32("deadAllocPreservesLocals", 999);
}

#[test]
fn signed_vs_unsigned_div_rem_u1_mask_and_opt_const_eval_parity() {
    // Covers:
    // - `P2-1`: `(StaticBinOp::Div | Rem, StaticScalarTy::U32 | U64)` are SIGNED
    //   (`Div2`/`Divi`, `Mod2`/`Modi`, `Div2Wide`, `Mod2Wide`), matching
    //   `erek_opt::const_eval` (`Div(U32, 0xFFFF_FFFE, 2) == 0xFFFF_FFFF`), while
    //   `(StaticBinOp::UDiv | URem, _)` are UNSIGNED (`Divu2*`, `Modu2*`).
    // - `P3-2`: `StaticScalarTy::U1` arithmetic/bitwise narrowing emits `Andi(Imm(1))`
    //   (`~1 & 1 == 0`, `(1 + 1) & 1 == 0`) rather than `I32tou1` (`!= 0`), while
    //   explicit `StaticCast(*, U1)` continues to emit `I32tou1`.
    let mut m = Module::with_dialect(Dialect::StaticArkTS);
    let cls_sym = m.sym.intern("Lcom/example/DivRemU1;");
    let mut cls = ClassData::new(cls_sym, cls_sym);
    cls.modifiers = Modifiers::PUBLIC;
    cls.source_lang = SourceLang::ArkTS;
    cls.role = ClassRole::Global;
    let cid = ClassId::new(0);
    m.classes.push(cls);

    // 1. Runtime `(u32, u32, u64, u64, u1)` op selection checks (`P2-1` + `P3-2`).
    let fn_sym = m.sym.intern("divRemAndU1Ops");
    let ptys = vec![
        Ty::Static(StaticTy::U32),
        Ty::Static(StaticTy::U32),
        Ty::Static(StaticTy::U64),
        Ty::Static(StaticTy::U64),
        Ty::Static(StaticTy::U1),
    ];
    let mut fb = FuncBuilder::in_class(
        &mut m,
        cid,
        fn_sym,
        FunctionKind::Function,
        Dialect::StaticArkTS,
        FrameAbi::for_static_arkts(true),
        &ptys,
    );
    let u32_a = fb.param(0).unwrap();
    let u32_b = fb.param(1).unwrap();
    let u64_a = fb.param(2).unwrap();
    let u64_b = fb.param(3).unwrap();
    let u1_x = fb.param(4).unwrap();

    // Signed `Div`/`Rem` on `U32` and `U64` (plus immediate `Div`/`Rem` on `U32`).
    let sdiv32 = fb.emit_val(
        Op::StaticBinary {
            op: StaticBinOp::Div,
            ty: StaticScalarTy::U32,
            lhs: u32_a,
            rhs: u32_b,
        },
        Ty::Static(StaticTy::U32),
    );
    let srem32 = fb.emit_val(
        Op::StaticBinary {
            op: StaticBinOp::Rem,
            ty: StaticScalarTy::U32,
            lhs: sdiv32,
            rhs: u32_b,
        },
        Ty::Static(StaticTy::U32),
    );
    let c2 = fb.const_val(Const::Int32(2));
    let sdiv32_imm = fb.emit_val(
        Op::StaticBinary {
            op: StaticBinOp::Div,
            ty: StaticScalarTy::U32,
            lhs: srem32,
            rhs: c2,
        },
        Ty::Static(StaticTy::U32),
    );
    let udiv32 = fb.emit_val(
        Op::StaticBinary {
            op: StaticBinOp::UDiv,
            ty: StaticScalarTy::U32,
            lhs: sdiv32_imm,
            rhs: u32_b,
        },
        Ty::Static(StaticTy::U32),
    );
    let urem32 = fb.emit_val(
        Op::StaticBinary {
            op: StaticBinOp::URem,
            ty: StaticScalarTy::U32,
            lhs: udiv32,
            rhs: u32_b,
        },
        Ty::Static(StaticTy::U32),
    );

    let sdiv64 = fb.emit_val(
        Op::StaticBinary {
            op: StaticBinOp::Div,
            ty: StaticScalarTy::U64,
            lhs: u64_a,
            rhs: u64_b,
        },
        Ty::Static(StaticTy::U64),
    );
    let srem64 = fb.emit_val(
        Op::StaticBinary {
            op: StaticBinOp::Rem,
            ty: StaticScalarTy::U64,
            lhs: sdiv64,
            rhs: u64_b,
        },
        Ty::Static(StaticTy::U64),
    );
    let udiv64 = fb.emit_val(
        Op::StaticBinary {
            op: StaticBinOp::UDiv,
            ty: StaticScalarTy::U64,
            lhs: srem64,
            rhs: u64_b,
        },
        Ty::Static(StaticTy::U64),
    );
    let urem64 = fb.emit_val(
        Op::StaticBinary {
            op: StaticBinOp::URem,
            ty: StaticScalarTy::U64,
            lhs: udiv64,
            rhs: u64_b,
        },
        Ty::Static(StaticTy::U64),
    );
    let u64_low = fb.emit_val(
        Op::StaticCast {
            from: StaticScalarTy::U64,
            to: StaticScalarTy::U32,
            src: urem64,
        },
        Ty::Static(StaticTy::U32),
    );

    // `U1` bitwise complement & modular add must narrow via `Andi(Imm(1))`, not `I32tou1`.
    let u1_not = fb.emit_val(
        Op::StaticUnary {
            op: StaticUnOp::BitNot,
            ty: StaticScalarTy::U1,
            src: u1_x,
        },
        Ty::Static(StaticTy::U1),
    );
    let u1_add = fb.emit_val(
        Op::StaticBinary {
            op: StaticBinOp::Add,
            ty: StaticScalarTy::U1,
            lhs: u1_not,
            rhs: u1_x,
        },
        Ty::Static(StaticTy::U1),
    );
    let u1_as_u32 = fb.emit_val(
        Op::StaticCast {
            from: StaticScalarTy::U1,
            to: StaticScalarTy::U32,
            src: u1_add,
        },
        Ty::Static(StaticTy::U32),
    );

    let sum1 = fb.emit_val(
        Op::StaticBinary {
            op: StaticBinOp::Add,
            ty: StaticScalarTy::U32,
            lhs: urem32,
            rhs: u64_low,
        },
        Ty::Static(StaticTy::U32),
    );
    let sum2 = fb.emit_val(
        Op::StaticBinary {
            op: StaticBinOp::Add,
            ty: StaticScalarTy::U32,
            lhs: sum1,
            rhs: u1_as_u32,
        },
        Ty::Static(StaticTy::U32),
    );
    fb.ret(Some(sum2));
    let fid = fb.finish();
    m.functions[fid.index()].modifiers = Modifiers::PUBLIC | Modifiers::STATIC;
    m.functions[fid.index()].sig = Some(Signature {
        return_ty: Some(Ty::Static(StaticTy::U32)),
        param_tys: ptys,
    });

    // 2. Constant-folding agreement check with `erek_opt::optimize_module`:
    //    `Div(U32, 0xFFFF_FFFE, 2)` is signed `-2 / 2 == -1 == 0xFFFF_FFFF`.
    let fold_sym = m.sym.intern("foldSignedDivOnU32");
    let mut cb = FuncBuilder::in_class(
        &mut m,
        cid,
        fold_sym,
        FunctionKind::Function,
        Dialect::StaticArkTS,
        FrameAbi::for_static_arkts(true),
        &[],
    );
    let neg2_u32 = cb.const_val(Const::Int32(0xFFFF_FFFE));
    let two_u32 = cb.const_val(Const::Int32(2));
    let q_u32 = cb.emit_val(
        Op::StaticBinary {
            op: StaticBinOp::Div,
            ty: StaticScalarTy::U32,
            lhs: neg2_u32,
            rhs: two_u32,
        },
        Ty::Static(StaticTy::U32),
    );
    cb.ret(Some(q_u32));
    let fold_fid = cb.finish();
    m.functions[fold_fid.index()].modifiers = Modifiers::PUBLIC | Modifiers::STATIC;
    m.functions[fold_fid.index()].sig = Some(Signature {
        return_ty: Some(Ty::Static(StaticTy::U32)),
        param_tys: Vec::new(),
    });

    assert!(verify_module(&m).is_ok());

    let layout = lower_static_function(&m, fid).expect("lower divRemAndU1Ops");
    let bcs = &layout.bytecodes;
    assert!(
        bcs.iter().any(|bc| matches!(bc, S::Div2(_))),
        "Div(U32) must emit signed Div2: {bcs:?}"
    );
    assert!(
        bcs.iter().any(|bc| matches!(bc, S::Mod2(_))),
        "Rem(U32) must emit signed Mod2: {bcs:?}"
    );
    assert!(
        bcs.contains(&S::Divi(Imm(2))),
        "Div(U32, x, 2) must fuse to signed Divi(2): {bcs:?}"
    );
    assert!(
        bcs.iter().any(|bc| matches!(bc, S::Divu2(_))),
        "UDiv(U32) must emit unsigned Divu2: {bcs:?}"
    );
    assert!(
        bcs.iter().any(|bc| matches!(bc, S::Modu2(_))),
        "URem(U32) must emit unsigned Modu2: {bcs:?}"
    );
    assert!(
        bcs.iter().any(|bc| matches!(bc, S::Div2Wide(_))),
        "Div(U64) must emit signed Div2Wide: {bcs:?}"
    );
    assert!(
        bcs.iter().any(|bc| matches!(bc, S::Mod2Wide(_))),
        "Rem(U64) must emit signed Mod2Wide: {bcs:?}"
    );
    assert!(
        bcs.iter().any(|bc| matches!(bc, S::Divu2Wide(_))),
        "UDiv(U64) must emit unsigned Divu2Wide: {bcs:?}"
    );
    assert!(
        bcs.iter().any(|bc| matches!(bc, S::Modu2Wide(_))),
        "URem(U64) must emit unsigned Modu2Wide: {bcs:?}"
    );
    let andi_one_count = bcs.iter().filter(|&&bc| bc == S::Andi(Imm(1))).count();
    assert!(
        andi_one_count >= 2,
        "U1 BitNot and U1 Add must narrow via Andi(Imm(1)) (got {andi_one_count}): {bcs:?}"
    );
    assert!(
        !bcs.contains(&S::I32tou1),
        "U1 arithmetic/bitwise narrowing must not emit I32tou1: {bcs:?}"
    );

    // Unoptimized lowering of `foldSignedDivOnU32` emits signed `Divi(2)` (`-2 / 2 == -1`,
    // agreeing with `erek_opt::const_eval`), never unsigned `Divu2` (`0x7FFF_FFFF`).
    let unopt_fold = lower_static_function(&m, fold_fid).unwrap();
    assert!(
        unopt_fold.bytecodes.contains(&S::Divi(Imm(2)))
            && !unopt_fold
                .bytecodes
                .iter()
                .any(|bc| matches!(bc, S::Divu2(_))),
        "Div(U32, 0xFFFF_FFFE, 2) must lower to signed Divi(2), not Divu2: {:?}",
        unopt_fold.bytecodes
    );

    let file = lower_module(&m, Version::new(0, 1, 0, 7)).unwrap();
    let bytes = encode(&file).unwrap();
    let _ = roundtrip_rewrite_and_verify(&bytes);
}

#[test]
fn switch_acc_invalidation_unused_cmp_phi_splice_readonly_synth_call_and_any_call_this_fallback() {
    // Covers:
    // - `P2-2`: `Op::Switch` mixing `"a"` (`EtsStrictequals` clobbers `acc`) + `null`
    //   (`LdaObj(disc)` + `JeqzObj`) must invalidate `acc` at block exit so the
    //   single-predecessor `"a"` target block reloads `disc` (`LdaObj`) instead of
    //   returning the `i32` boolean left by `EtsStrictequals`!
    // - `P2-3`: Calling an appended synthetic `FuncId` in read-only
    //   `lower_module_bodies` returns `Err(LowerError::UntraceableEntity)`.
    // - `P3-1`: An unused standalone `Op::StaticCompare` immediately preceding
    //   `Op::Branch` with normal-edge phi copies must land `done_lbl` *before*
    //   the spliced phi-copy `Mov`, both when `Jmp` is kept and when `Jmp` falls through.
    // - `P3-3`: Untyped `Phi` joining `[Dyn, Bits32]` vs `[Bits32, Dyn]` resolves
    //   symmetrically to `RegKind::Obj` (`MovObj`), while `[Dyn, Dyn]` preserves `MovDyn`.
    // - `P3-6`: Non-adjacent / multi-use `Op::LoadProp { object: recv, name }`
    //   consumed by `Op::Call { kind: CallKind::Dynamic, this: Some(recv), .. }`
    //   lowers via `AnyCallThis0` / `AnyCallThisShort` / `AnyCallThisRange` (including
    //   1-arg promotion when `recv >= 16`).
    let mut m = Module::with_dialect(Dialect::StaticArkTS);
    let cls_sym = m.sym.intern("Lcom/example/ReviewRegressions;");
    let mut cls = ClassData::new(cls_sym, cls_sym);
    cls.modifiers = Modifiers::PUBLIC;
    cls.source_lang = SourceLang::ArkTS;
    cls.role = ClassRole::Global;
    let cid = ClassId::new(0);
    m.classes.push(cls);

    let str_sym = m.sym.intern("Lstd/core/String;");
    let mut str_cls = ClassData::new(str_sym, str_sym);
    str_cls.modifiers = Modifiers::EXTERNAL;
    str_cls.source_lang = SourceLang::ArkTS;
    let str_cid = ClassId::new(1);
    m.classes.push(str_cls);

    let obj_sym = m.sym.intern("Lstd/core/Object;");
    let mut obj_cls = ClassData::new(obj_sym, obj_sym);
    obj_cls.modifiers = Modifiers::EXTERNAL;
    obj_cls.source_lang = SourceLang::ArkTS;
    let obj_cid = ClassId::new(2);
    m.classes.push(obj_cls);

    // ── `P2-2`: Mixed `"a"` + `null` Switch feeding single-predecessor `disc` user ─
    let sw_sym = m.sym.intern("mixedStringAndNullSwitch");
    let str_ty = Ty::Static(StaticTy::Reference(str_cid));
    let sw_ptys = vec![str_ty.clone()];
    let mut sb = FuncBuilder::in_class(
        &mut m,
        cid,
        sw_sym,
        FunctionKind::Function,
        Dialect::StaticArkTS,
        FrameAbi::for_static_arkts(true),
        &sw_ptys,
    );
    let disc = sb.param(0).unwrap();
    let hit_a_bb = sb.new_block();
    let hit_null_bb = sb.new_block();
    let def_bb = sb.new_block();

    let a_sym = sb.module_mut().sym.intern("a");
    let k_a = sb.module_mut().consts.intern(Const::String(a_sym));
    let k_null = sb.module_mut().consts.intern(Const::Null);
    let _ = sb.emit_void(Op::Switch(Box::new(SwitchData {
        discriminant: disc,
        cases: vec![
            SwitchCase::new(k_a, hit_a_bb),
            SwitchCase::new(k_null, hit_null_bb),
        ],
        default_dest: def_bb,
    })));

    // Single-predecessor `"a"` target block immediately returns `disc` (`Obj`)!
    sb.switch_to_block(hit_a_bb);
    sb.ret(Some(disc));

    sb.switch_to_block(hit_null_bb);
    let fallback_s = sb.const_str("was_null");
    sb.ret(Some(fallback_s));

    sb.switch_to_block(def_bb);
    let other_s = sb.const_str("other");
    sb.ret(Some(other_s));

    let sw_fid = sb.finish();
    m.functions[sw_fid.index()].modifiers = Modifiers::PUBLIC | Modifiers::STATIC;
    m.functions[sw_fid.index()].sig = Some(Signature {
        return_ty: Some(str_ty.clone()),
        param_tys: sw_ptys,
    });

    // ── `P3-1`: Unused `StaticCompare` right before `Op::Branch` with phi copies ─
    let cmp_sym = m.sym.intern("unusedCompareBeforePhiBranch");
    let cmp_ptys = vec![Ty::Static(StaticTy::I32), Ty::Static(StaticTy::I32)];
    let mut pb = FuncBuilder::in_class(
        &mut m,
        cid,
        cmp_sym,
        FunctionKind::Function,
        Dialect::StaticArkTS,
        FrameAbi::for_static_arkts(true),
        &cmp_ptys,
    );
    let px = pb.param(0).unwrap();
    let py = pb.param(1).unwrap();
    let left_bb = pb.new_block();
    let right_bb = pb.new_block();
    let join_bb = pb.new_block();

    let cond = pb.emit_val(
        Op::StaticCompare {
            op: StaticCmpOp::Gt,
            ty: StaticCmpTy::I32,
            lhs: px,
            rhs: py,
        },
        Ty::Static(StaticTy::U1),
    );
    pb.cond_branch(cond, left_bb, right_bb);

    // `left_bb` (non-fallthrough jump to `join_bb`) ends with an UNUSED `StaticCompare`
    // right before `Branch(join_bb)`!
    pb.switch_to_block(left_bb);
    let c42 = pb.const_i32(42);
    let _unused_cmp_nonfallthrough = pb.emit_val(
        Op::StaticCompare {
            op: StaticCmpOp::Lt,
            ty: StaticCmpTy::I32,
            lhs: px,
            rhs: py,
        },
        Ty::Static(StaticTy::U1),
    );
    pb.branch(join_bb);

    // `right_bb` (fallthrough to `join_bb`) ALSO ends with an UNUSED `StaticCompare`
    // right before `Branch(join_bb)`!
    pb.switch_to_block(right_bb);
    let c42_b = pb.const_i32(42);
    let _unused_cmp_fallthrough = pb.emit_val(
        Op::StaticCompare {
            op: StaticCmpOp::Eq,
            ty: StaticCmpTy::I32,
            lhs: px,
            rhs: py,
        },
        Ty::Static(StaticTy::U1),
    );
    pb.branch(join_bb);

    pb.switch_to_block(join_bb);
    let merged_phi = pb.emit_phi(
        vec![(left_bb, c42), (right_bb, c42_b)],
        Ty::Static(StaticTy::I32),
    );
    pb.ret(Some(merged_phi));
    let cmp_fid = pb.finish();
    m.functions[cmp_fid.index()].modifiers = Modifiers::PUBLIC | Modifiers::STATIC;
    m.functions[cmp_fid.index()].sig = Some(Signature {
        return_ty: Some(Ty::Static(StaticTy::I32)),
        param_tys: cmp_ptys,
    });

    // ── `P3-3`: Symmetric untyped `Phi` join (`[Dyn, Bits32]` vs `[Bits32, Dyn]`) ─
    let build_untyped_phi_fn = |m: &mut Module, name: &str, dyn_first: bool| -> FuncId {
        let sym = m.sym.intern(name);
        let ptys = vec![Ty::Static(StaticTy::I32)];
        let mut ub = FuncBuilder::in_class(
            m,
            cid,
            sym,
            FunctionKind::Function,
            Dialect::StaticArkTS,
            FrameAbi::for_static_arkts(true),
            &ptys,
        );
        let flag = ub.param(0).unwrap();
        let dyn_bb = ub.new_block();
        let i32_bb = ub.new_block();
        let merge_bb = ub.new_block();

        let z = ub.const_i32(0);
        let cmp = ub.emit_val(
            Op::StaticCompare {
                op: StaticCmpOp::Ne,
                ty: StaticCmpTy::I32,
                lhs: flag,
                rhs: z,
            },
            Ty::Static(StaticTy::U1),
        );
        ub.cond_branch(cmp, dyn_bb, i32_bb);

        ub.switch_to_block(dyn_bb);
        // `Op::LoadConst(Int32)` typed `Ty::Any` with no scalar consumer -> `RegKind::Dyn`.
        let k_five = ub.module_mut().consts.intern(Const::Int32(5));
        let dyn_val = ub.emit_val(Op::LoadConst(k_five), Ty::Any);
        ub.branch(merge_bb);

        ub.switch_to_block(i32_bb);
        let bits32_val = ub.const_i32(9);
        ub.branch(merge_bb);

        ub.switch_to_block(merge_bb);
        let entries = if dyn_first {
            vec![(dyn_bb, dyn_val), (i32_bb, bits32_val)]
        } else {
            vec![(i32_bb, bits32_val), (dyn_bb, dyn_val)]
        };
        let phi_any = ub.emit_phi(entries, Ty::Any);
        ub.ret(Some(phi_any));
        let ufid = ub.finish();
        m.functions[ufid.index()].modifiers = Modifiers::PUBLIC | Modifiers::STATIC;
        m.functions[ufid.index()].sig = Some(Signature {
            return_ty: Some(Ty::Any),
            param_tys: ptys,
        });
        ufid
    };
    let phi_dyn_first_fid = build_untyped_phi_fn(&mut m, "phiDynThenBits32", true);
    let phi_i32_first_fid = build_untyped_phi_fn(&mut m, "phiBits32ThenDyn", false);

    // ── `P3-6`: Multi-use / non-adjacent `LoadProp` + `Call(Dynamic, this: Some(recv))` ─
    let any_sym = m.sym.intern("multiUseNonAdjacentAnyCallThis");
    let obj_ty = Ty::Static(StaticTy::Reference(obj_cid));
    // 18 parameters so `recv = param(17)` sits at `>= 16`, exercising 1-arg
    // `AnyCallThisRange` window promotion on an UNFUSED `LoadProp`!
    let any_ptys = vec![obj_ty.clone(); 18];
    let mut ab = FuncBuilder::in_class(
        &mut m,
        cid,
        any_sym,
        FunctionKind::Function,
        Dialect::StaticArkTS,
        FrameAbi::for_static_arkts(true),
        &any_ptys,
    );
    let low_arg = ab.param(0).unwrap();
    let high_recv = ab.param(17).unwrap();
    let invoke_sym = ab.module_mut().sym.intern("invoke");
    // Single `LoadProp` separated by an intervening instruction and shared across 3 calls!
    let shared_callee = ab.emit_val(
        Op::LoadProp {
            object: high_recv,
            name: invoke_sym,
        },
        Ty::Any,
    );
    let _intervening = ab.emit_val(Op::EtsTypeOf { val: low_arg }, str_ty);

    // Call 1: 0-arg `AnyCallThis0`
    let c0 = ab.emit_val(
        Op::Call {
            callee: shared_callee,
            this: Some(high_recv),
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
        Ty::Any,
    );
    // Call 2: 1-arg with `high_recv >= 16` -> MUST promote to `AnyCallThisRange` with `call_window >= 1`!
    let c1 = ab.emit_val(
        Op::Call {
            callee: shared_callee,
            this: Some(high_recv),
            args: vec![c0],
            kind: CallKind::Dynamic,
        },
        Ty::Any,
    );
    // Call 3: 2-arg `AnyCallThisRange`
    let c2 = ab.emit_val(
        Op::Call {
            callee: shared_callee,
            this: Some(high_recv),
            args: vec![c0, c1],
            kind: CallKind::Dynamic,
        },
        Ty::Any,
    );
    ab.ret(Some(c2));
    let any_fid = ab.finish();
    m.functions[any_fid.index()].modifiers = Modifiers::PUBLIC | Modifiers::STATIC;
    m.functions[any_fid.index()].sig = Some(Signature {
        return_ty: Some(obj_ty),
        param_tys: any_ptys,
    });

    assert!(verify_module(&m).is_ok());

    // Verify `P2-2`: `hit_a_bb` MUST explicitly reload `disc` (`LdaObj`) before `ReturnObj`!
    let sw_layout = lower_static_function(&m, sw_fid).expect("lower mixedStringAndNullSwitch");
    let hit_a_pc = sw_layout.block_offsets[hit_a_bb.index()].expect("hit_a_bb offset") as usize;
    assert!(
        matches!(
            sw_layout.bytecodes.get(hit_a_pc..hit_a_pc + 2),
            Some([S::LdaObj(_), S::ReturnObj])
        ),
        "hit_a_bb must reload disc with LdaObj before ReturnObj, got {:?}",
        &sw_layout.bytecodes[hit_a_pc..]
    );

    // Verify `P3-1`: in `unusedCompareBeforePhiBranch`, every `Ldai(Imm(0)); Jmp(Label(done))`
    // inside an unused `StaticCompare` must jump to an instruction strictly before `Return`
    // without skipping the phi-copy `Mov`/`Movi`!
    let cmp_layout =
        lower_static_function(&m, cmp_fid).expect("lower unusedCompareBeforePhiBranch");
    for idx in 0..cmp_layout.bytecodes.len().saturating_sub(2) {
        if cmp_layout.bytecodes[idx] == S::Ldai(Imm(0))
            && let S::Jmp(Label(done_pc)) = cmp_layout.bytecodes[idx + 1]
            && cmp_layout.bytecodes[idx + 2] == S::Ldai(Imm(1))
        {
            // Right after `Ldai(1)` at `idx + 2` sits `idx + 3` (the spliced phi copy!).
            // `done_pc` MUST equal `idx + 3`, NOT `idx + 4`!
            assert_eq!(
                done_pc as usize,
                idx + 3,
                "unused StaticCompare done_lbl skipped spliced phi copy! bytecodes: {:?}",
                cmp_layout.bytecodes
            );
        }
    }

    // Verify `P3-3`: both `[Dyn, Bits32]` and `[Bits32, Dyn]` emit `MovObj` (never `MovDyn`).
    let phi1_layout = lower_static_function(&m, phi_dyn_first_fid).unwrap();
    let phi2_layout = lower_static_function(&m, phi_i32_first_fid).unwrap();
    assert!(
        !phi1_layout
            .bytecodes
            .iter()
            .any(|bc| matches!(bc, S::MovDyn(..)))
            && !phi2_layout
                .bytecodes
                .iter()
                .any(|bc| matches!(bc, S::MovDyn(..))),
        "mixed [Dyn, Bits32] and [Bits32, Dyn] phis must both join symmetrically to RegKind::Obj"
    );
    assert_eq!(
        phi1_layout
            .bytecodes
            .iter()
            .filter(|bc| matches!(bc, S::MovObj(..)))
            .count(),
        phi2_layout
            .bytecodes
            .iter()
            .filter(|bc| matches!(bc, S::MovObj(..)))
            .count(),
        "phi move bank must be symmetric regardless of incoming-edge order"
    );

    // Verify `P3-6`: multi-use non-adjacent `LoadProp` + `Call(this)` lowers cleanly to
    // `AnyLdbyname*` + `AnyCallThis0` + two `AnyCallThisRange` ops!
    let any_layout = lower_static_function(&m, any_fid).expect("lower multi-use any.call.this");
    assert!(
        any_layout
            .bytecodes
            .iter()
            .any(|bc| matches!(bc, S::AnyLdbyname(..) | S::AnyLdbynameV(..))),
        "multi-use LoadProp must remain materialized"
    );
    assert!(
        any_layout
            .bytecodes
            .iter()
            .any(|bc| matches!(bc, S::AnyCallThis0(..))),
        "0-arg unfused Call(this) must emit AnyCallThis0"
    );
    assert_eq!(
        any_layout
            .bytecodes
            .iter()
            .filter(|bc| matches!(bc, S::AnyCallThisRange(..)))
            .count(),
        2,
        "1-arg (high recv >= 16) and 2-arg unfused Call(this) must emit AnyCallThisRange: {:?}",
        any_layout.bytecodes
    );

    // Full encode -> decode -> Braun-SSA relift -> verify_module on `sw_fid`, `cmp_fid`, `any_fid`!
    // Remove only the synthetic `[Dyn, Bits32]` forensic functions before `lower_module` or keep them:
    // let's round-trip the entire module and inspect relifted `unusedCompareBeforePhiBranch` & `mixedStringAndNullSwitch`!
    let base_file = lower_module(&m, Version::new(0, 1, 0, 7)).unwrap();
    let base_bytes = encode(&base_file).unwrap();
    let (decoded_file, relifted) = roundtrip_rewrite_and_verify(&base_bytes);

    // Verify in relifted Braun-SSA IR that `unusedCompareBeforePhiBranch` returns constant `42`
    // on ALL paths (no uninitialized register leaked around `done_lbl`!), and
    // `mixedStringAndNullSwitch` returns `Param(0)` (`disc`) on its `"a"` branch!
    let relifted_cmp = relifted
        .functions
        .iter()
        .find(|f| relifted.sym.resolve(f.name) == Some("unusedCompareBeforePhiBranch"))
        .unwrap();
    for &bb in &relifted_cmp.blocks {
        for &iid in &relifted.block(bb).unwrap().insts {
            if let Op::Return { value: Some(rv) } = relifted.inst(iid).unwrap().op {
                // Every path into `rv` (whether direct `Const(42)` or `Phi([Const(42), ...])`)
                // must resolve solely to `Const::Int32(42)`!
                let mut stack = vec![rv];
                let mut seen = std::collections::HashSet::new();
                while let Some(v) = stack.pop() {
                    if !seen.insert(v) {
                        continue;
                    }
                    match relifted.value(v).unwrap().def {
                        erek_ir::ValueDef::Const(c) => {
                            assert_eq!(relifted.consts.get(c), Some(erek_ir::ConstView::Int32(42)));
                        }
                        erek_ir::ValueDef::Inst(di) => match &relifted.inst(di).unwrap().op {
                            Op::LoadConst(c) => {
                                assert_eq!(
                                    relifted.consts.get(*c),
                                    Some(erek_ir::ConstView::Int32(42))
                                );
                            }
                            Op::Phi { entries } => {
                                for &PhiInput { value: sv, .. } in entries {
                                    stack.push(sv);
                                }
                            }
                            Op::Mov { src } => stack.push(*src),
                            other => {
                                panic!("unusedCompareBeforePhiBranch return corrupted by {other:?}")
                            }
                        },
                        other => panic!(
                            "unusedCompareBeforePhiBranch leaked non-42 def {other:?} (phi copy skipped!)"
                        ),
                    }
                }
            }
        }
    }

    let relifted_sw = relifted
        .functions
        .iter()
        .find(|f| relifted.sym.resolve(f.name) == Some("mixedStringAndNullSwitch"))
        .unwrap();
    let returns_param0 = relifted_sw.blocks.iter().any(|&bb| {
        relifted.block(bb).unwrap().insts.iter().any(|&iid| {
            matches!(
                relifted.inst(iid).unwrap().op,
                Op::Return { value: Some(rv) }
                    if matches!(relifted.value(rv).unwrap().def, erek_ir::ValueDef::Param(0))
            )
        })
    });
    assert!(
        returns_param0,
        "mixedStringAndNullSwitch must preserve Return(Param(0)) on its string case after round-trip"
    );

    // ── `P2-3`: Appending an unmaterialized synthetic callee and calling read-only
    //    `lower_module_bodies` against `decoded_file` MUST return `LowerError::UntraceableEntity`,
    //    whereas `rewrite_file_owned` materializes the new `Method` and encodes cleanly!
    let mut extended = relifted;
    let ext_cid = ClassId::new(0);
    let synth_sym = extended.sym.intern("unmaterializedReadonlyCallee");
    let mut hb = FuncBuilder::in_class(
        &mut extended,
        ext_cid,
        synth_sym,
        FunctionKind::Function,
        Dialect::StaticArkTS,
        FrameAbi::for_static_arkts(true),
        &[],
    );
    let c7 = hb.const_i32(7);
    hb.ret(Some(c7));
    let synth_fid = hb.finish();
    extended.functions[synth_fid.index()].modifiers = Modifiers::PUBLIC | Modifiers::STATIC;
    extended.functions[synth_fid.index()].sig = Some(Signature {
        return_ty: Some(Ty::Static(StaticTy::I32)),
        param_tys: Vec::new(),
    });

    // Mutate function 0 to call `synth_fid`.
    let caller_entry = extended.functions[0].blocks[0];
    let call_res = erek_ir::ValueId::new(extended.values.len() as u32);
    let call_iid = erek_ir::InstId::new(extended.insts.len() as u32);
    extended.values.push(erek_ir::Value {
        def: erek_ir::ValueDef::Inst(call_iid),
        ty: Ty::Static(StaticTy::I32),
    });
    extended.insts.push(erek_ir::Inst {
        op: Op::CallStatic {
            callee: synth_fid,
            args: Box::new([]),
        },
        result: Some(call_res),
        block: caller_entry,
        loc: None,
    });
    extended.blocks[caller_entry.index()]
        .insts
        .insert(0, call_iid);

    let ro_err = lower_module_bodies(&extended, &decoded_file, LowerOptions::default())
        .expect_err("read-only lower_module_bodies must reject unmaterialized synthetic callee");
    assert!(
        matches!(
            ro_err,
            LowerError::UntraceableEntity {
                raw,
                ..
            } if raw == synth_fid.0
        ),
        "expected UntraceableEntity for synth_fid {:?}, got {ro_err:?}",
        synth_fid
    );

    let rw_file = rewrite_file_owned(&extended, decoded_file, LowerOptions::default())
        .expect("rewrite_file_owned materializes synthetic callee");
    let rw_bytes = encode(&rw_file).expect("encode rewritten file with synthetic callee");
    let _ = roundtrip_rewrite_and_verify(&rw_bytes);
}

#[test]
fn handler_fallthrough_elision_guard_and_zero_catch_code_size() {
    let mut m = Module::with_dialect(Dialect::StaticArkTS);
    let glob_sym = m.sym.intern("Lcom/example/ETSGLOBAL;");
    let mut glob_cls = ClassData::new(glob_sym, glob_sym);
    glob_cls.modifiers = Modifiers::PUBLIC;
    glob_cls.source_lang = SourceLang::ArkTS;
    glob_cls.role = ClassRole::Global;
    let glob_cid = ClassId::new(0);
    m.classes.push(glob_cls);

    let err_sym = m.sym.intern("Lstd/core/Error;");
    let mut err_cls = ClassData::new(err_sym, err_sym);
    err_cls.modifiers = Modifiers::EXTERNAL;
    err_cls.source_lang = SourceLang::ArkTS;
    let err_cid = ClassId::new(1);
    m.classes.push(err_cls);

    let risky_sym = m.sym.intern("mayFail");
    let mut risky_fd = FunctionData::with_dialect_and_modifiers(
        glob_cid,
        risky_sym,
        FunctionKind::Function,
        Dialect::StaticArkTS,
        Modifiers::PUBLIC | Modifiers::STATIC | Modifiers::EXTERNAL,
    );
    risky_fd.frame_abi = FrameAbi::for_static_arkts(true);
    risky_fd.sig = Some(Signature {
        return_ty: Some(Ty::Static(StaticTy::Void)),
        param_tys: Vec::new(),
    });
    let risky_fid = FuncId::new(0);
    m.functions.push(risky_fd);
    m.classes[0].methods.push(risky_fid);

    // 1. Unconditional `Branch` into a shared empty-catch continuation handler
    //    (`ExceptionParam` unused -> `handler_prologue_len == 0`, as in `Enum4`/`Enum5`).
    let fn1_sym = m.sym.intern("branchIntoSharedEmptyCatch");
    let mut fb = FuncBuilder::in_class(
        &mut m,
        glob_cid,
        fn1_sym,
        FunctionKind::Function,
        Dialect::StaticArkTS,
        FrameAbi::for_static_arkts(true),
        &[],
    );
    let entry = fb.entry_block();
    let handler_ret = fb.new_block();
    let _ = fb.emit_val(
        Op::CallStatic {
            callee: risky_fid,
            args: Box::new([]),
        },
        Ty::Static(StaticTy::Void),
    );
    fb.branch(handler_ret);

    fb.switch_to_block(handler_ret);
    let exc1 = fb.exception_param(Ty::Static(StaticTy::Reference(err_cid)));
    fb.add_try_region(TryRegion {
        protected: vec![entry],
        catches: vec![Catch {
            handler: handler_ret,
            exception: exc1,
            type_class: Some(err_cid),
        }],
    });
    fb.ret(None);
    let fn1_fid = fb.finish();
    m.functions[fn1_fid.index()].modifiers = Modifiers::PUBLIC | Modifiers::STATIC;
    m.functions[fn1_fid.index()].sig = Some(Signature {
        return_ty: Some(Ty::Static(StaticTy::Void)),
        param_tys: Vec::new(),
    });

    // 2. `CondBranch` whose adjacent RPO successor is a shared empty-catch handler
    //    (must emit explicit jump rather than falling through into `handler_pc`).
    let fn2_sym = m.sym.intern("condBranchIntoSharedEmptyCatch");
    let ptys = [Ty::Static(StaticTy::I32)];
    let mut fb2 = FuncBuilder::in_class(
        &mut m,
        glob_cid,
        fn2_sym,
        FunctionKind::Function,
        Dialect::StaticArkTS,
        FrameAbi::for_static_arkts(true),
        &ptys,
    );
    let entry2 = fb2.entry_block();
    let handler_ret2 = fb2.new_block();
    let alt_ret2 = fb2.new_block();
    let p0 = fb2.param(0).unwrap();
    let zero = fb2.const_i32(0);
    let _ = fb2.emit_val(
        Op::CallStatic {
            callee: risky_fid,
            args: Box::new([]),
        },
        Ty::Static(StaticTy::Void),
    );
    let cond = fb2.emit_val(
        Op::StaticCompare {
            op: StaticCmpOp::Eq,
            ty: StaticCmpTy::I32,
            lhs: p0,
            rhs: zero,
        },
        Ty::Static(StaticTy::U1),
    );
    fb2.cond_branch(cond, handler_ret2, alt_ret2);

    fb2.switch_to_block(handler_ret2);
    let exc2 = fb2.exception_param(Ty::Static(StaticTy::Reference(err_cid)));
    fb2.add_try_region(TryRegion {
        protected: vec![entry2],
        catches: vec![Catch {
            handler: handler_ret2,
            exception: exc2,
            type_class: Some(err_cid),
        }],
    });
    fb2.ret(None);

    fb2.switch_to_block(alt_ret2);
    fb2.ret(None);
    let fn2_fid = fb2.finish();
    m.functions[fn2_fid.index()].modifiers = Modifiers::PUBLIC | Modifiers::STATIC;
    m.functions[fn2_fid.index()].sig = Some(Signature {
        return_ty: Some(Ty::Static(StaticTy::Void)),
        param_tys: ptys.to_vec(),
    });

    let vr = verify_module(&m);
    assert!(vr.is_ok(), "verify errors: {:?}", vr.errors);

    for fid in [fn1_fid, fn2_fid] {
        let layout = lower_static_function(&m, fid).expect("lower shared empty-catch handler");
        assert_eq!(layout.try_blocks.len(), 1);
        let catch = &layout.try_blocks[0].catches[0];
        assert_eq!(
            catch.len, 0,
            "static CatchBlock code_size must be 0 so jumps to shared handlers never trigger ark_verifier 1003"
        );
        let h_pc = catch.handler as usize;
        assert!(h_pc > 0, "handler cannot sit at pc 0");
        let prev_bc = &layout.bytecodes[h_pc - 1];
        assert!(
            matches!(
                prev_bc,
                S::Jmp(_) | S::Return | S::ReturnWide | S::ReturnObj | S::ReturnVoid | S::Throw(_)
            ),
            "instruction at pc {} immediately preceding handler_pc {h_pc} must be an unconditional terminator (never fallthrough!), got {prev_bc:?}",
            h_pc - 1
        );
    }

    let file = lower_module(&m, Version::new(0, 1, 0, 7)).unwrap();
    let bytes = encode(&file).unwrap();
    let (redecoded, _) = roundtrip_rewrite_and_verify(&bytes);
    for cls in redecoded.classes.values() {
        for method in &cls.methods {
            if let Some(body) = &method.body {
                for tb in &body.try_blocks {
                    for cb in &tb.catches {
                        assert_eq!(cb.len, 0);
                    }
                }
            }
        }
    }
}

#[test]
fn try_range_reconstruction_excludes_pre_store_ldastr_and_non_throwing_isinstance_blocks() {
    let mut m = Module::with_dialect(Dialect::StaticArkTS);
    let glob_sym = m.sym.intern("Lcom/example/ETSGLOBAL;");
    let mut glob_cls = ClassData::new(glob_sym, glob_sym);
    glob_cls.modifiers = Modifiers::PUBLIC;
    glob_cls.source_lang = SourceLang::ArkTS;
    glob_cls.role = ClassRole::Global;
    let glob_cid = ClassId::new(0);
    m.classes.push(glob_cls);

    let str_sym = m.sym.intern("Lstd/core/String;");
    let mut str_cls = ClassData::new(str_sym, str_sym);
    str_cls.modifiers = Modifiers::EXTERNAL;
    str_cls.source_lang = SourceLang::ArkTS;
    let str_cid = ClassId::new(1);
    m.classes.push(str_cls);

    let err_sym = m.sym.intern("Lstd/core/Error;");
    let mut err_cls = ClassData::new(err_sym, err_sym);
    err_cls.modifiers = Modifiers::EXTERNAL;
    err_cls.source_lang = SourceLang::ArkTS;
    let err_cid = ClassId::new(2);
    m.classes.push(err_cls);

    let str_ty = Ty::Static(StaticTy::Reference(str_cid));
    let err_ty = Ty::Static(StaticTy::Reference(err_cid));

    let concat_sym = m.sym.intern("concat");
    let mut concat_fd = FunctionData::with_dialect_and_modifiers(
        glob_cid,
        concat_sym,
        FunctionKind::Function,
        Dialect::StaticArkTS,
        Modifiers::PUBLIC | Modifiers::STATIC | Modifiers::EXTERNAL,
    );
    concat_fd.frame_abi = FrameAbi::for_static_arkts(true);
    concat_fd.sig = Some(Signature {
        return_ty: Some(str_ty.clone()),
        param_tys: vec![str_ty.clone(), str_ty.clone()],
    });
    let concat_fid = FuncId::new(0);
    m.functions.push(concat_fd);
    m.classes[0].methods.push(concat_fid);

    let sym_init = m.sym.intern("init");
    let cid_init = m.consts.intern(Const::String(sym_init));
    let sym_re = m.sym.intern("reassigned");
    let cid_re = m.consts.intern(Const::String(sym_re));

    let fn_sym = m.sym.intern("nestedTryPreStoreLdaStr");
    let ptys = [Ty::Static(StaticTy::I32)];
    let mut fb = FuncBuilder::in_class(
        &mut m,
        glob_cid,
        fn_sym,
        FunctionKind::Function,
        Dialect::StaticArkTS,
        FrameAbi::for_static_arkts(true),
        &ptys,
    );
    let entry = fb.entry_block();
    let prot_non_throw_isinstance = fb.new_block();
    let prot_pre_store_str = fb.new_block();
    let prot_other_throw = fb.new_block();
    let catch_blk = fb.new_block();

    let p0 = fb.param(0).unwrap();
    let s_init = fb.emit_val(Op::LoadConst(cid_init), str_ty.clone());
    fb.branch(prot_non_throw_isinstance);

    // Block in `region.protected` containing ONLY `StaticInstanceOf` + `CondBranch`
    // (`may_throw == false` in IR, `X_CLASSDEF` in `ark_verifier`): must NOT be
    // covered by lowered `TryBlock` spans.
    fb.switch_to_block(prot_non_throw_isinstance);
    let is_err = fb.emit_val(
        Op::StaticInstanceOf {
            val: s_init,
            target: err_cid,
        },
        Ty::Static(StaticTy::U1),
    );
    let zero_u1 = fb.const_bool(false);
    let cmp_is = fb.emit_val(
        Op::StaticCompare {
            op: StaticCmpOp::Ne,
            ty: StaticCmpTy::I32,
            lhs: is_err,
            rhs: zero_u1,
        },
        Ty::Static(StaticTy::U1),
    );
    let _ = p0;
    fb.cond_branch(cmp_is, prot_pre_store_str, prot_other_throw);

    // Protected throwing block starting with `Op::LoadConst("reassigned")` (`LdaStr`)
    // that feeds an `N21` `after_inst` write-through store into `catch_blk`'s `Phi`
    // BEFORE `CallStatic(concat)`!
    fb.switch_to_block(prot_pre_store_str);
    let s_re = fb.emit_val(Op::LoadConst(cid_re), str_ty.clone());
    let r1 = fb.emit_val(
        Op::CallStatic {
            callee: concat_fid,
            args: Box::new([s_init, s_re]),
        },
        str_ty.clone(),
    );
    fb.ret(Some(r1));

    fb.switch_to_block(prot_other_throw);
    let r2 = fb.emit_val(
        Op::CallStatic {
            callee: concat_fid,
            args: Box::new([s_init, s_init]),
        },
        str_ty.clone(),
    );
    fb.ret(Some(r2));

    fb.switch_to_block(catch_blk);
    let exc = fb.exception_param(err_ty);
    fb.add_try_region(TryRegion {
        protected: vec![prot_pre_store_str, prot_other_throw],
        catches: vec![Catch {
            handler: catch_blk,
            exception: exc,
            type_class: Some(err_cid),
        }],
    });
    let e_pre = Edge {
        from: prot_pre_store_str,
        kind: EdgeKind::Exceptional,
    };
    let e_other = Edge {
        from: prot_other_throw,
        kind: EdgeKind::Exceptional,
    };
    let phi_log = fb.emit_phi_edges(
        vec![PhiInput::new(e_pre, s_re), PhiInput::new(e_other, s_init)],
        str_ty.clone(),
    );
    let out = fb.emit_val(
        Op::CallStatic {
            callee: concat_fid,
            args: Box::new([phi_log, s_init]),
        },
        str_ty.clone(),
    );
    let _ = entry;
    fb.ret(Some(out));
    let fn_fid = fb.finish();
    // Include `prot_non_throw_isinstance` in `TryRegion::protected` without an
    // `EdgeKind::Exceptional` edge (`verify_module` `X3`: non-throwing protected block).
    m.functions[fn_fid.index()].try_regions[0]
        .protected
        .insert(0, prot_non_throw_isinstance);
    m.functions[fn_fid.index()].modifiers = Modifiers::PUBLIC | Modifiers::STATIC;
    m.functions[fn_fid.index()].sig = Some(Signature {
        return_ty: Some(str_ty),
        param_tys: ptys.to_vec(),
    });

    let vr = verify_module(&m);
    assert!(vr.is_ok(), "verify errors: {:?}", vr.errors);

    let layout = lower_static_function(&m, fn_fid).expect("lower pre-store LdaStr try function");
    assert!(!layout.try_blocks.is_empty());

    let pc_covered = |pc: usize| -> bool {
        layout.try_blocks.iter().any(|tb| {
            let s = tb.start as usize;
            let e = s + tb.len as usize;
            (s..e).contains(&pc)
        })
    };

    for (pc, bc) in layout.bytecodes.iter().enumerate() {
        if matches!(bc, S::LdaStr(_) | S::Isinstance(_)) {
            assert!(
                !pc_covered(pc),
                "pre-store/non-throwing verifier-sensitive op {bc:?} at pc {pc} must lie outside TryBlock ranges"
            );
        }
    }

    // Both protected `CallStatic` instructions (not the handler's `CallStatic`) must be covered.
    let handler_pc = layout.block_offsets[catch_blk.index()].unwrap() as usize;
    let protected_calls: Vec<usize> = layout
        .bytecodes
        .iter()
        .enumerate()
        .filter_map(|(pc, bc)| (pc < handler_pc && matches!(bc, S::CallShort(..))).then_some(pc))
        .collect();
    assert_eq!(protected_calls.len(), 2);
    for call_pc in protected_calls {
        assert!(
            pc_covered(call_pc),
            "protected CallShort at pc {call_pc} must remain covered by TryBlock"
        );
    }

    let file = lower_module(&m, Version::new(0, 1, 0, 7)).unwrap();
    let bytes = encode(&file).unwrap();
    let _ = roundtrip_rewrite_and_verify(&bytes);
}

#[test]
fn checkcast_reloads_acc_across_join_branch_when_source_value_remains_live() {
    let mut m = Module::with_dialect(Dialect::StaticArkTS);
    let glob_sym = m.sym.intern("Lcom/example/ETSGLOBAL;");
    let mut glob_cls = ClassData::new(glob_sym, glob_sym);
    glob_cls.modifiers = Modifiers::PUBLIC;
    glob_cls.source_lang = SourceLang::ArkTS;
    glob_cls.role = ClassRole::Global;
    let glob_cid = ClassId::new(0);
    m.classes.push(glob_cls);

    let my_sym = m.sym.intern("Lcom/example/MyType;");
    let mut my_cls = ClassData::new(my_sym, my_sym);
    my_cls.modifiers = Modifiers::PUBLIC;
    my_cls.source_lang = SourceLang::ArkTS;
    let x_sym = m.sym.intern("x");
    my_cls.fields.push(FieldData {
        name: x_sym,
        modifiers: Modifiers::PUBLIC,
        ty: Ty::Static(StaticTy::I32),
        initial_value: None,
        annotations: Vec::new(),
    });
    let my_cid = ClassId::new(1);
    let x_fid = FieldId::new(0);
    m.classes.push(my_cls);

    let union_sym = m.sym.intern("{ULcom/example/MyType;,Lstd/core/Null;}");
    let mut union_cls = ClassData::new(union_sym, union_sym);
    union_cls.modifiers = Modifiers::EXTERNAL;
    union_cls.source_lang = SourceLang::ArkTS;
    let union_cid = ClassId::new(2);
    m.classes.push(union_cls);

    let union_ty = Ty::Static(StaticTy::Reference(union_cid));
    let my_ty = Ty::Static(StaticTy::Reference(my_cid));

    // `<ctor>(MyType)`
    let ctor_sym = m.sym.intern("<ctor>");
    let mut cb = FuncBuilder::in_class(
        &mut m,
        my_cid,
        ctor_sym,
        FunctionKind::Constructor,
        Dialect::StaticArkTS,
        FrameAbi::for_static_arkts(false),
        std::slice::from_ref(&my_ty),
    );
    cb.ret(None);
    let ctor_fid = cb.finish();
    m.functions[ctor_fid.index()].modifiers = Modifiers::PUBLIC;
    m.functions[ctor_fid.index()].sig = Some(Signature {
        return_ty: Some(Ty::Static(StaticTy::Void)),
        param_tys: vec![my_ty.clone()],
    });

    // `foo1(a0: {UMyType, Null}): i32` mirroring `DefaultParam_3::foo1`:
    // join(`NewObject(MyType)`, `a0`) -> `jne.obj ets.nullvalue` ->
    // `CheckCast(val: phi, MyType, non_null: true)` (result unused) -> `LoadField(obj: phi, MyType.x)`!
    let fn_sym = m.sym.intern("foo1");
    let ptys = [union_ty.clone()];
    let mut fb = FuncBuilder::in_class(
        &mut m,
        glob_cid,
        fn_sym,
        FunctionKind::Function,
        Dialect::StaticArkTS,
        FrameAbi::for_static_arkts(true),
        &ptys,
    );
    let entry = fb.entry_block();
    let default_blk = fb.new_block();
    let pass_blk = fb.new_block();
    let join_blk = fb.new_block();
    let ret_neg_blk = fb.new_block();
    let cast_blk = fb.new_block();

    let a0 = fb.param(0).unwrap();
    let null_c = fb.const_null();
    let is_present = fb.emit_val(
        Op::StaticCompare {
            op: StaticCmpOp::Ne,
            ty: StaticCmpTy::Ref,
            lhs: a0,
            rhs: null_c,
        },
        Ty::Static(StaticTy::U1),
    );
    fb.cond_branch(is_present, pass_blk, default_blk);

    fb.switch_to_block(default_blk);
    let fresh = fb.emit_val(Op::NewObject { class: my_cid }, my_ty.clone());
    let _ = fb.emit_val(
        Op::CallStatic {
            callee: ctor_fid,
            args: Box::new([fresh]),
        },
        Ty::Static(StaticTy::Void),
    );
    fb.branch(join_blk);

    fb.switch_to_block(pass_blk);
    fb.branch(join_blk);

    fb.switch_to_block(join_blk);
    let phi_val = fb.emit_phi(vec![(default_blk, fresh), (pass_blk, a0)], union_ty);
    let ets_null = fb.emit_val(Op::EtsNullValue, Ty::Any);
    let not_ets_null = fb.emit_val(
        Op::StaticCompare {
            op: StaticCmpOp::Ne,
            ty: StaticCmpTy::Ref,
            lhs: phi_val,
            rhs: ets_null,
        },
        Ty::Static(StaticTy::U1),
    );
    fb.cond_branch(not_ets_null, cast_blk, ret_neg_blk);

    fb.switch_to_block(ret_neg_blk);
    let neg1 = fb.const_i32(-1);
    fb.ret(Some(neg1));

    fb.switch_to_block(cast_blk);
    let _unused_cast = fb.emit_val(
        Op::CheckCast {
            val: phi_val,
            target: my_cid,
            non_null: true,
        },
        my_ty,
    );
    let field_x = fb.emit_val(
        Op::LoadField {
            obj: phi_val,
            class: my_cid,
            field: x_fid,
        },
        Ty::Static(StaticTy::I32),
    );
    let _ = entry;
    fb.ret(Some(field_x));
    let foo1_fid = fb.finish();
    m.functions[foo1_fid.index()].modifiers = Modifiers::PUBLIC | Modifiers::STATIC;
    m.functions[foo1_fid.index()].sig = Some(Signature {
        return_ty: Some(Ty::Static(StaticTy::I32)),
        param_tys: ptys.to_vec(),
    });

    let vr = verify_module(&m);
    assert!(vr.is_ok(), "verify errors: {:?}", vr.errors);

    let layout = lower_static_function(&m, foo1_fid).expect("lower foo1 union checkcast");
    let cast_start = layout.block_offsets[cast_blk.index()].expect("cast_blk offset") as usize;
    assert!(
        matches!(layout.bytecodes[cast_start], S::LdaObj(_))
            && matches!(layout.bytecodes[cast_start + 1], S::CheckcastNonnull(_)),
        "cast_blk must reload phi register via LdaObj immediately before CheckcastNonnull so ark_verifier narrows the register Origin, got {:?}",
        &layout.bytecodes[cast_start..=cast_start + 1]
    );
    if let (S::LdaObj(r_lda), S::Ldobj(r_ldobj, _)) = (
        &layout.bytecodes[cast_start],
        &layout.bytecodes[cast_start + 2],
    ) {
        assert_eq!(
            r_lda, r_ldobj,
            "LdaObj before CheckcastNonnull must target the exact register read by Ldobj"
        );
    } else {
        panic!(
            "expected [LdaObj, CheckcastNonnull, Ldobj], got {:?}",
            &layout.bytecodes[cast_start..=cast_start + 2]
        );
    }

    let file = lower_module(&m, Version::new(0, 1, 0, 7)).unwrap();
    let bytes = encode(&file).unwrap();
    let _ = roundtrip_rewrite_and_verify(&bytes);
}
