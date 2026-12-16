//! Memory-layout bounds, context-sensitive effect refinement, and symbol MUTF-8 invariants.

use std::borrow::Cow;

use erek_ir::op::{ClassMember, ClassMemberValue, ClassMethodMember, CoroutinePayloadKind};
use erek_ir::{
    BinOp, Capture, CmpOp, Const, CoroutineTransfer, DefineClassData, Dialect, DynPrim, FrameAbi,
    FuncBuilder, FunctionKind, Inst, LitMethodKind, Module, Op, PhiInput, StaticTy, SwitchCase,
    SwitchData, SymbolTable, Ty, UnOp, verify_module,
};

use crate::common::{add_func, add_param, emit, mk_module};

#[test]
fn op_and_ty_memory_layouts_are_compact() {
    assert!(
        std::mem::size_of::<Op>() <= 40,
        "Op size {} exceeded 40B",
        std::mem::size_of::<Op>()
    );
    // Boxing `DefineClassData` shrinks `Op` from 48B -> 40B and `Inst` from
    // 72B -> 64B (`40B Op + 8B Option<ValueId> + 4B BlockId + 12B Option<Loc>`).
    assert!(
        std::mem::size_of::<Inst>() <= 64,
        "Inst size {} exceeded 64B",
        std::mem::size_of::<Inst>()
    );
    assert_eq!(
        std::mem::size_of::<Box<[Ty]>>(),
        2 * std::mem::size_of::<usize>()
    );
    assert!(std::mem::size_of::<Box<[Ty]>>() < std::mem::size_of::<Vec<Ty>>());
}

#[test]
fn r2_d2_effects_in_refinement_and_symbol_m9() {
    let mut m = mk_module();
    let f = add_func(&mut m);
    let b = m.func(f).unwrap().blocks[0];
    let v_any = add_param(&mut m, f, 0, Ty::Any);
    let v_num = add_param(&mut m, f, 1, Ty::DynPrim(DynPrim::Number));
    let v_str = add_param(&mut m, f, 2, Ty::DynPrim(DynPrim::String));
    let v_big = add_param(&mut m, f, 3, Ty::DynPrim(DynPrim::BigInt));
    let v_i32 = add_param(&mut m, f, 4, Ty::Static(StaticTy::I32));
    let c_nz = m.consts.intern(Const::Int64(5));
    let v_nz = emit(&mut m, b, Op::LoadConst(c_nz), Ty::Static(StaticTy::I32));

    // Untyped Add is effectful; Number+String Add is PURE; Number+BigInt Add stays may_throw.
    assert!(
        Op::BinaryOp {
            op: BinOp::Add,
            lhs: v_any,
            rhs: v_num
        }
        .effects_in(&m)
        .may_throw
    );
    assert!(
        Op::BinaryOp {
            op: BinOp::Add,
            lhs: v_num,
            rhs: v_str
        }
        .effects_in(&m)
        .is_pure()
    );
    assert!(
        Op::BinaryOp {
            op: BinOp::Add,
            lhs: v_num,
            rhs: v_big
        }
        .effects_in(&m)
        .may_throw
    );
    // Relational Compare on BigInt vs Number is PURE in ECMA-262!
    assert!(
        Op::Compare {
            op: CmpOp::Less,
            lhs: v_big,
            rhs: v_num
        }
        .effects_in(&m)
        .is_pure()
    );
    // Static integer Div (`lhs OP rhs`: `lhs` = dividend, `rhs` = divisor):
    // unknown divisor `may_throw`, proven non-zero non-(-1) const divisor is PURE.
    assert!(
        Op::BinaryOp {
            op: BinOp::Div,
            lhs: v_nz,
            rhs: v_i32
        }
        .effects_in(&m)
        .may_throw
    );
    assert!(
        Op::BinaryOp {
            op: BinOp::Div,
            lhs: v_i32,
            rhs: v_nz
        }
        .effects_in(&m)
        .is_pure()
    );
    // Unary ToNumber on String is PURE.
    assert!(
        Op::UnaryOp {
            op: UnOp::ToNumber,
            operand: v_str
        }
        .effects_in(&m)
        .is_pure()
    );

    // R2-M9: intern_lossy_raw routes valid MUTF-8/UTF-8 to lossless bucket;
    // to_mutf8_bytes borrows ASCII/BMP slices without allocating.
    let mut sym = SymbolTable::new();
    let s1 = sym.intern("hello");
    let s2 = sym.intern_lossy_raw("hello", b"hello");
    assert_eq!(s1, s2);
    assert_eq!(sym.lossy_count(), 0);
    assert!(matches!(
        sym.to_mutf8_bytes(s1),
        Some(Cow::Borrowed(b"hello"))
    ));
    let nul = sym.intern("a\0b");
    assert!(matches!(sym.to_mutf8_bytes(nul), Some(Cow::Owned(_))));

    // R3-D1: UnOp::ToPropertyKey refines to PURE on String/Symbol/Number/Bool, stays effectful on Any.
    let v_sym = add_param(&mut m, f, 5, Ty::DynPrim(DynPrim::Symbol));
    assert!(
        Op::UnaryOp {
            op: UnOp::ToPropertyKey,
            operand: v_sym,
        }
        .effects_in(&m)
        .is_pure()
    );
    assert!(
        Op::UnaryOp {
            op: UnOp::ToPropertyKey,
            operand: v_any,
        }
        .effects_in(&m)
        .may_throw
    );

    // #61 R3-X1: raw jeqz/jnez unary predicates are boolean-valued and unconditionally PURE.
    for op in [UnOp::JumpEqz, UnOp::JumpNez] {
        assert!(op.is_boolean_result());
        let u = Op::UnaryOp { op, operand: v_any };
        assert_eq!(u.effects(), erek_ir::Effects::PURE);
        assert_eq!(u.effects_in(&m), erek_ir::Effects::PURE);
    }
    assert!(UnOp::LogicalNot.is_boolean_result());
    assert!(UnOp::IsTrue.is_boolean_result());
    assert!(UnOp::IsFalse.is_boolean_result());
    assert!(!UnOp::Minus.is_boolean_result());
    assert!(!UnOp::ToPropertyKey.is_boolean_result());
}

#[test]
fn named_op_payloads_and_class_member_projection_end_to_end_verify() {
    let mut module = Module::new();

    // Build inner helper functions for `DefineFunc` and `DefineSendableClass`.
    let ctor_name = module.sym.intern("SendableWidget");
    let ctor_id = {
        let mut b = FuncBuilder::new(
            &mut module,
            ctor_name,
            FunctionKind::Function,
            Dialect::DynamicEcma,
            FrameAbi::DYNAMIC_DEFAULT,
            &[Ty::Any, Ty::Any, Ty::Any],
        );
        b.ret(None);
        b.finish()
    };
    let get_name = module.sym.intern("get_tag");
    let get_id = {
        let mut b = FuncBuilder::new(
            &mut module,
            get_name,
            FunctionKind::Getter,
            Dialect::DynamicEcma,
            FrameAbi::DYNAMIC_DEFAULT,
            &[Ty::Any, Ty::Any, Ty::Any],
        );
        let c = b.const_i32(7);
        b.ret(Some(c));
        b.finish()
    };
    let stat_name = module.sym.intern("createAsync");
    let stat_id = {
        let mut b = FuncBuilder::new(
            &mut module,
            stat_name,
            FunctionKind::Async,
            Dialect::DynamicEcma,
            FrameAbi::DYNAMIC_DEFAULT,
            &[Ty::Any, Ty::Any, Ty::Any],
        );
        let enter = b.emit_val(Op::AsyncFunctionEnter, Ty::Any);
        let c = b.const_i32(9);
        let res = b.emit_val(
            Op::AsyncResolve {
                funcobj: enter,
                value: c,
            },
            Ty::Any,
        );
        b.ret(Some(res));
        b.finish()
    };

    // Assemble a sendable literal buffer wrapped in `LiteralBufferRef` with leading `"NAME"`
    // string pair, getter + affiliate, static async method + affiliate, `nonStaticNum = 2`,
    // and trailing sendable field-layout `LiteralBufferRef`.
    let s_name = module.sym.intern("NAME");
    let s_tag = module.sym.intern("tag");
    let k_name = module.consts.intern(Const::String(s_name));
    let v_name = module.consts.intern(Const::String(ctor_name));
    let k_tag = module.consts.intern(Const::String(s_tag));
    let m_get = module
        .consts
        .intern(Const::method_ref_with_kind(get_id, LitMethodKind::Getter));
    let aff0 = module.consts.intern(Const::MethodAffiliate(0));
    let k_stat = module.consts.intern(Const::String(stat_name));
    let m_stat = module.consts.intern(Const::method_ref(stat_id));
    let c_two = module.consts.intern(Const::Number(2.0f64.to_bits()));
    let layout_arr = module.consts.push_array([k_tag]);
    let layout_ref = module.consts.intern(Const::LiteralBufferRef(layout_arr));
    let class_arr = module.consts.push_array([
        k_name, v_name, k_tag, m_get, aff0, k_stat, m_stat, aff0, c_two, layout_ref,
    ]);
    let class_buf_ref = module.consts.intern(Const::LiteralBufferRef(class_arr));

    // Build outer host function exercising `SwitchCase`, `PhiInput`, `Capture`, `DefineSendableClass`,
    // and `CoroutineTransfer` through `verify_module`.
    let cap_sym = module.sym.intern("captured_x");
    let host_name = module.sym.intern("host");
    let c_case_0 = module.consts.intern(Const::Int32(0));
    let host_id = {
        let mut b = FuncBuilder::new(
            &mut module,
            host_name,
            FunctionKind::Async,
            Dialect::DynamicEcma,
            FrameAbi::HERMES_DEFAULT,
            &[Ty::Any, Ty::Any],
        );
        let p_arg = b.param(1).expect("arg");
        let arm_0 = b.new_block();
        let arm_def = b.new_block();
        let join = b.new_block();

        b.emit_void(Op::Switch(Box::new(SwitchData {
            discriminant: p_arg,
            cases: vec![SwitchCase::new(c_case_0, arm_0)],
            default_dest: arm_def,
        })));

        b.switch_to_block(arm_0);
        let cls_val = b.emit_val(
            Op::DefineSendableClass(Box::new(DefineClassData {
                ctor: ctor_id,
                heritage: None,
                members: class_buf_ref,
                member_attrs: Vec::new(),
                count: 0,
            })),
            Ty::Any,
        );
        b.branch(join);

        b.switch_to_block(arm_def);
        let fn_val = b.emit_val(
            Op::DefineFunc {
                body: get_id,
                env: erek_ir::EnvBase::Current,
                captures: vec![Capture::new(cap_sym, p_arg)],
                length: 0,
            },
            Ty::Any,
        );
        b.branch(join);

        b.switch_to_block(join);
        let merged = b.emit_phi_edges(
            vec![
                PhiInput::normal(arm_0, cls_val),
                PhiInput::normal(arm_def, fn_val),
            ],
            Ty::Any,
        );
        let awaited = b.emit_val(Op::Await { value: merged }, Ty::Any);
        b.ret(Some(awaited));
        b.finish()
    };

    let report = verify_module(&module);
    assert!(report.is_ok(), "verify_module failed: {:?}", report.errors);

    // Inspect emitted ops in `host_id` through public `CoroutineTransfer` and `op::ClassMember*` APIs.
    let mut saw_await = false;
    let mut projected_members: Vec<ClassMember> = Vec::new();
    let mut projected_methods: Vec<ClassMethodMember> = Vec::new();
    for &bb in &module.func(host_id).expect("host").blocks {
        for &iid in &module.block(bb).expect("bb").insts {
            let op = &module.inst(iid).expect("inst").op;
            if let Some(ct) = op.coroutine_transfer() {
                assert_eq!(
                    ct,
                    CoroutineTransfer {
                        kind: CoroutinePayloadKind::Await,
                        handle: None,
                        payload: ct.payload,
                    }
                );
                saw_await = true;
            }
            op.for_each_class_member(&module, |m| projected_members.push(m));
            op.for_each_class_method(&module, |m| projected_methods.push(m));
        }
    }
    assert!(saw_await);
    assert_eq!(projected_members.len(), 3);
    assert_eq!(projected_members[0].value, ClassMemberValue::Value(v_name));
    assert_eq!(projected_methods.len(), 2);
    assert!(projected_methods[0].is_getter());
    assert!(!projected_methods[0].is_static);
    assert_eq!(projected_methods[1].func, stat_id);
    assert_eq!(projected_methods[1].kind, FunctionKind::Async);
    assert!(projected_methods[1].is_static);
}
