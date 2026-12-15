//! Hermetic L1 integration & 256 KiB-stack tests for `Dialect::StaticArkTS`
//! orthogonal static typed `Op`s, static `Effects`, `(ClassId, FieldId)`
//! entity remapping, `FuncBuilder` static helpers, and OOP hierarchy verification.

use erek_ir::effects::{AllocKind, CallEffect};
use erek_ir::query::peel_movs_and_check_casts;
use erek_ir::remap::{FragmentRemapper, remap_module_body};
use erek_ir::{
    ClassData, ClassId, Const, Dialect, Effects, EtsAsyncKind, FieldData, FieldId, FrameAbi,
    FuncBuilder, FuncId, FunctionData, FunctionKind, IdRemapper, Inst, MemClasses, Modifiers,
    Module, Op, Signature, SourceLang, StaticBinOp, StaticCmpOp, StaticCmpTy, StaticElemTy,
    StaticScalarTy, StaticTy, StaticUnOp, Sym, Ty, ValueId, VerifyErrorKind,
    modules_structurally_eq, verify_module,
};

#[test]
fn static_op_layout_and_effects_soundness_table() {
    assert!(
        std::mem::size_of::<Op>() <= 40,
        "Op size {} exceeded 40B budget",
        std::mem::size_of::<Op>()
    );
    assert!(
        std::mem::size_of::<Inst>() <= 64,
        "Inst size {} exceeded 64B budget",
        std::mem::size_of::<Inst>()
    );

    let mut m = Module::with_dialect(Dialect::StaticArkTS);
    let fn_sym = m.sym.intern("fx");
    let mut b = FuncBuilder::new(
        &mut m,
        fn_sym,
        FunctionKind::Function,
        Dialect::StaticArkTS,
        FrameAbi::for_static_arkts(true),
        &[Ty::Static(StaticTy::I32)],
    );
    b.set_modifiers(Modifiers::PUBLIC | Modifiers::STATIC);
    let p_unk = b.param(0).unwrap();
    let v_zero = b.const_i32(0);
    let v_five = b.const_i32(5);
    let v_neg1 = b.const_i32(-1);
    let v_min = b.const_i32(i32::MIN);
    b.ret(None);
    let _ = b.finish();

    let cid = ClassId::new(0);
    let fid = FieldId::new(0);
    let func_id = FuncId::new(0);
    let sym = Sym::new(0);

    // 1. Unconditionally PURE static ops.
    let pure_ops = [
        Op::StaticUnary {
            op: StaticUnOp::Neg,
            ty: StaticScalarTy::I32,
            src: p_unk,
        },
        Op::StaticUnary {
            op: StaticUnOp::BitNot,
            ty: StaticScalarTy::U64,
            src: p_unk,
        },
        Op::StaticUnary {
            op: StaticUnOp::FNeg,
            ty: StaticScalarTy::F64,
            src: p_unk,
        },
        Op::StaticBinary {
            op: StaticBinOp::Add,
            ty: StaticScalarTy::I32,
            lhs: p_unk,
            rhs: p_unk,
        },
        Op::StaticBinary {
            op: StaticBinOp::Mul,
            ty: StaticScalarTy::I64,
            lhs: p_unk,
            rhs: p_unk,
        },
        Op::StaticBinary {
            op: StaticBinOp::Cmp,
            ty: StaticScalarTy::I64,
            lhs: p_unk,
            rhs: p_unk,
        },
        Op::StaticBinary {
            op: StaticBinOp::FCmpg,
            ty: StaticScalarTy::F64,
            lhs: p_unk,
            rhs: p_unk,
        },
        // IEEE-754 floating-point division & remainder do not trap (`x_none`).
        Op::StaticBinary {
            op: StaticBinOp::Div,
            ty: StaticScalarTy::F64,
            lhs: p_unk,
            rhs: v_zero,
        },
        Op::StaticBinary {
            op: StaticBinOp::Rem,
            ty: StaticScalarTy::F32,
            lhs: p_unk,
            rhs: v_zero,
        },
        Op::StaticCompare {
            op: StaticCmpOp::Lt,
            ty: StaticCmpTy::I32,
            lhs: p_unk,
            rhs: v_five,
        },
        Op::StaticCompare {
            op: StaticCmpOp::Eq,
            ty: StaticCmpTy::Ref,
            lhs: p_unk,
            rhs: p_unk,
        },
        Op::StaticCast {
            from: StaticScalarTy::I32,
            to: StaticScalarTy::I64,
            src: p_unk,
        },
        Op::StaticInstanceOf {
            val: p_unk,
            target: cid,
        },
        Op::LoadType { class: cid },
        Op::EtsEquals {
            strict: false,
            lhs: p_unk,
            rhs: p_unk,
        },
        Op::EtsEquals {
            strict: true,
            lhs: p_unk,
            rhs: p_unk,
        },
        Op::EtsTypeOf { val: p_unk },
        Op::EtsIsTrue { val: p_unk },
        Op::EtsNullValue,
        Op::EtsIsNullValue { val: p_unk },
    ];
    for op in &pure_ops {
        assert_eq!(op.effects(), Effects::PURE, "{op:?} must be PURE");
        assert_eq!(op.effects_in(&m), Effects::PURE, "{op:?} effects_in");
        assert!(op.effects().is_removable_if_unused());
    }

    // 2. Trapping integer Div/UDiv/Rem/URem (`may_throw == true` baseline;
    //    `effects_in` refines proven non-zero constant divisor to PURE).
    for bin in [
        StaticBinOp::Div,
        StaticBinOp::UDiv,
        StaticBinOp::Rem,
        StaticBinOp::URem,
    ] {
        let unk_div = Op::StaticBinary {
            op: bin,
            ty: StaticScalarTy::I32,
            lhs: v_five,
            rhs: p_unk,
        };
        assert!(unk_div.effects().may_throw, "{unk_div:?}");
        assert!(unk_div.effects_in(&m).may_throw, "{unk_div:?}");
        assert!(!unk_div.effects().is_removable_if_unused());

        let zero_div = Op::StaticBinary {
            op: bin,
            ty: StaticScalarTy::I32,
            lhs: p_unk,
            rhs: v_zero,
        };
        assert!(zero_div.effects_in(&m).may_throw, "{zero_div:?}");

        let nz_div = Op::StaticBinary {
            op: bin,
            ty: StaticScalarTy::I32,
            lhs: p_unk,
            rhs: v_five,
        };
        assert!(nz_div.effects().may_throw);
        assert_eq!(nz_div.effects_in(&m), Effects::PURE, "{nz_div:?}");

        // In `static_core` (`isa.yaml:1295-1324`), `INT32_MIN / -1 == INT32_MIN`
        // and `INT32_MIN % -1 == 0` without trapping (`-1 != 0`).
        let min_neg1 = Op::StaticBinary {
            op: bin,
            ty: StaticScalarTy::I32,
            lhs: v_min,
            rhs: v_neg1,
        };
        assert_eq!(min_neg1.effects_in(&m), Effects::PURE, "{min_neg1:?}");
    }

    // 3. Throwing type/null guards (`THROWS` only, zero memory writes/calls).
    for guard in [
        Op::CheckCast {
            val: p_unk,
            target: cid,
            non_null: false,
        },
        Op::CheckCast {
            val: p_unk,
            target: cid,
            non_null: true,
        },
        Op::EtsNullCheck { val: p_unk },
    ] {
        assert_eq!(
            guard.effects(),
            Effects {
                may_throw: true,
                ..Effects::PURE
            }
        );
        assert!(!guard.effects().is_removable_if_unused());
    }

    // 4. Typed allocations: `NewObject` may trigger first-use class static
    //    initialization (`MemClasses::ALL` + `UnknownCallee` + `AllocKind::Object`);
    //    `NewArray` allocates `AllocKind::Array` + `may_throw`.
    let new_obj_expected = Effects {
        reads: MemClasses::ALL,
        writes: MemClasses::ALL,
        may_throw: true,
        may_call: CallEffect::UnknownCallee,
        allocs: AllocKind::Object,
    };
    assert_eq!(Op::NewObject { class: cid }.effects(), new_obj_expected);
    assert_eq!(
        Op::NewObject { class: cid }.effects_in(&m),
        new_obj_expected
    );
    assert_eq!(
        Op::NewArray {
            array_class: cid,
            len: p_unk,
        }
        .effects(),
        Effects {
            allocs: AllocKind::Array,
            may_throw: true,
            ..Effects::PURE
        }
    );

    // 5. Typed instance/array heap loads (`READS_HEAP | THROWS`) & stores (`READS_HEAP | WRITES_HEAP | THROWS`),
    //    vs. `LoadStaticField` / `StoreStaticField` which may trigger first-use class static initialization!
    for load in [
        Op::ArrayLen { arr: p_unk },
        Op::LoadField {
            obj: p_unk,
            class: cid,
            field: fid,
        },
        Op::LoadElem {
            arr: p_unk,
            idx: v_zero,
            elem_ty: StaticElemTy::I32,
        },
    ] {
        assert_eq!(
            load.effects(),
            Effects {
                reads: MemClasses::HEAP,
                may_throw: true,
                ..Effects::PURE
            },
            "{load:?}"
        );
    }
    for store in [
        Op::StoreField {
            obj: p_unk,
            class: cid,
            field: fid,
            val: v_five,
        },
        Op::StoreElem {
            arr: p_unk,
            idx: v_zero,
            val: v_five,
            elem_ty: StaticElemTy::I32,
        },
    ] {
        assert_eq!(
            store.effects(),
            Effects {
                reads: MemClasses::HEAP,
                writes: MemClasses::HEAP,
                may_throw: true,
                ..Effects::PURE
            },
            "{store:?}"
        );
    }
    for static_field_op in [
        Op::LoadStaticField {
            class: cid,
            field: fid,
        },
        Op::StoreStaticField {
            class: cid,
            field: fid,
            val: v_five,
        },
    ] {
        let expected = Effects {
            reads: MemClasses::ALL,
            writes: MemClasses::ALL,
            may_throw: true,
            may_call: CallEffect::UnknownCallee,
            allocs: AllocKind::Unknown,
        };
        assert_eq!(static_field_op.effects(), expected, "{static_field_op:?}");
        assert_eq!(
            static_field_op.effects_in(&m),
            expected,
            "{static_field_op:?}"
        );
        assert!(!static_field_op.effects().is_removable_if_unused());
    }

    // 6. Static/virtual calls, ETS dynamic-name ops, and stackless async ops.
    for call_op in [
        Op::CallStatic {
            callee: func_id,
            args: Box::new([p_unk]),
        },
        Op::CallVirt {
            callee: func_id,
            receiver: p_unk,
            args: Box::new([v_five]),
        },
        Op::EtsLoadByName {
            obj: p_unk,
            field: sym,
        },
        Op::EtsStoreByName {
            obj: p_unk,
            field: sym,
            val: v_five,
        },
        Op::EtsCallByName {
            receiver: p_unk,
            method: sym,
            args: Box::new([v_five]),
        },
    ] {
        let e = call_op.effects();
        assert_eq!(e.reads, MemClasses::ALL, "{call_op:?}");
        assert_eq!(e.writes, MemClasses::ALL, "{call_op:?}");
        assert!(e.may_throw, "{call_op:?}");
        assert_eq!(e.may_call, CallEffect::UnknownCallee, "{call_op:?}");
        assert_eq!(e.allocs, AllocKind::Unknown, "{call_op:?}");
    }
    for kind in [
        EtsAsyncKind::Dispatch,
        EtsAsyncKind::Await,
        EtsAsyncKind::Unpack,
        EtsAsyncKind::Resolve,
        EtsAsyncKind::Reject,
    ] {
        let arg = kind.expects_arg().then_some(p_unk);
        let e = Op::EtsAsyncOp { kind, arg }.effects();
        assert!(e.reads.contains(MemClasses::HEAP));
        assert!(e.reads.contains(MemClasses::ITERATOR));
        assert!(e.writes.contains(MemClasses::HEAP));
        assert!(e.writes.contains(MemClasses::ITERATOR));
        assert!(e.may_throw);
        assert_eq!(e.may_call, CallEffect::UnknownCallee);
    }
}

struct ShiftingStaticRemapper;

impl IdRemapper for ShiftingStaticRemapper {
    fn remap_sym(&mut self, id: Sym) -> Sym {
        Sym::new(id.raw() + 100)
    }

    fn remap_class(&mut self, id: ClassId) -> ClassId {
        ClassId::new(id.raw() + 200)
    }

    fn remap_field(&mut self, pre_remap_class: ClassId, id: FieldId) -> FieldId {
        // Verify `pre_remap_class` is the ORIGINAL unshifted `ClassId` (< 200)!
        assert!(
            pre_remap_class.raw() < 200,
            "remap_field must receive pre-remap ClassId, got {pre_remap_class}"
        );
        FieldId::new(pre_remap_class.raw() * 10 + id.raw() + 300)
    }

    fn remap_func(&mut self, id: FuncId) -> FuncId {
        FuncId::new(id.raw() + 400)
    }

    fn remap_value(&mut self, id: ValueId) -> ValueId {
        ValueId::new(id.raw() + 500)
    }
}

#[test]
fn remap_ids_rewrites_all_28_static_ops_including_pre_remap_class_field_pairs() {
    let v1 = ValueId::new(1);
    let v2 = ValueId::new(2);
    let v3 = ValueId::new(3);
    let c1 = ClassId::new(4);
    let c2 = ClassId::new(5);
    let fld1 = FieldId::new(6);
    let fld2 = FieldId::new(7);
    let fn1 = FuncId::new(8);
    let s1 = Sym::new(9);

    let mut ops = vec![
        Op::StaticUnary {
            op: StaticUnOp::Neg,
            ty: StaticScalarTy::I32,
            src: v1,
        },
        Op::StaticBinary {
            op: StaticBinOp::Sub,
            ty: StaticScalarTy::I64,
            lhs: v1,
            rhs: v2,
        },
        Op::StaticCompare {
            op: StaticCmpOp::Ge,
            ty: StaticCmpTy::U32,
            lhs: v1,
            rhs: v2,
        },
        Op::StaticCast {
            from: StaticScalarTy::I32,
            to: StaticScalarTy::U1,
            src: v1,
        },
        Op::CheckCast {
            val: v1,
            target: c1,
            non_null: true,
        },
        Op::StaticInstanceOf {
            val: v1,
            target: c1,
        },
        Op::LoadType { class: c1 },
        Op::NewObject { class: c1 },
        Op::NewArray {
            array_class: c2,
            len: v1,
        },
        Op::ArrayLen { arr: v1 },
        Op::LoadField {
            obj: v1,
            class: c1,
            field: fld1,
        },
        Op::StoreField {
            obj: v1,
            class: c1,
            field: fld1,
            val: v2,
        },
        Op::LoadStaticField {
            class: c2,
            field: fld2,
        },
        Op::StoreStaticField {
            class: c2,
            field: fld2,
            val: v3,
        },
        Op::LoadElem {
            arr: v1,
            idx: v2,
            elem_ty: StaticElemTy::F64,
        },
        Op::StoreElem {
            arr: v1,
            idx: v2,
            val: v3,
            elem_ty: StaticElemTy::F64,
        },
        Op::CallStatic {
            callee: fn1,
            args: Box::new([v1, v2]),
        },
        Op::CallVirt {
            callee: fn1,
            receiver: v1,
            args: Box::new([v2, v3]),
        },
        Op::EtsLoadByName { obj: v1, field: s1 },
        Op::EtsStoreByName {
            obj: v1,
            field: s1,
            val: v2,
        },
        Op::EtsCallByName {
            receiver: v1,
            method: s1,
            args: Box::new([v2, v3]),
        },
        Op::EtsNullCheck { val: v1 },
        Op::EtsEquals {
            strict: true,
            lhs: v1,
            rhs: v2,
        },
        Op::EtsTypeOf { val: v1 },
        Op::EtsIsTrue { val: v1 },
        Op::EtsNullValue,
        Op::EtsIsNullValue { val: v1 },
        Op::EtsAsyncOp {
            kind: EtsAsyncKind::Dispatch,
            arg: None,
        },
        Op::EtsAsyncOp {
            kind: EtsAsyncKind::Resolve,
            arg: Some(v1),
        },
    ];

    let mut remapper = ShiftingStaticRemapper;
    for op in &mut ops {
        op.remap_ids(&mut remapper);
    }

    let rv1 = ValueId::new(501);
    let rv2 = ValueId::new(502);
    let rv3 = ValueId::new(503);
    let rc1 = ClassId::new(204);
    let rc2 = ClassId::new(205);
    let rfld1 = FieldId::new(4 * 10 + 6 + 300);
    let rfld2 = FieldId::new(5 * 10 + 7 + 300);
    let rfn1 = FuncId::new(408);
    let rs1 = Sym::new(109);

    assert_eq!(
        ops[4],
        Op::CheckCast {
            val: rv1,
            target: rc1,
            non_null: true,
        }
    );
    assert_eq!(
        ops[8],
        Op::NewArray {
            array_class: rc2,
            len: rv1,
        }
    );
    assert_eq!(
        ops[10],
        Op::LoadField {
            obj: rv1,
            class: rc1,
            field: rfld1,
        }
    );
    assert_eq!(
        ops[11],
        Op::StoreField {
            obj: rv1,
            class: rc1,
            field: rfld1,
            val: rv2,
        }
    );
    assert_eq!(
        ops[12],
        Op::LoadStaticField {
            class: rc2,
            field: rfld2,
        }
    );
    assert_eq!(
        ops[13],
        Op::StoreStaticField {
            class: rc2,
            field: rfld2,
            val: rv3,
        }
    );
    assert_eq!(
        ops[16],
        Op::CallStatic {
            callee: rfn1,
            args: Box::new([rv1, rv2]),
        }
    );
    assert_eq!(
        ops[17],
        Op::CallVirt {
            callee: rfn1,
            receiver: rv1,
            args: Box::new([rv2, rv3]),
        }
    );
    assert_eq!(
        ops[18],
        Op::EtsLoadByName {
            obj: rv1,
            field: rs1,
        }
    );
    assert_eq!(
        ops[19],
        Op::EtsStoreByName {
            obj: rv1,
            field: rs1,
            val: rv2,
        }
    );
    assert_eq!(
        ops[20],
        Op::EtsCallByName {
            receiver: rv1,
            method: rs1,
            args: Box::new([rv2, rv3]),
        }
    );
    assert_eq!(
        ops[27],
        Op::EtsAsyncOp {
            kind: EtsAsyncKind::Dispatch,
            arg: None,
        }
    );
    assert_eq!(
        ops[28],
        Op::EtsAsyncOp {
            kind: EtsAsyncKind::Resolve,
            arg: Some(rv1),
        }
    );
}

#[test]
fn valid_static_arkts_oop_hierarchy_and_all_28_builders_verify_cleanly() {
    let mut m = Module::with_dialect(Dialect::StaticArkTS);

    // 0: External root `Lstd/core/Object;`
    let obj_desc = m.sym.intern("Lstd/core/Object;");
    let obj_name = m.sym.intern("Object");
    let mut obj_cls = ClassData::new(obj_desc, obj_name);
    obj_cls.source_lang = SourceLang::ArkTS;
    obj_cls.modifiers = Modifiers::PUBLIC | Modifiers::EXTERNAL;
    let obj_cid = ClassId::new(m.classes.len() as u32);
    m.classes.push(obj_cls);

    // 1: Interface `Lpkg/Speakable;`
    let iface_desc = m.sym.intern("Lpkg/Speakable;");
    let iface_name = m.sym.intern("Speakable");
    let mut iface_cls = ClassData::new(iface_desc, iface_name);
    iface_cls.source_lang = SourceLang::ArkTS;
    iface_cls.modifiers = Modifiers::PUBLIC | Modifiers::INTERFACE | Modifiers::ABSTRACT;
    let iface_cid = ClassId::new(m.classes.len() as u32);
    m.classes.push(iface_cls);

    // 2: Base class `Lpkg/Animal;` extending `Object`, implementing `Speakable`
    let animal_desc = m.sym.intern("Lpkg/Animal;");
    let animal_name = m.sym.intern("Animal");
    let age_sym = m.sym.intern("age");
    let count_sym = m.sym.intern("population");
    let mut animal_cls = ClassData::new(animal_desc, animal_name);
    animal_cls.source_lang = SourceLang::ArkTS;
    animal_cls.modifiers = Modifiers::PUBLIC | Modifiers::ABSTRACT;
    animal_cls.super_class = Some(obj_cid);
    animal_cls.interfaces.push(iface_cid);
    animal_cls.fields.push(FieldData {
        name: age_sym,
        ty: Ty::Static(StaticTy::I32),
        modifiers: Modifiers::PROTECTED,
        initial_value: None,
        annotations: Vec::new(),
    });
    let zero_cid = m.consts.intern(Const::Int32(0));
    animal_cls.fields.push(FieldData {
        name: count_sym,
        ty: Ty::Static(StaticTy::I64),
        modifiers: Modifiers::PUBLIC | Modifiers::STATIC | Modifiers::VOLATILE,
        initial_value: Some(zero_cid),
        annotations: Vec::new(),
    });
    let animal_cid = ClassId::new(m.classes.len() as u32);
    m.classes.push(animal_cls);

    // 3: Concrete derived class `Lpkg/Dog;` extending `Animal`
    let dog_desc = m.sym.intern("Lpkg/Dog;");
    let dog_name = m.sym.intern("Dog");
    let mut dog_cls = ClassData::new(dog_desc, dog_name);
    dog_cls.source_lang = SourceLang::ArkTS;
    dog_cls.modifiers = Modifiers::PUBLIC | Modifiers::FINAL;
    dog_cls.super_class = Some(animal_cid);
    let dog_cid = ClassId::new(m.classes.len() as u32);
    m.classes.push(dog_cls);

    // 4: Array descriptor class `[I` (`StaticTy::Reference(int_arr_cid)`)
    let int_arr_desc = m.sym.intern("[I");
    let mut int_arr_cls = ClassData::new(int_arr_desc, int_arr_desc);
    int_arr_cls.source_lang = SourceLang::ArkTS;
    int_arr_cls.modifiers = Modifiers::PUBLIC | Modifiers::FINAL | Modifiers::EXTERNAL;
    int_arr_cls.super_class = Some(obj_cid);
    let int_arr_cid = ClassId::new(m.classes.len() as u32);
    m.classes.push(int_arr_cls);

    // External constructor & virtual method declarations (`Modifiers::EXTERNAL`, zero blocks).
    let ctor_sym = m.sym.intern("<ctor>");
    let mut dog_ctor = FunctionData::with_dialect_and_modifiers(
        dog_cid,
        ctor_sym,
        FunctionKind::Constructor,
        Dialect::StaticArkTS,
        Modifiers::PUBLIC | Modifiers::EXTERNAL,
    );
    dog_ctor.sig = Some(Signature {
        return_ty: Some(Ty::Static(StaticTy::Void)),
        param_tys: vec![
            Ty::Static(StaticTy::Reference(dog_cid)),
            Ty::Static(StaticTy::I32),
        ],
    });
    let dog_ctor_fid = FuncId::new(m.functions.len() as u32);
    m.functions.push(dog_ctor);
    m.classes[dog_cid.index()].methods.push(dog_ctor_fid);

    let speak_sym = m.sym.intern("speak");
    let mut speak_fn = FunctionData::with_dialect_and_modifiers(
        iface_cid,
        speak_sym,
        FunctionKind::Function,
        Dialect::StaticArkTS,
        Modifiers::PUBLIC | Modifiers::ABSTRACT | Modifiers::VARARGS,
    );
    assert!(!speak_fn.is_external());
    assert!(speak_fn.is_bodyless());
    speak_fn.sig = Some(Signature {
        return_ty: Some(Ty::Static(StaticTy::I32)),
        param_tys: vec![Ty::Static(StaticTy::Reference(iface_cid))],
    });
    let speak_fid = FuncId::new(m.functions.len() as u32);
    m.functions.push(speak_fn);
    m.classes[iface_cid.index()].methods.push(speak_fid);

    // Synthetic static coroutine worker exercising all 28 static `Op` variants via `FuncBuilder`.
    let run_sym = m.sym.intern("exercise_all_static_ops");
    let dyn_field_sym = m.sym.intern("tag");
    let dyn_method_sym = m.sym.intern("ping");
    let mut b = FuncBuilder::in_class(
        &mut m,
        dog_cid,
        run_sym,
        FunctionKind::Async,
        Dialect::StaticArkTS,
        FrameAbi::for_static_arkts(true),
        &[Ty::Static(StaticTy::I32), Ty::Any],
    );
    b.set_modifiers(Modifiers::PUBLIC | Modifiers::STATIC | Modifiers::SYNTHETIC);
    b.set_sig(Some(Signature {
        return_ty: Some(Ty::Any),
        param_tys: vec![Ty::Static(StaticTy::I32), Ty::Any],
    }));

    let p_n = b.param(0).unwrap();
    let p_any = b.param(1).unwrap();

    // Coroutine prologue dispatch (`has_result() == false`).
    assert_eq!(b.ets_async_op(EtsAsyncKind::Dispatch, None, Ty::Any), None);

    let neg = b.static_unary(StaticUnOp::Neg, StaticScalarTy::I32, p_n);
    let two = b.const_i32(2);
    let sum = b.static_binary(StaticBinOp::Add, StaticScalarTy::I32, neg, two);
    let wide = b.static_cast(StaticScalarTy::I32, StaticScalarTy::I64, sum);
    let cmp3 = b.static_binary(StaticBinOp::Cmp, StaticScalarTy::I64, wide, wide);
    let _is_lt = b.static_compare(StaticCmpOp::Lt, StaticCmpTy::I32, cmp3, p_n);

    let _ty_lit = b.load_type(dog_cid, Ty::Static(StaticTy::Reference(obj_cid)));
    let raw_dog = b.new_object(dog_cid);
    let _ctor_void = b.call_static(dog_ctor_fid, [raw_dog, p_n]);
    let mov_dog = b.emit_val(
        Op::Mov { src: raw_dog },
        Ty::Static(StaticTy::Reference(animal_cid)),
    );
    let as_dog = b.check_cast(mov_dog, dog_cid, true);
    let _is_iface = b.static_instance_of(as_dog, iface_cid);

    // Instance & static fields.
    b.store_field(as_dog, animal_cid, FieldId::new(0), p_n);
    let age_loaded = b.load_field(as_dog, animal_cid, FieldId::new(0));
    let pop_prev = b.load_static_field(animal_cid, FieldId::new(1));
    let pop_next = b.static_binary(StaticBinOp::Add, StaticScalarTy::I64, pop_prev, wide);
    b.store_static_field(animal_cid, FieldId::new(1), pop_next);

    // Typed array allocation, length, load & store.
    let arr = b.new_array(int_arr_cid, p_n);
    let len = b.array_len(arr);
    let idx0 = b.const_i32(0);
    b.store_elem(arr, idx0, age_loaded, StaticElemTy::I32);
    let elem0 = b.load_elem(arr, idx0, StaticElemTy::I32, Ty::Static(StaticTy::I32));
    let virt_res = b.call_virt(speak_fid, as_dog, [elem0, len]);

    // ETS runtime & async operations.
    b.ets_null_check(p_any);
    b.ets_store_by_name(p_any, dyn_field_sym, virt_res);
    let by_name = b.ets_load_by_name(p_any, dyn_field_sym, Ty::Any);
    let called_name = b.ets_call_by_name(p_any, dyn_method_sym, [by_name], Ty::Any);
    let nv = b.ets_null_value();
    let _is_nv = b.ets_is_null_value(nv);
    let _eq = b.ets_equals(true, called_name, nv);
    let _typeof_s = b.ets_type_of(called_name, Ty::Any);
    let _truthy = b.ets_is_true(called_name);

    let awaited = b
        .ets_async_op(EtsAsyncKind::Await, Some(called_name), Ty::Any)
        .unwrap();
    let unpacked = b
        .ets_async_op(EtsAsyncKind::Unpack, Some(awaited), Ty::Any)
        .unwrap();
    let _rejected = b
        .ets_async_op(EtsAsyncKind::Reject, Some(nv), Ty::Any)
        .unwrap();
    let resolved = b
        .ets_async_op(EtsAsyncKind::Resolve, Some(unpacked), Ty::Any)
        .unwrap();
    b.ret(Some(resolved));
    let worker_fid = b.finish();

    assert!(m.functions[worker_fid.index()].is_synthetic());
    assert!(!m.functions[worker_fid.index()].is_external());
    assert_eq!(peel_movs_and_check_casts(&m, as_dog), raw_dog);

    let report = verify_module(&m);
    assert!(
        report.is_ok(),
        "valid StaticArkTS module must verify cleanly: {:?}",
        report.errors
    );

    // Identity remap + structural equivalence round-trip across all 28 static ops.
    let mut cloned = m.clone();
    let mut identity = FragmentRemapper::default();
    remap_module_body(&mut cloned, &mut identity);
    assert_eq!(modules_structurally_eq(&m, &cloned), Ok(()));
}

#[test]
fn verify_module_rejects_invalid_static_ops_field_mismatches_and_super_cycles() {
    let mut m = Module::with_dialect(Dialect::StaticArkTS);

    let ext_sym = m.sym.intern("Lpkg/Ext;");
    let inst_f_sym = m.sym.intern("inst_f");
    let stat_f_sym = m.sym.intern("stat_f");
    let mut ext_cls = ClassData::new(ext_sym, ext_sym);
    ext_cls.source_lang = SourceLang::ArkTS;
    ext_cls.modifiers = Modifiers::PUBLIC | Modifiers::EXTERNAL;
    ext_cls.fields.push(FieldData {
        name: inst_f_sym,
        ty: Ty::Static(StaticTy::I32),
        modifiers: Modifiers::PUBLIC | Modifiers::EXTERNAL,
        initial_value: None,
        annotations: Vec::new(),
    });
    ext_cls.fields.push(FieldData {
        name: stat_f_sym,
        ty: Ty::Static(StaticTy::I32),
        modifiers: Modifiers::PUBLIC | Modifiers::STATIC | Modifiers::EXTERNAL,
        initial_value: None,
        annotations: Vec::new(),
    });
    let ext_cid = ClassId::new(m.classes.len() as u32);
    m.classes.push(ext_cls);

    // 2-node inheritance cycle: `CycA (1) -> CycB (2) -> CycA (1)`.
    let cyc_a_sym = m.sym.intern("Lpkg/CycA;");
    let cyc_b_sym = m.sym.intern("Lpkg/CycB;");
    let cyc_a_cid = ClassId::new(1);
    let cyc_b_cid = ClassId::new(2);
    let mut cyc_a = ClassData::new(cyc_a_sym, cyc_a_sym);
    cyc_a.super_class = Some(cyc_b_cid);
    let mut cyc_b = ClassData::new(cyc_b_sym, cyc_b_sym);
    cyc_b.super_class = Some(cyc_a_cid);
    m.classes.push(cyc_a);
    m.classes.push(cyc_b);

    let fn_sym = m.sym.intern("bad_static");
    let mut b = FuncBuilder::in_class(
        &mut m,
        ext_cid,
        fn_sym,
        FunctionKind::Function,
        Dialect::StaticArkTS,
        FrameAbi::for_static_arkts(true),
        &[Ty::Any],
    );
    b.set_modifiers(Modifiers::PUBLIC | Modifiers::STATIC);
    let p0 = b.param(0).unwrap();

    let oob_cls = ClassId::new(999);
    let oob_fld = FieldId::new(888);
    let oob_fn = FuncId::new(777);
    let oob_sym = Sym::new(666);

    // OOB ClassId on all 9 ClassId-bearing static ops.
    let _ = b.check_cast(p0, oob_cls, false);
    let _ = b.static_instance_of(p0, oob_cls);
    let _ = b.load_type(oob_cls, Ty::Any);
    let _ = b.emit_val(Op::NewObject { class: oob_cls }, Ty::Any);
    let _ = b.emit_val(
        Op::NewArray {
            array_class: oob_cls,
            len: p0,
        },
        Ty::Any,
    );
    let _ = b.load_field(p0, oob_cls, FieldId::new(0));
    b.store_field(p0, oob_cls, FieldId::new(0), p0);
    let _ = b.load_static_field(oob_cls, FieldId::new(0));
    b.store_static_field(oob_cls, FieldId::new(0), p0);

    // OOB FieldId on valid external class across all 4 field ops.
    let _ = b.load_field(p0, ext_cid, oob_fld);
    b.store_field(p0, ext_cid, oob_fld, p0);
    let _ = b.load_static_field(ext_cid, oob_fld);
    b.store_static_field(ext_cid, oob_fld, p0);

    // Swapped STATIC vs instance field access (caught even on `is_external()` class!).
    let _ = b.load_field(p0, ext_cid, FieldId::new(1)); // FieldId(1) is STATIC!
    b.store_field(p0, ext_cid, FieldId::new(1), p0);
    let _ = b.load_static_field(ext_cid, FieldId::new(0)); // FieldId(0) is non-STATIC!
    b.store_static_field(ext_cid, FieldId::new(0), p0);

    // OOB FuncId on CallStatic / CallVirt & OOB Sym on EtsLoadByName / EtsStoreByName / EtsCallByName.
    let _ = b.call_static(oob_fn, [p0]);
    let _ = b.call_virt(oob_fn, p0, []);
    let _ = b.ets_load_by_name(p0, oob_sym, Ty::Any);
    b.ets_store_by_name(p0, oob_sym, p0);
    let _ = b.ets_call_by_name(p0, oob_sym, [], Ty::Any);

    // Malformed EtsAsyncOp shapes (`Dispatch` with Some(p0), `Await/Unpack/Resolve/Reject` with None).
    b.emit_void(Op::EtsAsyncOp {
        kind: EtsAsyncKind::Dispatch,
        arg: Some(p0),
    });
    for kind in [
        EtsAsyncKind::Await,
        EtsAsyncKind::Unpack,
        EtsAsyncKind::Resolve,
        EtsAsyncKind::Reject,
    ] {
        let _ = b.emit_val(Op::EtsAsyncOp { kind, arg: None }, Ty::Any);
    }

    b.ret(None);
    let _ = b.finish();

    let r = verify_module(&m);
    assert!(!r.is_ok());

    assert!(
        r.errors.iter().any(|e| matches!(
            e.kind,
            VerifyErrorKind::ClassInheritanceCycle(c) if c == cyc_a_cid || c == cyc_b_cid
        )),
        "expected ClassInheritanceCycle, got: {:?}",
        r.errors
    );
    let oob_cls_inst_count = r
        .errors
        .iter()
        .filter(|e| {
            e.inst.is_some()
                && matches!(e.kind, VerifyErrorKind::ClassOutOfRange(c) if c == oob_cls)
        })
        .count();
    assert_eq!(oob_cls_inst_count, 9, "all 9 OOB ClassId ops must report");
    let oob_cls_ty_count = r
        .errors
        .iter()
        .filter(|e| {
            e.inst.is_none()
                && matches!(e.kind, VerifyErrorKind::ClassOutOfRange(c) if c == oob_cls)
        })
        .count();
    assert_eq!(
        oob_cls_ty_count, 1,
        "CheckCast result Value::ty StaticTy::Reference(oob_cls) must also report"
    );

    let oob_fld_count = r
        .errors
        .iter()
        .filter(|e| {
            matches!(
                e.kind,
                VerifyErrorKind::FieldOutOfRange { class, field }
                    if class == ext_cid && field == oob_fld
            )
        })
        .count();
    assert_eq!(oob_fld_count, 4);

    assert_eq!(
        r.errors
            .iter()
            .filter(|e| {
                matches!(
                    e.kind,
                    VerifyErrorKind::FieldStaticMismatch {
                        class,
                        field,
                        expected_static: false,
                    } if class == ext_cid && field == FieldId::new(1)
                )
            })
            .count(),
        2
    );
    assert_eq!(
        r.errors
            .iter()
            .filter(|e| {
                matches!(
                    e.kind,
                    VerifyErrorKind::FieldStaticMismatch {
                        class,
                        field,
                        expected_static: true,
                    } if class == ext_cid && field == FieldId::new(0)
                )
            })
            .count(),
        2
    );
    assert_eq!(
        r.errors
            .iter()
            .filter(|e| matches!(e.kind, VerifyErrorKind::FuncOutOfRange(f) if f == oob_fn))
            .count(),
        2
    );
    assert_eq!(
        r.errors
            .iter()
            .filter(|e| matches!(e.kind, VerifyErrorKind::SymOutOfRange(s) if s == oob_sym))
            .count(),
        3
    );
    assert_eq!(
        r.errors
            .iter()
            .filter(|e| matches!(e.kind, VerifyErrorKind::InvalidOpModifier { .. }))
            .count(),
        5
    );
}

#[test]
fn deep_5000_class_inheritance_chain_verifies_on_256kib_stack() {
    let handle = std::thread::Builder::new()
        .name("static-oop-256k".into())
        .stack_size(256 * 1024)
        .spawn(|| {
            let mut m = Module::with_dialect(Dialect::StaticArkTS);
            let depth = 5_000usize;
            for i in 0..depth {
                let sym = m.sym.intern(&format!("Lpkg/Chain{i};"));
                let mut cls = ClassData::new(sym, sym);
                cls.source_lang = SourceLang::ArkTS;
                cls.modifiers = Modifiers::PUBLIC;
                if i > 0 {
                    cls.super_class = Some(ClassId::new((i - 1) as u32));
                }
                m.classes.push(cls);
            }

            // Valid 5,000-deep linear inheritance chain must verify cleanly in O(N) with O(1) stack.
            let ok_report = verify_module(&m);
            assert!(
                ok_report.is_ok(),
                "5000-class acyclic hierarchy failed: {:?}",
                ok_report.errors
            );

            // Closing the root back to the leaf (`ClassId(0) -> ClassId(4999)`) forms a
            // 5,000-node cycle and must be rejected cleanly without stack overflow!
            m.classes[0].super_class = Some(ClassId::new((depth - 1) as u32));
            let cyc_report = verify_module(&m);
            assert!(
                cyc_report
                    .errors
                    .iter()
                    .any(|e| matches!(e.kind, VerifyErrorKind::ClassInheritanceCycle(_))),
                "5000-class cycle must be rejected: {:?}",
                cyc_report.errors
            );
        })
        .unwrap();
    handle.join().unwrap();
}

#[test]
fn first_use_class_init_effects_block_unsound_static_field_reordering() {
    // Counterexample (P1-4): Class A's static initializer mutates Class B's static field `g`.
    // Therefore `a = LoadStaticField(A.f)` followed by `b = LoadStaticField(B.g)` MUST carry
    // `writes: MemClasses::ALL` and `may_call: CallEffect::UnknownCallee` on both loads (and on
    // `NewObject(A)` / `StoreStaticField(A.f)`), preventing GVN/scheduling from reordering them.
    let mut m = Module::with_dialect(Dialect::StaticArkTS);

    let a_sym = m.sym.intern("Lpkg/ClassA;");
    let b_sym = m.sym.intern("Lpkg/ClassB;");
    let f_sym = m.sym.intern("f");
    let g_sym = m.sym.intern("g");

    let mut cls_a = ClassData::new(a_sym, a_sym);
    cls_a.source_lang = SourceLang::ArkTS;
    cls_a.fields.push(FieldData {
        name: f_sym,
        ty: Ty::Static(StaticTy::I32),
        modifiers: Modifiers::PUBLIC | Modifiers::STATIC,
        initial_value: None,
        annotations: Vec::new(),
    });
    let cid_a = ClassId::new(m.classes.len() as u32);
    m.classes.push(cls_a);

    let mut cls_b = ClassData::new(b_sym, b_sym);
    cls_b.source_lang = SourceLang::ArkTS;
    cls_b.fields.push(FieldData {
        name: g_sym,
        ty: Ty::Static(StaticTy::I32),
        modifiers: Modifiers::PUBLIC | Modifiers::STATIC,
        initial_value: None,
        annotations: Vec::new(),
    });
    let cid_b = ClassId::new(m.classes.len() as u32);
    m.classes.push(cls_b);

    // Static initializer of ClassA writes `ClassB.g = 99`.
    let init_sym = m.sym.intern("class_init_a");
    let mut init_b = FuncBuilder::in_class(
        &mut m,
        cid_a,
        init_sym,
        FunctionKind::Function,
        Dialect::StaticArkTS,
        FrameAbi::for_static_arkts(true),
        &[],
    );
    init_b.set_modifiers(Modifiers::STATIC);
    init_b.set_role(erek_ir::FuncRole::ClassStaticInit);
    let c99 = init_b.const_i32(99);
    init_b.store_static_field(cid_b, FieldId::new(0), c99);
    init_b.ret(None);
    let _ = init_b.finish();

    // Reader loads `a = LoadStaticField(ClassA.f)`, then `b = LoadStaticField(ClassB.g)`.
    let reader_sym = m.sym.intern("read_pair");
    let mut rb = FuncBuilder::in_class(
        &mut m,
        cid_b,
        reader_sym,
        FunctionKind::Function,
        Dialect::StaticArkTS,
        FrameAbi::for_static_arkts(true),
        &[],
    );
    rb.set_modifiers(Modifiers::PUBLIC | Modifiers::STATIC);
    let (load_a_iid, a_val) = rb.emit_val_with_id(
        Op::LoadStaticField {
            class: cid_a,
            field: FieldId::new(0),
        },
        Ty::Static(StaticTy::I32),
    );
    let b_val = rb.load_static_field(cid_b, FieldId::new(0));
    let sum = rb.static_binary(StaticBinOp::Add, StaticScalarTy::I32, a_val, b_val);
    rb.ret(Some(sum));
    let _ = rb.finish();

    assert!(verify_module(&m).is_ok());

    let eff_a = m.inst(load_a_iid).unwrap().op.effects_in(&m);
    assert_eq!(eff_a.may_call, CallEffect::UnknownCallee);
    assert!(eff_a.writes.contains(MemClasses::HEAP));
    assert_eq!(eff_a.reads, MemClasses::ALL);
    assert_eq!(eff_a.writes, MemClasses::ALL);
    assert!(eff_a.may_throw);
    assert!(!eff_a.is_removable_if_unused());
}

#[test]
fn interfaces_diamond_oob_and_cycles_verify_on_256kib_stack() {
    // 1. Valid diamond interface hierarchy (`Impl -> {I1, I2} -> IBase`) passes with 0 errors.
    let mut m = Module::with_dialect(Dialect::StaticArkTS);
    let mk_iface = |m: &mut Module, desc: &str| -> ClassId {
        let s = m.sym.intern(desc);
        let mut c = ClassData::new(s, s);
        c.source_lang = SourceLang::ArkTS;
        c.modifiers = Modifiers::PUBLIC | Modifiers::INTERFACE | Modifiers::ABSTRACT;
        let cid = ClassId::new(m.classes.len() as u32);
        m.classes.push(c);
        cid
    };
    let ibase = mk_iface(&mut m, "Lpkg/IBase;");
    let i1 = mk_iface(&mut m, "Lpkg/I1;");
    let i2 = mk_iface(&mut m, "Lpkg/I2;");
    m.classes[i1.index()].interfaces.push(ibase);
    m.classes[i2.index()].interfaces.push(ibase);

    let impl_sym = m.sym.intern("Lpkg/Impl;");
    let mut impl_cls = ClassData::new(impl_sym, impl_sym);
    impl_cls.source_lang = SourceLang::ArkTS;
    impl_cls.interfaces.extend([i1, i2]);
    let impl_cid = ClassId::new(m.classes.len() as u32);
    m.classes.push(impl_cls);

    let r_ok = verify_module(&m);
    assert!(
        r_ok.is_ok(),
        "diamond interface DAG must pass: {:?}",
        r_ok.errors
    );

    // 2. Out-of-bounds `interfaces` ClassId reports `ClassOutOfRange`.
    let oob_iface = ClassId::new(404);
    m.classes[impl_cid.index()].interfaces.push(oob_iface);
    let r_oob = verify_module(&m);
    assert!(
        r_oob
            .errors
            .iter()
            .any(|e| matches!(e.kind, VerifyErrorKind::ClassOutOfRange(c) if c == oob_iface)),
        "expected ClassOutOfRange on OOB interface: {:?}",
        r_oob.errors
    );
    m.classes[impl_cid.index()].interfaces.pop();

    // 3. Self-interface cycle (`Impl implements Impl`), mutual interface cycle (`IBase -> I1 -> IBase`),
    //    and mixed `super_class` + `interfaces` cycle (`IBase -> Impl -> I1 -> IBase`).
    m.classes[impl_cid.index()].interfaces.push(impl_cid);
    let r_self = verify_module(&m);
    assert!(
        r_self
            .errors
            .iter()
            .any(|e| matches!(e.kind, VerifyErrorKind::ClassInheritanceCycle(c) if c == impl_cid)),
        "self-interface cycle must be rejected: {:?}",
        r_self.errors
    );
    m.classes[impl_cid.index()].interfaces.pop();

    m.classes[ibase.index()].interfaces.push(i1);
    let r_mutual = verify_module(&m);
    assert!(
        r_mutual
            .errors
            .iter()
            .any(|e| matches!(e.kind, VerifyErrorKind::ClassInheritanceCycle(_))),
        "mutual interface cycle must be rejected: {:?}",
        r_mutual.errors
    );
    m.classes[ibase.index()].interfaces.clear();

    m.classes[ibase.index()].super_class = Some(impl_cid);
    let r_mixed = verify_module(&m);
    assert!(
        r_mixed
            .errors
            .iter()
            .any(|e| matches!(e.kind, VerifyErrorKind::ClassInheritanceCycle(_))),
        "mixed super_class + interfaces cycle must be rejected: {:?}",
        r_mixed.errors
    );

    // 4. Deep 5,000-interface chain (acyclic + cyclic) on a 256 KiB thread stack.
    let handle = std::thread::Builder::new()
        .name("iface-cyc-256k".into())
        .stack_size(256 * 1024)
        .spawn(|| {
            let mut mi = Module::with_dialect(Dialect::StaticArkTS);
            let depth = 5_000usize;
            for idx in 0..depth {
                let sym = mi.sym.intern(&format!("Lpkg/IFace{idx};"));
                let mut cls = ClassData::new(sym, sym);
                cls.source_lang = SourceLang::ArkTS;
                cls.modifiers = Modifiers::PUBLIC | Modifiers::INTERFACE | Modifiers::ABSTRACT;
                if idx > 0 {
                    cls.interfaces.push(ClassId::new((idx - 1) as u32));
                }
                mi.classes.push(cls);
            }
            let ok = verify_module(&mi);
            assert!(
                ok.is_ok(),
                "5000-interface acyclic chain failed: {:?}",
                ok.errors
            );

            mi.classes[0]
                .interfaces
                .push(ClassId::new((depth - 1) as u32));
            let cyc = verify_module(&mi);
            assert!(
                cyc.errors
                    .iter()
                    .any(|e| matches!(e.kind, VerifyErrorKind::ClassInheritanceCycle(_))),
                "5000-interface cycle must be rejected: {:?}",
                cyc.errors
            );
        })
        .unwrap();
    handle.join().unwrap();
}

#[test]
fn function_data_is_external_and_modifiers_external_stay_synchronized() {
    let mut m = Module::with_dialect(Dialect::StaticArkTS);
    let cls_sym = m.sym.intern("Lpkg/Host;");
    let mut cls = ClassData::new(cls_sym, cls_sym);
    cls.source_lang = SourceLang::ArkTS;
    let cid = ClassId::new(0);
    m.classes.push(cls);

    // Start as external (`Modifiers::EXTERNAL`, zero blocks) -> verifies clean.
    let fn_sym = m.sym.intern("bridge_fn");
    let mut fd = FunctionData::with_dialect_and_modifiers(
        cid,
        fn_sym,
        FunctionKind::Function,
        Dialect::StaticArkTS,
        Modifiers::PUBLIC | Modifiers::STATIC | Modifiers::EXTERNAL,
    );
    assert!(fd.is_external);
    assert!(fd.is_external());
    assert!(fd.modifiers.contains(Modifiers::EXTERNAL));

    // Clearing `Modifiers::EXTERNAL` via `set_modifiers` clears `fd.is_external` too.
    fd.set_modifiers(Modifiers::PUBLIC | Modifiers::STATIC);
    assert!(!fd.is_external);
    assert!(!fd.is_external());
    assert!(!fd.modifiers.contains(Modifiers::EXTERNAL));

    // Setting external back via `set_external(true)` restores both `is_external` and `Modifiers::EXTERNAL`.
    fd.set_external(true);
    assert!(fd.is_external);
    assert!(fd.is_external());
    assert!(fd.modifiers.contains(Modifiers::EXTERNAL));

    let fid = FuncId::new(0);
    m.functions.push(fd);
    m.classes[0].methods.push(fid);
    assert!(verify_module(&m).is_ok());

    // Clearing external status on a bodyless function now triggers `MissingBody` cleanly!
    m.func_mut(fid)
        .unwrap()
        .set_modifiers(Modifiers::PUBLIC | Modifiers::STATIC);
    assert!(!m.func(fid).unwrap().is_external);
    assert!(!m.func(fid).unwrap().modifiers.contains(Modifiers::EXTERNAL));
    let r_missing = verify_module(&m);
    assert!(
        r_missing
            .errors
            .iter()
            .any(|e| matches!(e.kind, VerifyErrorKind::MissingBody)),
        "clearing Modifiers::EXTERNAL on bodyless function must trigger MissingBody: {:?}",
        r_missing.errors
    );
}
