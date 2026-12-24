//! Hermetic L1 integration tests for the ArkTS 1.2 (`static_core`,
//! `Dialect::Static`, `0.0.0.6`–`0.1.0.7`) Braun SSA lifter (`#66`).
//!
//! Exercises:
//! 1. OOP class hierarchy, interfaces, `abstract` & `native` bodyless methods
//!    (`!is_external()`, `is_bodyless()`), `ETSGLOBAL` (`ClassRole::Global`,
//!    `FuncRole::ModuleInit`) vs. normal `<cctor>` (`FuncRole::ClassStaticInit`)
//!    & `<ctor>` (`FunctionKind::Constructor`), `%%get-*` / `%%set-*` accessors,
//!    `Larkruntime/annotation/Async;`, fields with typed initializers, 4-bucket
//!    annotations, external `etsstdlib` calls/fields, array & primitive
//!    `lda.type` pseudo-classes, and forensic `ExternalMethod` / `ExternalField`
//!    stubs.
//! 2. `FrameAbi` `H = 0` (`static`) vs. `H = 1` (`params[0] = this`),
//!    `initobj.{short,long,range}` → `NewObject` + `<ctor>` `CallStatic`,
//!    `call*` / `call.acc*` / `call.virt*` / `call.virt.acc*` `id_shift`
//!    trimming (including `0`-vreg/`0`-arg `v0` padding), and non-commutative
//!    `isa.yaml` operand orders (`acc - v`, `acc / v`, `acc < v`, `stobj.v`,
//!    `ldarr*`/`starr*`, `any.*`).
//! 3. Exhaustive end-to-end coverage of **all `308` `StaticBytecode` mnemonics**
//!    through `StaticAbcBuilder` → `decode` / `decode_lazy` → `lift_static_file`
//!    → `verify_module`.
//! 4. Typed `TryRegion`s (`Catch { type_class: Some(_) }` + `.catchall`),
//!    handler-live register pre-write block splitting (`R2-C1`), static `Op::Phi`
//!    type propagation, and `DebugData` (`source_file`, `source_code`,
//!    `line_table`, `column_table`, `local_names`, `param_names`).
//! 5. Parallel vs. sequential `N20` bit-exact structural identity, untrusted
//!    malformed `LiftError` guards (`CyclicClassHierarchy`, `NoBody`,
//!    `BodylessMethodHasBody`, `StaticArgCountMismatch`, `FieldStaticMismatch`,
//!    `InvalidStaticCallTarget`, `InvalidRegister`, bounds errors), and a
//!    `256 KiB`-stack `2,200`-block chained-branch deep-CFG test.

use std::sync::Arc;

use erek_abc::isa::{EntityId, Imm, Label, Reg, StaticBytecode as S, StaticEntityKind, Version};
use erek_abc::model::{StaticCodeStorage, StaticMethodCode, StaticMethodEntities};
use erek_abc::static_builder::{
    StaticAbcBuilder, StaticAnnotationElem, StaticAnnotationValue, StaticCatchDef,
    StaticDebugLocalDef, StaticFieldInit, StaticLiteralElem, StaticMethodDebugDef, StaticTryDef,
    StaticType, StaticTypedArray,
};
use erek_abc::{
    AccessFlags, CatchBlock, Class, Field, File, FileType, LiteralArray, LiteralArrayIdx,
    LiteralValue, Method, MethodBody, MethodCode, SourceLang as AbcSourceLang, StaticEntityRef,
    StringPool, TryBlock, Type, decode, decode_lazy,
};
use erek_abc_ir::{
    LiftError, LiftOptions, lift_file, lift_file_with_options, lift_static_file,
    lift_static_file_with_options,
};
use erek_ir::op::{
    CallKind, CmpOp, EtsAsyncKind, StaticBinOp, StaticCmpOp, StaticCmpTy, StaticElemTy,
    StaticScalarTy,
};
use erek_ir::verify::verify_module;
use erek_ir::{
    ClassRole, Dialect, FrameAbi, FuncId, FuncRole, FunctionKind, Modifiers, Op, StaticTy, Ty,
    modules_structurally_eq,
};

fn find_class_id(ir: &erek_ir::Module, desc: &str) -> erek_ir::ClassId {
    ir.classes
        .iter()
        .enumerate()
        .find(|(_, c)| ir.sym.resolve(c.descriptor) == Some(desc))
        .map(|(i, _)| erek_ir::ClassId::new(i as u32))
        .unwrap_or_else(|| panic!("missing class {desc}"))
}

fn find_func<'a>(
    ir: &'a erek_ir::Module,
    class_desc: &str,
    name: &str,
) -> (FuncId, &'a erek_ir::FunctionData) {
    let cid = find_class_id(ir, class_desc);
    ir.functions
        .iter()
        .enumerate()
        .find(|(_, f)| f.class_id == cid && ir.sym.resolve(f.name) == Some(name))
        .map(|(i, f)| (FuncId::new(i as u32), f))
        .unwrap_or_else(|| panic!("missing function {class_desc}::{name}"))
}

#[test]
fn static_oop_hierarchy_modifiers_fields_annotations_and_frame_abi() {
    let mut b = StaticAbcBuilder::with_version(Version::new(0, 1, 0, 7));

    let obj_cls = b.add_external_class("Lstd/core/Object;");
    let str_cls = b.add_external_class("Lstd/core/String;");
    let console_cls = b.add_external_class("Lstd/core/Console;");
    let async_ann_cls = b.add_external_class("Larkruntime/annotation/Async;");
    let custom_ann_cls = b.add_class(
        "Lcom/example/Component;",
        AccessFlags::PUBLIC | AccessFlags::ANNOTATION,
    );

    let iface_cls = b.add_class(
        "Lcom/example/ISerializable;",
        AccessFlags::PUBLIC | AccessFlags::INTERFACE | AccessFlags::ABSTRACT,
    );
    let base_cls = b.add_class(
        "Lcom/example/BaseModel;",
        AccessFlags::PUBLIC | AccessFlags::ABSTRACT,
    );
    b.class_set_super(base_cls, obj_cls);
    b.class_add_interface(base_cls, iface_cls);

    let user_cls = b.add_class(
        "Lcom/example/UserModel;",
        AccessFlags::PUBLIC | AccessFlags::FINAL,
    );
    b.class_set_super(user_cls, base_cls);
    let sf = b.intern_string("UserModel.ets");
    b.class_set_source_file(user_cls, sf);

    let glob_cls = b.add_class("Lcom/example/ETSGLOBAL;", AccessFlags::PUBLIC);
    b.add_exported_class(glob_cls);
    b.set_export_metadata(vec![0x11, 0x22, 0x33]);

    let arr_i32_cls = b.add_region_only_external_class("[I");

    // Annotations across all 4 retention buckets
    let k_tag = b.intern_string("tag");
    let v_tag = b.intern_string("user-card");
    let ann_ct = b.add_annotation(
        custom_ann_cls,
        vec![StaticAnnotationElem {
            name: k_tag,
            value: StaticAnnotationValue::String(v_tag),
        }],
    );
    let ann_async = b.add_annotation(async_ann_cls, Vec::new());
    b.class_add_annotation(user_cls, ann_ct);
    b.class_add_runtime_annotation(user_cls, ann_ct);
    b.class_add_type_annotation(user_cls, ann_ct);
    b.class_add_runtime_type_annotation(user_cls, ann_ct);

    // Fields with all static initializer varieties + modifiers
    let lit_arr = b.add_typed_literal_array(StaticTypedArray::I32(vec![10, 20, 30]));
    let s_default = b.intern_string("anon");
    let _f_bool = b.add_field(
        glob_cls,
        "ENABLED",
        StaticType::Bool,
        AccessFlags::PUBLIC | AccessFlags::STATIC | AccessFlags::FINAL,
        Some(StaticFieldInit::I32(1)),
    );
    let _f_i32 = b.add_field(
        glob_cls,
        "MAX_RETRIES",
        StaticType::I32,
        AccessFlags::PUBLIC | AccessFlags::STATIC | AccessFlags::FINAL,
        Some(StaticFieldInit::I32(-7)),
    );
    let _f_i64 = b.add_field(
        glob_cls,
        "EPOCH_MS",
        StaticType::I64,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
        Some(StaticFieldInit::I64(1_700_000_000_000)),
    );
    let _f_u64 = b.add_field(
        glob_cls,
        "MASK64",
        StaticType::U64,
        AccessFlags::PUBLIC | AccessFlags::STATIC | AccessFlags::VOLATILE,
        Some(StaticFieldInit::U64(0xDEAD_BEEF_CAFE_BABEu64)),
    );
    let _f_f32 = b.add_field(
        glob_cls,
        "RATIO32",
        StaticType::F32,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
        Some(StaticFieldInit::F32(1.5)),
    );
    let _f_f64 = b.add_field(
        glob_cls,
        "PI",
        StaticType::F64,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
        Some(StaticFieldInit::F64(3.125)),
    );
    let _f_str = b.add_field(
        glob_cls,
        "DEFAULT_NAME",
        StaticType::Reference(str_cls),
        AccessFlags::PUBLIC | AccessFlags::STATIC | AccessFlags::FINAL,
        Some(StaticFieldInit::String(s_default)),
    );
    let _f_arr = b.add_field(
        glob_cls,
        "SEEDS",
        StaticType::Reference(arr_i32_cls),
        AccessFlags::PUBLIC | AccessFlags::STATIC,
        Some(StaticFieldInit::LiteralArray(lit_arr)),
    );
    let f_ext_out = b.add_external_field(
        console_cls,
        "out",
        StaticType::Reference(console_cls),
        AccessFlags::PUBLIC | AccessFlags::STATIC,
    );

    let f_age = b.add_field(user_cls, "age", StaticType::I32, AccessFlags::PRIVATE, None);
    b.field_add_annotation(f_age, ann_ct);

    // Prototypes
    let p_void = b.add_proto(StaticType::Void, &[]);
    let p_str = b.add_proto(StaticType::Reference(str_cls), &[]);
    let p_i32 = b.add_proto(StaticType::I32, &[]);
    let p_set_i32 = b.add_proto(StaticType::Void, &[StaticType::I32]);
    let p_ctor_base = b.add_proto(StaticType::Void, &[]);
    let p_ctor_user = b.add_proto(StaticType::Void, &[StaticType::I32]);
    let p_ext_log = b.add_proto(StaticType::Void, &[StaticType::I32]);

    // External method on `Lstd/core/Console;`
    let m_console_log = b.add_external_method(console_cls, "log", p_ext_log, AccessFlags::PUBLIC);

    // Interface abstract method (`!is_external()`, `is_bodyless()`)
    let _m_iface_ser = b.add_method(
        iface_cls,
        "serialize",
        p_str,
        AccessFlags::PUBLIC | AccessFlags::ABSTRACT,
    );

    // Base class: `<ctor>`, `abstract` method, and `native` ANI method
    let m_base_ctor = b.add_method(
        base_cls,
        "<ctor>",
        p_ctor_base,
        AccessFlags::PUBLIC | AccessFlags::CONSTRUCTOR,
    );
    b.method_set_body(m_base_ctor, 0, 1, &[S::ReturnVoid])
        .unwrap();
    let _m_base_abs = b.add_method(
        base_cls,
        "kindCode",
        p_i32,
        AccessFlags::PUBLIC | AccessFlags::ABSTRACT,
    );
    let _m_base_native = b.add_method(
        base_cls,
        "nativeHash",
        p_i32,
        AccessFlags::PUBLIC | AccessFlags::NATIVE,
    );

    // UserModel: `<cctor>`, `<ctor>` calling `super.<ctor>`, `%%get-age`, `%%set-age`,
    // `kindCode` override, and `@Async` method
    let m_user_cctor = b.add_method(
        user_cls,
        "<cctor>",
        p_void,
        AccessFlags::PUBLIC | AccessFlags::STATIC | AccessFlags::CONSTRUCTOR,
    );
    b.method_set_body(m_user_cctor, 0, 0, &[S::ReturnVoid])
        .unwrap();

    let m_user_ctor = b.add_method(
        user_cls,
        "<ctor>",
        p_ctor_user,
        AccessFlags::PUBLIC | AccessFlags::CONSTRUCTOR,
    );
    // num_vregs = 0, num_args = 2 (`v0 = this`, `v1 = age`)
    b.method_set_body(
        m_user_ctor,
        0,
        2,
        &[
            S::CallShort(m_base_ctor.entity_id(), Reg(0), Reg(0)),
            S::StobjV(Reg(1), Reg(0), f_age.entity_id()),
            S::ReturnVoid,
        ],
    )
    .unwrap();

    let m_get_age = b.add_method(user_cls, "%%get-age", p_i32, AccessFlags::PUBLIC);
    b.method_set_body(
        m_get_age,
        0,
        1,
        &[S::Ldobj(Reg(0), f_age.entity_id()), S::Return],
    )
    .unwrap();

    let m_set_age = b.add_method(user_cls, "%%set-age", p_set_i32, AccessFlags::PUBLIC);
    b.method_set_body(
        m_set_age,
        0,
        2,
        &[
            S::Lda(Reg(1)),
            S::Stobj(Reg(0), f_age.entity_id()),
            S::ReturnVoid,
        ],
    )
    .unwrap();

    let m_async_ann = b.add_method(
        user_cls,
        "fetchProfile",
        p_str,
        AccessFlags::PUBLIC | AccessFlags::SYNTHETIC,
    );
    b.method_add_runtime_annotation(m_async_ann, ann_async);
    b.method_set_body(
        m_async_ann,
        0,
        1,
        &[S::LdaStr(s_default.entity_id()), S::ReturnObj],
    )
    .unwrap();

    // ETSGLOBAL: `<cctor>` (`FuncRole::ModuleInit`) and `entry` using `initobj.short` + `call.virt`
    let m_glob_cctor = b.add_method(
        glob_cls,
        "<cctor>",
        p_void,
        AccessFlags::PUBLIC | AccessFlags::STATIC | AccessFlags::CONSTRUCTOR,
    );
    b.method_set_body(m_glob_cctor, 0, 0, &[S::ReturnVoid])
        .unwrap();

    let m_entry = b.add_method(
        glob_cls,
        "entry",
        p_i32,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
    );
    b.method_set_body(
        m_entry,
        3,
        0,
        &[
            S::Movi(Reg(0), Imm(42)),
            S::InitobjShort(m_user_ctor.entity_id(), Reg(0), Reg(0)),
            S::StaObj(Reg(1)),
            S::CallVirtShort(m_get_age.entity_id(), Reg(1), Reg(0)),
            S::Sta(Reg(2)),
            S::LdstaticObj(f_ext_out.entity_id()),
            S::StaObj(Reg(0)),
            S::CallVirtShort(m_console_log.entity_id(), Reg(0), Reg(2)),
            S::Lda(Reg(2)),
            S::Return,
        ],
    )
    .unwrap();

    let bytes = b.finalize().unwrap();
    for decoded in [
        decode(&bytes).unwrap(),
        decode_lazy(Arc::from(bytes)).unwrap(),
    ] {
        let ir = lift_file(&decoded).expect("lift_file auto-routes Dialect::Static");
        let report = verify_module(&ir);
        assert!(report.is_ok(), "verify errors: {:?}", report.errors);
        assert_eq!(ir.dialect, Dialect::StaticArkTS);

        // Class roles & hierarchy
        let glob_cid = find_class_id(&ir, "Lcom/example/ETSGLOBAL;");
        let user_cid = find_class_id(&ir, "Lcom/example/UserModel;");
        let base_cid = find_class_id(&ir, "Lcom/example/BaseModel;");
        let iface_cid = find_class_id(&ir, "Lcom/example/ISerializable;");
        let obj_cid = find_class_id(&ir, "Lstd/core/Object;");
        let arr_cid = find_class_id(&ir, "[I");

        assert_eq!(ir.classes[glob_cid.index()].role, ClassRole::Global);
        assert_eq!(ir.classes[user_cid.index()].role, ClassRole::Normal);
        assert_eq!(ir.classes[user_cid.index()].super_class, Some(base_cid));
        assert_eq!(ir.classes[base_cid.index()].super_class, Some(obj_cid));
        assert_eq!(ir.classes[base_cid.index()].interfaces, vec![iface_cid]);
        assert!(
            ir.classes[obj_cid.index()]
                .modifiers
                .contains(Modifiers::EXTERNAL)
        );
        assert!(
            ir.classes[arr_cid.index()]
                .modifiers
                .contains(Modifiers::EXTERNAL)
        );
        assert_eq!(ir.classes[user_cid.index()].annotations.len(), 4);

        // Field modifiers & typed initializers
        let glob_fields = &ir.classes[glob_cid.index()].fields;
        assert_eq!(glob_fields.len(), 8);
        assert!(
            glob_fields[0]
                .modifiers
                .contains(Modifiers::STATIC | Modifiers::FINAL | Modifiers::READONLY)
        );
        assert_eq!(
            ir.consts.get(glob_fields[0].initial_value.unwrap()),
            Some(erek_ir::ConstView::Bool(true))
        );
        assert_eq!(
            ir.consts.get(glob_fields[1].initial_value.unwrap()),
            Some(erek_ir::ConstView::Int32((-7i32) as u32))
        );
        assert_eq!(
            ir.consts.get(glob_fields[2].initial_value.unwrap()),
            Some(erek_ir::ConstView::Int64(1_700_000_000_000))
        );
        assert!(glob_fields[3].modifiers.contains(Modifiers::VOLATILE));
        assert_eq!(
            ir.consts.get(glob_fields[3].initial_value.unwrap()),
            Some(erek_ir::ConstView::UInt64(0xDEAD_BEEF_CAFE_BABEu64))
        );

        // Method roles, kinds, bodyless flags, and FrameAbi (`H = 0` vs `H = 1`)
        let (_, glob_cctor) = find_func(&ir, "Lcom/example/ETSGLOBAL;", "<cctor>");
        assert_eq!(glob_cctor.role, FuncRole::ModuleInit);
        assert_eq!(glob_cctor.kind, FunctionKind::Function);
        assert_eq!(glob_cctor.frame_abi, FrameAbi::for_static_arkts(true));
        assert!(glob_cctor.params.is_empty());

        let (_, user_cctor) = find_func(&ir, "Lcom/example/UserModel;", "<cctor>");
        assert_eq!(user_cctor.role, FuncRole::ClassStaticInit);
        assert_eq!(user_cctor.kind, FunctionKind::Function);

        let (user_ctor_fid, user_ctor) = find_func(&ir, "Lcom/example/UserModel;", "<ctor>");
        assert_eq!(user_ctor.kind, FunctionKind::Constructor);
        assert_eq!(user_ctor.frame_abi, FrameAbi::for_static_arkts(false));
        assert_eq!(user_ctor.params.len(), 2);
        assert_eq!(
            ir.values[user_ctor.params[0].index()].ty,
            Ty::Static(StaticTy::Reference(user_cid))
        );
        assert_eq!(
            ir.values[user_ctor.params[1].index()].ty,
            Ty::Static(StaticTy::I32)
        );

        let (_, ser_fn) = find_func(&ir, "Lcom/example/ISerializable;", "serialize");
        assert!(ser_fn.modifiers.contains(Modifiers::ABSTRACT));
        assert!(!ser_fn.is_external());
        assert!(ser_fn.is_bodyless());
        assert!(ser_fn.blocks.is_empty());
        assert_eq!(ser_fn.params.len(), 1); // `this` receiver on abstract instance method

        let (_, nat_fn) = find_func(&ir, "Lcom/example/BaseModel;", "nativeHash");
        assert!(nat_fn.modifiers.contains(Modifiers::NATIVE));
        assert!(!nat_fn.is_external());
        assert!(nat_fn.is_bodyless());
        assert!(nat_fn.blocks.is_empty());

        let (_, ext_log) = find_func(&ir, "Lstd/core/Console;", "log");
        assert!(ext_log.is_external());
        assert!(ext_log.is_bodyless());
        assert_eq!(ext_log.params.len(), 2); // `this` + `i32`

        let (_, getter_fn) = find_func(&ir, "Lcom/example/UserModel;", "%%get-age");
        assert_eq!(getter_fn.kind, FunctionKind::Getter);
        let (_, setter_fn) = find_func(&ir, "Lcom/example/UserModel;", "%%set-age");
        assert_eq!(setter_fn.kind, FunctionKind::Setter);
        let (_, async_fn) = find_func(&ir, "Lcom/example/UserModel;", "fetchProfile");
        assert_eq!(async_fn.kind, FunctionKind::Async);
        assert!(async_fn.modifiers.contains(Modifiers::SYNTHETIC));

        // Verify `initobj.short` decomposed into `NewObject` + `CallStatic(<ctor>, [obj, arg0])`
        let (_, entry_fn) = find_func(&ir, "Lcom/example/ETSGLOBAL;", "entry");
        let entry_ops: Vec<&Op> = entry_fn
            .blocks
            .iter()
            .flat_map(|&bb| &ir.blocks[bb.index()].insts)
            .map(|&iid| &ir.insts[iid.index()].op)
            .collect();
        assert!(
            entry_ops
                .iter()
                .any(|op| matches!(op, Op::NewObject { class } if *class == user_cid))
        );
        assert!(entry_ops.iter().any(
            |op| matches!(op, Op::CallStatic { callee, args } if *callee == user_ctor_fid && args.len() == 2)
        ));
    }
}

#[test]
fn non_commutative_operand_orders_and_call_acc_id_shift_match_isa_yaml() {
    let mut b = StaticAbcBuilder::new();
    let box_cls = b.add_class("Lcom/example/Box;", AccessFlags::PUBLIC);
    let glob = b.add_class("LETSGLOBAL;", AccessFlags::PUBLIC);
    let arr_i32 = b.add_region_only_external_class("[I");
    let f_val = b.add_field(box_cls, "val", StaticType::I32, AccessFlags::PUBLIC, None);

    let p_ctor0 = b.add_proto(StaticType::Void, &[]);
    let p_two_i32 = b.add_proto(StaticType::I32, &[StaticType::I32, StaticType::I32]);
    let p_three_i32 = b.add_proto(
        StaticType::I32,
        &[StaticType::I32, StaticType::I32, StaticType::I32],
    );
    let p_virt2 = b.add_proto(StaticType::I32, &[StaticType::I32, StaticType::I32]);
    let p_arr_op = b.add_proto(
        StaticType::I32,
        &[
            StaticType::Reference(arr_i32),
            StaticType::I32,
            StaticType::I32,
        ],
    );

    // 0-vreg, 1-arg (`this`) `<ctor>` + 0-vreg, 0-arg static method exercising `id_shift` `v0` padding!
    let m_ctor0 = b.add_method(
        box_cls,
        "<ctor>",
        p_ctor0,
        AccessFlags::PUBLIC | AccessFlags::CONSTRUCTOR,
    );
    b.method_set_body(m_ctor0, 0, 1, &[S::ReturnVoid]).unwrap();

    let p_zero = b.add_proto(StaticType::Reference(box_cls), &[]);
    let m_zero_frame = b.add_method(
        glob,
        "zeroFrameInit",
        p_zero,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
    );
    // `num_vregs = 0, num_args = 0` (`frame_limit = 0`), yet `InitobjShort` pads `Reg(0), Reg(0)`!
    b.method_set_body(
        m_zero_frame,
        0,
        0,
        &[
            S::InitobjShort(m_ctor0.entity_id(), Reg(0), Reg(0)),
            S::ReturnObj,
        ],
    )
    .unwrap();

    // `subOrder(a: i32, b: i32): i32` => `lda a; sub2 b` MUST lift as `lhs = a, rhs = b` (`acc - v`)
    let m_sub = b.add_method(
        glob,
        "subOrder",
        p_two_i32,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
    );
    b.method_set_body(m_sub, 0, 2, &[S::Lda(Reg(0)), S::Sub2(Reg(1)), S::Return])
        .unwrap();

    // `cmpAndJumpOrder(a: i32, b: i32): i32` => `lda a; jlt b, taken` MUST compare `lhs = a < rhs = b`
    let m_jmp = b.add_method(
        glob,
        "cmpAndJumpOrder",
        p_two_i32,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
    );
    b.method_set_body(
        m_jmp,
        0,
        2,
        &[
            S::Lda(Reg(0)),
            S::Jlt(Reg(1), Label(4)),
            S::Ldai(Imm(0)),
            S::Return,
            S::Ldai(Imm(1)),
            S::Return,
        ],
    )
    .unwrap();

    // `virtCompute(this, x: i32, y: i32): i32`
    let m_virt = b.add_method(box_cls, "virtCompute", p_virt2, AccessFlags::PUBLIC);
    b.method_set_body(
        m_virt,
        0,
        3,
        &[
            S::StobjV(Reg(1), Reg(0), f_val.entity_id()), // v0.val = v1 (`v1 = val, v2 = obj`)
            S::Ldobj(Reg(0), f_val.entity_id()),
            S::Sub2(Reg(2)),
            S::Return,
        ],
    )
    .unwrap();

    // `callAccSplice(a: i32, b: i32, c: i32): i32`
    let m_helper3 = b.add_method(
        glob,
        "helper3",
        p_three_i32,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
    );
    b.method_set_body(m_helper3, 0, 3, &[S::Lda(Reg(1)), S::Return])
        .unwrap();

    let m_splice = b.add_method(
        glob,
        "callAccSplice",
        p_three_i32,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
    );
    // `num_vregs = 1, num_args = 3` (`v1 = a, v2 = b, v3 = c`)
    b.method_set_body(
        m_splice,
        1,
        3,
        &[
            // `acc = b (v2)`, `CallAcc(helper3, v1, v3, v0_unused, imm=1)` -> `[a, b, c]`
            S::Lda(Reg(2)),
            S::CallAcc(m_helper3.entity_id(), Reg(1), Reg(3), Reg(0), Imm(1)),
            S::Sta(Reg(0)),
            // `InitobjRange(Box.<ctor>, v0)` (`0` explicit args), then `CallVirtAcc(virtCompute, box, c, unused, pos=1)` with `acc = a` -> `receiver = box, args = [a, c]`
            S::InitobjRange(m_ctor0.entity_id(), Reg(0)),
            S::StaObj(Reg(0)),
            S::Lda(Reg(1)),
            S::CallVirtAcc(m_virt.entity_id(), Reg(0), Reg(3), Reg(0), Imm(1)),
            S::Return,
        ],
    )
    .unwrap();

    // `arrOrder(arr: i32[], idx: i32, val: i32): i32`
    let m_arr = b.add_method(
        glob,
        "arrOrder",
        p_arr_op,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
    );
    b.method_set_body(
        m_arr,
        0,
        3,
        &[
            S::Lda(Reg(2)),           // acc = val
            S::Starr(Reg(0), Reg(1)), // arr[idx] = acc
            S::Lda(Reg(1)),           // acc = idx
            S::Ldarr(Reg(0)),         // acc = arr[acc]
            S::Return,
        ],
    )
    .unwrap();

    let bytes = b.finalize().unwrap();
    let decoded = decode(&bytes).unwrap();
    let ir = lift_static_file(&decoded).unwrap();
    assert!(verify_module(&ir).is_ok());

    // 1. Check `subOrder`: `lhs == params[0]`, `rhs == params[1]`
    let (_, sub_fn) = find_func(&ir, "LETSGLOBAL;", "subOrder");
    let sub_bb = sub_fn.blocks[0];
    let sub_inst = &ir.insts[ir.blocks[sub_bb.index()].insts[0].index()];
    assert_eq!(
        sub_inst.op,
        Op::StaticBinary {
            op: StaticBinOp::Sub,
            ty: StaticScalarTy::I32,
            lhs: sub_fn.params[0],
            rhs: sub_fn.params[1],
        }
    );

    // 2. Check `cmpAndJumpOrder`: `StaticCompare(Lt, I32, lhs: params[0], rhs: params[1])`
    let (_, jmp_fn) = find_func(&ir, "LETSGLOBAL;", "cmpAndJumpOrder");
    let jmp_bb = jmp_fn.blocks[0];
    let cmp_inst = &ir.insts[ir.blocks[jmp_bb.index()].insts[0].index()];
    assert_eq!(
        cmp_inst.op,
        Op::StaticCompare {
            op: StaticCmpOp::Lt,
            ty: StaticCmpTy::I32,
            lhs: jmp_fn.params[0],
            rhs: jmp_fn.params[1],
        }
    );

    // 3. Check `virtCompute`: `StobjV(v1, v0)` -> `StoreField { obj: params[0], val: params[1], .. }`
    let (_, virt_fn) = find_func(&ir, "Lcom/example/Box;", "virtCompute");
    let virt_bb = virt_fn.blocks[0];
    match &ir.insts[ir.blocks[virt_bb.index()].insts[0].index()].op {
        Op::StoreField { obj, val, .. } => {
            assert_eq!(*obj, virt_fn.params[0]);
            assert_eq!(*val, virt_fn.params[1]);
        }
        other => panic!("expected StoreField, got {other:?}"),
    }

    // 4. Check `callAccSplice`: `CallStatic` args == `[p0, p1, p2]`, `CallVirt` args == `[p0, p2]`
    let (helper_fid, _) = find_func(&ir, "LETSGLOBAL;", "helper3");
    let (_, splice_fn) = find_func(&ir, "LETSGLOBAL;", "callAccSplice");
    let splice_ops: Vec<&Op> = splice_fn
        .blocks
        .iter()
        .flat_map(|&bb| &ir.blocks[bb.index()].insts)
        .map(|&iid| &ir.insts[iid.index()].op)
        .collect();
    assert!(splice_ops.iter().any(|op| matches!(
        op,
        Op::CallStatic { callee, args }
            if *callee == helper_fid
                && args.as_ref() == [splice_fn.params[0], splice_fn.params[1], splice_fn.params[2]]
    )));
    assert!(splice_ops.iter().any(|op| matches!(
        op,
        Op::CallVirt { args, .. }
            if args.as_ref() == [splice_fn.params[0], splice_fn.params[2]]
    )));

    // 5. Check `arrOrder`: `StoreElem { arr: p0, idx: p1, val: p2 }`, `LoadElem { arr: p0, idx: p1 }`
    let (_, arr_fn) = find_func(&ir, "LETSGLOBAL;", "arrOrder");
    let arr_bb = arr_fn.blocks[0];
    assert_eq!(
        ir.insts[ir.blocks[arr_bb.index()].insts[0].index()].op,
        Op::StoreElem {
            arr: arr_fn.params[0],
            idx: arr_fn.params[1],
            val: arr_fn.params[2],
            elem_ty: StaticElemTy::I32,
        }
    );
    assert_eq!(
        ir.insts[ir.blocks[arr_bb.index()].insts[1].index()].op,
        Op::LoadElem {
            arr: arr_fn.params[0],
            idx: arr_fn.params[1],
            elem_ty: StaticElemTy::I32,
        }
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "single end-to-end ISA matrix exercising all 308 StaticBytecode mnemonics into verified SSA IR"
)]
fn exhaustive_all_308_static_bytecodes_lift_and_verify() {
    let mut b = StaticAbcBuilder::new();
    let obj_cls = b.add_external_class("Lstd/core/Object;");
    let str_cls = b.add_external_class("Lstd/core/String;");
    let cls_cls = b.add_external_class("Lstd/core/Class;");
    let prom_cls = b.add_external_class("Lstd/core/Promise;");
    let err_cls = b.add_external_class("Lstd/core/Error;");

    let arr_u1 = b.add_region_only_external_class("[Z");
    let arr_i8 = b.add_region_only_external_class("[B");
    let arr_u8 = b.add_region_only_external_class("[H");
    let arr_i16 = b.add_region_only_external_class("[S");
    let arr_u16 = b.add_region_only_external_class("[C");
    let arr_i32 = b.add_region_only_external_class("[I");
    let arr_u32 = b.add_region_only_external_class("[U");
    let arr_i64 = b.add_region_only_external_class("[J");
    let arr_u64 = b.add_region_only_external_class("[Q");
    let arr_f32 = b.add_region_only_external_class("[F");
    let arr_f64 = b.add_region_only_external_class("[D");
    let arr_str = b.add_region_only_external_class("[Lstd/core/String;");
    let arr_2d = b.add_region_only_external_class("[[D");
    let _ = cls_cls;

    let item_cls = b.add_class("Lcom/example/Item;", AccessFlags::PUBLIC);
    b.class_set_super(item_cls, obj_cls);
    let glob = b.add_class("Lcom/example/ETSGLOBAL;", AccessFlags::PUBLIC);

    let f_i32 = b.add_field(item_cls, "f32v", StaticType::I32, AccessFlags::PUBLIC, None);
    let f_i64 = b.add_field(item_cls, "f64v", StaticType::I64, AccessFlags::PUBLIC, None);
    let f_obj = b.add_field(
        item_cls,
        "fobj",
        StaticType::Reference(str_cls),
        AccessFlags::PUBLIC,
        None,
    );
    let sf_i32 = b.add_field(
        glob,
        "sf32",
        StaticType::I32,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
        None,
    );
    let sf_i64 = b.add_field(
        glob,
        "sf64",
        StaticType::I64,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
        None,
    );
    let sf_obj = b.add_field(
        glob,
        "sfobj",
        StaticType::Reference(str_cls),
        AccessFlags::PUBLIC | AccessFlags::STATIC,
        None,
    );

    let s_lit = b.intern_string("arkts-1.2");
    let s_prop = b.intern_string("dynProp");
    let s_meth = b.intern_string("dynMethod");
    let la = b.add_literal_array(vec![StaticLiteralElem::I32(1), StaticLiteralElem::I32(2)]);

    let _p_void = b.add_proto(StaticType::Void, &[]);
    let p_i32 = b.add_proto(StaticType::I32, &[]);
    let p_i64 = b.add_proto(StaticType::I64, &[]);
    let p_obj = b.add_proto(StaticType::Reference(obj_cls), &[]);
    let p_prom = b.add_proto(StaticType::Reference(prom_cls), &[StaticType::Tagged]);
    let p_any = b.add_proto(
        StaticType::Tagged,
        &[StaticType::Tagged, StaticType::Tagged],
    );

    let p_ctor1 = b.add_proto(StaticType::Void, &[StaticType::I32]);
    let p_ctor3 = b.add_proto(
        StaticType::Void,
        &[StaticType::I32, StaticType::I32, StaticType::I32],
    );
    let p_ctor5 = b.add_proto(
        StaticType::Void,
        &[
            StaticType::I32,
            StaticType::I32,
            StaticType::I32,
            StaticType::I32,
            StaticType::I32,
        ],
    );

    let m_ctor1 = b.add_method(
        item_cls,
        "<ctor>",
        p_ctor1,
        AccessFlags::PUBLIC | AccessFlags::CONSTRUCTOR,
    );
    b.method_set_body(m_ctor1, 0, 2, &[S::ReturnVoid]).unwrap();

    let m_ctor3 = b.add_method(
        item_cls,
        "<ctor>",
        p_ctor3,
        AccessFlags::PUBLIC | AccessFlags::CONSTRUCTOR,
    );
    b.method_set_body(m_ctor3, 0, 4, &[S::ReturnVoid]).unwrap();

    let m_ctor5 = b.add_method(
        item_cls,
        "<ctor>",
        p_ctor5,
        AccessFlags::PUBLIC | AccessFlags::CONSTRUCTOR,
    );
    b.method_set_body(m_ctor5, 0, 6, &[S::ReturnVoid]).unwrap();

    let m_s1 = b.add_method(
        glob,
        "s1",
        p_ctor1,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
    );
    b.method_set_body(m_s1, 0, 1, &[S::ReturnVoid]).unwrap();
    let m_s3 = b.add_method(
        glob,
        "s3",
        p_ctor3,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
    );
    b.method_set_body(m_s3, 0, 3, &[S::ReturnVoid]).unwrap();
    let m_s5 = b.add_method(
        glob,
        "s5",
        p_ctor5,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
    );
    b.method_set_body(m_s5, 0, 5, &[S::ReturnVoid]).unwrap();

    let m_v1 = b.add_method(item_cls, "v1", p_ctor1, AccessFlags::PUBLIC);
    b.method_set_body(m_v1, 0, 2, &[S::ReturnVoid]).unwrap();
    let m_v3 = b.add_method(item_cls, "v3", p_ctor3, AccessFlags::PUBLIC);
    b.method_set_body(m_v3, 0, 4, &[S::ReturnVoid]).unwrap();
    let m_v5 = b.add_method(item_cls, "v5", p_ctor5, AccessFlags::PUBLIC);
    b.method_set_body(m_v5, 0, 6, &[S::ReturnVoid]).unwrap();

    // Group A: Moves, constants, primitive `lda.type`, and all 35 casts/conversions
    let m_moves_casts = b.add_method(
        glob,
        "allMovesConstsAnd35Casts",
        p_i64,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
    );
    b.method_set_body(
        m_moves_casts,
        8,
        0,
        &[
            S::Nop,
            S::Movi(Reg(0), Imm(12)),
            S::Mov(Reg(1), Reg(0)),
            S::MoviWide(Reg(2), Imm(99)),
            S::MovWide(Reg(3), Reg(2)),
            S::Fmovi(Reg(4), Imm(1.25f32.to_bits() as i64)),
            S::FmoviWide(Reg(5), Imm(2.5f64.to_bits() as i64)),
            S::MovNull(Reg(6)),
            S::MovObj(Reg(7), Reg(6)),
            S::Lda(Reg(1)),
            S::Sta(Reg(0)),
            S::LdaWide(Reg(3)),
            S::StaWide(Reg(2)),
            S::LdaObj(Reg(7)),
            S::StaObj(Reg(6)),
            S::Ldai(Imm(7)),
            S::LdaiWide(Imm(15)),
            S::Fldai(Imm(0.5f32.to_bits() as i64)),
            S::FldaiWide(Imm(4.5f64.to_bits() as i64)),
            S::LdaStr(s_lit.entity_id()),
            S::LdaConst(Reg(6), la.entity_id()),
            S::LdaType(StaticType::I32.entity_id().unwrap()),
            S::LdaType(StaticType::Reference(item_cls).entity_id().unwrap()),
            S::LdaNull,
            S::LdaiDyn(Imm(3)),
            S::StaDyn(Reg(7)),
            S::MovDyn(Reg(6), Reg(7)),
            S::LdaDyn(Reg(6)),
            S::FldaiDyn(Imm(1.0f64.to_bits() as i64)),
            // All 35 conversions (`0xec` + `0xed`)
            S::Ldai(Imm(42)),
            S::I32tof32,
            S::F32toi32,
            S::U32tof32,
            S::F32tou32,
            S::I32toi64,
            S::I64tof32,
            S::F32toi64,
            S::U64tof32,
            S::F32tou64,
            S::U64toi32,
            S::I32tof32,
            S::F32tof64,
            S::F64tof32,
            S::F32tof64,
            S::F64toi32,
            S::I32tof64,
            S::F64tou32,
            S::U32tof64,
            S::F64toi64,
            S::I64tof64,
            S::F64tou64,
            S::U64tof64,
            S::F64toi32,
            S::I32tou1,
            S::I32toi64,
            S::I64tou1,
            S::U32tou1,
            S::I32toi64,
            S::U64tou1,
            S::I32toi16,
            S::I32tou16,
            S::I32toi8,
            S::I32tou8,
            S::U32toi64,
            S::I64toi32,
            S::U32toi16,
            S::U32tou16,
            S::U32toi8,
            S::U32tou8,
            S::U32toi64,
            S::U64tou32,
            S::I32toi64,
            S::ReturnWide,
        ],
    )
    .unwrap();

    // Group B: All unary, accumulator binary, `*2v`, `*i`, `*iv`, `3-reg`, `*v`, `inci`, and 3-way cmps
    let m_arith = b.add_method(
        glob,
        "allArithmeticBitwiseAndComparisons",
        p_i32,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
    );
    b.method_set_body(
        m_arith,
        8,
        0,
        &[
            S::Movi(Reg(0), Imm(20)),
            S::Movi(Reg(1), Imm(3)),
            S::MoviWide(Reg(2), Imm(100)),
            S::MoviWide(Reg(3), Imm(7)),
            S::Fmovi(Reg(4), Imm(9.0f32.to_bits() as i64)),
            S::FmoviWide(Reg(5), Imm(9.0f64.to_bits() as i64)),
            // Unary (6)
            S::Lda(Reg(0)),
            S::Neg,
            S::Not,
            S::LdaWide(Reg(2)),
            S::NegWide,
            S::NotWide,
            S::Lda(Reg(4)),
            S::Fneg,
            S::LdaWide(Reg(5)),
            S::FnegWide,
            // 3-way cmps (7)
            S::LdaWide(Reg(2)),
            S::CmpWide(Reg(3)),
            S::Ucmp(Reg(1)),
            S::LdaWide(Reg(2)),
            S::UcmpWide(Reg(3)),
            S::Lda(Reg(4)),
            S::Fcmpl(Reg(4)),
            S::Lda(Reg(4)),
            S::Fcmpg(Reg(4)),
            S::LdaWide(Reg(5)),
            S::FcmplWide(Reg(5)),
            S::LdaWide(Reg(5)),
            S::FcmpgWide(Reg(5)),
            // `*2` & `*2.64` (34)
            S::Lda(Reg(0)),
            S::Add2(Reg(1)),
            S::Sub2(Reg(1)),
            S::Mul2(Reg(1)),
            S::Div2(Reg(1)),
            S::Mod2(Reg(1)),
            S::Divu2(Reg(1)),
            S::Modu2(Reg(1)),
            S::And2(Reg(1)),
            S::Or2(Reg(1)),
            S::Xor2(Reg(1)),
            S::Shl2(Reg(1)),
            S::Shr2(Reg(1)),
            S::Ashr2(Reg(1)),
            S::LdaWide(Reg(2)),
            S::Add2Wide(Reg(3)),
            S::Sub2Wide(Reg(3)),
            S::Mul2Wide(Reg(3)),
            S::Div2Wide(Reg(3)),
            S::Mod2Wide(Reg(3)),
            S::Divu2Wide(Reg(3)),
            S::Modu2Wide(Reg(3)),
            S::And2Wide(Reg(3)),
            S::Or2Wide(Reg(3)),
            S::Xor2Wide(Reg(3)),
            S::Shl2Wide(Reg(3)),
            S::Shr2Wide(Reg(3)),
            S::Ashr2Wide(Reg(3)),
            S::Lda(Reg(4)),
            S::Fadd2(Reg(4)),
            S::Fsub2(Reg(4)),
            S::Fmul2(Reg(4)),
            S::Fdiv2(Reg(4)),
            S::Fmod2(Reg(4)),
            S::LdaWide(Reg(5)),
            S::Fadd2Wide(Reg(5)),
            S::Fsub2Wide(Reg(5)),
            S::Fmul2Wide(Reg(5)),
            S::Fdiv2Wide(Reg(5)),
            S::Fmod2Wide(Reg(5)),
            // `*2v` & `*2v.64` (34)
            S::Lda(Reg(0)),
            S::Add2v(Reg(6), Reg(1)),
            S::Sub2v(Reg(6), Reg(1)),
            S::Mul2v(Reg(6), Reg(1)),
            S::Div2v(Reg(6), Reg(1)),
            S::Mod2v(Reg(6), Reg(1)),
            S::Divu2v(Reg(6), Reg(1)),
            S::Modu2v(Reg(6), Reg(1)),
            S::And2v(Reg(6), Reg(1)),
            S::Or2v(Reg(6), Reg(1)),
            S::Xor2v(Reg(6), Reg(1)),
            S::Shl2v(Reg(6), Reg(1)),
            S::Shr2v(Reg(6), Reg(1)),
            S::Ashr2v(Reg(6), Reg(1)),
            S::LdaWide(Reg(2)),
            S::Add2vWide(Reg(7), Reg(3)),
            S::Sub2vWide(Reg(7), Reg(3)),
            S::Mul2vWide(Reg(7), Reg(3)),
            S::Div2vWide(Reg(7), Reg(3)),
            S::Mod2vWide(Reg(7), Reg(3)),
            S::Divu2vWide(Reg(7), Reg(3)),
            S::Modu2vWide(Reg(7), Reg(3)),
            S::And2vWide(Reg(7), Reg(3)),
            S::Or2vWide(Reg(7), Reg(3)),
            S::Xor2vWide(Reg(7), Reg(3)),
            S::Shl2vWide(Reg(7), Reg(3)),
            S::Shr2vWide(Reg(7), Reg(3)),
            S::Ashr2vWide(Reg(7), Reg(3)),
            S::Lda(Reg(4)),
            S::Fadd2v(Reg(6), Reg(4)),
            S::Fsub2v(Reg(6), Reg(4)),
            S::Fmul2v(Reg(6), Reg(4)),
            S::Fdiv2v(Reg(6), Reg(4)),
            S::Fmod2v(Reg(6), Reg(4)),
            S::LdaWide(Reg(5)),
            S::Fadd2vWide(Reg(7), Reg(5)),
            S::Fsub2vWide(Reg(7), Reg(5)),
            S::Fmul2vWide(Reg(7), Reg(5)),
            S::Fdiv2vWide(Reg(7), Reg(5)),
            S::Fmod2vWide(Reg(7), Reg(5)),
            // `*i`, `*iv`, `inci` (23)
            S::Lda(Reg(0)),
            S::Addi(Imm(2)),
            S::Subi(Imm(1)),
            S::Muli(Imm(3)),
            S::Divi(Imm(2)),
            S::Modi(Imm(5)),
            S::Andi(Imm(0xff)),
            S::Ori(Imm(1)),
            S::Xori(Imm(3)),
            S::Shli(Imm(1)),
            S::Shri(Imm(1)),
            S::Ashri(Imm(1)),
            S::Addiv(Reg(6), Reg(0), Imm(2)),
            S::Subiv(Reg(6), Reg(0), Imm(2)),
            S::Muliv(Reg(6), Reg(0), Imm(2)),
            S::Diviv(Reg(6), Reg(0), Imm(2)),
            S::Modiv(Reg(6), Reg(0), Imm(2)),
            S::Andiv(Reg(6), Reg(0), Imm(7)),
            S::Oriv(Reg(6), Reg(0), Imm(1)),
            S::Xoriv(Reg(6), Reg(0), Imm(3)),
            S::Shliv(Reg(6), Reg(0), Imm(1)),
            S::Shriv(Reg(6), Reg(0), Imm(1)),
            S::Ashriv(Reg(6), Reg(0), Imm(1)),
            S::Inci(Reg(6), Imm(4)),
            // 3-reg & `*v` in-place (22)
            S::Add(Reg(0), Reg(1)),
            S::Sub(Reg(0), Reg(1)),
            S::Mul(Reg(0), Reg(1)),
            S::Div(Reg(0), Reg(1)),
            S::Mod(Reg(0), Reg(1)),
            S::And(Reg(0), Reg(1)),
            S::Or(Reg(0), Reg(1)),
            S::Xor(Reg(0), Reg(1)),
            S::Shl(Reg(0), Reg(1)),
            S::Shr(Reg(0), Reg(1)),
            S::Ashr(Reg(0), Reg(1)),
            S::Addv(Reg(6), Reg(1)),
            S::Subv(Reg(6), Reg(1)),
            S::Mulv(Reg(6), Reg(1)),
            S::Divv(Reg(6), Reg(1)),
            S::Modv(Reg(6), Reg(1)),
            S::Andv(Reg(6), Reg(1)),
            S::Orv(Reg(6), Reg(1)),
            S::Xorv(Reg(6), Reg(1)),
            S::Shlv(Reg(6), Reg(1)),
            S::Shrv(Reg(6), Reg(1)),
            S::Ashrv(Reg(6), Reg(1)),
            S::Lda(Reg(6)),
            S::Return,
        ],
    )
    .unwrap();

    // Group C: All 17 Jumps (`jmp`, `jeqz*`, `jnez*`, `jltz..jgez`, `jeq..jge`, `jeq.obj`, `jne.obj`)
    let m_jumps = b.add_method(
        glob,
        "all17Jumps",
        p_i32,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
    );
    b.method_set_body(
        m_jumps,
        2,
        0,
        &[
            S::Movi(Reg(0), Imm(1)),
            S::MovNull(Reg(1)),
            S::Lda(Reg(0)),
            S::Jeqz(Label(22)),
            S::Jnez(Label(6)),
            S::Jmp(Label(6)),
            S::Jltz(Label(22)),
            S::Jgtz(Label(9)),
            S::Jmp(Label(9)),
            S::Jlez(Label(22)),
            S::Jgez(Label(12)),
            S::Jmp(Label(12)),
            S::Jeq(Reg(0), Label(14)),
            S::Jne(Reg(0), Label(22)),
            S::Jlt(Reg(0), Label(22)),
            S::Jgt(Reg(0), Label(22)),
            S::Jle(Reg(0), Label(18)),
            S::Jge(Reg(0), Label(18)),
            S::LdaObj(Reg(1)),
            S::JeqzObj(Label(21)),
            S::JnezObj(Label(22)),
            S::JeqObj(Reg(1), Label(23)),
            S::JneObj(Reg(1), Label(23)),
            S::Ldai(Imm(1)),
            S::Return,
        ],
    )
    .unwrap();

    // Group D: All Array, OOP, Field, Call, Throw, `ets.*`, `ets.async.*`, and `any.*` opcodes
    let m_arrays_oop_calls = b.add_method(
        glob,
        "allArraysOopFieldsCallsAndThrow",
        p_obj,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
    );
    b.method_set_body(
        m_arrays_oop_calls,
        8,
        0,
        &[
            S::Movi(Reg(0), Imm(4)),
            S::Movi(Reg(1), Imm(0)),
            // Arrays (`newarr`, `lenarr`, `starr*`, `fstarr*`, `ldarr*`, `fldarr*`)
            S::Newarr(Reg(2), Reg(0), arr_u1.entity_id()),
            S::Ldai(Imm(1)),
            S::Starr8(Reg(2), Reg(1)),
            S::Lda(Reg(1)),
            S::Ldarru8(Reg(2)),
            S::Newarr(Reg(2), Reg(0), arr_i8.entity_id()),
            S::Starr8(Reg(2), Reg(1)),
            S::Lda(Reg(1)),
            S::Ldarr8(Reg(2)),
            S::Newarr(Reg(2), Reg(0), arr_u8.entity_id()),
            S::Starr8(Reg(2), Reg(1)),
            S::Lda(Reg(1)),
            S::Ldarru8(Reg(2)),
            S::Newarr(Reg(2), Reg(0), arr_i16.entity_id()),
            S::Starr16(Reg(2), Reg(1)),
            S::Lda(Reg(1)),
            S::Ldarr16(Reg(2)),
            S::Newarr(Reg(2), Reg(0), arr_u16.entity_id()),
            S::Starr16(Reg(2), Reg(1)),
            S::Lda(Reg(1)),
            S::Ldarru16(Reg(2)),
            S::Newarr(Reg(2), Reg(0), arr_i32.entity_id()),
            S::Starr(Reg(2), Reg(1)),
            S::Lda(Reg(1)),
            S::Ldarr(Reg(2)),
            S::Newarr(Reg(2), Reg(0), arr_u32.entity_id()),
            S::Starr(Reg(2), Reg(1)),
            S::Lda(Reg(1)),
            S::Ldarr(Reg(2)),
            S::Newarr(Reg(2), Reg(0), arr_i64.entity_id()),
            S::LdaiWide(Imm(7)),
            S::StarrWide(Reg(2), Reg(1)),
            S::Lda(Reg(1)),
            S::LdarrWide(Reg(2)),
            S::Newarr(Reg(2), Reg(0), arr_u64.entity_id()),
            S::StarrWide(Reg(2), Reg(1)),
            S::Lda(Reg(1)),
            S::LdarrWide(Reg(2)),
            S::Newarr(Reg(2), Reg(0), arr_f32.entity_id()),
            S::Fldai(Imm(1.0f32.to_bits() as i64)),
            S::Fstarr32(Reg(2), Reg(1)),
            S::Lda(Reg(1)),
            S::Fldarr32(Reg(2)),
            S::Newarr(Reg(2), Reg(0), arr_f64.entity_id()),
            S::FldaiWide(Imm(2.0f64.to_bits() as i64)),
            S::FstarrWide(Reg(2), Reg(1)),
            S::Lda(Reg(1)),
            S::FldarrWide(Reg(2)),
            S::Newarr(Reg(2), Reg(0), arr_str.entity_id()),
            S::LdaStr(s_lit.entity_id()),
            S::StarrObj(Reg(2), Reg(1)),
            S::Lda(Reg(1)),
            S::LdarrObj(Reg(2)),
            S::Newarr(Reg(2), Reg(0), arr_2d.entity_id()),
            S::Lenarr(Reg(2)),
            // `newobj`, `initobj.{short,long,range}`, `checkcast*`, `isinstance`
            S::Newobj(Reg(3), item_cls.entity_id()),
            S::Movi(Reg(4), Imm(1)),
            S::Movi(Reg(5), Imm(2)),
            S::Movi(Reg(6), Imm(3)),
            S::Movi(Reg(7), Imm(4)),
            S::InitobjShort(m_ctor1.entity_id(), Reg(4), Reg(0)),
            S::Initobj(m_ctor3.entity_id(), Reg(4), Reg(5), Reg(6), Reg(0)),
            S::InitobjRange(m_ctor5.entity_id(), Reg(1)),
            S::Checkcast(item_cls.entity_id()),
            S::CheckcastNonnull(item_cls.entity_id()),
            S::StaObj(Reg(3)),
            S::Isinstance(item_cls.entity_id()),
            // All 18 field ops (`ldobj*`, `stobj*`, `ldobj.v*`, `stobj.v*`, `ldstatic*`, `ststatic*`)
            S::Ldai(Imm(10)),
            S::Stobj(Reg(3), f_i32.entity_id()),
            S::Ldobj(Reg(3), f_i32.entity_id()),
            S::StobjV(Reg(4), Reg(3), f_i32.entity_id()),
            S::LdobjV(Reg(4), Reg(3), f_i32.entity_id()),
            S::Ststatic(sf_i32.entity_id()),
            S::Ldstatic(sf_i32.entity_id()),
            S::LdaiWide(Imm(20)),
            S::StobjWide(Reg(3), f_i64.entity_id()),
            S::LdobjWide(Reg(3), f_i64.entity_id()),
            S::MoviWide(Reg(5), Imm(30)),
            S::StobjVWide(Reg(5), Reg(3), f_i64.entity_id()),
            S::LdobjVWide(Reg(5), Reg(3), f_i64.entity_id()),
            S::StstaticWide(sf_i64.entity_id()),
            S::LdstaticWide(sf_i64.entity_id()),
            S::LdaStr(s_lit.entity_id()),
            S::StobjObj(Reg(3), f_obj.entity_id()),
            S::LdobjObj(Reg(3), f_obj.entity_id()),
            S::StaObj(Reg(6)),
            S::StobjVObj(Reg(6), Reg(3), f_obj.entity_id()),
            S::LdobjVObj(Reg(6), Reg(3), f_obj.entity_id()),
            S::LdaObj(Reg(6)),
            S::StstaticObj(sf_obj.entity_id()),
            S::LdstaticObj(sf_obj.entity_id()),
            // All 10 static & virtual call variants
            S::Movi(Reg(4), Imm(5)),
            S::Movi(Reg(5), Imm(6)),
            S::Movi(Reg(6), Imm(7)),
            S::CallShort(m_s1.entity_id(), Reg(4), Reg(0)),
            S::Call(m_s3.entity_id(), Reg(4), Reg(5), Reg(6), Reg(0)),
            S::CallRange(m_s5.entity_id(), Reg(0)),
            S::Ldai(Imm(9)),
            S::CallAccShort(m_s1.entity_id(), Reg(0), Imm(0)),
            S::Ldai(Imm(9)),
            S::CallAcc(m_s3.entity_id(), Reg(4), Reg(5), Reg(0), Imm(2)),
            S::MovObj(Reg(0), Reg(3)),
            S::Movi(Reg(1), Imm(1)),
            S::Movi(Reg(2), Imm(2)),
            S::Movi(Reg(3), Imm(3)),
            S::Movi(Reg(4), Imm(4)),
            S::Movi(Reg(5), Imm(5)),
            S::CallVirtShort(m_v1.entity_id(), Reg(0), Reg(1)),
            S::CallVirt(m_v3.entity_id(), Reg(0), Reg(1), Reg(2), Reg(3)),
            S::CallVirtRange(m_v5.entity_id(), Reg(0)),
            S::Ldai(Imm(8)),
            S::CallVirtAccShort(m_v1.entity_id(), Reg(0), Imm(1)),
            S::Ldai(Imm(8)),
            S::CallVirtAcc(m_v3.entity_id(), Reg(0), Reg(1), Reg(2), Imm(3)),
            S::Jeqz(Label(113)),
            S::LdaObj(Reg(0)),
            S::ReturnObj,
            S::Newobj(Reg(7), err_cls.entity_id()),
            S::Throw(Reg(7)),
        ],
    )
    .unwrap();

    // Group E: All 22 `0xff` `ets.*` & `ets.async.*` opcodes
    let m_ets = b.add_method(
        glob,
        "all22EtsAndAsyncOps",
        p_prom,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
    );
    b.method_set_body(
        m_ets,
        8,
        1,
        &[
            S::EtsAsyncDispatch,
            S::Newobj(Reg(0), item_cls.entity_id()),
            S::Movi(Reg(1), Imm(1)),
            S::Movi(Reg(2), Imm(2)),
            S::Movi(Reg(3), Imm(3)),
            S::Movi(Reg(4), Imm(4)),
            S::Movi(Reg(5), Imm(5)),
            S::Ldai(Imm(11)),
            S::EtsStobjName(Reg(0), f_i32.entity_id()),
            S::EtsLdobjName(Reg(0), f_i32.entity_id()),
            S::LdaiWide(Imm(22)),
            S::EtsStobjNameWide(Reg(0), f_i64.entity_id()),
            S::EtsLdobjNameWide(Reg(0), f_i64.entity_id()),
            S::LdaStr(s_lit.entity_id()),
            S::EtsStobjNameObj(Reg(0), f_obj.entity_id()),
            S::EtsLdobjNameObj(Reg(0), f_obj.entity_id()),
            S::EtsCallNameShort(m_v1.entity_id(), Reg(0), Reg(1)),
            S::EtsCallName(m_v3.entity_id(), Reg(0), Reg(1), Reg(2), Reg(3)),
            S::EtsCallNameRange(m_v5.entity_id(), Reg(0)),
            S::EtsLdnullvalue,
            S::EtsIsnullvalue,
            S::EtsMovnullvalue(Reg(6)),
            S::EtsEquals(Reg(0), Reg(6)),
            S::EtsStrictequals(Reg(0), Reg(6)),
            S::EtsTypeof(Reg(0)),
            S::StaObj(Reg(7)),
            S::EtsIstrue(Reg(7)),
            S::LdaObj(Reg(0)),
            S::EtsNullcheck,
            S::EtsAsyncAwait(Reg(8)),
            S::StaObj(Reg(7)),
            S::EtsAsyncUnpack(Reg(7)),
            S::StaObj(Reg(7)),
            S::EtsAsyncReject(Reg(7)),
            S::EtsAsyncResolve(Reg(7)),
            S::ReturnObj,
        ],
    )
    .unwrap();

    // Group F: All 18 `0xeb` `any.*` opcodes
    let m_any = b.add_method(
        glob,
        "all18AnyInteropOps",
        p_any,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
    );
    b.method_set_body(
        m_any,
        4,
        2,
        &[
            // `v4 = a0`, `v5 = a1`
            S::LdaDyn(Reg(5)),
            S::AnyStbyname(Reg(4), s_prop.entity_id(), Imm(0)),
            S::AnyLdbyname(Reg(4), s_prop.entity_id(), Imm(1)),
            S::AnyLdbynameV(Reg(0), Reg(4), s_prop.entity_id(), Imm(2)),
            S::AnyStbynameV(Reg(0), Reg(4), s_prop.entity_id(), Imm(3)),
            S::Movi(Reg(1), Imm(0)),
            S::LdaDyn(Reg(5)),
            S::AnyStbyidx(Reg(4), Reg(1), Imm(4)),
            S::Lda(Reg(1)),
            S::AnyLdbyidx(Reg(4), Imm(5)),
            S::LdaDyn(Reg(5)),
            S::AnyStbyval(Reg(4), Reg(5), Imm(6)),
            S::AnyLdbyval(Reg(4), Reg(5), Imm(7)),
            S::MovDyn(Reg(2), Reg(4)),
            S::MovDyn(Reg(3), Reg(5)),
            S::AnyCall0(Reg(4), Imm(8)),
            S::AnyCallShort(Reg(4), Reg(5), Imm(9)),
            S::AnyCallRange(Reg(4), Reg(2), Imm(2), Imm(10)),
            S::AnyCallThis0(s_meth.entity_id(), Reg(4), Imm(11)),
            S::AnyCallThisShort(s_meth.entity_id(), Reg(4), Reg(5), Imm(12)),
            S::AnyCallThisRange(s_meth.entity_id(), Reg(4), Reg(2), Imm(2), Imm(13)),
            S::AnyCallNew0(Reg(4), Imm(14)),
            S::AnyCallNewShort(Reg(4), Reg(5), Imm(15)),
            S::AnyCallNewRange(Reg(4), Reg(2), Imm(2), Imm(16)),
            S::AnyIsinstance(Reg(5), Imm(17)),
            S::LdaDyn(Reg(0)),
            S::ReturnObj,
        ],
    )
    .unwrap();

    let bytes = b.finalize().unwrap();
    for decoded in [
        decode(&bytes).unwrap(),
        decode_lazy(Arc::from(bytes)).unwrap(),
    ] {
        let ir = lift_static_file(&decoded).unwrap();
        let report = verify_module(&ir);
        assert!(report.is_ok(), "verify errors: {:?}", report.errors);

        // Spot-check `ets.*` & `any.*` translations
        let (_, ets_fn) = find_func(&ir, "Lcom/example/ETSGLOBAL;", "all22EtsAndAsyncOps");
        assert_eq!(ets_fn.kind, FunctionKind::Async);
        let ets_ops: Vec<&Op> = ets_fn
            .blocks
            .iter()
            .flat_map(|&bb| &ir.blocks[bb.index()].insts)
            .map(|&iid| &ir.insts[iid.index()].op)
            .collect();
        assert!(ets_ops.iter().any(|op| matches!(
            op,
            Op::EtsAsyncOp {
                kind: EtsAsyncKind::Dispatch,
                arg: None
            }
        )));
        assert!(ets_ops.iter().any(|op| matches!(
            op,
            Op::EtsAsyncOp {
                kind: EtsAsyncKind::Await,
                arg: Some(_)
            }
        )));
        assert!(
            ets_ops
                .iter()
                .any(|op| matches!(op, Op::EtsNullCheck { .. }))
        );

        let (_, any_fn) = find_func(&ir, "Lcom/example/ETSGLOBAL;", "all18AnyInteropOps");
        let any_ops: Vec<&Op> = any_fn
            .blocks
            .iter()
            .flat_map(|&bb| &ir.blocks[bb.index()].insts)
            .map(|&iid| &ir.insts[iid.index()].op)
            .collect();
        assert!(any_ops.iter().any(|op| matches!(
            op,
            Op::Compare {
                op: CmpOp::InstanceOf,
                ..
            }
        )));
        assert!(any_ops.iter().any(|op| matches!(
            op,
            Op::Call {
                kind: CallKind::New,
                ..
            }
        )));
    }
}

#[test]
fn typed_try_catch_handler_live_split_phi_types_debug_and_forensic_stubs() {
    let mut b = StaticAbcBuilder::new();
    let obj_cls = b.add_external_class("Lstd/core/Object;");
    let io_err_cls = b.add_external_class("Lcom/example/IoError;");
    b.class_set_super(io_err_cls, obj_cls);
    let base_cls = b.add_class("Lcom/example/Animal;", AccessFlags::PUBLIC);
    b.class_set_super(base_cls, obj_cls);
    let sub_a = b.add_class("Lcom/example/Cat;", AccessFlags::PUBLIC);
    b.class_set_super(sub_a, base_cls);
    let sub_b = b.add_class("Lcom/example/Dog;", AccessFlags::PUBLIC);
    b.class_set_super(sub_b, base_cls);
    let glob = b.add_class("LETSGLOBAL;", AccessFlags::PUBLIC);

    let p_i32_2 = b.add_proto(StaticType::I32, &[StaticType::I32, StaticType::I32]);
    let p_animal = b.add_proto(StaticType::Reference(base_cls), &[StaticType::I32]);

    // 1. `safeDivWithLiveSplit`: `v0` initialized to `100`, throwing `Div2` inside `[1..4)`,
    //    followed by `Movi(v0, 999)` inside the same `try` block, while both typed
    //    `IoError` handler and `.catchall` handler read `v0` and `acc` (`ExceptionParam`)!
    let m_try = b.add_method(
        glob,
        "safeDivWithLiveSplit",
        p_i32_2,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
    );
    b.method_set_body(
        m_try,
        2,
        2,
        &[
            S::Movi(Reg(0), Imm(100)), // pc 0
            S::Lda(Reg(2)),            // pc 1 (try start)
            S::Div2(Reg(3)),           // pc 2 (throws!)
            S::Sta(Reg(0)),            // pc 3 (writes handler-live `v0` -> R2-C1 pre-write split!)
            S::Lda(Reg(0)),            // pc 4 (try end)
            S::Return,                 // pc 5
            // Typed catch (`IoError`) at pc 6: `acc` holds typed `ExceptionParam`
            S::StaObj(Reg(1)), // pc 6
            S::Lda(Reg(0)),    // pc 7
            S::Return,         // pc 8
            // Catch-all at pc 9
            S::StaObj(Reg(1)), // pc 9
            S::Lda(Reg(0)),    // pc 10
            S::Addi(Imm(1)),   // pc 11
            S::Return,         // pc 12
        ],
    )
    .unwrap();
    b.method_add_try_block(
        m_try,
        StaticTryDef {
            start_insn: 1,
            end_insn: 4,
            catches: vec![
                StaticCatchDef {
                    type_class: Some(io_err_cls),
                    handler_insn: 6,
                    end_insn: 9,
                },
                StaticCatchDef {
                    type_class: None,
                    handler_insn: 9,
                    end_insn: 13,
                },
            ],
        },
    );

    let sf = b.intern_string("math.ets");
    let sc = b.intern_string("function safeDiv(a: int, b: int): int { ... }");
    let pa = b.intern_string("a");
    let pb = b.intern_string("b");
    let lv_name = b.intern_string("saved");
    let lv_ty = b.intern_string("I");
    b.method_set_debug_info(
        m_try,
        StaticMethodDebugDef {
            line_start: 20,
            source_file: Some(sf),
            source_code: Some(sc),
            param_names: vec![pa, pb],
            lines: vec![(2, 21), (6, 25), (9, 28)],
            columns: vec![(0, 2), (2, 8)],
            locals: vec![StaticDebugLocalDef {
                reg: 0,
                name: lv_name,
                type_name: lv_ty,
                type_signature: Some(lv_ty),
                start_insn: 0,
                end_insn: 5,
            }],
        },
    );

    // 2. Diamond reference join (`Cat` vs `Dog` -> `Op::Phi` typed `Reference(Animal)`)
    let m_phi = b.add_method(
        glob,
        "pickAnimal",
        p_animal,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
    );
    b.method_set_body(
        m_phi,
        1,
        1,
        &[
            S::Lda(Reg(1)),
            S::Jeqz(Label(4)),
            S::Newobj(Reg(0), sub_a.entity_id()),
            S::Jmp(Label(5)),
            S::Newobj(Reg(0), sub_b.entity_id()),
            S::LdaObj(Reg(0)),
            S::ReturnObj,
        ],
    )
    .unwrap();

    let bytes = b.finalize().unwrap();
    let mut decoded = decode(&bytes).unwrap();

    // Inject forensic `StaticEntityRef::{ExternalField, ExternalMethod}` into an extra
    // synthetic method on `LETSGLOBAL;` to verify forensic stub attachment & bijection!
    let glob_sid = decoded.strings.get_or_intern("LETSGLOBAL;");
    let ext_cls_sid = decoded.strings.get_or_intern("Lcom/forensic/UnownedSdk;");
    let ext_f_sid = decoded.strings.get_or_intern("SDK_VER");
    let ext_m_sid = decoded.strings.get_or_intern("ping");
    let forensic_fn_sid = decoded.strings.get_or_intern("forensicCaller");
    let mut ents = StaticMethodEntities::new();
    ents.insert(
        (StaticEntityKind::FieldId, 77),
        StaticEntityRef::ExternalField {
            class: ext_cls_sid,
            name: ext_f_sid,
            field_type: Type::I32,
            is_static: true,
            source_offset: 0x9000,
        },
    );
    ents.insert(
        (StaticEntityKind::MethodId, 88),
        StaticEntityRef::ExternalMethod {
            class: ext_cls_sid,
            name: ext_m_sid,
            source_offset: 0x9100,
        },
    );
    decoded
        .classes
        .get_mut(&glob_sid)
        .unwrap()
        .methods
        .push(Method {
            name: forensic_fn_sid,
            offset: 0,
            access_flags: AccessFlags::PUBLIC | AccessFlags::STATIC,
            function_kind: erek_abc::FunctionKind::None,
            source_lang: AbcSourceLang::ArkTs,
            is_external: false,
            return_type: Some(Type::I32),
            arg_types: Vec::new(),
            body: Some(MethodBody {
                num_vregs: 1,
                num_args: 0,
                code: MethodCode::Static(StaticMethodCode {
                    storage: StaticCodeStorage::Decoded(vec![
                        S::Ldstatic(EntityId(77)),
                        S::Sta(Reg(0)),
                        S::CallShort(EntityId(88), Reg(0), Reg(0)),
                        S::Lda(Reg(0)),
                        S::Return,
                    ]),
                    entities: ents,
                }),
                entities: Default::default(),
                try_blocks: Vec::new(),
                ic_size: None,
            }),
            annotations: Default::default(),
            param_annotations: Default::default(),
            debug: None,
        });

    let ir = lift_static_file(&decoded).unwrap();
    let report = verify_module(&ir);
    assert!(report.is_ok(), "verify errors: {:?}", report.errors);

    // Check typed `Catch` & `.catchall` + `DebugData`
    let io_err_cid = find_class_id(&ir, "Lcom/example/IoError;");
    let (_, try_fn) = find_func(&ir, "LETSGLOBAL;", "safeDivWithLiveSplit");
    assert_eq!(try_fn.try_regions.len(), 1);
    assert!(
        try_fn.try_regions[0].protected.len() >= 2,
        "R2-C1 handler-live write to v0 after Div2 must split protected range"
    );
    let c0 = &try_fn.try_regions[0].catches[0];
    let c1 = &try_fn.try_regions[0].catches[1];
    assert_eq!(c0.type_class, Some(io_err_cid));
    assert_eq!(
        ir.values[c0.exception.index()].ty,
        Ty::Static(StaticTy::Reference(io_err_cid))
    );
    assert_eq!(c1.type_class, None);
    assert_eq!(ir.values[c1.exception.index()].ty, Ty::Any);

    let dbg = try_fn.debug.as_ref().expect("debug info attached");
    assert_eq!(
        dbg.source_file.and_then(|s| ir.sym.resolve(s)),
        Some("math.ets")
    );
    assert!(
        dbg.source_code
            .as_deref()
            .is_some_and(|s| s.contains("safeDiv"))
    );
    assert_eq!(dbg.param_names.len(), 2);
    assert_eq!(dbg.local_names.len(), 1);
    assert_eq!(dbg.local_names[0].ty, Some(Ty::Static(StaticTy::I32)));
    assert!(dbg.local_names[0].scope.is_some());
    assert!(!dbg.line_table.is_empty());
    assert!(!dbg.column_table.is_empty());

    // Check LCA `Op::Phi` type propagation (`Cat` ⊔ `Dog` == `Animal`)
    let animal_cid = find_class_id(&ir, "Lcom/example/Animal;");
    let (_, phi_fn) = find_func(&ir, "LETSGLOBAL;", "pickAnimal");
    let join_bb = *phi_fn.blocks.last().unwrap();
    let phi_iid = ir.blocks[join_bb.index()].insts[0];
    let phi_res = ir.insts[phi_iid.index()].result.unwrap();
    assert!(ir.insts[phi_iid.index()].op.is_phi());
    assert_eq!(
        ir.values[phi_res.index()].ty,
        Ty::Static(StaticTy::Reference(animal_cid))
    );

    // Check forensic `UnownedSdk` class carries both forensic field & forensic method
    let sdk_cid = find_class_id(&ir, "Lcom/forensic/UnownedSdk;");
    assert!(
        ir.classes[sdk_cid.index()]
            .modifiers
            .contains(Modifiers::EXTERNAL)
    );
    assert_eq!(ir.classes[sdk_cid.index()].fields.len(), 1);
    assert_eq!(ir.classes[sdk_cid.index()].methods.len(), 1);
}

#[test]
fn large_multi_class_parallel_vs_sequential_n20_structural_identity() {
    let mut b = StaticAbcBuilder::new();
    let str_cls = b.add_external_class("Lstd/core/String;");
    let cls_a = b.add_class("Lcom/example/ServiceA;", AccessFlags::PUBLIC);
    let cls_b = b.add_class("Lcom/example/ServiceB;", AccessFlags::PUBLIC);
    let glob = b.add_class("Lcom/example/ETSGLOBAL;", AccessFlags::PUBLIC);
    let proto = b.add_proto(
        StaticType::I32,
        &[StaticType::I32, StaticType::Reference(str_cls)],
    );

    // 42 methods × ~32 instructions > PARALLEL_MIN_METHODS (32) & PARALLEL_MIN_BYTECODES (1024)
    for mi in 0..42u32 {
        let owner = match mi % 3 {
            0 => cls_a,
            1 => cls_b,
            _ => glob,
        };
        let s = b.intern_string(&format!("tag_{mi}"));
        let lit = b.add_literal_array(vec![
            StaticLiteralElem::I32(mi as i32),
            StaticLiteralElem::String(s),
        ]);
        let m = b.add_method(
            owner,
            &format!("work_{mi}"),
            proto,
            AccessFlags::PUBLIC | AccessFlags::STATIC,
        );
        let mut insns = Vec::with_capacity(34);
        insns.push(S::LdaConst(Reg(0), lit.entity_id()));
        insns.push(S::LdaStr(s.entity_id()));
        insns.push(S::StaObj(Reg(1)));
        insns.push(S::Lda(Reg(2)));
        for step in 0..12 {
            insns.push(S::Addi(Imm(i64::from(step + 1))));
            insns.push(S::Xori(Imm(i64::from(mi as i32 + step))));
        }
        insns.push(S::Jnez(Label((insns.len() + 3) as u32)));
        insns.push(S::Ldai(Imm(0)));
        insns.push(S::Return);
        insns.push(S::Return);
        b.method_set_body(m, 2, 2, &insns).unwrap();
    }

    let bytes = b.finalize().unwrap();
    let eager = decode(&bytes).unwrap();
    let lazy = decode_lazy(Arc::from(bytes)).unwrap();

    let ir_seq = lift_static_file_with_options(
        &eager,
        &LiftOptions {
            retain_tail_capacity: false,
            parallel: false,
            ..LiftOptions::default()
        },
    )
    .unwrap();
    let ir_par = lift_static_file_with_options(
        &eager,
        &LiftOptions {
            retain_tail_capacity: false,
            parallel: true,
            ..LiftOptions::default()
        },
    )
    .unwrap();
    let ir_lazy_par = lift_file_with_options(
        &lazy,
        &LiftOptions {
            retain_tail_capacity: true,
            parallel: true,
            ..LiftOptions::default()
        },
    )
    .unwrap();

    assert!(verify_module(&ir_seq).is_ok());
    assert!(verify_module(&ir_par).is_ok());
    assert!(verify_module(&ir_lazy_par).is_ok());
    assert_eq!(modules_structurally_eq(&ir_seq, &ir_par), Ok(()));
    assert_eq!(modules_structurally_eq(&ir_seq, &ir_lazy_par), Ok(()));
    assert_eq!(
        ir_seq.consts.list_arena_len(),
        ir_par.consts.list_arena_len()
    );
    assert_eq!(
        ir_seq.consts.property_arena_len(),
        ir_par.consts.property_arena_len()
    );
    assert_eq!(
        ir_seq.consts.list_arena_len(),
        ir_lazy_par.consts.list_arena_len()
    );
    assert_eq!(
        ir_seq.consts.property_arena_len(),
        ir_lazy_par.consts.property_arena_len()
    );
    assert_eq!(ir_seq.classes, ir_par.classes);
    assert_eq!(ir_seq.functions, ir_par.functions);
    assert_eq!(ir_seq.blocks, ir_par.blocks);
    assert_eq!(ir_seq.insts, ir_par.insts);
    assert_eq!(ir_seq.values, ir_par.values);
    assert_eq!(ir_seq.functions, ir_lazy_par.functions);
    assert_eq!(ir_seq.insts, ir_lazy_par.insts);
}

fn static_body(
    num_vregs: u32,
    num_args: u32,
    insns: Vec<S>,
    entities: StaticMethodEntities,
    try_blocks: Vec<TryBlock>,
) -> MethodBody {
    MethodBody {
        num_vregs,
        num_args,
        code: MethodCode::Static(StaticMethodCode {
            storage: StaticCodeStorage::Decoded(insns),
            entities,
        }),
        entities: Default::default(),
        try_blocks,
        ic_size: None,
    }
}

#[test]
fn untrusted_malformed_static_inputs_return_typed_lift_errors() {
    let make_single_method_file = |cls_flags: AccessFlags,
                                   method_flags: AccessFlags,
                                   is_ext: bool,
                                   arg_types: Vec<Type>,
                                   body: Option<MethodBody>,
                                   fields: Vec<Field>,
                                   lits: Vec<LiteralArray>|
     -> File {
        let mut strings = StringPool::default();
        let c_desc = strings.get_or_intern("Lcom/test/C;");
        let m_name = strings.get_or_intern("m");
        let cls = Class {
            descriptor: c_desc,
            name: c_desc,
            access_flags: cls_flags,
            source_lang: AbcSourceLang::ArkTs,
            source_file: None,
            is_external: false,
            super_class: None,
            interfaces: Vec::new(),
            methods: vec![Method {
                name: m_name,
                offset: 0,
                access_flags: method_flags,
                function_kind: erek_abc::FunctionKind::None,
                source_lang: AbcSourceLang::ArkTs,
                is_external: is_ext,
                return_type: Some(Type::Void),
                arg_types,
                body,
                annotations: Default::default(),
                param_annotations: Default::default(),
                debug: None,
            }],
            fields,
            annotations: Default::default(),
        };
        File {
            version: Version::new(0, 1, 0, 7),
            checksum: 0,
            size: 0,
            file_type: FileType::Static,
            strings,
            classes: [(c_desc, cls)].into_iter().collect(),
            literal_arrays: lits,
            literal_array_header_offsets: Vec::new(),
        }
    };

    // 1. Cyclic class hierarchy (`A extends B`, `B extends A`)
    {
        let mut strings = StringPool::default();
        let a = strings.get_or_intern("LA;");
        let b = strings.get_or_intern("LB;");
        let mk_cls = |d, sup| Class {
            descriptor: d,
            name: d,
            access_flags: AccessFlags::PUBLIC,
            source_lang: AbcSourceLang::ArkTs,
            source_file: None,
            is_external: false,
            super_class: Some(sup),
            interfaces: Vec::new(),
            methods: Vec::new(),
            fields: Vec::new(),
            annotations: Default::default(),
        };
        let f = File {
            version: Version::new(0, 1, 0, 7),
            checksum: 0,
            size: 0,
            file_type: FileType::Static,
            strings,
            classes: [(a, mk_cls(a, b)), (b, mk_cls(b, a))].into_iter().collect(),
            literal_arrays: Vec::new(),
            literal_array_header_offsets: Vec::new(),
        };
        assert!(matches!(
            lift_static_file(&f),
            Err(LiftError::CyclicClassHierarchy)
        ));
    }

    // 2. Non-bodyless method without body -> `NoBody`; `ABSTRACT` with body -> `BodylessMethodHasBody`
    let f_no_body = make_single_method_file(
        AccessFlags::PUBLIC,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
        false,
        Vec::new(),
        None,
        Vec::new(),
        Vec::new(),
    );
    assert!(matches!(
        lift_static_file(&f_no_body),
        Err(LiftError::NoBody)
    ));

    let f_abs_body = make_single_method_file(
        AccessFlags::PUBLIC | AccessFlags::ABSTRACT,
        AccessFlags::PUBLIC | AccessFlags::ABSTRACT,
        false,
        Vec::new(),
        Some(static_body(
            0,
            1,
            vec![S::ReturnVoid],
            StaticMethodEntities::new(),
            Vec::new(),
        )),
        Vec::new(),
        Vec::new(),
    );
    assert!(matches!(
        lift_static_file(&f_abs_body),
        Err(LiftError::BodylessMethodHasBody)
    ));

    // 3. `EmptyBytecode` & `StaticArgCountMismatch`
    let f_empty_bc = make_single_method_file(
        AccessFlags::PUBLIC,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
        false,
        Vec::new(),
        Some(static_body(
            0,
            0,
            Vec::new(),
            StaticMethodEntities::new(),
            Vec::new(),
        )),
        Vec::new(),
        Vec::new(),
    );
    assert!(matches!(
        lift_static_file(&f_empty_bc),
        Err(LiftError::EmptyBytecode)
    ));

    let f_arg_mismatch = make_single_method_file(
        AccessFlags::PUBLIC,
        AccessFlags::PUBLIC, // instance method -> H = 1, 1 explicit arg -> expected 2
        false,
        vec![Type::I32],
        Some(static_body(
            0,
            1, // actual 1 != expected 2
            vec![S::ReturnVoid],
            StaticMethodEntities::new(),
            Vec::new(),
        )),
        Vec::new(),
        Vec::new(),
    );
    assert!(matches!(
        lift_static_file(&f_arg_mismatch),
        Err(LiftError::StaticArgCountMismatch {
            expected: 2,
            actual: 1
        })
    ));

    // 4. `FieldStaticMismatch` (`ldstatic` on instance field)
    {
        let mut ents = StaticMethodEntities::new();
        ents.insert(
            (StaticEntityKind::FieldId, 0),
            StaticEntityRef::Field(erek_abc::FieldIdx(0)),
        );
        let mut f = make_single_method_file(
            AccessFlags::PUBLIC,
            AccessFlags::PUBLIC | AccessFlags::STATIC,
            false,
            Vec::new(),
            Some(static_body(
                0,
                0,
                vec![S::Ldstatic(EntityId(0)), S::ReturnVoid],
                ents,
                Vec::new(),
            )),
            Vec::new(),
            Vec::new(),
        );
        let fname = f.strings.get_or_intern("instField");
        f.classes.values_mut().next().unwrap().fields.push(Field {
            name: fname,
            offset: 0,
            field_type: Type::I32,
            access_flags: AccessFlags::PUBLIC, // non-static!
            is_external: false,
            initial_value: None,
            annotations: Default::default(),
        });
        assert!(matches!(
            lift_static_file(&f),
            Err(LiftError::FieldStaticMismatch {
                expected_static: true
            })
        ));
    }

    // 5. `InvalidStaticCallTarget` (`call.virt` targeting a `STATIC` method)
    {
        let mut ents = StaticMethodEntities::new();
        ents.insert(
            (StaticEntityKind::MethodId, 0),
            StaticEntityRef::Method(erek_abc::MethodIdx(0)),
        );
        let f = make_single_method_file(
            AccessFlags::PUBLIC,
            AccessFlags::PUBLIC | AccessFlags::STATIC,
            false,
            Vec::new(),
            Some(static_body(
                1,
                0,
                vec![S::CallVirtShort(EntityId(0), Reg(0), Reg(0)), S::ReturnVoid],
                ents,
                Vec::new(),
            )),
            Vec::new(),
            Vec::new(),
        );
        assert!(matches!(
            lift_static_file(&f),
            Err(LiftError::InvalidStaticCallTarget { .. })
        ));
    }

    // 6. `InvalidRegister`, `JumpTargetOutOfBounds`, `FallthroughOutOfBounds`,
    //    `TryRangeOutOfBounds`, `CatchRangeOutOfBounds`, `LiteralArrayCycle`
    let f_bad_reg = make_single_method_file(
        AccessFlags::PUBLIC,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
        false,
        Vec::new(),
        Some(static_body(
            1,
            0,
            vec![S::Lda(Reg(5)), S::ReturnVoid],
            StaticMethodEntities::new(),
            Vec::new(),
        )),
        Vec::new(),
        Vec::new(),
    );
    assert!(matches!(
        lift_static_file(&f_bad_reg),
        Err(LiftError::InvalidRegister {
            reg: 5,
            frame_limit: 1
        })
    ));

    let f_bad_jmp = make_single_method_file(
        AccessFlags::PUBLIC,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
        false,
        Vec::new(),
        Some(static_body(
            0,
            0,
            vec![S::Jmp(Label(99)), S::ReturnVoid],
            StaticMethodEntities::new(),
            Vec::new(),
        )),
        Vec::new(),
        Vec::new(),
    );
    assert!(matches!(
        lift_static_file(&f_bad_jmp),
        Err(LiftError::JumpTargetOutOfBounds { .. })
    ));

    let f_bad_fall = make_single_method_file(
        AccessFlags::PUBLIC,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
        false,
        Vec::new(),
        Some(static_body(
            0,
            0,
            vec![S::Nop],
            StaticMethodEntities::new(),
            Vec::new(),
        )),
        Vec::new(),
        Vec::new(),
    );
    assert!(matches!(
        lift_static_file(&f_bad_fall),
        Err(LiftError::FallthroughOutOfBounds { .. })
    ));

    let f_bad_try = make_single_method_file(
        AccessFlags::PUBLIC,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
        false,
        Vec::new(),
        Some(static_body(
            0,
            0,
            vec![S::ReturnVoid],
            StaticMethodEntities::new(),
            vec![TryBlock {
                start: 0,
                len: 5,
                catches: Vec::new(),
            }],
        )),
        Vec::new(),
        Vec::new(),
    );
    assert!(matches!(
        lift_static_file(&f_bad_try),
        Err(LiftError::TryRangeOutOfBounds { .. })
    ));

    let f_bad_catch = make_single_method_file(
        AccessFlags::PUBLIC,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
        false,
        Vec::new(),
        Some(static_body(
            0,
            0,
            vec![S::Nop, S::ReturnVoid],
            StaticMethodEntities::new(),
            vec![TryBlock {
                start: 0,
                len: 1,
                catches: vec![CatchBlock {
                    type_class: None,
                    handler: 1,
                    len: 5,
                }],
            }],
        )),
        Vec::new(),
        Vec::new(),
    );
    assert!(matches!(
        lift_static_file(&f_bad_catch),
        Err(LiftError::CatchRangeOutOfBounds { .. })
    ));

    let mut cyc_ents = StaticMethodEntities::new();
    cyc_ents.insert(
        (StaticEntityKind::LiteralarrayId, 0),
        StaticEntityRef::LiteralArray(LiteralArrayIdx(0)),
    );
    let f_lit_cyc = make_single_method_file(
        AccessFlags::PUBLIC,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
        false,
        Vec::new(),
        Some(static_body(
            1,
            0,
            vec![S::LdaConst(Reg(0), EntityId(0)), S::ReturnVoid],
            cyc_ents,
            Vec::new(),
        )),
        Vec::new(),
        vec![LiteralArray {
            source_offset: None,
            values: vec![LiteralValue::LiteralArray(LiteralArrayIdx(0))],
        }],
    );
    assert!(matches!(
        lift_static_file(&f_lit_cyc),
        Err(LiftError::LiteralArrayCycle(0))
    ));
}

#[test]
fn deep_2200_chained_branch_blocks_lift_and_verify_on_256_kib_stack() {
    const CHAIN_BLOCKS: u32 = 2_200;

    let mut b = StaticAbcBuilder::new();
    let glob = b.add_class("LETSGLOBAL;", AccessFlags::PUBLIC);
    let proto = b.add_proto(StaticType::I32, &[StaticType::I32]);
    let m = b.add_method(
        glob,
        "deepChain",
        proto,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
    );

    // Build `2,200+` chained diamond/linear conditional-branch blocks (`6,602` insns):
    // Each step reads & updates `v0`, compares `acc`, and conditionally branches forward.
    let mut insns = Vec::with_capacity((CHAIN_BLOCKS as usize) * 3 + 4);
    insns.push(S::Mov(Reg(0), Reg(1))); // pc 0: v0 = param a0
    for step in 0..CHAIN_BLOCKS {
        let base_pc = 1 + step * 3;
        let next_step_pc = base_pc + 3;
        insns.push(S::Inci(Reg(0), Imm(1)));
        insns.push(S::Lda(Reg(0)));
        insns.push(S::Jnez(Label(next_step_pc)));
    }
    insns.push(S::Lda(Reg(0)));
    insns.push(S::Return);

    b.method_set_body(m, 1, 1, &insns).unwrap();
    let bytes = b.finalize().unwrap();
    let decoded = decode(&bytes).unwrap();

    let handle = std::thread::Builder::new()
        .name("static-lift-256k-deep-cfg".into())
        .stack_size(256 * 1024)
        .spawn(move || {
            let ir = lift_static_file_with_options(
                &decoded,
                &LiftOptions {
                    retain_tail_capacity: false,
                    parallel: false,
                    ..LiftOptions::default()
                },
            )
            .expect("2,200-block static CFG must lift on 256 KiB stack");
            let report = verify_module(&ir);
            assert!(report.is_ok(), "verify errors: {:?}", report.errors);
            assert!(ir.functions[0].blocks.len() > CHAIN_BLOCKS as usize);
        })
        .unwrap();
    handle
        .join()
        .expect("256 KiB thread must not overflow stack");
}

#[test]
fn heterogeneous_signature_param_tys_align_1_to_1_with_params_across_static_and_instance_methods() {
    let mut b = StaticAbcBuilder::new();
    let str_cls = b.add_external_class("Lstd/core/String;");
    let ext_sink = b.add_external_class("Lcom/example/ExtSink;");
    let fmt_cls = b.add_class(
        "Lcom/example/Formatter;",
        AccessFlags::PUBLIC | AccessFlags::ABSTRACT,
    );

    let p_ctor = b.add_proto(
        StaticType::Void,
        &[
            StaticType::I32,
            StaticType::Reference(str_cls),
            StaticType::Bool,
        ],
    );
    let p_inst_str = b.add_proto(
        StaticType::Reference(str_cls),
        &[
            StaticType::I32,
            StaticType::Reference(str_cls),
            StaticType::Bool,
        ],
    );
    let p_inst_i32 = b.add_proto(
        StaticType::I32,
        &[
            StaticType::I32,
            StaticType::Reference(str_cls),
            StaticType::Bool,
        ],
    );
    let p_inst_u1 = b.add_proto(
        StaticType::Bool,
        &[
            StaticType::I32,
            StaticType::Reference(str_cls),
            StaticType::Bool,
        ],
    );

    let m_ctor = b.add_method(
        fmt_cls,
        "<ctor>",
        p_ctor,
        AccessFlags::PUBLIC | AccessFlags::CONSTRUCTOR,
    );
    // 1 vreg + 4 args (`v1 = this`, `v2 = i32`, `v3 = String`, `v4 = u1`)
    b.method_set_body(
        m_ctor,
        1,
        4,
        &[S::MovObj(Reg(0), Reg(1)), S::Lda(Reg(2)), S::ReturnVoid],
    )
    .unwrap();

    let m_format = b.add_method(fmt_cls, "format", p_inst_str, AccessFlags::PUBLIC);
    b.method_set_body(m_format, 0, 4, &[S::LdaObj(Reg(2)), S::ReturnObj])
        .unwrap();

    let _m_abs = b.add_method(
        fmt_cls,
        "abstractFormat",
        p_inst_i32,
        AccessFlags::PUBLIC | AccessFlags::ABSTRACT,
    );
    let _m_nat = b.add_method(
        fmt_cls,
        "nativeFormat",
        p_inst_u1,
        AccessFlags::PUBLIC | AccessFlags::NATIVE,
    );
    let _m_ext = b.add_external_method(ext_sink, "accept", p_ctor, AccessFlags::PUBLIC);

    let m_static = b.add_method(
        fmt_cls,
        "staticHelper",
        p_inst_i32,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
    );
    // Static (`H = 0`): 3 args (`v0 = i32`, `v1 = String`, `v2 = u1`)
    b.method_set_body(
        m_static,
        0,
        3,
        &[S::Lda(Reg(0)), S::Add2(Reg(2)), S::Return],
    )
    .unwrap();

    let bytes = b.finalize().unwrap();
    let decoded = decode(&bytes).unwrap();

    let seq = lift_static_file_with_options(
        &decoded,
        &LiftOptions {
            retain_tail_capacity: false,
            parallel: false,
            ..LiftOptions::default()
        },
    )
    .unwrap();
    let report = verify_module(&seq);
    assert!(report.is_ok(), "verify errors: {:?}", report.errors);

    let fmt_cid = find_class_id(&seq, "Lcom/example/Formatter;");
    let str_cid = find_class_id(&seq, "Lstd/core/String;");
    let ext_cid = find_class_id(&seq, "Lcom/example/ExtSink;");

    let expected_fmt_inst = vec![
        Ty::Static(StaticTy::Reference(fmt_cid)),
        Ty::Static(StaticTy::I32),
        Ty::Static(StaticTy::Reference(str_cid)),
        Ty::Static(StaticTy::U1),
    ];
    for name in ["<ctor>", "format", "abstractFormat", "nativeFormat"] {
        let (_, fd) = find_func(&seq, "Lcom/example/Formatter;", name);
        let sig = fd.sig.as_ref().expect("static method carries Signature");
        assert_eq!(
            sig.param_tys, expected_fmt_inst,
            "Signature::param_tys mismatch on {name}"
        );
        let param_val_tys: Vec<Ty> = fd
            .params
            .iter()
            .map(|&v| seq.values[v.index()].ty.clone())
            .collect();
        assert_eq!(
            param_val_tys, sig.param_tys,
            "1-to-1 fd.params vs sig.param_tys mismatch on {name}"
        );
    }

    let (_, ext_fd) = find_func(&seq, "Lcom/example/ExtSink;", "accept");
    let ext_sig = ext_fd
        .sig
        .as_ref()
        .expect("external method carries Signature");
    assert_eq!(
        ext_sig.param_tys,
        vec![
            Ty::Static(StaticTy::Reference(ext_cid)),
            Ty::Static(StaticTy::I32),
            Ty::Static(StaticTy::Reference(str_cid)),
            Ty::Static(StaticTy::U1),
        ]
    );
    let ext_val_tys: Vec<Ty> = ext_fd
        .params
        .iter()
        .map(|&v| seq.values[v.index()].ty.clone())
        .collect();
    assert_eq!(ext_val_tys, ext_sig.param_tys);

    let (_, static_fd) = find_func(&seq, "Lcom/example/Formatter;", "staticHelper");
    let static_sig = static_fd
        .sig
        .as_ref()
        .expect("static method carries Signature");
    assert_eq!(
        static_sig.param_tys,
        vec![
            Ty::Static(StaticTy::I32),
            Ty::Static(StaticTy::Reference(str_cid)),
            Ty::Static(StaticTy::U1),
        ]
    );
    let static_val_tys: Vec<Ty> = static_fd
        .params
        .iter()
        .map(|&v| seq.values[v.index()].ty.clone())
        .collect();
    assert_eq!(static_val_tys, static_sig.param_tys);
}

#[test]
fn forensic_external_methods_without_proto_preserve_range_and_bounded_slot_args() {
    let mut b = StaticAbcBuilder::new();
    let glob = b.add_class("LETSGLOBAL;", AccessFlags::PUBLIC);
    let p_void = b.add_proto(StaticType::Void, &[]);
    let m_seed = b.add_method(
        glob,
        "seed",
        p_void,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
    );
    b.method_set_body(m_seed, 0, 0, &[S::ReturnVoid]).unwrap();

    let mut decoded = decode(&b.finalize().unwrap()).unwrap();
    let glob_sid = decoded.strings.get_or_intern("LETSGLOBAL;");
    let ext_cls_sid = decoded.strings.get_or_intern("Lcom/forensic/NoProtoSdk;");
    let ext_static_sid = decoded.strings.get_or_intern("staticRangeFn");
    let ext_virt_sid = decoded.strings.get_or_intern("virtRangeFn");
    let ext_ctor_sid = decoded.strings.get_or_intern("<ctor>");
    let ext_ets_sid = decoded.strings.get_or_intern("etsNameRangeFn");
    let ext_zero_sid = decoded.strings.get_or_intern("zeroFrameFn");
    let caller_range_sid = decoded.strings.get_or_intern("callerRange");
    let caller_zero_sid = decoded.strings.get_or_intern("callerZeroFrame");

    let mut ents_range = StaticMethodEntities::new();
    ents_range.insert(
        (StaticEntityKind::MethodId, 10),
        StaticEntityRef::ExternalMethod {
            class: ext_cls_sid,
            name: ext_static_sid,
            source_offset: 0xA000,
        },
    );
    ents_range.insert(
        (StaticEntityKind::MethodId, 11),
        StaticEntityRef::ExternalMethod {
            class: ext_cls_sid,
            name: ext_virt_sid,
            source_offset: 0xA010,
        },
    );
    ents_range.insert(
        (StaticEntityKind::MethodId, 12),
        StaticEntityRef::ExternalMethod {
            class: ext_cls_sid,
            name: ext_ctor_sid,
            source_offset: 0xA020,
        },
    );
    ents_range.insert(
        (StaticEntityKind::MethodId, 13),
        StaticEntityRef::ExternalMethod {
            class: ext_cls_sid,
            name: ext_ets_sid,
            source_offset: 0xA030,
        },
    );

    // Frame has `num_vregs = 4, num_args = 0` (`v0..v3`, `frame_limit = 4`):
    // - `InitobjRange(12, Reg(2))` -> `NewObject` (`this`) + `[v2, v3]` (`3` total args)
    // - `CallRange(10, Reg(1))` -> `[v1, v2, v3]` (`3` range args)
    // - `CallVirtRange(11, Reg(0))` -> `receiver = v0`, `args = [v1, v2, v3]` (`3` explicit args)
    // - `EtsCallNameRange(13, Reg(1))` -> `receiver = v1`, `args = [v2, v3]` (`2` explicit args)
    // - `CallAccShort(10, Reg(1), Imm(1))` -> `[v1, acc]` (`2` args)
    decoded
        .classes
        .get_mut(&glob_sid)
        .unwrap()
        .methods
        .push(Method {
            name: caller_range_sid,
            offset: 0,
            access_flags: AccessFlags::PUBLIC | AccessFlags::STATIC,
            function_kind: erek_abc::FunctionKind::None,
            source_lang: AbcSourceLang::ArkTs,
            is_external: false,
            return_type: Some(Type::Void),
            arg_types: Vec::new(),
            body: Some(static_body(
                4,
                0,
                vec![
                    S::Movi(Reg(1), Imm(11)),
                    S::Movi(Reg(2), Imm(22)),
                    S::Movi(Reg(3), Imm(33)),
                    S::InitobjRange(EntityId(12), Reg(2)),
                    S::StaObj(Reg(0)),
                    S::CallRange(EntityId(10), Reg(1)),
                    S::CallVirtRange(EntityId(11), Reg(0)),
                    S::EtsCallNameRange(EntityId(13), Reg(0)),
                    S::Ldai(Imm(99)),
                    S::CallAccShort(EntityId(10), Reg(1), Imm(1)),
                    S::ReturnVoid,
                ],
                ents_range,
                Vec::new(),
            )),
            annotations: Default::default(),
            param_annotations: Default::default(),
            debug: None,
        });

    // Also test a `0`-register frame (`num_vregs = 0, num_args = 0`) calling forensic
    // stubs with zero-filled `Reg(0)` padding (`CallShort` & `InitobjShort` & `InitobjRange`).
    let mut ents_zero = StaticMethodEntities::new();
    ents_zero.insert(
        (StaticEntityKind::MethodId, 20),
        StaticEntityRef::ExternalMethod {
            class: ext_cls_sid,
            name: ext_zero_sid,
            source_offset: 0xA040,
        },
    );
    ents_zero.insert(
        (StaticEntityKind::MethodId, 21),
        StaticEntityRef::ExternalMethod {
            class: ext_cls_sid,
            name: ext_ctor_sid,
            source_offset: 0xA020,
        },
    );
    decoded
        .classes
        .get_mut(&glob_sid)
        .unwrap()
        .methods
        .push(Method {
            name: caller_zero_sid,
            offset: 0,
            access_flags: AccessFlags::PUBLIC | AccessFlags::STATIC,
            function_kind: erek_abc::FunctionKind::None,
            source_lang: AbcSourceLang::ArkTs,
            is_external: false,
            return_type: Some(Type::Void),
            arg_types: Vec::new(),
            body: Some(static_body(
                0,
                0,
                vec![
                    S::CallShort(EntityId(20), Reg(0), Reg(0)),
                    S::InitobjShort(EntityId(21), Reg(0), Reg(0)),
                    S::InitobjRange(EntityId(21), Reg(0)),
                    S::ReturnVoid,
                ],
                ents_zero,
                Vec::new(),
            )),
            annotations: Default::default(),
            param_annotations: Default::default(),
            debug: None,
        });

    let ir = lift_static_file(&decoded).unwrap();
    let report = verify_module(&ir);
    assert!(report.is_ok(), "verify errors: {:?}", report.errors);

    let (_, range_fd) = find_func(&ir, "LETSGLOBAL;", "callerRange");
    let ops: Vec<&Op> = range_fd
        .blocks
        .iter()
        .flat_map(|&bb| &ir.blocks[bb.index()].insts)
        .map(|&iid| &ir.insts[iid.index()].op)
        .collect();

    // 1. `InitobjRange(12, Reg(2))` -> `CallStatic` on `<ctor>` has `[obj, v2, v3]` (`len == 3`).
    let ctor_fid = find_func(&ir, "Lcom/forensic/NoProtoSdk;", "<ctor>").0;
    let static_fid = find_func(&ir, "Lcom/forensic/NoProtoSdk;", "staticRangeFn").0;
    let virt_fid = find_func(&ir, "Lcom/forensic/NoProtoSdk;", "virtRangeFn").0;

    let ctor_call = ops
        .iter()
        .find_map(|op| match op {
            Op::CallStatic { callee, args } if *callee == ctor_fid => Some(args),
            _ => None,
        })
        .expect("forensic InitobjRange CallStatic");
    assert_eq!(ctor_call.len(), 3, "InitobjRange must pass [this, v2, v3]");

    // 2. `CallRange(10, Reg(1))` -> `CallStatic` on `staticRangeFn` has `[v1, v2, v3]` (`len == 3`),
    //    and `CallAccShort(10, Reg(1), Imm(1))` has `[v1, acc]` (`len == 2`).
    let static_calls: Vec<&[erek_ir::ValueId]> = ops
        .iter()
        .filter_map(|op| match op {
            Op::CallStatic { callee, args } if *callee == static_fid => Some(args.as_ref()),
            _ => None,
        })
        .collect();
    assert_eq!(static_calls.len(), 2);
    assert_eq!(
        static_calls[0].len(),
        3,
        "CallRange must pass [v1, v2, v3] instead of slicing to 0"
    );
    assert_eq!(static_calls[1].len(), 2);

    // 3. `CallVirtRange(11, Reg(0))` -> `CallVirt` has `receiver = v0` and `args = [v1, v2, v3]` (`len == 3`).
    let virt_args = ops
        .iter()
        .find_map(|op| match op {
            Op::CallVirt { callee, args, .. } if *callee == virt_fid => Some(args),
            _ => None,
        })
        .expect("forensic CallVirtRange");
    assert_eq!(
        virt_args.len(),
        3,
        "CallVirtRange must pass [v1, v2, v3] after receiver v0"
    );

    // 4. `EtsCallNameRange(13, Reg(0))` -> `EtsCallByName` has `args = [v1, v2, v3]` (`len == 3`).
    let ets_args = ops
        .iter()
        .find_map(|op| match op {
            Op::EtsCallByName { args, .. } => Some(args),
            _ => None,
        })
        .expect("forensic EtsCallNameRange");
    assert_eq!(ets_args.len(), 3);

    // 5. Malformed out-of-range non-zero register on forensic `CallShort` returns `InvalidRegister`.
    let mut bad_decoded = decoded.clone();
    let mut bad_ents = StaticMethodEntities::new();
    bad_ents.insert(
        (StaticEntityKind::MethodId, 30),
        StaticEntityRef::ExternalMethod {
            class: ext_cls_sid,
            name: ext_static_sid,
            source_offset: 0xA000,
        },
    );
    let bad_fn_sid = bad_decoded.strings.get_or_intern("badForensicSlot");
    bad_decoded
        .classes
        .get_mut(&glob_sid)
        .unwrap()
        .methods
        .push(Method {
            name: bad_fn_sid,
            offset: 0,
            access_flags: AccessFlags::PUBLIC | AccessFlags::STATIC,
            function_kind: erek_abc::FunctionKind::None,
            source_lang: AbcSourceLang::ArkTs,
            is_external: false,
            return_type: Some(Type::Void),
            arg_types: Vec::new(),
            body: Some(static_body(
                2,
                0,
                vec![
                    S::Movi(Reg(0), Imm(1)),
                    S::CallShort(EntityId(30), Reg(0), Reg(9)),
                    S::ReturnVoid,
                ],
                bad_ents,
                Vec::new(),
            )),
            annotations: Default::default(),
            param_annotations: Default::default(),
            debug: None,
        });
    assert!(matches!(
        lift_static_file(&bad_decoded),
        Err(LiftError::InvalidRegister {
            reg: 9,
            frame_limit: 2
        })
    ));
}

#[test]
fn malformed_literal_arrays_return_identical_lift_errors_under_sequential_and_parallel() {
    // Build a static container exceeding `PARALLEL_MIN_METHODS` (`>= 32`) and
    // `PARALLEL_MIN_BYTECODES` (`>= 1,024`) so `LiftOptions { parallel: true, .. }`
    // exercises Rayon parallel lifting directly alongside `parallel: false`.
    let build_parallel_scale_file = |bad_lit_arrays: Vec<LiteralArray>| -> File {
        let mut b = StaticAbcBuilder::new();
        let glob = b.add_class("LETSGLOBAL;", AccessFlags::PUBLIC);
        let p_i32 = b.add_proto(StaticType::I32, &[StaticType::I32]);

        for mi in 0..36u32 {
            let m = b.add_method(
                glob,
                &format!("worker_{mi}"),
                p_i32,
                AccessFlags::PUBLIC | AccessFlags::STATIC,
            );
            let mut body_insns = Vec::with_capacity(34);
            body_insns.push(S::Mov(Reg(0), Reg(1)));
            for _ in 0..15 {
                body_insns.push(S::Inci(Reg(0), Imm(1)));
                body_insns.push(S::Lda(Reg(0)));
            }
            body_insns.push(S::Lda(Reg(0)));
            body_insns.push(S::Return);
            b.method_set_body(m, 1, 1, &body_insns).unwrap();
        }

        let mut file = decode(&b.finalize().unwrap()).unwrap();
        file.literal_arrays = bad_lit_arrays;

        // Inject `LdaConst(Reg(0), EntityId(0))` into method #19 so a worker in the
        // middle of the parallel schedule hits the malformed literal array.
        let glob_sid = file.strings.get_or_intern("LETSGLOBAL;");
        let mut ents = StaticMethodEntities::new();
        ents.insert(
            (StaticEntityKind::LiteralarrayId, 0),
            StaticEntityRef::LiteralArray(LiteralArrayIdx(0)),
        );
        let mut bad_insns = vec![S::LdaConst(Reg(0), EntityId(0))];
        for _ in 0..30 {
            bad_insns.push(S::Nop);
        }
        bad_insns.push(S::Lda(Reg(1)));
        bad_insns.push(S::Return);
        file.classes.get_mut(&glob_sid).unwrap().methods[19].body =
            Some(static_body(1, 1, bad_insns, ents, Vec::new()));
        file
    };

    let cases: Vec<Vec<LiteralArray>> = vec![
        Vec::new(),
        vec![LiteralArray {
            source_offset: None,
            values: vec![LiteralValue::LiteralArray(LiteralArrayIdx(42))],
        }],
        vec![LiteralArray {
            source_offset: None,
            values: vec![LiteralValue::LiteralArray(LiteralArrayIdx(0))],
        }],
        vec![
            LiteralArray {
                source_offset: None,
                values: vec![LiteralValue::LiteralArray(LiteralArrayIdx(1))],
            },
            LiteralArray {
                source_offset: None,
                values: vec![LiteralValue::LiteralBufferIndex(LiteralArrayIdx(0))],
            },
        ],
        vec![LiteralArray {
            source_offset: None,
            values: vec![LiteralValue::String(erek_abc::StringId::new(99_999))],
        }],
        vec![LiteralArray {
            source_offset: None,
            values: vec![LiteralValue::Method(erek_abc::MethodIdx(999))],
        }],
    ];

    for bad_lits in cases {
        let file = build_parallel_scale_file(bad_lits);
        let seq_err = lift_static_file_with_options(
            &file,
            &LiftOptions {
                retain_tail_capacity: false,
                parallel: false,
                ..LiftOptions::default()
            },
        )
        .expect_err("sequential lift must reject malformed literal array");
        let par_err = lift_static_file_with_options(
            &file,
            &LiftOptions {
                retain_tail_capacity: false,
                parallel: true,
                ..LiftOptions::default()
            },
        )
        .expect_err("parallel lift must reject malformed literal array");
        assert_eq!(
            std::mem::discriminant(&seq_err),
            std::mem::discriminant(&par_err),
            "seq={seq_err:?} vs par={par_err:?}"
        );
        assert_eq!(seq_err.to_string(), par_err.to_string());
    }
}

#[test]
fn fast_and_critical_native_without_acc_native_lift_as_bodyless_native_and_reject_bodies() {
    let mut b = StaticAbcBuilder::new();
    let glob = b.add_class("LETSGLOBAL;", AccessFlags::PUBLIC);
    let p_i32 = b.add_proto(StaticType::I32, &[StaticType::I32]);

    // Bodyless `@ani.unsafe.Quick` (`FAST_NATIVE`) & `@ani.unsafe.Direct` (`CRITICAL_NATIVE`)
    // declarations without `AccessFlags::NATIVE` (`0x0100`).
    let _m_fast = b.add_method(
        glob,
        "quickAdd",
        p_i32,
        AccessFlags::PUBLIC | AccessFlags::STATIC | AccessFlags::FAST_NATIVE,
    );
    let _m_crit = b.add_method(
        glob,
        "directAdd",
        p_i32,
        AccessFlags::PUBLIC | AccessFlags::STATIC | AccessFlags::CRITICAL_NATIVE,
    );

    let decoded = decode(&b.finalize().unwrap()).unwrap();
    let ir = lift_static_file(&decoded).expect("bodyless FAST_NATIVE / CRITICAL_NATIVE lift");
    let report = verify_module(&ir);
    assert!(report.is_ok(), "verify errors: {:?}", report.errors);

    for name in ["quickAdd", "directAdd"] {
        let (_, fd) = find_func(&ir, "LETSGLOBAL;", name);
        assert!(fd.modifiers.contains(Modifiers::NATIVE));
        assert!(fd.is_bodyless());
        assert!(fd.blocks.is_empty());
        assert_eq!(fd.params.len(), 1);
    }

    // Attaching a bytecode body to a `FAST_NATIVE` (no `AccessFlags::NATIVE`) method
    // must be rejected with `LiftError::BodylessMethodHasBody`.
    let mut bad_fast = decoded.clone();
    let glob_sid = bad_fast.strings.get_or_intern("LETSGLOBAL;");
    bad_fast.classes.get_mut(&glob_sid).unwrap().methods[0].body = Some(static_body(
        0,
        1,
        vec![S::Lda(Reg(0)), S::Return],
        StaticMethodEntities::new(),
        Vec::new(),
    ));
    assert!(matches!(
        lift_static_file(&bad_fast),
        Err(LiftError::BodylessMethodHasBody)
    ));
}

#[test]
fn try_boundary_splits_isolate_surrounding_verifier_throwing_non_ir_ops() {
    let mut b = StaticAbcBuilder::with_version(Version::new(0, 1, 0, 7));
    let str_cls = b.add_external_class("Lstd/core/String;");
    let err_cls = b.add_external_class("Lstd/core/Error;");
    let glob = b.add_class("Lcom/example/ETSGLOBAL;", AccessFlags::PUBLIC);

    let p_step = b.add_proto(StaticType::Reference(str_cls), &[StaticType::I32]);
    let p_risky = b.add_proto(
        StaticType::Reference(str_cls),
        &[StaticType::Reference(str_cls)],
    );
    let m_risky = b.add_external_method(
        glob,
        "risky",
        p_risky,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
    );
    let m_step = b.add_method(
        glob,
        "decodeStep",
        p_step,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
    );

    let s_begin = b.intern_string("begin");
    let s_after = b.intern_string("after");

    // `pc 0..2` (`LdaStr("begin"); StaObj(v0)`) precedes `try_start = 2`, and
    // `pc 7..9` (`LdaStr("after"); ReturnObj`) follows `try_end = 7` via fallthrough.
    // Neither `LdaStr` must be absorbed into `try_regions[0].protected`.
    b.method_set_body(
        m_step,
        2, // v0, v1; a0 = v2
        1,
        &[
            S::LdaStr(s_begin.entity_id()), // pc 0 (outside try)
            S::StaObj(Reg(0)),              // pc 1 (outside try)
            S::Lda(Reg(2)),                 // pc 2 (try_start)
            S::Jgez(Label(6)),              // pc 3
            S::CallShort(m_risky.entity_id(), Reg(0), Reg(0)), // pc 4
            S::StaObj(Reg(0)),              // pc 5
            S::CallShort(m_risky.entity_id(), Reg(0), Reg(0)), // pc 6 (last in try)
            S::LdaStr(s_after.entity_id()), // pc 7 (try_end, outside try)
            S::ReturnObj,                   // pc 8
            S::StaObj(Reg(1)),              // pc 9 (handler)
            S::LdaObj(Reg(0)),              // pc 10
            S::ReturnObj,                   // pc 11
        ],
    )
    .unwrap();
    b.method_add_try_block(
        m_step,
        StaticTryDef {
            start_insn: 2,
            end_insn: 7,
            catches: vec![StaticCatchDef {
                type_class: Some(err_cls),
                handler_insn: 9,
                end_insn: 9,
            }],
        },
    );

    let decoded = decode(&b.finalize().unwrap()).unwrap();
    let ir = lift_static_file(&decoded).expect("lift try boundary with surrounding LdaStr");
    let report = verify_module(&ir);
    assert!(report.is_ok(), "verify errors: {:?}", report.errors);

    let (_, fd) = find_func(&ir, "Lcom/example/ETSGLOBAL;", "decodeStep");
    assert_eq!(fd.try_regions.len(), 1);
    let protected = &fd.try_regions[0].protected;
    assert!(!protected.is_empty());

    for &prot_bb in protected {
        for &iid in &ir.blocks[prot_bb.index()].insts {
            if let Op::LoadConst(cid) = ir.insts[iid.index()].op
                && let Some(erek_ir::ConstView::String(sym)) = ir.consts.get(cid)
            {
                let text = ir.sym.resolve(sym);
                assert!(
                    text != Some("begin") && text != Some("after"),
                    "outside-try string literal {text:?} must not be absorbed into TryRegion::protected"
                );
            }
        }
    }
}

#[test]
fn static_class_type_signed_unsigned_arrays_unions_primitive_reflect_and_roles_roundtrip() {
    use erek_abc::encode;
    use erek_abc_ir::{
        LowerOptions, lift_lossless, lower_lossless, lower_module, rewrite_file,
        rewrite_file_owned, rewrite_lossless,
    };
    use erek_ir::module::{
        StaticCallableRole, StaticClassType, StaticFnThrowKind, StaticNominalRole,
    };
    use erek_ir::ty::{ArrayDimInfo, ArrayVariance, StaticTypeIndex};

    let mut b = StaticAbcBuilder::with_version(Version::new(0, 1, 0, 7));

    // 1. Stdlib & escompat nominal classes
    let obj_cls = b.add_external_class("Lstd/core/Object;");
    let _null_cls = b.add_external_class("Lstd/core/Null;");
    let _bool_box = b.add_external_class("Lstd/core/Boolean;");
    let _byte_box = b.add_external_class("Lstd/core/Byte;");
    let _ubyte_box = b.add_external_class("Lstd/core/UByte;");
    let _short_box = b.add_external_class("Lstd/core/Short;");
    let _char_box = b.add_external_class("Lstd/core/Char;");
    let _ushort_box = b.add_external_class("Lstd/core/UShort;");
    let _int_box = b.add_external_class("Lstd/core/Int;");
    let _uint_box = b.add_external_class("Lstd/core/UInt;");
    let _long_box = b.add_external_class("Lstd/core/Long;");
    let _ulong_box = b.add_external_class("Lstd/core/ULong;");
    let _float_box = b.add_external_class("Lstd/core/Float;");
    let _double_box = b.add_external_class("Lstd/core/Double;");
    let str_cls = b.add_external_class("Lstd/core/String;");
    let _bigint_std = b.add_external_class("Lstd/core/BigInt;");
    let _bigint_esc = b.add_external_class("Lescompat/BigInt;");
    let _promise_cls = b.add_external_class("Lstd/core/Promise;");
    let _arr_std = b.add_external_class("Lstd/core/Array;");
    let _arr_esc = b.add_external_class("Lescompat/Array;");
    let _ro_arr_std = b.add_external_class("Lstd/core/ReadonlyArray;");
    let _ro_arr_esc = b.add_external_class("Lescompat/ReadonlyArray;");
    let _base_enum = b.add_external_class("Lstd/core/BaseEnum;");
    let _fn_root = b.add_external_class("Lstd/core/Function;");
    let fn1_cls = b.add_external_class("Lstd/core/Function1;");
    let _fn0_cls = b.add_external_class("Lstd/core/Function0;");
    let fn16_cls = b.add_external_class("Lstd/core/Function16;");
    let fnn_cls = b.add_external_class("Lstd/core/FunctionN;");
    let _tfnn_cls = b.add_external_class("Lstd/core/ThrowingFunctionN;");
    let _rfnn_cls = b.add_external_class("Lstd/core/RethrowingFunctionN;");
    let _tfn3_cls = b.add_external_class("Lstd/core/ThrowingFunction3;");
    let _rfn16_cls = b.add_external_class("Lstd/core/RethrowingFunction16;");
    let _fnr2_cls = b.add_external_class("Lstd/core/FunctionR2;");
    let _tfnr0_cls = b.add_external_class("Lstd/core/ThrowingFunctionR0;");
    let _rfnr16_cls = b.add_external_class("Lstd/core/RethrowingFunctionR16;");
    let _fn17_regular = b.add_external_class("Lstd/core/Function17;");
    let _lam_obj = b.add_external_class("Lstd/core/LambdaObject;");
    let _lam_val = b.add_external_class("Lstd/core/LambdaValue;");
    let _lam_n = b.add_external_class("Lstd/core/LambdaN;");
    let lam1_cls = b.add_external_class("Lstd/core/Lambda1;");
    let _lam16_cls = b.add_external_class("Lstd/core/Lambda16;");
    let _lamr0_cls = b.add_external_class("Lstd/core/LambdaR0;");
    let _lamr16_cls = b.add_external_class("Lstd/core/LambdaR16;");
    let _ext_partial_obj = b.add_external_class("Lstd/core/%%partial-Object;");
    let _ext_lambda_not_carrier = b.add_external_class("Lpkg/%%lambda-ext_only;");

    // 2. All signed/unsigned fixed-array descriptors + 2D + array-of-union + nested union
    let arr_z = b.add_region_only_external_class("[Z");
    let arr_b = b.add_region_only_external_class("[B");
    let arr_h = b.add_region_only_external_class("[H");
    let arr_s = b.add_region_only_external_class("[S");
    let arr_c = b.add_region_only_external_class("[C");
    let arr_i = b.add_region_only_external_class("[I");
    // `[U`, `Lpkg/A;`, and `Lpkg/B;` are intentionally omitted here so union component synthesis registers them (#146).
    let arr_j = b.add_region_only_external_class("[J");
    let arr_q = b.add_region_only_external_class("[Q");
    let arr_f = b.add_region_only_external_class("[F");
    let arr_d = b.add_region_only_external_class("[D");
    let arr_a = b.add_region_only_external_class("[A");
    let arr_2d_q = b.add_region_only_external_class("[[Q");
    let nested_union = b.add_region_only_external_class("{ULpkg/A;[U{ULpkg/A;Lpkg/B;}}");
    let wrapped_union = b.add_region_only_external_class("L{UIULpkg/A;};");
    let arr_of_union = b.add_region_only_external_class("[{ULpkg/OnlyInArrUnion;[H}");

    // 3. Synthetic & annotated carrier classes
    let ann_ark_iol = b.add_external_class("Larkruntime/annotation/InterfaceObjectLiteral;");
    let ann_std_iol = b.add_external_class("Lstd/annotations/InterfaceObjectLiteral;");
    let ark_iol_ref = b.add_annotation(ann_ark_iol, Vec::new());
    let std_iol_ref = b.add_annotation(ann_std_iol, Vec::new());

    let obj_lit_ark = b.add_class("Lpkg/User$ObjectLiteral;", AccessFlags::PUBLIC);
    b.class_set_super(obj_lit_ark, obj_cls);
    b.class_add_annotation(obj_lit_ark, ark_iol_ref);

    let obj_lit_std = b.add_class("Lpkg/Cfg$ObjectLiteral;", AccessFlags::PUBLIC);
    b.class_set_super(obj_lit_std, obj_cls);
    b.class_add_runtime_annotation(obj_lit_std, std_iol_ref);

    let partial_cls = b.add_class(
        "Lpkg/%%partial-User;",
        AccessFlags::PUBLIC | AccessFlags::SYNTHETIC,
    );
    b.class_set_super(partial_cls, obj_cls);

    let lambda_carrier_1 = b.add_class(
        "Lpkg/%%lambda-lambda_invoke-0;",
        AccessFlags::PUBLIC | AccessFlags::FINAL | AccessFlags::SYNTHETIC,
    );
    b.class_set_super(lambda_carrier_1, lam1_cls);
    b.class_add_interface(lambda_carrier_1, fn1_cls);

    let lambda_carrier_2 = b.add_class(
        "Lpkg/ETSGLOBAL$Lambda$1;",
        AccessFlags::PUBLIC | AccessFlags::FINAL | AccessFlags::SYNTHETIC,
    );
    b.class_set_super(lambda_carrier_2, obj_cls);

    // User nominal class implementing `Function16` + `FunctionN` (inherits callable carrier capability!)
    let custom_fn_impl = b.add_class("Lpkg/CustomFnImpl;", AccessFlags::PUBLIC);
    b.class_set_super(custom_fn_impl, obj_cls);
    b.class_add_interface(custom_fn_impl, fn16_cls);
    b.class_add_interface(custom_fn_impl, fnn_cls);

    // Plain user class (extends `Object` only; any `invoke*` method must stay `Regular`!)
    let plain_user_cls = b.add_class("Lpkg/PlainUser;", AccessFlags::PUBLIC);
    b.class_set_super(plain_user_cls, obj_cls);

    let regular_cls = b.add_class("Lpkg/Widget;", AccessFlags::PUBLIC);
    b.class_set_super(regular_cls, obj_cls);

    let glob_cls = b.add_class("Lpkg/ETSGLOBAL;", AccessFlags::PUBLIC);
    b.add_exported_class(glob_cls);

    // Reference the arrays & unions via fields so they survive encoding & round-trip.
    for (fname, fcls) in [
        ("fz", arr_z),
        ("fb", arr_b),
        ("fh", arr_h),
        ("fs", arr_s),
        ("fc", arr_c),
        ("fi", arr_i),
        ("fj", arr_j),
        ("fq", arr_q),
        ("ff", arr_f),
        ("fd", arr_d),
        ("fa", arr_a),
        ("f2q", arr_2d_q),
        ("fu", nested_union),
        ("fwu", wrapped_union),
        ("fau", arr_of_union),
    ] {
        let _ = b.add_field(
            regular_cls,
            fname,
            StaticType::Reference(fcls),
            AccessFlags::PUBLIC,
            None,
        );
    }

    // 4. Methods exercising every `StaticCallableRole` + `LdaType` primitive reflection
    let p_void = b.add_proto(StaticType::Void, &[]);
    let p_i32 = b.add_proto(StaticType::I32, &[]);
    let p_set_i32 = b.add_proto(StaticType::Void, &[StaticType::I32]);
    let p_ext_get = b.add_proto(StaticType::I32, &[StaticType::Reference(regular_cls)]);
    let p_ext_set = b.add_proto(
        StaticType::Void,
        &[StaticType::Reference(regular_cls), StaticType::I32],
    );
    let p_inv1 = b.add_proto(
        StaticType::Reference(obj_cls),
        &[StaticType::Reference(obj_cls)],
    );
    let p_inv0 = b.add_proto(StaticType::Reference(obj_cls), &[]);
    let args_16 = vec![StaticType::Reference(obj_cls); 16];
    let p_inv16 = b.add_proto(StaticType::Reference(obj_cls), &args_16);
    let p_invn = b.add_proto(
        StaticType::Reference(obj_cls),
        &[StaticType::Reference(arr_a)],
    );
    let p_invr2 = b.add_proto(
        StaticType::Reference(obj_cls),
        &[
            StaticType::Reference(obj_cls),
            StaticType::Reference(obj_cls),
            StaticType::Reference(arr_a),
        ],
    );
    let p_str = b.add_proto(StaticType::Reference(str_cls), &[]);

    let m_ctor = b.add_method(
        regular_cls,
        "<ctor>",
        p_void,
        AccessFlags::PUBLIC | AccessFlags::CONSTRUCTOR,
    );
    b.method_set_body(m_ctor, 0, 1, &[S::ReturnVoid]).unwrap();

    // Instance getter & setter (`FunctionKind::Getter` / `Setter` + `AccessorGetter` / `Setter`)
    let m_inst_get = b.add_method(regular_cls, "%%get-count", p_i32, AccessFlags::PUBLIC);
    b.method_set_body(m_inst_get, 0, 1, &[S::Ldai(Imm(1)), S::Return])
        .unwrap();
    let m_inst_set = b.add_method(regular_cls, "%%set-count", p_set_i32, AccessFlags::PUBLIC);
    b.method_set_body(m_inst_set, 0, 2, &[S::ReturnVoid])
        .unwrap();

    // Static / extension getter & setter (`FunctionKind::Function` preserved, `static_role` marks accessor!)
    let m_stat_get = b.add_method(
        glob_cls,
        "%%get-extCount",
        p_ext_get,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
    );
    b.method_set_body(m_stat_get, 0, 1, &[S::Ldai(Imm(2)), S::Return])
        .unwrap();
    let m_stat_set = b.add_method(
        glob_cls,
        "%%set-extCount",
        p_ext_set,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
    );
    b.method_set_body(m_stat_set, 0, 2, &[S::ReturnVoid])
        .unwrap();

    // Bare prefixes must stay `StaticCallableRole::Regular`.
    for bare in [
        "%%get-",
        "%%set-",
        "%%async-",
        "lambda_invoke",
        "lambda$invoke$",
    ] {
        let mb = b.add_method(
            glob_cls,
            bare,
            p_void,
            AccessFlags::PUBLIC | AccessFlags::STATIC,
        );
        b.method_set_body(mb, 0, 0, &[S::ReturnVoid]).unwrap();
    }

    // Async lowered body (`StaticCallableRole::AsyncImpl`)
    let m_async_impl = b.add_method(
        glob_cls,
        "%%async-loadTitle",
        p_str,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
    );
    b.method_set_body(m_async_impl, 0, 0, &[S::LdaNull, S::ReturnObj])
        .unwrap();

    // Closure invoke methods (`invoke0..16`, `invokeR0..16`, `invokeN`, `$_invoke`
    // strictly on non-`STATIC` callable carriers with matching explicit arity!)
    let m_inv1 = b.add_method(lambda_carrier_1, "invoke1", p_inv1, AccessFlags::PUBLIC);
    b.method_set_body(m_inv1, 0, 2, &[S::LdaObj(Reg(1)), S::ReturnObj])
        .unwrap();
    let m_inv0 = b.add_method(lambda_carrier_2, "invoke0", p_inv0, AccessFlags::PUBLIC);
    b.method_set_body(m_inv0, 0, 1, &[S::LdaNull, S::ReturnObj])
        .unwrap();
    let m_inv16 = b.add_method(custom_fn_impl, "invoke16", p_inv16, AccessFlags::PUBLIC);
    b.method_set_body(m_inv16, 0, 17, &[S::LdaObj(Reg(16)), S::ReturnObj])
        .unwrap();
    let m_invn = b.add_method(custom_fn_impl, "invokeN", p_invn, AccessFlags::PUBLIC);
    b.method_set_body(m_invn, 0, 2, &[S::LdaObj(Reg(1)), S::ReturnObj])
        .unwrap();
    let m_dollar_inv = b.add_method(custom_fn_impl, "$_invoke", p_inv1, AccessFlags::PUBLIC);
    b.method_set_body(m_dollar_inv, 0, 2, &[S::LdaObj(Reg(1)), S::ReturnObj])
        .unwrap();
    let m_invr2 = b.add_method(lambda_carrier_2, "invokeR2", p_invr2, AccessFlags::PUBLIC);
    b.method_set_body(m_invr2, 0, 4, &[S::LdaObj(Reg(1)), S::ReturnObj])
        .unwrap();

    // Mismatched arity or non-carrier `invoke*` methods MUST stay `StaticCallableRole::Regular` (#146):
    let m_inv16_bad_arity = b.add_method(lambda_carrier_2, "invoke16", p_inv0, AccessFlags::PUBLIC);
    b.method_set_body(m_inv16_bad_arity, 0, 1, &[S::LdaNull, S::ReturnObj])
        .unwrap();
    let m_invn_bad_arity = b.add_method(lambda_carrier_2, "invokeN", p_inv0, AccessFlags::PUBLIC);
    b.method_set_body(m_invn_bad_arity, 0, 1, &[S::LdaNull, S::ReturnObj])
        .unwrap();
    let m_inv17_reg = b.add_method(lambda_carrier_2, "invoke17", p_inv0, AccessFlags::PUBLIC);
    b.method_set_body(m_inv17_reg, 0, 1, &[S::LdaNull, S::ReturnObj])
        .unwrap();
    let m_plain_inv2 = b.add_method(plain_user_cls, "invoke2", p_inv0, AccessFlags::PUBLIC);
    b.method_set_body(m_plain_inv2, 0, 1, &[S::LdaNull, S::ReturnObj])
        .unwrap();
    let m_plain_inv1 = b.add_method(plain_user_cls, "invoke1", p_inv1, AccessFlags::PUBLIC);
    b.method_set_body(m_plain_inv1, 0, 2, &[S::LdaObj(Reg(1)), S::ReturnObj])
        .unwrap();
    let m_static_inv0_reg = b.add_method(
        glob_cls,
        "invoke0",
        p_inv0,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
    );
    b.method_set_body(m_static_inv0_reg, 0, 0, &[S::LdaNull, S::ReturnObj])
        .unwrap();

    // Lifted lambda bodies (`lambda_invoke-*`, dash-less `lambda_invoke*`, and `lambda$invoke$*`)
    let m_lam_body_new = b.add_method(
        glob_cls,
        "lambda_invoke-0",
        p_inv1,
        AccessFlags::PRIVATE | AccessFlags::STATIC | AccessFlags::SYNTHETIC,
    );
    b.method_set_body(m_lam_body_new, 0, 1, &[S::LdaObj(Reg(0)), S::ReturnObj])
        .unwrap();
    let m_lam_body_dashless = b.add_method(
        glob_cls,
        "lambda_invoke0",
        p_inv1,
        AccessFlags::PRIVATE | AccessFlags::STATIC | AccessFlags::SYNTHETIC,
    );
    b.method_set_body(
        m_lam_body_dashless,
        0,
        1,
        &[S::LdaObj(Reg(0)), S::ReturnObj],
    )
    .unwrap();
    let m_lam_body_old = b.add_method(
        glob_cls,
        "lambda$invoke$1",
        p_inv0,
        AccessFlags::PRIVATE | AccessFlags::STATIC | AccessFlags::SYNTHETIC,
    );
    b.method_set_body(m_lam_body_old, 0, 0, &[S::LdaNull, S::ReturnObj])
        .unwrap();

    // `lda.type` primitive reflection across all non-void scalar primitives + `any`
    let m_reflect = b.add_method(
        glob_cls,
        "probeReflect",
        p_i32,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
    );
    b.method_set_body(
        m_reflect,
        1,
        0,
        &[
            S::LdaType(StaticType::Bool.entity_id().unwrap()),
            S::StaObj(Reg(0)),
            S::LdaType(StaticType::I8.entity_id().unwrap()),
            S::StaObj(Reg(0)),
            S::LdaType(StaticType::U8.entity_id().unwrap()),
            S::StaObj(Reg(0)),
            S::LdaType(StaticType::I16.entity_id().unwrap()),
            S::StaObj(Reg(0)),
            S::LdaType(StaticType::U16.entity_id().unwrap()),
            S::StaObj(Reg(0)),
            S::LdaType(StaticType::I32.entity_id().unwrap()),
            S::StaObj(Reg(0)),
            S::LdaType(StaticType::U32.entity_id().unwrap()),
            S::StaObj(Reg(0)),
            S::LdaType(StaticType::I64.entity_id().unwrap()),
            S::StaObj(Reg(0)),
            S::LdaType(StaticType::U64.entity_id().unwrap()),
            S::StaObj(Reg(0)),
            S::LdaType(StaticType::F32.entity_id().unwrap()),
            S::StaObj(Reg(0)),
            S::LdaType(StaticType::F64.entity_id().unwrap()),
            S::StaObj(Reg(0)),
            S::LdaType(StaticType::Tagged.entity_id().unwrap()),
            S::StaObj(Reg(0)),
            S::Ldai(Imm(42)),
            S::Return,
        ],
    )
    .unwrap();

    // Pad past `PARALLEL_MIN_METHODS` (`32`) and `PARALLEL_MIN_BYTECODES` (`512`) so
    // `LiftOptions { parallel: true, .. }` genuinely runs Rayon parallel lifting!
    for idx in 0..32u32 {
        let m_pad = b.add_method(
            glob_cls,
            &format!("work_{idx}"),
            p_i32,
            AccessFlags::PUBLIC | AccessFlags::STATIC,
        );
        let mut insns = Vec::with_capacity(20);
        insns.push(S::Ldai(Imm(idx as i64)));
        for step in 0..8 {
            insns.push(S::Sta(Reg(0)));
            insns.push(S::Addi(Imm(step)));
        }
        insns.push(S::Return);
        b.method_set_body(m_pad, 1, 0, &insns).unwrap();
    }

    let wire_bytes = b.finalize().expect("finalize static abc");
    let decoded = decode(&wire_bytes).expect("decode static abc");

    let ir_seq = lift_static_file_with_options(
        &decoded,
        &LiftOptions {
            parallel: false,
            ..LiftOptions::default()
        },
    )
    .expect("sequential lift");
    let ir_par = lift_static_file_with_options(
        &decoded,
        &LiftOptions {
            parallel: true,
            ..LiftOptions::default()
        },
    )
    .expect("parallel lift");
    modules_structurally_eq(&ir_seq, &ir_par).expect("parallel == sequential structural parity");

    let report = verify_module(&ir_seq);
    assert!(report.is_ok(), "verify_module errors: {:?}", report.errors);

    // Verify all signed/unsigned FixedArray descriptors
    for (desc, expected_elem) in [
        ("[Z", Ty::Static(StaticTy::U1)),
        ("[B", Ty::Static(StaticTy::I8)),
        ("[H", Ty::Static(StaticTy::U8)),
        ("[S", Ty::Static(StaticTy::I16)),
        ("[C", Ty::Static(StaticTy::U16)),
        ("[I", Ty::Static(StaticTy::I32)),
        ("[U", Ty::Static(StaticTy::U32)),
        ("[J", Ty::Static(StaticTy::I64)),
        ("[Q", Ty::Static(StaticTy::U64)),
        ("[F", Ty::Static(StaticTy::F32)),
        ("[D", Ty::Static(StaticTy::F64)),
        ("[A", Ty::Any),
    ] {
        let cid = find_class_id(&ir_seq, desc);
        assert_eq!(
            ir_seq.classes[cid.index()].static_type,
            StaticClassType::FixedArray {
                elem: expected_elem
            },
            "FixedArray mismatch on {desc}"
        );
    }

    // 2D `[[Q` points to `[Q`
    let cid_arr_q = find_class_id(&ir_seq, "[Q");
    let cid_arr_2d_q = find_class_id(&ir_seq, "[[Q");
    assert_eq!(
        ir_seq.classes[cid_arr_2d_q.index()].static_type,
        StaticClassType::FixedArray {
            elem: Ty::Static(StaticTy::Reference(cid_arr_q)),
        }
    );

    // Nested union `{ULpkg/A;[U{ULpkg/A;Lpkg/B;}}` registered leaf `Lpkg/A;`, `[U`,
    // `Lpkg/B;`, flattened + deduplicated its arms, and synthesized ZERO intermediate
    // `{ULpkg/A;Lpkg/B;}` wrapper stub (#146)!
    let cid_a = find_class_id(&ir_seq, "Lpkg/A;");
    let cid_arr_u = find_class_id(&ir_seq, "[U");
    let cid_b = find_class_id(&ir_seq, "Lpkg/B;");
    let cid_nested_u = find_class_id(&ir_seq, "{ULpkg/A;[U{ULpkg/A;Lpkg/B;}}");
    assert!(ir_seq.classes[cid_a.index()].is_external());
    assert!(ir_seq.classes[cid_arr_u.index()].is_external());
    assert!(ir_seq.classes[cid_b.index()].is_external());
    assert!(
        ir_seq
            .classes
            .iter()
            .all(|c| ir_seq.sym.resolve(c.descriptor) != Some("{ULpkg/A;Lpkg/B;}")),
        "inline nested union wrapper inside an outer union must not synthesize an intermediate stub"
    );
    assert_eq!(
        ir_seq.classes[cid_nested_u.index()].static_type,
        StaticClassType::Union {
            members: Box::new([
                Ty::Static(StaticTy::Reference(cid_a)),
                Ty::Static(StaticTy::Reference(cid_arr_u)),
                Ty::Static(StaticTy::Reference(cid_b)),
            ]),
        }
    );

    // `L{UIULpkg/A;};` preserves signed `I32` AND unsigned `U32` as distinct arms!
    let cid_wrapped_u = find_class_id(&ir_seq, "L{UIULpkg/A;};");
    assert_eq!(
        ir_seq.classes[cid_wrapped_u.index()].static_type,
        StaticClassType::Union {
            members: Box::new([
                Ty::Static(StaticTy::I32),
                Ty::Static(StaticTy::U32),
                Ty::Static(StaticTy::Reference(cid_a)),
            ]),
        }
    );

    // `[{ULpkg/OnlyInArrUnion;[H}` registered its direct union element `{ULpkg/OnlyInArrUnion;[H}`,
    // plus leaf members `Lpkg/OnlyInArrUnion;` and `[H`!
    let cid_only_arr_u = find_class_id(&ir_seq, "Lpkg/OnlyInArrUnion;");
    let cid_arr_h = find_class_id(&ir_seq, "[H");
    let cid_inner_arr_u = find_class_id(&ir_seq, "{ULpkg/OnlyInArrUnion;[H}");
    let cid_arr_of_u = find_class_id(&ir_seq, "[{ULpkg/OnlyInArrUnion;[H}");
    assert_eq!(
        ir_seq.classes[cid_arr_of_u.index()].static_type,
        StaticClassType::FixedArray {
            elem: Ty::Static(StaticTy::Reference(cid_inner_arr_u)),
        }
    );
    assert_eq!(
        ir_seq.classes[cid_inner_arr_u.index()].static_type,
        StaticClassType::Union {
            members: Box::new([
                Ty::Static(StaticTy::Reference(cid_only_arr_u)),
                Ty::Static(StaticTy::Reference(cid_arr_h)),
            ]),
        }
    );

    // Verify `PrimitiveReflect` pseudo-classes
    for (desc, expected_ty) in [
        ("u1", Ty::Static(StaticTy::U1)),
        ("i8", Ty::Static(StaticTy::I8)),
        ("u8", Ty::Static(StaticTy::U8)),
        ("i16", Ty::Static(StaticTy::I16)),
        ("u16", Ty::Static(StaticTy::U16)),
        ("i32", Ty::Static(StaticTy::I32)),
        ("u32", Ty::Static(StaticTy::U32)),
        ("i64", Ty::Static(StaticTy::I64)),
        ("u64", Ty::Static(StaticTy::U64)),
        ("f32", Ty::Static(StaticTy::F32)),
        ("f64", Ty::Static(StaticTy::F64)),
        ("any", Ty::Any),
    ] {
        let cid = find_class_id(&ir_seq, desc);
        assert_eq!(
            ir_seq.classes[cid.index()].static_type,
            StaticClassType::PrimitiveReflect(expected_ty),
            "PrimitiveReflect mismatch on {desc}"
        );
    }

    // Verify stdlib and synthetic carrier `StaticNominalRole`s
    for (desc, expected_role) in [
        ("Lstd/core/Object;", StaticNominalRole::ObjectRoot),
        ("Lstd/core/Null;", StaticNominalRole::NullType),
        (
            "Lstd/core/Boolean;",
            StaticNominalRole::BoxedPrimitive(StaticTy::U1),
        ),
        (
            "Lstd/core/Byte;",
            StaticNominalRole::BoxedPrimitive(StaticTy::I8),
        ),
        (
            "Lstd/core/UByte;",
            StaticNominalRole::BoxedPrimitive(StaticTy::U8),
        ),
        (
            "Lstd/core/Short;",
            StaticNominalRole::BoxedPrimitive(StaticTy::I16),
        ),
        (
            "Lstd/core/Char;",
            StaticNominalRole::BoxedPrimitive(StaticTy::U16),
        ),
        (
            "Lstd/core/UShort;",
            StaticNominalRole::BoxedPrimitive(StaticTy::U16),
        ),
        (
            "Lstd/core/Int;",
            StaticNominalRole::BoxedPrimitive(StaticTy::I32),
        ),
        (
            "Lstd/core/UInt;",
            StaticNominalRole::BoxedPrimitive(StaticTy::U32),
        ),
        (
            "Lstd/core/Long;",
            StaticNominalRole::BoxedPrimitive(StaticTy::I64),
        ),
        (
            "Lstd/core/ULong;",
            StaticNominalRole::BoxedPrimitive(StaticTy::U64),
        ),
        (
            "Lstd/core/Float;",
            StaticNominalRole::BoxedPrimitive(StaticTy::F32),
        ),
        (
            "Lstd/core/Double;",
            StaticNominalRole::BoxedPrimitive(StaticTy::F64),
        ),
        ("Lstd/core/String;", StaticNominalRole::StringType),
        ("Lstd/core/BigInt;", StaticNominalRole::BigIntType),
        ("Lescompat/BigInt;", StaticNominalRole::BigIntType),
        ("Lstd/core/Promise;", StaticNominalRole::Promise),
        (
            "Lstd/core/Array;",
            StaticNominalRole::ResizableArray { readonly: false },
        ),
        (
            "Lescompat/Array;",
            StaticNominalRole::ResizableArray { readonly: false },
        ),
        (
            "Lstd/core/ReadonlyArray;",
            StaticNominalRole::ResizableArray { readonly: true },
        ),
        (
            "Lescompat/ReadonlyArray;",
            StaticNominalRole::ResizableArray { readonly: true },
        ),
        ("Lstd/core/BaseEnum;", StaticNominalRole::BaseEnum),
        (
            "Lstd/core/Function;",
            StaticNominalRole::FunctionalInterface {
                fixed_arity: None,
                has_rest: false,
                throwing: StaticFnThrowKind::NonThrowing,
            },
        ),
        (
            "Lstd/core/FunctionN;",
            StaticNominalRole::FunctionalInterface {
                fixed_arity: None,
                has_rest: true,
                throwing: StaticFnThrowKind::NonThrowing,
            },
        ),
        (
            "Lstd/core/ThrowingFunctionN;",
            StaticNominalRole::FunctionalInterface {
                fixed_arity: None,
                has_rest: true,
                throwing: StaticFnThrowKind::Throwing,
            },
        ),
        (
            "Lstd/core/RethrowingFunctionN;",
            StaticNominalRole::FunctionalInterface {
                fixed_arity: None,
                has_rest: true,
                throwing: StaticFnThrowKind::Rethrowing,
            },
        ),
        (
            "Lstd/core/Function0;",
            StaticNominalRole::FunctionalInterface {
                fixed_arity: Some(0),
                has_rest: false,
                throwing: StaticFnThrowKind::NonThrowing,
            },
        ),
        (
            "Lstd/core/Function1;",
            StaticNominalRole::FunctionalInterface {
                fixed_arity: Some(1),
                has_rest: false,
                throwing: StaticFnThrowKind::NonThrowing,
            },
        ),
        (
            "Lstd/core/Function16;",
            StaticNominalRole::FunctionalInterface {
                fixed_arity: Some(16),
                has_rest: false,
                throwing: StaticFnThrowKind::NonThrowing,
            },
        ),
        (
            "Lstd/core/ThrowingFunction3;",
            StaticNominalRole::FunctionalInterface {
                fixed_arity: Some(3),
                has_rest: false,
                throwing: StaticFnThrowKind::Throwing,
            },
        ),
        (
            "Lstd/core/RethrowingFunction16;",
            StaticNominalRole::FunctionalInterface {
                fixed_arity: Some(16),
                has_rest: false,
                throwing: StaticFnThrowKind::Rethrowing,
            },
        ),
        (
            "Lstd/core/FunctionR2;",
            StaticNominalRole::FunctionalInterface {
                fixed_arity: Some(2),
                has_rest: true,
                throwing: StaticFnThrowKind::NonThrowing,
            },
        ),
        (
            "Lstd/core/ThrowingFunctionR0;",
            StaticNominalRole::FunctionalInterface {
                fixed_arity: Some(0),
                has_rest: true,
                throwing: StaticFnThrowKind::Throwing,
            },
        ),
        (
            "Lstd/core/RethrowingFunctionR16;",
            StaticNominalRole::FunctionalInterface {
                fixed_arity: Some(16),
                has_rest: true,
                throwing: StaticFnThrowKind::Rethrowing,
            },
        ),
        ("Lstd/core/Function17;", StaticNominalRole::Regular),
        (
            "Lstd/core/LambdaObject;",
            StaticNominalRole::LambdaBase {
                fixed_arity: None,
                has_rest: false,
            },
        ),
        (
            "Lstd/core/LambdaValue;",
            StaticNominalRole::LambdaBase {
                fixed_arity: None,
                has_rest: false,
            },
        ),
        (
            "Lstd/core/LambdaN;",
            StaticNominalRole::LambdaBase {
                fixed_arity: None,
                has_rest: true,
            },
        ),
        (
            "Lstd/core/Lambda1;",
            StaticNominalRole::LambdaBase {
                fixed_arity: Some(1),
                has_rest: false,
            },
        ),
        (
            "Lstd/core/Lambda16;",
            StaticNominalRole::LambdaBase {
                fixed_arity: Some(16),
                has_rest: false,
            },
        ),
        (
            "Lstd/core/LambdaR0;",
            StaticNominalRole::LambdaBase {
                fixed_arity: Some(0),
                has_rest: true,
            },
        ),
        (
            "Lstd/core/LambdaR16;",
            StaticNominalRole::LambdaBase {
                fixed_arity: Some(16),
                has_rest: true,
            },
        ),
        (
            "Lpkg/User$ObjectLiteral;",
            StaticNominalRole::InterfaceObjectLiteral,
        ),
        (
            "Lpkg/Cfg$ObjectLiteral;",
            StaticNominalRole::InterfaceObjectLiteral,
        ),
        ("Lpkg/%%partial-User;", StaticNominalRole::PartialWrapper),
        (
            "Lstd/core/%%partial-Object;",
            StaticNominalRole::PartialWrapper,
        ),
        (
            "Lpkg/%%lambda-lambda_invoke-0;",
            StaticNominalRole::LambdaCarrier,
        ),
        ("Lpkg/ETSGLOBAL$Lambda$1;", StaticNominalRole::LambdaCarrier),
        ("Lpkg/%%lambda-ext_only;", StaticNominalRole::Regular),
        ("Lpkg/CustomFnImpl;", StaticNominalRole::Regular),
        ("Lpkg/PlainUser;", StaticNominalRole::Regular),
        ("Lpkg/Widget;", StaticNominalRole::Regular),
        ("Lpkg/ETSGLOBAL;", StaticNominalRole::Regular),
    ] {
        let cid = find_class_id(&ir_seq, desc);
        assert_eq!(
            ir_seq.classes[cid.index()].static_type,
            StaticClassType::Nominal(expected_role),
            "Nominal role mismatch on {desc}"
        );
    }

    // Verify `StaticTypeIndex` consumes lifted `StaticClassType` directly:
    let ty_idx = StaticTypeIndex::build(&ir_seq);
    assert_eq!(
        ty_idx.fixed_array_dims(cid_arr_2d_q),
        Some(ArrayDimInfo {
            dimensions: 2,
            leaf_elem: Ty::Static(StaticTy::U64),
        })
    );
    for (lhs_desc, rhs_desc) in [("[B", "[H"), ("[S", "[C"), ("[I", "[U"), ("[J", "[Q")] {
        let lhs = find_class_id(&ir_seq, lhs_desc);
        let rhs = find_class_id(&ir_seq, rhs_desc);
        assert!(!ty_idx.is_class_subtype(lhs, rhs, ArrayVariance::Invariant));
        assert!(!ty_idx.is_class_subtype(lhs, rhs, ArrayVariance::Covariant));
        assert!(!ty_idx.is_class_subtype(rhs, lhs, ArrayVariance::Covariant));
    }

    // Verify `FunctionData::static_role` & preserved `FunctionKind`
    let (_, fd_ctor) = find_func(&ir_seq, "Lpkg/Widget;", "<ctor>");
    assert_eq!(fd_ctor.kind, FunctionKind::Constructor);
    assert_eq!(fd_ctor.static_role, StaticCallableRole::Regular);

    let (_, fd_iget) = find_func(&ir_seq, "Lpkg/Widget;", "%%get-count");
    assert_eq!(fd_iget.kind, FunctionKind::Getter);
    assert_eq!(fd_iget.static_role, StaticCallableRole::AccessorGetter);

    let (_, fd_iset) = find_func(&ir_seq, "Lpkg/Widget;", "%%set-count");
    assert_eq!(fd_iset.kind, FunctionKind::Setter);
    assert_eq!(fd_iset.static_role, StaticCallableRole::AccessorSetter);

    let (_, fd_sget) = find_func(&ir_seq, "Lpkg/ETSGLOBAL;", "%%get-extCount");
    assert_eq!(fd_sget.kind, FunctionKind::Function);
    assert_eq!(fd_sget.static_role, StaticCallableRole::AccessorGetter);

    let (_, fd_sset) = find_func(&ir_seq, "Lpkg/ETSGLOBAL;", "%%set-extCount");
    assert_eq!(fd_sset.kind, FunctionKind::Function);
    assert_eq!(fd_sset.static_role, StaticCallableRole::AccessorSetter);

    for bare in [
        "%%get-",
        "%%set-",
        "%%async-",
        "lambda_invoke",
        "lambda$invoke$",
    ] {
        let (_, fd_bare) = find_func(&ir_seq, "Lpkg/ETSGLOBAL;", bare);
        assert_eq!(fd_bare.static_role, StaticCallableRole::Regular);
    }

    let (_, fd_async) = find_func(&ir_seq, "Lpkg/ETSGLOBAL;", "%%async-loadTitle");
    assert_eq!(fd_async.static_role, StaticCallableRole::AsyncImpl);

    let (_, fd_inv1) = find_func(&ir_seq, "Lpkg/%%lambda-lambda_invoke-0;", "invoke1");
    assert_eq!(
        fd_inv1.static_role,
        StaticCallableRole::ClosureInvoke {
            fixed_arity: Some(1),
            has_rest: false,
        }
    );
    let (_, fd_inv0) = find_func(&ir_seq, "Lpkg/ETSGLOBAL$Lambda$1;", "invoke0");
    assert_eq!(
        fd_inv0.static_role,
        StaticCallableRole::ClosureInvoke {
            fixed_arity: Some(0),
            has_rest: false,
        }
    );
    let (_, fd_inv16) = find_func(&ir_seq, "Lpkg/CustomFnImpl;", "invoke16");
    assert_eq!(
        fd_inv16.static_role,
        StaticCallableRole::ClosureInvoke {
            fixed_arity: Some(16),
            has_rest: false,
        }
    );
    let (_, fd_invn) = find_func(&ir_seq, "Lpkg/CustomFnImpl;", "invokeN");
    assert_eq!(
        fd_invn.static_role,
        StaticCallableRole::ClosureInvoke {
            fixed_arity: None,
            has_rest: true,
        }
    );
    let (_, fd_dollar_inv) = find_func(&ir_seq, "Lpkg/CustomFnImpl;", "$_invoke");
    assert_eq!(
        fd_dollar_inv.static_role,
        StaticCallableRole::ClosureInvoke {
            fixed_arity: None,
            has_rest: false,
        }
    );
    let (_, fd_invr2) = find_func(&ir_seq, "Lpkg/ETSGLOBAL$Lambda$1;", "invokeR2");
    assert_eq!(
        fd_invr2.static_role,
        StaticCallableRole::ClosureInvoke {
            fixed_arity: Some(2),
            has_rest: true,
        }
    );
    let (_, fd_inv16_bad) = find_func(&ir_seq, "Lpkg/ETSGLOBAL$Lambda$1;", "invoke16");
    assert_eq!(fd_inv16_bad.static_role, StaticCallableRole::Regular);
    let (_, fd_invn_bad) = find_func(&ir_seq, "Lpkg/ETSGLOBAL$Lambda$1;", "invokeN");
    assert_eq!(fd_invn_bad.static_role, StaticCallableRole::Regular);
    let (_, fd_inv17) = find_func(&ir_seq, "Lpkg/ETSGLOBAL$Lambda$1;", "invoke17");
    assert_eq!(fd_inv17.static_role, StaticCallableRole::Regular);
    let (_, fd_plain_inv2) = find_func(&ir_seq, "Lpkg/PlainUser;", "invoke2");
    assert_eq!(fd_plain_inv2.static_role, StaticCallableRole::Regular);
    let (_, fd_plain_inv1) = find_func(&ir_seq, "Lpkg/PlainUser;", "invoke1");
    assert_eq!(fd_plain_inv1.static_role, StaticCallableRole::Regular);
    let (_, fd_sinv0) = find_func(&ir_seq, "Lpkg/ETSGLOBAL;", "invoke0");
    assert_eq!(fd_sinv0.static_role, StaticCallableRole::Regular);

    let (_, fd_lam_new) = find_func(&ir_seq, "Lpkg/ETSGLOBAL;", "lambda_invoke-0");
    assert_eq!(fd_lam_new.static_role, StaticCallableRole::LambdaBody);
    let (_, fd_lam_dashless) = find_func(&ir_seq, "Lpkg/ETSGLOBAL;", "lambda_invoke0");
    assert_eq!(fd_lam_dashless.static_role, StaticCallableRole::LambdaBody);
    let (_, fd_lam_old) = find_func(&ir_seq, "Lpkg/ETSGLOBAL;", "lambda$invoke$1");
    assert_eq!(fd_lam_old.static_role, StaticCallableRole::LambdaBody);

    // 5. Round-trip through ALL five static lower/rewrite entrypoints and confirm
    //    newly registered union-component stubs (`Lpkg/A;`, `[U`, `Lpkg/B;`,
    //    `Lpkg/OnlyInArrUnion;`, `i32`, `u32`, ...) are NEVER materialized
    //    as defined (`!is_external`) classes!
    let ll = lift_lossless(
        &decoded,
        &LiftOptions {
            parallel: true,
            ..LiftOptions::default()
        },
    )
    .expect("lift_lossless");
    modules_structurally_eq(&ir_seq, &ll.module).expect("lift_lossless module == lift_static_file");

    let lowered_variants = [
        (
            "rewrite_file_owned",
            rewrite_file_owned(&ir_seq, decoded.clone(), LowerOptions::default())
                .expect("rewrite_file_owned"),
        ),
        (
            "rewrite_file",
            rewrite_file(&ir_seq, &decoded, LowerOptions::default()).expect("rewrite_file"),
        ),
        (
            "rewrite_lossless",
            rewrite_lossless(&ll, &decoded, LowerOptions::default()).expect("rewrite_lossless"),
        ),
        (
            "lower_lossless",
            lower_lossless(&ll, Version::new(0, 1, 0, 7), LowerOptions::default())
                .expect("lower_lossless"),
        ),
        (
            "lower_module",
            lower_module(&ir_seq, Version::new(0, 1, 0, 7)).expect("lower_module"),
        ),
    ];

    for (label, out_file) in lowered_variants {
        for stub_desc in [
            "Lpkg/A;",
            "Lpkg/B;",
            "[U",
            "{ULpkg/OnlyInArrUnion;[H}",
            "Lpkg/OnlyInArrUnion;",
            "i32",
            "u32",
            "any",
        ] {
            if let Some(sid) = out_file.strings.get(stub_desc)
                && let Some(cls) = out_file.classes.get(&sid)
            {
                assert!(
                    cls.is_external,
                    "{label}: union/primitive stub {stub_desc} must never materialize as a defined class"
                );
            }
        }
        if label != "lower_module" {
            // Rewrite and lossless lower must not even add unreferenced union component stubs to `file.classes`.
            for unref_stub in ["Lpkg/A;", "Lpkg/B;", "[U", "{ULpkg/OnlyInArrUnion;[H}"] {
                if let Some(sid) = out_file.strings.get(unref_stub) {
                    assert!(
                        !out_file.classes.contains_key(&sid),
                        "{label}: unreferenced union component stub {unref_stub} must not be added to file.classes"
                    );
                }
            }
        }
        let reencoded = encode(&out_file).unwrap_or_else(|e| panic!("{label} encode failed: {e}"));
        let redecoded = decode(&reencoded).unwrap_or_else(|e| panic!("{label} decode failed: {e}"));
        let relifted =
            lift_static_file(&redecoded).unwrap_or_else(|e| panic!("{label} relift failed: {e}"));
        let rep = verify_module(&relifted);
        assert!(
            rep.is_ok(),
            "{label} relifted verify errors: {:?}",
            rep.errors
        );
        assert_eq!(
            relifted.classes[find_class_id(&relifted, "{ULpkg/A;[U{ULpkg/A;Lpkg/B;}}").index()]
                .static_type,
            StaticClassType::Union {
                members: Box::new([
                    Ty::Static(StaticTy::Reference(find_class_id(&relifted, "Lpkg/A;"))),
                    Ty::Static(StaticTy::Reference(find_class_id(&relifted, "[U"))),
                    Ty::Static(StaticTy::Reference(find_class_id(&relifted, "Lpkg/B;"))),
                ]),
            },
            "{label} preserved flattened union StaticClassType across binary round-trip"
        );
    }
}

#[test]
fn malformed_and_deep_600_nested_descriptors_tolerate_adversarial_inputs_on_256k_stack() {
    use erek_ir::module::{StaticClassType, StaticNominalRole};
    use erek_ir::ty::{MAX_STATIC_DESCRIPTOR_NESTING, StaticTypeIndex};

    let handle = std::thread::Builder::new()
        .name("static-desc-256k".into())
        .stack_size(256 * 1024)
        .spawn(|| {
            let mut b = StaticAbcBuilder::with_version(Version::new(0, 1, 0, 7));
            let glob = b.add_class("Lpkg/ETSGLOBAL;", AccessFlags::PUBLIC);

            // Adversarial malformed array / union descriptors must never panic or fail
            // `lift_static_file`, degrading cleanly to `Nominal(Regular)` with 0 verify errors.
            let malformed = [
                "[",
                "[[",
                "[V",
                "[Lunterminated",
                "[Lpkg/A B;",
                "{U",
                "{U}",
                "{U,}",
                "{U I}",
                "{ULpkg/Good; I}",
                "{ULpkg/Good;, I}",
                "{ULpkg/Good;",
                "{ULpkg/Good;Lbad}",
                "L{ULpkg/Good;}",
                "{U[V}",
                "{U/%%partial-bad",
            ];
            let mut malformed_cids = Vec::with_capacity(malformed.len());
            for desc in malformed {
                malformed_cids.push(b.add_region_only_external_class(desc));
            }

            // 1. Valid `MAX_STATIC_DESCRIPTOR_NESTING` (`256`: 127 outer `[` + 128 `{U` + 1 inner `[U`)
            //    descriptor: must lift cleanly and synthesize ZERO intermediate nested `{U...}` stubs
            //    inside its 128-deep union leaf (only the 1 direct array-element union + leaf stubs)!
            let half = MAX_STATIC_DESCRIPTOR_NESTING / 2;
            let mut valid_256_desc = String::with_capacity(1024);
            for _ in 0..(half - 1) {
                valid_256_desc.push('[');
            }
            let mut valid_256_union_leaf = String::with_capacity(768);
            for _ in 0..half {
                valid_256_union_leaf.push_str("{U");
            }
            valid_256_union_leaf.push_str("Lpkg/Valid256Leaf;[U");
            for _ in 0..half {
                valid_256_union_leaf.push('}');
            }
            valid_256_desc.push_str(&valid_256_union_leaf);
            let valid_256_cls = b.add_region_only_external_class(&valid_256_desc);

            // 2. Hostile `257`-deep (`128` `[` + `128` `{U` + `[Q`), `600`-deep, and `2,000`-deep
            //    descriptors exceeding `MAX_STATIC_DESCRIPTOR_NESTING` (`256`): must bail out in
            //    `O(|bytes|)` with ZERO synthesized component stubs and degrade to `Nominal(Regular)`!
            let mut over_257_desc = String::with_capacity(1024);
            for _ in 0..half {
                over_257_desc.push('[');
            }
            for _ in 0..half {
                over_257_desc.push_str("{U");
            }
            over_257_desc.push_str("Lpkg/Over257Leaf;[Q");
            for _ in 0..half {
                over_257_desc.push('}');
            }
            let over_257_cls = b.add_region_only_external_class(&over_257_desc);

            let mut deep_600_desc = String::with_capacity(2048);
            for _ in 0..300 {
                deep_600_desc.push('[');
            }
            for _ in 0..300 {
                deep_600_desc.push_str("{U");
            }
            deep_600_desc.push_str("Lpkg/Deep600Leaf;[Q");
            for _ in 0..300 {
                deep_600_desc.push('}');
            }
            let deep_600_cls = b.add_region_only_external_class(&deep_600_desc);

            let mut deep_2000_union = String::with_capacity(6100);
            for _ in 0..2000 {
                deep_2000_union.push_str("{U");
            }
            deep_2000_union.push_str("Lpkg/Deep2000Leaf;I");
            for _ in 0..2000 {
                deep_2000_union.push('}');
            }
            let deep_2000_cls = b.add_region_only_external_class(&deep_2000_union);

            for (i, &mc) in malformed_cids.iter().enumerate() {
                let _ = b.add_field(
                    glob,
                    &format!("bad_{i}"),
                    StaticType::Reference(mc),
                    AccessFlags::PUBLIC | AccessFlags::STATIC,
                    None,
                );
            }
            for (fname, cls_ref) in [
                ("valid_256", valid_256_cls),
                ("over_257", over_257_cls),
                ("deep_600", deep_600_cls),
                ("deep_2000", deep_2000_cls),
            ] {
                let _ = b.add_field(
                    glob,
                    fname,
                    StaticType::Reference(cls_ref),
                    AccessFlags::PUBLIC | AccessFlags::STATIC,
                    None,
                );
            }

            let p_void = b.add_proto(StaticType::Void, &[]);
            let m = b.add_method(
                glob,
                "main",
                p_void,
                AccessFlags::PUBLIC | AccessFlags::STATIC,
            );
            b.method_set_body(m, 0, 0, &[S::ReturnVoid]).unwrap();

            let decoded = decode(&b.finalize().unwrap()).unwrap();
            let ir = lift_static_file(&decoded).expect("lift adversarial + deep descriptors");
            let rep = verify_module(&ir);
            assert!(rep.is_ok(), "verify_module errors: {:?}", rep.errors);

            for desc in malformed {
                let cid = find_class_id(&ir, desc);
                assert_eq!(
                    ir.classes[cid.index()].static_type,
                    StaticClassType::Nominal(StaticNominalRole::Regular),
                    "malformed descriptor {desc:?} must fall back to Nominal(Regular)"
                );
            }
            assert!(
                ir.classes
                    .iter()
                    .all(|c| ir.sym.resolve(c.descriptor) != Some("Lpkg/A B;")),
                "malformed whitespace-bearing array descriptor must not synthesize Lpkg/A B; stub"
            );

            // Hostile >256-deep descriptors degraded cleanly with zero synthesized stubs!
            for (over_desc, leaf_desc) in [
                (over_257_desc.as_str(), "Lpkg/Over257Leaf;"),
                (deep_600_desc.as_str(), "Lpkg/Deep600Leaf;"),
                (deep_2000_union.as_str(), "Lpkg/Deep2000Leaf;"),
            ] {
                let cid = find_class_id(&ir, over_desc);
                assert_eq!(
                    ir.classes[cid.index()].static_type,
                    StaticClassType::Nominal(StaticNominalRole::Regular)
                );
                assert!(
                    ir.classes
                        .iter()
                        .all(|c| ir.sym.resolve(c.descriptor) != Some(leaf_desc)),
                    "over-limit descriptor must synthesize zero leaf stubs ({leaf_desc})"
                );
            }

            // Valid 256-deep descriptor lifted cleanly and created ONLY 1 union stub (the direct
            // array element `valid_256_union_leaf`), zero intermediate `{U...}` wrappers!
            let valid_leaf_cid = find_class_id(&ir, "Lpkg/Valid256Leaf;");
            let u_arr_cid = find_class_id(&ir, "[U");
            let direct_union_cid = find_class_id(&ir, &valid_256_union_leaf);
            assert_eq!(
                ir.classes[direct_union_cid.index()].static_type,
                StaticClassType::Union {
                    members: Box::new([
                        Ty::Static(StaticTy::Reference(valid_leaf_cid)),
                        Ty::Static(StaticTy::Reference(u_arr_cid)),
                    ]),
                }
            );
            let union_class_count = ir
                .classes
                .iter()
                .filter(|c| matches!(c.static_type, StaticClassType::Union { .. }))
                .count();
            assert_eq!(
                union_class_count, 1,
                "128-nested union must not synthesize intermediate Union class stubs"
            );
            let valid_256_cid = find_class_id(&ir, &valid_256_desc);
            assert!(matches!(
                ir.classes[valid_256_cid.index()].static_type,
                StaticClassType::FixedArray { .. }
            ));

            // Every lifted `ClassData::static_type` must match `StaticTypeIndex::build(&ir).class_type(cid)` (#146).
            let ty_idx = StaticTypeIndex::build(&ir);
            for ci in 0..ir.classes.len() {
                let cid = erek_ir::ClassId::new(ci as u32);
                assert_eq!(
                    ty_idx.class_type(cid),
                    Some(&ir.classes[ci].static_type),
                    "StaticTypeIndex::class_type mismatch at class {ci} ({:?})",
                    ir.sym.resolve(ir.classes[ci].descriptor)
                );
            }
        })
        .expect("spawn 256k thread");
    handle
        .join()
        .expect("256k thread completed without overflow");
}

#[test]
fn rootless_callable_carriers_tight_lambda_body_prefixes_and_descriptor_grammar_parity() {
    use erek_ir::module::{StaticCallableRole, StaticClassType, StaticNominalRole};
    use erek_ir::ty::{MAX_STATIC_DESCRIPTOR_NESTING, StaticTypeIndex};

    let mut b = StaticAbcBuilder::with_version(Version::new(0, 1, 0, 7));
    let obj_cls = b.add_external_class("Lstd/core/Object;");
    let fn1_cls = b.add_external_class("Lstd/core/Function1;");
    let glob = b.add_class("Lpkg/ETSGLOBAL;", AccessFlags::PUBLIC);

    // 1. Interface extending `Lstd/core/Function1;` with `super_class: None`, plus
    //    both a class implementing `Lstd/core/Function1;` directly with `super_class: None`
    //    and a class implementing the sub-interface with `super_class: None` (#146).
    let sub_fn_iface = b.add_class(
        "Lpkg/ISubFunction1;",
        AccessFlags::PUBLIC | AccessFlags::INTERFACE | AccessFlags::ABSTRACT,
    );
    b.class_add_interface(sub_fn_iface, fn1_cls);

    let rootless_fn_cls = b.add_class("Lpkg/RootlessFnImpl;", AccessFlags::PUBLIC);
    b.class_add_interface(rootless_fn_cls, fn1_cls);

    let rootless_sub_iface_cls = b.add_class("Lpkg/RootlessSubIfaceImpl;", AccessFlags::PUBLIC);
    b.class_add_interface(rootless_sub_iface_cls, sub_fn_iface);

    let p_inv1 = b.add_proto(
        StaticType::Reference(obj_cls),
        &[StaticType::Reference(obj_cls)],
    );
    let _m_iface_inv1 = b.add_method(
        sub_fn_iface,
        "invoke1",
        p_inv1,
        AccessFlags::PUBLIC | AccessFlags::ABSTRACT,
    );
    let m_rootless_inv1 = b.add_method(rootless_fn_cls, "invoke1", p_inv1, AccessFlags::PUBLIC);
    b.method_set_body(m_rootless_inv1, 0, 2, &[S::LdaObj(Reg(1)), S::ReturnObj])
        .unwrap();
    let m_rootless_sub_inv1 = b.add_method(
        rootless_sub_iface_cls,
        "invoke1",
        p_inv1,
        AccessFlags::PUBLIC,
    );
    b.method_set_body(
        m_rootless_sub_inv1,
        0,
        2,
        &[S::LdaObj(Reg(1)), S::ReturnObj],
    )
    .unwrap();

    // 2. User `lambda_invoker` / `lambda_invoke_helper` remain `Regular`, whereas
    //    `lambda_invoke0`, `lambda_invoke-0`, `lambda_invoke$0`, and `lambda$invoke$0`
    //    classify as `LambdaBody` (#146).
    let p_void = b.add_proto(StaticType::Void, &[]);
    for regular_name in ["lambda_invoker", "lambda_invoke_helper"] {
        let m = b.add_method(
            glob,
            regular_name,
            p_void,
            AccessFlags::PUBLIC | AccessFlags::STATIC,
        );
        b.method_set_body(m, 0, 0, &[S::ReturnVoid]).unwrap();
    }
    for lambda_name in [
        "lambda_invoke0",
        "lambda_invoke-0",
        "lambda_invoke$0",
        "lambda$invoke$0",
    ] {
        let m = b.add_method(
            glob,
            lambda_name,
            p_void,
            AccessFlags::PRIVATE | AccessFlags::STATIC | AccessFlags::SYNTHETIC,
        );
        b.method_set_body(m, 0, 0, &[S::ReturnVoid]).unwrap();
    }

    // 3. Unified grammar & upward-degradation parity with `StaticTypeIndex::build`:
    //    - `{UI{U,}}` (nested empty-comma union -> `Nominal(Regular)`)
    //    - `{U[V}` AND `[{U[V}` both declared as records in the file -> both `Nominal(Regular)`
    //    - `255` leading `[` + `{UI}` (depth `256` -> `FixedArray`) vs `256` leading `[` + `{UI}` (depth `257` -> `Nominal(Regular)`)
    //    - `{U[{U...{UI}...},D}` at exact cumulative depth `256` (`Union`) vs `257` (`Nominal(Regular)`),
    //      plus `[`^252 + `{U[{U{UI}},D}` (depth `256` -> `FixedArray`) vs `[`^253 + `{U[{U{UI}},D}` (depth `257` -> `Nominal(Regular)`)
    let bad_nested_comma = b.add_region_only_external_class("{UI{U,}}");
    let bad_inner_void_arr_union = b.add_region_only_external_class("{U[V}");
    let bad_outer_void_arr_union = b.add_region_only_external_class("[{U[V}");
    let bad_ws_arr_in_union = b.add_region_only_external_class("{U[Lpkg/A B;I}");

    let arr_255_ui = format!("{}{{UI}}", "[".repeat(MAX_STATIC_DESCRIPTOR_NESTING - 1));
    let arr_256_ui = format!("{}{{UI}}", "[".repeat(MAX_STATIC_DESCRIPTOR_NESTING));
    let cls_arr_255_ui = b.add_region_only_external_class(&arr_255_ui);
    let cls_arr_256_ui = b.add_region_only_external_class(&arr_256_ui);

    // `{U[` has cumulative depth 2; wrapping `I` in `254` nested `{U...}` reaches depth `256`,
    // while `255` nested `{U...}` reaches depth `257`.
    let make_union_arr_nested_ui = |inner_union_depth: usize| -> String {
        let mut s = String::from("{U[");
        for _ in 0..inner_union_depth {
            s.push_str("{U");
        }
        s.push('I');
        for _ in 0..inner_union_depth {
            s.push('}');
        }
        s.push_str(",D}");
        s
    };
    let u_arr_nested_256 = make_union_arr_nested_ui(MAX_STATIC_DESCRIPTOR_NESTING - 2);
    let u_arr_nested_257 = make_union_arr_nested_ui(MAX_STATIC_DESCRIPTOR_NESTING - 1);
    let cls_u_arr_nested_256 = b.add_region_only_external_class(&u_arr_nested_256);
    let cls_u_arr_nested_257 = b.add_region_only_external_class(&u_arr_nested_257);

    // `{U[{U{UI}},D}` itself has depth 4, so `252` leading `[` reaches depth `256` and `253` reaches `257`.
    let arr_u_nested_256 = format!(
        "{}{{U[{{U{{UI}}}},D}}",
        "[".repeat(MAX_STATIC_DESCRIPTOR_NESTING - 4)
    );
    let arr_u_nested_257 = format!(
        "{}{{U[{{U{{UI}}}},D}}",
        "[".repeat(MAX_STATIC_DESCRIPTOR_NESTING - 3)
    );
    let cls_arr_u_nested_256 = b.add_region_only_external_class(&arr_u_nested_256);
    let cls_arr_u_nested_257 = b.add_region_only_external_class(&arr_u_nested_257);

    for (fname, fcls) in [
        ("bad_nested_comma", bad_nested_comma),
        ("bad_inner_void", bad_inner_void_arr_union),
        ("bad_outer_void", bad_outer_void_arr_union),
        ("bad_ws_arr_in_union", bad_ws_arr_in_union),
        ("arr_255_ui", cls_arr_255_ui),
        ("arr_256_ui", cls_arr_256_ui),
        ("u_arr_nested_256", cls_u_arr_nested_256),
        ("u_arr_nested_257", cls_u_arr_nested_257),
        ("arr_u_nested_256", cls_arr_u_nested_256),
        ("arr_u_nested_257", cls_arr_u_nested_257),
    ] {
        let _ = b.add_field(
            glob,
            fname,
            StaticType::Reference(fcls),
            AccessFlags::PUBLIC | AccessFlags::STATIC,
            None,
        );
    }

    let mut decoded = decode(&b.finalize().unwrap()).unwrap();

    // Also inject an adversarial `PrimitiveReflect`-degraded nominal stub `Lpkg/PrimAlias;`
    // together with `[Lpkg/PrimAlias;`, `[[Lpkg/PrimAlias;`, and `{U[Lpkg/PrimAlias;D}` as
    // pre-registered class records in `decoded.classes` to exercise upward degradation when an
    // outer composite descriptor references a pre-registered degraded `[...` record (#146).
    for extra_desc in [
        "Lpkg/PrimAlias;",
        "[Lpkg/PrimAlias;",
        "[[Lpkg/PrimAlias;",
        "{U[Lpkg/PrimAlias;D}",
    ] {
        let sid = decoded.strings.get_or_intern(extra_desc);
        decoded.classes.insert(
            sid,
            Class {
                name: sid,
                descriptor: sid,
                super_class: None,
                access_flags: AccessFlags::empty(),
                is_external: true,
                source_lang: AbcSourceLang::ArkTs,
                source_file: None,
                interfaces: Vec::new(),
                fields: Vec::new(),
                methods: Vec::new(),
                annotations: Default::default(),
            },
        );
    }
    let prim_alias_sid = decoded.strings.get("Lpkg/PrimAlias;").unwrap();
    // Also exercise lossy MUTF-8 union descriptors containing both a lone-surrogate arm
    // (`0xED 0xA0 0x80`) and lossless non-UTF-8 MUTF-8 / 6-byte CESU-8 arms (`0xC0 0x80` -> `'\0'`
    // alongside a pre-declared `"Lpkg/\0;"` class, plus 6-byte CESU-8 `0xED 0xA0 0xBD 0xED 0xB8 0x80`
    // -> `'\u{1F600}'` synthesized on demand) so component deduplication and Pass-1c
    // `classify_static_class_type` resolve normalized UTF-8 component stubs consistently (#146).
    let nul_cls_sid = decoded.strings.intern_mutf8(b"Lpkg/\xC0\x80;");
    let lossy_union_1_bytes: &[u8] = b"{ULpkg/\xC0\x80;Lpkg/\xED\xA0\x80;}";
    let lossy_union_2_bytes: &[u8] = b"{ULpkg/\xC0\x80;Lpkg/\xED\xA0\x80;I}";
    let cesu8_lossy_union_1_bytes: &[u8] = b"{ULpkg/\xED\xA0\xBD\xED\xB8\x80;Lpkg/\xED\xA0\x80;}";
    let cesu8_lossy_union_2_bytes: &[u8] =
        b"{U[Lpkg/\xED\xA0\xBD\xED\xB8\x80;Lpkg/\xC0\x80;Lpkg/\xED\xA0\x80;}";
    let lossy_union_1 = decoded.strings.intern_mutf8(lossy_union_1_bytes);
    let lossy_union_2 = decoded.strings.intern_mutf8(lossy_union_2_bytes);
    let cesu8_lossy_union_1 = decoded.strings.intern_mutf8(cesu8_lossy_union_1_bytes);
    let cesu8_lossy_union_2 = decoded.strings.intern_mutf8(cesu8_lossy_union_2_bytes);
    for sid in [
        nul_cls_sid,
        lossy_union_1,
        lossy_union_2,
        cesu8_lossy_union_1,
        cesu8_lossy_union_2,
    ] {
        decoded.classes.insert(
            sid,
            Class {
                name: sid,
                descriptor: sid,
                super_class: None,
                access_flags: AccessFlags::empty(),
                is_external: true,
                source_lang: AbcSourceLang::ArkTs,
                source_file: None,
                interfaces: Vec::new(),
                fields: Vec::new(),
                methods: Vec::new(),
                annotations: Default::default(),
            },
        );
    }
    let glob_sid = decoded.strings.get("Lpkg/ETSGLOBAL;").unwrap();
    let mut reflect_ents = StaticMethodEntities::new();
    reflect_ents.insert(
        (StaticEntityKind::TypeId, 0),
        StaticEntityRef::Type {
            ty: Type::I32,
            descriptor: prim_alias_sid,
            source_offset: None,
        },
    );
    decoded
        .classes
        .get_mut(&glob_sid)
        .unwrap()
        .methods
        .push(Method {
            offset: 0,
            name: decoded.strings.get_or_intern("loadPrimAlias"),
            access_flags: AccessFlags::PUBLIC | AccessFlags::STATIC,
            function_kind: erek_abc::FunctionKind::None,
            source_lang: AbcSourceLang::ArkTs,
            is_external: false,
            return_type: Some(Type::Void),
            arg_types: Vec::new(),
            body: Some(static_body(
                1,
                0,
                vec![S::LdaType(EntityId(0)), S::StaObj(Reg(0)), S::ReturnVoid],
                reflect_ents,
                Vec::new(),
            )),
            annotations: Default::default(),
            param_annotations: Default::default(),
            debug: None,
        });

    let ir = lift_static_file(&decoded).expect("lift static rootless carriers & descriptor parity");
    let rep = verify_module(&ir);
    assert!(rep.is_ok(), "verify_module errors: {:?}", rep.errors);

    // Check `super_class == None` and `ClosureInvoke` on all three rootless callable carriers.
    for carrier_desc in [
        "Lpkg/ISubFunction1;",
        "Lpkg/RootlessFnImpl;",
        "Lpkg/RootlessSubIfaceImpl;",
    ] {
        let cid = find_class_id(&ir, carrier_desc);
        assert_eq!(
            ir.classes[cid.index()].super_class,
            None,
            "{carrier_desc} must have super_class == None"
        );
        let (_, fd) = find_func(&ir, carrier_desc, "invoke1");
        assert_eq!(
            fd.static_role,
            StaticCallableRole::ClosureInvoke {
                fixed_arity: Some(1),
                has_rest: false,
            },
            "{carrier_desc}::invoke1 must be ClosureInvoke"
        );
    }

    // Check tightened `LambdaBody` prefix matching.
    for regular_name in ["lambda_invoker", "lambda_invoke_helper"] {
        let (_, fd) = find_func(&ir, "Lpkg/ETSGLOBAL;", regular_name);
        assert_eq!(
            fd.static_role,
            StaticCallableRole::Regular,
            "{regular_name} must remain Regular"
        );
    }
    for lambda_name in [
        "lambda_invoke0",
        "lambda_invoke-0",
        "lambda_invoke$0",
        "lambda$invoke$0",
    ] {
        let (_, fd) = find_func(&ir, "Lpkg/ETSGLOBAL;", lambda_name);
        assert_eq!(
            fd.static_role,
            StaticCallableRole::LambdaBody,
            "{lambda_name} must classify as LambdaBody"
        );
    }

    // Check exact `StaticClassType` classifications and upward degradation.
    for degraded_desc in [
        "{UI{U,}}",
        "{U[V}",
        "[{U[V}",
        "{U[Lpkg/A B;I}",
        arr_256_ui.as_str(),
        u_arr_nested_257.as_str(),
        arr_u_nested_257.as_str(),
        "[Lpkg/PrimAlias;",
        "[[Lpkg/PrimAlias;",
        "{U[Lpkg/PrimAlias;D}",
    ] {
        let cid = find_class_id(&ir, degraded_desc);
        assert_eq!(
            ir.classes[cid.index()].static_type,
            StaticClassType::Nominal(StaticNominalRole::Regular),
            "expected Nominal(Regular) on {degraded_desc}"
        );
    }
    assert!(
        ir.classes.iter().all(|c| !matches!(
            ir.sym.resolve(c.descriptor),
            Some("Lpkg/A B;" | "[Lpkg/A B;")
        )),
        "malformed whitespace-bearing union-array descriptor must synthesize zero component stubs"
    );
    let prim_alias_cid = find_class_id(&ir, "Lpkg/PrimAlias;");
    assert_eq!(
        ir.classes[prim_alias_cid.index()].static_type,
        StaticClassType::PrimitiveReflect(Ty::Static(StaticTy::I32))
    );
    assert!(matches!(
        ir.classes[find_class_id(&ir, &arr_255_ui).index()].static_type,
        StaticClassType::FixedArray { .. }
    ));
    assert!(matches!(
        ir.classes[find_class_id(&ir, &u_arr_nested_256).index()].static_type,
        StaticClassType::Union { .. }
    ));
    assert!(matches!(
        ir.classes[find_class_id(&ir, &arr_u_nested_256).index()].static_type,
        StaticClassType::FixedArray { .. }
    ));
    assert_eq!(
        ir.classes
            .iter()
            .filter(|c| ir.sym.as_str(c.descriptor) == Some("Lpkg/\0;"))
            .count(),
        1,
        "MUTF-8 C0 80 union component must reuse existing Lpkg/\\0; class without duplicating"
    );
    assert_eq!(
        ir.classes
            .iter()
            .filter(|c| ir.sym.as_str(c.descriptor) == Some("Lpkg/\u{1F600};"))
            .count(),
        1,
        "6-byte CESU-8 surrogate-pair union component must be synthesized once as normalized UTF-8"
    );
    assert_eq!(
        ir.classes
            .iter()
            .filter(|c| ir.sym.as_str(c.descriptor) == Some("[Lpkg/\u{1F600};"))
            .count(),
        1,
        "6-byte CESU-8 array component inside lossy union must be synthesized once as normalized UTF-8"
    );
    assert_eq!(
        ir.classes
            .iter()
            .filter(|c| ir.sym.raw_mutf8(c.descriptor) == Some(&b"Lpkg/\xED\xA0\x80;"[..]))
            .count(),
        1,
        "lone-surrogate union component must be synthesized once across multiple unions"
    );

    let find_raw_mutf8_class_id = |raw: &[u8]| -> erek_ir::ClassId {
        ir.classes
            .iter()
            .enumerate()
            .find_map(|(i, c)| {
                (ir.sym.raw_mutf8(c.descriptor) == Some(raw))
                    .then(|| erek_ir::ClassId::new(i as u32))
            })
            .unwrap_or_else(|| panic!("missing raw MUTF-8 class {raw:?}"))
    };
    let nul_cid = find_class_id(&ir, "Lpkg/\0;");
    let cesu8_cid = find_class_id(&ir, "Lpkg/\u{1F600};");
    let cesu8_arr_cid = find_class_id(&ir, "[Lpkg/\u{1F600};");
    let lone_surr_cid = find_raw_mutf8_class_id(b"Lpkg/\xED\xA0\x80;");
    assert_eq!(
        ir.classes[cesu8_arr_cid.index()].static_type,
        StaticClassType::FixedArray {
            elem: Ty::Static(StaticTy::Reference(cesu8_cid)),
        }
    );
    for (raw_union_bytes, expected_members) in [
        (
            lossy_union_1_bytes,
            vec![
                Ty::Static(StaticTy::Reference(nul_cid)),
                Ty::Static(StaticTy::Reference(lone_surr_cid)),
            ],
        ),
        (
            lossy_union_2_bytes,
            vec![
                Ty::Static(StaticTy::Reference(nul_cid)),
                Ty::Static(StaticTy::Reference(lone_surr_cid)),
                Ty::Static(StaticTy::I32),
            ],
        ),
        (
            cesu8_lossy_union_1_bytes,
            vec![
                Ty::Static(StaticTy::Reference(cesu8_cid)),
                Ty::Static(StaticTy::Reference(lone_surr_cid)),
            ],
        ),
        (
            cesu8_lossy_union_2_bytes,
            vec![
                Ty::Static(StaticTy::Reference(cesu8_arr_cid)),
                Ty::Static(StaticTy::Reference(nul_cid)),
                Ty::Static(StaticTy::Reference(lone_surr_cid)),
            ],
        ),
    ] {
        let union_cid = find_raw_mutf8_class_id(raw_union_bytes);
        assert_eq!(
            ir.classes[union_cid.index()].static_type,
            StaticClassType::Union {
                members: expected_members.into_boxed_slice(),
            },
            "mixed lossless-MUTF8/CESU8 + lone-surrogate union {raw_union_bytes:?} must lift to StaticClassType::Union"
        );
    }

    // Exact 1-for-1 equality with `StaticTypeIndex::build(&ir)` across all classes,
    // both directly and when `StaticTypeIndex::build` re-derives descriptor shapes from raw
    // `SymbolTable` bytes (#146).
    let types = StaticTypeIndex::build(&ir);
    let mut raw_desc_ir = ir.clone();
    for (ci, cls) in raw_desc_ir.classes.iter_mut().enumerate() {
        if ci != prim_alias_cid.index() {
            cls.static_type = StaticClassType::default();
        }
    }
    let raw_desc_types = StaticTypeIndex::build(&raw_desc_ir);
    for (ci, cls) in ir.classes.iter().enumerate() {
        let cid = erek_ir::ClassId::new(ci as u32);
        assert_eq!(
            types.class_type(cid),
            Some(&cls.static_type),
            "StaticTypeIndex::class_type mismatch at class {ci} ({:?})",
            ir.sym.resolve(cls.descriptor)
        );
        assert_eq!(
            raw_desc_types.class_type(cid),
            Some(&cls.static_type),
            "descriptor-only StaticTypeIndex::class_type mismatch at class {ci} ({:?})",
            ir.sym.resolve(cls.descriptor)
        );
    }

    // Also verify standalone malformed `"[Lpkg/A B;"` synthesizes neither `"Lpkg/A B;"` nor any
    // component stub, classifies as `Nominal(Regular)`, passes `verify_module`, and matches
    // `StaticTypeIndex::build` 1-for-1 (#146).
    let mut b_ws_arr = StaticAbcBuilder::with_version(Version::new(0, 1, 0, 7));
    let glob_ws = b_ws_arr.add_class("Lpkg/ETSGLOBAL;", AccessFlags::PUBLIC);
    let bad_ws_arr = b_ws_arr.add_region_only_external_class("[Lpkg/A B;");
    let _ = b_ws_arr.add_field(
        glob_ws,
        "bad_ws_arr",
        StaticType::Reference(bad_ws_arr),
        AccessFlags::PUBLIC | AccessFlags::STATIC,
        None,
    );
    let p_void_ws = b_ws_arr.add_proto(StaticType::Void, &[]);
    let m_ws = b_ws_arr.add_method(
        glob_ws,
        "main",
        p_void_ws,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
    );
    b_ws_arr
        .method_set_body(m_ws, 0, 0, &[S::ReturnVoid])
        .unwrap();
    let ir_ws = lift_static_file(&decode(&b_ws_arr.finalize().unwrap()).unwrap())
        .expect("lift standalone malformed [Lpkg/A B;");
    let rep_ws = verify_module(&ir_ws);
    assert!(rep_ws.is_ok(), "verify_module errors: {:?}", rep_ws.errors);
    let ws_arr_cid = find_class_id(&ir_ws, "[Lpkg/A B;");
    assert_eq!(
        ir_ws.classes[ws_arr_cid.index()].static_type,
        StaticClassType::Nominal(StaticNominalRole::Regular)
    );
    assert!(
        ir_ws
            .classes
            .iter()
            .all(|c| ir_ws.sym.resolve(c.descriptor) != Some("Lpkg/A B;")),
        "[Lpkg/A B; must not synthesize Lpkg/A B; stub"
    );
    let types_ws = StaticTypeIndex::build(&ir_ws);
    for (ci, cls) in ir_ws.classes.iter().enumerate() {
        let cid = erek_ir::ClassId::new(ci as u32);
        assert_eq!(types_ws.class_type(cid), Some(&cls.static_type));
    }
}

#[test]
fn synthesized_descriptor_component_budget_exceeded_returns_typed_lift_error() {
    let mut b = StaticAbcBuilder::with_version(Version::new(0, 1, 0, 7));
    let glob = b.add_class("Lpkg/ETSGLOBAL;", AccessFlags::PUBLIC);
    let p_void = b.add_proto(StaticType::Void, &[]);
    let m = b.add_method(
        glob,
        "main",
        p_void,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
    );
    b.method_set_body(m, 0, 0, &[S::ReturnVoid]).unwrap();

    let mut file = decode(&b.finalize().unwrap()).unwrap();
    let pad = "a".repeat(33_000);
    for idx in 0..512u32 {
        let union_desc = format!("{{ULpkg/c{idx:04}_{pad};I}}");
        let sid = file.strings.get_or_intern(&union_desc);
        file.classes.insert(
            sid,
            Class {
                name: sid,
                descriptor: sid,
                super_class: None,
                access_flags: AccessFlags::PUBLIC,
                is_external: true,
                source_lang: AbcSourceLang::ArkTs,
                source_file: None,
                interfaces: Vec::new(),
                fields: Vec::new(),
                methods: Vec::new(),
                annotations: Default::default(),
            },
        );
    }

    let err = lift_static_file(&file)
        .expect_err("exceeding 16 MiB synthesized component stub budget must fail");
    assert!(
        matches!(
            err,
            LiftError::DescriptorComponentBudgetExceeded { limit_bytes }
                if limit_bytes == 16 * 1024 * 1024
        ),
        "unexpected error: {err:?}"
    );
}
