//! Module-level reference integrity, class-method bijection, field/annotation/debug
//! table bounds, constant-pool shapes, diagnostic formatting, and Quick Start
//! verification tests.

use super::*;

#[test]
fn verify_module_covers_all_funcs() {
    let mut m = mk_module();
    let f1 = add_func(&mut m);
    let e1 = entry_of(&m, f1);
    emit_void(&mut m, e1, Op::Return { value: None });
    let f2 = add_func(&mut m);
    let e2 = entry_of(&m, f2);
    emit_void(&mut m, e2, Op::Return { value: None });

    let r = verify_module(&m);
    assert!(r.is_ok(), "got: {:?}", r.errors);
}

// ── Module-level reference integrity & class-method bijection ────────────

#[test]
fn class_super_and_interface_out_of_range_are_errors() {
    let (mut m, _f) = minimal_func_module();
    let bogus_super = ClassId::new(99);
    let bogus_iface = ClassId::new(98);
    m.classes[0].super_class = Some(bogus_super);
    m.classes[0].interfaces.push(bogus_iface);
    let r = verify_module(&m);
    expect_error(
        &r,
        |k| matches!(k, VerifyErrorKind::ClassOutOfRange(c) if *c == bogus_super),
        "ClassOutOfRange(super)",
    );
    let e = expect_error(
        &r,
        |k| matches!(k, VerifyErrorKind::ClassOutOfRange(c) if *c == bogus_iface),
        "ClassOutOfRange(interface)",
    );
    assert_eq!(
        format!("{e}"),
        format!("verify error: class {bogus_iface} is outside the class table")
    );
}

#[test]
fn class_method_out_of_range_is_error() {
    let (mut m, _f) = minimal_func_module();
    let bogus = FuncId::new(99);
    m.classes[0].methods.push(bogus);
    let r = verify_module(&m);
    let e = expect_error(
        &r,
        |k| matches!(k, VerifyErrorKind::FuncOutOfRange(id) if *id == bogus),
        "FuncOutOfRange(class method)",
    );
    assert_eq!(
        format!("{e}"),
        format!("verify error: function {bogus} is outside the function table")
    );
}

#[test]
fn func_class_out_of_range_is_error() {
    let (mut m, _f) = minimal_func_module();
    let name = m.sym.intern("orphan");
    let bogus_class = ClassId::new(99);
    m.functions.push(FunctionData {
        class_id: bogus_class,
        is_external: true, // isolate from MissingBody
        ..FunctionData::new(ClassId::new(0), name, FunctionKind::Function)
    });
    let r = verify_module(&m);
    let e = expect_error(
        &r,
        |k| matches!(k, VerifyErrorKind::ClassOutOfRange(c) if *c == bogus_class),
        "ClassOutOfRange(func.class_id)",
    );
    assert_eq!(
        format!("{e}"),
        format!("verify error: class {bogus_class} is outside the class table")
    );
}

/// Const-pool `MethodRef` payloads are checked, including nested inside
/// `ObjectLiteral` and `ArrayLiteral` trees.
#[test]
fn const_method_ref_out_of_range_is_error() {
    let (mut m, _f) = minimal_func_module();
    let bogus_direct = FuncId::new(77);
    let bogus_nested = FuncId::new(78);
    let bogus_in_array = FuncId::new(79);
    m.consts.push(Const::method_ref(bogus_direct));
    let key = m.sym.intern("k");
    let k_cid = m.consts.push(Const::String(key));
    let nested_cid = m.consts.push(Const::method_ref(bogus_nested));
    m.consts.push_object([ObjectEntry::new(k_cid, nested_cid)]);
    let null_cid = m.consts.push(Const::Null);
    let arr_m_cid = m.consts.push(Const::method_ref(bogus_in_array));
    m.consts
        .push(Const::ArrayLiteral(vec![null_cid, arr_m_cid]));
    let r = verify_module(&m);
    expect_error(
        &r,
        |k| matches!(k, VerifyErrorKind::FuncOutOfRange(id) if *id == bogus_direct),
        "FuncOutOfRange(direct const)",
    );
    expect_error(
        &r,
        |k| matches!(k, VerifyErrorKind::FuncOutOfRange(id) if *id == bogus_nested),
        "FuncOutOfRange(nested const)",
    );
    expect_error(
        &r,
        |k| matches!(k, VerifyErrorKind::FuncOutOfRange(id) if *id == bogus_in_array),
        "FuncOutOfRange(array const)",
    );
}

/// Valid shapes: a class with an acyclic super class and interfaces verifies clean,
/// whereas a cyclic `super_class` chain is rejected with `ClassInheritanceCycle`.
#[test]
fn valid_super_class_and_interfaces_pass() {
    let (mut m, _f) = minimal_func_module();
    let base_sym = m.sym.intern("LBase;");
    let iface_sym = m.sym.intern("LIface;");
    let base_cid = ClassId::new(m.classes.len() as u32);
    m.classes.push(ClassData::new(base_sym, base_sym));
    let iface_cid = ClassId::new(m.classes.len() as u32);
    let mut iface = ClassData::new(iface_sym, iface_sym);
    iface.modifiers = crate::module::Modifiers::INTERFACE;
    m.classes.push(iface);

    m.classes[0].super_class = Some(base_cid);
    m.classes[0].interfaces.push(iface_cid);
    let r = verify_module(&m);
    assert!(
        r.is_ok(),
        "valid super/interfaces must pass: {:?}",
        r.errors
    );

    // Self-inheritance cycle `ClassId(0) -> ClassId(0)` must be rejected.
    m.classes[0].super_class = Some(ClassId::new(0));
    let r_self = verify_module(&m);
    expect_error(
        &r_self,
        |k| matches!(k, VerifyErrorKind::ClassInheritanceCycle(c) if *c == ClassId::new(0)),
        "ClassInheritanceCycle(self)",
    );
}

#[test]
fn detached_inst_value_class_methods_bijection_debug_and_const_shapes_are_checked() {
    use crate::function::{ColumnEntry, DebugData, LineEntry, LocalName, LocalScope};
    use crate::module::Annotation;

    // 1. Detached `ValueDef::Inst` (instruction in arena with `block = entry`,
    //    but unlinked from `entry.insts`) MUST be rejected!
    let (mut m1, f1) = minimal_func_module();
    let e1 = entry_of(&m1, f1);
    let c1 = m1.consts.push(Const::number(42.0));
    let detached_iid = InstId::new(m1.insts.len() as u32);
    let detached_val = ValueId::new(m1.values.len() as u32);
    m1.values.push(Value {
        def: ValueDef::Inst(detached_iid),
        ty: Ty::Any,
    });
    m1.insts.push(Inst {
        op: Op::LoadConst(c1),
        result: Some(detached_val),
        block: e1,
        loc: None,
    });
    m1.block_mut(e1).unwrap().insts.clear();
    emit_void(
        &mut m1,
        e1,
        Op::Return {
            value: Some(detached_val),
        },
    );
    let r1 = verify_func(&m1, f1);
    expect_error(
        &r1,
        |k| matches!(k, VerifyErrorKind::ForeignValue(v) if *v == detached_val),
        "ForeignValue(detached inst)",
    );

    // 2. ClassData::methods <-> FunctionData::class_id bijection, AnnValue::Field,
    //    ExternalFunctionHasBody, DebugData InstIds, and Const payload shapes.
    let (mut m2, f2) = minimal_func_module();
    let e2 = entry_of(&m2, f2);
    let sym = m2.sym.intern("x");
    m2.classes.push(ClassData::new(sym, sym)); // ClassId(1)

    // Duplicate method + owner mismatch (`f2` has `class_id == ClassId(0)`, also listed in `ClassId(1)`).
    m2.classes[1].methods.push(f2);

    // Unlisted method (`f_unlisted` has `class_id == ClassId(1)`, not in `classes[1].methods`)
    // AND is external with non-empty blocks (`ExternalFunctionHasBody`).
    let f_unlisted = FuncId::new(m2.functions.len() as u32);
    let b_ext = BlockId::new(m2.blocks.len() as u32);
    m2.blocks.push(Block::default());
    emit_void(&mut m2, b_ext, Op::Return { value: None });
    let mut ext_fd = FunctionData::new(ClassId::new(1), sym, FunctionKind::Function);
    ext_fd.is_external = true;
    ext_fd.blocks.push(b_ext);
    m2.functions.push(ext_fd);

    // AnnValue::Field out of range on `ClassId(0)` (`0` fields).
    m2.classes[0].annotations.push(Annotation {
        class: ClassId::new(0),
        elements: vec![(sym, AnnValue::Field(ClassId::new(0), FieldId::new(3)))],
    });

    // DebugData referencing an instruction of `f_unlisted` (foreign to `f2`) + out-of-arena InstId.
    let foreign_iid = m2.block(b_ext).unwrap().insts[0];
    m2.func_mut(f2).unwrap().debug = Some(DebugData {
        line_table: vec![LineEntry {
            inst: foreign_iid,
            line: 1,
        }],
        column_table: vec![ColumnEntry {
            inst: InstId::new(9999),
            column: 1,
        }],
        local_names: vec![LocalName {
            name: sym,
            ty: None,
            scope: Some(LocalScope {
                start: foreign_iid,
                end: foreign_iid,
            }),
        }],
        ..DebugData::default()
    });

    // InvalidConstShape: AllocObject pointing to scalar / AccessorPlaceholder + LoadConst of ArrayLiteral / AccessorPlaceholder.
    let c_scalar = m2.consts.push(Const::Null);
    let c_acc_shape = m2.consts.push(Const::AccessorPlaceholder);
    let c_acc_load = m2.consts.push(Const::AccessorPlaceholder);
    let c_arr = m2.consts.push_array(vec![c_scalar]);
    m2.block_mut(e2).unwrap().insts.clear();
    let _ = emit(&mut m2, e2, Op::AllocObject { shape: c_scalar });
    let _ = emit(&mut m2, e2, Op::AllocObject { shape: c_acc_shape });
    let _ = emit(&mut m2, e2, Op::LoadConst(c_arr));
    let _ = emit(&mut m2, e2, Op::LoadConst(c_acc_load));
    emit_void(&mut m2, e2, Op::Return { value: None });

    let r2 = verify_module(&m2);
    expect_error(
        &r2,
        |k| matches!(k, VerifyErrorKind::DuplicateClassMethod(id) if *id == f2),
        "DuplicateClassMethod",
    );
    expect_error(
        &r2,
        |k| {
            matches!(
                k,
                VerifyErrorKind::ClassMethodOwnerMismatch {
                    class,
                    func,
                    actual_class,
                } if *class == ClassId::new(1) && *func == f2 && *actual_class == ClassId::new(0)
            )
        },
        "ClassMethodOwnerMismatch",
    );
    expect_error(
        &r2,
        |k| {
            matches!(
                k,
                VerifyErrorKind::UnlistedClassMethod { class, func }
                    if *class == ClassId::new(1) && *func == f_unlisted
            )
        },
        "UnlistedClassMethod",
    );
    expect_error(
        &r2,
        |k| matches!(k, VerifyErrorKind::ExternalFunctionHasBody),
        "ExternalFunctionHasBody",
    );
    expect_error(
        &r2,
        |k| {
            matches!(
                k,
                VerifyErrorKind::FieldOutOfRange { class, field }
                    if *class == ClassId::new(0) && *field == FieldId::new(3)
            )
        },
        "FieldOutOfRange",
    );
    assert!(has_error(&r2, |k| {
        matches!(k, VerifyErrorKind::DebugInstNotInFunc(id) if *id == foreign_iid)
    }));
    assert!(has_error(&r2, |k| {
        matches!(k, VerifyErrorKind::InstOutOfArena(id) if *id == InstId::new(9999))
    }));
    expect_error(
        &r2,
        |k| matches!(k, VerifyErrorKind::InvalidConstShape { const_id, .. } if *const_id == c_acc_shape),
        "InvalidConstShape(AllocObject AccessorPlaceholder)",
    );
    expect_error(
        &r2,
        |k| matches!(k, VerifyErrorKind::InvalidConstShape { const_id, .. } if *const_id == c_acc_load),
        "InvalidConstShape(LoadConst AccessorPlaceholder)",
    );
    expect_error(
        &r2,
        |k| matches!(k, VerifyErrorKind::InvalidConstShape { const_id, .. } if *const_id == c_scalar),
        "InvalidConstShape(AllocObject)",
    );
    expect_error(
        &r2,
        |k| matches!(k, VerifyErrorKind::InvalidConstShape { const_id, .. } if *const_id == c_arr),
        "InvalidConstShape(LoadConst)",
    );
}

#[test]
fn const_sym_bounds_and_composite_cycles_are_checked() {
    use crate::consts::TypedArrayTag;

    let (mut m, _f) = minimal_func_module();
    let c_acc = m.consts.push(Const::AccessorPlaceholder);

    // Out-of-range symbols on String and BigInt constants.
    m.consts.push(Const::String(Sym::new(555)));
    m.consts.push(Const::BigInt(Sym::new(556)));

    // Self-referential ArrayLiteral, ObjectLiteral, and TypedArrayLiteral + 2-node cycle.
    let self_arr = ConstId::new(m.consts.len() as u32);
    m.consts.push_array([self_arr]);

    let self_obj = ConstId::new(m.consts.len() as u32);
    m.consts.push_object([ObjectEntry::new(c_acc, self_obj)]);

    let self_tarr = ConstId::new(m.consts.len() as u32);
    m.consts.push_typed_array(TypedArrayTag::I32, [self_tarr]);

    let cyc_a = ConstId::new(m.consts.len() as u32);
    let cyc_b = ConstId::new(m.consts.len() as u32 + 1);
    m.consts.push_array([cyc_b]);
    m.consts.push_object([ObjectEntry::new(cyc_a, c_acc)]);

    let r = verify_module(&m);
    expect_error(
        &r,
        |k| matches!(k, VerifyErrorKind::SymOutOfRange(s) if *s == Sym::new(555)),
        "SymOutOfRange(Const::String)",
    );
    expect_error(
        &r,
        |k| matches!(k, VerifyErrorKind::SymOutOfRange(s) if *s == Sym::new(556)),
        "SymOutOfRange(Const::BigInt)",
    );
    for cyc in [self_arr, self_obj, self_tarr, cyc_a] {
        expect_error(
            &r,
            |k| matches!(k, VerifyErrorKind::ConstCycle(c) if *c == cyc),
            "ConstCycle",
        );
    }
}

// ── Diagnostic Display + Error::source() & Quick Start smoke ─────────────

#[test]
fn error_and_warning_display_cover_all_location_combos() {
    let kind = || VerifyErrorKind::MissingTerminator;
    let combos = [
        (
            None,
            None,
            None,
            "verify error: block does not end with a terminator",
        ),
        (
            Some(FuncId::new(1)),
            None,
            None,
            "verify error in FuncId(1): block does not end with a terminator",
        ),
        (
            Some(FuncId::new(1)),
            Some(BlockId::new(2)),
            None,
            "verify error in FuncId(1) BlockId(2): block does not end with a terminator",
        ),
        (
            Some(FuncId::new(1)),
            Some(BlockId::new(2)),
            Some(InstId::new(3)),
            "verify error in FuncId(1) BlockId(2) InstId(3): block does not end with a terminator",
        ),
    ];
    for (func, block, inst, want) in combos {
        let e = VerifyError {
            func,
            block,
            inst,
            kind: kind(),
        };
        assert_eq!(format!("{e}"), want);
        assert_eq!(
            format!("{}", std::error::Error::source(&e).unwrap()),
            "block does not end with a terminator"
        );
    }

    let w_combos = [
        (
            None,
            None,
            None,
            "verify warning: handler phi joins 2 distinct values across exceptional edges — imprecise join; passes must NOT constant-fold it (N38)",
        ),
        (
            Some(FuncId::new(1)),
            Some(BlockId::new(4)),
            Some(InstId::new(5)),
            "verify warning in FuncId(1) BlockId(4) InstId(5): handler phi joins 2 distinct values across exceptional edges — imprecise join; passes must NOT constant-fold it (N38)",
        ),
    ];
    for (func, block, inst, want) in w_combos {
        let w = VerifyWarning {
            func,
            block,
            inst,
            kind: VerifyWarningKind::HandlerPhiImpreciseJoin {
                handler: BlockId::new(4),
                count: 2,
            },
        };
        assert_eq!(format!("{w}"), want);
        assert!(std::error::Error::source(&w).is_some());
    }
}

#[test]
fn readme_quick_start_module_verifies_clean() {
    let mut module = Module::new();
    let desc = module.sym.intern("LMain;");
    module.classes.push(ClassData::new(desc, desc));

    let fname = module.sym.intern("add");
    let entry = BlockId::new(0);
    module.blocks.push(Block::default());

    let mut func = FunctionData::new(ClassId::new(0), fname, FunctionKind::Function);
    func.blocks.push(entry);
    for idx in 0..5u16 {
        let vid = ValueId::new(module.values.len() as u32);
        module.values.push(Value {
            def: ValueDef::Param(idx),
            ty: Ty::Any,
        });
        func.params.push(vid);
    }
    let (a, b) = (func.params[3], func.params[4]);
    module.functions.push(func);
    module.classes[0].methods.push(FuncId::new(0));

    let sum_inst = InstId::new(0);
    let sum_val = ValueId::new(module.values.len() as u32);
    module.values.push(Value {
        def: ValueDef::Inst(sum_inst),
        ty: Ty::Any,
    });
    module.insts.push(Inst {
        op: Op::BinaryOp {
            op: BinOp::Add,
            lhs: a,
            rhs: b,
        },
        result: Some(sum_val),
        block: entry,
        loc: None,
    });
    let ret_inst = InstId::new(1);
    module.insts.push(Inst {
        op: Op::Return {
            value: Some(sum_val),
        },
        result: None,
        block: entry,
        loc: None,
    });
    module.blocks[entry.index()]
        .insts
        .extend([sum_inst, ret_inst]);

    assert!(verify_module(&module).is_ok());
}

#[test]
fn module_records_esm_cjs_metro_and_owner_bijection_are_verified() {
    use crate::module::{EsModule, ModuleRecord, ModuleRecordKind, ModuleRequest};

    // 1. Valid Esm + Cjs + Metro records verify clean.
    let (mut m, f) = minimal_func_module();
    let esm_name = m.sym.intern("mod_esm");
    let cjs_name = m.sym.intern("mod_cjs");
    let metro_name = m.sym.intern("mod_metro");
    let spec = m.sym.intern("./dep");

    let esm_id = m.add_module_record(ModuleRecord {
        name: esm_name,
        owner_class: Some(ClassId::new(0)),
        entry_func: Some(f),
        kind: ModuleRecordKind::Esm(EsModule {
            imports: vec![ImportDecl::Namespace {
                local_name: esm_name,
                module_request: spec,
            }],
            exports: vec![ExportDecl::Star {
                module_request: spec,
            }],
            module_requests: vec![ModuleRequest {
                specifier: spec,
                lazy: false,
            }],
        }),
    });
    assert_eq!(m.classes[0].module_record, Some(esm_id));
    let _cjs_id = m.add_module_record(ModuleRecord {
        name: cjs_name,
        owner_class: None,
        entry_func: Some(f),
        kind: ModuleRecordKind::Cjs { module_id: Some(1) },
    });
    let _metro_id = m.add_module_record(ModuleRecord {
        name: metro_name,
        owner_class: None,
        entry_func: Some(f),
        kind: ModuleRecordKind::Metro { module_id: 2 },
    });
    let ok = verify_module(&m);
    assert!(
        ok.is_ok(),
        "valid module_records must pass: {:?}",
        ok.errors
    );

    // 2. Negative checks: out-of-range `ClassData::module_record`, `owner_class`,
    //    `entry_func`, `Sym` in Esm, and bidirectional ownership mismatches.
    let c1_sym = m.sym.intern("LCarrier1;");
    let mut c1 = ClassData::new(c1_sym, c1_sym);
    c1.module_record = Some(ModuleRecordId::new(777)); // ModuleRecordOutOfRange
    m.classes.push(c1);

    let c2_sym = m.sym.intern("LCarrier2;");
    let mut c2 = ClassData::new(c2_sym, c2_sym);
    c2.module_record = Some(ModuleRecordId::new(1)); // points at CJS record whose owner_class is None!
    m.classes.push(c2);

    // Record claiming ClassId(0) while ClassId(0) still points to `esm_id` (ModuleRecordId(0))!
    m.module_records.push(ModuleRecord {
        name: Sym::new(888),
        owner_class: Some(ClassId::new(0)),
        entry_func: Some(FuncId::new(999)),
        kind: ModuleRecordKind::Esm(EsModule {
            imports: Vec::new(),
            exports: Vec::new(),
            module_requests: vec![ModuleRequest {
                specifier: Sym::new(889),
                lazy: false,
            }],
        }),
    });
    // Record with out-of-range owner_class.
    m.module_records.push(ModuleRecord {
        name: metro_name,
        owner_class: Some(ClassId::new(555)),
        entry_func: None,
        kind: ModuleRecordKind::Metro { module_id: 99 },
    });

    let bad = verify_module(&m);
    expect_error(
        &bad,
        |k| matches!(k, VerifyErrorKind::ModuleRecordOutOfRange(id) if *id == ModuleRecordId::new(777)),
        "ModuleRecordOutOfRange",
    );
    expect_error(
        &bad,
        |k| {
            matches!(
                k,
                VerifyErrorKind::ModuleRecordOwnerMismatch {
                    class,
                    module_record,
                    class_record: Some(cr),
                    record_owner: None,
                } if *class == ClassId::new(2)
                    && *module_record == ModuleRecordId::new(1)
                    && *cr == ModuleRecordId::new(1)
            )
        },
        "ModuleRecordOwnerMismatch(class -> unowned record)",
    );
    expect_error(
        &bad,
        |k| {
            matches!(
                k,
                VerifyErrorKind::ModuleRecordOwnerMismatch {
                    class,
                    module_record,
                    class_record: Some(cr),
                    record_owner: Some(ro),
                } if *class == ClassId::new(0)
                    && *module_record == ModuleRecordId::new(3)
                    && *cr == esm_id
                    && *ro == ClassId::new(0)
            )
        },
        "ModuleRecordOwnerMismatch(duplicate record claiming class 0)",
    );
    expect_error(
        &bad,
        |k| matches!(k, VerifyErrorKind::ClassOutOfRange(id) if *id == ClassId::new(555)),
        "ClassOutOfRange(owner_class)",
    );
    expect_error(
        &bad,
        |k| matches!(k, VerifyErrorKind::FuncOutOfRange(id) if *id == FuncId::new(999)),
        "FuncOutOfRange(entry_func)",
    );
    expect_error(
        &bad,
        |k| matches!(k, VerifyErrorKind::SymOutOfRange(s) if *s == Sym::new(888)),
        "SymOutOfRange(rec.name)",
    );
    expect_error(
        &bad,
        |k| matches!(k, VerifyErrorKind::SymOutOfRange(s) if *s == Sym::new(889)),
        "SymOutOfRange(rec.kind.Esm)",
    );
}

#[test]
fn module_record_entry_class_mismatch_and_frame_abi_invariants_are_verified() {
    use crate::frame::FrameSlots;
    use crate::module::ModuleRecord;

    // 1. ModuleRecordEntryClassMismatch: owner_class != entry_func.class_id.
    let (mut m, f0) = minimal_func_module();
    let carrier_sym = m.sym.intern("LCarrierMod;");
    let carrier_cid = ClassId::new(m.classes.len() as u32);
    m.classes.push(ClassData::new(carrier_sym, carrier_sym));
    let rec_name = m.sym.intern("carrier_mod");
    // `f0` belongs to `ClassId(0)`, while `mrid` is owned by `carrier_cid` (`ClassId(1)`).
    let mrid = m.add_module_record(ModuleRecord {
        name: rec_name,
        owner_class: Some(carrier_cid),
        entry_func: Some(f0),
        kind: ModuleRecordKind::Cjs { module_id: Some(7) },
    });
    let r_mismatch = verify_module(&m);
    expect_error(
        &r_mismatch,
        |k| {
            matches!(
                k,
                VerifyErrorKind::ModuleRecordEntryClassMismatch {
                    module_record,
                    owner_class,
                    entry_func,
                    actual_class,
                } if *module_record == mrid
                    && *owner_class == carrier_cid
                    && *entry_func == f0
                    && *actual_class == ClassId::new(0)
            )
        },
        "ModuleRecordEntryClassMismatch",
    );

    // Moving `entry_func` to a function owned by `carrier_cid` resolves the error.
    let f_carrier_name = m.sym.intern("carrier_init");
    let f_carrier = FuncId::new(m.functions.len() as u32);
    let mut fd_carrier = FunctionData::new(carrier_cid, f_carrier_name, FunctionKind::Function);
    fd_carrier.is_external = true;
    m.functions.push(fd_carrier);
    m.classes[carrier_cid.index()].methods.push(f_carrier);
    m.module_record_mut(mrid).unwrap().entry_func = Some(f_carrier);
    let r_fixed = verify_module(&m);
    assert!(
        r_fixed.is_ok(),
        "matching entry_func.class_id must verify clean: {:?}",
        r_fixed.errors
    );

    // 2. InvalidFrameAbi positive cases:
    //    - DynamicEcma with DYNAMIC_DEFAULT, HERMES_DEFAULT, and from_call_type_bits(0)
    //    - StaticArkTS instance & static methods (even with `params: []`)
    let mut m_abi = mk_module();
    let n_dyn_h = m_abi.sym.intern("dyn_hermes");
    let n_dyn_zero = m_abi.sym.intern("dyn_zero");
    let n_st_inst = m_abi.sym.intern("st_inst");
    let n_st_stat = m_abi.sym.intern("st_stat");

    let mut fd_dyn_h = FunctionData::new(ClassId::new(0), n_dyn_h, FunctionKind::Function);
    fd_dyn_h.is_external = true;
    fd_dyn_h.frame_abi = FrameAbi::HERMES_DEFAULT;

    let mut fd_dyn_zero = FunctionData::new(ClassId::new(0), n_dyn_zero, FunctionKind::Function);
    fd_dyn_zero.is_external = true;
    fd_dyn_zero.frame_abi = FrameAbi::from_call_type_bits(0);

    let fd_st_inst = FunctionData::with_dialect_and_modifiers(
        ClassId::new(0),
        n_st_inst,
        FunctionKind::Function,
        Dialect::StaticArkTS,
        Modifiers::PUBLIC | Modifiers::EXTERNAL,
    );

    let fd_st_stat = FunctionData::with_dialect_and_modifiers(
        ClassId::new(0),
        n_st_stat,
        FunctionKind::Function,
        Dialect::StaticArkTS,
        Modifiers::PUBLIC | Modifiers::STATIC | Modifiers::EXTERNAL,
    );

    for fd in [fd_dyn_h, fd_dyn_zero, fd_st_inst, fd_st_stat] {
        let fid = FuncId::new(m_abi.functions.len() as u32);
        m_abi.functions.push(fd);
        m_abi.classes[0].methods.push(fid);
    }
    let r_abi_ok = verify_module(&m_abi);
    assert!(
        r_abi_ok.is_ok(),
        "valid DynamicEcma & StaticArkTS FrameAbis must pass: {:?}",
        r_abi_ok.errors
    );

    // 3. InvalidFrameAbi negative cases:
    //    (a) `!explicit` with non-`DYNAMIC_DEFAULT` layout (`THIS_ONLY` / `NONE`)
    m_abi.functions[0].frame_abi = FrameAbi {
        slots: FrameSlots::THIS_ONLY,
        has_extra_argc: false,
        explicit: false,
    };
    let r_bad_a = verify_func(&m_abi, FuncId::new(0));
    expect_error(
        &r_bad_a,
        |k| {
            matches!(
                k,
                VerifyErrorKind::InvalidFrameAbi {
                    dialect: Dialect::DynamicEcma,
                    ..
                }
            )
        },
        "InvalidFrameAbi(non-explicit THIS_ONLY)",
    );

    //    (b1) `StaticArkTS` method carrying `DYNAMIC_DEFAULT`
    m_abi.functions[2].frame_abi = FrameAbi::DYNAMIC_DEFAULT;
    let r_bad_b1 = verify_func(&m_abi, FuncId::new(2));
    expect_error(
        &r_bad_b1,
        |k| {
            matches!(
                k,
                VerifyErrorKind::InvalidFrameAbi {
                    dialect: Dialect::StaticArkTS,
                    ..
                }
            )
        },
        "InvalidFrameAbi(StaticArkTS with DYNAMIC_DEFAULT)",
    );

    //    (b2) `StaticArkTS` method whose `STATIC` modifier disagrees with `frame_abi`,
    //         then repaired via `FunctionData::set_modifiers`.
    m_abi.functions[3].modifiers = Modifiers::PUBLIC | Modifiers::EXTERNAL; // still carries STATIC_STATIC frame_abi!
    let r_bad_b2 = verify_func(&m_abi, FuncId::new(3));
    expect_error(
        &r_bad_b2,
        |k| {
            matches!(
                k,
                VerifyErrorKind::InvalidFrameAbi {
                    dialect: Dialect::StaticArkTS,
                    ..
                }
            )
        },
        "InvalidFrameAbi(StaticArkTS modifier/frame_abi desync)",
    );
    m_abi.functions[3].set_modifiers(Modifiers::PUBLIC | Modifiers::EXTERNAL);
    assert!(verify_func(&m_abi, FuncId::new(3)).is_ok());
}

#[test]
fn local_abstract_and_native_methods_require_empty_blocks_without_external_flag() {
    let mut m = Module::with_dialect(Dialect::StaticArkTS);
    let cls_sym = m.sym.intern("Lpkg/LocalAbstract;");
    let abs_sym = m.sym.intern("onCompute");
    let nat_sym = m.sym.intern("nativeHash");
    let plain_sym = m.sym.intern("missingImpl");

    let mut cls = ClassData::new(cls_sym, cls_sym);
    cls.modifiers = crate::module::Modifiers::PUBLIC | crate::module::Modifiers::ABSTRACT;
    m.classes.push(cls);

    // 1. Local non-external ABSTRACT and NATIVE functions with empty blocks verify cleanly.
    let abs_fd = FunctionData::with_dialect_and_modifiers(
        ClassId::new(0),
        abs_sym,
        FunctionKind::Function,
        Dialect::StaticArkTS,
        crate::module::Modifiers::PUBLIC | crate::module::Modifiers::ABSTRACT,
    );
    assert!(!abs_fd.is_external());
    assert!(abs_fd.is_bodyless());

    let nat_fd = FunctionData::with_dialect_and_modifiers(
        ClassId::new(0),
        nat_sym,
        FunctionKind::Function,
        Dialect::StaticArkTS,
        crate::module::Modifiers::PUBLIC
            | crate::module::Modifiers::STATIC
            | crate::module::Modifiers::NATIVE,
    );
    assert!(!nat_fd.is_external());
    assert!(nat_fd.is_bodyless());

    let abs_fid = FuncId::new(0);
    let nat_fid = FuncId::new(1);
    m.functions.push(abs_fd);
    m.functions.push(nat_fd);
    m.classes[0].methods.extend([abs_fid, nat_fid]);

    let r_ok = verify_module(&m);
    assert!(
        r_ok.is_ok(),
        "bodyless local ABSTRACT and NATIVE declarations must pass: {:?}",
        r_ok.errors
    );

    // 2. Attaching body blocks to ABSTRACT or NATIVE functions fails with `ExternalFunctionHasBody`.
    for target_fid in [abs_fid, nat_fid] {
        let bb = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        emit_void(&mut m, bb, Op::Return { value: None });
        m.func_mut(target_fid).unwrap().blocks.push(bb);

        let r_has_body = verify_func(&m, target_fid);
        expect_error(
            &r_has_body,
            |k| matches!(k, VerifyErrorKind::ExternalFunctionHasBody),
            "ExternalFunctionHasBody(abstract/native with blocks)",
        );
        m.func_mut(target_fid).unwrap().blocks.clear();
    }

    // 3. A non-external plain function (neither ABSTRACT nor NATIVE) with empty blocks still fails with `MissingBody`.
    let plain_fd = FunctionData::with_dialect_and_modifiers(
        ClassId::new(0),
        plain_sym,
        FunctionKind::Function,
        Dialect::StaticArkTS,
        crate::module::Modifiers::PUBLIC | crate::module::Modifiers::STATIC,
    );
    assert!(!plain_fd.is_external());
    assert!(!plain_fd.is_bodyless());
    let plain_fid = FuncId::new(m.functions.len() as u32);
    m.functions.push(plain_fd);
    m.classes[0].methods.push(plain_fid);

    let r_missing = verify_module(&m);
    expect_error(
        &r_missing,
        |k| matches!(k, VerifyErrorKind::MissingBody),
        "MissingBody(non-external plain function)",
    );
}

#[test]
fn out_of_arena_u32_max_duplicates_and_cross_function_sharing_do_not_grow_bitmaps() {
    let oob_block = BlockId::new(u32::MAX);
    let oob_inst = InstId::new(u32::MAX - 1);
    let oob_val = ValueId::new(u32::MAX - 2);

    // Build a malformed module with 2 functions sharing both valid in-arena IDs
    // and extreme out-of-arena IDs (`u32::MAX`, `u32::MAX - 1`, `u32::MAX - 2`).
    let mut m = mk_module();
    let f0 = add_func(&mut m);
    let b0 = entry_of(&m, f0);
    let shared_param = add_param(&mut m, f0, 0);
    let shared_ret_iid = emit_void(
        &mut m,
        b0,
        Op::Return {
            value: Some(shared_param),
        },
    );

    // Intra-function duplicate out-of-arena IDs on `f0`:
    // - `oob_val` listed twice in `f0.params` (and caught in a malformed TryRegion),
    // - `oob_inst` listed twice in `b0.insts`,
    // - `oob_block` listed twice in `f0.blocks`.
    m.func_mut(f0).unwrap().params.extend([oob_val, oob_val]);
    m.block_mut(b0).unwrap().insts.extend([oob_inst, oob_inst]);
    m.func_mut(f0)
        .unwrap()
        .blocks
        .extend([oob_block, oob_block]);
    m.func_mut(f0).unwrap().try_regions.push(TryRegion {
        protected: vec![b0, oob_block, oob_block],
        catches: vec![Catch {
            handler: oob_block,
            exception: oob_val,
            type_class: None,
        }],
    });

    // Second function `f1` sharing BOTH in-arena (`b0`, `shared_ret_iid`, `shared_param`)
    // AND out-of-arena (`oob_block`, `oob_inst`, `oob_val`) IDs with `f0`!
    let f1 = add_func(&mut m);
    let b1 = entry_of(&m, f1);
    m.func_mut(f1)
        .unwrap()
        .params
        .extend([shared_param, oob_val]);
    m.block_mut(b1)
        .unwrap()
        .insts
        .extend([oob_inst, shared_ret_iid]);
    m.func_mut(f1).unwrap().blocks.extend([b0, oob_block]);

    // Bounded global sets must keep their dense bitmaps strictly capped to arena lengths!
    let mut g_blocks = BoundedGlobalSet::<BlockId>::new(m.blocks.len());
    assert!(g_blocks.insert(oob_block));
    assert!(!g_blocks.insert(oob_block));
    assert_eq!(g_blocks.in_bounds.len_bits(), m.blocks.len());

    // Dense `for_module` scratch vs sparse `(0, 0, 0)` scratch must produce 100% identical reports!
    let mut dense_f0 = VerifyReport::default();
    let mut sparse_f0 = VerifyReport::default();
    verify_func_with_scratch(&m, f0, &mut VerifyScratch::for_module(&m), &mut dense_f0);
    verify_func_with_scratch(
        &m,
        f0,
        &mut VerifyScratch::with_limits(0, 0, 0),
        &mut sparse_f0,
    );
    assert_eq!(dense_f0.errors, sparse_f0.errors);
    assert_eq!(dense_f0.warnings, sparse_f0.warnings);
    assert_eq!(verify_func(&m, f0).errors, dense_f0.errors);

    let mut dense_f1 = VerifyReport::default();
    let mut sparse_f1 = VerifyReport::default();
    verify_func_with_scratch(&m, f1, &mut VerifyScratch::for_module(&m), &mut dense_f1);
    verify_func_with_scratch(
        &m,
        f1,
        &mut VerifyScratch::with_limits(0, 0, 0),
        &mut sparse_f1,
    );
    assert_eq!(dense_f1.errors, sparse_f1.errors);
    assert_eq!(verify_func(&m, f1).errors, dense_f1.errors);

    // Full `verify_module` report checks: exact intra-function + cross-function findings!
    let r = verify_module(&m);
    assert!(!r.is_ok());

    // `f0` intra-function duplicates & out-of-arena errors:
    assert!(r.errors.contains(&VerifyError {
        func: Some(f0),
        block: None,
        inst: None,
        kind: VerifyErrorKind::DuplicateBlock(oob_block),
    }));
    assert_eq!(
        r.errors
            .iter()
            .filter(|e| e.func == Some(f0) && e.kind == VerifyErrorKind::BlockOutOfArena(oob_block))
            .count(),
        2
    );
    assert!(r.errors.contains(&VerifyError {
        func: Some(f0),
        block: Some(b0),
        inst: Some(oob_inst),
        kind: VerifyErrorKind::DuplicateInst(oob_inst),
    }));
    assert_eq!(
        r.errors
            .iter()
            .filter(|e| e.func == Some(f0) && e.kind == VerifyErrorKind::InstOutOfArena(oob_inst))
            .count(),
        2
    );
    assert_eq!(
        r.errors
            .iter()
            .filter(|e| e.func == Some(f0) && e.kind == VerifyErrorKind::ValueOutOfArena(oob_val))
            .count(),
        2
    );
    assert!(r.errors.contains(&VerifyError {
        func: Some(f0),
        block: Some(oob_block),
        inst: None,
        kind: VerifyErrorKind::DuplicateTryBlock(oob_block),
    }));

    // `f1` cross-function duplicate findings for BOTH valid and `u32::MAX` IDs:
    assert!(r.errors.contains(&VerifyError {
        func: Some(f1),
        block: Some(b0),
        inst: None,
        kind: VerifyErrorKind::DuplicateBlock(b0),
    }));
    assert!(r.errors.contains(&VerifyError {
        func: Some(f1),
        block: Some(oob_block),
        inst: None,
        kind: VerifyErrorKind::DuplicateBlock(oob_block),
    }));
    assert!(r.errors.contains(&VerifyError {
        func: Some(f1),
        block: None,
        inst: None,
        kind: VerifyErrorKind::DuplicateValueDef(shared_param),
    }));
    assert!(r.errors.contains(&VerifyError {
        func: Some(f1),
        block: None,
        inst: None,
        kind: VerifyErrorKind::DuplicateValueDef(oob_val),
    }));
    assert!(r.errors.contains(&VerifyError {
        func: Some(f1),
        block: Some(b1),
        inst: Some(oob_inst),
        kind: VerifyErrorKind::DuplicateInst(oob_inst),
    }));
    assert!(r.errors.contains(&VerifyError {
        func: Some(f1),
        block: Some(b1),
        inst: Some(shared_ret_iid),
        kind: VerifyErrorKind::DuplicateInst(shared_ret_iid),
    }));
}

#[test]
fn stamped_set_and_map_wrap_u32_max_generation_and_large_edge_fanin_cleanly() {
    // 1. Force generation counter to `u32::MAX - 1` and step across `u32::MAX` -> `1` wrap-around.
    let mut set = StampedSet::<BlockId>::new(4);
    let mut map = StampedUsizeMap::<BlockId>::new(4);
    set.cur_gen = u32::MAX - 1;
    map.cur_gen = u32::MAX - 1;

    let b2 = BlockId::new(2);
    let b_oob = BlockId::new(u32::MAX);

    set.reset(); // cur_gen == u32::MAX
    map.reset(); // cur_gen == u32::MAX
    assert_eq!(set.cur_gen, u32::MAX);
    assert!(set.insert(b2));
    assert!(!set.insert(b2));
    assert!(set.insert(b_oob));
    map.insert_if_absent(b2, 77);
    map.insert_if_absent(b2, 99);
    map.insert_if_absent(b_oob, 123);
    assert_eq!(map.get(b2), Some(77));
    assert_eq!(map.get(b_oob), Some(123));

    // Wrap-around reset (`u32::MAX` -> `1`, zeroing `stamps` so old `u32::MAX` entries disappear).
    set.reset();
    map.reset();
    assert_eq!(set.cur_gen, 1);
    assert!(!set.contains(b2));
    assert!(!set.contains(b_oob));
    assert_eq!(map.get(b2), None);
    assert_eq!(map.get(b_oob), None);

    // 2. High-fan-in join block (`12` predecessors > `SMALL_EDGE_SCAN_LIMIT = 8`) exercises
    //    `large_pred_sets`, `seen_edges`, and `seen_phi_edges`.
    let (mut m, f) = minimal_func_module();
    let entry = entry_of(&m, f);
    m.block_mut(entry).unwrap().insts.clear();
    let disc = add_param(&mut m, f, 0);
    let join = add_block(&mut m, f);

    let mut cases = Vec::new();
    let mut phi_inputs = Vec::new();
    let mut default_arm = entry;
    for arm_idx in 0..12u32 {
        let arm = add_block(&mut m, f);
        link(&mut m, entry, arm);
        let v = load_number(&mut m, arm, f64::from(arm_idx));
        emit_void(&mut m, arm, Op::Branch { dest: join });
        link(&mut m, arm, join);
        phi_inputs.push(PhiInput::normal(arm, v));
        if arm_idx < 11 {
            let cid = m.consts.push(Const::Int32(arm_idx));
            cases.push(SwitchCase::new(cid, arm));
        } else {
            default_arm = arm;
        }
    }
    emit_void(
        &mut m,
        entry,
        Op::Switch(Box::new(SwitchData {
            discriminant: disc,
            cases,
            default_dest: default_arm,
        })),
    );
    let joined_v = emit(
        &mut m,
        join,
        Op::Phi {
            entries: phi_inputs,
        },
    );
    emit_void(
        &mut m,
        join,
        Op::Return {
            value: Some(joined_v),
        },
    );

    let ok_report = verify_module(&m);
    assert!(
        ok_report.is_ok(),
        "12-way switch join must verify clean: {:?}",
        ok_report.errors
    );
}

#[test]
fn compact_stamped_usize_map_and_bounded_scratch_pool_enforce_caps_and_spill_sentinels() {
    assert_eq!(
        std::mem::size_of::<u32>(),
        4,
        "StampedUsizeMap inline values store compact u32 entries"
    );
    let mut map: StampedUsizeMap<BlockId> = StampedUsizeMap::new(4);
    map.insert(BlockId::new(0), 7);
    map.insert_if_absent(BlockId::new(0), 99);
    assert_eq!(map.get(BlockId::new(0)), Some(7));

    // Sentinel `u32::MAX as usize` and `usize::MAX` spill losslessly without truncation.
    map.insert(BlockId::new(1), u32::MAX as usize);
    map.insert(BlockId::new(2), usize::MAX);
    map.insert(BlockId::new(9), 42);
    assert_eq!(map.get(BlockId::new(1)), Some(u32::MAX as usize));
    assert_eq!(map.get(BlockId::new(2)), Some(usize::MAX));
    assert_eq!(map.get(BlockId::new(9)), Some(42));

    // Generation wrap-around reset clears both inline stamps and spilled entries.
    map.cur_gen = u32::MAX;
    map.reset();
    assert_eq!(map.cur_gen, 1);
    assert_eq!(map.get(BlockId::new(0)), None);
    assert_eq!(map.get(BlockId::new(1)), None);
    assert_eq!(map.get(BlockId::new(2)), None);
    assert_eq!(map.get(BlockId::new(9)), None);

    // Oversubscribed worker threads (`8` concurrent threads against `max_allocated = 2`)
    // block on the pool Condvar rather than allocating more than `2` VerifyScratch buffers.
    let (m, _) = minimal_func_module();
    let pool = BoundedScratchPool::new(2);
    std::thread::scope(|s| {
        for _ in 0..8 {
            s.spawn(|| {
                for _ in 0..4 {
                    let mut lease = pool.acquire(&m);
                    lease.get_mut().reset_for_func();
                    std::thread::yield_now();
                }
            });
        }
    });
    assert!(
        pool.allocated_count() <= 2,
        "BoundedScratchPool exceeded max_allocated=2: {}",
        pool.allocated_count()
    );

    // Verify `MAX_VERIFY_PARALLELISM = 64` caps chunk count (`<= 256`) and active-worker
    // `BoundedScratchPool` allocates at most `<= 2` `VerifyScratch` instances when only
    // 2 worker threads run concurrently, even under `parallelism() == usize::MAX`.
    assert!(
        chunk_layout(
            786_432,
            MAX_VERIFY_PARALLELISM,
            PARALLEL_VERIFY_MIN_CHUNK_FUNCS,
        )
        .num_chunks
            <= 256
    );
    let pool_two = BoundedScratchPool::new(MAX_VERIFY_PARALLELISM);
    std::thread::scope(|s| {
        for _ in 0..2 {
            s.spawn(|| {
                for _ in 0..16 {
                    let mut lease = pool_two.acquire(&m);
                    lease
                        .get_mut()
                        .probe_cross_func_disjointness(&m, &m.functions[0]);
                    lease.get_mut().reset_for_func();
                }
            });
        }
    });
    assert!(
        pool_two.allocated_count() <= 2,
        "expected <= 2 pooled VerifyScratch allocations for 2 active workers, got {}",
        pool_two.allocated_count()
    );
    let drained = pool_two.into_free_scratches();
    assert!(drained.len() <= 2);
    assert!(drained.iter().any(|s| s.needs_serial_dup_replay));
}
