//! L1 integration tests for cross-format class-member projection in `erek_hbc_ir::lower`:
//! `LiteralBufferRef`-wrapped `DefineSendableClass` buffers, `ObjectLiteral` class members,
//! identifier string-kind pre-scanning, and authoritative `MemberAttrs::kind` precedence.

use erek_hbc::{DecodeOptions, HbcFile, HbcOp, HbcVersion, ProhibitInvoke};
use erek_hbc_ir::lift::lift_hbc;
use erek_hbc_ir::lower::{LowerError, LowerOptions, lower_to_hbc_v99_with_options};
use erek_ir::verify::verify_module;
use erek_ir::{
    Block, BlockId, ClassData, ClassId, ClassRole, Const, DefineClassData, Dialect, FrameAbi,
    FuncId, FuncRole, FunctionData, FunctionKind, Inst, InstId, LitMethodKind, Loc, MemberAttrs,
    Modifiers, Module, ObjectEntry, Op, SuperKey, Ty, Value, ValueDef, ValueId,
};

struct ClassLowerFixture {
    m: Module,
    cls: ClassId,
}

impl ClassLowerFixture {
    fn new() -> Self {
        let mut m = Module::new();
        let g = m.sym.intern("global");
        let mut cd = ClassData::new(g, g);
        cd.role = ClassRole::Global;
        cd.source_file = Some(m.sym.intern("class_projection.js"));
        let cls = ClassId::new(m.classes.len() as u32);
        m.classes.push(cd);
        Self { m, cls }
    }

    fn add_func(
        &mut self,
        name: &str,
        role: FuncRole,
        kind: FunctionKind,
        explicit_params: u16,
    ) -> (FuncId, BlockId, Vec<ValueId>) {
        let sym = self.m.sym.intern(name);
        let mut fd = FunctionData::with_dialect_and_modifiers(
            self.cls,
            sym,
            kind,
            Dialect::DynamicEcma,
            Modifiers::STRICT,
        );
        let abi = FrameAbi::HERMES_DEFAULT;
        fd.frame_abi = abi;
        fd.role = role;
        let implicit = abi.slots.formal_offset() as u16;
        let total = implicit + explicit_params;
        let mut params = Vec::with_capacity(usize::from(total));
        for idx in 0..total {
            let vid = ValueId::new(self.m.values.len() as u32);
            self.m.values.push(Value {
                def: ValueDef::Param(idx),
                ty: Ty::Any,
            });
            fd.params.push(vid);
            params.push(vid);
        }
        let entry = BlockId::new(self.m.blocks.len() as u32);
        self.m.blocks.push(Block::default());
        fd.blocks.push(entry);
        let fid = FuncId::new(self.m.functions.len() as u32);
        self.m.functions.push(fd);
        self.m.classes[self.cls.index()].methods.push(fid);
        (fid, entry, params)
    }

    fn emit_val(&mut self, bb: BlockId, op: Op, line: u32) -> ValueId {
        let iid = InstId::new(self.m.insts.len() as u32);
        let vid = ValueId::new(self.m.values.len() as u32);
        self.m.values.push(Value {
            def: ValueDef::Inst(iid),
            ty: Ty::Any,
        });
        self.m.insts.push(Inst {
            op,
            result: Some(vid),
            block: bb,
            loc: (line > 0).then_some(Loc {
                line,
                column: Some(1),
            }),
        });
        self.m.blocks[bb.index()].insts.push(iid);
        vid
    }

    fn emit_void(&mut self, bb: BlockId, op: Op, line: u32) {
        let iid = InstId::new(self.m.insts.len() as u32);
        self.m.insts.push(Inst {
            op,
            result: None,
            block: bb,
            loc: (line > 0).then_some(Loc {
                line,
                column: Some(1),
            }),
        });
        self.m.blocks[bb.index()].insts.push(iid);
    }

    fn ret_int(&mut self, bb: BlockId, val: u32, line: u32) {
        let cid = self.m.consts.intern(Const::Int32(val));
        let v = self.emit_val(bb, Op::LoadConst(cid), line);
        self.emit_void(bb, Op::Return { value: Some(v) }, line);
    }
}

fn lower_and_decode(module: &Module) -> HbcFile {
    let rep_in = verify_module(module);
    assert!(rep_in.is_ok(), "input verify failed: {:?}", rep_in.errors);
    let (bytes, _) =
        lower_to_hbc_v99_with_options(module, &LowerOptions::default()).expect("lower_to_hbc_v99");
    let dec = HbcFile::decode_with_options(&bytes, DecodeOptions::strict()).expect("decode strict");
    assert_eq!(dec.version, HbcVersion::V99);
    let lifted = lift_hbc(&dec).expect("lift_hbc");
    let rep_out = verify_module(&lifted);
    assert!(
        rep_out.is_ok(),
        "re-lifted verify failed: {:?}",
        rep_out.errors
    );
    dec
}

fn string_is_identifier(dec: &HbcFile, needle: &str) -> Option<bool> {
    dec.strings
        .iter()
        .find(|s| s.utf8.as_deref() == Some(needle))
        .map(|s| s.is_identifier)
}

#[test]
fn literal_buffer_ref_wrapped_sendable_class_lowers_affiliates_static_boundary_and_field_layout() {
    let mut f = ClassLowerFixture::new();
    let (gfid, gbb, _) = f.add_func("global", FuncRole::ModuleInit, FunctionKind::Function, 0);
    let (ctor_fid, ctor_bb, ctor_p) = f.add_func(
        "SendableBox",
        FuncRole::Normal,
        FunctionKind::Constructor,
        0,
    );
    f.emit_void(
        ctor_bb,
        Op::Return {
            value: Some(ctor_p[0]),
        },
        1,
    );

    let (get_fid, get_bb, _) = f.add_func("get_val", FuncRole::Normal, FunctionKind::Getter, 0);
    f.ret_int(get_bb, 10, 2);

    let (set_fid, set_bb, set_p) = f.add_func("set_val", FuncRole::Normal, FunctionKind::Setter, 1);
    f.emit_void(
        set_bb,
        Op::Return {
            value: Some(set_p[1]),
        },
        3,
    );

    // Instance method uses `Op::LoadSuper`, requiring `module_lower` to discover it through
    // `LiteralBufferRef` + `DefineSendableClass` and wrap it with a home-object environment.
    let (inst_fid, inst_bb, inst_p) =
        f.add_func("instRun", FuncRole::Normal, FunctionKind::Function, 0);
    let base_tag_sym = f.m.sym.intern("baseTag");
    let sup_v = f.emit_val(
        inst_bb,
        Op::LoadSuper {
            key: SuperKey::Name(base_tag_sym),
            this_value: inst_p[0],
        },
        4,
    );
    f.emit_void(inst_bb, Op::Return { value: Some(sup_v) }, 4);

    let (stat_fid, stat_bb, _) =
        f.add_func("statBuild", FuncRole::Normal, FunctionKind::Function, 0);
    f.ret_int(stat_bb, 42, 5);

    // Pair 0: leading non-method data pair `(fieldTag, "plain_data_payload")`.
    let sym_field_tag = f.m.sym.intern("fieldTag");
    let sym_data_payload = f.m.sym.intern("plain_data_payload");
    let k_field_tag = f.m.consts.intern(Const::String(sym_field_tag));
    let v_field_data = f.m.consts.intern(Const::String(sym_data_payload));

    // Pair 1 & Pair 2: instance getter & setter with `MethodAffiliate`.
    let sym_val = f.m.sym.intern("val");
    let k_val = f.m.consts.intern(Const::String(sym_val));
    let m_get = f.m.consts.intern(Const::MethodRef {
        func: get_fid,
        kind: LitMethodKind::Getter,
    });
    let aff_0 = f.m.consts.intern(Const::MethodAffiliate(0));
    let m_set = f.m.consts.intern(Const::MethodRef {
        func: set_fid,
        kind: LitMethodKind::Setter,
    });
    let aff_1 = f.m.consts.intern(Const::MethodAffiliate(1));

    // Pair 3: instance method (< `nonStaticNum = 4`) with `MethodAffiliate`.
    let sym_inst_run = f.m.sym.intern("instRun");
    let k_inst = f.m.consts.intern(Const::String(sym_inst_run));
    let m_inst = f.m.consts.intern(Const::MethodRef {
        func: inst_fid,
        kind: LitMethodKind::Method,
    });
    let aff_2 = f.m.consts.intern(Const::MethodAffiliate(2));

    // Pair 4: static method (>= `nonStaticNum = 4`) with `MethodAffiliate`.
    let sym_stat_build = f.m.sym.intern("statBuild");
    let k_stat = f.m.consts.intern(Const::String(sym_stat_build));
    let m_stat = f.m.consts.intern(Const::MethodRef {
        func: stat_fid,
        kind: LitMethodKind::Method,
    });

    // Trailing `nonStaticNum = 4` (pairs 0..4 are instance; pair 4 is static) followed by
    // trailing sendable field-layout `LiteralBufferRef`.
    let non_static_num = f.m.consts.intern(Const::Int32(4));
    let sym_layout_field = f.m.sym.intern("sendableLayoutOnlyField");
    let c_layout_field = f.m.consts.intern(Const::String(sym_layout_field));
    let c_layout_mask = f.m.consts.intern(Const::Int32(1));
    let layout_arr =
        f.m.consts
            .intern(Const::ArrayLiteral(vec![c_layout_field, c_layout_mask]));
    let layout_ref = f.m.consts.push(Const::LiteralBufferRef(layout_arr));

    let raw_members = f.m.consts.intern(Const::ArrayLiteral(vec![
        k_field_tag,
        v_field_data,
        k_val,
        m_get,
        aff_0,
        k_val,
        m_set,
        aff_1,
        k_inst,
        m_inst,
        aff_2,
        k_stat,
        m_stat,
        aff_0,
        non_static_num,
        layout_ref,
    ]));
    let wrapped_once = f.m.consts.push(Const::LiteralBufferRef(raw_members));
    let wrapped_members = f.m.consts.push(Const::LiteralBufferRef(wrapped_once));

    let cls_v = f.emit_val(
        gbb,
        Op::DefineSendableClass(Box::new(DefineClassData {
            ctor: ctor_fid,
            heritage: None,
            members: wrapped_members,
            // Leave `member_attrs` empty so `nonStaticNum` after stripping `layout_ref`
            // governs instance vs static placement.
            member_attrs: Vec::new(),
            count: 0,
        })),
        10,
    );
    // Load the stripped layout-field string via `LoadConst` (`force_ident = false`) so we can
    // confirm `pool.rs` leaves stripped sendable field-layout descriptors as plain strings, while
    // `k_field_tag` and `v_field_data` are materialized directly by `lower_define_class`.
    let _ = f.emit_val(gbb, Op::LoadConst(c_layout_field), 11);
    f.emit_void(gbb, Op::Return { value: Some(cls_v) }, 12);

    let dec = lower_and_decode(&f.m);

    // Verify `module_lower.rs` marked all 4 callable members non-constructible and constructor call-prohibited.
    assert_eq!(
        dec.functions[ctor_fid.index()].flags.prohibit_invoke,
        ProhibitInvoke::ProhibitCall
    );
    for m_fid in [get_fid, set_fid, inst_fid, stat_fid] {
        assert_eq!(
            dec.functions[m_fid.index()].flags.prohibit_invoke,
            ProhibitInvoke::ProhibitConstruct,
            "member {m_fid:?} must prohibit construct"
        );
    }

    // Verify `calls_cls.rs` emitted `CreateBaseClass`, 1 enumerable prototype data property,
    // 2 non-enumerable prototype accessors, 1 non-enumerable prototype method, and 1 non-enumerable
    // static method on the constructor closure in exact buffer order.
    let g_ops: Vec<&HbcOp> = dec.functions[gfid.index()]
        .instructions
        .iter()
        .map(|i| &i.op)
        .collect();
    let (cls_reg, home_reg) = g_ops
        .iter()
        .find_map(|op| match **op {
            HbcOp::CreateBaseClass {
                dst_closure,
                dst_home_obj,
                ..
            } => Some((dst_closure, dst_home_obj)),
            _ => None,
        })
        .expect("expected CreateBaseClass");

    let mut undef_regs = Vec::new();
    let mut accessor_ops = Vec::new();
    let mut own_by_val_ops = Vec::new();
    let mut member_event_kinds = Vec::new();
    for op in &g_ops {
        match **op {
            HbcOp::LoadConstUndefined { dst } => undef_regs.push(dst),
            HbcOp::DefineOwnGetterSetterByVal {
                obj,
                getter,
                setter,
                enumerable,
                ..
            } => {
                assert_eq!(enumerable, 0, "class accessors must be non-enumerable");
                accessor_ops.push((obj, getter, setter));
                member_event_kinds.push(("accessor", obj, enumerable));
            }
            HbcOp::DefineOwnByVal {
                obj, enumerable, ..
            } => {
                own_by_val_ops.push((obj, enumerable));
                member_event_kinds.push(("own", obj, enumerable));
            }
            _ => {}
        }
    }
    assert_eq!(accessor_ops.len(), 2, "expected getter + setter accessors");
    assert_eq!(accessor_ops[0].0, home_reg, "getter installs on prototype");
    assert!(
        undef_regs.contains(&accessor_ops[0].2) && accessor_ops[0].1 != accessor_ops[0].2,
        "first accessor must bind getter with undefined setter"
    );
    assert_eq!(accessor_ops[1].0, home_reg, "setter installs on prototype");
    assert!(
        undef_regs.contains(&accessor_ops[1].1) && accessor_ops[1].1 != accessor_ops[1].2,
        "second accessor must bind setter with undefined getter"
    );
    assert_eq!(
        own_by_val_ops,
        vec![(home_reg, 1), (home_reg, 0), (cls_reg, 0)],
        "leading fieldTag data pair must install enumerable=1 on prototype, while methods keep enumerable=0"
    );
    assert_eq!(
        member_event_kinds,
        vec![
            ("own", home_reg, 1),
            ("accessor", home_reg, 0),
            ("accessor", home_reg, 0),
            ("own", home_reg, 0),
            ("own", cls_reg, 0),
        ],
        "class member installation must preserve buffer order across data, accessors, and methods"
    );

    // Verify `pool.rs` marked class member keys (including the leading non-method data pair key)
    // as `Identifier`s through `LiteralBufferRef`, without marking data values or stripped layout strings.
    for ident_key in ["fieldTag", "val", "instRun", "statBuild"] {
        assert_eq!(
            string_is_identifier(&dec, ident_key),
            Some(true),
            "class member key `{ident_key}` must be marked StringKind::Identifier"
        );
    }
    assert_eq!(
        string_is_identifier(&dec, "plain_data_payload"),
        Some(false),
        "non-key data value must remain StringKind::String"
    );
    assert_eq!(
        string_is_identifier(&dec, "sendableLayoutOnlyField"),
        Some(false),
        "stripped sendable field-layout descriptor string must remain StringKind::String"
    );
}

#[test]
fn object_literal_class_members_lower_methods_accessors_duplicate_home_sites_and_identifiers() {
    let mut f = ClassLowerFixture::new();
    let (gfid, gbb, _) = f.add_func("global", FuncRole::ModuleInit, FunctionKind::Function, 0);
    let (ctor_fid, ctor_bb, ctor_p) =
        f.add_func("ObjClass", FuncRole::Normal, FunctionKind::Constructor, 0);
    f.emit_void(
        ctor_bb,
        Op::Return {
            value: Some(ctor_p[0]),
        },
        1,
    );

    // Shared method referenced twice in `ObjectLiteral` (once instance, once static) using `LoadSuper`
    // to verify duplicate `home_bound_sites` counting preserves `has_home_obj`.
    let (shared_fid, shared_bb, shared_p) =
        f.add_func("sharedSuper", FuncRole::Normal, FunctionKind::Function, 0);
    let sup_prop = f.m.sym.intern("inherited");
    let sup_val = f.emit_val(
        shared_bb,
        Op::LoadSuper {
            key: SuperKey::Name(sup_prop),
            this_value: shared_p[0],
        },
        2,
    );
    f.emit_void(
        shared_bb,
        Op::Return {
            value: Some(sup_val),
        },
        2,
    );

    let (sget_fid, sget_bb, _) =
        f.add_func("staticGetter", FuncRole::Normal, FunctionKind::Getter, 0);
    f.ret_int(sget_bb, 77, 3);

    let k_data =
        f.m.consts
            .intern(Const::String(f.m.sym.intern("objOnlyDataKey")));
    let v_data =
        f.m.consts
            .intern(Const::String(f.m.sym.intern("objOnlyDataVal")));
    let k_proto =
        f.m.consts
            .intern(Const::String(f.m.sym.intern("protoWork")));
    let m_shared = f.m.consts.intern(Const::MethodRef {
        func: shared_fid,
        kind: LitMethodKind::Method,
    });
    let k_sget =
        f.m.consts
            .intern(Const::String(f.m.sym.intern("staticGetterProp")));
    let m_sget = f.m.consts.intern(Const::MethodRef {
        func: sget_fid,
        kind: LitMethodKind::Getter,
    });
    let k_salias =
        f.m.consts
            .intern(Const::String(f.m.sym.intern("staticWorkAlias")));

    let obj_members = f.m.consts.intern_object([
        ObjectEntry {
            key: k_data,
            value: v_data,
        },
        ObjectEntry {
            key: k_proto,
            value: m_shared,
        },
        ObjectEntry {
            key: k_sget,
            value: m_sget,
        },
        ObjectEntry {
            key: k_salias,
            value: m_shared,
        },
    ]);

    let cls_v = f.emit_val(
        gbb,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: ctor_fid,
            heritage: None,
            members: obj_members,
            member_attrs: vec![
                MemberAttrs {
                    is_static: false,
                    kind: FunctionKind::Function,
                },
                MemberAttrs {
                    is_static: false,
                    kind: FunctionKind::Function,
                },
                MemberAttrs {
                    is_static: true,
                    kind: FunctionKind::Getter,
                },
                MemberAttrs {
                    is_static: true,
                    kind: FunctionKind::Function,
                },
            ],
            count: 0,
        })),
        6,
    );
    f.emit_void(gbb, Op::Return { value: Some(cls_v) }, 8);

    let dec = lower_and_decode(&f.m);

    assert_eq!(
        dec.functions[shared_fid.index()].flags.prohibit_invoke,
        ProhibitInvoke::ProhibitConstruct
    );
    assert_eq!(
        dec.functions[sget_fid.index()].flags.prohibit_invoke,
        ProhibitInvoke::ProhibitConstruct
    );

    let g_ops: Vec<&HbcOp> = dec.functions[gfid.index()]
        .instructions
        .iter()
        .map(|i| &i.op)
        .collect();
    let (cls_reg, home_reg) = g_ops
        .iter()
        .find_map(|op| match **op {
            HbcOp::CreateBaseClass {
                dst_closure,
                dst_home_obj,
                ..
            } => Some((dst_closure, dst_home_obj)),
            _ => None,
        })
        .expect("expected CreateBaseClass");

    let accessor_targets: Vec<_> = g_ops
        .iter()
        .filter_map(|op| match **op {
            HbcOp::DefineOwnGetterSetterByVal { obj, .. } => Some(obj),
            _ => None,
        })
        .collect();
    let own_by_val_ops: Vec<_> = g_ops
        .iter()
        .filter_map(|op| match **op {
            HbcOp::DefineOwnByVal {
                obj, enumerable, ..
            } => Some((obj, enumerable)),
            _ => None,
        })
        .collect();
    let home_env_stores: Vec<_> = g_ops
        .iter()
        .filter_map(|op| match **op {
            HbcOp::StoreToEnvironment { slot: 1, value, .. } => Some(value),
            _ => None,
        })
        .collect();

    assert_eq!(accessor_targets, vec![cls_reg]);
    assert_eq!(
        own_by_val_ops,
        vec![(home_reg, 1), (home_reg, 0), (cls_reg, 0)]
    );
    assert_eq!(
        home_env_stores,
        vec![home_reg, cls_reg],
        "duplicate home-bound occurrences must each bind their respective home object"
    );

    for ident_key in [
        "objOnlyDataKey",
        "protoWork",
        "staticGetterProp",
        "staticWorkAlias",
    ] {
        assert_eq!(
            string_is_identifier(&dec, ident_key),
            Some(true),
            "ObjectLiteral class member key `{ident_key}` must be marked StringKind::Identifier"
        );
    }
    assert_eq!(
        string_is_identifier(&dec, "objOnlyDataVal"),
        Some(false),
        "ObjectLiteral non-method data value must remain StringKind::String"
    );
}

#[test]
fn conflicting_member_attrs_kind_overrides_lit_method_kind_getter_with_define_own_by_val() {
    let mut f = ClassLowerFixture::new();
    let (gfid, gbb, _) = f.add_func("global", FuncRole::ModuleInit, FunctionKind::Function, 0);
    let (ctor_fid, ctor_bb, ctor_p) = f.add_func(
        "OverrideCls",
        FuncRole::Normal,
        FunctionKind::Constructor,
        0,
    );
    f.emit_void(
        ctor_bb,
        Op::Return {
            value: Some(ctor_p[0]),
        },
        1,
    );

    let (fn_vs_get_fid, fn_vs_get_bb, _) =
        f.add_func("plainOverGetter", FuncRole::Normal, FunctionKind::Getter, 0);
    f.ret_int(fn_vs_get_bb, 11, 2);

    let (fn_vs_set_fid, fn_vs_set_bb, p_set) =
        f.add_func("plainOverSetter", FuncRole::Normal, FunctionKind::Setter, 1);
    f.emit_void(
        fn_vs_set_bb,
        Op::Return {
            value: Some(p_set[1]),
        },
        3,
    );

    // Raw `Const::MethodRef` carries `LitMethodKind::Getter` and `LitMethodKind::Setter`,
    // while `MemberAttrs::kind` authoritatively specifies `FunctionKind::Function`.
    let k_a =
        f.m.consts
            .intern(Const::String(f.m.sym.intern("asPlainMethod")));
    let m_a = f.m.consts.intern(Const::MethodRef {
        func: fn_vs_get_fid,
        kind: LitMethodKind::Getter,
    });
    let k_b =
        f.m.consts
            .intern(Const::String(f.m.sym.intern("asStaticPlainMethod")));
    let m_b = f.m.consts.intern(Const::MethodRef {
        func: fn_vs_set_fid,
        kind: LitMethodKind::Setter,
    });
    let members =
        f.m.consts
            .intern(Const::ArrayLiteral(vec![k_a, m_a, k_b, m_b]));

    let cls_v = f.emit_val(
        gbb,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: ctor_fid,
            heritage: None,
            members,
            member_attrs: vec![
                MemberAttrs {
                    is_static: false,
                    kind: FunctionKind::Function,
                },
                MemberAttrs {
                    is_static: true,
                    kind: FunctionKind::Function,
                },
            ],
            count: 0,
        })),
        5,
    );
    f.emit_void(gbb, Op::Return { value: Some(cls_v) }, 6);

    let dec = lower_and_decode(&f.m);
    let g_ops: Vec<&HbcOp> = dec.functions[gfid.index()]
        .instructions
        .iter()
        .map(|i| &i.op)
        .collect();
    let (cls_reg, home_reg) = g_ops
        .iter()
        .find_map(|op| match **op {
            HbcOp::CreateBaseClass {
                dst_closure,
                dst_home_obj,
                ..
            } => Some((dst_closure, dst_home_obj)),
            _ => None,
        })
        .expect("expected CreateBaseClass");

    let accessor_count = g_ops
        .iter()
        .filter(|op| matches!(***op, HbcOp::DefineOwnGetterSetterByVal { .. }))
        .count();
    let own_by_val_targets: Vec<_> = g_ops
        .iter()
        .filter_map(|op| match **op {
            HbcOp::DefineOwnByVal { obj, .. } => Some(obj),
            _ => None,
        })
        .collect();

    assert_eq!(
        accessor_count, 0,
        "authoritative MemberAttrs::kind = FunctionKind::Function must override LitMethodKind::Getter/Setter"
    );
    assert_eq!(own_by_val_targets, vec![home_reg, cls_reg]);
}

#[test]
fn trailing_data_members_overwrite_methods_in_buffer_order_skip_accessor_and_reject_composites() {
    // 1. Trailing instance & static data members overwrite earlier same-key methods in buffer
    //    order, while `Const::Accessor` placeholder slots are skipped cleanly.
    {
        let mut f = ClassLowerFixture::new();
        let (gfid, gbb, _) = f.add_func("global", FuncRole::ModuleInit, FunctionKind::Function, 0);
        let (ctor_fid, ctor_bb, ctor_p) = f.add_func(
            "OverwriteCls",
            FuncRole::Normal,
            FunctionKind::Constructor,
            0,
        );
        f.emit_void(
            ctor_bb,
            Op::Return {
                value: Some(ctor_p[0]),
            },
            1,
        );

        let (proto_fid, proto_bb, _) =
            f.add_func("protoMethod", FuncRole::Normal, FunctionKind::Function, 0);
        f.ret_int(proto_bb, 1, 2);

        let (static_fid, static_bb, _) =
            f.add_func("staticMethod", FuncRole::Normal, FunctionKind::Function, 0);
        f.ret_int(static_bb, 2, 3);

        let k_dup_proto = f.m.consts.intern(Const::String(f.m.sym.intern("dupProto")));
        let m_proto = f.m.consts.intern(Const::MethodRef {
            func: proto_fid,
            kind: LitMethodKind::Method,
        });
        let v_proto_override = f.m.consts.intern(Const::Int32(909));

        let k_acc_placeholder =
            f.m.consts
                .intern(Const::String(f.m.sym.intern("runtimeAccPlaceholder")));
        let v_acc_placeholder = f.m.consts.intern(Const::Accessor(0));

        let k_dup_static =
            f.m.consts
                .intern(Const::String(f.m.sym.intern("dupStatic")));
        let m_static = f.m.consts.intern(Const::MethodRef {
            func: static_fid,
            kind: LitMethodKind::Method,
        });
        let v_static_override =
            f.m.consts
                .intern(Const::String(f.m.sym.intern("static_data_override")));

        // `nonStaticNum = 3` -> pairs 0, 1, 2 on prototype; pairs 3, 4 on constructor.
        let non_static_num = f.m.consts.intern(Const::Int32(3));
        let members = f.m.consts.intern(Const::ArrayLiteral(vec![
            k_dup_proto,
            m_proto,
            k_dup_proto,
            v_proto_override,
            k_acc_placeholder,
            v_acc_placeholder,
            k_dup_static,
            m_static,
            k_dup_static,
            v_static_override,
            non_static_num,
        ]));

        let cls_v = f.emit_val(
            gbb,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: ctor_fid,
                heritage: None,
                members,
                member_attrs: Vec::new(),
                count: 0,
            })),
            6,
        );
        f.emit_void(gbb, Op::Return { value: Some(cls_v) }, 7);

        let dec = lower_and_decode(&f.m);
        let g_ops: Vec<&HbcOp> = dec.functions[gfid.index()]
            .instructions
            .iter()
            .map(|i| &i.op)
            .collect();
        let (cls_reg, home_reg) = g_ops
            .iter()
            .find_map(|op| match **op {
                HbcOp::CreateBaseClass {
                    dst_closure,
                    dst_home_obj,
                    ..
                } => Some((dst_closure, dst_home_obj)),
                _ => None,
            })
            .expect("expected CreateBaseClass");

        #[derive(Clone, Debug, PartialEq, Eq)]
        enum RegTag {
            Closure,
            Int(i32),
            Str(String),
        }

        let mut reg_tags: std::collections::BTreeMap<u32, RegTag> =
            std::collections::BTreeMap::new();
        let mut installs = Vec::new();
        for op in &g_ops {
            match **op {
                HbcOp::CreateClosure { dst, .. } => {
                    reg_tags.insert(dst.0, RegTag::Closure);
                }
                HbcOp::LoadConstInt { dst, value } => {
                    reg_tags.insert(dst.0, RegTag::Int(value));
                }
                HbcOp::LoadConstString { dst, str_id } => {
                    let s = dec.string_lossy(str_id).unwrap_or_default().into_owned();
                    reg_tags.insert(dst.0, RegTag::Str(s));
                }
                HbcOp::DefineOwnGetterSetterByVal { .. } => {
                    panic!("Accessor placeholder must not emit DefineOwnGetterSetterByVal");
                }
                HbcOp::DefineOwnByVal {
                    obj,
                    value,
                    key,
                    enumerable,
                } => {
                    let key_name = match reg_tags.get(&key.0) {
                        Some(RegTag::Str(s)) => s.clone(),
                        other => panic!("expected string key reg, got {other:?}"),
                    };
                    let val_tag = reg_tags
                        .get(&value.0)
                        .cloned()
                        .expect("expected tracked value reg");
                    installs.push((obj, enumerable, key_name, val_tag));
                }
                _ => {}
            }
        }

        assert_eq!(
            installs,
            vec![
                (home_reg, 0, "dupProto".to_owned(), RegTag::Closure),
                (home_reg, 1, "dupProto".to_owned(), RegTag::Int(909)),
                (cls_reg, 0, "dupStatic".to_owned(), RegTag::Closure),
                (
                    cls_reg,
                    1,
                    "dupStatic".to_owned(),
                    RegTag::Str("static_data_override".to_owned()),
                ),
            ],
            "trailing data members must overwrite earlier same-key methods in buffer order while skipping Accessor placeholders"
        );
    }

    // 2. Composite `ArrayLiteral` data value returns `LowerError::UnsupportedInstruction` honestly.
    {
        let mut f = ClassLowerFixture::new();
        let (gfid, gbb, _) = f.add_func("global", FuncRole::ModuleInit, FunctionKind::Function, 0);
        let (ctor_fid, ctor_bb, ctor_p) = f.add_func(
            "BadCompositeCls",
            FuncRole::Normal,
            FunctionKind::Constructor,
            0,
        );
        f.emit_void(
            ctor_bb,
            Op::Return {
                value: Some(ctor_p[0]),
            },
            1,
        );

        let k_arr =
            f.m.consts
                .intern(Const::String(f.m.sym.intern("nestedArr")));
        let c_elem = f.m.consts.intern(Const::Int32(7));
        let v_arr = f.m.consts.intern(Const::ArrayLiteral(vec![c_elem]));
        let members = f.m.consts.intern_object([ObjectEntry {
            key: k_arr,
            value: v_arr,
        }]);

        let cls_v = f.emit_val(
            gbb,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: ctor_fid,
                heritage: None,
                members,
                member_attrs: vec![MemberAttrs {
                    is_static: false,
                    kind: FunctionKind::Function,
                }],
                count: 0,
            })),
            2,
        );
        f.emit_void(gbb, Op::Return { value: Some(cls_v) }, 3);

        assert!(verify_module(&f.m).is_ok());
        let err = lower_to_hbc_v99_with_options(&f.m, &LowerOptions::default())
            .expect_err("composite class data member value must fail closed");
        assert!(
            matches!(
                err,
                LowerError::UnsupportedInstruction { func, ref message }
                    if func == gfid && message.contains("non-scalar class data member value constant")
            ),
            "unexpected error: {err:?}"
        );
    }

    // 3. `Const::Hole` data value also fails closed without leaking `LoadConstEmpty` into properties.
    {
        let mut f = ClassLowerFixture::new();
        let (gfid, gbb, _) = f.add_func("global", FuncRole::ModuleInit, FunctionKind::Function, 0);
        let (ctor_fid, ctor_bb, ctor_p) =
            f.add_func("BadHoleCls", FuncRole::Normal, FunctionKind::Constructor, 0);
        f.emit_void(
            ctor_bb,
            Op::Return {
                value: Some(ctor_p[0]),
            },
            1,
        );

        let k_hole = f.m.consts.intern(Const::String(f.m.sym.intern("holeProp")));
        let v_hole = f.m.consts.intern(Const::Hole);
        let members = f.m.consts.intern_object([ObjectEntry {
            key: k_hole,
            value: v_hole,
        }]);

        let cls_v = f.emit_val(
            gbb,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: ctor_fid,
                heritage: None,
                members,
                member_attrs: Vec::new(),
                count: 0,
            })),
            2,
        );
        f.emit_void(gbb, Op::Return { value: Some(cls_v) }, 3);

        assert!(verify_module(&f.m).is_ok());
        let err = lower_to_hbc_v99_with_options(&f.m, &LowerOptions::default())
            .expect_err("Hole class data member value must fail closed");
        assert!(
            matches!(
                err,
                LowerError::UnsupportedInstruction { func, ref message }
                    if func == gfid && message.contains("non-scalar class data member value constant")
            ),
            "unexpected error: {err:?}"
        );
    }
}
