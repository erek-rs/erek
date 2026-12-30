//! Hermetic L1 integration tests proving bit-exact IR and lowered `.abc` parity
//! (`N20`) when reusing a single [`OptScratch`] across outlier (`> 4,096`
//! instructions) and normal functions (`TryRegion`, `Switch`, `Phi`, `Mov`, and
//! `Dialect::StaticArkTS` fixed-width arithmetic).

use erek_ir::{
    BinOp, Block, BlockId, Catch, ClassData, ClassId, ClassRole, Const, Dialect, Edge, EdgeKind,
    FrameAbi, FuncId, FunctionData, FunctionKind, Inst, InstId, Modifiers, Module, Op, PhiInput,
    Signature, SourceLang, StaticBinOp, StaticCmpOp, StaticCmpTy, StaticScalarTy, StaticTy,
    StaticUnOp, SwitchCase, SwitchData, TryRegion, Ty, Value, ValueDef, ValueId, verify_module,
};
use erek_opt::{OptScratch, optimize_func, optimize_func_with_scratch, optimize_module};

fn add_dyn_func(
    module: &mut Module,
    class_id: ClassId,
    name: &str,
    arity: u16,
) -> (FuncId, BlockId) {
    let sym = module.sym.intern(name);
    let fid = FuncId::new(module.functions.len() as u32);
    let mut f = FunctionData::new(class_id, sym, FunctionKind::Function);
    f.modifiers = Modifiers::PUBLIC | Modifiers::STATIC;
    f.frame_abi = FrameAbi::from_call_type_bits(0);
    for idx in 0..(3 + arity) {
        let pv = ValueId::new(module.values.len() as u32);
        module.values.push(Value {
            def: ValueDef::Param(idx),
            ty: Ty::Any,
        });
        f.params.push(pv);
    }
    let entry = BlockId::new(module.blocks.len() as u32);
    module.blocks.push(Block::default());
    f.blocks.push(entry);
    module.functions.push(f);
    module.classes[class_id.index()].methods.push(fid);
    (fid, entry)
}

fn add_block(module: &mut Module, fid: FuncId, preds: Vec<Edge>) -> BlockId {
    let bb = BlockId::new(module.blocks.len() as u32);
    module.blocks.push(Block {
        preds,
        insts: Vec::new(),
    });
    module.functions[fid.index()].blocks.push(bb);
    bb
}

fn emit_val(module: &mut Module, bb: BlockId, op: Op, ty: Ty) -> (InstId, ValueId) {
    let iid = InstId::new(module.insts.len() as u32);
    let vid = ValueId::new(module.values.len() as u32);
    module.values.push(Value {
        def: ValueDef::Inst(iid),
        ty,
    });
    module.insts.push(Inst {
        op,
        result: Some(vid),
        block: bb,
        loc: None,
    });
    module.blocks[bb.index()].insts.push(iid);
    (iid, vid)
}

fn emit_void(module: &mut Module, bb: BlockId, op: Op) -> InstId {
    let iid = InstId::new(module.insts.len() as u32);
    module.insts.push(Inst {
        op,
        result: None,
        block: bb,
        loc: None,
    });
    module.blocks[bb.index()].insts.push(iid);
    iid
}

#[test]
fn shared_opt_scratch_matches_fresh_per_func_ir_and_abc_bytes_after_outlier_func() {
    let mut module = Module::new();
    let cls_sym = module.sym.intern("LGlobal;");
    let dyn_cid = ClassId::new(0);
    let mut cls = ClassData::new(cls_sym, cls_sym);
    cls.role = ClassRole::Global;
    module.classes.push(cls);

    // 1. Outlier function (> 4,500 instructions & values) exercising Peephole, Sccp, Adce,
    //    CfgSimplify chain contraction, and CopyProp beyond MAX_RETAINED_SCRATCH_CAP (4,096).
    let (f_outlier, out_entry) = add_dyn_func(&mut module, dyn_cid, "outlier_mega", 1);
    let arg0 = module.functions[f_outlier.index()].params[3];
    let c1 = module.consts.intern(Const::number(1.0));
    let c3 = module.consts.intern(Const::number(3.0));
    let (_, mut acc) = emit_val(&mut module, out_entry, Op::LoadConst(c1), Ty::Any);
    let (_, v3) = emit_val(&mut module, out_entry, Op::LoadConst(c3), Ty::Any);
    let mut cur_bb = out_entry;
    for i in 0..1_550u32 {
        let (_, v_add) = emit_val(
            &mut module,
            cur_bb,
            Op::BinaryOp {
                op: BinOp::Add,
                lhs: acc,
                rhs: v3,
            },
            Ty::Any,
        );
        let (_, _v_dead) = emit_val(
            &mut module,
            cur_bb,
            Op::BinaryOp {
                op: BinOp::Sub,
                lhs: v_add,
                rhs: v3,
            },
            Ty::Any,
        );
        let (_, v_mov) = emit_val(&mut module, cur_bb, Op::Mov { src: v_add }, Ty::Any);
        acc = v_mov;
        if i % 310 == 309 {
            let nxt = add_block(
                &mut module,
                f_outlier,
                vec![Edge {
                    from: cur_bb,
                    kind: EdgeKind::Normal,
                }],
            );
            emit_void(&mut module, cur_bb, Op::Branch { dest: nxt });
            cur_bb = nxt;
        }
    }
    let (_, out_res) = emit_val(
        &mut module,
        cur_bb,
        Op::BinaryOp {
            op: BinOp::Add,
            lhs: arg0,
            rhs: acc,
        },
        Ty::Any,
    );
    emit_void(
        &mut module,
        cur_bb,
        Op::Return {
            value: Some(out_res),
        },
    );

    // 2. Normal dynamic function with TryRegion, Switch, diamond Phi, and Mov chain.
    let (f_norm, norm_entry) = add_dyn_func(&mut module, dyn_cid, "after_outlier_try_switch", 1);
    let norm_arg = module.functions[f_norm.index()].params[3];
    let sw_b0 = add_block(
        &mut module,
        f_norm,
        vec![Edge {
            from: norm_entry,
            kind: EdgeKind::Normal,
        }],
    );
    let sw_b1 = add_block(
        &mut module,
        f_norm,
        vec![Edge {
            from: norm_entry,
            kind: EdgeKind::Normal,
        }],
    );
    let catch_bb = add_block(
        &mut module,
        f_norm,
        vec![Edge {
            from: sw_b1,
            kind: EdgeKind::Exceptional,
        }],
    );
    let merge_bb = add_block(
        &mut module,
        f_norm,
        vec![
            Edge {
                from: sw_b0,
                kind: EdgeKind::Normal,
            },
            Edge {
                from: sw_b1,
                kind: EdgeKind::Normal,
            },
            Edge {
                from: catch_bb,
                kind: EdgeKind::Normal,
            },
        ],
    );
    let c_case_a = module.consts.intern(Const::number(11.0));
    let c_case_b = module.consts.intern(Const::number(22.0));
    let (_, v_disc) = emit_val(&mut module, norm_entry, Op::LoadConst(c_case_b), Ty::Any);
    emit_void(
        &mut module,
        norm_entry,
        Op::Switch(Box::new(SwitchData {
            discriminant: v_disc,
            cases: vec![SwitchCase::new(c_case_a, sw_b0)],
            default_dest: sw_b1,
        })),
    );
    let (_, v_dead_arm) = emit_val(&mut module, sw_b0, Op::LoadConst(c_case_a), Ty::Any);
    emit_void(&mut module, sw_b0, Op::Branch { dest: merge_bb });

    let g_name = module.sym.intern("extHook");
    let (_, v_hook) = emit_val(
        &mut module,
        sw_b1,
        Op::TryGetGlobal {
            name: g_name,
            default: None,
        },
        Ty::Any,
    );
    let (_, v_sum) = emit_val(
        &mut module,
        sw_b1,
        Op::BinaryOp {
            op: BinOp::Add,
            lhs: v_hook,
            rhs: norm_arg,
        },
        Ty::Any,
    );
    let (_, v_sum_mov) = emit_val(&mut module, sw_b1, Op::Mov { src: v_sum }, Ty::Any);
    emit_void(&mut module, sw_b1, Op::Branch { dest: merge_bb });

    let exc_param = ValueId::new(module.values.len() as u32);
    module.values.push(Value {
        def: ValueDef::ExceptionParam(catch_bb),
        ty: Ty::Any,
    });
    module.functions[f_norm.index()]
        .try_regions
        .push(TryRegion {
            protected: vec![sw_b1],
            catches: vec![Catch {
                type_class: None,
                handler: catch_bb,
                exception: exc_param,
            }],
        });
    let (_, v_exc_mov) = emit_val(&mut module, catch_bb, Op::Mov { src: exc_param }, Ty::Any);
    emit_void(&mut module, catch_bb, Op::Branch { dest: merge_bb });

    let (_, v_joined) = emit_val(
        &mut module,
        merge_bb,
        Op::Phi {
            entries: vec![
                PhiInput::normal(sw_b0, v_dead_arm),
                PhiInput::normal(sw_b1, v_sum_mov),
                PhiInput::normal(catch_bb, v_exc_mov),
            ],
        },
        Ty::Any,
    );
    emit_void(
        &mut module,
        merge_bb,
        Op::Return {
            value: Some(v_joined),
        },
    );

    assert!(verify_module(&module).is_ok());

    let mut via_opt_module = module.clone();
    assert!(optimize_module(&mut via_opt_module));
    assert!(verify_module(&via_opt_module).is_ok());

    let mut via_shared_scratch = module.clone();
    let mut scratch = OptScratch::default();
    for fi in 0..via_shared_scratch.functions.len() {
        let fid = FuncId::new(fi as u32);
        assert!(optimize_func_with_scratch(
            &mut via_shared_scratch,
            fid,
            &mut scratch
        ));
    }
    assert!(verify_module(&via_shared_scratch).is_ok());

    let mut via_fresh_per_func = module;
    for fi in 0..via_fresh_per_func.functions.len() {
        let fid = FuncId::new(fi as u32);
        assert!(optimize_func(&mut via_fresh_per_func, fid));
    }
    assert!(verify_module(&via_fresh_per_func).is_ok());

    // 100% bit-exact IR and lowered `.abc` byte output across all three strategies.
    assert_eq!(
        format!("{via_opt_module:#?}"),
        format!("{via_fresh_per_func:#?}")
    );
    assert_eq!(
        format!("{via_shared_scratch:#?}"),
        format!("{via_fresh_per_func:#?}")
    );

    let ver = erek_abc::Version::new(12, 0, 6, 0);
    let abc_module =
        erek_abc::encode(&erek_abc_ir::lower::lower_module(&via_opt_module, ver).expect("lower"))
            .expect("encode");
    let abc_scratch = erek_abc::encode(
        &erek_abc_ir::lower::lower_module(&via_shared_scratch, ver).expect("lower"),
    )
    .expect("encode");
    let abc_fresh = erek_abc::encode(
        &erek_abc_ir::lower::lower_module(&via_fresh_per_func, ver).expect("lower"),
    )
    .expect("encode");
    assert_eq!(abc_module, abc_fresh);
    assert_eq!(abc_scratch, abc_fresh);
}

#[test]
fn shared_opt_scratch_preserves_static_arkts_parity_after_outlier_func() {
    let mut module = Module::new();
    module.dialect = Dialect::StaticArkTS;

    let g_sym = module.sym.intern("LETSGLOBAL;");
    let g_cid = ClassId::new(0);
    let mut g_cls = ClassData::new(g_sym, g_sym);
    g_cls.role = ClassRole::Global;
    g_cls.source_lang = SourceLang::ArkTS;
    module.classes.push(g_cls);

    let mk_static_fn = |m: &mut Module, name: &str| -> (FuncId, BlockId, ValueId) {
        let sym = m.sym.intern(name);
        let fid = FuncId::new(m.functions.len() as u32);
        let mut f = FunctionData::new(g_cid, sym, FunctionKind::Function);
        f.dialect = Dialect::StaticArkTS;
        f.modifiers = Modifiers::PUBLIC | Modifiers::STATIC;
        f.frame_abi = FrameAbi::for_static_arkts(true);
        f.sig = Some(Signature {
            param_tys: vec![Ty::Static(StaticTy::I32)],
            return_ty: Some(Ty::Static(StaticTy::I32)),
        });
        let p0 = ValueId::new(m.values.len() as u32);
        m.values.push(Value {
            def: ValueDef::Param(0),
            ty: Ty::Static(StaticTy::I32),
        });
        f.params.push(p0);
        let entry = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        f.blocks.push(entry);
        m.functions.push(f);
        m.classes[g_cid.index()].methods.push(fid);
        (fid, entry, p0)
    };

    // Function 0: StaticArkTS outlier (> 4,500 instructions).
    let (_f0, e0, p0) = mk_static_fn(&mut module, "static_outlier");
    let c2 = module.consts.intern(Const::Int32(2));
    let (_, mut cur_v) = emit_val(
        &mut module,
        e0,
        Op::LoadConst(c2),
        Ty::Static(StaticTy::I32),
    );
    let (_, v_step) = emit_val(
        &mut module,
        e0,
        Op::LoadConst(c2),
        Ty::Static(StaticTy::I32),
    );
    for _ in 0..2_300 {
        let (_, v_next) = emit_val(
            &mut module,
            e0,
            Op::StaticBinary {
                op: StaticBinOp::Add,
                ty: StaticScalarTy::I32,
                lhs: cur_v,
                rhs: v_step,
            },
            Ty::Static(StaticTy::I32),
        );
        let (_, v_copy) = emit_val(
            &mut module,
            e0,
            Op::Mov { src: v_next },
            Ty::Static(StaticTy::I32),
        );
        cur_v = v_copy;
    }
    let (_, v_f0_out) = emit_val(
        &mut module,
        e0,
        Op::StaticBinary {
            op: StaticBinOp::Add,
            ty: StaticScalarTy::I32,
            lhs: p0,
            rhs: cur_v,
        },
        Ty::Static(StaticTy::I32),
    );
    emit_void(
        &mut module,
        e0,
        Op::Return {
            value: Some(v_f0_out),
        },
    );

    // Function 1: StaticArkTS casts, comparisons, diamond Phi, and zero-divisor preservation.
    let (f1, e1, p1) = mk_static_fn(&mut module, "static_followup");
    let b_true = add_block(
        &mut module,
        f1,
        vec![Edge {
            from: e1,
            kind: EdgeKind::Normal,
        }],
    );
    let b_false = add_block(
        &mut module,
        f1,
        vec![Edge {
            from: e1,
            kind: EdgeKind::Normal,
        }],
    );
    let b_join = add_block(
        &mut module,
        f1,
        vec![
            Edge {
                from: b_true,
                kind: EdgeKind::Normal,
            },
            Edge {
                from: b_false,
                kind: EdgeKind::Normal,
            },
        ],
    );
    let c_min = module.consts.intern(Const::Int32(i32::MIN as u32));
    let c_neg1 = module.consts.intern(Const::Int32((-1i32) as u32));
    let c_zero = module.consts.intern(Const::Int32(0));
    let (_, vmin) = emit_val(
        &mut module,
        e1,
        Op::LoadConst(c_min),
        Ty::Static(StaticTy::I32),
    );
    let (_, vneg1) = emit_val(
        &mut module,
        e1,
        Op::LoadConst(c_neg1),
        Ty::Static(StaticTy::I32),
    );
    let (_, vzero) = emit_val(
        &mut module,
        e1,
        Op::LoadConst(c_zero),
        Ty::Static(StaticTy::I32),
    );
    let (_, v_wrap) = emit_val(
        &mut module,
        e1,
        Op::StaticBinary {
            op: StaticBinOp::Rem,
            ty: StaticScalarTy::I32,
            lhs: vmin,
            rhs: vneg1,
        },
        Ty::Static(StaticTy::I32),
    );
    let (_, v_not) = emit_val(
        &mut module,
        e1,
        Op::StaticUnary {
            op: StaticUnOp::BitNot,
            ty: StaticScalarTy::I32,
            src: v_wrap,
        },
        Ty::Static(StaticTy::I32),
    );
    let (_, v_f64) = emit_val(
        &mut module,
        e1,
        Op::StaticCast {
            from: StaticScalarTy::I32,
            to: StaticScalarTy::F64,
            src: v_not,
        },
        Ty::Static(StaticTy::F64),
    );
    let (_, v_back) = emit_val(
        &mut module,
        e1,
        Op::StaticCast {
            from: StaticScalarTy::F64,
            to: StaticScalarTy::I32,
            src: v_f64,
        },
        Ty::Static(StaticTy::I32),
    );
    let (_, v_lt) = emit_val(
        &mut module,
        e1,
        Op::StaticCompare {
            op: StaticCmpOp::Lt,
            ty: StaticCmpTy::I32,
            lhs: v_back,
            rhs: vzero,
        },
        Ty::Static(StaticTy::U1),
    );
    emit_void(
        &mut module,
        e1,
        Op::CondBranch {
            cond: v_lt,
            true_dest: b_true,
            false_dest: b_false,
        },
    );
    // Unused division by zero in live arm MUST survive ADCE (may_throw ArithmeticError)!
    let (trap_iid, _) = emit_val(
        &mut module,
        b_true,
        Op::StaticBinary {
            op: StaticBinOp::Div,
            ty: StaticScalarTy::I32,
            lhs: p1,
            rhs: vzero,
        },
        Ty::Static(StaticTy::I32),
    );
    emit_void(&mut module, b_true, Op::Branch { dest: b_join });
    emit_void(&mut module, b_false, Op::Branch { dest: b_join });
    let (_, v_phi) = emit_val(
        &mut module,
        b_join,
        Op::Phi {
            entries: vec![
                PhiInput::normal(b_true, p1),
                PhiInput::normal(b_false, vzero),
            ],
        },
        Ty::Static(StaticTy::I32),
    );
    emit_void(&mut module, b_join, Op::Return { value: Some(v_phi) });

    assert!(verify_module(&module).is_ok());

    let mut m_shared = module.clone();
    assert!(optimize_module(&mut m_shared));
    assert!(verify_module(&m_shared).is_ok());

    let mut m_fresh = module;
    let mut scratch = OptScratch::new();
    let _ = optimize_func_with_scratch(&mut m_fresh, FuncId::new(0), &mut scratch);
    let _ = optimize_func(&mut m_fresh, f1);
    assert!(verify_module(&m_fresh).is_ok());

    assert_eq!(format!("{m_shared:#?}"), format!("{m_fresh:#?}"));
    let trap_alive = m_shared.functions[f1.index()]
        .blocks
        .iter()
        .any(|&bb| m_shared.blocks[bb.index()].insts.contains(&trap_iid));
    assert!(
        trap_alive,
        "static zero-divisor trap must survive optimization"
    );
}

#[test]
fn empty_jump_v4_converging_phi_guard_scales_and_preserves_semantics_at_512x512() {
    let build_v4_512 = |all_agree: bool| -> (Module, FuncId, BlockId, BlockId) {
        let mut m = Module::new();
        let cls_sym = m.sym.intern("LV4Guard;");
        let cid = ClassId::new(0);
        let mut cls = ClassData::new(cls_sym, cls_sym);
        cls.role = ClassRole::Global;
        m.classes.push(cls);

        let (fid, entry) = add_dyn_func(&mut m, cid, "v4_512x512", 3);
        let p_disc = m.functions[fid.index()].params[3];
        let p_cond = m.functions[fid.index()].params[4];
        let p_x = m.functions[fid.index()].params[5];

        let mut vals = Vec::with_capacity(512);
        for k in 0..512u32 {
            let ck = m.consts.intern(Const::Int32(k));
            let (_, vk_c) = emit_val(&mut m, entry, Op::LoadConst(ck), Ty::Any);
            let (_, vk) = emit_val(
                &mut m,
                entry,
                Op::BinaryOp {
                    op: BinOp::Add,
                    lhs: p_x,
                    rhs: vk_c,
                },
                Ty::Any,
            );
            vals.push(vk);
        }
        let (_, disagree_val) = emit_val(
            &mut m,
            entry,
            Op::BinaryOp {
                op: BinOp::Sub,
                lhs: p_x,
                rhs: p_disc,
            },
            Ty::Any,
        );

        let mut preds_j = Vec::with_capacity(512);
        for _ in 0..512 {
            let p_bb = add_block(
                &mut m,
                fid,
                vec![Edge {
                    from: entry,
                    kind: EdgeKind::Normal,
                }],
            );
            preds_j.push(p_bb);
        }

        let j_bb = add_block(
            &mut m,
            fid,
            preds_j
                .iter()
                .map(|&from| Edge {
                    from,
                    kind: EdgeKind::Normal,
                })
                .collect(),
        );
        let t_bb = add_block(
            &mut m,
            fid,
            vec![
                Edge {
                    from: j_bb,
                    kind: EdgeKind::Normal,
                },
                Edge {
                    from: preds_j[0],
                    kind: EdgeKind::Normal,
                },
            ],
        );

        let mut cases = Vec::with_capacity(511);
        for (k, &p_bb) in preds_j[..511].iter().enumerate() {
            let ck = m.consts.intern(Const::Int32(k as u32));
            cases.push(SwitchCase::new(ck, p_bb));
        }
        emit_void(
            &mut m,
            entry,
            Op::Switch(Box::new(SwitchData {
                discriminant: p_disc,
                cases,
                default_dest: preds_j[511],
            })),
        );

        // P_0 converges on both J (`true_dest`) and T (`false_dest`); P_1..P_511 jump to J.
        emit_void(
            &mut m,
            preds_j[0],
            Op::CondBranch {
                cond: p_cond,
                true_dest: j_bb,
                false_dest: t_bb,
            },
        );
        for &p_bb in &preds_j[1..] {
            // Keep P_1..P_511 non-empty so only `j_bb` is an empty-jump candidate.
            let _ = emit_val(
                &mut m,
                p_bb,
                Op::BinaryOp {
                    op: BinOp::Add,
                    lhs: p_x,
                    rhs: p_cond,
                },
                Ty::Any,
            );
            emit_void(&mut m, p_bb, Op::Branch { dest: j_bb });
        }

        // Empty jump block `J -> T`.
        emit_void(&mut m, j_bb, Op::Branch { dest: t_bb });

        // 512 phis on T: first 511 agree on J vs P_0; 512th agrees iff `all_agree`.
        let mut phi_results = Vec::with_capacity(512);
        for (k, &vk) in vals.iter().enumerate() {
            let p0_val = if k == 511 && !all_agree {
                disagree_val
            } else {
                vk
            };
            let (_, phi_v) = emit_val(
                &mut m,
                t_bb,
                Op::Phi {
                    entries: vec![
                        PhiInput::normal(j_bb, vk),
                        PhiInput::normal(preds_j[0], p0_val),
                    ],
                },
                Ty::Any,
            );
            phi_results.push(phi_v);
        }
        let mut acc = phi_results[0];
        for &pv in &phi_results[1..] {
            let (_, sum) = emit_val(
                &mut m,
                t_bb,
                Op::BinaryOp {
                    op: BinOp::Add,
                    lhs: acc,
                    rhs: pv,
                },
                Ty::Any,
            );
            acc = sum;
        }
        emit_void(&mut m, t_bb, Op::Return { value: Some(acc) });
        (m, fid, j_bb, t_bb)
    };

    // Case 1: first 511 phis agree, 512th phi disagrees -> V4 MUST preserve `j_bb`!
    let (m_disagree, fid_d, j_disagree, t_disagree) = build_v4_512(false);
    assert!(verify_module(&m_disagree).is_ok());

    let mut scratch = OptScratch::new();
    let mut m_disagree_scratch = m_disagree.clone();
    let _ = optimize_func_with_scratch(&mut m_disagree_scratch, fid_d, &mut scratch);
    assert!(verify_module(&m_disagree_scratch).is_ok());
    assert!(
        m_disagree_scratch.functions[fid_d.index()]
            .blocks
            .contains(&j_disagree),
        "V4 guard must preserve empty jump J when 512th phi disagrees"
    );
    assert_eq!(m_disagree_scratch.blocks[t_disagree.index()].preds.len(), 2);

    let mut m_disagree_fresh = m_disagree;
    let _ = optimize_func(&mut m_disagree_fresh, fid_d);
    assert!(verify_module(&m_disagree_fresh).is_ok());
    assert_eq!(
        format!("{m_disagree_scratch:#?}"),
        format!("{m_disagree_fresh:#?}")
    );

    // Case 2: all 512 phis agree -> `j_bb` MUST be threaded/eliminated into T!
    let (m_agree, fid_a, j_agree, t_agree) = build_v4_512(true);
    assert!(verify_module(&m_agree).is_ok());

    let mut m_agree_scratch = m_agree.clone();
    assert!(optimize_func_with_scratch(
        &mut m_agree_scratch,
        fid_a,
        &mut scratch
    ));
    assert!(verify_module(&m_agree_scratch).is_ok());
    assert!(
        !m_agree_scratch.functions[fid_a.index()]
            .blocks
            .contains(&j_agree),
        "empty jump J must be eliminated when all 512 converging phis agree"
    );
    assert_eq!(m_agree_scratch.blocks[t_agree.index()].preds.len(), 512);

    let mut m_agree_fresh = m_agree;
    assert!(optimize_func(&mut m_agree_fresh, fid_a));
    assert!(verify_module(&m_agree_fresh).is_ok());
    assert_eq!(
        format!("{m_agree_scratch:#?}"),
        format!("{m_agree_fresh:#?}")
    );
}
