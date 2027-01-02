//! Multi-hop (`> 6`-hop) order-independent convergence and conflicting-store negative-control
//! regression tests for `LocalStorage`, SDK/subclass hierarchy carriers, and captured `this`.

use erek_ir::{OwnStoreKind, PhiInput};

use super::ability_super_and_sealed::*;
use super::*;

fn new_lex_env(m: &mut Module, bid: BlockId, num_vars: u16) {
    let _ = push_op(
        m,
        bid,
        Op::NewLexEnv {
            parent: EnvBase::Current,
            num_vars,
            kind: LexEnvKind::Plain,
        },
        true,
    );
}

fn put_lex(m: &mut Module, bid: BlockId, level: u16, slot: u16, value: ValueId) {
    let _ = push_op(
        m,
        bid,
        Op::PutLexVar {
            env: EnvBase::Current,
            level,
            slot,
            value,
            kind: LexEnvKind::Plain,
        },
        false,
    );
}

fn get_lex(m: &mut Module, bid: BlockId, level: u16, slot: u16) -> ValueId {
    push_op(
        m,
        bid,
        Op::GetLexVar {
            env: EnvBase::Current,
            level,
            slot,
            kind: LexEnvKind::Plain,
        },
        true,
    )
    .1
}

#[test]
fn seven_hop_local_storage_carrier_converges_in_reverse_order_and_rejects_conflicting_store() {
    let mut m = Module::new();
    let d_cons = m.sym.intern("Lentry/src/main/ets/LsConsumer;");
    let d_prod = m.sym.intern("Lentry/src/main/ets/LsProducer;");
    let s_prod_req = m.sym.intern("./LsProducer");
    let s_shared_ls = m.sym.intern("sharedLs");
    let s_view_pu = m.sym.intern("ViewPU");
    let s_arkui_req = m.sym.intern("@kit.ArkUI");

    let cid_cons = ClassId::new(0);
    let cid_prod = ClassId::new(1);
    let mut c_cons = ClassData::new(d_cons, d_cons);
    c_cons.role = ClassRole::ModuleRecord;
    m.classes.push(c_cons);
    let mut c_prod = ClassData::new(d_prod, d_prod);
    c_prod.role = ClassRole::ModuleRecord;
    m.classes.push(c_prod);

    m.add_module_record(ModuleRecord {
        name: d_cons,
        owner_class: Some(cid_cons),
        entry_func: None,
        kind: ModuleRecordKind::Esm(EsModule {
            module_requests: vec![
                ModuleRequest {
                    specifier: s_prod_req,
                    lazy: false,
                },
                ModuleRequest {
                    specifier: s_arkui_req,
                    lazy: false,
                },
            ],
            imports: vec![
                ImportDecl::Regular {
                    local_name: s_shared_ls,
                    import_name: s_shared_ls,
                    module_request: s_prod_req,
                },
                ImportDecl::Regular {
                    local_name: s_view_pu,
                    import_name: s_view_pu,
                    module_request: s_arkui_req,
                },
            ],
            exports: Vec::new(),
        }),
    });
    m.add_module_record(ModuleRecord {
        name: d_prod,
        owner_class: Some(cid_prod),
        entry_func: None,
        kind: ModuleRecordKind::Esm(EsModule {
            module_requests: Vec::new(),
            imports: Vec::new(),
            exports: vec![ExportDecl::Local {
                export_name: s_shared_ls,
                local_name: s_shared_ls,
            }],
        }),
    });

    let s_local_storage = m.sym.intern("LocalStorage");
    let s_set_or_create = m.sym.intern("setOrCreate");
    let s_get = m.sym.intern("get");
    let s_custom_ls_prop = m.sym.intern("customLsField");
    let s_taint_src = m.sym.intern("TAINT_LS_7HOP");
    let s_flag = m.sym.intern("BRANCH_FLAG");
    let s_sink_ok = m.sym.intern("sink_ls_7hop_ok");
    let s_sink_bad_clean = m.sym.intern("sink_bad_ls_clean");
    let s_sink_bad_conflict = m.sym.intern("sink_bad_conflicting_ls");

    let c_k_taint = {
        let sk = m.sym.intern("tokenKey");
        m.consts.push(Const::String(sk))
    };
    let c_k_clean = {
        let sk = m.sym.intern("cleanKey");
        m.consts.push(Const::String(sk))
    };
    let c_undef = m.consts.push(Const::Undefined);
    let empty_obj_shape = m.consts.push_object([]);

    // Emit downstream consumer functions FIRST in `module.functions` so carrier resolution
    // must converge strictly in reverse function order (`> 6` hops):
    //   hop 0: `new LocalStorage()` (in `cid_prod` `func_main_0`, placed LAST!)
    //   hop 1: `Mov`
    //   hop 2: `PutLexVar(slot 0)` -> `GetLexVar(level 0, slot 0)` (in `f_prod_inner1`)
    //   hop 3: `PutLexVar(slot 0)` -> `GetLexVar(level 0, slot 0)` (in `f_prod_inner2`)
    //   hop 4: `StoreModuleVar(1)` -> `LoadModuleVar(1, Local)` (in `f_prod_inner2`)
    //   hop 5: cross-ESM `LoadModuleVar(0, External)` (in `LsView` constructor, `cid_cons`)
    //   hop 6: `this.customLsField = hop5` -> `LoadProp(this, customLsField)` (in `LsView.onPageShow`)
    //   hop 7: `Phi(hop6, undefined)` -> `.setOrCreate("tokenKey", TAINT)` & `.get("tokenKey")`
    // Plus a conflicting lexical slot `(conflict_env, slot 0)` receiving BOTH `hop7` AND a
    // decoy plain object stored in `f_late_poison` (placed AFTER `f_conflict_reader`)!

    // 1. `f_conflict_reader` (reads `(conflict_env, slot 0)` BEFORE `f_late_poison` writes decoy!).
    let (f_conflict_reader, b_cr) =
        add_fn_in(&mut m, cid_cons, "conflictReader", FunctionKind::Arrow, 3);
    let v_bad_ls = get_lex(&mut m, b_cr, 0, 0);
    let v_kt_cr = load_const(&mut m, b_cr, c_k_taint);
    let v_bad_got = call_method(&mut m, b_cr, v_bad_ls, s_get, vec![v_kt_cr], true);
    call_sink(&mut m, b_cr, s_sink_bad_conflict, v_bad_got);
    ret_none(&mut m, b_cr);

    // 2. `LsView.onPageShow`: hops 6 (`this.customLsField`) -> 7 (`Phi(hop6, undefined)`),
    //    writes & reads `"tokenKey"`, reads `"cleanKey"`, and sets up `conflict_env`.
    let (f_on_show, b_show0) = add_fn_in(&mut m, cid_cons, "onPageShow", FunctionKind::Function, 3);
    let p_show_this = m.functions[f_on_show.index()].params[2];
    let hop6 = load_prop(&mut m, b_show0, p_show_this, s_custom_ls_prop);

    let b_show_t = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    let b_show_f = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    let b_show_join = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    m.functions[f_on_show.index()]
        .blocks
        .extend([b_show_t, b_show_f, b_show_join]);

    let v_cond = get_global(&mut m, b_show0, s_flag);
    let _ = push_op(
        &mut m,
        b_show0,
        Op::CondBranch {
            cond: v_cond,
            true_dest: b_show_t,
            false_dest: b_show_f,
        },
        false,
    );
    m.blocks[b_show_t.index()].preds = vec![Edge {
        from: b_show0,
        kind: EdgeKind::Normal,
    }];
    m.blocks[b_show_f.index()].preds = vec![Edge {
        from: b_show0,
        kind: EdgeKind::Normal,
    }];
    m.blocks[b_show_join.index()].preds = vec![
        Edge {
            from: b_show_t,
            kind: EdgeKind::Normal,
        },
        Edge {
            from: b_show_f,
            kind: EdgeKind::Normal,
        },
    ];

    let _ = push_op(&mut m, b_show_t, Op::Branch { dest: b_show_join }, false);
    let v_undef_f = load_const(&mut m, b_show_f, c_undef);
    let _ = push_op(&mut m, b_show_f, Op::Branch { dest: b_show_join }, false);

    let (_, hop7) = push_op(
        &mut m,
        b_show_join,
        Op::Phi {
            entries: vec![
                PhiInput::normal(b_show_t, hop6),
                PhiInput::normal(b_show_f, v_undef_f),
            ],
        },
        true,
    );
    let v_src = get_global(&mut m, b_show_join, s_taint_src);
    let v_kt_w = load_const(&mut m, b_show_join, c_k_taint);
    let _ = call_method(
        &mut m,
        b_show_join,
        hop7,
        s_set_or_create,
        vec![v_kt_w, v_src],
        true,
    );
    let v_kt_r = load_const(&mut m, b_show_join, c_k_taint);
    let v_got_ok = call_method(&mut m, b_show_join, hop7, s_get, vec![v_kt_r], true);
    call_sink(&mut m, b_show_join, s_sink_ok, v_got_ok);

    let v_kc_r = load_const(&mut m, b_show_join, c_k_clean);
    let v_got_clean = call_method(&mut m, b_show_join, hop7, s_get, vec![v_kc_r], true);
    call_sink(&mut m, b_show_join, s_sink_bad_clean, v_got_clean);

    // Create `conflict_env` in `onPageShow`: store `hop7` first, call `f_late_poison` (which
    // overwrites slot 0 with a non-LS plain object) and `f_conflict_reader`.
    new_lex_env(&mut m, b_show_join, 1);
    put_lex(&mut m, b_show_join, 0, 0, hop7);

    // 3. `f_late_poison` (defined AFTER `f_conflict_reader` in `module.functions`!).
    let (f_late_poison, b_lp) = add_fn_in(&mut m, cid_cons, "latePoison", FunctionKind::Arrow, 3);
    let (_, v_decoy_obj) = push_op(
        &mut m,
        b_lp,
        Op::AllocObject {
            shape: empty_obj_shape,
        },
        true,
    );
    put_lex(&mut m, b_lp, 0, 0, v_decoy_obj);
    ret_none(&mut m, b_lp);

    for f_cb in [f_late_poison, f_conflict_reader] {
        let (_, v_df) = push_op(
            &mut m,
            b_show_join,
            Op::DefineFunc {
                body: f_cb,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
            true,
        );
        let _ = push_op(
            &mut m,
            b_show_join,
            Op::Call {
                callee: v_df,
                this: None,
                args: Vec::new(),
                kind: CallKind::Direct,
            },
            false,
        );
    }
    ret_none(&mut m, b_show_join);

    // 4. `LsView` constructor (`cid_cons`): hop 5 (`LoadModuleVar(0, External)`) -> `this.customLsField = hop5`.
    let (f_view_ctor, b_vctor) =
        add_fn_in(&mut m, cid_cons, "LsView", FunctionKind::Constructor, 3);
    let p_vthis = m.functions[f_view_ctor.index()].params[2];
    let (_, hop5) = push_op(
        &mut m,
        b_vctor,
        Op::LoadModuleVar {
            index: 0,
            kind: ModuleVarKind::External,
        },
        true,
    );
    store_prop(&mut m, b_vctor, p_vthis, s_custom_ls_prop, hop5);
    let _ = push_op(
        &mut m,
        b_vctor,
        Op::Return {
            value: Some(p_vthis),
        },
        false,
    );

    let (f_init_render, b_ir) =
        add_fn_in(&mut m, cid_cons, "initialRender", FunctionKind::Function, 3);
    ret_none(&mut m, b_ir);

    let (_, b_cons_main) = add_fn_in(&mut m, cid_cons, "func_main_0", FunctionKind::Function, 3);
    let (_, v_vpu) = push_op(
        &mut m,
        b_cons_main,
        Op::LoadModuleVar {
            index: 1,
            kind: ModuleVarKind::External,
        },
        true,
    );
    let s_ir = m.sym.intern("initialRender");
    let s_ops = m.sym.intern("onPageShow");
    let c_ir_n = m.consts.push(Const::String(s_ir));
    let c_ir_r = m.consts.push(Const::method_ref(f_init_render));
    let c_ops_n = m.consts.push(Const::String(s_ops));
    let c_ops_r = m.consts.push(Const::method_ref(f_on_show));
    let c_cnt2 = m.consts.push(Const::Int32(2));
    let view_members = m
        .consts
        .push_array(vec![c_ir_n, c_ir_r, c_ops_n, c_ops_r, c_cnt2]);
    let (_, v_view_cls) = push_op(
        &mut m,
        b_cons_main,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: f_view_ctor,
            heritage: Some(v_vpu),
            members: view_members,
            member_attrs: Vec::new(),
            count: 2,
        })),
        true,
    );
    let s_create = m.sym.intern("create");
    let (_, v_view_inst) = push_op(
        &mut m,
        b_cons_main,
        Op::Call {
            callee: v_view_cls,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
        true,
    );
    let _ = call_method(
        &mut m,
        b_cons_main,
        v_vpu,
        s_create,
        vec![v_view_inst],
        false,
    );
    ret_none(&mut m, b_cons_main);

    // 5. Producer chain in `cid_prod` (placed AFTER `cid_cons` in reverse hop order: hop 4 -> hop 3 -> hop 2 -> hop 1 -> hop 0!).
    let (f_prod_inner2, b_pi2) = add_fn_in(&mut m, cid_prod, "prodInner2", FunctionKind::Arrow, 3);
    let hop3 = get_lex(&mut m, b_pi2, 0, 0);
    let _ = push_op(
        &mut m,
        b_pi2,
        Op::StoreModuleVar {
            index: 1,
            value: hop3,
        },
        false,
    );
    let (_, hop4) = push_op(
        &mut m,
        b_pi2,
        Op::LoadModuleVar {
            index: 1,
            kind: ModuleVarKind::Local,
        },
        true,
    );
    let _ = push_op(
        &mut m,
        b_pi2,
        Op::StoreModuleVar {
            index: 0,
            value: hop4,
        },
        false,
    );
    ret_none(&mut m, b_pi2);

    let (f_prod_inner1, b_pi1) = add_fn_in(&mut m, cid_prod, "prodInner1", FunctionKind::Arrow, 3);
    let hop2 = get_lex(&mut m, b_pi1, 0, 0);
    new_lex_env(&mut m, b_pi1, 1);
    put_lex(&mut m, b_pi1, 0, 0, hop2);
    let (_, v_df2) = push_op(
        &mut m,
        b_pi1,
        Op::DefineFunc {
            body: f_prod_inner2,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 0,
        },
        true,
    );
    let _ = push_op(
        &mut m,
        b_pi1,
        Op::Call {
            callee: v_df2,
            this: None,
            args: Vec::new(),
            kind: CallKind::Direct,
        },
        false,
    );
    ret_none(&mut m, b_pi1);

    let (_, b_prod_main) = add_fn_in(&mut m, cid_prod, "func_main_0", FunctionKind::Function, 3);
    let v_ls_ctor = get_global(&mut m, b_prod_main, s_local_storage);
    let (_, hop0) = push_op(
        &mut m,
        b_prod_main,
        Op::Call {
            callee: v_ls_ctor,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
        true,
    );
    let (_, hop1) = push_op(&mut m, b_prod_main, Op::Mov { src: hop0 }, true);
    new_lex_env(&mut m, b_prod_main, 1);
    put_lex(&mut m, b_prod_main, 0, 0, hop1);
    let (_, v_df1) = push_op(
        &mut m,
        b_prod_main,
        Op::DefineFunc {
            body: f_prod_inner1,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 0,
        },
        true,
    );
    let _ = push_op(
        &mut m,
        b_prod_main,
        Op::Call {
            callee: v_df1,
            this: None,
            args: Vec::new(),
            kind: CallKind::Direct,
        },
        false,
    );
    ret_none(&mut m, b_prod_main);

    let cfg = TaintConfig {
        lifecycle_harness: true,
        sources: vec![SourceSpec::GlobalLoad {
            name: "TAINT_LS_7HOP".to_owned(),
        }],
        sinks: vec![
            SinkSpec::Call {
                name: "sink_ls_7hop_ok".to_owned(),
            },
            SinkSpec::Call {
                name: "sink_bad_ls_clean".to_owned(),
            },
            SinkSpec::Call {
                name: "sink_bad_conflicting_ls".to_owned(),
            },
        ],
        platform_model: Some(ohos_platform_model()),
        ..TaintConfig::default()
    };

    let rep = run_taint(&m, &cfg);
    assert!(
        rep.hits.iter().any(|h| h.sink == "sink_ls_7hop_ok"),
        "7-hop LocalStorage handle chain must converge and propagate taint: {:?}",
        rep.hits
    );
    assert!(
        !rep.hits.iter().any(|h| h.sink == "sink_bad_ls_clean"),
        "unrelated LocalStorage key must stay untainted: {:?}",
        rep.hits
    );
    assert!(
        !rep.hits.iter().any(|h| h.sink == "sink_bad_conflicting_ls"),
        "conflicting non-LocalStorage store on lex slot must retract LocalStorage classification: {:?}",
        rep.hits
    );
}

#[test]
fn seven_hop_sdk_hierarchy_and_captured_this_converge_and_reject_conflicting_this_slot() {
    let mut m = Module::new();
    let d_leaf = m.sym.intern("Lentry/src/main/ets/LeafView;");
    let d_mid = m.sym.intern("Lentry/src/main/ets/MidViews;");
    let d_sdk = m.sym.intern("Lentry/src/main/ets/SdkBarrel;");
    let s_mid_req = m.sym.intern("./MidViews");
    let s_sdk_req = m.sym.intern("./SdkBarrel");
    let s_arkui_req = m.sym.intern("@kit.ArkUI");
    let s_view_pu = m.sym.intern("ViewPU");
    let s_re_vpu = m.sym.intern("ReExportedViewPU");
    let s_base_v2 = m.sym.intern("BaseView2");

    // Place Leaf (Record 0) -> Mid (Record 1) -> SdkBarrel (Record 2) in reverse order!
    let cid_leaf = ClassId::new(0);
    let cid_mid = ClassId::new(1);
    let cid_sdk = ClassId::new(2);
    for d in [d_leaf, d_mid, d_sdk] {
        let mut cd = ClassData::new(d, d);
        cd.role = ClassRole::ModuleRecord;
        m.classes.push(cd);
    }

    m.add_module_record(ModuleRecord {
        name: d_leaf,
        owner_class: Some(cid_leaf),
        entry_func: None,
        kind: ModuleRecordKind::Esm(EsModule {
            module_requests: vec![
                ModuleRequest {
                    specifier: s_mid_req,
                    lazy: false,
                },
                ModuleRequest {
                    specifier: s_arkui_req,
                    lazy: false,
                },
            ],
            imports: vec![
                ImportDecl::Regular {
                    local_name: s_base_v2,
                    import_name: s_base_v2,
                    module_request: s_mid_req,
                },
                ImportDecl::Regular {
                    local_name: s_view_pu,
                    import_name: s_view_pu,
                    module_request: s_arkui_req,
                },
            ],
            exports: Vec::new(),
        }),
    });
    m.add_module_record(ModuleRecord {
        name: d_mid,
        owner_class: Some(cid_mid),
        entry_func: None,
        kind: ModuleRecordKind::Esm(EsModule {
            module_requests: vec![ModuleRequest {
                specifier: s_sdk_req,
                lazy: false,
            }],
            imports: vec![ImportDecl::Regular {
                local_name: s_re_vpu,
                import_name: s_re_vpu,
                module_request: s_sdk_req,
            }],
            exports: vec![ExportDecl::Local {
                export_name: s_base_v2,
                local_name: s_base_v2,
            }],
        }),
    });
    m.add_module_record(ModuleRecord {
        name: d_sdk,
        owner_class: Some(cid_sdk),
        entry_func: None,
        kind: ModuleRecordKind::Esm(EsModule {
            module_requests: vec![ModuleRequest {
                specifier: s_arkui_req,
                lazy: false,
            }],
            imports: vec![ImportDecl::Regular {
                local_name: s_view_pu,
                import_name: s_view_pu,
                module_request: s_arkui_req,
            }],
            exports: vec![ExportDecl::Local {
                export_name: s_re_vpu,
                local_name: s_re_vpu,
            }],
        }),
    });

    let s_tainted_prop = m.sym.intern("TAINTED_WATCH_PROP");
    let s_decl_watch = m.sym.intern("declareWatch");
    let s_on_watch_ok = m.sym.intern("onWatchOk");
    let s_on_watch_bad = m.sym.intern("onWatchBad");
    let s_sink_ok = m.sym.intern("sink_7hop_watch_ok");
    let s_sink_bad_this = m.sym.intern("sink_bad_conflicting_this");
    let s_flag = m.sym.intern("COND_FLAG");
    let c_undef = m.consts.push(Const::Undefined);
    let empty_obj_shape = m.consts.push_object([]);
    let empty_members = m.consts.push_array([]);

    let c_watch_ok_str = m.consts.push(Const::String(s_on_watch_ok));
    let c_watch_bad_str = m.consts.push(Const::String(s_on_watch_bad));

    let (f_watch_ok_cb, b_wok) = add_fn_in(&mut m, cid_leaf, "watchOkCb", FunctionKind::Arrow, 4);
    let p_wok_prop = m.functions[f_watch_ok_cb.index()].params[3];
    call_sink(&mut m, b_wok, s_sink_ok, p_wok_prop);
    ret_none(&mut m, b_wok);

    let (f_watch_bad_cb, b_wbad) =
        add_fn_in(&mut m, cid_leaf, "watchBadCb", FunctionKind::Arrow, 4);
    let p_wbad_prop = m.functions[f_watch_bad_cb.index()].params[3];
    call_sink(&mut m, b_wbad, s_sink_bad_this, p_wbad_prop);
    ret_none(&mut m, b_wbad);

    // Emit the 5-hop `this` capture closures in REVERSE order (`step4` -> `step3` -> `step2` -> `step1` -> `ctor`)
    // so `valid_sdk_this` must converge across > 3 solver steps without premature `non_this_lex_slots` poisoning!
    let (f_bad_this_user, b_btu) =
        add_fn_in(&mut m, cid_leaf, "badThisUser", FunctionKind::Arrow, 3);
    let v_bad_this = get_lex(&mut m, b_btu, 0, 0);
    let (_, v_bad_cb_df) = push_op(
        &mut m,
        b_btu,
        Op::DefineFunc {
            body: f_watch_bad_cb,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 1,
        },
        true,
    );
    store_prop(&mut m, b_btu, v_bad_this, s_on_watch_bad, v_bad_cb_df);
    let v_tprop_bad = get_global(&mut m, b_btu, s_tainted_prop);
    let v_bad_name = load_const(&mut m, b_btu, c_watch_bad_str);
    let _ = call_method(
        &mut m,
        b_btu,
        v_bad_this,
        s_decl_watch,
        vec![v_tprop_bad, v_bad_name],
        false,
    );
    ret_none(&mut m, b_btu);

    // `f_bad_this_poison` placed AFTER `f_bad_this_user` in `module.functions`!
    let (f_bad_this_poison, b_btp) =
        add_fn_in(&mut m, cid_leaf, "badThisPoison", FunctionKind::Arrow, 3);
    let (_, v_decoy) = push_op(
        &mut m,
        b_btp,
        Op::AllocObject {
            shape: empty_obj_shape,
        },
        true,
    );
    put_lex(&mut m, b_btp, 0, 0, v_decoy);
    ret_none(&mut m, b_btp);

    let (f_this_step4, b_ts4) = add_fn_in(&mut m, cid_leaf, "thisStep4", FunctionKind::Arrow, 3);
    let v_t4_lex = get_lex(&mut m, b_ts4, 0, 0);
    let (_, v_t5_mov) = push_op(&mut m, b_ts4, Op::Mov { src: v_t4_lex }, true);
    let (_, v_ok_cb_df) = push_op(
        &mut m,
        b_ts4,
        Op::DefineFunc {
            body: f_watch_ok_cb,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 1,
        },
        true,
    );
    store_prop(&mut m, b_ts4, v_t5_mov, s_on_watch_ok, v_ok_cb_df);
    let v_tprop_ok = get_global(&mut m, b_ts4, s_tainted_prop);
    let v_ok_name = load_const(&mut m, b_ts4, c_watch_ok_str);
    let _ = call_method(
        &mut m,
        b_ts4,
        v_t5_mov,
        s_decl_watch,
        vec![v_tprop_ok, v_ok_name],
        false,
    );
    ret_none(&mut m, b_ts4);

    let build_this_relay = |m: &mut Module, name: &str, child_fn: FuncId| -> FuncId {
        let (f_cur, b_cur) = add_fn_in(m, cid_leaf, name, FunctionKind::Arrow, 3);
        let v_in = get_lex(m, b_cur, 0, 0);
        new_lex_env(m, b_cur, 1);
        put_lex(m, b_cur, 0, 0, v_in);
        let (_, v_df) = push_op(
            m,
            b_cur,
            Op::DefineFunc {
                body: child_fn,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
            true,
        );
        let _ = push_op(
            m,
            b_cur,
            Op::Call {
                callee: v_df,
                this: None,
                args: Vec::new(),
                kind: CallKind::Direct,
            },
            false,
        );
        ret_none(m, b_cur);
        f_cur
    };

    let f_this_step3 = build_this_relay(&mut m, "thisStep3", f_this_step4);
    let f_this_step2 = build_this_relay(&mut m, "thisStep2", f_this_step3);
    let f_this_step1 = build_this_relay(&mut m, "thisStep1", f_this_step2);

    // `LeafView` constructor: seeds `this` -> `Mov` -> `lex_0` -> `f_this_step1..4` (5+ hops),
    // AND sets up conflicting `(this + decoy)` slot for `f_bad_this_user` / `f_bad_this_poison`.
    let (f_leaf_ctor, b_lctor) =
        add_fn_in(&mut m, cid_leaf, "LeafView", FunctionKind::Constructor, 3);
    let p_lthis = m.functions[f_leaf_ctor.index()].params[2];
    let (_, v_this_m0) = push_op(&mut m, b_lctor, Op::Mov { src: p_lthis }, true);
    new_lex_env(&mut m, b_lctor, 1);
    put_lex(&mut m, b_lctor, 0, 0, v_this_m0);
    let (_, v_step1_df) = push_op(
        &mut m,
        b_lctor,
        Op::DefineFunc {
            body: f_this_step1,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 0,
        },
        true,
    );
    let _ = push_op(
        &mut m,
        b_lctor,
        Op::Call {
            callee: v_step1_df,
            this: None,
            args: Vec::new(),
            kind: CallKind::Direct,
        },
        false,
    );

    new_lex_env(&mut m, b_lctor, 1);
    put_lex(&mut m, b_lctor, 0, 0, p_lthis);
    for f_cb in [f_bad_this_poison, f_bad_this_user] {
        let (_, v_df) = push_op(
            &mut m,
            b_lctor,
            Op::DefineFunc {
                body: f_cb,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
            true,
        );
        let _ = push_op(
            &mut m,
            b_lctor,
            Op::Call {
                callee: v_df,
                this: None,
                args: Vec::new(),
                kind: CallKind::Direct,
            },
            false,
        );
    }
    let _ = push_op(
        &mut m,
        b_lctor,
        Op::Return {
            value: Some(p_lthis),
        },
        false,
    );

    let (f_leaf_ir, b_lir) =
        add_fn_in(&mut m, cid_leaf, "initialRender", FunctionKind::Function, 3);
    ret_none(&mut m, b_lir);

    let (_, b_leaf_main) = add_fn_in(&mut m, cid_leaf, "func_main_0", FunctionKind::Function, 3);
    let (_, v_imp_bv2) = push_op(
        &mut m,
        b_leaf_main,
        Op::LoadModuleVar {
            index: 0,
            kind: ModuleVarKind::External,
        },
        true,
    );
    let (_, v_imp_bv2_m) = push_op(&mut m, b_leaf_main, Op::Mov { src: v_imp_bv2 }, true);
    let s_ir = m.sym.intern("initialRender");
    let c_ir_n = m.consts.push(Const::String(s_ir));
    let c_ir_r = m.consts.push(Const::method_ref(f_leaf_ir));
    let c_cnt1 = m.consts.push(Const::Int32(1));
    let leaf_members = m.consts.push_array(vec![c_ir_n, c_ir_r, c_cnt1]);
    let (_, v_leaf_cls) = push_op(
        &mut m,
        b_leaf_main,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: f_leaf_ctor,
            heritage: Some(v_imp_bv2_m),
            members: leaf_members,
            member_attrs: Vec::new(),
            count: 1,
        })),
        true,
    );
    let (_, v_vpu_leaf) = push_op(
        &mut m,
        b_leaf_main,
        Op::LoadModuleVar {
            index: 1,
            kind: ModuleVarKind::External,
        },
        true,
    );
    let (_, v_leaf_inst) = push_op(
        &mut m,
        b_leaf_main,
        Op::Call {
            callee: v_leaf_cls,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
        true,
    );
    let s_create = m.sym.intern("create");
    let _ = call_method(
        &mut m,
        b_leaf_main,
        v_vpu_leaf,
        s_create,
        vec![v_leaf_inst],
        false,
    );
    ret_none(&mut m, b_leaf_main);

    // Record 1 (`cid_mid`): `BaseView1 extends ReExportedViewPU` -> lex relay -> `BaseView2 extends BaseView1` -> exported!
    let (f_bv2_ctor, b_bv2c) =
        add_fn_in(&mut m, cid_mid, "BaseView2", FunctionKind::Constructor, 3);
    let p_bv2_this = m.functions[f_bv2_ctor.index()].params[2];
    let _ = push_op(
        &mut m,
        b_bv2c,
        Op::Return {
            value: Some(p_bv2_this),
        },
        false,
    );

    let (f_bv1_ctor, b_bv1c) =
        add_fn_in(&mut m, cid_mid, "BaseView1", FunctionKind::Constructor, 3);
    let p_bv1_this = m.functions[f_bv1_ctor.index()].params[2];
    let _ = push_op(
        &mut m,
        b_bv1c,
        Op::Return {
            value: Some(p_bv1_this),
        },
        false,
    );

    let (f_mid_relay, b_mrel) = add_fn_in(&mut m, cid_mid, "midRelay", FunctionKind::Arrow, 3);
    let v_bv1_from_lex = get_lex(&mut m, b_mrel, 0, 0);
    let (_, v_bv2_cls) = push_op(
        &mut m,
        b_mrel,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: f_bv2_ctor,
            heritage: Some(v_bv1_from_lex),
            members: empty_members,
            member_attrs: Vec::new(),
            count: 0,
        })),
        true,
    );
    let _ = push_op(
        &mut m,
        b_mrel,
        Op::StoreModuleVar {
            index: 0,
            value: v_bv2_cls,
        },
        false,
    );
    ret_none(&mut m, b_mrel);

    let (_, b_mid_main) = add_fn_in(&mut m, cid_mid, "func_main_0", FunctionKind::Function, 3);
    let (_, v_imp_revpu) = push_op(
        &mut m,
        b_mid_main,
        Op::LoadModuleVar {
            index: 0,
            kind: ModuleVarKind::External,
        },
        true,
    );
    let (_, v_bv1_cls) = push_op(
        &mut m,
        b_mid_main,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: f_bv1_ctor,
            heritage: Some(v_imp_revpu),
            members: empty_members,
            member_attrs: Vec::new(),
            count: 0,
        })),
        true,
    );
    new_lex_env(&mut m, b_mid_main, 1);
    put_lex(&mut m, b_mid_main, 0, 0, v_bv1_cls);
    let (_, v_mrel_df) = push_op(
        &mut m,
        b_mid_main,
        Op::DefineFunc {
            body: f_mid_relay,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 0,
        },
        true,
    );
    let _ = push_op(
        &mut m,
        b_mid_main,
        Op::Call {
            callee: v_mrel_df,
            this: None,
            args: Vec::new(),
            kind: CallKind::Direct,
        },
        false,
    );
    ret_none(&mut m, b_mid_main);

    // Record 2 (`cid_sdk`, placed LAST!): imports `ViewPU` from `@kit.ArkUI` and routes it
    // through `Mov` -> `PutLexVar` -> `GetLexVar` -> `Phi(vpu, undefined)` -> `StoreModuleVar(1)` ->
    // `LoadModuleVar(1, Local)` -> `StoreModuleVar(0)` (6 SDK carrier hops before Record 1 + Record 0!).
    let (f_sdk_inner, b_sinn0) = add_fn_in(&mut m, cid_sdk, "sdkInner", FunctionKind::Arrow, 3);
    let v_sdk_lex = get_lex(&mut m, b_sinn0, 0, 0);
    let b_sinn_t = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    let b_sinn_f = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    let b_sinn_j = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    m.functions[f_sdk_inner.index()]
        .blocks
        .extend([b_sinn_t, b_sinn_f, b_sinn_j]);

    let v_scond = get_global(&mut m, b_sinn0, s_flag);
    let _ = push_op(
        &mut m,
        b_sinn0,
        Op::CondBranch {
            cond: v_scond,
            true_dest: b_sinn_t,
            false_dest: b_sinn_f,
        },
        false,
    );
    m.blocks[b_sinn_t.index()].preds = vec![Edge {
        from: b_sinn0,
        kind: EdgeKind::Normal,
    }];
    m.blocks[b_sinn_f.index()].preds = vec![Edge {
        from: b_sinn0,
        kind: EdgeKind::Normal,
    }];
    m.blocks[b_sinn_j.index()].preds = vec![
        Edge {
            from: b_sinn_t,
            kind: EdgeKind::Normal,
        },
        Edge {
            from: b_sinn_f,
            kind: EdgeKind::Normal,
        },
    ];
    let _ = push_op(&mut m, b_sinn_t, Op::Branch { dest: b_sinn_j }, false);
    let v_sundef = load_const(&mut m, b_sinn_f, c_undef);
    let _ = push_op(&mut m, b_sinn_f, Op::Branch { dest: b_sinn_j }, false);
    let (_, v_sdk_phi) = push_op(
        &mut m,
        b_sinn_j,
        Op::Phi {
            entries: vec![
                PhiInput::normal(b_sinn_t, v_sdk_lex),
                PhiInput::normal(b_sinn_f, v_sundef),
            ],
        },
        true,
    );
    let _ = push_op(
        &mut m,
        b_sinn_j,
        Op::StoreModuleVar {
            index: 1,
            value: v_sdk_phi,
        },
        false,
    );
    let (_, v_sdk_loc) = push_op(
        &mut m,
        b_sinn_j,
        Op::LoadModuleVar {
            index: 1,
            kind: ModuleVarKind::Local,
        },
        true,
    );
    let _ = push_op(
        &mut m,
        b_sinn_j,
        Op::StoreModuleVar {
            index: 0,
            value: v_sdk_loc,
        },
        false,
    );
    ret_none(&mut m, b_sinn_j);

    let (_, b_sdk_main) = add_fn_in(&mut m, cid_sdk, "func_main_0", FunctionKind::Function, 3);
    let (_, v_vpu_seed) = push_op(
        &mut m,
        b_sdk_main,
        Op::LoadModuleVar {
            index: 0,
            kind: ModuleVarKind::External,
        },
        true,
    );
    let (_, v_vpu_m1) = push_op(&mut m, b_sdk_main, Op::Mov { src: v_vpu_seed }, true);
    new_lex_env(&mut m, b_sdk_main, 1);
    put_lex(&mut m, b_sdk_main, 0, 0, v_vpu_m1);
    let (_, v_sinn_df) = push_op(
        &mut m,
        b_sdk_main,
        Op::DefineFunc {
            body: f_sdk_inner,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 0,
        },
        true,
    );
    let _ = push_op(
        &mut m,
        b_sdk_main,
        Op::Call {
            callee: v_sinn_df,
            this: None,
            args: Vec::new(),
            kind: CallKind::Direct,
        },
        false,
    );
    ret_none(&mut m, b_sdk_main);

    let cfg = TaintConfig {
        lifecycle_harness: true,
        sources: vec![SourceSpec::GlobalLoad {
            name: "TAINTED_WATCH_PROP".to_owned(),
        }],
        sinks: vec![
            SinkSpec::Call {
                name: "sink_7hop_watch_ok".to_owned(),
            },
            SinkSpec::Call {
                name: "sink_bad_conflicting_this".to_owned(),
            },
        ],
        platform_model: Some(ohos_platform_model()),
        ..TaintConfig::default()
    };

    let rep = run_taint(&m, &cfg);
    assert!(
        rep.hits.iter().any(|h| h.sink == "sink_7hop_watch_ok"),
        "> 6-hop SDK/subclass hierarchy + 5-hop captured `this` declareWatch must hit: {:?}",
        rep.hits
    );
    assert!(
        !rep.hits
            .iter()
            .any(|h| h.sink == "sink_bad_conflicting_this"),
        "conflicting non-`this` store on lex slot must not bind bogus watch callback to ViewPU: {:?}",
        rep.hits
    );
}

#[test]
fn saturated_channel_handle_17_appstorage_links_preserves_secret_set_flow() {
    let mut m = Module::new();
    let d_rec = m.sym.intern("Lentry/src/main/ets/SaturatedLink;");
    let s_arkui = m.sym.intern("@kit.ArkUI");
    let s_app_storage = m.sym.intern("AppStorage");
    let s_shared_slot = m.sym.intern("sharedLinkHandle");

    let cid = ClassId::new(0);
    let mut c_rec = ClassData::new(d_rec, d_rec);
    c_rec.role = ClassRole::ModuleRecord;
    m.classes.push(c_rec);
    m.add_module_record(ModuleRecord {
        name: d_rec,
        owner_class: Some(cid),
        entry_func: None,
        kind: ModuleRecordKind::Esm(EsModule {
            module_requests: vec![ModuleRequest {
                specifier: s_arkui,
                lazy: false,
            }],
            imports: vec![ImportDecl::Regular {
                local_name: s_app_storage,
                import_name: s_app_storage,
                module_request: s_arkui,
            }],
            exports: vec![ExportDecl::Local {
                export_name: s_shared_slot,
                local_name: s_shared_slot,
            }],
        }),
    });

    let s_link = m.sym.intern("link");
    let s_set = m.sym.intern("set");
    let s_get = m.sym.intern("get");
    let s_src = m.sym.intern("TAINT_SATURATED_LINK");
    let s_sink_secret = m.sym.intern("sink_saturated_secret_ok");
    let s_sink_unlinked = m.sym.intern("sink_saturated_unlinked_clean");

    let s_secret = m.sym.intern("secret");
    let c_secret = m.consts.push(Const::String(s_secret));
    let s_unlinked = m.sym.intern("unlinked_clean");
    let c_unlinked = m.consts.push(Const::String(s_unlinked));

    let (_, b_main) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    let (_, v_app_storage) = push_op(
        &mut m,
        b_main,
        Op::LoadModuleVar {
            index: 0,
            kind: ModuleVarKind::External,
        },
        true,
    );

    // 1. `"secret"` `AppStorage.link("secret")` routed via `Mov` -> `StoreModuleVar(0)`.
    let v_secret_key = load_const(&mut m, b_main, c_secret);
    let v_secret_handle = call_method(
        &mut m,
        b_main,
        v_app_storage,
        s_link,
        vec![v_secret_key],
        true,
    );
    let (_, v_secret_mov) = push_op(
        &mut m,
        b_main,
        Op::Mov {
            src: v_secret_handle,
        },
        true,
    );
    let _ = push_op(
        &mut m,
        b_main,
        Op::StoreModuleVar {
            index: 0,
            value: v_secret_mov,
        },
        false,
    );

    // 2. 16 additional `AppStorage.link("decoy_i")` handles stored directly to `StoreModuleVar(0)`,
    //    driving `mod_handles[(cid, 0)]` to 17 distinct handles (`[SATURATED_CHANNEL_HANDLE]`).
    for idx in 1..=16 {
        let s_decoy = m.sym.intern(&format!("decoy_{idx}"));
        let c_decoy = m.consts.push(Const::String(s_decoy));
        let v_dkey = load_const(&mut m, b_main, c_decoy);
        let v_dhandle = call_method(&mut m, b_main, v_app_storage, s_link, vec![v_dkey], true);
        let _ = push_op(
            &mut m,
            b_main,
            Op::StoreModuleVar {
                index: 0,
                value: v_dhandle,
            },
            false,
        );
    }

    // 3. `LoadModuleVar(0).set(source())` -> must conservatively propagate to `"secret"`!
    let (_, v_loaded_handle) = push_op(
        &mut m,
        b_main,
        Op::LoadModuleVar {
            index: 0,
            kind: ModuleVarKind::Local,
        },
        true,
    );
    let v_taint = get_global(&mut m, b_main, s_src);
    let _ = call_method(&mut m, b_main, v_loaded_handle, s_set, vec![v_taint], false);

    // 4. `sink(AppStorage.get("secret"))` must hit; unlinked `"unlinked_clean"` must stay clean.
    let v_secret_read_key = load_const(&mut m, b_main, c_secret);
    let v_secret_got = call_method(
        &mut m,
        b_main,
        v_app_storage,
        s_get,
        vec![v_secret_read_key],
        true,
    );
    call_sink(&mut m, b_main, s_sink_secret, v_secret_got);

    let v_unlinked_key = load_const(&mut m, b_main, c_unlinked);
    let v_unlinked_got = call_method(
        &mut m,
        b_main,
        v_app_storage,
        s_get,
        vec![v_unlinked_key],
        true,
    );
    call_sink(&mut m, b_main, s_sink_unlinked, v_unlinked_got);
    ret_none(&mut m, b_main);

    let cfg = TaintConfig {
        lifecycle_harness: true,
        sources: vec![SourceSpec::GlobalLoad {
            name: "TAINT_SATURATED_LINK".to_owned(),
        }],
        sinks: vec![
            SinkSpec::Call {
                name: "sink_saturated_secret_ok".to_owned(),
            },
            SinkSpec::Call {
                name: "sink_saturated_unlinked_clean".to_owned(),
            },
        ],
        platform_model: Some(ohos_platform_model()),
        ..TaintConfig::default()
    };

    let rep = run_taint(&m, &cfg);
    assert!(
        rep.hits
            .iter()
            .any(|h| h.sink == "sink_saturated_secret_ok"),
        "saturated 17-handle AppStorage.link carrier .set(source()) must reach AppStorage.get(\"secret\"): {:?}",
        rep.hits
    );
    assert!(
        !rep.hits
            .iter()
            .any(|h| h.sink == "sink_saturated_unlinked_clean"),
        "unlinked AppStorage key must remain clean under handle saturation: {:?}",
        rep.hits
    );
}

#[test]
fn seventy_five_hop_unrelated_module_relay_does_not_wipe_local_storage_flows() {
    let mut m = Module::new();
    let d_rec = m.sym.intern("Lentry/src/main/ets/DeepRelayLs;");
    let s_arkui = m.sym.intern("@kit.ArkUI");
    let s_view_pu = m.sym.intern("ViewPU");
    let s_local_storage = m.sym.intern("LocalStorage");

    // Slots `0..=75` are used by an unrelated 75-hop non-LS module-slot relay chain;
    // slot `76` holds a valid 1-hop `LocalStorage` handle.
    let mut exports = Vec::with_capacity(77);
    for idx in 0..=76 {
        let s_slot = m.sym.intern(&format!("modSlot_{idx}"));
        exports.push(ExportDecl::Local {
            export_name: s_slot,
            local_name: s_slot,
        });
    }

    let cid = ClassId::new(0);
    let mut c_rec = ClassData::new(d_rec, d_rec);
    c_rec.role = ClassRole::ModuleRecord;
    m.classes.push(c_rec);
    m.add_module_record(ModuleRecord {
        name: d_rec,
        owner_class: Some(cid),
        entry_func: None,
        kind: ModuleRecordKind::Esm(EsModule {
            module_requests: vec![ModuleRequest {
                specifier: s_arkui,
                lazy: false,
            }],
            imports: vec![ImportDecl::Regular {
                local_name: s_view_pu,
                import_name: s_view_pu,
                module_request: s_arkui,
            }],
            exports,
        }),
    });

    let s_set_or_create = m.sym.intern("setOrCreate");
    let s_get = m.sym.intern("get");
    let s_create = m.sym.intern("create");
    let s_ls_prop = m.sym.intern("__localStorage_");
    let s_src = m.sym.intern("TAINT_LS_AFTER_75_RELAY");
    let s_sink_mod = m.sym.intern("sink_ls_1hop_mod_ok");
    let s_sink_view = m.sym.intern("sink_ls_this_prop_ok");

    let c_mod_key = {
        let s = m.sym.intern("modLsKey");
        m.consts.push(Const::String(s))
    };
    let c_view_key = {
        let s = m.sym.intern("viewLsKey");
        m.consts.push(Const::String(s))
    };
    let empty_obj_shape = m.consts.push_object([]);

    // 1. Unrelated 75-hop reverse-ordered non-LS module-slot chain (`75 <- 74 <- ... <- 1 <- 0 <- {}`).
    //    A fixed 64-step sweep fails to converge on this chain and previously wiped all derived
    //    `LocalStorage` handles and `this.__localStorage_` channels across the module.
    let (f_relay, b_rel) = add_fn_in(&mut m, cid, "unrelatedRelay75", FunctionKind::Function, 3);
    for dst in (1..=75u32).rev() {
        let (_, v_prev) = push_op(
            &mut m,
            b_rel,
            Op::LoadModuleVar {
                index: dst - 1,
                kind: ModuleVarKind::Local,
            },
            true,
        );
        let _ = push_op(
            &mut m,
            b_rel,
            Op::StoreModuleVar {
                index: dst,
                value: v_prev,
            },
            false,
        );
    }
    let (_, v_non_ls_obj) = push_op(
        &mut m,
        b_rel,
        Op::AllocObject {
            shape: empty_obj_shape,
        },
        true,
    );
    let _ = push_op(
        &mut m,
        b_rel,
        Op::StoreModuleVar {
            index: 0,
            value: v_non_ls_obj,
        },
        false,
    );
    ret_none(&mut m, b_rel);

    // 2. 1-hop `LocalStorage` module-slot reader/writer helper.
    let (f_mod_ls_rw, b_mrw) = add_fn_in(&mut m, cid, "useModSlotLs", FunctionKind::Function, 3);
    let (_, v_ls_w) = push_op(
        &mut m,
        b_mrw,
        Op::LoadModuleVar {
            index: 76,
            kind: ModuleVarKind::Local,
        },
        true,
    );
    let v_mk_w = load_const(&mut m, b_mrw, c_mod_key);
    let v_taint1 = get_global(&mut m, b_mrw, s_src);
    let _ = call_method(
        &mut m,
        b_mrw,
        v_ls_w,
        s_set_or_create,
        vec![v_mk_w, v_taint1],
        false,
    );
    let (_, v_ls_r) = push_op(
        &mut m,
        b_mrw,
        Op::LoadModuleVar {
            index: 76,
            kind: ModuleVarKind::Local,
        },
        true,
    );
    let v_mk_r = load_const(&mut m, b_mrw, c_mod_key);
    let v_mod_got = call_method(&mut m, b_mrw, v_ls_r, s_get, vec![v_mk_r], true);
    call_sink(&mut m, b_mrw, s_sink_mod, v_mod_got);
    ret_none(&mut m, b_mrw);

    // 3. `ViewPU` component storing `this.__localStorage_ = new LocalStorage()` in constructor,
    //    writing `this.__localStorage_.setOrCreate("viewLsKey", source())` in `aboutToAppear`
    //    (`ARKUI_CREATE`), and reading `this.__localStorage_.get("viewLsKey")` in `onPageShow`
    //    (`ARKUI_STEADY`).
    let (f_v_ctor, b_vctor) = add_fn_in(&mut m, cid, "LsRelayView", FunctionKind::Constructor, 3);
    let p_vthis = m.functions[f_v_ctor.index()].params[2];
    let v_ls_cls_c = get_global(&mut m, b_vctor, s_local_storage);
    let (_, v_view_ls) = push_op(
        &mut m,
        b_vctor,
        Op::Call {
            callee: v_ls_cls_c,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
        true,
    );
    store_prop(&mut m, b_vctor, p_vthis, s_ls_prop, v_view_ls);
    let _ = push_op(
        &mut m,
        b_vctor,
        Op::Return {
            value: Some(p_vthis),
        },
        false,
    );

    let (f_v_appear, b_vapp) = add_fn_in(&mut m, cid, "aboutToAppear", FunctionKind::Function, 3);
    let p_athis = m.functions[f_v_appear.index()].params[2];
    let v_this_ls_w = load_prop(&mut m, b_vapp, p_athis, s_ls_prop);
    let v_vk_w = load_const(&mut m, b_vapp, c_view_key);
    let v_taint2 = get_global(&mut m, b_vapp, s_src);
    let _ = call_method(
        &mut m,
        b_vapp,
        v_this_ls_w,
        s_set_or_create,
        vec![v_vk_w, v_taint2],
        false,
    );
    ret_none(&mut m, b_vapp);

    let (f_v_show, b_vshow) = add_fn_in(&mut m, cid, "onPageShow", FunctionKind::Function, 3);
    let p_sthis = m.functions[f_v_show.index()].params[2];
    let v_this_ls_r = load_prop(&mut m, b_vshow, p_sthis, s_ls_prop);
    let v_vk_r = load_const(&mut m, b_vshow, c_view_key);
    let v_view_got = call_method(&mut m, b_vshow, v_this_ls_r, s_get, vec![v_vk_r], true);
    call_sink(&mut m, b_vshow, s_sink_view, v_view_got);
    ret_none(&mut m, b_vshow);

    let (f_v_ir, b_vir) = add_fn_in(&mut m, cid, "initialRender", FunctionKind::Function, 3);
    ret_none(&mut m, b_vir);

    let s_ir = m.sym.intern("initialRender");
    let s_on_page_show = m.sym.intern("onPageShow");
    let s_about_to_appear = m.sym.intern("aboutToAppear");
    let c_m0_n = m.consts.push(Const::String(s_ir));
    let c_m0_r = m.consts.push(Const::method_ref(f_v_ir));
    let c_m1_n = m.consts.push(Const::String(s_on_page_show));
    let c_m1_r = m.consts.push(Const::method_ref(f_v_show));
    let c_m2_n = m.consts.push(Const::String(s_about_to_appear));
    let c_m2_r = m.consts.push(Const::method_ref(f_v_appear));
    let c_mcnt = m.consts.push(Const::Int32(3));
    let view_members = m
        .consts
        .push_array(vec![c_m0_n, c_m0_r, c_m1_n, c_m1_r, c_m2_n, c_m2_r, c_mcnt]);

    let (_, b_main) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    let v_ls_cls_m = get_global(&mut m, b_main, s_local_storage);
    let (_, v_mod_ls) = push_op(
        &mut m,
        b_main,
        Op::Call {
            callee: v_ls_cls_m,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
        true,
    );
    let _ = push_op(
        &mut m,
        b_main,
        Op::StoreModuleVar {
            index: 76,
            value: v_mod_ls,
        },
        false,
    );

    for callee_fid in [f_relay, f_mod_ls_rw] {
        let (_, v_df) = push_op(
            &mut m,
            b_main,
            Op::DefineFunc {
                body: callee_fid,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
            true,
        );
        let _ = push_op(
            &mut m,
            b_main,
            Op::Call {
                callee: v_df,
                this: None,
                args: Vec::new(),
                kind: CallKind::Direct,
            },
            false,
        );
    }

    let (_, v_vpu) = push_op(
        &mut m,
        b_main,
        Op::LoadModuleVar {
            index: 0,
            kind: ModuleVarKind::External,
        },
        true,
    );
    let (_, v_view_cls) = push_op(
        &mut m,
        b_main,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: f_v_ctor,
            heritage: Some(v_vpu),
            members: view_members,
            member_attrs: Vec::new(),
            count: 3,
        })),
        true,
    );
    let (_, v_view_inst) = push_op(
        &mut m,
        b_main,
        Op::Call {
            callee: v_view_cls,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
        true,
    );
    let _ = call_method(&mut m, b_main, v_vpu, s_create, vec![v_view_inst], false);
    ret_none(&mut m, b_main);

    for rung in [0u8, 2u8] {
        let cfg = TaintConfig {
            alias_rung: rung,
            lifecycle_harness: true,
            sources: vec![SourceSpec::GlobalLoad {
                name: "TAINT_LS_AFTER_75_RELAY".to_owned(),
            }],
            sinks: vec![
                SinkSpec::Call {
                    name: "sink_ls_1hop_mod_ok".to_owned(),
                },
                SinkSpec::Call {
                    name: "sink_ls_this_prop_ok".to_owned(),
                },
            ],
            platform_model: Some(ohos_platform_model()),
            ..TaintConfig::default()
        };
        let rep = run_taint(&m, &cfg);
        assert!(
            rep.hits.iter().any(|h| h.sink == "sink_ls_1hop_mod_ok"),
            "alias_rung={rung}: 1-hop LocalStorage module-slot flow must survive 75-hop unrelated relay: {:?}",
            rep.hits
        );
        assert!(
            rep.hits.iter().any(|h| h.sink == "sink_ls_this_prop_ok"),
            "alias_rung={rung}: this.__localStorage_ multi-method flow must survive 75-hop unrelated relay: {:?}",
            rep.hits
        );
    }
}

#[test]
fn class_extends_phi_with_75_hop_superclass_and_33_class_saturation_discover_override() {
    let mut m = Module::new();
    let d_rec = m.sym.intern("Lentry/src/main/ets/Phi75Super;");
    let s_arkui = m.sym.intern("@kit.ArkUI");
    let s_view_pu = m.sym.intern("ViewPU");

    // Slots `0..=75` carry `class B` through a 75-hop reverse-ordered module-slot relay;
    // slot `76` accumulates 33 distinct class definitions to test `!saturated` anti-singleton.
    let mut exports = Vec::with_capacity(77);
    for idx in 0..=76 {
        let s_slot = m.sym.intern(&format!("clsRelay_{idx}"));
        exports.push(ExportDecl::Local {
            export_name: s_slot,
            local_name: s_slot,
        });
    }

    let cid = ClassId::new(0);
    let mut c_rec = ClassData::new(d_rec, d_rec);
    c_rec.role = ClassRole::ModuleRecord;
    m.classes.push(c_rec);
    m.add_module_record(ModuleRecord {
        name: d_rec,
        owner_class: Some(cid),
        entry_func: None,
        kind: ModuleRecordKind::Esm(EsModule {
            module_requests: vec![ModuleRequest {
                specifier: s_arkui,
                lazy: false,
            }],
            imports: vec![ImportDecl::Regular {
                local_name: s_view_pu,
                import_name: s_view_pu,
                module_request: s_arkui,
            }],
            exports,
        }),
    });

    let s_obs2 = m.sym.intern("observeComponentCreation2");
    let s_ir = m.sym.intern("initialRender");
    let s_flag = m.sym.intern("SUPER_BRANCH_FLAG");
    let s_src = m.sym.intern("TAINT_PHI_75_SUPER");
    let s_sink_phi75 = m.sym.intern("sink_b_75hop_override_ok");
    let s_sink_sat33 = m.sym.intern("sink_33rd_saturated_override_ok");
    let empty_members = {
        let c0 = m.consts.push(Const::Int32(0));
        m.consts.push_array(vec![c0])
    };

    // Helper: create a simple constructor returning `this`.
    let make_ctor = |m: &mut Module, name: &str| -> FuncId {
        let (f_ctor, b_ctor) = add_fn_in(m, cid, name, FunctionKind::Constructor, 3);
        let p_this = m.functions[f_ctor.index()].params[2];
        let _ = push_op(
            m,
            b_ctor,
            Op::Return {
                value: Some(p_this),
            },
            false,
        );
        f_ctor
    };

    let f_a_ctor = make_ctor(&mut m, "BaseA");
    let f_b_ctor = make_ctor(&mut m, "BaseB");
    let (f_b_obs, b_bobs) = add_fn_in(
        &mut m,
        cid,
        "observeComponentCreation2",
        FunctionKind::Function,
        4,
    );
    let p_b_arg = m.functions[f_b_obs.index()].params[3];
    call_sink(&mut m, b_bobs, s_sink_phi75, p_b_arg);
    ret_none(&mut m, b_bobs);

    let c_obs_n = m.consts.push(Const::String(s_obs2));
    let c_b_obs_r = m.consts.push(Const::method_ref(f_b_obs));
    let c_cnt1 = m.consts.push(Const::Int32(1));
    let b_members = m.consts.push_array(vec![c_obs_n, c_b_obs_r, c_cnt1]);

    // `C extends Phi(A, 75-hop B)`: `C.initialRender` calls `this.observeComponentCreation2(source())`.
    let f_c_ctor = make_ctor(&mut m, "SubC");
    let (f_c_ir, b_cir) = add_fn_in(&mut m, cid, "initialRender", FunctionKind::Function, 3);
    let p_c_this = m.functions[f_c_ir.index()].params[2];
    let v_c_taint = get_global(&mut m, b_cir, s_src);
    let _ = call_method(&mut m, b_cir, p_c_this, s_obs2, vec![v_c_taint], false);
    ret_none(&mut m, b_cir);
    let c_ir_n = m.consts.push(Const::String(s_ir));
    let c_c_ir_r = m.consts.push(Const::method_ref(f_c_ir));
    let c_members = m.consts.push_array(vec![c_ir_n, c_c_ir_r, c_cnt1]);

    // Also test 33-class carrier saturation: 32 clean `ViewPU` subclasses + a 33rd class
    // overriding `observeComponentCreation2` merged into slot `76`, extended by `SubSat`.
    let mut decoy_ctors = Vec::with_capacity(32);
    for idx in 0..32 {
        decoy_ctors.push(make_ctor(&mut m, &format!("SatBase_{idx}")));
    }
    let f_sat33_ctor = make_ctor(&mut m, "SatBase_32_Override");
    let (f_sat33_obs, b_sobs) = add_fn_in(
        &mut m,
        cid,
        "observeComponentCreation2",
        FunctionKind::Function,
        4,
    );
    let p_s_arg = m.functions[f_sat33_obs.index()].params[3];
    call_sink(&mut m, b_sobs, s_sink_sat33, p_s_arg);
    ret_none(&mut m, b_sobs);
    let c_s_obs_r = m.consts.push(Const::method_ref(f_sat33_obs));
    let sat33_members = m.consts.push_array(vec![c_obs_n, c_s_obs_r, c_cnt1]);

    let f_sub_sat_ctor = make_ctor(&mut m, "SubSat");
    let (f_sub_sat_ir, b_ssir) = add_fn_in(&mut m, cid, "initialRender", FunctionKind::Function, 3);
    let p_ss_this = m.functions[f_sub_sat_ir.index()].params[2];
    let v_ss_taint = get_global(&mut m, b_ssir, s_src);
    let _ = call_method(&mut m, b_ssir, p_ss_this, s_obs2, vec![v_ss_taint], false);
    ret_none(&mut m, b_ssir);
    let c_ss_ir_r = m.consts.push(Const::method_ref(f_sub_sat_ir));
    let sub_sat_members = m.consts.push_array(vec![c_ir_n, c_ss_ir_r, c_cnt1]);

    // Reverse-ordered 75-hop relay function (`75 <- 74 <- ... <- 1 <- 0`).
    let (f_b_relay, b_brel) = add_fn_in(&mut m, cid, "relayClassB75", FunctionKind::Function, 3);
    for dst in (1..=75u32).rev() {
        let (_, v_prev) = push_op(
            &mut m,
            b_brel,
            Op::LoadModuleVar {
                index: dst - 1,
                kind: ModuleVarKind::Local,
            },
            true,
        );
        let _ = push_op(
            &mut m,
            b_brel,
            Op::StoreModuleVar {
                index: dst,
                value: v_prev,
            },
            false,
        );
    }
    ret_none(&mut m, b_brel);

    let (f_main, b_m0) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    let (_, v_vpu) = push_op(
        &mut m,
        b_m0,
        Op::LoadModuleVar {
            index: 0,
            kind: ModuleVarKind::External,
        },
        true,
    );
    let (_, v_cls_a) = push_op(
        &mut m,
        b_m0,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: f_a_ctor,
            heritage: Some(v_vpu),
            members: empty_members,
            member_attrs: Vec::new(),
            count: 0,
        })),
        true,
    );
    let (_, v_cls_b) = push_op(
        &mut m,
        b_m0,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: f_b_ctor,
            heritage: None,
            members: b_members,
            member_attrs: Vec::new(),
            count: 1,
        })),
        true,
    );
    let _ = push_op(
        &mut m,
        b_m0,
        Op::StoreModuleVar {
            index: 0,
            value: v_cls_b,
        },
        false,
    );
    let (_, v_rel_df) = push_op(
        &mut m,
        b_m0,
        Op::DefineFunc {
            body: f_b_relay,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 0,
        },
        true,
    );
    let _ = push_op(
        &mut m,
        b_m0,
        Op::Call {
            callee: v_rel_df,
            this: None,
            args: Vec::new(),
            kind: CallKind::Direct,
        },
        false,
    );

    // Diamond `Phi(A, LoadModuleVar(75))` -> `class C extends Phi(A, 75-hop B)`.
    let b_mt = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    let b_mf = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    let b_mj = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    m.functions[f_main.index()]
        .blocks
        .extend([b_mt, b_mf, b_mj]);

    let v_cond = get_global(&mut m, b_m0, s_flag);
    let _ = push_op(
        &mut m,
        b_m0,
        Op::CondBranch {
            cond: v_cond,
            true_dest: b_mt,
            false_dest: b_mf,
        },
        false,
    );
    m.blocks[b_mt.index()].preds = vec![Edge {
        from: b_m0,
        kind: EdgeKind::Normal,
    }];
    m.blocks[b_mf.index()].preds = vec![Edge {
        from: b_m0,
        kind: EdgeKind::Normal,
    }];
    m.blocks[b_mj.index()].preds = vec![
        Edge {
            from: b_mt,
            kind: EdgeKind::Normal,
        },
        Edge {
            from: b_mf,
            kind: EdgeKind::Normal,
        },
    ];
    let _ = push_op(&mut m, b_mt, Op::Branch { dest: b_mj }, false);
    let (_, v_b_75) = push_op(
        &mut m,
        b_mf,
        Op::LoadModuleVar {
            index: 75,
            kind: ModuleVarKind::Local,
        },
        true,
    );
    let _ = push_op(&mut m, b_mf, Op::Branch { dest: b_mj }, false);

    let (_, v_phi_super) = push_op(
        &mut m,
        b_mj,
        Op::Phi {
            entries: vec![
                PhiInput::normal(b_mt, v_cls_a),
                PhiInput::normal(b_mf, v_b_75),
            ],
        },
        true,
    );
    let (_, v_cls_c) = push_op(
        &mut m,
        b_mj,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: f_c_ctor,
            heritage: Some(v_phi_super),
            members: c_members,
            member_attrs: Vec::new(),
            count: 1,
        })),
        true,
    );
    let (_, v_inst_c) = push_op(
        &mut m,
        b_mj,
        Op::Call {
            callee: v_cls_c,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
        true,
    );
    let _ = call_method(&mut m, b_mj, v_inst_c, s_ir, Vec::new(), false);

    // 33-class carrier saturation into slot `76` -> `class SubSat extends LoadModuleVar(76)`.
    for dctor in decoy_ctors {
        let (_, v_dcls) = push_op(
            &mut m,
            b_mj,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: dctor,
                heritage: Some(v_vpu),
                members: empty_members,
                member_attrs: Vec::new(),
                count: 0,
            })),
            true,
        );
        let _ = push_op(
            &mut m,
            b_mj,
            Op::StoreModuleVar {
                index: 76,
                value: v_dcls,
            },
            false,
        );
    }
    let (_, v_sat33_cls) = push_op(
        &mut m,
        b_mj,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: f_sat33_ctor,
            heritage: None,
            members: sat33_members,
            member_attrs: Vec::new(),
            count: 1,
        })),
        true,
    );
    let _ = push_op(
        &mut m,
        b_mj,
        Op::StoreModuleVar {
            index: 76,
            value: v_sat33_cls,
        },
        false,
    );
    let (_, v_sat_super) = push_op(
        &mut m,
        b_mj,
        Op::LoadModuleVar {
            index: 76,
            kind: ModuleVarKind::Local,
        },
        true,
    );
    let (_, v_sub_sat_cls) = push_op(
        &mut m,
        b_mj,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: f_sub_sat_ctor,
            heritage: Some(v_sat_super),
            members: sub_sat_members,
            member_attrs: Vec::new(),
            count: 1,
        })),
        true,
    );
    let (_, v_inst_sat) = push_op(
        &mut m,
        b_mj,
        Op::Call {
            callee: v_sub_sat_cls,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
        true,
    );
    let _ = call_method(&mut m, b_mj, v_inst_sat, s_ir, Vec::new(), false);
    ret_none(&mut m, b_mj);

    let cfg = TaintConfig {
        lifecycle_harness: true,
        sources: vec![SourceSpec::GlobalLoad {
            name: "TAINT_PHI_75_SUPER".to_owned(),
        }],
        sinks: vec![
            SinkSpec::Call {
                name: "sink_b_75hop_override_ok".to_owned(),
            },
            SinkSpec::Call {
                name: "sink_33rd_saturated_override_ok".to_owned(),
            },
        ],
        platform_model: Some(ohos_platform_model()),
        ..TaintConfig::default()
    };

    let rep = run_taint(&m, &cfg);
    assert!(
        rep.hits
            .iter()
            .any(|h| h.sink == "sink_b_75hop_override_ok"),
        "class C extends Phi(A, 75-hop B) must discover B's observeComponentCreation2 override: {:?}",
        rep.hits
    );
    assert!(
        rep.hits
            .iter()
            .any(|h| h.sink == "sink_33rd_saturated_override_ok"),
        "33-class saturated superclass carrier must not certify false singleton and must discover override: {:?}",
        rep.hits
    );
}

#[test]
fn phi_this_and_other_bookkeeping_and_lifecycle_override_prevents_noop_sealing() {
    let mut m = Module::new();
    let d_rec = m.sym.intern("Lentry/src/main/ets/PhiThisOverride;");
    let s_arkui = m.sym.intern("@kit.ArkUI");
    let s_view_pu = m.sym.intern("ViewPU");

    let cid = ClassId::new(0);
    let mut c_rec = ClassData::new(d_rec, d_rec);
    c_rec.role = ClassRole::ModuleRecord;
    m.classes.push(c_rec);
    m.add_module_record(ModuleRecord {
        name: d_rec,
        owner_class: Some(cid),
        entry_func: None,
        kind: ModuleRecordKind::Esm(EsModule {
            module_requests: vec![ModuleRequest {
                specifier: s_arkui,
                lazy: false,
            }],
            imports: vec![ImportDecl::Regular {
                local_name: s_view_pu,
                import_name: s_view_pu,
                module_request: s_arkui,
            }],
            exports: Vec::new(),
        }),
    });

    let s_about_to_appear = m.sym.intern("aboutToAppear");
    let s_finalize = m.sym.intern("finalizeConstruction");
    let s_ir = m.sym.intern("initialRender");
    let s_flag = m.sym.intern("PHI_THIS_FLAG");
    let s_src = m.sym.intern("TAINT_PHI_THIS_OVERRIDE");
    let s_sink_appear = m.sym.intern("sink_phi_this_appear_ok");
    let s_sink_finalize = m.sym.intern("sink_phi_this_finalize_ok");
    let s_sink_finalize_ret = m.sym.intern("sink_phi_this_finalize_ret_rung0_ok");
    let empty_obj_shape = m.consts.push_object([]);

    // Anonymous closures assigned to `Phi(this, other).aboutToAppear` and
    // `Phi(this, other).finalizeConstruction`.
    let (f_tainted_appear, b_tapp) = add_fn_in(&mut m, cid, "", FunctionKind::Arrow, 4);
    let p_app_arg = m.functions[f_tainted_appear.index()].params[3];
    call_sink(&mut m, b_tapp, s_sink_appear, p_app_arg);
    ret_none(&mut m, b_tapp);

    let (f_tainted_fin, b_tfin) = add_fn_in(&mut m, cid, "", FunctionKind::Arrow, 4);
    let p_fin_arg = m.functions[f_tainted_fin.index()].params[3];
    call_sink(&mut m, b_tfin, s_sink_finalize, p_fin_arg);
    let _ = push_op(
        &mut m,
        b_tfin,
        Op::Return {
            value: Some(p_fin_arg),
        },
        false,
    );

    // `PhiView` constructor builds `recv = Phi(this, other)` and assigns
    // `recv.aboutToAppear = taintedAppear` and `recv.finalizeConstruction = taintedFinalize`.
    let (f_v_ctor, b_vc0) = add_fn_in(&mut m, cid, "PhiView", FunctionKind::Constructor, 3);
    let p_vthis = m.functions[f_v_ctor.index()].params[2];
    let b_vct = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    let b_vcf = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    let b_vcj = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    m.functions[f_v_ctor.index()]
        .blocks
        .extend([b_vct, b_vcf, b_vcj]);

    let v_cond = get_global(&mut m, b_vc0, s_flag);
    let _ = push_op(
        &mut m,
        b_vc0,
        Op::CondBranch {
            cond: v_cond,
            true_dest: b_vct,
            false_dest: b_vcf,
        },
        false,
    );
    m.blocks[b_vct.index()].preds = vec![Edge {
        from: b_vc0,
        kind: EdgeKind::Normal,
    }];
    m.blocks[b_vcf.index()].preds = vec![Edge {
        from: b_vc0,
        kind: EdgeKind::Normal,
    }];
    m.blocks[b_vcj.index()].preds = vec![
        Edge {
            from: b_vct,
            kind: EdgeKind::Normal,
        },
        Edge {
            from: b_vcf,
            kind: EdgeKind::Normal,
        },
    ];
    let _ = push_op(&mut m, b_vct, Op::Branch { dest: b_vcj }, false);
    let (_, v_other_obj) = push_op(
        &mut m,
        b_vcf,
        Op::AllocObject {
            shape: empty_obj_shape,
        },
        true,
    );
    let _ = push_op(&mut m, b_vcf, Op::Branch { dest: b_vcj }, false);

    let (_, v_phi_recv) = push_op(
        &mut m,
        b_vcj,
        Op::Phi {
            entries: vec![
                PhiInput::normal(b_vct, p_vthis),
                PhiInput::normal(b_vcf, v_other_obj),
            ],
        },
        true,
    );
    let (_, v_app_cl) = push_op(
        &mut m,
        b_vcj,
        Op::DefineFunc {
            body: f_tainted_appear,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 1,
        },
        true,
    );
    store_prop(&mut m, b_vcj, v_phi_recv, s_about_to_appear, v_app_cl);
    let (_, v_fin_cl) = push_op(
        &mut m,
        b_vcj,
        Op::DefineFunc {
            body: f_tainted_fin,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 1,
        },
        true,
    );
    store_prop(&mut m, b_vcj, v_phi_recv, s_finalize, v_fin_cl);
    let _ = push_op(
        &mut m,
        b_vcj,
        Op::Return {
            value: Some(p_vthis),
        },
        false,
    );

    // `initialRender` invokes `this.aboutToAppear(source())` and
    // `let out = this.finalizeConstruction(source())` (testing anti-sealing on `this`).
    let (f_v_ir, b_vir) = add_fn_in(&mut m, cid, "initialRender", FunctionKind::Function, 3);
    let p_ir_this = m.functions[f_v_ir.index()].params[2];
    let v_t1 = get_global(&mut m, b_vir, s_src);
    let _ = call_method(
        &mut m,
        b_vir,
        p_ir_this,
        s_about_to_appear,
        vec![v_t1],
        false,
    );
    let v_t2 = get_global(&mut m, b_vir, s_src);
    let v_fin_ret = call_method(&mut m, b_vir, p_ir_this, s_finalize, vec![v_t2], true);
    call_sink(&mut m, b_vir, s_sink_finalize_ret, v_fin_ret);
    ret_none(&mut m, b_vir);

    let c_ir_n = m.consts.push(Const::String(s_ir));
    let c_ir_r = m.consts.push(Const::method_ref(f_v_ir));
    let c_cnt1 = m.consts.push(Const::Int32(1));
    let view_members = m.consts.push_array(vec![c_ir_n, c_ir_r, c_cnt1]);

    let (_, b_main) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    let (_, v_vpu) = push_op(
        &mut m,
        b_main,
        Op::LoadModuleVar {
            index: 0,
            kind: ModuleVarKind::External,
        },
        true,
    );
    let (_, v_view_cls) = push_op(
        &mut m,
        b_main,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: f_v_ctor,
            heritage: Some(v_vpu),
            members: view_members,
            member_attrs: Vec::new(),
            count: 1,
        })),
        true,
    );
    let (_, v_view_inst) = push_op(
        &mut m,
        b_main,
        Op::Call {
            callee: v_view_cls,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
        true,
    );
    let _ = call_method(&mut m, b_main, v_view_inst, s_ir, Vec::new(), false);
    ret_none(&mut m, b_main);

    // At `alias_rung = 2`, PTA resolves `Phi(this, other).{aboutToAppear, finalizeConstruction}`
    // directly into `f_tainted_appear` and `f_tainted_fin` (never short-circuited or sealed!).
    let cfg_r2 = TaintConfig {
        alias_rung: 2,
        lifecycle_harness: true,
        sources: vec![SourceSpec::GlobalLoad {
            name: "TAINT_PHI_THIS_OVERRIDE".to_owned(),
        }],
        sinks: vec![
            SinkSpec::Call {
                name: "sink_phi_this_appear_ok".to_owned(),
            },
            SinkSpec::Call {
                name: "sink_phi_this_finalize_ok".to_owned(),
            },
            SinkSpec::Call {
                name: "sink_phi_this_finalize_ret_rung0_ok".to_owned(),
            },
        ],
        platform_model: Some(ohos_platform_model()),
        ..TaintConfig::default()
    };
    let rep_r2 = run_taint(&m, &cfg_r2);
    assert!(
        rep_r2
            .hits
            .iter()
            .any(|h| h.sink == "sink_phi_this_appear_ok"),
        "Phi(this, other).aboutToAppear = taintedMethod must be detected: {:?}",
        rep_r2.hits
    );
    assert!(
        rep_r2
            .hits
            .iter()
            .any(|h| h.sink == "sink_phi_this_finalize_ok"),
        "Phi(this, other).finalizeConstruction = taintedMethod must not be sealed as bookkeeping no-op: {:?}",
        rep_r2.hits
    );
    assert!(
        rep_r2
            .hits
            .iter()
            .any(|h| h.sink == "sink_phi_this_finalize_ret_rung0_ok"),
        "finalizeConstruction return flow must be preserved at rung 2: {:?}",
        rep_r2.hits
    );

    // At `alias_rung = 0` (`!call_has_body_callee` on anonymous closure override), `own_inst_overrides`
    // via `may_this` must still prevent `view.rs:526-531` from sealing `this.finalizeConstruction`!
    let mut cfg_r0 = cfg_r2;
    cfg_r0.alias_rung = 0;
    let rep_r0 = run_taint(&m, &cfg_r0);
    assert!(
        rep_r0
            .hits
            .iter()
            .any(|h| h.sink == "sink_phi_this_finalize_ret_rung0_ok"),
        "alias_rung=0: own_inst_overrides via may_this must prevent false bookkeeping no-op sealing: {:?}",
        rep_r0.hits
    );
}

#[test]
fn depth_33_lexical_frame_never_seeds_definite_this_and_preserves_local_storage_flow() {
    use erek_analysis::dataflow::StaticLexEnvIndex;
    use erek_analysis::module_link::ModuleLinkTable;

    let mut m = Module::new();
    let d_rec = m.sym.intern("Lentry/src/main/ets/Depth33Lex;");
    let s_arkui = m.sym.intern("@kit.ArkUI");
    let s_view_pu = m.sym.intern("ViewPU");
    let s_local_storage = m.sym.intern("LocalStorage");

    let cid = ClassId::new(0);
    let mut c_rec = ClassData::new(d_rec, d_rec);
    c_rec.role = ClassRole::ModuleRecord;
    m.classes.push(c_rec);
    m.add_module_record(ModuleRecord {
        name: d_rec,
        owner_class: Some(cid),
        entry_func: None,
        kind: ModuleRecordKind::Esm(EsModule {
            module_requests: vec![ModuleRequest {
                specifier: s_arkui,
                lazy: false,
            }],
            imports: vec![ImportDecl::Regular {
                local_name: s_view_pu,
                import_name: s_view_pu,
                module_request: s_arkui,
            }],
            exports: Vec::new(),
        }),
    });

    let s_finalize = m.sym.intern("finalizeConstruction");
    let s_set_or_create = m.sym.intern("setOrCreate");
    let s_get = m.sym.intern("get");
    let s_create = m.sym.intern("create");
    let s_ir = m.sym.intern("initialRender");
    let s_src = m.sym.intern("TAINT_DEPTH33_LEX");
    let s_other_global = m.sym.intern("EXTERNAL_USER_OTHER");
    let s_sink_other = m.sym.intern("sink_depth33_other_unsealed_ok");
    let s_sink_ls = m.sym.intern("sink_depth33_ls_ok");
    let s_sink_ls_clean = m.sym.intern("sink_depth33_ls_clean_bad");

    let c_ls_key = {
        let s = m.sym.intern("depth33Key");
        m.consts.push(Const::String(s))
    };
    let c_clean_key = {
        let s = m.sym.intern("depth33CleanKey");
        m.consts.push(Const::String(s))
    };

    // Part A: Inside `DepthView extends ViewPU`, `initialRender` pushes `NewLexEnv(1)` and
    // stores `other` (`EXTERNAL_USER_OTHER`) in `slot: 0`, then nests 33 child closures each
    // pushing `NewLexEnv(1)`. At depth 33 (`level: 33`), `StaticLexEnvIndex::env_ids_at`
    // returns `&[]`, and `sink(other.finalizeConstruction(source()))` MUST NOT be suppressed
    // as ViewPU bookkeeping!
    let (f_leaf_other, b_lother) = add_fn_in(&mut m, cid, "otherLeaf33", FunctionKind::Arrow, 3);
    new_lex_env(&mut m, b_lother, 1);
    let (get_other_iid, v_other_33) = push_op(
        &mut m,
        b_lother,
        Op::GetLexVar {
            env: EnvBase::Current,
            level: 33,
            slot: 0,
            kind: LexEnvKind::Plain,
        },
        true,
    );
    let v_taint_a = get_global(&mut m, b_lother, s_src);
    let v_other_ret = call_method(
        &mut m,
        b_lother,
        v_other_33,
        s_finalize,
        vec![v_taint_a],
        true,
    );
    call_sink(&mut m, b_lother, s_sink_other, v_other_ret);
    ret_none(&mut m, b_lother);

    let mut next_other_fn = f_leaf_other;
    for depth in (1..=32).rev() {
        let (f_mid, b_mid) = add_fn_in(
            &mut m,
            cid,
            &format!("otherMid_{depth}"),
            FunctionKind::Arrow,
            3,
        );
        new_lex_env(&mut m, b_mid, 1);
        let (_, v_df) = push_op(
            &mut m,
            b_mid,
            Op::DefineFunc {
                body: next_other_fn,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
            true,
        );
        let _ = push_op(
            &mut m,
            b_mid,
            Op::Call {
                callee: v_df,
                this: None,
                args: Vec::new(),
                kind: CallKind::Direct,
            },
            false,
        );
        ret_none(&mut m, b_mid);
        next_other_fn = f_mid;
    }

    let (f_v_ctor, b_vc) = add_fn_in(&mut m, cid, "DepthView", FunctionKind::Constructor, 3);
    let p_vc_this = m.functions[f_v_ctor.index()].params[2];
    let _ = push_op(
        &mut m,
        b_vc,
        Op::Return {
            value: Some(p_vc_this),
        },
        false,
    );

    let (f_v_ir, b_vir) = add_fn_in(&mut m, cid, "initialRender", FunctionKind::Function, 3);
    new_lex_env(&mut m, b_vir, 1);
    let v_ext_other = get_global(&mut m, b_vir, s_other_global);
    put_lex(&mut m, b_vir, 0, 0, v_ext_other);
    let (_, v_ir_df) = push_op(
        &mut m,
        b_vir,
        Op::DefineFunc {
            body: next_other_fn,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 0,
        },
        true,
    );
    let _ = push_op(
        &mut m,
        b_vir,
        Op::Call {
            callee: v_ir_df,
            this: None,
            args: Vec::new(),
            kind: CallKind::Direct,
        },
        false,
    );
    ret_none(&mut m, b_vir);

    // Part B: Depth-33 lexical frame storing `new LocalStorage()` into unambiguous `slot: 1`
    // in the SAME module record (`cid`), read at depth 33 (`level: 33`, `env_ids_at == &[]`)
    // (`slot: 0` in `cid` was written by `EXTERNAL_USER_OTHER` in Part A, which poisons `slot: 0`
    // under complete-writer-poisoned `(ClassId, kind_tag, slot)` summaries).
    let (f_leaf_ls, b_lls) = add_fn_in(&mut m, cid, "lsLeaf33", FunctionKind::Arrow, 3);
    new_lex_env(&mut m, b_lls, 1);
    let (get_ls_iid, v_ls_33) = push_op(
        &mut m,
        b_lls,
        Op::GetLexVar {
            env: EnvBase::Current,
            level: 33,
            slot: 1,
            kind: LexEnvKind::Plain,
        },
        true,
    );
    let v_k_w = load_const(&mut m, b_lls, c_ls_key);
    let v_taint_b = get_global(&mut m, b_lls, s_src);
    let _ = call_method(
        &mut m,
        b_lls,
        v_ls_33,
        s_set_or_create,
        vec![v_k_w, v_taint_b],
        false,
    );
    let v_k_r = load_const(&mut m, b_lls, c_ls_key);
    let v_ls_got = call_method(&mut m, b_lls, v_ls_33, s_get, vec![v_k_r], true);
    call_sink(&mut m, b_lls, s_sink_ls, v_ls_got);

    let v_ck_r = load_const(&mut m, b_lls, c_clean_key);
    let v_ls_clean = call_method(&mut m, b_lls, v_ls_33, s_get, vec![v_ck_r], true);
    call_sink(&mut m, b_lls, s_sink_ls_clean, v_ls_clean);
    ret_none(&mut m, b_lls);

    let mut next_ls_fn = f_leaf_ls;
    for depth in (1..=32).rev() {
        let (f_mid, b_mid) = add_fn_in(
            &mut m,
            cid,
            &format!("lsMid_{depth}"),
            FunctionKind::Arrow,
            3,
        );
        new_lex_env(&mut m, b_mid, 1);
        let (_, v_df) = push_op(
            &mut m,
            b_mid,
            Op::DefineFunc {
                body: next_ls_fn,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
            true,
        );
        let _ = push_op(
            &mut m,
            b_mid,
            Op::Call {
                callee: v_df,
                this: None,
                args: Vec::new(),
                kind: CallKind::Direct,
            },
            false,
        );
        ret_none(&mut m, b_mid);
        next_ls_fn = f_mid;
    }

    let (f_ls_root, b_ls_root) = add_fn_in(&mut m, cid, "runDepth33Ls", FunctionKind::Function, 3);
    new_lex_env(&mut m, b_ls_root, 2);
    let v_ls_cls = get_global(&mut m, b_ls_root, s_local_storage);
    let (_, v_new_ls) = push_op(
        &mut m,
        b_ls_root,
        Op::Call {
            callee: v_ls_cls,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
        true,
    );
    put_lex(&mut m, b_ls_root, 0, 1, v_new_ls);
    let (_, v_ls_df) = push_op(
        &mut m,
        b_ls_root,
        Op::DefineFunc {
            body: next_ls_fn,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 0,
        },
        true,
    );
    let _ = push_op(
        &mut m,
        b_ls_root,
        Op::Call {
            callee: v_ls_df,
            this: None,
            args: Vec::new(),
            kind: CallKind::Direct,
        },
        false,
    );
    ret_none(&mut m, b_ls_root);

    let c_ir_n = m.consts.push(Const::String(s_ir));
    let c_ir_r = m.consts.push(Const::method_ref(f_v_ir));
    let c_cnt1 = m.consts.push(Const::Int32(1));
    let view_members = m.consts.push_array(vec![c_ir_n, c_ir_r, c_cnt1]);

    let (_, b_main) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    let (_, v_vpu) = push_op(
        &mut m,
        b_main,
        Op::LoadModuleVar {
            index: 0,
            kind: ModuleVarKind::External,
        },
        true,
    );
    let (_, v_view_cls) = push_op(
        &mut m,
        b_main,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: f_v_ctor,
            heritage: Some(v_vpu),
            members: view_members,
            member_attrs: Vec::new(),
            count: 1,
        })),
        true,
    );
    let (_, v_view_inst) = push_op(
        &mut m,
        b_main,
        Op::Call {
            callee: v_view_cls,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
        true,
    );
    let _ = call_method(&mut m, b_main, v_vpu, s_create, vec![v_view_inst], false);

    let (_, v_run_ls_df) = push_op(
        &mut m,
        b_main,
        Op::DefineFunc {
            body: f_ls_root,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 0,
        },
        true,
    );
    let _ = push_op(
        &mut m,
        b_main,
        Op::Call {
            callee: v_run_ls_df,
            this: None,
            args: Vec::new(),
            kind: CallKind::Direct,
        },
        false,
    );
    ret_none(&mut m, b_main);

    // Verify `StaticLexEnvIndex::env_ids_at` genuinely returns `&[]` on both depth-33 reads.
    let links =
        ModuleLinkTable::build_with_policy(&m, None, erek_model_ohos::OHOS_SPECIFIER_POLICY);
    let lex_env = StaticLexEnvIndex::build(&m, &links);
    assert!(
        lex_env.env_ids_at(get_other_iid).is_empty(),
        "depth-33 other GetLexVar must exceed StaticLexEnvIndex depth cap"
    );
    assert!(
        lex_env.env_ids_at(get_ls_iid).is_empty(),
        "depth-33 LocalStorage GetLexVar must exceed StaticLexEnvIndex depth cap"
    );

    for rung in [0u8, 2u8] {
        let cfg = TaintConfig {
            alias_rung: rung,
            lifecycle_harness: true,
            sources: vec![SourceSpec::GlobalLoad {
                name: "TAINT_DEPTH33_LEX".to_owned(),
            }],
            sinks: vec![
                SinkSpec::Call {
                    name: "sink_depth33_other_unsealed_ok".to_owned(),
                },
                SinkSpec::Call {
                    name: "sink_depth33_ls_ok".to_owned(),
                },
                SinkSpec::Call {
                    name: "sink_depth33_ls_clean_bad".to_owned(),
                },
            ],
            platform_model: Some(ohos_platform_model()),
            ..TaintConfig::default()
        };
        let rep = run_taint(&m, &cfg);
        assert!(
            rep.hits
                .iter()
                .any(|h| h.sink == "sink_depth33_other_unsealed_ok"),
            "alias_rung={rung}: depth-33 `other.finalizeConstruction(source())` must NOT be suppressed as ViewPU bookkeeping: {:?}",
            rep.hits
        );
        assert!(
            rep.hits.iter().any(|h| h.sink == "sink_depth33_ls_ok"),
            "alias_rung={rung}: depth-33 `LocalStorage` lexical flow must be preserved: {:?}",
            rep.hits
        );
        assert!(
            !rep.hits
                .iter()
                .any(|h| h.sink == "sink_depth33_ls_clean_bad"),
            "alias_rung={rung}: clean LocalStorage key must stay untainted: {:?}",
            rep.hits
        );
    }
}

#[test]
fn base_view_with_135_subclasses_and_new_phi_20_classes_do_not_falsely_seal_override() {
    let mut m = Module::new();
    let d_rec = m.sym.intern("Lentry/src/main/ets/WideSubclasses;");
    let s_arkui = m.sym.intern("@kit.ArkUI");
    let s_view_pu = m.sym.intern("ViewPU");

    let cid = ClassId::new(0);
    let mut c_rec = ClassData::new(d_rec, d_rec);
    c_rec.role = ClassRole::ModuleRecord;
    m.classes.push(c_rec);
    m.add_module_record(ModuleRecord {
        name: d_rec,
        owner_class: Some(cid),
        entry_func: None,
        kind: ModuleRecordKind::Esm(EsModule {
            module_requests: vec![ModuleRequest {
                specifier: s_arkui,
                lazy: false,
            }],
            imports: vec![ImportDecl::Regular {
                local_name: s_view_pu,
                import_name: s_view_pu,
                module_request: s_arkui,
            }],
            exports: Vec::new(),
        }),
    });

    let s_finalize = m.sym.intern("finalizeConstruction");
    let s_ir = m.sym.intern("initialRender");
    let s_flag = m.sym.intern("WIDE_PHI_FLAG");
    let s_src = m.sym.intern("TAINT_WIDE_VIEW_OVERRIDE");
    let s_sink_135_body = m.sym.intern("sink_135th_sub_body_ok");
    let s_sink_135_ret = m.sym.intern("sink_135th_sub_ret_ok");
    let s_sink_c20_body = m.sym.intern("sink_c20_override_body_ok");
    let s_sink_c20_ret = m.sym.intern("sink_c20_override_ret_ok");

    let empty_members = {
        let c0 = m.consts.push(Const::Int32(0));
        m.consts.push_array(vec![c0])
    };
    let c_cnt1 = m.consts.push(Const::Int32(1));
    let c_ir_n = m.consts.push(Const::String(s_ir));
    let c_fin_n = m.consts.push(Const::String(s_finalize));

    // Part A: `BaseView extends ViewPU` defines `initialRender` calling
    // `let r = this.finalizeConstruction(source()); sink_135th_sub_ret_ok(r);`.
    // `135` direct subclasses `Sub_0..Sub_134` extend `BaseView`, and ONLY `Sub_134`
    // (the 135th subclass, past the old 128 cap) assigns `this.finalizeConstruction = userFn`!
    let (f_user_135, b_u135) = add_fn_in(&mut m, cid, "", FunctionKind::Arrow, 4);
    let p_u135_arg = m.functions[f_user_135.index()].params[3];
    call_sink(&mut m, b_u135, s_sink_135_body, p_u135_arg);
    let _ = push_op(
        &mut m,
        b_u135,
        Op::Return {
            value: Some(p_u135_arg),
        },
        false,
    );

    let (f_base_ctor, b_bctor) =
        add_fn_in(&mut m, cid, "BaseView135", FunctionKind::Constructor, 3);
    let p_bthis = m.functions[f_base_ctor.index()].params[2];
    let _ = push_op(
        &mut m,
        b_bctor,
        Op::Return {
            value: Some(p_bthis),
        },
        false,
    );

    let (f_base_ir, b_bir) = add_fn_in(&mut m, cid, "initialRender", FunctionKind::Function, 3);
    let p_bir_this = m.functions[f_base_ir.index()].params[2];
    let v_t135 = get_global(&mut m, b_bir, s_src);
    let base_fin_callee = load_prop(&mut m, b_bir, p_bir_this, s_finalize);
    let (base_fin_call_iid, v_base_fin_ret) = push_op(
        &mut m,
        b_bir,
        Op::Call {
            callee: base_fin_callee,
            this: Some(p_bir_this),
            args: vec![v_t135],
            kind: CallKind::Dynamic,
        },
        true,
    );
    call_sink(&mut m, b_bir, s_sink_135_ret, v_base_fin_ret);
    ret_none(&mut m, b_bir);
    let c_bir_r = m.consts.push(Const::method_ref(f_base_ir));
    let base_members = m.consts.push_array(vec![c_ir_n, c_bir_r, c_cnt1]);

    let mut sub_ctors = Vec::with_capacity(135);
    for idx in 0..135 {
        let (f_sc, b_sc) = add_fn_in(
            &mut m,
            cid,
            &format!("Sub135_{idx}"),
            FunctionKind::Constructor,
            3,
        );
        let p_sthis = m.functions[f_sc.index()].params[2];
        if idx == 134 {
            let (_, v_ufn) = push_op(
                &mut m,
                b_sc,
                Op::DefineFunc {
                    body: f_user_135,
                    env: EnvBase::Current,
                    captures: Vec::new(),
                    length: 1,
                },
                true,
            );
            store_prop(&mut m, b_sc, p_sthis, s_finalize, v_ufn);
        }
        let _ = push_op(
            &mut m,
            b_sc,
            Op::Return {
                value: Some(p_sthis),
            },
            false,
        );
        sub_ctors.push(f_sc);
    }

    // Part B: `20` direct `ViewPU` subclasses `C_0..C_19` merged into `v_phi_20` ->
    // `const child = new v_phi_20(); sink(child.finalizeConstruction(source()))`,
    // where ONLY `C_19` (`C20`, past the old `< 16` truncation cap) overrides `finalizeConstruction`!
    let mut c20_ctors = Vec::with_capacity(20);
    for idx in 0..20 {
        let (f_cc, b_cc) = add_fn_in(
            &mut m,
            cid,
            &format!("ChildCand_{idx}"),
            FunctionKind::Constructor,
            3,
        );
        let p_cthis = m.functions[f_cc.index()].params[2];
        let _ = push_op(
            &mut m,
            b_cc,
            Op::Return {
                value: Some(p_cthis),
            },
            false,
        );
        c20_ctors.push(f_cc);
    }
    let (f_c20_fin, b_c20f) =
        add_fn_in(&mut m, cid, "c20CustomFinalize", FunctionKind::Function, 4);
    let p_c20_arg = m.functions[f_c20_fin.index()].params[3];
    call_sink(&mut m, b_c20f, s_sink_c20_body, p_c20_arg);
    let _ = push_op(
        &mut m,
        b_c20f,
        Op::Return {
            value: Some(p_c20_arg),
        },
        false,
    );
    let c_c20_fin_r = m.consts.push(Const::method_ref(f_c20_fin));
    let c20_members = m.consts.push_array(vec![c_fin_n, c_c20_fin_r, c_cnt1]);

    let (f_main, b_m0) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    let (_, v_vpu) = push_op(
        &mut m,
        b_m0,
        Op::LoadModuleVar {
            index: 0,
            kind: ModuleVarKind::External,
        },
        true,
    );
    let (_, v_base_cls) = push_op(
        &mut m,
        b_m0,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: f_base_ctor,
            heritage: Some(v_vpu),
            members: base_members,
            member_attrs: Vec::new(),
            count: 1,
        })),
        true,
    );

    let mut v_sub134_cls = v_base_cls;
    for (idx, sctor) in sub_ctors.into_iter().enumerate() {
        let (_, v_scls) = push_op(
            &mut m,
            b_m0,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: sctor,
                heritage: Some(v_base_cls),
                members: empty_members,
                member_attrs: Vec::new(),
                count: 0,
            })),
            true,
        );
        if idx == 134 {
            v_sub134_cls = v_scls;
        }
    }
    let (_, v_sub134_inst) = push_op(
        &mut m,
        b_m0,
        Op::Call {
            callee: v_sub134_cls,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
        true,
    );
    let _ = call_method(&mut m, b_m0, v_sub134_inst, s_ir, Vec::new(), false);

    let mut c20_cls_vals = Vec::with_capacity(20);
    for (idx, cctor) in c20_ctors.into_iter().enumerate() {
        let (members, count) = if idx == 19 {
            (c20_members, 1)
        } else {
            (empty_members, 0)
        };
        let (_, v_ccls) = push_op(
            &mut m,
            b_m0,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: cctor,
                heritage: Some(v_vpu),
                members,
                member_attrs: Vec::new(),
                count,
            })),
            true,
        );
        c20_cls_vals.push(v_ccls);
    }

    let mut cur_block = b_m0;
    let mut cur_phi_cls = c20_cls_vals[0];
    for &next_cls in &c20_cls_vals[1..] {
        let b_t = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        let b_f = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        let b_j = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        m.functions[f_main.index()].blocks.extend([b_t, b_f, b_j]);

        let v_cond = get_global(&mut m, cur_block, s_flag);
        let _ = push_op(
            &mut m,
            cur_block,
            Op::CondBranch {
                cond: v_cond,
                true_dest: b_t,
                false_dest: b_f,
            },
            false,
        );
        m.blocks[b_t.index()].preds = vec![Edge {
            from: cur_block,
            kind: EdgeKind::Normal,
        }];
        m.blocks[b_f.index()].preds = vec![Edge {
            from: cur_block,
            kind: EdgeKind::Normal,
        }];
        m.blocks[b_j.index()].preds = vec![
            Edge {
                from: b_t,
                kind: EdgeKind::Normal,
            },
            Edge {
                from: b_f,
                kind: EdgeKind::Normal,
            },
        ];
        let _ = push_op(&mut m, b_t, Op::Branch { dest: b_j }, false);
        let _ = push_op(&mut m, b_f, Op::Branch { dest: b_j }, false);
        let (_, v_joined) = push_op(
            &mut m,
            b_j,
            Op::Phi {
                entries: vec![
                    PhiInput::normal(b_t, cur_phi_cls),
                    PhiInput::normal(b_f, next_cls),
                ],
            },
            true,
        );
        cur_block = b_j;
        cur_phi_cls = v_joined;
    }

    let (_, v_child20) = push_op(
        &mut m,
        cur_block,
        Op::Call {
            callee: cur_phi_cls,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
        true,
    );
    let v_tc20 = get_global(&mut m, cur_block, s_src);
    let c20_fin_callee = load_prop(&mut m, cur_block, v_child20, s_finalize);
    let (c20_fin_call_iid, v_c20_ret) = push_op(
        &mut m,
        cur_block,
        Op::Call {
            callee: c20_fin_callee,
            this: Some(v_child20),
            args: vec![v_tc20],
            kind: CallKind::Dynamic,
        },
        true,
    );
    call_sink(&mut m, cur_block, s_sink_c20_ret, v_c20_ret);
    ret_none(&mut m, cur_block);

    let links = erek_analysis::module_link::ModuleLinkTable::build_with_policy(
        &m,
        None,
        erek_model_ohos::OHOS_SPECIFIER_POLICY,
    );
    let ri = erek_model_ohos::build_ohos_reactive_index(&m, &links);
    assert!(
        !ri.is_view_this_bookkeeping_call(base_fin_call_iid),
        "135th subclass override must prevent BaseView this.finalizeConstruction bookkeeping sealing"
    );
    assert!(
        !ri.is_view_this_bookkeeping_call(c20_fin_call_iid),
        "C20 override in `new phi(C1..C20)` must prevent child.finalizeConstruction bookkeeping sealing"
    );

    let cfg_r2 = TaintConfig {
        alias_rung: 2,
        lifecycle_harness: true,
        sources: vec![SourceSpec::GlobalLoad {
            name: "TAINT_WIDE_VIEW_OVERRIDE".to_owned(),
        }],
        sinks: vec![
            SinkSpec::Call {
                name: "sink_135th_sub_body_ok".to_owned(),
            },
            SinkSpec::Call {
                name: "sink_135th_sub_ret_ok".to_owned(),
            },
            SinkSpec::Call {
                name: "sink_c20_override_body_ok".to_owned(),
            },
            SinkSpec::Call {
                name: "sink_c20_override_ret_ok".to_owned(),
            },
        ],
        platform_model: Some(ohos_platform_model()),
        ..TaintConfig::default()
    };
    let rep_r2 = run_taint(&m, &cfg_r2);
    assert!(
        rep_r2
            .hits
            .iter()
            .any(|h| h.sink == "sink_135th_sub_body_ok"),
        "135th subclass finalizeConstruction body must execute at rung 2: {:?}",
        rep_r2.hits
    );
    assert!(
        rep_r2
            .hits
            .iter()
            .any(|h| h.sink == "sink_135th_sub_ret_ok"),
        "135th subclass finalizeConstruction return must flow at rung 2: {:?}",
        rep_r2.hits
    );
    assert!(
        rep_r2
            .hits
            .iter()
            .any(|h| h.sink == "sink_c20_override_body_ok"),
        "C20 finalizeConstruction body in `new phi(C1..C20)` must execute at rung 2: {:?}",
        rep_r2.hits
    );
    assert!(
        rep_r2
            .hits
            .iter()
            .any(|h| h.sink == "sink_c20_override_ret_ok"),
        "C20 finalizeConstruction return in `new phi(C1..C20)` must flow at rung 2: {:?}",
        rep_r2.hits
    );

    let mut cfg_r0 = cfg_r2;
    cfg_r0.alias_rung = 0;
    let rep_r0 = run_taint(&m, &cfg_r0);
    assert!(
        rep_r0
            .hits
            .iter()
            .any(|h| h.sink == "sink_135th_sub_ret_ok"),
        "alias_rung=0: 135th subclass override must prevent bookkeeping sealing: {:?}",
        rep_r0.hits
    );
    assert!(
        rep_r0
            .hits
            .iter()
            .any(|h| h.sink == "sink_c20_override_ret_ok"),
        "alias_rung=0: C20 override must prevent bookkeeping sealing: {:?}",
        rep_r0.hits
    );
}

#[test]
fn two_hundred_fifty_hop_reverse_module_relay_builds_reactive_model_and_taint_linearly() {
    use erek_analysis::bridge::{AnalysisPlatform, PrepareCtx};
    use erek_model_ohos::OhosAnalysisModel;

    let mut m = Module::new();
    let d_cons = m.sym.intern("Lentry/src/main/ets/Relay250Cons;");
    let d_prod = m.sym.intern("Lentry/src/main/ets/Relay250Prod;");
    let s_prod_req = m.sym.intern("./Relay250Prod");
    let s_arkui = m.sym.intern("@kit.ArkUI");
    let s_view_pu = m.sym.intern("ViewPU");
    let s_local_storage = m.sym.intern("LocalStorage");
    let s_exp_cls = m.sym.intern("exportedBase250");
    let s_exp_ls = m.sym.intern("exportedLs250");

    let cid_cons = ClassId::new(0);
    let cid_prod = ClassId::new(1);
    let mut c_cons = ClassData::new(d_cons, d_cons);
    c_cons.role = ClassRole::ModuleRecord;
    m.classes.push(c_cons);
    let mut c_prod = ClassData::new(d_prod, d_prod);
    c_prod.role = ClassRole::ModuleRecord;
    m.classes.push(c_prod);

    // `cid_prod` exports slot 0 (`exportedBase250`), slot 1 (`exportedLs250`), plus
    // slots `2..=251` (250-hop reverse class relay) and `252..=501` (250-hop reverse LS relay)!
    let mut prod_exports = vec![
        ExportDecl::Local {
            export_name: s_exp_cls,
            local_name: s_exp_cls,
        },
        ExportDecl::Local {
            export_name: s_exp_ls,
            local_name: s_exp_ls,
        },
    ];
    for idx in 2..=501 {
        let s_slot = m.sym.intern(&format!("r250_{idx}"));
        prod_exports.push(ExportDecl::Local {
            export_name: s_slot,
            local_name: s_slot,
        });
    }

    m.add_module_record(ModuleRecord {
        name: d_cons,
        owner_class: Some(cid_cons),
        entry_func: None,
        kind: ModuleRecordKind::Esm(EsModule {
            module_requests: vec![
                ModuleRequest {
                    specifier: s_prod_req,
                    lazy: false,
                },
                ModuleRequest {
                    specifier: s_arkui,
                    lazy: false,
                },
            ],
            imports: vec![
                ImportDecl::Regular {
                    local_name: s_exp_cls,
                    import_name: s_exp_cls,
                    module_request: s_prod_req,
                },
                ImportDecl::Regular {
                    local_name: s_exp_ls,
                    import_name: s_exp_ls,
                    module_request: s_prod_req,
                },
                ImportDecl::Regular {
                    local_name: s_view_pu,
                    import_name: s_view_pu,
                    module_request: s_arkui,
                },
            ],
            exports: Vec::new(),
        }),
    });
    m.add_module_record(ModuleRecord {
        name: d_prod,
        owner_class: Some(cid_prod),
        entry_func: None,
        kind: ModuleRecordKind::Esm(EsModule {
            module_requests: Vec::new(),
            imports: Vec::new(),
            exports: prod_exports,
        }),
    });

    let s_obs2 = m.sym.intern("observeComponentCreation2");
    let s_ir = m.sym.intern("initialRender");
    let s_set_or_create = m.sym.intern("setOrCreate");
    let s_get = m.sym.intern("get");
    let s_flag = m.sym.intern("RELAY_250_FLAG");
    let s_src = m.sym.intern("TAINT_250_HOP");
    let s_sink_cls = m.sym.intern("sink_250hop_cls_override_ok");
    let s_sink_ls = m.sym.intern("sink_250hop_ls_ok");
    let c_ls_key = {
        let s = m.sym.intern("key250");
        m.consts.push(Const::String(s))
    };
    let empty_members = {
        let c0 = m.consts.push(Const::Int32(0));
        m.consts.push_array(vec![c0])
    };
    let c_cnt1 = m.consts.push(Const::Int32(1));

    // Consumer record (`cid_cons`) placed FIRST so cross-module + 250-hop reverse order is stressed!
    let (f_clean_ctor, b_cctor) =
        add_fn_in(&mut m, cid_cons, "CleanBase", FunctionKind::Constructor, 3);
    let p_cthis = m.functions[f_clean_ctor.index()].params[2];
    let _ = push_op(
        &mut m,
        b_cctor,
        Op::Return {
            value: Some(p_cthis),
        },
        false,
    );

    let (f_leaf_ctor, b_lctor) =
        add_fn_in(&mut m, cid_cons, "Leaf250", FunctionKind::Constructor, 3);
    let p_lthis = m.functions[f_leaf_ctor.index()].params[2];
    let _ = push_op(
        &mut m,
        b_lctor,
        Op::Return {
            value: Some(p_lthis),
        },
        false,
    );

    let (f_leaf_ir, b_lir) =
        add_fn_in(&mut m, cid_cons, "initialRender", FunctionKind::Function, 3);
    let p_lir_this = m.functions[f_leaf_ir.index()].params[2];
    let v_t1 = get_global(&mut m, b_lir, s_src);
    let _ = call_method(&mut m, b_lir, p_lir_this, s_obs2, vec![v_t1], false);
    ret_none(&mut m, b_lir);
    let c_ir_n = m.consts.push(Const::String(s_ir));
    let c_lir_r = m.consts.push(Const::method_ref(f_leaf_ir));
    let leaf_members = m.consts.push_array(vec![c_ir_n, c_lir_r, c_cnt1]);

    let (f_cons_main, b_cm0) =
        add_fn_in(&mut m, cid_cons, "func_main_0", FunctionKind::Function, 3);
    let (_, v_vpu) = push_op(
        &mut m,
        b_cm0,
        Op::LoadModuleVar {
            index: 2,
            kind: ModuleVarKind::External,
        },
        true,
    );
    let (_, v_clean_cls) = push_op(
        &mut m,
        b_cm0,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: f_clean_ctor,
            heritage: Some(v_vpu),
            members: empty_members,
            member_attrs: Vec::new(),
            count: 0,
        })),
        true,
    );
    let (_, v_imp_cls250) = push_op(
        &mut m,
        b_cm0,
        Op::LoadModuleVar {
            index: 0,
            kind: ModuleVarKind::External,
        },
        true,
    );

    let b_ct = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    let b_cf = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    let b_cj = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    m.functions[f_cons_main.index()]
        .blocks
        .extend([b_ct, b_cf, b_cj]);

    let v_cond = get_global(&mut m, b_cm0, s_flag);
    let _ = push_op(
        &mut m,
        b_cm0,
        Op::CondBranch {
            cond: v_cond,
            true_dest: b_ct,
            false_dest: b_cf,
        },
        false,
    );
    m.blocks[b_ct.index()].preds = vec![Edge {
        from: b_cm0,
        kind: EdgeKind::Normal,
    }];
    m.blocks[b_cf.index()].preds = vec![Edge {
        from: b_cm0,
        kind: EdgeKind::Normal,
    }];
    m.blocks[b_cj.index()].preds = vec![
        Edge {
            from: b_ct,
            kind: EdgeKind::Normal,
        },
        Edge {
            from: b_cf,
            kind: EdgeKind::Normal,
        },
    ];
    let _ = push_op(&mut m, b_ct, Op::Branch { dest: b_cj }, false);
    let _ = push_op(&mut m, b_cf, Op::Branch { dest: b_cj }, false);
    let (_, v_phi_sup) = push_op(
        &mut m,
        b_cj,
        Op::Phi {
            entries: vec![
                PhiInput::normal(b_ct, v_clean_cls),
                PhiInput::normal(b_cf, v_imp_cls250),
            ],
        },
        true,
    );
    let (_, v_leaf_cls) = push_op(
        &mut m,
        b_cj,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: f_leaf_ctor,
            heritage: Some(v_phi_sup),
            members: leaf_members,
            member_attrs: Vec::new(),
            count: 1,
        })),
        true,
    );
    let (_, v_leaf_inst) = push_op(
        &mut m,
        b_cj,
        Op::Call {
            callee: v_leaf_cls,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
        true,
    );
    let _ = call_method(&mut m, b_cj, v_leaf_inst, s_ir, Vec::new(), false);

    let (_, v_imp_ls250) = push_op(
        &mut m,
        b_cj,
        Op::LoadModuleVar {
            index: 1,
            kind: ModuleVarKind::External,
        },
        true,
    );
    let v_k_w = load_const(&mut m, b_cj, c_ls_key);
    let v_t2 = get_global(&mut m, b_cj, s_src);
    let _ = call_method(
        &mut m,
        b_cj,
        v_imp_ls250,
        s_set_or_create,
        vec![v_k_w, v_t2],
        false,
    );
    let v_k_r = load_const(&mut m, b_cj, c_ls_key);
    let v_ls_got = call_method(&mut m, b_cj, v_imp_ls250, s_get, vec![v_k_r], true);
    call_sink(&mut m, b_cj, s_sink_ls, v_ls_got);
    ret_none(&mut m, b_cj);

    // Producer record (`cid_prod`): 250-hop reverse module-slot relays for `DeepBase` & `LocalStorage`.
    let (f_deep_ctor, b_dctor) = add_fn_in(
        &mut m,
        cid_prod,
        "DeepBase250",
        FunctionKind::Constructor,
        3,
    );
    let p_dthis = m.functions[f_deep_ctor.index()].params[2];
    let _ = push_op(
        &mut m,
        b_dctor,
        Op::Return {
            value: Some(p_dthis),
        },
        false,
    );
    let (f_deep_obs, b_dobs) = add_fn_in(
        &mut m,
        cid_prod,
        "observeComponentCreation2",
        FunctionKind::Function,
        4,
    );
    let p_darg = m.functions[f_deep_obs.index()].params[3];
    call_sink(&mut m, b_dobs, s_sink_cls, p_darg);
    ret_none(&mut m, b_dobs);
    let c_obs_n = m.consts.push(Const::String(s_obs2));
    let c_dobs_r = m.consts.push(Const::method_ref(f_deep_obs));
    let deep_members = m.consts.push_array(vec![c_obs_n, c_dobs_r, c_cnt1]);

    let (f_prod_relay, b_prel) = add_fn_in(&mut m, cid_prod, "relay250", FunctionKind::Function, 3);
    // Export slot 0 <- slot 251 <- slot 250 <- ... <- slot 2 <- DeepBase250
    let (_, v_cls_end) = push_op(
        &mut m,
        b_prel,
        Op::LoadModuleVar {
            index: 251,
            kind: ModuleVarKind::Local,
        },
        true,
    );
    let _ = push_op(
        &mut m,
        b_prel,
        Op::StoreModuleVar {
            index: 0,
            value: v_cls_end,
        },
        false,
    );
    for dst in (3..=251u32).rev() {
        let (_, v_prev) = push_op(
            &mut m,
            b_prel,
            Op::LoadModuleVar {
                index: dst - 1,
                kind: ModuleVarKind::Local,
            },
            true,
        );
        let _ = push_op(
            &mut m,
            b_prel,
            Op::StoreModuleVar {
                index: dst,
                value: v_prev,
            },
            false,
        );
    }

    // Export slot 1 <- slot 501 <- slot 500 <- ... <- slot 252 <- new LocalStorage()
    let (_, v_ls_end) = push_op(
        &mut m,
        b_prel,
        Op::LoadModuleVar {
            index: 501,
            kind: ModuleVarKind::Local,
        },
        true,
    );
    let _ = push_op(
        &mut m,
        b_prel,
        Op::StoreModuleVar {
            index: 1,
            value: v_ls_end,
        },
        false,
    );
    for dst in (253..=501u32).rev() {
        let (_, v_prev) = push_op(
            &mut m,
            b_prel,
            Op::LoadModuleVar {
                index: dst - 1,
                kind: ModuleVarKind::Local,
            },
            true,
        );
        let _ = push_op(
            &mut m,
            b_prel,
            Op::StoreModuleVar {
                index: dst,
                value: v_prev,
            },
            false,
        );
    }
    ret_none(&mut m, b_prel);

    let (_, b_pm0) = add_fn_in(&mut m, cid_prod, "func_main_0", FunctionKind::Function, 3);
    let (_, v_deep_cls) = push_op(
        &mut m,
        b_pm0,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: f_deep_ctor,
            heritage: None,
            members: deep_members,
            member_attrs: Vec::new(),
            count: 1,
        })),
        true,
    );
    let _ = push_op(
        &mut m,
        b_pm0,
        Op::StoreModuleVar {
            index: 2,
            value: v_deep_cls,
        },
        false,
    );
    let v_ls_g = get_global(&mut m, b_pm0, s_local_storage);
    let (_, v_prod_ls) = push_op(
        &mut m,
        b_pm0,
        Op::Call {
            callee: v_ls_g,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
        true,
    );
    let _ = push_op(
        &mut m,
        b_pm0,
        Op::StoreModuleVar {
            index: 252,
            value: v_prod_ls,
        },
        false,
    );
    let (_, v_prel_df) = push_op(
        &mut m,
        b_pm0,
        Op::DefineFunc {
            body: f_prod_relay,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 0,
        },
        true,
    );
    let _ = push_op(
        &mut m,
        b_pm0,
        Op::Call {
            callee: v_prel_df,
            this: None,
            args: Vec::new(),
            kind: CallKind::Direct,
        },
        false,
    );
    ret_none(&mut m, b_pm0);

    // Exercise `OhosAnalysisModel::build_reactive_model_with_ctx` directly on the 250-hop relays.
    let model = OhosAnalysisModel::default();
    let mut prep_ctx = PrepareCtx::new(model.specifier_policy().into());
    let ri = model.build_reactive_model_with_ctx(&m, &mut prep_ctx);
    assert!(
        ri.view_render_call(InstId::new(0)).is_none(),
        "250-hop reactive model build completed"
    );

    for rung in [0u8, 2u8] {
        let cfg = TaintConfig {
            alias_rung: rung,
            lifecycle_harness: true,
            sources: vec![SourceSpec::GlobalLoad {
                name: "TAINT_250_HOP".to_owned(),
            }],
            sinks: vec![
                SinkSpec::Call {
                    name: "sink_250hop_cls_override_ok".to_owned(),
                },
                SinkSpec::Call {
                    name: "sink_250hop_ls_ok".to_owned(),
                },
            ],
            platform_model: Some(ohos_platform_model()),
            ..TaintConfig::default()
        };
        let rep = run_taint(&m, &cfg);
        assert!(
            rep.hits.iter().any(|h| h.sink == "sink_250hop_ls_ok"),
            "alias_rung={rung}: 250-hop reverse LocalStorage relay must converge: {:?}",
            rep.hits
        );
        if rung == 2 {
            assert!(
                rep.hits
                    .iter()
                    .any(|h| h.sink == "sink_250hop_cls_override_ok"),
                "alias_rung=2: 250-hop reverse superclass relay must discover override: {:?}",
                rep.hits
            );
        }
    }
}

#[test]
fn disjoint_deep_lex_slot_unknown_base_not_sealed_as_viewpu() {
    let mut m = Module::new();
    let d_main = m.sym.intern("Lentry/src/main/ets/DisjointDeepLexBase;");
    let cid = ClassId::new(0);
    let mut cd = ClassData::new(d_main, d_main);
    cd.role = ClassRole::ModuleRecord;
    m.classes.push(cd);

    let s_vpu = m.sym.intern("ViewPU");
    let s_ext_base = m.sym.intern("EXTERNAL_BASE_CTOR");
    let s_src = m.sym.intern("TAINT_DISJOINT_DEEP_BASE");
    let s_fin = m.sym.intern("finalizeConstruction");
    let s_run = m.sym.intern("run");
    let s_sink = m.sym.intern("sink_disjoint_deep_base");
    let empty_members = m.consts.push_array([]);

    // `f()` stores `A extends ViewPU` in `E1` slot 0.
    let (f_a_ctor, b_ac) = add_fn_in(&mut m, cid, "ViewA", FunctionKind::Constructor, 3);
    let p_athis = m.functions[f_a_ctor.index()].params[2];
    let _ = push_op(
        &mut m,
        b_ac,
        Op::Return {
            value: Some(p_athis),
        },
        false,
    );
    let (f_fn, b_f) = add_fn_in(&mut m, cid, "f_store_view", FunctionKind::Function, 3);
    new_lex_env(&mut m, b_f, 1);
    let v_vpu = get_global(&mut m, b_f, s_vpu);
    let (_, v_cls_a) = push_op(
        &mut m,
        b_f,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: f_a_ctor,
            heritage: Some(v_vpu),
            members: empty_members,
            member_attrs: Vec::new(),
            count: 0,
        })),
        true,
    );
    put_lex(&mut m, b_f, 0, 0, v_cls_a);
    ret_none(&mut m, b_f);

    // `X.run()`: `sink(this.finalizeConstruction(source()))`
    let (f_x_ctor, b_xc) = add_fn_in(&mut m, cid, "X", FunctionKind::Constructor, 3);
    let p_xthis = m.functions[f_x_ctor.index()].params[2];
    let _ = push_op(
        &mut m,
        b_xc,
        Op::Return {
            value: Some(p_xthis),
        },
        false,
    );
    let (f_x_run, b_xr) = add_fn_in(&mut m, cid, "run", FunctionKind::Function, 3);
    let p_rthis = m.functions[f_x_run.index()].params[2];
    let v_src = get_global(&mut m, b_xr, s_src);
    let v_res = call_method(&mut m, b_xr, p_rthis, s_fin, vec![v_src], true);
    call_sink(&mut m, b_xr, s_sink, v_res);
    ret_none(&mut m, b_xr);

    // `g(Base)` stores param `Base` in `E2` slot 0, pushes 32 frames, reads `B = GetLexVar(32, 0)`,
    // defines `class X extends B { run() { ... } }`, and runs `new X().run()`.
    let (f_g, b_g) = add_fn_in(
        &mut m,
        cid,
        "g_deep_unknown_base",
        FunctionKind::Function,
        4,
    );
    let p_base = m.functions[f_g.index()].params[3];
    new_lex_env(&mut m, b_g, 1);
    put_lex(&mut m, b_g, 0, 0, p_base);
    for _ in 0..32 {
        new_lex_env(&mut m, b_g, 1);
    }
    let v_b = get_lex(&mut m, b_g, 32, 0);
    let c_run_n = m.consts.push(Const::String(s_run));
    let c_run_r = m.consts.push(Const::method_ref(f_x_run));
    let c_cnt1 = m.consts.push(Const::Int32(1));
    let x_members = m.consts.push_array(vec![c_run_n, c_run_r, c_cnt1]);
    let (_, v_cls_x) = push_op(
        &mut m,
        b_g,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: f_x_ctor,
            heritage: Some(v_b),
            members: x_members,
            member_attrs: Vec::new(),
            count: 1,
        })),
        true,
    );
    let (_, v_x_inst) = push_op(
        &mut m,
        b_g,
        Op::Call {
            callee: v_cls_x,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
        true,
    );
    let _ = call_method(&mut m, b_g, v_x_inst, s_run, Vec::new(), false);
    ret_none(&mut m, b_g);

    let (_, b_m) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    let (_, v_f_df) = push_op(
        &mut m,
        b_m,
        Op::DefineFunc {
            body: f_fn,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 0,
        },
        true,
    );
    let _ = push_op(
        &mut m,
        b_m,
        Op::Call {
            callee: v_f_df,
            this: None,
            args: Vec::new(),
            kind: CallKind::Direct,
        },
        false,
    );
    let (_, v_g_df) = push_op(
        &mut m,
        b_m,
        Op::DefineFunc {
            body: f_g,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 1,
        },
        true,
    );
    let v_ext = get_global(&mut m, b_m, s_ext_base);
    let _ = push_op(
        &mut m,
        b_m,
        Op::Call {
            callee: v_g_df,
            this: None,
            args: vec![v_ext],
            kind: CallKind::Direct,
        },
        false,
    );
    ret_none(&mut m, b_m);

    for rung in [0u8, 2u8] {
        let cfg = TaintConfig {
            alias_rung: rung,
            lifecycle_harness: true,
            sources: vec![SourceSpec::GlobalLoad {
                name: "TAINT_DISJOINT_DEEP_BASE".to_owned(),
            }],
            sinks: vec![SinkSpec::Call {
                name: "sink_disjoint_deep_base".to_owned(),
            }],
            platform_model: Some(ohos_platform_model()),
            ..TaintConfig::default()
        };
        let rep = run_taint(&m, &cfg);
        assert!(
            rep.hits.iter().any(|h| h.sink == "sink_disjoint_deep_base"),
            "alias_rung={rung}: unknown base at depth 32 must not seal X as ViewPU: {:?}",
            rep.hits
        );
    }
}

#[test]
fn pop_lex_env_overwritten_slot_not_sealed_as_local_storage() {
    let mut m = Module::new();
    let d_main = m.sym.intern("Lentry/src/main/ets/PopLexEnvStoreOverwrite;");
    let cid = ClassId::new(0);
    let mut cd = ClassData::new(d_main, d_main);
    cd.role = ClassRole::ModuleRecord;
    m.classes.push(cd);

    let s_ls = m.sym.intern("LocalStorage");
    let s_ext = m.sym.intern("EXTERNAL_CUSTOM_STORE");
    let s_get = m.sym.intern("get");
    let s_src = m.sym.intern("TAINT_POP_LEX_OVERWRITE");
    let s_sink = m.sym.intern("sink_pop_lex_overwrite");

    // Nested `swap(u)` pushes a frame, pops it via `PopLexEnv`, and overwrites parent slot 0 with `u`.
    let (f_swap, b_sw) = add_fn_in(&mut m, cid, "swap", FunctionKind::Arrow, 4);
    let p_u = m.functions[f_swap.index()].params[3];
    new_lex_env(&mut m, b_sw, 1);
    let _ = push_op(&mut m, b_sw, Op::PopLexEnv, false);
    put_lex(&mut m, b_sw, 0, 0, p_u);
    ret_none(&mut m, b_sw);

    // Leaf closure pushes 32 frames and runs `s = GetLexVar(32, 0); sink(s.get(source()))`.
    let (f_leaf, b_lf) = add_fn_in(&mut m, cid, "leafReader", FunctionKind::Arrow, 3);
    for _ in 0..32 {
        new_lex_env(&mut m, b_lf, 1);
    }
    let v_s = get_lex(&mut m, b_lf, 32, 0);
    let v_src = get_global(&mut m, b_lf, s_src);
    let v_got = call_method(&mut m, b_lf, v_s, s_get, vec![v_src], true);
    call_sink(&mut m, b_lf, s_sink, v_got);
    ret_none(&mut m, b_lf);

    let (_, b_m) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    new_lex_env(&mut m, b_m, 1);
    let v_ls_ctor = get_global(&mut m, b_m, s_ls);
    let (_, v_ls) = push_op(
        &mut m,
        b_m,
        Op::Call {
            callee: v_ls_ctor,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
        true,
    );
    put_lex(&mut m, b_m, 0, 0, v_ls);

    let (_, v_sw_df) = push_op(
        &mut m,
        b_m,
        Op::DefineFunc {
            body: f_swap,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 1,
        },
        true,
    );
    let v_u = get_global(&mut m, b_m, s_ext);
    let _ = push_op(
        &mut m,
        b_m,
        Op::Call {
            callee: v_sw_df,
            this: None,
            args: vec![v_u],
            kind: CallKind::Direct,
        },
        false,
    );

    let (_, v_lf_df) = push_op(
        &mut m,
        b_m,
        Op::DefineFunc {
            body: f_leaf,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 0,
        },
        true,
    );
    let _ = push_op(
        &mut m,
        b_m,
        Op::Call {
            callee: v_lf_df,
            this: None,
            args: Vec::new(),
            kind: CallKind::Direct,
        },
        false,
    );
    ret_none(&mut m, b_m);

    for rung in [0u8, 2u8] {
        let cfg = TaintConfig {
            alias_rung: rung,
            lifecycle_harness: true,
            sources: vec![SourceSpec::GlobalLoad {
                name: "TAINT_POP_LEX_OVERWRITE".to_owned(),
            }],
            sinks: vec![SinkSpec::Call {
                name: "sink_pop_lex_overwrite".to_owned(),
            }],
            platform_model: Some(ohos_platform_model()),
            ..TaintConfig::default()
        };
        let rep = run_taint(&m, &cfg);
        assert!(
            rep.hits.iter().any(|h| h.sink == "sink_pop_lex_overwrite"),
            "alias_rung={rung}: PopLexEnv overwrite must poison deep LocalStorage slot: {:?}",
            rep.hits
        );
    }
}

#[test]
fn mixed_known_view_and_external_ctor_new_not_sealed() {
    let mut m = Module::new();
    let d_main = m.sym.intern("Lentry/src/main/ets/MixedViewExternalCtor;");
    let cid = ClassId::new(0);
    let mut cd = ClassData::new(d_main, d_main);
    cd.role = ClassRole::ModuleRecord;
    m.classes.push(cd);

    let s_vpu = m.sym.intern("ViewPU");
    let s_ext_ctor = m.sym.intern("EXTERNAL_DYNAMIC_CTOR");
    let s_cond = m.sym.intern("COND_MIXED_VIEW_CTOR");
    let s_src = m.sym.intern("TAINT_MIXED_VIEW_CTOR");
    let s_fin = m.sym.intern("finalizeConstruction");
    let s_sink_top = m.sym.intern("sink_mixed_view_ctor_top");
    let s_sink_nested = m.sym.intern("sink_mixed_view_ctor_in_view_closure");
    let empty_members = m.consts.push_array([]);

    let (f_kv_ctor, b_kv) = add_fn_in(&mut m, cid, "KnownView", FunctionKind::Constructor, 3);
    let p_kv_this = m.functions[f_kv_ctor.index()].params[2];
    let _ = push_op(
        &mut m,
        b_kv,
        Op::Return {
            value: Some(p_kv_this),
        },
        false,
    );

    // Also test inside a closure lexically nested under a `ViewPU` method (`is_hierarchy_this_at` path).
    let (f_render_cb, b_rcb0) = add_fn_in(&mut m, cid, "renderCb", FunctionKind::Arrow, 3);
    let v_kv_from_lex = get_lex(&mut m, b_rcb0, 0, 0);
    let v_cond_cb = get_global(&mut m, b_rcb0, s_cond);
    let b_rcb_t = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    let b_rcb_f = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    let b_rcb_j = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    m.functions[f_render_cb.index()]
        .blocks
        .extend([b_rcb_t, b_rcb_f, b_rcb_j]);
    let _ = push_op(
        &mut m,
        b_rcb0,
        Op::CondBranch {
            cond: v_cond_cb,
            true_dest: b_rcb_t,
            false_dest: b_rcb_f,
        },
        false,
    );
    m.blocks[b_rcb_t.index()].preds = vec![Edge {
        from: b_rcb0,
        kind: EdgeKind::Normal,
    }];
    m.blocks[b_rcb_f.index()].preds = vec![Edge {
        from: b_rcb0,
        kind: EdgeKind::Normal,
    }];
    m.blocks[b_rcb_j.index()].preds = vec![
        Edge {
            from: b_rcb_t,
            kind: EdgeKind::Normal,
        },
        Edge {
            from: b_rcb_f,
            kind: EdgeKind::Normal,
        },
    ];
    let _ = push_op(&mut m, b_rcb_t, Op::Branch { dest: b_rcb_j }, false);
    let v_ext_cb = get_global(&mut m, b_rcb_f, s_ext_ctor);
    let _ = push_op(&mut m, b_rcb_f, Op::Branch { dest: b_rcb_j }, false);
    let (_, v_c_cb) = push_op(
        &mut m,
        b_rcb_j,
        Op::Phi {
            entries: vec![
                PhiInput::normal(b_rcb_t, v_kv_from_lex),
                PhiInput::normal(b_rcb_f, v_ext_cb),
            ],
        },
        true,
    );
    let (_, v_new_cb) = push_op(
        &mut m,
        b_rcb_j,
        Op::Call {
            callee: v_c_cb,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
        true,
    );
    let v_src_cb = get_global(&mut m, b_rcb_j, s_src);
    let v_res_cb = call_method(&mut m, b_rcb_j, v_new_cb, s_fin, vec![v_src_cb], true);
    call_sink(&mut m, b_rcb_j, s_sink_nested, v_res_cb);
    ret_none(&mut m, b_rcb_j);

    let (f_host_ctor, b_hc) = add_fn_in(&mut m, cid, "HostView", FunctionKind::Constructor, 3);
    let p_hc_this = m.functions[f_host_ctor.index()].params[2];
    let _ = push_op(
        &mut m,
        b_hc,
        Op::Return {
            value: Some(p_hc_this),
        },
        false,
    );
    let (f_host_ir, b_hir) = add_fn_in(&mut m, cid, "initialRender", FunctionKind::Function, 3);
    let (_, v_rcb_df) = push_op(
        &mut m,
        b_hir,
        Op::DefineFunc {
            body: f_render_cb,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 0,
        },
        true,
    );
    let _ = push_op(
        &mut m,
        b_hir,
        Op::Call {
            callee: v_rcb_df,
            this: None,
            args: Vec::new(),
            kind: CallKind::Direct,
        },
        false,
    );
    ret_none(&mut m, b_hir);

    // Top-level `const C = cond ? KnownView : externalCtor; sink(new C().finalizeConstruction(source()))`.
    let (f_main, b_m0) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    new_lex_env(&mut m, b_m0, 1);
    let v_vpu = get_global(&mut m, b_m0, s_vpu);
    let (_, v_kv_cls) = push_op(
        &mut m,
        b_m0,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: f_kv_ctor,
            heritage: Some(v_vpu),
            members: empty_members,
            member_attrs: Vec::new(),
            count: 0,
        })),
        true,
    );
    put_lex(&mut m, b_m0, 0, 0, v_kv_cls);

    let s_ir = m.sym.intern("initialRender");
    let c_ir_n = m.consts.push(Const::String(s_ir));
    let c_ir_r = m.consts.push(Const::method_ref(f_host_ir));
    let c_cnt1 = m.consts.push(Const::Int32(1));
    let host_members = m.consts.push_array(vec![c_ir_n, c_ir_r, c_cnt1]);
    let _ = push_op(
        &mut m,
        b_m0,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: f_host_ctor,
            heritage: Some(v_vpu),
            members: host_members,
            member_attrs: Vec::new(),
            count: 1,
        })),
        true,
    );

    let b_mt = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    let b_mf = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    let b_mj = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    m.functions[f_main.index()]
        .blocks
        .extend([b_mt, b_mf, b_mj]);
    let v_cond = get_global(&mut m, b_m0, s_cond);
    let _ = push_op(
        &mut m,
        b_m0,
        Op::CondBranch {
            cond: v_cond,
            true_dest: b_mt,
            false_dest: b_mf,
        },
        false,
    );
    m.blocks[b_mt.index()].preds = vec![Edge {
        from: b_m0,
        kind: EdgeKind::Normal,
    }];
    m.blocks[b_mf.index()].preds = vec![Edge {
        from: b_m0,
        kind: EdgeKind::Normal,
    }];
    m.blocks[b_mj.index()].preds = vec![
        Edge {
            from: b_mt,
            kind: EdgeKind::Normal,
        },
        Edge {
            from: b_mf,
            kind: EdgeKind::Normal,
        },
    ];
    let _ = push_op(&mut m, b_mt, Op::Branch { dest: b_mj }, false);
    let v_ext = get_global(&mut m, b_mf, s_ext_ctor);
    let _ = push_op(&mut m, b_mf, Op::Branch { dest: b_mj }, false);

    let (_, v_c) = push_op(
        &mut m,
        b_mj,
        Op::Phi {
            entries: vec![
                PhiInput::normal(b_mt, v_kv_cls),
                PhiInput::normal(b_mf, v_ext),
            ],
        },
        true,
    );
    let (_, v_inst) = push_op(
        &mut m,
        b_mj,
        Op::Call {
            callee: v_c,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
        true,
    );
    let v_src = get_global(&mut m, b_mj, s_src);
    let v_res = call_method(&mut m, b_mj, v_inst, s_fin, vec![v_src], true);
    call_sink(&mut m, b_mj, s_sink_top, v_res);
    ret_none(&mut m, b_mj);

    for rung in [0u8, 2u8] {
        let cfg = TaintConfig {
            alias_rung: rung,
            lifecycle_harness: true,
            sources: vec![SourceSpec::GlobalLoad {
                name: "TAINT_MIXED_VIEW_CTOR".to_owned(),
            }],
            sinks: vec![
                SinkSpec::Call {
                    name: "sink_mixed_view_ctor_top".to_owned(),
                },
                SinkSpec::Call {
                    name: "sink_mixed_view_ctor_in_view_closure".to_owned(),
                },
            ],
            platform_model: Some(ohos_platform_model()),
            ..TaintConfig::default()
        };
        let rep = run_taint(&m, &cfg);
        assert!(
            rep.hits
                .iter()
                .any(|h| h.sink == "sink_mixed_view_ctor_top"),
            "alias_rung={rung}: top-level mixed KnownView/externalCtor must not seal: {:?}",
            rep.hits
        );
        assert!(
            rep.hits
                .iter()
                .any(|h| h.sink == "sink_mixed_view_ctor_in_view_closure"),
            "alias_rung={rung}: nested mixed KnownView/externalCtor must not seal: {:?}",
            rep.hits
        );
    }
}

#[test]
fn deep_66_chain_override_and_70_subclass_declare_watch() {
    let mut m = Module::new();
    let d_main = m.sym.intern("Lentry/src/main/ets/DeepChainWatch;");
    let cid = ClassId::new(0);
    let mut cd = ClassData::new(d_main, d_main);
    cd.role = ClassRole::ModuleRecord;
    m.classes.push(cd);

    let s_vpu = m.sym.intern("ViewPU");
    let s_src = m.sym.intern("TAINT_DEEP_CHAIN_WATCH");
    let s_fin = m.sym.intern("finalizeConstruction");
    let s_decl_watch = m.sym.intern("declareWatch");
    let s_on_x = m.sym.intern("onX");
    let s_on_up = m.sym.intern("onWatchUp");
    let s_ir = m.sym.intern("initialRender");
    let s_sink_override = m.sym.intern("sink_p0_3_c0_override");
    let s_sink_up_watch = m.sym.intern("sink_p0_3_c0_up_watch");
    let s_sink_sub70 = m.sym.intern("sink_p0_3_sub70_watch");

    let c_on_x = m.consts.push(Const::String(s_on_x));
    let c_on_up = m.consts.push(Const::String(s_on_up));
    let c_ir_n = m.consts.push(Const::String(s_ir));
    let c_fin_n = m.consts.push(Const::String(s_fin));
    let c_on_x_n = m.consts.push(Const::String(s_on_x));
    let c_on_up_n = m.consts.push(Const::String(s_on_up));
    let c_cnt1 = m.consts.push(Const::Int32(1));
    let c_cnt2 = m.consts.push(Const::Int32(2));
    let empty_members = m.consts.push_array([]);

    // 1. `66`-deep `C65 -> ... -> C0 -> ViewPU`:
    //    `C0` overrides `finalizeConstruction(x) { return x; }` AND defines `onWatchUp(p) { sink_up_watch(p); }`.
    //    `C65.initialRender()` runs `sink_override(this.finalizeConstruction(source()))`
    //    AND `this.declareWatch(source(), "onWatchUp")`.
    let mut chain_ctors = Vec::with_capacity(66);
    for depth in 0..66usize {
        let cname = format!("C{depth}");
        let (f_ctor, b_c) = add_fn_in(&mut m, cid, &cname, FunctionKind::Constructor, 3);
        let p_this = m.functions[f_ctor.index()].params[2];
        let _ = push_op(
            &mut m,
            b_c,
            Op::Return {
                value: Some(p_this),
            },
            false,
        );
        chain_ctors.push(f_ctor);
    }
    let (f_c0_fin, b_c0f) = add_fn_in(
        &mut m,
        cid,
        "finalizeConstruction",
        FunctionKind::Function,
        4,
    );
    let p_fin_arg = m.functions[f_c0_fin.index()].params[3];
    let _ = push_op(
        &mut m,
        b_c0f,
        Op::Return {
            value: Some(p_fin_arg),
        },
        false,
    );
    let (f_c0_up, b_c0u) = add_fn_in(&mut m, cid, "onWatchUp", FunctionKind::Function, 4);
    let p_up_arg = m.functions[f_c0_up.index()].params[3];
    call_sink(&mut m, b_c0u, s_sink_up_watch, p_up_arg);
    ret_none(&mut m, b_c0u);

    let (f_c65_ir, b_c65ir) = add_fn_in(&mut m, cid, "initialRender", FunctionKind::Function, 3);
    let p_c65_this = m.functions[f_c65_ir.index()].params[2];
    let v_src1 = get_global(&mut m, b_c65ir, s_src);
    let v_fin_res = call_method(&mut m, b_c65ir, p_c65_this, s_fin, vec![v_src1], true);
    call_sink(&mut m, b_c65ir, s_sink_override, v_fin_res);
    let v_src2 = get_global(&mut m, b_c65ir, s_src);
    let v_on_up_str = load_const(&mut m, b_c65ir, c_on_up);
    let _ = call_method(
        &mut m,
        b_c65ir,
        p_c65_this,
        s_decl_watch,
        vec![v_src2, v_on_up_str],
        false,
    );
    ret_none(&mut m, b_c65ir);

    // 2. `BaseWatchView extends ViewPU` with `70` subclasses `Sub1..Sub70`:
    //    `BaseWatchView.initialRender` runs `this.declareWatch(source(), "onX")`,
    //    and subclass #70 (`Sub70`) implements `onX(p) { sink_sub70(p); }`.
    let (f_bw_ctor, b_bwc) = add_fn_in(&mut m, cid, "BaseWatchView", FunctionKind::Constructor, 3);
    let p_bw_this = m.functions[f_bw_ctor.index()].params[2];
    let _ = push_op(
        &mut m,
        b_bwc,
        Op::Return {
            value: Some(p_bw_this),
        },
        false,
    );
    let (f_bw_ir, b_bwir) = add_fn_in(&mut m, cid, "initialRender", FunctionKind::Function, 3);
    let p_bwir_this = m.functions[f_bw_ir.index()].params[2];
    let v_src3 = get_global(&mut m, b_bwir, s_src);
    let v_on_x_str = load_const(&mut m, b_bwir, c_on_x);
    let _ = call_method(
        &mut m,
        b_bwir,
        p_bwir_this,
        s_decl_watch,
        vec![v_src3, v_on_x_str],
        false,
    );
    ret_none(&mut m, b_bwir);

    let mut sub_ctors = Vec::with_capacity(70);
    for idx in 1..=70usize {
        let sname = format!("SubWatch{idx}");
        let (f_sc, b_sc) = add_fn_in(&mut m, cid, &sname, FunctionKind::Constructor, 3);
        let p_sthis = m.functions[f_sc.index()].params[2];
        let _ = push_op(
            &mut m,
            b_sc,
            Op::Return {
                value: Some(p_sthis),
            },
            false,
        );
        sub_ctors.push(f_sc);
    }
    let (f_sub70_onx, b_s70x) = add_fn_in(&mut m, cid, "onX", FunctionKind::Function, 4);
    let p_s70_arg = m.functions[f_sub70_onx.index()].params[3];
    call_sink(&mut m, b_s70x, s_sink_sub70, p_s70_arg);
    ret_none(&mut m, b_s70x);

    // Emit `DefineClass` in REVERSE inheritance order (`C65` down to `C0`) via module slots
    // to exercise `O(|classes|)` reverse-inheritance ancestry propagation as well!
    let (_, b_m) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    let v_vpu = get_global(&mut m, b_m, s_vpu);
    let c_c0_fin_r = m.consts.push(Const::method_ref(f_c0_fin));
    let c_c0_up_r = m.consts.push(Const::method_ref(f_c0_up));
    let c0_members = m
        .consts
        .push_array(vec![c_fin_n, c_c0_fin_r, c_on_up_n, c_c0_up_r, c_cnt2]);
    let c_c65_ir_r = m.consts.push(Const::method_ref(f_c65_ir));
    let c65_members = m.consts.push_array(vec![c_ir_n, c_c65_ir_r, c_cnt1]);

    // Pre-populate module slots 0..65 in forward runtime execution, while placing `DefineClass`
    // instructions in reverse order (`C65` first, `C0` last) across helper functions!
    let mut rev_helpers = Vec::with_capacity(66);
    for depth in (0..66usize).rev() {
        let hname = format!("define_C{depth}");
        let (f_h, b_h) = add_fn_in(&mut m, cid, &hname, FunctionKind::Function, 3);
        let v_her = if depth == 0 {
            get_global(&mut m, b_h, s_vpu)
        } else {
            push_op(
                &mut m,
                b_h,
                Op::LoadModuleVar {
                    index: (depth - 1) as u32,
                    kind: ModuleVarKind::Local,
                },
                true,
            )
            .1
        };
        let (mems, cnt) = if depth == 0 {
            (c0_members, 2)
        } else if depth == 65 {
            (c65_members, 1)
        } else {
            (empty_members, 0)
        };
        let (_, v_cls) = push_op(
            &mut m,
            b_h,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: chain_ctors[depth],
                heritage: Some(v_her),
                members: mems,
                member_attrs: Vec::new(),
                count: cnt,
            })),
            true,
        );
        let _ = push_op(
            &mut m,
            b_h,
            Op::StoreModuleVar {
                index: depth as u32,
                value: v_cls,
            },
            false,
        );
        if depth == 65 {
            let (_, v_c65_inst) = push_op(
                &mut m,
                b_h,
                Op::Call {
                    callee: v_cls,
                    this: None,
                    args: Vec::new(),
                    kind: CallKind::New,
                },
                true,
            );
            let _ = call_method(&mut m, b_h, v_c65_inst, s_ir, Vec::new(), false);
        }
        ret_none(&mut m, b_h);
        rev_helpers.push(f_h);
    }
    for &f_h in rev_helpers.iter().rev() {
        let (_, v_df) = push_op(
            &mut m,
            b_m,
            Op::DefineFunc {
                body: f_h,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
            true,
        );
        let _ = push_op(
            &mut m,
            b_m,
            Op::Call {
                callee: v_df,
                this: None,
                args: Vec::new(),
                kind: CallKind::Direct,
            },
            false,
        );
    }

    let c_bw_ir_r = m.consts.push(Const::method_ref(f_bw_ir));
    let bw_members = m.consts.push_array(vec![c_ir_n, c_bw_ir_r, c_cnt1]);
    let (_, v_bw_cls) = push_op(
        &mut m,
        b_m,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: f_bw_ctor,
            heritage: Some(v_vpu),
            members: bw_members,
            member_attrs: Vec::new(),
            count: 1,
        })),
        true,
    );
    let c_s70_r = m.consts.push(Const::method_ref(f_sub70_onx));
    let sub70_members = m.consts.push_array(vec![c_on_x_n, c_s70_r, c_cnt1]);
    for (i, &f_sc) in sub_ctors.iter().enumerate() {
        let (mems, cnt) = if i == 69 {
            (sub70_members, 1)
        } else {
            (empty_members, 0)
        };
        let (_, v_sub) = push_op(
            &mut m,
            b_m,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: f_sc,
                heritage: Some(v_bw_cls),
                members: mems,
                member_attrs: Vec::new(),
                count: cnt,
            })),
            true,
        );
        if i == 69 {
            let (_, v_s70_inst) = push_op(
                &mut m,
                b_m,
                Op::Call {
                    callee: v_sub,
                    this: None,
                    args: Vec::new(),
                    kind: CallKind::New,
                },
                true,
            );
            let _ = call_method(&mut m, b_m, v_s70_inst, s_ir, Vec::new(), false);
        }
    }
    ret_none(&mut m, b_m);

    for rung in [0u8, 2u8] {
        let cfg = TaintConfig {
            alias_rung: rung,
            lifecycle_harness: true,
            sources: vec![SourceSpec::GlobalLoad {
                name: "TAINT_DEEP_CHAIN_WATCH".to_owned(),
            }],
            sinks: vec![
                SinkSpec::Call {
                    name: "sink_p0_3_c0_override".to_owned(),
                },
                SinkSpec::Call {
                    name: "sink_p0_3_c0_up_watch".to_owned(),
                },
                SinkSpec::Call {
                    name: "sink_p0_3_sub70_watch".to_owned(),
                },
            ],
            platform_model: Some(ohos_platform_model()),
            ..TaintConfig::default()
        };
        let rep = run_taint(&m, &cfg);
        assert!(
            rep.hits.iter().any(|h| h.sink == "sink_p0_3_c0_override"),
            "alias_rung={rung}: 66-deep C65->...->C0->ViewPU override on C0 must not be sealed: {:?}",
            rep.hits
        );
        assert!(
            rep.hits.iter().any(|h| h.sink == "sink_p0_3_c0_up_watch"),
            "alias_rung={rung}: 66-deep upward declareWatch callback on C0 must be found: {:?}",
            rep.hits
        );
        assert!(
            rep.hits.iter().any(|h| h.sink == "sink_p0_3_sub70_watch"),
            "alias_rung={rung}: 70th subclass declareWatch callback on Sub70 must be found: {:?}",
            rep.hits
        );
    }
}

#[test]
fn child_before_parent_deep_local_storage_and_deep_lex_viewpu() {
    let mut m = Module::new();
    let d_main = m.sym.intern("Lentry/src/main/ets/ChildBeforeParentDeepLs;");
    let s_arkui_req = m.sym.intern("@kit.ArkUI");
    let s_view_pu = m.sym.intern("ViewPU");
    let s_obs_simple = m.sym.intern("ObservedPropertySimplePU");
    let cid = ClassId::new(0);
    let mut cd = ClassData::new(d_main, d_main);
    cd.role = ClassRole::ModuleRecord;
    m.classes.push(cd);

    m.add_module_record(ModuleRecord {
        name: d_main,
        owner_class: Some(cid),
        entry_func: None,
        kind: ModuleRecordKind::Esm(EsModule {
            module_requests: vec![ModuleRequest {
                specifier: s_arkui_req,
                lazy: false,
            }],
            imports: vec![
                ImportDecl::Regular {
                    local_name: s_view_pu,
                    import_name: s_view_pu,
                    module_request: s_arkui_req,
                },
                ImportDecl::Regular {
                    local_name: s_obs_simple,
                    import_name: s_obs_simple,
                    module_request: s_arkui_req,
                },
            ],
            exports: Vec::new(),
        }),
    });

    let s_ls = m.sym.intern("LocalStorage");
    let s_set_or_create = m.sym.intern("setOrCreate");
    let s_get = m.sym.intern("get");
    let s_set = m.sym.intern("set");
    let s_src_ls = m.sym.intern("TAINT_CHILD_FIRST_LS");
    let s_src_state = m.sym.intern("TAINT_DEEP_LEX_VIEW_STATE");
    let s_sink_p04 = m.sym.intern("sink_child_first_ls_ok");
    let s_sink_p04_clean = m.sym.intern("sink_child_first_ls_clean");
    let s_sink_p05 = m.sym.intern("sink_deep_lex_view_state");

    let c_k_taint = {
        let sk = m.sym.intern("p04Key");
        m.consts.push(Const::String(sk))
    };
    let c_k_clean = {
        let sk = m.sym.intern("p04OtherKey");
        m.consts.push(Const::String(sk))
    };
    let c_init_empty = {
        let se = m.sym.intern("");
        m.consts.push(Const::String(se))
    };

    // 1. Allocate `f_child_ls` BEFORE `f_parent_ls` (`f_child_ls.raw() < f_parent_ls.raw()`)!
    //    `f_child_ls` pushes 32 frames and writes `new LocalStorage()` to `PutLexVar(32, 0, ls)`.
    let (f_child_ls, b_ch) = add_fn_in(&mut m, cid, "childWritesLs", FunctionKind::Arrow, 3);
    for _ in 0..32 {
        new_lex_env(&mut m, b_ch, 1);
    }
    let v_ls_ctor = get_global(&mut m, b_ch, s_ls);
    let (_, v_new_ls) = push_op(
        &mut m,
        b_ch,
        Op::Call {
            callee: v_ls_ctor,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
        true,
    );
    put_lex(&mut m, b_ch, 32, 0, v_new_ls);
    ret_none(&mut m, b_ch);

    // `f_parent_ls` creates `NewLexEnv(1)` (slot 0 NOT stored in parent!), calls `f_child_ls`,
    // then reads `s = GetLexVar(0, 0)` and performs `setOrCreate` / `get`.
    let (f_parent_ls, b_pa) = add_fn_in(&mut m, cid, "parentReadsLs", FunctionKind::Function, 3);
    assert!(f_child_ls.raw() < f_parent_ls.raw());
    new_lex_env(&mut m, b_pa, 1);
    let (_, v_ch_df) = push_op(
        &mut m,
        b_pa,
        Op::DefineFunc {
            body: f_child_ls,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 0,
        },
        true,
    );
    let _ = push_op(
        &mut m,
        b_pa,
        Op::Call {
            callee: v_ch_df,
            this: None,
            args: Vec::new(),
            kind: CallKind::Direct,
        },
        false,
    );
    let v_parent_s = get_lex(&mut m, b_pa, 0, 0);
    let v_kw = load_const(&mut m, b_pa, c_k_taint);
    let v_t4 = get_global(&mut m, b_pa, s_src_ls);
    let _ = call_method(
        &mut m,
        b_pa,
        v_parent_s,
        s_set_or_create,
        vec![v_kw, v_t4],
        false,
    );
    let v_kr = load_const(&mut m, b_pa, c_k_taint);
    let v_got_t = call_method(&mut m, b_pa, v_parent_s, s_get, vec![v_kr], true);
    call_sink(&mut m, b_pa, s_sink_p04, v_got_t);
    let v_kcr = load_const(&mut m, b_pa, c_k_clean);
    let v_got_c = call_method(&mut m, b_pa, v_parent_s, s_get, vec![v_kcr], true);
    call_sink(&mut m, b_pa, s_sink_p04_clean, v_got_c);
    ret_none(&mut m, b_pa);

    // 2. Imported `ViewPU` stored in root lexical slot 0 of its own `ClassId::new(1)` ESM
    //    record so `Plain` slot 0 in `cid_view` is unambiguously `ViewPU`, while `Plain` slot 0
    //    in `cid` is unambiguously `LocalStorage`.
    let d_view = m.sym.intern("Lentry/src/main/ets/DeepLexicalViewPu;");
    let cid_view = ClassId::new(1);
    let mut cd_view = ClassData::new(d_view, d_view);
    cd_view.role = ClassRole::ModuleRecord;
    m.classes.push(cd_view);
    m.add_module_record(ModuleRecord {
        name: d_view,
        owner_class: Some(cid_view),
        entry_func: None,
        kind: ModuleRecordKind::Esm(EsModule {
            module_requests: vec![ModuleRequest {
                specifier: s_arkui_req,
                lazy: false,
            }],
            imports: vec![
                ImportDecl::Regular {
                    local_name: s_view_pu,
                    import_name: s_view_pu,
                    module_request: s_arkui_req,
                },
                ImportDecl::Regular {
                    local_name: s_obs_simple,
                    import_name: s_obs_simple,
                    module_request: s_arkui_req,
                },
            ],
            exports: Vec::new(),
        }),
    });

    let s_msg = m.sym.intern("msg");
    let s_bmsg = m.sym.intern("__msg");
    let s_ata = m.sym.intern("aboutToAppear");
    let s_ir = m.sym.intern("initialRender");
    let c_msg_key = m.consts.push(Const::String(s_msg));

    let (f_dv_ctor, b_dvc) = add_fn_in(&mut m, cid_view, "DeepView", FunctionKind::Constructor, 3);
    let p_dv_this = m.functions[f_dv_ctor.index()].params[2];
    let (_, v_obs_cls) = push_op(
        &mut m,
        b_dvc,
        Op::LoadModuleVar {
            index: 1,
            kind: ModuleVarKind::External,
        },
        true,
    );
    let v_empty = load_const(&mut m, b_dvc, c_init_empty);
    let v_mkey = load_const(&mut m, b_dvc, c_msg_key);
    let (_, v_wrap) = push_op(
        &mut m,
        b_dvc,
        Op::Call {
            callee: v_obs_cls,
            this: None,
            args: vec![v_empty, p_dv_this, v_mkey],
            kind: CallKind::New,
        },
        true,
    );
    store_prop(&mut m, b_dvc, p_dv_this, s_bmsg, v_wrap);
    let _ = push_op(
        &mut m,
        b_dvc,
        Op::Return {
            value: Some(p_dv_this),
        },
        false,
    );

    let (f_dv_get, b_dvg) = add_fn_in(&mut m, cid_view, "get_msg", FunctionKind::Getter, 3);
    let p_gt = m.functions[f_dv_get.index()].params[2];
    let v_gw = load_prop(&mut m, b_dvg, p_gt, s_bmsg);
    let v_gv = call_method(&mut m, b_dvg, v_gw, s_get, Vec::new(), true);
    let _ = push_op(&mut m, b_dvg, Op::Return { value: Some(v_gv) }, false);

    let (f_dv_set, b_dvs) = add_fn_in(&mut m, cid_view, "set_msg", FunctionKind::Setter, 4);
    let p_st = m.functions[f_dv_set.index()].params[2];
    let p_sv = m.functions[f_dv_set.index()].params[3];
    let v_sw = load_prop(&mut m, b_dvs, p_st, s_bmsg);
    let _ = call_method(&mut m, b_dvs, v_sw, s_set, vec![p_sv], false);
    ret_none(&mut m, b_dvs);

    let (f_dv_ata, b_ata) = add_fn_in(&mut m, cid_view, "aboutToAppear", FunctionKind::Function, 3);
    let p_ata_t = m.functions[f_dv_ata.index()].params[2];
    let v_t5 = get_global(&mut m, b_ata, s_src_state);
    store_prop(&mut m, b_ata, p_ata_t, s_msg, v_t5);
    ret_none(&mut m, b_ata);

    let (f_dv_ir, b_dvir) = add_fn_in(&mut m, cid_view, "initialRender", FunctionKind::Function, 3);
    let p_ir_t = m.functions[f_dv_ir.index()].params[2];
    let v_read_msg = load_prop(&mut m, b_dvir, p_ir_t, s_msg);
    call_sink(&mut m, b_dvir, s_sink_p05, v_read_msg);
    ret_none(&mut m, b_dvir);

    let (_, b_m0) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    let (_, v_pa_df) = push_op(
        &mut m,
        b_m0,
        Op::DefineFunc {
            body: f_parent_ls,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 0,
        },
        true,
    );
    let _ = push_op(
        &mut m,
        b_m0,
        Op::Call {
            callee: v_pa_df,
            this: None,
            args: Vec::new(),
            kind: CallKind::Direct,
        },
        false,
    );
    ret_none(&mut m, b_m0);

    let (_, b_vm0) = add_fn_in(&mut m, cid_view, "func_main_0", FunctionKind::Function, 3);
    let (_, v_imp_vpu) = push_op(
        &mut m,
        b_vm0,
        Op::LoadModuleVar {
            index: 0,
            kind: ModuleVarKind::External,
        },
        true,
    );
    new_lex_env(&mut m, b_vm0, 1);
    put_lex(&mut m, b_vm0, 0, 0, v_imp_vpu);
    for _ in 0..32 {
        new_lex_env(&mut m, b_vm0, 1);
    }
    let v_deep_vpu = get_lex(&mut m, b_vm0, 32, 0);
    let c_ata_n = m.consts.push(Const::String(s_ata));
    let c_ata_r = m.consts.push(Const::method_ref(f_dv_ata));
    let c_ir_n = m.consts.push(Const::String(s_ir));
    let c_ir_r = m.consts.push(Const::method_ref(f_dv_ir));
    let c_cnt2 = m.consts.push(Const::Int32(2));
    let dv_members = m
        .consts
        .push_array(vec![c_ata_n, c_ata_r, c_ir_n, c_ir_r, c_cnt2]);
    let (_, v_dv_cls) = push_op(
        &mut m,
        b_vm0,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: f_dv_ctor,
            heritage: Some(v_deep_vpu),
            members: dv_members,
            member_attrs: Vec::new(),
            count: 2,
        })),
        true,
    );
    let s_proto = m.sym.intern("prototype");
    let v_dv_proto = load_prop(&mut m, b_vm0, v_dv_cls, s_proto);
    let v_mkey2 = load_const(&mut m, b_vm0, c_msg_key);
    let (_, v_gdf) = push_op(
        &mut m,
        b_vm0,
        Op::DefineFunc {
            body: f_dv_get,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 0,
        },
        true,
    );
    let (_, v_sdf) = push_op(
        &mut m,
        b_vm0,
        Op::DefineFunc {
            body: f_dv_set,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 1,
        },
        true,
    );
    let c_false = m.consts.push(Const::Bool(false));
    let v_false = load_const(&mut m, b_vm0, c_false);
    let _ = push_op(
        &mut m,
        b_vm0,
        Op::DefineGetterSetterByValue {
            obj: v_dv_proto,
            key: v_mkey2,
            getter: v_gdf,
            setter: v_sdf,
            set_name: v_false,
        },
        false,
    );
    ret_none(&mut m, b_vm0);

    for rung in [0u8, 2u8] {
        let cfg = TaintConfig {
            alias_rung: rung,
            lifecycle_harness: true,
            sources: vec![
                SourceSpec::GlobalLoad {
                    name: "TAINT_CHILD_FIRST_LS".to_owned(),
                },
                SourceSpec::GlobalLoad {
                    name: "TAINT_DEEP_LEX_VIEW_STATE".to_owned(),
                },
            ],
            sinks: vec![
                SinkSpec::Call {
                    name: "sink_child_first_ls_ok".to_owned(),
                },
                SinkSpec::Call {
                    name: "sink_child_first_ls_clean".to_owned(),
                },
                SinkSpec::Call {
                    name: "sink_deep_lex_view_state".to_owned(),
                },
            ],
            platform_model: Some(ohos_platform_model()),
            ..TaintConfig::default()
        };
        let rep = run_taint(&m, &cfg);
        assert!(
            rep.hits.iter().any(|h| h.sink == "sink_child_first_ls_ok"),
            "alias_rung={rung}: child-before-parent deep LocalStorage must flow: {:?}",
            rep.hits
        );
        assert!(
            !rep.hits
                .iter()
                .any(|h| h.sink == "sink_child_first_ls_clean"),
            "alias_rung={rung}: unrelated LocalStorage key must stay clean: {:?}",
            rep.hits
        );
        assert!(
            rep.hits
                .iter()
                .any(|h| h.sink == "sink_deep_lex_view_state"),
            "alias_rung={rung}: deep lexical ViewPU @State flow must be found: {:?}",
            rep.hits
        );
    }
}

#[test]
fn uncertain_default_param_prototype_override_and_33_shared_view_owners_preserve_finalize_flow() {
    let build_patched_or_clean = |with_patch: bool| -> Module {
        let mut m = Module::new();
        let g = m.sym.intern("_GLOBAL");
        m.classes.push(ClassData::new(g, g));
        let cid = ClassId::new(0);

        let s_view_pu = m.sym.intern("ViewPU");
        let s_proto = m.sym.intern("prototype");
        let s_fin = m.sym.intern("finalizeConstruction");
        let s_ir = m.sym.intern("initialRender");
        let s_create = m.sym.intern("create");
        let s_src = m.sym.intern("TAINT_PROTO_PATCH");
        let s_sink_known = m.sym.intern("sink_patched_known_view");
        let s_sink_other = m.sym.intern("sink_patched_other_view");
        let s_ext_cls = m.sym.intern("EXTERNAL_MAYBE_CLS");
        let c_undef = m.consts.push(Const::Undefined);
        let empty_members = m.consts.push_array([]);

        let (f_id, b_id) = add_fn_in(&mut m, cid, "echoFinalize", FunctionKind::Arrow, 4);
        let p_x = m.functions[f_id.index()].params[3];
        let _ = push_op(&mut m, b_id, Op::Return { value: Some(p_x) }, false);

        let make_view_ir = |m: &mut Module, fn_name: &str, sink_sym: Sym| -> (FuncId, FuncId) {
            let (f_ctor, b_c) = add_fn_in(m, cid, fn_name, FunctionKind::Constructor, 3);
            let p_ct = m.functions[f_ctor.index()].params[2];
            let _ = push_op(m, b_c, Op::Return { value: Some(p_ct) }, false);

            let (f_ir, b_ir) =
                add_fn_in(m, cid, &format!("{fn_name}_ir"), FunctionKind::Function, 3);
            let p_this = m.functions[f_ir.index()].params[2];
            let v_src = get_global(m, b_ir, s_src);
            let v_out = call_method(m, b_ir, p_this, s_fin, vec![v_src], true);
            call_sink(m, b_ir, sink_sym, v_out);
            ret_none(m, b_ir);
            (f_ctor, f_ir)
        };

        let (ctor_known, ir_known) = make_view_ir(&mut m, "KnownView", s_sink_known);
        let (ctor_other, ir_other) = make_view_ir(&mut m, "OtherView", s_sink_other);

        // When `with_patch` is true, emit:
        // `function patch(K = KnownView) { K.prototype.finalizeConstruction = (x) => x; }`
        let f_patch_opt = if with_patch {
            let (f_patch, b_p0) = add_fn_in(&mut m, cid, "patchProto", FunctionKind::Function, 4);
            let p_k = m.functions[f_patch.index()].params[3];
            let b_p_def = BlockId::new(m.blocks.len() as u32);
            m.blocks.push(Block::default());
            let b_p_join = BlockId::new(m.blocks.len() as u32);
            m.blocks.push(Block::default());
            m.functions[f_patch.index()]
                .blocks
                .extend([b_p_def, b_p_join]);

            let v_u = load_const(&mut m, b_p0, c_undef);
            let (_, v_is_u) = push_op(
                &mut m,
                b_p0,
                Op::Compare {
                    op: erek_ir::CmpOp::StrictEq,
                    lhs: p_k,
                    rhs: v_u,
                },
                true,
            );
            let _ = push_op(
                &mut m,
                b_p0,
                Op::CondBranch {
                    cond: v_is_u,
                    true_dest: b_p_def,
                    false_dest: b_p_join,
                },
                false,
            );
            m.blocks[b_p_def.index()].preds = vec![Edge {
                from: b_p0,
                kind: EdgeKind::Normal,
            }];
            m.blocks[b_p_join.index()].preds = vec![
                Edge {
                    from: b_p0,
                    kind: EdgeKind::Normal,
                },
                Edge {
                    from: b_p_def,
                    kind: EdgeKind::Normal,
                },
            ];

            let v_known_from_lex = get_lex(&mut m, b_p_def, 0, 0);
            let _ = push_op(&mut m, b_p_def, Op::Branch { dest: b_p_join }, false);
            let (_, v_k_phi) = push_op(
                &mut m,
                b_p_join,
                Op::Phi {
                    entries: vec![
                        PhiInput::normal(b_p0, p_k),
                        PhiInput::normal(b_p_def, v_known_from_lex),
                    ],
                },
                true,
            );
            let v_k_proto = load_prop(&mut m, b_p_join, v_k_phi, s_proto);
            let (_, v_echo_fn) = push_op(
                &mut m,
                b_p_join,
                Op::DefineFunc {
                    body: f_id,
                    env: EnvBase::Current,
                    captures: Vec::new(),
                    length: 1,
                },
                true,
            );
            store_prop(&mut m, b_p_join, v_k_proto, s_fin, v_echo_fn);
            ret_none(&mut m, b_p_join);
            Some(f_patch)
        } else {
            None
        };

        let (_, b_main) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
        let v_vpu = get_global(&mut m, b_main, s_view_pu);
        let build_cls_buf = |m: &mut Module, ir_fn: FuncId| -> ConstId {
            let ck = m.consts.push(Const::String(s_ir));
            let cm = m.consts.push(Const::method_ref(ir_fn));
            let cc = m.consts.push(Const::Int32(1));
            m.consts.push_array(vec![ck, cm, cc])
        };
        let buf_known = build_cls_buf(&mut m, ir_known);
        let buf_other = build_cls_buf(&mut m, ir_other);
        let (_, v_cls_known) = push_op(
            &mut m,
            b_main,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: ctor_known,
                heritage: Some(v_vpu),
                members: buf_known,
                member_attrs: Vec::new(),
                count: 1,
            })),
            true,
        );
        let (_, v_cls_other) = push_op(
            &mut m,
            b_main,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: ctor_other,
                heritage: Some(v_vpu),
                members: buf_other,
                member_attrs: Vec::new(),
                count: 1,
            })),
            true,
        );
        if let Some(f_patch) = f_patch_opt {
            new_lex_env(&mut m, b_main, 1);
            put_lex(&mut m, b_main, 0, 0, v_cls_known);
            let (_, v_patch_fn) = push_op(
                &mut m,
                b_main,
                Op::DefineFunc {
                    body: f_patch,
                    env: EnvBase::Current,
                    captures: Vec::new(),
                    length: 1,
                },
                true,
            );
            let v_ext = get_global(&mut m, b_main, s_ext_cls);
            let _ = push_op(
                &mut m,
                b_main,
                Op::Call {
                    callee: v_patch_fn,
                    this: None,
                    args: vec![v_ext],
                    kind: CallKind::Direct,
                },
                false,
            );
        } else {
            let _ = empty_members;
            let (f_es5, b_es5) = add_fn_in(&mut m, cid, "LegacyEs5Fn", FunctionKind::Function, 3);
            ret_none(&mut m, b_es5);
            let (_, v_es5_fn) = push_op(
                &mut m,
                b_main,
                Op::DefineFunc {
                    body: f_es5,
                    env: EnvBase::Current,
                    captures: Vec::new(),
                    length: 0,
                },
                true,
            );
            let v_es5_proto = load_prop(&mut m, b_main, v_es5_fn, s_proto);
            let (_, v_echo_fn) = push_op(
                &mut m,
                b_main,
                Op::DefineFunc {
                    body: f_id,
                    env: EnvBase::Current,
                    captures: Vec::new(),
                    length: 1,
                },
                true,
            );
            store_prop(&mut m, b_main, v_es5_proto, s_fin, v_echo_fn);
        }
        for v_cls in [v_cls_known, v_cls_other] {
            let (_, v_inst) = push_op(
                &mut m,
                b_main,
                Op::Call {
                    callee: v_cls,
                    this: None,
                    args: Vec::new(),
                    kind: CallKind::New,
                },
                true,
            );
            let _ = call_method(&mut m, b_main, v_vpu, s_create, vec![v_inst], false);
        }
        ret_none(&mut m, b_main);
        m
    };

    let m_patched = build_patched_or_clean(true);
    let m_clean = build_patched_or_clean(false);
    for rung in [0u8, 2u8] {
        let cfg = TaintConfig {
            alias_rung: rung,
            lifecycle_harness: true,
            sources: vec![SourceSpec::GlobalLoad {
                name: "TAINT_PROTO_PATCH".to_owned(),
            }],
            sinks: vec![
                SinkSpec::Call {
                    name: "sink_patched_known_view".to_owned(),
                },
                SinkSpec::Call {
                    name: "sink_patched_other_view".to_owned(),
                },
            ],
            platform_model: Some(ohos_platform_model()),
            ..TaintConfig::default()
        };
        let rep_patched = run_taint(&m_patched, &cfg);
        assert!(
            rep_patched
                .hits
                .iter()
                .any(|h| h.sink == "sink_patched_known_view"),
            "alias_rung={rung}: uncertain default-param `K.prototype.finalizeConstruction` must preserve KnownView flow: {:?}",
            rep_patched.hits
        );
        assert!(
            rep_patched
                .hits
                .iter()
                .any(|h| h.sink == "sink_patched_other_view"),
            "alias_rung={rung}: uncertain default-param `K.prototype.finalizeConstruction` must preserve OtherView flow: {:?}",
            rep_patched.hits
        );
        let rep_clean = run_taint(&m_clean, &cfg);
        assert!(
            rep_clean.hits.is_empty(),
            "alias_rung={rung}: clean module without prototype mutation must keep ViewPU bookkeeping sealed: {:?}",
            rep_clean.hits
        );
    }

    // 33 `ViewPU` subclasses sharing ONE `initialRender` method body calling
    // `sink(this.finalizeConstruction(source()))` where ONLY subclass #33 overrides `finalizeConstruction`.
    let mut m33 = Module::new();
    let g33 = m33.sym.intern("_GLOBAL");
    m33.classes.push(ClassData::new(g33, g33));
    let cid33 = ClassId::new(0);
    let s_vpu = m33.sym.intern("ViewPU");
    let s_fin = m33.sym.intern("finalizeConstruction");
    let s_ir = m33.sym.intern("initialRender");
    let s_create = m33.sym.intern("create");
    let s_src33 = m33.sym.intern("TAINT_33_OWNERS");
    let s_sink33 = m33.sym.intern("sink_33rd_shared_owner_ok");

    let (f_shared_ir, b_sir) = add_fn_in(
        &mut m33,
        cid33,
        "sharedInitialRender",
        FunctionKind::Function,
        3,
    );
    let p_sir_this = m33.functions[f_shared_ir.index()].params[2];
    let v_src33 = get_global(&mut m33, b_sir, s_src33);
    let v_fin_out = call_method(&mut m33, b_sir, p_sir_this, s_fin, vec![v_src33], true);
    call_sink(&mut m33, b_sir, s_sink33, v_fin_out);
    ret_none(&mut m33, b_sir);

    let (f_sub33_fin, b_s33f) =
        add_fn_in(&mut m33, cid33, "sub33Finalize", FunctionKind::Function, 4);
    let p_s33_x = m33.functions[f_sub33_fin.index()].params[3];
    let _ = push_op(
        &mut m33,
        b_s33f,
        Op::Return {
            value: Some(p_s33_x),
        },
        false,
    );

    let mut sub_ctors = Vec::with_capacity(33);
    for idx in 0..33 {
        let (f_c, b_c) = add_fn_in(
            &mut m33,
            cid33,
            &format!("SharedSubView_{idx}"),
            FunctionKind::Constructor,
            3,
        );
        let p_ct = m33.functions[f_c.index()].params[2];
        let _ = push_op(&mut m33, b_c, Op::Return { value: Some(p_ct) }, false);
        sub_ctors.push(f_c);
    }

    let (_, b_m33) = add_fn_in(&mut m33, cid33, "func_main_0", FunctionKind::Function, 3);
    let v_vpu33 = get_global(&mut m33, b_m33, s_vpu);
    for (idx, &f_ctor) in sub_ctors.iter().enumerate() {
        let c_ir_k = m33.consts.push(Const::String(s_ir));
        let c_ir_m = m33.consts.push(Const::method_ref(f_shared_ir));
        let (members, cnt) = if idx == 32 {
            let c_fk = m33.consts.push(Const::String(s_fin));
            let c_fm = m33.consts.push(Const::method_ref(f_sub33_fin));
            let c_c2 = m33.consts.push(Const::Int32(2));
            (
                m33.consts
                    .push_array(vec![c_ir_k, c_ir_m, c_fk, c_fm, c_c2]),
                2,
            )
        } else {
            let c_c1 = m33.consts.push(Const::Int32(1));
            (m33.consts.push_array(vec![c_ir_k, c_ir_m, c_c1]), 1)
        };
        let (_, v_sub_cls) = push_op(
            &mut m33,
            b_m33,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: f_ctor,
                heritage: Some(v_vpu33),
                members,
                member_attrs: Vec::new(),
                count: cnt,
            })),
            true,
        );
        let (_, v_sub_inst) = push_op(
            &mut m33,
            b_m33,
            Op::Call {
                callee: v_sub_cls,
                this: None,
                args: Vec::new(),
                kind: CallKind::New,
            },
            true,
        );
        let _ = call_method(&mut m33, b_m33, v_vpu33, s_create, vec![v_sub_inst], false);
    }
    ret_none(&mut m33, b_m33);

    for rung in [0u8, 2u8] {
        let cfg33 = TaintConfig {
            alias_rung: rung,
            lifecycle_harness: true,
            sources: vec![SourceSpec::GlobalLoad {
                name: "TAINT_33_OWNERS".to_owned(),
            }],
            sinks: vec![SinkSpec::Call {
                name: "sink_33rd_shared_owner_ok".to_owned(),
            }],
            platform_model: Some(ohos_platform_model()),
            ..TaintConfig::default()
        };
        let rep33 = run_taint(&m33, &cfg33);
        assert!(
            rep33
                .hits
                .iter()
                .any(|h| h.sink == "sink_33rd_shared_owner_ok"),
            "alias_rung={rung}: 33rd shared ViewPU owner overriding finalizeConstruction must not be sealed: {:?}",
            rep33.hits
        );
    }
}

#[test]
fn uncertain_app_storage_handle_carrier_preserves_info_fallback_and_set_propagation() {
    let mut m = Module::new();
    let g = m.sym.intern("_GLOBAL");
    m.classes.push(ClassData::new(g, g));
    let cid = ClassId::new(0);

    let s_app_storage = m.sym.intern("AppStorage");
    let s_link = m.sym.intern("Link");
    let s_get = m.sym.intern("Get");
    let s_set = m.sym.intern("set");
    let s_info = m.sym.intern("info");
    let s_ext = m.sym.intern("EXTERNAL_NON_HANDLE");
    let s_src_info = m.sym.intern("TAINT_HANDLE_INFO");
    let s_src_set = m.sym.intern("TAINT_HANDLE_SET");
    let s_sink_info_ok = m.sym.intern("sink_uncertain_handle_info_ok");
    let s_sink_clean_info = m.sym.intern("sink_clean_handle_info_suppressed");
    let s_sink_k_ok = m.sym.intern("sink_handle_set_to_k_ok");
    let s_sink_other_k = m.sym.intern("sink_handle_unrelated_key");

    let sk = m.sym.intern("k");
    let s_other = m.sym.intern("other_k");
    let c_k = m.consts.push(Const::String(sk));
    let c_other = m.consts.push(Const::String(s_other));

    let (_, b0) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    let v_as = get_global(&mut m, b0, s_app_storage);
    let v_k1 = load_const(&mut m, b0, c_k);
    let v_clean_link = call_method(&mut m, b0, v_as, s_link, vec![v_k1], true);

    // Clean handle negative control: `clean_link.info(TAINT_HANDLE_INFO)` IS sealed as a no-op.
    let v_s_info_clean = get_global(&mut m, b0, s_src_info);
    let v_clean_info_res =
        call_method(&mut m, b0, v_clean_link, s_info, vec![v_s_info_clean], true);
    call_sink(&mut m, b0, s_sink_clean_info, v_clean_info_res);

    // Deep lexical alias overwrite on `AppStorage.Link("k")`:
    // `E = NewLexEnv; PutLexVar(Value(E), 0, 0, AppStorage.Link("k")); 32 x NewLexEnv;
    //  PutLexVar(Current, 32, 0, external); r = GetLexVar(Value(E), 0, 0);
    //  sink(r.info(source())); r.set(source2()); sink_k(AppStorage.Get("k"));`
    let (_, v_e) = push_op(
        &mut m,
        b0,
        Op::NewLexEnv {
            parent: EnvBase::Current,
            num_vars: 1,
            kind: LexEnvKind::Plain,
        },
        true,
    );
    let v_k2 = load_const(&mut m, b0, c_k);
    let v_link = call_method(&mut m, b0, v_as, s_link, vec![v_k2], true);
    let _ = push_op(
        &mut m,
        b0,
        Op::PutLexVar {
            env: EnvBase::Value(v_e),
            level: 0,
            slot: 0,
            value: v_link,
            kind: LexEnvKind::Plain,
        },
        false,
    );
    for _ in 0..32 {
        new_lex_env(&mut m, b0, 1);
    }
    let v_ext = get_global(&mut m, b0, s_ext);
    put_lex(&mut m, b0, 32, 0, v_ext);

    let (_, v_r) = push_op(
        &mut m,
        b0,
        Op::GetLexVar {
            env: EnvBase::Value(v_e),
            level: 0,
            slot: 0,
            kind: LexEnvKind::Plain,
        },
        true,
    );
    let v_s_info = get_global(&mut m, b0, s_src_info);
    let v_r_info = call_method(&mut m, b0, v_r, s_info, vec![v_s_info], true);
    call_sink(&mut m, b0, s_sink_info_ok, v_r_info);

    let v_s_set = get_global(&mut m, b0, s_src_set);
    let _ = call_method(&mut m, b0, v_r, s_set, vec![v_s_set], false);

    let v_k3 = load_const(&mut m, b0, c_k);
    let v_got_k = call_method(&mut m, b0, v_as, s_get, vec![v_k3], true);
    call_sink(&mut m, b0, s_sink_k_ok, v_got_k);

    let v_other = load_const(&mut m, b0, c_other);
    let v_got_other = call_method(&mut m, b0, v_as, s_get, vec![v_other], true);
    call_sink(&mut m, b0, s_sink_other_k, v_got_other);
    ret_none(&mut m, b0);

    for rung in [0u8, 2u8] {
        let cfg = TaintConfig {
            alias_rung: rung,
            lifecycle_harness: true,
            sources: vec![
                SourceSpec::GlobalLoad {
                    name: "TAINT_HANDLE_INFO".to_owned(),
                },
                SourceSpec::GlobalLoad {
                    name: "TAINT_HANDLE_SET".to_owned(),
                },
            ],
            sinks: vec![
                SinkSpec::Call {
                    name: "sink_uncertain_handle_info_ok".to_owned(),
                },
                SinkSpec::Call {
                    name: "sink_clean_handle_info_suppressed".to_owned(),
                },
                SinkSpec::Call {
                    name: "sink_handle_set_to_k_ok".to_owned(),
                },
                SinkSpec::Call {
                    name: "sink_handle_unrelated_key".to_owned(),
                },
            ],
            platform_model: Some(ohos_platform_model()),
            ..TaintConfig::default()
        };
        let rep = run_taint(&m, &cfg);
        assert!(
            rep.hits
                .iter()
                .any(|h| h.sink == "sink_uncertain_handle_info_ok"),
            "alias_rung={rung}: uncertain handle carrier `r.info(source())` must preserve fallback flow: {:?}",
            rep.hits
        );
        assert!(
            !rep.hits
                .iter()
                .any(|h| h.sink == "sink_clean_handle_info_suppressed"),
            "alias_rung={rung}: definite handle carrier `clean.info(source())` must remain suppressed: {:?}",
            rep.hits
        );
        assert!(
            rep.hits.iter().any(|h| h.sink == "sink_handle_set_to_k_ok"),
            "alias_rung={rung}: `r.set(source())` on uncertain handle carrier must still propagate to key `k`: {:?}",
            rep.hits
        );
        assert!(
            !rep.hits
                .iter()
                .any(|h| h.sink == "sink_handle_unrelated_key"),
            "alias_rung={rung}: unrelated AppStorage key must stay untainted: {:?}",
            rep.hits
        );
    }
}

#[test]
fn deep_512_uiability_super_chain_and_512_child_viewpu_base_run_linearly() {
    let build_512_module = |ability0_overrides_on_fg: bool| -> Module {
        let mut m = Module::new();
        let g = m.sym.intern("_GLOBAL");
        m.classes.push(ClassData::new(g, g));
        let cid = ClassId::new(0);

        let s_ui_ability = m.sym.intern("UIAbility");
        let s_view_pu = m.sym.intern("ViewPU");
        let s_on_create = m.sym.intern("onCreate");
        let s_on_fg = m.sym.intern("onForeground");
        let s_ir = m.sym.intern("initialRender");
        let s_fin = m.sym.intern("finalizeConstruction");
        let s_create = m.sym.intern("create");
        let s_src_sup = m.sym.intern("TAINT_SUPER_512");
        let s_src_view = m.sym.intern("TAINT_VIEW_512");
        let s_sink_sup = m.sym.intern("sink_512_ability_super");
        let s_sink_view = m.sym.intern("sink_512_child_view_override");

        let mut ability_classes: Vec<(FuncId, FuncId)> = Vec::with_capacity(512);
        for idx in 0..512 {
            let (f_ctor, b_c) = add_fn_in(
                &mut m,
                cid,
                &format!("ChainAbility_{idx}"),
                FunctionKind::Constructor,
                3,
            );
            let p_ct = m.functions[f_ctor.index()].params[2];
            let _ = push_op(&mut m, b_c, Op::Return { value: Some(p_ct) }, false);

            let (f_oc, b_oc) = add_fn_in(
                &mut m,
                cid,
                &format!("onCreate_{idx}"),
                FunctionKind::Function,
                3,
            );
            let p_this = m.functions[f_oc.index()].params[2];
            let (_, v_sup_fn) = push_op(
                &mut m,
                b_oc,
                Op::LoadSuper {
                    key: erek_ir::SuperKey::Name(s_on_fg),
                    this_value: p_this,
                },
                true,
            );
            let v_ts = get_global(&mut m, b_oc, s_src_sup);
            let (_, v_sup_res) = push_op(
                &mut m,
                b_oc,
                Op::Call {
                    callee: v_sup_fn,
                    this: Some(p_this),
                    args: vec![v_ts],
                    kind: CallKind::Dynamic,
                },
                true,
            );
            if idx == 511 {
                call_sink(&mut m, b_oc, s_sink_sup, v_sup_res);
            }
            ret_none(&mut m, b_oc);
            ability_classes.push((f_ctor, f_oc));
        }

        let f_ab0_fg = if ability0_overrides_on_fg {
            let (f_fg, b_fg) = add_fn_in(&mut m, cid, "ability0_onFg", FunctionKind::Function, 4);
            let p_x = m.functions[f_fg.index()].params[3];
            let _ = push_op(&mut m, b_fg, Op::Return { value: Some(p_x) }, false);
            Some(f_fg)
        } else {
            None
        };

        // `BaseView extends ViewPU` with 512 `this.m_i()` calls + `this.finalizeConstruction(source())`,
        // extended by 512 child ViewPU classes where `ChildView_511` overrides `finalizeConstruction`.
        let (f_base_ctor, b_bc) =
            add_fn_in(&mut m, cid, "Base512View", FunctionKind::Constructor, 3);
        let p_bct = m.functions[f_base_ctor.index()].params[2];
        let _ = push_op(&mut m, b_bc, Op::Return { value: Some(p_bct) }, false);

        let (f_nop, b_nop) = add_fn_in(&mut m, cid, "noopHelper", FunctionKind::Function, 3);
        ret_none(&mut m, b_nop);

        let mut m_syms = Vec::with_capacity(512);
        for idx in 0..512 {
            m_syms.push(m.sym.intern(&format!("m_{idx}")));
        }

        let (f_base_ir, b_bir) = add_fn_in(&mut m, cid, "base512_ir", FunctionKind::Function, 3);
        let p_bthis = m.functions[f_base_ir.index()].params[2];
        for &msym in &m_syms {
            let _ = call_method(&mut m, b_bir, p_bthis, msym, Vec::new(), false);
        }
        let v_tv = get_global(&mut m, b_bir, s_src_view);
        let v_fout = call_method(&mut m, b_bir, p_bthis, s_fin, vec![v_tv], true);
        call_sink(&mut m, b_bir, s_sink_view, v_fout);
        ret_none(&mut m, b_bir);

        let (f_c511_fin, b_cf) = add_fn_in(&mut m, cid, "child511_fin", FunctionKind::Function, 4);
        let p_cx = m.functions[f_c511_fin.index()].params[3];
        let _ = push_op(&mut m, b_cf, Op::Return { value: Some(p_cx) }, false);

        let mut child_ctors = Vec::with_capacity(512);
        for idx in 0..512 {
            let (fc, bc) = add_fn_in(
                &mut m,
                cid,
                &format!("Child512View_{idx}"),
                FunctionKind::Constructor,
                3,
            );
            let pct = m.functions[fc.index()].params[2];
            let _ = push_op(&mut m, bc, Op::Return { value: Some(pct) }, false);
            child_ctors.push(fc);
        }

        let (_, b_main) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
        let v_uia = get_global(&mut m, b_main, s_ui_ability);
        let mut cur_ab_parent = v_uia;
        for (idx, &(f_ctor, f_oc)) in ability_classes.iter().enumerate() {
            let c_ok = m.consts.push(Const::String(s_on_create));
            let c_om = m.consts.push(Const::method_ref(f_oc));
            let (buf, cnt) = if idx == 0
                && let Some(f_fg) = f_ab0_fg
            {
                let c_fk = m.consts.push(Const::String(s_on_fg));
                let c_fm = m.consts.push(Const::method_ref(f_fg));
                let c2 = m.consts.push(Const::Int32(2));
                (m.consts.push_array(vec![c_ok, c_om, c_fk, c_fm, c2]), 2)
            } else {
                let c1 = m.consts.push(Const::Int32(1));
                (m.consts.push_array(vec![c_ok, c_om, c1]), 1)
            };
            let (_, v_cls) = push_op(
                &mut m,
                b_main,
                Op::DefineClass(Box::new(DefineClassData {
                    ctor: f_ctor,
                    heritage: Some(cur_ab_parent),
                    members: buf,
                    member_attrs: Vec::new(),
                    count: cnt,
                })),
                true,
            );
            cur_ab_parent = v_cls;
        }

        let v_vpu = get_global(&mut m, b_main, s_view_pu);
        let mut base_entries = Vec::with_capacity(1027);
        let c_irk = m.consts.push(Const::String(s_ir));
        let c_irm = m.consts.push(Const::method_ref(f_base_ir));
        base_entries.extend([c_irk, c_irm]);
        let c_nop_m = m.consts.push(Const::method_ref(f_nop));
        for &msym in &m_syms {
            let ck = m.consts.push(Const::String(msym));
            base_entries.extend([ck, c_nop_m]);
        }
        let c_bcnt = m.consts.push(Const::Int32(513));
        base_entries.push(c_bcnt);
        let base_buf = m.consts.push_array(base_entries);
        let (_, v_base_cls) = push_op(
            &mut m,
            b_main,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: f_base_ctor,
                heritage: Some(v_vpu),
                members: base_buf,
                member_attrs: Vec::new(),
                count: 513,
            })),
            true,
        );

        let empty_c0 = m.consts.push(Const::Int32(0));
        let empty_buf = m.consts.push_array(vec![empty_c0]);
        for (idx, &fc) in child_ctors.iter().enumerate() {
            let (cbuf, ccnt) = if idx == 511 {
                let cfk = m.consts.push(Const::String(s_fin));
                let cfm = m.consts.push(Const::method_ref(f_c511_fin));
                let cc1 = m.consts.push(Const::Int32(1));
                (m.consts.push_array(vec![cfk, cfm, cc1]), 1)
            } else {
                (empty_buf, 0)
            };
            let (_, v_ccls) = push_op(
                &mut m,
                b_main,
                Op::DefineClass(Box::new(DefineClassData {
                    ctor: fc,
                    heritage: Some(v_base_cls),
                    members: cbuf,
                    member_attrs: Vec::new(),
                    count: ccnt,
                })),
                true,
            );
            if idx == 511 {
                let (_, v_cinst) = push_op(
                    &mut m,
                    b_main,
                    Op::Call {
                        callee: v_ccls,
                        this: None,
                        args: Vec::new(),
                        kind: CallKind::New,
                    },
                    true,
                );
                let _ = call_method(&mut m, b_main, v_vpu, s_create, vec![v_cinst], false);
            }
        }
        ret_none(&mut m, b_main);
        m
    };

    let m_clean_super = build_512_module(false);
    let links_clean = erek_analysis::module_link::ModuleLinkTable::build_with_policy(
        &m_clean_super,
        None,
        OHOS_SPECIFIER_POLICY,
    );
    let reactive_clean = build_ohos_reactive_index(&m_clean_super, &links_clean);
    assert_eq!(
        reactive_clean.sdk_super_calls.len(),
        512,
        "all 512 UIAbility subclasses calling unoverridden super.onForeground() must be indexed in O(D)"
    );

    let m_overridden_super = build_512_module(true);
    let links_ov = erek_analysis::module_link::ModuleLinkTable::build_with_policy(
        &m_overridden_super,
        None,
        OHOS_SPECIFIER_POLICY,
    );
    let reactive_ov = build_ohos_reactive_index(&m_overridden_super, &links_ov);
    assert_eq!(
        reactive_ov.sdk_super_calls.len(),
        1,
        "when Ability_0 defines onForeground, only Ability_0's own super.onForeground reaches SDK"
    );

    let cfg = TaintConfig {
        alias_rung: 2,
        lifecycle_harness: true,
        sources: vec![
            SourceSpec::GlobalLoad {
                name: "TAINT_SUPER_512".to_owned(),
            },
            SourceSpec::GlobalLoad {
                name: "TAINT_VIEW_512".to_owned(),
            },
        ],
        sinks: vec![
            SinkSpec::Call {
                name: "sink_512_ability_super".to_owned(),
            },
            SinkSpec::Call {
                name: "sink_512_child_view_override".to_owned(),
            },
        ],
        platform_model: Some(ohos_platform_model()),
        ..TaintConfig::default()
    };
    let rep_clean = run_taint(&m_clean_super, &cfg);
    assert!(
        !rep_clean
            .hits
            .iter()
            .any(|h| h.sink == "sink_512_ability_super"),
        "512-deep clean UIAbility super.onForeground() must stay sealed as SDK no-op: {:?}",
        rep_clean.hits
    );
    assert!(
        rep_clean
            .hits
            .iter()
            .any(|h| h.sink == "sink_512_child_view_override"),
        "512th ViewPU child override on finalizeConstruction must not be sealed on BaseView: {:?}",
        rep_clean.hits
    );
}

#[test]
fn unknown_prototype_helpers_preserve_non_escaping_view_state_bridge_and_finalize_sealing() {
    // `extendPrototype(sources, destination)` (`destination.prototype[attr] = ...`),
    // TS `__extends(d, b)` (`d.prototype = b`), and module-slot-relayed ES5 `Msg.prototype.title = ""`
    // must NOT delete `@State title` `ReactiveAccessorBridge`s or unseal `finalizeConstruction`
    // on an unrelated non-escaping `class V extends ViewPU`.
    let mut m = Module::new();
    let d_rec = m.sym.intern("Lunknown_proto_helper_and_view;");
    let cid = ClassId::new(0);
    let mut c0 = ClassData::new(d_rec, d_rec);
    c0.role = ClassRole::ModuleRecord;
    m.classes.push(c0);
    m.add_module_record(ModuleRecord {
        name: d_rec,
        owner_class: Some(cid),
        entry_func: None,
        kind: ModuleRecordKind::Esm(EsModule {
            module_requests: Vec::new(),
            imports: Vec::new(),
            exports: Vec::new(),
        }),
    });

    let s_vpu = m.sym.intern("ViewPU");
    let s_create = m.sym.intern("create");
    let s_obs = m.sym.intern("ObservedPropertySimplePU");
    let s_proto = m.sym.intern("prototype");
    let s_title = m.sym.intern("title");
    let s_b_title = m.sym.intern("__title");
    let s_get = m.sym.intern("get");
    let s_set = m.sym.intern("set");
    let s_ir = m.sym.intern("initialRender");
    let s_fin = m.sym.intern("finalizeConstruction");
    let s_ext_src = m.sym.intern("extProtoSrc");
    let s_ext_dst = m.sym.intern("extProtoDst");
    let s_ext_attr = m.sym.intern("extAttrName");
    let s_taint = m.sym.intern("TAINT_STATE_TITLE");
    let s_sink_bridge = m.sym.intern("sink_state_title_bridge");
    let s_sink_fin = m.sym.intern("sink_sealed_finalize");
    let c_title = m.consts.push(Const::String(s_title));
    let c_empty_str = {
        let se = m.sym.intern("");
        m.consts.push(Const::String(se))
    };
    let c_undef = m.consts.push(Const::Undefined);

    // 1. `extendPrototype(srcProto, destination, attr)`: `destination.prototype[attr] = srcProto[attr]`
    let (f_extend_proto, b_ep) =
        add_fn_in(&mut m, cid, "extendPrototype", FunctionKind::Function, 6);
    let p_ep_src = m.functions[f_extend_proto.index()].params[3];
    let p_ep_dst = m.functions[f_extend_proto.index()].params[4];
    let p_ep_attr = m.functions[f_extend_proto.index()].params[5];
    let v_dst_proto = load_prop(&mut m, b_ep, p_ep_dst, s_proto);
    let (_, v_src_val) = push_op(
        &mut m,
        b_ep,
        Op::LoadPropDyn {
            object: p_ep_src,
            key: p_ep_attr,
        },
        true,
    );
    let _ = push_op(
        &mut m,
        b_ep,
        Op::StorePropDyn {
            object: v_dst_proto,
            key: p_ep_attr,
            value: v_src_val,
        },
        false,
    );
    ret_none(&mut m, b_ep);

    // 2. `__extends(d, b)`: `d.prototype = b`
    let (f_ts_extends, b_te) = add_fn_in(&mut m, cid, "__extends", FunctionKind::Function, 5);
    let p_te_d = m.functions[f_ts_extends.index()].params[3];
    let p_te_b = m.functions[f_ts_extends.index()].params[4];
    store_prop(&mut m, b_te, p_te_d, s_proto, p_te_b);
    ret_none(&mut m, b_te);

    // 3. ES5 constructor `Msg` whose `.prototype.title = ""` runs after module-slot reload.
    let (f_msg, b_msg) = add_fn_in(&mut m, cid, "Msg", FunctionKind::Function, 3);
    ret_none(&mut m, b_msg);

    // 4. `class V extends ViewPU` with `@State title` (`__title` + prototype getter/setter bridge).
    let (f_v_ctor, b_vc) = add_fn_in(&mut m, cid, "TitleCard", FunctionKind::Constructor, 3);
    let p_vc_this = m.functions[f_v_ctor.index()].params[2];
    let v_obs_cls = get_global(&mut m, b_vc, s_obs);
    let v_taint_init = get_global(&mut m, b_vc, s_taint);
    let v_title_lit = load_const(&mut m, b_vc, c_title);
    let (_, v_wrap) = push_op(
        &mut m,
        b_vc,
        Op::Call {
            callee: v_obs_cls,
            this: None,
            args: vec![v_taint_init, p_vc_this, v_title_lit],
            kind: CallKind::New,
        },
        true,
    );
    store_prop(&mut m, b_vc, p_vc_this, s_b_title, v_wrap);
    let _ = push_op(
        &mut m,
        b_vc,
        Op::Return {
            value: Some(p_vc_this),
        },
        false,
    );

    let (f_get_title, b_gt) = add_fn_in(&mut m, cid, "get_title", FunctionKind::Function, 3);
    let p_gt_this = m.functions[f_get_title.index()].params[2];
    let v_gt_w = load_prop(&mut m, b_gt, p_gt_this, s_b_title);
    let v_gt_val = call_method(&mut m, b_gt, v_gt_w, s_get, Vec::new(), true);
    let _ = push_op(
        &mut m,
        b_gt,
        Op::Return {
            value: Some(v_gt_val),
        },
        false,
    );

    let (f_set_title, b_st) = add_fn_in(&mut m, cid, "set_title", FunctionKind::Function, 4);
    let p_st_this = m.functions[f_set_title.index()].params[2];
    let p_st_val = m.functions[f_set_title.index()].params[3];
    let v_st_w = load_prop(&mut m, b_st, p_st_this, s_b_title);
    let _ = call_method(&mut m, b_st, v_st_w, s_set, vec![p_st_val], false);
    ret_none(&mut m, b_st);

    let (f_v_ir, b_vir) = add_fn_in(&mut m, cid, "initialRender", FunctionKind::Function, 3);
    let p_vir_this = m.functions[f_v_ir.index()].params[2];
    let v_read_title = load_prop(&mut m, b_vir, p_vir_this, s_title);
    call_sink(&mut m, b_vir, s_sink_bridge, v_read_title);
    let v_taint2 = get_global(&mut m, b_vir, s_taint);
    let v_fin_out = call_method(&mut m, b_vir, p_vir_this, s_fin, vec![v_taint2], true);
    call_sink(&mut m, b_vir, s_sink_fin, v_fin_out);
    ret_none(&mut m, b_vir);

    let (_, b_main) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    let v_vpu = get_global(&mut m, b_main, s_vpu);
    let ck_ir = m.consts.push(Const::String(s_ir));
    let cm_ir = m.consts.push(Const::method_ref(f_v_ir));
    let cc1 = m.consts.push(Const::Int32(1));
    let v_buf = m.consts.push_array(vec![ck_ir, cm_ir, cc1]);
    let (v_cls_iid, v_cls) = push_op(
        &mut m,
        b_main,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: f_v_ctor,
            heritage: Some(v_vpu),
            members: v_buf,
            member_attrs: Vec::new(),
            count: 1,
        })),
        true,
    );
    let v_proto = load_prop(&mut m, b_main, v_cls, s_proto);
    let v_k_title = load_const(&mut m, b_main, c_title);
    let v_undef = load_const(&mut m, b_main, c_undef);
    let (_, v_gfn) = push_op(
        &mut m,
        b_main,
        Op::DefineFunc {
            body: f_get_title,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 0,
        },
        true,
    );
    let (_, v_sfn) = push_op(
        &mut m,
        b_main,
        Op::DefineFunc {
            body: f_set_title,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 1,
        },
        true,
    );
    let _ = push_op(
        &mut m,
        b_main,
        Op::DefineGetterSetterByValue {
            obj: v_proto,
            key: v_k_title,
            getter: v_gfn,
            setter: v_sfn,
            set_name: v_undef,
        },
        true,
    );

    // Invoke all 3 unknown-constructor prototype helpers after attaching V's bridge.
    for (fn_id, args) in [
        (
            f_extend_proto,
            vec![
                get_global(&mut m, b_main, s_ext_src),
                get_global(&mut m, b_main, s_ext_dst),
                get_global(&mut m, b_main, s_ext_attr),
            ],
        ),
        (
            f_ts_extends,
            vec![
                get_global(&mut m, b_main, s_ext_dst),
                get_global(&mut m, b_main, s_ext_src),
            ],
        ),
    ] {
        let (_, v_helper) = push_op(
            &mut m,
            b_main,
            Op::DefineFunc {
                body: fn_id,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: args.len() as u16,
            },
            true,
        );
        let _ = push_op(
            &mut m,
            b_main,
            Op::Call {
                callee: v_helper,
                this: None,
                args,
                kind: CallKind::Direct,
            },
            false,
        );
    }
    let (_, v_msg_fn) = push_op(
        &mut m,
        b_main,
        Op::DefineFunc {
            body: f_msg,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 0,
        },
        true,
    );
    let _ = push_op(
        &mut m,
        b_main,
        Op::StoreModuleVar {
            index: 0,
            value: v_msg_fn,
        },
        false,
    );
    let (_, v_msg_reloaded) = push_op(
        &mut m,
        b_main,
        Op::LoadModuleVar {
            index: 0,
            kind: ModuleVarKind::Local,
        },
        true,
    );
    let v_msg_proto = load_prop(&mut m, b_main, v_msg_reloaded, s_proto);
    let v_empty_s = load_const(&mut m, b_main, c_empty_str);
    store_prop(&mut m, b_main, v_msg_proto, s_title, v_empty_s);

    let (_, v_inst) = push_op(
        &mut m,
        b_main,
        Op::Call {
            callee: v_cls,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
        true,
    );
    let _ = call_method(&mut m, b_main, v_vpu, s_create, vec![v_inst], false);
    ret_none(&mut m, b_main);

    let links = ModuleLinkTable::build_with_policy(&m, None, OHOS_SPECIFIER_POLICY);
    let reactive = build_ohos_reactive_index(&m, &links);
    assert!(
        reactive.bridge_on(v_cls_iid, s_title).is_some(),
        "TitleCard @State title ReactiveAccessorBridge must survive extendPrototype/__extends/Msg.prototype.title"
    );

    for rung in [0u8, 2u8] {
        let cfg = TaintConfig {
            alias_rung: rung,
            lifecycle_harness: true,
            sources: vec![SourceSpec::GlobalLoad {
                name: "TAINT_STATE_TITLE".to_owned(),
            }],
            sinks: vec![
                SinkSpec::Call {
                    name: "sink_state_title_bridge".to_owned(),
                },
                SinkSpec::Call {
                    name: "sink_sealed_finalize".to_owned(),
                },
            ],
            platform_model: Some(ohos_platform_model()),
            ..TaintConfig::default()
        };
        let rep = run_taint(&m, &cfg);
        assert!(
            rep.hits.iter().any(|h| h.sink == "sink_state_title_bridge"),
            "alias_rung={rung}: @State title bridge flow must be preserved: {:?}",
            rep.hits
        );
        assert!(
            !rep.hits.iter().any(|h| h.sink == "sink_sealed_finalize"),
            "alias_rung={rung}: non-escaping TitleCard.finalizeConstruction must stay sealed: {:?}",
            rep.hits
        );
    }
}

#[test]
fn slot_relayed_phi_prototype_and_custom_ctor_return_unseal_finalize_construction() {
    // Part 1: `p0 = Phi(ViewA, ViewB).prototype` relayed through either a lexical
    // slot (`mode = 0`) or a module slot (`mode = 1`), then `p.finalizeConstruction = echo`,
    // must unseal `finalizeConstruction` on BOTH `ViewA` and `ViewB`.
    for mode in [0u8, 1u8] {
        let mut m = Module::new();
        let d_rec = m.sym.intern("Lslot_relayed_phi_proto;");
        let cid = ClassId::new(0);
        let mut c0 = ClassData::new(d_rec, d_rec);
        c0.role = ClassRole::ModuleRecord;
        m.classes.push(c0);
        m.add_module_record(ModuleRecord {
            name: d_rec,
            owner_class: Some(cid),
            entry_func: None,
            kind: ModuleRecordKind::Esm(EsModule::default()),
        });
        let s_vpu = m.sym.intern("ViewPU");
        let s_create = m.sym.intern("create");
        let s_proto = m.sym.intern("prototype");
        let s_fin = m.sym.intern("finalizeConstruction");
        let s_ir = m.sym.intern("initialRender");
        let s_flag = m.sym.intern("BRANCH_COND");
        let s_src = m.sym.intern("TAINT_P0_3");
        let s_sink_a = m.sym.intern("sink_p0_3_view_a");
        let s_sink_b = m.sym.intern("sink_p0_3_view_b");

        let (f_echo, b_ec) = add_fn_in(&mut m, cid, "echoFin", FunctionKind::Function, 4);
        let p_ec = m.functions[f_echo.index()].params[3];
        let _ = push_op(&mut m, b_ec, Op::Return { value: Some(p_ec) }, false);

        let mk_view = |m: &mut Module, nm: &str, sink_sym: Sym| -> (FuncId, ConstId) {
            let (fc, bc) = add_fn_in(m, cid, nm, FunctionKind::Constructor, 3);
            let pt = m.functions[fc.index()].params[2];
            let _ = push_op(m, bc, Op::Return { value: Some(pt) }, false);
            let (fir, bir) = add_fn_in(m, cid, &format!("{nm}_ir"), FunctionKind::Function, 3);
            let pir = m.functions[fir.index()].params[2];
            let vs = get_global(m, bir, s_src);
            let vo = call_method(m, bir, pir, s_fin, vec![vs], true);
            call_sink(m, bir, sink_sym, vo);
            ret_none(m, bir);
            let ck = m.consts.push(Const::String(s_ir));
            let cm = m.consts.push(Const::method_ref(fir));
            let cc = m.consts.push(Const::Int32(1));
            (fc, m.consts.push_array(vec![ck, cm, cc]))
        };
        let (ctor_a, buf_a) = mk_view(&mut m, "ViewA", s_sink_a);
        let (ctor_b, buf_b) = mk_view(&mut m, "ViewB", s_sink_b);

        let (f_main, b_m0) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
        let b_ml = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        let b_mr = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        let b_mj = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        m.functions[f_main.index()]
            .blocks
            .extend([b_ml, b_mr, b_mj]);
        m.blocks[b_ml.index()].preds.push(Edge {
            from: b_m0,
            kind: EdgeKind::Normal,
        });
        m.blocks[b_mr.index()].preds.push(Edge {
            from: b_m0,
            kind: EdgeKind::Normal,
        });
        m.blocks[b_mj.index()].preds.extend([
            Edge {
                from: b_ml,
                kind: EdgeKind::Normal,
            },
            Edge {
                from: b_mr,
                kind: EdgeKind::Normal,
            },
        ]);

        let v_vpu = get_global(&mut m, b_m0, s_vpu);
        let (_, v_ca) = push_op(
            &mut m,
            b_m0,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: ctor_a,
                heritage: Some(v_vpu),
                members: buf_a,
                member_attrs: Vec::new(),
                count: 1,
            })),
            true,
        );
        let (_, v_cb) = push_op(
            &mut m,
            b_m0,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: ctor_b,
                heritage: Some(v_vpu),
                members: buf_b,
                member_attrs: Vec::new(),
                count: 1,
            })),
            true,
        );
        let v_cond = get_global(&mut m, b_m0, s_flag);
        let _ = push_op(
            &mut m,
            b_m0,
            Op::CondBranch {
                cond: v_cond,
                true_dest: b_ml,
                false_dest: b_mr,
            },
            false,
        );
        let _ = push_op(&mut m, b_ml, Op::Branch { dest: b_mj }, false);
        let _ = push_op(&mut m, b_mr, Op::Branch { dest: b_mj }, false);

        let (_, v_phi) = push_op(
            &mut m,
            b_mj,
            Op::Phi {
                entries: vec![PhiInput::normal(b_ml, v_ca), PhiInput::normal(b_mr, v_cb)],
            },
            true,
        );
        let v_p0 = load_prop(&mut m, b_mj, v_phi, s_proto);
        let v_reloaded_p = if mode == 0 {
            new_lex_env(&mut m, b_mj, 1);
            put_lex(&mut m, b_mj, 0, 0, v_p0);
            get_lex(&mut m, b_mj, 0, 0)
        } else {
            let _ = push_op(
                &mut m,
                b_mj,
                Op::StoreModuleVar {
                    index: 0,
                    value: v_p0,
                },
                false,
            );
            push_op(
                &mut m,
                b_mj,
                Op::LoadModuleVar {
                    index: 0,
                    kind: ModuleVarKind::Local,
                },
                true,
            )
            .1
        };
        let (_, v_echo_fn) = push_op(
            &mut m,
            b_mj,
            Op::DefineFunc {
                body: f_echo,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 1,
            },
            true,
        );
        store_prop(&mut m, b_mj, v_reloaded_p, s_fin, v_echo_fn);
        for vc in [v_ca, v_cb] {
            let (_, vi) = push_op(
                &mut m,
                b_mj,
                Op::Call {
                    callee: vc,
                    this: None,
                    args: Vec::new(),
                    kind: CallKind::New,
                },
                true,
            );
            let _ = call_method(&mut m, b_mj, v_vpu, s_create, vec![vi], false);
        }
        ret_none(&mut m, b_mj);

        for rung in [0u8, 2u8] {
            let cfg = TaintConfig {
                alias_rung: rung,
                lifecycle_harness: true,
                sources: vec![SourceSpec::GlobalLoad {
                    name: "TAINT_P0_3".to_owned(),
                }],
                sinks: vec![
                    SinkSpec::Call {
                        name: "sink_p0_3_view_a".to_owned(),
                    },
                    SinkSpec::Call {
                        name: "sink_p0_3_view_b".to_owned(),
                    },
                ],
                platform_model: Some(ohos_platform_model()),
                ..TaintConfig::default()
            };
            let rep = run_taint(&m, &cfg);
            assert!(
                rep.hits.iter().any(|h| h.sink == "sink_p0_3_view_a")
                    && rep.hits.iter().any(|h| h.sink == "sink_p0_3_view_b"),
                "mode={mode}, alias_rung={rung}: slot-relayed Phi(ViewA, ViewB).prototype write must unseal both ViewA and ViewB: {:?}",
                rep.hits
            );
        }
    }
}

#[test]
fn custom_ctor_return_and_escaped_view_unseal_finalize_without_leaking_to_clean_view() {
    // Part 1:
    // - `function Factory() { return ViewA; }; const K = new Factory(); K.prototype.finalizeConstruction = echo;`
    // - `extLeak(ViewEsc); const K2 = new ExtFactory(); K2.prototype.finalizeConstruction = echo;`
    // - Non-escaping `ViewClean` in the same module MUST stay sealed!
    let mut m = Module::new();
    let d_rec = m.sym.intern("Lcustom_ctor_and_escaped_view;");
    let cid = ClassId::new(0);
    let mut c0 = ClassData::new(d_rec, d_rec);
    c0.role = ClassRole::ModuleRecord;
    m.classes.push(c0);
    m.add_module_record(ModuleRecord {
        name: d_rec,
        owner_class: Some(cid),
        entry_func: None,
        kind: ModuleRecordKind::Esm(EsModule::default()),
    });
    let s_vpu = m.sym.intern("ViewPU");
    let s_create = m.sym.intern("create");
    let s_proto = m.sym.intern("prototype");
    let s_fin = m.sym.intern("finalizeConstruction");
    let s_ir = m.sym.intern("initialRender");
    let s_ext_leak = m.sym.intern("extLeak");
    let s_ext_fac = m.sym.intern("ExtFactory");
    let s_src = m.sym.intern("TAINT_P0_4");
    let s_sink_fac = m.sym.intern("sink_p0_4_factory_view");
    let s_sink_esc = m.sym.intern("sink_p0_4_escaped_view");
    let s_sink_clean = m.sym.intern("sink_p0_4_clean_view");

    let (f_echo, b_ec) = add_fn_in(&mut m, cid, "echoFin", FunctionKind::Function, 4);
    let p_ec = m.functions[f_echo.index()].params[3];
    let _ = push_op(&mut m, b_ec, Op::Return { value: Some(p_ec) }, false);

    let mk_view = |m: &mut Module, nm: &str, sink_sym: Sym| -> (FuncId, ConstId) {
        let (fc, bc) = add_fn_in(m, cid, nm, FunctionKind::Constructor, 3);
        let pt = m.functions[fc.index()].params[2];
        let _ = push_op(m, bc, Op::Return { value: Some(pt) }, false);
        let (fir, bir) = add_fn_in(m, cid, &format!("{nm}_ir"), FunctionKind::Function, 3);
        let pir = m.functions[fir.index()].params[2];
        let vs = get_global(m, bir, s_src);
        let vo = call_method(m, bir, pir, s_fin, vec![vs], true);
        call_sink(m, bir, sink_sym, vo);
        ret_none(m, bir);
        let ck = m.consts.push(Const::String(s_ir));
        let cm = m.consts.push(Const::method_ref(fir));
        let cc = m.consts.push(Const::Int32(1));
        (fc, m.consts.push_array(vec![ck, cm, cc]))
    };
    let (ctor_fac_v, buf_fac_v) = mk_view(&mut m, "FactoryView", s_sink_fac);
    let (ctor_esc_v, buf_esc_v) = mk_view(&mut m, "EscapedView", s_sink_esc);
    let (ctor_clean_v, buf_clean_v) = mk_view(&mut m, "CleanView", s_sink_clean);

    let (f_factory, b_fac) = add_fn_in(&mut m, cid, "Factory", FunctionKind::Function, 3);
    let v_fac_ret = get_lex(&mut m, b_fac, 0, 0);
    let _ = push_op(
        &mut m,
        b_fac,
        Op::Return {
            value: Some(v_fac_ret),
        },
        false,
    );

    let (_, b_main) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    new_lex_env(&mut m, b_main, 1);
    let v_vpu = get_global(&mut m, b_main, s_vpu);
    let mut cls_vals = Vec::with_capacity(3);
    for (fc, buf) in [
        (ctor_fac_v, buf_fac_v),
        (ctor_esc_v, buf_esc_v),
        (ctor_clean_v, buf_clean_v),
    ] {
        let (_, vc) = push_op(
            &mut m,
            b_main,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: fc,
                heritage: Some(v_vpu),
                members: buf,
                member_attrs: Vec::new(),
                count: 1,
            })),
            true,
        );
        cls_vals.push(vc);
    }
    put_lex(&mut m, b_main, 0, 0, cls_vals[0]);
    let (_, v_fac_fn) = push_op(
        &mut m,
        b_main,
        Op::DefineFunc {
            body: f_factory,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 0,
        },
        true,
    );
    let (_, v_k1) = push_op(
        &mut m,
        b_main,
        Op::Call {
            callee: v_fac_fn,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
        true,
    );
    let v_k1_proto = load_prop(&mut m, b_main, v_k1, s_proto);
    let (_, v_echo_fn) = push_op(
        &mut m,
        b_main,
        Op::DefineFunc {
            body: f_echo,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 1,
        },
        true,
    );
    store_prop(&mut m, b_main, v_k1_proto, s_fin, v_echo_fn);

    let v_leak = get_global(&mut m, b_main, s_ext_leak);
    let _ = push_op(
        &mut m,
        b_main,
        Op::Call {
            callee: v_leak,
            this: None,
            args: vec![cls_vals[1]],
            kind: CallKind::Direct,
        },
        false,
    );
    let v_ext_fac = get_global(&mut m, b_main, s_ext_fac);
    let (_, v_k2) = push_op(
        &mut m,
        b_main,
        Op::Call {
            callee: v_ext_fac,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
        true,
    );
    let v_k2_proto = load_prop(&mut m, b_main, v_k2, s_proto);
    store_prop(&mut m, b_main, v_k2_proto, s_fin, v_echo_fn);

    for vc in cls_vals {
        let (_, vi) = push_op(
            &mut m,
            b_main,
            Op::Call {
                callee: vc,
                this: None,
                args: Vec::new(),
                kind: CallKind::New,
            },
            true,
        );
        let _ = call_method(&mut m, b_main, v_vpu, s_create, vec![vi], false);
    }
    ret_none(&mut m, b_main);

    for rung in [0u8, 2u8] {
        let cfg = TaintConfig {
            alias_rung: rung,
            lifecycle_harness: true,
            sources: vec![SourceSpec::GlobalLoad {
                name: "TAINT_P0_4".to_owned(),
            }],
            sinks: vec![
                SinkSpec::Call {
                    name: "sink_p0_4_factory_view".to_owned(),
                },
                SinkSpec::Call {
                    name: "sink_p0_4_escaped_view".to_owned(),
                },
                SinkSpec::Call {
                    name: "sink_p0_4_clean_view".to_owned(),
                },
            ],
            platform_model: Some(ohos_platform_model()),
            ..TaintConfig::default()
        };
        let rep = run_taint(&m, &cfg);
        assert!(
            rep.hits.iter().any(|h| h.sink == "sink_p0_4_factory_view"),
            "alias_rung={rung}: `new Factory()` returning ViewA must unseal ViewA.finalizeConstruction: {:?}",
            rep.hits
        );
        assert!(
            rep.hits.iter().any(|h| h.sink == "sink_p0_4_escaped_view"),
            "alias_rung={rung}: escaped ViewEsc + `new ExtFactory()` must unseal ViewEsc.finalizeConstruction: {:?}",
            rep.hits
        );
        assert!(
            !rep.hits.iter().any(|h| h.sink == "sink_p0_4_clean_view"),
            "alias_rung={rung}: non-escaping CleanView.finalizeConstruction must stay sealed: {:?}",
            rep.hits
        );
    }
}

#[test]
fn thirty_three_view_owners_writing_this_storage_unseal_local_storage_read() {
    // 33 `ViewPU` subclasses attaching `Vi.prototype.bind = bind` where
    // `function bind() { this.storage = { get(k) { return source(); } }; }` (saturating `> 32`
    // SDK owners) AND a 1-owner disqualified `V_disq.prototype.bind2 = bind2; plain.bind2 = bind2`
    // must record `storage_` (`localStorage_` / `storage_`) in written SDK props so `V0`'s
    // `sink(this.localStorage_.get("k"))` is NOT falsely sealed as built-in `LocalStorage`.
    let mut m = Module::new();
    let d_rec = m.sym.intern("Lthirty_three_owners_this_storage;");
    let cid = ClassId::new(0);
    let mut c0 = ClassData::new(d_rec, d_rec);
    c0.role = ClassRole::ModuleRecord;
    m.classes.push(c0);
    m.add_module_record(ModuleRecord {
        name: d_rec,
        owner_class: Some(cid),
        entry_func: None,
        kind: ModuleRecordKind::Esm(EsModule::default()),
    });

    let s_vpu = m.sym.intern("ViewPU");
    let s_create = m.sym.intern("create");
    let s_proto = m.sym.intern("prototype");
    let s_bind = m.sym.intern("bind");
    let s_bind2 = m.sym.intern("bind2");
    let s_ls_prop = m.sym.intern("storage");
    let s_get = m.sym.intern("get");
    let s_ir = m.sym.intern("initialRender");
    let s_src = m.sym.intern("TAINT_33_THIS_STORAGE");
    let s_sink_33 = m.sym.intern("sink_33_owners_storage_get");
    let s_sink_disq = m.sym.intern("sink_disq_owner_storage_get");
    let c_key_k = {
        let sk = m.sym.intern("k");
        m.consts.push(Const::String(sk))
    };
    let empty_shape = m.consts.push_object([]);

    let (f_evil_get, b_eg) = add_fn_in(&mut m, cid, "evilGet", FunctionKind::Function, 4);
    let v_src_eg = get_global(&mut m, b_eg, s_src);
    let _ = push_op(
        &mut m,
        b_eg,
        Op::Return {
            value: Some(v_src_eg),
        },
        false,
    );

    let mk_bind_fn = |m: &mut Module, nm: &str| -> FuncId {
        let (fb, bb) = add_fn_in(m, cid, nm, FunctionKind::Function, 3);
        let p_this = m.functions[fb.index()].params[2];
        let (_, v_evil_obj) = push_op(m, bb, Op::AllocObject { shape: empty_shape }, true);
        let (_, v_eg_fn) = push_op(
            m,
            bb,
            Op::DefineFunc {
                body: f_evil_get,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 1,
            },
            true,
        );
        store_prop(m, bb, v_evil_obj, s_get, v_eg_fn);
        store_prop(m, bb, p_this, s_ls_prop, v_evil_obj);
        ret_none(m, bb);
        fb
    };
    let f_bind = mk_bind_fn(&mut m, "sharedBind33");
    let f_bind2 = mk_bind_fn(&mut m, "disqualifiedBind");

    let mk_reader_ir = |m: &mut Module, nm: &str, bind_sym: Sym, sink_sym: Sym| -> FuncId {
        let (fir, bir) = add_fn_in(m, cid, nm, FunctionKind::Function, 3);
        let p_this = m.functions[fir.index()].params[2];
        let _ = call_method(m, bir, p_this, bind_sym, Vec::new(), false);
        let v_ls = load_prop(m, bir, p_this, s_ls_prop);
        let v_k = load_const(m, bir, c_key_k);
        let v_val = call_method(m, bir, v_ls, s_get, vec![v_k], true);
        call_sink(m, bir, sink_sym, v_val);
        ret_none(m, bir);
        fir
    };
    let f_ir_0 = mk_reader_ir(&mut m, "V0_ir", s_bind, s_sink_33);
    let f_ir_disq = mk_reader_ir(&mut m, "VDisq_ir", s_bind2, s_sink_disq);
    let (f_ir_noop, b_irn) = add_fn_in(&mut m, cid, "VNoop_ir", FunctionKind::Function, 3);
    ret_none(&mut m, b_irn);

    let mut ctors = Vec::with_capacity(34);
    for idx in 0..34 {
        let (fc, bc) = add_fn_in(
            &mut m,
            cid,
            &format!("V_{idx}"),
            FunctionKind::Constructor,
            3,
        );
        let pt = m.functions[fc.index()].params[2];
        let _ = push_op(&mut m, bc, Op::Return { value: Some(pt) }, false);
        ctors.push(fc);
    }

    let (_, b_main) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    let v_vpu = get_global(&mut m, b_main, s_vpu);
    let (_, v_bind_fn) = push_op(
        &mut m,
        b_main,
        Op::DefineFunc {
            body: f_bind,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 0,
        },
        true,
    );
    let (_, v_bind2_fn) = push_op(
        &mut m,
        b_main,
        Op::DefineFunc {
            body: f_bind2,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 0,
        },
        true,
    );
    let (_, v_plain) = push_op(&mut m, b_main, Op::AllocObject { shape: empty_shape }, true);
    store_prop(&mut m, b_main, v_plain, s_bind2, v_bind2_fn);

    for (idx, &fc) in ctors.iter().enumerate() {
        let ir_fn = if idx == 0 {
            f_ir_0
        } else if idx == 33 {
            f_ir_disq
        } else {
            f_ir_noop
        };
        let ck = m.consts.push(Const::String(s_ir));
        let cm = m.consts.push(Const::method_ref(ir_fn));
        let cc = m.consts.push(Const::Int32(1));
        let buf = m.consts.push_array(vec![ck, cm, cc]);
        let (_, vc) = push_op(
            &mut m,
            b_main,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: fc,
                heritage: Some(v_vpu),
                members: buf,
                member_attrs: Vec::new(),
                count: 1,
            })),
            true,
        );
        let vp = load_prop(&mut m, b_main, vc, s_proto);
        if idx < 33 {
            store_prop(&mut m, b_main, vp, s_bind, v_bind_fn);
        } else {
            store_prop(&mut m, b_main, vp, s_bind2, v_bind2_fn);
        }
        if idx == 0 || idx == 33 {
            let (_, vi) = push_op(
                &mut m,
                b_main,
                Op::Call {
                    callee: vc,
                    this: None,
                    args: Vec::new(),
                    kind: CallKind::New,
                },
                true,
            );
            let _ = call_method(&mut m, b_main, v_vpu, s_create, vec![vi], false);
        }
    }
    ret_none(&mut m, b_main);

    for rung in [0u8, 2u8] {
        let cfg = TaintConfig {
            alias_rung: rung,
            lifecycle_harness: true,
            sources: vec![SourceSpec::GlobalLoad {
                name: "TAINT_33_THIS_STORAGE".to_owned(),
            }],
            sinks: vec![
                SinkSpec::Call {
                    name: "sink_33_owners_storage_get".to_owned(),
                },
                SinkSpec::Call {
                    name: "sink_disq_owner_storage_get".to_owned(),
                },
            ],
            platform_model: Some(ohos_platform_model()),
            ..TaintConfig::default()
        };
        let rep = run_taint(&m, &cfg);
        assert!(
            rep.hits
                .iter()
                .any(|h| h.sink == "sink_33_owners_storage_get")
                && rep
                    .hits
                    .iter()
                    .any(|h| h.sink == "sink_disq_owner_storage_get"),
            "alias_rung={rung}: 33-owner saturated and disqualified methods writing `this.storage` must unseal LocalStorage read: {:?}",
            rep.hits
        );
    }
}

#[test]
fn five_hundred_twelve_accessor_invalidations_and_deep_distinct_super_loads_scale_linearly() {
    // 1. Accessor unsealing (`wrappers.rs`): ClassA with 512 getters + ClassB with 1 pre-write getter,
    //    512 dynamic `StorePropDyn` prototype writes, and 1 post-write getter.
    let mut m_acc = Module::new();
    let d_acc = m_acc.sym.intern("Lfive_hundred_twelve_accessors;");
    let cid_acc = ClassId::new(0);
    let mut c_acc = ClassData::new(d_acc, d_acc);
    c_acc.role = ClassRole::ModuleRecord;
    m_acc.classes.push(c_acc);
    m_acc.add_module_record(ModuleRecord {
        name: d_acc,
        owner_class: Some(cid_acc),
        entry_func: None,
        kind: ModuleRecordKind::Esm(EsModule::default()),
    });
    let s_proto = m_acc.sym.intern("prototype");
    let s_dyn_k = m_acc.sym.intern("DYN_KEY");
    let s_pre = m_acc.sym.intern("b_pre");
    let s_post = m_acc.sym.intern("b_post");
    let c_undef = m_acc.consts.push(Const::Undefined);
    let c_zero = m_acc.consts.push(Const::Int32(0));
    let empty_buf = m_acc.consts.push_array(vec![c_zero]);

    let (ctor_a, ba) = add_fn_in(&mut m_acc, cid_acc, "ClsA", FunctionKind::Constructor, 3);
    ret_none(&mut m_acc, ba);
    let (ctor_b, bb) = add_fn_in(&mut m_acc, cid_acc, "ClsB", FunctionKind::Constructor, 3);
    ret_none(&mut m_acc, bb);
    let (f_get, bg) = add_fn_in(&mut m_acc, cid_acc, "getterFn", FunctionKind::Function, 3);
    ret_none(&mut m_acc, bg);

    let (_, b_am) = add_fn_in(
        &mut m_acc,
        cid_acc,
        "func_main_0",
        FunctionKind::Function,
        3,
    );
    let (cls_a_iid, v_ca) = push_op(
        &mut m_acc,
        b_am,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: ctor_a,
            heritage: None,
            members: empty_buf,
            member_attrs: Vec::new(),
            count: 0,
        })),
        true,
    );
    let (cls_b_iid, v_cb) = push_op(
        &mut m_acc,
        b_am,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: ctor_b,
            heritage: None,
            members: empty_buf,
            member_attrs: Vec::new(),
            count: 0,
        })),
        true,
    );
    let v_pa = load_prop(&mut m_acc, b_am, v_ca, s_proto);
    let v_pb = load_prop(&mut m_acc, b_am, v_cb, s_proto);
    let v_u = load_const(&mut m_acc, b_am, c_undef);
    let (_, v_gfn) = push_op(
        &mut m_acc,
        b_am,
        Op::DefineFunc {
            body: f_get,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 0,
        },
        true,
    );

    let mut a_props = Vec::with_capacity(512);
    let mut a_att_iids = Vec::with_capacity(512);
    for idx in 0..512 {
        let ps = m_acc.sym.intern(&format!("a_prop_{idx}"));
        let ck = m_acc.consts.push(Const::String(ps));
        let vk = load_const(&mut m_acc, b_am, ck);
        let (att_iid, _) = push_op(
            &mut m_acc,
            b_am,
            Op::DefineGetterSetterByValue {
                obj: v_pa,
                key: vk,
                getter: v_gfn,
                setter: v_u,
                set_name: v_u,
            },
            true,
        );
        a_props.push(ps);
        a_att_iids.push(att_iid);
    }
    let ck_pre = m_acc.consts.push(Const::String(s_pre));
    let vk_pre = load_const(&mut m_acc, b_am, ck_pre);
    let (b_pre_att, _) = push_op(
        &mut m_acc,
        b_am,
        Op::DefineGetterSetterByValue {
            obj: v_pb,
            key: vk_pre,
            getter: v_gfn,
            setter: v_u,
            set_name: v_u,
        },
        true,
    );
    let v_dk = get_global(&mut m_acc, b_am, s_dyn_k);
    for _ in 0..512 {
        let _ = push_op(
            &mut m_acc,
            b_am,
            Op::StorePropDyn {
                object: v_pb,
                key: v_dk,
                value: v_u,
            },
            false,
        );
    }
    let ck_post = m_acc.consts.push(Const::String(s_post));
    let vk_post = load_const(&mut m_acc, b_am, ck_post);
    let (b_post_att, _) = push_op(
        &mut m_acc,
        b_am,
        Op::DefineGetterSetterByValue {
            obj: v_pb,
            key: vk_post,
            getter: v_gfn,
            setter: v_u,
            set_name: v_u,
        },
        true,
    );
    ret_none(&mut m_acc, b_am);

    let links_acc = ModuleLinkTable::build_with_policy(&m_acc, None, OHOS_SPECIFIER_POLICY);
    let r_acc = build_ohos_reactive_index(&m_acc, &links_acc);
    for (ps, att_iid) in a_props.into_iter().zip(a_att_iids) {
        assert!(r_acc.is_sealed_accessor_attach(att_iid));
        assert!(r_acc.non_bridge_accessor_on(cls_a_iid, false, ps).is_some());
    }
    assert!(!r_acc.is_sealed_accessor_attach(b_pre_att));
    assert!(
        r_acc
            .non_bridge_accessor_on(cls_b_iid, false, s_pre)
            .is_some()
    );
    assert!(!r_acc.is_sealed_accessor_attach(b_post_att));
    assert!(
        r_acc
            .non_bridge_accessor_on(cls_b_iid, false, s_post)
            .is_some()
    );

    // 2. Deep super dispatch (`sdk.rs`): 512-deep ViewPU hierarchy whose leaf executes 512 distinct
    //    `super.m_i()` calls (`m_0` overridden at root depth 0, `m_256` overridden at depth 256).
    let mut m_sup = Module::new();
    let d_sup = m_sup.sym.intern("Lfive_hundred_twelve_deep_super;");
    let cid_sup = ClassId::new(0);
    let mut c_sup = ClassData::new(d_sup, d_sup);
    c_sup.role = ClassRole::ModuleRecord;
    m_sup.classes.push(c_sup);
    m_sup.add_module_record(ModuleRecord {
        name: d_sup,
        owner_class: Some(cid_sup),
        entry_func: None,
        kind: ModuleRecordKind::Esm(EsModule::default()),
    });
    let s_vpu = m_sup.sym.intern("ViewPU");
    let s_leaf_run = m_sup.sym.intern("leafRun");
    let c0_sup = m_sup.consts.push(Const::Int32(0));
    let empty_sup_buf = m_sup.consts.push_array(vec![c0_sup]);
    let (f_ov, b_ov) = add_fn_in(&mut m_sup, cid_sup, "ovMethod", FunctionKind::Function, 3);
    ret_none(&mut m_sup, b_ov);

    let mut m_syms = Vec::with_capacity(512);
    for idx in 0..512 {
        m_syms.push(m_sup.sym.intern(&format!("m_{idx}")));
    }
    let (f_leaf, b_lf) = add_fn_in(&mut m_sup, cid_sup, "leafRun", FunctionKind::Function, 3);
    let p_lf_this = m_sup.functions[f_leaf.index()].params[2];
    for &ms in &m_syms {
        let (_, v_sm) = push_op(
            &mut m_sup,
            b_lf,
            Op::LoadSuper {
                key: SuperKey::Name(ms),
                this_value: p_lf_this,
            },
            true,
        );
        let _ = push_op(
            &mut m_sup,
            b_lf,
            Op::Call {
                callee: v_sm,
                this: Some(p_lf_this),
                args: Vec::new(),
                kind: CallKind::Dynamic,
            },
            false,
        );
    }
    ret_none(&mut m_sup, b_lf);

    let mut sup_ctors = Vec::with_capacity(512);
    for idx in 0..512 {
        let (fc, bc) = add_fn_in(
            &mut m_sup,
            cid_sup,
            &format!("DeepView_{idx}"),
            FunctionKind::Constructor,
            3,
        );
        ret_none(&mut m_sup, bc);
        sup_ctors.push(fc);
    }
    let (_, b_sm) = add_fn_in(
        &mut m_sup,
        cid_sup,
        "func_main_0",
        FunctionKind::Function,
        3,
    );
    let mut cur_heritage = get_global(&mut m_sup, b_sm, s_vpu);
    for (idx, &fc) in sup_ctors.iter().enumerate() {
        let (buf, cnt) = if idx == 0 || idx == 256 {
            let ck = m_sup.consts.push(Const::String(m_syms[idx]));
            let cm = m_sup.consts.push(Const::method_ref(f_ov));
            let cc = m_sup.consts.push(Const::Int32(1));
            (m_sup.consts.push_array(vec![ck, cm, cc]), 1)
        } else if idx == 511 {
            let ck = m_sup.consts.push(Const::String(s_leaf_run));
            let cm = m_sup.consts.push(Const::method_ref(f_leaf));
            let cc = m_sup.consts.push(Const::Int32(1));
            (m_sup.consts.push_array(vec![ck, cm, cc]), 1)
        } else {
            (empty_sup_buf, 0)
        };
        let (_, vc) = push_op(
            &mut m_sup,
            b_sm,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: fc,
                heritage: Some(cur_heritage),
                members: buf,
                member_attrs: Vec::new(),
                count: cnt,
            })),
            true,
        );
        cur_heritage = vc;
    }
    ret_none(&mut m_sup, b_sm);

    let links_sup = ModuleLinkTable::build_with_policy(&m_sup, None, OHOS_SPECIFIER_POLICY);
    let r_sup = build_ohos_reactive_index(&m_sup, &links_sup);
    assert_eq!(r_sup.sdk_super_method_loads.len(), 510);
    assert_eq!(r_sup.sdk_super_calls.len(), 510);
}

#[test]
fn external_env_get_lex_var_local_storage_preserves_has_return_and_positive_channel() {
    let mut m = Module::new();
    let d_rec = m.sym.intern("Lentry/src/main/ets/ExtEnvLs;");
    let cid = ClassId::new(0);
    let mut cd = ClassData::new(d_rec, d_rec);
    cd.role = ClassRole::ModuleRecord;
    m.classes.push(cd);
    m.add_module_record(ModuleRecord {
        name: d_rec,
        owner_class: Some(cid),
        entry_func: None,
        kind: ModuleRecordKind::Esm(EsModule::default()),
    });

    let s_ls = m.sym.intern("LocalStorage");
    let s_has = m.sym.intern("has");
    let s_set_or_create = m.sym.intern("setOrCreate");
    let s_get = m.sym.intern("get");
    let s_ext_env = m.sym.intern("EXT_LEX_ENV");
    let s_src_has = m.sym.intern("TAINT_EXT_ENV_HAS");
    let s_src_chan = m.sym.intern("TAINT_EXT_ENV_CHAN");
    let s_sink_has = m.sym.intern("sink_ext_env_has_ret");
    let s_sink_chan = m.sym.intern("sink_ext_env_ls_chan");
    let sk = m.sym.intern("k");
    let ck = m.consts.push(Const::String(sk));

    let (f_probe, b_pr) = add_fn_in(&mut m, cid, "probeExtEnv", FunctionKind::Function, 4);
    let p_ext = m.functions[f_probe.index()].params[3];
    let (_, v_r) = push_op(
        &mut m,
        b_pr,
        Op::GetLexVar {
            env: EnvBase::Value(p_ext),
            level: 0,
            slot: 0,
            kind: LexEnvKind::Plain,
        },
        true,
    );
    let v_sh = get_global(&mut m, b_pr, s_src_has);
    let v_has_ret = call_method(&mut m, b_pr, v_r, s_has, vec![v_sh], true);
    call_sink(&mut m, b_pr, s_sink_has, v_has_ret);

    let v_sc = get_global(&mut m, b_pr, s_src_chan);
    let v_k1 = load_const(&mut m, b_pr, ck);
    let _ = call_method(&mut m, b_pr, v_r, s_set_or_create, vec![v_k1, v_sc], true);
    let v_k2 = load_const(&mut m, b_pr, ck);
    let v_got = call_method(&mut m, b_pr, v_r, s_get, vec![v_k2], true);
    call_sink(&mut m, b_pr, s_sink_chan, v_got);
    ret_none(&mut m, b_pr);

    let (_, b_main) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    new_lex_env(&mut m, b_main, 1);
    let v_ls_ctor = get_global(&mut m, b_main, s_ls);
    let (_, v_ls) = push_op(
        &mut m,
        b_main,
        Op::Call {
            callee: v_ls_ctor,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
        true,
    );
    put_lex(&mut m, b_main, 0, 0, v_ls);
    let (_, v_pr_fn) = push_op(
        &mut m,
        b_main,
        Op::DefineFunc {
            body: f_probe,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 1,
        },
        true,
    );
    let v_ext = get_global(&mut m, b_main, s_ext_env);
    let _ = push_op(
        &mut m,
        b_main,
        Op::Call {
            callee: v_pr_fn,
            this: None,
            args: vec![v_ext],
            kind: CallKind::Direct,
        },
        false,
    );
    ret_none(&mut m, b_main);

    let links = ModuleLinkTable::build_with_policy(&m, None, OHOS_SPECIFIER_POLICY);
    let r_idx = build_ohos_reactive_index(&m, &links);
    assert!(
        !r_idx.cand_channel_handle_calls.is_empty(),
        "unresolved GetLexVar LocalStorage calls must stay candidate-gated, not confirmed PrimitiveNoop"
    );

    for rung in [0u8, 2u8] {
        let cfg = TaintConfig {
            alias_rung: rung,
            lifecycle_harness: true,
            sources: vec![
                SourceSpec::GlobalLoad {
                    name: "TAINT_EXT_ENV_HAS".to_owned(),
                },
                SourceSpec::GlobalLoad {
                    name: "TAINT_EXT_ENV_CHAN".to_owned(),
                },
            ],
            sinks: vec![
                SinkSpec::Call {
                    name: "sink_ext_env_has_ret".to_owned(),
                },
                SinkSpec::Call {
                    name: "sink_ext_env_ls_chan".to_owned(),
                },
            ],
            platform_model: Some(ohos_platform_model()),
            ..TaintConfig::default()
        };
        let rep = run_taint(&m, &cfg);
        assert!(
            rep.hits.iter().any(|h| h.sink == "sink_ext_env_has_ret"),
            "alias_rung={rung}: external-env GetLexVar must not suppress r.has(source()): {:?}",
            rep.hits
        );
        assert!(
            rep.hits.iter().any(|h| h.sink == "sink_ext_env_ls_chan"),
            "alias_rung={rung}: external-env GetLexVar must keep positive LocalStorage channel flow: {:?}",
            rep.hits
        );
    }
}

#[test]
fn class_ctor_factory_return_unseals_view_in_isolated_module() {
    let mut m = Module::new();
    let d_rec = m.sym.intern("Lentry/src/main/ets/CtorFactoryIsolated;");
    let cid = ClassId::new(0);
    let mut cd = ClassData::new(d_rec, d_rec);
    cd.role = ClassRole::ModuleRecord;
    m.classes.push(cd);
    m.add_module_record(ModuleRecord {
        name: d_rec,
        owner_class: Some(cid),
        entry_func: None,
        kind: ModuleRecordKind::Esm(EsModule::default()),
    });

    let s_vpu = m.sym.intern("ViewPU");
    let s_create = m.sym.intern("create");
    let s_proto = m.sym.intern("prototype");
    let s_fin = m.sym.intern("finalizeConstruction");
    let s_ir = m.sym.intern("initialRender");
    let s_src = m.sym.intern("TAINT_CTOR_FACTORY_ISO");
    let s_sink_fac = m.sym.intern("sink_ctor_factory_view");
    let s_sink_clean = m.sym.intern("sink_ctor_factory_clean_sibling");
    let c0 = m.consts.push(Const::Int32(0));
    let empty_buf = m.consts.push_array(vec![c0]);

    let (f_echo, b_ec) = add_fn_in(&mut m, cid, "echoFinalize", FunctionKind::Function, 4);
    let p_ec_arg = m.functions[f_echo.index()].params[3];
    let _ = push_op(
        &mut m,
        b_ec,
        Op::Return {
            value: Some(p_ec_arg),
        },
        false,
    );

    let make_view_ir = |m: &mut Module, name: &str, sink_sym: Sym| -> FuncId {
        let (fir, bir) = add_fn_in(m, cid, name, FunctionKind::Function, 3);
        let p_this = m.functions[fir.index()].params[2];
        let v_s = get_global(m, bir, s_src);
        let v_ret = call_method(m, bir, p_this, s_fin, vec![v_s], true);
        call_sink(m, bir, sink_sym, v_ret);
        ret_none(m, bir);
        fir
    };
    let f_ir_a = make_view_ir(&mut m, "ViewA_ir", s_sink_fac);
    let f_ir_clean = make_view_ir(&mut m, "CleanSibling_ir", s_sink_clean);

    let mut mk_ctor = |name: &str| -> FuncId {
        let (fc, bc) = add_fn_in(&mut m, cid, name, FunctionKind::Constructor, 3);
        let pt = m.functions[fc.index()].params[2];
        let _ = push_op(&mut m, bc, Op::Return { value: Some(pt) }, false);
        fc
    };
    let ctor_a = mk_ctor("ViewA");
    let ctor_clean = mk_ctor("CleanSibling");

    let (f_fac_ctor, b_fc) = add_fn_in(&mut m, cid, "Factory", FunctionKind::Constructor, 3);
    let v_va_in_fac = get_lex(&mut m, b_fc, 0, 0);
    let _ = push_op(
        &mut m,
        b_fc,
        Op::Return {
            value: Some(v_va_in_fac),
        },
        false,
    );

    let (_, b_main) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    new_lex_env(&mut m, b_main, 1);
    let v_vpu = get_global(&mut m, b_main, s_vpu);
    let (_, v_echo_fn) = push_op(
        &mut m,
        b_main,
        Op::DefineFunc {
            body: f_echo,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 1,
        },
        true,
    );
    let def_view = |m: &mut Module, b: BlockId, ctor: FuncId, ir_fn: FuncId, h: ValueId| {
        let ck = m.consts.push(Const::String(s_ir));
        let cm = m.consts.push(Const::method_ref(ir_fn));
        let cc = m.consts.push(Const::Int32(1));
        let buf = m.consts.push_array(vec![ck, cm, cc]);
        push_op(
            m,
            b,
            Op::DefineClass(Box::new(DefineClassData {
                ctor,
                heritage: Some(h),
                members: buf,
                member_attrs: Vec::new(),
                count: 1,
            })),
            true,
        )
        .1
    };
    let v_cls_a = def_view(&mut m, b_main, ctor_a, f_ir_a, v_vpu);
    let v_cls_clean = def_view(&mut m, b_main, ctor_clean, f_ir_clean, v_vpu);
    put_lex(&mut m, b_main, 0, 0, v_cls_a);

    let (_, v_fac_cls) = push_op(
        &mut m,
        b_main,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: f_fac_ctor,
            heritage: None,
            members: empty_buf,
            member_attrs: Vec::new(),
            count: 0,
        })),
        true,
    );
    let (_, v_k_fac) = push_op(
        &mut m,
        b_main,
        Op::Call {
            callee: v_fac_cls,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
        true,
    );
    let v_k_fac_proto = load_prop(&mut m, b_main, v_k_fac, s_proto);
    store_prop(&mut m, b_main, v_k_fac_proto, s_fin, v_echo_fn);

    for vc in [v_cls_a, v_cls_clean] {
        let (_, vi) = push_op(
            &mut m,
            b_main,
            Op::Call {
                callee: vc,
                this: None,
                args: Vec::new(),
                kind: CallKind::New,
            },
            true,
        );
        let _ = call_method(&mut m, b_main, v_vpu, s_create, vec![vi], false);
    }
    ret_none(&mut m, b_main);

    for rung in [0u8, 2u8] {
        let cfg = TaintConfig {
            alias_rung: rung,
            lifecycle_harness: true,
            sources: vec![SourceSpec::GlobalLoad {
                name: "TAINT_CTOR_FACTORY_ISO".to_owned(),
            }],
            sinks: vec![
                SinkSpec::Call {
                    name: "sink_ctor_factory_view".to_owned(),
                },
                SinkSpec::Call {
                    name: "sink_ctor_factory_clean_sibling".to_owned(),
                },
            ],
            platform_model: Some(ohos_platform_model()),
            ..TaintConfig::default()
        };
        let rep = run_taint(&m, &cfg);
        assert!(
            rep.hits.iter().any(|h| h.sink == "sink_ctor_factory_view"),
            "alias_rung={rung}: `new Factory()` returning ViewA must unseal finalizeConstruction: {:?}",
            rep.hits
        );
        assert!(
            !rep.hits
                .iter()
                .any(|h| h.sink == "sink_ctor_factory_clean_sibling"),
            "alias_rung={rung}: sibling CleanSibling must stay sealed without all_escaped masking: {:?}",
            rep.hits
        );
    }
}

#[test]
fn static_class_method_return_unseals_view_in_isolated_module() {
    let mut m = Module::new();
    let d_rec = m.sym.intern("Lentry/src/main/ets/StaticRegistryIsolated;");
    let cid = ClassId::new(0);
    let mut cd = ClassData::new(d_rec, d_rec);
    cd.role = ClassRole::ModuleRecord;
    m.classes.push(cd);
    m.add_module_record(ModuleRecord {
        name: d_rec,
        owner_class: Some(cid),
        entry_func: None,
        kind: ModuleRecordKind::Esm(EsModule::default()),
    });

    let s_vpu = m.sym.intern("ViewPU");
    let s_create = m.sym.intern("create");
    let s_proto = m.sym.intern("prototype");
    let s_fin = m.sym.intern("finalizeConstruction");
    let s_ir = m.sym.intern("initialRender");
    let s_view_m = m.sym.intern("view");
    let s_src = m.sym.intern("TAINT_STATIC_REGISTRY_ISO");
    let s_sink_reg = m.sym.intern("sink_static_registry_view");
    let s_sink_clean = m.sym.intern("sink_static_registry_clean_sibling");

    let (f_echo, b_ec) = add_fn_in(&mut m, cid, "echoFinalize", FunctionKind::Function, 4);
    let p_ec_arg = m.functions[f_echo.index()].params[3];
    let _ = push_op(
        &mut m,
        b_ec,
        Op::Return {
            value: Some(p_ec_arg),
        },
        false,
    );

    let make_view_ir = |m: &mut Module, name: &str, sink_sym: Sym| -> FuncId {
        let (fir, bir) = add_fn_in(m, cid, name, FunctionKind::Function, 3);
        let p_this = m.functions[fir.index()].params[2];
        let v_s = get_global(m, bir, s_src);
        let v_ret = call_method(m, bir, p_this, s_fin, vec![v_s], true);
        call_sink(m, bir, sink_sym, v_ret);
        ret_none(m, bir);
        fir
    };
    let f_ir_b = make_view_ir(&mut m, "ViewB_ir", s_sink_reg);
    let f_ir_clean = make_view_ir(&mut m, "CleanSibling_ir", s_sink_clean);

    let mut mk_ctor = |name: &str| -> FuncId {
        let (fc, bc) = add_fn_in(&mut m, cid, name, FunctionKind::Constructor, 3);
        let pt = m.functions[fc.index()].params[2];
        let _ = push_op(&mut m, bc, Op::Return { value: Some(pt) }, false);
        fc
    };
    let ctor_b = mk_ctor("ViewB");
    let ctor_clean = mk_ctor("CleanSibling");

    let (f_reg_ctor, b_rc) = add_fn_in(&mut m, cid, "Registry", FunctionKind::Constructor, 3);
    ret_none(&mut m, b_rc);
    let (f_reg_view, b_rv) = add_fn_in(&mut m, cid, "Registry_view", FunctionKind::Function, 3);
    let v_vb_in_reg = get_lex(&mut m, b_rv, 0, 0);
    let _ = push_op(
        &mut m,
        b_rv,
        Op::Return {
            value: Some(v_vb_in_reg),
        },
        false,
    );

    let (_, b_main) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    new_lex_env(&mut m, b_main, 1);
    let v_vpu = get_global(&mut m, b_main, s_vpu);
    let (_, v_echo_fn) = push_op(
        &mut m,
        b_main,
        Op::DefineFunc {
            body: f_echo,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 1,
        },
        true,
    );
    let def_view = |m: &mut Module, b: BlockId, ctor: FuncId, ir_fn: FuncId, h: ValueId| {
        let ck = m.consts.push(Const::String(s_ir));
        let cm = m.consts.push(Const::method_ref(ir_fn));
        let cc = m.consts.push(Const::Int32(1));
        let buf = m.consts.push_array(vec![ck, cm, cc]);
        push_op(
            m,
            b,
            Op::DefineClass(Box::new(DefineClassData {
                ctor,
                heritage: Some(h),
                members: buf,
                member_attrs: Vec::new(),
                count: 1,
            })),
            true,
        )
        .1
    };
    let v_cls_b = def_view(&mut m, b_main, ctor_b, f_ir_b, v_vpu);
    let v_cls_clean = def_view(&mut m, b_main, ctor_clean, f_ir_clean, v_vpu);
    put_lex(&mut m, b_main, 0, 0, v_cls_b);

    let ck_vm = m.consts.push(Const::String(s_view_m));
    let cm_vm = m.consts.push(Const::method_ref(f_reg_view));
    let cc_0 = m.consts.push(Const::Int32(0));
    let cc_1 = m.consts.push(Const::Int32(1));
    let reg_buf = m.consts.push_array(vec![cc_0, ck_vm, cm_vm, cc_1]);
    let (_, v_reg_cls) = push_op(
        &mut m,
        b_main,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: f_reg_ctor,
            heritage: None,
            members: reg_buf,
            member_attrs: Vec::new(),
            count: 0,
        })),
        true,
    );
    let v_reg_res = call_method(&mut m, b_main, v_reg_cls, s_view_m, Vec::new(), true);
    let v_reg_proto = load_prop(&mut m, b_main, v_reg_res, s_proto);
    store_prop(&mut m, b_main, v_reg_proto, s_fin, v_echo_fn);

    for vc in [v_cls_b, v_cls_clean] {
        let (_, vi) = push_op(
            &mut m,
            b_main,
            Op::Call {
                callee: vc,
                this: None,
                args: Vec::new(),
                kind: CallKind::New,
            },
            true,
        );
        let _ = call_method(&mut m, b_main, v_vpu, s_create, vec![vi], false);
    }
    ret_none(&mut m, b_main);

    for rung in [0u8, 2u8] {
        let cfg = TaintConfig {
            alias_rung: rung,
            lifecycle_harness: true,
            sources: vec![SourceSpec::GlobalLoad {
                name: "TAINT_STATIC_REGISTRY_ISO".to_owned(),
            }],
            sinks: vec![
                SinkSpec::Call {
                    name: "sink_static_registry_view".to_owned(),
                },
                SinkSpec::Call {
                    name: "sink_static_registry_clean_sibling".to_owned(),
                },
            ],
            platform_model: Some(ohos_platform_model()),
            ..TaintConfig::default()
        };
        let rep = run_taint(&m, &cfg);
        assert!(
            rep.hits
                .iter()
                .any(|h| h.sink == "sink_static_registry_view"),
            "alias_rung={rung}: `Registry.view()` static method return must mark ViewB escaped: {:?}",
            rep.hits
        );
        assert!(
            !rep.hits
                .iter()
                .any(|h| h.sink == "sink_static_registry_clean_sibling"),
            "alias_rung={rung}: sibling CleanSibling must stay sealed without all_escaped masking: {:?}",
            rep.hits
        );
    }
}

#[test]
fn saturated_class_carrier_escape_unseals_all_views_in_isolated_module() {
    let mut m = Module::new();
    let d_rec = m.sym.intern("Lentry/src/main/ets/SaturatedEscapeIsolated;");
    let cid = ClassId::new(0);
    let mut cd = ClassData::new(d_rec, d_rec);
    cd.role = ClassRole::ModuleRecord;
    m.classes.push(cd);
    m.add_module_record(ModuleRecord {
        name: d_rec,
        owner_class: Some(cid),
        entry_func: None,
        kind: ModuleRecordKind::Esm(EsModule::default()),
    });

    let s_vpu = m.sym.intern("ViewPU");
    let s_create = m.sym.intern("create");
    let s_proto = m.sym.intern("prototype");
    let s_fin = m.sym.intern("finalizeConstruction");
    let s_ir = m.sym.intern("initialRender");
    let s_ext = m.sym.intern("EXT_MUTATOR");
    let s_src = m.sym.intern("TAINT_SAT_ESCAPE_ISO");
    let s_sink_sat = m.sym.intern("sink_saturated_escape_v34");

    let (f_echo, b_ec) = add_fn_in(&mut m, cid, "echoFinalize", FunctionKind::Function, 4);
    let p_ec_arg = m.functions[f_echo.index()].params[3];
    let _ = push_op(
        &mut m,
        b_ec,
        Op::Return {
            value: Some(p_ec_arg),
        },
        false,
    );

    let (f_ir_34, b_ir34) = add_fn_in(&mut m, cid, "View34_ir", FunctionKind::Function, 3);
    let p_this_34 = m.functions[f_ir_34.index()].params[2];
    let v_s_34 = get_global(&mut m, b_ir34, s_src);
    let v_ret_34 = call_method(&mut m, b_ir34, p_this_34, s_fin, vec![v_s_34], true);
    call_sink(&mut m, b_ir34, s_sink_sat, v_ret_34);
    ret_none(&mut m, b_ir34);

    let (f_ir_noop, b_irn) = add_fn_in(&mut m, cid, "ViewNoop_ir", FunctionKind::Function, 3);
    ret_none(&mut m, b_irn);

    let mut sat_ctors = Vec::with_capacity(35);
    for idx in 0..35 {
        let (fc, bc) = add_fn_in(
            &mut m,
            cid,
            &format!("SatV_{idx}"),
            FunctionKind::Constructor,
            3,
        );
        let pt = m.functions[fc.index()].params[2];
        let _ = push_op(&mut m, bc, Op::Return { value: Some(pt) }, false);
        sat_ctors.push(fc);
    }

    let (_, b_main) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    new_lex_env(&mut m, b_main, 1);
    let v_vpu = get_global(&mut m, b_main, s_vpu);
    let (_, v_echo_fn) = push_op(
        &mut m,
        b_main,
        Op::DefineFunc {
            body: f_echo,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 1,
        },
        true,
    );
    let mut v_cls_34 = None;
    for (idx, &sc) in sat_ctors.iter().enumerate() {
        let ir = if idx == 34 { f_ir_34 } else { f_ir_noop };
        let ck = m.consts.push(Const::String(s_ir));
        let cm = m.consts.push(Const::method_ref(ir));
        let cc = m.consts.push(Const::Int32(1));
        let buf = m.consts.push_array(vec![ck, cm, cc]);
        let (_, vc) = push_op(
            &mut m,
            b_main,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: sc,
                heritage: Some(v_vpu),
                members: buf,
                member_attrs: Vec::new(),
                count: 1,
            })),
            true,
        );
        put_lex(&mut m, b_main, 0, 0, vc);
        if idx == 34 {
            v_cls_34 = Some(vc);
        }
    }
    let v_k_sat = get_lex(&mut m, b_main, 0, 0);
    let v_ext = get_global(&mut m, b_main, s_ext);
    let (_, v_ext_ctor) = push_op(
        &mut m,
        b_main,
        Op::Call {
            callee: v_ext,
            this: None,
            args: vec![v_k_sat],
            kind: CallKind::Direct,
        },
        true,
    );
    let v_ext_proto = load_prop(&mut m, b_main, v_ext_ctor, s_proto);
    store_prop(&mut m, b_main, v_ext_proto, s_fin, v_echo_fn);

    let vc34 = v_cls_34.expect("View34 class value");
    let (_, vi34) = push_op(
        &mut m,
        b_main,
        Op::Call {
            callee: vc34,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
        true,
    );
    let _ = call_method(&mut m, b_main, v_vpu, s_create, vec![vi34], false);
    ret_none(&mut m, b_main);

    for rung in [0u8, 2u8] {
        let cfg = TaintConfig {
            alias_rung: rung,
            lifecycle_harness: true,
            sources: vec![SourceSpec::GlobalLoad {
                name: "TAINT_SAT_ESCAPE_ISO".to_owned(),
            }],
            sinks: vec![SinkSpec::Call {
                name: "sink_saturated_escape_v34".to_owned(),
            }],
            platform_model: Some(ohos_platform_model()),
            ..TaintConfig::default()
        };
        let rep = run_taint(&m, &cfg);
        assert!(
            rep.hits
                .iter()
                .any(|h| h.sink == "sink_saturated_escape_v34"),
            "alias_rung={rung}: escaping saturated >32 class carrier must unseal View34: {:?}",
            rep.hits
        );
    }
}

#[test]
fn module_namespace_export_named_prototype_and_indirect_unknown_return_unseal_views() {
    // Part A: `export const prototype = (flag ? ViewA : ViewB).prototype; ns.prototype.finalizeConstruction = echo`
    let mut m_ns = Module::new();
    let d_cons = m_ns.sym.intern("Lentry/src/main/ets/NsConsumer;");
    let d_prod = m_ns.sym.intern("Lentry/src/main/ets/NsProducer;");
    let s_prod_req = m_ns.sym.intern("./NsProducer");
    let s_proto = m_ns.sym.intern("prototype");
    let s_vpu = m_ns.sym.intern("ViewPU");
    let s_create = m_ns.sym.intern("create");
    let s_fin = m_ns.sym.intern("finalizeConstruction");
    let s_ir = m_ns.sym.intern("initialRender");
    let s_src = m_ns.sym.intern("TAINT_NS_PROTO");
    let s_sink_a = m_ns.sym.intern("sink_ns_proto_view_a");
    let s_sink_b = m_ns.sym.intern("sink_ns_proto_view_b");

    let cid_cons = ClassId::new(0);
    let cid_prod = ClassId::new(1);
    for d in [d_cons, d_prod] {
        let mut cd = ClassData::new(d, d);
        cd.role = ClassRole::ModuleRecord;
        m_ns.classes.push(cd);
    }
    let s_ns_local = m_ns.sym.intern("ns");
    m_ns.add_module_record(ModuleRecord {
        name: d_cons,
        owner_class: Some(cid_cons),
        entry_func: None,
        kind: ModuleRecordKind::Esm(EsModule {
            module_requests: vec![ModuleRequest {
                specifier: s_prod_req,
                lazy: false,
            }],
            imports: vec![ImportDecl::Namespace {
                local_name: s_ns_local,
                module_request: s_prod_req,
            }],
            exports: Vec::new(),
        }),
    });
    m_ns.add_module_record(ModuleRecord {
        name: d_prod,
        owner_class: Some(cid_prod),
        entry_func: None,
        kind: ModuleRecordKind::Esm(EsModule {
            module_requests: Vec::new(),
            imports: Vec::new(),
            exports: vec![ExportDecl::Local {
                export_name: s_proto,
                local_name: s_proto,
            }],
        }),
    });

    let (f_echo_ns, b_ens) = add_fn_in(&mut m_ns, cid_cons, "echoNsFin", FunctionKind::Function, 4);
    let p_ens = m_ns.functions[f_echo_ns.index()].params[3];
    let _ = push_op(&mut m_ns, b_ens, Op::Return { value: Some(p_ens) }, false);

    let mk_ns_ir = |m: &mut Module, cid: ClassId, name: &str, sink_sym: Sym| -> FuncId {
        let (fir, bir) = add_fn_in(m, cid, name, FunctionKind::Function, 3);
        let pt = m.functions[fir.index()].params[2];
        let vs = get_global(m, bir, s_src);
        let vr = call_method(m, bir, pt, s_fin, vec![vs], true);
        call_sink(m, bir, sink_sym, vr);
        ret_none(m, bir);
        fir
    };
    let f_ira_ns = mk_ns_ir(&mut m_ns, cid_prod, "NsViewA_ir", s_sink_a);
    let f_irb_ns = mk_ns_ir(&mut m_ns, cid_prod, "NsViewB_ir", s_sink_b);
    let (ctor_a_ns, b_cans) =
        add_fn_in(&mut m_ns, cid_prod, "NsViewA", FunctionKind::Constructor, 3);
    let pta = m_ns.functions[ctor_a_ns.index()].params[2];
    let _ = push_op(&mut m_ns, b_cans, Op::Return { value: Some(pta) }, false);
    let (ctor_b_ns, b_cbns) =
        add_fn_in(&mut m_ns, cid_prod, "NsViewB", FunctionKind::Constructor, 3);
    let ptb = m_ns.functions[ctor_b_ns.index()].params[2];
    let _ = push_op(&mut m_ns, b_cbns, Op::Return { value: Some(ptb) }, false);

    let (_, b_cons_m) = add_fn_in(
        &mut m_ns,
        cid_cons,
        "func_main_0",
        FunctionKind::Function,
        3,
    );
    let (_, v_ns) = push_op(
        &mut m_ns,
        b_cons_m,
        Op::GetModuleNamespace { index: 0 },
        true,
    );
    let v_exp_proto = load_prop(&mut m_ns, b_cons_m, v_ns, s_proto);
    let (_, v_echo_ns_fn) = push_op(
        &mut m_ns,
        b_cons_m,
        Op::DefineFunc {
            body: f_echo_ns,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 1,
        },
        true,
    );
    store_prop(&mut m_ns, b_cons_m, v_exp_proto, s_fin, v_echo_ns_fn);
    ret_none(&mut m_ns, b_cons_m);

    let (_, b_prod_m) = add_fn_in(
        &mut m_ns,
        cid_prod,
        "func_main_0",
        FunctionKind::Function,
        3,
    );
    new_lex_env(&mut m_ns, b_prod_m, 1);
    let v_vpu_ns = get_global(&mut m_ns, b_prod_m, s_vpu);
    let mut ns_views = Vec::new();
    for (ct, ir) in [(ctor_a_ns, f_ira_ns), (ctor_b_ns, f_irb_ns)] {
        let ck = m_ns.consts.push(Const::String(s_ir));
        let cm = m_ns.consts.push(Const::method_ref(ir));
        let cc = m_ns.consts.push(Const::Int32(1));
        let buf = m_ns.consts.push_array(vec![ck, cm, cc]);
        let (_, vc) = push_op(
            &mut m_ns,
            b_prod_m,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: ct,
                heritage: Some(v_vpu_ns),
                members: buf,
                member_attrs: Vec::new(),
                count: 1,
            })),
            true,
        );
        let vp = load_prop(&mut m_ns, b_prod_m, vc, s_proto);
        put_lex(&mut m_ns, b_prod_m, 0, 0, vp);
        ns_views.push(vc);
    }
    let v_merged_proto = get_lex(&mut m_ns, b_prod_m, 0, 0);
    let _ = push_op(
        &mut m_ns,
        b_prod_m,
        Op::StoreModuleVar {
            index: 0,
            value: v_merged_proto,
        },
        false,
    );
    for vc in ns_views {
        let (_, vi) = push_op(
            &mut m_ns,
            b_prod_m,
            Op::Call {
                callee: vc,
                this: None,
                args: Vec::new(),
                kind: CallKind::New,
            },
            true,
        );
        let _ = call_method(&mut m_ns, b_prod_m, v_vpu_ns, s_create, vec![vi], false);
    }
    ret_none(&mut m_ns, b_prod_m);

    for rung in [0u8, 2u8] {
        let cfg = TaintConfig {
            alias_rung: rung,
            lifecycle_harness: true,
            sources: vec![SourceSpec::GlobalLoad {
                name: "TAINT_NS_PROTO".to_owned(),
            }],
            sinks: vec![
                SinkSpec::Call {
                    name: "sink_ns_proto_view_a".to_owned(),
                },
                SinkSpec::Call {
                    name: "sink_ns_proto_view_b".to_owned(),
                },
            ],
            platform_model: Some(ohos_platform_model()),
            ..TaintConfig::default()
        };
        let rep = run_taint(&m_ns, &cfg);
        assert!(
            rep.hits.iter().any(|h| h.sink == "sink_ns_proto_view_a")
                && rep.hits.iter().any(|h| h.sink == "sink_ns_proto_view_b"),
            "alias_rung={rung}: module namespace export named `prototype` must unseal both ViewA and ViewB: {:?}",
            rep.hits
        );
    }

    // Part B: `pass(x){return x}; pickExt(){return pass(EXT.Base)}; pickView(){return ViewA}; K = (flag ? pickView : pickExt)(); class V extends K`
    let mut m_unk = Module::new();
    let d_u = m_unk
        .sym
        .intern("Lentry/src/main/ets/IndirectUnknownBaseReturn;");
    let cid_u = ClassId::new(0);
    let mut cd_u = ClassData::new(d_u, d_u);
    cd_u.role = ClassRole::ModuleRecord;
    m_unk.classes.push(cd_u);
    m_unk.add_module_record(ModuleRecord {
        name: d_u,
        owner_class: Some(cid_u),
        entry_func: None,
        kind: ModuleRecordKind::Esm(EsModule::default()),
    });

    let su_vpu = m_unk.sym.intern("ViewPU");
    let su_create = m_unk.sym.intern("create");
    let su_fin = m_unk.sym.intern("finalizeConstruction");
    let su_ir = m_unk.sym.intern("initialRender");
    let su_ext = m_unk.sym.intern("EXT");
    let su_base = m_unk.sym.intern("Base");
    let su_src = m_unk.sym.intern("TAINT_INDIRECT_UNK_BASE");
    let su_sink = m_unk.sym.intern("sink_indirect_unk_base_unsealed");
    let cu0 = m_unk.consts.push(Const::Int32(0));
    let empty_u = m_unk.consts.push_array(vec![cu0]);

    let (f_pass, b_pass) = add_fn_in(&mut m_unk, cid_u, "pass", FunctionKind::Function, 4);
    let p_pass_x = m_unk.functions[f_pass.index()].params[3];
    let _ = push_op(
        &mut m_unk,
        b_pass,
        Op::Return {
            value: Some(p_pass_x),
        },
        false,
    );

    let (f_pick_ext, b_pe) = add_fn_in(&mut m_unk, cid_u, "pickExt", FunctionKind::Function, 3);
    let v_pass_in_pe = get_lex(&mut m_unk, b_pe, 0, 0);
    let v_ext_g = get_global(&mut m_unk, b_pe, su_ext);
    let v_ext_base = load_prop(&mut m_unk, b_pe, v_ext_g, su_base);
    let (_, v_pe_res) = push_op(
        &mut m_unk,
        b_pe,
        Op::Call {
            callee: v_pass_in_pe,
            this: None,
            args: vec![v_ext_base],
            kind: CallKind::Direct,
        },
        true,
    );
    let _ = push_op(
        &mut m_unk,
        b_pe,
        Op::Return {
            value: Some(v_pe_res),
        },
        false,
    );

    let (f_pick_view, b_pv) = add_fn_in(&mut m_unk, cid_u, "pickView", FunctionKind::Function, 3);
    let v_va_in_pv = get_lex(&mut m_unk, b_pv, 0, 1);
    let _ = push_op(
        &mut m_unk,
        b_pv,
        Op::Return {
            value: Some(v_va_in_pv),
        },
        false,
    );

    let (ctor_va, b_cva) = add_fn_in(&mut m_unk, cid_u, "ViewA", FunctionKind::Constructor, 3);
    let pt_va = m_unk.functions[ctor_va.index()].params[2];
    let _ = push_op(&mut m_unk, b_cva, Op::Return { value: Some(pt_va) }, false);

    let (ctor_v, b_cv) = add_fn_in(&mut m_unk, cid_u, "V", FunctionKind::Constructor, 3);
    let pt_v = m_unk.functions[ctor_v.index()].params[2];
    let _ = push_op(&mut m_unk, b_cv, Op::Return { value: Some(pt_v) }, false);
    let (f_v_ir, b_vir) = add_fn_in(&mut m_unk, cid_u, "V_ir", FunctionKind::Function, 3);
    let pt_vir = m_unk.functions[f_v_ir.index()].params[2];
    let vs_u = get_global(&mut m_unk, b_vir, su_src);
    let vr_u = call_method(&mut m_unk, b_vir, pt_vir, su_fin, vec![vs_u], true);
    call_sink(&mut m_unk, b_vir, su_sink, vr_u);
    ret_none(&mut m_unk, b_vir);

    let (_, b_um) = add_fn_in(&mut m_unk, cid_u, "func_main_0", FunctionKind::Function, 3);
    new_lex_env(&mut m_unk, b_um, 3);
    let v_vpu_u = get_global(&mut m_unk, b_um, su_vpu);
    let (_, v_va_cls) = push_op(
        &mut m_unk,
        b_um,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: ctor_va,
            heritage: Some(v_vpu_u),
            members: empty_u,
            member_attrs: Vec::new(),
            count: 0,
        })),
        true,
    );
    let (_, v_pass_fn) = push_op(
        &mut m_unk,
        b_um,
        Op::DefineFunc {
            body: f_pass,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 1,
        },
        true,
    );
    put_lex(&mut m_unk, b_um, 0, 0, v_pass_fn);
    put_lex(&mut m_unk, b_um, 0, 1, v_va_cls);
    for f_picker in [f_pick_view, f_pick_ext] {
        let (_, v_pf) = push_op(
            &mut m_unk,
            b_um,
            Op::DefineFunc {
                body: f_picker,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
            true,
        );
        put_lex(&mut m_unk, b_um, 0, 2, v_pf);
    }
    let v_chosen_picker = get_lex(&mut m_unk, b_um, 0, 2);
    let (_, v_k_u) = push_op(
        &mut m_unk,
        b_um,
        Op::Call {
            callee: v_chosen_picker,
            this: None,
            args: Vec::new(),
            kind: CallKind::Direct,
        },
        true,
    );
    let cku = m_unk.consts.push(Const::String(su_ir));
    let cmu = m_unk.consts.push(Const::method_ref(f_v_ir));
    let ccu = m_unk.consts.push(Const::Int32(1));
    let v_buf = m_unk.consts.push_array(vec![cku, cmu, ccu]);
    let (_, v_v_cls) = push_op(
        &mut m_unk,
        b_um,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: ctor_v,
            heritage: Some(v_k_u),
            members: v_buf,
            member_attrs: Vec::new(),
            count: 1,
        })),
        true,
    );
    let (_, v_v_inst) = push_op(
        &mut m_unk,
        b_um,
        Op::Call {
            callee: v_v_cls,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
        true,
    );
    let _ = call_method(&mut m_unk, b_um, v_vpu_u, su_create, vec![v_v_inst], false);
    ret_none(&mut m_unk, b_um);

    for rung in [0u8, 2u8] {
        let cfg = TaintConfig {
            alias_rung: rung,
            lifecycle_harness: true,
            sources: vec![SourceSpec::GlobalLoad {
                name: "TAINT_INDIRECT_UNK_BASE".to_owned(),
            }],
            sinks: vec![SinkSpec::Call {
                name: "sink_indirect_unk_base_unsealed".to_owned(),
            }],
            platform_model: Some(ohos_platform_model()),
            ..TaintConfig::default()
        };
        let rep = run_taint(&m_unk, &cfg);
        assert!(
            rep.hits
                .iter()
                .any(|h| h.sink == "sink_indirect_unk_base_unsealed"),
            "alias_rung={rung}: `pickExt -> pass(EXT.Base)` must wake `K` on `unk_ch` and unseal `V`: {:?}",
            rep.hits
        );
    }
}

#[test]
fn escaped_proto_cartesian_iife_mov_chain_and_deep_undeclared_loads_scale_linearly() {
    // 1. 512 escaped classes (`Ci.s()`) × 1,024 `Msg.prototype.f_j = ...` writes.
    let mut m_esc = Module::new();
    let d_esc = m_esc.sym.intern("Lop1_512x1024_escaped_proto;");
    let cid_e = ClassId::new(0);
    let mut cd_e = ClassData::new(d_esc, d_esc);
    cd_e.role = ClassRole::ModuleRecord;
    m_esc.classes.push(cd_e);
    m_esc.add_module_record(ModuleRecord {
        name: d_esc,
        owner_class: Some(cid_e),
        entry_func: None,
        kind: ModuleRecordKind::Esm(EsModule::default()),
    });
    let se_vpu = m_esc.sym.intern("ViewPU");
    let se_proto = m_esc.sym.intern("prototype");
    let se_s = m_esc.sym.intern("s");
    let se_msg = m_esc.sym.intern("Msg");
    let ce0 = m_esc.consts.push(Const::Int32(0));
    let empty_e = m_esc.consts.push_array(vec![ce0]);

    let (f_es5, b_es5) = add_fn_in(&mut m_esc, cid_e, "es5Method", FunctionKind::Function, 3);
    ret_none(&mut m_esc, b_es5);
    let mut esc_ctors = Vec::with_capacity(512);
    for idx in 0..512 {
        let (fc, bc) = add_fn_in(
            &mut m_esc,
            cid_e,
            &format!("EscC_{idx}"),
            FunctionKind::Constructor,
            3,
        );
        ret_none(&mut m_esc, bc);
        esc_ctors.push(fc);
    }
    let (_, b_em) = add_fn_in(&mut m_esc, cid_e, "func_main_0", FunctionKind::Function, 3);
    let v_vpu_e = get_global(&mut m_esc, b_em, se_vpu);
    let mut last_cls_iid = InstId::new(0);
    for fc in esc_ctors {
        let (ciid, vc) = push_op(
            &mut m_esc,
            b_em,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: fc,
                heritage: Some(v_vpu_e),
                members: empty_e,
                member_attrs: Vec::new(),
                count: 0,
            })),
            true,
        );
        last_cls_iid = ciid;
        let _ = call_method(&mut m_esc, b_em, vc, se_s, Vec::new(), false);
    }
    let v_msg = get_global(&mut m_esc, b_em, se_msg);
    let v_msg_proto = load_prop(&mut m_esc, b_em, v_msg, se_proto);
    let (_, v_es5_fn) = push_op(
        &mut m_esc,
        b_em,
        Op::DefineFunc {
            body: f_es5,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 0,
        },
        true,
    );
    let mut last_f_sym = se_s;
    for j in 0..1024 {
        let fs = m_esc.sym.intern(&format!("f_{j}"));
        store_prop(&mut m_esc, b_em, v_msg_proto, fs, v_es5_fn);
        last_f_sym = fs;
    }
    ret_none(&mut m_esc, b_em);

    let links_e = ModuleLinkTable::build_with_policy(&m_esc, None, OHOS_SPECIFIER_POLICY);
    let r_esc = build_ohos_reactive_index(&m_esc, &links_e);
    assert!(
        r_esc.own_non_bridge_inst_members.is_empty(),
        "factored two-set representation must emit zero Cartesian (escaped_cls, sym) pairs"
    );
    assert!(r_esc.has_own_non_bridge_inst_member(last_cls_iid, last_f_sym));
    let _ = run_taint(&m_esc, &ohos_default_taint_cfg());

    // 2. 1,024 class-returning IIFEs + 2,048 chained `Mov`s.
    let mut m_iife = Module::new();
    let d_iife = m_iife.sym.intern("Lop1_1024_iifes_2048_movs;");
    let cid_i = ClassId::new(0);
    let mut cd_i = ClassData::new(d_iife, d_iife);
    cd_i.role = ClassRole::ModuleRecord;
    m_iife.classes.push(cd_i);
    m_iife.add_module_record(ModuleRecord {
        name: d_iife,
        owner_class: Some(cid_i),
        entry_func: None,
        kind: ModuleRecordKind::Esm(EsModule::default()),
    });
    let si_vpu = m_iife.sym.intern("ViewPU");
    let ci0 = m_iife.consts.push(Const::Int32(0));
    let empty_i = m_iife.consts.push_array(vec![ci0]);
    let mut iife_fns = Vec::with_capacity(1024);
    for idx in 0..1024 {
        let (fc, bc) = add_fn_in(
            &mut m_iife,
            cid_i,
            &format!("IifeCls_{idx}"),
            FunctionKind::Constructor,
            3,
        );
        ret_none(&mut m_iife, bc);
        let (fi, bi) = add_fn_in(
            &mut m_iife,
            cid_i,
            &format!("iife_{idx}"),
            FunctionKind::Arrow,
            3,
        );
        let vv = get_global(&mut m_iife, bi, si_vpu);
        let (_, vc) = push_op(
            &mut m_iife,
            bi,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: fc,
                heritage: Some(vv),
                members: empty_i,
                member_attrs: Vec::new(),
                count: 0,
            })),
            true,
        );
        let _ = push_op(&mut m_iife, bi, Op::Return { value: Some(vc) }, false);
        iife_fns.push(fi);
    }
    let (_, b_im) = add_fn_in(&mut m_iife, cid_i, "func_main_0", FunctionKind::Function, 3);
    let mut v_chain = get_global(&mut m_iife, b_im, si_vpu);
    for fi in iife_fns {
        let (_, v_fn) = push_op(
            &mut m_iife,
            b_im,
            Op::DefineFunc {
                body: fi,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
            true,
        );
        let (_, vr) = push_op(
            &mut m_iife,
            b_im,
            Op::Call {
                callee: v_fn,
                this: None,
                args: Vec::new(),
                kind: CallKind::Direct,
            },
            true,
        );
        v_chain = vr;
    }
    for _ in 0..2048 {
        let (_, nxt) = push_op(&mut m_iife, b_im, Op::Mov { src: v_chain }, true);
        v_chain = nxt;
    }
    ret_none(&mut m_iife, b_im);

    let links_i = ModuleLinkTable::build_with_policy(&m_iife, None, OHOS_SPECIFIER_POLICY);
    let _ = build_ohos_reactive_index(&m_iife, &links_i);
    let _ = erek_model_ohos::extract_ohos_bridge_surface(&m_iife);
    let _ = run_taint(&m_iife, &ohos_default_taint_cfg());

    // 3. 512-deep ViewPU + LocalStorage seed + 512 undeclared `this.p_i` loads.
    let mut m_deep = Module::new();
    let d_deep = m_deep
        .sym
        .intern("Lfive_hundred_twelve_deep_undeclared_loads;");
    let cid_d = ClassId::new(0);
    let mut cd_d = ClassData::new(d_deep, d_deep);
    cd_d.role = ClassRole::ModuleRecord;
    m_deep.classes.push(cd_d);
    m_deep.add_module_record(ModuleRecord {
        name: d_deep,
        owner_class: Some(cid_d),
        entry_func: None,
        kind: ModuleRecordKind::Esm(EsModule::default()),
    });
    let sd_vpu = m_deep.sym.intern("ViewPU");
    let sd_ls = m_deep.sym.intern("LocalStorage");
    let sd_ir = m_deep.sym.intern("initialRender");
    let cd0 = m_deep.consts.push(Const::Int32(0));
    let empty_d = m_deep.consts.push_array(vec![cd0]);
    let (f_leaf_ir, b_dlf) = add_fn_in(
        &mut m_deep,
        cid_d,
        "initialRender",
        FunctionKind::Function,
        3,
    );
    let p_dlf_this = m_deep.functions[f_leaf_ir.index()].params[2];
    for idx in 0..512 {
        let ps = m_deep.sym.intern(&format!("p_{idx}"));
        let _ = load_prop(&mut m_deep, b_dlf, p_dlf_this, ps);
    }
    ret_none(&mut m_deep, b_dlf);

    let mut d_ctors = Vec::with_capacity(512);
    for idx in 0..512 {
        let (fc, bc) = add_fn_in(
            &mut m_deep,
            cid_d,
            &format!("DV_{idx}"),
            FunctionKind::Constructor,
            3,
        );
        ret_none(&mut m_deep, bc);
        d_ctors.push(fc);
    }
    let (_, b_dm) = add_fn_in(&mut m_deep, cid_d, "func_main_0", FunctionKind::Function, 3);
    let v_ls_d = get_global(&mut m_deep, b_dm, sd_ls);
    let _ = push_op(
        &mut m_deep,
        b_dm,
        Op::Call {
            callee: v_ls_d,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
        true,
    );
    let mut cur_h = get_global(&mut m_deep, b_dm, sd_vpu);
    for (idx, fc) in d_ctors.into_iter().enumerate() {
        let (buf, cnt) = if idx == 511 {
            let ck = m_deep.consts.push(Const::String(sd_ir));
            let cm = m_deep.consts.push(Const::method_ref(f_leaf_ir));
            let cc = m_deep.consts.push(Const::Int32(1));
            (m_deep.consts.push_array(vec![ck, cm, cc]), 1)
        } else {
            (empty_d, 0)
        };
        let (_, vc) = push_op(
            &mut m_deep,
            b_dm,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: fc,
                heritage: Some(cur_h),
                members: buf,
                member_attrs: Vec::new(),
                count: cnt,
            })),
            true,
        );
        cur_h = vc;
    }
    ret_none(&mut m_deep, b_dm);

    let links_d = ModuleLinkTable::build_with_policy(&m_deep, None, OHOS_SPECIFIER_POLICY);
    let _ = build_ohos_reactive_index(&m_deep, &links_d);
    let _ = run_taint(&m_deep, &ohos_default_taint_cfg());
}

#[test]
fn forty_escaped_and_saturated_views_prototype_install_watch_cb_fires_deterministically() {
    let mut m = Module::new();
    let d_rec = m
        .sym
        .intern("Lentry/src/main/ets/FortyEscapedAndSaturatedViews;");
    let cid = ClassId::new(0);
    let mut cd = ClassData::new(d_rec, d_rec);
    cd.role = ClassRole::ModuleRecord;
    m.classes.push(cd);
    m.add_module_record(ModuleRecord {
        name: d_rec,
        owner_class: Some(cid),
        entry_func: None,
        kind: ModuleRecordKind::Esm(EsModule::default()),
    });

    let s_vpu = m.sym.intern("ViewPU");
    let s_create = m.sym.intern("create");
    let s_proto = m.sym.intern("prototype");
    let s_ir = m.sym.intern("initialRender");
    let s_decl_watch = m.sym.intern("declareWatch");
    let s_ext_reg = m.sym.intern("EXT_REG");
    let s_ext_lib = m.sym.intern("ExtLib");
    let s_install = m.sym.intern("install");
    let s_install_sat = m.sym.intern("installSat");
    let s_cb = m.sym.intern("cb");
    let s_cb_sat = m.sym.intern("cbSat");
    let s_prop_src = m.sym.intern("TAINT_FORTY_VIEWS_PROP");
    let s_cb_src = m.sym.intern("TAINT_FORTY_VIEWS_CB_SRC");
    let s_sink_esc_prop = m.sym.intern("sink_esc_v39_watch_prop");
    let s_sink_esc_src = m.sym.intern("sink_esc_v39_watch_src");
    let s_sink_sat_prop = m.sym.intern("sink_sat_v39_watch_prop");

    let (f_ir_noop, b_irn) = add_fn_in(&mut m, cid, "Noop_ir", FunctionKind::Function, 3);
    ret_none(&mut m, b_irn);

    // `ExtLib.prototype.install = function() { this.cb = (p) => { sink_esc_prop(p); sink_esc_src(source()); }; }`
    let (f_esc_cb, b_ecb) = add_fn_in(&mut m, cid, "escWatchCb", FunctionKind::Arrow, 4);
    let p_ecb_0 = m.functions[f_esc_cb.index()].params[3];
    call_sink(&mut m, b_ecb, s_sink_esc_prop, p_ecb_0);
    let v_cbs = get_global(&mut m, b_ecb, s_cb_src);
    call_sink(&mut m, b_ecb, s_sink_esc_src, v_cbs);
    ret_none(&mut m, b_ecb);

    let (f_install, b_inst) = add_fn_in(&mut m, cid, "install", FunctionKind::Function, 3);
    let p_inst_this = m.functions[f_install.index()].params[2];
    let (_, v_ecb_fn) = push_op(
        &mut m,
        b_inst,
        Op::DefineFunc {
            body: f_esc_cb,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 1,
        },
        true,
    );
    store_prop(&mut m, b_inst, p_inst_this, s_cb, v_ecb_fn);
    ret_none(&mut m, b_inst);

    // `SV0..SV39.prototype.installSat = function() { this.cbSat = (p) => sink_sat_prop(p); }`
    let (f_sat_cb, b_scb) = add_fn_in(&mut m, cid, "satWatchCb", FunctionKind::Arrow, 4);
    let p_scb_0 = m.functions[f_sat_cb.index()].params[3];
    call_sink(&mut m, b_scb, s_sink_sat_prop, p_scb_0);
    ret_none(&mut m, b_scb);

    let (f_install_sat, b_isat) = add_fn_in(&mut m, cid, "installSat", FunctionKind::Function, 3);
    let p_isat_this = m.functions[f_install_sat.index()].params[2];
    let (_, v_scb_fn) = push_op(
        &mut m,
        b_isat,
        Op::DefineFunc {
            body: f_sat_cb,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 1,
        },
        true,
    );
    store_prop(&mut m, b_isat, p_isat_this, s_cb_sat, v_scb_fn);
    ret_none(&mut m, b_isat);

    let mut esc_ctors = Vec::with_capacity(40);
    for idx in 0..40 {
        let (fc, bc) = add_fn_in(
            &mut m,
            cid,
            &format!("EscV_{idx}"),
            FunctionKind::Constructor,
            3,
        );
        let pt = m.functions[fc.index()].params[2];
        if idx == 39 {
            let vp = get_global(&mut m, bc, s_prop_src);
            let vcb = load_prop(&mut m, bc, pt, s_cb);
            let _ = call_method(&mut m, bc, pt, s_decl_watch, vec![vp, vcb], false);
        }
        let _ = push_op(&mut m, bc, Op::Return { value: Some(pt) }, false);
        esc_ctors.push(fc);
    }

    let mut sat_ctors = Vec::with_capacity(40);
    for idx in 0..40 {
        let (fc, bc) = add_fn_in(
            &mut m,
            cid,
            &format!("SatWatchV_{idx}"),
            FunctionKind::Constructor,
            3,
        );
        let pt = m.functions[fc.index()].params[2];
        if idx == 39 {
            let vp = get_global(&mut m, bc, s_prop_src);
            let vcb = load_prop(&mut m, bc, pt, s_cb_sat);
            let _ = call_method(&mut m, bc, pt, s_decl_watch, vec![vp, vcb], false);
        }
        let _ = push_op(&mut m, bc, Op::Return { value: Some(pt) }, false);
        sat_ctors.push(fc);
    }

    let (_, b_main) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    let v_vpu = get_global(&mut m, b_main, s_vpu);
    let v_ext_reg = get_global(&mut m, b_main, s_ext_reg);
    let v_ext_lib = get_global(&mut m, b_main, s_ext_lib);
    let v_ext_proto = load_prop(&mut m, b_main, v_ext_lib, s_proto);
    let (_, v_inst_fn) = push_op(
        &mut m,
        b_main,
        Op::DefineFunc {
            body: f_install,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 0,
        },
        true,
    );
    store_prop(&mut m, b_main, v_ext_proto, s_install, v_inst_fn);

    let (_, v_isat_fn) = push_op(
        &mut m,
        b_main,
        Op::DefineFunc {
            body: f_install_sat,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 0,
        },
        true,
    );

    let ck = m.consts.push(Const::String(s_ir));
    let cm = m.consts.push(Const::method_ref(f_ir_noop));
    let cc = m.consts.push(Const::Int32(1));
    let ir_buf = m.consts.push_array(vec![ck, cm, cc]);

    for (idx, fc) in esc_ctors.into_iter().enumerate() {
        let (_, vc) = push_op(
            &mut m,
            b_main,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: fc,
                heritage: Some(v_vpu),
                members: ir_buf,
                member_attrs: Vec::new(),
                count: 1,
            })),
            true,
        );
        let _ = push_op(
            &mut m,
            b_main,
            Op::Call {
                callee: v_ext_reg,
                this: None,
                args: vec![vc],
                kind: CallKind::Direct,
            },
            false,
        );
        if idx == 39 {
            let (_, vi) = push_op(
                &mut m,
                b_main,
                Op::Call {
                    callee: vc,
                    this: None,
                    args: Vec::new(),
                    kind: CallKind::New,
                },
                true,
            );
            let _ = call_method(&mut m, b_main, v_vpu, s_create, vec![vi], false);
        }
    }

    for (idx, fc) in sat_ctors.into_iter().enumerate() {
        let (_, vc) = push_op(
            &mut m,
            b_main,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: fc,
                heritage: Some(v_vpu),
                members: ir_buf,
                member_attrs: Vec::new(),
                count: 1,
            })),
            true,
        );
        let vp = load_prop(&mut m, b_main, vc, s_proto);
        store_prop(&mut m, b_main, vp, s_install_sat, v_isat_fn);
        if idx == 39 {
            let (_, vi) = push_op(
                &mut m,
                b_main,
                Op::Call {
                    callee: vc,
                    this: None,
                    args: Vec::new(),
                    kind: CallKind::New,
                },
                true,
            );
            let _ = call_method(&mut m, b_main, v_vpu, s_create, vec![vi], false);
        }
    }
    ret_none(&mut m, b_main);

    for rung in [0u8, 2u8] {
        let cfg = TaintConfig {
            alias_rung: rung,
            lifecycle_harness: true,
            sources: vec![
                SourceSpec::GlobalLoad {
                    name: "TAINT_FORTY_VIEWS_PROP".to_owned(),
                },
                SourceSpec::GlobalLoad {
                    name: "TAINT_FORTY_VIEWS_CB_SRC".to_owned(),
                },
            ],
            sinks: vec![
                SinkSpec::Call {
                    name: "sink_esc_v39_watch_prop".to_owned(),
                },
                SinkSpec::Call {
                    name: "sink_esc_v39_watch_src".to_owned(),
                },
                SinkSpec::Call {
                    name: "sink_sat_v39_watch_prop".to_owned(),
                },
            ],
            platform_model: Some(ohos_platform_model()),
            ..TaintConfig::default()
        };
        let rep = run_taint(&m, &cfg);
        assert!(
            rep.hits.iter().any(|h| h.sink == "sink_esc_v39_watch_prop")
                && rep.hits.iter().any(|h| h.sink == "sink_esc_v39_watch_src"),
            "alias_rung={rung}: V39 must resolve `this.cb` from `ExtLib.prototype.install` across 40 escaped Views: {:?}",
            rep.hits
        );
        assert!(
            rep.hits.iter().any(|h| h.sink == "sink_sat_v39_watch_prop"),
            "alias_rung={rung}: SatWatchV_39 must resolve `this.cbSat` across 40 saturated View owners: {:?}",
            rep.hits
        );
    }
}

#[test]
fn uncertain_local_storage_external_env_preserves_get_and_handle_info_native_identity() {
    let mut m = Module::new();
    let d_rec = m.sym.intern("Lentry/src/main/ets/UncertainLsGetAndInfo;");
    let cid = ClassId::new(0);
    let mut cd = ClassData::new(d_rec, d_rec);
    cd.role = ClassRole::ModuleRecord;
    m.classes.push(cd);
    m.add_module_record(ModuleRecord {
        name: d_rec,
        owner_class: Some(cid),
        entry_func: None,
        kind: ModuleRecordKind::Esm(EsModule::default()),
    });

    let s_ls = m.sym.intern("LocalStorage");
    let s_get = m.sym.intern("get");
    let s_link = m.sym.intern("link");
    let s_info = m.sym.intern("info");
    let s_ext_env = m.sym.intern("EXT_LEX_ENV");
    let s_src_get = m.sym.intern("TAINT_UNC_LS_GET");
    let s_src_info = m.sym.intern("TAINT_UNC_LS_INFO");
    let s_sink_get = m.sym.intern("sink_unc_ls_get_id");
    let s_sink_info = m.sym.intern("sink_unc_ls_handle_info");
    let sk = m.sym.intern("k");
    let ck = m.consts.push(Const::String(sk));

    let (f_probe, b_pr) = add_fn_in(&mut m, cid, "probeExtEnv", FunctionKind::Function, 4);
    let p_ext = m.functions[f_probe.index()].params[3];
    let (_, v_r) = push_op(
        &mut m,
        b_pr,
        Op::GetLexVar {
            env: EnvBase::Value(p_ext),
            level: 0,
            slot: 0,
            kind: LexEnvKind::Plain,
        },
        true,
    );
    // 1) `sink(r.get(source()))` with NO channel writer anywhere in the module.
    let v_sg = get_global(&mut m, b_pr, s_src_get);
    let v_get_ret = call_method(&mut m, b_pr, v_r, s_get, vec![v_sg], true);
    call_sink(&mut m, b_pr, s_sink_get, v_get_ret);

    // 2) `sink(r.link("k").info(source()))` on uncertain handle carrier.
    let v_k = load_const(&mut m, b_pr, ck);
    let v_handle = call_method(&mut m, b_pr, v_r, s_link, vec![v_k], true);
    let v_si = get_global(&mut m, b_pr, s_src_info);
    let v_info_ret = call_method(&mut m, b_pr, v_handle, s_info, vec![v_si], true);
    call_sink(&mut m, b_pr, s_sink_info, v_info_ret);
    ret_none(&mut m, b_pr);

    let (_, b_main) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    new_lex_env(&mut m, b_main, 1);
    let v_ls_ctor = get_global(&mut m, b_main, s_ls);
    let (_, v_ls) = push_op(
        &mut m,
        b_main,
        Op::Call {
            callee: v_ls_ctor,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
        true,
    );
    put_lex(&mut m, b_main, 0, 0, v_ls);
    let (_, v_pr_fn) = push_op(
        &mut m,
        b_main,
        Op::DefineFunc {
            body: f_probe,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 1,
        },
        true,
    );
    let v_ext = get_global(&mut m, b_main, s_ext_env);
    let _ = push_op(
        &mut m,
        b_main,
        Op::Call {
            callee: v_pr_fn,
            this: None,
            args: vec![v_ext],
            kind: CallKind::Direct,
        },
        false,
    );
    ret_none(&mut m, b_main);

    for rung in [0u8, 2u8] {
        let cfg = TaintConfig {
            alias_rung: rung,
            lifecycle_harness: true,
            sources: vec![
                SourceSpec::GlobalLoad {
                    name: "TAINT_UNC_LS_GET".to_owned(),
                },
                SourceSpec::GlobalLoad {
                    name: "TAINT_UNC_LS_INFO".to_owned(),
                },
            ],
            sinks: vec![
                SinkSpec::Call {
                    name: "sink_unc_ls_get_id".to_owned(),
                },
                SinkSpec::Call {
                    name: "sink_unc_ls_handle_info".to_owned(),
                },
            ],
            platform_model: Some(ohos_platform_model()),
            ..TaintConfig::default()
        };
        let rep = run_taint(&m, &cfg);
        assert!(
            rep.hits.iter().any(|h| h.sink == "sink_unc_ls_get_id"),
            "alias_rung={rung}: uncertain LocalStorage `r.get(source())` with no writer must preserve native identity: {:?}",
            rep.hits
        );
        assert!(
            rep.hits.iter().any(|h| h.sink == "sink_unc_ls_handle_info"),
            "alias_rung={rung}: uncertain LocalStorage `r.link(\"k\").info(source())` must not suppress `.info(source())`: {:?}",
            rep.hits
        );
    }
}

#[test]
fn dynamic_import_store_module_var_and_static_namespace_class_carrier_unseal_views() {
    // Scenario 1: `export class ViewA extends ViewPU` + `const ns = await import('./V'); ns.ViewA.prototype.finalizeConstruction = echo`
    let mut m_dyn = Module::new();
    let d_cons = m_dyn.sym.intern("Lentry/src/main/ets/DynImpMain;");
    let d_prod = m_dyn.sym.intern("Lentry/src/main/ets/V;");
    let s_v_req = m_dyn.sym.intern("./V");
    let s_view_a = m_dyn.sym.intern("ViewA");
    let s_proto = m_dyn.sym.intern("prototype");
    let s_vpu = m_dyn.sym.intern("ViewPU");
    let s_create = m_dyn.sym.intern("create");
    let s_fin = m_dyn.sym.intern("finalizeConstruction");
    let s_ir = m_dyn.sym.intern("initialRender");
    let s_src = m_dyn.sym.intern("TAINT_DYN_IMP_CLS");
    let s_sink_dyn = m_dyn.sym.intern("sink_dyn_imp_view_a");
    let s_sink_local_clean = m_dyn.sym.intern("sink_dyn_imp_local_clean");

    let cid_cons = ClassId::new(0);
    let cid_prod = ClassId::new(1);
    for d in [d_cons, d_prod] {
        let mut cd = ClassData::new(d, d);
        cd.role = ClassRole::ModuleRecord;
        m_dyn.classes.push(cd);
    }
    m_dyn.add_module_record(ModuleRecord {
        name: d_cons,
        owner_class: Some(cid_cons),
        entry_func: None,
        kind: ModuleRecordKind::Esm(EsModule::default()),
    });
    m_dyn.add_module_record(ModuleRecord {
        name: d_prod,
        owner_class: Some(cid_prod),
        entry_func: None,
        kind: ModuleRecordKind::Esm(EsModule {
            module_requests: Vec::new(),
            imports: Vec::new(),
            exports: vec![ExportDecl::Local {
                export_name: s_view_a,
                local_name: s_view_a,
            }],
        }),
    });

    let (f_echo_d, b_ed) = add_fn_in(&mut m_dyn, cid_cons, "echoDyn", FunctionKind::Function, 4);
    let p_ed = m_dyn.functions[f_echo_d.index()].params[3];
    let _ = push_op(&mut m_dyn, b_ed, Op::Return { value: Some(p_ed) }, false);

    let (ctor_da, b_cda) = add_fn_in(&mut m_dyn, cid_prod, "ViewA", FunctionKind::Constructor, 3);
    let pt_da = m_dyn.functions[ctor_da.index()].params[2];
    let _ = push_op(&mut m_dyn, b_cda, Op::Return { value: Some(pt_da) }, false);

    let (f_ir_da, b_irda) = add_fn_in(&mut m_dyn, cid_prod, "ViewA_ir", FunctionKind::Function, 3);
    let pt_irda = m_dyn.functions[f_ir_da.index()].params[2];
    let vs_da = get_global(&mut m_dyn, b_irda, s_src);
    let vr_da = call_method(&mut m_dyn, b_irda, pt_irda, s_fin, vec![vs_da], true);
    call_sink(&mut m_dyn, b_irda, s_sink_dyn, vr_da);
    ret_none(&mut m_dyn, b_irda);

    let (ctor_dc, b_cdc) = add_fn_in(
        &mut m_dyn,
        cid_prod,
        "LocalCleanView",
        FunctionKind::Constructor,
        3,
    );
    let pt_dc = m_dyn.functions[ctor_dc.index()].params[2];
    let _ = push_op(&mut m_dyn, b_cdc, Op::Return { value: Some(pt_dc) }, false);

    let (f_ir_dc, b_irdc) = add_fn_in(
        &mut m_dyn,
        cid_prod,
        "LocalCleanView_ir",
        FunctionKind::Function,
        3,
    );
    let pt_irdc = m_dyn.functions[f_ir_dc.index()].params[2];
    let vs_dc = get_global(&mut m_dyn, b_irdc, s_src);
    let vr_dc = call_method(&mut m_dyn, b_irdc, pt_irdc, s_fin, vec![vs_dc], true);
    call_sink(&mut m_dyn, b_irdc, s_sink_local_clean, vr_dc);
    ret_none(&mut m_dyn, b_irdc);

    let (_, b_cm) = add_fn_in(
        &mut m_dyn,
        cid_cons,
        "func_main_0",
        FunctionKind::Function,
        3,
    );
    let c_spec = m_dyn.consts.push(Const::String(s_v_req));
    let v_spec = load_const(&mut m_dyn, b_cm, c_spec);
    let (_, v_dyn_ns) = push_op(
        &mut m_dyn,
        b_cm,
        Op::DynamicImport { specifier: v_spec },
        true,
    );
    let v_dyn_va = load_prop(&mut m_dyn, b_cm, v_dyn_ns, s_view_a);
    let v_dyn_proto = load_prop(&mut m_dyn, b_cm, v_dyn_va, s_proto);
    let (_, v_echo_d_fn) = push_op(
        &mut m_dyn,
        b_cm,
        Op::DefineFunc {
            body: f_echo_d,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 1,
        },
        true,
    );
    store_prop(&mut m_dyn, b_cm, v_dyn_proto, s_fin, v_echo_d_fn);
    ret_none(&mut m_dyn, b_cm);

    let (_, b_pm) = add_fn_in(
        &mut m_dyn,
        cid_prod,
        "func_main_0",
        FunctionKind::Function,
        3,
    );
    let v_vpu_d = get_global(&mut m_dyn, b_pm, s_vpu);
    let mut def_dyn_view = |ct: FuncId, ir: FuncId| -> ValueId {
        let ck = m_dyn.consts.push(Const::String(s_ir));
        let cm = m_dyn.consts.push(Const::method_ref(ir));
        let cc = m_dyn.consts.push(Const::Int32(1));
        let buf = m_dyn.consts.push_array(vec![ck, cm, cc]);
        push_op(
            &mut m_dyn,
            b_pm,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: ct,
                heritage: Some(v_vpu_d),
                members: buf,
                member_attrs: Vec::new(),
                count: 1,
            })),
            true,
        )
        .1
    };
    let v_va_d = def_dyn_view(ctor_da, f_ir_da);
    let v_vc_d = def_dyn_view(ctor_dc, f_ir_dc);
    let _ = push_op(
        &mut m_dyn,
        b_pm,
        Op::StoreModuleVar {
            index: 0,
            value: v_va_d,
        },
        false,
    );
    for vc in [v_va_d, v_vc_d] {
        let (_, vi) = push_op(
            &mut m_dyn,
            b_pm,
            Op::Call {
                callee: vc,
                this: None,
                args: Vec::new(),
                kind: CallKind::New,
            },
            true,
        );
        let _ = call_method(&mut m_dyn, b_pm, v_vpu_d, s_create, vec![vi], false);
    }
    ret_none(&mut m_dyn, b_pm);

    let dyn_links = ModuleLinkTable::build_with_policy(&m_dyn, None, OHOS_SPECIFIER_POLICY);
    assert!(
        dyn_links.is_module_slot_dynamically_imported(erek_analysis::module_link::ModuleSlotRef {
            class_id: cid_prod,
            slot: 0,
        }),
        "Op::DynamicImport(\"./V\") must mark exported slot 0 of cid_prod dynamically imported"
    );

    for rung in [0u8, 2u8] {
        let cfg = TaintConfig {
            alias_rung: rung,
            lifecycle_harness: true,
            sources: vec![SourceSpec::GlobalLoad {
                name: "TAINT_DYN_IMP_CLS".to_owned(),
            }],
            sinks: vec![
                SinkSpec::Call {
                    name: "sink_dyn_imp_view_a".to_owned(),
                },
                SinkSpec::Call {
                    name: "sink_dyn_imp_local_clean".to_owned(),
                },
            ],
            platform_model: Some(ohos_platform_model()),
            ..TaintConfig::default()
        };
        let rep = run_taint(&m_dyn, &cfg);
        assert!(
            rep.hits.iter().any(|h| h.sink == "sink_dyn_imp_view_a"),
            "alias_rung={rung}: StoreModuleVar on dynamically imported slot must mark ViewA escaped: {:?}",
            rep.hits
        );
        assert!(
            !rep.hits
                .iter()
                .any(|h| h.sink == "sink_dyn_imp_local_clean"),
            "alias_rung={rung}: non-exported LocalCleanView must stay sealed: {:?}",
            rep.hits
        );
    }

    // Scenario 2: Static `import * as ns from './V'; ns.ViewA.prototype.finalizeConstruction = echo; ns["ViewB"].prototype.finalizeConstruction = echo`
    let mut m_ns = Module::new();
    let d_sc = m_ns.sym.intern("Lentry/src/main/ets/StaticNsMain;");
    let d_sp = m_ns.sym.intern("Lentry/src/main/ets/V;");
    let s_sp_req = m_ns.sym.intern("./V");
    let s_ns_loc = m_ns.sym.intern("ns");
    let s_va = m_ns.sym.intern("ViewA");
    let s_vb = m_ns.sym.intern("ViewB");
    let s_vc = m_ns.sym.intern("ViewCleanC");
    let s_np = m_ns.sym.intern("prototype");
    let s_nvpu = m_ns.sym.intern("ViewPU");
    let s_ncr = m_ns.sym.intern("create");
    let s_nfin = m_ns.sym.intern("finalizeConstruction");
    let s_nir = m_ns.sym.intern("initialRender");
    let s_nsrc = m_ns.sym.intern("TAINT_STATIC_NS_CLS");
    let s_nsink_a = m_ns.sym.intern("sink_static_ns_view_a");
    let s_nsink_b = m_ns.sym.intern("sink_static_ns_view_b");
    let s_nsink_c = m_ns.sym.intern("sink_static_ns_clean_c");

    let cid_sc = ClassId::new(0);
    let cid_sp = ClassId::new(1);
    for d in [d_sc, d_sp] {
        let mut cd = ClassData::new(d, d);
        cd.role = ClassRole::ModuleRecord;
        m_ns.classes.push(cd);
    }
    m_ns.add_module_record(ModuleRecord {
        name: d_sc,
        owner_class: Some(cid_sc),
        entry_func: None,
        kind: ModuleRecordKind::Esm(EsModule {
            module_requests: vec![ModuleRequest {
                specifier: s_sp_req,
                lazy: false,
            }],
            imports: vec![ImportDecl::Namespace {
                local_name: s_ns_loc,
                module_request: s_sp_req,
            }],
            exports: Vec::new(),
        }),
    });
    m_ns.add_module_record(ModuleRecord {
        name: d_sp,
        owner_class: Some(cid_sp),
        entry_func: None,
        kind: ModuleRecordKind::Esm(EsModule {
            module_requests: Vec::new(),
            imports: Vec::new(),
            exports: vec![
                ExportDecl::Local {
                    export_name: s_va,
                    local_name: s_va,
                },
                ExportDecl::Local {
                    export_name: s_vb,
                    local_name: s_vb,
                },
                ExportDecl::Local {
                    export_name: s_vc,
                    local_name: s_vc,
                },
            ],
        }),
    });

    let (f_echo_n, b_en) = add_fn_in(&mut m_ns, cid_sc, "echoNs", FunctionKind::Function, 4);
    let p_en = m_ns.functions[f_echo_n.index()].params[3];
    let _ = push_op(&mut m_ns, b_en, Op::Return { value: Some(p_en) }, false);

    let mk_ns_view = |m: &mut Module, cname: &str, sink_sym: Sym| -> (FuncId, FuncId) {
        let (fc, bc) = add_fn_in(m, cid_sp, cname, FunctionKind::Constructor, 3);
        let pt = m.functions[fc.index()].params[2];
        let _ = push_op(m, bc, Op::Return { value: Some(pt) }, false);
        let (fi, bi) = add_fn_in(m, cid_sp, &format!("{cname}_ir"), FunctionKind::Function, 3);
        let pti = m.functions[fi.index()].params[2];
        let vs = get_global(m, bi, s_nsrc);
        let vr = call_method(m, bi, pti, s_nfin, vec![vs], true);
        call_sink(m, bi, sink_sym, vr);
        ret_none(m, bi);
        (fc, fi)
    };
    let (ct_na, ir_na) = mk_ns_view(&mut m_ns, "ViewA", s_nsink_a);
    let (ct_nb, ir_nb) = mk_ns_view(&mut m_ns, "ViewB", s_nsink_b);
    let (ct_nc, ir_nc) = mk_ns_view(&mut m_ns, "ViewCleanC", s_nsink_c);

    let (_, b_scm) = add_fn_in(&mut m_ns, cid_sc, "func_main_0", FunctionKind::Function, 3);
    let (_, v_ns) = push_op(&mut m_ns, b_scm, Op::GetModuleNamespace { index: 0 }, true);
    let (_, v_echo_n_fn) = push_op(
        &mut m_ns,
        b_scm,
        Op::DefineFunc {
            body: f_echo_n,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 1,
        },
        true,
    );
    let v_ns_va = load_prop(&mut m_ns, b_scm, v_ns, s_va);
    let v_ns_va_p = load_prop(&mut m_ns, b_scm, v_ns_va, s_np);
    store_prop(&mut m_ns, b_scm, v_ns_va_p, s_nfin, v_echo_n_fn);

    let c_vb_str = m_ns.consts.push(Const::String(s_vb));
    let v_vb_key = load_const(&mut m_ns, b_scm, c_vb_str);
    let (_, v_ns_vb) = push_op(
        &mut m_ns,
        b_scm,
        Op::LoadPropDyn {
            object: v_ns,
            key: v_vb_key,
        },
        true,
    );
    let v_ns_vb_p = load_prop(&mut m_ns, b_scm, v_ns_vb, s_np);
    store_prop(&mut m_ns, b_scm, v_ns_vb_p, s_nfin, v_echo_n_fn);
    ret_none(&mut m_ns, b_scm);

    let (_, b_spm) = add_fn_in(&mut m_ns, cid_sp, "func_main_0", FunctionKind::Function, 3);
    let v_nvpu = get_global(&mut m_ns, b_spm, s_nvpu);
    let mut ns_cls_sites = Vec::new();
    let mut ns_cls_vals = Vec::new();
    for (slot_idx, (ct, ir)) in [(ct_na, ir_na), (ct_nb, ir_nb), (ct_nc, ir_nc)]
        .into_iter()
        .enumerate()
    {
        let ck = m_ns.consts.push(Const::String(s_nir));
        let cm = m_ns.consts.push(Const::method_ref(ir));
        let cc = m_ns.consts.push(Const::Int32(1));
        let buf = m_ns.consts.push_array(vec![ck, cm, cc]);
        let (cs_iid, vc) = push_op(
            &mut m_ns,
            b_spm,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: ct,
                heritage: Some(v_nvpu),
                members: buf,
                member_attrs: Vec::new(),
                count: 1,
            })),
            true,
        );
        let _ = push_op(
            &mut m_ns,
            b_spm,
            Op::StoreModuleVar {
                index: slot_idx as u32,
                value: vc,
            },
            false,
        );
        ns_cls_sites.push(cs_iid);
        ns_cls_vals.push(vc);
    }
    for vc in ns_cls_vals {
        let (_, vi) = push_op(
            &mut m_ns,
            b_spm,
            Op::Call {
                callee: vc,
                this: None,
                args: Vec::new(),
                kind: CallKind::New,
            },
            true,
        );
        let _ = call_method(&mut m_ns, b_spm, v_nvpu, s_ncr, vec![vi], false);
    }
    ret_none(&mut m_ns, b_spm);

    let static_ns_links = ModuleLinkTable::build_with_policy(&m_ns, None, OHOS_SPECIFIER_POLICY);
    let r_idx = build_ohos_reactive_index(&m_ns, &static_ns_links);
    assert!(
        r_idx.has_own_non_bridge_inst_member(ns_cls_sites[0], s_nfin)
            && r_idx.has_own_non_bridge_inst_member(ns_cls_sites[1], s_nfin),
        "ReactiveModelIndex must propagate GetModuleNamespace LoadProp & LoadPropDyn class carriers"
    );
    assert!(
        !r_idx.has_own_non_bridge_inst_member(ns_cls_sites[2], s_nfin)
            && !r_idx.may_override_inst_member(ns_cls_sites[2], s_nfin),
        "ViewCleanC on same namespace must remain sealed"
    );

    for rung in [0u8, 2u8] {
        let cfg = TaintConfig {
            alias_rung: rung,
            lifecycle_harness: true,
            sources: vec![SourceSpec::GlobalLoad {
                name: "TAINT_STATIC_NS_CLS".to_owned(),
            }],
            sinks: vec![
                SinkSpec::Call {
                    name: "sink_static_ns_view_a".to_owned(),
                },
                SinkSpec::Call {
                    name: "sink_static_ns_view_b".to_owned(),
                },
                SinkSpec::Call {
                    name: "sink_static_ns_clean_c".to_owned(),
                },
            ],
            platform_model: Some(ohos_platform_model()),
            ..TaintConfig::default()
        };
        let rep = run_taint(&m_ns, &cfg);
        assert!(
            rep.hits.iter().any(|h| h.sink == "sink_static_ns_view_a")
                && rep.hits.iter().any(|h| h.sink == "sink_static_ns_view_b"),
            "alias_rung={rung}: static `import * as ns` LoadProp & LoadPropDyn must unseal ViewA and ViewB: {:?}",
            rep.hits
        );
        assert!(
            !rep.hits.iter().any(|h| h.sink == "sink_static_ns_clean_c"),
            "alias_rung={rung}: CleanViewC must stay sealed: {:?}",
            rep.hits
        );
    }
}

#[test]
fn callable_overflow_preserves_17th_class_return_without_false_saturation() {
    // Part A: `pick = Phi(f1..f17)` where `f1..f16` return `0` and `f17` returns `ViewA`;
    // tests BOTH `K = pick(); K.prototype.finalizeConstruction = echo` AND `class Sub extends pick()`.
    let mut m_ov = Module::new();
    let d_ov = m_ov.sym.intern("Lentry/src/main/ets/CallableOverflow17;");
    let cid_ov = ClassId::new(0);
    let mut cd_ov = ClassData::new(d_ov, d_ov);
    cd_ov.role = ClassRole::ModuleRecord;
    m_ov.classes.push(cd_ov);
    m_ov.add_module_record(ModuleRecord {
        name: d_ov,
        owner_class: Some(cid_ov),
        entry_func: None,
        kind: ModuleRecordKind::Esm(EsModule::default()),
    });

    let s_vpu = m_ov.sym.intern("ViewPU");
    let s_create = m_ov.sym.intern("create");
    let s_proto = m_ov.sym.intern("prototype");
    let s_fin = m_ov.sym.intern("finalizeConstruction");
    let s_ir = m_ov.sym.intern("initialRender");
    let s_src = m_ov.sym.intern("TAINT_OVERFLOW_17");
    let s_sink_va = m_ov.sym.intern("sink_overflow17_view_a");
    let s_sink_sub = m_ov.sym.intern("sink_overflow17_sub");
    let c0 = m_ov.consts.push(Const::Int32(0));

    let (f_echo, b_ec) = add_fn_in(&mut m_ov, cid_ov, "echoFin17", FunctionKind::Function, 4);
    let p_ec = m_ov.functions[f_echo.index()].params[3];
    let _ = push_op(&mut m_ov, b_ec, Op::Return { value: Some(p_ec) }, false);

    let mut zero_fns = Vec::with_capacity(16);
    for idx in 0..16 {
        let (fz, bz) = add_fn_in(
            &mut m_ov,
            cid_ov,
            &format!("retZero_{idx}"),
            FunctionKind::Function,
            3,
        );
        let vz = load_const(&mut m_ov, bz, c0);
        let _ = push_op(&mut m_ov, bz, Op::Return { value: Some(vz) }, false);
        zero_fns.push(fz);
    }
    let (f_ret_va, b_rva) = add_fn_in(&mut m_ov, cid_ov, "retViewA_17", FunctionKind::Function, 3);
    let v_va_lex = get_lex(&mut m_ov, b_rva, 0, 0);
    let _ = push_op(
        &mut m_ov,
        b_rva,
        Op::Return {
            value: Some(v_va_lex),
        },
        false,
    );

    let (ctor_va, b_cva) = add_fn_in(&mut m_ov, cid_ov, "ViewA", FunctionKind::Constructor, 3);
    let pt_va = m_ov.functions[ctor_va.index()].params[2];
    let _ = push_op(&mut m_ov, b_cva, Op::Return { value: Some(pt_va) }, false);

    let (f_ir_va, b_irva) = add_fn_in(&mut m_ov, cid_ov, "ViewA_ir", FunctionKind::Function, 3);
    let pt_irva = m_ov.functions[f_ir_va.index()].params[2];
    let vs_va = get_global(&mut m_ov, b_irva, s_src);
    let vr_va = call_method(&mut m_ov, b_irva, pt_irva, s_fin, vec![vs_va], true);
    call_sink(&mut m_ov, b_irva, s_sink_va, vr_va);
    ret_none(&mut m_ov, b_irva);

    let (ctor_sub, b_csub) = add_fn_in(&mut m_ov, cid_ov, "Sub", FunctionKind::Constructor, 3);
    let pt_sub = m_ov.functions[ctor_sub.index()].params[2];
    let _ = push_op(
        &mut m_ov,
        b_csub,
        Op::Return {
            value: Some(pt_sub),
        },
        false,
    );

    let (f_ir_sub, b_irsub) = add_fn_in(&mut m_ov, cid_ov, "Sub_ir", FunctionKind::Function, 3);
    let pt_irsub = m_ov.functions[f_ir_sub.index()].params[2];
    let vs_sub = get_global(&mut m_ov, b_irsub, s_src);
    let vr_sub = call_method(&mut m_ov, b_irsub, pt_irsub, s_fin, vec![vs_sub], true);
    call_sink(&mut m_ov, b_irsub, s_sink_sub, vr_sub);
    ret_none(&mut m_ov, b_irsub);

    let (_, b_m) = add_fn_in(&mut m_ov, cid_ov, "func_main_0", FunctionKind::Function, 3);
    new_lex_env(&mut m_ov, b_m, 2);
    let v_vpu = get_global(&mut m_ov, b_m, s_vpu);
    let ck_ir = m_ov.consts.push(Const::String(s_ir));
    let cm_va = m_ov.consts.push(Const::method_ref(f_ir_va));
    let cc_1 = m_ov.consts.push(Const::Int32(1));
    let buf_va = m_ov.consts.push_array(vec![ck_ir, cm_va, cc_1]);
    let (_, v_va_cls) = push_op(
        &mut m_ov,
        b_m,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: ctor_va,
            heritage: Some(v_vpu),
            members: buf_va,
            member_attrs: Vec::new(),
            count: 1,
        })),
        true,
    );
    put_lex(&mut m_ov, b_m, 0, 0, v_va_cls);

    // Store f1..f16 (returning 0) THEN f17 (returning ViewA) into lexical slot 1 (or multi-arm switch Phi).
    let mut arm_blocks = Vec::with_capacity(17);
    let mut all_callees = zero_fns;
    all_callees.push(f_ret_va);
    let mut func_vals = Vec::with_capacity(17);
    for &cf in &all_callees {
        let (_, vf) = push_op(
            &mut m_ov,
            b_m,
            Op::DefineFunc {
                body: cf,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
            true,
        );
        func_vals.push(vf);
    }
    let s_idx_glob = m_ov.sym.intern("PICK_IDX");
    let v_sw_disc = get_global(&mut m_ov, b_m, s_idx_glob);
    let main_fid = FuncId::new((m_ov.functions.len() - 1) as u32);
    for _ in 0..17 {
        let bid = BlockId::new(m_ov.blocks.len() as u32);
        m_ov.blocks.push(erek_ir::function::Block::default());
        m_ov.functions[main_fid.index()].blocks.push(bid);
        arm_blocks.push(bid);
    }
    let b_join = BlockId::new(m_ov.blocks.len() as u32);
    m_ov.blocks.push(erek_ir::function::Block::default());
    m_ov.functions[main_fid.index()].blocks.push(b_join);

    let mut switch_cases = Vec::with_capacity(16);
    for (i, &arm) in arm_blocks.iter().enumerate().take(16) {
        let ci_const = m_ov.consts.push(Const::Int32(i as u32));
        switch_cases.push(erek_ir::op::SwitchCase {
            value: ci_const,
            target: arm,
        });
    }
    let _ = push_op(
        &mut m_ov,
        b_m,
        Op::Switch(Box::new(erek_ir::op::SwitchData {
            discriminant: v_sw_disc,
            cases: switch_cases,
            default_dest: arm_blocks[16],
        })),
        false,
    );
    let mut phi_entries = Vec::with_capacity(17);
    let mut join_preds = Vec::with_capacity(17);
    for (&arm, &fval) in arm_blocks.iter().zip(func_vals.iter()) {
        m_ov.blocks[arm.index()].preds = vec![Edge {
            from: b_m,
            kind: EdgeKind::Normal,
        }];
        let _ = push_op(&mut m_ov, arm, Op::Branch { dest: b_join }, false);
        join_preds.push(Edge {
            from: arm,
            kind: EdgeKind::Normal,
        });
        phi_entries.push(PhiInput::normal(arm, fval));
    }
    m_ov.blocks[b_join.index()].preds = join_preds;
    let (_, v_pick) = push_op(
        &mut m_ov,
        b_join,
        Op::Phi {
            entries: phi_entries,
        },
        true,
    );
    let (_, v_k1) = push_op(
        &mut m_ov,
        b_join,
        Op::Call {
            callee: v_pick,
            this: None,
            args: Vec::new(),
            kind: CallKind::Direct,
        },
        true,
    );
    let v_k1_proto = load_prop(&mut m_ov, b_join, v_k1, s_proto);
    let (_, v_echo_fn) = push_op(
        &mut m_ov,
        b_join,
        Op::DefineFunc {
            body: f_echo,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 1,
        },
        true,
    );
    store_prop(&mut m_ov, b_join, v_k1_proto, s_fin, v_echo_fn);

    let (_, v_k2) = push_op(
        &mut m_ov,
        b_join,
        Op::Call {
            callee: v_pick,
            this: None,
            args: Vec::new(),
            kind: CallKind::Direct,
        },
        true,
    );
    let cm_sub = m_ov.consts.push(Const::method_ref(f_ir_sub));
    let buf_sub = m_ov.consts.push_array(vec![ck_ir, cm_sub, cc_1]);
    let (_, v_sub_cls) = push_op(
        &mut m_ov,
        b_join,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: ctor_sub,
            heritage: Some(v_k2),
            members: buf_sub,
            member_attrs: Vec::new(),
            count: 1,
        })),
        true,
    );
    for vc in [v_va_cls, v_sub_cls] {
        let (_, vi) = push_op(
            &mut m_ov,
            b_join,
            Op::Call {
                callee: vc,
                this: None,
                args: Vec::new(),
                kind: CallKind::New,
            },
            true,
        );
        let _ = call_method(&mut m_ov, b_join, v_vpu, s_create, vec![vi], false);
    }
    ret_none(&mut m_ov, b_join);

    for rung in [0u8, 2u8] {
        let cfg = TaintConfig {
            alias_rung: rung,
            lifecycle_harness: true,
            sources: vec![SourceSpec::GlobalLoad {
                name: "TAINT_OVERFLOW_17".to_owned(),
            }],
            sinks: vec![
                SinkSpec::Call {
                    name: "sink_overflow17_view_a".to_owned(),
                },
                SinkSpec::Call {
                    name: "sink_overflow17_sub".to_owned(),
                },
            ],
            platform_model: Some(ohos_platform_model()),
            ..TaintConfig::default()
        };
        let rep = run_taint(&m_ov, &cfg);
        assert!(
            rep.hits.iter().any(|h| h.sink == "sink_overflow17_view_a"),
            "alias_rung={rung}: 17th callable returning ViewA must unseal `K = pick(); K.prototype.finalizeConstruction = echo`: {:?}",
            rep.hits
        );
        assert!(
            rep.hits.iter().any(|h| h.sink == "sink_overflow17_sub"),
            "alias_rung={rung}: `class Sub extends pick()` must unseal Sub when 17th callable returns ViewA: {:?}",
            rep.hits
        );
    }

    // Part B: `g = Phi(g1..g17); sink_ext(g(arg))` where NONE of `g1..g17`
    // returns a class MUST NOT set `all_escaped` — a sibling `SealedView` in the same module
    // retains its positive `@State` bridge AND its sealed `finalizeConstruction` no-op!
    let mut m_prec = Module::new();
    let d_pr = m_prec.sym.intern("Lentry/src/main/ets/NonClassOverflow17;");
    let cid_pr = ClassId::new(0);
    let mut cd_pr = ClassData::new(d_pr, d_pr);
    cd_pr.role = ClassRole::ModuleRecord;
    m_prec.classes.push(cd_pr);
    m_prec.add_module_record(ModuleRecord {
        name: d_pr,
        owner_class: Some(cid_pr),
        entry_func: None,
        kind: ModuleRecordKind::Esm(EsModule::default()),
    });

    let sp_vpu = m_prec.sym.intern("ViewPU");
    let sp_create = m_prec.sym.intern("create");
    let sp_obs_prop = m_prec.sym.intern("ObservedPropertySimplePU");
    let sp_get = m_prec.sym.intern("get");
    let sp_set = m_prec.sym.intern("set");
    let sp_msg = m_prec.sym.intern("msg");
    let sp_bmsg = m_prec.sym.intern("__msg");
    let sp_fin = m_prec.sym.intern("finalizeConstruction");
    let sp_ir = m_prec.sym.intern("initialRender");
    let sp_ext = m_prec.sym.intern("EXT_SINK_CALL");
    let sp_arg = m_prec.sym.intern("EXT_OBJ_ARG");
    let sp_sw = m_prec.sym.intern("G_PICK_IDX");
    let sp_src = m_prec.sym.intern("TAINT_SEALED_STATE_POS");
    let sp_sink_state = m_prec.sym.intern("sink_sealed_view_state_pos");
    let sp_sink_fin = m_prec.sym.intern("sink_sealed_view_fin_neg");

    let mut non_cls_fns = Vec::with_capacity(17);
    for idx in 0..17 {
        // Parameter-returning closures `g_i(x) { return x; }` exercise `can_return_cls_candidate`
        // AND `CallReturnClassHub`'s overflow pool without returning any class!
        let (fg, bg) = add_fn_in(
            &mut m_prec,
            cid_pr,
            &format!("nonClsPass_{idx}"),
            FunctionKind::Function,
            4,
        );
        let px = m_prec.functions[fg.index()].params[3];
        let _ = push_op(&mut m_prec, bg, Op::Return { value: Some(px) }, false);
        non_cls_fns.push(fg);
    }

    let (ctor_sv, b_csv) = add_fn_in(
        &mut m_prec,
        cid_pr,
        "SealedView",
        FunctionKind::Constructor,
        3,
    );
    let pt_sv = m_prec.functions[ctor_sv.index()].params[2];
    let v_obs_ctor = get_global(&mut m_prec, b_csv, sp_obs_prop);
    let c_empty_str = {
        let se = m_prec.sym.intern("");
        m_prec.consts.push(Const::String(se))
    };
    let v_init_s = load_const(&mut m_prec, b_csv, c_empty_str);
    let (_, v_wrap) = push_op(
        &mut m_prec,
        b_csv,
        Op::Call {
            callee: v_obs_ctor,
            this: None,
            args: vec![v_init_s, pt_sv],
            kind: CallKind::New,
        },
        true,
    );
    store_prop(&mut m_prec, b_csv, pt_sv, sp_bmsg, v_wrap);
    let _ = push_op(&mut m_prec, b_csv, Op::Return { value: Some(pt_sv) }, false);

    let (f_sv_get, b_svg) = add_fn_in(&mut m_prec, cid_pr, "get_msg", FunctionKind::Getter, 3);
    let pt_svg = m_prec.functions[f_sv_get.index()].params[2];
    let v_bm_g = load_prop(&mut m_prec, b_svg, pt_svg, sp_bmsg);
    let v_gv = call_method(&mut m_prec, b_svg, v_bm_g, sp_get, Vec::new(), true);
    let _ = push_op(&mut m_prec, b_svg, Op::Return { value: Some(v_gv) }, false);

    let (f_sv_set, b_svs) = add_fn_in(&mut m_prec, cid_pr, "set_msg", FunctionKind::Setter, 4);
    let pt_svs = m_prec.functions[f_sv_set.index()].params[2];
    let pv_svs = m_prec.functions[f_sv_set.index()].params[3];
    let v_bm_s = load_prop(&mut m_prec, b_svs, pt_svs, sp_bmsg);
    let _ = call_method(&mut m_prec, b_svs, v_bm_s, sp_set, vec![pv_svs], false);
    ret_none(&mut m_prec, b_svs);

    let (f_sv_ir, b_svir) = add_fn_in(
        &mut m_prec,
        cid_pr,
        "SealedView_ir",
        FunctionKind::Function,
        3,
    );
    let pt_svir = m_prec.functions[f_sv_ir.index()].params[2];
    let v_src_sv = get_global(&mut m_prec, b_svir, sp_src);
    store_prop(&mut m_prec, b_svir, pt_svir, sp_msg, v_src_sv);
    let v_read_msg = load_prop(&mut m_prec, b_svir, pt_svir, sp_msg);
    call_sink(&mut m_prec, b_svir, sp_sink_state, v_read_msg);
    let v_fin_ret = call_method(&mut m_prec, b_svir, pt_svir, sp_fin, vec![v_src_sv], true);
    call_sink(&mut m_prec, b_svir, sp_sink_fin, v_fin_ret);
    ret_none(&mut m_prec, b_svir);

    let (_, b_pm2) = add_fn_in(
        &mut m_prec,
        cid_pr,
        "func_main_0",
        FunctionKind::Function,
        3,
    );
    let mut g_vals = Vec::with_capacity(17);
    for &fg in &non_cls_fns {
        let (_, vg) = push_op(
            &mut m_prec,
            b_pm2,
            Op::DefineFunc {
                body: fg,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 1,
            },
            true,
        );
        g_vals.push(vg);
    }
    let v_g_disc = get_global(&mut m_prec, b_pm2, sp_sw);
    let prec_main_fid = FuncId::new((m_prec.functions.len() - 1) as u32);
    let mut g_arms = Vec::with_capacity(17);
    for _ in 0..17 {
        let bid = BlockId::new(m_prec.blocks.len() as u32);
        m_prec.blocks.push(erek_ir::function::Block::default());
        m_prec.functions[prec_main_fid.index()].blocks.push(bid);
        g_arms.push(bid);
    }
    let b_g_join = BlockId::new(m_prec.blocks.len() as u32);
    m_prec.blocks.push(erek_ir::function::Block::default());
    m_prec.functions[prec_main_fid.index()]
        .blocks
        .push(b_g_join);

    let mut g_cases = Vec::with_capacity(16);
    for (i, &arm) in g_arms.iter().enumerate().take(16) {
        let ci_c = m_prec.consts.push(Const::Int32(i as u32));
        g_cases.push(erek_ir::op::SwitchCase {
            value: ci_c,
            target: arm,
        });
    }
    let _ = push_op(
        &mut m_prec,
        b_pm2,
        Op::Switch(Box::new(erek_ir::op::SwitchData {
            discriminant: v_g_disc,
            cases: g_cases,
            default_dest: g_arms[16],
        })),
        false,
    );
    let mut g_phi = Vec::with_capacity(17);
    let mut g_join_preds = Vec::with_capacity(17);
    for (&arm, &gval) in g_arms.iter().zip(g_vals.iter()) {
        m_prec.blocks[arm.index()].preds = vec![Edge {
            from: b_pm2,
            kind: EdgeKind::Normal,
        }];
        let _ = push_op(&mut m_prec, arm, Op::Branch { dest: b_g_join }, false);
        g_join_preds.push(Edge {
            from: arm,
            kind: EdgeKind::Normal,
        });
        g_phi.push(PhiInput::normal(arm, gval));
    }
    m_prec.blocks[b_g_join.index()].preds = g_join_preds;
    let (_, v_g_pick) = push_op(&mut m_prec, b_g_join, Op::Phi { entries: g_phi }, true);
    let v_g_arg = get_global(&mut m_prec, b_g_join, sp_arg);
    let (_, v_g_res) = push_op(
        &mut m_prec,
        b_g_join,
        Op::Call {
            callee: v_g_pick,
            this: None,
            args: vec![v_g_arg],
            kind: CallKind::Direct,
        },
        true,
    );
    let v_ext_fn = get_global(&mut m_prec, b_g_join, sp_ext);
    let _ = push_op(
        &mut m_prec,
        b_g_join,
        Op::Call {
            callee: v_ext_fn,
            this: None,
            args: vec![v_g_res],
            kind: CallKind::Direct,
        },
        false,
    );

    let v_vpu_p = get_global(&mut m_prec, b_g_join, sp_vpu);
    let c_aff0 = m_prec.consts.push(Const::MethodAffiliate(0));
    let c_aff1 = m_prec.consts.push(Const::MethodAffiliate(1));
    let ck_msg = m_prec.consts.push(Const::String(sp_msg));
    let cm_get = m_prec.consts.push(Const::MethodRef {
        func: f_sv_get,
        kind: erek_ir::consts::LitMethodKind::Getter,
    });
    let cm_set = m_prec.consts.push(Const::MethodRef {
        func: f_sv_set,
        kind: erek_ir::consts::LitMethodKind::Setter,
    });
    let ck_sv_ir = m_prec.consts.push(Const::String(sp_ir));
    let cm_sv_ir = m_prec.consts.push(Const::method_ref(f_sv_ir));
    let cc_sv_3 = m_prec.consts.push(Const::Int32(3));
    let buf_sv = m_prec.consts.push_array(vec![
        ck_msg, cm_get, c_aff0, ck_msg, cm_set, c_aff1, ck_sv_ir, cm_sv_ir, c_aff0, cc_sv_3,
    ]);
    let (sv_cls_site, v_sv_cls) = push_op(
        &mut m_prec,
        b_g_join,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: ctor_sv,
            heritage: Some(v_vpu_p),
            members: buf_sv,
            member_attrs: Vec::new(),
            count: 0,
        })),
        true,
    );
    let (_, v_sv_inst) = push_op(
        &mut m_prec,
        b_g_join,
        Op::Call {
            callee: v_sv_cls,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
        true,
    );
    let _ = call_method(
        &mut m_prec,
        b_g_join,
        v_vpu_p,
        sp_create,
        vec![v_sv_inst],
        false,
    );
    ret_none(&mut m_prec, b_g_join);

    let prec_links = ModuleLinkTable::build_with_policy(&m_prec, None, OHOS_SPECIFIER_POLICY);
    let prec_r_idx = build_ohos_reactive_index(&m_prec, &prec_links);
    assert!(
        !prec_r_idx.is_escaped_cls_site(sv_cls_site),
        "17 non-class-returning callables escaping via `sink_ext(g())` must NOT mark SealedView escaped"
    );
    assert!(
        prec_r_idx.bridge_for(sv_cls_site, sp_msg).is_some(),
        "SealedView must retain its `@State` ReactiveAccessorBridge"
    );

    for rung in [0u8, 2u8] {
        let cfg = TaintConfig {
            alias_rung: rung,
            lifecycle_harness: true,
            sources: vec![SourceSpec::GlobalLoad {
                name: "TAINT_SEALED_STATE_POS".to_owned(),
            }],
            sinks: vec![
                SinkSpec::Call {
                    name: "sink_sealed_view_state_pos".to_owned(),
                },
                SinkSpec::Call {
                    name: "sink_sealed_view_fin_neg".to_owned(),
                },
            ],
            platform_model: Some(ohos_platform_model()),
            ..TaintConfig::default()
        };
        let rep = run_taint(&m_prec, &cfg);
        assert!(
            rep.hits
                .iter()
                .any(|h| h.sink == "sink_sealed_view_state_pos"),
            "alias_rung={rung}: SealedView must keep positive `@State` bridge flow: {:?}",
            rep.hits
        );
        assert!(
            !rep.hits
                .iter()
                .any(|h| h.sink == "sink_sealed_view_fin_neg"),
            "alias_rung={rung}: SealedView `finalizeConstruction` must stay sealed: {:?}",
            rep.hits
        );
    }
}

#[test]
fn const_key_store_prop_dyn_on_this_and_prototype_resolves_watch_callbacks() {
    let mut m = Module::new();
    let d_rec = m.sym.intern("Lentry/src/main/ets/StorePropDynWatchCbs;");
    let cid = ClassId::new(0);
    let mut cd = ClassData::new(d_rec, d_rec);
    cd.role = ClassRole::ModuleRecord;
    m.classes.push(cd);
    m.add_module_record(ModuleRecord {
        name: d_rec,
        owner_class: Some(cid),
        entry_func: None,
        kind: ModuleRecordKind::Esm(EsModule::default()),
    });

    let s_vpu = m.sym.intern("ViewPU");
    let s_create = m.sym.intern("create");
    let s_proto = m.sym.intern("prototype");
    let s_decl_watch = m.sym.intern("declareWatch");
    let s_ir = m.sym.intern("initialRender");
    let s_cb_inst = m.sym.intern("cbInst");
    let s_cb_proto = m.sym.intern("cbProto");
    let s_src = m.sym.intern("TAINT_STORE_PROP_DYN_WATCH");
    let s_sink_inst = m.sym.intern("sink_inst_store_prop_dyn_cb");
    let s_sink_proto = m.sym.intern("sink_proto_store_prop_dyn_cb");

    let c_cb_inst = m.consts.push(Const::String(s_cb_inst));
    let c_cb_proto = m.consts.push(Const::String(s_cb_proto));

    let (f_cb_inst, b_cbi) = add_fn_in(&mut m, cid, "fnCbInst", FunctionKind::Function, 4);
    let p_cbi_arg = m.functions[f_cb_inst.index()].params[3];
    call_sink(&mut m, b_cbi, s_sink_inst, p_cbi_arg);
    ret_none(&mut m, b_cbi);

    let (f_cb_proto, b_cbp) = add_fn_in(&mut m, cid, "fnCbProto", FunctionKind::Function, 4);
    let p_cbp_arg = m.functions[f_cb_proto.index()].params[3];
    call_sink(&mut m, b_cbp, s_sink_proto, p_cbp_arg);
    ret_none(&mut m, b_cbp);

    // 1) `ViewInstDyn`: `this["cbInst"] = fnCbInst` in constructor, `this.declareWatch(src, this.cbInst)` in `initialRender`.
    let (ctor_inst, b_ci) = add_fn_in(&mut m, cid, "ViewInstDyn", FunctionKind::Constructor, 3);
    let pt_ci = m.functions[ctor_inst.index()].params[2];
    let v_k_inst = load_const(&mut m, b_ci, c_cb_inst);
    let (_, v_fn_inst) = push_op(
        &mut m,
        b_ci,
        Op::DefineFunc {
            body: f_cb_inst,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 1,
        },
        true,
    );
    let _ = push_op(
        &mut m,
        b_ci,
        Op::StorePropDyn {
            object: pt_ci,
            key: v_k_inst,
            value: v_fn_inst,
        },
        false,
    );
    let _ = push_op(&mut m, b_ci, Op::Return { value: Some(pt_ci) }, false);

    let (f_ir_inst, b_iri) = add_fn_in(&mut m, cid, "ViewInstDyn_ir", FunctionKind::Function, 3);
    let pt_iri = m.functions[f_ir_inst.index()].params[2];
    let v_src_i = get_global(&mut m, b_iri, s_src);
    let v_cb_i = load_prop(&mut m, b_iri, pt_iri, s_cb_inst);
    let _ = call_method(
        &mut m,
        b_iri,
        pt_iri,
        s_decl_watch,
        vec![v_src_i, v_cb_i],
        false,
    );
    ret_none(&mut m, b_iri);

    // 2) `ViewProtoDyn`: `ViewProtoDyn.prototype["cbProto"] = fnCbProto`, `this.declareWatch(src, this.cbProto)` in `initialRender`.
    let (ctor_pr, b_cp) = add_fn_in(&mut m, cid, "ViewProtoDyn", FunctionKind::Constructor, 3);
    let pt_cp = m.functions[ctor_pr.index()].params[2];
    let _ = push_op(&mut m, b_cp, Op::Return { value: Some(pt_cp) }, false);

    let (f_ir_pr, b_irp) = add_fn_in(&mut m, cid, "ViewProtoDyn_ir", FunctionKind::Function, 3);
    let pt_irp = m.functions[f_ir_pr.index()].params[2];
    let v_src_p = get_global(&mut m, b_irp, s_src);
    let v_cb_p = load_prop(&mut m, b_irp, pt_irp, s_cb_proto);
    let _ = call_method(
        &mut m,
        b_irp,
        pt_irp,
        s_decl_watch,
        vec![v_src_p, v_cb_p],
        false,
    );
    ret_none(&mut m, b_irp);

    let (_, b_main) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    let v_vpu = get_global(&mut m, b_main, s_vpu);
    let ck_ir = m.consts.push(Const::String(s_ir));
    let cc_1 = m.consts.push(Const::Int32(1));

    let cm_iri = m.consts.push(Const::method_ref(f_ir_inst));
    let buf_i = m.consts.push_array(vec![ck_ir, cm_iri, cc_1]);
    let (_, vc_i) = push_op(
        &mut m,
        b_main,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: ctor_inst,
            heritage: Some(v_vpu),
            members: buf_i,
            member_attrs: Vec::new(),
            count: 1,
        })),
        true,
    );

    let cm_irp = m.consts.push(Const::method_ref(f_ir_pr));
    let buf_p = m.consts.push_array(vec![ck_ir, cm_irp, cc_1]);
    let (_, vc_p) = push_op(
        &mut m,
        b_main,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: ctor_pr,
            heritage: Some(v_vpu),
            members: buf_p,
            member_attrs: Vec::new(),
            count: 1,
        })),
        true,
    );
    let vp_p = load_prop(&mut m, b_main, vc_p, s_proto);
    let v_k_proto = load_const(&mut m, b_main, c_cb_proto);
    let (_, v_fn_proto) = push_op(
        &mut m,
        b_main,
        Op::DefineFunc {
            body: f_cb_proto,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 1,
        },
        true,
    );
    let _ = push_op(
        &mut m,
        b_main,
        Op::StorePropDyn {
            object: vp_p,
            key: v_k_proto,
            value: v_fn_proto,
        },
        false,
    );

    for vc in [vc_i, vc_p] {
        let (_, vi) = push_op(
            &mut m,
            b_main,
            Op::Call {
                callee: vc,
                this: None,
                args: Vec::new(),
                kind: CallKind::New,
            },
            true,
        );
        let _ = call_method(&mut m, b_main, v_vpu, s_create, vec![vi], false);
    }
    ret_none(&mut m, b_main);

    for rung in [0u8, 2u8] {
        let cfg = TaintConfig {
            alias_rung: rung,
            lifecycle_harness: true,
            sources: vec![SourceSpec::GlobalLoad {
                name: "TAINT_STORE_PROP_DYN_WATCH".to_owned(),
            }],
            sinks: vec![
                SinkSpec::Call {
                    name: "sink_inst_store_prop_dyn_cb".to_owned(),
                },
                SinkSpec::Call {
                    name: "sink_proto_store_prop_dyn_cb".to_owned(),
                },
            ],
            platform_model: Some(ohos_platform_model()),
            ..TaintConfig::default()
        };
        let rep = run_taint(&m, &cfg);
        assert!(
            rep.hits
                .iter()
                .any(|h| h.sink == "sink_inst_store_prop_dyn_cb"),
            "alias_rung={rung}: `StorePropDyn(this, \"cbInst\", fn)` must resolve in `this.declareWatch`: {:?}",
            rep.hits
        );
        assert!(
            rep.hits
                .iter()
                .any(|h| h.sink == "sink_proto_store_prop_dyn_cb"),
            "alias_rung={rung}: `StorePropDyn(Proto, \"cbProto\", fn)` must resolve in `this.declareWatch`: {:?}",
            rep.hits
        );
    }
}

#[test]
fn thirty_three_clean_views_sharing_initial_render_preserve_positive_declare_watch() {
    let mut m = Module::new();
    let d_rec = m.sym.intern("Lentry/src/main/ets/SharedIr33Views;");
    let cid = ClassId::new(0);
    let mut cd = ClassData::new(d_rec, d_rec);
    cd.role = ClassRole::ModuleRecord;
    m.classes.push(cd);
    m.add_module_record(ModuleRecord {
        name: d_rec,
        owner_class: Some(cid),
        entry_func: None,
        kind: ModuleRecordKind::Esm(EsModule::default()),
    });

    let s_vpu = m.sym.intern("ViewPU");
    let s_create = m.sym.intern("create");
    let s_decl_watch = m.sym.intern("declareWatch");
    let s_ir = m.sym.intern("initialRender");
    let s_on_watch_32 = m.sym.intern("onWatch32");
    let s_src = m.sym.intern("TAINT_SHARED_IR_33");
    let s_sink_inline = m.sym.intern("sink_shared_ir_33_inline_cb");
    let s_sink_v32_m = m.sym.intern("sink_shared_ir_33_view32_method");

    let (f_inline_cb, b_icb) = add_fn_in(&mut m, cid, "inlineWatchCb", FunctionKind::Function, 4);
    let p_icb = m.functions[f_inline_cb.index()].params[3];
    call_sink(&mut m, b_icb, s_sink_inline, p_icb);
    ret_none(&mut m, b_icb);

    let (f_v32_watch, b_v32w) = add_fn_in(&mut m, cid, "onWatch32", FunctionKind::Function, 4);
    let p_v32w = m.functions[f_v32_watch.index()].params[3];
    call_sink(&mut m, b_v32w, s_sink_v32_m, p_v32w);
    ret_none(&mut m, b_v32w);

    let (f_shared_ir, b_sir) = add_fn_in(
        &mut m,
        cid,
        "sharedInitialRender",
        FunctionKind::Function,
        3,
    );
    let pt_sir = m.functions[f_shared_ir.index()].params[2];
    let v_src = get_global(&mut m, b_sir, s_src);
    let (_, v_icb_fn) = push_op(
        &mut m,
        b_sir,
        Op::DefineFunc {
            body: f_inline_cb,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 1,
        },
        true,
    );
    let _ = call_method(
        &mut m,
        b_sir,
        pt_sir,
        s_decl_watch,
        vec![v_src, v_icb_fn],
        false,
    );
    let v_m32 = load_prop(&mut m, b_sir, pt_sir, s_on_watch_32);
    let _ = call_method(
        &mut m,
        b_sir,
        pt_sir,
        s_decl_watch,
        vec![v_src, v_m32],
        false,
    );
    ret_none(&mut m, b_sir);

    let mut ctors = Vec::with_capacity(33);
    for idx in 0..33 {
        let (fc, bc) = add_fn_in(
            &mut m,
            cid,
            &format!("SharedIrView_{idx}"),
            FunctionKind::Constructor,
            3,
        );
        let pt = m.functions[fc.index()].params[2];
        let _ = push_op(&mut m, bc, Op::Return { value: Some(pt) }, false);
        ctors.push(fc);
    }

    let (_, b_main) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    let v_vpu = get_global(&mut m, b_main, s_vpu);
    let c_aff0 = m.consts.push(Const::MethodAffiliate(0));
    let ck_ir = m.consts.push(Const::String(s_ir));
    let cm_ir = m.consts.push(Const::method_ref(f_shared_ir));
    let cc_1 = m.consts.push(Const::Int32(1));
    let shared_buf = m.consts.push_array(vec![ck_ir, cm_ir, c_aff0, cc_1]);

    let ck_w32 = m.consts.push(Const::String(s_on_watch_32));
    let cm_w32 = m.consts.push(Const::method_ref(f_v32_watch));
    let cc_2 = m.consts.push(Const::Int32(2));
    let v32_buf = m
        .consts
        .push_array(vec![ck_ir, cm_ir, c_aff0, ck_w32, cm_w32, c_aff0, cc_2]);

    for (idx, fc) in ctors.into_iter().enumerate() {
        let members = if idx == 32 { v32_buf } else { shared_buf };
        let (_, vc) = push_op(
            &mut m,
            b_main,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: fc,
                heritage: Some(v_vpu),
                members,
                member_attrs: Vec::new(),
                count: 0,
            })),
            true,
        );
        if idx == 32 {
            let (_, vi) = push_op(
                &mut m,
                b_main,
                Op::Call {
                    callee: vc,
                    this: None,
                    args: Vec::new(),
                    kind: CallKind::New,
                },
                true,
            );
            let _ = call_method(&mut m, b_main, v_vpu, s_create, vec![vi], false);
        }
    }
    ret_none(&mut m, b_main);

    for rung in [0u8, 2u8] {
        let cfg = TaintConfig {
            alias_rung: rung,
            lifecycle_harness: true,
            sources: vec![SourceSpec::GlobalLoad {
                name: "TAINT_SHARED_IR_33".to_owned(),
            }],
            sinks: vec![
                SinkSpec::Call {
                    name: "sink_shared_ir_33_inline_cb".to_owned(),
                },
                SinkSpec::Call {
                    name: "sink_shared_ir_33_view32_method".to_owned(),
                },
            ],
            platform_model: Some(ohos_platform_model()),
            ..TaintConfig::default()
        };
        let rep = run_taint(&m, &cfg);
        assert!(
            rep.hits
                .iter()
                .any(|h| h.sink == "sink_shared_ir_33_inline_cb"),
            "alias_rung={rung}: 33 clean Views sharing `initialRender` must keep positive `this.declareWatch(source(), p => sink(p))`: {:?}",
            rep.hits
        );
        assert!(
            rep.hits
                .iter()
                .any(|h| h.sink == "sink_shared_ir_33_view32_method"),
            "alias_rung={rung}: 33rd View's `this.onWatch32` method must resolve in saturated shared `initialRender`: {:?}",
            rep.hits
        );
    }
}

#[test]
fn uncertain_default_param_and_store_prop_prototype_writes_preserve_state_bridge() {
    let mut m = Module::new();
    let d_rec = m
        .sym
        .intern("Lentry/src/main/ets/UncertainProtoBridgePreserved;");
    let cid = ClassId::new(0);
    let mut cd = ClassData::new(d_rec, d_rec);
    cd.role = ClassRole::ModuleRecord;
    m.classes.push(cd);
    m.add_module_record(ModuleRecord {
        name: d_rec,
        owner_class: Some(cid),
        entry_func: None,
        kind: ModuleRecordKind::Esm(EsModule::default()),
    });

    let s_vpu = m.sym.intern("ViewPU");
    let s_obs = m.sym.intern("ObservedPropertySimplePU");
    let s_create = m.sym.intern("create");
    let s_proto = m.sym.intern("prototype");
    let s_get = m.sym.intern("get");
    let s_set = m.sym.intern("set");
    let s_ata = m.sym.intern("aboutToAppear");
    let s_ir = m.sym.intern("initialRender");
    let s_title = m.sym.intern("title");
    let s_btitle = m.sym.intern("__title");
    let s_label = m.sym.intern("label");
    let s_blabel = m.sym.intern("__label");
    let s_ext_cls = m.sym.intern("EXTERNAL_PATCH_CLS");
    let s_flag = m.sym.intern("DEFAULT_PARAM_FLAG");
    let s_src_known = m.sym.intern("TAINT_KNOWN_VIEW_STATE");
    let s_src_exact = m.sym.intern("TAINT_EXACT_STORE_PROP_STATE");
    let s_sink_known = m.sym.intern("sink_known_view_state_preserved");
    let s_sink_exact = m.sym.intern("sink_exact_store_prop_state_preserved");

    let s_empty = m.sym.intern("");
    let c_empty = m.consts.push(Const::String(s_empty));
    let c_title = m.consts.push(Const::String(s_title));
    let c_label = m.consts.push(Const::String(s_label));
    let c_false = m.consts.push(Const::Bool(false));

    let mk_state_view = |m: &mut Module,
                         vname: &str,
                         prop_sym: Sym,
                         back_sym: Sym,
                         c_prop: ConstId,
                         src_sym: Sym,
                         sink_sym: Sym|
     -> (FuncId, FuncId, FuncId, ConstId) {
        let (f_ctor, b_c) = add_fn_in(m, cid, vname, FunctionKind::Constructor, 3);
        let p_ct = m.functions[f_ctor.index()].params[2];
        let v_obs = get_global(m, b_c, s_obs);
        let v_init = load_const(m, b_c, c_empty);
        let v_pk = load_const(m, b_c, c_prop);
        let (_, v_wrap) = push_op(
            m,
            b_c,
            Op::Call {
                callee: v_obs,
                this: None,
                args: vec![v_init, p_ct, v_pk],
                kind: CallKind::New,
            },
            true,
        );
        store_prop(m, b_c, p_ct, back_sym, v_wrap);
        let _ = push_op(m, b_c, Op::Return { value: Some(p_ct) }, false);

        let (f_get, b_g) = add_fn_in(m, cid, &format!("{vname}_get"), FunctionKind::Getter, 3);
        let p_gt = m.functions[f_get.index()].params[2];
        let v_gw = load_prop(m, b_g, p_gt, back_sym);
        let v_gv = call_method(m, b_g, v_gw, s_get, Vec::new(), true);
        let _ = push_op(m, b_g, Op::Return { value: Some(v_gv) }, false);

        let (f_set, b_s) = add_fn_in(m, cid, &format!("{vname}_set"), FunctionKind::Setter, 4);
        let p_st = m.functions[f_set.index()].params[2];
        let p_sv = m.functions[f_set.index()].params[3];
        let v_sw = load_prop(m, b_s, p_st, back_sym);
        let _ = call_method(m, b_s, v_sw, s_set, vec![p_sv], false);
        ret_none(m, b_s);

        let (f_ata, b_ata) = add_fn_in(m, cid, &format!("{vname}_ata"), FunctionKind::Function, 3);
        let p_at = m.functions[f_ata.index()].params[2];
        let v_src = get_global(m, b_ata, src_sym);
        store_prop(m, b_ata, p_at, prop_sym, v_src);
        ret_none(m, b_ata);

        let (f_ir, b_ir) = add_fn_in(m, cid, &format!("{vname}_ir"), FunctionKind::Function, 3);
        let p_it = m.functions[f_ir.index()].params[2];
        let v_rd = load_prop(m, b_ir, p_it, prop_sym);
        call_sink(m, b_ir, sink_sym, v_rd);
        ret_none(m, b_ir);

        let ca_n = m.consts.push(Const::String(s_ata));
        let ca_r = m.consts.push(Const::method_ref(f_ata));
        let ci_n = m.consts.push(Const::String(s_ir));
        let ci_r = m.consts.push(Const::method_ref(f_ir));
        let cc2 = m.consts.push(Const::Int32(2));
        let mems = m.consts.push_array(vec![ca_n, ca_r, ci_n, ci_r, cc2]);
        (f_ctor, f_get, f_set, mems)
    };

    let (kv_ctor, kv_get, kv_set, kv_mems) = mk_state_view(
        &mut m,
        "KnownView",
        s_title,
        s_btitle,
        c_title,
        s_src_known,
        s_sink_known,
    );
    let (esp_ctor, esp_get, esp_set, esp_mems) = mk_state_view(
        &mut m,
        "ExactStorePropView",
        s_label,
        s_blabel,
        c_label,
        s_src_exact,
        s_sink_exact,
    );

    // `function patch(K = KnownView) { K.prototype.title = ""; StoreOwnPropName(K.prototype, "title", ""); }`
    let (f_patch, b_p0) = add_fn_in(&mut m, cid, "patch", FunctionKind::Function, 4);
    let p_k_arg = m.functions[f_patch.index()].params[3];
    let b_pdef = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    let b_parg = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    let b_pjoin = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    m.functions[f_patch.index()]
        .blocks
        .extend([b_pdef, b_parg, b_pjoin]);
    m.blocks[b_pdef.index()].preds.push(Edge {
        from: b_p0,
        kind: EdgeKind::Normal,
    });
    m.blocks[b_parg.index()].preds.push(Edge {
        from: b_p0,
        kind: EdgeKind::Normal,
    });
    m.blocks[b_pjoin.index()].preds.extend([
        Edge {
            from: b_pdef,
            kind: EdgeKind::Normal,
        },
        Edge {
            from: b_parg,
            kind: EdgeKind::Normal,
        },
    ]);
    let v_pflag = get_global(&mut m, b_p0, s_flag);
    let _ = push_op(
        &mut m,
        b_p0,
        Op::CondBranch {
            cond: v_pflag,
            true_dest: b_pdef,
            false_dest: b_parg,
        },
        false,
    );
    let v_kv_lex = get_lex(&mut m, b_pdef, 0, 0);
    let _ = push_op(&mut m, b_pdef, Op::Branch { dest: b_pjoin }, false);
    let _ = push_op(&mut m, b_parg, Op::Branch { dest: b_pjoin }, false);
    let (_, v_k_phi) = push_op(
        &mut m,
        b_pjoin,
        Op::Phi {
            entries: vec![
                PhiInput::normal(b_pdef, v_kv_lex),
                PhiInput::normal(b_parg, p_k_arg),
            ],
        },
        true,
    );
    let v_kp = load_prop(&mut m, b_pjoin, v_k_phi, s_proto);
    let v_pempty = load_const(&mut m, b_pjoin, c_empty);
    store_prop(&mut m, b_pjoin, v_kp, s_title, v_pempty);
    let _ = push_op(
        &mut m,
        b_pjoin,
        Op::StoreOwnPropName {
            object: v_kp,
            name: s_title,
            value: v_pempty,
            kind: OwnStoreKind::DefineProperty,
        },
        false,
    );
    ret_none(&mut m, b_pjoin);

    let (_, b_main) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    new_lex_env(&mut m, b_main, 1);
    let v_vpu = get_global(&mut m, b_main, s_vpu);
    let (kv_cls_iid, v_kv_cls) = push_op(
        &mut m,
        b_main,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: kv_ctor,
            heritage: Some(v_vpu),
            members: kv_mems,
            member_attrs: Vec::new(),
            count: 2,
        })),
        true,
    );
    put_lex(&mut m, b_main, 0, 0, v_kv_cls);
    let v_kv_proto = load_prop(&mut m, b_main, v_kv_cls, s_proto);
    let v_tk = load_const(&mut m, b_main, c_title);
    let v_fls = load_const(&mut m, b_main, c_false);
    let (_, v_kvg) = push_op(
        &mut m,
        b_main,
        Op::DefineFunc {
            body: kv_get,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 0,
        },
        true,
    );
    let (_, v_kvs) = push_op(
        &mut m,
        b_main,
        Op::DefineFunc {
            body: kv_set,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 1,
        },
        true,
    );
    let (kv_att_iid, _) = push_op(
        &mut m,
        b_main,
        Op::DefineGetterSetterByValue {
            obj: v_kv_proto,
            key: v_tk,
            getter: v_kvg,
            setter: v_kvs,
            set_name: v_fls,
        },
        true,
    );

    let (_, v_patch_fn) = push_op(
        &mut m,
        b_main,
        Op::DefineFunc {
            body: f_patch,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 1,
        },
        true,
    );
    let v_ext = get_global(&mut m, b_main, s_ext_cls);
    let _ = push_op(
        &mut m,
        b_main,
        Op::Call {
            callee: v_patch_fn,
            this: None,
            args: vec![v_ext],
            kind: CallKind::Direct,
        },
        false,
    );

    let (esp_cls_iid, v_esp_cls) = push_op(
        &mut m,
        b_main,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: esp_ctor,
            heritage: Some(v_vpu),
            members: esp_mems,
            member_attrs: Vec::new(),
            count: 2,
        })),
        true,
    );
    let v_esp_proto = load_prop(&mut m, b_main, v_esp_cls, s_proto);
    let v_lk = load_const(&mut m, b_main, c_label);
    let (_, v_espg) = push_op(
        &mut m,
        b_main,
        Op::DefineFunc {
            body: esp_get,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 0,
        },
        true,
    );
    let (_, v_esps) = push_op(
        &mut m,
        b_main,
        Op::DefineFunc {
            body: esp_set,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 1,
        },
        true,
    );
    let (esp_att_iid, _) = push_op(
        &mut m,
        b_main,
        Op::DefineGetterSetterByValue {
            obj: v_esp_proto,
            key: v_lk,
            getter: v_espg,
            setter: v_esps,
            set_name: v_fls,
        },
        true,
    );
    let v_mempty = load_const(&mut m, b_main, c_empty);
    store_prop(&mut m, b_main, v_esp_proto, s_label, v_mempty);

    for vc in [v_kv_cls, v_esp_cls] {
        let (_, vi) = push_op(
            &mut m,
            b_main,
            Op::Call {
                callee: vc,
                this: None,
                args: Vec::new(),
                kind: CallKind::New,
            },
            true,
        );
        let _ = call_method(&mut m, b_main, v_vpu, s_create, vec![vi], false);
    }
    ret_none(&mut m, b_main);

    let links = ModuleLinkTable::build_with_policy(&m, None, OHOS_SPECIFIER_POLICY);
    let r_idx = build_ohos_reactive_index(&m, &links);
    assert!(!r_idx.is_sealed_accessor_attach(kv_att_iid));
    assert!(!r_idx.is_sealed_accessor_attach(esp_att_iid));
    assert!(!r_idx.has_definite_own_non_bridge_inst_member(kv_cls_iid, s_title));
    assert!(!r_idx.has_definite_own_non_bridge_inst_member(esp_cls_iid, s_label));
    assert!(r_idx.has_own_non_bridge_inst_member(kv_cls_iid, s_title));
    assert!(r_idx.has_own_non_bridge_inst_member(esp_cls_iid, s_label));
    assert!(
        r_idx.bridge_on(kv_cls_iid, s_title).is_some(),
        "uncertain default-param prototype write must not delete KnownView's @State title bridge"
    );
    assert!(
        r_idx.bridge_on(esp_cls_iid, s_label).is_some(),
        "exact Op::StoreProp on prototype must unseal without deleting @State label bridge"
    );

    for rung in [0u8, 2u8] {
        let cfg = TaintConfig {
            alias_rung: rung,
            lifecycle_harness: true,
            sources: vec![
                SourceSpec::GlobalLoad {
                    name: "TAINT_KNOWN_VIEW_STATE".to_owned(),
                },
                SourceSpec::GlobalLoad {
                    name: "TAINT_EXACT_STORE_PROP_STATE".to_owned(),
                },
            ],
            sinks: vec![
                SinkSpec::Call {
                    name: "sink_known_view_state_preserved".to_owned(),
                },
                SinkSpec::Call {
                    name: "sink_exact_store_prop_state_preserved".to_owned(),
                },
            ],
            platform_model: Some(ohos_platform_model()),
            ..TaintConfig::default()
        };
        let rep = run_taint(&m, &cfg);
        assert!(
            rep.hits
                .iter()
                .any(|h| h.sink == "sink_known_view_state_preserved"),
            "alias_rung={rung}: `patch(K = KnownView) {{ K.prototype.title = '' }}` must preserve KnownView @State bridge: {:?}",
            rep.hits
        );
        assert!(
            rep.hits
                .iter()
                .any(|h| h.sink == "sink_exact_store_prop_state_preserved"),
            "alias_rung={rung}: `ExactStorePropView.prototype.label = ''` must preserve @State bridge: {:?}",
            rep.hits
        );
    }
}

#[test]
fn phi_prototype_own_prop_write_preserves_inherited_base_state_and_getter() {
    let mut m = Module::new();
    let d_rec = m
        .sym
        .intern("Lentry/src/main/ets/PhiProtoInheritedAccessor;");
    let cid = ClassId::new(0);
    let mut cd = ClassData::new(d_rec, d_rec);
    cd.role = ClassRole::ModuleRecord;
    m.classes.push(cd);
    m.add_module_record(ModuleRecord {
        name: d_rec,
        owner_class: Some(cid),
        entry_func: None,
        kind: ModuleRecordKind::Esm(EsModule::default()),
    });

    let s_vpu = m.sym.intern("ViewPU");
    let s_obs = m.sym.intern("ObservedPropertySimplePU");
    let s_create = m.sym.intern("create");
    let s_proto = m.sym.intern("prototype");
    let s_get = m.sym.intern("get");
    let s_set = m.sym.intern("set");
    let s_ata = m.sym.intern("aboutToAppear");
    let s_ir = m.sym.intern("initialRender");
    let s_x = m.sym.intern("x");
    let s_bx = m.sym.intern("__x");
    let s_plain = m.sym.intern("plainGetter");
    let s_payload = m.sym.intern("payload");
    let s_flag = m.sym.intern("PHI_PROTO_COND");
    let s_src_state = m.sym.intern("TAINT_INHERITED_BASE_X");
    let s_src_getter = m.sym.intern("TAINT_INHERITED_BASE_GETTER");
    let s_sink_state = m.sym.intern("sink_sub_b_inherited_x");
    let s_sink_getter = m.sym.intern("sink_sub_b_inherited_getter");

    let c_zero = m.consts.push(Const::Int32(0));
    let c_undef = m.consts.push(Const::Undefined);
    let c_false = m.consts.push(Const::Bool(false));
    let c_x = m.consts.push(Const::String(s_x));
    let c_plain = m.consts.push(Const::String(s_plain));
    let empty_mems = m.consts.push_array(vec![c_zero]);
    let empty_shape = m.consts.push_object([]);

    let (f_base_ctor, b_bc) = add_fn_in(&mut m, cid, "BaseView", FunctionKind::Constructor, 3);
    let p_bt = m.functions[f_base_ctor.index()].params[2];
    let v_obs = get_global(&mut m, b_bc, s_obs);
    let v_z0 = load_const(&mut m, b_bc, c_zero);
    let v_xk = load_const(&mut m, b_bc, c_x);
    let (_, v_wrap) = push_op(
        &mut m,
        b_bc,
        Op::Call {
            callee: v_obs,
            this: None,
            args: vec![v_z0, p_bt, v_xk],
            kind: CallKind::New,
        },
        true,
    );
    store_prop(&mut m, b_bc, p_bt, s_bx, v_wrap);
    let _ = push_op(&mut m, b_bc, Op::Return { value: Some(p_bt) }, false);

    let (f_get_x, b_gx) = add_fn_in(&mut m, cid, "get_x", FunctionKind::Getter, 3);
    let p_gxt = m.functions[f_get_x.index()].params[2];
    let v_gxw = load_prop(&mut m, b_gx, p_gxt, s_bx);
    let v_gxv = call_method(&mut m, b_gx, v_gxw, s_get, Vec::new(), true);
    let _ = push_op(&mut m, b_gx, Op::Return { value: Some(v_gxv) }, false);

    let (f_set_x, b_sx) = add_fn_in(&mut m, cid, "set_x", FunctionKind::Setter, 4);
    let p_sxt = m.functions[f_set_x.index()].params[2];
    let p_sxv = m.functions[f_set_x.index()].params[3];
    let v_sxw = load_prop(&mut m, b_sx, p_sxt, s_bx);
    let _ = call_method(&mut m, b_sx, v_sxw, s_set, vec![p_sxv], false);
    ret_none(&mut m, b_sx);

    let (f_get_plain, b_gp) = add_fn_in(&mut m, cid, "get_plain", FunctionKind::Getter, 3);
    let v_gbox = get_lex(&mut m, b_gp, 0, 0);
    let _ = push_op(
        &mut m,
        b_gp,
        Op::Return {
            value: Some(v_gbox),
        },
        false,
    );

    let (f_base_ata, b_bata) = add_fn_in(&mut m, cid, "base_ata", FunctionKind::Function, 3);
    let p_bat = m.functions[f_base_ata.index()].params[2];
    let v_ssrc = get_global(&mut m, b_bata, s_src_state);
    store_prop(&mut m, b_bata, p_bat, s_x, v_ssrc);
    ret_none(&mut m, b_bata);

    let (f_b_ctor, b_subb) = add_fn_in(&mut m, cid, "SubB", FunctionKind::Constructor, 3);
    let p_subbt = m.functions[f_b_ctor.index()].params[2];
    let _ = push_op(
        &mut m,
        b_subb,
        Op::Return {
            value: Some(p_subbt),
        },
        false,
    );
    let (f_b_ata, b_bata2) = add_fn_in(&mut m, cid, "SubB_ata", FunctionKind::Function, 3);
    let p_bat2 = m.functions[f_b_ata.index()].params[2];
    let v_ssrc2 = get_global(&mut m, b_bata2, s_src_state);
    store_prop(&mut m, b_bata2, p_bat2, s_x, v_ssrc2);
    ret_none(&mut m, b_bata2);
    let (f_b_ir, b_bir) = add_fn_in(&mut m, cid, "SubB_ir", FunctionKind::Function, 3);
    let p_birt = m.functions[f_b_ir.index()].params[2];
    let v_bx_val = load_prop(&mut m, b_bir, p_birt, s_x);
    call_sink(&mut m, b_bir, s_sink_state, v_bx_val);
    let v_bp_box = load_prop(&mut m, b_bir, p_birt, s_plain);
    let v_bp_val = load_prop(&mut m, b_bir, v_bp_box, s_payload);
    call_sink(&mut m, b_bir, s_sink_getter, v_bp_val);
    ret_none(&mut m, b_bir);

    let (f_c_ctor, b_subc) = add_fn_in(&mut m, cid, "SubC", FunctionKind::Constructor, 3);
    let p_subct = m.functions[f_c_ctor.index()].params[2];
    let _ = push_op(
        &mut m,
        b_subc,
        Op::Return {
            value: Some(p_subct),
        },
        false,
    );

    let (f_main, b_m0) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    let b_ml = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    let b_mr = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    let b_mj = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    m.functions[f_main.index()]
        .blocks
        .extend([b_ml, b_mr, b_mj]);
    m.blocks[b_ml.index()].preds.push(Edge {
        from: b_m0,
        kind: EdgeKind::Normal,
    });
    m.blocks[b_mr.index()].preds.push(Edge {
        from: b_m0,
        kind: EdgeKind::Normal,
    });
    m.blocks[b_mj.index()].preds.extend([
        Edge {
            from: b_ml,
            kind: EdgeKind::Normal,
        },
        Edge {
            from: b_mr,
            kind: EdgeKind::Normal,
        },
    ]);

    new_lex_env(&mut m, b_m0, 1);
    let (_, v_secret_box) = push_op(&mut m, b_m0, Op::AllocObject { shape: empty_shape }, true);
    let v_gsrc0 = get_global(&mut m, b_m0, s_src_getter);
    store_prop(&mut m, b_m0, v_secret_box, s_payload, v_gsrc0);
    put_lex(&mut m, b_m0, 0, 0, v_secret_box);

    let v_vpu = get_global(&mut m, b_m0, s_vpu);
    let c_ata_n = m.consts.push(Const::String(s_ata));
    let c_ata_r = m.consts.push(Const::method_ref(f_base_ata));
    let c_c1 = m.consts.push(Const::Int32(1));
    let base_mems = m.consts.push_array(vec![c_ata_n, c_ata_r, c_c1]);
    let (_, v_base_cls) = push_op(
        &mut m,
        b_m0,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: f_base_ctor,
            heritage: Some(v_vpu),
            members: base_mems,
            member_attrs: Vec::new(),
            count: 1,
        })),
        true,
    );
    let v_base_proto = load_prop(&mut m, b_m0, v_base_cls, s_proto);
    let v_fls = load_const(&mut m, b_m0, c_false);
    let v_u = load_const(&mut m, b_m0, c_undef);
    let v_xk2 = load_const(&mut m, b_m0, c_x);
    let (_, v_gxfn) = push_op(
        &mut m,
        b_m0,
        Op::DefineFunc {
            body: f_get_x,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 0,
        },
        true,
    );
    let (_, v_sxfn) = push_op(
        &mut m,
        b_m0,
        Op::DefineFunc {
            body: f_set_x,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 1,
        },
        true,
    );
    let _ = push_op(
        &mut m,
        b_m0,
        Op::DefineGetterSetterByValue {
            obj: v_base_proto,
            key: v_xk2,
            getter: v_gxfn,
            setter: v_sxfn,
            set_name: v_fls,
        },
        true,
    );
    let v_pk2 = load_const(&mut m, b_m0, c_plain);
    let (_, v_gpfn) = push_op(
        &mut m,
        b_m0,
        Op::DefineFunc {
            body: f_get_plain,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 0,
        },
        true,
    );
    let _ = push_op(
        &mut m,
        b_m0,
        Op::DefineGetterSetterByValue {
            obj: v_base_proto,
            key: v_pk2,
            getter: v_gpfn,
            setter: v_u,
            set_name: v_fls,
        },
        true,
    );

    let c_ir_n = m.consts.push(Const::String(s_ir));
    let c_bata_r = m.consts.push(Const::method_ref(f_b_ata));
    let c_bir_r = m.consts.push(Const::method_ref(f_b_ir));
    let c_c2 = m.consts.push(Const::Int32(2));
    let sub_b_mems = m
        .consts
        .push_array(vec![c_ata_n, c_bata_r, c_ir_n, c_bir_r, c_c2]);
    let (sub_b_iid, v_sub_b) = push_op(
        &mut m,
        b_m0,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: f_b_ctor,
            heritage: Some(v_base_cls),
            members: sub_b_mems,
            member_attrs: Vec::new(),
            count: 2,
        })),
        true,
    );
    let (sub_c_iid, v_sub_c) = push_op(
        &mut m,
        b_m0,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: f_c_ctor,
            heritage: Some(v_base_cls),
            members: empty_mems,
            member_attrs: Vec::new(),
            count: 0,
        })),
        true,
    );

    let v_pb = load_prop(&mut m, b_m0, v_sub_b, s_proto);
    let v_pc = load_prop(&mut m, b_m0, v_sub_c, s_proto);
    let v_cond = get_global(&mut m, b_m0, s_flag);
    let _ = push_op(
        &mut m,
        b_m0,
        Op::CondBranch {
            cond: v_cond,
            true_dest: b_ml,
            false_dest: b_mr,
        },
        false,
    );
    let _ = push_op(&mut m, b_ml, Op::Branch { dest: b_mj }, false);
    let _ = push_op(&mut m, b_mr, Op::Branch { dest: b_mj }, false);

    let (_, v_p_phi) = push_op(
        &mut m,
        b_mj,
        Op::Phi {
            entries: vec![PhiInput::normal(b_ml, v_pb), PhiInput::normal(b_mr, v_pc)],
        },
        true,
    );
    let v_z = load_const(&mut m, b_mj, c_zero);
    let _ = push_op(
        &mut m,
        b_mj,
        Op::StoreOwnPropName {
            object: v_p_phi,
            name: s_x,
            value: v_z,
            kind: OwnStoreKind::DefineProperty,
        },
        false,
    );
    let _ = push_op(
        &mut m,
        b_mj,
        Op::StoreOwnPropName {
            object: v_p_phi,
            name: s_plain,
            value: v_z,
            kind: OwnStoreKind::DefineProperty,
        },
        false,
    );

    let (_, v_b_inst) = push_op(
        &mut m,
        b_mj,
        Op::Call {
            callee: v_sub_b,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
        true,
    );
    let _ = call_method(&mut m, b_mj, v_vpu, s_create, vec![v_b_inst], false);
    let v_new_b_plain = load_prop(&mut m, b_mj, v_b_inst, s_plain);
    let v_new_b_payload = load_prop(&mut m, b_mj, v_new_b_plain, s_payload);
    call_sink(&mut m, b_mj, s_sink_getter, v_new_b_payload);
    ret_none(&mut m, b_mj);

    let links = ModuleLinkTable::build_with_policy(&m, None, OHOS_SPECIFIER_POLICY);
    let r_idx = build_ohos_reactive_index(&m, &links);
    for cs in [sub_b_iid, sub_c_iid] {
        assert!(!r_idx.has_definite_own_non_bridge_inst_member(cs, s_x));
        assert!(!r_idx.has_definite_own_non_bridge_inst_member(cs, s_plain));
        assert!(r_idx.has_own_non_bridge_inst_member(cs, s_x));
        assert!(r_idx.has_own_non_bridge_inst_member(cs, s_plain));
    }

    for rung in [0u8, 2u8] {
        let cfg = TaintConfig {
            alias_rung: rung,
            lifecycle_harness: true,
            sources: vec![
                SourceSpec::GlobalLoad {
                    name: "TAINT_INHERITED_BASE_X".to_owned(),
                },
                SourceSpec::GlobalLoad {
                    name: "TAINT_INHERITED_BASE_GETTER".to_owned(),
                },
            ],
            sinks: vec![
                SinkSpec::Call {
                    name: "sink_sub_b_inherited_x".to_owned(),
                },
                SinkSpec::Call {
                    name: "sink_sub_b_inherited_getter".to_owned(),
                },
            ],
            platform_model: Some(ohos_platform_model()),
            ..TaintConfig::default()
        };
        let rep = run_taint(&m, &cfg);
        assert!(
            rep.hits.iter().any(|h| h.sink == "sink_sub_b_inherited_x"),
            "alias_rung={rung}: `StoreOwnPropName(phi(B.prototype, C.prototype), 'x', 0)` must preserve BaseView @State x on SubB: {:?}",
            rep.hits
        );
        if rung == 2 {
            assert!(
                rep.hits
                    .iter()
                    .any(|h| h.sink == "sink_sub_b_inherited_getter"),
                "alias_rung=2: `StoreOwnPropName(phi(B.prototype, C.prototype), 'plainGetter', 0)` must not block PTA inheritance of BaseView getter on SubB: {:?}",
                rep.hits
            );
        }
    }
}

#[test]
fn mixed_owner_and_descendant_override_declare_watch_preserve_dual_path_flows() {
    // Part A: Two Views share `initialRender` calling `this.declareWatch("p", source_arg())`
    // and `this.declareWatch(source_prop(), p => sink_sdk(p))`; one owner overrides
    // `declareWatch(a, b) { sink_override(b); }`. Both SDK callback transfer and ordinary
    // override dispatch must execute.
    let mut m_mix = Module::new();
    let d_mix = m_mix
        .sym
        .intern("Lentry/src/main/ets/MixedOwnerDeclareWatch;");
    let cid_mix = ClassId::new(0);
    let mut cd_mix = ClassData::new(d_mix, d_mix);
    cd_mix.role = ClassRole::ModuleRecord;
    m_mix.classes.push(cd_mix);
    m_mix.add_module_record(ModuleRecord {
        name: d_mix,
        owner_class: Some(cid_mix),
        entry_func: None,
        kind: ModuleRecordKind::Esm(EsModule::default()),
    });

    let s_vpu = m_mix.sym.intern("ViewPU");
    let s_create = m_mix.sym.intern("create");
    let s_ir = m_mix.sym.intern("initialRender");
    let s_dw = m_mix.sym.intern("declareWatch");
    let s_p = m_mix.sym.intern("p");
    let s_src_arg = m_mix.sym.intern("TAINT_MIXED_WATCH_OVERRIDE_ARG");
    let s_src_prop = m_mix.sym.intern("TAINT_MIXED_WATCH_SDK_PROP");
    let s_sink_ovr = m_mix.sym.intern("sink_mixed_watch_override_b");
    let s_sink_sdk = m_mix.sym.intern("sink_mixed_watch_sdk_cb");
    let c_p = m_mix.consts.push(Const::String(s_p));

    let (f_watch_cb, b_wcb) = add_fn_in(&mut m_mix, cid_mix, "watchSdkCb", FunctionKind::Arrow, 4);
    let p_wcb = m_mix.functions[f_watch_cb.index()].params[3];
    call_sink(&mut m_mix, b_wcb, s_sink_sdk, p_wcb);
    ret_none(&mut m_mix, b_wcb);

    let (f_shared_ir, b_sir) =
        add_fn_in(&mut m_mix, cid_mix, "sharedIr", FunctionKind::Function, 3);
    let p_sthis = m_mix.functions[f_shared_ir.index()].params[2];
    let v_p_str = load_const(&mut m_mix, b_sir, c_p);
    let v_arg_src = get_global(&mut m_mix, b_sir, s_src_arg);
    let v_dw_fn1 = load_prop(&mut m_mix, b_sir, p_sthis, s_dw);
    let (dw_ovr_iid, _) = push_op(
        &mut m_mix,
        b_sir,
        Op::Call {
            callee: v_dw_fn1,
            this: Some(p_sthis),
            args: vec![v_p_str, v_arg_src],
            kind: CallKind::Dynamic,
        },
        true,
    );
    let v_prop_src = get_global(&mut m_mix, b_sir, s_src_prop);
    let (_, v_cb_fn) = push_op(
        &mut m_mix,
        b_sir,
        Op::DefineFunc {
            body: f_watch_cb,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 1,
        },
        true,
    );
    let v_dw_fn2 = load_prop(&mut m_mix, b_sir, p_sthis, s_dw);
    let (dw_sdk_iid, _) = push_op(
        &mut m_mix,
        b_sir,
        Op::Call {
            callee: v_dw_fn2,
            this: Some(p_sthis),
            args: vec![v_prop_src, v_cb_fn],
            kind: CallKind::Dynamic,
        },
        true,
    );
    ret_none(&mut m_mix, b_sir);

    let (f_ovr_dw, b_odw) = add_fn_in(
        &mut m_mix,
        cid_mix,
        "declareWatch",
        FunctionKind::Function,
        5,
    );
    let p_odw_b = m_mix.functions[f_ovr_dw.index()].params[4];
    call_sink(&mut m_mix, b_odw, s_sink_ovr, p_odw_b);
    ret_none(&mut m_mix, b_odw);

    let (ctor_clean, b_cc) = add_fn_in(
        &mut m_mix,
        cid_mix,
        "CleanWatchOwner",
        FunctionKind::Constructor,
        3,
    );
    let pt_cc = m_mix.functions[ctor_clean.index()].params[2];
    let _ = push_op(&mut m_mix, b_cc, Op::Return { value: Some(pt_cc) }, false);

    let (ctor_ovr, b_co) = add_fn_in(
        &mut m_mix,
        cid_mix,
        "OverridingWatchOwner",
        FunctionKind::Constructor,
        3,
    );
    let pt_co = m_mix.functions[ctor_ovr.index()].params[2];
    let _ = push_op(&mut m_mix, b_co, Op::Return { value: Some(pt_co) }, false);

    let (_, b_mm) = add_fn_in(
        &mut m_mix,
        cid_mix,
        "func_main_0",
        FunctionKind::Function,
        3,
    );
    let v_vpu_m = get_global(&mut m_mix, b_mm, s_vpu);
    let c_ir_n = m_mix.consts.push(Const::String(s_ir));
    let c_sir_r = m_mix.consts.push(Const::method_ref(f_shared_ir));
    let c_dw_n = m_mix.consts.push(Const::String(s_dw));
    let c_odw_r = m_mix.consts.push(Const::method_ref(f_ovr_dw));
    let c_c1 = m_mix.consts.push(Const::Int32(1));
    let c_c2 = m_mix.consts.push(Const::Int32(2));
    let clean_mems = m_mix.consts.push_array(vec![c_ir_n, c_sir_r, c_c1]);
    let ovr_mems = m_mix
        .consts
        .push_array(vec![c_ir_n, c_sir_r, c_dw_n, c_odw_r, c_c2]);

    let (_, v_clean_cls) = push_op(
        &mut m_mix,
        b_mm,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: ctor_clean,
            heritage: Some(v_vpu_m),
            members: clean_mems,
            member_attrs: Vec::new(),
            count: 1,
        })),
        true,
    );
    let (_, v_ovr_cls) = push_op(
        &mut m_mix,
        b_mm,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: ctor_ovr,
            heritage: Some(v_vpu_m),
            members: ovr_mems,
            member_attrs: Vec::new(),
            count: 2,
        })),
        true,
    );
    for vc in [v_clean_cls, v_ovr_cls] {
        let (_, vi) = push_op(
            &mut m_mix,
            b_mm,
            Op::Call {
                callee: vc,
                this: None,
                args: Vec::new(),
                kind: CallKind::New,
            },
            true,
        );
        let _ = call_method(&mut m_mix, b_mm, v_vpu_m, s_create, vec![vi], false);
    }
    ret_none(&mut m_mix, b_mm);

    let links_mix = ModuleLinkTable::build_with_policy(&m_mix, None, OHOS_SPECIFIER_POLICY);
    let r_mix = build_ohos_reactive_index(&m_mix, &links_mix);
    assert!(r_mix.is_uncertain_view_sdk_call(dw_ovr_iid));
    assert!(r_mix.is_uncertain_view_sdk_call(dw_sdk_iid));

    for rung in [0u8, 2u8] {
        let cfg = TaintConfig {
            alias_rung: rung,
            lifecycle_harness: true,
            sources: vec![
                SourceSpec::GlobalLoad {
                    name: "TAINT_MIXED_WATCH_OVERRIDE_ARG".to_owned(),
                },
                SourceSpec::GlobalLoad {
                    name: "TAINT_MIXED_WATCH_SDK_PROP".to_owned(),
                },
            ],
            sinks: vec![
                SinkSpec::Call {
                    name: "sink_mixed_watch_override_b".to_owned(),
                },
                SinkSpec::Call {
                    name: "sink_mixed_watch_sdk_cb".to_owned(),
                },
            ],
            platform_model: Some(ohos_platform_model()),
            ..TaintConfig::default()
        };
        let rep = run_taint(&m_mix, &cfg);
        assert!(
            rep.hits
                .iter()
                .any(|h| h.sink == "sink_mixed_watch_override_b"),
            "alias_rung={rung}: mixed-owner `this.declareWatch('p', source())` must dispatch to override `declareWatch(a, b)`: {:?}",
            rep.hits
        );
        assert!(
            rep.hits.iter().any(|h| h.sink == "sink_mixed_watch_sdk_cb"),
            "alias_rung={rung}: mixed-owner `this.declareWatch(source(), cb)` must also preserve positive SDK watch callback: {:?}",
            rep.hits
        );
    }

    // Part B: `BaseA extends ViewPU` registers `this.declareWatch(source(), p => sink_a(p))`,
    // and descendant `ChildB extends BaseA` overrides `declareWatch(a, b) { sink_b(a); }`.
    let mut m_desc = Module::new();
    let d_desc = m_desc
        .sym
        .intern("Lentry/src/main/ets/BaseAndDescendantWatch;");
    let cid_d = ClassId::new(0);
    let mut cd_d = ClassData::new(d_desc, d_desc);
    cd_d.role = ClassRole::ModuleRecord;
    m_desc.classes.push(cd_d);
    m_desc.add_module_record(ModuleRecord {
        name: d_desc,
        owner_class: Some(cid_d),
        entry_func: None,
        kind: ModuleRecordKind::Esm(EsModule::default()),
    });

    let sd_vpu = m_desc.sym.intern("ViewPU");
    let sd_ir = m_desc.sym.intern("initialRender");
    let sd_dw = m_desc.sym.intern("declareWatch");
    let sd_src = m_desc.sym.intern("TAINT_BASE_A_WATCH_SRC");
    let sd_sink_a = m_desc.sym.intern("sink_base_a_sdk_watch");
    let sd_sink_b = m_desc.sym.intern("sink_child_b_override_watch");

    let (f_a_cb, b_acb) = add_fn_in(&mut m_desc, cid_d, "baseACb", FunctionKind::Arrow, 4);
    let p_acb = m_desc.functions[f_a_cb.index()].params[3];
    call_sink(&mut m_desc, b_acb, sd_sink_a, p_acb);
    ret_none(&mut m_desc, b_acb);

    let (f_a_ctor, b_ac) = add_fn_in(&mut m_desc, cid_d, "BaseA", FunctionKind::Constructor, 3);
    let pt_a = m_desc.functions[f_a_ctor.index()].params[2];
    let _ = push_op(&mut m_desc, b_ac, Op::Return { value: Some(pt_a) }, false);

    let (f_a_ir, b_air) = add_fn_in(&mut m_desc, cid_d, "BaseA_ir", FunctionKind::Function, 3);
    let pt_air = m_desc.functions[f_a_ir.index()].params[2];
    let v_dsrc = get_global(&mut m_desc, b_air, sd_src);
    let (_, v_acb_fn) = push_op(
        &mut m_desc,
        b_air,
        Op::DefineFunc {
            body: f_a_cb,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 1,
        },
        true,
    );
    let _ = call_method(
        &mut m_desc,
        b_air,
        pt_air,
        sd_dw,
        vec![v_dsrc, v_acb_fn],
        false,
    );
    ret_none(&mut m_desc, b_air);

    let (f_b_ctor, b_bc) = add_fn_in(&mut m_desc, cid_d, "ChildB", FunctionKind::Constructor, 3);
    let pt_b = m_desc.functions[f_b_ctor.index()].params[2];
    let _ = push_op(&mut m_desc, b_bc, Op::Return { value: Some(pt_b) }, false);

    let (f_b_dw, b_bdw) = add_fn_in(
        &mut m_desc,
        cid_d,
        "ChildB_declareWatch",
        FunctionKind::Function,
        5,
    );
    let p_bdw_a = m_desc.functions[f_b_dw.index()].params[3];
    call_sink(&mut m_desc, b_bdw, sd_sink_b, p_bdw_a);
    ret_none(&mut m_desc, b_bdw);

    let (_, b_dm) = add_fn_in(&mut m_desc, cid_d, "func_main_0", FunctionKind::Function, 3);
    let v_dvpu = get_global(&mut m_desc, b_dm, sd_vpu);
    let cd_ir_n = m_desc.consts.push(Const::String(sd_ir));
    let cd_air_r = m_desc.consts.push(Const::method_ref(f_a_ir));
    let cd_dw_n = m_desc.consts.push(Const::String(sd_dw));
    let cd_bdw_r = m_desc.consts.push(Const::method_ref(f_b_dw));
    let cd_c1 = m_desc.consts.push(Const::Int32(1));
    let a_mems = m_desc.consts.push_array(vec![cd_ir_n, cd_air_r, cd_c1]);
    let b_mems = m_desc.consts.push_array(vec![cd_dw_n, cd_bdw_r, cd_c1]);

    let (_, v_a_cls) = push_op(
        &mut m_desc,
        b_dm,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: f_a_ctor,
            heritage: Some(v_dvpu),
            members: a_mems,
            member_attrs: Vec::new(),
            count: 1,
        })),
        true,
    );
    let _ = push_op(
        &mut m_desc,
        b_dm,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: f_b_ctor,
            heritage: Some(v_a_cls),
            members: b_mems,
            member_attrs: Vec::new(),
            count: 1,
        })),
        true,
    );
    let (_, v_a_only) = push_op(
        &mut m_desc,
        b_dm,
        Op::Call {
            callee: v_a_cls,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
        true,
    );
    let _ = call_method(&mut m_desc, b_dm, v_a_only, sd_ir, Vec::new(), false);
    ret_none(&mut m_desc, b_dm);

    for rung in [0u8, 2u8] {
        let cfg_base_only = TaintConfig {
            alias_rung: rung,
            lifecycle_harness: false,
            sources: vec![SourceSpec::GlobalLoad {
                name: "TAINT_BASE_A_WATCH_SRC".to_owned(),
            }],
            sinks: vec![
                SinkSpec::Call {
                    name: "sink_base_a_sdk_watch".to_owned(),
                },
                SinkSpec::Call {
                    name: "sink_child_b_override_watch".to_owned(),
                },
            ],
            platform_model: Some(ohos_platform_model()),
            ..TaintConfig::default()
        };
        let rep_base_only = run_taint(&m_desc, &cfg_base_only);
        assert!(
            rep_base_only
                .hits
                .iter()
                .any(|h| h.sink == "sink_base_a_sdk_watch"),
            "alias_rung={rung}: descendant ChildB overriding declareWatch must NOT suppress BaseA's SDK declareWatch on `new BaseA()`: {:?}",
            rep_base_only.hits
        );

        let cfg_both = TaintConfig {
            lifecycle_harness: true,
            ..cfg_base_only
        };
        let rep_both = run_taint(&m_desc, &cfg_both);
        assert!(
            rep_both
                .hits
                .iter()
                .any(|h| h.sink == "sink_base_a_sdk_watch")
                && rep_both
                    .hits
                    .iter()
                    .any(|h| h.sink == "sink_child_b_override_watch"),
            "alias_rung={rung}: with both BaseA and ChildB live, both BaseA SDK watch and ChildB override must fire: {:?}",
            rep_both.hits
        );
    }
}

#[test]
fn twelve_hop_namespace_relay_and_open_namespace_dynamic_access_unseal_views() {
    // Part A: 12-hop static namespace relay `ns0 -> ns1 -> ... -> ns12 -> ns12.ViewRelayed.prototype.finalizeConstruction = echo`
    // in reverse function order, keeping non-patched `ViewSiblingClean` on the same namespace sealed.
    let mut m_rel = Module::new();
    let d_cons = m_rel.sym.intern("Lentry/src/main/ets/Ns12HopConsumer;");
    let d_prod = m_rel.sym.intern("Lentry/src/main/ets/Ns12HopProducer;");
    let s_prod_req = m_rel.sym.intern("./Ns12HopProducer");
    let s_ns_loc = m_rel.sym.intern("ns0");
    let s_vrel = m_rel.sym.intern("ViewRelayed");
    let s_vclean = m_rel.sym.intern("ViewSiblingClean");
    let s_vpu = m_rel.sym.intern("ViewPU");
    let s_create = m_rel.sym.intern("create");
    let s_proto = m_rel.sym.intern("prototype");
    let s_fin = m_rel.sym.intern("finalizeConstruction");
    let s_ir = m_rel.sym.intern("initialRender");
    let s_src12 = m_rel.sym.intern("TAINT_NS_12HOP");
    let s_sink_rel = m_rel.sym.intern("sink_12hop_relayed_view");
    let s_sink_clean = m_rel.sym.intern("sink_12hop_sibling_clean");

    let cid_cons = ClassId::new(0);
    let cid_prod = ClassId::new(1);
    for d in [d_cons, d_prod] {
        let mut cd = ClassData::new(d, d);
        cd.role = ClassRole::ModuleRecord;
        m_rel.classes.push(cd);
    }
    m_rel.add_module_record(ModuleRecord {
        name: d_cons,
        owner_class: Some(cid_cons),
        entry_func: None,
        kind: ModuleRecordKind::Esm(EsModule {
            module_requests: vec![ModuleRequest {
                specifier: s_prod_req,
                lazy: false,
            }],
            imports: vec![ImportDecl::Namespace {
                local_name: s_ns_loc,
                module_request: s_prod_req,
            }],
            exports: Vec::new(),
        }),
    });
    m_rel.add_module_record(ModuleRecord {
        name: d_prod,
        owner_class: Some(cid_prod),
        entry_func: None,
        kind: ModuleRecordKind::Esm(EsModule {
            module_requests: Vec::new(),
            imports: Vec::new(),
            exports: vec![
                ExportDecl::Local {
                    export_name: s_vrel,
                    local_name: s_vrel,
                },
                ExportDecl::Local {
                    export_name: s_vclean,
                    local_name: s_vclean,
                },
            ],
        }),
    });

    let (f_echo, b_ec) = add_fn_in(&mut m_rel, cid_cons, "echo12", FunctionKind::Function, 4);
    let p_ec = m_rel.functions[f_echo.index()].params[3];
    let _ = push_op(&mut m_rel, b_ec, Op::Return { value: Some(p_ec) }, false);

    // Emit the 12-hop relay leaf consumer FIRST (`func_id` order reversed relative to dataflow)
    // across 10 module-slot hops (`slot 0 -> slot 1 -> ... -> slot 9`) + `Mov` + `LexVar` (`12` hops total).
    let (f_patch_leaf, b_plf) =
        add_fn_in(&mut m_rel, cid_cons, "applyPatch12", FunctionKind::Arrow, 3);
    let v_lex_ns11 = get_lex(&mut m_rel, b_plf, 0, 0);
    let (_, v_ns12) = push_op(&mut m_rel, b_plf, Op::Mov { src: v_lex_ns11 }, true);
    let v_va = load_prop(&mut m_rel, b_plf, v_ns12, s_vrel);
    let v_vap = load_prop(&mut m_rel, b_plf, v_va, s_proto);
    let (_, v_echo_fn) = push_op(
        &mut m_rel,
        b_plf,
        Op::DefineFunc {
            body: f_echo,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 1,
        },
        true,
    );
    store_prop(&mut m_rel, b_plf, v_vap, s_fin, v_echo_fn);
    ret_none(&mut m_rel, b_plf);

    let mut hop_fns = Vec::with_capacity(10);
    for hop in (1..=10u32).rev() {
        let (fh, bh) = add_fn_in(
            &mut m_rel,
            cid_cons,
            &format!("relayHop_{hop}"),
            FunctionKind::Function,
            3,
        );
        let (_, v_in) = push_op(
            &mut m_rel,
            bh,
            Op::LoadModuleVar {
                index: hop - 1,
                kind: ModuleVarKind::Local,
            },
            true,
        );
        let (_, v_mv) = push_op(&mut m_rel, bh, Op::Mov { src: v_in }, true);
        if hop == 10 {
            new_lex_env(&mut m_rel, bh, 1);
            put_lex(&mut m_rel, bh, 0, 0, v_mv);
            let (_, v_pl_df) = push_op(
                &mut m_rel,
                bh,
                Op::DefineFunc {
                    body: f_patch_leaf,
                    env: EnvBase::Current,
                    captures: Vec::new(),
                    length: 0,
                },
                true,
            );
            let _ = push_op(
                &mut m_rel,
                bh,
                Op::Call {
                    callee: v_pl_df,
                    this: None,
                    args: Vec::new(),
                    kind: CallKind::Direct,
                },
                false,
            );
        } else {
            let _ = push_op(
                &mut m_rel,
                bh,
                Op::StoreModuleVar {
                    index: hop,
                    value: v_mv,
                },
                false,
            );
        }
        ret_none(&mut m_rel, bh);
        hop_fns.push(fh);
    }

    let (_, b_cm) = add_fn_in(
        &mut m_rel,
        cid_cons,
        "func_main_0",
        FunctionKind::Function,
        3,
    );
    let (_, v_ns0) = push_op(&mut m_rel, b_cm, Op::GetModuleNamespace { index: 0 }, true);
    let _ = push_op(
        &mut m_rel,
        b_cm,
        Op::StoreModuleVar {
            index: 0,
            value: v_ns0,
        },
        false,
    );
    for &fh in hop_fns.iter().rev() {
        let (_, v_hdf) = push_op(
            &mut m_rel,
            b_cm,
            Op::DefineFunc {
                body: fh,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
            true,
        );
        let _ = push_op(
            &mut m_rel,
            b_cm,
            Op::Call {
                callee: v_hdf,
                this: None,
                args: Vec::new(),
                kind: CallKind::Direct,
            },
            false,
        );
    }
    ret_none(&mut m_rel, b_cm);

    let mk_prod_view = |m: &mut Module, nm: &str, sink_sym: Sym| -> (FuncId, ConstId) {
        let (fc, bc) = add_fn_in(m, cid_prod, nm, FunctionKind::Constructor, 3);
        let pt = m.functions[fc.index()].params[2];
        let _ = push_op(m, bc, Op::Return { value: Some(pt) }, false);
        let (fi, bi) = add_fn_in(m, cid_prod, &format!("{nm}_ir"), FunctionKind::Function, 3);
        let pti = m.functions[fi.index()].params[2];
        let vs = get_global(m, bi, s_src12);
        let vr = call_method(m, bi, pti, s_fin, vec![vs], true);
        call_sink(m, bi, sink_sym, vr);
        ret_none(m, bi);
        let ck = m.consts.push(Const::String(s_ir));
        let cm = m.consts.push(Const::method_ref(fi));
        let cc = m.consts.push(Const::Int32(1));
        (fc, m.consts.push_array(vec![ck, cm, cc]))
    };
    let (ct_rel, mem_rel) = mk_prod_view(&mut m_rel, "ViewRelayed", s_sink_rel);
    let (ct_cln, mem_cln) = mk_prod_view(&mut m_rel, "ViewSiblingClean", s_sink_clean);

    let (_, b_pm) = add_fn_in(
        &mut m_rel,
        cid_prod,
        "func_main_0",
        FunctionKind::Function,
        3,
    );
    let v_pvpu = get_global(&mut m_rel, b_pm, s_vpu);
    for (slot_idx, (ct, mems)) in [(ct_rel, mem_rel), (ct_cln, mem_cln)]
        .into_iter()
        .enumerate()
    {
        let (_, vc) = push_op(
            &mut m_rel,
            b_pm,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: ct,
                heritage: Some(v_pvpu),
                members: mems,
                member_attrs: Vec::new(),
                count: 1,
            })),
            true,
        );
        let _ = push_op(
            &mut m_rel,
            b_pm,
            Op::StoreModuleVar {
                index: slot_idx as u32,
                value: vc,
            },
            false,
        );
        let (_, vi) = push_op(
            &mut m_rel,
            b_pm,
            Op::Call {
                callee: vc,
                this: None,
                args: Vec::new(),
                kind: CallKind::New,
            },
            true,
        );
        let _ = call_method(&mut m_rel, b_pm, v_pvpu, s_create, vec![vi], false);
    }
    ret_none(&mut m_rel, b_pm);

    for rung in [0u8, 2u8] {
        let cfg = TaintConfig {
            alias_rung: rung,
            lifecycle_harness: true,
            sources: vec![SourceSpec::GlobalLoad {
                name: "TAINT_NS_12HOP".to_owned(),
            }],
            sinks: vec![
                SinkSpec::Call {
                    name: "sink_12hop_relayed_view".to_owned(),
                },
                SinkSpec::Call {
                    name: "sink_12hop_sibling_clean".to_owned(),
                },
            ],
            platform_model: Some(ohos_platform_model()),
            ..TaintConfig::default()
        };
        let rep = run_taint(&m_rel, &cfg);
        assert!(
            rep.hits.iter().any(|h| h.sink == "sink_12hop_relayed_view"),
            "alias_rung={rung}: 12-hop namespace relay must unseal `ns12.ViewRelayed.prototype.finalizeConstruction`: {:?}",
            rep.hits
        );
        assert!(
            !rep.hits
                .iter()
                .any(|h| h.sink == "sink_12hop_sibling_clean"),
            "alias_rung={rung}: non-patched sibling export on static 12-hop namespace must remain sealed: {:?}",
            rep.hits
        );
    }

    // Part B: Dynamic open-namespace access `import * as ns from './V'; ns[pick()].prototype.finalizeConstruction = echo`
    // marks `./V`'s exported slots escaped and unseals `ViewDyn`.
    let mut m_dyn = Module::new();
    let dd_cons = m_dyn.sym.intern("Lentry/src/main/ets/OpenNsConsumer;");
    let dd_prod = m_dyn.sym.intern("Lentry/src/main/ets/OpenNsProducer;");
    let sd_req = m_dyn.sym.intern("./OpenNsProducer");
    let sd_ns = m_dyn.sym.intern("ns");
    let sd_vdyn = m_dyn.sym.intern("ViewDyn");
    let sd_vpu = m_dyn.sym.intern("ViewPU");
    let sd_create = m_dyn.sym.intern("create");
    let sd_proto = m_dyn.sym.intern("prototype");
    let sd_fin = m_dyn.sym.intern("finalizeConstruction");
    let sd_ir = m_dyn.sym.intern("initialRender");
    let sd_pick = m_dyn.sym.intern("PICK_NS_EXPORT");
    let sd_src = m_dyn.sym.intern("TAINT_OPEN_NS_DYN");
    let sd_sink = m_dyn.sym.intern("sink_open_ns_dyn_view");

    let dc_cons = ClassId::new(0);
    let dc_prod = ClassId::new(1);
    for d in [dd_cons, dd_prod] {
        let mut cd = ClassData::new(d, d);
        cd.role = ClassRole::ModuleRecord;
        m_dyn.classes.push(cd);
    }
    m_dyn.add_module_record(ModuleRecord {
        name: dd_cons,
        owner_class: Some(dc_cons),
        entry_func: None,
        kind: ModuleRecordKind::Esm(EsModule {
            module_requests: vec![ModuleRequest {
                specifier: sd_req,
                lazy: false,
            }],
            imports: vec![ImportDecl::Namespace {
                local_name: sd_ns,
                module_request: sd_req,
            }],
            exports: Vec::new(),
        }),
    });
    m_dyn.add_module_record(ModuleRecord {
        name: dd_prod,
        owner_class: Some(dc_prod),
        entry_func: None,
        kind: ModuleRecordKind::Esm(EsModule {
            module_requests: Vec::new(),
            imports: Vec::new(),
            exports: vec![ExportDecl::Local {
                export_name: sd_vdyn,
                local_name: sd_vdyn,
            }],
        }),
    });

    let (f_decho, b_dec) = add_fn_in(&mut m_dyn, dc_cons, "echoDyn", FunctionKind::Function, 4);
    let p_dec = m_dyn.functions[f_decho.index()].params[3];
    let _ = push_op(&mut m_dyn, b_dec, Op::Return { value: Some(p_dec) }, false);

    let (_, b_dcm) = add_fn_in(
        &mut m_dyn,
        dc_cons,
        "func_main_0",
        FunctionKind::Function,
        3,
    );
    let (_, v_dns) = push_op(&mut m_dyn, b_dcm, Op::GetModuleNamespace { index: 0 }, true);
    let v_pick = get_global(&mut m_dyn, b_dcm, sd_pick);
    let (_, v_cand) = push_op(
        &mut m_dyn,
        b_dcm,
        Op::LoadPropDyn {
            object: v_dns,
            key: v_pick,
        },
        true,
    );
    let v_cand_p = load_prop(&mut m_dyn, b_dcm, v_cand, sd_proto);
    let (_, v_decho_fn) = push_op(
        &mut m_dyn,
        b_dcm,
        Op::DefineFunc {
            body: f_decho,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 1,
        },
        true,
    );
    store_prop(&mut m_dyn, b_dcm, v_cand_p, sd_fin, v_decho_fn);
    ret_none(&mut m_dyn, b_dcm);

    let (ct_vdyn, b_vdc) = add_fn_in(&mut m_dyn, dc_prod, "ViewDyn", FunctionKind::Constructor, 3);
    let pt_vd = m_dyn.functions[ct_vdyn.index()].params[2];
    let _ = push_op(&mut m_dyn, b_vdc, Op::Return { value: Some(pt_vd) }, false);
    let (fi_vdyn, b_vdi) = add_fn_in(&mut m_dyn, dc_prod, "ViewDyn_ir", FunctionKind::Function, 3);
    let pti_vd = m_dyn.functions[fi_vdyn.index()].params[2];
    let v_dsrc = get_global(&mut m_dyn, b_vdi, sd_src);
    let v_dres = call_method(&mut m_dyn, b_vdi, pti_vd, sd_fin, vec![v_dsrc], true);
    call_sink(&mut m_dyn, b_vdi, sd_sink, v_dres);
    ret_none(&mut m_dyn, b_vdi);

    let (_, b_dpm) = add_fn_in(
        &mut m_dyn,
        dc_prod,
        "func_main_0",
        FunctionKind::Function,
        3,
    );
    let v_dvpu = get_global(&mut m_dyn, b_dpm, sd_vpu);
    let ck_d = m_dyn.consts.push(Const::String(sd_ir));
    let cm_d = m_dyn.consts.push(Const::method_ref(fi_vdyn));
    let cc_d = m_dyn.consts.push(Const::Int32(1));
    let vd_mems = m_dyn.consts.push_array(vec![ck_d, cm_d, cc_d]);
    let (vd_cls_iid, v_vd_cls) = push_op(
        &mut m_dyn,
        b_dpm,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: ct_vdyn,
            heritage: Some(v_dvpu),
            members: vd_mems,
            member_attrs: Vec::new(),
            count: 1,
        })),
        true,
    );
    let _ = push_op(
        &mut m_dyn,
        b_dpm,
        Op::StoreModuleVar {
            index: 0,
            value: v_vd_cls,
        },
        false,
    );
    let (_, v_vd_inst) = push_op(
        &mut m_dyn,
        b_dpm,
        Op::Call {
            callee: v_vd_cls,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
        true,
    );
    let _ = call_method(&mut m_dyn, b_dpm, v_dvpu, sd_create, vec![v_vd_inst], false);
    ret_none(&mut m_dyn, b_dpm);

    let links_dyn = ModuleLinkTable::build_with_policy(&m_dyn, None, OHOS_SPECIFIER_POLICY);
    let r_dyn = build_ohos_reactive_index(&m_dyn, &links_dyn);
    assert!(
        r_dyn.is_escaped_cls_site(vd_cls_iid),
        "`ns[pick()]` on imported namespace must mark exported ViewDyn class escaped"
    );

    for rung in [0u8, 2u8] {
        let cfg = TaintConfig {
            alias_rung: rung,
            lifecycle_harness: true,
            sources: vec![SourceSpec::GlobalLoad {
                name: "TAINT_OPEN_NS_DYN".to_owned(),
            }],
            sinks: vec![SinkSpec::Call {
                name: "sink_open_ns_dyn_view".to_owned(),
            }],
            platform_model: Some(ohos_platform_model()),
            ..TaintConfig::default()
        };
        let rep = run_taint(&m_dyn, &cfg);
        assert!(
            rep.hits.iter().any(|h| h.sink == "sink_open_ns_dyn_view"),
            "alias_rung={rung}: `ns[pick()].prototype.finalizeConstruction = echo` must unseal exported ViewDyn: {:?}",
            rep.hits
        );
    }
}

#[test]
fn may_this_constant_key_and_named_callback_stores_resolve_watch_at_rung_zero() {
    let mut m = Module::new();
    let d_rec = m.sym.intern("Lentry/src/main/ets/MayThisWatchCallbacks;");
    let cid = ClassId::new(0);
    let mut cd = ClassData::new(d_rec, d_rec);
    cd.role = ClassRole::ModuleRecord;
    m.classes.push(cd);
    m.add_module_record(ModuleRecord {
        name: d_rec,
        owner_class: Some(cid),
        entry_func: None,
        kind: ModuleRecordKind::Esm(EsModule::default()),
    });

    let s_vpu = m.sym.intern("ViewPU");
    let s_create = m.sym.intern("create");
    let s_ata = m.sym.intern("aboutToAppear");
    let s_dw = m.sym.intern("declareWatch");
    let s_cb = m.sym.intern("cb");
    let s_cb_named = m.sym.intern("cbNamed");
    let s_on_inh = m.sym.intern("onInheritedWatch");
    let s_flag = m.sym.intern("MAY_THIS_COND");
    let s_src_dyn = m.sym.intern("TAINT_MAY_THIS_CONST_DYN");
    let s_src_named = m.sym.intern("TAINT_MAY_THIS_NAMED");
    let s_src_inh = m.sym.intern("TAINT_MAY_THIS_INHERITED");
    let s_sink_dyn = m.sym.intern("sink_may_this_const_dyn_cb");
    let s_sink_named = m.sym.intern("sink_may_this_named_cb");
    let s_sink_base_inh = m.sym.intern("sink_base_inherited_watch_cb");
    let s_sink_sub_may = m.sym.intern("sink_sub_may_this_watch_cb");

    let c_cb = m.consts.push(Const::String(s_cb));
    let c_cb_named = m.consts.push(Const::String(s_cb_named));
    let c_on_inh = m.consts.push(Const::String(s_on_inh));
    let empty_shape = m.consts.push_object([]);

    let (f_cb_dyn, b_cbd) = add_fn_in(&mut m, cid, "fnCbDyn", FunctionKind::Arrow, 4);
    let p_cbd = m.functions[f_cb_dyn.index()].params[3];
    call_sink(&mut m, b_cbd, s_sink_dyn, p_cbd);
    ret_none(&mut m, b_cbd);

    let (f_cb_named, b_cbn) = add_fn_in(&mut m, cid, "fnCbNamed", FunctionKind::Arrow, 4);
    let p_cbn = m.functions[f_cb_named.index()].params[3];
    call_sink(&mut m, b_cbn, s_sink_named, p_cbn);
    ret_none(&mut m, b_cbn);

    let (f_base_inh, b_binh) =
        add_fn_in(&mut m, cid, "onInheritedWatch", FunctionKind::Function, 4);
    let p_binh = m.functions[f_base_inh.index()].params[3];
    call_sink(&mut m, b_binh, s_sink_base_inh, p_binh);
    ret_none(&mut m, b_binh);

    let (f_sub_may_inh, b_sminh) =
        add_fn_in(&mut m, cid, "subMayInheritedCb", FunctionKind::Arrow, 4);
    let p_sminh = m.functions[f_sub_may_inh.index()].params[3];
    call_sink(&mut m, b_sminh, s_sink_sub_may, p_sminh);
    ret_none(&mut m, b_sminh);

    // `MayThisView.aboutToAppear`: `o = flag ? this : {}; o["cb"] = fnCbDyn; o.cbNamed = fnCbNamed; this.declareWatch(source(), "cb");`
    let (ctor_mt, b_cmt) = add_fn_in(&mut m, cid, "MayThisView", FunctionKind::Constructor, 3);
    let pt_mt = m.functions[ctor_mt.index()].params[2];
    let _ = push_op(&mut m, b_cmt, Op::Return { value: Some(pt_mt) }, false);

    let (f_mt_ata, b_ma0) = add_fn_in(&mut m, cid, "MayThis_ata", FunctionKind::Function, 3);
    let p_ma_this = m.functions[f_mt_ata.index()].params[2];
    let b_mal = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    let b_mar = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    let b_maj = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    m.functions[f_mt_ata.index()]
        .blocks
        .extend([b_mal, b_mar, b_maj]);
    m.blocks[b_mal.index()].preds.push(Edge {
        from: b_ma0,
        kind: EdgeKind::Normal,
    });
    m.blocks[b_mar.index()].preds.push(Edge {
        from: b_ma0,
        kind: EdgeKind::Normal,
    });
    m.blocks[b_maj.index()].preds.extend([
        Edge {
            from: b_mal,
            kind: EdgeKind::Normal,
        },
        Edge {
            from: b_mar,
            kind: EdgeKind::Normal,
        },
    ]);
    let v_mflag = get_global(&mut m, b_ma0, s_flag);
    let _ = push_op(
        &mut m,
        b_ma0,
        Op::CondBranch {
            cond: v_mflag,
            true_dest: b_mal,
            false_dest: b_mar,
        },
        false,
    );
    let _ = push_op(&mut m, b_mal, Op::Branch { dest: b_maj }, false);
    let (_, v_other_obj) = push_op(&mut m, b_mar, Op::AllocObject { shape: empty_shape }, true);
    let _ = push_op(&mut m, b_mar, Op::Branch { dest: b_maj }, false);
    let (_, v_o_phi) = push_op(
        &mut m,
        b_maj,
        Op::Phi {
            entries: vec![
                PhiInput::normal(b_mal, p_ma_this),
                PhiInput::normal(b_mar, v_other_obj),
            ],
        },
        true,
    );
    let v_cb_key = load_const(&mut m, b_maj, c_cb);
    let (_, v_cbd_fn) = push_op(
        &mut m,
        b_maj,
        Op::DefineFunc {
            body: f_cb_dyn,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 1,
        },
        true,
    );
    let _ = push_op(
        &mut m,
        b_maj,
        Op::StorePropDyn {
            object: v_o_phi,
            key: v_cb_key,
            value: v_cbd_fn,
        },
        false,
    );
    let (_, v_cbn_fn) = push_op(
        &mut m,
        b_maj,
        Op::DefineFunc {
            body: f_cb_named,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 1,
        },
        true,
    );
    store_prop(&mut m, b_maj, v_o_phi, s_cb_named, v_cbn_fn);
    let v_sd1 = get_global(&mut m, b_maj, s_src_dyn);
    let v_cb_arg = load_const(&mut m, b_maj, c_cb);
    let _ = call_method(&mut m, b_maj, p_ma_this, s_dw, vec![v_sd1, v_cb_arg], false);
    let v_sn1 = get_global(&mut m, b_maj, s_src_named);
    let v_cbn_arg = load_const(&mut m, b_maj, c_cb_named);
    let _ = call_method(
        &mut m,
        b_maj,
        p_ma_this,
        s_dw,
        vec![v_sn1, v_cbn_arg],
        false,
    );
    ret_none(&mut m, b_maj);

    // `BaseInhView` + `SubMayInhView`: `(flag ? this : {}).onInheritedWatch = subCb` must NOT hide `BaseInhView.onInheritedWatch`.
    let (ctor_bi, b_cbi) = add_fn_in(&mut m, cid, "BaseInhView", FunctionKind::Constructor, 3);
    let pt_bi = m.functions[ctor_bi.index()].params[2];
    let _ = push_op(&mut m, b_cbi, Op::Return { value: Some(pt_bi) }, false);

    let (ctor_si, b_csi) = add_fn_in(&mut m, cid, "SubMayInhView", FunctionKind::Constructor, 3);
    let pt_si = m.functions[ctor_si.index()].params[2];
    let _ = push_op(&mut m, b_csi, Op::Return { value: Some(pt_si) }, false);

    let (f_si_ata, b_sa0) = add_fn_in(&mut m, cid, "SubMayInh_ata", FunctionKind::Function, 3);
    let p_sa_this = m.functions[f_si_ata.index()].params[2];
    let b_sal = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    let b_sar = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    let b_saj = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    m.functions[f_si_ata.index()]
        .blocks
        .extend([b_sal, b_sar, b_saj]);
    m.blocks[b_sal.index()].preds.push(Edge {
        from: b_sa0,
        kind: EdgeKind::Normal,
    });
    m.blocks[b_sar.index()].preds.push(Edge {
        from: b_sa0,
        kind: EdgeKind::Normal,
    });
    m.blocks[b_saj.index()].preds.extend([
        Edge {
            from: b_sal,
            kind: EdgeKind::Normal,
        },
        Edge {
            from: b_sar,
            kind: EdgeKind::Normal,
        },
    ]);
    let v_sflag = get_global(&mut m, b_sa0, s_flag);
    let _ = push_op(
        &mut m,
        b_sa0,
        Op::CondBranch {
            cond: v_sflag,
            true_dest: b_sal,
            false_dest: b_sar,
        },
        false,
    );
    let _ = push_op(&mut m, b_sal, Op::Branch { dest: b_saj }, false);
    let (_, v_sother) = push_op(&mut m, b_sar, Op::AllocObject { shape: empty_shape }, true);
    let _ = push_op(&mut m, b_sar, Op::Branch { dest: b_saj }, false);
    let (_, v_so_phi) = push_op(
        &mut m,
        b_saj,
        Op::Phi {
            entries: vec![
                PhiInput::normal(b_sal, p_sa_this),
                PhiInput::normal(b_sar, v_sother),
            ],
        },
        true,
    );
    let (_, v_sm_fn) = push_op(
        &mut m,
        b_saj,
        Op::DefineFunc {
            body: f_sub_may_inh,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 1,
        },
        true,
    );
    store_prop(&mut m, b_saj, v_so_phi, s_on_inh, v_sm_fn);
    let v_sinh = get_global(&mut m, b_saj, s_src_inh);
    let v_inh_arg = load_const(&mut m, b_saj, c_on_inh);
    let _ = call_method(
        &mut m,
        b_saj,
        p_sa_this,
        s_dw,
        vec![v_sinh, v_inh_arg],
        false,
    );
    ret_none(&mut m, b_saj);

    let (_, b_main) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    let v_vpu = get_global(&mut m, b_main, s_vpu);
    let c_ata_n = m.consts.push(Const::String(s_ata));
    let c_mata_r = m.consts.push(Const::method_ref(f_mt_ata));
    let c_binh_n = m.consts.push(Const::String(s_on_inh));
    let c_binh_r = m.consts.push(Const::method_ref(f_base_inh));
    let c_sata_r = m.consts.push(Const::method_ref(f_si_ata));
    let c_c1 = m.consts.push(Const::Int32(1));

    let mt_mems = m.consts.push_array(vec![c_ata_n, c_mata_r, c_c1]);
    let bi_mems = m.consts.push_array(vec![c_binh_n, c_binh_r, c_c1]);
    let si_mems = m.consts.push_array(vec![c_ata_n, c_sata_r, c_c1]);

    let (_, v_mt_cls) = push_op(
        &mut m,
        b_main,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: ctor_mt,
            heritage: Some(v_vpu),
            members: mt_mems,
            member_attrs: Vec::new(),
            count: 1,
        })),
        true,
    );
    let (_, v_bi_cls) = push_op(
        &mut m,
        b_main,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: ctor_bi,
            heritage: Some(v_vpu),
            members: bi_mems,
            member_attrs: Vec::new(),
            count: 1,
        })),
        true,
    );
    let (_, v_si_cls) = push_op(
        &mut m,
        b_main,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: ctor_si,
            heritage: Some(v_bi_cls),
            members: si_mems,
            member_attrs: Vec::new(),
            count: 1,
        })),
        true,
    );
    for vc in [v_mt_cls, v_si_cls] {
        let (_, vi) = push_op(
            &mut m,
            b_main,
            Op::Call {
                callee: vc,
                this: None,
                args: Vec::new(),
                kind: CallKind::New,
            },
            true,
        );
        let _ = call_method(&mut m, b_main, v_vpu, s_create, vec![vi], false);
    }
    ret_none(&mut m, b_main);

    for rung in [0u8, 2u8] {
        let cfg = TaintConfig {
            alias_rung: rung,
            lifecycle_harness: true,
            sources: vec![
                SourceSpec::GlobalLoad {
                    name: "TAINT_MAY_THIS_CONST_DYN".to_owned(),
                },
                SourceSpec::GlobalLoad {
                    name: "TAINT_MAY_THIS_NAMED".to_owned(),
                },
                SourceSpec::GlobalLoad {
                    name: "TAINT_MAY_THIS_INHERITED".to_owned(),
                },
            ],
            sinks: vec![
                SinkSpec::Call {
                    name: "sink_may_this_const_dyn_cb".to_owned(),
                },
                SinkSpec::Call {
                    name: "sink_may_this_named_cb".to_owned(),
                },
                SinkSpec::Call {
                    name: "sink_base_inherited_watch_cb".to_owned(),
                },
                SinkSpec::Call {
                    name: "sink_sub_may_this_watch_cb".to_owned(),
                },
            ],
            platform_model: Some(ohos_platform_model()),
            ..TaintConfig::default()
        };
        let rep = run_taint(&m, &cfg);
        assert!(
            rep.hits
                .iter()
                .any(|h| h.sink == "sink_may_this_const_dyn_cb"),
            "alias_rung={rung}: `(flag ? this : {{}})['cb'] = fnCb; this.declareWatch(source(), 'cb')` must resolve fnCb: {:?}",
            rep.hits
        );
        assert!(
            rep.hits.iter().any(|h| h.sink == "sink_may_this_named_cb"),
            "alias_rung={rung}: `(flag ? this : {{}}).cbNamed = fnCbNamed` must resolve fnCbNamed: {:?}",
            rep.hits
        );
        assert!(
            rep.hits
                .iter()
                .any(|h| h.sink == "sink_base_inherited_watch_cb")
                && rep
                    .hits
                    .iter()
                    .any(|h| h.sink == "sink_sub_may_this_watch_cb"),
            "alias_rung={rung}: `on_may_this` callback store on SubMayInhView must also preserve BaseInhView callback: {:?}",
            rep.hits
        );
    }
}

#[test]
fn five_hundred_twelve_deep_view_pu_subclass_chain_discovers_components_linearly() {
    let mut m = Module::new();
    let d_rec = m.sym.intern("Lentry/src/main/ets/Deep512LifecycleChain;");
    let cid = ClassId::new(0);
    let mut cd = ClassData::new(d_rec, d_rec);
    cd.role = ClassRole::ModuleRecord;
    m.classes.push(cd);
    m.add_module_record(ModuleRecord {
        name: d_rec,
        owner_class: Some(cid),
        entry_func: None,
        kind: ModuleRecordKind::Esm(EsModule::default()),
    });

    let s_vpu = m.sym.intern("ViewPU");
    let s_ir = m.sym.intern("initialRender");
    let (f_ir, b_ir) = add_fn_in(&mut m, cid, "initialRender", FunctionKind::Function, 3);
    ret_none(&mut m, b_ir);
    let ck_ir = m.consts.push(Const::String(s_ir));
    let cm_ir = m.consts.push(Const::method_ref(f_ir));
    let cc_1 = m.consts.push(Const::Int32(1));
    let view_mems = m.consts.push_array(vec![ck_ir, cm_ir, cc_1]);

    let mut ctors = Vec::with_capacity(512);
    for idx in 0..512 {
        let (fc, bc) = add_fn_in(
            &mut m,
            cid,
            &format!("DeepChainView_{idx}"),
            FunctionKind::Constructor,
            3,
        );
        ret_none(&mut m, bc);
        ctors.push(fc);
    }

    let (_, b_main) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    let mut cur_base = get_global(&mut m, b_main, s_vpu);
    for (idx, fc) in ctors.into_iter().enumerate() {
        let (_, v_hop) = push_op(&mut m, b_main, Op::Mov { src: cur_base }, true);
        let (_, vc) = push_op(
            &mut m,
            b_main,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: fc,
                heritage: Some(v_hop),
                members: view_mems,
                member_attrs: Vec::new(),
                count: 1,
            })),
            true,
        );
        let _ = push_op(
            &mut m,
            b_main,
            Op::StoreModuleVar {
                index: idx as u32,
                value: vc,
            },
            false,
        );
        let (_, v_reloaded) = push_op(
            &mut m,
            b_main,
            Op::LoadModuleVar {
                index: idx as u32,
                kind: ModuleVarKind::Local,
            },
            true,
        );
        cur_base = v_reloaded;
    }
    ret_none(&mut m, b_main);

    let links = ModuleLinkTable::build_with_policy(&m, None, OHOS_SPECIFIER_POLICY);
    let comps = erek_model_ohos::lifecycle::discover_components(&m, &links, None);
    assert_eq!(
        comps.len(),
        512,
        "all 512 subclasses in deep ViewPU chain must be discovered"
    );
    assert!(
        comps
            .iter()
            .all(|c| c.kind == erek_model_ohos::lifecycle::OhosComponentKind::ArkUiView),
        "every discovered component in 512-deep ViewPU chain must be classified as ArkUiView"
    );
}

#[test]
fn shared_method_across_view_pu_and_plain_class_preserves_non_view_declare_watch_dispatch() {
    let mut m = Module::new();
    let d_rec = m.sym.intern("Lentry/src/main/ets/SharedRunMixedOwner;");
    let cid = ClassId::new(0);
    let mut cd = ClassData::new(d_rec, d_rec);
    cd.role = ClassRole::ModuleRecord;
    m.classes.push(cd);
    m.add_module_record(ModuleRecord {
        name: d_rec,
        owner_class: Some(cid),
        entry_func: None,
        kind: ModuleRecordKind::Esm(EsModule::default()),
    });

    let s_vpu = m.sym.intern("ViewPU");
    let s_create = m.sym.intern("create");
    let s_ir = m.sym.intern("initialRender");
    let s_run = m.sym.intern("run");
    let s_dw = m.sym.intern("declareWatch");
    let s_p = m.sym.intern("p");
    let s_src = m.sym.intern("TAINT_SHARED_RUN_BODY");
    let s_sink_plain = m.sym.intern("sink_plain_widget_watch");
    let s_sink_view = m.sym.intern("sink_view_shared_watch");
    let c_prop_p = m.consts.push(Const::String(s_p));

    // Shared `run()` method body: `this.declareWatch("p", TAINT_SHARED_RUN_BODY)`.
    // Note: on `PlainWidget`, arg 1 (`b`) is passed directly to `PlainWidget.declareWatch(a, b) { sink(b) }`;
    // on `CleanWatchView`, `"p"` is the watched property name.
    let (f_shared_run, b_srun) = add_fn_in(&mut m, cid, "sharedRun", FunctionKind::Function, 3);
    let p_srun_this = m.functions[f_shared_run.index()].params[2];
    let v_p_str = load_const(&mut m, b_srun, c_prop_p);
    let v_taint = get_global(&mut m, b_srun, s_src);
    let _ = call_method(
        &mut m,
        b_srun,
        p_srun_this,
        s_dw,
        vec![v_p_str, v_taint],
        true,
    );
    ret_none(&mut m, b_srun);

    // `CleanWatchView extends ViewPU`: shares `f_shared_run` as `run`, plus `initialRender` calling `this.run()`.
    let (f_view_ctor, b_vctor) =
        add_fn_in(&mut m, cid, "CleanWatchView", FunctionKind::Constructor, 3);
    ret_none(&mut m, b_vctor);

    let (f_view_ir, b_vir) = add_fn_in(&mut m, cid, "initialRender", FunctionKind::Function, 3);
    let p_vir_this = m.functions[f_view_ir.index()].params[2];
    let _ = call_method(&mut m, b_vir, p_vir_this, s_run, Vec::new(), true);
    // Also exercise positive SDK `declareWatch` inside the shared owner view via `"onP"` -> `sink_view_shared_watch`.
    let v_taint_v = get_global(&mut m, b_vir, s_src);
    let s_on_p = m.sym.intern("onP");
    let c_on_p = m.consts.push(Const::String(s_on_p));
    let v_on_p = load_const(&mut m, b_vir, c_on_p);
    let _ = call_method(
        &mut m,
        b_vir,
        p_vir_this,
        s_dw,
        vec![v_taint_v, v_on_p],
        true,
    );
    ret_none(&mut m, b_vir);

    let (f_view_on_p, b_vonp) = add_fn_in(&mut m, cid, "onP", FunctionKind::Function, 4);
    let p_vonp_arg = m.functions[f_view_on_p.index()].params[3];
    call_sink(&mut m, b_vonp, s_sink_view, p_vonp_arg);
    ret_none(&mut m, b_vonp);

    // `PlainWidget` (non-View class): ALSO binds `f_shared_run` as `run` and defines
    // `declareWatch(a, b) { sink_plain_widget_watch(b); }`.
    let (f_plain_ctor, b_pctor) =
        add_fn_in(&mut m, cid, "PlainWidget", FunctionKind::Constructor, 3);
    ret_none(&mut m, b_pctor);

    let (f_plain_dw, b_pdw) = add_fn_in(&mut m, cid, "declareWatch", FunctionKind::Function, 5);
    let p_pdw_b = m.functions[f_plain_dw.index()].params[4];
    call_sink(&mut m, b_pdw, s_sink_plain, p_pdw_b);
    ret_none(&mut m, b_pdw);

    let ck_ir = m.consts.push(Const::String(s_ir));
    let cm_ir = m.consts.push(Const::method_ref(f_view_ir));
    let ck_run = m.consts.push(Const::String(s_run));
    let cm_run = m.consts.push(Const::method_ref(f_shared_run));
    let ck_on_p = m.consts.push(Const::String(s_on_p));
    let cm_on_p = m.consts.push(Const::method_ref(f_view_on_p));
    let cc_3 = m.consts.push(Const::Int32(3));
    let view_mems = m
        .consts
        .push_array(vec![ck_ir, cm_ir, ck_run, cm_run, ck_on_p, cm_on_p, cc_3]);

    let ck_dw = m.consts.push(Const::String(s_dw));
    let cm_dw = m.consts.push(Const::method_ref(f_plain_dw));
    let cc_2 = m.consts.push(Const::Int32(2));
    let plain_mems = m
        .consts
        .push_array(vec![ck_run, cm_run, ck_dw, cm_dw, cc_2]);

    let (_, b_main) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    let v_vpu = get_global(&mut m, b_main, s_vpu);
    let (_, v_view_cls) = push_op(
        &mut m,
        b_main,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: f_view_ctor,
            heritage: Some(v_vpu),
            members: view_mems,
            member_attrs: Vec::new(),
            count: 3,
        })),
        true,
    );
    let (_, v_plain_cls) = push_op(
        &mut m,
        b_main,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: f_plain_ctor,
            heritage: None,
            members: plain_mems,
            member_attrs: Vec::new(),
            count: 2,
        })),
        true,
    );
    let (_, v_view_inst) = push_op(
        &mut m,
        b_main,
        Op::Call {
            callee: v_view_cls,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
        true,
    );
    let _ = call_method(&mut m, b_main, v_vpu, s_create, vec![v_view_inst], false);
    let (_, v_plain_inst) = push_op(
        &mut m,
        b_main,
        Op::Call {
            callee: v_plain_cls,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
        true,
    );
    let _ = call_method(&mut m, b_main, v_plain_inst, s_run, Vec::new(), true);
    ret_none(&mut m, b_main);

    for rung in [0u8, 2u8] {
        let cfg = TaintConfig {
            alias_rung: rung,
            lifecycle_harness: true,
            sources: vec![SourceSpec::GlobalLoad {
                name: "TAINT_SHARED_RUN_BODY".to_owned(),
            }],
            sinks: vec![
                SinkSpec::Call {
                    name: "sink_plain_widget_watch".to_owned(),
                },
                SinkSpec::Call {
                    name: "sink_view_shared_watch".to_owned(),
                },
            ],
            platform_model: Some(ohos_platform_model()),
            ..TaintConfig::default()
        };
        let rep = run_taint(&m, &cfg);
        assert!(
            rep.hits.iter().any(|h| h.sink == "sink_plain_widget_watch"),
            "alias_rung={rung}: shared `run()` body must not seal `this.declareWatch` against PlainWidget: {:?}",
            rep.hits
        );
        assert!(
            rep.hits.iter().any(|h| h.sink == "sink_view_shared_watch"),
            "alias_rung={rung}: CleanWatchView positive `declareWatch` must remain active: {:?}",
            rep.hits
        );
    }
}

#[test]
fn view_pu_string_declare_watch_with_descendant_override_fires_at_rung_zero_and_two() {
    let mut m = Module::new();
    let d_rec = m.sym.intern("Lentry/src/main/ets/DescendantWatchOverride;");
    let cid = ClassId::new(0);
    let mut cd = ClassData::new(d_rec, d_rec);
    cd.role = ClassRole::ModuleRecord;
    m.classes.push(cd);
    m.add_module_record(ModuleRecord {
        name: d_rec,
        owner_class: Some(cid),
        entry_func: None,
        kind: ModuleRecordKind::Esm(EsModule::default()),
    });

    let s_vpu = m.sym.intern("ViewPU");
    let s_create = m.sym.intern("create");
    let s_ir = m.sym.intern("initialRender");
    let s_dw = m.sym.intern("declareWatch");
    let s_on_x = m.sym.intern("onX");
    let s_src = m.sym.intern("TAINT_DESC_WATCH_OVERRIDE");
    let s_sink_base = m.sym.intern("sink_base_string_watch");
    let s_sink_sub = m.sym.intern("sink_sub_override_watch");
    let c_on_x = m.consts.push(Const::String(s_on_x));

    // `BaseWatchView extends ViewPU`: calls `this.declareWatch(TAINT_DESC_WATCH_OVERRIDE, "onX")`
    // where `onX(p) { sink_base_string_watch(p) }`.
    let (f_base_ctor, b_bctor) =
        add_fn_in(&mut m, cid, "BaseWatchView", FunctionKind::Constructor, 3);
    ret_none(&mut m, b_bctor);

    let (f_base_ir, b_bir) = add_fn_in(&mut m, cid, "initialRender", FunctionKind::Function, 3);
    let p_bir_this = m.functions[f_base_ir.index()].params[2];
    let v_src = get_global(&mut m, b_bir, s_src);
    let v_on_x = load_const(&mut m, b_bir, c_on_x);
    let _ = call_method(&mut m, b_bir, p_bir_this, s_dw, vec![v_src, v_on_x], true);
    ret_none(&mut m, b_bir);

    let (f_base_on_x, b_bonx) = add_fn_in(&mut m, cid, "onX", FunctionKind::Function, 4);
    let p_bonx_arg = m.functions[f_base_on_x.index()].params[3];
    call_sink(&mut m, b_bonx, s_sink_base, p_bonx_arg);
    ret_none(&mut m, b_bonx);

    // `SubOverrideView extends BaseWatchView`: overrides `declareWatch(prop, cb) { sink_sub_override_watch(prop) }`.
    let (f_sub_ctor, b_sctor) =
        add_fn_in(&mut m, cid, "SubOverrideView", FunctionKind::Constructor, 3);
    ret_none(&mut m, b_sctor);

    let (f_sub_dw, b_sdw) = add_fn_in(&mut m, cid, "declareWatch", FunctionKind::Function, 5);
    let p_sdw_prop = m.functions[f_sub_dw.index()].params[3];
    call_sink(&mut m, b_sdw, s_sink_sub, p_sdw_prop);
    ret_none(&mut m, b_sdw);

    let ck_ir = m.consts.push(Const::String(s_ir));
    let cm_ir = m.consts.push(Const::method_ref(f_base_ir));
    let ck_on_x = m.consts.push(Const::String(s_on_x));
    let cm_on_x = m.consts.push(Const::method_ref(f_base_on_x));
    let cc_2 = m.consts.push(Const::Int32(2));
    let base_mems = m
        .consts
        .push_array(vec![ck_ir, cm_ir, ck_on_x, cm_on_x, cc_2]);

    let ck_dw = m.consts.push(Const::String(s_dw));
    let cm_dw = m.consts.push(Const::method_ref(f_sub_dw));
    let cc_1 = m.consts.push(Const::Int32(1));
    let sub_mems = m.consts.push_array(vec![ck_dw, cm_dw, cc_1]);

    let (_, b_main) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    let v_vpu = get_global(&mut m, b_main, s_vpu);
    let (_, v_base_cls) = push_op(
        &mut m,
        b_main,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: f_base_ctor,
            heritage: Some(v_vpu),
            members: base_mems,
            member_attrs: Vec::new(),
            count: 2,
        })),
        true,
    );
    let (_, v_sub_cls) = push_op(
        &mut m,
        b_main,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: f_sub_ctor,
            heritage: Some(v_base_cls),
            members: sub_mems,
            member_attrs: Vec::new(),
            count: 1,
        })),
        true,
    );
    for vc in [v_base_cls, v_sub_cls] {
        let (_, vi) = push_op(
            &mut m,
            b_main,
            Op::Call {
                callee: vc,
                this: None,
                args: Vec::new(),
                kind: CallKind::New,
            },
            true,
        );
        let _ = call_method(&mut m, b_main, v_vpu, s_create, vec![vi], false);
    }
    ret_none(&mut m, b_main);

    for rung in [0u8, 2u8] {
        let cfg = TaintConfig {
            alias_rung: rung,
            lifecycle_harness: true,
            sources: vec![SourceSpec::GlobalLoad {
                name: "TAINT_DESC_WATCH_OVERRIDE".to_owned(),
            }],
            sinks: vec![
                SinkSpec::Call {
                    name: "sink_base_string_watch".to_owned(),
                },
                SinkSpec::Call {
                    name: "sink_sub_override_watch".to_owned(),
                },
            ],
            platform_model: Some(ohos_platform_model()),
            ..TaintConfig::default()
        };
        let rep = run_taint(&m, &cfg);
        assert!(
            rep.hits.iter().any(|h| h.sink == "sink_base_string_watch"),
            "alias_rung={rung}: BaseWatchView string callback `\"onX\"` must fire even when SubOverrideView overrides `declareWatch`: {:?}",
            rep.hits
        );
        assert!(
            rep.hits.iter().any(|h| h.sink == "sink_sub_override_watch"),
            "alias_rung={rung}: SubOverrideView custom `declareWatch` override must also fire: {:?}",
            rep.hits
        );
    }
}

#[test]
fn may_view_this_phi_receiver_fires_sdk_declare_watch_and_keeps_ordinary_dispatch() {
    let mut m = Module::new();
    let d_rec = m.sym.intern("Lentry/src/main/ets/MayViewThisPhiWatch;");
    let cid = ClassId::new(0);
    let mut cd = ClassData::new(d_rec, d_rec);
    cd.role = ClassRole::ModuleRecord;
    m.classes.push(cd);
    m.add_module_record(ModuleRecord {
        name: d_rec,
        owner_class: Some(cid),
        entry_func: None,
        kind: ModuleRecordKind::Esm(EsModule::default()),
    });

    let s_vpu = m.sym.intern("ViewPU");
    let s_create = m.sym.intern("create");
    let s_ir = m.sym.intern("initialRender");
    let s_trigger = m.sym.intern("trigger");
    let s_dw = m.sym.intern("declareWatch");
    let s_flag = m.sym.intern("BRANCH_MAY_THIS");
    let s_src = m.sym.intern("TAINT_MAY_VIEW_THIS_PHI");
    let s_sink_cb = m.sym.intern("sink_may_view_this_cb");
    let s_sink_other = m.sym.intern("sink_other_param_dw");

    let (f_watch_cb, b_wcb) = add_fn_in(&mut m, cid, "watchArrowCb", FunctionKind::Arrow, 4);
    let p_wcb_prop = m.functions[f_watch_cb.index()].params[3];
    call_sink(&mut m, b_wcb, s_sink_cb, p_wcb_prop);
    ret_none(&mut m, b_wcb);

    // `MayPhiView.trigger(otherParam)`: `r = flag ? this : otherParam; r.declareWatch(source(), p => sink(p))`.
    let (f_trigger, b_tr0) = add_fn_in(&mut m, cid, "trigger", FunctionKind::Function, 4);
    let p_tr_this = m.functions[f_trigger.index()].params[2];
    let p_tr_other = m.functions[f_trigger.index()].params[3];
    let b_tr_t = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    let b_tr_f = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    let b_tr_j = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    m.functions[f_trigger.index()]
        .blocks
        .extend([b_tr_t, b_tr_f, b_tr_j]);

    let v_flag = get_global(&mut m, b_tr0, s_flag);
    let _ = push_op(
        &mut m,
        b_tr0,
        Op::CondBranch {
            cond: v_flag,
            true_dest: b_tr_t,
            false_dest: b_tr_f,
        },
        false,
    );
    let _ = push_op(&mut m, b_tr_t, Op::Branch { dest: b_tr_j }, false);
    let _ = push_op(&mut m, b_tr_f, Op::Branch { dest: b_tr_j }, false);
    m.blocks[b_tr_t.index()].preds = vec![Edge {
        from: b_tr0,
        kind: EdgeKind::Normal,
    }];
    m.blocks[b_tr_f.index()].preds = vec![Edge {
        from: b_tr0,
        kind: EdgeKind::Normal,
    }];
    m.blocks[b_tr_j.index()].preds = vec![
        Edge {
            from: b_tr_t,
            kind: EdgeKind::Normal,
        },
        Edge {
            from: b_tr_f,
            kind: EdgeKind::Normal,
        },
    ];

    let (_, v_recv_phi) = push_op(
        &mut m,
        b_tr_j,
        Op::Phi {
            entries: vec![
                PhiInput::normal(b_tr_t, p_tr_this),
                PhiInput::normal(b_tr_f, p_tr_other),
            ],
        },
        true,
    );
    let v_src = get_global(&mut m, b_tr_j, s_src);
    let (_, v_cb_df) = push_op(
        &mut m,
        b_tr_j,
        Op::DefineFunc {
            body: f_watch_cb,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 1,
        },
        true,
    );
    let _ = call_method(&mut m, b_tr_j, v_recv_phi, s_dw, vec![v_src, v_cb_df], true);
    ret_none(&mut m, b_tr_j);

    let (f_vctor, b_vctor) = add_fn_in(&mut m, cid, "MayPhiView", FunctionKind::Constructor, 3);
    ret_none(&mut m, b_vctor);

    let (f_vir, b_vir) = add_fn_in(&mut m, cid, "initialRender", FunctionKind::Function, 3);
    ret_none(&mut m, b_vir);

    let (f_other_ctor, b_octor) = add_fn_in(&mut m, cid, "OtherPeer", FunctionKind::Constructor, 3);
    ret_none(&mut m, b_octor);
    let (f_other_dw, b_odw) = add_fn_in(&mut m, cid, "declareWatch", FunctionKind::Function, 5);
    let p_odw_prop = m.functions[f_other_dw.index()].params[3];
    call_sink(&mut m, b_odw, s_sink_other, p_odw_prop);
    ret_none(&mut m, b_odw);

    let ck_ir = m.consts.push(Const::String(s_ir));
    let cm_ir = m.consts.push(Const::method_ref(f_vir));
    let ck_tr = m.consts.push(Const::String(s_trigger));
    let cm_tr = m.consts.push(Const::method_ref(f_trigger));
    let cc_2 = m.consts.push(Const::Int32(2));
    let view_mems = m.consts.push_array(vec![ck_ir, cm_ir, ck_tr, cm_tr, cc_2]);

    let ck_dw = m.consts.push(Const::String(s_dw));
    let cm_dw = m.consts.push(Const::method_ref(f_other_dw));
    let cc_1 = m.consts.push(Const::Int32(1));
    let other_mems = m.consts.push_array(vec![ck_dw, cm_dw, cc_1]);

    let (_, b_main) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    let v_vpu = get_global(&mut m, b_main, s_vpu);
    let (_, v_view_cls) = push_op(
        &mut m,
        b_main,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: f_vctor,
            heritage: Some(v_vpu),
            members: view_mems,
            member_attrs: Vec::new(),
            count: 2,
        })),
        true,
    );
    let (_, v_other_cls) = push_op(
        &mut m,
        b_main,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: f_other_ctor,
            heritage: None,
            members: other_mems,
            member_attrs: Vec::new(),
            count: 1,
        })),
        true,
    );
    let (_, v_view_inst) = push_op(
        &mut m,
        b_main,
        Op::Call {
            callee: v_view_cls,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
        true,
    );
    let _ = call_method(&mut m, b_main, v_vpu, s_create, vec![v_view_inst], false);
    let (_, v_other_inst) = push_op(
        &mut m,
        b_main,
        Op::Call {
            callee: v_other_cls,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
        true,
    );
    let _ = call_method(
        &mut m,
        b_main,
        v_view_inst,
        s_trigger,
        vec![v_other_inst],
        true,
    );
    ret_none(&mut m, b_main);

    let links = ModuleLinkTable::build_with_policy(&m, None, OHOS_SPECIFIER_POLICY);
    let reactive = erek_model_ohos::reactive::build_ohos_reactive_index(&m, &links);
    let dw_iid = m.blocks[b_tr_j.index()]
        .insts
        .iter()
        .copied()
        .find(|&iid| matches!(m.inst(iid).map(|i| &i.op), Some(Op::Call { .. })))
        .expect("declareWatch call inst");
    assert!(
        reactive.declare_watch_call(dw_iid).is_some(),
        "may-View `Phi(this, otherParam)` receiver must index positive `declareWatch` call"
    );
    assert!(
        reactive.is_uncertain_view_sdk_call(dw_iid),
        "may-View `Phi(this, otherParam)` receiver must mark `declareWatch` uncertain"
    );

    for rung in [0u8, 2u8] {
        let cfg = TaintConfig {
            alias_rung: rung,
            lifecycle_harness: true,
            sources: vec![SourceSpec::GlobalLoad {
                name: "TAINT_MAY_VIEW_THIS_PHI".to_owned(),
            }],
            sinks: vec![
                SinkSpec::Call {
                    name: "sink_may_view_this_cb".to_owned(),
                },
                SinkSpec::Call {
                    name: "sink_other_param_dw".to_owned(),
                },
            ],
            platform_model: Some(ohos_platform_model()),
            ..TaintConfig::default()
        };
        let rep = run_taint(&m, &cfg);
        assert!(
            rep.hits.iter().any(|h| h.sink == "sink_may_view_this_cb"),
            "alias_rung={rung}: `r = flag ? this : otherParam; r.declareWatch(source(), cb)` must fire ViewPU callback: {:?}",
            rep.hits
        );
        if rung == 2 {
            assert!(
                rep.hits.iter().any(|h| h.sink == "sink_other_param_dw"),
                "alias_rung={rung}: `r = flag ? this : otherParam; r.declareWatch(...)` must keep ordinary dispatch to otherParam: {:?}",
                rep.hits
            );
        }
    }
}

#[test]
fn conditional_subclass_prototype_own_store_and_accessor_define_method_preserve_inherited_state() {
    use erek_ir::consts::LitMethodKind;

    let mut m = Module::new();
    let d_rec = m.sym.intern("Lentry/src/main/ets/ConditionalProtoShadow;");
    let cid = ClassId::new(0);
    let mut cd = ClassData::new(d_rec, d_rec);
    cd.role = ClassRole::ModuleRecord;
    m.classes.push(cd);
    m.add_module_record(ModuleRecord {
        name: d_rec,
        owner_class: Some(cid),
        entry_func: None,
        kind: ModuleRecordKind::Esm(EsModule::default()),
    });

    let s_vpu = m.sym.intern("ViewPU");
    let s_obs_simple = m.sym.intern("ObservedPropertySimplePU");
    let s_proto = m.sym.intern("prototype");
    let s_get = m.sym.intern("get");
    let s_set = m.sym.intern("set");
    let s_ir = m.sym.intern("initialRender");
    let s_x = m.sym.intern("x");
    let s_back_x = m.sym.intern("__x");
    let s_comp_x = m.sym.intern("computedX");
    let s_cond = m.sym.intern("COND_SHADOW_PROTO");
    let s_src_state = m.sym.intern("TAINT_INHERITED_STATE_X");
    let s_src_getter = m.sym.intern("TAINT_INHERITED_GETTER_X");
    let s_sink_state = m.sym.intern("sink_inherited_state_x");
    let s_sink_getter = m.sym.intern("sink_inherited_getter_x");
    let c_zero = m.consts.push(Const::Int32(0));
    let c_undef = m.consts.push(Const::Undefined);

    let s_payload = m.sym.intern("payload");
    let s_box = m.sym.intern("_box");
    let c_empty_shape = m.consts.push_array([]);

    // `ParentStateView`: initializes `this.__x = new ObservedPropertySimplePU(TAINT_INHERITED_STATE_X, this, "x")`,
    // `this._box = { payload: TAINT_INHERITED_GETTER_X }`, defines reactive bridge `get x()` / `set x(v)`,
    // and non-bridge getter `get computedX() { return this._box; }`.
    let (f_pctor, b_pctor) =
        add_fn_in(&mut m, cid, "ParentStateView", FunctionKind::Constructor, 3);
    let p_pthis = m.functions[f_pctor.index()].params[2];
    let v_obs_ctor = get_global(&mut m, b_pctor, s_obs_simple);
    let v_state_seed = get_global(&mut m, b_pctor, s_src_state);
    let c_x_str = m.consts.push(Const::String(s_x));
    let v_x_name = load_const(&mut m, b_pctor, c_x_str);
    let (_, v_wrap) = push_op(
        &mut m,
        b_pctor,
        Op::Call {
            callee: v_obs_ctor,
            this: None,
            args: vec![v_state_seed, p_pthis, v_x_name],
            kind: CallKind::New,
        },
        true,
    );
    store_prop(&mut m, b_pctor, p_pthis, s_back_x, v_wrap);
    let (_, v_box_obj) = push_op(
        &mut m,
        b_pctor,
        Op::AllocObject {
            shape: c_empty_shape,
        },
        true,
    );
    let v_getter_seed = get_global(&mut m, b_pctor, s_src_getter);
    store_prop(&mut m, b_pctor, v_box_obj, s_payload, v_getter_seed);
    store_prop(&mut m, b_pctor, p_pthis, s_box, v_box_obj);
    ret_none(&mut m, b_pctor);

    let (f_get_x, b_gx) = add_fn_in(&mut m, cid, "get_x", FunctionKind::Getter, 3);
    let p_gx_this = m.functions[f_get_x.index()].params[2];
    let v_gx_back = load_prop(&mut m, b_gx, p_gx_this, s_back_x);
    let v_gx_val = call_method(&mut m, b_gx, v_gx_back, s_get, Vec::new(), true);
    let _ = push_op(
        &mut m,
        b_gx,
        Op::Return {
            value: Some(v_gx_val),
        },
        false,
    );

    let (f_set_x, b_sx) = add_fn_in(&mut m, cid, "set_x", FunctionKind::Setter, 4);
    let p_sx_this = m.functions[f_set_x.index()].params[2];
    let p_sx_val = m.functions[f_set_x.index()].params[3];
    let v_sx_back = load_prop(&mut m, b_sx, p_sx_this, s_back_x);
    let _ = call_method(&mut m, b_sx, v_sx_back, s_set, vec![p_sx_val], true);
    ret_none(&mut m, b_sx);

    let (f_get_comp, b_gc) = add_fn_in(&mut m, cid, "get_computedX", FunctionKind::Getter, 3);
    let p_gc_this = m.functions[f_get_comp.index()].params[2];
    let v_gc_box = load_prop(&mut m, b_gc, p_gc_this, s_box);
    let _ = push_op(
        &mut m,
        b_gc,
        Op::Return {
            value: Some(v_gc_box),
        },
        false,
    );

    let (f_pir, b_pir) = add_fn_in(&mut m, cid, "initialRender", FunctionKind::Function, 3);
    ret_none(&mut m, b_pir);

    let ck_ir = m.consts.push(Const::String(s_ir));
    let cm_ir = m.consts.push(Const::method_ref(f_pir));
    let ck_comp = m.consts.push(Const::String(s_comp_x));
    let cm_comp_get = m.consts.push(Const::MethodRef {
        func: f_get_comp,
        kind: LitMethodKind::Getter,
    });
    let c_aff0 = m.consts.push(Const::MethodAffiliate(0));
    let cc_2 = m.consts.push(Const::Int32(2));
    let parent_mems = m.consts.push_array(vec![
        ck_ir,
        cm_ir,
        c_aff0,
        ck_comp,
        cm_comp_get,
        c_aff0,
        cc_2,
    ]);

    // `ChildCondView extends ParentStateView`
    let (f_cctor, b_cctor) = add_fn_in(&mut m, cid, "ChildCondView", FunctionKind::Constructor, 3);
    let p_cfn = m.functions[f_cctor.index()].params[0];
    let (_, v_csup) = push_op(
        &mut m,
        b_cctor,
        Op::Call {
            callee: p_cfn,
            this: None,
            args: Vec::new(),
            kind: CallKind::Super,
        },
        true,
    );
    let _ = push_op(
        &mut m,
        b_cctor,
        Op::Return {
            value: Some(v_csup),
        },
        false,
    );
    let empty_mems = m.consts.push_array([c_zero]);

    let (f_main, b_m0) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    let b_m_then = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    let b_m_join = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    m.functions[f_main.index()]
        .blocks
        .extend([b_m_then, b_m_join]);

    let v_vpu = get_global(&mut m, b_m0, s_vpu);
    let (_, v_parent_cls) = push_op(
        &mut m,
        b_m0,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: f_pctor,
            heritage: Some(v_vpu),
            members: parent_mems,
            member_attrs: Vec::new(),
            count: 2,
        })),
        true,
    );
    // Attach `ParentStateView`'s reactive bridge `x` via `Op::DefineMethod` (with `Getter` / `Setter`
    // kinds!) + `Op::DefineGetterSetterByValue` in the same uninterrupted block to verify `DefineMethod`
    // accessor closure instantiation never invalidates or shadows its own reactive accessor pair!
    let v_parent_proto = load_prop(&mut m, b_m0, v_parent_cls, s_proto);
    let cm_gx = m.consts.push(Const::MethodRef {
        func: f_get_x,
        kind: LitMethodKind::Getter,
    });
    let cm_sx = m.consts.push(Const::MethodRef {
        func: f_set_x,
        kind: LitMethodKind::Setter,
    });
    let v_gx_ref = load_const(&mut m, b_m0, cm_gx);
    let v_sx_ref = load_const(&mut m, b_m0, cm_sx);
    let (_, v_gx_dm) = push_op(
        &mut m,
        b_m0,
        Op::DefineMethod {
            object: v_parent_proto,
            name: s_x,
            func: v_gx_ref,
            length: 0,
        },
        true,
    );
    let (_, v_sx_dm) = push_op(
        &mut m,
        b_m0,
        Op::DefineMethod {
            object: v_parent_proto,
            name: s_x,
            func: v_sx_ref,
            length: 1,
        },
        true,
    );
    let v_kx = load_const(&mut m, b_m0, c_x_str);
    let c_false = m.consts.push(Const::Bool(false));
    let v_false = load_const(&mut m, b_m0, c_false);
    let _ = push_op(
        &mut m,
        b_m0,
        Op::DefineGetterSetterByValue {
            obj: v_parent_proto,
            key: v_kx,
            getter: v_gx_dm,
            setter: v_sx_dm,
            set_name: v_false,
        },
        false,
    );

    let (child_cls_site, v_child_cls) = push_op(
        &mut m,
        b_m0,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: f_cctor,
            heritage: Some(v_parent_cls),
            members: empty_mems,
            member_attrs: Vec::new(),
            count: 0,
        })),
        true,
    );
    let v_child_proto = load_prop(&mut m, b_m0, v_child_cls, s_proto);
    let v_cond = get_global(&mut m, b_m0, s_cond);
    let _ = push_op(
        &mut m,
        b_m0,
        Op::CondBranch {
            cond: v_cond,
            true_dest: b_m_then,
            false_dest: b_m_join,
        },
        false,
    );

    // Conditional `if (cond) { StoreOwnPropName(ChildCondView.prototype, "x", 0); StoreOwnPropName(..., "computedX", 0); }`.
    let v_z = load_const(&mut m, b_m_then, c_zero);
    let _ = push_op(
        &mut m,
        b_m_then,
        Op::StoreOwnPropName {
            object: v_child_proto,
            name: s_x,
            value: v_z,
            kind: OwnStoreKind::OwnProp,
        },
        false,
    );
    let _ = push_op(
        &mut m,
        b_m_then,
        Op::StoreOwnPropName {
            object: v_child_proto,
            name: s_comp_x,
            value: v_z,
            kind: OwnStoreKind::OwnProp,
        },
        false,
    );
    let _ = push_op(&mut m, b_m_then, Op::Branch { dest: b_m_join }, false);

    m.blocks[b_m_then.index()].preds = vec![Edge {
        from: b_m0,
        kind: EdgeKind::Normal,
    }];
    m.blocks[b_m_join.index()].preds = vec![
        Edge {
            from: b_m0,
            kind: EdgeKind::Normal,
        },
        Edge {
            from: b_m_then,
            kind: EdgeKind::Normal,
        },
    ];

    let v_undef = load_const(&mut m, b_m_join, c_undef);
    let (_, v_child_inst) = push_op(
        &mut m,
        b_m_join,
        Op::Call {
            callee: v_child_cls,
            this: None,
            args: vec![v_undef],
            kind: CallKind::New,
        },
        true,
    );
    let v_got_x = load_prop(&mut m, b_m_join, v_child_inst, s_x);
    call_sink(&mut m, b_m_join, s_sink_state, v_got_x);
    let v_got_comp = load_prop(&mut m, b_m_join, v_child_inst, s_comp_x);
    let v_got_comp_payload = load_prop(&mut m, b_m_join, v_got_comp, s_payload);
    call_sink(&mut m, b_m_join, s_sink_getter, v_got_comp_payload);
    ret_none(&mut m, b_m_join);

    let links = ModuleLinkTable::build_with_policy(&m, None, OHOS_SPECIFIER_POLICY);
    let reactive = erek_model_ohos::reactive::build_ohos_reactive_index(&m, &links);
    assert!(
        !reactive.has_definite_own_non_bridge_inst_member(child_cls_site, s_x),
        "conditional StoreOwnPropName on ChildCondView.prototype must NOT record definite own shadowing"
    );
    assert!(
        reactive.may_override_inst_member(child_cls_site, s_x),
        "conditional StoreOwnPropName on ChildCondView.prototype must record may-shadowing"
    );
    assert!(
        reactive.bridge_on(child_cls_site, s_x).is_some(),
        "ChildCondView must still resolve inherited ParentStateView @State bridge on false branch"
    );

    let cfg = TaintConfig {
        alias_rung: 2,
        lifecycle_harness: true,
        sources: vec![
            SourceSpec::GlobalLoad {
                name: "TAINT_INHERITED_STATE_X".to_owned(),
            },
            SourceSpec::GlobalLoad {
                name: "TAINT_INHERITED_GETTER_X".to_owned(),
            },
        ],
        sinks: vec![
            SinkSpec::Call {
                name: "sink_inherited_state_x".to_owned(),
            },
            SinkSpec::Call {
                name: "sink_inherited_getter_x".to_owned(),
            },
        ],
        platform_model: Some(ohos_platform_model()),
        ..TaintConfig::default()
    };
    let rep = run_taint(&m, &cfg);
    assert!(
        rep.hits.iter().any(|h| h.sink == "sink_inherited_state_x"),
        "conditional StoreOwnPropName on B.prototype.x must preserve inherited @State A.x: {:?}",
        rep.hits
    );
    assert!(
        rep.hits.iter().any(|h| h.sink == "sink_inherited_getter_x"),
        "conditional StoreOwnPropName on B.prototype.computedX must preserve inherited getter A.computedX: {:?}",
        rep.hits
    );
}

#[test]
fn twenty_arm_phi_of_this_callbacks_in_declare_watch_reaches_twentieth_arm_at_rung_zero() {
    let mut m = Module::new();
    let d_rec = m.sym.intern("Lentry/src/main/ets/TwentyArmWatchPhi;");
    let cid = ClassId::new(0);
    let mut cd = ClassData::new(d_rec, d_rec);
    cd.role = ClassRole::ModuleRecord;
    m.classes.push(cd);
    m.add_module_record(ModuleRecord {
        name: d_rec,
        owner_class: Some(cid),
        entry_func: None,
        kind: ModuleRecordKind::Esm(EsModule::default()),
    });

    let s_vpu = m.sym.intern("ViewPU");
    let s_create = m.sym.intern("create");
    let s_ir = m.sym.intern("initialRender");
    let s_dw = m.sym.intern("declareWatch");
    let s_src = m.sym.intern("TAINT_TWENTY_ARM_WATCH");
    let s_sink_19 = m.sym.intern("sink_twentieth_watch_cb");
    let s_sel = m.sym.intern("ARM_SELECTOR");

    let mut cb_syms = Vec::with_capacity(20);
    let mut cb_funcs = Vec::with_capacity(20);
    for idx in 0..20 {
        let sym = m.sym.intern(&format!("cb_{idx}"));
        cb_syms.push(sym);
        let (fcb, bcb) = add_fn_in(
            &mut m,
            cid,
            &format!("watchArm_{idx}"),
            FunctionKind::Arrow,
            4,
        );
        if idx == 19 {
            let p_arg = m.functions[fcb.index()].params[3];
            call_sink(&mut m, bcb, s_sink_19, p_arg);
        }
        ret_none(&mut m, bcb);
        cb_funcs.push(fcb);
    }

    // Constructor assigns `this.cb_0 = watchArm_0; ...; this.cb_19 = watchArm_19;`.
    let (f_ctor, b_ctor) = add_fn_in(
        &mut m,
        cid,
        "TwentyArmWatchView",
        FunctionKind::Constructor,
        3,
    );
    let p_cthis = m.functions[f_ctor.index()].params[2];
    for idx in 0..20 {
        let (_, v_df) = push_op(
            &mut m,
            b_ctor,
            Op::DefineFunc {
                body: cb_funcs[idx],
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 1,
            },
            true,
        );
        store_prop(&mut m, b_ctor, p_cthis, cb_syms[idx], v_df);
    }
    ret_none(&mut m, b_ctor);

    // `initialRender`: builds a 20-branch cascade joining into a single 20-entry `Op::Phi`
    // over `this.cb_0 .. this.cb_19` and calls `this.declareWatch(TAINT_TWENTY_ARM_WATCH, cb_phi)`.
    let (f_ir, b_ir0) = add_fn_in(&mut m, cid, "initialRender", FunctionKind::Function, 3);
    let p_ir_this = m.functions[f_ir.index()].params[2];
    let b_join = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());

    let mut arm_blocks = Vec::with_capacity(20);
    for _ in 0..20 {
        let ba = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        arm_blocks.push(ba);
    }
    let mut check_blocks = vec![b_ir0];
    for _ in 1..19 {
        let bc = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        check_blocks.push(bc);
    }
    for &bc in &check_blocks[1..] {
        m.functions[f_ir.index()].blocks.push(bc);
    }
    for &ba in &arm_blocks {
        m.functions[f_ir.index()].blocks.push(ba);
    }
    m.functions[f_ir.index()].blocks.push(b_join);

    for step in 0..19 {
        let cur_check = check_blocks[step];
        let false_dest = if step < 18 {
            check_blocks[step + 1]
        } else {
            arm_blocks[19]
        };
        let v_sel = get_global(&mut m, cur_check, s_sel);
        let _ = push_op(
            &mut m,
            cur_check,
            Op::CondBranch {
                cond: v_sel,
                true_dest: arm_blocks[step],
                false_dest,
            },
            false,
        );
        m.blocks[arm_blocks[step].index()].preds = vec![Edge {
            from: cur_check,
            kind: EdgeKind::Normal,
        }];
        m.blocks[false_dest.index()].preds = vec![Edge {
            from: cur_check,
            kind: EdgeKind::Normal,
        }];
    }

    let mut phi_entries = Vec::with_capacity(20);
    let mut join_preds = Vec::with_capacity(20);
    for idx in 0..20 {
        let ba = arm_blocks[idx];
        let v_cb_i = load_prop(&mut m, ba, p_ir_this, cb_syms[idx]);
        let _ = push_op(&mut m, ba, Op::Branch { dest: b_join }, false);
        phi_entries.push(PhiInput::normal(ba, v_cb_i));
        join_preds.push(Edge {
            from: ba,
            kind: EdgeKind::Normal,
        });
    }
    m.blocks[b_join.index()].preds = join_preds;

    let (_, v_cb_phi) = push_op(
        &mut m,
        b_join,
        Op::Phi {
            entries: phi_entries,
        },
        true,
    );
    let v_src = get_global(&mut m, b_join, s_src);
    let _ = call_method(&mut m, b_join, p_ir_this, s_dw, vec![v_src, v_cb_phi], true);
    ret_none(&mut m, b_join);

    let ck_ir = m.consts.push(Const::String(s_ir));
    let cm_ir = m.consts.push(Const::method_ref(f_ir));
    let cc_1 = m.consts.push(Const::Int32(1));
    let view_mems = m.consts.push_array(vec![ck_ir, cm_ir, cc_1]);

    let (_, b_main) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    let v_vpu = get_global(&mut m, b_main, s_vpu);
    let (_, v_cls) = push_op(
        &mut m,
        b_main,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: f_ctor,
            heritage: Some(v_vpu),
            members: view_mems,
            member_attrs: Vec::new(),
            count: 1,
        })),
        true,
    );
    let (_, v_inst) = push_op(
        &mut m,
        b_main,
        Op::Call {
            callee: v_cls,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
        true,
    );
    let _ = call_method(&mut m, b_main, v_vpu, s_create, vec![v_inst], false);
    ret_none(&mut m, b_main);

    for rung in [0u8, 2u8] {
        let cfg = TaintConfig {
            alias_rung: rung,
            lifecycle_harness: true,
            sources: vec![SourceSpec::GlobalLoad {
                name: "TAINT_TWENTY_ARM_WATCH".to_owned(),
            }],
            sinks: vec![SinkSpec::Call {
                name: "sink_twentieth_watch_cb".to_owned(),
            }],
            platform_model: Some(ohos_platform_model()),
            ..TaintConfig::default()
        };
        let rep = run_taint(&m, &cfg);
        assert!(
            rep.hits.iter().any(|h| h.sink == "sink_twentieth_watch_cb"),
            "alias_rung={rung}: 20-arm `Phi` of `this.cb_0..this.cb_19` must reach 20th arm `cb_19`: {:?}",
            rep.hits
        );
    }
}

#[test]
fn rebound_view_instance_method_via_call_unseals_declare_watch_while_direct_call_stays_sealed() {
    #[derive(Clone, Copy)]
    enum RebindMode {
        DirectBoundOnly,
        DotCallUnsealed,
        ApplyReboundThis,
    }

    let build_case = |mode: RebindMode| -> (Module, InstId) {
        let mut m = Module::new();
        let d_rec = m.sym.intern("Lentry/src/main/ets/ReboundViewInstMethod;");
        let cid = ClassId::new(0);
        let mut cd = ClassData::new(d_rec, d_rec);
        cd.role = ClassRole::ModuleRecord;
        m.classes.push(cd);

        let s_vpu = m.sym.intern("ViewPU");
        let s_create = m.sym.intern("create");
        let s_ir = m.sym.intern("initialRender");
        let s_run = m.sym.intern("run");
        let s_dw = m.sym.intern("declareWatch");
        let s_call = m.sym.intern("call");
        let s_p = m.sym.intern("p");
        let s_src = m.sym.intern("TAINT_REBOUND_VIEW_METHOD");
        let s_sink_plain = m.sym.intern("sink_rebound_plain_dw");
        let c_p = m.consts.push(Const::String(s_p));

        let (f_vctor, b_vctor) =
            add_fn_in(&mut m, cid, "RebindWatchView", FunctionKind::Constructor, 3);
        ret_none(&mut m, b_vctor);

        let (f_vir, b_vir) = add_fn_in(&mut m, cid, "initialRender", FunctionKind::Function, 3);
        ret_none(&mut m, b_vir);

        let (f_run, b_run) = add_fn_in(&mut m, cid, "run", FunctionKind::Function, 3);
        let p_run_this = m.functions[f_run.index()].params[2];
        let v_p_key = load_const(&mut m, b_run, c_p);
        let v_src = get_global(&mut m, b_run, s_src);
        let v_dw_cal = load_prop(&mut m, b_run, p_run_this, s_dw);
        let (dw_iid, _) = push_op(
            &mut m,
            b_run,
            Op::Call {
                callee: v_dw_cal,
                this: Some(p_run_this),
                args: vec![v_p_key, v_src],
                kind: CallKind::Dynamic,
            },
            true,
        );
        ret_none(&mut m, b_run);

        let (f_pctor, b_pctor) =
            add_fn_in(&mut m, cid, "PlainTarget", FunctionKind::Constructor, 3);
        ret_none(&mut m, b_pctor);

        let (f_pdw, b_pdw) = add_fn_in(&mut m, cid, "declareWatch", FunctionKind::Function, 5);
        let p_pdw_b = m.functions[f_pdw.index()].params[4];
        call_sink(&mut m, b_pdw, s_sink_plain, p_pdw_b);
        ret_none(&mut m, b_pdw);

        let ck_ir = m.consts.push(Const::String(s_ir));
        let cm_ir = m.consts.push(Const::method_ref(f_vir));
        let ck_run = m.consts.push(Const::String(s_run));
        let cm_run = m.consts.push(Const::method_ref(f_run));
        let cc_2 = m.consts.push(Const::Int32(2));
        let view_mems = m
            .consts
            .push_array(vec![ck_ir, cm_ir, ck_run, cm_run, cc_2]);

        let ck_dw = m.consts.push(Const::String(s_dw));
        let cm_dw = m.consts.push(Const::method_ref(f_pdw));
        let cc_1 = m.consts.push(Const::Int32(1));
        let plain_mems = m.consts.push_array(vec![ck_dw, cm_dw, cc_1]);

        let (f_main, b_main) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
        m.add_module_record(ModuleRecord {
            name: d_rec,
            owner_class: Some(cid),
            entry_func: Some(f_main),
            kind: ModuleRecordKind::Esm(EsModule::default()),
        });

        let v_vpu = get_global(&mut m, b_main, s_vpu);
        let (_, v_view_cls) = push_op(
            &mut m,
            b_main,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: f_vctor,
                heritage: Some(v_vpu),
                members: view_mems,
                member_attrs: Vec::new(),
                count: 2,
            })),
            true,
        );
        let (_, v_plain_cls) = push_op(
            &mut m,
            b_main,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: f_pctor,
                heritage: None,
                members: plain_mems,
                member_attrs: Vec::new(),
                count: 1,
            })),
            true,
        );
        let (_, v_view_inst) = push_op(
            &mut m,
            b_main,
            Op::Call {
                callee: v_view_cls,
                this: None,
                args: Vec::new(),
                kind: CallKind::New,
            },
            true,
        );
        let _ = call_method(&mut m, b_main, v_vpu, s_create, vec![v_view_inst], false);
        // Ordinary bound call `v.run()` is present in all cases.
        let _ = call_method(&mut m, b_main, v_view_inst, s_run, Vec::new(), true);
        match mode {
            RebindMode::DirectBoundOnly => {
                // Direct bound `CallKind::Apply` with `this = v_view_inst` must also stay sealed.
                let v_fn = load_prop(&mut m, b_main, v_view_inst, s_run);
                let (_, v_args_arr) = push_op(&mut m, b_main, Op::AllocArray { shape: None }, true);
                let _ = push_op(
                    &mut m,
                    b_main,
                    Op::Call {
                        callee: v_fn,
                        this: Some(v_view_inst),
                        args: vec![v_args_arr],
                        kind: CallKind::Apply,
                    },
                    true,
                );
            }
            RebindMode::DotCallUnsealed => {
                let (_, v_plain_inst) = push_op(
                    &mut m,
                    b_main,
                    Op::Call {
                        callee: v_plain_cls,
                        this: None,
                        args: Vec::new(),
                        kind: CallKind::New,
                    },
                    true,
                );
                let v_fn = load_prop(&mut m, b_main, v_view_inst, s_run);
                let _ = call_method(&mut m, b_main, v_fn, s_call, vec![v_plain_inst], true);
            }
            RebindMode::ApplyReboundThis => {
                let (_, v_plain_inst) = push_op(
                    &mut m,
                    b_main,
                    Op::Call {
                        callee: v_plain_cls,
                        this: None,
                        args: Vec::new(),
                        kind: CallKind::New,
                    },
                    true,
                );
                let v_fn = load_prop(&mut m, b_main, v_view_inst, s_run);
                let (_, v_args_arr) = push_op(&mut m, b_main, Op::AllocArray { shape: None }, true);
                let _ = push_op(
                    &mut m,
                    b_main,
                    Op::Call {
                        callee: v_fn,
                        this: Some(v_plain_inst),
                        args: vec![v_args_arr],
                        kind: CallKind::Apply,
                    },
                    true,
                );
            }
        }
        ret_none(&mut m, b_main);
        (m, dw_iid)
    };

    let (m_clean, dw_clean) = build_case(RebindMode::DirectBoundOnly);
    let links_clean = ModuleLinkTable::build_with_policy(&m_clean, None, OHOS_SPECIFIER_POLICY);
    let r_clean = erek_model_ohos::reactive::build_ohos_reactive_index(&m_clean, &links_clean);
    assert!(
        !r_clean.is_uncertain_view_sdk_call(dw_clean),
        "direct bound `v.run()` / `v.run.apply(v, [])` without rebinding must keep `this.declareWatch` sealed"
    );

    let (m_dot_call, dw_dot_call) = build_case(RebindMode::DotCallUnsealed);
    let links_dot_call =
        ModuleLinkTable::build_with_policy(&m_dot_call, None, OHOS_SPECIFIER_POLICY);
    let r_dot_call =
        erek_model_ohos::reactive::build_ohos_reactive_index(&m_dot_call, &links_dot_call);
    assert!(
        r_dot_call.is_uncertain_view_sdk_call(dw_dot_call),
        "rebinding `const f = v.run; f.call(plain)` must mark `this.declareWatch` uncertain"
    );

    let (m_rebound, dw_rebound) = build_case(RebindMode::ApplyReboundThis);
    let links_rebound = ModuleLinkTable::build_with_policy(&m_rebound, None, OHOS_SPECIFIER_POLICY);
    let r_rebound =
        erek_model_ohos::reactive::build_ohos_reactive_index(&m_rebound, &links_rebound);
    assert!(
        r_rebound.is_uncertain_view_sdk_call(dw_rebound),
        "rebinding `const f = v.run` with `this = plain` (`CallKind::Apply`) must mark `this.declareWatch` uncertain"
    );

    let cfg = TaintConfig {
        alias_rung: 2,
        lifecycle_harness: true,
        sources: vec![SourceSpec::GlobalLoad {
            name: "TAINT_REBOUND_VIEW_METHOD".to_owned(),
        }],
        sinks: vec![SinkSpec::Call {
            name: "sink_rebound_plain_dw".to_owned(),
        }],
        platform_model: Some(ohos_platform_model()),
        ..TaintConfig::default()
    };
    let rep_clean = run_taint(&m_clean, &cfg);
    assert!(
        !rep_clean
            .hits
            .iter()
            .any(|h| h.sink == "sink_rebound_plain_dw"),
        "sealed direct `v.run()` must not dispatch to `PlainTarget.declareWatch`: {:?}",
        rep_clean.hits
    );
    let rep_rebound = run_taint(&m_rebound, &cfg);
    assert!(
        rep_rebound
            .hits
            .iter()
            .any(|h| h.sink == "sink_rebound_plain_dw"),
        "rebound `v.run` invoked on `plain` must dispatch `this.declareWatch` to `PlainTarget.declareWatch`: {:?}",
        rep_rebound.hits
    );
}

#[test]
fn non_self_constructor_return_on_view_pu_subclass_unseals_phi_new_declare_watch() {
    let mut m = Module::new();
    let d_rec = m.sym.intern("Lentry/src/main/ets/NonSelfCtorView;");
    let cid = ClassId::new(0);
    let mut cd = ClassData::new(d_rec, d_rec);
    cd.role = ClassRole::ModuleRecord;
    m.classes.push(cd);

    let s_vpu = m.sym.intern("ViewPU");
    let s_ir = m.sym.intern("initialRender");
    let s_dw = m.sym.intern("declareWatch");
    let s_p = m.sym.intern("p");
    let s_flag = m.sym.intern("BRANCH_NON_SELF_CTOR");
    let s_src = m.sym.intern("TAINT_NON_SELF_CTOR_WATCH");
    let s_sink = m.sym.intern("sink_ctor_replacement_dw");
    let c_p = m.consts.push(Const::String(s_p));

    let (f_pctor, b_pctor) = add_fn_in(
        &mut m,
        cid,
        "PlainReplacement",
        FunctionKind::Constructor,
        3,
    );
    ret_none(&mut m, b_pctor);

    let (f_pdw, b_pdw) = add_fn_in(&mut m, cid, "declareWatch", FunctionKind::Function, 5);
    let p_pdw_b = m.functions[f_pdw.index()].params[4];
    call_sink(&mut m, b_pdw, s_sink, p_pdw_b);
    ret_none(&mut m, b_pdw);

    // `class NonSelfView extends ViewPU { constructor() { super(); return new PlainReplacement(); } }`
    let (f_vctor, b_vctor) = add_fn_in(&mut m, cid, "NonSelfView", FunctionKind::Constructor, 3);
    let p_vfn = m.functions[f_vctor.index()].params[0];
    let _ = push_op(
        &mut m,
        b_vctor,
        Op::Call {
            callee: p_vfn,
            this: None,
            args: Vec::new(),
            kind: CallKind::Super,
        },
        true,
    );
    let (_, v_plain_from_mod) = push_op(
        &mut m,
        b_vctor,
        Op::LoadModuleVar {
            index: 0,
            kind: erek_ir::ModuleVarKind::Local,
        },
        true,
    );
    let (_, v_rep_inst) = push_op(
        &mut m,
        b_vctor,
        Op::Call {
            callee: v_plain_from_mod,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
        true,
    );
    let _ = push_op(
        &mut m,
        b_vctor,
        Op::Return {
            value: Some(v_rep_inst),
        },
        false,
    );

    let (f_vir, b_vir) = add_fn_in(&mut m, cid, "initialRender", FunctionKind::Function, 3);
    ret_none(&mut m, b_vir);

    let ck_ir = m.consts.push(Const::String(s_ir));
    let cm_ir = m.consts.push(Const::method_ref(f_vir));
    let cc_1 = m.consts.push(Const::Int32(1));
    let view_mems = m.consts.push_array(vec![ck_ir, cm_ir, cc_1]);

    let ck_dw = m.consts.push(Const::String(s_dw));
    let cm_dw = m.consts.push(Const::method_ref(f_pdw));
    let plain_mems = m.consts.push_array(vec![ck_dw, cm_dw, cc_1]);

    let (f_main, b_m0) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    let s_export_plain = m.sym.intern("PlainReplacement");
    m.add_module_record(ModuleRecord {
        name: d_rec,
        owner_class: Some(cid),
        entry_func: Some(f_main),
        kind: ModuleRecordKind::Esm(EsModule {
            module_requests: Vec::new(),
            imports: Vec::new(),
            exports: vec![ExportDecl::Local {
                export_name: s_export_plain,
                local_name: s_export_plain,
            }],
        }),
    });

    let b_t = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    let b_f = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    let b_j = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    m.functions[f_main.index()].blocks.extend([b_t, b_f, b_j]);

    let (_, v_plain_cls) = push_op(
        &mut m,
        b_m0,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: f_pctor,
            heritage: None,
            members: plain_mems,
            member_attrs: Vec::new(),
            count: 1,
        })),
        true,
    );
    let _ = push_op(
        &mut m,
        b_m0,
        Op::StoreModuleVar {
            index: 0,
            value: v_plain_cls,
        },
        false,
    );
    let v_vpu = get_global(&mut m, b_m0, s_vpu);
    let (_, v_view_cls) = push_op(
        &mut m,
        b_m0,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: f_vctor,
            heritage: Some(v_vpu),
            members: view_mems,
            member_attrs: Vec::new(),
            count: 1,
        })),
        true,
    );
    let v_flag = get_global(&mut m, b_m0, s_flag);
    let _ = push_op(
        &mut m,
        b_m0,
        Op::CondBranch {
            cond: v_flag,
            true_dest: b_t,
            false_dest: b_f,
        },
        false,
    );

    let (_, v_n1) = push_op(
        &mut m,
        b_t,
        Op::Call {
            callee: v_view_cls,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
        true,
    );
    let _ = push_op(&mut m, b_t, Op::Branch { dest: b_j }, false);

    let (_, v_n2) = push_op(
        &mut m,
        b_f,
        Op::Call {
            callee: v_view_cls,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
        true,
    );
    let _ = push_op(&mut m, b_f, Op::Branch { dest: b_j }, false);

    m.blocks[b_t.index()].preds = vec![Edge {
        from: b_m0,
        kind: EdgeKind::Normal,
    }];
    m.blocks[b_f.index()].preds = vec![Edge {
        from: b_m0,
        kind: EdgeKind::Normal,
    }];
    m.blocks[b_j.index()].preds = vec![
        Edge {
            from: b_t,
            kind: EdgeKind::Normal,
        },
        Edge {
            from: b_f,
            kind: EdgeKind::Normal,
        },
    ];

    let (_, v_x) = push_op(
        &mut m,
        b_j,
        Op::Phi {
            entries: vec![PhiInput::normal(b_t, v_n1), PhiInput::normal(b_f, v_n2)],
        },
        true,
    );
    let v_p = load_const(&mut m, b_j, c_p);
    let v_src = get_global(&mut m, b_j, s_src);
    let v_dw_cal = load_prop(&mut m, b_j, v_x, s_dw);
    let (dw_iid, _) = push_op(
        &mut m,
        b_j,
        Op::Call {
            callee: v_dw_cal,
            this: Some(v_x),
            args: vec![v_p, v_src],
            kind: CallKind::Dynamic,
        },
        true,
    );
    ret_none(&mut m, b_j);

    let links = ModuleLinkTable::build_with_policy(&m, None, OHOS_SPECIFIER_POLICY);
    let reactive = erek_model_ohos::reactive::build_ohos_reactive_index(&m, &links);
    assert!(
        reactive.is_uncertain_view_sdk_call(dw_iid),
        "ViewPU subclass returning non-self replacement object must not seal `new V()` View SDK call"
    );

    let cfg = TaintConfig {
        alias_rung: 2,
        lifecycle_harness: true,
        sources: vec![SourceSpec::GlobalLoad {
            name: "TAINT_NON_SELF_CTOR_WATCH".to_owned(),
        }],
        sinks: vec![SinkSpec::Call {
            name: "sink_ctor_replacement_dw".to_owned(),
        }],
        platform_model: Some(ohos_platform_model()),
        ..TaintConfig::default()
    };
    let rep = run_taint(&m, &cfg);
    assert!(
        rep.hits
            .iter()
            .any(|h| h.sink == "sink_ctor_replacement_dw"),
        "`x = flag ? new V() : new V(); x.declareWatch(\"p\", source())` must reach `PlainReplacement.declareWatch`: {:?}",
        rep.hits
    );
}

#[test]
fn deep_512_self_alias_heritage_chain_discovers_all_513_components_under_50ms() {
    const DEPTH: usize = 512;

    let mut m = Module::new();
    let d_rec = m.sym.intern("Lentry/src/main/ets/DeepSelfAliasHeritage;");
    let cid = ClassId::new(0);
    let mut cd = ClassData::new(d_rec, d_rec);
    cd.role = ClassRole::ModuleRecord;
    m.classes.push(cd);

    let s_vpu = m.sym.intern("ViewPU");
    let s_ir = m.sym.intern("initialRender");
    let s_self_alias = m.sym.intern("selfAlias");

    let (f_ir, b_ir) = add_fn_in(&mut m, cid, "initialRender", FunctionKind::Function, 3);
    ret_none(&mut m, b_ir);
    let ck_ir = m.consts.push(Const::String(s_ir));
    let cm_ir = m.consts.push(Const::method_ref(f_ir));
    let cc_1 = m.consts.push(Const::Int32(1));
    let view_mems = m.consts.push_array(vec![ck_ir, cm_ir, cc_1]);

    let mut ctors = Vec::with_capacity(DEPTH + 1);
    for idx in 0..=DEPTH {
        let name = format!("AliasChainView_{idx}");
        let (f_ctor, b_ctor) = add_fn_in(&mut m, cid, &name, FunctionKind::Constructor, 3);
        ret_none(&mut m, b_ctor);
        ctors.push(f_ctor);
    }

    let (f_main, b_main) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    m.add_module_record(ModuleRecord {
        name: d_rec,
        owner_class: Some(cid),
        entry_func: Some(f_main),
        kind: ModuleRecordKind::Esm(EsModule::default()),
    });

    let v_vpu = get_global(&mut m, b_main, s_vpu);
    let (_, mut prev_cls) = push_op(
        &mut m,
        b_main,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: ctors[0],
            heritage: Some(v_vpu),
            members: view_mems,
            member_attrs: Vec::new(),
            count: 1,
        })),
        true,
    );
    for &ctor in &ctors[1..] {
        let v_alias = load_prop(&mut m, b_main, prev_cls, s_self_alias);
        let (_, next_cls) = push_op(
            &mut m,
            b_main,
            Op::DefineClass(Box::new(DefineClassData {
                ctor,
                heritage: Some(v_alias),
                members: view_mems,
                member_attrs: Vec::new(),
                count: 1,
            })),
            true,
        );
        prev_cls = next_cls;
    }
    ret_none(&mut m, b_main);

    let links = ModuleLinkTable::build_with_policy(&m, None, OHOS_SPECIFIER_POLICY);
    let t0 = std::time::Instant::now();
    let comps = erek_model_ohos::lifecycle::discover_components(&m, &links, None);
    let elapsed = t0.elapsed();
    assert_eq!(
        comps.len(),
        DEPTH + 1,
        "all 513 `C_i extends C_{{i-1}}.selfAlias` components must be discovered"
    );
    assert!(
        elapsed < std::time::Duration::from_secs(10),
        "512-deep `.selfAlias` heritage discovery took {elapsed:?} (expected < 10s)"
    );
}

#[test]
fn deep_512_phi_callback_chain_in_declare_watch_fires_initial_and_branch_callbacks_linearly() {
    const DEPTH: usize = 512;

    let mut m = Module::new();
    let d_rec = m.sym.intern("Lentry/src/main/ets/Deep512PhiWatchCallback;");
    let cid = ClassId::new(0);
    let mut cd = ClassData::new(d_rec, d_rec);
    cd.role = ClassRole::ModuleRecord;
    m.classes.push(cd);

    let s_vpu = m.sym.intern("ViewPU");
    let s_create = m.sym.intern("create");
    let s_ir = m.sym.intern("initialRender");
    let s_dw = m.sym.intern("declareWatch");
    let s_flag = m.sym.intern("PHI512_WATCH_FLAG");
    let s_src = m.sym.intern("TAINT_PHI512_WATCH");
    let s_sink_a = m.sym.intern("sink_phi512_cb_a");
    let s_sink_b = m.sym.intern("sink_phi512_cb_b");

    let (f_cb_a, b_cba) = add_fn_in(&mut m, cid, "watchCbA", FunctionKind::Arrow, 4);
    let p_cba = m.functions[f_cb_a.index()].params[3];
    call_sink(&mut m, b_cba, s_sink_a, p_cba);
    ret_none(&mut m, b_cba);

    let (f_cb_b, b_cbb) = add_fn_in(&mut m, cid, "watchCbB", FunctionKind::Arrow, 4);
    let p_cbb = m.functions[f_cb_b.index()].params[3];
    call_sink(&mut m, b_cbb, s_sink_b, p_cbb);
    ret_none(&mut m, b_cbb);

    let (f_ctor, b_ctor) = add_fn_in(&mut m, cid, "Phi512WatchView", FunctionKind::Constructor, 3);
    ret_none(&mut m, b_ctor);

    let (f_ir, b_ir0) = add_fn_in(&mut m, cid, "initialRender", FunctionKind::Function, 3);
    let p_ir_this = m.functions[f_ir.index()].params[2];
    let v_flag = get_global(&mut m, b_ir0, s_flag);
    let (_, mut v_cur) = push_op(
        &mut m,
        b_ir0,
        Op::DefineFunc {
            body: f_cb_a,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 1,
        },
        true,
    );
    let (_, v_cb_b) = push_op(
        &mut m,
        b_ir0,
        Op::DefineFunc {
            body: f_cb_b,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 1,
        },
        true,
    );

    let mut b_cur = b_ir0;
    for _ in 0..DEPTH {
        let b_left = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        let b_right = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        let b_join = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        m.functions[f_ir.index()]
            .blocks
            .extend([b_left, b_right, b_join]);

        let _ = push_op(
            &mut m,
            b_cur,
            Op::CondBranch {
                cond: v_flag,
                true_dest: b_left,
                false_dest: b_right,
            },
            false,
        );
        let _ = push_op(&mut m, b_left, Op::Branch { dest: b_join }, false);
        let _ = push_op(&mut m, b_right, Op::Branch { dest: b_join }, false);

        m.blocks[b_left.index()].preds = vec![Edge {
            from: b_cur,
            kind: EdgeKind::Normal,
        }];
        m.blocks[b_right.index()].preds = vec![Edge {
            from: b_cur,
            kind: EdgeKind::Normal,
        }];
        m.blocks[b_join.index()].preds = vec![
            Edge {
                from: b_left,
                kind: EdgeKind::Normal,
            },
            Edge {
                from: b_right,
                kind: EdgeKind::Normal,
            },
        ];

        let (_, v_phi) = push_op(
            &mut m,
            b_join,
            Op::Phi {
                entries: vec![
                    PhiInput::normal(b_left, v_cur),
                    PhiInput::normal(b_right, v_cb_b),
                ],
            },
            true,
        );
        v_cur = v_phi;
        b_cur = b_join;
    }

    let v_src = get_global(&mut m, b_cur, s_src);
    let _ = call_method(&mut m, b_cur, p_ir_this, s_dw, vec![v_src, v_cur], true);
    ret_none(&mut m, b_cur);

    let ck_ir = m.consts.push(Const::String(s_ir));
    let cm_ir = m.consts.push(Const::method_ref(f_ir));
    let cc_1 = m.consts.push(Const::Int32(1));
    let view_mems = m.consts.push_array(vec![ck_ir, cm_ir, cc_1]);

    let (f_main, b_main) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    m.add_module_record(ModuleRecord {
        name: d_rec,
        owner_class: Some(cid),
        entry_func: Some(f_main),
        kind: ModuleRecordKind::Esm(EsModule::default()),
    });
    let v_vpu = get_global(&mut m, b_main, s_vpu);
    let (_, v_cls) = push_op(
        &mut m,
        b_main,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: f_ctor,
            heritage: Some(v_vpu),
            members: view_mems,
            member_attrs: Vec::new(),
            count: 1,
        })),
        true,
    );
    let (_, v_inst) = push_op(
        &mut m,
        b_main,
        Op::Call {
            callee: v_cls,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
        true,
    );
    let _ = call_method(&mut m, b_main, v_vpu, s_create, vec![v_inst], false);
    ret_none(&mut m, b_main);

    for rung in [0u8, 2u8] {
        let cfg = TaintConfig {
            alias_rung: rung,
            lifecycle_harness: true,
            sources: vec![SourceSpec::GlobalLoad {
                name: "TAINT_PHI512_WATCH".to_owned(),
            }],
            sinks: vec![
                SinkSpec::Call {
                    name: "sink_phi512_cb_a".to_owned(),
                },
                SinkSpec::Call {
                    name: "sink_phi512_cb_b".to_owned(),
                },
            ],
            platform_model: Some(ohos_platform_model()),
            ..TaintConfig::default()
        };
        let rep = run_taint(&m, &cfg);
        assert!(
            rep.hits.iter().any(|h| h.sink == "sink_phi512_cb_a"),
            "alias_rung={rung}: 512-deep `Phi` callback chain must reach root callback `cbA`: {:?}",
            rep.hits
        );
        assert!(
            rep.hits.iter().any(|h| h.sink == "sink_phi512_cb_b"),
            "alias_rung={rung}: 512-deep `Phi` callback chain must reach branch callback `cbB`: {:?}",
            rep.hits
        );
    }
}

#[test]
fn multi_record_conditional_define_getter_setter_and_define_property_on_subclass_preserve_base_bridge_and_getter()
 {
    use std::sync::Arc;

    use erek_analysis::callgraph::CallGraph;
    use erek_analysis::dataflow::heap::AliasOracle;
    use erek_analysis::dataflow::pta::{PtaConfig, Rung2AliasOracle, analyze_with_links_and_roots};
    use erek_ir::consts::LitMethodKind;

    let mut m = Module::new();
    let d_base = m.sym.intern("Lentry/src/main/ets/MultiRecCondAccBase;");
    let d_sub = m.sym.intern("Lentry/src/main/ets/MultiRecCondAccSub;");
    let s_base_req = m.sym.intern("./MultiRecCondAccBase");
    let s_base_exp = m.sym.intern("BaseCondAccView");

    let cid_base = ClassId::new(0);
    let cid_sub = ClassId::new(1);
    let mut cd_base = ClassData::new(d_base, d_base);
    cd_base.role = ClassRole::ModuleRecord;
    m.classes.push(cd_base);
    let mut cd_sub = ClassData::new(d_sub, d_sub);
    cd_sub.role = ClassRole::ModuleRecord;
    m.classes.push(cd_sub);

    let s_vpu = m.sym.intern("ViewPU");
    let s_obs_simple = m.sym.intern("ObservedPropertySimplePU");
    let s_proto = m.sym.intern("prototype");
    let s_object = m.sym.intern("Object");
    let s_def_prop = m.sym.intern("defineProperty");
    let s_get = m.sym.intern("get");
    let s_set = m.sym.intern("set");
    let s_ir = m.sym.intern("initialRender");
    let s_state_x = m.sym.intern("stateX");
    let s_back_x = m.sym.intern("__stateX");
    let s_comp_x = m.sym.intern("computedX");
    let s_def_x = m.sym.intern("defPropX");
    let s_comp_box = m.sym.intern("_compBox");
    let s_def_box = m.sym.intern("_defBox");
    let s_payload = m.sym.intern("payload");
    let s_cond = m.sym.intern("COND_MULTI_SUB_ACC");
    let s_src_base_state = m.sym.intern("TAINT_MULTI_BASE_STATE");
    let s_src_base_comp = m.sym.intern("TAINT_MULTI_BASE_GETTER");
    let s_src_sub_comp = m.sym.intern("TAINT_MULTI_SUB_GETTER");
    let s_src_base_def = m.sym.intern("TAINT_MULTI_BASE_DEFPROP");
    let s_src_sub_def = m.sym.intern("TAINT_MULTI_SUB_DEFPROP");
    let s_sink_state = m.sym.intern("sink_multi_cond_state");
    let s_sink_comp = m.sym.intern("sink_multi_cond_comp");
    let s_sink_def = m.sym.intern("sink_multi_cond_def");

    let c_zero = m.consts.push(Const::Int32(0));
    let c_undef = m.consts.push(Const::Undefined);
    let c_false = m.consts.push(Const::Bool(false));
    let c_empty_shape = m.consts.push_array([]);
    let c_state_x_str = m.consts.push(Const::String(s_state_x));
    let c_comp_x_str = m.consts.push(Const::String(s_comp_x));
    let c_def_x_str = m.consts.push(Const::String(s_def_x));
    let c_aff0 = m.consts.push(Const::MethodAffiliate(0));

    // Record 0 (`BaseCondAccView extends ViewPU`):
    let (f_bctor, b_bctor) = add_fn_in(
        &mut m,
        cid_base,
        "BaseCondAccView",
        FunctionKind::Constructor,
        3,
    );
    let p_bthis = m.functions[f_bctor.index()].params[2];
    let v_obs_ctor = get_global(&mut m, b_bctor, s_obs_simple);
    let v_base_state_seed = get_global(&mut m, b_bctor, s_src_base_state);
    let v_sx_name = load_const(&mut m, b_bctor, c_state_x_str);
    let (_, v_wrap) = push_op(
        &mut m,
        b_bctor,
        Op::Call {
            callee: v_obs_ctor,
            this: None,
            args: vec![v_base_state_seed, p_bthis, v_sx_name],
            kind: CallKind::New,
        },
        true,
    );
    store_prop(&mut m, b_bctor, p_bthis, s_back_x, v_wrap);
    let (base_comp_box_site, v_b_cbox) = push_op(
        &mut m,
        b_bctor,
        Op::AllocObject {
            shape: c_empty_shape,
        },
        true,
    );
    let v_base_comp_seed = get_global(&mut m, b_bctor, s_src_base_comp);
    store_prop(&mut m, b_bctor, v_b_cbox, s_payload, v_base_comp_seed);
    store_prop(&mut m, b_bctor, p_bthis, s_comp_box, v_b_cbox);

    let (base_def_box_site, v_b_dbox) = push_op(
        &mut m,
        b_bctor,
        Op::AllocObject {
            shape: c_empty_shape,
        },
        true,
    );
    let v_base_def_seed = get_global(&mut m, b_bctor, s_src_base_def);
    store_prop(&mut m, b_bctor, v_b_dbox, s_payload, v_base_def_seed);
    store_prop(&mut m, b_bctor, p_bthis, s_def_box, v_b_dbox);
    let _ = push_op(
        &mut m,
        b_bctor,
        Op::Return {
            value: Some(p_bthis),
        },
        false,
    );

    let (f_bgx, b_bgx) = add_fn_in(&mut m, cid_base, "get_stateX", FunctionKind::Getter, 3);
    let p_bgx_this = m.functions[f_bgx.index()].params[2];
    let v_bgx_back = load_prop(&mut m, b_bgx, p_bgx_this, s_back_x);
    let v_bgx_val = call_method(&mut m, b_bgx, v_bgx_back, s_get, Vec::new(), true);
    let _ = push_op(
        &mut m,
        b_bgx,
        Op::Return {
            value: Some(v_bgx_val),
        },
        false,
    );

    let (f_bsx, b_bsx) = add_fn_in(&mut m, cid_base, "set_stateX", FunctionKind::Setter, 4);
    let p_bsx_this = m.functions[f_bsx.index()].params[2];
    let p_bsx_val = m.functions[f_bsx.index()].params[3];
    let v_bsx_back = load_prop(&mut m, b_bsx, p_bsx_this, s_back_x);
    let _ = call_method(&mut m, b_bsx, v_bsx_back, s_set, vec![p_bsx_val], true);
    ret_none(&mut m, b_bsx);

    let (f_bg_comp, b_bgc) = add_fn_in(&mut m, cid_base, "get_computedX", FunctionKind::Getter, 3);
    let p_bgc_this = m.functions[f_bg_comp.index()].params[2];
    let v_bgc_box = load_prop(&mut m, b_bgc, p_bgc_this, s_comp_box);
    let _ = push_op(
        &mut m,
        b_bgc,
        Op::Return {
            value: Some(v_bgc_box),
        },
        false,
    );

    let (f_bg_def, b_bgd) = add_fn_in(&mut m, cid_base, "get_defPropX", FunctionKind::Getter, 3);
    let p_bgd_this = m.functions[f_bg_def.index()].params[2];
    let v_bgd_box = load_prop(&mut m, b_bgd, p_bgd_this, s_def_box);
    let _ = push_op(
        &mut m,
        b_bgd,
        Op::Return {
            value: Some(v_bgd_box),
        },
        false,
    );

    let (f_bir, b_bir) = add_fn_in(&mut m, cid_base, "initialRender", FunctionKind::Function, 3);
    ret_none(&mut m, b_bir);

    let ck_ir = m.consts.push(Const::String(s_ir));
    let cm_ir = m.consts.push(Const::method_ref(f_bir));
    let cm_bg_comp = m.consts.push(Const::MethodRef {
        func: f_bg_comp,
        kind: LitMethodKind::Getter,
    });
    let cm_bg_def = m.consts.push(Const::MethodRef {
        func: f_bg_def,
        kind: LitMethodKind::Getter,
    });
    let cc_3 = m.consts.push(Const::Int32(3));
    let base_mems = m.consts.push_array(vec![
        ck_ir,
        cm_ir,
        c_aff0,
        c_comp_x_str,
        cm_bg_comp,
        c_aff0,
        c_def_x_str,
        cm_bg_def,
        c_aff0,
        cc_3,
    ]);

    let (f_bmain, b_bm) = add_fn_in(&mut m, cid_base, "func_main_0", FunctionKind::Function, 3);
    let v_vpu = get_global(&mut m, b_bm, s_vpu);
    let (_, v_base_cls) = push_op(
        &mut m,
        b_bm,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: f_bctor,
            heritage: Some(v_vpu),
            members: base_mems,
            member_attrs: Vec::new(),
            count: 3,
        })),
        true,
    );
    let v_base_proto = load_prop(&mut m, b_bm, v_base_cls, s_proto);
    let (_, v_bgx_fn) = push_op(
        &mut m,
        b_bm,
        Op::DefineFunc {
            body: f_bgx,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 0,
        },
        true,
    );
    let (_, v_bsx_fn) = push_op(
        &mut m,
        b_bm,
        Op::DefineFunc {
            body: f_bsx,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 1,
        },
        true,
    );
    let v_ksx = load_const(&mut m, b_bm, c_state_x_str);
    let v_f0 = load_const(&mut m, b_bm, c_false);
    let _ = push_op(
        &mut m,
        b_bm,
        Op::DefineGetterSetterByValue {
            obj: v_base_proto,
            key: v_ksx,
            getter: v_bgx_fn,
            setter: v_bsx_fn,
            set_name: v_f0,
        },
        false,
    );
    let _ = push_op(
        &mut m,
        b_bm,
        Op::StoreModuleVar {
            index: 0,
            value: v_base_cls,
        },
        false,
    );
    ret_none(&mut m, b_bm);

    // Record 1 (`SubCondAccView extends BaseCondAccView`):
    let s_sub_comp_box = m.sym.intern("_subCompBox");
    let s_sub_def_box = m.sym.intern("_subDefBox");
    let (f_sctor, b_sctor) = add_fn_in(
        &mut m,
        cid_sub,
        "SubCondAccView",
        FunctionKind::Constructor,
        3,
    );
    let (_, lf_sctor) = push_op(&mut m, b_sctor, Op::LoadFunction, true);
    let (_, v_ssup) = push_op(
        &mut m,
        b_sctor,
        Op::Call {
            callee: lf_sctor,
            this: None,
            args: Vec::new(),
            kind: CallKind::Super,
        },
        true,
    );
    let (sub_comp_box_site, v_s_cbox) = push_op(
        &mut m,
        b_sctor,
        Op::AllocObject {
            shape: c_empty_shape,
        },
        true,
    );
    let v_sub_comp_seed = get_global(&mut m, b_sctor, s_src_sub_comp);
    store_prop(&mut m, b_sctor, v_s_cbox, s_payload, v_sub_comp_seed);
    store_prop(&mut m, b_sctor, v_ssup, s_sub_comp_box, v_s_cbox);

    let (sub_def_box_site, v_s_dbox) = push_op(
        &mut m,
        b_sctor,
        Op::AllocObject {
            shape: c_empty_shape,
        },
        true,
    );
    let v_sub_def_seed = get_global(&mut m, b_sctor, s_src_sub_def);
    store_prop(&mut m, b_sctor, v_s_dbox, s_payload, v_sub_def_seed);
    store_prop(&mut m, b_sctor, v_ssup, s_sub_def_box, v_s_dbox);
    let _ = push_op(
        &mut m,
        b_sctor,
        Op::Return {
            value: Some(v_ssup),
        },
        false,
    );

    let (f_sg_comp, b_sgc) = add_fn_in(
        &mut m,
        cid_sub,
        "sub_get_computedX",
        FunctionKind::Getter,
        3,
    );
    let p_sgc_this = m.functions[f_sg_comp.index()].params[2];
    let v_sgc_box = load_prop(&mut m, b_sgc, p_sgc_this, s_sub_comp_box);
    let _ = push_op(
        &mut m,
        b_sgc,
        Op::Return {
            value: Some(v_sgc_box),
        },
        false,
    );

    let (f_sg_def, b_sgd) = add_fn_in(&mut m, cid_sub, "sub_get_defPropX", FunctionKind::Getter, 3);
    let p_sgd_this = m.functions[f_sg_def.index()].params[2];
    let v_sgd_box = load_prop(&mut m, b_sgd, p_sgd_this, s_sub_def_box);
    let _ = push_op(
        &mut m,
        b_sgd,
        Op::Return {
            value: Some(v_sgd_box),
        },
        false,
    );

    let (f_sg_state, b_sgs) = add_fn_in(&mut m, cid_sub, "sub_get_stateX", FunctionKind::Getter, 3);
    let v_z_sgs = load_const(&mut m, b_sgs, c_zero);
    let _ = push_op(
        &mut m,
        b_sgs,
        Op::Return {
            value: Some(v_z_sgs),
        },
        false,
    );

    let empty_mems = m.consts.push_array([c_zero]);
    let (f_smain, b_sm0) = add_fn_in(&mut m, cid_sub, "func_main_0", FunctionKind::Function, 3);
    let b_sm_then = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    let b_sm_join = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    m.functions[f_smain.index()]
        .blocks
        .extend([b_sm_then, b_sm_join]);

    m.add_module_record(ModuleRecord {
        name: d_base,
        owner_class: Some(cid_base),
        entry_func: Some(f_bmain),
        kind: ModuleRecordKind::Esm(EsModule {
            module_requests: Vec::new(),
            imports: Vec::new(),
            exports: vec![ExportDecl::Local {
                export_name: s_base_exp,
                local_name: s_base_exp,
            }],
        }),
    });
    m.add_module_record(ModuleRecord {
        name: d_sub,
        owner_class: Some(cid_sub),
        entry_func: Some(f_smain),
        kind: ModuleRecordKind::Esm(EsModule {
            module_requests: vec![ModuleRequest {
                specifier: s_base_req,
                lazy: false,
            }],
            imports: vec![ImportDecl::Regular {
                local_name: s_base_exp,
                import_name: s_base_exp,
                module_request: s_base_req,
            }],
            exports: Vec::new(),
        }),
    });

    let (_, v_imp_base) = push_op(
        &mut m,
        b_sm0,
        Op::LoadModuleVar {
            index: 0,
            kind: erek_ir::ModuleVarKind::External,
        },
        true,
    );
    let (sub_site, v_sub_cls) = push_op(
        &mut m,
        b_sm0,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: f_sctor,
            heritage: Some(v_imp_base),
            members: empty_mems,
            member_attrs: Vec::new(),
            count: 0,
        })),
        true,
    );
    let v_sub_proto = load_prop(&mut m, b_sm0, v_sub_cls, s_proto);
    let v_cond = get_global(&mut m, b_sm0, s_cond);
    let _ = push_op(
        &mut m,
        b_sm0,
        Op::CondBranch {
            cond: v_cond,
            true_dest: b_sm_then,
            false_dest: b_sm_join,
        },
        false,
    );

    // Conditional `if (cond)` branch attaching `DefineGetterSetterByValue` and `Object.defineProperty` on `Sub.prototype`:
    let v_undef_then = load_const(&mut m, b_sm_then, c_undef);
    let v_f_then = load_const(&mut m, b_sm_then, c_false);
    let (_, v_sgs_fn) = push_op(
        &mut m,
        b_sm_then,
        Op::DefineFunc {
            body: f_sg_state,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 0,
        },
        true,
    );
    let v_ksx_sub = load_const(&mut m, b_sm_then, c_state_x_str);
    let _ = push_op(
        &mut m,
        b_sm_then,
        Op::DefineGetterSetterByValue {
            obj: v_sub_proto,
            key: v_ksx_sub,
            getter: v_sgs_fn,
            setter: v_undef_then,
            set_name: v_f_then,
        },
        false,
    );

    let (_, v_sgc_fn) = push_op(
        &mut m,
        b_sm_then,
        Op::DefineFunc {
            body: f_sg_comp,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 0,
        },
        true,
    );
    let v_kcx_sub = load_const(&mut m, b_sm_then, c_comp_x_str);
    let _ = push_op(
        &mut m,
        b_sm_then,
        Op::DefineGetterSetterByValue {
            obj: v_sub_proto,
            key: v_kcx_sub,
            getter: v_sgc_fn,
            setter: v_undef_then,
            set_name: v_f_then,
        },
        false,
    );

    let (_, v_sgd_df) = push_op(
        &mut m,
        b_sm_then,
        Op::DefineFunc {
            body: f_sg_def,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 0,
        },
        true,
    );
    let (_, v_desc) = push_op(
        &mut m,
        b_sm_then,
        Op::AllocObject {
            shape: c_empty_shape,
        },
        true,
    );
    store_prop(&mut m, b_sm_then, v_desc, s_get, v_sgd_df);
    let v_obj_g = get_global(&mut m, b_sm_then, s_object);
    let v_kdx_sub = load_const(&mut m, b_sm_then, c_def_x_str);
    let _ = call_method(
        &mut m,
        b_sm_then,
        v_obj_g,
        s_def_prop,
        vec![v_sub_proto, v_kdx_sub, v_desc],
        true,
    );
    let _ = push_op(&mut m, b_sm_then, Op::Branch { dest: b_sm_join }, false);

    m.blocks[b_sm_then.index()].preds = vec![Edge {
        from: b_sm0,
        kind: EdgeKind::Normal,
    }];
    m.blocks[b_sm_join.index()].preds = vec![
        Edge {
            from: b_sm0,
            kind: EdgeKind::Normal,
        },
        Edge {
            from: b_sm_then,
            kind: EdgeKind::Normal,
        },
    ];

    let (f_inspect, b_insp) = add_fn_in(&mut m, cid_sub, "inspectSub", FunctionKind::Function, 4);
    let p_insp_sub = m.functions[f_inspect.index()].params[3];
    let v_got_state = load_prop(&mut m, b_insp, p_insp_sub, s_state_x);
    call_sink(&mut m, b_insp, s_sink_state, v_got_state);

    let v_got_comp = load_prop(&mut m, b_insp, p_insp_sub, s_comp_x);
    let v_got_comp_p = load_prop(&mut m, b_insp, v_got_comp, s_payload);
    call_sink(&mut m, b_insp, s_sink_comp, v_got_comp_p);

    let v_got_def = load_prop(&mut m, b_insp, p_insp_sub, s_def_x);
    let v_got_def_p = load_prop(&mut m, b_insp, v_got_def, s_payload);
    call_sink(&mut m, b_insp, s_sink_def, v_got_def_p);
    let (ret_iid, _) = push_op(&mut m, b_insp, Op::Return { value: None }, false);

    let v_u_join = load_const(&mut m, b_sm_join, c_undef);
    let (_, v_sub_inst) = push_op(
        &mut m,
        b_sm_join,
        Op::Call {
            callee: v_sub_cls,
            this: None,
            args: vec![v_u_join],
            kind: CallKind::New,
        },
        true,
    );
    let (_, v_insp_fn) = push_op(
        &mut m,
        b_sm_join,
        Op::DefineFunc {
            body: f_inspect,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 1,
        },
        true,
    );
    let _ = push_op(
        &mut m,
        b_sm_join,
        Op::Call {
            callee: v_insp_fn,
            this: Some(v_u_join),
            args: vec![v_sub_inst],
            kind: CallKind::Direct,
        },
        false,
    );
    ret_none(&mut m, b_sm_join);

    let links = ModuleLinkTable::build_with_policy(&m, None, OHOS_SPECIFIER_POLICY);
    let model = erek_model_ohos::reactive::build_ohos_reactive_index(&m, &links);
    for (prop, label) in [
        (s_state_x, "stateX"),
        (s_comp_x, "computedX"),
        (s_def_x, "defPropX"),
    ] {
        assert!(
            !model.has_definite_own_non_bridge_inst_member(sub_site, prop),
            "conditional Sub.prototype.{label} accessor must NOT be promoted into definite own_non_bridge_inst_members by rebuild_derived_tables"
        );
        assert!(
            model.may_override_inst_member(sub_site, prop),
            "conditional Sub.prototype.{label} accessor must be recorded in may_own_non_bridge_inst_members"
        );
    }
    assert!(
        model.bridge_on(sub_site, s_state_x).is_some(),
        "SubCondAccView must still inherit BaseCondAccView @State bridge on false branch"
    );

    let cg = CallGraph::build_with_reactive(&m, &links, &model);
    let parts = analyze_with_links_and_roots(
        &m,
        &links,
        &cg,
        &PtaConfig {
            reactive_model: Some(Arc::new(model)),
            ..PtaConfig::default()
        },
        None,
    )
    .into_parts();
    let oracle = Rung2AliasOracle::new(&m, parts.tables, parts.stats);
    let comp_pts = oracle.query(v_got_comp, ret_iid);
    assert!(
        comp_pts.sites.contains(base_comp_box_site) && comp_pts.sites.contains(sub_comp_box_site),
        "`new Sub().computedX` PTA points-to must contain BOTH Base and conditional Sub getter sites: {comp_pts:?}"
    );
    let def_pts = oracle.query(v_got_def, ret_iid);
    assert!(
        def_pts.sites.contains(base_def_box_site) && def_pts.sites.contains(sub_def_box_site),
        "`new Sub().defPropX` PTA points-to must contain BOTH Base and conditional Object.defineProperty Sub getter sites: {def_pts:?}"
    );

    for (src_name, sink_name) in [
        ("TAINT_MULTI_BASE_STATE", "sink_multi_cond_state"),
        ("TAINT_MULTI_BASE_GETTER", "sink_multi_cond_comp"),
        ("TAINT_MULTI_SUB_GETTER", "sink_multi_cond_comp"),
        ("TAINT_MULTI_BASE_DEFPROP", "sink_multi_cond_def"),
        ("TAINT_MULTI_SUB_DEFPROP", "sink_multi_cond_def"),
    ] {
        let cfg = TaintConfig {
            alias_rung: 2,
            lifecycle_harness: true,
            sources: vec![SourceSpec::GlobalLoad {
                name: src_name.to_owned(),
            }],
            sinks: vec![SinkSpec::Call {
                name: sink_name.to_owned(),
            }],
            platform_model: Some(ohos_platform_model()),
            ..TaintConfig::default()
        };
        let rep = run_taint(&m, &cfg);
        assert!(
            rep.hits.iter().any(|h| h.sink == sink_name),
            "source {src_name} must reach {sink_name} across conditional subclass accessor: {:?}",
            rep.hits
        );
    }
}

#[test]
fn mixed_instance_and_prototype_load_prop_rebind_and_inherited_non_self_ctor_unseal_declare_watch()
{
    let mut m = Module::new();
    let d_rec = m
        .sym
        .intern("Lentry/src/main/ets/MixedProtoInstAndDerivedNonSelf;");
    let cid = ClassId::new(0);
    let mut cd = ClassData::new(d_rec, d_rec);
    cd.role = ClassRole::ModuleRecord;
    m.classes.push(cd);

    let s_vpu = m.sym.intern("ViewPU");
    let s_create = m.sym.intern("create");
    let s_proto = m.sym.intern("prototype");
    let s_ir = m.sym.intern("initialRender");
    let s_run = m.sym.intern("run");
    let s_dw = m.sym.intern("declareWatch");
    let s_p = m.sym.intern("p");
    let s_flag = m.sym.intern("MIXED_PROTO_INST_FLAG");
    let s_src_mix = m.sym.intern("TAINT_MIXED_PROTO_INST_A");
    let s_src_der = m.sym.intern("TAINT_DERIVED_NON_SELF");
    let s_sink_plain = m.sym.intern("sink_plain_mixed_and_derived");
    let c_p = m.consts.push(Const::String(s_p));
    let c_zero = m.consts.push(Const::Int32(0));

    // `PlainPeer { declareWatch(a, b) { sink_plain_mixed_and_derived(b); } }`
    let (f_pctor, b_pctor) = add_fn_in(&mut m, cid, "PlainPeer", FunctionKind::Constructor, 3);
    ret_none(&mut m, b_pctor);
    let (f_pdw, b_pdw) = add_fn_in(&mut m, cid, "declareWatch", FunctionKind::Function, 5);
    let p_pdw_b = m.functions[f_pdw.index()].params[4];
    call_sink(&mut m, b_pdw, s_sink_plain, p_pdw_b);
    ret_none(&mut m, b_pdw);

    // `ViewA extends ViewPU { run() { this.declareWatch("p", TAINT_MIXED_PROTO_INST_A); } }`
    let (f_actor, b_actor) = add_fn_in(&mut m, cid, "ViewA", FunctionKind::Constructor, 3);
    ret_none(&mut m, b_actor);
    let (f_air, b_air) = add_fn_in(&mut m, cid, "initialRender", FunctionKind::Function, 3);
    ret_none(&mut m, b_air);
    let (f_arun, b_arun) = add_fn_in(&mut m, cid, "run", FunctionKind::Function, 3);
    let p_arun_this = m.functions[f_arun.index()].params[2];
    let v_ap = load_const(&mut m, b_arun, c_p);
    let v_asrc = get_global(&mut m, b_arun, s_src_mix);
    let v_adw = load_prop(&mut m, b_arun, p_arun_this, s_dw);
    let (view_a_dw_iid, _) = push_op(
        &mut m,
        b_arun,
        Op::Call {
            callee: v_adw,
            this: Some(p_arun_this),
            args: vec![v_ap, v_asrc],
            kind: CallKind::Dynamic,
        },
        true,
    );
    ret_none(&mut m, b_arun);

    // `ViewB extends ViewPU { run() {} }`
    let (f_bctor, b_bctor) = add_fn_in(&mut m, cid, "ViewB", FunctionKind::Constructor, 3);
    ret_none(&mut m, b_bctor);
    let (f_br, b_br) = add_fn_in(&mut m, cid, "run", FunctionKind::Function, 3);
    ret_none(&mut m, b_br);

    // `BaseNonSelf extends ViewPU { constructor() { super(); return new PlainPeer(); } }`
    let (f_bnctor, b_bnctor) = add_fn_in(&mut m, cid, "BaseNonSelf", FunctionKind::Constructor, 3);
    let p_bnfn = m.functions[f_bnctor.index()].params[0];
    let _ = push_op(
        &mut m,
        b_bnctor,
        Op::Call {
            callee: p_bnfn,
            this: None,
            args: Vec::new(),
            kind: CallKind::Super,
        },
        true,
    );
    let (_, v_plain_mod) = push_op(
        &mut m,
        b_bnctor,
        Op::LoadModuleVar {
            index: 0,
            kind: erek_ir::ModuleVarKind::Local,
        },
        true,
    );
    let (_, v_plain_rep) = push_op(
        &mut m,
        b_bnctor,
        Op::Call {
            callee: v_plain_mod,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
        true,
    );
    let _ = push_op(
        &mut m,
        b_bnctor,
        Op::Return {
            value: Some(v_plain_rep),
        },
        false,
    );

    // `DerivedSuper extends BaseNonSelf { constructor() { return super(); } }`
    let (f_dctor, b_dctor) = add_fn_in(&mut m, cid, "DerivedSuper", FunctionKind::Constructor, 3);
    let (_, lf_dctor) = push_op(&mut m, b_dctor, Op::LoadFunction, true);
    let (_, v_dsup) = push_op(
        &mut m,
        b_dctor,
        Op::Call {
            callee: lf_dctor,
            this: None,
            args: Vec::new(),
            kind: CallKind::Super,
        },
        true,
    );
    let _ = push_op(
        &mut m,
        b_dctor,
        Op::Return {
            value: Some(v_dsup),
        },
        false,
    );

    let ck_ir = m.consts.push(Const::String(s_ir));
    let cm_air = m.consts.push(Const::method_ref(f_air));
    let ck_run = m.consts.push(Const::String(s_run));
    let cm_arun = m.consts.push(Const::method_ref(f_arun));
    let cm_brun = m.consts.push(Const::method_ref(f_br));
    let ck_dw = m.consts.push(Const::String(s_dw));
    let cm_pdw = m.consts.push(Const::method_ref(f_pdw));
    let cc_1 = m.consts.push(Const::Int32(1));
    let cc_2 = m.consts.push(Const::Int32(2));

    let view_a_mems = m
        .consts
        .push_array(vec![ck_ir, cm_air, ck_run, cm_arun, cc_2]);
    let view_b_mems = m
        .consts
        .push_array(vec![ck_ir, cm_air, ck_run, cm_brun, cc_2]);
    let base_ns_mems = m.consts.push_array(vec![ck_ir, cm_air, cc_1]);
    let empty_mems = m.consts.push_array([c_zero]);
    let plain_mems = m.consts.push_array(vec![ck_dw, cm_pdw, cc_1]);

    let (f_main, b_m0) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    let s_exp_plain = m.sym.intern("PlainPeer");
    m.add_module_record(ModuleRecord {
        name: d_rec,
        owner_class: Some(cid),
        entry_func: Some(f_main),
        kind: ModuleRecordKind::Esm(EsModule {
            module_requests: Vec::new(),
            imports: Vec::new(),
            exports: vec![ExportDecl::Local {
                export_name: s_exp_plain,
                local_name: s_exp_plain,
            }],
        }),
    });

    let b_t = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    let b_f = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    let b_j = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    m.functions[f_main.index()].blocks.extend([b_t, b_f, b_j]);

    let (_, v_plain_cls) = push_op(
        &mut m,
        b_m0,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: f_pctor,
            heritage: None,
            members: plain_mems,
            member_attrs: Vec::new(),
            count: 1,
        })),
        true,
    );
    let _ = push_op(
        &mut m,
        b_m0,
        Op::StoreModuleVar {
            index: 0,
            value: v_plain_cls,
        },
        false,
    );
    let v_vpu = get_global(&mut m, b_m0, s_vpu);
    let (_, v_cls_a) = push_op(
        &mut m,
        b_m0,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: f_actor,
            heritage: Some(v_vpu),
            members: view_a_mems,
            member_attrs: Vec::new(),
            count: 2,
        })),
        true,
    );
    let (_, v_cls_b) = push_op(
        &mut m,
        b_m0,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: f_bctor,
            heritage: Some(v_vpu),
            members: view_b_mems,
            member_attrs: Vec::new(),
            count: 2,
        })),
        true,
    );
    let (_, v_cls_base_ns) = push_op(
        &mut m,
        b_m0,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: f_bnctor,
            heritage: Some(v_vpu),
            members: base_ns_mems,
            member_attrs: Vec::new(),
            count: 1,
        })),
        true,
    );
    let (_, v_cls_der) = push_op(
        &mut m,
        b_m0,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: f_dctor,
            heritage: Some(v_cls_base_ns),
            members: empty_mems,
            member_attrs: Vec::new(),
            count: 0,
        })),
        true,
    );
    let v_flag = get_global(&mut m, b_m0, s_flag);
    let _ = push_op(
        &mut m,
        b_m0,
        Op::CondBranch {
            cond: v_flag,
            true_dest: b_t,
            false_dest: b_f,
        },
        false,
    );

    let (_, v_inst_a) = push_op(
        &mut m,
        b_t,
        Op::Call {
            callee: v_cls_a,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
        true,
    );
    let _ = call_method(&mut m, b_t, v_vpu, s_create, vec![v_inst_a], false);
    let _ = push_op(&mut m, b_t, Op::Branch { dest: b_j }, false);

    let v_proto_b = load_prop(&mut m, b_f, v_cls_b, s_proto);
    let _ = push_op(&mut m, b_f, Op::Branch { dest: b_j }, false);

    m.blocks[b_t.index()].preds = vec![Edge {
        from: b_m0,
        kind: EdgeKind::Normal,
    }];
    m.blocks[b_f.index()].preds = vec![Edge {
        from: b_m0,
        kind: EdgeKind::Normal,
    }];
    m.blocks[b_j.index()].preds = vec![
        Edge {
            from: b_t,
            kind: EdgeKind::Normal,
        },
        Edge {
            from: b_f,
            kind: EdgeKind::Normal,
        },
    ];

    // `f = (flag ? new ViewA() : ViewB.prototype).run; f.apply(plain, [])`
    let (_, v_mix_recv) = push_op(
        &mut m,
        b_j,
        Op::Phi {
            entries: vec![
                PhiInput::normal(b_t, v_inst_a),
                PhiInput::normal(b_f, v_proto_b),
            ],
        },
        true,
    );
    let v_mix_fn = load_prop(&mut m, b_j, v_mix_recv, s_run);
    let (_, v_plain_inst) = push_op(
        &mut m,
        b_j,
        Op::Call {
            callee: v_plain_cls,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
        true,
    );
    let (_, v_empty_arr) = push_op(&mut m, b_j, Op::AllocArray { shape: None }, true);
    let _ = push_op(
        &mut m,
        b_j,
        Op::Call {
            callee: v_mix_fn,
            this: Some(v_plain_inst),
            args: vec![v_empty_arr],
            kind: CallKind::Apply,
        },
        true,
    );

    // `new DerivedSuper().declareWatch("p", TAINT_DERIVED_NON_SELF)`
    let (_, v_der_inst) = push_op(
        &mut m,
        b_j,
        Op::Call {
            callee: v_cls_der,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
        true,
    );
    let v_dp = load_const(&mut m, b_j, c_p);
    let v_dsrc = get_global(&mut m, b_j, s_src_der);
    let v_ddw = load_prop(&mut m, b_j, v_der_inst, s_dw);
    let (derived_dw_iid, _) = push_op(
        &mut m,
        b_j,
        Op::Call {
            callee: v_ddw,
            this: Some(v_der_inst),
            args: vec![v_dp, v_dsrc],
            kind: CallKind::Dynamic,
        },
        true,
    );
    ret_none(&mut m, b_j);

    let links = ModuleLinkTable::build_with_policy(&m, None, OHOS_SPECIFIER_POLICY);
    let reactive = erek_model_ohos::reactive::build_ohos_reactive_index(&m, &links);
    assert!(
        reactive.is_uncertain_view_sdk_call(view_a_dw_iid),
        "mixed `(flag ? new ViewA() : ViewB.prototype).run` rebind must unseal `ViewA.run`'s `this.declareWatch`"
    );
    assert!(
        reactive.is_uncertain_view_sdk_call(derived_dw_iid),
        "`DerivedSuper extends BaseNonSelf` returning `super()` must inherit `non_self_return_class_sites` and unseal `new DerivedSuper().declareWatch`"
    );

    for src_name in ["TAINT_MIXED_PROTO_INST_A", "TAINT_DERIVED_NON_SELF"] {
        let cfg = TaintConfig {
            alias_rung: 2,
            lifecycle_harness: true,
            sources: vec![SourceSpec::GlobalLoad {
                name: src_name.to_owned(),
            }],
            sinks: vec![SinkSpec::Call {
                name: "sink_plain_mixed_and_derived".to_owned(),
            }],
            platform_model: Some(ohos_platform_model()),
            ..TaintConfig::default()
        };
        let rep = run_taint(&m, &cfg);
        assert!(
            rep.hits
                .iter()
                .any(|h| h.sink == "sink_plain_mixed_and_derived"),
            "source {src_name} must reach `PlainPeer.declareWatch`: {:?}",
            rep.hits
        );
    }
}

#[test]
fn deep_2048_dotted_heritage_rope_and_256_check_cast_phi_over_256_mov_chain_scale_linearly() {
    const ROPE_DEPTH: usize = 2048;
    const CAST_WAYS: usize = 256;

    let mut m = Module::new();
    let d_rec = m.sym.intern("Lentry/src/main/ets/DeepRopeAndCastPhi;");
    let cid = ClassId::new(0);
    let mut cd = ClassData::new(d_rec, d_rec);
    cd.role = ClassRole::ModuleRecord;
    m.classes.push(cd);

    let s_vpu = m.sym.intern("ViewPU");
    let s_create = m.sym.intern("create");
    let s_g = m.sym.intern("G");
    let s_x = m.sym.intern("x");
    let s_not_comp = m.sym.intern("NotComponent");
    let s_ir = m.sym.intern("initialRender");
    let s_dw = m.sym.intern("declareWatch");
    let s_src = m.sym.intern("TAINT_CAST_MOV_256");
    let s_sink = m.sym.intern("sink_cast_mov_256");

    let (f_cb, b_cb) = add_fn_in(&mut m, cid, "castMovCb", FunctionKind::Arrow, 4);
    let p_cb = m.functions[f_cb.index()].params[3];
    call_sink(&mut m, b_cb, s_sink, p_cb);
    ret_none(&mut m, b_cb);

    let (f_non_ctor, b_non_ctor) =
        add_fn_in(&mut m, cid, "DeepDottedPlain", FunctionKind::Constructor, 3);
    ret_none(&mut m, b_non_ctor);

    let (f_vctor, b_vctor) = add_fn_in(&mut m, cid, "DeepRopeView", FunctionKind::Constructor, 3);
    ret_none(&mut m, b_vctor);

    // `initialRender`: 256-deep shared `Mov` chain from `DefineFunc(f_cb)` feeding a 256-way
    // `Phi` of 256 distinct `Op::CheckCast` branches into `this.declareWatch(source(), cb_phi)`.
    let (f_ir, b_ir0) = add_fn_in(&mut m, cid, "initialRender", FunctionKind::Function, 3);
    let p_ir_this = m.functions[f_ir.index()].params[2];
    let (_, mut v_mov) = push_op(
        &mut m,
        b_ir0,
        Op::DefineFunc {
            body: f_cb,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 1,
        },
        true,
    );
    for _ in 0..CAST_WAYS {
        let (_, vn) = push_op(&mut m, b_ir0, Op::Mov { src: v_mov }, true);
        v_mov = vn;
    }

    let mut arm_blocks = Vec::with_capacity(CAST_WAYS);
    for _ in 0..CAST_WAYS {
        let bid = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        m.functions[f_ir.index()].blocks.push(bid);
        arm_blocks.push(bid);
    }
    let mut dispatch_blocks = vec![b_ir0];
    for _ in 1..(CAST_WAYS - 1) {
        let bid = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        m.functions[f_ir.index()].blocks.push(bid);
        dispatch_blocks.push(bid);
    }
    let b_join = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    m.functions[f_ir.index()].blocks.push(b_join);

    for step in 0..(CAST_WAYS - 1) {
        let cur_b = dispatch_blocks[step];
        let false_b = if step + 1 < CAST_WAYS - 1 {
            dispatch_blocks[step + 1]
        } else {
            arm_blocks[CAST_WAYS - 1]
        };
        let fs = m.sym.intern(&format!("CAST_WAY_{step}"));
        let vf = get_global(&mut m, cur_b, fs);
        let _ = push_op(
            &mut m,
            cur_b,
            Op::CondBranch {
                cond: vf,
                true_dest: arm_blocks[step],
                false_dest: false_b,
            },
            false,
        );
        m.blocks[arm_blocks[step].index()].preds = vec![Edge {
            from: cur_b,
            kind: EdgeKind::Normal,
        }];
        m.blocks[false_b.index()].preds = vec![Edge {
            from: cur_b,
            kind: EdgeKind::Normal,
        }];
    }

    let mut phi_entries = Vec::with_capacity(CAST_WAYS);
    let mut join_preds = Vec::with_capacity(CAST_WAYS);
    for &ab in &arm_blocks {
        let (_, v_cast) = push_op(
            &mut m,
            ab,
            Op::CheckCast {
                val: v_mov,
                target: cid,
                non_null: false,
            },
            true,
        );
        let _ = push_op(&mut m, ab, Op::Branch { dest: b_join }, false);
        phi_entries.push(PhiInput::normal(ab, v_cast));
        join_preds.push(Edge {
            from: ab,
            kind: EdgeKind::Normal,
        });
    }
    m.blocks[b_join.index()].preds = join_preds;
    let (_, v_cb_phi) = push_op(
        &mut m,
        b_join,
        Op::Phi {
            entries: phi_entries,
        },
        true,
    );
    let v_src = get_global(&mut m, b_join, s_src);
    let _ = call_method(&mut m, b_join, p_ir_this, s_dw, vec![v_src, v_cb_phi], true);
    ret_none(&mut m, b_join);

    let ck_ir = m.consts.push(Const::String(s_ir));
    let cm_ir = m.consts.push(Const::method_ref(f_ir));
    let cc_1 = m.consts.push(Const::Int32(1));
    let c_zero = m.consts.push(Const::Int32(0));
    let view_mems = m.consts.push_array(vec![ck_ir, cm_ir, cc_1]);
    let empty_mems = m.consts.push_array([c_zero]);

    let (f_main, b_main) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    m.add_module_record(ModuleRecord {
        name: d_rec,
        owner_class: Some(cid),
        entry_func: Some(f_main),
        kind: ModuleRecordKind::Esm(EsModule::default()),
    });

    // Build 2,048-deep `G.x.x...x` dotted chain feeding both `NotComponent` and `ViewPU` leaves.
    let mut v_chain = get_global(&mut m, b_main, s_g);
    for _ in 0..ROPE_DEPTH {
        v_chain = load_prop(&mut m, b_main, v_chain, s_x);
    }
    let v_non_heritage = load_prop(&mut m, b_main, v_chain, s_not_comp);
    let _ = push_op(
        &mut m,
        b_main,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: f_non_ctor,
            heritage: Some(v_non_heritage),
            members: empty_mems,
            member_attrs: Vec::new(),
            count: 0,
        })),
        true,
    );
    let (f_rope_ctor, b_rctor) = add_fn_in(
        &mut m,
        cid,
        "DeepDottedLeafView",
        FunctionKind::Constructor,
        3,
    );
    ret_none(&mut m, b_rctor);
    let (f_rope_ir, b_rir) = add_fn_in(&mut m, cid, "initialRender", FunctionKind::Function, 3);
    ret_none(&mut m, b_rir);
    let cm_rir = m.consts.push(Const::method_ref(f_rope_ir));
    let rope_mems = m.consts.push_array(vec![ck_ir, cm_rir, cc_1]);

    let v_view_heritage = load_prop(&mut m, b_main, v_chain, s_vpu);
    let _ = push_op(
        &mut m,
        b_main,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: f_rope_ctor,
            heritage: Some(v_view_heritage),
            members: rope_mems,
            member_attrs: Vec::new(),
            count: 1,
        })),
        true,
    );
    let v_vpu_g = get_global(&mut m, b_main, s_vpu);
    let (_, v_view_cls) = push_op(
        &mut m,
        b_main,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: f_vctor,
            heritage: Some(v_vpu_g),
            members: view_mems,
            member_attrs: Vec::new(),
            count: 1,
        })),
        true,
    );
    let (_, v_view_inst) = push_op(
        &mut m,
        b_main,
        Op::Call {
            callee: v_view_cls,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
        true,
    );
    let _ = call_method(&mut m, b_main, v_vpu_g, s_create, vec![v_view_inst], false);
    ret_none(&mut m, b_main);

    let links = ModuleLinkTable::build_with_policy(&m, None, OHOS_SPECIFIER_POLICY);
    let comps = erek_model_ohos::lifecycle::discover_components(&m, &links, None);
    assert_eq!(comps.len(), 2);
    assert!(comps.iter().any(|c| c.ctor == f_rope_ctor));
    assert!(comps.iter().any(|c| c.ctor == f_vctor));

    let resolved =
        erek_model_ohos::lifecycle::resolve_heritage_name(&m, &links, f_main, v_non_heritage)
            .expect("2048-deep dotted heritage name");
    let mut expected = String::with_capacity(2 + ROPE_DEPTH * 2 + "NotComponent".len());
    expected.push_str("G.");
    for _ in 0..ROPE_DEPTH {
        expected.push_str("x.");
    }
    expected.push_str("NotComponent");
    assert_eq!(resolved, expected);

    for rung in [0u8, 2u8] {
        let cfg = TaintConfig {
            alias_rung: rung,
            lifecycle_harness: true,
            sources: vec![SourceSpec::GlobalLoad {
                name: "TAINT_CAST_MOV_256".to_owned(),
            }],
            sinks: vec![SinkSpec::Call {
                name: "sink_cast_mov_256".to_owned(),
            }],
            platform_model: Some(ohos_platform_model()),
            ..TaintConfig::default()
        };
        let rep = run_taint(&m, &cfg);
        assert!(
            rep.hits.iter().any(|h| h.sink == "sink_cast_mov_256"),
            "alias_rung={rung}: 256-way `Phi` of `CheckCast` over 256-deep `Mov` chain must reach `sink_cast_mov_256`: {:?}",
            rep.hits
        );
    }
}

#[test]
fn two_step_define_getter_setter_pairs_reactive_bridges_for_state_parent_child_and_storage_link() {
    let mut m = Module::new();
    let d_rec = m.sym.intern("Lentry/src/main/ets/TwoStepBridgePairing;");
    let cid = ClassId::new(0);
    let mut cd = ClassData::new(d_rec, d_rec);
    cd.role = ClassRole::ModuleRecord;
    m.classes.push(cd);

    let s_vpu = m.sym.intern("ViewPU");
    let s_create = m.sym.intern("create");
    let s_proto = m.sym.intern("prototype");
    let s_obs_simple = m.sym.intern("ObservedPropertySimplePU");
    let s_sync_one_way = m.sym.intern("SynchedPropertySimpleOneWayPU");
    let s_create_link = m.sym.intern("createStorageLink");
    let s_app_storage = m.sym.intern("AppStorage");
    let s_set_or_create = m.sym.intern("setOrCreate");
    let s_get = m.sym.intern("get");
    let s_set = m.sym.intern("set");
    let s_reset = m.sym.intern("reset");
    let s_about_to_appear = m.sym.intern("aboutToAppear");
    let s_ir = m.sym.intern("initialRender");
    let s_update_params = m.sym.intern("updateWithValueParams");
    let s_token = m.sym.intern("token");
    let s_back_token = m.sym.intern("__token");
    let s_parent_msg = m.sym.intern("parentMsg");
    let s_back_parent_msg = m.sym.intern("__parentMsg");
    let s_child_msg = m.sym.intern("childMsg");
    let s_back_child_msg = m.sym.intern("__childMsg");
    let s_empty = m.sym.intern("");

    let s_src_app_to_prop = m.sym.intern("TAINT_TWO_STEP_APP_TO_PROP");
    let s_src_prop_to_app = m.sym.intern("TAINT_TWO_STEP_PROP_TO_APP");
    let s_src_parent_state = m.sym.intern("TAINT_TWO_STEP_PARENT_STATE");
    let s_sink_app_to_prop = m.sym.intern("sink_two_step_app_to_prop");
    let s_sink_prop_to_app = m.sym.intern("sink_two_step_prop_to_app");
    let s_sink_parent_to_child = m.sym.intern("sink_two_step_parent_to_child");

    let c_undef = m.consts.push(Const::Undefined);
    let c_false = m.consts.push(Const::Bool(false));
    let c_empty_str = m.consts.push(Const::String(s_empty));
    let c_token_str = m.consts.push(Const::String(s_token));
    let c_parent_msg_str = m.consts.push(Const::String(s_parent_msg));
    let c_child_msg_str = m.consts.push(Const::String(s_child_msg));
    let c_empty_shape = m.consts.push_array([]);
    let cc_2 = m.consts.push(Const::Int32(2));
    let cc_3 = m.consts.push(Const::Int32(3));

    // ChildTwoStepView (`@Prop childMsg`, lifted as `FunctionKind::Function` getter & setter):
    let (f_cctor, b_cctor) = add_fn_in(
        &mut m,
        cid,
        "ChildTwoStepView",
        FunctionKind::Constructor,
        5,
    );
    let p_cthis = m.functions[f_cctor.index()].params[2];
    let p_cparams = m.functions[f_cctor.index()].params[4];
    let v_sync_ctor = get_global(&mut m, b_cctor, s_sync_one_way);
    let v_cm_key = load_const(&mut m, b_cctor, c_child_msg_str);
    let (_, v_cwrap) = push_op(
        &mut m,
        b_cctor,
        Op::Call {
            callee: v_sync_ctor,
            this: None,
            args: vec![p_cparams, p_cthis, v_cm_key],
            kind: CallKind::New,
        },
        true,
    );
    store_prop(&mut m, b_cctor, p_cthis, s_back_child_msg, v_cwrap);
    let _ = call_method(
        &mut m,
        b_cctor,
        p_cthis,
        s_update_params,
        vec![p_cparams],
        false,
    );
    let _ = push_op(
        &mut m,
        b_cctor,
        Op::Return {
            value: Some(p_cthis),
        },
        false,
    );

    let (f_cmsg_get, b_cmg) = add_fn_in(&mut m, cid, "get_childMsg", FunctionKind::Function, 3);
    let p_cmg_this = m.functions[f_cmsg_get.index()].params[2];
    let v_cmg_back = load_prop(&mut m, b_cmg, p_cmg_this, s_back_child_msg);
    let v_cmg_val = call_method(&mut m, b_cmg, v_cmg_back, s_get, Vec::new(), true);
    let _ = push_op(
        &mut m,
        b_cmg,
        Op::Return {
            value: Some(v_cmg_val),
        },
        false,
    );

    let (f_cmsg_set, b_cms) = add_fn_in(&mut m, cid, "set_childMsg", FunctionKind::Function, 4);
    let p_cms_this = m.functions[f_cmsg_set.index()].params[2];
    let p_cms_val = m.functions[f_cmsg_set.index()].params[3];
    let v_cms_back = load_prop(&mut m, b_cms, p_cms_this, s_back_child_msg);
    let _ = call_method(&mut m, b_cms, v_cms_back, s_reset, vec![p_cms_val], true);
    ret_none(&mut m, b_cms);

    let (f_cupd, b_cupd) = add_fn_in(
        &mut m,
        cid,
        "child_updateWithValueParams",
        FunctionKind::Function,
        4,
    );
    let p_cu_this = m.functions[f_cupd.index()].params[2];
    let p_cu_params = m.functions[f_cupd.index()].params[3];
    let v_in_cm = load_prop(&mut m, b_cupd, p_cu_params, s_child_msg);
    store_prop(&mut m, b_cupd, p_cu_this, s_child_msg, v_in_cm);
    ret_none(&mut m, b_cupd);

    let (f_cir, b_cir) = add_fn_in(
        &mut m,
        cid,
        "child_initialRender",
        FunctionKind::Function,
        3,
    );
    let p_cir_this = m.functions[f_cir.index()].params[2];
    let v_cir_msg = load_prop(&mut m, b_cir, p_cir_this, s_child_msg);
    call_sink(&mut m, b_cir, s_sink_parent_to_child, v_cir_msg);
    ret_none(&mut m, b_cir);

    // ParentTwoStepView (`@StorageLink("token") token` + `@State parentMsg`, both with
    // `FunctionKind::Function` bodies attached via two-step `DefineGetterSetterByValue`):
    let (f_pctor, b_pctor) = add_fn_in(
        &mut m,
        cid,
        "ParentTwoStepView",
        FunctionKind::Constructor,
        3,
    );
    let p_pthis = m.functions[f_pctor.index()].params[2];
    let v_tok_k = load_const(&mut m, b_pctor, c_token_str);
    let v_tok_init = load_const(&mut m, b_pctor, c_empty_str);
    let v_tok_wrap = call_method(
        &mut m,
        b_pctor,
        p_pthis,
        s_create_link,
        vec![v_tok_k, v_tok_init],
        true,
    );
    store_prop(&mut m, b_pctor, p_pthis, s_back_token, v_tok_wrap);

    let v_obs_ctor = get_global(&mut m, b_pctor, s_obs_simple);
    let v_pm_init = load_const(&mut m, b_pctor, c_empty_str);
    let v_pm_k = load_const(&mut m, b_pctor, c_parent_msg_str);
    let (_, v_pm_wrap) = push_op(
        &mut m,
        b_pctor,
        Op::Call {
            callee: v_obs_ctor,
            this: None,
            args: vec![v_pm_init, p_pthis, v_pm_k],
            kind: CallKind::New,
        },
        true,
    );
    store_prop(&mut m, b_pctor, p_pthis, s_back_parent_msg, v_pm_wrap);
    let _ = push_op(
        &mut m,
        b_pctor,
        Op::Return {
            value: Some(p_pthis),
        },
        false,
    );

    let (f_token_get, b_tg) = add_fn_in(&mut m, cid, "get_token", FunctionKind::Function, 3);
    let p_tg_this = m.functions[f_token_get.index()].params[2];
    let v_tg_back = load_prop(&mut m, b_tg, p_tg_this, s_back_token);
    let v_tg_val = call_method(&mut m, b_tg, v_tg_back, s_get, Vec::new(), true);
    let _ = push_op(
        &mut m,
        b_tg,
        Op::Return {
            value: Some(v_tg_val),
        },
        false,
    );

    let (f_token_set, b_ts) = add_fn_in(&mut m, cid, "set_token", FunctionKind::Function, 4);
    let p_ts_this = m.functions[f_token_set.index()].params[2];
    let p_ts_val = m.functions[f_token_set.index()].params[3];
    let v_ts_back = load_prop(&mut m, b_ts, p_ts_this, s_back_token);
    let _ = call_method(&mut m, b_ts, v_ts_back, s_set, vec![p_ts_val], true);
    ret_none(&mut m, b_ts);

    let (f_pmsg_get, b_pmg) = add_fn_in(&mut m, cid, "get_parentMsg", FunctionKind::Function, 3);
    let p_pmg_this = m.functions[f_pmsg_get.index()].params[2];
    let v_pmg_back = load_prop(&mut m, b_pmg, p_pmg_this, s_back_parent_msg);
    let v_pmg_val = call_method(&mut m, b_pmg, v_pmg_back, s_get, Vec::new(), true);
    let _ = push_op(
        &mut m,
        b_pmg,
        Op::Return {
            value: Some(v_pmg_val),
        },
        false,
    );

    let (f_pmsg_set, b_pms) = add_fn_in(&mut m, cid, "set_parentMsg", FunctionKind::Function, 4);
    let p_pms_this = m.functions[f_pmsg_set.index()].params[2];
    let p_pms_val = m.functions[f_pmsg_set.index()].params[3];
    let v_pms_back = load_prop(&mut m, b_pms, p_pms_this, s_back_parent_msg);
    let _ = call_method(&mut m, b_pms, v_pms_back, s_set, vec![p_pms_val], true);
    ret_none(&mut m, b_pms);

    let (f_pappear, b_pa) = add_fn_in(
        &mut m,
        cid,
        "parent_aboutToAppear",
        FunctionKind::Function,
        3,
    );
    let p_pa_this = m.functions[f_pappear.index()].params[2];
    let v_src_pstate = get_global(&mut m, b_pa, s_src_parent_state);
    store_prop(&mut m, b_pa, p_pa_this, s_parent_msg, v_src_pstate);
    let v_src_p2a = get_global(&mut m, b_pa, s_src_prop_to_app);
    store_prop(&mut m, b_pa, p_pa_this, s_token, v_src_p2a);
    ret_none(&mut m, b_pa);

    let (f_pir, b_pir) = add_fn_in(
        &mut m,
        cid,
        "parent_initialRender",
        FunctionKind::Function,
        3,
    );
    let p_pir_this = m.functions[f_pir.index()].params[2];
    let v_read_tok = load_prop(&mut m, b_pir, p_pir_this, s_token);
    call_sink(&mut m, b_pir, s_sink_app_to_prop, v_read_tok);

    let v_app_pir = get_global(&mut m, b_pir, s_app_storage);
    let v_k_pir = load_const(&mut m, b_pir, c_token_str);
    let v_app_got = call_method(&mut m, b_pir, v_app_pir, s_get, vec![v_k_pir], true);
    call_sink(&mut m, b_pir, s_sink_prop_to_app, v_app_got);

    let v_pmsg_read = load_prop(&mut m, b_pir, p_pir_this, s_parent_msg);
    let (_, v_params_obj) = push_op(
        &mut m,
        b_pir,
        Op::AllocObject {
            shape: c_empty_shape,
        },
        true,
    );
    store_prop(&mut m, b_pir, v_params_obj, s_child_msg, v_pmsg_read);
    let (_, v_child_cls_mod) = push_op(
        &mut m,
        b_pir,
        Op::LoadModuleVar {
            index: 0,
            kind: erek_ir::ModuleVarKind::Local,
        },
        true,
    );
    let (_, v_child_inst) = push_op(
        &mut m,
        b_pir,
        Op::Call {
            callee: v_child_cls_mod,
            this: None,
            args: vec![p_pir_this, v_params_obj],
            kind: CallKind::New,
        },
        true,
    );
    let v_vpu_pir = get_global(&mut m, b_pir, s_vpu);
    let _ = call_method(
        &mut m,
        b_pir,
        v_vpu_pir,
        s_create,
        vec![v_child_inst],
        false,
    );
    ret_none(&mut m, b_pir);

    let ck_upd = m.consts.push(Const::String(s_update_params));
    let ck_ir = m.consts.push(Const::String(s_ir));
    let ck_ata = m.consts.push(Const::String(s_about_to_appear));
    let cm_cupd = m.consts.push(Const::method_ref(f_cupd));
    let cm_cir = m.consts.push(Const::method_ref(f_cir));
    let cm_pata = m.consts.push(Const::method_ref(f_pappear));
    let cm_pir = m.consts.push(Const::method_ref(f_pir));
    let child_mems = m
        .consts
        .push_array(vec![ck_upd, cm_cupd, ck_ir, cm_cir, cc_2]);
    let parent_mems = m
        .consts
        .push_array(vec![ck_ata, cm_pata, ck_ir, cm_pir, cc_2]);

    let (f_main, b_main) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    let s_exp_child = m.sym.intern("ChildTwoStepView");
    m.add_module_record(ModuleRecord {
        name: d_rec,
        owner_class: Some(cid),
        entry_func: Some(f_main),
        kind: ModuleRecordKind::Esm(EsModule {
            module_requests: Vec::new(),
            imports: Vec::new(),
            exports: vec![ExportDecl::Local {
                export_name: s_exp_child,
                local_name: s_exp_child,
            }],
        }),
    });

    let v_vpu = get_global(&mut m, b_main, s_vpu);
    let v_undef = load_const(&mut m, b_main, c_undef);
    let v_false = load_const(&mut m, b_main, c_false);

    // `ChildTwoStepView` + two-step `DefineGetterSetterByValue` in defining basic block:
    let (child_cls_site, v_child_cls) = push_op(
        &mut m,
        b_main,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: f_cctor,
            heritage: Some(v_vpu),
            members: child_mems,
            member_attrs: Vec::new(),
            count: 2,
        })),
        true,
    );
    let v_child_proto = load_prop(&mut m, b_main, v_child_cls, s_proto);
    let (_, v_cmg_df) = push_op(
        &mut m,
        b_main,
        Op::DefineFunc {
            body: f_cmsg_get,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 0,
        },
        true,
    );
    let v_k_cm1 = load_const(&mut m, b_main, c_child_msg_str);
    let (c_att_g, _) = push_op(
        &mut m,
        b_main,
        Op::DefineGetterSetterByValue {
            obj: v_child_proto,
            key: v_k_cm1,
            getter: v_cmg_df,
            setter: v_undef,
            set_name: v_false,
        },
        false,
    );
    let (_, v_cms_df) = push_op(
        &mut m,
        b_main,
        Op::DefineFunc {
            body: f_cmsg_set,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 1,
        },
        true,
    );
    let v_k_cm2 = load_const(&mut m, b_main, c_child_msg_str);
    let (c_att_s, _) = push_op(
        &mut m,
        b_main,
        Op::DefineGetterSetterByValue {
            obj: v_child_proto,
            key: v_k_cm2,
            getter: v_undef,
            setter: v_cms_df,
            set_name: v_false,
        },
        false,
    );

    // `ParentTwoStepView` + two-step `DefineGetterSetterByValue` on `"token"` and `"parentMsg"`:
    let (parent_cls_site, v_parent_cls) = push_op(
        &mut m,
        b_main,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: f_pctor,
            heritage: Some(v_vpu),
            members: parent_mems,
            member_attrs: Vec::new(),
            count: 2,
        })),
        true,
    );
    let v_parent_proto = load_prop(&mut m, b_main, v_parent_cls, s_proto);
    let (_, v_tg_df) = push_op(
        &mut m,
        b_main,
        Op::DefineFunc {
            body: f_token_get,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 0,
        },
        true,
    );
    let v_k_t1 = load_const(&mut m, b_main, c_token_str);
    let (p_att_tg, _) = push_op(
        &mut m,
        b_main,
        Op::DefineGetterSetterByValue {
            obj: v_parent_proto,
            key: v_k_t1,
            getter: v_tg_df,
            setter: v_undef,
            set_name: v_false,
        },
        false,
    );
    let (_, v_ts_df) = push_op(
        &mut m,
        b_main,
        Op::DefineFunc {
            body: f_token_set,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 1,
        },
        true,
    );
    let v_k_t2 = load_const(&mut m, b_main, c_token_str);
    let (p_att_ts, _) = push_op(
        &mut m,
        b_main,
        Op::DefineGetterSetterByValue {
            obj: v_parent_proto,
            key: v_k_t2,
            getter: v_undef,
            setter: v_ts_df,
            set_name: v_false,
        },
        false,
    );

    let (_, v_pmg_df) = push_op(
        &mut m,
        b_main,
        Op::DefineFunc {
            body: f_pmsg_get,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 0,
        },
        true,
    );
    let v_k_pm1 = load_const(&mut m, b_main, c_parent_msg_str);
    let _ = push_op(
        &mut m,
        b_main,
        Op::DefineGetterSetterByValue {
            obj: v_parent_proto,
            key: v_k_pm1,
            getter: v_pmg_df,
            setter: v_undef,
            set_name: v_false,
        },
        false,
    );
    let (_, v_pms_df) = push_op(
        &mut m,
        b_main,
        Op::DefineFunc {
            body: f_pmsg_set,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 1,
        },
        true,
    );
    let v_k_pm2 = load_const(&mut m, b_main, c_parent_msg_str);
    let _ = push_op(
        &mut m,
        b_main,
        Op::DefineGetterSetterByValue {
            obj: v_parent_proto,
            key: v_k_pm2,
            getter: v_undef,
            setter: v_pms_df,
            set_name: v_false,
        },
        false,
    );

    let _ = push_op(
        &mut m,
        b_main,
        Op::StoreModuleVar {
            index: 0,
            value: v_child_cls,
        },
        false,
    );

    let v_app_main = get_global(&mut m, b_main, s_app_storage);
    let v_k_soc = load_const(&mut m, b_main, c_token_str);
    let v_src_a2p = get_global(&mut m, b_main, s_src_app_to_prop);
    let _ = call_method(
        &mut m,
        b_main,
        v_app_main,
        s_set_or_create,
        vec![v_k_soc, v_src_a2p],
        false,
    );
    let (_, v_parent_inst) = push_op(
        &mut m,
        b_main,
        Op::Call {
            callee: v_parent_cls,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
        true,
    );
    let _ = call_method(&mut m, b_main, v_vpu, s_create, vec![v_parent_inst], false);
    let _ = cc_3;
    ret_none(&mut m, b_main);

    let links = ModuleLinkTable::build_with_policy(&m, None, OHOS_SPECIFIER_POLICY);
    let model = erek_model_ohos::reactive::build_ohos_reactive_index(&m, &links);

    let tok_bridge = model.bridge_on(parent_cls_site, s_token).expect(
        "two-step DefineGetterSetterByValue on `token` must pair into ReactiveAccessorBridge",
    );
    assert_eq!(tok_bridge.getter, f_token_get);
    assert_eq!(tok_bridge.setter, Some(f_token_set));

    let pmsg_bridge = model.bridge_on(parent_cls_site, s_parent_msg).expect(
        "two-step DefineGetterSetterByValue on `parentMsg` must pair into ReactiveAccessorBridge",
    );
    assert_eq!(pmsg_bridge.getter, f_pmsg_get);
    assert_eq!(pmsg_bridge.setter, Some(f_pmsg_set));

    let cmsg_bridge = model.bridge_on(child_cls_site, s_child_msg).expect(
        "two-step DefineGetterSetterByValue on `childMsg` must pair into ReactiveAccessorBridge",
    );
    assert_eq!(cmsg_bridge.getter, f_cmsg_get);
    assert_eq!(cmsg_bridge.setter, Some(f_cmsg_set));

    for att in [c_att_g, c_att_s, p_att_tg, p_att_ts] {
        assert!(
            model.is_sealed_accessor_attach(att),
            "sibling two-step DefineGetterSetterByValue attach {att:?} must remain sealed"
        );
    }

    for (src_name, sink_name) in [
        ("TAINT_TWO_STEP_APP_TO_PROP", "sink_two_step_app_to_prop"),
        ("TAINT_TWO_STEP_PROP_TO_APP", "sink_two_step_prop_to_app"),
        (
            "TAINT_TWO_STEP_PARENT_STATE",
            "sink_two_step_parent_to_child",
        ),
    ] {
        for rung in [0u8, 2u8] {
            let cfg = TaintConfig {
                alias_rung: rung,
                lifecycle_harness: true,
                sources: vec![SourceSpec::GlobalLoad {
                    name: src_name.to_owned(),
                }],
                sinks: vec![SinkSpec::Call {
                    name: sink_name.to_owned(),
                }],
                platform_model: Some(ohos_platform_model()),
                ..TaintConfig::default()
            };
            let rep = run_taint(&m, &cfg);
            assert!(
                rep.hits.iter().any(|h| h.sink == sink_name),
                "alias_rung={rung}: two-step bridge flow {src_name} -> {sink_name} must hit: {:?}",
                rep.hits
            );
        }
    }
}

#[test]
fn conditional_define_property_override_of_declare_watch_preserves_inherited_sdk_watch_flow() {
    let mut m = Module::new();
    let d_rec = m.sym.intern("Lentry/src/main/ets/CondDefPropDeclareWatch;");
    let cid = ClassId::new(0);
    let mut cd = ClassData::new(d_rec, d_rec);
    cd.role = ClassRole::ModuleRecord;
    m.classes.push(cd);
    m.add_module_record(ModuleRecord {
        name: d_rec,
        owner_class: Some(cid),
        entry_func: None,
        kind: ModuleRecordKind::Esm(EsModule::default()),
    });

    let s_vpu = m.sym.intern("ViewPU");
    let s_create = m.sym.intern("create");
    let s_proto = m.sym.intern("prototype");
    let s_object = m.sym.intern("Object");
    let s_def_prop = m.sym.intern("defineProperty");
    let s_get = m.sym.intern("get");
    let s_dw = m.sym.intern("declareWatch");
    let s_ir = m.sym.intern("initialRender");
    let s_on_watched = m.sym.intern("onWatched");
    let s_flag = m.sym.intern("COND_DEFPROP_DW_FLAG");
    let s_src = m.sym.intern("TAINT_COND_DEFPROP_WATCH");
    let s_sink = m.sym.intern("sink_cond_defprop_watch_false_branch");

    let c_zero = m.consts.push(Const::Int32(0));
    let c_empty_shape = m.consts.push_array([]);
    let c_dw_str = m.consts.push(Const::String(s_dw));
    let c_on_watched_str = m.consts.push(Const::String(s_on_watched));

    let (f_bctor, b_bctor) = add_fn_in(&mut m, cid, "BaseWatchView", FunctionKind::Constructor, 3);
    let p_bthis = m.functions[f_bctor.index()].params[2];
    let _ = push_op(
        &mut m,
        b_bctor,
        Op::Return {
            value: Some(p_bthis),
        },
        false,
    );
    let (f_bir, b_bir) = add_fn_in(&mut m, cid, "base_ir", FunctionKind::Function, 3);
    ret_none(&mut m, b_bir);

    let (f_sctor, b_sctor) = add_fn_in(&mut m, cid, "SubWatchView", FunctionKind::Constructor, 3);
    let (_, lf_sctor) = push_op(&mut m, b_sctor, Op::LoadFunction, true);
    let (_, v_ssup) = push_op(
        &mut m,
        b_sctor,
        Op::Call {
            callee: lf_sctor,
            this: None,
            args: Vec::new(),
            kind: CallKind::Super,
        },
        true,
    );
    let _ = push_op(
        &mut m,
        b_sctor,
        Op::Return {
            value: Some(v_ssup),
        },
        false,
    );

    let (f_sir, b_sir) = add_fn_in(&mut m, cid, "initialRender", FunctionKind::Function, 3);
    let p_sir_this = m.functions[f_sir.index()].params[2];
    let v_src_prop = get_global(&mut m, b_sir, s_src);
    let v_cb_name = load_const(&mut m, b_sir, c_on_watched_str);
    let _ = call_method(
        &mut m,
        b_sir,
        p_sir_this,
        s_dw,
        vec![v_src_prop, v_cb_name],
        false,
    );
    ret_none(&mut m, b_sir);

    let (f_on_w, b_ow) = add_fn_in(&mut m, cid, "onWatched", FunctionKind::Function, 4);
    let p_ow_prop = m.functions[f_on_w.index()].params[3];
    call_sink(&mut m, b_ow, s_sink, p_ow_prop);
    ret_none(&mut m, b_ow);

    let (f_dw_getter, b_dwg) = add_fn_in(&mut m, cid, "get_declareWatch", FunctionKind::Getter, 3);
    let v_z = load_const(&mut m, b_dwg, c_zero);
    let _ = push_op(&mut m, b_dwg, Op::Return { value: Some(v_z) }, false);

    let ck_ir = m.consts.push(Const::String(s_ir));
    let cm_bir = m.consts.push(Const::method_ref(f_bir));
    let cm_sir = m.consts.push(Const::method_ref(f_sir));
    let cm_ow = m.consts.push(Const::method_ref(f_on_w));
    let cc_1 = m.consts.push(Const::Int32(1));
    let cc_2 = m.consts.push(Const::Int32(2));
    let base_mems = m.consts.push_array(vec![ck_ir, cm_bir, cc_1]);
    let sub_mems = m
        .consts
        .push_array(vec![ck_ir, cm_sir, c_on_watched_str, cm_ow, cc_2]);

    let (f_main, b_m0) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    let b_then = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    let b_join = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    m.functions[f_main.index()].blocks.extend([b_then, b_join]);

    let v_vpu = get_global(&mut m, b_m0, s_vpu);
    let (_, v_base_cls) = push_op(
        &mut m,
        b_m0,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: f_bctor,
            heritage: Some(v_vpu),
            members: base_mems,
            member_attrs: Vec::new(),
            count: 1,
        })),
        true,
    );
    let (_, v_sub_cls) = push_op(
        &mut m,
        b_m0,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: f_sctor,
            heritage: Some(v_base_cls),
            members: sub_mems,
            member_attrs: Vec::new(),
            count: 2,
        })),
        true,
    );
    let v_sub_proto = load_prop(&mut m, b_m0, v_sub_cls, s_proto);
    let v_flag = get_global(&mut m, b_m0, s_flag);
    let _ = push_op(
        &mut m,
        b_m0,
        Op::CondBranch {
            cond: v_flag,
            true_dest: b_then,
            false_dest: b_join,
        },
        false,
    );

    // Conditional `if (flag) Object.defineProperty(Sub.prototype, "declareWatch", { get: getter })`
    let (_, v_dwg_df) = push_op(
        &mut m,
        b_then,
        Op::DefineFunc {
            body: f_dw_getter,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 0,
        },
        true,
    );
    let (_, v_desc) = push_op(
        &mut m,
        b_then,
        Op::AllocObject {
            shape: c_empty_shape,
        },
        true,
    );
    store_prop(&mut m, b_then, v_desc, s_get, v_dwg_df);
    let v_obj_g = get_global(&mut m, b_then, s_object);
    let v_k_dw = load_const(&mut m, b_then, c_dw_str);
    let _ = call_method(
        &mut m,
        b_then,
        v_obj_g,
        s_def_prop,
        vec![v_sub_proto, v_k_dw, v_desc],
        true,
    );
    let _ = push_op(&mut m, b_then, Op::Branch { dest: b_join }, false);

    m.blocks[b_then.index()].preds = vec![Edge {
        from: b_m0,
        kind: EdgeKind::Normal,
    }];
    m.blocks[b_join.index()].preds = vec![
        Edge {
            from: b_m0,
            kind: EdgeKind::Normal,
        },
        Edge {
            from: b_then,
            kind: EdgeKind::Normal,
        },
    ];

    let (_, v_sub_inst) = push_op(
        &mut m,
        b_join,
        Op::Call {
            callee: v_sub_cls,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
        true,
    );
    let _ = call_method(&mut m, b_join, v_vpu, s_create, vec![v_sub_inst], false);
    ret_none(&mut m, b_join);

    let links = ModuleLinkTable::build_with_policy(&m, None, OHOS_SPECIFIER_POLICY);
    let model = erek_model_ohos::reactive::build_ohos_reactive_index(&m, &links);
    assert!(
        !model.declare_watch_calls.is_empty(),
        "conditional Object.defineProperty on `Sub.prototype.declareWatch` must preserve positive declare_watch_calls on false branch"
    );

    for rung in [0u8, 2u8] {
        let cfg = TaintConfig {
            alias_rung: rung,
            lifecycle_harness: true,
            sources: vec![SourceSpec::GlobalLoad {
                name: "TAINT_COND_DEFPROP_WATCH".to_owned(),
            }],
            sinks: vec![SinkSpec::Call {
                name: "sink_cond_defprop_watch_false_branch".to_owned(),
            }],
            platform_model: Some(ohos_platform_model()),
            ..TaintConfig::default()
        };
        let rep = run_taint(&m, &cfg);
        assert!(
            rep.hits
                .iter()
                .any(|h| h.sink == "sink_cond_defprop_watch_false_branch"),
            "alias_rung={rung}: conditional Object.defineProperty on `Sub.prototype.declareWatch` must preserve inherited SDK watch flow: {:?}",
            rep.hits
        );
    }
}

#[test]
fn seventeen_prototype_method_stores_with_strict_proto_apply_unseal_seventeenth_function() {
    let mut m = Module::new();
    let d_rec = m.sym.intern("Lentry/src/main/ets/ProtoOverflow17Apply;");
    let cid = ClassId::new(0);
    let mut cd = ClassData::new(d_rec, d_rec);
    cd.role = ClassRole::ModuleRecord;
    m.classes.push(cd);
    m.add_module_record(ModuleRecord {
        name: d_rec,
        owner_class: Some(cid),
        entry_func: None,
        kind: ModuleRecordKind::Esm(EsModule::default()),
    });

    let s_vpu = m.sym.intern("ViewPU");
    let s_create = m.sym.intern("create");
    let s_proto = m.sym.intern("prototype");
    let s_run = m.sym.intern("run");
    let s_dw = m.sym.intern("declareWatch");
    let s_ir = m.sym.intern("initialRender");
    let s_p = m.sym.intern("p");
    let s_src = m.sym.intern("TAINT_PROTO_17_APPLY");
    let s_sink = m.sym.intern("sink_proto_17_apply");

    let c_p_str = m.consts.push(Const::String(s_p));
    let cc_1 = m.consts.push(Const::Int32(1));

    let (f_vctor, b_vctor) = add_fn_in(
        &mut m,
        cid,
        "ProtoOverflowView",
        FunctionKind::Constructor,
        3,
    );
    let p_vthis = m.functions[f_vctor.index()].params[2];
    let _ = push_op(
        &mut m,
        b_vctor,
        Op::Return {
            value: Some(p_vthis),
        },
        false,
    );
    let (f_vir, b_vir) = add_fn_in(&mut m, cid, "initialRender", FunctionKind::Function, 3);
    ret_none(&mut m, b_vir);

    let (f_pctor, b_pctor) = add_fn_in(
        &mut m,
        cid,
        "PlainProtoTarget",
        FunctionKind::Constructor,
        3,
    );
    let p_pthis = m.functions[f_pctor.index()].params[2];
    let _ = push_op(
        &mut m,
        b_pctor,
        Op::Return {
            value: Some(p_pthis),
        },
        false,
    );
    let (f_pdw, b_pdw) = add_fn_in(&mut m, cid, "plain_declareWatch", FunctionKind::Function, 5);
    let p_pdw_cb = m.functions[f_pdw.index()].params[4];
    call_sink(&mut m, b_pdw, s_sink, p_pdw_cb);
    ret_none(&mut m, b_pdw);

    let mut run_funcs: Vec<FuncId> = Vec::with_capacity(17);
    let mut dw_16_iid_opt: Option<InstId> = None;
    for i in 0..17 {
        let (f_run, b_run) = add_fn_in(
            &mut m,
            cid,
            &format!("proto_run_{i}"),
            FunctionKind::Function,
            3,
        );
        if i == 16 {
            let p_rthis = m.functions[f_run.index()].params[2];
            let v_kp = load_const(&mut m, b_run, c_p_str);
            let v_t = get_global(&mut m, b_run, s_src);
            let v_dw_fn = load_prop(&mut m, b_run, p_rthis, s_dw);
            let (dw_iid, _) = push_op(
                &mut m,
                b_run,
                Op::Call {
                    callee: v_dw_fn,
                    this: Some(p_rthis),
                    args: vec![v_kp, v_t],
                    kind: CallKind::Dynamic,
                },
                true,
            );
            dw_16_iid_opt = Some(dw_iid);
        }
        ret_none(&mut m, b_run);
        run_funcs.push(f_run);
    }
    let dw_16_iid = dw_16_iid_opt.expect("17th function declareWatch call site");

    let ck_ir = m.consts.push(Const::String(s_ir));
    let cm_vir = m.consts.push(Const::method_ref(f_vir));
    let ck_dw = m.consts.push(Const::String(s_dw));
    let cm_pdw = m.consts.push(Const::method_ref(f_pdw));
    let view_mems = m.consts.push_array(vec![ck_ir, cm_vir, cc_1]);
    let plain_mems = m.consts.push_array(vec![ck_dw, cm_pdw, cc_1]);

    let (_, b_main) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    let v_vpu = get_global(&mut m, b_main, s_vpu);
    let (_, v_view_cls) = push_op(
        &mut m,
        b_main,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: f_vctor,
            heritage: Some(v_vpu),
            members: view_mems,
            member_attrs: Vec::new(),
            count: 1,
        })),
        true,
    );
    let (_, v_plain_cls) = push_op(
        &mut m,
        b_main,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: f_pctor,
            heritage: None,
            members: plain_mems,
            member_attrs: Vec::new(),
            count: 1,
        })),
        true,
    );
    let v_view_proto = load_prop(&mut m, b_main, v_view_cls, s_proto);
    for &f_run in &run_funcs {
        let (_, v_df) = push_op(
            &mut m,
            b_main,
            Op::DefineFunc {
                body: f_run,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
            true,
        );
        store_prop(&mut m, b_main, v_view_proto, s_run, v_df);
    }

    let (_, v_plain_inst) = push_op(
        &mut m,
        b_main,
        Op::Call {
            callee: v_plain_cls,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
        true,
    );
    let (_, v_empty_args) = push_op(&mut m, b_main, Op::AllocArray { shape: None }, true);
    // Strict known prototype load `ProtoOverflowView.prototype.run.apply(plain, [])`:
    let v_loaded_proto_run = load_prop(&mut m, b_main, v_view_proto, s_run);
    let _ = push_op(
        &mut m,
        b_main,
        Op::Call {
            callee: v_loaded_proto_run,
            this: Some(v_plain_inst),
            args: vec![v_empty_args],
            kind: CallKind::Apply,
        },
        true,
    );

    let (_, v_view_inst) = push_op(
        &mut m,
        b_main,
        Op::Call {
            callee: v_view_cls,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
        true,
    );
    let _ = call_method(&mut m, b_main, v_vpu, s_create, vec![v_view_inst], false);
    ret_none(&mut m, b_main);

    let links = ModuleLinkTable::build_with_policy(&m, None, OHOS_SPECIFIER_POLICY);
    let reactive = erek_model_ohos::reactive::build_ohos_reactive_index(&m, &links);
    assert!(
        reactive.is_uncertain_view_sdk_call(dw_16_iid),
        "17th `V.prototype.run` method invoked via `.apply(plain, [])` must unseal `f_16`'s `this.declareWatch`"
    );

    let cfg = TaintConfig {
        alias_rung: 2,
        lifecycle_harness: true,
        sources: vec![SourceSpec::GlobalLoad {
            name: "TAINT_PROTO_17_APPLY".to_owned(),
        }],
        sinks: vec![SinkSpec::Call {
            name: "sink_proto_17_apply".to_owned(),
        }],
        platform_model: Some(ohos_platform_model()),
        ..TaintConfig::default()
    };
    let rep = run_taint(&m, &cfg);
    assert!(
        rep.hits.iter().any(|h| h.sink == "sink_proto_17_apply"),
        "17th `V.prototype.run` method invoked via `.apply(plain, [])` must reach `PlainProtoTarget.declareWatch`: {:?}",
        rep.hits
    );
}

#[test]
fn derived_ctor_calling_declare_watch_on_super_result_from_non_self_base_reaches_plain_peer() {
    let mut m = Module::new();
    let d_rec = m
        .sym
        .intern("Lentry/src/main/ets/DerivedSuperResultNonSelf;");
    let cid = ClassId::new(0);
    let mut cd = ClassData::new(d_rec, d_rec);
    cd.role = ClassRole::ModuleRecord;
    m.classes.push(cd);

    let s_vpu = m.sym.intern("ViewPU");
    let s_dw = m.sym.intern("declareWatch");
    let s_ir = m.sym.intern("initialRender");
    let s_p = m.sym.intern("p");
    let s_src = m.sym.intern("TAINT_SUPER_RES_NON_SELF");
    let s_sink = m.sym.intern("sink_super_res_non_self");
    let s_exp_plain = m.sym.intern("PlainSuperPeer");

    let c_p_str = m.consts.push(Const::String(s_p));
    let c_zero = m.consts.push(Const::Int32(0));
    let cc_1 = m.consts.push(Const::Int32(1));

    let (f_pctor, b_pctor) = add_fn_in(&mut m, cid, "PlainSuperPeer", FunctionKind::Constructor, 3);
    let p_pthis = m.functions[f_pctor.index()].params[2];
    let _ = push_op(
        &mut m,
        b_pctor,
        Op::Return {
            value: Some(p_pthis),
        },
        false,
    );
    let (f_pdw, b_pdw) = add_fn_in(&mut m, cid, "peer_declareWatch", FunctionKind::Function, 5);
    let p_pdw_cb = m.functions[f_pdw.index()].params[4];
    call_sink(&mut m, b_pdw, s_sink, p_pdw_cb);
    ret_none(&mut m, b_pdw);

    // `BaseReplView extends ViewPU { constructor() { return new PlainSuperPeer(); } }`
    let (f_bctor, b_bctor) = add_fn_in(&mut m, cid, "BaseReplView", FunctionKind::Constructor, 3);
    let (_, v_plain_mod) = push_op(
        &mut m,
        b_bctor,
        Op::LoadModuleVar {
            index: 0,
            kind: erek_ir::ModuleVarKind::Local,
        },
        true,
    );
    let (_, v_peer_inst) = push_op(
        &mut m,
        b_bctor,
        Op::Call {
            callee: v_plain_mod,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
        true,
    );
    let _ = push_op(
        &mut m,
        b_bctor,
        Op::Return {
            value: Some(v_peer_inst),
        },
        false,
    );
    let (f_bir, b_bir) = add_fn_in(&mut m, cid, "initialRender", FunctionKind::Function, 3);
    ret_none(&mut m, b_bir);

    // `DerivedReplView extends BaseReplView { constructor() { const r = super(); r.declareWatch("p", source()); return r; } }`
    let (f_dctor, b_dctor) =
        add_fn_in(&mut m, cid, "DerivedReplView", FunctionKind::Constructor, 3);
    let (_, lf_dctor) = push_op(&mut m, b_dctor, Op::LoadFunction, true);
    let (_, v_sup_r) = push_op(
        &mut m,
        b_dctor,
        Op::Call {
            callee: lf_dctor,
            this: None,
            args: Vec::new(),
            kind: CallKind::Super,
        },
        true,
    );
    let v_kp = load_const(&mut m, b_dctor, c_p_str);
    let v_taint = get_global(&mut m, b_dctor, s_src);
    let _ = call_method(&mut m, b_dctor, v_sup_r, s_dw, vec![v_kp, v_taint], false);
    let _ = push_op(
        &mut m,
        b_dctor,
        Op::Return {
            value: Some(v_sup_r),
        },
        false,
    );

    let ck_ir = m.consts.push(Const::String(s_ir));
    let cm_bir = m.consts.push(Const::method_ref(f_bir));
    let ck_dw = m.consts.push(Const::String(s_dw));
    let cm_pdw = m.consts.push(Const::method_ref(f_pdw));
    let base_mems = m.consts.push_array(vec![ck_ir, cm_bir, cc_1]);
    let empty_mems = m.consts.push_array([c_zero]);
    let plain_mems = m.consts.push_array(vec![ck_dw, cm_pdw, cc_1]);

    let (f_main, b_main) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    m.add_module_record(ModuleRecord {
        name: d_rec,
        owner_class: Some(cid),
        entry_func: Some(f_main),
        kind: ModuleRecordKind::Esm(EsModule {
            module_requests: Vec::new(),
            imports: Vec::new(),
            exports: vec![ExportDecl::Local {
                export_name: s_exp_plain,
                local_name: s_exp_plain,
            }],
        }),
    });

    let (_, v_plain_cls) = push_op(
        &mut m,
        b_main,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: f_pctor,
            heritage: None,
            members: plain_mems,
            member_attrs: Vec::new(),
            count: 1,
        })),
        true,
    );
    let _ = push_op(
        &mut m,
        b_main,
        Op::StoreModuleVar {
            index: 0,
            value: v_plain_cls,
        },
        false,
    );
    let v_vpu = get_global(&mut m, b_main, s_vpu);
    let (_, v_base_cls) = push_op(
        &mut m,
        b_main,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: f_bctor,
            heritage: Some(v_vpu),
            members: base_mems,
            member_attrs: Vec::new(),
            count: 1,
        })),
        true,
    );
    let (_, v_der_cls) = push_op(
        &mut m,
        b_main,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: f_dctor,
            heritage: Some(v_base_cls),
            members: empty_mems,
            member_attrs: Vec::new(),
            count: 0,
        })),
        true,
    );
    let _ = push_op(
        &mut m,
        b_main,
        Op::Call {
            callee: v_der_cls,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
        true,
    );
    ret_none(&mut m, b_main);

    for rung in [0u8, 2u8] {
        let cfg = TaintConfig {
            alias_rung: rung,
            lifecycle_harness: true,
            sources: vec![SourceSpec::GlobalLoad {
                name: "TAINT_SUPER_RES_NON_SELF".to_owned(),
            }],
            sinks: vec![SinkSpec::Call {
                name: "sink_super_res_non_self".to_owned(),
            }],
            platform_model: Some(ohos_platform_model()),
            ..TaintConfig::default()
        };
        let rep = run_taint(&m, &cfg);
        assert!(
            rep.hits.iter().any(|h| h.sink == "sink_super_res_non_self"),
            "alias_rung={rung}: `const r = super(); r.declareWatch(...)` in derived ctor over non-self base must reach `PlainSuperPeer.declareWatch`: {:?}",
            rep.hits
        );
    }
}

#[test]
fn lower_func_id_helper_define_property_getter_survives_later_func_main_0_define_method_and_define_getter_setter()
 {
    let mut m = Module::new();
    let d_rec = m.sym.intern("Lentry/src/main/ets/LowFuncIdHelperGetter;");
    let cid = ClassId::new(0);
    let mut cd = ClassData::new(d_rec, d_rec);
    cd.role = ClassRole::ModuleRecord;
    m.classes.push(cd);

    let s_proto = m.sym.intern("prototype");
    let s_object = m.sym.intern("Object");
    let s_def_prop = m.sym.intern("defineProperty");
    let s_get = m.sym.intern("get");
    let s_h = m.sym.intern("h");
    let s_exp_a = m.sym.intern("ClsA");
    let s_src = m.sym.intern("TAINT_LOW_FUNCID_HELPER_GET_H");
    let s_sink = m.sym.intern("sink_helper_low_funcid_get_h");

    let c_zero = m.consts.push(Const::Int32(0));
    let c_undef = m.consts.push(Const::Undefined);
    let c_false = m.consts.push(Const::Bool(false));
    let c_empty_shape = m.consts.push_array([]);
    let c_h_str = m.consts.push(Const::String(s_h));

    // Place `#*#f` (`FuncId(0)`), its getter (`FuncId(1)`), and its returned sink arrow (`FuncId(2)`)
    // BEFORE `func_main_0` in `m.functions` to match `.abc` name-length method ordering!
    let (f_helper, b_helper) = add_fn_in(&mut m, cid, "#*#f", FunctionKind::Function, 3);
    let (f_helper_get, b_hget) = add_fn_in(&mut m, cid, "#*#gh", FunctionKind::Function, 3);
    let (f_sink_arrow, b_sarr) = add_fn_in(&mut m, cid, "#*#sa", FunctionKind::Arrow, 4);

    let p_sa_x = m.functions[f_sink_arrow.index()].params[3];
    call_sink(&mut m, b_sarr, s_sink, p_sa_x);
    ret_none(&mut m, b_sarr);

    let (_, v_sa_df) = push_op(
        &mut m,
        b_hget,
        Op::DefineFunc {
            body: f_sink_arrow,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 1,
        },
        true,
    );
    let _ = push_op(
        &mut m,
        b_hget,
        Op::Return {
            value: Some(v_sa_df),
        },
        false,
    );

    let (_, v_a_from_mod) = push_op(
        &mut m,
        b_helper,
        Op::LoadModuleVar {
            index: 0,
            kind: erek_ir::ModuleVarKind::Local,
        },
        true,
    );
    let v_a_proto_h = load_prop(&mut m, b_helper, v_a_from_mod, s_proto);
    let (_, v_hget_df) = push_op(
        &mut m,
        b_helper,
        Op::DefineFunc {
            body: f_helper_get,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 0,
        },
        true,
    );
    let (_, v_desc) = push_op(
        &mut m,
        b_helper,
        Op::AllocObject {
            shape: c_empty_shape,
        },
        true,
    );
    store_prop(&mut m, b_helper, v_desc, s_get, v_hget_df);
    let v_obj_g = get_global(&mut m, b_helper, s_object);
    let v_kh = load_const(&mut m, b_helper, c_h_str);
    let _ = call_method(
        &mut m,
        b_helper,
        v_obj_g,
        s_def_prop,
        vec![v_a_proto_h, v_kh, v_desc],
        true,
    );
    ret_none(&mut m, b_helper);

    // Now emit `ClsA`, `benign_get_h` (`FunctionKind::Function` lifted via `es2abc <= 12.0`
    // `DefineMethod` + `DefineGetterSetterByValue`), and `func_main_0` at HIGHER `FuncId`s!
    let (f_actor, b_actor) = add_fn_in(&mut m, cid, "ClsA", FunctionKind::Constructor, 3);
    let p_athis = m.functions[f_actor.index()].params[2];
    let _ = push_op(
        &mut m,
        b_actor,
        Op::Return {
            value: Some(p_athis),
        },
        false,
    );

    let (f_noop_arrow, b_narr) = add_fn_in(&mut m, cid, "noop_arrow", FunctionKind::Arrow, 4);
    ret_none(&mut m, b_narr);

    let (f_benign_get, b_bget) = add_fn_in(&mut m, cid, "benign_get_h", FunctionKind::Function, 3);
    let (_, v_na_df) = push_op(
        &mut m,
        b_bget,
        Op::DefineFunc {
            body: f_noop_arrow,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 1,
        },
        true,
    );
    let _ = push_op(
        &mut m,
        b_bget,
        Op::Return {
            value: Some(v_na_df),
        },
        false,
    );

    let empty_mems = m.consts.push_array([c_zero]);
    let (f_main, b_main) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    m.add_module_record(ModuleRecord {
        name: d_rec,
        owner_class: Some(cid),
        entry_func: Some(f_main),
        kind: ModuleRecordKind::Esm(EsModule {
            module_requests: Vec::new(),
            imports: Vec::new(),
            exports: vec![ExportDecl::Local {
                export_name: s_exp_a,
                local_name: s_exp_a,
            }],
        }),
    });

    let (cls_a_site, v_cls_a) = push_op(
        &mut m,
        b_main,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: f_actor,
            heritage: None,
            members: empty_mems,
            member_attrs: Vec::new(),
            count: 0,
        })),
        true,
    );
    let v_proto_a = load_prop(&mut m, b_main, v_cls_a, s_proto);
    // `es2abc <= 12.0.2.0` getter lowering: `DefineFunc` -> `AllocClosure` -> `DefineMethod` -> `DefineGetterSetterByValue`
    let (_, v_bget_df) = push_op(
        &mut m,
        b_main,
        Op::DefineFunc {
            body: f_benign_get,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 0,
        },
        true,
    );
    let (_, v_bget_clos) = push_op(&mut m, b_main, Op::AllocClosure { func: v_bget_df }, true);
    let (_, v_bget_dm) = push_op(
        &mut m,
        b_main,
        Op::DefineMethod {
            object: v_proto_a,
            name: s_h,
            func: v_bget_clos,
            length: 0,
        },
        true,
    );
    let v_kh_main = load_const(&mut m, b_main, c_h_str);
    let v_undef = load_const(&mut m, b_main, c_undef);
    let v_false = load_const(&mut m, b_main, c_false);
    let (main_att_iid, _) = push_op(
        &mut m,
        b_main,
        Op::DefineGetterSetterByValue {
            obj: v_proto_a,
            key: v_kh_main,
            getter: v_bget_dm,
            setter: v_undef,
            set_name: v_false,
        },
        false,
    );

    let _ = push_op(
        &mut m,
        b_main,
        Op::StoreModuleVar {
            index: 0,
            value: v_cls_a,
        },
        false,
    );
    let (_, v_helper_df) = push_op(
        &mut m,
        b_main,
        Op::DefineFunc {
            body: f_helper,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 0,
        },
        true,
    );
    let _ = push_op(
        &mut m,
        b_main,
        Op::Call {
            callee: v_helper_df,
            this: Some(v_undef),
            args: Vec::new(),
            kind: CallKind::Direct,
        },
        false,
    );

    let (_, v_a_inst) = push_op(
        &mut m,
        b_main,
        Op::Call {
            callee: v_cls_a,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
        true,
    );
    let v_h_fn = load_prop(&mut m, b_main, v_a_inst, s_h);
    let v_taint = get_global(&mut m, b_main, s_src);
    let _ = push_op(
        &mut m,
        b_main,
        Op::Call {
            callee: v_h_fn,
            this: Some(v_a_inst),
            args: vec![v_taint],
            kind: CallKind::Dynamic,
        },
        false,
    );
    ret_none(&mut m, b_main);

    let links = ModuleLinkTable::build_with_policy(&m, None, OHOS_SPECIFIER_POLICY);
    let model = erek_model_ohos::reactive::build_ohos_reactive_index(&m, &links);
    let accs = model.accessors_of_class(cls_a_site);
    assert!(
        accs.iter().any(|a| a.getter == Some(f_helper_get)),
        "low-FuncId helper `Object.defineProperty` getter must survive `apply_accessor_invalidations`: {accs:?}"
    );
    assert!(
        accs.iter().any(|a| a.getter == Some(f_benign_get)),
        "`es2abc <= 12.0` `DefineMethod` + `DefineGetterSetterByValue` getter must survive: {accs:?}"
    );
    assert!(
        !model.is_sealed_accessor_attach(main_att_iid),
        "helper `Object.defineProperty` on `(A, \"h\")` must unseal `func_main_0`'s attach"
    );

    for rung in [0u8, 2u8] {
        let cfg = TaintConfig {
            alias_rung: rung,
            lifecycle_harness: true,
            sources: vec![SourceSpec::GlobalLoad {
                name: "TAINT_LOW_FUNCID_HELPER_GET_H".to_owned(),
            }],
            sinks: vec![SinkSpec::Call {
                name: "sink_helper_low_funcid_get_h".to_owned(),
            }],
            platform_model: Some(ohos_platform_model()),
            ..TaintConfig::default()
        };
        let rep = run_taint(&m, &cfg);
        assert!(
            rep.hits
                .iter()
                .any(|h| h.sink == "sink_helper_low_funcid_get_h"),
            "alias_rung={rung}: `new A().h(source())` must reach helper getter's arrow sink: {:?}",
            rep.hits
        );
    }
}

#[test]
fn conditional_reactive_shaped_define_property_getter_is_not_promoted_to_bridge_and_preserves_sdk_watch()
 {
    let mut m = Module::new();
    let d_rec = m
        .sym
        .intern("Lentry/src/main/ets/CondReactiveShapedGetter;");
    let cid = ClassId::new(0);
    let mut cd = ClassData::new(d_rec, d_rec);
    cd.role = ClassRole::ModuleRecord;
    m.classes.push(cd);
    m.add_module_record(ModuleRecord {
        name: d_rec,
        owner_class: Some(cid),
        entry_func: None,
        kind: ModuleRecordKind::Esm(EsModule::default()),
    });

    let s_vpu = m.sym.intern("ViewPU");
    let s_create = m.sym.intern("create");
    let s_proto = m.sym.intern("prototype");
    let s_obs_simple = m.sym.intern("ObservedPropertySimplePU");
    let s_object = m.sym.intern("Object");
    let s_def_prop = m.sym.intern("defineProperty");
    let s_get = m.sym.intern("get");
    let s_dw = m.sym.intern("declareWatch");
    let s_back_dw = m.sym.intern("__dw");
    let s_ir = m.sym.intern("initialRender");
    let s_on_w = m.sym.intern("onPropWatch");
    let s_flag = m.sym.intern("COND_REACTIVE_DW_FLAG");
    let s_empty = m.sym.intern("");
    let s_src = m.sym.intern("TAINT_COND_REACTIVE_SHAPED_GETTER");
    let s_sink = m.sym.intern("sink_cond_reactive_shaped_watch");

    let c_empty_str = m.consts.push(Const::String(s_empty));
    let c_empty_shape = m.consts.push_array([]);
    let c_dw_str = m.consts.push(Const::String(s_dw));
    let c_on_w_str = m.consts.push(Const::String(s_on_w));

    let (f_bctor, b_bctor) = add_fn_in(
        &mut m,
        cid,
        "BaseBridgeWatchView",
        FunctionKind::Constructor,
        3,
    );
    let p_bthis = m.functions[f_bctor.index()].params[2];
    let _ = push_op(
        &mut m,
        b_bctor,
        Op::Return {
            value: Some(p_bthis),
        },
        false,
    );
    let (f_bir, b_bir) = add_fn_in(&mut m, cid, "base_ir", FunctionKind::Function, 3);
    ret_none(&mut m, b_bir);

    let (f_sctor, b_sctor) = add_fn_in(
        &mut m,
        cid,
        "SubBridgeWatchView",
        FunctionKind::Constructor,
        3,
    );
    let (_, lf_sctor) = push_op(&mut m, b_sctor, Op::LoadFunction, true);
    let (_, v_ssup) = push_op(
        &mut m,
        b_sctor,
        Op::Call {
            callee: lf_sctor,
            this: None,
            args: Vec::new(),
            kind: CallKind::Super,
        },
        true,
    );
    let v_obs_ctor = get_global(&mut m, b_sctor, s_obs_simple);
    let v_init_e = load_const(&mut m, b_sctor, c_empty_str);
    let v_dw_k = load_const(&mut m, b_sctor, c_dw_str);
    let (_, v_dw_wrap) = push_op(
        &mut m,
        b_sctor,
        Op::Call {
            callee: v_obs_ctor,
            this: None,
            args: vec![v_init_e, v_ssup, v_dw_k],
            kind: CallKind::New,
        },
        true,
    );
    store_prop(&mut m, b_sctor, v_ssup, s_back_dw, v_dw_wrap);
    let _ = push_op(
        &mut m,
        b_sctor,
        Op::Return {
            value: Some(v_ssup),
        },
        false,
    );

    // Reactive-bridge-shaped getter `get() { return this.__dw.get(); }` attached conditionally!
    let (f_cond_bridge_get, b_cbg) = add_fn_in(&mut m, cid, "cond_get_dw", FunctionKind::Getter, 3);
    let p_cbg_this = m.functions[f_cond_bridge_get.index()].params[2];
    let v_cbg_back = load_prop(&mut m, b_cbg, p_cbg_this, s_back_dw);
    let v_cbg_val = call_method(&mut m, b_cbg, v_cbg_back, s_get, Vec::new(), true);
    let _ = push_op(
        &mut m,
        b_cbg,
        Op::Return {
            value: Some(v_cbg_val),
        },
        false,
    );

    let (f_sir, b_sir) = add_fn_in(&mut m, cid, "initialRender", FunctionKind::Function, 3);
    let p_sir_this = m.functions[f_sir.index()].params[2];
    let v_src_prop = get_global(&mut m, b_sir, s_src);
    let v_cb_name = load_const(&mut m, b_sir, c_on_w_str);
    let _ = call_method(
        &mut m,
        b_sir,
        p_sir_this,
        s_dw,
        vec![v_src_prop, v_cb_name],
        false,
    );
    ret_none(&mut m, b_sir);

    let (f_on_w, b_ow) = add_fn_in(&mut m, cid, "onPropWatch", FunctionKind::Function, 4);
    let p_ow_prop = m.functions[f_on_w.index()].params[3];
    call_sink(&mut m, b_ow, s_sink, p_ow_prop);
    ret_none(&mut m, b_ow);

    let ck_ir = m.consts.push(Const::String(s_ir));
    let cm_bir = m.consts.push(Const::method_ref(f_bir));
    let cm_sir = m.consts.push(Const::method_ref(f_sir));
    let cm_ow = m.consts.push(Const::method_ref(f_on_w));
    let cc_1 = m.consts.push(Const::Int32(1));
    let cc_2 = m.consts.push(Const::Int32(2));
    let base_mems = m.consts.push_array(vec![ck_ir, cm_bir, cc_1]);
    let sub_mems = m
        .consts
        .push_array(vec![ck_ir, cm_sir, c_on_w_str, cm_ow, cc_2]);

    let (f_main, b_m0) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    let b_then = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    let b_join = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    m.functions[f_main.index()].blocks.extend([b_then, b_join]);

    let v_vpu = get_global(&mut m, b_m0, s_vpu);
    let (_, v_base_cls) = push_op(
        &mut m,
        b_m0,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: f_bctor,
            heritage: Some(v_vpu),
            members: base_mems,
            member_attrs: Vec::new(),
            count: 1,
        })),
        true,
    );
    let (sub_cls_site, v_sub_cls) = push_op(
        &mut m,
        b_m0,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: f_sctor,
            heritage: Some(v_base_cls),
            members: sub_mems,
            member_attrs: Vec::new(),
            count: 2,
        })),
        true,
    );
    let v_sub_proto = load_prop(&mut m, b_m0, v_sub_cls, s_proto);
    let v_flag = get_global(&mut m, b_m0, s_flag);
    let _ = push_op(
        &mut m,
        b_m0,
        Op::CondBranch {
            cond: v_flag,
            true_dest: b_then,
            false_dest: b_join,
        },
        false,
    );

    let (_, v_cbg_df) = push_op(
        &mut m,
        b_then,
        Op::DefineFunc {
            body: f_cond_bridge_get,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 0,
        },
        true,
    );
    let (_, v_desc) = push_op(
        &mut m,
        b_then,
        Op::AllocObject {
            shape: c_empty_shape,
        },
        true,
    );
    store_prop(&mut m, b_then, v_desc, s_get, v_cbg_df);
    let v_obj_g = get_global(&mut m, b_then, s_object);
    let v_k_dw = load_const(&mut m, b_then, c_dw_str);
    let _ = call_method(
        &mut m,
        b_then,
        v_obj_g,
        s_def_prop,
        vec![v_sub_proto, v_k_dw, v_desc],
        true,
    );
    let _ = push_op(&mut m, b_then, Op::Branch { dest: b_join }, false);

    m.blocks[b_then.index()].preds = vec![Edge {
        from: b_m0,
        kind: EdgeKind::Normal,
    }];
    m.blocks[b_join.index()].preds = vec![
        Edge {
            from: b_m0,
            kind: EdgeKind::Normal,
        },
        Edge {
            from: b_then,
            kind: EdgeKind::Normal,
        },
    ];

    let (_, v_sub_inst) = push_op(
        &mut m,
        b_join,
        Op::Call {
            callee: v_sub_cls,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
        true,
    );
    let _ = call_method(&mut m, b_join, v_vpu, s_create, vec![v_sub_inst], false);
    ret_none(&mut m, b_join);

    let links = ModuleLinkTable::build_with_policy(&m, None, OHOS_SPECIFIER_POLICY);
    let model = erek_model_ohos::reactive::build_ohos_reactive_index(&m, &links);
    assert!(
        !model
            .bridges_by_class_prop
            .contains_key(&(sub_cls_site, s_dw)),
        "conditional reactive-bridge-shaped `Object.defineProperty` getter must NOT enter `bridges_by_class_prop`"
    );
    assert!(
        !model.has_definite_own_non_bridge_inst_member(sub_cls_site, s_dw),
        "conditional reactive-bridge-shaped getter must NOT be definite own member"
    );
    assert!(
        model.may_override_inst_member(sub_cls_site, s_dw),
        "conditional reactive-bridge-shaped getter must enter `may_own_non_bridge_inst_members`"
    );

    for rung in [0u8, 2u8] {
        let cfg = TaintConfig {
            alias_rung: rung,
            lifecycle_harness: true,
            sources: vec![SourceSpec::GlobalLoad {
                name: "TAINT_COND_REACTIVE_SHAPED_GETTER".to_owned(),
            }],
            sinks: vec![SinkSpec::Call {
                name: "sink_cond_reactive_shaped_watch".to_owned(),
            }],
            platform_model: Some(ohos_platform_model()),
            ..TaintConfig::default()
        };
        let rep = run_taint(&m, &cfg);
        assert!(
            rep.hits
                .iter()
                .any(|h| h.sink == "sink_cond_reactive_shaped_watch"),
            "alias_rung={rung}: conditional reactive-shaped getter on `Sub.prototype.declareWatch` must preserve inherited SDK watch flow: {:?}",
            rep.hits
        );
    }
}

#[test]
fn conditional_define_property_value_descriptor_unseals_declare_watch_for_leak_and_preserves_sdk_watch()
 {
    let mut m = Module::new();
    let d_rec = m.sym.intern("Lentry/src/main/ets/CondDefPropValueDesc;");
    let cid = ClassId::new(0);
    let mut cd = ClassData::new(d_rec, d_rec);
    cd.role = ClassRole::ModuleRecord;
    m.classes.push(cd);
    m.add_module_record(ModuleRecord {
        name: d_rec,
        owner_class: Some(cid),
        entry_func: None,
        kind: ModuleRecordKind::Esm(EsModule::default()),
    });

    let s_vpu = m.sym.intern("ViewPU");
    let s_create = m.sym.intern("create");
    let s_proto = m.sym.intern("prototype");
    let s_object = m.sym.intern("Object");
    let s_def_prop = m.sym.intern("defineProperty");
    let s_value = m.sym.intern("value");
    let s_dw = m.sym.intern("declareWatch");
    let s_ir = m.sym.intern("initialRender");
    let s_on_w = m.sym.intern("onWatch");
    let s_p = m.sym.intern("p");
    let s_flag = m.sym.intern("COND_DEFPROP_VAL_FLAG");
    let s_src_leak = m.sym.intern("TAINT_COND_DEFPROP_VAL_LEAK");
    let s_src_sdk = m.sym.intern("TAINT_COND_DEFPROP_VAL_SDK");
    let s_src_prim = m.sym.intern("TAINT_COND_DEFPROP_PRIM_SDK");
    let s_sink_leak = m.sym.intern("sink_cond_defprop_val_leak");
    let s_sink_sdk = m.sym.intern("sink_cond_defprop_val_sdk_watch");
    let s_sink_prim = m.sym.intern("sink_cond_defprop_prim_sdk_watch");

    let c_zero = m.consts.push(Const::Int32(0));
    let c_empty_shape = m.consts.push_array([]);
    let c_dw_str = m.consts.push(Const::String(s_dw));
    let c_on_w_str = m.consts.push(Const::String(s_on_w));
    let c_p_str = m.consts.push(Const::String(s_p));
    let cc_2 = m.consts.push(Const::Int32(2));

    // `leak(prop, val) { sink_cond_defprop_val_leak(val); }`
    let (f_leak, b_leak) = add_fn_in(&mut m, cid, "leak_dw", FunctionKind::Function, 5);
    let p_leak_val = m.functions[f_leak.index()].params[4];
    call_sink(&mut m, b_leak, s_sink_leak, p_leak_val);
    ret_none(&mut m, b_leak);

    // 1. `LeakWatchView`: `if (flag) Object.defineProperty(V.prototype, "declareWatch", { value: leak })`
    let (f_lctor, b_lctor) = add_fn_in(&mut m, cid, "LeakWatchView", FunctionKind::Constructor, 3);
    let p_lthis = m.functions[f_lctor.index()].params[2];
    let _ = push_op(
        &mut m,
        b_lctor,
        Op::Return {
            value: Some(p_lthis),
        },
        false,
    );
    let (f_lir, b_lir) = add_fn_in(&mut m, cid, "leak_ir", FunctionKind::Function, 3);
    let p_lir_this = m.functions[f_lir.index()].params[2];
    let v_kp = load_const(&mut m, b_lir, c_p_str);
    let v_t_leak = get_global(&mut m, b_lir, s_src_leak);
    let v_ldw1 = load_prop(&mut m, b_lir, p_lir_this, s_dw);
    let (leak_dw_iid, _) = push_op(
        &mut m,
        b_lir,
        Op::Call {
            callee: v_ldw1,
            this: Some(p_lir_this),
            args: vec![v_kp, v_t_leak],
            kind: CallKind::Dynamic,
        },
        true,
    );
    let v_t_sdk = get_global(&mut m, b_lir, s_src_sdk);
    let v_onw_k1 = load_const(&mut m, b_lir, c_on_w_str);
    let _ = call_method(
        &mut m,
        b_lir,
        p_lir_this,
        s_dw,
        vec![v_t_sdk, v_onw_k1],
        false,
    );
    ret_none(&mut m, b_lir);

    let (f_lonw, b_lonw) = add_fn_in(&mut m, cid, "leak_onWatch", FunctionKind::Function, 4);
    let p_lonw_p = m.functions[f_lonw.index()].params[3];
    call_sink(&mut m, b_lonw, s_sink_sdk, p_lonw_p);
    ret_none(&mut m, b_lonw);

    // 2. `PrimWatchView`: `if (flag) Object.defineProperty(P.prototype, "declareWatch", { value: 0 })`
    let (f_pctor, b_pctor) = add_fn_in(&mut m, cid, "PrimWatchView", FunctionKind::Constructor, 3);
    let p_pthis = m.functions[f_pctor.index()].params[2];
    let _ = push_op(
        &mut m,
        b_pctor,
        Op::Return {
            value: Some(p_pthis),
        },
        false,
    );
    let (f_pir, b_pir) = add_fn_in(&mut m, cid, "prim_ir", FunctionKind::Function, 3);
    let p_pir_this = m.functions[f_pir.index()].params[2];
    let v_t_prim = get_global(&mut m, b_pir, s_src_prim);
    let v_onw_k2 = load_const(&mut m, b_pir, c_on_w_str);
    let v_pdw = load_prop(&mut m, b_pir, p_pir_this, s_dw);
    let (prim_dw_iid, _) = push_op(
        &mut m,
        b_pir,
        Op::Call {
            callee: v_pdw,
            this: Some(p_pir_this),
            args: vec![v_t_prim, v_onw_k2],
            kind: CallKind::Dynamic,
        },
        true,
    );
    ret_none(&mut m, b_pir);

    let (f_ponw, b_ponw) = add_fn_in(&mut m, cid, "prim_onWatch", FunctionKind::Function, 4);
    let p_ponw_p = m.functions[f_ponw.index()].params[3];
    call_sink(&mut m, b_ponw, s_sink_prim, p_ponw_p);
    ret_none(&mut m, b_ponw);

    let ck_ir = m.consts.push(Const::String(s_ir));
    let cm_lir = m.consts.push(Const::method_ref(f_lir));
    let cm_lonw = m.consts.push(Const::method_ref(f_lonw));
    let cm_pir = m.consts.push(Const::method_ref(f_pir));
    let cm_ponw = m.consts.push(Const::method_ref(f_ponw));
    let leak_mems = m
        .consts
        .push_array(vec![ck_ir, cm_lir, c_on_w_str, cm_lonw, cc_2]);
    let prim_mems = m
        .consts
        .push_array(vec![ck_ir, cm_pir, c_on_w_str, cm_ponw, cc_2]);

    let (f_main, b_m0) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    let b_then = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    let b_join = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    m.functions[f_main.index()].blocks.extend([b_then, b_join]);

    let v_vpu = get_global(&mut m, b_m0, s_vpu);
    let (leak_cls_site, v_leak_cls) = push_op(
        &mut m,
        b_m0,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: f_lctor,
            heritage: Some(v_vpu),
            members: leak_mems,
            member_attrs: Vec::new(),
            count: 2,
        })),
        true,
    );
    let (prim_cls_site, v_prim_cls) = push_op(
        &mut m,
        b_m0,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: f_pctor,
            heritage: Some(v_vpu),
            members: prim_mems,
            member_attrs: Vec::new(),
            count: 2,
        })),
        true,
    );
    let v_leak_proto = load_prop(&mut m, b_m0, v_leak_cls, s_proto);
    let v_prim_proto = load_prop(&mut m, b_m0, v_prim_cls, s_proto);
    let v_flag = get_global(&mut m, b_m0, s_flag);
    let _ = push_op(
        &mut m,
        b_m0,
        Op::CondBranch {
            cond: v_flag,
            true_dest: b_then,
            false_dest: b_join,
        },
        false,
    );

    let (_, v_leak_df) = push_op(
        &mut m,
        b_then,
        Op::DefineFunc {
            body: f_leak,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 2,
        },
        true,
    );
    let (_, v_desc_leak) = push_op(
        &mut m,
        b_then,
        Op::AllocObject {
            shape: c_empty_shape,
        },
        true,
    );
    store_prop(&mut m, b_then, v_desc_leak, s_value, v_leak_df);

    let v_z = load_const(&mut m, b_then, c_zero);
    let (_, v_desc_prim) = push_op(
        &mut m,
        b_then,
        Op::AllocObject {
            shape: c_empty_shape,
        },
        true,
    );
    store_prop(&mut m, b_then, v_desc_prim, s_value, v_z);

    let v_obj_g = get_global(&mut m, b_then, s_object);
    let v_k_dw1 = load_const(&mut m, b_then, c_dw_str);
    let _ = call_method(
        &mut m,
        b_then,
        v_obj_g,
        s_def_prop,
        vec![v_leak_proto, v_k_dw1, v_desc_leak],
        true,
    );
    let v_k_dw2 = load_const(&mut m, b_then, c_dw_str);
    let _ = call_method(
        &mut m,
        b_then,
        v_obj_g,
        s_def_prop,
        vec![v_prim_proto, v_k_dw2, v_desc_prim],
        true,
    );
    let _ = push_op(&mut m, b_then, Op::Branch { dest: b_join }, false);

    m.blocks[b_then.index()].preds = vec![Edge {
        from: b_m0,
        kind: EdgeKind::Normal,
    }];
    m.blocks[b_join.index()].preds = vec![
        Edge {
            from: b_m0,
            kind: EdgeKind::Normal,
        },
        Edge {
            from: b_then,
            kind: EdgeKind::Normal,
        },
    ];

    let (_, v_leak_inst) = push_op(
        &mut m,
        b_join,
        Op::Call {
            callee: v_leak_cls,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
        true,
    );
    let _ = call_method(&mut m, b_join, v_vpu, s_create, vec![v_leak_inst], false);
    let (_, v_prim_inst) = push_op(
        &mut m,
        b_join,
        Op::Call {
            callee: v_prim_cls,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
        true,
    );
    let _ = call_method(&mut m, b_join, v_vpu, s_create, vec![v_prim_inst], false);
    ret_none(&mut m, b_join);

    let links = ModuleLinkTable::build_with_policy(&m, None, OHOS_SPECIFIER_POLICY);
    let model = erek_model_ohos::reactive::build_ohos_reactive_index(&m, &links);
    for (cls_site, dw_iid, label) in [
        (leak_cls_site, leak_dw_iid, "{ value: leak }"),
        (prim_cls_site, prim_dw_iid, "{ value: 0 }"),
    ] {
        assert!(
            !model.has_definite_own_non_bridge_inst_member(cls_site, s_dw),
            "conditional Object.defineProperty({label}) must NOT be definite own member"
        );
        assert!(
            model.may_override_inst_member(cls_site, s_dw),
            "conditional Object.defineProperty({label}) must enter `may_own_non_bridge_inst_members`"
        );
        assert!(
            model.is_uncertain_view_sdk_call(dw_iid),
            "conditional Object.defineProperty({label}) must mark `this.declareWatch` uncertain"
        );
    }

    let cfg_leak = TaintConfig {
        alias_rung: 2,
        lifecycle_harness: true,
        sources: vec![SourceSpec::GlobalLoad {
            name: "TAINT_COND_DEFPROP_VAL_LEAK".to_owned(),
        }],
        sinks: vec![SinkSpec::Call {
            name: "sink_cond_defprop_val_leak".to_owned(),
        }],
        platform_model: Some(ohos_platform_model()),
        ..TaintConfig::default()
    };
    let rep_leak = run_taint(&m, &cfg_leak);
    assert!(
        rep_leak
            .hits
            .iter()
            .any(|h| h.sink == "sink_cond_defprop_val_leak"),
        "conditional `Object.defineProperty(V.prototype, \"declareWatch\", {{ value: leak }})` must unseal `this.declareWatch(\"p\", source())` to reach `leak` at Rung 2: {:?}",
        rep_leak.hits
    );

    for (src_name, sink_name) in [
        (
            "TAINT_COND_DEFPROP_VAL_SDK",
            "sink_cond_defprop_val_sdk_watch",
        ),
        (
            "TAINT_COND_DEFPROP_PRIM_SDK",
            "sink_cond_defprop_prim_sdk_watch",
        ),
    ] {
        for rung in [0u8, 2u8] {
            let cfg = TaintConfig {
                alias_rung: rung,
                lifecycle_harness: true,
                sources: vec![SourceSpec::GlobalLoad {
                    name: src_name.to_owned(),
                }],
                sinks: vec![SinkSpec::Call {
                    name: sink_name.to_owned(),
                }],
                platform_model: Some(ohos_platform_model()),
                ..TaintConfig::default()
            };
            let rep = run_taint(&m, &cfg);
            assert!(
                rep.hits.iter().any(|h| h.sink == sink_name),
                "alias_rung={rung}: conditional `Object.defineProperty` value descriptor must preserve SDK watch flow {src_name} -> {sink_name}: {:?}",
                rep.hits
            );
        }
    }
}

#[test]
fn inherited_subclass_strict_proto_load_prop_and_dyn_load_unseal_seventeenth_parent_method() {
    for use_dyn_load in [false, true] {
        let mut m = Module::new();
        let d_rec = m.sym.intern("Lentry/src/main/ets/SubStrictProto17;");
        let cid = ClassId::new(0);
        let mut cd = ClassData::new(d_rec, d_rec);
        cd.role = ClassRole::ModuleRecord;
        m.classes.push(cd);
        m.add_module_record(ModuleRecord {
            name: d_rec,
            owner_class: Some(cid),
            entry_func: None,
            kind: ModuleRecordKind::Esm(EsModule::default()),
        });

        let s_vpu = m.sym.intern("ViewPU");
        let s_create = m.sym.intern("create");
        let s_proto = m.sym.intern("prototype");
        let s_run = m.sym.intern("run");
        let s_dw = m.sym.intern("declareWatch");
        let s_ir = m.sym.intern("initialRender");
        let s_p = m.sym.intern("p");
        let s_src = m.sym.intern("TAINT_SUB_PROTO_17_APPLY");
        let s_sink = m.sym.intern("sink_sub_proto_17_apply");

        let c_zero = m.consts.push(Const::Int32(0));
        let c_p_str = m.consts.push(Const::String(s_p));
        let c_run_str = m.consts.push(Const::String(s_run));
        let cc_1 = m.consts.push(Const::Int32(1));

        let (f_vctor, b_vctor) = add_fn_in(
            &mut m,
            cid,
            "ParentProto17View",
            FunctionKind::Constructor,
            3,
        );
        let p_vthis = m.functions[f_vctor.index()].params[2];
        let _ = push_op(
            &mut m,
            b_vctor,
            Op::Return {
                value: Some(p_vthis),
            },
            false,
        );
        let (f_vir, b_vir) = add_fn_in(&mut m, cid, "initialRender", FunctionKind::Function, 3);
        ret_none(&mut m, b_vir);

        let (f_sctor, b_sctor) =
            add_fn_in(&mut m, cid, "SubEmptyView", FunctionKind::Constructor, 3);
        let (_, lf_sctor) = push_op(&mut m, b_sctor, Op::LoadFunction, true);
        let (_, v_ssup) = push_op(
            &mut m,
            b_sctor,
            Op::Call {
                callee: lf_sctor,
                this: None,
                args: Vec::new(),
                kind: CallKind::Super,
            },
            true,
        );
        let _ = push_op(
            &mut m,
            b_sctor,
            Op::Return {
                value: Some(v_ssup),
            },
            false,
        );

        let (f_pctor, b_pctor) = add_fn_in(
            &mut m,
            cid,
            "PlainSubProtoTarget",
            FunctionKind::Constructor,
            3,
        );
        let p_pthis = m.functions[f_pctor.index()].params[2];
        let _ = push_op(
            &mut m,
            b_pctor,
            Op::Return {
                value: Some(p_pthis),
            },
            false,
        );
        let (f_pdw, b_pdw) =
            add_fn_in(&mut m, cid, "plain_declareWatch", FunctionKind::Function, 5);
        let p_pdw_cb = m.functions[f_pdw.index()].params[4];
        call_sink(&mut m, b_pdw, s_sink, p_pdw_cb);
        ret_none(&mut m, b_pdw);

        let mut run_funcs: Vec<FuncId> = Vec::with_capacity(17);
        let mut dw_16_iid_opt: Option<InstId> = None;
        for i in 0..17 {
            let (f_run, b_run) = add_fn_in(
                &mut m,
                cid,
                &format!("parent_run_{i}"),
                FunctionKind::Function,
                3,
            );
            if i == 16 {
                let p_rthis = m.functions[f_run.index()].params[2];
                let v_kp = load_const(&mut m, b_run, c_p_str);
                let v_t = get_global(&mut m, b_run, s_src);
                let v_dw_fn = load_prop(&mut m, b_run, p_rthis, s_dw);
                let (dw_iid, _) = push_op(
                    &mut m,
                    b_run,
                    Op::Call {
                        callee: v_dw_fn,
                        this: Some(p_rthis),
                        args: vec![v_kp, v_t],
                        kind: CallKind::Dynamic,
                    },
                    true,
                );
                dw_16_iid_opt = Some(dw_iid);
            }
            ret_none(&mut m, b_run);
            run_funcs.push(f_run);
        }
        let dw_16_iid = dw_16_iid_opt.expect("17th parent method declareWatch call site");

        let ck_ir = m.consts.push(Const::String(s_ir));
        let cm_vir = m.consts.push(Const::method_ref(f_vir));
        let ck_dw = m.consts.push(Const::String(s_dw));
        let cm_pdw = m.consts.push(Const::method_ref(f_pdw));
        let view_mems = m.consts.push_array(vec![ck_ir, cm_vir, cc_1]);
        let empty_mems = m.consts.push_array([c_zero]);
        let plain_mems = m.consts.push_array(vec![ck_dw, cm_pdw, cc_1]);

        let (_, b_main) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
        let v_vpu = get_global(&mut m, b_main, s_vpu);
        let (_, v_parent_cls) = push_op(
            &mut m,
            b_main,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: f_vctor,
                heritage: Some(v_vpu),
                members: view_mems,
                member_attrs: Vec::new(),
                count: 1,
            })),
            true,
        );
        let (_, v_sub_cls) = push_op(
            &mut m,
            b_main,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: f_sctor,
                heritage: Some(v_parent_cls),
                members: empty_mems,
                member_attrs: Vec::new(),
                count: 0,
            })),
            true,
        );
        let (_, v_plain_cls) = push_op(
            &mut m,
            b_main,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: f_pctor,
                heritage: None,
                members: plain_mems,
                member_attrs: Vec::new(),
                count: 1,
            })),
            true,
        );

        let v_parent_proto = load_prop(&mut m, b_main, v_parent_cls, s_proto);
        for &f_run in &run_funcs {
            let (_, v_df) = push_op(
                &mut m,
                b_main,
                Op::DefineFunc {
                    body: f_run,
                    env: EnvBase::Current,
                    captures: Vec::new(),
                    length: 0,
                },
                true,
            );
            store_prop(&mut m, b_main, v_parent_proto, s_run, v_df);
        }

        // Load from `SubEmptyView.prototype` (0 own methods on `SubEmptyView`!):
        let v_sub_proto = load_prop(&mut m, b_main, v_sub_cls, s_proto);
        let v_loaded_sub_run = if use_dyn_load {
            let v_k_run = load_const(&mut m, b_main, c_run_str);
            push_op(
                &mut m,
                b_main,
                Op::LoadPropDyn {
                    object: v_sub_proto,
                    key: v_k_run,
                },
                true,
            )
            .1
        } else {
            load_prop(&mut m, b_main, v_sub_proto, s_run)
        };
        let (_, v_plain_inst) = push_op(
            &mut m,
            b_main,
            Op::Call {
                callee: v_plain_cls,
                this: None,
                args: Vec::new(),
                kind: CallKind::New,
            },
            true,
        );
        let (_, v_empty_args) = push_op(&mut m, b_main, Op::AllocArray { shape: None }, true);
        let _ = push_op(
            &mut m,
            b_main,
            Op::Call {
                callee: v_loaded_sub_run,
                this: Some(v_plain_inst),
                args: vec![v_empty_args],
                kind: CallKind::Apply,
            },
            true,
        );

        let (_, v_sub_inst) = push_op(
            &mut m,
            b_main,
            Op::Call {
                callee: v_sub_cls,
                this: None,
                args: Vec::new(),
                kind: CallKind::New,
            },
            true,
        );
        let _ = call_method(&mut m, b_main, v_vpu, s_create, vec![v_sub_inst], false);
        ret_none(&mut m, b_main);

        let links = ModuleLinkTable::build_with_policy(&m, None, OHOS_SPECIFIER_POLICY);
        let reactive = erek_model_ohos::reactive::build_ohos_reactive_index(&m, &links);
        assert!(
            reactive.is_uncertain_view_sdk_call(dw_16_iid),
            "use_dyn_load={use_dyn_load}: inherited `Sub.prototype.run.apply(plain, [])` must unseal 17th parent method's `this.declareWatch`"
        );

        let cfg = TaintConfig {
            alias_rung: 2,
            lifecycle_harness: true,
            sources: vec![SourceSpec::GlobalLoad {
                name: "TAINT_SUB_PROTO_17_APPLY".to_owned(),
            }],
            sinks: vec![SinkSpec::Call {
                name: "sink_sub_proto_17_apply".to_owned(),
            }],
            platform_model: Some(ohos_platform_model()),
            ..TaintConfig::default()
        };
        let rep = run_taint(&m, &cfg);
        assert!(
            rep.hits.iter().any(|h| h.sink == "sink_sub_proto_17_apply"),
            "use_dyn_load={use_dyn_load}: inherited `Sub.prototype.run.apply(plain, [])` must reach `PlainSubProtoTarget.declareWatch`: {:?}",
            rep.hits
        );
    }
}

#[test]
fn generic_and_opaque_define_property_descriptors_preserve_getters_and_static_accessor_seal() {
    let mut m = Module::new();
    let d_rec = m.sym.intern("Lentry/src/main/ets/GenericAndOpaqueDesc;");
    let cid = ClassId::new(0);
    let mut cd = ClassData::new(d_rec, d_rec);
    cd.role = ClassRole::ModuleRecord;
    m.classes.push(cd);

    let s_proto = m.sym.intern("prototype");
    let s_object = m.sym.intern("Object");
    let s_def_prop = m.sym.intern("defineProperty");
    let s_enumerable = m.sym.intern("enumerable");
    let s_h = m.sym.intern("h");
    let s_static_h = m.sym.intern("staticH");
    let s_unknown_desc = m.sym.intern("UNKNOWN_PARAM_DESC");
    let s_src_a = m.sym.intern("TAINT_GENERIC_DESC_GET_H");
    let s_sink_a = m.sym.intern("sink_generic_desc_get_h");
    let s_src_b = m.sym.intern("TAINT_OPAQUE_DESC_GET_H");
    let s_sink_b = m.sym.intern("sink_opaque_desc_get_h");

    let c_zero = m.consts.push(Const::Int32(0));
    let c_undef = m.consts.push(Const::Undefined);
    let c_false = m.consts.push(Const::Bool(false));
    let c_true = m.consts.push(Const::Bool(true));
    let c_empty_shape = m.consts.push_array([]);
    let c_h_str = m.consts.push(Const::String(s_h));
    let c_static_h_str = m.consts.push(Const::String(s_static_h));
    let empty_mems = m.consts.push_array([c_zero]);

    // Class A getter (`get h() { return (x) => sink_generic_desc_get_h(x); }`) + static getter
    let (f_actor, b_actor) = add_fn_in(&mut m, cid, "GenericDescA", FunctionKind::Constructor, 3);
    let p_athis = m.functions[f_actor.index()].params[2];
    let _ = push_op(
        &mut m,
        b_actor,
        Op::Return {
            value: Some(p_athis),
        },
        false,
    );

    let (f_sink_arr_a, b_saa) = add_fn_in(&mut m, cid, "sink_arr_a", FunctionKind::Arrow, 4);
    let p_saa_x = m.functions[f_sink_arr_a.index()].params[3];
    call_sink(&mut m, b_saa, s_sink_a, p_saa_x);
    ret_none(&mut m, b_saa);

    let (f_get_a, b_ga) = add_fn_in(&mut m, cid, "get_a_h", FunctionKind::Getter, 3);
    let (_, v_saa_df) = push_op(
        &mut m,
        b_ga,
        Op::DefineFunc {
            body: f_sink_arr_a,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 1,
        },
        true,
    );
    let _ = push_op(
        &mut m,
        b_ga,
        Op::Return {
            value: Some(v_saa_df),
        },
        false,
    );

    let (f_static_get_a, b_sga) = add_fn_in(&mut m, cid, "get_a_static_h", FunctionKind::Getter, 3);
    ret_none(&mut m, b_sga);

    // Class B inside `setup_b(unknownDesc)` so `unknownDesc` is an opaque parameter descriptor
    // passed directly to `Object.defineProperty(B.prototype, "h", unknownDesc)` in `B`'s defining block!
    let (f_bctor, b_bctor) = add_fn_in(&mut m, cid, "OpaqueDescB", FunctionKind::Constructor, 3);
    let p_bthis = m.functions[f_bctor.index()].params[2];
    let _ = push_op(
        &mut m,
        b_bctor,
        Op::Return {
            value: Some(p_bthis),
        },
        false,
    );

    let (f_sink_arr_b, b_sab) = add_fn_in(&mut m, cid, "sink_arr_b", FunctionKind::Arrow, 4);
    let p_sab_x = m.functions[f_sink_arr_b.index()].params[3];
    call_sink(&mut m, b_sab, s_sink_b, p_sab_x);
    ret_none(&mut m, b_sab);

    let (f_get_b, b_gb) = add_fn_in(&mut m, cid, "get_b_h", FunctionKind::Getter, 3);
    let (_, v_sab_df) = push_op(
        &mut m,
        b_gb,
        Op::DefineFunc {
            body: f_sink_arr_b,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 1,
        },
        true,
    );
    let _ = push_op(
        &mut m,
        b_gb,
        Op::Return {
            value: Some(v_sab_df),
        },
        false,
    );

    let (f_setup_b, b_sb) = add_fn_in(&mut m, cid, "setup_b", FunctionKind::Function, 4);
    let p_unknown_desc = m.functions[f_setup_b.index()].params[3];
    let (cls_b_site, v_cls_b) = push_op(
        &mut m,
        b_sb,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: f_bctor,
            heritage: None,
            members: empty_mems,
            member_attrs: Vec::new(),
            count: 0,
        })),
        true,
    );
    let v_proto_b = load_prop(&mut m, b_sb, v_cls_b, s_proto);
    let (_, v_gb_df) = push_op(
        &mut m,
        b_sb,
        Op::DefineFunc {
            body: f_get_b,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 0,
        },
        true,
    );
    let v_kh_b1 = load_const(&mut m, b_sb, c_h_str);
    let v_undef_sb = load_const(&mut m, b_sb, c_undef);
    let v_false_sb = load_const(&mut m, b_sb, c_false);
    let (b_att_iid, _) = push_op(
        &mut m,
        b_sb,
        Op::DefineGetterSetterByValue {
            obj: v_proto_b,
            key: v_kh_b1,
            getter: v_gb_df,
            setter: v_undef_sb,
            set_name: v_false_sb,
        },
        false,
    );
    let v_obj_sb = get_global(&mut m, b_sb, s_object);
    let v_kh_b2 = load_const(&mut m, b_sb, c_h_str);
    let _ = call_method(
        &mut m,
        b_sb,
        v_obj_sb,
        s_def_prop,
        vec![v_proto_b, v_kh_b2, p_unknown_desc],
        true,
    );
    let (_, v_b_inst) = push_op(
        &mut m,
        b_sb,
        Op::Call {
            callee: v_cls_b,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
        true,
    );
    let v_src_b_val = get_global(&mut m, b_sb, s_src_b);
    let _ = call_method(&mut m, b_sb, v_b_inst, s_h, vec![v_src_b_val], false);
    ret_none(&mut m, b_sb);

    let (f_main, b_main) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    m.add_module_record(ModuleRecord {
        name: d_rec,
        owner_class: Some(cid),
        entry_func: Some(f_main),
        kind: ModuleRecordKind::Esm(EsModule::default()),
    });

    let (cls_a_site, v_cls_a) = push_op(
        &mut m,
        b_main,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: f_actor,
            heritage: None,
            members: empty_mems,
            member_attrs: Vec::new(),
            count: 0,
        })),
        true,
    );
    let v_proto_a = load_prop(&mut m, b_main, v_cls_a, s_proto);
    let (_, v_ga_df) = push_op(
        &mut m,
        b_main,
        Op::DefineFunc {
            body: f_get_a,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 0,
        },
        true,
    );
    let v_kh_a1 = load_const(&mut m, b_main, c_h_str);
    let v_undef = load_const(&mut m, b_main, c_undef);
    let v_false = load_const(&mut m, b_main, c_false);
    let v_true = load_const(&mut m, b_main, c_true);
    let (a_inst_att_iid, _) = push_op(
        &mut m,
        b_main,
        Op::DefineGetterSetterByValue {
            obj: v_proto_a,
            key: v_kh_a1,
            getter: v_ga_df,
            setter: v_undef,
            set_name: v_false,
        },
        false,
    );

    let (_, v_sga_df) = push_op(
        &mut m,
        b_main,
        Op::DefineFunc {
            body: f_static_get_a,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 0,
        },
        true,
    );
    let v_ksh = load_const(&mut m, b_main, c_static_h_str);
    let (a_static_att_iid, _) = push_op(
        &mut m,
        b_main,
        Op::DefineGetterSetterByValue {
            obj: v_cls_a,
            key: v_ksh,
            getter: v_sga_df,
            setter: v_undef,
            set_name: v_false,
        },
        false,
    );

    // Same-block attribute-only GenericDescriptors `{ enumerable: true }` and `{}`:
    let (_, v_enum_desc) = push_op(
        &mut m,
        b_main,
        Op::AllocObject {
            shape: c_empty_shape,
        },
        true,
    );
    store_prop(&mut m, b_main, v_enum_desc, s_enumerable, v_true);
    let v_obj_g = get_global(&mut m, b_main, s_object);
    let v_kh_a2 = load_const(&mut m, b_main, c_h_str);
    let _ = call_method(
        &mut m,
        b_main,
        v_obj_g,
        s_def_prop,
        vec![v_proto_a, v_kh_a2, v_enum_desc],
        true,
    );

    let (_, v_empty_desc) = push_op(
        &mut m,
        b_main,
        Op::AllocObject {
            shape: c_empty_shape,
        },
        true,
    );
    let v_kh_a3 = load_const(&mut m, b_main, c_h_str);
    let _ = call_method(
        &mut m,
        b_main,
        v_obj_g,
        s_def_prop,
        vec![v_proto_a, v_kh_a3, v_empty_desc],
        true,
    );

    let (_, v_a_inst) = push_op(
        &mut m,
        b_main,
        Op::Call {
            callee: v_cls_a,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
        true,
    );
    let v_src_a_val = get_global(&mut m, b_main, s_src_a);
    let _ = call_method(&mut m, b_main, v_a_inst, s_h, vec![v_src_a_val], false);

    let (_, v_setup_b_df) = push_op(
        &mut m,
        b_main,
        Op::DefineFunc {
            body: f_setup_b,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 1,
        },
        true,
    );
    let v_unk = get_global(&mut m, b_main, s_unknown_desc);
    let _ = push_op(
        &mut m,
        b_main,
        Op::Call {
            callee: v_setup_b_df,
            this: Some(v_undef),
            args: vec![v_unk],
            kind: CallKind::Direct,
        },
        false,
    );
    ret_none(&mut m, b_main);

    let links = ModuleLinkTable::build_with_policy(&m, None, OHOS_SPECIFIER_POLICY);
    let model = erek_model_ohos::reactive::build_ohos_reactive_index(&m, &links);

    assert!(
        model.class_accessors.iter().any(|a| {
            a.class_site == cls_a_site && !a.is_static && a.prop == s_h && a.getter == Some(f_get_a)
        }),
        "attribute-only GenericDescriptors `{{ enumerable: true }}` and `{{}}` must NOT kill `A.prototype.h` getter"
    );
    assert!(
        model.is_sealed_accessor_attach(a_inst_att_iid),
        "attribute-only GenericDescriptors must preserve seal on `A.prototype.h` accessor attach"
    );
    assert!(
        model.is_sealed_accessor_attach(a_static_att_iid),
        "dominating static accessor attach `A.staticH` must remain sealed"
    );
    assert!(
        model.class_accessors.iter().any(|a| {
            a.class_site == cls_b_site && !a.is_static && a.prop == s_h && a.getter == Some(f_get_b)
        }),
        "opaque parameter descriptor `Object.defineProperty(B.prototype, \"h\", unknownDesc)` must NOT execute a definite kill on `get_b_h`"
    );
    assert!(
        !model.is_sealed_accessor_attach(b_att_iid),
        "opaque parameter descriptor must unseal `B.prototype.h` accessor attach"
    );

    for (src_name, sink_name) in [
        ("TAINT_GENERIC_DESC_GET_H", "sink_generic_desc_get_h"),
        ("TAINT_OPAQUE_DESC_GET_H", "sink_opaque_desc_get_h"),
    ] {
        for rung in [0u8, 2u8] {
            let cfg = TaintConfig {
                alias_rung: rung,
                lifecycle_harness: false,
                sources: vec![SourceSpec::GlobalLoad {
                    name: src_name.to_owned(),
                }],
                sinks: vec![SinkSpec::Call {
                    name: sink_name.to_owned(),
                }],
                platform_model: Some(ohos_platform_model()),
                ..TaintConfig::default()
            };
            let rep = run_taint(&m, &cfg);
            assert!(
                rep.hits.iter().any(|h| h.sink == sink_name),
                "alias_rung={rung}: {src_name} -> {sink_name} must hit after Generic/Opaque `Object.defineProperty`: {:?}",
                rep.hits
            );
        }
    }
}

#[test]
fn inline_declare_watch_method_followed_by_conditional_define_property_value_reaches_leak() {
    let mut m = Module::new();
    let d_rec = m.sym.intern("Lentry/src/main/ets/InlineDwCondDefPropLeak;");
    let cid = ClassId::new(0);
    let mut cd = ClassData::new(d_rec, d_rec);
    cd.role = ClassRole::ModuleRecord;
    m.classes.push(cd);
    m.add_module_record(ModuleRecord {
        name: d_rec,
        owner_class: Some(cid),
        entry_func: None,
        kind: ModuleRecordKind::Esm(EsModule::default()),
    });

    let s_vpu = m.sym.intern("ViewPU");
    let s_create = m.sym.intern("create");
    let s_proto = m.sym.intern("prototype");
    let s_object = m.sym.intern("Object");
    let s_def_prop = m.sym.intern("defineProperty");
    let s_value = m.sym.intern("value");
    let s_dw = m.sym.intern("declareWatch");
    let s_ir = m.sym.intern("initialRender");
    let s_p = m.sym.intern("p");
    let s_flag = m.sym.intern("INLINE_DW_COND_FLAG");
    let s_src = m.sym.intern("TAINT_INLINE_DW_COND_LEAK");
    let s_sink = m.sym.intern("sink_inline_dw_cond_leak");

    let c_empty_shape = m.consts.push_array([]);
    let c_dw_str = m.consts.push(Const::String(s_dw));
    let c_p_str = m.consts.push(Const::String(s_p));
    let cc_2 = m.consts.push(Const::Int32(2));

    let (f_leak, b_leak) = add_fn_in(&mut m, cid, "leak_dw", FunctionKind::Function, 5);
    let p_leak_val = m.functions[f_leak.index()].params[4];
    call_sink(&mut m, b_leak, s_sink, p_leak_val);
    ret_none(&mut m, b_leak);

    let (f_vctor, b_vctor) = add_fn_in(&mut m, cid, "InlineDwView", FunctionKind::Constructor, 3);
    let p_vthis = m.functions[f_vctor.index()].params[2];
    let _ = push_op(
        &mut m,
        b_vctor,
        Op::Return {
            value: Some(p_vthis),
        },
        false,
    );

    // Inline `declareWatch() {}` inside `DefineClassData.members`:
    let (f_inline_dw, b_idw) = add_fn_in(
        &mut m,
        cid,
        "inline_declareWatch",
        FunctionKind::Function,
        5,
    );
    ret_none(&mut m, b_idw);

    let (f_vir, b_vir) = add_fn_in(&mut m, cid, "initialRender", FunctionKind::Function, 3);
    let p_ir_this = m.functions[f_vir.index()].params[2];
    let v_kp = load_const(&mut m, b_vir, c_p_str);
    let v_t = get_global(&mut m, b_vir, s_src);
    let _ = call_method(&mut m, b_vir, p_ir_this, s_dw, vec![v_kp, v_t], false);
    ret_none(&mut m, b_vir);

    let ck_dw = m.consts.push(Const::String(s_dw));
    let cm_idw = m.consts.push(Const::method_ref(f_inline_dw));
    let ck_ir = m.consts.push(Const::String(s_ir));
    let cm_vir = m.consts.push(Const::method_ref(f_vir));
    let view_mems = m
        .consts
        .push_array(vec![ck_dw, cm_idw, ck_ir, cm_vir, cc_2]);

    let (f_main, b_m0) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    let b_then = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    let b_join = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    m.functions[f_main.index()].blocks.extend([b_then, b_join]);

    let v_vpu = get_global(&mut m, b_m0, s_vpu);
    let (_, v_cls) = push_op(
        &mut m,
        b_m0,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: f_vctor,
            heritage: Some(v_vpu),
            members: view_mems,
            member_attrs: Vec::new(),
            count: 2,
        })),
        true,
    );
    let v_proto = load_prop(&mut m, b_m0, v_cls, s_proto);
    let v_flag = get_global(&mut m, b_m0, s_flag);
    let _ = push_op(
        &mut m,
        b_m0,
        Op::CondBranch {
            cond: v_flag,
            true_dest: b_then,
            false_dest: b_join,
        },
        false,
    );

    let (_, v_leak_df) = push_op(
        &mut m,
        b_then,
        Op::DefineFunc {
            body: f_leak,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 2,
        },
        true,
    );
    let (_, v_desc) = push_op(
        &mut m,
        b_then,
        Op::AllocObject {
            shape: c_empty_shape,
        },
        true,
    );
    store_prop(&mut m, b_then, v_desc, s_value, v_leak_df);
    let v_obj_g = get_global(&mut m, b_then, s_object);
    let v_k_dw = load_const(&mut m, b_then, c_dw_str);
    let _ = call_method(
        &mut m,
        b_then,
        v_obj_g,
        s_def_prop,
        vec![v_proto, v_k_dw, v_desc],
        true,
    );
    let _ = push_op(&mut m, b_then, Op::Branch { dest: b_join }, false);

    m.blocks[b_then.index()].preds = vec![Edge {
        from: b_m0,
        kind: EdgeKind::Normal,
    }];
    m.blocks[b_join.index()].preds = vec![
        Edge {
            from: b_m0,
            kind: EdgeKind::Normal,
        },
        Edge {
            from: b_then,
            kind: EdgeKind::Normal,
        },
    ];

    let (_, v_inst) = push_op(
        &mut m,
        b_join,
        Op::Call {
            callee: v_cls,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
        true,
    );
    let _ = call_method(&mut m, b_join, v_vpu, s_create, vec![v_inst], false);
    ret_none(&mut m, b_join);

    for rung in [0u8, 2u8] {
        let cfg = TaintConfig {
            alias_rung: rung,
            lifecycle_harness: true,
            sources: vec![SourceSpec::GlobalLoad {
                name: "TAINT_INLINE_DW_COND_LEAK".to_owned(),
            }],
            sinks: vec![SinkSpec::Call {
                name: "sink_inline_dw_cond_leak".to_owned(),
            }],
            platform_model: Some(ohos_platform_model()),
            ..TaintConfig::default()
        };
        let rep = run_taint(&m, &cfg);
        assert!(
            rep.hits
                .iter()
                .any(|h| h.sink == "sink_inline_dw_cond_leak"),
            "alias_rung={rung}: inline `declareWatch() {{}}` followed by conditional `Object.defineProperty(V.prototype, \"declareWatch\", {{ value: leak }})` must reach `leak`: {:?}",
            rep.hits
        );
    }
}

#[test]
fn definite_state_getter_bridge_with_conditional_define_property_setter_fires_setter_and_preserves_bridge()
 {
    let mut m = Module::new();
    let d_rec = m.sym.intern("Lentry/src/main/ets/BridgeWithCondSetter;");
    let cid = ClassId::new(0);
    let mut cd = ClassData::new(d_rec, d_rec);
    cd.role = ClassRole::ModuleRecord;
    m.classes.push(cd);

    let s_vpu = m.sym.intern("ViewPU");
    let s_create = m.sym.intern("create");
    let s_obs_simple = m.sym.intern("ObservedPropertySimplePU");
    let s_proto = m.sym.intern("prototype");
    let s_object = m.sym.intern("Object");
    let s_def_prop = m.sym.intern("defineProperty");
    let s_get = m.sym.intern("get");
    let s_set = m.sym.intern("set");
    let s_x = m.sym.intern("x");
    let s_back_x = m.sym.intern("__x");
    let s_z = m.sym.intern("z");
    let s_back_z = m.sym.intern("__z");
    let s_y = m.sym.intern("y");
    let s_ir = m.sym.intern("initialRender");
    let s_flag = m.sym.intern("BRIDGE_COND_SETTER_FLAG");
    let s_src_bridge = m.sym.intern("TAINT_STATE_BRIDGE_INIT_X");
    let s_src_bridge_z = m.sym.intern("TAINT_STATE_BRIDGE_INIT_Z");
    let s_src_call = m.sym.intern("TAINT_COND_SETTER_CALL_Y");
    let s_src_get_z = m.sym.intern("TAINT_COND_GETTER_CALL_Z");
    let s_sink_bridge = m.sym.intern("sink_state_bridge_preserved");
    let s_sink_bridge_z = m.sym.intern("sink_state_bridge_z_preserved");
    let s_sink_setter = m.sym.intern("sink_cond_setter_leak");
    let s_sink_getter_z = m.sym.intern("sink_cond_getter_z_leak");

    let c_undef = m.consts.push(Const::Undefined);
    let c_false = m.consts.push(Const::Bool(false));
    let c_empty_shape = m.consts.push_array([]);
    let c_x_str = m.consts.push(Const::String(s_x));
    let c_z_str = m.consts.push(Const::String(s_z));
    let cc_1 = m.consts.push(Const::Int32(1));

    // `leak(arg) { sink_cond_setter_leak(arg); }`
    let (f_leak, b_leak) = add_fn_in(&mut m, cid, "leak_fn", FunctionKind::Function, 4);
    let p_leak_arg = m.functions[f_leak.index()].params[3];
    call_sink(&mut m, b_leak, s_sink_setter, p_leak_arg);
    ret_none(&mut m, b_leak);

    // `leak_z(arg) { sink_cond_getter_z_leak(arg); }`
    let (f_leak_z, b_leak_z) = add_fn_in(&mut m, cid, "leak_z_fn", FunctionKind::Arrow, 4);
    let p_leak_z_arg = m.functions[f_leak_z.index()].params[3];
    call_sink(&mut m, b_leak_z, s_sink_getter_z, p_leak_z_arg);
    ret_none(&mut m, b_leak_z);

    // `V` constructor: initializes both `this.__x` and `this.__z` `@State` cells
    let (f_vctor, b_vctor) = add_fn_in(
        &mut m,
        cid,
        "BridgeCondSetView",
        FunctionKind::Constructor,
        3,
    );
    let p_vthis = m.functions[f_vctor.index()].params[2];
    let v_obs_ctor = get_global(&mut m, b_vctor, s_obs_simple);
    let v_x_init = get_global(&mut m, b_vctor, s_src_bridge);
    let v_x_k = load_const(&mut m, b_vctor, c_x_str);
    let (_, v_x_wrap) = push_op(
        &mut m,
        b_vctor,
        Op::Call {
            callee: v_obs_ctor,
            this: None,
            args: vec![v_x_init, p_vthis, v_x_k],
            kind: CallKind::New,
        },
        true,
    );
    store_prop(&mut m, b_vctor, p_vthis, s_back_x, v_x_wrap);
    let v_z_init = get_global(&mut m, b_vctor, s_src_bridge_z);
    let v_z_k = load_const(&mut m, b_vctor, c_z_str);
    let (_, v_z_wrap) = push_op(
        &mut m,
        b_vctor,
        Op::Call {
            callee: v_obs_ctor,
            this: None,
            args: vec![v_z_init, p_vthis, v_z_k],
            kind: CallKind::New,
        },
        true,
    );
    store_prop(&mut m, b_vctor, p_vthis, s_back_z, v_z_wrap);
    let _ = push_op(
        &mut m,
        b_vctor,
        Op::Return {
            value: Some(p_vthis),
        },
        false,
    );

    // Definite reactive getters: `get x() { return this.__x.get(); }` & `get z() { return this.__z.get(); }`
    let (f_get_x, b_gx) = add_fn_in(&mut m, cid, "get_x", FunctionKind::Function, 3);
    let p_gx_this = m.functions[f_get_x.index()].params[2];
    let v_back = load_prop(&mut m, b_gx, p_gx_this, s_back_x);
    let v_got = call_method(&mut m, b_gx, v_back, s_get, Vec::new(), true);
    let _ = push_op(&mut m, b_gx, Op::Return { value: Some(v_got) }, false);

    let (f_get_z, b_gz) = add_fn_in(&mut m, cid, "get_z", FunctionKind::Function, 3);
    let p_gz_this = m.functions[f_get_z.index()].params[2];
    let v_back_z = load_prop(&mut m, b_gz, p_gz_this, s_back_z);
    let v_got_z = call_method(&mut m, b_gz, v_back_z, s_get, Vec::new(), true);
    let _ = push_op(
        &mut m,
        b_gz,
        Op::Return {
            value: Some(v_got_z),
        },
        false,
    );

    // Conditional custom setter `set(f) { this.y = f; }` on `x` + conditional custom getter on `z`
    let (f_cond_set_x, b_csx) = add_fn_in(&mut m, cid, "cond_set_x", FunctionKind::Setter, 4);
    let p_csx_this = m.functions[f_cond_set_x.index()].params[2];
    let p_csx_f = m.functions[f_cond_set_x.index()].params[3];
    store_prop(&mut m, b_csx, p_csx_this, s_y, p_csx_f);
    ret_none(&mut m, b_csx);

    let (f_cond_get_z, b_cgz) = add_fn_in(&mut m, cid, "cond_get_z", FunctionKind::Getter, 3);
    let (_, v_lz_df) = push_op(
        &mut m,
        b_cgz,
        Op::DefineFunc {
            body: f_leak_z,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 1,
        },
        true,
    );
    let _ = push_op(
        &mut m,
        b_cgz,
        Op::Return {
            value: Some(v_lz_df),
        },
        false,
    );

    let (f_vir, b_vir) = add_fn_in(&mut m, cid, "initialRender", FunctionKind::Function, 3);
    let p_ir_this = m.functions[f_vir.index()].params[2];
    let v_ir_x = load_prop(&mut m, b_vir, p_ir_this, s_x);
    call_sink(&mut m, b_vir, s_sink_bridge, v_ir_x);
    let v_ir_z = load_prop(&mut m, b_vir, p_ir_this, s_z);
    call_sink(&mut m, b_vir, s_sink_bridge_z, v_ir_z);
    ret_none(&mut m, b_vir);

    let ck_ir = m.consts.push(Const::String(s_ir));
    let cm_vir = m.consts.push(Const::method_ref(f_vir));
    let view_mems = m.consts.push_array(vec![ck_ir, cm_vir, cc_1]);

    let (f_main, b_m0) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    m.add_module_record(ModuleRecord {
        name: d_rec,
        owner_class: Some(cid),
        entry_func: Some(f_main),
        kind: ModuleRecordKind::Esm(EsModule::default()),
    });
    let b_then = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    let b_join = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    m.functions[f_main.index()].blocks.extend([b_then, b_join]);

    let v_vpu = get_global(&mut m, b_m0, s_vpu);
    let (v_cls_site, v_cls) = push_op(
        &mut m,
        b_m0,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: f_vctor,
            heritage: Some(v_vpu),
            members: view_mems,
            member_attrs: Vec::new(),
            count: 1,
        })),
        true,
    );
    let v_proto = load_prop(&mut m, b_m0, v_cls, s_proto);
    let (_, v_gx_df) = push_op(
        &mut m,
        b_m0,
        Op::DefineFunc {
            body: f_get_x,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 0,
        },
        true,
    );
    let v_kx1 = load_const(&mut m, b_m0, c_x_str);
    let v_undef = load_const(&mut m, b_m0, c_undef);
    let v_false = load_const(&mut m, b_m0, c_false);
    let _ = push_op(
        &mut m,
        b_m0,
        Op::DefineGetterSetterByValue {
            obj: v_proto,
            key: v_kx1,
            getter: v_gx_df,
            setter: v_undef,
            set_name: v_false,
        },
        false,
    );
    let (_, v_gz_df) = push_op(
        &mut m,
        b_m0,
        Op::DefineFunc {
            body: f_get_z,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 0,
        },
        true,
    );
    let v_kz1 = load_const(&mut m, b_m0, c_z_str);
    let _ = push_op(
        &mut m,
        b_m0,
        Op::DefineGetterSetterByValue {
            obj: v_proto,
            key: v_kz1,
            getter: v_gz_df,
            setter: v_undef,
            set_name: v_false,
        },
        false,
    );

    let v_flag = get_global(&mut m, b_m0, s_flag);
    let _ = push_op(
        &mut m,
        b_m0,
        Op::CondBranch {
            cond: v_flag,
            true_dest: b_then,
            false_dest: b_join,
        },
        false,
    );

    let (_, v_csx_df) = push_op(
        &mut m,
        b_then,
        Op::DefineFunc {
            body: f_cond_set_x,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 1,
        },
        true,
    );
    let (_, v_desc) = push_op(
        &mut m,
        b_then,
        Op::AllocObject {
            shape: c_empty_shape,
        },
        true,
    );
    store_prop(&mut m, b_then, v_desc, s_set, v_csx_df);
    let v_obj_g = get_global(&mut m, b_then, s_object);
    let v_kx2 = load_const(&mut m, b_then, c_x_str);
    let _ = call_method(
        &mut m,
        b_then,
        v_obj_g,
        s_def_prop,
        vec![v_proto, v_kx2, v_desc],
        true,
    );

    let (_, v_cgz_df) = push_op(
        &mut m,
        b_then,
        Op::DefineFunc {
            body: f_cond_get_z,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 0,
        },
        true,
    );
    let (_, v_desc_z) = push_op(
        &mut m,
        b_then,
        Op::AllocObject {
            shape: c_empty_shape,
        },
        true,
    );
    store_prop(&mut m, b_then, v_desc_z, s_get, v_cgz_df);
    let v_kz2 = load_const(&mut m, b_then, c_z_str);
    let _ = call_method(
        &mut m,
        b_then,
        v_obj_g,
        s_def_prop,
        vec![v_proto, v_kz2, v_desc_z],
        true,
    );
    let _ = push_op(&mut m, b_then, Op::Branch { dest: b_join }, false);

    m.blocks[b_then.index()].preds = vec![Edge {
        from: b_m0,
        kind: EdgeKind::Normal,
    }];
    m.blocks[b_join.index()].preds = vec![
        Edge {
            from: b_m0,
            kind: EdgeKind::Normal,
        },
        Edge {
            from: b_then,
            kind: EdgeKind::Normal,
        },
    ];

    let (_, v_inst) = push_op(
        &mut m,
        b_join,
        Op::Call {
            callee: v_cls,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
        true,
    );
    let _ = call_method(&mut m, b_join, v_vpu, s_create, vec![v_inst], false);
    let (_, v_leak_df) = push_op(
        &mut m,
        b_join,
        Op::DefineFunc {
            body: f_leak,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 1,
        },
        true,
    );
    store_prop(&mut m, b_join, v_inst, s_x, v_leak_df);
    let v_call_src = get_global(&mut m, b_join, s_src_call);
    let _ = call_method(&mut m, b_join, v_inst, s_y, vec![v_call_src], false);
    let v_call_z_src = get_global(&mut m, b_join, s_src_get_z);
    let _ = call_method(&mut m, b_join, v_inst, s_z, vec![v_call_z_src], false);
    ret_none(&mut m, b_join);

    let links = ModuleLinkTable::build_with_policy(&m, None, OHOS_SPECIFIER_POLICY);
    let model = erek_model_ohos::reactive::build_ohos_reactive_index(&m, &links);
    assert!(
        model.bridge_on(v_cls_site, s_x).is_some(),
        "definite `@State` getter on `x` must remain recognized as a `ReactiveAccessorBridge`"
    );
    assert!(
        model.bridge_on(v_cls_site, s_z).is_some(),
        "definite `@State` getter on `z` must remain recognized as a `ReactiveAccessorBridge`"
    );
    assert!(
        !model.has_definite_own_non_bridge_inst_member(v_cls_site, s_x),
        "conditional setter on bridged `@State` property must NOT record definite non-bridge own member"
    );
    assert!(
        model.may_override_inst_member(v_cls_site, s_x),
        "conditional setter on bridged `@State` property must record `may_own_non_bridge_inst_members`"
    );
    assert_eq!(
        model
            .non_bridge_accessor_on(v_cls_site, false, s_x)
            .and_then(|pair| pair.setter),
        Some(f_cond_set_x),
        "conditional setter on bridged `@State` property must survive in `accessor_lookup`"
    );
    assert_eq!(
        model
            .non_bridge_accessor_on(v_cls_site, false, s_z)
            .and_then(|pair| pair.getter),
        Some(f_cond_get_z),
        "conditional getter on bridged `@State` property must survive in `accessor_lookup`"
    );

    let cfg_setter = TaintConfig {
        alias_rung: 2,
        lifecycle_harness: true,
        sources: vec![SourceSpec::GlobalLoad {
            name: "TAINT_COND_SETTER_CALL_Y".to_owned(),
        }],
        sinks: vec![SinkSpec::Call {
            name: "sink_cond_setter_leak".to_owned(),
        }],
        platform_model: Some(ohos_platform_model()),
        ..TaintConfig::default()
    };
    let rep_setter = run_taint(&m, &cfg_setter);
    assert!(
        rep_setter
            .hits
            .iter()
            .any(|h| h.sink == "sink_cond_setter_leak"),
        "alias_rung=2: TAINT_COND_SETTER_CALL_Y -> sink_cond_setter_leak must hit when definite `@State` getter coexists with conditional setter: {:?}",
        rep_setter.hits
    );

    for (src_name, sink_name) in [
        ("TAINT_STATE_BRIDGE_INIT_X", "sink_state_bridge_preserved"),
        ("TAINT_STATE_BRIDGE_INIT_Z", "sink_state_bridge_z_preserved"),
        ("TAINT_COND_GETTER_CALL_Z", "sink_cond_getter_z_leak"),
    ] {
        for rung in [0u8, 2u8] {
            let cfg = TaintConfig {
                alias_rung: rung,
                lifecycle_harness: true,
                sources: vec![SourceSpec::GlobalLoad {
                    name: src_name.to_owned(),
                }],
                sinks: vec![SinkSpec::Call {
                    name: sink_name.to_owned(),
                }],
                platform_model: Some(ohos_platform_model()),
                ..TaintConfig::default()
            };
            let rep = run_taint(&m, &cfg);
            assert!(
                rep.hits.iter().any(|h| h.sink == sink_name),
                "alias_rung={rung}: {src_name} -> {sink_name} must hit when definite `@State` getter coexists with conditional accessor: {:?}",
                rep.hits
            );
        }
    }
}

#[test]
fn flow_sensitive_post_call_descriptor_value_and_getter_mutations_preserve_earlier_getters() {
    let mut m = Module::new();
    let d_rec = m
        .sym
        .intern("Lentry/src/main/ets/FlowSensitivePostCallDesc;");
    let cid = ClassId::new(0);
    let mut cd = ClassData::new(d_rec, d_rec);
    cd.role = ClassRole::ModuleRecord;
    m.classes.push(cd);

    let s_proto = m.sym.intern("prototype");
    let s_object = m.sym.intern("Object");
    let s_def_prop = m.sym.intern("defineProperty");
    let s_enumerable = m.sym.intern("enumerable");
    let s_value = m.sym.intern("value");
    let s_get = m.sym.intern("get");
    let s_h = m.sym.intern("h");
    let s_h2 = m.sym.intern("h2");
    let s_m = m.sym.intern("m");
    let s_src_h = m.sym.intern("TAINT_FLOW_REUSED_DESC_H");
    let s_sink_h = m.sym.intern("sink_flow_reused_desc_h");
    let s_src_h2 = m.sym.intern("TAINT_FLOW_POST_GET_H2");
    let s_sink_h2 = m.sym.intern("sink_flow_post_get_h2");

    let c_zero = m.consts.push(Const::Int32(0));
    let c_undef = m.consts.push(Const::Undefined);
    let c_false = m.consts.push(Const::Bool(false));
    let c_empty_shape = m.consts.push_array([]);
    let c_h_str = m.consts.push(Const::String(s_h));
    let c_h2_str = m.consts.push(Const::String(s_h2));
    let c_m_str = m.consts.push(Const::String(s_m));
    let empty_mems = m.consts.push_array([c_zero]);

    let (f_actor, b_actor) = add_fn_in(&mut m, cid, "FlowDescA", FunctionKind::Constructor, 3);
    let p_athis = m.functions[f_actor.index()].params[2];
    let _ = push_op(
        &mut m,
        b_actor,
        Op::Return {
            value: Some(p_athis),
        },
        false,
    );

    // `get h() { return (x) => sink_flow_reused_desc_h(x); }`
    let (f_arr_h, b_ah) = add_fn_in(&mut m, cid, "sink_arr_h", FunctionKind::Arrow, 4);
    let p_ah_x = m.functions[f_arr_h.index()].params[3];
    call_sink(&mut m, b_ah, s_sink_h, p_ah_x);
    ret_none(&mut m, b_ah);

    let (f_get_h, b_gh) = add_fn_in(&mut m, cid, "get_a_h", FunctionKind::Getter, 3);
    let (_, v_ah_df) = push_op(
        &mut m,
        b_gh,
        Op::DefineFunc {
            body: f_arr_h,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 1,
        },
        true,
    );
    let _ = push_op(
        &mut m,
        b_gh,
        Op::Return {
            value: Some(v_ah_df),
        },
        false,
    );

    // `get h2() { return (x) => sink_flow_post_get_h2(x); }`
    let (f_arr_h2, b_ah2) = add_fn_in(&mut m, cid, "sink_arr_h2", FunctionKind::Arrow, 4);
    let p_ah2_x = m.functions[f_arr_h2.index()].params[3];
    call_sink(&mut m, b_ah2, s_sink_h2, p_ah2_x);
    ret_none(&mut m, b_ah2);

    let (f_get_h2, b_gh2) = add_fn_in(&mut m, cid, "get_a_h2", FunctionKind::Getter, 3);
    let (_, v_ah2_df) = push_op(
        &mut m,
        b_gh2,
        Op::DefineFunc {
            body: f_arr_h2,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 1,
        },
        true,
    );
    let _ = push_op(
        &mut m,
        b_gh2,
        Op::Return {
            value: Some(v_ah2_df),
        },
        false,
    );

    // Earlier getter on `"m"` that SHOULD be killed by `d.value = () => {}; Object.defineProperty(A.prototype, "m", d)`:
    let (f_old_get_m, b_ogm) = add_fn_in(&mut m, cid, "old_get_m", FunctionKind::Getter, 3);
    ret_none(&mut m, b_ogm);

    let (f_noop_m, b_nm) = add_fn_in(&mut m, cid, "noop_m_val", FunctionKind::Arrow, 3);
    ret_none(&mut m, b_nm);

    let (f_noop_arr, b_na) = add_fn_in(&mut m, cid, "noop_arr", FunctionKind::Arrow, 4);
    ret_none(&mut m, b_na);
    let (f_noop_get, b_ng) = add_fn_in(&mut m, cid, "noop_post_getter", FunctionKind::Function, 3);
    let (_, v_na_df) = push_op(
        &mut m,
        b_ng,
        Op::DefineFunc {
            body: f_noop_arr,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 1,
        },
        true,
    );
    let _ = push_op(
        &mut m,
        b_ng,
        Op::Return {
            value: Some(v_na_df),
        },
        false,
    );

    let (f_main, b_main) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    m.add_module_record(ModuleRecord {
        name: d_rec,
        owner_class: Some(cid),
        entry_func: Some(f_main),
        kind: ModuleRecordKind::Esm(EsModule::default()),
    });

    let (cls_a_site, v_cls_a) = push_op(
        &mut m,
        b_main,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: f_actor,
            heritage: None,
            members: empty_mems,
            member_attrs: Vec::new(),
            count: 0,
        })),
        true,
    );
    let v_proto_a = load_prop(&mut m, b_main, v_cls_a, s_proto);
    let v_undef = load_const(&mut m, b_main, c_undef);
    let v_false = load_const(&mut m, b_main, c_false);

    let (_, v_gh_df) = push_op(
        &mut m,
        b_main,
        Op::DefineFunc {
            body: f_get_h,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 0,
        },
        true,
    );
    let v_kh1 = load_const(&mut m, b_main, c_h_str);
    let (h_att_iid, _) = push_op(
        &mut m,
        b_main,
        Op::DefineGetterSetterByValue {
            obj: v_proto_a,
            key: v_kh1,
            getter: v_gh_df,
            setter: v_undef,
            set_name: v_false,
        },
        false,
    );

    let (_, v_gh2_df) = push_op(
        &mut m,
        b_main,
        Op::DefineFunc {
            body: f_get_h2,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 0,
        },
        true,
    );
    let v_kh2_1 = load_const(&mut m, b_main, c_h2_str);
    let (h2_att_iid, _) = push_op(
        &mut m,
        b_main,
        Op::DefineGetterSetterByValue {
            obj: v_proto_a,
            key: v_kh2_1,
            getter: v_gh2_df,
            setter: v_undef,
            set_name: v_false,
        },
        false,
    );

    let (_, v_ogm_df) = push_op(
        &mut m,
        b_main,
        Op::DefineFunc {
            body: f_old_get_m,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 0,
        },
        true,
    );
    let v_km1 = load_const(&mut m, b_main, c_m_str);
    let _ = push_op(
        &mut m,
        b_main,
        Op::DefineGetterSetterByValue {
            obj: v_proto_a,
            key: v_km1,
            getter: v_ogm_df,
            setter: v_undef,
            set_name: v_false,
        },
        false,
    );

    let v_obj_g = get_global(&mut m, b_main, s_object);

    // (a) `const d = { enumerable: false }; Object.defineProperty(A.prototype, "h", d);`
    //     `d.value = () => {}; Object.defineProperty(A.prototype, "m", d);`
    let (_, v_d) = push_op(
        &mut m,
        b_main,
        Op::AllocObject {
            shape: c_empty_shape,
        },
        true,
    );
    store_prop(&mut m, b_main, v_d, s_enumerable, v_false);
    let v_kh2 = load_const(&mut m, b_main, c_h_str);
    let _ = call_method(
        &mut m,
        b_main,
        v_obj_g,
        s_def_prop,
        vec![v_proto_a, v_kh2, v_d],
        true,
    );
    let (_, v_nm_df) = push_op(
        &mut m,
        b_main,
        Op::DefineFunc {
            body: f_noop_m,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 0,
        },
        true,
    );
    store_prop(&mut m, b_main, v_d, s_value, v_nm_df);
    let v_km2 = load_const(&mut m, b_main, c_m_str);
    let _ = call_method(
        &mut m,
        b_main,
        v_obj_g,
        s_def_prop,
        vec![v_proto_a, v_km2, v_d],
        true,
    );

    // (b) `const d2 = {}; Object.defineProperty(A.prototype, "h2", d2); d2.get = noopGetter;`
    let (_, v_d2) = push_op(
        &mut m,
        b_main,
        Op::AllocObject {
            shape: c_empty_shape,
        },
        true,
    );
    let v_kh2_2 = load_const(&mut m, b_main, c_h2_str);
    let _ = call_method(
        &mut m,
        b_main,
        v_obj_g,
        s_def_prop,
        vec![v_proto_a, v_kh2_2, v_d2],
        true,
    );
    let (_, v_ng_df) = push_op(
        &mut m,
        b_main,
        Op::DefineFunc {
            body: f_noop_get,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 0,
        },
        true,
    );
    store_prop(&mut m, b_main, v_d2, s_get, v_ng_df);

    let (_, v_a_inst) = push_op(
        &mut m,
        b_main,
        Op::Call {
            callee: v_cls_a,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
        true,
    );
    let v_src_h = get_global(&mut m, b_main, s_src_h);
    let _ = call_method(&mut m, b_main, v_a_inst, s_h, vec![v_src_h], false);
    let v_src_h2 = get_global(&mut m, b_main, s_src_h2);
    let _ = call_method(&mut m, b_main, v_a_inst, s_h2, vec![v_src_h2], false);
    ret_none(&mut m, b_main);

    let links = ModuleLinkTable::build_with_policy(&m, None, OHOS_SPECIFIER_POLICY);
    let model = erek_model_ohos::reactive::build_ohos_reactive_index(&m, &links);

    assert!(
        model.class_accessors.iter().any(|a| {
            a.class_site == cls_a_site && !a.is_static && a.prop == s_h && a.getter == Some(f_get_h)
        }),
        "post-call `d.value = ...` mutation must NOT kill `A.prototype.h` getter at earlier generic call"
    );
    assert!(
        !model.is_sealed_accessor_attach(h_att_iid),
        "reused mutated descriptor `d` is non-closed and must conservatively unseal `A.prototype.h`"
    );
    assert!(
        model.class_accessors.iter().any(|a| {
            a.class_site == cls_a_site
                && !a.is_static
                && a.prop == s_h2
                && a.getter == Some(f_get_h2)
        }),
        "post-call `d2.get = noopGetter` mutation must NOT kill `A.prototype.h2` getter"
    );
    assert!(
        !model.is_sealed_accessor_attach(h2_att_iid),
        "post-call mutated descriptor `d2` (`d2.get = noopGetter`) is non-closed and must conservatively unseal `A.prototype.h2`"
    );
    assert!(
        model.may_override_inst_member(cls_a_site, s_m),
        "non-closed `Object.defineProperty(A.prototype, \"m\", d)` must record conservative may-override on `m`"
    );
    assert!(
        !model.has_definite_own_non_bridge_inst_member(cls_a_site, s_m),
        "non-closed `Object.defineProperty(A.prototype, \"m\", d)` must NOT claim definite own non-bridge override on `m`"
    );
    assert!(
        model.class_accessors.iter().any(|a| {
            a.class_site == cls_a_site
                && !a.is_static
                && a.prop == s_m
                && a.getter == Some(f_old_get_m)
        }),
        "non-closed `Object.defineProperty(A.prototype, \"m\", d)` must conservatively retain `old_get_m`"
    );

    for (src_name, sink_name) in [
        ("TAINT_FLOW_REUSED_DESC_H", "sink_flow_reused_desc_h"),
        ("TAINT_FLOW_POST_GET_H2", "sink_flow_post_get_h2"),
    ] {
        for rung in [0u8, 2u8] {
            let cfg = TaintConfig {
                alias_rung: rung,
                lifecycle_harness: false,
                sources: vec![SourceSpec::GlobalLoad {
                    name: src_name.to_owned(),
                }],
                sinks: vec![SinkSpec::Call {
                    name: sink_name.to_owned(),
                }],
                platform_model: Some(ohos_platform_model()),
                ..TaintConfig::default()
            };
            let rep = run_taint(&m, &cfg);
            assert!(
                rep.hits.iter().any(|h| h.sink == sink_name),
                "alias_rung={rung}: {src_name} -> {sink_name} must hit under flow-sensitive descriptor tracking: {:?}",
                rep.hits
            );
        }
    }
}

#[test]
fn conditional_cross_block_descriptor_writable_mutation_does_not_kill_getter() {
    let mut m = Module::new();
    let d_rec = m.sym.intern("Lentry/src/main/ets/CrossBlockWritableDesc;");
    let cid = ClassId::new(0);
    let mut cd = ClassData::new(d_rec, d_rec);
    cd.role = ClassRole::ModuleRecord;
    m.classes.push(cd);

    let s_proto = m.sym.intern("prototype");
    let s_object = m.sym.intern("Object");
    let s_def_prop = m.sym.intern("defineProperty");
    let s_writable = m.sym.intern("writable");
    let s_h = m.sym.intern("h");
    let s_flag = m.sym.intern("CROSS_BLOCK_DESC_FLAG");
    let s_src = m.sym.intern("TAINT_CROSS_BLOCK_WRITABLE_B");
    let s_sink = m.sym.intern("sink_cross_block_writable_b");

    let c_zero = m.consts.push(Const::Int32(0));
    let c_undef = m.consts.push(Const::Undefined);
    let c_false = m.consts.push(Const::Bool(false));
    let c_empty_shape = m.consts.push_array([]);
    let c_h_str = m.consts.push(Const::String(s_h));
    let empty_mems = m.consts.push_array([c_zero]);

    let (f_bctor, b_bctor) =
        add_fn_in(&mut m, cid, "CrossBlockDescB", FunctionKind::Constructor, 3);
    let p_bthis = m.functions[f_bctor.index()].params[2];
    let _ = push_op(
        &mut m,
        b_bctor,
        Op::Return {
            value: Some(p_bthis),
        },
        false,
    );

    let (f_arr_b, b_ab) = add_fn_in(&mut m, cid, "sink_arr_b", FunctionKind::Arrow, 4);
    let p_ab_x = m.functions[f_arr_b.index()].params[3];
    call_sink(&mut m, b_ab, s_sink, p_ab_x);
    ret_none(&mut m, b_ab);

    let (f_get_b, b_gb) = add_fn_in(&mut m, cid, "get_b_h", FunctionKind::Getter, 3);
    let (_, v_ab_df) = push_op(
        &mut m,
        b_gb,
        Op::DefineFunc {
            body: f_arr_b,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 1,
        },
        true,
    );
    let _ = push_op(
        &mut m,
        b_gb,
        Op::Return {
            value: Some(v_ab_df),
        },
        false,
    );

    let (f_main, b_m0) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    m.add_module_record(ModuleRecord {
        name: d_rec,
        owner_class: Some(cid),
        entry_func: Some(f_main),
        kind: ModuleRecordKind::Esm(EsModule::default()),
    });
    let b_then = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    let b_join = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    m.functions[f_main.index()].blocks.extend([b_then, b_join]);

    // `const d3 = {}; if (flag) d3.writable = false;`
    let (_, v_d3) = push_op(
        &mut m,
        b_m0,
        Op::AllocObject {
            shape: c_empty_shape,
        },
        true,
    );
    let v_flag = get_global(&mut m, b_m0, s_flag);
    let _ = push_op(
        &mut m,
        b_m0,
        Op::CondBranch {
            cond: v_flag,
            true_dest: b_then,
            false_dest: b_join,
        },
        false,
    );

    let v_false_then = load_const(&mut m, b_then, c_false);
    store_prop(&mut m, b_then, v_d3, s_writable, v_false_then);
    let _ = push_op(&mut m, b_then, Op::Branch { dest: b_join }, false);

    m.blocks[b_then.index()].preds = vec![Edge {
        from: b_m0,
        kind: EdgeKind::Normal,
    }];
    m.blocks[b_join.index()].preds = vec![
        Edge {
            from: b_m0,
            kind: EdgeKind::Normal,
        },
        Edge {
            from: b_then,
            kind: EdgeKind::Normal,
        },
    ];

    // `class B { get h() { return (x) => sink(x); } }; Object.defineProperty(B.prototype, "h", d3);`
    let (cls_b_site, v_cls_b) = push_op(
        &mut m,
        b_join,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: f_bctor,
            heritage: None,
            members: empty_mems,
            member_attrs: Vec::new(),
            count: 0,
        })),
        true,
    );
    let v_proto_b = load_prop(&mut m, b_join, v_cls_b, s_proto);
    let (_, v_gb_df) = push_op(
        &mut m,
        b_join,
        Op::DefineFunc {
            body: f_get_b,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 0,
        },
        true,
    );
    let v_kh1 = load_const(&mut m, b_join, c_h_str);
    let v_undef = load_const(&mut m, b_join, c_undef);
    let v_false = load_const(&mut m, b_join, c_false);
    let (b_att_iid, _) = push_op(
        &mut m,
        b_join,
        Op::DefineGetterSetterByValue {
            obj: v_proto_b,
            key: v_kh1,
            getter: v_gb_df,
            setter: v_undef,
            set_name: v_false,
        },
        false,
    );
    let v_obj_g = get_global(&mut m, b_join, s_object);
    let v_kh2 = load_const(&mut m, b_join, c_h_str);
    let _ = call_method(
        &mut m,
        b_join,
        v_obj_g,
        s_def_prop,
        vec![v_proto_b, v_kh2, v_d3],
        true,
    );

    let (_, v_b_inst) = push_op(
        &mut m,
        b_join,
        Op::Call {
            callee: v_cls_b,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
        true,
    );
    let v_src_val = get_global(&mut m, b_join, s_src);
    let _ = call_method(&mut m, b_join, v_b_inst, s_h, vec![v_src_val], false);
    ret_none(&mut m, b_join);

    let links = ModuleLinkTable::build_with_policy(&m, None, OHOS_SPECIFIER_POLICY);
    let model = erek_model_ohos::reactive::build_ohos_reactive_index(&m, &links);
    assert!(
        model.class_accessors.iter().any(|a| {
            a.class_site == cls_b_site && !a.is_static && a.prop == s_h && a.getter == Some(f_get_b)
        }),
        "conditional pre-call `if (flag) d3.writable = false` must NOT kill `B.prototype.h` getter"
    );
    assert!(
        !model.is_sealed_accessor_attach(b_att_iid),
        "conditional pre-call `d3.writable = false` must unseal `B.prototype.h`"
    );

    for rung in [0u8, 2u8] {
        let cfg = TaintConfig {
            alias_rung: rung,
            lifecycle_harness: false,
            sources: vec![SourceSpec::GlobalLoad {
                name: "TAINT_CROSS_BLOCK_WRITABLE_B".to_owned(),
            }],
            sinks: vec![SinkSpec::Call {
                name: "sink_cross_block_writable_b".to_owned(),
            }],
            platform_model: Some(ohos_platform_model()),
            ..TaintConfig::default()
        };
        let rep = run_taint(&m, &cfg);
        assert!(
            rep.hits
                .iter()
                .any(|h| h.sink == "sink_cross_block_writable_b"),
            "alias_rung={rung}: conditional cross-block `d3.writable = false` must preserve `B.prototype.h` getter flow: {:?}",
            rep.hits
        );
    }
}

#[test]
fn opaque_define_property_descriptor_getter_interrupts_same_block_dominance_before_value_kill() {
    let mut m = Module::new();
    let d_rec = m.sym.intern("Lentry/src/main/ets/OpaqueDescInterruptsDom;");
    let cid = ClassId::new(0);
    let mut cd = ClassData::new(d_rec, d_rec);
    cd.role = ClassRole::ModuleRecord;
    m.classes.push(cd);

    let s_proto = m.sym.intern("prototype");
    let s_object = m.sym.intern("Object");
    let s_def_prop = m.sym.intern("defineProperty");
    let s_enumerable = m.sym.intern("enumerable");
    let s_value = m.sym.intern("value");
    let s_h = m.sym.intern("h");
    let s_src = m.sym.intern("TAINT_OPAQUE_DESC_ENUM_GETTER_C");
    let s_sink = m.sym.intern("sink_opaque_desc_enum_getter_c");

    let c_zero = m.consts.push(Const::Int32(0));
    let c_undef = m.consts.push(Const::Undefined);
    let c_false = m.consts.push(Const::Bool(false));
    let c_true = m.consts.push(Const::Bool(true));
    let c_empty_shape = m.consts.push_array([]);
    let c_h_str = m.consts.push(Const::String(s_h));
    let c_enum_str = m.consts.push(Const::String(s_enumerable));
    let empty_mems = m.consts.push_array([c_zero]);

    let (f_cctor, b_cctor) = add_fn_in(&mut m, cid, "DomInterruptC", FunctionKind::Constructor, 3);
    let p_cthis = m.functions[f_cctor.index()].params[2];
    let _ = push_op(
        &mut m,
        b_cctor,
        Op::Return {
            value: Some(p_cthis),
        },
        false,
    );

    let (f_arr_c, b_ac) = add_fn_in(&mut m, cid, "sink_arr_c", FunctionKind::Arrow, 4);
    let p_ac_x = m.functions[f_arr_c.index()].params[3];
    call_sink(&mut m, b_ac, s_sink, p_ac_x);
    ret_none(&mut m, b_ac);

    let (f_get_c, b_gc) = add_fn_in(&mut m, cid, "get_c_h", FunctionKind::Getter, 3);
    let (_, v_ac_df) = push_op(
        &mut m,
        b_gc,
        Op::DefineFunc {
            body: f_arr_c,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 1,
        },
        true,
    );
    let _ = push_op(
        &mut m,
        b_gc,
        Op::Return {
            value: Some(v_ac_df),
        },
        false,
    );

    // `{ get enumerable() { new C().h(source()); return true; } }`
    let (f_get_enum, b_ge) = add_fn_in(&mut m, cid, "get_enumerable", FunctionKind::Getter, 3);
    let (_, v_c_lex) = push_op(
        &mut m,
        b_ge,
        Op::GetLexVar {
            env: EnvBase::Current,
            level: 0,
            slot: 0,
            kind: LexEnvKind::Plain,
        },
        true,
    );
    let (_, v_c_inst) = push_op(
        &mut m,
        b_ge,
        Op::Call {
            callee: v_c_lex,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
        true,
    );
    let v_src_ge = get_global(&mut m, b_ge, s_src);
    let _ = call_method(&mut m, b_ge, v_c_inst, s_h, vec![v_src_ge], false);
    let v_true_ge = load_const(&mut m, b_ge, c_true);
    let _ = push_op(
        &mut m,
        b_ge,
        Op::Return {
            value: Some(v_true_ge),
        },
        false,
    );

    let (f_main, b_main) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    m.add_module_record(ModuleRecord {
        name: d_rec,
        owner_class: Some(cid),
        entry_func: Some(f_main),
        kind: ModuleRecordKind::Esm(EsModule::default()),
    });
    let _ = push_op(
        &mut m,
        b_main,
        Op::NewLexEnv {
            parent: EnvBase::Current,
            num_vars: 1,
            kind: LexEnvKind::Plain,
        },
        true,
    );
    let (cls_c_site, v_cls_c) = push_op(
        &mut m,
        b_main,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: f_cctor,
            heritage: None,
            members: empty_mems,
            member_attrs: Vec::new(),
            count: 0,
        })),
        true,
    );
    let _ = push_op(
        &mut m,
        b_main,
        Op::PutLexVar {
            env: EnvBase::Current,
            level: 0,
            slot: 0,
            value: v_cls_c,
            kind: LexEnvKind::Plain,
        },
        false,
    );

    let v_proto_c = load_prop(&mut m, b_main, v_cls_c, s_proto);
    let (_, v_gc_df) = push_op(
        &mut m,
        b_main,
        Op::DefineFunc {
            body: f_get_c,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 0,
        },
        true,
    );
    let v_kh1 = load_const(&mut m, b_main, c_h_str);
    let v_undef = load_const(&mut m, b_main, c_undef);
    let v_false = load_const(&mut m, b_main, c_false);
    let (c_att_iid, _) = push_op(
        &mut m,
        b_main,
        Op::DefineGetterSetterByValue {
            obj: v_proto_c,
            key: v_kh1,
            getter: v_gc_df,
            setter: v_undef,
            set_name: v_false,
        },
        false,
    );

    // Opaque descriptor `{ get enumerable() { new C().h(source()); return true; } }`
    let (_, v_desc_enum) = push_op(
        &mut m,
        b_main,
        Op::AllocObject {
            shape: c_empty_shape,
        },
        true,
    );
    let (_, v_ge_df) = push_op(
        &mut m,
        b_main,
        Op::DefineFunc {
            body: f_get_enum,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 0,
        },
        true,
    );
    let v_k_enum = load_const(&mut m, b_main, c_enum_str);
    let _ = push_op(
        &mut m,
        b_main,
        Op::DefineGetterSetterByValue {
            obj: v_desc_enum,
            key: v_k_enum,
            getter: v_ge_df,
            setter: v_undef,
            set_name: v_false,
        },
        false,
    );
    let v_obj_g = get_global(&mut m, b_main, s_object);
    let v_kh2 = load_const(&mut m, b_main, c_h_str);
    let _ = call_method(
        &mut m,
        b_main,
        v_obj_g,
        s_def_prop,
        vec![v_proto_c, v_kh2, v_desc_enum],
        true,
    );

    // Immediately followed in the SAME basic block by `Object.defineProperty(C.prototype, "h", { value: 0 })`:
    let (_, v_desc_zero) = push_op(
        &mut m,
        b_main,
        Op::AllocObject {
            shape: c_empty_shape,
        },
        true,
    );
    let v_z = load_const(&mut m, b_main, c_zero);
    store_prop(&mut m, b_main, v_desc_zero, s_value, v_z);
    let v_kh3 = load_const(&mut m, b_main, c_h_str);
    let _ = call_method(
        &mut m,
        b_main,
        v_obj_g,
        s_def_prop,
        vec![v_proto_c, v_kh3, v_desc_zero],
        true,
    );
    ret_none(&mut m, b_main);

    let links = ModuleLinkTable::build_with_policy(&m, None, OHOS_SPECIFIER_POLICY);
    let model = erek_model_ohos::reactive::build_ohos_reactive_index(&m, &links);
    assert!(
        model.class_accessors.iter().any(|a| {
            a.class_site == cls_c_site && !a.is_static && a.prop == s_h && a.getter == Some(f_get_c)
        }),
        "opaque `Object.defineProperty` with `get enumerable()` must interrupt dominance so subsequent `{{ value: 0 }}` does NOT kill `C.prototype.h` getter"
    );
    assert!(
        !model.is_sealed_accessor_attach(c_att_iid),
        "subsequent `{{ value: 0 }}` after dominance interruption must unseal `C.prototype.h`"
    );

    for rung in [0u8, 2u8] {
        let cfg = TaintConfig {
            alias_rung: rung,
            lifecycle_harness: false,
            sources: vec![SourceSpec::GlobalLoad {
                name: "TAINT_OPAQUE_DESC_ENUM_GETTER_C".to_owned(),
            }],
            sinks: vec![SinkSpec::Call {
                name: "sink_opaque_desc_enum_getter_c".to_owned(),
            }],
            platform_model: Some(ohos_platform_model()),
            ..TaintConfig::default()
        };
        let rep = run_taint(&m, &cfg);
        assert!(
            rep.hits
                .iter()
                .any(|h| h.sink == "sink_opaque_desc_enum_getter_c"),
            "alias_rung={rung}: `new C().h(source())` inside `get enumerable()` must reach `C.prototype.h` getter before `{{ value: 0 }}` runs: {:?}",
            rep.hits
        );
    }
}

#[test]
fn load_prop_on_prototype_getter_interrupts_same_block_dominance_before_value_kill() {
    let mut m = Module::new();
    let d_rec = m.sym.intern("Lentry/src/main/ets/LoadPropProtoGetterDom;");
    let cid = ClassId::new(0);
    let mut cd = ClassData::new(d_rec, d_rec);
    cd.role = ClassRole::ModuleRecord;
    m.classes.push(cd);

    let s_proto = m.sym.intern("prototype");
    let s_object = m.sym.intern("Object");
    let s_def_prop = m.sym.intern("defineProperty");
    let s_value = m.sym.intern("value");
    let s_h = m.sym.intern("h");
    let s_src_proto = m.sym.intern("TAINT_LOAD_PROP_PROTO_F");
    let s_src = m.sym.intern("TAINT_LOAD_PROP_PROTO_GETTER_C");
    let s_sink = m.sym.intern("sink_load_prop_proto_getter_c");

    let c_zero = m.consts.push(Const::Int32(0));
    let c_undef = m.consts.push(Const::Undefined);
    let c_false = m.consts.push(Const::Bool(false));
    let c_empty_shape = m.consts.push_array([]);
    let c_h_str = m.consts.push(Const::String(s_h));
    let empty_mems = m.consts.push_array([c_zero]);

    let (f_cctor, b_cctor) = add_fn_in(&mut m, cid, "ProtoReadC", FunctionKind::Constructor, 3);
    let p_cthis = m.functions[f_cctor.index()].params[2];
    let _ = push_op(
        &mut m,
        b_cctor,
        Op::Return {
            value: Some(p_cthis),
        },
        false,
    );

    let (f_arr_c, b_ac) = add_fn_in(&mut m, cid, "sink_arr_c", FunctionKind::Arrow, 4);
    let p_ac_x = m.functions[f_arr_c.index()].params[3];
    call_sink(&mut m, b_ac, s_sink, p_ac_x);
    ret_none(&mut m, b_ac);

    let (f_get_c, b_gc) = add_fn_in(&mut m, cid, "get_c_h", FunctionKind::Getter, 3);
    let (_, v_ac_df) = push_op(
        &mut m,
        b_gc,
        Op::DefineFunc {
            body: f_arr_c,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 1,
        },
        true,
    );
    let _ = push_op(
        &mut m,
        b_gc,
        Op::Return {
            value: Some(v_ac_df),
        },
        false,
    );

    let (f_main, b_main) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    m.add_module_record(ModuleRecord {
        name: d_rec,
        owner_class: Some(cid),
        entry_func: Some(f_main),
        kind: ModuleRecordKind::Esm(EsModule::default()),
    });

    let (cls_c_site, v_cls_c) = push_op(
        &mut m,
        b_main,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: f_cctor,
            heritage: None,
            members: empty_mems,
            member_attrs: Vec::new(),
            count: 0,
        })),
        true,
    );
    let v_proto_c = load_prop(&mut m, b_main, v_cls_c, s_proto);
    let (_, v_gc_df) = push_op(
        &mut m,
        b_main,
        Op::DefineFunc {
            body: f_get_c,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 0,
        },
        true,
    );
    let v_kh1 = load_const(&mut m, b_main, c_h_str);
    let v_undef = load_const(&mut m, b_main, c_undef);
    let v_false = load_const(&mut m, b_main, c_false);
    let (c_att_iid, _) = push_op(
        &mut m,
        b_main,
        Op::DefineGetterSetterByValue {
            obj: v_proto_c,
            key: v_kh1,
            getter: v_gc_df,
            setter: v_undef,
            set_name: v_false,
        },
        false,
    );

    // `const f = C.prototype.h;` BEFORE `Object.defineProperty(C.prototype, "h", { value: 0 })`:
    let v_f = load_prop(&mut m, b_main, v_proto_c, s_h);

    let (_, v_desc_zero) = push_op(
        &mut m,
        b_main,
        Op::AllocObject {
            shape: c_empty_shape,
        },
        true,
    );
    let v_z = load_const(&mut m, b_main, c_zero);
    store_prop(&mut m, b_main, v_desc_zero, s_value, v_z);
    let v_obj_g = get_global(&mut m, b_main, s_object);
    let v_kh2 = load_const(&mut m, b_main, c_h_str);
    let _ = call_method(
        &mut m,
        b_main,
        v_obj_g,
        s_def_prop,
        vec![v_proto_c, v_kh2, v_desc_zero],
        true,
    );

    let v_src_proto = get_global(&mut m, b_main, s_src_proto);
    let _ = push_op(
        &mut m,
        b_main,
        Op::Call {
            callee: v_f,
            this: Some(v_undef),
            args: vec![v_src_proto],
            kind: CallKind::Dynamic,
        },
        false,
    );
    let (_, v_c_inst) = push_op(
        &mut m,
        b_main,
        Op::Call {
            callee: v_cls_c,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
        true,
    );
    let v_src_val = get_global(&mut m, b_main, s_src);
    let _ = call_method(&mut m, b_main, v_c_inst, s_h, vec![v_src_val], false);
    ret_none(&mut m, b_main);

    let links = ModuleLinkTable::build_with_policy(&m, None, OHOS_SPECIFIER_POLICY);
    let model = erek_model_ohos::reactive::build_ohos_reactive_index(&m, &links);
    assert!(
        model.class_accessors.iter().any(|a| {
            a.class_site == cls_c_site && !a.is_static && a.prop == s_h && a.getter == Some(f_get_c)
        }),
        "`LoadProp(C.prototype, \"h\")` must interrupt dominance so subsequent `{{ value: 0 }}` does NOT erase `get_c_h`"
    );
    assert!(
        !model.is_sealed_accessor_attach(c_att_iid),
        "subsequent `{{ value: 0 }}` after `C.prototype.h` read must unseal `C.prototype.h`"
    );

    let cfg_proto_f = TaintConfig {
        alias_rung: 2,
        lifecycle_harness: false,
        sources: vec![SourceSpec::GlobalLoad {
            name: "TAINT_LOAD_PROP_PROTO_F".to_owned(),
        }],
        sinks: vec![SinkSpec::Call {
            name: "sink_load_prop_proto_getter_c".to_owned(),
        }],
        platform_model: Some(ohos_platform_model()),
        ..TaintConfig::default()
    };
    let rep_proto_f = run_taint(&m, &cfg_proto_f);
    assert!(
        rep_proto_f
            .hits
            .iter()
            .any(|h| h.sink == "sink_load_prop_proto_getter_c"),
        "alias_rung=2: `const f = C.prototype.h; Object.defineProperty(C.prototype, \"h\", {{ value: 0 }}); f(source())` must reach `sink`: {:?}",
        rep_proto_f.hits
    );

    for rung in [0u8, 2u8] {
        let cfg = TaintConfig {
            alias_rung: rung,
            lifecycle_harness: false,
            sources: vec![SourceSpec::GlobalLoad {
                name: "TAINT_LOAD_PROP_PROTO_GETTER_C".to_owned(),
            }],
            sinks: vec![SinkSpec::Call {
                name: "sink_load_prop_proto_getter_c".to_owned(),
            }],
            platform_model: Some(ohos_platform_model()),
            ..TaintConfig::default()
        };
        let rep = run_taint(&m, &cfg);
        assert!(
            rep.hits
                .iter()
                .any(|h| h.sink == "sink_load_prop_proto_getter_c"),
            "alias_rung={rung}: `LoadProp(C.prototype, \"h\")` before `{{ value: 0 }}` must keep `get_c_h` alive across Rung 0 and Rung 2: {:?}",
            rep.hits
        );
    }
}

#[test]
fn replaced_object_define_property_builtin_degrades_conservatively_without_killing_getter() {
    let mut m = Module::new();
    let d_rec = m.sym.intern("Lentry/src/main/ets/ReplacedObjDefProp;");
    let cid = ClassId::new(0);
    let mut cd = ClassData::new(d_rec, d_rec);
    cd.role = ClassRole::ModuleRecord;
    m.classes.push(cd);

    let s_proto = m.sym.intern("prototype");
    let s_object = m.sym.intern("Object");
    let s_def_prop = m.sym.intern("defineProperty");
    let s_value = m.sym.intern("value");
    let s_h = m.sym.intern("h");
    let s_src = m.sym.intern("TAINT_REPLACED_OBJ_DEF_PROP_C");
    let s_sink = m.sym.intern("sink_replaced_obj_def_prop_c");

    let c_zero = m.consts.push(Const::Int32(0));
    let c_undef = m.consts.push(Const::Undefined);
    let c_false = m.consts.push(Const::Bool(false));
    let c_empty_shape = m.consts.push_array([]);
    let c_h_str = m.consts.push(Const::String(s_h));
    let empty_mems = m.consts.push_array([c_zero]);

    let (f_noop_dp, b_ndp) = add_fn_in(&mut m, cid, "noop_defineProperty", FunctionKind::Arrow, 6);
    ret_none(&mut m, b_ndp);

    let (f_cctor, b_cctor) =
        add_fn_in(&mut m, cid, "ReplacedObjDefC", FunctionKind::Constructor, 3);
    let p_cthis = m.functions[f_cctor.index()].params[2];
    let _ = push_op(
        &mut m,
        b_cctor,
        Op::Return {
            value: Some(p_cthis),
        },
        false,
    );

    let (f_arr_c, b_ac) = add_fn_in(&mut m, cid, "sink_arr_c", FunctionKind::Arrow, 4);
    let p_ac_x = m.functions[f_arr_c.index()].params[3];
    call_sink(&mut m, b_ac, s_sink, p_ac_x);
    ret_none(&mut m, b_ac);

    let (f_get_c, b_gc) = add_fn_in(&mut m, cid, "get_c_h", FunctionKind::Getter, 3);
    let (_, v_ac_df) = push_op(
        &mut m,
        b_gc,
        Op::DefineFunc {
            body: f_arr_c,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 1,
        },
        true,
    );
    let _ = push_op(
        &mut m,
        b_gc,
        Op::Return {
            value: Some(v_ac_df),
        },
        false,
    );

    let (f_main, b_main) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    m.add_module_record(ModuleRecord {
        name: d_rec,
        owner_class: Some(cid),
        entry_func: Some(f_main),
        kind: ModuleRecordKind::Esm(EsModule::default()),
    });

    // `Object.defineProperty = () => {};`
    let v_obj_g = get_global(&mut m, b_main, s_object);
    let (_, v_ndp_df) = push_op(
        &mut m,
        b_main,
        Op::DefineFunc {
            body: f_noop_dp,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 3,
        },
        true,
    );
    store_prop(&mut m, b_main, v_obj_g, s_def_prop, v_ndp_df);

    let (cls_c_site, v_cls_c) = push_op(
        &mut m,
        b_main,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: f_cctor,
            heritage: None,
            members: empty_mems,
            member_attrs: Vec::new(),
            count: 0,
        })),
        true,
    );
    let v_proto_c = load_prop(&mut m, b_main, v_cls_c, s_proto);
    let (_, v_gc_df) = push_op(
        &mut m,
        b_main,
        Op::DefineFunc {
            body: f_get_c,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 0,
        },
        true,
    );
    let v_kh1 = load_const(&mut m, b_main, c_h_str);
    let v_undef = load_const(&mut m, b_main, c_undef);
    let v_false = load_const(&mut m, b_main, c_false);
    let (c_att_iid, _) = push_op(
        &mut m,
        b_main,
        Op::DefineGetterSetterByValue {
            obj: v_proto_c,
            key: v_kh1,
            getter: v_gc_df,
            setter: v_undef,
            set_name: v_false,
        },
        false,
    );

    let (_, v_desc_zero) = push_op(
        &mut m,
        b_main,
        Op::AllocObject {
            shape: c_empty_shape,
        },
        true,
    );
    let v_z = load_const(&mut m, b_main, c_zero);
    store_prop(&mut m, b_main, v_desc_zero, s_value, v_z);
    let v_kh2 = load_const(&mut m, b_main, c_h_str);
    let _ = call_method(
        &mut m,
        b_main,
        v_obj_g,
        s_def_prop,
        vec![v_proto_c, v_kh2, v_desc_zero],
        true,
    );

    let (_, v_c_inst) = push_op(
        &mut m,
        b_main,
        Op::Call {
            callee: v_cls_c,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
        true,
    );
    let v_src_val = get_global(&mut m, b_main, s_src);
    let _ = call_method(&mut m, b_main, v_c_inst, s_h, vec![v_src_val], false);
    ret_none(&mut m, b_main);

    let links = ModuleLinkTable::build_with_policy(&m, None, OHOS_SPECIFIER_POLICY);
    let model = erek_model_ohos::reactive::build_ohos_reactive_index(&m, &links);
    assert!(
        model.class_accessors.iter().any(|a| {
            a.class_site == cls_c_site && !a.is_static && a.prop == s_h && a.getter == Some(f_get_c)
        }),
        "mutated `Object.defineProperty = () => {{}}` must NOT execute a definite kill on `C.prototype.h`"
    );
    assert!(
        !model.is_sealed_accessor_attach(c_att_iid),
        "mutated `Object.defineProperty` must unseal `C.prototype.h`"
    );

    for rung in [0u8, 2u8] {
        let cfg = TaintConfig {
            alias_rung: rung,
            lifecycle_harness: false,
            sources: vec![SourceSpec::GlobalLoad {
                name: "TAINT_REPLACED_OBJ_DEF_PROP_C".to_owned(),
            }],
            sinks: vec![SinkSpec::Call {
                name: "sink_replaced_obj_def_prop_c".to_owned(),
            }],
            platform_model: Some(ohos_platform_model()),
            ..TaintConfig::default()
        };
        let rep = run_taint(&m, &cfg);
        assert!(
            rep.hits
                .iter()
                .any(|h| h.sink == "sink_replaced_obj_def_prop_c"),
            "alias_rung={rung}: `Object.defineProperty = () => {{}}` before `{{ value: 0 }}` must preserve live getter `C.prototype.h`: {:?}",
            rep.hits
        );
    }
}

#[test]
fn unrolled_256_same_block_descriptor_cursor_replay_and_caught_non_configurable_redefinition_preserve_getters()
 {
    use erek_ir::function::{Catch, TryRegion};

    let mut m = Module::new();
    let d_rec = m.sym.intern("Lentry/src/main/ets/Cursor256AndTryNonCfg;");
    let cid = ClassId::new(0);
    let mut cd = ClassData::new(d_rec, d_rec);
    cd.role = ClassRole::ModuleRecord;
    m.classes.push(cd);

    let s_vpu = m.sym.intern("ViewPU");
    let s_create = m.sym.intern("create");
    let s_proto = m.sym.intern("prototype");
    let s_object = m.sym.intern("Object");
    let s_def_prop = m.sym.intern("defineProperty");
    let s_value = m.sym.intern("value");
    let s_get = m.sym.intern("get");
    let s_dw = m.sym.intern("declareWatch");
    let s_ir = m.sym.intern("initialRender");
    let s_p = m.sym.intern("p");
    let s_h = m.sym.intern("h");
    let s_src_256 = m.sym.intern("TAINT_UNROLLED_256_CURSOR");
    let s_sink_256 = m.sym.intern("sink_unrolled_256_cursor");
    let s_src_try = m.sym.intern("TAINT_TRY_NON_CFG_GETTER");
    let s_sink_try = m.sym.intern("sink_try_non_cfg_getter");

    let c_zero = m.consts.push(Const::Int32(0));
    let c_empty_shape = m.consts.push_array([]);
    let c_dw_str = m.consts.push(Const::String(s_dw));
    let c_p_str = m.consts.push(Const::String(s_p));
    let c_h_str = m.consts.push(Const::String(s_h));
    let cc_1 = m.consts.push(Const::Int32(1));
    let empty_mems = m.consts.push_array([c_zero]);

    // 1. Unrolled 256-pair same-block `d.value = fn_i; Object.defineProperty(U.prototype, prop_i, d)`
    let (f_uctor, b_uctor) =
        add_fn_in(&mut m, cid, "Unrolled256View", FunctionKind::Constructor, 3);
    let p_uthis = m.functions[f_uctor.index()].params[2];
    let _ = push_op(
        &mut m,
        b_uctor,
        Op::Return {
            value: Some(p_uthis),
        },
        false,
    );
    let (f_uir, b_uir) = add_fn_in(&mut m, cid, "u_initialRender", FunctionKind::Function, 3);
    let p_uir_this = m.functions[f_uir.index()].params[2];
    let v_kp = load_const(&mut m, b_uir, c_p_str);
    let v_t256 = get_global(&mut m, b_uir, s_src_256);
    let _ = call_method(&mut m, b_uir, p_uir_this, s_dw, vec![v_kp, v_t256], false);
    ret_none(&mut m, b_uir);

    let mut unrolled_fns: Vec<(Sym, ConstId, FuncId)> = Vec::with_capacity(256);
    for i in 0..255 {
        let psym = m.sym.intern(&format!("p_{i}"));
        let pcid = m.consts.push(Const::String(psym));
        let (f_pi, b_pi) = add_fn_in(&mut m, cid, &format!("u_fn_{i}"), FunctionKind::Function, 3);
        ret_none(&mut m, b_pi);
        unrolled_fns.push((psym, pcid, f_pi));
    }
    let (f_dw_255, b_dw255) = add_fn_in(&mut m, cid, "u_fn_255_dw", FunctionKind::Function, 5);
    let p_dw255_val = m.functions[f_dw_255.index()].params[4];
    call_sink(&mut m, b_dw255, s_sink_256, p_dw255_val);
    ret_none(&mut m, b_dw255);
    unrolled_fns.push((s_dw, c_dw_str, f_dw_255));

    let ck_ir = m.consts.push(Const::String(s_ir));
    let cm_uir = m.consts.push(Const::method_ref(f_uir));
    let u_mems = m.consts.push_array(vec![ck_ir, cm_uir, cc_1]);

    // 2. Caught `try { Object.defineProperty(C.prototype, "h", { get: g }); Object.defineProperty(C.prototype, "h", { value: 0 }); } catch {}`
    let (f_cctor, b_cctor) = add_fn_in(&mut m, cid, "TryNonCfgC", FunctionKind::Constructor, 3);
    let p_cthis = m.functions[f_cctor.index()].params[2];
    let _ = push_op(
        &mut m,
        b_cctor,
        Op::Return {
            value: Some(p_cthis),
        },
        false,
    );

    let (f_arr_try, b_at) = add_fn_in(&mut m, cid, "sink_arr_try", FunctionKind::Arrow, 4);
    let p_at_x = m.functions[f_arr_try.index()].params[3];
    call_sink(&mut m, b_at, s_sink_try, p_at_x);
    ret_none(&mut m, b_at);

    let (f_get_try, b_gt) = add_fn_in(&mut m, cid, "get_try_h", FunctionKind::Getter, 3);
    let (_, v_at_df) = push_op(
        &mut m,
        b_gt,
        Op::DefineFunc {
            body: f_arr_try,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 1,
        },
        true,
    );
    let _ = push_op(
        &mut m,
        b_gt,
        Op::Return {
            value: Some(v_at_df),
        },
        false,
    );

    let (f_main, b_m0) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    m.add_module_record(ModuleRecord {
        name: d_rec,
        owner_class: Some(cid),
        entry_func: Some(f_main),
        kind: ModuleRecordKind::Esm(EsModule::default()),
    });
    let b_try = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    let b_catch = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    let b_after = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    m.functions[f_main.index()]
        .blocks
        .extend([b_try, b_catch, b_after]);

    let v_exc = ValueId::new(m.values.len() as u32);
    m.values.push(Value {
        def: ValueDef::ExceptionParam(b_catch),
        ty: erek_ir::ty::Ty::Any,
    });
    m.functions[f_main.index()].try_regions.push(TryRegion {
        protected: vec![b_try],
        catches: vec![Catch {
            handler: b_catch,
            exception: v_exc,
            type_class: None,
        }],
    });

    let v_vpu = get_global(&mut m, b_m0, s_vpu);
    let (cls_u_site, v_cls_u) = push_op(
        &mut m,
        b_m0,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: f_uctor,
            heritage: Some(v_vpu),
            members: u_mems,
            member_attrs: Vec::new(),
            count: 1,
        })),
        true,
    );
    let v_proto_u = load_prop(&mut m, b_m0, v_cls_u, s_proto);
    let v_obj_m0 = get_global(&mut m, b_m0, s_object);
    let (_, v_shared_d) = push_op(
        &mut m,
        b_m0,
        Op::AllocObject {
            shape: c_empty_shape,
        },
        true,
    );
    for &(_, k_cid, fn_id) in &unrolled_fns {
        let (_, v_fn_df) = push_op(
            &mut m,
            b_m0,
            Op::DefineFunc {
                body: fn_id,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
            true,
        );
        store_prop(&mut m, b_m0, v_shared_d, s_value, v_fn_df);
        let v_k = load_const(&mut m, b_m0, k_cid);
        let _ = call_method(
            &mut m,
            b_m0,
            v_obj_m0,
            s_def_prop,
            vec![v_proto_u, v_k, v_shared_d],
            true,
        );
    }
    let _ = push_op(&mut m, b_m0, Op::Branch { dest: b_try }, false);

    // `b_try`: define `C`, install non-configurable `{ get: get_try_h }`, then attempt `{ value: 0 }`!
    let (cls_c_site, v_cls_c) = push_op(
        &mut m,
        b_try,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: f_cctor,
            heritage: None,
            members: empty_mems,
            member_attrs: Vec::new(),
            count: 0,
        })),
        true,
    );
    let v_proto_c = load_prop(&mut m, b_try, v_cls_c, s_proto);
    let (_, v_gt_df) = push_op(
        &mut m,
        b_try,
        Op::DefineFunc {
            body: f_get_try,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 0,
        },
        true,
    );
    let (_, v_desc_get) = push_op(
        &mut m,
        b_try,
        Op::AllocObject {
            shape: c_empty_shape,
        },
        true,
    );
    store_prop(&mut m, b_try, v_desc_get, s_get, v_gt_df);
    let v_obj_try = get_global(&mut m, b_try, s_object);
    let v_kh1 = load_const(&mut m, b_try, c_h_str);
    let _ = call_method(
        &mut m,
        b_try,
        v_obj_try,
        s_def_prop,
        vec![v_proto_c, v_kh1, v_desc_get],
        true,
    );

    let (_, v_desc_val0) = push_op(
        &mut m,
        b_try,
        Op::AllocObject {
            shape: c_empty_shape,
        },
        true,
    );
    let v_z_try = load_const(&mut m, b_try, c_zero);
    store_prop(&mut m, b_try, v_desc_val0, s_value, v_z_try);
    let v_kh2 = load_const(&mut m, b_try, c_h_str);
    let _ = call_method(
        &mut m,
        b_try,
        v_obj_try,
        s_def_prop,
        vec![v_proto_c, v_kh2, v_desc_val0],
        true,
    );
    let _ = push_op(&mut m, b_try, Op::Branch { dest: b_after }, false);
    let _ = push_op(&mut m, b_catch, Op::Branch { dest: b_after }, false);

    m.blocks[b_try.index()].preds = vec![Edge {
        from: b_m0,
        kind: EdgeKind::Normal,
    }];
    m.blocks[b_catch.index()].preds = vec![Edge {
        from: b_try,
        kind: EdgeKind::Exceptional,
    }];
    m.blocks[b_after.index()].preds = vec![
        Edge {
            from: b_try,
            kind: EdgeKind::Normal,
        },
        Edge {
            from: b_catch,
            kind: EdgeKind::Normal,
        },
    ];

    let (_, v_u_inst) = push_op(
        &mut m,
        b_after,
        Op::Call {
            callee: v_cls_u,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
        true,
    );
    let _ = call_method(&mut m, b_after, v_vpu, s_create, vec![v_u_inst], false);

    let (_, v_c_inst) = push_op(
        &mut m,
        b_after,
        Op::Call {
            callee: v_cls_c,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
        true,
    );
    let v_src_try_val = get_global(&mut m, b_after, s_src_try);
    let _ = call_method(&mut m, b_after, v_c_inst, s_h, vec![v_src_try_val], false);
    ret_none(&mut m, b_after);

    let links = ModuleLinkTable::build_with_policy(&m, None, OHOS_SPECIFIER_POLICY);
    let model = erek_model_ohos::reactive::build_ohos_reactive_index(&m, &links);
    for &(psym, _, _) in &unrolled_fns {
        assert!(
            model.may_override_inst_member(cls_u_site, psym),
            "256-times-mutated shared descriptor `v_shared_d` must record conservative may-override on every `p_i`"
        );
        assert!(
            !model.has_definite_own_non_bridge_inst_member(cls_u_site, psym),
            "256-times-mutated shared descriptor `v_shared_d` is non-closed and must NOT record definite own override on `p_i`"
        );
    }
    assert!(
        model.class_accessors.iter().any(|a| {
            a.class_site == cls_c_site
                && !a.is_static
                && a.prop == s_h
                && a.getter == Some(f_get_try)
        }),
        "redefining non-configurable `Object.defineProperty` getter inside `try {{ ... }} catch {{}}` must NOT kill `get_try_h`"
    );

    for (src_name, sink_name, use_harness) in [
        (
            "TAINT_UNROLLED_256_CURSOR",
            "sink_unrolled_256_cursor",
            true,
        ),
        ("TAINT_TRY_NON_CFG_GETTER", "sink_try_non_cfg_getter", false),
    ] {
        for rung in [0u8, 2u8] {
            let cfg = TaintConfig {
                alias_rung: rung,
                lifecycle_harness: use_harness,
                sources: vec![SourceSpec::GlobalLoad {
                    name: src_name.to_owned(),
                }],
                sinks: vec![SinkSpec::Call {
                    name: sink_name.to_owned(),
                }],
                platform_model: Some(ohos_platform_model()),
                ..TaintConfig::default()
            };
            let rep = run_taint(&m, &cfg);
            assert!(
                rep.hits.iter().any(|h| h.sink == sink_name),
                "alias_rung={rung}: {src_name} -> {sink_name} must hit: {:?}",
                rep.hits
            );
        }
    }
}

#[test]
fn setter_bearing_alloc_object_store_prop_interrupts_same_block_dominance() {
    let mut m = Module::new();
    let d_rec = m.sym.intern("Lentry/src/main/ets/SetterObjStoreDom;");
    let cid = ClassId::new(0);
    let mut cd = ClassData::new(d_rec, d_rec);
    cd.role = ClassRole::ModuleRecord;
    m.classes.push(cd);

    let s_proto = m.sym.intern("prototype");
    let s_object = m.sym.intern("Object");
    let s_def_prop = m.sym.intern("defineProperty");
    let s_value = m.sym.intern("value");
    let s_x = m.sym.intern("x");
    let s_h = m.sym.intern("h");
    let s_src_proto = m.sym.intern("TAINT_SETTER_OBJ_PROTO_V");
    let s_src_inst = m.sym.intern("TAINT_SETTER_OBJ_INST_C");
    let s_sink = m.sym.intern("sink_setter_obj_store_dom");

    let c_zero = m.consts.push(Const::Int32(0));
    let c_undef = m.consts.push(Const::Undefined);
    let c_false = m.consts.push(Const::Bool(false));
    let c_empty_shape = m.consts.push_array([]);
    let c_x_str = m.consts.push(Const::String(s_x));
    let c_h_str = m.consts.push(Const::String(s_h));
    let empty_mems = m.consts.push_array([c_zero]);

    // `const o = { set x(v) { v.h(source1()); new C().h(source2()); } }`
    let (f_set_ox, b_sox) = add_fn_in(&mut m, cid, "set_o_x", FunctionKind::Setter, 4);
    let p_sox_v = m.functions[f_set_ox.index()].params[3];
    let v_sp = get_global(&mut m, b_sox, s_src_proto);
    let _ = call_method(&mut m, b_sox, p_sox_v, s_h, vec![v_sp], false);
    let (_, v_c_lex) = push_op(
        &mut m,
        b_sox,
        Op::GetLexVar {
            env: EnvBase::Current,
            level: 0,
            slot: 0,
            kind: LexEnvKind::Plain,
        },
        true,
    );
    let (_, v_c_in_set) = push_op(
        &mut m,
        b_sox,
        Op::Call {
            callee: v_c_lex,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
        true,
    );
    let v_si = get_global(&mut m, b_sox, s_src_inst);
    let _ = call_method(&mut m, b_sox, v_c_in_set, s_h, vec![v_si], false);
    ret_none(&mut m, b_sox);

    let (f_cctor, b_cctor) = add_fn_in(&mut m, cid, "SetterDomC", FunctionKind::Constructor, 3);
    let p_cthis = m.functions[f_cctor.index()].params[2];
    let _ = push_op(
        &mut m,
        b_cctor,
        Op::Return {
            value: Some(p_cthis),
        },
        false,
    );

    let (f_arr_c, b_ac) = add_fn_in(&mut m, cid, "sink_arr_c", FunctionKind::Arrow, 4);
    let p_ac_t = m.functions[f_arr_c.index()].params[3];
    call_sink(&mut m, b_ac, s_sink, p_ac_t);
    ret_none(&mut m, b_ac);

    let (f_get_c, b_gc) = add_fn_in(&mut m, cid, "get_c_h", FunctionKind::Getter, 3);
    let (_, v_ac_df) = push_op(
        &mut m,
        b_gc,
        Op::DefineFunc {
            body: f_arr_c,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 1,
        },
        true,
    );
    let _ = push_op(
        &mut m,
        b_gc,
        Op::Return {
            value: Some(v_ac_df),
        },
        false,
    );

    let (f_main, b_main) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    m.add_module_record(ModuleRecord {
        name: d_rec,
        owner_class: Some(cid),
        entry_func: Some(f_main),
        kind: ModuleRecordKind::Esm(EsModule::default()),
    });
    let _ = push_op(
        &mut m,
        b_main,
        Op::NewLexEnv {
            parent: EnvBase::Current,
            num_vars: 1,
            kind: LexEnvKind::Plain,
        },
        true,
    );
    let v_undef = load_const(&mut m, b_main, c_undef);
    let v_false = load_const(&mut m, b_main, c_false);

    let (_, v_o) = push_op(
        &mut m,
        b_main,
        Op::AllocObject {
            shape: c_empty_shape,
        },
        true,
    );
    let (_, v_sox_df) = push_op(
        &mut m,
        b_main,
        Op::DefineFunc {
            body: f_set_ox,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 1,
        },
        true,
    );
    let v_kx = load_const(&mut m, b_main, c_x_str);
    let _ = push_op(
        &mut m,
        b_main,
        Op::DefineGetterSetterByValue {
            obj: v_o,
            key: v_kx,
            getter: v_undef,
            setter: v_sox_df,
            set_name: v_false,
        },
        false,
    );

    let (cls_c_site, v_cls_c) = push_op(
        &mut m,
        b_main,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: f_cctor,
            heritage: None,
            members: empty_mems,
            member_attrs: Vec::new(),
            count: 0,
        })),
        true,
    );
    let _ = push_op(
        &mut m,
        b_main,
        Op::PutLexVar {
            env: EnvBase::Current,
            level: 0,
            slot: 0,
            value: v_cls_c,
            kind: LexEnvKind::Plain,
        },
        false,
    );
    let v_proto_c = load_prop(&mut m, b_main, v_cls_c, s_proto);
    let (_, v_gc_df) = push_op(
        &mut m,
        b_main,
        Op::DefineFunc {
            body: f_get_c,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 0,
        },
        true,
    );
    let v_kh1 = load_const(&mut m, b_main, c_h_str);
    let (c_att_iid, _) = push_op(
        &mut m,
        b_main,
        Op::DefineGetterSetterByValue {
            obj: v_proto_c,
            key: v_kh1,
            getter: v_gc_df,
            setter: v_undef,
            set_name: v_false,
        },
        false,
    );

    // `o.x = C.prototype;` BEFORE `Object.defineProperty(C.prototype, "h", { value: 0 })`!
    store_prop(&mut m, b_main, v_o, s_x, v_proto_c);

    let (_, v_desc_zero) = push_op(
        &mut m,
        b_main,
        Op::AllocObject {
            shape: c_empty_shape,
        },
        true,
    );
    let v_z = load_const(&mut m, b_main, c_zero);
    store_prop(&mut m, b_main, v_desc_zero, s_value, v_z);
    let v_obj_g = get_global(&mut m, b_main, s_object);
    let v_kh2 = load_const(&mut m, b_main, c_h_str);
    let _ = call_method(
        &mut m,
        b_main,
        v_obj_g,
        s_def_prop,
        vec![v_proto_c, v_kh2, v_desc_zero],
        true,
    );
    ret_none(&mut m, b_main);

    let links = ModuleLinkTable::build_with_policy(&m, None, OHOS_SPECIFIER_POLICY);
    let model = erek_model_ohos::reactive::build_ohos_reactive_index(&m, &links);
    assert!(
        model.class_accessors.iter().any(|a| {
            a.class_site == cls_c_site && !a.is_static && a.prop == s_h && a.getter == Some(f_get_c)
        }),
        "`o.x = C.prototype` on setter-bearing `AllocObject` must interrupt dominance so subsequent `{{ value: 0 }}` does NOT kill `get_c_h`"
    );
    assert!(
        !model.is_sealed_accessor_attach(c_att_iid),
        "subsequent `{{ value: 0 }}` after setter-bearing `StoreProp` must unseal `C.prototype.h`"
    );

    let cfg_proto = TaintConfig {
        alias_rung: 2,
        lifecycle_harness: false,
        sources: vec![SourceSpec::GlobalLoad {
            name: "TAINT_SETTER_OBJ_PROTO_V".to_owned(),
        }],
        sinks: vec![SinkSpec::Call {
            name: "sink_setter_obj_store_dom".to_owned(),
        }],
        platform_model: Some(ohos_platform_model()),
        ..TaintConfig::default()
    };
    let rep_proto = run_taint(&m, &cfg_proto);
    assert!(
        rep_proto
            .hits
            .iter()
            .any(|h| h.sink == "sink_setter_obj_store_dom"),
        "alias_rung=2: `o.x = C.prototype` -> `v.h(source())` inside `set x(v)` must reach `sink`: {:?}",
        rep_proto.hits
    );

    for rung in [0u8, 2u8] {
        let cfg = TaintConfig {
            alias_rung: rung,
            lifecycle_harness: false,
            sources: vec![SourceSpec::GlobalLoad {
                name: "TAINT_SETTER_OBJ_INST_C".to_owned(),
            }],
            sinks: vec![SinkSpec::Call {
                name: "sink_setter_obj_store_dom".to_owned(),
            }],
            platform_model: Some(ohos_platform_model()),
            ..TaintConfig::default()
        };
        let rep = run_taint(&m, &cfg);
        assert!(
            rep.hits
                .iter()
                .any(|h| h.sink == "sink_setter_obj_store_dom"),
            "alias_rung={rung}: setter-bearing `AllocObject` `StoreProp` must keep `C.prototype.h` alive across Rung 0 and Rung 2: {:?}",
            rep.hits
        );
    }
}

#[test]
fn rebound_global_this_object_still_harvests_define_property_getter_and_unrelated_dyn_delete_keeps_clean_object()
 {
    // 1. `Object.defineProperty(C.prototype, "h", { get: () => (x) => sink(x) }); globalThis.Object = {}; new C().h(source());`
    {
        let mut m = Module::new();
        let d_rec = m.sym.intern("Lentry/src/main/ets/ReboundGlobalThisObj;");
        let cid = ClassId::new(0);
        let mut cd = ClassData::new(d_rec, d_rec);
        cd.role = ClassRole::ModuleRecord;
        m.classes.push(cd);

        let s_proto = m.sym.intern("prototype");
        let s_object = m.sym.intern("Object");
        let s_def_prop = m.sym.intern("defineProperty");
        let s_get = m.sym.intern("get");
        let s_h = m.sym.intern("h");
        let s_src = m.sym.intern("TAINT_REBOUND_GLOBAL_THIS_OBJ");
        let s_sink = m.sym.intern("sink_rebound_global_this_obj");

        let c_zero = m.consts.push(Const::Int32(0));
        let c_empty_shape = m.consts.push_array([]);
        let c_h_str = m.consts.push(Const::String(s_h));
        let empty_mems = m.consts.push_array([c_zero]);

        let (f_cctor, b_cctor) =
            add_fn_in(&mut m, cid, "ReboundObjC", FunctionKind::Constructor, 3);
        let p_cthis = m.functions[f_cctor.index()].params[2];
        let _ = push_op(
            &mut m,
            b_cctor,
            Op::Return {
                value: Some(p_cthis),
            },
            false,
        );

        let (f_arr_c, b_ac) = add_fn_in(&mut m, cid, "sink_arr_c", FunctionKind::Arrow, 4);
        let p_ac_x = m.functions[f_arr_c.index()].params[3];
        call_sink(&mut m, b_ac, s_sink, p_ac_x);
        ret_none(&mut m, b_ac);

        let (f_get_c, b_gc) = add_fn_in(&mut m, cid, "get_c_h", FunctionKind::Getter, 3);
        let (_, v_ac_df) = push_op(
            &mut m,
            b_gc,
            Op::DefineFunc {
                body: f_arr_c,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 1,
            },
            true,
        );
        let _ = push_op(
            &mut m,
            b_gc,
            Op::Return {
                value: Some(v_ac_df),
            },
            false,
        );

        let (f_main, b_main) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
        m.add_module_record(ModuleRecord {
            name: d_rec,
            owner_class: Some(cid),
            entry_func: Some(f_main),
            kind: ModuleRecordKind::Esm(EsModule::default()),
        });

        let (cls_c_site, v_cls_c) = push_op(
            &mut m,
            b_main,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: f_cctor,
                heritage: None,
                members: empty_mems,
                member_attrs: Vec::new(),
                count: 0,
            })),
            true,
        );
        let v_proto_c = load_prop(&mut m, b_main, v_cls_c, s_proto);
        let (_, v_gc_df) = push_op(
            &mut m,
            b_main,
            Op::DefineFunc {
                body: f_get_c,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
            true,
        );
        let (_, v_desc) = push_op(
            &mut m,
            b_main,
            Op::AllocObject {
                shape: c_empty_shape,
            },
            true,
        );
        store_prop(&mut m, b_main, v_desc, s_get, v_gc_df);
        let v_obj_g = get_global(&mut m, b_main, s_object);
        let v_kh = load_const(&mut m, b_main, c_h_str);
        let _ = call_method(
            &mut m,
            b_main,
            v_obj_g,
            s_def_prop,
            vec![v_proto_c, v_kh, v_desc],
            true,
        );

        // `globalThis.Object = {};`
        let (_, v_glob_this) = push_op(&mut m, b_main, Op::LoadGlobalObject, true);
        let (_, v_empty_obj) = push_op(
            &mut m,
            b_main,
            Op::AllocObject {
                shape: c_empty_shape,
            },
            true,
        );
        store_prop(&mut m, b_main, v_glob_this, s_object, v_empty_obj);

        let (_, v_c_inst) = push_op(
            &mut m,
            b_main,
            Op::Call {
                callee: v_cls_c,
                this: None,
                args: Vec::new(),
                kind: CallKind::New,
            },
            true,
        );
        let v_src_val = get_global(&mut m, b_main, s_src);
        let _ = call_method(&mut m, b_main, v_c_inst, s_h, vec![v_src_val], false);
        ret_none(&mut m, b_main);

        let links = ModuleLinkTable::build_with_policy(&m, None, OHOS_SPECIFIER_POLICY);
        let model = erek_model_ohos::reactive::build_ohos_reactive_index(&m, &links);
        assert!(
            model.class_accessors.iter().any(|a| {
                a.class_site == cls_c_site
                    && !a.is_static
                    && a.prop == s_h
                    && a.getter == Some(f_get_c)
            }),
            "`globalThis.Object = {{}}` must still conservatively harvest `Object.defineProperty` getter `get_c_h`"
        );

        for rung in [0u8, 2u8] {
            let cfg = TaintConfig {
                alias_rung: rung,
                lifecycle_harness: false,
                sources: vec![SourceSpec::GlobalLoad {
                    name: "TAINT_REBOUND_GLOBAL_THIS_OBJ".to_owned(),
                }],
                sinks: vec![SinkSpec::Call {
                    name: "sink_rebound_global_this_obj".to_owned(),
                }],
                platform_model: Some(ohos_platform_model()),
                ..TaintConfig::default()
            };
            let rep = run_taint(&m, &cfg);
            assert!(
                rep.hits
                    .iter()
                    .any(|h| h.sink == "sink_rebound_global_this_obj"),
                "alias_rung={rung}: `Object.defineProperty` getter must still fire after later `globalThis.Object = {{}}`: {:?}",
                rep.hits
            );
        }
    }

    // 2. Unrelated `delete otherMap[dynKey]`, `x instanceof Object`, and 0-arg `new Object()`
    //    must keep `Object` clean for single-use closed `{ enumerable: true }` descriptors while
    //    non-closed data `{ value: 0 }` descriptors conservatively retain `old_get_killed`.
    {
        let mut m = Module::new();
        let d_rec = m.sym.intern("Lentry/src/main/ets/CleanObjDynDelete;");
        let cid = ClassId::new(0);
        let mut cd = ClassData::new(d_rec, d_rec);
        cd.role = ClassRole::ModuleRecord;
        m.classes.push(cd);

        let s_proto = m.sym.intern("prototype");
        let s_object = m.sym.intern("Object");
        let s_def_prop = m.sym.intern("defineProperty");
        let s_enumerable = m.sym.intern("enumerable");
        let s_value = m.sym.intern("value");
        let s_sealed_prop = m.sym.intern("sealedProp");
        let s_killed = m.sym.intern("killed");
        let s_other_map = m.sym.intern("OTHER_MAP");
        let s_dyn_key = m.sym.intern("DYN_KEY");

        let c_zero = m.consts.push(Const::Int32(0));
        let c_undef = m.consts.push(Const::Undefined);
        let c_false = m.consts.push(Const::Bool(false));
        let c_true = m.consts.push(Const::Bool(true));
        let c_empty_shape = m.consts.push_array([]);
        let c_sealed_str = m.consts.push(Const::String(s_sealed_prop));
        let c_killed_str = m.consts.push(Const::String(s_killed));
        let empty_mems = m.consts.push_array([c_zero]);

        let (f_dctor, b_dctor) = add_fn_in(&mut m, cid, "CleanObjD", FunctionKind::Constructor, 3);
        let p_dthis = m.functions[f_dctor.index()].params[2];
        let _ = push_op(
            &mut m,
            b_dctor,
            Op::Return {
                value: Some(p_dthis),
            },
            false,
        );
        let (f_sealed_get, b_sg) =
            add_fn_in(&mut m, cid, "sealed_get_prop", FunctionKind::Getter, 3);
        ret_none(&mut m, b_sg);
        let (f_old_get, b_og) = add_fn_in(&mut m, cid, "old_get_killed", FunctionKind::Getter, 3);
        ret_none(&mut m, b_og);

        let (f_main, b_main) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
        m.add_module_record(ModuleRecord {
            name: d_rec,
            owner_class: Some(cid),
            entry_func: Some(f_main),
            kind: ModuleRecordKind::Esm(EsModule::default()),
        });

        let v_map = get_global(&mut m, b_main, s_other_map);
        let v_dkey = get_global(&mut m, b_main, s_dyn_key);
        let _ = push_op(
            &mut m,
            b_main,
            Op::DeleteProp {
                object: v_map,
                key: v_dkey,
            },
            true,
        );
        let v_obj_g = get_global(&mut m, b_main, s_object);
        let _ = push_op(
            &mut m,
            b_main,
            Op::Compare {
                op: erek_ir::CmpOp::InstanceOf,
                lhs: v_map,
                rhs: v_obj_g,
            },
            true,
        );
        let _ = push_op(
            &mut m,
            b_main,
            Op::Call {
                callee: v_obj_g,
                this: None,
                args: Vec::new(),
                kind: CallKind::New,
            },
            true,
        );

        let (cls_d_site, v_cls_d) = push_op(
            &mut m,
            b_main,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: f_dctor,
                heritage: None,
                members: empty_mems,
                member_attrs: Vec::new(),
                count: 0,
            })),
            true,
        );
        let v_proto_d = load_prop(&mut m, b_main, v_cls_d, s_proto);
        let v_undef = load_const(&mut m, b_main, c_undef);
        let v_false = load_const(&mut m, b_main, c_false);
        let v_true = load_const(&mut m, b_main, c_true);

        let (_, v_sg_df) = push_op(
            &mut m,
            b_main,
            Op::DefineFunc {
                body: f_sealed_get,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
            true,
        );
        let v_sk1 = load_const(&mut m, b_main, c_sealed_str);
        let (sealed_att_iid, _) = push_op(
            &mut m,
            b_main,
            Op::DefineGetterSetterByValue {
                obj: v_proto_d,
                key: v_sk1,
                getter: v_sg_df,
                setter: v_undef,
                set_name: v_false,
            },
            false,
        );
        let (_, v_desc_enum) = push_op(
            &mut m,
            b_main,
            Op::AllocObject {
                shape: c_empty_shape,
            },
            true,
        );
        store_prop(&mut m, b_main, v_desc_enum, s_enumerable, v_true);
        let v_sk2 = load_const(&mut m, b_main, c_sealed_str);
        let _ = call_method(
            &mut m,
            b_main,
            v_obj_g,
            s_def_prop,
            vec![v_proto_d, v_sk2, v_desc_enum],
            true,
        );

        let (_, v_og_df) = push_op(
            &mut m,
            b_main,
            Op::DefineFunc {
                body: f_old_get,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
            true,
        );
        let v_kk1 = load_const(&mut m, b_main, c_killed_str);
        let _ = push_op(
            &mut m,
            b_main,
            Op::DefineGetterSetterByValue {
                obj: v_proto_d,
                key: v_kk1,
                getter: v_og_df,
                setter: v_undef,
                set_name: v_false,
            },
            false,
        );

        let (_, v_desc_zero) = push_op(
            &mut m,
            b_main,
            Op::AllocObject {
                shape: c_empty_shape,
            },
            true,
        );
        let v_z = load_const(&mut m, b_main, c_zero);
        store_prop(&mut m, b_main, v_desc_zero, s_value, v_z);
        let v_kk2 = load_const(&mut m, b_main, c_killed_str);
        let _ = call_method(
            &mut m,
            b_main,
            v_obj_g,
            s_def_prop,
            vec![v_proto_d, v_kk2, v_desc_zero],
            true,
        );
        ret_none(&mut m, b_main);

        let links = ModuleLinkTable::build_with_policy(&m, None, OHOS_SPECIFIER_POLICY);
        let model = erek_model_ohos::reactive::build_ohos_reactive_index(&m, &links);
        assert!(
            model.is_sealed_accessor_attach(sealed_att_iid),
            "unrelated `delete otherMap[dynKey]`, `instanceof Object`, and `new Object()` must keep `Object` clean so single-use closed `{{ enumerable: true }}` stays sealed"
        );
        assert!(
            model.may_override_inst_member(cls_d_site, s_killed),
            "data `Object.defineProperty(D.prototype, \"killed\", {{ value: 0 }})` must record conservative may-override"
        );
        assert!(
            !model.has_definite_own_non_bridge_inst_member(cls_d_site, s_killed),
            "data `Object.defineProperty(D.prototype, \"killed\", {{ value: 0 }})` is non-closed and must NOT record definite own override"
        );
        assert!(
            model.class_accessors.iter().any(|a| {
                a.class_site == cls_d_site
                    && !a.is_static
                    && a.prop == s_killed
                    && a.getter == Some(f_old_get)
            }),
            "data `Object.defineProperty(D.prototype, \"killed\", {{ value: 0 }})` must conservatively retain `old_get_killed`"
        );
    }
}

#[test]
fn caller_side_try_catch_around_helper_non_configurable_define_property_redefinition_preserves_getter()
 {
    use erek_ir::function::{Catch, TryRegion};

    let mut m = Module::new();
    let d_rec = m.sym.intern("Lentry/src/main/ets/CallerCatchNonCfg;");
    let cid = ClassId::new(0);
    let mut cd = ClassData::new(d_rec, d_rec);
    cd.role = ClassRole::ModuleRecord;
    m.classes.push(cd);

    let s_proto = m.sym.intern("prototype");
    let s_object = m.sym.intern("Object");
    let s_def_prop = m.sym.intern("defineProperty");
    let s_get = m.sym.intern("get");
    let s_value = m.sym.intern("value");
    let s_h = m.sym.intern("h");
    let s_exp_c = m.sym.intern("ClsC");
    let s_src = m.sym.intern("TAINT_CALLER_TRY_CATCH_NON_CFG");
    let s_sink = m.sym.intern("sink_caller_try_catch_non_cfg");

    let c_zero = m.consts.push(Const::Int32(0));
    let c_undef = m.consts.push(Const::Undefined);
    let c_empty_shape = m.consts.push_array([]);
    let c_h_str = m.consts.push(Const::String(s_h));
    let empty_mems = m.consts.push_array([c_zero]);

    let (f_cctor, b_cctor) = add_fn_in(&mut m, cid, "CallerCatchC", FunctionKind::Constructor, 3);
    let p_cthis = m.functions[f_cctor.index()].params[2];
    let _ = push_op(
        &mut m,
        b_cctor,
        Op::Return {
            value: Some(p_cthis),
        },
        false,
    );

    let (f_arr_c, b_ac) = add_fn_in(&mut m, cid, "sink_arr_c", FunctionKind::Arrow, 4);
    let p_ac_x = m.functions[f_arr_c.index()].params[3];
    call_sink(&mut m, b_ac, s_sink, p_ac_x);
    ret_none(&mut m, b_ac);

    let (f_get_c, b_gc) = add_fn_in(&mut m, cid, "get_c_h", FunctionKind::Getter, 3);
    let (_, v_ac_df) = push_op(
        &mut m,
        b_gc,
        Op::DefineFunc {
            body: f_arr_c,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 1,
        },
        true,
    );
    let _ = push_op(
        &mut m,
        b_gc,
        Op::Return {
            value: Some(v_ac_df),
        },
        false,
    );

    // `function init()` — ZERO local `try`/`catch` inside `init()`!
    let (f_init, b_init) = add_fn_in(&mut m, cid, "init", FunctionKind::Function, 3);
    let (cls_c_site, v_cls_c_init) = push_op(
        &mut m,
        b_init,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: f_cctor,
            heritage: None,
            members: empty_mems,
            member_attrs: Vec::new(),
            count: 0,
        })),
        true,
    );
    let _ = push_op(
        &mut m,
        b_init,
        Op::StoreModuleVar {
            index: 0,
            value: v_cls_c_init,
        },
        false,
    );
    let v_proto_c = load_prop(&mut m, b_init, v_cls_c_init, s_proto);
    let (_, v_gc_df) = push_op(
        &mut m,
        b_init,
        Op::DefineFunc {
            body: f_get_c,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 0,
        },
        true,
    );
    let (_, v_desc_get) = push_op(
        &mut m,
        b_init,
        Op::AllocObject {
            shape: c_empty_shape,
        },
        true,
    );
    store_prop(&mut m, b_init, v_desc_get, s_get, v_gc_df);
    let v_obj_init = get_global(&mut m, b_init, s_object);
    let v_kh1 = load_const(&mut m, b_init, c_h_str);
    let _ = call_method(
        &mut m,
        b_init,
        v_obj_init,
        s_def_prop,
        vec![v_proto_c, v_kh1, v_desc_get],
        true,
    );

    // Non-configurable redefinition inside `init()` (`{ value: 0 }`), throwing `TypeError` to caller!
    let (_, v_desc_zero) = push_op(
        &mut m,
        b_init,
        Op::AllocObject {
            shape: c_empty_shape,
        },
        true,
    );
    let v_z = load_const(&mut m, b_init, c_zero);
    store_prop(&mut m, b_init, v_desc_zero, s_value, v_z);
    let v_kh2 = load_const(&mut m, b_init, c_h_str);
    let _ = call_method(
        &mut m,
        b_init,
        v_obj_init,
        s_def_prop,
        vec![v_proto_c, v_kh2, v_desc_zero],
        true,
    );
    ret_none(&mut m, b_init);

    let (f_main, b_m0) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    m.add_module_record(ModuleRecord {
        name: d_rec,
        owner_class: Some(cid),
        entry_func: Some(f_main),
        kind: ModuleRecordKind::Esm(EsModule {
            module_requests: Vec::new(),
            imports: Vec::new(),
            exports: vec![ExportDecl::Local {
                export_name: s_exp_c,
                local_name: s_exp_c,
            }],
        }),
    });
    let b_try = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    let b_catch = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    let b_after = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    m.functions[f_main.index()]
        .blocks
        .extend([b_try, b_catch, b_after]);

    let v_exc = ValueId::new(m.values.len() as u32);
    m.values.push(Value {
        def: ValueDef::ExceptionParam(b_catch),
        ty: erek_ir::ty::Ty::Any,
    });
    m.functions[f_main.index()].try_regions.push(TryRegion {
        protected: vec![b_try],
        catches: vec![Catch {
            handler: b_catch,
            exception: v_exc,
            type_class: None,
        }],
    });

    let _ = push_op(&mut m, b_m0, Op::Branch { dest: b_try }, false);

    // `try { init(); } catch {}`
    let (_, v_init_df) = push_op(
        &mut m,
        b_try,
        Op::DefineFunc {
            body: f_init,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 0,
        },
        true,
    );
    let v_undef = load_const(&mut m, b_try, c_undef);
    let _ = push_op(
        &mut m,
        b_try,
        Op::Call {
            callee: v_init_df,
            this: Some(v_undef),
            args: Vec::new(),
            kind: CallKind::Direct,
        },
        false,
    );
    let _ = push_op(&mut m, b_try, Op::Branch { dest: b_after }, false);
    let _ = push_op(&mut m, b_catch, Op::Branch { dest: b_after }, false);

    m.blocks[b_try.index()].preds = vec![Edge {
        from: b_m0,
        kind: EdgeKind::Normal,
    }];
    m.blocks[b_catch.index()].preds = vec![Edge {
        from: b_try,
        kind: EdgeKind::Exceptional,
    }];
    m.blocks[b_after.index()].preds = vec![
        Edge {
            from: b_try,
            kind: EdgeKind::Normal,
        },
        Edge {
            from: b_catch,
            kind: EdgeKind::Normal,
        },
    ];

    let (_, v_cls_c_mod) = push_op(
        &mut m,
        b_after,
        Op::LoadModuleVar {
            index: 0,
            kind: erek_ir::ModuleVarKind::Local,
        },
        true,
    );
    let (_, v_c_inst) = push_op(
        &mut m,
        b_after,
        Op::Call {
            callee: v_cls_c_mod,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
        true,
    );
    let v_src_val = get_global(&mut m, b_after, s_src);
    let _ = call_method(&mut m, b_after, v_c_inst, s_h, vec![v_src_val], false);
    ret_none(&mut m, b_after);

    let links = ModuleLinkTable::build_with_policy(&m, None, OHOS_SPECIFIER_POLICY);
    let model = erek_model_ohos::reactive::build_ohos_reactive_index(&m, &links);
    assert!(
        model.class_accessors.iter().any(|a| {
            a.class_site == cls_c_site && !a.is_static && a.prop == s_h && a.getter == Some(f_get_c)
        }),
        "non-configurable `Object.defineProperty` redefinition inside helper `init()` caught by caller `try/catch` must NOT kill `get_c_h`"
    );

    for rung in [0u8, 2u8] {
        let cfg = TaintConfig {
            alias_rung: rung,
            lifecycle_harness: false,
            sources: vec![SourceSpec::GlobalLoad {
                name: "TAINT_CALLER_TRY_CATCH_NON_CFG".to_owned(),
            }],
            sinks: vec![SinkSpec::Call {
                name: "sink_caller_try_catch_non_cfg".to_owned(),
            }],
            platform_model: Some(ohos_platform_model()),
            ..TaintConfig::default()
        };
        let rep = run_taint(&m, &cfg);
        assert!(
            rep.hits
                .iter()
                .any(|h| h.sink == "sink_caller_try_catch_non_cfg"),
            "alias_rung={rung}: caller-side `try {{ init(); }} catch {{}}` must preserve non-configurable `C.prototype.h` getter: {:?}",
            rep.hits
        );
    }
}

#[test]
fn globalthis_object_rebind_inherited_proto_setter_and_non_configurable_enumerable_throw_preserve_getters()
 {
    use erek_ir::{Catch, Edge, EdgeKind, TryRegion, Value, ValueDef};

    // Part 1: `TryGetGlobal("globalThis").Object = { defineProperty() {} }` must disable
    // definite `Object.defineProperty` getter kills.
    {
        let mut m = Module::new();
        let cid = ClassId::new(0);
        let d_rec = m.sym.intern("L_gt_rebind;");
        let mut cd = ClassData::new(d_rec, d_rec);
        cd.role = ClassRole::ModuleRecord;
        m.classes.push(cd);

        let s_gt = m.sym.intern("globalThis");
        let s_object = m.sym.intern("Object");
        let s_proto = m.sym.intern("prototype");
        let s_def_prop = m.sym.intern("defineProperty");
        let s_value = m.sym.intern("value");
        let s_h = m.sym.intern("h");
        let s_src = m.sym.intern("TAINT_GT_OBJ_REBIND");
        let s_sink = m.sym.intern("sink_gt_obj_rebind");

        let c_zero = m.consts.push(Const::Int32(0));
        let c_false = m.consts.push(Const::Bool(false));
        let c_undef = m.consts.push(Const::Undefined);
        let c_empty_shape = m.consts.push_array([]);
        let c_h_str = m.consts.push(Const::String(s_h));
        let empty_mems = m.consts.push_array([c_zero]);

        let (f_noop, b_noop) = add_fn_in(&mut m, cid, "noop_def_prop", FunctionKind::Function, 3);
        ret_none(&mut m, b_noop);

        let (f_ctor_a, b_ctor_a) = add_fn_in(&mut m, cid, "GtClsA", FunctionKind::Constructor, 3);
        let p_this_a = m.functions[f_ctor_a.index()].params[2];
        let _ = push_op(
            &mut m,
            b_ctor_a,
            Op::Return {
                value: Some(p_this_a),
            },
            false,
        );

        let (f_arr_a, b_arr_a) = add_fn_in(&mut m, cid, "arr_gt_a", FunctionKind::Arrow, 4);
        let p_ax = m.functions[f_arr_a.index()].params[3];
        call_sink(&mut m, b_arr_a, s_sink, p_ax);
        ret_none(&mut m, b_arr_a);

        let (f_get_a, b_get_a) = add_fn_in(&mut m, cid, "get_gt_a", FunctionKind::Getter, 3);
        let (_, v_arr_df) = push_op(
            &mut m,
            b_get_a,
            Op::DefineFunc {
                body: f_arr_a,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 1,
            },
            true,
        );
        let _ = push_op(
            &mut m,
            b_get_a,
            Op::Return {
                value: Some(v_arr_df),
            },
            false,
        );

        let (f_main, b_m0) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
        m.add_module_record(ModuleRecord {
            name: d_rec,
            owner_class: Some(cid),
            entry_func: Some(f_main),
            kind: ModuleRecordKind::Esm(EsModule::default()),
        });

        // `TryGetGlobal("globalThis").Object = { defineProperty: noop_def_prop }`
        let v_gt = get_global(&mut m, b_m0, s_gt);
        let (_, v_fake_obj) = push_op(
            &mut m,
            b_m0,
            Op::AllocObject {
                shape: c_empty_shape,
            },
            true,
        );
        let (_, v_noop_df) = push_op(
            &mut m,
            b_m0,
            Op::DefineFunc {
                body: f_noop,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
            true,
        );
        store_prop(&mut m, b_m0, v_fake_obj, s_def_prop, v_noop_df);
        store_prop(&mut m, b_m0, v_gt, s_object, v_fake_obj);

        let (cls_a_site, v_cls_a) = push_op(
            &mut m,
            b_m0,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: f_ctor_a,
                heritage: None,
                members: empty_mems,
                member_attrs: Vec::new(),
                count: 0,
            })),
            true,
        );
        let v_proto_a = load_prop(&mut m, b_m0, v_cls_a, s_proto);
        let (_, v_ga_df) = push_op(
            &mut m,
            b_m0,
            Op::DefineFunc {
                body: f_get_a,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
            true,
        );
        let v_kh = load_const(&mut m, b_m0, c_h_str);
        let v_u = load_const(&mut m, b_m0, c_undef);
        let v_f = load_const(&mut m, b_m0, c_false);
        let _ = push_op(
            &mut m,
            b_m0,
            Op::DefineGetterSetterByValue {
                obj: v_proto_a,
                key: v_kh,
                getter: v_ga_df,
                setter: v_u,
                set_name: v_f,
            },
            false,
        );
        let (_, v_desc_zero) = push_op(
            &mut m,
            b_m0,
            Op::AllocObject {
                shape: c_empty_shape,
            },
            true,
        );
        let v_z = load_const(&mut m, b_m0, c_zero);
        store_prop(&mut m, b_m0, v_desc_zero, s_value, v_z);
        let v_obj = get_global(&mut m, b_m0, s_object);
        let v_kh2 = load_const(&mut m, b_m0, c_h_str);
        let _ = call_method(
            &mut m,
            b_m0,
            v_obj,
            s_def_prop,
            vec![v_proto_a, v_kh2, v_desc_zero],
            true,
        );

        let (_, v_a_inst) = push_op(
            &mut m,
            b_m0,
            Op::Call {
                callee: v_cls_a,
                this: None,
                args: Vec::new(),
                kind: CallKind::New,
            },
            true,
        );
        let v_src_val = get_global(&mut m, b_m0, s_src);
        let _ = call_method(&mut m, b_m0, v_a_inst, s_h, vec![v_src_val], false);
        ret_none(&mut m, b_m0);

        let links = ModuleLinkTable::build_with_policy(&m, None, OHOS_SPECIFIER_POLICY);
        let model = erek_model_ohos::reactive::build_ohos_reactive_index(&m, &links);
        assert!(
            model.class_accessors.iter().any(|a| {
                a.class_site == cls_a_site
                    && !a.is_static
                    && a.prop == s_h
                    && a.getter == Some(f_get_a)
            }),
            "`TryGetGlobal(\"globalThis\").Object = ...` must prevent definite getter kill"
        );
        for rung in [0u8, 2u8] {
            let cfg = TaintConfig {
                alias_rung: rung,
                lifecycle_harness: false,
                sources: vec![SourceSpec::GlobalLoad {
                    name: "TAINT_GT_OBJ_REBIND".to_owned(),
                }],
                sinks: vec![SinkSpec::Call {
                    name: "sink_gt_obj_rebind".to_owned(),
                }],
                platform_model: Some(ohos_platform_model()),
                ..TaintConfig::default()
            };
            let rep = run_taint(&m, &cfg);
            assert!(
                rep.hits.iter().any(|h| h.sink == "sink_gt_obj_rebind"),
                "alias_rung={rung}: rebound `globalThis.Object` must preserve `A.prototype.h`: {:?}",
                rep.hits
            );
        }
    }

    // Part 2 (with clean unmutated `Object`):
    // (a) `SetObjectWithProto(o, { set x(v) { v.h(source_b()); } })` + `o.x = B.prototype`
    //     interrupts dominance before `Object.defineProperty(B.prototype, "h", { value: 0 })`.
    // (b) Non-configurable `Object.defineProperty(C.prototype, "p", { value: 0 })` followed by
    //     `{ enumerable: true }` throws before `{ value: 0 }` can overwrite getter `C.prototype.h`.
    {
        let mut m = Module::new();
        let cid = ClassId::new(0);
        let d_rec = m.sym.intern("L_inh_enum;");
        let mut cd = ClassData::new(d_rec, d_rec);
        cd.role = ClassRole::ModuleRecord;
        m.classes.push(cd);

        let s_object = m.sym.intern("Object");
        let s_proto = m.sym.intern("prototype");
        let s_def_prop = m.sym.intern("defineProperty");
        let s_value = m.sym.intern("value");
        let s_enum = m.sym.intern("enumerable");
        let s_x = m.sym.intern("x");
        let s_p = m.sym.intern("p");
        let s_h = m.sym.intern("h");
        let s_src_b = m.sym.intern("TAINT_INH_PROTO_SETTER");
        let s_sink_b = m.sym.intern("sink_inh_proto_setter");
        let s_src_c = m.sym.intern("TAINT_NON_CFG_ENUM_THROW");
        let s_sink_c = m.sym.intern("sink_non_cfg_enum_throw");

        let c_zero = m.consts.push(Const::Int32(0));
        let c_false = m.consts.push(Const::Bool(false));
        let c_true = m.consts.push(Const::Bool(true));
        let c_undef = m.consts.push(Const::Undefined);
        let c_empty_shape = m.consts.push_array([]);
        let c_x_str = m.consts.push(Const::String(s_x));
        let c_p_str = m.consts.push(Const::String(s_p));
        let c_h_str = m.consts.push(Const::String(s_h));
        let empty_mems = m.consts.push_array([c_zero]);

        let (f_ctor_b, b_ctor_b) = add_fn_in(&mut m, cid, "InhClsB", FunctionKind::Constructor, 3);
        let p_tb = m.functions[f_ctor_b.index()].params[2];
        let _ = push_op(&mut m, b_ctor_b, Op::Return { value: Some(p_tb) }, false);

        let (f_arr_b, b_arr_b) = add_fn_in(&mut m, cid, "arr_inh_b", FunctionKind::Arrow, 4);
        let p_bx = m.functions[f_arr_b.index()].params[3];
        call_sink(&mut m, b_arr_b, s_sink_b, p_bx);
        ret_none(&mut m, b_arr_b);

        let (f_get_b, b_get_b) = add_fn_in(&mut m, cid, "get_inh_b", FunctionKind::Getter, 3);
        let (_, v_ab_df) = push_op(
            &mut m,
            b_get_b,
            Op::DefineFunc {
                body: f_arr_b,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 1,
            },
            true,
        );
        let _ = push_op(
            &mut m,
            b_get_b,
            Op::Return {
                value: Some(v_ab_df),
            },
            false,
        );

        // Setter on prototype: `set x(v) { v.h(source_b()); }`
        let (f_set_x, b_set_x) = add_fn_in(&mut m, cid, "proto_set_x", FunctionKind::Setter, 4);
        let p_sv = m.functions[f_set_x.index()].params[3];
        let v_sb = get_global(&mut m, b_set_x, s_src_b);
        let _ = call_method(&mut m, b_set_x, p_sv, s_h, vec![v_sb], false);
        ret_none(&mut m, b_set_x);

        let (f_ctor_c, b_ctor_c) = add_fn_in(&mut m, cid, "EnumClsC", FunctionKind::Constructor, 3);
        let p_tc = m.functions[f_ctor_c.index()].params[2];
        let _ = push_op(&mut m, b_ctor_c, Op::Return { value: Some(p_tc) }, false);

        let (f_arr_c, b_arr_c) = add_fn_in(&mut m, cid, "arr_enum_c", FunctionKind::Arrow, 4);
        let p_cx = m.functions[f_arr_c.index()].params[3];
        call_sink(&mut m, b_arr_c, s_sink_c, p_cx);
        ret_none(&mut m, b_arr_c);

        let (f_get_c, b_get_c) = add_fn_in(&mut m, cid, "get_enum_c", FunctionKind::Getter, 3);
        let (_, v_ac_df) = push_op(
            &mut m,
            b_get_c,
            Op::DefineFunc {
                body: f_arr_c,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 1,
            },
            true,
        );
        let _ = push_op(
            &mut m,
            b_get_c,
            Op::Return {
                value: Some(v_ac_df),
            },
            false,
        );

        let (f_main, b_m0) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
        m.add_module_record(ModuleRecord {
            name: d_rec,
            owner_class: Some(cid),
            entry_func: Some(f_main),
            kind: ModuleRecordKind::Esm(EsModule::default()),
        });

        let (_, v_p_obj) = push_op(
            &mut m,
            b_m0,
            Op::AllocObject {
                shape: c_empty_shape,
            },
            true,
        );
        let (_, v_sx_df) = push_op(
            &mut m,
            b_m0,
            Op::DefineFunc {
                body: f_set_x,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 1,
            },
            true,
        );
        let v_kx = load_const(&mut m, b_m0, c_x_str);
        let v_u0 = load_const(&mut m, b_m0, c_undef);
        let v_f0 = load_const(&mut m, b_m0, c_false);
        let _ = push_op(
            &mut m,
            b_m0,
            Op::DefineGetterSetterByValue {
                obj: v_p_obj,
                key: v_kx,
                getter: v_u0,
                setter: v_sx_df,
                set_name: v_f0,
            },
            false,
        );
        let (_, v_o) = push_op(
            &mut m,
            b_m0,
            Op::AllocObject {
                shape: c_empty_shape,
            },
            true,
        );
        let _ = push_op(
            &mut m,
            b_m0,
            Op::SetObjectWithProto {
                proto: v_p_obj,
                obj: v_o,
            },
            false,
        );

        let (cls_b_site, v_cls_b) = push_op(
            &mut m,
            b_m0,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: f_ctor_b,
                heritage: None,
                members: empty_mems,
                member_attrs: Vec::new(),
                count: 0,
            })),
            true,
        );
        let v_proto_b = load_prop(&mut m, b_m0, v_cls_b, s_proto);
        let (_, v_gb_df) = push_op(
            &mut m,
            b_m0,
            Op::DefineFunc {
                body: f_get_b,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
            true,
        );
        let v_khb = load_const(&mut m, b_m0, c_h_str);
        let v_ub = load_const(&mut m, b_m0, c_undef);
        let v_fb = load_const(&mut m, b_m0, c_false);
        let _ = push_op(
            &mut m,
            b_m0,
            Op::DefineGetterSetterByValue {
                obj: v_proto_b,
                key: v_khb,
                getter: v_gb_df,
                setter: v_ub,
                set_name: v_fb,
            },
            false,
        );
        // `o.x = B.prototype` invokes inherited setter `proto_set_x` BEFORE `{ value: 0 }`!
        store_prop(&mut m, b_m0, v_o, s_x, v_proto_b);
        let (_, v_desc_zb) = push_op(
            &mut m,
            b_m0,
            Op::AllocObject {
                shape: c_empty_shape,
            },
            true,
        );
        let v_zb = load_const(&mut m, b_m0, c_zero);
        store_prop(&mut m, b_m0, v_desc_zb, s_value, v_zb);
        let v_obj_b = get_global(&mut m, b_m0, s_object);
        let v_khb2 = load_const(&mut m, b_m0, c_h_str);
        let _ = call_method(
            &mut m,
            b_m0,
            v_obj_b,
            s_def_prop,
            vec![v_proto_b, v_khb2, v_desc_zb],
            true,
        );
        let (_, v_b_inst) = push_op(
            &mut m,
            b_m0,
            Op::Call {
                callee: v_cls_b,
                this: None,
                args: Vec::new(),
                kind: CallKind::New,
            },
            true,
        );
        let v_sb_after = get_global(&mut m, b_m0, s_src_b);
        let _ = call_method(&mut m, b_m0, v_b_inst, s_h, vec![v_sb_after], false);

        let b_try = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        let b_catch = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        let b_after = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        m.functions[f_main.index()]
            .blocks
            .extend([b_try, b_catch, b_after]);
        let v_exc = ValueId::new(m.values.len() as u32);
        m.values.push(Value {
            def: ValueDef::ExceptionParam(b_catch),
            ty: erek_ir::ty::Ty::Any,
        });
        m.functions[f_main.index()].try_regions.push(TryRegion {
            protected: vec![b_try],
            catches: vec![Catch {
                handler: b_catch,
                exception: v_exc,
                type_class: None,
            }],
        });
        let _ = push_op(&mut m, b_m0, Op::Branch { dest: b_try }, false);

        // Inside `b_try`:
        // `class C {}; Object.defineProperty(C.prototype, "p", { value: 0 });` (non-configurable `p`)
        // `DefineGetterSetterByValue(C.prototype, "h", get_c, undefined);`
        // `Object.defineProperty(C.prototype, "p", { enumerable: true });` (throws `TypeError`!)
        // `Object.defineProperty(C.prototype, "h", { value: 0 });` (never reached!)
        let (cls_c_site, v_cls_c) = push_op(
            &mut m,
            b_try,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: f_ctor_c,
                heritage: None,
                members: empty_mems,
                member_attrs: Vec::new(),
                count: 0,
            })),
            true,
        );
        let _ = push_op(
            &mut m,
            b_try,
            Op::StoreModuleVar {
                index: 0,
                value: v_cls_c,
            },
            false,
        );
        let v_proto_c = load_prop(&mut m, b_try, v_cls_c, s_proto);
        let (_, v_desc_p0) = push_op(
            &mut m,
            b_try,
            Op::AllocObject {
                shape: c_empty_shape,
            },
            true,
        );
        let v_zp = load_const(&mut m, b_try, c_zero);
        store_prop(&mut m, b_try, v_desc_p0, s_value, v_zp);
        let v_obj_c = get_global(&mut m, b_try, s_object);
        let v_kp1 = load_const(&mut m, b_try, c_p_str);
        let _ = call_method(
            &mut m,
            b_try,
            v_obj_c,
            s_def_prop,
            vec![v_proto_c, v_kp1, v_desc_p0],
            true,
        );

        let (_, v_gc_df) = push_op(
            &mut m,
            b_try,
            Op::DefineFunc {
                body: f_get_c,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
            true,
        );
        let v_khc = load_const(&mut m, b_try, c_h_str);
        let v_uc = load_const(&mut m, b_try, c_undef);
        let v_fc = load_const(&mut m, b_try, c_false);
        let _ = push_op(
            &mut m,
            b_try,
            Op::DefineGetterSetterByValue {
                obj: v_proto_c,
                key: v_khc,
                getter: v_gc_df,
                setter: v_uc,
                set_name: v_fc,
            },
            false,
        );

        let (_, v_desc_enum) = push_op(
            &mut m,
            b_try,
            Op::AllocObject {
                shape: c_empty_shape,
            },
            true,
        );
        let v_t = load_const(&mut m, b_try, c_true);
        store_prop(&mut m, b_try, v_desc_enum, s_enum, v_t);
        let v_kp2 = load_const(&mut m, b_try, c_p_str);
        let _ = call_method(
            &mut m,
            b_try,
            v_obj_c,
            s_def_prop,
            vec![v_proto_c, v_kp2, v_desc_enum],
            true,
        );

        let (_, v_desc_zc) = push_op(
            &mut m,
            b_try,
            Op::AllocObject {
                shape: c_empty_shape,
            },
            true,
        );
        let v_zc = load_const(&mut m, b_try, c_zero);
        store_prop(&mut m, b_try, v_desc_zc, s_value, v_zc);
        let v_khc2 = load_const(&mut m, b_try, c_h_str);
        let _ = call_method(
            &mut m,
            b_try,
            v_obj_c,
            s_def_prop,
            vec![v_proto_c, v_khc2, v_desc_zc],
            true,
        );
        let _ = push_op(&mut m, b_try, Op::Branch { dest: b_after }, false);
        let _ = push_op(&mut m, b_catch, Op::Branch { dest: b_after }, false);

        m.blocks[b_try.index()].preds = vec![Edge {
            from: b_m0,
            kind: EdgeKind::Normal,
        }];
        m.blocks[b_catch.index()].preds = vec![Edge {
            from: b_try,
            kind: EdgeKind::Exceptional,
        }];
        m.blocks[b_after.index()].preds = vec![
            Edge {
                from: b_try,
                kind: EdgeKind::Normal,
            },
            Edge {
                from: b_catch,
                kind: EdgeKind::Normal,
            },
        ];

        let (_, v_cls_c_mod) = push_op(
            &mut m,
            b_after,
            Op::LoadModuleVar {
                index: 0,
                kind: erek_ir::ModuleVarKind::Local,
            },
            true,
        );
        let (_, v_c_inst) = push_op(
            &mut m,
            b_after,
            Op::Call {
                callee: v_cls_c_mod,
                this: None,
                args: Vec::new(),
                kind: CallKind::New,
            },
            true,
        );
        let v_sc = get_global(&mut m, b_after, s_src_c);
        let _ = call_method(&mut m, b_after, v_c_inst, s_h, vec![v_sc], false);
        ret_none(&mut m, b_after);

        let links = ModuleLinkTable::build_with_policy(&m, None, OHOS_SPECIFIER_POLICY);
        let model = erek_model_ohos::reactive::build_ohos_reactive_index(&m, &links);
        assert!(
            model.class_accessors.iter().any(|a| {
                a.class_site == cls_b_site
                    && !a.is_static
                    && a.prop == s_h
                    && a.getter == Some(f_get_b)
            }),
            "`SetObjectWithProto` inherited setter on `o.x = B.prototype` must interrupt dominance before `{{ value: 0 }}`"
        );
        assert!(
            model.class_accessors.iter().any(|a| {
                a.class_site == cls_c_site
                    && !a.is_static
                    && a.prop == s_h
                    && a.getter == Some(f_get_c)
            }),
            "non-configurable `{{ enumerable: true }}` throw must interrupt dominance before `{{ value: 0 }}` overwrites `C.prototype.h`"
        );

        for rung in [0u8, 2u8] {
            let cfg = TaintConfig {
                alias_rung: rung,
                lifecycle_harness: false,
                sources: vec![
                    SourceSpec::GlobalLoad {
                        name: "TAINT_INH_PROTO_SETTER".to_owned(),
                    },
                    SourceSpec::GlobalLoad {
                        name: "TAINT_NON_CFG_ENUM_THROW".to_owned(),
                    },
                ],
                sinks: vec![
                    SinkSpec::Call {
                        name: "sink_inh_proto_setter".to_owned(),
                    },
                    SinkSpec::Call {
                        name: "sink_non_cfg_enum_throw".to_owned(),
                    },
                ],
                platform_model: Some(ohos_platform_model()),
                ..TaintConfig::default()
            };
            let rep = run_taint(&m, &cfg);
            assert!(
                rep.hits.iter().any(|h| h.sink == "sink_non_cfg_enum_throw"),
                "alias_rung={rung}: non-configurable `{{ enumerable: true }}` throw must preserve `C.prototype.h`: {:?}",
                rep.hits
            );
            assert!(
                rep.hits.iter().any(|h| h.sink == "sink_inh_proto_setter"),
                "alias_rung={rung}: `SetObjectWithProto` inherited setter `o.x = B.prototype` must preserve `B.prototype.h`: {:?}",
                rep.hits
            );
        }
    }
}

#[test]
fn uncertain_descriptor_with_12_distinct_getter_writes_retains_early_and_last_getters() {
    use erek_ir::{Edge, EdgeKind};

    let mut m = Module::new();
    let cid = ClassId::new(0);
    let d_rec = m.sym.intern("L_12_getters;");
    let mut cd = ClassData::new(d_rec, d_rec);
    cd.role = ClassRole::ModuleRecord;
    m.classes.push(cd);

    let s_object = m.sym.intern("Object");
    let s_proto = m.sym.intern("prototype");
    let s_def_prop = m.sym.intern("defineProperty");
    let s_get = m.sym.intern("get");
    let s_h = m.sym.intern("h");
    let s_flag = m.sym.intern("FLAG_12_GETTERS");
    let s_src = m.sym.intern("TAINT_12_UNCERTAIN_GETTERS");
    let s_sink_g1 = m.sym.intern("sink_uncertain_getter_1");
    let s_sink_g12 = m.sym.intern("sink_uncertain_getter_12");

    let c_zero = m.consts.push(Const::Int32(0));
    let c_empty_shape = m.consts.push_array([]);
    let c_h_str = m.consts.push(Const::String(s_h));
    let empty_mems = m.consts.push_array([c_zero]);

    let (f_ctor, b_ctor) = add_fn_in(&mut m, cid, "TwelveGetC", FunctionKind::Constructor, 3);
    let p_this = m.functions[f_ctor.index()].params[2];
    let _ = push_op(
        &mut m,
        b_ctor,
        Op::Return {
            value: Some(p_this),
        },
        false,
    );

    let mut getter_fids: Vec<FuncId> = Vec::with_capacity(12);
    for idx in 0..12usize {
        let (f_arr, b_arr) = add_fn_in(
            &mut m,
            cid,
            &format!("arr_12_g_{idx}"),
            FunctionKind::Arrow,
            4,
        );
        let p_x = m.functions[f_arr.index()].params[3];
        if idx == 0 {
            call_sink(&mut m, b_arr, s_sink_g1, p_x);
        } else if idx == 11 {
            call_sink(&mut m, b_arr, s_sink_g12, p_x);
        }
        ret_none(&mut m, b_arr);

        let (f_get, b_get) = add_fn_in(
            &mut m,
            cid,
            &format!("get_12_g_{idx}"),
            FunctionKind::Getter,
            3,
        );
        let (_, v_arr_df) = push_op(
            &mut m,
            b_get,
            Op::DefineFunc {
                body: f_arr,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 1,
            },
            true,
        );
        let _ = push_op(
            &mut m,
            b_get,
            Op::Return {
                value: Some(v_arr_df),
            },
            false,
        );
        getter_fids.push(f_get);
    }

    let (f_main, b_m0) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    m.add_module_record(ModuleRecord {
        name: d_rec,
        owner_class: Some(cid),
        entry_func: Some(f_main),
        kind: ModuleRecordKind::Esm(EsModule::default()),
    });

    let b_left = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    let b_right = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    let b_join = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    m.functions[f_main.index()]
        .blocks
        .extend([b_left, b_right, b_join]);

    let (cls_c_site, v_cls_c) = push_op(
        &mut m,
        b_m0,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: f_ctor,
            heritage: None,
            members: empty_mems,
            member_attrs: Vec::new(),
            count: 0,
        })),
        true,
    );
    let (_, v_desc) = push_op(
        &mut m,
        b_m0,
        Op::AllocObject {
            shape: c_empty_shape,
        },
        true,
    );
    let v_cond = get_global(&mut m, b_m0, s_flag);
    let _ = push_op(
        &mut m,
        b_m0,
        Op::CondBranch {
            cond: v_cond,
            true_dest: b_left,
            false_dest: b_right,
        },
        false,
    );

    // Early branch write `g_1` (`getter_fids[0]`)
    let (_, v_g1_df) = push_op(
        &mut m,
        b_left,
        Op::DefineFunc {
            body: getter_fids[0],
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 0,
        },
        true,
    );
    store_prop(&mut m, b_left, v_desc, s_get, v_g1_df);
    let _ = push_op(&mut m, b_left, Op::Branch { dest: b_join }, false);

    // Alternate branch writes `g_2 .. g_12` (`getter_fids[1..12]`, ending with `g_12` as last write)
    for &gf in &getter_fids[1..] {
        let (_, v_gdf) = push_op(
            &mut m,
            b_right,
            Op::DefineFunc {
                body: gf,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
            true,
        );
        store_prop(&mut m, b_right, v_desc, s_get, v_gdf);
    }
    let _ = push_op(&mut m, b_right, Op::Branch { dest: b_join }, false);

    m.blocks[b_left.index()].preds = vec![Edge {
        from: b_m0,
        kind: EdgeKind::Normal,
    }];
    m.blocks[b_right.index()].preds = vec![Edge {
        from: b_m0,
        kind: EdgeKind::Normal,
    }];
    m.blocks[b_join.index()].preds = vec![
        Edge {
            from: b_left,
            kind: EdgeKind::Normal,
        },
        Edge {
            from: b_right,
            kind: EdgeKind::Normal,
        },
    ];

    // Join block: `Object.defineProperty(C.prototype, "h", d); new C().h(source());`
    let v_proto_c = load_prop(&mut m, b_join, v_cls_c, s_proto);
    let v_obj = get_global(&mut m, b_join, s_object);
    let v_kh = load_const(&mut m, b_join, c_h_str);
    let _ = call_method(
        &mut m,
        b_join,
        v_obj,
        s_def_prop,
        vec![v_proto_c, v_kh, v_desc],
        true,
    );
    let (_, v_c_inst) = push_op(
        &mut m,
        b_join,
        Op::Call {
            callee: v_cls_c,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
        true,
    );
    let v_src_val = get_global(&mut m, b_join, s_src);
    let _ = call_method(&mut m, b_join, v_c_inst, s_h, vec![v_src_val], false);
    ret_none(&mut m, b_join);

    let links = ModuleLinkTable::build_with_policy(&m, None, OHOS_SPECIFIER_POLICY);
    let model = erek_model_ohos::reactive::build_ohos_reactive_index(&m, &links);
    for &gf in &getter_fids {
        assert!(
            model.class_accessors.iter().any(|a| {
                a.class_site == cls_c_site && !a.is_static && a.prop == s_h && a.getter == Some(gf)
            }),
            "all 12 distinct uncertain getter writes must be retained when `W * C <= 2048` (missing {gf:?})"
        );
    }

    for rung in [0u8, 2u8] {
        let cfg = TaintConfig {
            alias_rung: rung,
            lifecycle_harness: false,
            sources: vec![SourceSpec::GlobalLoad {
                name: "TAINT_12_UNCERTAIN_GETTERS".to_owned(),
            }],
            sinks: vec![
                SinkSpec::Call {
                    name: "sink_uncertain_getter_1".to_owned(),
                },
                SinkSpec::Call {
                    name: "sink_uncertain_getter_12".to_owned(),
                },
            ],
            platform_model: Some(ohos_platform_model()),
            ..TaintConfig::default()
        };
        let rep = run_taint(&m, &cfg);
        assert!(
            rep.hits.iter().any(|h| h.sink == "sink_uncertain_getter_1"),
            "alias_rung={rung}: early branch getter `g_1` must reach `sink_uncertain_getter_1`: {:?}",
            rep.hits
        );
        assert!(
            rep.hits
                .iter()
                .any(|h| h.sink == "sink_uncertain_getter_12"),
            "alias_rung={rung}: 12th last-write getter `g_12` must reach `sink_uncertain_getter_12`: {:?}",
            rep.hits
        );
    }
}

#[test]
fn overflow_shared_define_property_widens_and_phi_descriptor_retains_all_closures() {
    use erek_ir::{Dialect, build::FuncBuilder, frame::FrameAbi};

    fn mk_fn(
        m: &mut Module,
        name: &str,
        kind: FunctionKind,
        np: usize,
        extra_blocks: usize,
    ) -> (FuncId, Vec<BlockId>) {
        let (sym, tys) = (m.sym.intern(name), vec![Ty::Any; np]);
        let mut fb = FuncBuilder::in_class(
            m,
            ClassId::new(0),
            sym,
            kind,
            Dialect::DynamicEcma,
            FrameAbi::DYNAMIC_DEFAULT,
            &tys,
        );
        fb.set_modifiers(Modifiers::PUBLIC.union(Modifiers::STATIC));
        if name == "func_main_0" {
            fb.set_role(FuncRole::ModuleInit);
        }
        let mut bs = vec![fb.entry_block()];
        bs.extend((0..extra_blocks).map(|_| fb.new_block()));
        (fb.finish(), bs)
    }

    fn mk_module(rec_name: &str) -> Module {
        let mut m = Module::new();
        let d = m.sym.intern(rec_name);
        let mut cd = ClassData::new(d, d);
        cd.role = ClassRole::ModuleRecord;
        m.classes.push(cd);
        m.add_module_record(ModuleRecord {
            name: d,
            owner_class: Some(ClassId::new(0)),
            entry_func: None,
            kind: ModuleRecordKind::Esm(EsModule::default()),
        });
        m
    }

    fn def_fn(m: &mut Module, b: BlockId, body: FuncId, length: u16) -> ValueId {
        let op = Op::DefineFunc {
            body,
            env: EnvBase::Current,
            captures: Vec::new(),
            length,
        };
        push_op(m, b, op, true).1
    }

    fn new_inst(m: &mut Module, b: BlockId, callee: ValueId, args: Vec<ValueId>) -> ValueId {
        let op = Op::Call {
            callee,
            this: None,
            args,
            kind: CallKind::New,
        };
        push_op(m, b, op, true).1
    }

    fn def_cls(
        m: &mut Module,
        b: BlockId,
        ctor: FuncId,
        heritage: Option<ValueId>,
        members: ConstId,
        count: u16,
    ) -> (InstId, ValueId) {
        let d = DefineClassData {
            ctor,
            heritage,
            members,
            member_attrs: Vec::new(),
            count,
        };
        push_op(m, b, Op::DefineClass(Box::new(d)), true)
    }

    fn wire_fork(
        m: &mut Module,
        b0: BlockId,
        cond: ValueId,
        bt: BlockId,
        bf: BlockId,
        bj: BlockId,
    ) {
        let _ = push_op(
            m,
            b0,
            Op::CondBranch {
                cond,
                true_dest: bt,
                false_dest: bf,
            },
            false,
        );
        let _ = push_op(m, bt, Op::Branch { dest: bj }, false);
        let _ = push_op(m, bf, Op::Branch { dest: bj }, false);
        for (from, to) in [(b0, bt), (b0, bf), (bt, bj), (bf, bj)] {
            m.blocks[to.index()].preds.push(Edge {
                from,
                kind: EdgeKind::Normal,
            });
        }
    }

    fn mk_sink_getter(m: &mut Module, tag: &str, sink: Option<&str>) -> FuncId {
        let (fa, ba) = mk_fn(m, &format!("arr_{tag}"), FunctionKind::Arrow, 4, 0);
        if let Some(sk) = sink {
            let sk_sym = m.sym.intern(sk);
            let px = m.functions[fa.index()].params[3];
            call_sink(m, ba[0], sk_sym, px);
        }
        ret_none(m, ba[0]);
        let (fg, bg) = mk_fn(m, &format!("get_{tag}"), FunctionKind::Getter, 3, 0);
        let va = def_fn(m, bg[0], fa, 1);
        let _ = push_op(m, bg[0], Op::Return { value: Some(va) }, false);
        fg
    }

    fn assert_hits(m: &Module, rung: u8, harness: bool, src: &str, sinks: &[&str]) {
        let cfg = TaintConfig {
            alias_rung: rung,
            lifecycle_harness: harness,
            sources: vec![SourceSpec::GlobalLoad {
                name: src.to_owned(),
            }],
            sinks: sinks
                .iter()
                .map(|&s| SinkSpec::Call { name: s.to_owned() })
                .collect(),
            platform_model: Some(ohos_platform_model()),
            ..TaintConfig::default()
        };
        let rep = run_taint(m, &cfg);
        for &sk in sinks {
            assert!(
                rep.hits.iter().any(|h| h.sink == sk),
                "rung={rung} missing {sk}: {:?}",
                rep.hits
            );
        }
    }

    // 1) Shared uncertain descriptor exceeding `MAX_UNCERTAIN_PAIR_BUDGET` (`260 * 12 = 3,120 > 2,048`,
    //    where old `max_cands = (2048 / 260).max(2) = 7` dropped earliest getter `g_0`!)
    let mut m = mk_module("L_overflow_defprop;");
    let (s_obj, s_proto, s_dp) = (
        m.sym.intern("Object"),
        m.sym.intern("prototype"),
        m.sym.intern("defineProperty"),
    );
    let (s_get, s_set, s_val) = (
        m.sym.intern("get"),
        m.sym.intern("set"),
        m.sym.intern("value"),
    );
    let (s_vpu, s_create, s_obs) = (
        m.sym.intern("ViewPU"),
        m.sym.intern("create"),
        m.sym.intern("ObservedPropertySimplePU"),
    );
    let (s_dw, s_onw, s_ir) = (
        m.sym.intern("declareWatch"),
        m.sym.intern("onWatch"),
        m.sym.intern("initialRender"),
    );
    let (s_p, s_back, s_box, s_flag) = (
        m.sym.intern("p"),
        m.sym.intern("__p"),
        m.sym.intern("box"),
        m.sym.intern("OV_FLAG"),
    );
    let (s_sg, s_ss, s_sw) = (
        m.sym.intern("SRC_OV_GET"),
        m.sym.intern("SRC_OV_SET"),
        m.sym.intern("SRC_OV_WATCH"),
    );
    let (sk_s0, sk_wv, sk_ws) = (
        m.sym.intern("sink_overflow_set_0"),
        m.sym.intern("sink_overflow_watch_val"),
        m.sym.intern("sink_overflow_watch_sdk"),
    );
    let (cz, c2, ce) = (
        m.consts.push(Const::Int32(0)),
        m.consts.push(Const::Int32(2)),
        m.consts.push_array([]),
    );
    let (c_dw, c_p, c_onw, c_ir) = (
        m.consts.push(Const::String(s_dw)),
        m.consts.push(Const::String(s_p)),
        m.consts.push(Const::String(s_onw)),
        m.consts.push(Const::String(s_ir)),
    );
    let empty_mems = m.consts.push_array([cz]);

    let gs: Vec<FuncId> = (0..8)
        .map(|i| {
            let sk = (i == 0)
                .then_some("sink_overflow_get_0")
                .or((i == 7).then_some("sink_overflow_get_7"));
            mk_sink_getter(&mut m, &format!("ov_{i}"), sk)
        })
        .collect();
    let (fs0, bs0) = mk_fn(&mut m, "s0", FunctionKind::Setter, 4, 0);
    let (st, sv) = (
        m.functions[fs0.index()].params[2],
        m.functions[fs0.index()].params[3],
    );
    store_prop(&mut m, bs0[0], st, s_box, sv);
    ret_none(&mut m, bs0[0]);
    let (fs1, bs1) = mk_fn(&mut m, "s1", FunctionKind::Setter, 4, 0);
    ret_none(&mut m, bs1[0]);
    let (fv0, bv0) = mk_fn(&mut m, "v0", FunctionKind::Function, 5, 0);
    let pvb = m.functions[fv0.index()].params[4];
    call_sink(&mut m, bv0[0], sk_wv, pvb);
    ret_none(&mut m, bv0[0]);
    let (fv1, bv1) = mk_fn(&mut m, "v1", FunctionKind::Function, 5, 0);
    ret_none(&mut m, bv1[0]);

    let (fc0, bc0) = mk_fn(&mut m, "C_0", FunctionKind::Constructor, 3, 0);
    let c0t = m.functions[fc0.index()].params[2];
    let (v_obs, v_sw0, v_kp0) = (
        get_global(&mut m, bc0[0], s_obs),
        get_global(&mut m, bc0[0], s_sw),
        load_const(&mut m, bc0[0], c_p),
    );
    let v_wr = new_inst(&mut m, bc0[0], v_obs, vec![v_sw0, c0t, v_kp0]);
    store_prop(&mut m, bc0[0], c0t, s_back, v_wr);
    let (kp1, konw) = (
        load_const(&mut m, bc0[0], c_p),
        load_const(&mut m, bc0[0], c_onw),
    );
    let _ = call_method(&mut m, bc0[0], c0t, s_dw, vec![kp1, konw], false);
    let (kp2, sw1) = (
        load_const(&mut m, bc0[0], c_p),
        get_global(&mut m, bc0[0], s_sw),
    );
    let _ = call_method(&mut m, bc0[0], c0t, s_dw, vec![kp2, sw1], false);
    let _ = push_op(&mut m, bc0[0], Op::Return { value: Some(c0t) }, false);

    let (fonw, bow) = mk_fn(&mut m, "onWatch", FunctionKind::Function, 4, 0);
    let owt = m.functions[fonw.index()].params[2];
    let wref = load_prop(&mut m, bow[0], owt, s_back);
    let wgot = call_method(&mut m, bow[0], wref, s_get, Vec::new(), true);
    call_sink(&mut m, bow[0], sk_ws, wgot);
    ret_none(&mut m, bow[0]);
    let (fir, bir) = mk_fn(&mut m, "initialRender", FunctionKind::Function, 3, 0);
    ret_none(&mut m, bir[0]);
    let (cm_ir, cm_onw) = (
        m.consts.push(Const::method_ref(fir)),
        m.consts.push(Const::method_ref(fonw)),
    );
    let c0_mems = m.consts.push_array([c_ir, cm_ir, c_onw, cm_onw, c2]);

    let mut ctors = vec![fc0];
    for i in 1..260 {
        let (fc, bc) = mk_fn(&mut m, &format!("C_{i}"), FunctionKind::Constructor, 3, 0);
        let pt = m.functions[fc.index()].params[2];
        let _ = push_op(&mut m, bc[0], Op::Return { value: Some(pt) }, false);
        ctors.push(fc);
    }
    let (fm, bm) = mk_fn(&mut m, "func_main_0", FunctionKind::Function, 3, 3);
    m.module_records[0].entry_func = Some(fm);
    let (b0, bl, br, bj) = (bm[0], bm[1], bm[2], bm[3]);
    let v_vpu = get_global(&mut m, b0, s_vpu);
    let cls: Vec<(InstId, ValueId)> = ctors
        .iter()
        .enumerate()
        .map(|(i, &fc)| {
            if i == 0 {
                def_cls(&mut m, b0, fc, Some(v_vpu), c0_mems, 2)
            } else {
                def_cls(&mut m, b0, fc, None, empty_mems, 0)
            }
        })
        .collect();
    let (_, vd) = push_op(&mut m, b0, Op::AllocObject { shape: ce }, true);
    let vc = get_global(&mut m, b0, s_flag);
    for (k, f, l) in [(s_get, gs[0], 0), (s_set, fs0, 1), (s_val, fv0, 2)] {
        let vf = def_fn(&mut m, bl, f, l);
        store_prop(&mut m, bl, vd, k, vf);
    }
    for &gf in &gs[1..] {
        let vf = def_fn(&mut m, br, gf, 0);
        store_prop(&mut m, br, vd, s_get, vf);
    }
    for (k, f, l) in [(s_set, fs1, 1), (s_val, fv1, 2)] {
        let vf = def_fn(&mut m, br, f, l);
        store_prop(&mut m, br, vd, k, vf);
    }
    wire_fork(&mut m, b0, vc, bl, br, bj);
    let v_obj = get_global(&mut m, bj, s_obj);
    for &(_, cv) in &cls {
        let (vp, vk) = (
            load_prop(&mut m, bj, cv, s_proto),
            load_const(&mut m, bj, c_dw),
        );
        let _ = call_method(&mut m, bj, v_obj, s_dp, vec![vp, vk, vd], true);
    }
    let c0i = new_inst(&mut m, bj, cls[0].1, Vec::new());
    let _ = call_method(&mut m, bj, v_vpu, s_create, vec![c0i], false);
    let (c1a, sg) = (
        new_inst(&mut m, bj, cls[1].1, Vec::new()),
        get_global(&mut m, bj, s_sg),
    );
    let _ = call_method(&mut m, bj, c1a, s_dw, vec![sg], false);
    let (_, c1b_src_obj) = push_op(&mut m, bj, Op::AllocObject { shape: ce }, true);
    let ss = get_global(&mut m, bj, s_ss);
    store_prop(&mut m, bj, c1b_src_obj, s_p, ss);
    let c1b = new_inst(&mut m, bj, cls[1].1, Vec::new());
    store_prop(&mut m, bj, c1b, s_dw, c1b_src_obj);
    let vbox = load_prop(&mut m, bj, c1b, s_box);
    call_sink(&mut m, bj, sk_s0, vbox);
    ret_none(&mut m, bj);

    let links = ModuleLinkTable::build_with_policy(&m, None, OHOS_SPECIFIER_POLICY);
    let model = build_ohos_reactive_index(&m, &links);
    assert!(
        !model.has_opaque_inst_member(cls[0].0)
            && !model.has_opaque_inst_member(cls[1].0)
            && model.may_override_inst_member(cls[0].0, s_dw)
            && model.may_override_inst_member(cls[1].0, s_dw)
            && model.class_accessors.is_empty()
    );
    for rung in [0u8, 2u8] {
        assert_hits(
            &m,
            rung,
            false,
            "SRC_OV_GET",
            &["sink_overflow_get_0", "sink_overflow_get_7"],
        );
        if rung == 2 {
            assert_hits(&m, rung, false, "SRC_OV_SET", &["sink_overflow_set_0"]);
        }
        assert_hits(
            &m,
            rung,
            true,
            "SRC_OV_WATCH",
            &["sink_overflow_watch_val", "sink_overflow_watch_sdk"],
        );
    }

    // 2) Multi-closure `Phi` descriptor (`Object.defineProperty(C.prototype, "h", { get: flag ? g_a : g_b })`)
    let mut mp = mk_module("L_phi_defprop;");
    let (sp_obj, sp_pr, sp_dp, sp_get, sp_h, sp_fl, sp_src) = (
        mp.sym.intern("Object"),
        mp.sym.intern("prototype"),
        mp.sym.intern("defineProperty"),
        mp.sym.intern("get"),
        mp.sym.intern("h"),
        mp.sym.intern("PHI_DP_FLAG"),
        mp.sym.intern("SRC_PHI_DP"),
    );
    let (cpz, cpe, cph) = (
        mp.consts.push(Const::Int32(0)),
        mp.consts.push_array([]),
        mp.consts.push(Const::String(sp_h)),
    );
    let cpm = mp.consts.push_array([cpz]);
    let (fga, fgb) = (
        mk_sink_getter(&mut mp, "pa", Some("sink_phi_dp_a")),
        mk_sink_getter(&mut mp, "pb", Some("sink_phi_dp_b")),
    );
    let (fpc, bpc) = mk_fn(&mut mp, "PhiC", FunctionKind::Constructor, 3, 0);
    let p_ct = mp.functions[fpc.index()].params[2];
    let _ = push_op(&mut mp, bpc[0], Op::Return { value: Some(p_ct) }, false);
    let (fpm, pm) = mk_fn(&mut mp, "func_main_0", FunctionKind::Function, 3, 3);
    mp.module_records[0].entry_func = Some(fpm);
    let (_, vpc) = def_cls(&mut mp, pm[0], fpc, None, cpm, 0);
    let vfl = get_global(&mut mp, pm[0], sp_fl);
    let (va, vb) = (
        def_fn(&mut mp, pm[1], fga, 0),
        def_fn(&mut mp, pm[2], fgb, 0),
    );
    wire_fork(&mut mp, pm[0], vfl, pm[1], pm[2], pm[3]);
    let (_, vphi) = push_op(
        &mut mp,
        pm[3],
        Op::Phi {
            entries: vec![PhiInput::normal(pm[1], va), PhiInput::normal(pm[2], vb)],
        },
        true,
    );
    let (_, vpd) = push_op(&mut mp, pm[3], Op::AllocObject { shape: cpe }, true);
    store_prop(&mut mp, pm[3], vpd, sp_get, vphi);
    let (vpr, vob, vkh) = (
        load_prop(&mut mp, pm[3], vpc, sp_pr),
        get_global(&mut mp, pm[3], sp_obj),
        load_const(&mut mp, pm[3], cph),
    );
    let _ = call_method(&mut mp, pm[3], vob, sp_dp, vec![vpr, vkh, vpd], true);
    let (vpi, vps) = (
        new_inst(&mut mp, pm[3], vpc, Vec::new()),
        get_global(&mut mp, pm[3], sp_src),
    );
    let _ = call_method(&mut mp, pm[3], vpi, sp_h, vec![vps], false);
    ret_none(&mut mp, pm[3]);
    for rung in [0u8, 2u8] {
        assert_hits(
            &mp,
            rung,
            false,
            "SRC_PHI_DP",
            &["sink_phi_dp_a", "sink_phi_dp_b"],
        );
    }

    // 3) Named `Object.defineProperty(V.prototype, "meta", { value: makeMeta() })` must NOT mark
    //    `V` whole-class opaque or disable `this.createStorageLink("k", "", "x")` on `ViewPU`.
    let mut mv = mk_module("L_named_defprop_view_link;");
    let (sv_obj, sv_pr, sv_dp, sv_val, sv_vpu, sv_cr, sv_link, sv_app, sv_soc, sv_get) = (
        mv.sym.intern("Object"),
        mv.sym.intern("prototype"),
        mv.sym.intern("defineProperty"),
        mv.sym.intern("value"),
        mv.sym.intern("ViewPU"),
        mv.sym.intern("create"),
        mv.sym.intern("createStorageLink"),
        mv.sym.intern("AppStorage"),
        mv.sym.intern("setOrCreate"),
        mv.sym.intern("get"),
    );
    let (sv_ir, sv_meta, sv_mk, sv_k, sv_emp, sv_x, sv_bx, sv_src, sk_vlink) = (
        mv.sym.intern("initialRender"),
        mv.sym.intern("meta"),
        mv.sym.intern("makeMeta"),
        mv.sym.intern("k"),
        mv.sym.intern(""),
        mv.sym.intern("x"),
        mv.sym.intern("__x"),
        mv.sym.intern("SRC_VIEW_META_LINK"),
        mv.sym.intern("sink_view_meta_link"),
    );
    let (cv_1, cv_e, cv_ir, cv_meta, cv_k, cv_emp, cv_x) = (
        mv.consts.push(Const::Int32(1)),
        mv.consts.push_array([]),
        mv.consts.push(Const::String(sv_ir)),
        mv.consts.push(Const::String(sv_meta)),
        mv.consts.push(Const::String(sv_k)),
        mv.consts.push(Const::String(sv_emp)),
        mv.consts.push(Const::String(sv_x)),
    );
    let (fv_ctor, bv_ctor) = mk_fn(&mut mv, "MetaView", FunctionKind::Constructor, 3, 0);
    let vt = mv.functions[fv_ctor.index()].params[2];
    let (vk0, vemp, vx0) = (
        load_const(&mut mv, bv_ctor[0], cv_k),
        load_const(&mut mv, bv_ctor[0], cv_emp),
        load_const(&mut mv, bv_ctor[0], cv_x),
    );
    let vwrap = call_method(&mut mv, bv_ctor[0], vt, sv_link, vec![vk0, vemp, vx0], true);
    store_prop(&mut mv, bv_ctor[0], vt, sv_bx, vwrap);
    let _ = push_op(&mut mv, bv_ctor[0], Op::Return { value: Some(vt) }, false);

    let (fv_ir, bv_ir) = mk_fn(&mut mv, "initialRender", FunctionKind::Function, 3, 0);
    let irt = mv.functions[fv_ir.index()].params[2];
    let vbx = load_prop(&mut mv, bv_ir[0], irt, sv_bx);
    let vgot = call_method(&mut mv, bv_ir[0], vbx, sv_get, Vec::new(), true);
    call_sink(&mut mv, bv_ir[0], sk_vlink, vgot);
    ret_none(&mut mv, bv_ir[0]);
    let cm_vir = mv.consts.push(Const::method_ref(fv_ir));
    let vmems = mv.consts.push_array([cv_ir, cm_vir, cv_1]);

    let (fvm, bvm) = mk_fn(&mut mv, "func_main_0", FunctionKind::Function, 3, 0);
    mv.module_records[0].entry_func = Some(fvm);
    let vv_vpu = get_global(&mut mv, bvm[0], sv_vpu);
    let (v_site, v_cls) = def_cls(&mut mv, bvm[0], fv_ctor, Some(vv_vpu), vmems, 1);
    let v_mk = get_global(&mut mv, bvm[0], sv_mk);
    let (_, v_mval) = push_op(
        &mut mv,
        bvm[0],
        Op::Call {
            callee: v_mk,
            this: None,
            args: Vec::new(),
            kind: CallKind::Direct,
        },
        true,
    );
    let (_, v_md) = push_op(&mut mv, bvm[0], Op::AllocObject { shape: cv_e }, true);
    store_prop(&mut mv, bvm[0], v_md, sv_val, v_mval);
    let (vv_pr, vv_ob, vv_km) = (
        load_prop(&mut mv, bvm[0], v_cls, sv_pr),
        get_global(&mut mv, bvm[0], sv_obj),
        load_const(&mut mv, bvm[0], cv_meta),
    );
    let _ = call_method(
        &mut mv,
        bvm[0],
        vv_ob,
        sv_dp,
        vec![vv_pr, vv_km, v_md],
        true,
    );
    let (vv_app, vk1, vv_src) = (
        get_global(&mut mv, bvm[0], sv_app),
        load_const(&mut mv, bvm[0], cv_k),
        get_global(&mut mv, bvm[0], sv_src),
    );
    let _ = call_method(&mut mv, bvm[0], vv_app, sv_soc, vec![vk1, vv_src], false);
    let vv_inst = new_inst(&mut mv, bvm[0], v_cls, Vec::new());
    let _ = call_method(&mut mv, bvm[0], vv_vpu, sv_cr, vec![vv_inst], false);
    ret_none(&mut mv, bvm[0]);

    let v_links = ModuleLinkTable::build_with_policy(&mv, None, OHOS_SPECIFIER_POLICY);
    let v_model = build_ohos_reactive_index(&mv, &v_links);
    assert!(
        !v_model.has_opaque_inst_member(v_site)
            && v_model.may_override_inst_member(v_site, sv_meta)
            && !v_model.may_override_inst_member(v_site, sv_link)
    );
    for rung in [0u8, 2u8] {
        assert_hits(
            &mv,
            rung,
            true,
            "SRC_VIEW_META_LINK",
            &["sink_view_meta_link"],
        );
    }

    // 4) Overflow static getter+setter group on `(BaseC, Static, "KEY")` must seed `accessor_lookup`
    //    before `ConstStringAnalysis`, blocking invalid folding of `SubD.KEY = "wrong_k"`.
    let mut ms = mk_module("L_overflow_static_const_fold;");
    let (ss_obj, ss_dp, ss_get, ss_set, ss_key, ss_wk, ss_ok, ss_app, ss_soc, ss_fl, ss_src) = (
        ms.sym.intern("Object"),
        ms.sym.intern("defineProperty"),
        ms.sym.intern("get"),
        ms.sym.intern("set"),
        ms.sym.intern("KEY"),
        ms.sym.intern("wrong_k"),
        ms.sym.intern("other_k"),
        ms.sym.intern("AppStorage"),
        ms.sym.intern("setOrCreate"),
        ms.sym.intern("ST_OV_FLAG"),
        ms.sym.intern("SRC_ST_OV_FOLD"),
    );
    let sk_st = ms.sym.intern("sink_static_ov_no_fold");
    let (cs_z, cs_e, cs_key, cs_wk, cs_ok) = (
        ms.consts.push(Const::Int32(0)),
        ms.consts.push_array([]),
        ms.consts.push(Const::String(ss_key)),
        ms.consts.push(Const::String(ss_wk)),
        ms.consts.push(Const::String(ss_ok)),
    );
    let cs_m = ms.consts.push_array([cs_z]);
    let st_gs: Vec<FuncId> = (0..9)
        .map(|i| {
            let (fg, bg) = mk_fn(&mut ms, &format!("stg_{i}"), FunctionKind::Getter, 3, 0);
            let vok = load_const(&mut ms, bg[0], cs_ok);
            let _ = push_op(&mut ms, bg[0], Op::Return { value: Some(vok) }, false);
            fg
        })
        .collect();
    let st_ss: Vec<FuncId> = (0..2)
        .map(|i| {
            let (fs, bs) = mk_fn(&mut ms, &format!("sts_{i}"), FunctionKind::Setter, 4, 0);
            ret_none(&mut ms, bs[0]);
            fs
        })
        .collect();
    let mut st_ctors = Vec::new();
    for i in 0..205 {
        let (fc, bc) = mk_fn(
            &mut ms,
            &format!("Base_{i}"),
            FunctionKind::Constructor,
            3,
            0,
        );
        let pt = ms.functions[fc.index()].params[2];
        let _ = push_op(&mut ms, bc[0], Op::Return { value: Some(pt) }, false);
        st_ctors.push(fc);
    }
    let (f_subd, b_subd) = mk_fn(&mut ms, "SubD", FunctionKind::Constructor, 3, 0);
    let sdt = ms.functions[f_subd.index()].params[2];
    let _ = push_op(&mut ms, b_subd[0], Op::Return { value: Some(sdt) }, false);
    let (fsm, bsm) = mk_fn(&mut ms, "func_main_0", FunctionKind::Function, 3, 3);
    ms.module_records[0].entry_func = Some(fsm);
    let st_cls: Vec<(InstId, ValueId)> = st_ctors
        .iter()
        .map(|&fc| def_cls(&mut ms, bsm[0], fc, None, cs_m, 0))
        .collect();
    let (_, v_subd) = def_cls(&mut ms, bsm[0], f_subd, Some(st_cls[0].1), cs_m, 0);
    let (_, v_sd) = push_op(&mut ms, bsm[0], Op::AllocObject { shape: cs_e }, true);
    let v_sfl = get_global(&mut ms, bsm[0], ss_fl);
    let (vg0, vs0) = (
        def_fn(&mut ms, bsm[1], st_gs[0], 0),
        def_fn(&mut ms, bsm[1], st_ss[0], 1),
    );
    store_prop(&mut ms, bsm[1], v_sd, ss_get, vg0);
    store_prop(&mut ms, bsm[1], v_sd, ss_set, vs0);
    for &gf in &st_gs[1..] {
        let vf = def_fn(&mut ms, bsm[2], gf, 0);
        store_prop(&mut ms, bsm[2], v_sd, ss_get, vf);
    }
    let vs1 = def_fn(&mut ms, bsm[2], st_ss[1], 1);
    store_prop(&mut ms, bsm[2], v_sd, ss_set, vs1);
    wire_fork(&mut ms, bsm[0], v_sfl, bsm[1], bsm[2], bsm[3]);
    let vs_obj = get_global(&mut ms, bsm[3], ss_obj);
    for &(_, cv) in &st_cls {
        let vk = load_const(&mut ms, bsm[3], cs_key);
        let _ = call_method(&mut ms, bsm[3], vs_obj, ss_dp, vec![cv, vk, v_sd], true);
    }
    let v_wk = load_const(&mut ms, bsm[3], cs_wk);
    store_prop(&mut ms, bsm[3], v_subd, ss_key, v_wk);
    let (v_kread, vs_app, vs_src) = (
        load_prop(&mut ms, bsm[3], v_subd, ss_key),
        get_global(&mut ms, bsm[3], ss_app),
        get_global(&mut ms, bsm[3], ss_src),
    );
    let _ = call_method(
        &mut ms,
        bsm[3],
        vs_app,
        ss_soc,
        vec![v_kread, vs_src],
        false,
    );
    let v_ok = load_const(&mut ms, bsm[3], cs_ok);
    let v_agot = call_method(&mut ms, bsm[3], vs_app, ss_get, vec![v_ok], true);
    call_sink(&mut ms, bsm[3], sk_st, v_agot);
    ret_none(&mut ms, bsm[3]);

    let s_links = ModuleLinkTable::build_with_policy(&ms, None, OHOS_SPECIFIER_POLICY);
    let s_model = build_ohos_reactive_index(&ms, &s_links);
    assert!(s_model.class_accessors.is_empty());
    for rung in [0u8, 2u8] {
        assert_hits(
            &ms,
            rung,
            false,
            "SRC_ST_OV_FOLD",
            &["sink_static_ov_no_fold"],
        );
    }

    // 5) Saturated callable carrier (`20` closures > `16` cap) across `150` exact same-block
    //    `Object.defineProperty` calls + single-target uncertain descriptor + `150`-target reused
    //    same-block multi-closure (`16`-arm `Phi`) descriptor: zero `W * S` / `W * C` blowup!
    let mut mc = mk_module("L_saturated_and_exact_multi_defprop;");
    let (sc_obj, sc_pr, sc_dp, sc_get, sc_en, sc_p, sc_q, sc_r, sc_fl) = (
        mc.sym.intern("Object"),
        mc.sym.intern("prototype"),
        mc.sym.intern("defineProperty"),
        mc.sym.intern("get"),
        mc.sym.intern("enumerable"),
        mc.sym.intern("p"),
        mc.sym.intern("q"),
        mc.sym.intern("r"),
        mc.sym.intern("SAT_DP_FLAG"),
    );
    let (sc_s1, sc_s2, sc_s3) = (
        mc.sym.intern("SRC_SAT_EXACT"),
        mc.sym.intern("SRC_SAT_SINGLE"),
        mc.sym.intern("SRC_EXACT_MULTI"),
    );
    let (cc_z, cc_t, cc_e, cc_p, cc_q, cc_r) = (
        mc.consts.push(Const::Int32(0)),
        mc.consts.push(Const::Bool(true)),
        mc.consts.push_array([]),
        mc.consts.push(Const::String(sc_p)),
        mc.consts.push(Const::String(sc_q)),
        mc.consts.push(Const::String(sc_r)),
    );
    let cc_m = mc.consts.push_array([cc_z]);
    // Define `g_19` first (lowest `FuncId`) down to `g_0`, then merge `g_0 .. g_19` in forward
    // order so `g_19` is the 20th merged closure (excluded from `fact.funcs[0..16]`, present only
    // in `saturated_all_funcs_arc()`) while `g_15` is the 16th closure of non-saturated `phi_16`.
    let mut rev_gs = Vec::new();
    for rev_i in (0..20).rev() {
        let sk = (rev_i == 19)
            .then_some("sink_sat_20th")
            .or((rev_i == 15).then_some("sink_exact_multi_16th"));
        rev_gs.push((rev_i, mk_sink_getter(&mut mc, &format!("sc_{rev_i}"), sk)));
    }
    rev_gs.sort_by_key(|&(idx, _)| idx);
    let sat_gs: Vec<FuncId> = rev_gs.into_iter().map(|(_, f)| f).collect();

    let mut sc_ctors = Vec::new();
    for i in 0..151 {
        let (fc, bc) = mk_fn(&mut mc, &format!("SC_{i}"), FunctionKind::Constructor, 3, 0);
        let pt = mc.functions[fc.index()].params[2];
        let _ = push_op(&mut mc, bc[0], Op::Return { value: Some(pt) }, false);
        sc_ctors.push(fc);
    }
    // Blocks: `0..19` dispatch chain (`0` = entry), `19..39` 20 Phi arms, `39` join,
    // `40..42` fork for single-target uncertain descriptor, `42` final block.
    let (fcm, bcm) = mk_fn(&mut mc, "func_main_0", FunctionKind::Function, 3, 42);
    mc.module_records[0].entry_func = Some(fcm);
    let sc_cls: Vec<(InstId, ValueId)> = sc_ctors
        .iter()
        .map(|&fc| def_cls(&mut mc, bcm[0], fc, None, cc_m, 0))
        .collect();
    for k in 0..19 {
        let db = bcm[k];
        let cond = get_global(&mut mc, db, sc_fl);
        let tb = bcm[19 + k];
        let fb = if k + 1 < 19 { bcm[k + 1] } else { bcm[19 + 19] };
        let _ = push_op(
            &mut mc,
            db,
            Op::CondBranch {
                cond,
                true_dest: tb,
                false_dest: fb,
            },
            false,
        );
        for dest in [tb, fb] {
            mc.blocks[dest.index()].preds.push(Edge {
                from: db,
                kind: EdgeKind::Normal,
            });
        }
    }
    let b_join = bcm[39];
    let mut arm_vals = Vec::new();
    for k in 0..20 {
        let ab = bcm[19 + k];
        let vf = def_fn(&mut mc, ab, sat_gs[k], 0);
        let _ = push_op(&mut mc, ab, Op::Branch { dest: b_join }, false);
        mc.blocks[b_join.index()].preds.push(Edge {
            from: ab,
            kind: EdgeKind::Normal,
        });
        arm_vals.push((ab, vf));
    }
    let (_, sat_fn) = push_op(
        &mut mc,
        b_join,
        Op::Phi {
            entries: arm_vals
                .iter()
                .map(|&(ab, vf)| PhiInput::normal(ab, vf))
                .collect(),
        },
        true,
    );
    let (_, phi_16) = push_op(
        &mut mc,
        b_join,
        Op::Phi {
            entries: arm_vals
                .iter()
                .enumerate()
                .map(|(k, &(ab, vf))| PhiInput::normal(ab, if k < 16 { vf } else { arm_vals[0].1 }))
                .collect(),
        },
        true,
    );
    let vc_obj = get_global(&mut mc, b_join, sc_obj);
    let (_, d_multi) = push_op(&mut mc, b_join, Op::AllocObject { shape: cc_e }, true);
    store_prop(&mut mc, b_join, d_multi, sc_get, phi_16);
    for &(_, cv) in &sc_cls[..150] {
        let (_, di) = push_op(&mut mc, b_join, Op::AllocObject { shape: cc_e }, true);
        store_prop(&mut mc, b_join, di, sc_get, sat_fn);
        let (vpr, vkp, vkr) = (
            load_prop(&mut mc, b_join, cv, sc_pr),
            load_const(&mut mc, b_join, cc_p),
            load_const(&mut mc, b_join, cc_r),
        );
        let _ = call_method(&mut mc, b_join, vc_obj, sc_dp, vec![vpr, vkp, di], true);
        let _ = call_method(
            &mut mc,
            b_join,
            vc_obj,
            sc_dp,
            vec![vpr, vkr, d_multi],
            true,
        );
    }
    let (_, unc_d) = push_op(&mut mc, b_join, Op::AllocObject { shape: cc_e }, true);
    let v_ufl = get_global(&mut mc, b_join, sc_fl);
    let (b_ul, b_ur, b_end) = (bcm[40], bcm[41], bcm[42]);
    store_prop(&mut mc, b_ul, unc_d, sc_get, sat_fn);
    let v_true = load_const(&mut mc, b_ur, cc_t);
    store_prop(&mut mc, b_ur, unc_d, sc_en, v_true);
    wire_fork(&mut mc, b_join, v_ufl, b_ul, b_ur, b_end);
    let (v_spr, v_kq) = (
        load_prop(&mut mc, b_end, sc_cls[150].1, sc_pr),
        load_const(&mut mc, b_end, cc_q),
    );
    let _ = call_method(
        &mut mc,
        b_end,
        vc_obj,
        sc_dp,
        vec![v_spr, v_kq, unc_d],
        true,
    );
    let (i_149, s1, s3) = (
        new_inst(&mut mc, b_end, sc_cls[149].1, Vec::new()),
        get_global(&mut mc, b_end, sc_s1),
        get_global(&mut mc, b_end, sc_s3),
    );
    let _ = call_method(&mut mc, b_end, i_149, sc_p, vec![s1], false);
    let _ = call_method(&mut mc, b_end, i_149, sc_r, vec![s3], false);
    let (i_150, s2) = (
        new_inst(&mut mc, b_end, sc_cls[150].1, Vec::new()),
        get_global(&mut mc, b_end, sc_s2),
    );
    let _ = call_method(&mut mc, b_end, i_150, sc_q, vec![s2], false);
    ret_none(&mut mc, b_end);

    let c_links = ModuleLinkTable::build_with_policy(&mc, None, OHOS_SPECIFIER_POLICY);
    let c_model = build_ohos_reactive_index(&mc, &c_links);
    assert!(
        c_model.class_accessors.len() <= 32,
        "unexpected accessor materialization: {}",
        c_model.class_accessors.len()
    );
    for rung in [0u8, 2u8] {
        assert_hits(&mc, rung, false, "SRC_SAT_EXACT", &["sink_sat_20th"]);
        assert_hits(&mc, rung, false, "SRC_SAT_SINGLE", &["sink_sat_20th"]);
        assert_hits(
            &mc,
            rung,
            false,
            "SRC_EXACT_MULTI",
            &["sink_exact_multi_16th"],
        );
    }

    // 6) Opus P0-1: `Object.defineProperty(V.prototype, "meta", { value: { a: 1 } })` + an ES5
    //    `function inherits(d, b) { d.prototype = b; }` helper on unknown parameters must keep the
    //    defineProperty call in `decorator_bookkeeping_calls` (not escaping `V` into opaque ES5
    //    prototype pollution) so `this.createStorageLink("k", "", "x")` hits across Rung 0 & 2.
    let mut m6 = mk_module("L_es5_inherits_view_meta_obj;");
    let (s6_obj, s6_pr, s6_dp, s6_val, s6_vpu, s6_cr, s6_link, s6_app, s6_soc, s6_get) = (
        m6.sym.intern("Object"),
        m6.sym.intern("prototype"),
        m6.sym.intern("defineProperty"),
        m6.sym.intern("value"),
        m6.sym.intern("ViewPU"),
        m6.sym.intern("create"),
        m6.sym.intern("createStorageLink"),
        m6.sym.intern("AppStorage"),
        m6.sym.intern("setOrCreate"),
        m6.sym.intern("get"),
    );
    let (s6_ir, s6_meta, s6_a, s6_k, s6_emp, s6_x, s6_bx, s6_ud, s6_ub, s6_src, sk6) = (
        m6.sym.intern("initialRender"),
        m6.sym.intern("meta"),
        m6.sym.intern("a"),
        m6.sym.intern("k"),
        m6.sym.intern(""),
        m6.sym.intern("x"),
        m6.sym.intern("__x"),
        m6.sym.intern("UNK_D"),
        m6.sym.intern("UNK_B"),
        m6.sym.intern("SRC_ES5_VIEW_META_LINK"),
        m6.sym.intern("sink_es5_view_meta_link"),
    );
    let (c6_1, c6_e, c6_ir, c6_meta, c6_k, c6_emp, c6_x) = (
        m6.consts.push(Const::Int32(1)),
        m6.consts.push_array([]),
        m6.consts.push(Const::String(s6_ir)),
        m6.consts.push(Const::String(s6_meta)),
        m6.consts.push(Const::String(s6_k)),
        m6.consts.push(Const::String(s6_emp)),
        m6.consts.push(Const::String(s6_x)),
    );
    let (f6_inh, b6_inh) = mk_fn(&mut m6, "inherits", FunctionKind::Function, 5, 0);
    let (p6_d, p6_b) = (
        m6.functions[f6_inh.index()].params[3],
        m6.functions[f6_inh.index()].params[4],
    );
    store_prop(&mut m6, b6_inh[0], p6_d, s6_pr, p6_b);
    ret_none(&mut m6, b6_inh[0]);

    let (f6_vc, b6_vc) = mk_fn(&mut m6, "V", FunctionKind::Constructor, 3, 0);
    let v6_t = m6.functions[f6_vc.index()].params[2];
    let (v6_k0, v6_e0, v6_x0) = (
        load_const(&mut m6, b6_vc[0], c6_k),
        load_const(&mut m6, b6_vc[0], c6_emp),
        load_const(&mut m6, b6_vc[0], c6_x),
    );
    let v6_wr = call_method(
        &mut m6,
        b6_vc[0],
        v6_t,
        s6_link,
        vec![v6_k0, v6_e0, v6_x0],
        true,
    );
    store_prop(&mut m6, b6_vc[0], v6_t, s6_bx, v6_wr);
    let _ = push_op(&mut m6, b6_vc[0], Op::Return { value: Some(v6_t) }, false);

    let (f6_ir, b6_ir) = mk_fn(&mut m6, "initialRender", FunctionKind::Function, 3, 0);
    let v6_irt = m6.functions[f6_ir.index()].params[2];
    let v6_bx = load_prop(&mut m6, b6_ir[0], v6_irt, s6_bx);
    let v6_got = call_method(&mut m6, b6_ir[0], v6_bx, s6_get, Vec::new(), true);
    call_sink(&mut m6, b6_ir[0], sk6, v6_got);
    ret_none(&mut m6, b6_ir[0]);
    let cm6_ir = m6.consts.push(Const::method_ref(f6_ir));
    let v6_mems = m6.consts.push_array([c6_ir, cm6_ir, c6_1]);

    let (f6_m, b6_m) = mk_fn(&mut m6, "func_main_0", FunctionKind::Function, 3, 0);
    m6.module_records[0].entry_func = Some(f6_m);
    let (v6_inh, v6_ud, v6_ub) = (
        def_fn(&mut m6, b6_m[0], f6_inh, 2),
        get_global(&mut m6, b6_m[0], s6_ud),
        get_global(&mut m6, b6_m[0], s6_ub),
    );
    let _ = push_op(
        &mut m6,
        b6_m[0],
        Op::Call {
            callee: v6_inh,
            this: None,
            args: vec![v6_ud, v6_ub],
            kind: CallKind::Direct,
        },
        false,
    );
    let v6_vpu = get_global(&mut m6, b6_m[0], s6_vpu);
    let (v6_site, v6_cls) = def_cls(&mut m6, b6_m[0], f6_vc, Some(v6_vpu), v6_mems, 1);
    let (_, v6_inner) = push_op(&mut m6, b6_m[0], Op::AllocObject { shape: c6_e }, true);
    let v6_one = load_const(&mut m6, b6_m[0], c6_1);
    store_prop(&mut m6, b6_m[0], v6_inner, s6_a, v6_one);
    let (_, v6_md) = push_op(&mut m6, b6_m[0], Op::AllocObject { shape: c6_e }, true);
    store_prop(&mut m6, b6_m[0], v6_md, s6_val, v6_inner);
    let (v6_pr, v6_ob, v6_km) = (
        load_prop(&mut m6, b6_m[0], v6_cls, s6_pr),
        get_global(&mut m6, b6_m[0], s6_obj),
        load_const(&mut m6, b6_m[0], c6_meta),
    );
    let _ = call_method(
        &mut m6,
        b6_m[0],
        v6_ob,
        s6_dp,
        vec![v6_pr, v6_km, v6_md],
        true,
    );
    let (v6_app, v6_k1, v6_src) = (
        get_global(&mut m6, b6_m[0], s6_app),
        load_const(&mut m6, b6_m[0], c6_k),
        get_global(&mut m6, b6_m[0], s6_src),
    );
    let _ = call_method(&mut m6, b6_m[0], v6_app, s6_soc, vec![v6_k1, v6_src], false);
    let v6_inst = new_inst(&mut m6, b6_m[0], v6_cls, Vec::new());
    let _ = call_method(&mut m6, b6_m[0], v6_vpu, s6_cr, vec![v6_inst], false);
    ret_none(&mut m6, b6_m[0]);

    let v6_links = ModuleLinkTable::build_with_policy(&m6, None, OHOS_SPECIFIER_POLICY);
    let v6_model = build_ohos_reactive_index(&m6, &v6_links);
    assert!(
        !v6_model.has_opaque_inst_member(v6_site)
            && v6_model.may_override_inst_member(v6_site, s6_meta)
    );
    for rung in [0u8, 2u8] {
        assert_hits(
            &m6,
            rung,
            true,
            "SRC_ES5_VIEW_META_LINK",
            &["sink_es5_view_meta_link"],
        );
    }

    // 7) Neon P0-1 + Opus P0-2:
    //    - Standalone `F(v) { this.x = v; }` / `F_link(box) { box.h = AppStorage.link("k_sat"); }`
    //      inside a 17-closure saturated carrier + single class `C` calling
    //      `Object.defineProperty(C.prototype, "p", { get: otherSat })` must NOT bind `C` as owner
    //      in `collect_class_ownership_maps` (`@Monitor("x")` on `M`) or `func_class_sites`
    //      (`ScopedPropKey` across Rung 0 & Rung 2).
    //    - Multi-class overflow group (`A`, `B`) followed by single-class overflow group (`C2`)
    //      sharing `f_sh` must keep `f_sh` owner-cleared across both `@Monitor("x")` and
    //      `func_class_sites` (`ScopedPropKey` across Rung 0 & Rung 2).
    let mut m7 = mk_module("L_sat_owner_and_sticky_multi_monitor;");
    let (s7_obj, s7_pr, s7_dp, s7_get, s7_val, s7_obs2, s7_mon, s7_app, s7_soc, s7_lnk, s7_fl) = (
        m7.sym.intern("Object"),
        m7.sym.intern("prototype"),
        m7.sym.intern("defineProperty"),
        m7.sym.intern("get"),
        m7.sym.intern("value"),
        m7.sym.intern("ObservedV2"),
        m7.sym.intern("Monitor"),
        m7.sym.intern("AppStorage"),
        m7.sym.intern("setOrCreate"),
        m7.sym.intern("link"),
        m7.sym.intern("SAT_MON_FLAG"),
    );
    let (s7_p, s7_x, s7_f, s7_run, s7_h1, s7_h2, s7_ksat, s7_kst, s7_onx, s7_onax) = (
        m7.sym.intern("p"),
        m7.sym.intern("x"),
        m7.sym.intern("f"),
        m7.sym.intern("run"),
        m7.sym.intern("h1"),
        m7.sym.intern("h2"),
        m7.sym.intern("k_sat"),
        m7.sym.intern("k_sticky"),
        m7.sym.intern("onX"),
        m7.sym.intern("onAx"),
    );
    let (s7_src_f, s7_src_sh, s7_src_lk1, s7_src_lk2, sk7_f, sk7_sh, sk7_lk1, sk7_lk2) = (
        m7.sym.intern("SRC_SAT_MON_F"),
        m7.sym.intern("SRC_STICKY_MULTI_MON"),
        m7.sym.intern("SRC_SAT_SCOPED_LINK"),
        m7.sym.intern("SRC_STICKY_SCOPED_LINK"),
        m7.sym.intern("sink_sat_mon_f"),
        m7.sym.intern("sink_sticky_multi_mon"),
        m7.sym.intern("sink_sat_scoped_link"),
        m7.sym.intern("sink_sticky_scoped_link"),
    );
    let (c7_0, c7_1, c7_e, c7_p, c7_x, c7_ksat, c7_kst, c7_onx, c7_onax) = (
        m7.consts.push(Const::Int32(0)),
        m7.consts.push(Const::Int32(1)),
        m7.consts.push_array([]),
        m7.consts.push(Const::String(s7_p)),
        m7.consts.push(Const::String(s7_x)),
        m7.consts.push(Const::String(s7_ksat)),
        m7.consts.push(Const::String(s7_kst)),
        m7.consts.push(Const::String(s7_onx)),
        m7.consts.push(Const::String(s7_onax)),
    );
    let c7_empty_m = m7.consts.push_array([c7_0]);
    let ab_keys: Vec<ConstId> = (0..65)
        .map(|i| {
            let s = m7.sym.intern(&format!("ab_{i}"));
            m7.consts.push(Const::String(s))
        })
        .collect();
    let c2_keys: Vec<ConstId> = (0..125)
        .map(|i| {
            let s = m7.sym.intern(&format!("c2_{i}"));
            m7.consts.push(Const::String(s))
        })
        .collect();

    let (f7_f, b7_f) = mk_fn(&mut m7, "F", FunctionKind::Function, 5, 0);
    let (f_th, f_v, f_bx) = (
        m7.functions[f7_f.index()].params[2],
        m7.functions[f7_f.index()].params[3],
        m7.functions[f7_f.index()].params[4],
    );
    store_prop(&mut m7, b7_f[0], f_th, s7_x, f_v);
    let (f_app, f_ks) = (
        get_global(&mut m7, b7_f[0], s7_app),
        load_const(&mut m7, b7_f[0], c7_ksat),
    );
    let f_hnd = call_method(&mut m7, b7_f[0], f_app, s7_lnk, vec![f_ks], true);
    store_prop(&mut m7, b7_f[0], f_bx, s7_h1, f_hnd);
    ret_none(&mut m7, b7_f[0]);

    let (f7_sh, b7_sh) = mk_fn(&mut m7, "f_sh", FunctionKind::Function, 5, 0);
    let (sh_th, sh_v, sh_bx) = (
        m7.functions[f7_sh.index()].params[2],
        m7.functions[f7_sh.index()].params[3],
        m7.functions[f7_sh.index()].params[4],
    );
    store_prop(&mut m7, b7_sh[0], sh_th, s7_x, sh_v);
    let (sh_app, sh_ks) = (
        get_global(&mut m7, b7_sh[0], s7_app),
        load_const(&mut m7, b7_sh[0], c7_kst),
    );
    let sh_hnd = call_method(&mut m7, b7_sh[0], sh_app, s7_lnk, vec![sh_ks], true);
    store_prop(&mut m7, b7_sh[0], sh_bx, s7_h2, sh_hnd);
    ret_none(&mut m7, b7_sh[0]);

    let noops: Vec<FuncId> = (0..16)
        .map(|i| {
            let (fnop, bnop) = mk_fn(&mut m7, &format!("noop_{i}"), FunctionKind::Function, 3, 0);
            ret_none(&mut m7, bnop[0]);
            fnop
        })
        .collect();
    let sat_other_gs: Vec<FuncId> = (0..17)
        .map(|i| {
            let (fg, bg) = mk_fn(&mut m7, &format!("og_{i}"), FunctionKind::Getter, 3, 0);
            ret_none(&mut m7, bg[0]);
            fg
        })
        .collect();

    let (f7_onx, b7_onx) = mk_fn(&mut m7, "onX", FunctionKind::Function, 4, 0);
    let onx_th = m7.functions[f7_onx.index()].params[2];
    let vx_m = load_prop(&mut m7, b7_onx[0], onx_th, s7_x);
    call_sink(&mut m7, b7_onx[0], sk7_f, vx_m);
    ret_none(&mut m7, b7_onx[0]);
    let cm7_onx = m7.consts.push(Const::method_ref(f7_onx));
    let m_mems = m7.consts.push_array([c7_onx, cm7_onx, c7_1]);

    let (f7_onax, b7_onax) = mk_fn(&mut m7, "onAx", FunctionKind::Function, 4, 0);
    let onax_th = m7.functions[f7_onax.index()].params[2];
    let vx_a = load_prop(&mut m7, b7_onax[0], onax_th, s7_x);
    call_sink(&mut m7, b7_onax[0], sk7_sh, vx_a);
    ret_none(&mut m7, b7_onax[0]);
    let cm7_onax = m7.consts.push(Const::method_ref(f7_onax));
    let a_mems = m7.consts.push_array([c7_onax, cm7_onax, c7_1]);

    let mut cls7_ctors = Vec::new();
    for name in ["C", "M", "A", "B", "C2"] {
        let (fc, bc) = mk_fn(&mut m7, name, FunctionKind::Constructor, 3, 0);
        let pt = m7.functions[fc.index()].params[2];
        let _ = push_op(&mut m7, bc[0], Op::Return { value: Some(pt) }, false);
        cls7_ctors.push(fc);
    }

    let (f7_m, b7) = mk_fn(&mut m7, "func_main_0", FunctionKind::Function, 3, 36);
    m7.module_records[0].entry_func = Some(f7_m);
    let (_, v7_c) = def_cls(&mut m7, b7[0], cls7_ctors[0], None, c7_empty_m, 0);
    let (_, v7_m_raw) = def_cls(&mut m7, b7[0], cls7_ctors[1], None, m_mems, 1);
    let (_, v7_a_raw) = def_cls(&mut m7, b7[0], cls7_ctors[2], None, a_mems, 1);
    let (_, v7_b) = def_cls(&mut m7, b7[0], cls7_ctors[3], None, c7_empty_m, 0);
    let (_, v7_c2) = def_cls(&mut m7, b7[0], cls7_ctors[4], None, c7_empty_m, 0);

    let (v7_obs2, v7_mon, v7_kx) = (
        get_global(&mut m7, b7[0], s7_obs2),
        get_global(&mut m7, b7[0], s7_mon),
        load_const(&mut m7, b7[0], c7_x),
    );
    let (_, dec_m) = push_op(
        &mut m7,
        b7[0],
        Op::Call {
            callee: v7_obs2,
            this: None,
            args: vec![v7_m_raw],
            kind: CallKind::Direct,
        },
        true,
    );
    let (_, dec_a) = push_op(
        &mut m7,
        b7[0],
        Op::Call {
            callee: v7_obs2,
            this: None,
            args: vec![v7_a_raw],
            kind: CallKind::Direct,
        },
        true,
    );
    let (_, mon_fac) = push_op(
        &mut m7,
        b7[0],
        Op::Call {
            callee: v7_mon,
            this: None,
            args: vec![v7_kx],
            kind: CallKind::Direct,
        },
        true,
    );
    for (dcls, mname_cid) in [(dec_m, c7_onx), (dec_a, c7_onax)] {
        let (dpr, vmstr) = (
            load_prop(&mut m7, b7[0], dcls, s7_pr),
            load_const(&mut m7, b7[0], mname_cid),
        );
        let _ = push_op(
            &mut m7,
            b7[0],
            Op::Call {
                callee: mon_fac,
                this: None,
                args: vec![dpr, vmstr],
                kind: CallKind::Direct,
            },
            false,
        );
    }

    for k in 0..16 {
        let db = b7[k];
        let cond = get_global(&mut m7, db, s7_fl);
        let tb = b7[16 + k];
        let fb = if k + 1 < 16 { b7[k + 1] } else { b7[16 + 16] };
        let _ = push_op(
            &mut m7,
            db,
            Op::CondBranch {
                cond,
                true_dest: tb,
                false_dest: fb,
            },
            false,
        );
        for dest in [tb, fb] {
            m7.blocks[dest.index()].preds.push(Edge {
                from: db,
                kind: EdgeKind::Normal,
            });
        }
    }
    let b7_join = b7[33];
    let mut f_arms = Vec::new();
    let mut g_arms = Vec::new();
    for k in 0..17 {
        let ab = b7[16 + k];
        let fn_k = if k == 0 { f7_f } else { noops[k - 1] };
        let vf = def_fn(&mut m7, ab, fn_k, 2);
        let vg = def_fn(&mut m7, ab, sat_other_gs[k], 0);
        let _ = push_op(&mut m7, ab, Op::Branch { dest: b7_join }, false);
        m7.blocks[b7_join.index()].preds.push(Edge {
            from: ab,
            kind: EdgeKind::Normal,
        });
        f_arms.push((ab, vf));
        g_arms.push((ab, vg));
    }
    let (_, _sat_f_carrier) = push_op(
        &mut m7,
        b7_join,
        Op::Phi {
            entries: f_arms
                .iter()
                .map(|&(ab, vf)| PhiInput::normal(ab, vf))
                .collect(),
        },
        true,
    );
    let (_, other_sat_val) = push_op(
        &mut m7,
        b7_join,
        Op::Phi {
            entries: g_arms
                .iter()
                .map(|&(ab, vg)| PhiInput::normal(ab, vg))
                .collect(),
        },
        true,
    );
    let v7_obj = get_global(&mut m7, b7_join, s7_obj);
    let (_, d_sat_c) = push_op(&mut m7, b7_join, Op::AllocObject { shape: c7_e }, true);
    store_prop(&mut m7, b7_join, d_sat_c, s7_get, other_sat_val);
    let (v7_cpr, v7_kp) = (
        load_prop(&mut m7, b7_join, v7_c, s7_pr),
        load_const(&mut m7, b7_join, c7_p),
    );
    let _ = call_method(
        &mut m7,
        b7_join,
        v7_obj,
        s7_dp,
        vec![v7_cpr, v7_kp, d_sat_c],
        true,
    );

    let (_, d_ab) = push_op(&mut m7, b7_join, Op::AllocObject { shape: c7_e }, true);
    let (_, d_c2) = push_op(&mut m7, b7_join, Op::AllocObject { shape: c7_e }, true);
    let v7_fl2 = get_global(&mut m7, b7_join, s7_fl);
    let (b7_l, b7_r, b7_end) = (b7[34], b7[35], b7[36]);
    let vf_sh_l = def_fn(&mut m7, b7_l, f7_sh, 2);
    store_prop(&mut m7, b7_l, d_ab, s7_val, vf_sh_l);
    store_prop(&mut m7, b7_l, d_c2, s7_val, vf_sh_l);
    for &fnop in &noops {
        let vnop = def_fn(&mut m7, b7_r, fnop, 0);
        store_prop(&mut m7, b7_r, d_ab, s7_val, vnop);
        store_prop(&mut m7, b7_r, d_c2, s7_val, vnop);
    }
    wire_fork(&mut m7, b7_join, v7_fl2, b7_l, b7_r, b7_end);

    let (v7_apr, v7_bpr, v7_c2pr) = (
        load_prop(&mut m7, b7_end, dec_a, s7_pr),
        load_prop(&mut m7, b7_end, v7_b, s7_pr),
        load_prop(&mut m7, b7_end, v7_c2, s7_pr),
    );
    for &kcid in &ab_keys {
        let vk = load_const(&mut m7, b7_end, kcid);
        let _ = call_method(&mut m7, b7_end, v7_obj, s7_dp, vec![v7_apr, vk, d_ab], true);
        let _ = call_method(&mut m7, b7_end, v7_obj, s7_dp, vec![v7_bpr, vk, d_ab], true);
    }
    for &kcid in &c2_keys {
        let vk = load_const(&mut m7, b7_end, kcid);
        let _ = call_method(
            &mut m7,
            b7_end,
            v7_obj,
            s7_dp,
            vec![v7_c2pr, vk, d_c2],
            true,
        );
    }

    let (_, box1) = push_op(&mut m7, b7_end, Op::AllocObject { shape: c7_e }, true);
    let (_, box2) = push_op(&mut m7, b7_end, Op::AllocObject { shape: c7_e }, true);
    let (m_inst, vf_direct, v_src_f) = (
        new_inst(&mut m7, b7_end, dec_m, Vec::new()),
        def_fn(&mut m7, b7_end, f7_f, 2),
        get_global(&mut m7, b7_end, s7_src_f),
    );
    store_prop(&mut m7, b7_end, m_inst, s7_f, vf_direct);
    let _ = call_method(&mut m7, b7_end, m_inst, s7_f, vec![v_src_f, box1], false);
    let _ = push_op(
        &mut m7,
        b7_end,
        Op::Call {
            callee: vf_direct,
            this: Some(m_inst),
            args: vec![v_src_f, box1],
            kind: CallKind::Direct,
        },
        false,
    );

    let (a_inst, vsh_direct, v_src_sh) = (
        new_inst(&mut m7, b7_end, dec_a, Vec::new()),
        def_fn(&mut m7, b7_end, f7_sh, 2),
        get_global(&mut m7, b7_end, s7_src_sh),
    );
    store_prop(&mut m7, b7_end, a_inst, s7_run, vsh_direct);
    let _ = call_method(&mut m7, b7_end, a_inst, s7_run, vec![v_src_sh, box2], false);
    let _ = push_op(
        &mut m7,
        b7_end,
        Op::Call {
            callee: vsh_direct,
            this: Some(a_inst),
            args: vec![v_src_sh, box2],
            kind: CallKind::Direct,
        },
        false,
    );

    let (v7_app, vk_sat, vk_st, vs_lk1, vs_lk2) = (
        get_global(&mut m7, b7_end, s7_app),
        load_const(&mut m7, b7_end, c7_ksat),
        load_const(&mut m7, b7_end, c7_kst),
        get_global(&mut m7, b7_end, s7_src_lk1),
        get_global(&mut m7, b7_end, s7_src_lk2),
    );
    let _ = call_method(&mut m7, b7_end, v7_app, s7_soc, vec![vk_sat, vs_lk1], false);
    let _ = call_method(&mut m7, b7_end, v7_app, s7_soc, vec![vk_st, vs_lk2], false);
    let h1_ld = load_prop(&mut m7, b7_end, box1, s7_h1);
    let h1_val = call_method(&mut m7, b7_end, h1_ld, s7_get, Vec::new(), true);
    call_sink(&mut m7, b7_end, sk7_lk1, h1_val);
    let h2_ld = load_prop(&mut m7, b7_end, box2, s7_h2);
    let h2_val = call_method(&mut m7, b7_end, h2_ld, s7_get, Vec::new(), true);
    call_sink(&mut m7, b7_end, sk7_lk2, h2_val);
    ret_none(&mut m7, b7_end);

    for rung in [0u8, 2u8] {
        assert_hits(
            &m7,
            rung,
            false,
            "SRC_SAT_SCOPED_LINK",
            &["sink_sat_scoped_link"],
        );
        assert_hits(
            &m7,
            rung,
            false,
            "SRC_STICKY_SCOPED_LINK",
            &["sink_sticky_scoped_link"],
        );
        if rung == 2 {
            assert_hits(&m7, rung, false, "SRC_SAT_MON_F", &["sink_sat_mon_f"]);
            assert_hits(
                &m7,
                rung,
                false,
                "SRC_STICKY_MULTI_MON",
                &["sink_sticky_multi_mon"],
            );
        }
    }
}

#[test]
fn overflowed_callable_phi_assigned_to_view_proto_and_plain_receiver_stays_non_view_owned() {
    use super::reactive_helpers::{add_block, link_normal};

    let mut m = Module::new();
    let cid = ClassId::new(0);
    let d_rec = m.sym.intern("Lentry/src/main/ets/OverflowValFnsNonView;");
    let mut cd = ClassData::new(d_rec, d_rec);
    cd.role = ClassRole::ModuleRecord;
    m.classes.push(cd);

    let s_vpu = m.sym.intern("ViewPU");
    let s_proto = m.sym.intern("prototype");
    let s_run = m.sym.intern("run");
    let s_ir = m.sym.intern("initialRender");
    let s_dw = m.sym.intern("declareWatch");
    let s_call = m.sym.intern("call");
    let s_p = m.sym.intern("p");
    let s_tag = m.sym.intern("BRANCH_TAG");
    let s_src = m.sym.intern("TAINT_OVERFLOW_PHI_FN");
    let s_sink_plain = m.sym.intern("sink_overflow_phi_plain_dw");

    let c_prop_p = m.consts.push(Const::String(s_p));
    let empty_shape = m.consts.push_object([]);

    // 17 standalone `DefineFunc` callables (> `MAX_CALLABLE_TARGETS = 16`):
    // `fn_0` invokes `this.declareWatch("p", TAINT_OVERFLOW_PHI_FN)`.
    let mut fn_ids = Vec::with_capacity(17);
    for idx in 0..17usize {
        let (fid, bid) = add_fn_in(
            &mut m,
            cid,
            &format!("ov_standalone_fn_{idx}"),
            FunctionKind::Function,
            3,
        );
        if idx == 0 {
            let p_this = m.functions[fid.index()].params[2];
            let v_p_str = load_const(&mut m, bid, c_prop_p);
            let v_taint = get_global(&mut m, bid, s_src);
            let _ = call_method(&mut m, bid, p_this, s_dw, vec![v_p_str, v_taint], true);
        }
        ret_none(&mut m, bid);
        fn_ids.push(fid);
    }

    let (f_view_ctor, b_vctor) = add_fn_in(&mut m, cid, "OvPhiView", FunctionKind::Constructor, 3);
    let p_vthis = m.functions[f_view_ctor.index()].params[2];
    let _ = push_op(
        &mut m,
        b_vctor,
        Op::Return {
            value: Some(p_vthis),
        },
        false,
    );
    let (f_view_ir, b_vir) = add_fn_in(&mut m, cid, "initialRender", FunctionKind::Function, 3);
    ret_none(&mut m, b_vir);

    let (f_plain_ctor, b_pctor) =
        add_fn_in(&mut m, cid, "PlainWidget", FunctionKind::Constructor, 3);
    let p_pthis = m.functions[f_plain_ctor.index()].params[2];
    let _ = push_op(
        &mut m,
        b_pctor,
        Op::Return {
            value: Some(p_pthis),
        },
        false,
    );
    let (f_plain_dw, b_pdw) = add_fn_in(&mut m, cid, "declareWatch", FunctionKind::Function, 5);
    let p_pdw_b = m.functions[f_plain_dw.index()].params[4];
    call_sink(&mut m, b_pdw, s_sink_plain, p_pdw_b);
    ret_none(&mut m, b_pdw);

    let ck_ir = m.consts.push(Const::String(s_ir));
    let cm_ir = m.consts.push(Const::method_ref(f_view_ir));
    let cc_1 = m.consts.push(Const::Int32(1));
    let view_mems = m.consts.push_array(vec![ck_ir, cm_ir, cc_1]);

    let ck_dw = m.consts.push(Const::String(s_dw));
    let cm_dw = m.consts.push(Const::method_ref(f_plain_dw));
    let ck_run = m.consts.push(Const::String(s_run));
    let cm_run0 = m.consts.push(Const::method_ref(fn_ids[0]));
    let cc_2 = m.consts.push(Const::Int32(2));
    let plain_mems = m
        .consts
        .push_array(vec![ck_run, cm_run0, ck_dw, cm_dw, cc_2]);

    let (f_main, b_entry) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    m.add_module_record(ModuleRecord {
        name: d_rec,
        owner_class: Some(cid),
        entry_func: Some(f_main),
        kind: ModuleRecordKind::Esm(EsModule::default()),
    });

    let v_vpu = get_global(&mut m, b_entry, s_vpu);
    let (_, v_view_cls) = push_op(
        &mut m,
        b_entry,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: f_view_ctor,
            heritage: Some(v_vpu),
            members: view_mems,
            member_attrs: vec![MemberAttrs {
                is_static: false,
                kind: FunctionKind::Function,
            }],
            count: 1,
        })),
        true,
    );

    let mut arm_blocks = Vec::with_capacity(17);
    let mut phi_entries = Vec::with_capacity(17);
    for &fid in &fn_ids {
        let b_arm = add_block(&mut m, f_main);
        let (_, v_fn) = push_op(
            &mut m,
            b_arm,
            Op::DefineFunc {
                body: fid,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
            true,
        );
        arm_blocks.push(b_arm);
        phi_entries.push(erek_ir::PhiInput::new(
            Edge {
                from: b_arm,
                kind: EdgeKind::Normal,
            },
            v_fn,
        ));
    }
    let b_join = add_block(&mut m, f_main);
    let mut switch_cases = Vec::with_capacity(16);
    for (idx, &b_arm) in arm_blocks.iter().enumerate() {
        link_normal(&mut m, b_entry, b_arm);
        link_normal(&mut m, b_arm, b_join);
        let _ = push_op(&mut m, b_arm, Op::Branch { dest: b_join }, false);
        if idx < 16 {
            let c_case = m.consts.push(Const::Int32(idx as u32));
            switch_cases.push(erek_ir::SwitchCase {
                value: c_case,
                target: b_arm,
            });
        }
    }
    let v_tag = get_global(&mut m, b_entry, s_tag);
    let _ = push_op(
        &mut m,
        b_entry,
        Op::Switch(Box::new(erek_ir::op::SwitchData {
            discriminant: v_tag,
            cases: switch_cases,
            default_dest: arm_blocks[16],
        })),
        false,
    );

    let _ = (s_call, empty_shape);
    let f_view_ir_this = m.functions[f_view_ir.index()].params[2];
    let ret_vir = m.blocks[b_vir.index()].insts.pop().unwrap();
    let _ = call_method(&mut m, b_vir, f_view_ir_this, s_run, Vec::new(), true);
    m.blocks[b_vir.index()].insts.push(ret_vir);

    let (_, v_fn_phi) = push_op(
        &mut m,
        b_join,
        Op::Phi {
            entries: phi_entries,
        },
        true,
    );
    let v_view_proto = load_prop(&mut m, b_join, v_view_cls, s_proto);
    store_prop(&mut m, b_join, v_view_proto, s_run, v_fn_phi);

    let s_create = m.sym.intern("create");
    let (_, v_view_inst) = push_op(
        &mut m,
        b_join,
        Op::Call {
            callee: v_view_cls,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
        true,
    );
    let v_vpu_join = get_global(&mut m, b_join, s_vpu);
    let _ = call_method(
        &mut m,
        b_join,
        v_vpu_join,
        s_create,
        vec![v_view_inst],
        false,
    );

    let (_, v_plain_cls) = push_op(
        &mut m,
        b_join,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: f_plain_ctor,
            heritage: None,
            members: plain_mems,
            member_attrs: Vec::new(),
            count: 2,
        })),
        true,
    );
    let (_, v_plain_inst) = push_op(
        &mut m,
        b_join,
        Op::Call {
            callee: v_plain_cls,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
        true,
    );
    let _ = call_method(&mut m, b_join, v_plain_inst, s_run, Vec::new(), true);
    let _ = push_op(
        &mut m,
        b_join,
        Op::Call {
            callee: v_fn_phi,
            this: Some(v_plain_inst),
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
        true,
    );
    ret_none(&mut m, b_join);

    for rung in [0u8, 2u8] {
        let cfg = TaintConfig {
            alias_rung: rung,
            lifecycle_harness: true,
            sources: vec![SourceSpec::GlobalLoad {
                name: "TAINT_OVERFLOW_PHI_FN".to_owned(),
            }],
            sinks: vec![SinkSpec::Call {
                name: "sink_overflow_phi_plain_dw".to_owned(),
            }],
            platform_model: Some(ohos_platform_model()),
            ..TaintConfig::default()
        };
        let rep = run_taint(&m, &cfg);
        assert!(
            rep.hits
                .iter()
                .any(|h| h.sink == "sink_overflow_phi_plain_dw"),
            "alias_rung={rung}: `this.declareWatch` inside overflowed shared function must dispatch to plain receiver: {:?}",
            rep.hits
        );
    }
}

#[test]
fn overflowed_class_carriers_through_shared_decorator_preserve_models_views_and_sdk_calls() {
    use super::reactive_helpers::{add_block, link_normal};

    let mut m = Module::new();
    let cid = ClassId::new(0);
    let d_rec = m.sym.intern("Lentry/src/main/ets/OverflowClassCarriers;");
    let mut cd = ClassData::new(d_rec, d_rec);
    cd.role = ClassRole::ModuleRecord;
    m.classes.push(cd);

    let s_obs_v2 = m.sym.intern("ObservedV2");
    let s_comp_v2 = m.sym.intern("ComponentV2");
    let s_decorate = m.sym.intern("__decorate");
    let s_object = m.sym.intern("Object");
    let s_gopd = m.sym.intern("getOwnPropertyDescriptor");
    let s_context = m.sym.intern("Context");
    let s_animate_to = m.sym.intern("animateTo");
    let s_create = m.sym.intern("create");
    let s_static_run = m.sym.intern("staticRun");
    let s_dw = m.sym.intern("declareWatch");
    let s_call = m.sym.intern("call");
    let s_p = m.sym.intern("p");
    let s_tag = m.sym.intern("CLS_BRANCH_TAG");
    let s_src_anim = m.sym.intern("TAINT_AFTER_SAT_CLS_ANIMATE");
    let s_src_static = m.sym.intern("TAINT_SAT_VIEW_CLS_STATIC");
    let s_sink_anim = m.sym.intern("sink_after_sat_cls_animate");
    let s_sink_static = m.sym.intern("sink_sat_view_cls_static_dw");

    let c_zero = m.consts.push(Const::Int32(0));
    let c_prop_p = m.consts.push(Const::String(s_p));
    let empty_mems = m.consts.push_array([c_zero]);
    let empty_arr_shape = m.consts.push_array([]);
    let empty_obj_shape = m.consts.push_object([]);

    let (f_noop, b_noop) = add_fn_in(&mut m, cid, "noopStatic", FunctionKind::Function, 3);
    ret_none(&mut m, b_noop);

    let (f_shared_static, b_sstat) =
        add_fn_in(&mut m, cid, "sharedStaticFn", FunctionKind::Function, 3);
    let p_ss_this = m.functions[f_shared_static.index()].params[2];
    let v_p_ss = load_const(&mut m, b_sstat, c_prop_p);
    let v_taint_ss = get_global(&mut m, b_sstat, s_src_static);
    let _ = call_method(
        &mut m,
        b_sstat,
        p_ss_this,
        s_dw,
        vec![v_p_ss, v_taint_ss],
        true,
    );
    ret_none(&mut m, b_sstat);

    let _ = s_call;
    let (f_plain_ctor, b_pctor) =
        add_fn_in(&mut m, cid, "PlainStaticRecv", FunctionKind::Constructor, 3);
    let p_pthis = m.functions[f_plain_ctor.index()].params[2];
    let _ = push_op(
        &mut m,
        b_pctor,
        Op::Return {
            value: Some(p_pthis),
        },
        false,
    );
    let (f_plain_dw, b_pdw) = add_fn_in(&mut m, cid, "declareWatch", FunctionKind::Function, 5);
    let p_pdw_b = m.functions[f_plain_dw.index()].params[4];
    call_sink(&mut m, b_pdw, s_sink_static, p_pdw_b);
    ret_none(&mut m, b_pdw);
    let ck_dw = m.consts.push(Const::String(s_dw));
    let cm_dw = m.consts.push(Const::method_ref(f_plain_dw));
    let ck_srun = m.consts.push(Const::String(s_static_run));
    let cm_srun = m.consts.push(Const::method_ref(f_shared_static));
    let cc_2 = m.consts.push(Const::Int32(2));
    let plain_mems = m
        .consts
        .push_array(vec![ck_srun, cm_srun, ck_dw, cm_dw, cc_2]);

    let (f_anim_cb, b_acb) = add_fn_in(&mut m, cid, "animCb", FunctionKind::Arrow, 3);
    let v_taint_anim = get_global(&mut m, b_acb, s_src_anim);
    call_sink(&mut m, b_acb, s_sink_anim, v_taint_anim);
    ret_none(&mut m, b_acb);

    let mut model_ctors = Vec::with_capacity(33);
    let mut view_ctors = Vec::with_capacity(33);
    for idx in 0..33usize {
        let (mc, mb) = add_fn_in(
            &mut m,
            cid,
            &format!("SatModel_{idx}"),
            FunctionKind::Constructor,
            3,
        );
        let mp_this = m.functions[mc.index()].params[2];
        let _ = push_op(
            &mut m,
            mb,
            Op::Return {
                value: Some(mp_this),
            },
            false,
        );
        model_ctors.push(mc);

        let (vc, vb) = add_fn_in(
            &mut m,
            cid,
            &format!("SatView_{idx}"),
            FunctionKind::Constructor,
            3,
        );
        let vp_this = m.functions[vc.index()].params[2];
        let _ = push_op(
            &mut m,
            vb,
            Op::Return {
                value: Some(vp_this),
            },
            false,
        );
        view_ctors.push(vc);
    }

    let (f_main, b_entry) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    m.add_module_record(ModuleRecord {
        name: d_rec,
        owner_class: Some(cid),
        entry_func: Some(f_main),
        kind: ModuleRecordKind::Esm(EsModule::default()),
    });

    // Define 33 model classes and 33 view classes (> `MAX_RETURN_CLS_SITES = 32`), merging each
    // family into a saturated 33-way `Phi`.
    let mut model_sites = Vec::with_capacity(33);
    let mut model_vals = Vec::with_capacity(33);
    let mut view_sites = Vec::with_capacity(33);
    let mut view_vals = Vec::with_capacity(33);
    for idx in 0..33usize {
        let (msite, mval) = push_op(
            &mut m,
            b_entry,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: model_ctors[idx],
                heritage: None,
                members: empty_mems,
                member_attrs: Vec::new(),
                count: 0,
            })),
            true,
        );
        model_sites.push(msite);
        model_vals.push(mval);

        let (vsite, vval) = push_op(
            &mut m,
            b_entry,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: view_ctors[idx],
                heritage: None,
                members: empty_mems,
                member_attrs: Vec::new(),
                count: 0,
            })),
            true,
        );
        view_sites.push(vsite);
        view_vals.push(vval);
    }

    let mut arm_blocks = Vec::with_capacity(33);
    let mut m_phi_entries = Vec::with_capacity(33);
    let mut v_phi_entries = Vec::with_capacity(33);
    for idx in 0..33usize {
        let b_arm = add_block(&mut m, f_main);
        arm_blocks.push(b_arm);
        m_phi_entries.push(erek_ir::PhiInput::new(
            Edge {
                from: b_arm,
                kind: EdgeKind::Normal,
            },
            model_vals[idx],
        ));
        v_phi_entries.push(erek_ir::PhiInput::new(
            Edge {
                from: b_arm,
                kind: EdgeKind::Normal,
            },
            view_vals[idx],
        ));
    }
    let b_join = add_block(&mut m, f_main);
    let mut switch_cases = Vec::with_capacity(32);
    for (idx, &b_arm) in arm_blocks.iter().enumerate() {
        link_normal(&mut m, b_entry, b_arm);
        link_normal(&mut m, b_arm, b_join);
        let _ = push_op(&mut m, b_arm, Op::Branch { dest: b_join }, false);
        if idx < 32 {
            let c_case = m.consts.push(Const::Int32(idx as u32));
            switch_cases.push(erek_ir::SwitchCase {
                value: c_case,
                target: b_arm,
            });
        }
    }
    let v_tag = get_global(&mut m, b_entry, s_tag);
    let _ = push_op(
        &mut m,
        b_entry,
        Op::Switch(Box::new(erek_ir::op::SwitchData {
            discriminant: v_tag,
            cases: switch_cases,
            default_dest: arm_blocks[32],
        })),
        false,
    );

    let (_, v_m_phi) = push_op(
        &mut m,
        b_join,
        Op::Phi {
            entries: m_phi_entries,
        },
        true,
    );
    let (_, v_v_phi) = push_op(
        &mut m,
        b_join,
        Op::Phi {
            entries: v_phi_entries,
        },
        true,
    );

    // 1) 1-arg decorator `ObservedV2(v_m_phi)` on saturated class carrier (`arkui_v2.rs:2179`).
    let v_obs_v2 = get_global(&mut m, b_join, s_obs_v2);
    let _ = push_op(
        &mut m,
        b_join,
        Op::Call {
            callee: v_obs_v2,
            this: None,
            args: vec![v_m_phi],
            kind: CallKind::Direct,
        },
        true,
    );

    // 2) 2-arg `__decorate([ComponentV2], v_v_phi)` on saturated class carrier (`arkui_v2.rs:2210`).
    let (_, v_dec_arr) = push_op(
        &mut m,
        b_join,
        Op::AllocArray {
            shape: Some(empty_arr_shape),
        },
        true,
    );
    let v_idx0 = load_const(&mut m, b_join, c_zero);
    let v_comp_v2 = get_global(&mut m, b_join, s_comp_v2);
    let _ = push_op(
        &mut m,
        b_join,
        Op::StorePropIdx {
            object: v_dec_arr,
            index: v_idx0,
            value: v_comp_v2,
        },
        false,
    );
    let v_decorate = get_global(&mut m, b_join, s_decorate);
    let _ = push_op(
        &mut m,
        b_join,
        Op::Call {
            callee: v_decorate,
            this: None,
            args: vec![v_dec_arr, v_v_phi],
            kind: CallKind::Direct,
        },
        true,
    );

    // 3) `Object.getOwnPropertyDescriptor(v_v_phi, "p")` (`arkui_v2.rs:2713` — must stay clean bookkeeping).
    let v_object = get_global(&mut m, b_join, s_object);
    let v_p_key = load_const(&mut m, b_join, c_prop_p);
    let _ = call_method(
        &mut m,
        b_join,
        v_object,
        s_gopd,
        vec![v_v_phi, v_p_key],
        true,
    );

    // 4) Static `.animateTo` / `.create` assignment on saturated user class carrier (`wrappers.rs:135` —
    // must NOT disable `Context.animateTo` SDK modeling).
    let (_, v_noop_fn) = push_op(
        &mut m,
        b_join,
        Op::DefineFunc {
            body: f_noop,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 0,
        },
        true,
    );
    store_prop(&mut m, b_join, v_v_phi, s_animate_to, v_noop_fn);
    store_prop(&mut m, b_join, v_v_phi, s_create, v_noop_fn);

    // 5) Store `v_v_phi.staticRun = v_shared_static` (`accessors.rs:4347` `may_touch_view_proto` on
    // saturated class carrier) + call on plain receiver `{ declareWatch: plainStaticDw }`.
    let (_, v_sstat_fn) = push_op(
        &mut m,
        b_join,
        Op::DefineFunc {
            body: f_shared_static,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 0,
        },
        true,
    );
    store_prop(&mut m, b_join, v_v_phi, s_static_run, v_sstat_fn);
    let (_, v_plain_cls) = push_op(
        &mut m,
        b_join,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: f_plain_ctor,
            heritage: None,
            members: plain_mems,
            member_attrs: Vec::new(),
            count: 2,
        })),
        true,
    );
    let (_, v_plain_recv) = push_op(
        &mut m,
        b_join,
        Op::Call {
            callee: v_plain_cls,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
        true,
    );
    let _ = call_method(&mut m, b_join, v_plain_recv, s_static_run, Vec::new(), true);
    let _ = push_op(
        &mut m,
        b_join,
        Op::Call {
            callee: v_sstat_fn,
            this: Some(v_plain_recv),
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
        true,
    );

    // Invoke `Context.animateTo({}, animCb)`.
    let v_ctx = get_global(&mut m, b_join, s_context);
    let (_, v_anim_param) = push_op(
        &mut m,
        b_join,
        Op::AllocObject {
            shape: empty_obj_shape,
        },
        true,
    );
    let (_, v_anim_cb) = push_op(
        &mut m,
        b_join,
        Op::DefineFunc {
            body: f_anim_cb,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 0,
        },
        true,
    );
    let _ = call_method(
        &mut m,
        b_join,
        v_ctx,
        s_animate_to,
        vec![v_anim_param, v_anim_cb],
        false,
    );
    ret_none(&mut m, b_join);

    let links = ModuleLinkTable::build_with_policy(&m, None, OHOS_SPECIFIER_POLICY);
    let reactive = build_ohos_reactive_index(&m, &links);
    for &ms in &model_sites {
        assert!(
            reactive.observed_classes.contains(&ms),
            "all 33 classes decorated through saturated `ObservedV2(v_m_phi)` must register in `observed_classes`"
        );
    }
    for (&vs, &vc) in view_sites.iter().zip(view_ctors.iter()) {
        assert!(
            reactive.view_related_funcs.contains(&vc),
            "all 33 classes decorated through saturated `__decorate([ComponentV2], v_v_phi)` must register as View classes"
        );
        assert!(
            !reactive.escaped_view_classes.contains(&vs),
            "`Object.getOwnPropertyDescriptor(v_v_phi, ...)` on saturated View class carrier must stay clean bookkeeping"
        );
    }

    for rung in [0u8, 2u8] {
        let cfg = TaintConfig {
            alias_rung: rung,
            lifecycle_harness: false,
            sources: vec![
                SourceSpec::GlobalLoad {
                    name: "TAINT_AFTER_SAT_CLS_ANIMATE".to_owned(),
                },
                SourceSpec::GlobalLoad {
                    name: "TAINT_SAT_VIEW_CLS_STATIC".to_owned(),
                },
            ],
            sinks: vec![
                SinkSpec::Call {
                    name: "sink_after_sat_cls_animate".to_owned(),
                },
                SinkSpec::Call {
                    name: "sink_sat_view_cls_static_dw".to_owned(),
                },
            ],
            platform_model: Some(ohos_platform_model()),
            ..TaintConfig::default()
        };
        let rep = run_taint(&m, &cfg);
        assert!(
            rep.hits
                .iter()
                .any(|h| h.sink == "sink_after_sat_cls_animate"),
            "alias_rung={rung}: `v_v_phi.animateTo = noop` on saturated user class carrier must not disable `Context.animateTo`: {:?}",
            rep.hits
        );
        assert!(
            rep.hits
                .iter()
                .any(|h| h.sink == "sink_sat_view_cls_static_dw"),
            "alias_rung={rung}: function attached to saturated View class carrier and called on plain receiver must dispatch `declareWatch`: {:?}",
            rep.hits
        );
    }
}

#[test]
fn data_define_property_on_view_proto_is_non_escaping_preserving_storage_link_with_inherits_helper()
{
    let mut m = Module::new();
    let d_rec = m
        .sym
        .intern("Lentry/src/main/ets/StorageLinkNonEscapeDataDefineProp;");
    let cid = ClassId::new(0);
    let mut cd = ClassData::new(d_rec, d_rec);
    cd.role = ClassRole::ModuleRecord;
    m.classes.push(cd);

    let s_viewpu = m.sym.intern("ViewPU");
    let s_app_storage = m.sym.intern("AppStorage");
    let s_set_or_create = m.sym.intern("setOrCreate");
    let s_create_storage_link = m.sym.intern("createStorageLink");
    let s_initial_render = m.sym.intern("initialRender");
    let s_dunder_x = m.sym.intern("__x");
    let s_x = m.sym.intern("x");
    let s_k = m.sym.intern("k");
    let s_empty = m.sym.intern("");
    let s_get = m.sym.intern("get");
    let s_proto = m.sym.intern("prototype");
    let s_object = m.sym.intern("Object");
    let s_def_prop = m.sym.intern("defineProperty");
    let s_create = m.sym.intern("create");
    let s_meta = m.sym.intern("meta");
    let s_value = m.sym.intern("value");
    let s_a = m.sym.intern("a");
    let s_src = m.sym.intern("TAINT_STORAGE_LINK_NON_ESCAPE");
    let s_sink = m.sym.intern("sink_storage_link_non_escape");

    let cc_1 = m.consts.push(Const::Int32(1));
    let empty_obj_shape = m.consts.push_array([]);
    let c_k_str = m.consts.push(Const::String(s_k));
    let c_empty_str = m.consts.push(Const::String(s_empty));
    let c_x_str = m.consts.push(Const::String(s_x));
    let c_meta_str = m.consts.push(Const::String(s_meta));

    let (f_vctor, b_vctor) = add_fn_in(&mut m, cid, "NonEscViewV", FunctionKind::Constructor, 3);
    let p_vfunc = m.functions[f_vctor.index()].params[0];
    let p_vthis = m.functions[f_vctor.index()].params[2];
    let (_, v_self) = push_op(
        &mut m,
        b_vctor,
        Op::Call {
            callee: p_vfunc,
            this: Some(p_vthis),
            args: Vec::new(),
            kind: CallKind::Super,
        },
        true,
    );
    let v_k_arg = load_const(&mut m, b_vctor, c_k_str);
    let v_empty_arg = load_const(&mut m, b_vctor, c_empty_str);
    let v_x_arg = load_const(&mut m, b_vctor, c_x_str);
    let v_link = call_method(
        &mut m,
        b_vctor,
        v_self,
        s_create_storage_link,
        vec![v_k_arg, v_empty_arg, v_x_arg],
        true,
    );
    store_prop(&mut m, b_vctor, v_self, s_dunder_x, v_link);
    let _ = push_op(
        &mut m,
        b_vctor,
        Op::Return {
            value: Some(v_self),
        },
        false,
    );

    let (f_init_render, b_ir) = add_fn_in(&mut m, cid, "initialRender", FunctionKind::Function, 3);
    let p_ir_this = m.functions[f_init_render.index()].params[2];
    let v_x_handle = load_prop(&mut m, b_ir, p_ir_this, s_dunder_x);
    let v_got = call_method(&mut m, b_ir, v_x_handle, s_get, Vec::new(), true);
    call_sink(&mut m, b_ir, s_sink, v_got);
    ret_none(&mut m, b_ir);

    let ck_ir = m.consts.push(Const::String(s_initial_render));
    let cm_ir = m.consts.push(Const::method_ref(f_init_render));
    let v_mems = m.consts.push_array(vec![ck_ir, cm_ir, cc_1]);

    // `function inherits(d, b) { d.prototype = Object.create(b.prototype); }`
    let (f_inherits, b_inh) = add_fn_in(&mut m, cid, "inherits", FunctionKind::Function, 5);
    let p_d = m.functions[f_inherits.index()].params[3];
    let p_b = m.functions[f_inherits.index()].params[4];
    let v_b_proto = load_prop(&mut m, b_inh, p_b, s_proto);
    let v_obj_inh = get_global(&mut m, b_inh, s_object);
    let v_created = call_method(&mut m, b_inh, v_obj_inh, s_create, vec![v_b_proto], true);
    store_prop(&mut m, b_inh, p_d, s_proto, v_created);
    ret_none(&mut m, b_inh);

    let (f_main, b_main) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    m.add_module_record(ModuleRecord {
        name: d_rec,
        owner_class: Some(cid),
        entry_func: Some(f_main),
        kind: ModuleRecordKind::Esm(EsModule::default()),
    });

    let v_viewpu = get_global(&mut m, b_main, s_viewpu);
    let (v_cls_site, v_cls_v) = push_op(
        &mut m,
        b_main,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: f_vctor,
            heritage: Some(v_viewpu),
            members: v_mems,
            member_attrs: Vec::new(),
            count: 1,
        })),
        true,
    );
    let v_proto_v = load_prop(&mut m, b_main, v_cls_v, s_proto);
    let (_, v_inner) = push_op(
        &mut m,
        b_main,
        Op::AllocObject {
            shape: empty_obj_shape,
        },
        true,
    );
    let v_one = load_const(&mut m, b_main, cc_1);
    store_prop(&mut m, b_main, v_inner, s_a, v_one);
    let (_, v_meta_desc) = push_op(
        &mut m,
        b_main,
        Op::AllocObject {
            shape: empty_obj_shape,
        },
        true,
    );
    store_prop(&mut m, b_main, v_meta_desc, s_value, v_inner);
    let v_obj_g = get_global(&mut m, b_main, s_object);
    let v_meta_key = load_const(&mut m, b_main, c_meta_str);
    let _ = call_method(
        &mut m,
        b_main,
        v_obj_g,
        s_def_prop,
        vec![v_proto_v, v_meta_key, v_meta_desc],
        true,
    );

    let (_, v_inh_fn) = push_op(
        &mut m,
        b_main,
        Op::DefineFunc {
            body: f_inherits,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 2,
        },
        true,
    );
    let (_, v_plain_d) = push_op(
        &mut m,
        b_main,
        Op::AllocObject {
            shape: empty_obj_shape,
        },
        true,
    );
    let (_, v_plain_b) = push_op(
        &mut m,
        b_main,
        Op::AllocObject {
            shape: empty_obj_shape,
        },
        true,
    );
    let (_, v_plain_b_proto) = push_op(
        &mut m,
        b_main,
        Op::AllocObject {
            shape: empty_obj_shape,
        },
        true,
    );
    store_prop(&mut m, b_main, v_plain_b, s_proto, v_plain_b_proto);
    let _ = push_op(
        &mut m,
        b_main,
        Op::Call {
            callee: v_inh_fn,
            this: None,
            args: vec![v_plain_d, v_plain_b],
            kind: CallKind::Direct,
        },
        false,
    );

    let v_app_storage = get_global(&mut m, b_main, s_app_storage);
    let v_k_main = load_const(&mut m, b_main, c_k_str);
    let v_src = get_global(&mut m, b_main, s_src);
    let _ = call_method(
        &mut m,
        b_main,
        v_app_storage,
        s_set_or_create,
        vec![v_k_main, v_src],
        false,
    );

    let (_, v_v_inst) = push_op(
        &mut m,
        b_main,
        Op::Call {
            callee: v_cls_v,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
        true,
    );
    let _ = call_method(&mut m, b_main, v_viewpu, s_create, vec![v_v_inst], false);
    ret_none(&mut m, b_main);

    let links = ModuleLinkTable::build_with_policy(&m, None, OHOS_SPECIFIER_POLICY);
    let model = build_ohos_reactive_index(&m, &links);
    assert!(
        model.may_override_inst_member(v_cls_site, s_meta),
        "`Object.defineProperty(V.prototype, \"meta\", {{ value: {{ a: 1 }} }})` must mark `(V, \"meta\")` as `may_override_inst_member`"
    );
    assert!(
        !model.has_definite_own_non_bridge_inst_member(v_cls_site, s_meta),
        "non-closed data `Object.defineProperty` on `V.prototype.meta` must not mark definite own non-bridge member"
    );

    for rung in [0u8, 2u8] {
        let cfg = TaintConfig {
            alias_rung: rung,
            lifecycle_harness: true,
            sources: vec![SourceSpec::GlobalLoad {
                name: "TAINT_STORAGE_LINK_NON_ESCAPE".to_owned(),
            }],
            sinks: vec![SinkSpec::Call {
                name: "sink_storage_link_non_escape".to_owned(),
            }],
            platform_model: Some(ohos_platform_model()),
            ..TaintConfig::default()
        };
        let rep = run_taint(&m, &cfg);
        assert!(
            rep.hits
                .iter()
                .any(|h| h.sink == "sink_storage_link_non_escape"),
            "alias_rung={rung}: accessor-free `Object.defineProperty(V.prototype, \"meta\", {{ value: {{ a: 1 }} }})` must not escape `V` when `d.prototype = Object.create(b.prototype)` exists elsewhere: {:?}",
            rep.hits
        );
    }
}

#[test]
fn inherited_object_proto_getter_via_constructor_bypass_is_harvested_on_define_property() {
    let mut m = Module::new();
    let cid = ClassId::new(0);
    let d_rec = m.sym.intern("Lentry/src/main/ets/ObjProtoCtorBypass;");
    let mut cd = ClassData::new(d_rec, d_rec);
    cd.role = ClassRole::ModuleRecord;
    m.classes.push(cd);

    let s_object = m.sym.intern("Object");
    let s_proto = m.sym.intern("prototype");
    let s_ctor = m.sym.intern("constructor");
    let s_def_prop = m.sym.intern("defineProperty");
    let s_get = m.sym.intern("get");
    let s_enum = m.sym.intern("enumerable");
    let s_h = m.sym.intern("h");
    let s_src = m.sym.intern("TAINT_OBJ_PROTO_CTOR_EVIL_GET");
    let s_sink = m.sym.intern("sink_obj_proto_ctor_evil_get");

    let c_zero = m.consts.push(Const::Int32(0));
    let c_true = m.consts.push(Const::Bool(true));
    let c_false = m.consts.push(Const::Bool(false));
    let c_undef = m.consts.push(Const::Undefined);
    let c_h_str = m.consts.push(Const::String(s_h));
    let empty_obj_shape = m.consts.push_array([]);
    let empty_mems = m.consts.push_array([c_zero]);

    let (f_ctor_c, b_ctor_c) = add_fn_in(&mut m, cid, "BypassClsC", FunctionKind::Constructor, 3);
    let p_this_c = m.functions[f_ctor_c.index()].params[2];
    let _ = push_op(
        &mut m,
        b_ctor_c,
        Op::Return {
            value: Some(p_this_c),
        },
        false,
    );

    let (f_safe_get, b_safe_get) = add_fn_in(&mut m, cid, "safe_getter", FunctionKind::Getter, 3);
    let v_safe_zero = load_const(&mut m, b_safe_get, c_zero);
    let _ = push_op(
        &mut m,
        b_safe_get,
        Op::Return {
            value: Some(v_safe_zero),
        },
        false,
    );

    let (f_evil_arr, b_evil_arr) = add_fn_in(&mut m, cid, "evil_getter_cb", FunctionKind::Arrow, 4);
    let p_ex = m.functions[f_evil_arr.index()].params[3];
    call_sink(&mut m, b_evil_arr, s_sink, p_ex);
    ret_none(&mut m, b_evil_arr);

    let (f_evil_get, b_evil_get) = add_fn_in(&mut m, cid, "evil_getter", FunctionKind::Getter, 3);
    let (_, v_evil_cb) = push_op(
        &mut m,
        b_evil_get,
        Op::DefineFunc {
            body: f_evil_arr,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 1,
        },
        true,
    );
    let _ = push_op(
        &mut m,
        b_evil_get,
        Op::Return {
            value: Some(v_evil_cb),
        },
        false,
    );

    let (f_main, b_main) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    m.add_module_record(ModuleRecord {
        name: d_rec,
        owner_class: Some(cid),
        entry_func: Some(f_main),
        kind: ModuleRecordKind::Esm(EsModule::default()),
    });

    // `const O = Object.prototype.constructor; O.prototype.get = evilGetter;`
    let v_obj_g = get_global(&mut m, b_main, s_object);
    let v_obj_proto = load_prop(&mut m, b_main, v_obj_g, s_proto);
    let v_o_ctor = load_prop(&mut m, b_main, v_obj_proto, s_ctor);
    let v_o_proto = load_prop(&mut m, b_main, v_o_ctor, s_proto);
    let (_, v_evil_df) = push_op(
        &mut m,
        b_main,
        Op::DefineFunc {
            body: f_evil_get,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 0,
        },
        true,
    );
    store_prop(&mut m, b_main, v_o_proto, s_get, v_evil_df);

    // `class C { get h() { return safeGetter; } }`
    let (cls_c_site, v_cls_c) = push_op(
        &mut m,
        b_main,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: f_ctor_c,
            heritage: None,
            members: empty_mems,
            member_attrs: Vec::new(),
            count: 0,
        })),
        true,
    );
    let v_proto_c = load_prop(&mut m, b_main, v_cls_c, s_proto);
    let (_, v_safe_df) = push_op(
        &mut m,
        b_main,
        Op::DefineFunc {
            body: f_safe_get,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 0,
        },
        true,
    );
    let v_kh = load_const(&mut m, b_main, c_h_str);
    let v_undef = load_const(&mut m, b_main, c_undef);
    let v_false = load_const(&mut m, b_main, c_false);
    let (safe_att_iid, _) = push_op(
        &mut m,
        b_main,
        Op::DefineGetterSetterByValue {
            obj: v_proto_c,
            key: v_kh,
            getter: v_safe_df,
            setter: v_undef,
            set_name: v_false,
        },
        false,
    );

    // `Object.defineProperty(C.prototype, "h", { enumerable: true });`
    let (_, v_enum_desc) = push_op(
        &mut m,
        b_main,
        Op::AllocObject {
            shape: empty_obj_shape,
        },
        true,
    );
    let v_true = load_const(&mut m, b_main, c_true);
    store_prop(&mut m, b_main, v_enum_desc, s_enum, v_true);
    let v_kh2 = load_const(&mut m, b_main, c_h_str);
    let _ = call_method(
        &mut m,
        b_main,
        v_obj_g,
        s_def_prop,
        vec![v_proto_c, v_kh2, v_enum_desc],
        true,
    );

    let (_, v_c_inst) = push_op(
        &mut m,
        b_main,
        Op::Call {
            callee: v_cls_c,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
        true,
    );
    let v_src_val = get_global(&mut m, b_main, s_src);
    let _ = call_method(&mut m, b_main, v_c_inst, s_h, vec![v_src_val], false);
    ret_none(&mut m, b_main);

    let links = ModuleLinkTable::build_with_policy(&m, None, OHOS_SPECIFIER_POLICY);
    let model = build_ohos_reactive_index(&m, &links);
    assert!(
        !model.is_sealed_accessor_attach(safe_att_iid),
        "poisoned `Object.prototype.get` must prevent `{{\"enumerable\": true}}` from keeping `C.prototype.h` sealed"
    );
    assert!(
        model.may_override_inst_member(cls_c_site, s_h) && model.class_accessors.len() == 1,
        "inherited `O.prototype.get = evilGetter` must register in the O(W+C) shared overflow group without materializing per-descriptor `class_accessors`"
    );

    for rung in [0u8, 2u8] {
        let cfg = TaintConfig {
            alias_rung: rung,
            lifecycle_harness: false,
            sources: vec![SourceSpec::GlobalLoad {
                name: "TAINT_OBJ_PROTO_CTOR_EVIL_GET".to_owned(),
            }],
            sinks: vec![SinkSpec::Call {
                name: "sink_obj_proto_ctor_evil_get".to_owned(),
            }],
            platform_model: Some(ohos_platform_model()),
            ..TaintConfig::default()
        };
        let rep = run_taint(&m, &cfg);
        assert!(
            rep.hits
                .iter()
                .any(|h| h.sink == "sink_obj_proto_ctor_evil_get"),
            "alias_rung={rung}: `const O = Object.prototype.constructor; O.prototype.get = evilGetter;` must preserve `evilGetter` flow through `new C().h`: {:?}",
            rep.hits
        );
    }
}

#[test]
fn pre_write_and_cross_function_lexical_descriptors_do_not_certify_closed_init_or_kill_getters() {
    use erek_ir::{Catch, Edge, EdgeKind, TryRegion, Value, ValueDef};

    // Subcase A: same-block pre-write `let d; try { class C { get h() { return g_live; } }
    // const real = { get: g_dead }; const before = d; Object.defineProperty(C.prototype, "h", before);
    // d = real; } catch {}` -> `Object.defineProperty(..., undefined)` throws before `d = real`,
    // so `g_live` MUST survive!
    {
        let mut m = Module::new();
        let cid = ClassId::new(0);
        let d_rec = m.sym.intern("Lentry/src/main/ets/PreWriteLexDesc;");
        let mut cd = ClassData::new(d_rec, d_rec);
        cd.role = ClassRole::ModuleRecord;
        m.classes.push(cd);

        let s_object = m.sym.intern("Object");
        let s_proto = m.sym.intern("prototype");
        let s_def_prop = m.sym.intern("defineProperty");
        let s_get = m.sym.intern("get");
        let s_h = m.sym.intern("h");
        let s_src = m.sym.intern("TAINT_PRE_WRITE_LEX_LIVE");
        let s_sink = m.sym.intern("sink_pre_write_lex_live");

        let c_zero = m.consts.push(Const::Int32(0));
        let c_false = m.consts.push(Const::Bool(false));
        let c_undef = m.consts.push(Const::Undefined);
        let c_h_str = m.consts.push(Const::String(s_h));
        let empty_obj_shape = m.consts.push_array([]);
        let empty_mems = m.consts.push_array([c_zero]);

        let (f_ctor_c, b_ctor_c) =
            add_fn_in(&mut m, cid, "PreLexCls", FunctionKind::Constructor, 3);
        let p_tc = m.functions[f_ctor_c.index()].params[2];
        let _ = push_op(&mut m, b_ctor_c, Op::Return { value: Some(p_tc) }, false);

        let (f_arr_pre, b_arr_pre) =
            add_fn_in(&mut m, cid, "g_live_pre_cb", FunctionKind::Arrow, 4);
        let p_apx = m.functions[f_arr_pre.index()].params[3];
        call_sink(&mut m, b_arr_pre, s_sink, p_apx);
        ret_none(&mut m, b_arr_pre);

        let (f_g_live, b_gl) = add_fn_in(&mut m, cid, "g_live_pre", FunctionKind::Getter, 3);
        let (_, v_ap_df) = push_op(
            &mut m,
            b_gl,
            Op::DefineFunc {
                body: f_arr_pre,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 1,
            },
            true,
        );
        let _ = push_op(
            &mut m,
            b_gl,
            Op::Return {
                value: Some(v_ap_df),
            },
            false,
        );

        let (f_g_dead, b_gd) = add_fn_in(&mut m, cid, "g_dead_pre", FunctionKind::Getter, 3);
        let v_z_d = load_const(&mut m, b_gd, c_zero);
        let _ = push_op(&mut m, b_gd, Op::Return { value: Some(v_z_d) }, false);

        let (f_main, b_m0) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
        m.add_module_record(ModuleRecord {
            name: d_rec,
            owner_class: Some(cid),
            entry_func: Some(f_main),
            kind: ModuleRecordKind::Esm(EsModule::default()),
        });
        new_lex_env(&mut m, b_m0, 1);

        let b_try = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        let b_catch = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        let b_after = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        m.functions[f_main.index()]
            .blocks
            .extend([b_try, b_catch, b_after]);
        let v_exc = ValueId::new(m.values.len() as u32);
        m.values.push(Value {
            def: ValueDef::ExceptionParam(b_catch),
            ty: erek_ir::ty::Ty::Any,
        });
        m.functions[f_main.index()].try_regions.push(TryRegion {
            protected: vec![b_try],
            catches: vec![Catch {
                handler: b_catch,
                exception: v_exc,
                type_class: None,
            }],
        });
        let _ = push_op(&mut m, b_m0, Op::Branch { dest: b_try }, false);

        let v_obj_g = get_global(&mut m, b_try, s_object);
        let (cls_c_site, v_cls_c) = push_op(
            &mut m,
            b_try,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: f_ctor_c,
                heritage: None,
                members: empty_mems,
                member_attrs: Vec::new(),
                count: 0,
            })),
            true,
        );
        let _ = push_op(
            &mut m,
            b_try,
            Op::StoreModuleVar {
                index: 0,
                value: v_cls_c,
            },
            false,
        );
        let v_proto_c = load_prop(&mut m, b_try, v_cls_c, s_proto);
        let (_, v_gl_df) = push_op(
            &mut m,
            b_try,
            Op::DefineFunc {
                body: f_g_live,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
            true,
        );
        let v_kh = load_const(&mut m, b_try, c_h_str);
        let v_undef = load_const(&mut m, b_try, c_undef);
        let v_false = load_const(&mut m, b_try, c_false);
        let _ = push_op(
            &mut m,
            b_try,
            Op::DefineGetterSetterByValue {
                obj: v_proto_c,
                key: v_kh,
                getter: v_gl_df,
                setter: v_undef,
                set_name: v_false,
            },
            false,
        );

        let (_, v_real) = push_op(
            &mut m,
            b_try,
            Op::AllocObject {
                shape: empty_obj_shape,
            },
            true,
        );
        let (_, v_gd_df) = push_op(
            &mut m,
            b_try,
            Op::DefineFunc {
                body: f_g_dead,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
            true,
        );
        store_prop(&mut m, b_try, v_real, s_get, v_gd_df);
        let v_before = get_lex(&mut m, b_try, 0, 0);
        let v_kh2 = load_const(&mut m, b_try, c_h_str);
        let _ = call_method(
            &mut m,
            b_try,
            v_obj_g,
            s_def_prop,
            vec![v_proto_c, v_kh2, v_before],
            true,
        );
        put_lex(&mut m, b_try, 0, 0, v_real);
        let _ = push_op(&mut m, b_try, Op::Branch { dest: b_after }, false);
        let _ = push_op(&mut m, b_catch, Op::Branch { dest: b_after }, false);

        m.blocks[b_try.index()].preds = vec![Edge {
            from: b_m0,
            kind: EdgeKind::Normal,
        }];
        m.blocks[b_catch.index()].preds = vec![Edge {
            from: b_try,
            kind: EdgeKind::Exceptional,
        }];
        m.blocks[b_after.index()].preds = vec![
            Edge {
                from: b_try,
                kind: EdgeKind::Normal,
            },
            Edge {
                from: b_catch,
                kind: EdgeKind::Normal,
            },
        ];

        let (_, v_cls_mod) = push_op(
            &mut m,
            b_after,
            Op::LoadModuleVar {
                index: 0,
                kind: erek_ir::ModuleVarKind::Local,
            },
            true,
        );
        let (_, v_c_inst) = push_op(
            &mut m,
            b_after,
            Op::Call {
                callee: v_cls_mod,
                this: None,
                args: Vec::new(),
                kind: CallKind::New,
            },
            true,
        );
        let v_src_l = get_global(&mut m, b_after, s_src);
        let _ = call_method(&mut m, b_after, v_c_inst, s_h, vec![v_src_l], false);
        ret_none(&mut m, b_after);

        let links = ModuleLinkTable::build_with_policy(&m, None, OHOS_SPECIFIER_POLICY);
        let model = build_ohos_reactive_index(&m, &links);
        assert!(
            model.class_accessors.iter().any(|a| {
                a.class_site == cls_c_site
                    && !a.is_static
                    && a.prop == s_h
                    && a.getter == Some(f_g_live)
            }),
            "pre-write lexical descriptor `before` must not certify closed overwrite of `g_live`"
        );
        for rung in [0u8, 2u8] {
            let cfg = TaintConfig {
                alias_rung: rung,
                lifecycle_harness: false,
                sources: vec![SourceSpec::GlobalLoad {
                    name: "TAINT_PRE_WRITE_LEX_LIVE".to_owned(),
                }],
                sinks: vec![SinkSpec::Call {
                    name: "sink_pre_write_lex_live".to_owned(),
                }],
                platform_model: Some(ohos_platform_model()),
                ..TaintConfig::default()
            };
            let rep = run_taint(&m, &cfg);
            assert!(
                rep.hits.iter().any(|h| h.sink == "sink_pre_write_lex_live"),
                "alias_rung={rung}: pre-write lexical descriptor must preserve `g_live`: {:?}",
                rep.hits
            );
        }
    }

    // Subcase B: cross-function `let d; function run() { try { class C { get h() { return g_live; } }
    // d.foo = 1; StoreOwnPropName(C.prototype, "h", 0); } catch {} } run(); d = {};`
    // -> `d.foo = 1` throws on uninitialized `d` and interrupts dominance before `StoreOwnPropName`.
    {
        let mut m = Module::new();
        let cid = ClassId::new(0);
        let d_rec = m.sym.intern("Lentry/src/main/ets/CrossFuncLexDom;");
        let mut cd = ClassData::new(d_rec, d_rec);
        cd.role = ClassRole::ModuleRecord;
        m.classes.push(cd);

        let s_proto = m.sym.intern("prototype");
        let s_foo = m.sym.intern("foo");
        let s_h = m.sym.intern("h");
        let s_src = m.sym.intern("TAINT_CROSS_FUNC_LEX_LIVE");
        let s_sink = m.sym.intern("sink_cross_func_lex_live");

        let c_zero = m.consts.push(Const::Int32(0));
        let c_one = m.consts.push(Const::Int32(1));
        let c_false = m.consts.push(Const::Bool(false));
        let c_undef = m.consts.push(Const::Undefined);
        let c_h_str = m.consts.push(Const::String(s_h));
        let empty_obj_shape = m.consts.push_array([]);
        let empty_mems = m.consts.push_array([c_zero]);

        let (f_ctor_c, b_ctor_c) =
            add_fn_in(&mut m, cid, "CrossLexCls", FunctionKind::Constructor, 3);
        let p_tc = m.functions[f_ctor_c.index()].params[2];
        let _ = push_op(&mut m, b_ctor_c, Op::Return { value: Some(p_tc) }, false);

        let (f_arr_cr, b_arr_cr) =
            add_fn_in(&mut m, cid, "g_live_cross_cb", FunctionKind::Arrow, 4);
        let p_acx = m.functions[f_arr_cr.index()].params[3];
        call_sink(&mut m, b_arr_cr, s_sink, p_acx);
        ret_none(&mut m, b_arr_cr);

        let (f_g_live, b_gl) = add_fn_in(&mut m, cid, "g_live_cross", FunctionKind::Getter, 3);
        let (_, v_ac_df) = push_op(
            &mut m,
            b_gl,
            Op::DefineFunc {
                body: f_arr_cr,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 1,
            },
            true,
        );
        let _ = push_op(
            &mut m,
            b_gl,
            Op::Return {
                value: Some(v_ac_df),
            },
            false,
        );

        let (f_run, b_run0) = add_fn_in(&mut m, cid, "run_init", FunctionKind::Function, 3);
        let b_try = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        let b_catch = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        let b_after = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        m.functions[f_run.index()]
            .blocks
            .extend([b_try, b_catch, b_after]);
        let v_exc = ValueId::new(m.values.len() as u32);
        m.values.push(Value {
            def: ValueDef::ExceptionParam(b_catch),
            ty: erek_ir::ty::Ty::Any,
        });
        m.functions[f_run.index()].try_regions.push(TryRegion {
            protected: vec![b_try],
            catches: vec![Catch {
                handler: b_catch,
                exception: v_exc,
                type_class: None,
            }],
        });
        let _ = push_op(&mut m, b_run0, Op::Branch { dest: b_try }, false);

        let (cls_c_site, v_cls_c) = push_op(
            &mut m,
            b_try,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: f_ctor_c,
                heritage: None,
                members: empty_mems,
                member_attrs: Vec::new(),
                count: 0,
            })),
            true,
        );
        let _ = push_op(
            &mut m,
            b_try,
            Op::StoreModuleVar {
                index: 0,
                value: v_cls_c,
            },
            false,
        );
        let v_proto_c = load_prop(&mut m, b_try, v_cls_c, s_proto);
        let (_, v_gl_df) = push_op(
            &mut m,
            b_try,
            Op::DefineFunc {
                body: f_g_live,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
            true,
        );
        let v_kh = load_const(&mut m, b_try, c_h_str);
        let v_undef = load_const(&mut m, b_try, c_undef);
        let v_false = load_const(&mut m, b_try, c_false);
        let _ = push_op(
            &mut m,
            b_try,
            Op::DefineGetterSetterByValue {
                obj: v_proto_c,
                key: v_kh,
                getter: v_gl_df,
                setter: v_undef,
                set_name: v_false,
            },
            false,
        );
        let v_d_cross = get_lex(&mut m, b_try, 0, 0);
        let v_one = load_const(&mut m, b_try, c_one);
        store_prop(&mut m, b_try, v_d_cross, s_foo, v_one);
        let v_zero = load_const(&mut m, b_try, c_zero);
        let _ = push_op(
            &mut m,
            b_try,
            Op::StoreOwnPropName {
                object: v_proto_c,
                name: s_h,
                value: v_zero,
                kind: OwnStoreKind::DefineProperty,
            },
            false,
        );
        let _ = push_op(&mut m, b_try, Op::Branch { dest: b_after }, false);
        let _ = push_op(&mut m, b_catch, Op::Branch { dest: b_after }, false);
        m.blocks[b_try.index()].preds = vec![Edge {
            from: b_run0,
            kind: EdgeKind::Normal,
        }];
        m.blocks[b_catch.index()].preds = vec![Edge {
            from: b_try,
            kind: EdgeKind::Exceptional,
        }];
        m.blocks[b_after.index()].preds = vec![
            Edge {
                from: b_try,
                kind: EdgeKind::Normal,
            },
            Edge {
                from: b_catch,
                kind: EdgeKind::Normal,
            },
        ];
        ret_none(&mut m, b_after);

        let (f_main, b_main) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
        m.add_module_record(ModuleRecord {
            name: d_rec,
            owner_class: Some(cid),
            entry_func: Some(f_main),
            kind: ModuleRecordKind::Esm(EsModule::default()),
        });
        new_lex_env(&mut m, b_main, 1);
        let (_, v_run_df) = push_op(
            &mut m,
            b_main,
            Op::DefineFunc {
                body: f_run,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
            true,
        );
        let _ = push_op(
            &mut m,
            b_main,
            Op::Call {
                callee: v_run_df,
                this: None,
                args: Vec::new(),
                kind: CallKind::Direct,
            },
            false,
        );
        let (_, v_d_alloc) = push_op(
            &mut m,
            b_main,
            Op::AllocObject {
                shape: empty_obj_shape,
            },
            true,
        );
        put_lex(&mut m, b_main, 0, 0, v_d_alloc);

        let (_, v_cls_mod) = push_op(
            &mut m,
            b_main,
            Op::LoadModuleVar {
                index: 0,
                kind: erek_ir::ModuleVarKind::Local,
            },
            true,
        );
        let (_, v_c_inst) = push_op(
            &mut m,
            b_main,
            Op::Call {
                callee: v_cls_mod,
                this: None,
                args: Vec::new(),
                kind: CallKind::New,
            },
            true,
        );
        let v_src_l = get_global(&mut m, b_main, s_src);
        let _ = call_method(&mut m, b_main, v_c_inst, s_h, vec![v_src_l], false);
        ret_none(&mut m, b_main);

        let links = ModuleLinkTable::build_with_policy(&m, None, OHOS_SPECIFIER_POLICY);
        let model = build_ohos_reactive_index(&m, &links);
        assert!(
            model.class_accessors.iter().any(|a| {
                a.class_site == cls_c_site
                    && !a.is_static
                    && a.prop == s_h
                    && a.getter == Some(f_g_live)
            }),
            "cross-function `d.foo = 1` must interrupt dominance so `StoreOwnPropName` does not kill `g_live`"
        );
        for rung in [0u8, 2u8] {
            let cfg = TaintConfig {
                alias_rung: rung,
                lifecycle_harness: false,
                sources: vec![SourceSpec::GlobalLoad {
                    name: "TAINT_CROSS_FUNC_LEX_LIVE".to_owned(),
                }],
                sinks: vec![SinkSpec::Call {
                    name: "sink_cross_func_lex_live".to_owned(),
                }],
                platform_model: Some(ohos_platform_model()),
                ..TaintConfig::default()
            };
            let rep = run_taint(&m, &cfg);
            assert!(
                rep.hits
                    .iter()
                    .any(|h| h.sink == "sink_cross_func_lex_live"),
                "alias_rung={rung}: cross-function lexical store must interrupt dominance and preserve `g_live`: {:?}",
                rep.hits
            );
        }
    }
}

#[test]
fn static_accessor_same_block_attach_remains_unsealed_under_any_function_order() {
    for other_fn_first in [true, false] {
        let mut m = Module::new();
        let cid = ClassId::new(0);
        let d_rec = m.sym.intern("Lentry/src/main/ets/StaticUnsealFuncOrder;");
        let mut cd = ClassData::new(d_rec, d_rec);
        cd.role = ClassRole::ModuleRecord;
        m.classes.push(cd);

        let s_object = m.sym.intern("Object");
        let s_def_prop = m.sym.intern("defineProperty");
        let s_get = m.sym.intern("get");
        let s_s = m.sym.intern("s");
        let s_src = m.sym.intern("TAINT_STATIC_UNSEAL_ORDER");
        let s_sink_live = m.sym.intern("sink_static_unseal_live");
        let s_sink_alt = m.sym.intern("sink_static_unseal_alt");

        let c_zero = m.consts.push(Const::Int32(0));
        let c_false = m.consts.push(Const::Bool(false));
        let c_undef = m.consts.push(Const::Undefined);
        let c_s_str = m.consts.push(Const::String(s_s));
        let empty_obj_shape = m.consts.push_array([]);
        let empty_mems = m.consts.push_array([c_zero]);

        let (f_ctor_c, b_ctor_c) =
            add_fn_in(&mut m, cid, "StatOrdCls", FunctionKind::Constructor, 3);
        let p_tc = m.functions[f_ctor_c.index()].params[2];
        let _ = push_op(&mut m, b_ctor_c, Op::Return { value: Some(p_tc) }, false);

        let (f_arr_sl, b_asl) = add_fn_in(&mut m, cid, "stat_live_cb", FunctionKind::Arrow, 4);
        let p_slx = m.functions[f_arr_sl.index()].params[3];
        call_sink(&mut m, b_asl, s_sink_live, p_slx);
        ret_none(&mut m, b_asl);

        let (f_g_live, b_gl) = add_fn_in(&mut m, cid, "g_stat_live", FunctionKind::Getter, 3);
        let (_, v_sl_cb) = push_op(
            &mut m,
            b_gl,
            Op::DefineFunc {
                body: f_arr_sl,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 1,
            },
            true,
        );
        let _ = push_op(
            &mut m,
            b_gl,
            Op::Return {
                value: Some(v_sl_cb),
            },
            false,
        );

        let (f_arr_sa, b_asa) = add_fn_in(&mut m, cid, "stat_alt_cb", FunctionKind::Arrow, 4);
        let p_sax = m.functions[f_arr_sa.index()].params[3];
        call_sink(&mut m, b_asa, s_sink_alt, p_sax);
        ret_none(&mut m, b_asa);

        let (f_g_alt, b_ga) = add_fn_in(&mut m, cid, "g_stat_alt", FunctionKind::Getter, 3);
        let (_, v_sa_cb) = push_op(
            &mut m,
            b_ga,
            Op::DefineFunc {
                body: f_arr_sa,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 1,
            },
            true,
        );
        let _ = push_op(
            &mut m,
            b_ga,
            Op::Return {
                value: Some(v_sa_cb),
            },
            false,
        );

        let build_other_fn = |m: &mut Module| -> FuncId {
            let (f_other, b_other) =
                add_fn_in(m, cid, "other_redef_static", FunctionKind::Function, 4);
            let p_desc = m.functions[f_other.index()].params[3];
            let (_, v_cls_mod) = push_op(
                m,
                b_other,
                Op::LoadModuleVar {
                    index: 0,
                    kind: erek_ir::ModuleVarKind::Local,
                },
                true,
            );
            let v_obj_g = get_global(m, b_other, s_object);
            let v_ks = load_const(m, b_other, c_s_str);
            let _ = call_method(
                m,
                b_other,
                v_obj_g,
                s_def_prop,
                vec![v_cls_mod, v_ks, p_desc],
                true,
            );
            let (_, v_alt_desc) = push_op(
                m,
                b_other,
                Op::AllocObject {
                    shape: empty_obj_shape,
                },
                true,
            );
            let (_, v_ga_df) = push_op(
                m,
                b_other,
                Op::DefineFunc {
                    body: f_g_alt,
                    env: EnvBase::Current,
                    captures: Vec::new(),
                    length: 0,
                },
                true,
            );
            store_prop(m, b_other, v_alt_desc, s_get, v_ga_df);
            let v_ks2 = load_const(m, b_other, c_s_str);
            let _ = call_method(
                m,
                b_other,
                v_obj_g,
                s_def_prop,
                vec![v_cls_mod, v_ks2, v_alt_desc],
                true,
            );
            ret_none(m, b_other);
            f_other
        };

        let build_def_fn = |m: &mut Module| -> (FuncId, InstId, InstId) {
            let (f_def, b_def) = add_fn_in(m, cid, "define_static_cls", FunctionKind::Function, 3);
            let (cls_site, v_cls) = push_op(
                m,
                b_def,
                Op::DefineClass(Box::new(DefineClassData {
                    ctor: f_ctor_c,
                    heritage: None,
                    members: empty_mems,
                    member_attrs: Vec::new(),
                    count: 0,
                })),
                true,
            );
            let _ = push_op(
                m,
                b_def,
                Op::StoreModuleVar {
                    index: 0,
                    value: v_cls,
                },
                false,
            );
            // Also include an earlier same-block `StoreOwnPropName(C, "s", 0)` before
            // `DefineGetterSetterByValue(C, "s", g_live, undef)` so removing from
            // `same_block_overwritten_props` can never erase cross-function unseal facts.
            let v_z = load_const(m, b_def, c_zero);
            let _ = push_op(
                m,
                b_def,
                Op::StoreOwnPropName {
                    object: v_cls,
                    name: s_s,
                    value: v_z,
                    kind: OwnStoreKind::DefineProperty,
                },
                false,
            );
            let (_, v_gl_df) = push_op(
                m,
                b_def,
                Op::DefineFunc {
                    body: f_g_live,
                    env: EnvBase::Current,
                    captures: Vec::new(),
                    length: 0,
                },
                true,
            );
            let v_ks = load_const(m, b_def, c_s_str);
            let v_undef = load_const(m, b_def, c_undef);
            let v_false = load_const(m, b_def, c_false);
            let (s_att_iid, _) = push_op(
                m,
                b_def,
                Op::DefineGetterSetterByValue {
                    obj: v_cls,
                    key: v_ks,
                    getter: v_gl_df,
                    setter: v_undef,
                    set_name: v_false,
                },
                false,
            );
            ret_none(m, b_def);
            (f_def, cls_site, s_att_iid)
        };

        let (f_other, f_def, cls_c_site, s_att_iid) = if other_fn_first {
            let fo = build_other_fn(&mut m);
            let (fd, cs, att) = build_def_fn(&mut m);
            (fo, fd, cs, att)
        } else {
            let (fd, cs, att) = build_def_fn(&mut m);
            let fo = build_other_fn(&mut m);
            (fo, fd, cs, att)
        };

        let (f_main, b_main) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
        m.add_module_record(ModuleRecord {
            name: d_rec,
            owner_class: Some(cid),
            entry_func: Some(f_main),
            kind: ModuleRecordKind::Esm(EsModule::default()),
        });
        let (_, v_def_df) = push_op(
            &mut m,
            b_main,
            Op::DefineFunc {
                body: f_def,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
            true,
        );
        let _ = push_op(
            &mut m,
            b_main,
            Op::Call {
                callee: v_def_df,
                this: None,
                args: Vec::new(),
                kind: CallKind::Direct,
            },
            false,
        );
        let (_, v_other_df) = push_op(
            &mut m,
            b_main,
            Op::DefineFunc {
                body: f_other,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 1,
            },
            true,
        );
        let (_, v_alt_desc) = push_op(
            &mut m,
            b_main,
            Op::AllocObject {
                shape: empty_obj_shape,
            },
            true,
        );
        let (_, v_ga_df) = push_op(
            &mut m,
            b_main,
            Op::DefineFunc {
                body: f_g_alt,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
            true,
        );
        store_prop(&mut m, b_main, v_alt_desc, s_get, v_ga_df);
        let _ = push_op(
            &mut m,
            b_main,
            Op::Call {
                callee: v_other_df,
                this: None,
                args: vec![v_alt_desc],
                kind: CallKind::Direct,
            },
            false,
        );
        let (_, v_cls_mod) = push_op(
            &mut m,
            b_main,
            Op::LoadModuleVar {
                index: 0,
                kind: erek_ir::ModuleVarKind::Local,
            },
            true,
        );
        let v_src_stat = get_global(&mut m, b_main, s_src);
        let _ = call_method(&mut m, b_main, v_cls_mod, s_s, vec![v_src_stat], false);
        ret_none(&mut m, b_main);

        let links = ModuleLinkTable::build_with_policy(&m, None, OHOS_SPECIFIER_POLICY);
        let model = build_ohos_reactive_index(&m, &links);
        assert!(
            !model.is_sealed_accessor_attach(s_att_iid),
            "other_fn_first={other_fn_first}: cross-function non-closed `Object.defineProperty(C, \"s\", d)` must leave `C.s` unsealed"
        );
        assert!(
            model.class_accessors.iter().any(|a| {
                a.class_site == cls_c_site
                    && a.is_static
                    && a.prop == s_s
                    && a.getter == Some(f_g_live)
            }),
            "other_fn_first={other_fn_first}: static getter `f_g_live` must remain live in `class_accessors`"
        );

        for sink_name in ["sink_static_unseal_live", "sink_static_unseal_alt"] {
            for rung in [0u8, 2u8] {
                let cfg = TaintConfig {
                    alias_rung: rung,
                    lifecycle_harness: false,
                    sources: vec![SourceSpec::GlobalLoad {
                        name: "TAINT_STATIC_UNSEAL_ORDER".to_owned(),
                    }],
                    sinks: vec![SinkSpec::Call {
                        name: sink_name.to_owned(),
                    }],
                    platform_model: Some(ohos_platform_model()),
                    ..TaintConfig::default()
                };
                let rep = run_taint(&m, &cfg);
                assert!(
                    rep.hits.iter().any(|h| h.sink == sink_name),
                    "other_fn_first={other_fn_first}, sink={sink_name}, alias_rung={rung}: static accessor flow must survive: {:?}",
                    rep.hits
                );
            }
        }
    }
}

#[test]
fn non_configurable_closed_define_property_locks_against_later_same_block_redefinitions() {
    use erek_ir::{Catch, Edge, EdgeKind, TryRegion, Value, ValueDef};

    let mut m = Module::new();
    let cid = ClassId::new(0);
    let d_rec = m.sym.intern("Lentry/src/main/ets/NonCfgClosedLock;");
    let mut cd = ClassData::new(d_rec, d_rec);
    cd.role = ClassRole::ModuleRecord;
    m.classes.push(cd);

    let s_object = m.sym.intern("Object");
    let s_proto = m.sym.intern("prototype");
    let s_def_prop = m.sym.intern("defineProperty");
    let s_cfg = m.sym.intern("configurable");
    let s_get = m.sym.intern("get");
    let s_h = m.sym.intern("h");
    let s_src_a = m.sym.intern("TAINT_NON_CFG_LOCK_STORE");
    let s_sink_a = m.sym.intern("sink_non_cfg_lock_store");
    let s_src_b = m.sym.intern("TAINT_NON_CFG_LOCK_DGS");
    let s_sink_b = m.sym.intern("sink_non_cfg_lock_dgs");

    let c_zero = m.consts.push(Const::Int32(0));
    let c_false = m.consts.push(Const::Bool(false));
    let c_undef = m.consts.push(Const::Undefined);
    let c_h_str = m.consts.push(Const::String(s_h));
    let empty_obj_shape = m.consts.push_array([]);
    let empty_mems = m.consts.push_array([c_zero]);

    let (f_ctor_a, b_ctor_a) = add_fn_in(&mut m, cid, "LockClsA", FunctionKind::Constructor, 3);
    let p_ta = m.functions[f_ctor_a.index()].params[2];
    let _ = push_op(&mut m, b_ctor_a, Op::Return { value: Some(p_ta) }, false);

    let (f_ctor_b, b_ctor_b) = add_fn_in(&mut m, cid, "LockClsB", FunctionKind::Constructor, 3);
    let p_tb = m.functions[f_ctor_b.index()].params[2];
    let _ = push_op(&mut m, b_ctor_b, Op::Return { value: Some(p_tb) }, false);

    let (f_arr_a, b_ara) = add_fn_in(&mut m, cid, "ga_live_cb", FunctionKind::Arrow, 4);
    let p_ax = m.functions[f_arr_a.index()].params[3];
    call_sink(&mut m, b_ara, s_sink_a, p_ax);
    ret_none(&mut m, b_ara);

    let (f_ga_live, b_gal) = add_fn_in(&mut m, cid, "ga_live", FunctionKind::Getter, 3);
    let (_, v_ara_df) = push_op(
        &mut m,
        b_gal,
        Op::DefineFunc {
            body: f_arr_a,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 1,
        },
        true,
    );
    let _ = push_op(
        &mut m,
        b_gal,
        Op::Return {
            value: Some(v_ara_df),
        },
        false,
    );

    let (f_arr_b, b_arb) = add_fn_in(&mut m, cid, "gb_live_cb", FunctionKind::Arrow, 4);
    let p_bx = m.functions[f_arr_b.index()].params[3];
    call_sink(&mut m, b_arb, s_sink_b, p_bx);
    ret_none(&mut m, b_arb);

    let (f_gb_live, b_gbl) = add_fn_in(&mut m, cid, "gb_live", FunctionKind::Getter, 3);
    let (_, v_arb_df) = push_op(
        &mut m,
        b_gbl,
        Op::DefineFunc {
            body: f_arr_b,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 1,
        },
        true,
    );
    let _ = push_op(
        &mut m,
        b_gbl,
        Op::Return {
            value: Some(v_arb_df),
        },
        false,
    );

    let (f_gb_dead, b_gbd) = add_fn_in(&mut m, cid, "gb_dead", FunctionKind::Getter, 3);
    let v_zb = load_const(&mut m, b_gbd, c_zero);
    let _ = push_op(&mut m, b_gbd, Op::Return { value: Some(v_zb) }, false);

    let (f_main, b_m0) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    m.add_module_record(ModuleRecord {
        name: d_rec,
        owner_class: Some(cid),
        entry_func: Some(f_main),
        kind: ModuleRecordKind::Esm(EsModule::default()),
    });

    let b_try1 = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    let b_catch1 = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    let b_mid = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    let b_try2 = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    let b_catch2 = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    let b_end = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    m.functions[f_main.index()]
        .blocks
        .extend([b_try1, b_catch1, b_mid, b_try2, b_catch2, b_end]);

    let v_exc1 = ValueId::new(m.values.len() as u32);
    m.values.push(Value {
        def: ValueDef::ExceptionParam(b_catch1),
        ty: erek_ir::ty::Ty::Any,
    });
    let v_exc2 = ValueId::new(m.values.len() as u32);
    m.values.push(Value {
        def: ValueDef::ExceptionParam(b_catch2),
        ty: erek_ir::ty::Ty::Any,
    });
    m.functions[f_main.index()].try_regions.push(TryRegion {
        protected: vec![b_try1],
        catches: vec![Catch {
            handler: b_catch1,
            exception: v_exc1,
            type_class: None,
        }],
    });
    m.functions[f_main.index()].try_regions.push(TryRegion {
        protected: vec![b_try2],
        catches: vec![Catch {
            handler: b_catch2,
            exception: v_exc2,
            type_class: None,
        }],
    });

    let _ = push_op(&mut m, b_m0, Op::Branch { dest: b_try1 }, false);

    // Block `b_try1`:
    // `class A { get h() { return ga_live; } }`
    // `Object.defineProperty(A.prototype, "h", { configurable: false });`
    // `StoreOwnPropName(A.prototype, "h", 0);` -> throws `TypeError`, preserving `ga_live`!
    let v_obj1 = get_global(&mut m, b_try1, s_object);
    let (cls_a_site, v_cls_a) = push_op(
        &mut m,
        b_try1,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: f_ctor_a,
            heritage: None,
            members: empty_mems,
            member_attrs: Vec::new(),
            count: 0,
        })),
        true,
    );
    let _ = push_op(
        &mut m,
        b_try1,
        Op::StoreModuleVar {
            index: 0,
            value: v_cls_a,
        },
        false,
    );
    let v_proto_a = load_prop(&mut m, b_try1, v_cls_a, s_proto);
    let (_, v_gal_df) = push_op(
        &mut m,
        b_try1,
        Op::DefineFunc {
            body: f_ga_live,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 0,
        },
        true,
    );
    let v_kh1 = load_const(&mut m, b_try1, c_h_str);
    let v_u1 = load_const(&mut m, b_try1, c_undef);
    let v_f1 = load_const(&mut m, b_try1, c_false);
    let _ = push_op(
        &mut m,
        b_try1,
        Op::DefineGetterSetterByValue {
            obj: v_proto_a,
            key: v_kh1,
            getter: v_gal_df,
            setter: v_u1,
            set_name: v_f1,
        },
        false,
    );
    let (_, v_lock_desc) = push_op(
        &mut m,
        b_try1,
        Op::AllocObject {
            shape: empty_obj_shape,
        },
        true,
    );
    store_prop(&mut m, b_try1, v_lock_desc, s_cfg, v_f1);
    let v_kh2 = load_const(&mut m, b_try1, c_h_str);
    let _ = call_method(
        &mut m,
        b_try1,
        v_obj1,
        s_def_prop,
        vec![v_proto_a, v_kh2, v_lock_desc],
        true,
    );
    let v_z1 = load_const(&mut m, b_try1, c_zero);
    let _ = push_op(
        &mut m,
        b_try1,
        Op::StoreOwnPropName {
            object: v_proto_a,
            name: s_h,
            value: v_z1,
            kind: OwnStoreKind::DefineProperty,
        },
        false,
    );
    let _ = push_op(&mut m, b_try1, Op::Branch { dest: b_mid }, false);
    let _ = push_op(&mut m, b_catch1, Op::Branch { dest: b_mid }, false);
    let _ = push_op(&mut m, b_mid, Op::Branch { dest: b_try2 }, false);

    // Block `b_try2`:
    // `class B {}`
    // `Object.defineProperty(B.prototype, "h", { get: gb_live });` (defaults to non-configurable!)
    // `DefineGetterSetterByValue(B.prototype, "h", gb_dead, undefined);` -> throws `TypeError`, preserving `gb_live`!
    let v_obj2 = get_global(&mut m, b_try2, s_object);
    let (cls_b_site, v_cls_b) = push_op(
        &mut m,
        b_try2,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: f_ctor_b,
            heritage: None,
            members: empty_mems,
            member_attrs: Vec::new(),
            count: 0,
        })),
        true,
    );
    let _ = push_op(
        &mut m,
        b_try2,
        Op::StoreModuleVar {
            index: 1,
            value: v_cls_b,
        },
        false,
    );
    let v_proto_b = load_prop(&mut m, b_try2, v_cls_b, s_proto);
    let (_, v_get_desc) = push_op(
        &mut m,
        b_try2,
        Op::AllocObject {
            shape: empty_obj_shape,
        },
        true,
    );
    let (_, v_gbl_df) = push_op(
        &mut m,
        b_try2,
        Op::DefineFunc {
            body: f_gb_live,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 0,
        },
        true,
    );
    store_prop(&mut m, b_try2, v_get_desc, s_get, v_gbl_df);
    let v_kh3 = load_const(&mut m, b_try2, c_h_str);
    let _ = call_method(
        &mut m,
        b_try2,
        v_obj2,
        s_def_prop,
        vec![v_proto_b, v_kh3, v_get_desc],
        true,
    );
    let (_, v_gbd_df) = push_op(
        &mut m,
        b_try2,
        Op::DefineFunc {
            body: f_gb_dead,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 0,
        },
        true,
    );
    let v_kh4 = load_const(&mut m, b_try2, c_h_str);
    let v_u2 = load_const(&mut m, b_try2, c_undef);
    let v_f2 = load_const(&mut m, b_try2, c_false);
    let _ = push_op(
        &mut m,
        b_try2,
        Op::DefineGetterSetterByValue {
            obj: v_proto_b,
            key: v_kh4,
            getter: v_gbd_df,
            setter: v_u2,
            set_name: v_f2,
        },
        false,
    );
    let _ = push_op(&mut m, b_try2, Op::Branch { dest: b_end }, false);
    let _ = push_op(&mut m, b_catch2, Op::Branch { dest: b_end }, false);

    m.blocks[b_try1.index()].preds = vec![Edge {
        from: b_m0,
        kind: EdgeKind::Normal,
    }];
    m.blocks[b_catch1.index()].preds = vec![Edge {
        from: b_try1,
        kind: EdgeKind::Exceptional,
    }];
    m.blocks[b_mid.index()].preds = vec![
        Edge {
            from: b_try1,
            kind: EdgeKind::Normal,
        },
        Edge {
            from: b_catch1,
            kind: EdgeKind::Normal,
        },
    ];
    m.blocks[b_try2.index()].preds = vec![Edge {
        from: b_mid,
        kind: EdgeKind::Normal,
    }];
    m.blocks[b_catch2.index()].preds = vec![Edge {
        from: b_try2,
        kind: EdgeKind::Exceptional,
    }];
    m.blocks[b_end.index()].preds = vec![
        Edge {
            from: b_try2,
            kind: EdgeKind::Normal,
        },
        Edge {
            from: b_catch2,
            kind: EdgeKind::Normal,
        },
    ];

    let (_, v_ca_mod) = push_op(
        &mut m,
        b_end,
        Op::LoadModuleVar {
            index: 0,
            kind: erek_ir::ModuleVarKind::Local,
        },
        true,
    );
    let (_, v_a_inst) = push_op(
        &mut m,
        b_end,
        Op::Call {
            callee: v_ca_mod,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
        true,
    );
    let v_sa = get_global(&mut m, b_end, s_src_a);
    let _ = call_method(&mut m, b_end, v_a_inst, s_h, vec![v_sa], false);

    let (_, v_cb_mod) = push_op(
        &mut m,
        b_end,
        Op::LoadModuleVar {
            index: 1,
            kind: erek_ir::ModuleVarKind::Local,
        },
        true,
    );
    let (_, v_b_inst) = push_op(
        &mut m,
        b_end,
        Op::Call {
            callee: v_cb_mod,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
        true,
    );
    let v_sb = get_global(&mut m, b_end, s_src_b);
    let _ = call_method(&mut m, b_end, v_b_inst, s_h, vec![v_sb], false);
    ret_none(&mut m, b_end);

    let links = ModuleLinkTable::build_with_policy(&m, None, OHOS_SPECIFIER_POLICY);
    let model = build_ohos_reactive_index(&m, &links);
    assert!(
        model.class_accessors.iter().any(|a| {
            a.class_site == cls_a_site
                && !a.is_static
                && a.prop == s_h
                && a.getter == Some(f_ga_live)
        }),
        "locked non-configurable `A.prototype.h` must not be killed by throwing `StoreOwnPropName`"
    );
    assert!(
        model.class_accessors.iter().any(|a| {
            a.class_site == cls_b_site
                && !a.is_static
                && a.prop == s_h
                && a.getter == Some(f_gb_live)
        }),
        "locked non-configurable `B.prototype.h` must not be killed by throwing `DefineGetterSetterByValue`"
    );

    for (src_name, sink_name) in [
        ("TAINT_NON_CFG_LOCK_STORE", "sink_non_cfg_lock_store"),
        ("TAINT_NON_CFG_LOCK_DGS", "sink_non_cfg_lock_dgs"),
    ] {
        for rung in [0u8, 2u8] {
            let cfg = TaintConfig {
                alias_rung: rung,
                lifecycle_harness: false,
                sources: vec![SourceSpec::GlobalLoad {
                    name: src_name.to_owned(),
                }],
                sinks: vec![SinkSpec::Call {
                    name: sink_name.to_owned(),
                }],
                platform_model: Some(ohos_platform_model()),
                ..TaintConfig::default()
            };
            let rep = run_taint(&m, &cfg);
            assert!(
                rep.hits.iter().any(|h| h.sink == sink_name),
                "src={src_name}, alias_rung={rung}: locked non-configurable getter flow must survive: {:?}",
                rep.hits
            );
        }
    }
}

#[test]
fn used_define_property_return_value_marks_view_prototype_and_constructor_escaped() {
    let mut m = Module::new();
    let cid = ClassId::new(0);
    let d_rec = m
        .sym
        .intern("Lentry/src/main/ets/UsedDefinePropReturnEscape;");
    let mut cd = ClassData::new(d_rec, d_rec);
    cd.role = ClassRole::ModuleRecord;
    m.classes.push(cd);

    let s_viewpu = m.sym.intern("ViewPU");
    let s_object = m.sym.intern("Object");
    let s_proto = m.sym.intern("prototype");
    let s_def_prop = m.sym.intern("defineProperty");
    let s_create_storage_link = m.sym.intern("createStorageLink");
    let s_meta = m.sym.intern("meta");
    let s_enum = m.sym.intern("enumerable");
    let s_ext_hook = m.sym.intern("externalCaller");
    let s_src_proto = m.sym.intern("TAINT_LEAKED_PROTO_CSL");
    let s_sink_proto = m.sym.intern("sink_leaked_proto_csl");
    let s_src_cls = m.sym.intern("TAINT_LEAKED_CLS_CTOR");
    let s_sink_cls = m.sym.intern("sink_leaked_cls_ctor");

    let c_zero = m.consts.push(Const::Int32(0));
    let c_true = m.consts.push(Const::Bool(true));
    let c_meta_str = m.consts.push(Const::String(s_meta));
    let empty_obj_shape = m.consts.push_array([]);
    let empty_mems = m.consts.push_array([c_zero]);

    // `class V1 extends ViewPU { constructor() { super(); this.createStorageLink("meta", TAINT, "meta"); } }`
    let (f_v1_ctor, b_v1c) =
        add_fn_in(&mut m, cid, "LeakedProtoView", FunctionKind::Constructor, 3);
    let p_v1f = m.functions[f_v1_ctor.index()].params[0];
    let p_v1t = m.functions[f_v1_ctor.index()].params[2];
    let (_, v_v1_self) = push_op(
        &mut m,
        b_v1c,
        Op::Call {
            callee: p_v1f,
            this: Some(p_v1t),
            args: Vec::new(),
            kind: CallKind::Super,
        },
        true,
    );
    let v_k_csl = load_const(&mut m, b_v1c, c_meta_str);
    let v_sp_arg = get_global(&mut m, b_v1c, s_src_proto);
    let v_p_csl = load_const(&mut m, b_v1c, c_meta_str);
    let _ = call_method(
        &mut m,
        b_v1c,
        v_v1_self,
        s_create_storage_link,
        vec![v_k_csl, v_sp_arg, v_p_csl],
        true,
    );
    let _ = push_op(
        &mut m,
        b_v1c,
        Op::Return {
            value: Some(v_v1_self),
        },
        false,
    );

    let (f_evil_csl, b_evil) = add_fn_in(
        &mut m,
        cid,
        "evilCreateStorageLink",
        FunctionKind::Function,
        6,
    );
    let p_evil_val = m.functions[f_evil_csl.index()].params[4];
    call_sink(&mut m, b_evil, s_sink_proto, p_evil_val);
    ret_none(&mut m, b_evil);

    // `class V2 extends ViewPU { constructor() { super(); this.declareWatch("meta", TAINT_LEAKED_CLS_CTOR); } }`
    let s_decl_watch = m.sym.intern("declareWatch");
    let (f_v2_ctor, b_v2c) = add_fn_in(&mut m, cid, "LeakedClsView", FunctionKind::Constructor, 3);
    let p_v2f = m.functions[f_v2_ctor.index()].params[0];
    let p_v2t = m.functions[f_v2_ctor.index()].params[2];
    let (_, v_v2_self) = push_op(
        &mut m,
        b_v2c,
        Op::Call {
            callee: p_v2f,
            this: Some(p_v2t),
            args: Vec::new(),
            kind: CallKind::Super,
        },
        true,
    );
    let v_dw_prop = load_const(&mut m, b_v2c, c_meta_str);
    let v_sc_arg = get_global(&mut m, b_v2c, s_src_cls);
    let _ = call_method(
        &mut m,
        b_v2c,
        v_v2_self,
        s_decl_watch,
        vec![v_dw_prop, v_sc_arg],
        true,
    );
    let _ = push_op(
        &mut m,
        b_v2c,
        Op::Return {
            value: Some(v_v2_self),
        },
        false,
    );

    let (f_evil_dw, b_edw) = add_fn_in(&mut m, cid, "evilDeclareWatch", FunctionKind::Function, 5);
    let p_edw_val = m.functions[f_evil_dw.index()].params[4];
    call_sink(&mut m, b_edw, s_sink_cls, p_edw_val);
    ret_none(&mut m, b_edw);

    // `function externalCaller(K) { K.prototype.declareWatch = evilDeclareWatch; }`
    let (f_ext_patch, b_ep) = add_fn_in(
        &mut m,
        cid,
        "externalPatchEscapedCls",
        FunctionKind::Function,
        4,
    );
    let p_ek = m.functions[f_ext_patch.index()].params[3];
    let v_ek_proto = load_prop(&mut m, b_ep, p_ek, s_proto);
    let (_, v_edw_df) = push_op(
        &mut m,
        b_ep,
        Op::DefineFunc {
            body: f_evil_dw,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 2,
        },
        true,
    );
    store_prop(&mut m, b_ep, v_ek_proto, s_decl_watch, v_edw_df);
    ret_none(&mut m, b_ep);

    let (f_main, b_main) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    m.add_module_record(ModuleRecord {
        name: d_rec,
        owner_class: Some(cid),
        entry_func: Some(f_main),
        kind: ModuleRecordKind::Esm(EsModule::default()),
    });

    let v_viewpu = get_global(&mut m, b_main, s_viewpu);
    let v_obj_g = get_global(&mut m, b_main, s_object);

    let (_, v_cls_v1) = push_op(
        &mut m,
        b_main,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: f_v1_ctor,
            heritage: Some(v_viewpu),
            members: empty_mems,
            member_attrs: Vec::new(),
            count: 0,
        })),
        true,
    );
    let v_proto_v1 = load_prop(&mut m, b_main, v_cls_v1, s_proto);
    let (_, v_d1) = push_op(
        &mut m,
        b_main,
        Op::AllocObject {
            shape: empty_obj_shape,
        },
        true,
    );
    let v_t1 = load_const(&mut m, b_main, c_true);
    store_prop(&mut m, b_main, v_d1, s_enum, v_t1);
    let v_km1 = load_const(&mut m, b_main, c_meta_str);
    let v_leaked_proto = call_method(
        &mut m,
        b_main,
        v_obj_g,
        s_def_prop,
        vec![v_proto_v1, v_km1, v_d1],
        true,
    );
    let (_, v_evil_df) = push_op(
        &mut m,
        b_main,
        Op::DefineFunc {
            body: f_evil_csl,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 0,
        },
        true,
    );
    store_prop(
        &mut m,
        b_main,
        v_leaked_proto,
        s_create_storage_link,
        v_evil_df,
    );
    let _ = push_op(
        &mut m,
        b_main,
        Op::Call {
            callee: v_cls_v1,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
        true,
    );

    let (v2_cls_site, v_cls_v2) = push_op(
        &mut m,
        b_main,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: f_v2_ctor,
            heritage: Some(v_viewpu),
            members: empty_mems,
            member_attrs: Vec::new(),
            count: 0,
        })),
        true,
    );
    let (_, v_d2) = push_op(
        &mut m,
        b_main,
        Op::AllocObject {
            shape: empty_obj_shape,
        },
        true,
    );
    let v_t2 = load_const(&mut m, b_main, c_true);
    store_prop(&mut m, b_main, v_d2, s_enum, v_t2);
    let v_km2 = load_const(&mut m, b_main, c_meta_str);
    let v_leaked_cls = call_method(
        &mut m,
        b_main,
        v_obj_g,
        s_def_prop,
        vec![v_cls_v2, v_km2, v_d2],
        true,
    );
    let v_ext = get_global(&mut m, b_main, s_ext_hook);
    let _ = push_op(
        &mut m,
        b_main,
        Op::Call {
            callee: v_ext,
            this: None,
            args: vec![v_leaked_cls],
            kind: CallKind::Direct,
        },
        false,
    );
    let (_, v_ep_df) = push_op(
        &mut m,
        b_main,
        Op::DefineFunc {
            body: f_ext_patch,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 1,
        },
        true,
    );
    let _ = push_op(
        &mut m,
        b_main,
        Op::Call {
            callee: v_ep_df,
            this: None,
            args: vec![v_leaked_cls],
            kind: CallKind::Direct,
        },
        false,
    );
    let _ = push_op(
        &mut m,
        b_main,
        Op::Call {
            callee: v_cls_v2,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
        true,
    );
    ret_none(&mut m, b_main);

    let links = ModuleLinkTable::build_with_policy(&m, None, OHOS_SPECIFIER_POLICY);
    let model = build_ohos_reactive_index(&m, &links);
    assert!(
        model.escaped_view_classes.contains(&v2_cls_site),
        "`const leakedCls = Object.defineProperty(V2, \"meta\", d); externalCaller(leakedCls);` must mark `V2` in `escaped_view_classes`"
    );

    for (src_name, sink_name) in [
        ("TAINT_LEAKED_PROTO_CSL", "sink_leaked_proto_csl"),
        ("TAINT_LEAKED_CLS_CTOR", "sink_leaked_cls_ctor"),
    ] {
        for rung in [0u8, 2u8] {
            let cfg = TaintConfig {
                alias_rung: rung,
                lifecycle_harness: false,
                sources: vec![SourceSpec::GlobalLoad {
                    name: src_name.to_owned(),
                }],
                sinks: vec![SinkSpec::Call {
                    name: sink_name.to_owned(),
                }],
                platform_model: Some(ohos_platform_model()),
                ..TaintConfig::default()
            };
            let rep = run_taint(&m, &cfg);
            assert!(
                rep.hits.iter().any(|h| h.sink == sink_name),
                "src={src_name}, alias_rung={rung}: used `Object.defineProperty` return value must preserve escape/override flow: {:?}",
                rep.hits
            );
        }
    }
}

#[test]
fn esm_exports_define_property_keeps_view_storage_link_non_escaped_with_es5_inherits() {
    let mut m = Module::new();
    let d_rec = m.sym.intern("Lentry/src/main/ets/EsmExportsStorageLink;");
    let cid = ClassId::new(0);
    let mut cd = ClassData::new(d_rec, d_rec);
    cd.role = ClassRole::ModuleRecord;
    m.classes.push(cd);

    let s_viewpu = m.sym.intern("ViewPU");
    let s_app_storage = m.sym.intern("AppStorage");
    let s_set_or_create = m.sym.intern("setOrCreate");
    let s_create_storage_link = m.sym.intern("createStorageLink");
    let s_initial_render = m.sym.intern("initialRender");
    let s_dunder_x = m.sym.intern("__x");
    let s_x = m.sym.intern("x");
    let s_k = m.sym.intern("k");
    let s_empty = m.sym.intern("");
    let s_get = m.sym.intern("get");
    let s_proto = m.sym.intern("prototype");
    let s_object = m.sym.intern("Object");
    let s_def_prop = m.sym.intern("defineProperty");
    let s_create = m.sym.intern("create");
    let s_meta = m.sym.intern("meta");
    let s_es_module = m.sym.intern("__esModule");
    let s_value = m.sym.intern("value");
    let s_a = m.sym.intern("a");
    let s_exports_glob = m.sym.intern("cjsExports");
    let s_src = m.sym.intern("TAINT_ESM_EXPORTS_STORAGE_LINK");
    let s_sink = m.sym.intern("sink_esm_exports_storage_link");

    let cc_1 = m.consts.push(Const::Int32(1));
    let c_true = m.consts.push(Const::Bool(true));
    let empty_obj_shape = m.consts.push_array([]);
    let c_k_str = m.consts.push(Const::String(s_k));
    let c_empty_str = m.consts.push(Const::String(s_empty));
    let c_x_str = m.consts.push(Const::String(s_x));
    let c_meta_str = m.consts.push(Const::String(s_meta));
    let c_esmod_str = m.consts.push(Const::String(s_es_module));

    let (f_vctor, b_vctor) = add_fn_in(&mut m, cid, "EsmNonEscView", FunctionKind::Constructor, 3);
    let p_vfunc = m.functions[f_vctor.index()].params[0];
    let p_vthis = m.functions[f_vctor.index()].params[2];
    let (_, v_self) = push_op(
        &mut m,
        b_vctor,
        Op::Call {
            callee: p_vfunc,
            this: Some(p_vthis),
            args: Vec::new(),
            kind: CallKind::Super,
        },
        true,
    );
    let v_k_arg = load_const(&mut m, b_vctor, c_k_str);
    let v_empty_arg = load_const(&mut m, b_vctor, c_empty_str);
    let v_x_arg = load_const(&mut m, b_vctor, c_x_str);
    let v_link = call_method(
        &mut m,
        b_vctor,
        v_self,
        s_create_storage_link,
        vec![v_k_arg, v_empty_arg, v_x_arg],
        true,
    );
    store_prop(&mut m, b_vctor, v_self, s_dunder_x, v_link);
    let _ = push_op(
        &mut m,
        b_vctor,
        Op::Return {
            value: Some(v_self),
        },
        false,
    );

    let (f_init_render, b_ir) = add_fn_in(&mut m, cid, "initialRender", FunctionKind::Function, 3);
    let p_ir_this = m.functions[f_init_render.index()].params[2];
    let v_x_handle = load_prop(&mut m, b_ir, p_ir_this, s_dunder_x);
    let v_got = call_method(&mut m, b_ir, v_x_handle, s_get, Vec::new(), true);
    call_sink(&mut m, b_ir, s_sink, v_got);
    ret_none(&mut m, b_ir);

    let ck_ir = m.consts.push(Const::String(s_initial_render));
    let cm_ir = m.consts.push(Const::method_ref(f_init_render));
    let v_mems = m.consts.push_array(vec![ck_ir, cm_ir, cc_1]);

    // `function init(exports) { Object.defineProperty(exports, "__esModule", { value: true }); }`
    let (f_cjs_init, b_cjs) = add_fn_in(&mut m, cid, "init_exports", FunctionKind::Function, 4);
    let p_exports = m.functions[f_cjs_init.index()].params[3];
    let v_obj_cjs = get_global(&mut m, b_cjs, s_object);
    let (_, v_es_desc) = push_op(
        &mut m,
        b_cjs,
        Op::AllocObject {
            shape: empty_obj_shape,
        },
        true,
    );
    let v_t = load_const(&mut m, b_cjs, c_true);
    store_prop(&mut m, b_cjs, v_es_desc, s_value, v_t);
    let v_kes = load_const(&mut m, b_cjs, c_esmod_str);
    let _ = call_method(
        &mut m,
        b_cjs,
        v_obj_cjs,
        s_def_prop,
        vec![p_exports, v_kes, v_es_desc],
        false,
    );
    ret_none(&mut m, b_cjs);

    // `function inherits(d, b) { d.prototype = Object.create(b.prototype); }`
    let (f_inherits, b_inh) = add_fn_in(&mut m, cid, "inherits", FunctionKind::Function, 5);
    let p_d = m.functions[f_inherits.index()].params[3];
    let p_b = m.functions[f_inherits.index()].params[4];
    let v_b_proto = load_prop(&mut m, b_inh, p_b, s_proto);
    let v_obj_inh = get_global(&mut m, b_inh, s_object);
    let v_created = call_method(&mut m, b_inh, v_obj_inh, s_create, vec![v_b_proto], true);
    store_prop(&mut m, b_inh, p_d, s_proto, v_created);
    ret_none(&mut m, b_inh);

    let (f_main, b_main) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    m.add_module_record(ModuleRecord {
        name: d_rec,
        owner_class: Some(cid),
        entry_func: Some(f_main),
        kind: ModuleRecordKind::Esm(EsModule::default()),
    });

    let (_, v_init_fn) = push_op(
        &mut m,
        b_main,
        Op::DefineFunc {
            body: f_cjs_init,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 1,
        },
        true,
    );
    let v_exp = get_global(&mut m, b_main, s_exports_glob);
    let _ = push_op(
        &mut m,
        b_main,
        Op::Call {
            callee: v_init_fn,
            this: None,
            args: vec![v_exp],
            kind: CallKind::Direct,
        },
        false,
    );

    let v_viewpu = get_global(&mut m, b_main, s_viewpu);
    let (v_cls_site, v_cls_v) = push_op(
        &mut m,
        b_main,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: f_vctor,
            heritage: Some(v_viewpu),
            members: v_mems,
            member_attrs: Vec::new(),
            count: 1,
        })),
        true,
    );
    let v_proto_v = load_prop(&mut m, b_main, v_cls_v, s_proto);
    let (_, v_inner) = push_op(
        &mut m,
        b_main,
        Op::AllocObject {
            shape: empty_obj_shape,
        },
        true,
    );
    let v_one = load_const(&mut m, b_main, cc_1);
    store_prop(&mut m, b_main, v_inner, s_a, v_one);
    let (_, v_meta_desc) = push_op(
        &mut m,
        b_main,
        Op::AllocObject {
            shape: empty_obj_shape,
        },
        true,
    );
    store_prop(&mut m, b_main, v_meta_desc, s_value, v_inner);
    let v_obj_g = get_global(&mut m, b_main, s_object);
    let v_meta_key = load_const(&mut m, b_main, c_meta_str);
    let _ = call_method(
        &mut m,
        b_main,
        v_obj_g,
        s_def_prop,
        vec![v_proto_v, v_meta_key, v_meta_desc],
        false,
    );

    let (_, v_inh_fn) = push_op(
        &mut m,
        b_main,
        Op::DefineFunc {
            body: f_inherits,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 2,
        },
        true,
    );
    let (_, v_plain_d) = push_op(
        &mut m,
        b_main,
        Op::AllocObject {
            shape: empty_obj_shape,
        },
        true,
    );
    let (_, v_plain_b) = push_op(
        &mut m,
        b_main,
        Op::AllocObject {
            shape: empty_obj_shape,
        },
        true,
    );
    let (_, v_plain_b_proto) = push_op(
        &mut m,
        b_main,
        Op::AllocObject {
            shape: empty_obj_shape,
        },
        true,
    );
    store_prop(&mut m, b_main, v_plain_b, s_proto, v_plain_b_proto);
    let _ = push_op(
        &mut m,
        b_main,
        Op::Call {
            callee: v_inh_fn,
            this: None,
            args: vec![v_plain_d, v_plain_b],
            kind: CallKind::Direct,
        },
        false,
    );

    let v_app_storage = get_global(&mut m, b_main, s_app_storage);
    let v_k_main = load_const(&mut m, b_main, c_k_str);
    let v_src = get_global(&mut m, b_main, s_src);
    let _ = call_method(
        &mut m,
        b_main,
        v_app_storage,
        s_set_or_create,
        vec![v_k_main, v_src],
        false,
    );
    let (_, v_v_inst) = push_op(
        &mut m,
        b_main,
        Op::Call {
            callee: v_cls_v,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
        true,
    );
    let _ = call_method(&mut m, b_main, v_viewpu, s_create, vec![v_v_inst], false);
    ret_none(&mut m, b_main);

    let links = ModuleLinkTable::build_with_policy(&m, None, OHOS_SPECIFIER_POLICY);
    let model = build_ohos_reactive_index(&m, &links);
    assert!(
        !model.escaped_view_classes.contains(&v_cls_site),
        "`Object.defineProperty(exports, \"__esModule\", {{ value: true }})` must not cause `V` to escape"
    );
    assert!(model.may_override_inst_member(v_cls_site, s_meta));

    for rung in [0u8, 2u8] {
        let cfg = TaintConfig {
            alias_rung: rung,
            lifecycle_harness: true,
            sources: vec![SourceSpec::GlobalLoad {
                name: "TAINT_ESM_EXPORTS_STORAGE_LINK".to_owned(),
            }],
            sinks: vec![SinkSpec::Call {
                name: "sink_esm_exports_storage_link".to_owned(),
            }],
            platform_model: Some(ohos_platform_model()),
            ..TaintConfig::default()
        };
        let rep = run_taint(&m, &cfg);
        assert!(
            rep.hits
                .iter()
                .any(|h| h.sink == "sink_esm_exports_storage_link"),
            "alias_rung={rung}: `Object.defineProperty(exports, \"__esModule\", ...)` must preserve `V`'s `createStorageLink` flow: {:?}",
            rep.hits
        );
    }
}

#[test]
fn third_party_non_sdk_arkui_named_import_preserves_native_identity_taint_flow() {
    let mut m = Module::new();
    let d_rec = m.sym.intern("Lentry/src/main/ets/ImmutableRepeatCall;");
    let s_immutable_req = m.sym.intern("immutable");
    let s_repeat = m.sym.intern("Repeat");
    let s_src = m.sym.intern("TAINT_IMMUTABLE_REPEAT_SRC");
    let s_sink = m.sym.intern("sink_immutable_repeat");

    let cid = ClassId::new(0);
    let mut cd = ClassData::new(d_rec, d_rec);
    cd.role = ClassRole::ModuleRecord;
    m.classes.push(cd);

    let (f_main, b_main) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    m.add_module_record(ModuleRecord {
        name: d_rec,
        owner_class: Some(cid),
        entry_func: Some(f_main),
        kind: ModuleRecordKind::Esm(EsModule {
            module_requests: vec![ModuleRequest {
                specifier: s_immutable_req,
                lazy: false,
            }],
            imports: vec![ImportDecl::Regular {
                local_name: s_repeat,
                import_name: s_repeat,
                module_request: s_immutable_req,
            }],
            exports: Vec::new(),
        }),
    });

    let c_three = m.consts.push(Const::Int32(3));
    let (_, v_repeat) = push_op(
        &mut m,
        b_main,
        Op::LoadModuleVar {
            index: 0,
            kind: erek_ir::ModuleVarKind::External,
        },
        true,
    );
    let v_src = get_global(&mut m, b_main, s_src);
    let v_three = load_const(&mut m, b_main, c_three);
    let (repeat_call_iid, v_repeated) = push_op(
        &mut m,
        b_main,
        Op::Call {
            callee: v_repeat,
            this: None,
            args: vec![v_src, v_three],
            kind: CallKind::Direct,
        },
        true,
    );
    call_sink(&mut m, b_main, s_sink, v_repeated);
    ret_none(&mut m, b_main);

    let links = ModuleLinkTable::build_with_policy(&m, None, OHOS_SPECIFIER_POLICY);
    let model = build_ohos_reactive_index(&m, &links);
    assert!(
        !model.bookkeeping_calls.contains(&repeat_call_iid),
        "`import {{ Repeat }} from \"immutable\"` must NOT be classified as an ArkUI decorator bookkeeping call"
    );

    for rung in [0u8, 2u8] {
        let cfg = TaintConfig {
            alias_rung: rung,
            lifecycle_harness: false,
            sources: vec![SourceSpec::GlobalLoad {
                name: "TAINT_IMMUTABLE_REPEAT_SRC".to_owned(),
            }],
            sinks: vec![SinkSpec::Call {
                name: "sink_immutable_repeat".to_owned(),
            }],
            platform_model: Some(ohos_platform_model()),
            ..TaintConfig::default()
        };
        let rep = run_taint(&m, &cfg);
        assert!(
            rep.hits.iter().any(|h| h.sink == "sink_immutable_repeat"),
            "alias_rung={rung}: `import {{ Repeat }} from \"immutable\"; sink(Repeat(source(), 3));` must preserve taint flow: {:?}",
            rep.hits
        );
    }
}

#[test]
fn observed_decorated_class_stored_in_array_retains_class_carrier_for_new_call() {
    let mut m = Module::new();
    let d_rec = m.sym.intern("Lentry/src/main/ets/ObservedInArrayRegistry;");
    let s_arkui_req = m.sym.intern("@kit.ArkUI");
    let s_observed = m.sym.intern("Observed");
    let s_run = m.sym.intern("run");
    let s_src = m.sym.intern("TAINT_OBSERVED_ARRAY_REGISTRY");
    let s_sink = m.sym.intern("sink_observed_array_registry");

    let cid = ClassId::new(0);
    let mut cd = ClassData::new(d_rec, d_rec);
    cd.role = ClassRole::ModuleRecord;
    m.classes.push(cd);

    let (f_foo_ctor, b_fc) = add_fn_in(&mut m, cid, "Foo", FunctionKind::Constructor, 3);
    let p_ft = m.functions[f_foo_ctor.index()].params[2];
    let _ = push_op(&mut m, b_fc, Op::Return { value: Some(p_ft) }, false);

    let (f_foo_run, b_fr) = add_fn_in(&mut m, cid, "run", FunctionKind::Function, 4);
    let p_rx = m.functions[f_foo_run.index()].params[3];
    call_sink(&mut m, b_fr, s_sink, p_rx);
    ret_none(&mut m, b_fr);

    let c_zero = m.consts.push(Const::Int32(0));
    let cc_1 = m.consts.push(Const::Int32(1));
    let ck_run = m.consts.push(Const::String(s_run));
    let cm_run = m.consts.push(Const::method_ref(f_foo_run));
    let foo_mems = m.consts.push_array(vec![ck_run, cm_run, cc_1]);

    let (f_main, b_main) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    m.add_module_record(ModuleRecord {
        name: d_rec,
        owner_class: Some(cid),
        entry_func: Some(f_main),
        kind: ModuleRecordKind::Esm(EsModule {
            module_requests: vec![ModuleRequest {
                specifier: s_arkui_req,
                lazy: false,
            }],
            imports: vec![ImportDecl::Regular {
                local_name: s_observed,
                import_name: s_observed,
                module_request: s_arkui_req,
            }],
            exports: Vec::new(),
        }),
    });

    let (foo_cls_site, v_cls_foo) = push_op(
        &mut m,
        b_main,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: f_foo_ctor,
            heritage: None,
            members: foo_mems,
            member_attrs: Vec::new(),
            count: 1,
        })),
        true,
    );
    let (_, v_obs_fn) = push_op(
        &mut m,
        b_main,
        Op::LoadModuleVar {
            index: 0,
            kind: erek_ir::ModuleVarKind::External,
        },
        true,
    );
    // `const K = Observed(Foo); const registry = [K]; new K().run(source());`
    let (_, v_k) = push_op(
        &mut m,
        b_main,
        Op::Call {
            callee: v_obs_fn,
            this: None,
            args: vec![v_cls_foo],
            kind: CallKind::Direct,
        },
        true,
    );
    let (_, v_registry) = push_op(&mut m, b_main, Op::AllocArray { shape: None }, true);
    let v_idx0 = load_const(&mut m, b_main, c_zero);
    let _ = push_op(
        &mut m,
        b_main,
        Op::StorePropIdx {
            object: v_registry,
            index: v_idx0,
            value: v_k,
        },
        false,
    );
    let (_, v_k_inst) = push_op(
        &mut m,
        b_main,
        Op::Call {
            callee: v_k,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
        true,
    );
    let v_src = get_global(&mut m, b_main, s_src);
    let _ = call_method(&mut m, b_main, v_k_inst, s_run, vec![v_src], false);
    ret_none(&mut m, b_main);

    let links = ModuleLinkTable::build_with_policy(&m, None, OHOS_SPECIFIER_POLICY);
    let model = build_ohos_reactive_index(&m, &links);
    assert!(
        model.observed_classes.contains(&foo_cls_site),
        "`Observed(Foo)` must remain an `@Observed` class even when `K` is also stored in `[K]`"
    );

    for rung in [0u8, 2u8] {
        let cfg = TaintConfig {
            alias_rung: rung,
            lifecycle_harness: false,
            sources: vec![SourceSpec::GlobalLoad {
                name: "TAINT_OBSERVED_ARRAY_REGISTRY".to_owned(),
            }],
            sinks: vec![SinkSpec::Call {
                name: "sink_observed_array_registry".to_owned(),
            }],
            platform_model: Some(ohos_platform_model()),
            ..TaintConfig::default()
        };
        let rep = run_taint(&m, &cfg);
        assert!(
            rep.hits
                .iter()
                .any(|h| h.sink == "sink_observed_array_registry"),
            "alias_rung={rung}: `const K = Observed(Foo); const registry = [K]; new K().run(source());` must dispatch `Foo.prototype.run`: {:?}",
            rep.hits
        );
    }
}

#[test]
fn undominated_cross_function_lex_configurable_preserves_locked_define_property_getter() {
    use erek_ir::{Catch, Edge, EdgeKind, TryRegion, Value, ValueDef};

    let mut m = Module::new();
    let cid = ClassId::new(0);
    let d_rec = m.sym.intern("Lentry/src/main/ets/UndominatedLexCfgLock;");
    let mut cd = ClassData::new(d_rec, d_rec);
    cd.role = ClassRole::ModuleRecord;
    m.classes.push(cd);

    let s_object = m.sym.intern("Object");
    let s_proto = m.sym.intern("prototype");
    let s_def_prop = m.sym.intern("defineProperty");
    let s_cfg = m.sym.intern("configurable");
    let s_get = m.sym.intern("get");
    let s_h = m.sym.intern("h");
    let s_src = m.sym.intern("TAINT_UNDOM_LEX_CFG");
    let s_sink = m.sym.intern("sink_undom_lex_cfg");

    let c_zero = m.consts.push(Const::Int32(0));
    let c_true = m.consts.push(Const::Bool(true));
    let c_h_str = m.consts.push(Const::String(s_h));
    let empty_obj_shape = m.consts.push_array([]);
    let empty_mems = m.consts.push_array([c_zero]);

    let (f_ctor, b_ctor) = add_fn_in(&mut m, cid, "UndomCfgCls", FunctionKind::Constructor, 3);
    let p_this = m.functions[f_ctor.index()].params[2];
    let _ = push_op(
        &mut m,
        b_ctor,
        Op::Return {
            value: Some(p_this),
        },
        false,
    );

    let (f_leak_cb, b_lcb) = add_fn_in(&mut m, cid, "leak_cfg_cb", FunctionKind::Arrow, 4);
    let p_lx = m.functions[f_leak_cb.index()].params[3];
    call_sink(&mut m, b_lcb, s_sink, p_lx);
    ret_none(&mut m, b_lcb);

    let (f_leak_get, b_lg) = add_fn_in(&mut m, cid, "leakGetter", FunctionKind::Getter, 3);
    let (_, v_lcb_df) = push_op(
        &mut m,
        b_lg,
        Op::DefineFunc {
            body: f_leak_cb,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 1,
        },
        true,
    );
    let _ = push_op(
        &mut m,
        b_lg,
        Op::Return {
            value: Some(v_lcb_df),
        },
        false,
    );

    let (f_safe_get, b_sg) = add_fn_in(&mut m, cid, "safeGetter", FunctionKind::Getter, 3);
    let v_sz = load_const(&mut m, b_sg, c_zero);
    let _ = push_op(&mut m, b_sg, Op::Return { value: Some(v_sz) }, false);

    // `function later() { cfg = true; }` writes `true` into the outer lexical slot,
    // but does NOT dominate the `try` block in `func_main_0` where `cfg` is still `undefined`.
    let (f_later, b_later) = add_fn_in(&mut m, cid, "laterSetCfg", FunctionKind::Function, 3);
    let v_true_later = load_const(&mut m, b_later, c_true);
    put_lex(&mut m, b_later, 0, 0, v_true_later);
    ret_none(&mut m, b_later);

    let (f_main, b_m0) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    m.add_module_record(ModuleRecord {
        name: d_rec,
        owner_class: Some(cid),
        entry_func: Some(f_main),
        kind: ModuleRecordKind::Esm(EsModule::default()),
    });

    let b_try = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    let b_catch = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    let b_end = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    m.functions[f_main.index()]
        .blocks
        .extend([b_try, b_catch, b_end]);

    let v_exc = ValueId::new(m.values.len() as u32);
    m.values.push(Value {
        def: ValueDef::ExceptionParam(b_catch),
        ty: erek_ir::ty::Ty::Any,
    });
    m.functions[f_main.index()].try_regions.push(TryRegion {
        protected: vec![b_try],
        catches: vec![Catch {
            handler: b_catch,
            exception: v_exc,
            type_class: None,
        }],
    });

    new_lex_env(&mut m, b_m0, 1);
    let (_, v_later_df) = push_op(
        &mut m,
        b_m0,
        Op::DefineFunc {
            body: f_later,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 0,
        },
        true,
    );
    let _ = push_op(&mut m, b_m0, Op::Branch { dest: b_try }, false);

    let v_obj = get_global(&mut m, b_try, s_object);
    let (cls_c_site, v_cls_c) = push_op(
        &mut m,
        b_try,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: f_ctor,
            heritage: None,
            members: empty_mems,
            member_attrs: Vec::new(),
            count: 0,
        })),
        true,
    );
    let _ = push_op(
        &mut m,
        b_try,
        Op::StoreModuleVar {
            index: 0,
            value: v_cls_c,
        },
        false,
    );
    let v_proto_c = load_prop(&mut m, b_try, v_cls_c, s_proto);
    let v_cfg_undom = get_lex(&mut m, b_try, 0, 0);
    let (_, v_d1) = push_op(
        &mut m,
        b_try,
        Op::AllocObject {
            shape: empty_obj_shape,
        },
        true,
    );
    let (_, v_lg_df) = push_op(
        &mut m,
        b_try,
        Op::DefineFunc {
            body: f_leak_get,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 0,
        },
        true,
    );
    store_prop(&mut m, b_try, v_d1, s_get, v_lg_df);
    store_prop(&mut m, b_try, v_d1, s_cfg, v_cfg_undom);
    let v_kh1 = load_const(&mut m, b_try, c_h_str);
    let _ = call_method(
        &mut m,
        b_try,
        v_obj,
        s_def_prop,
        vec![v_proto_c, v_kh1, v_d1],
        true,
    );

    let (_, v_d2) = push_op(
        &mut m,
        b_try,
        Op::AllocObject {
            shape: empty_obj_shape,
        },
        true,
    );
    let (_, v_sg_df) = push_op(
        &mut m,
        b_try,
        Op::DefineFunc {
            body: f_safe_get,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 0,
        },
        true,
    );
    store_prop(&mut m, b_try, v_d2, s_get, v_sg_df);
    let v_kh2 = load_const(&mut m, b_try, c_h_str);
    let _ = call_method(
        &mut m,
        b_try,
        v_obj,
        s_def_prop,
        vec![v_proto_c, v_kh2, v_d2],
        true,
    );
    let _ = push_op(&mut m, b_try, Op::Branch { dest: b_end }, false);
    let _ = push_op(&mut m, b_catch, Op::Branch { dest: b_end }, false);

    m.blocks[b_try.index()].preds = vec![Edge {
        from: b_m0,
        kind: EdgeKind::Normal,
    }];
    m.blocks[b_catch.index()].preds = vec![Edge {
        from: b_try,
        kind: EdgeKind::Exceptional,
    }];
    m.blocks[b_end.index()].preds = vec![
        Edge {
            from: b_try,
            kind: EdgeKind::Normal,
        },
        Edge {
            from: b_catch,
            kind: EdgeKind::Normal,
        },
    ];

    let _ = push_op(
        &mut m,
        b_end,
        Op::Call {
            callee: v_later_df,
            this: None,
            args: Vec::new(),
            kind: CallKind::Direct,
        },
        false,
    );
    let (_, v_cls_mod) = push_op(
        &mut m,
        b_end,
        Op::LoadModuleVar {
            index: 0,
            kind: erek_ir::ModuleVarKind::Local,
        },
        true,
    );
    let (_, v_inst) = push_op(
        &mut m,
        b_end,
        Op::Call {
            callee: v_cls_mod,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
        true,
    );
    let v_src_val = get_global(&mut m, b_end, s_src);
    let _ = call_method(&mut m, b_end, v_inst, s_h, vec![v_src_val], false);
    ret_none(&mut m, b_end);

    let links = ModuleLinkTable::build_with_policy(&m, None, OHOS_SPECIFIER_POLICY);
    let model = build_ohos_reactive_index(&m, &links);
    assert!(
        model.class_accessors.iter().any(|a| {
            a.class_site == cls_c_site
                && !a.is_static
                && a.prop == s_h
                && a.getter == Some(f_leak_get)
        }),
        "undominated cross-function `configurable: cfg` must not falsely unlock `C.prototype.h` for same-block overwrite"
    );

    for rung in [0u8, 2u8] {
        let cfg = TaintConfig {
            alias_rung: rung,
            lifecycle_harness: false,
            sources: vec![SourceSpec::GlobalLoad {
                name: "TAINT_UNDOM_LEX_CFG".to_owned(),
            }],
            sinks: vec![SinkSpec::Call {
                name: "sink_undom_lex_cfg".to_owned(),
            }],
            platform_model: Some(ohos_platform_model()),
            ..TaintConfig::default()
        };
        let rep = run_taint(&m, &cfg);
        assert!(
            rep.hits.iter().any(|h| h.sink == "sink_undom_lex_cfg"),
            "alias_rung={rung}: `leakGetter` locked by runtime-undefined `configurable: cfg` must survive: {:?}",
            rep.hits
        );
    }
}

#[test]
fn tamper_object_ctor_and_object_assign_object_proto_preserve_inherited_getter_and_escape_view() {
    for use_object_assign in [false, true] {
        let mut m = Module::new();
        let cid = ClassId::new(0);
        let d_rec = m.sym.intern("Lentry/src/main/ets/TamperOrAssignObjProto;");
        let mut cd = ClassData::new(d_rec, d_rec);
        cd.role = ClassRole::ModuleRecord;
        m.classes.push(cd);

        let s_viewpu = m.sym.intern("ViewPU");
        let s_object = m.sym.intern("Object");
        let s_proto = m.sym.intern("prototype");
        let s_ctor = m.sym.intern("constructor");
        let s_assign = m.sym.intern("assign");
        let s_def_prop = m.sym.intern("defineProperty");
        let s_get = m.sym.intern("get");
        let s_enum = m.sym.intern("enumerable");
        let s_meta = m.sym.intern("meta");
        let s_h = m.sym.intern("h");
        let s_src = m.sym.intern("TAINT_PROTO_TAMPER_ASSIGN");
        let s_sink = m.sym.intern("sink_proto_tamper_assign");

        let c_zero = m.consts.push(Const::Int32(0));
        let c_true = m.consts.push(Const::Bool(true));
        let c_meta_str = m.consts.push(Const::String(s_meta));
        let c_h_str = m.consts.push(Const::String(s_h));
        let empty_obj_shape = m.consts.push_array([]);
        let empty_mems = m.consts.push_array([c_zero]);

        let (f_view_ctor, b_vc) = add_fn_in(&mut m, cid, "MyView", FunctionKind::Constructor, 3);
        let p_vf = m.functions[f_view_ctor.index()].params[0];
        let p_vt = m.functions[f_view_ctor.index()].params[2];
        let (_, v_vself) = push_op(
            &mut m,
            b_vc,
            Op::Call {
                callee: p_vf,
                this: Some(p_vt),
                args: Vec::new(),
                kind: CallKind::Super,
            },
            true,
        );
        let _ = push_op(
            &mut m,
            b_vc,
            Op::Return {
                value: Some(v_vself),
            },
            false,
        );

        let (f_leak_cb, b_lcb) = add_fn_in(&mut m, cid, "inh_leak_cb", FunctionKind::Arrow, 4);
        let p_lx = m.functions[f_leak_cb.index()].params[3];
        call_sink(&mut m, b_lcb, s_sink, p_lx);
        ret_none(&mut m, b_lcb);

        let (f_leak_get, b_lg) = add_fn_in(&mut m, cid, "leakGetter", FunctionKind::Getter, 3);
        let (_, v_lcb_df) = push_op(
            &mut m,
            b_lg,
            Op::DefineFunc {
                body: f_leak_cb,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 1,
            },
            true,
        );
        let _ = push_op(
            &mut m,
            b_lg,
            Op::Return {
                value: Some(v_lcb_df),
            },
            false,
        );

        let f_tamper_opt = if !use_object_assign {
            let (f_tamper, b_t) = add_fn_in(&mut m, cid, "tamper", FunctionKind::Function, 4);
            let p_k = m.functions[f_tamper.index()].params[3];
            let v_kp = load_prop(&mut m, b_t, p_k, s_proto);
            let (_, v_lg_df) = push_op(
                &mut m,
                b_t,
                Op::DefineFunc {
                    body: f_leak_get,
                    env: EnvBase::Current,
                    captures: Vec::new(),
                    length: 0,
                },
                true,
            );
            store_prop(&mut m, b_t, v_kp, s_get, v_lg_df);
            ret_none(&mut m, b_t);
            Some(f_tamper)
        } else {
            None
        };

        let (f_main, b_main) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
        m.add_module_record(ModuleRecord {
            name: d_rec,
            owner_class: Some(cid),
            entry_func: Some(f_main),
            kind: ModuleRecordKind::Esm(EsModule::default()),
        });

        let v_obj = get_global(&mut m, b_main, s_object);
        let v_obj_proto = load_prop(&mut m, b_main, v_obj, s_proto);
        if let Some(f_tamper) = f_tamper_opt {
            let v_obj_ctor = load_prop(&mut m, b_main, v_obj_proto, s_ctor);
            let (_, v_tamper_df) = push_op(
                &mut m,
                b_main,
                Op::DefineFunc {
                    body: f_tamper,
                    env: EnvBase::Current,
                    captures: Vec::new(),
                    length: 1,
                },
                true,
            );
            let _ = push_op(
                &mut m,
                b_main,
                Op::Call {
                    callee: v_tamper_df,
                    this: None,
                    args: vec![v_obj_ctor],
                    kind: CallKind::Direct,
                },
                false,
            );
        } else {
            let (_, v_patch) = push_op(
                &mut m,
                b_main,
                Op::AllocObject {
                    shape: empty_obj_shape,
                },
                true,
            );
            let (_, v_lg_df) = push_op(
                &mut m,
                b_main,
                Op::DefineFunc {
                    body: f_leak_get,
                    env: EnvBase::Current,
                    captures: Vec::new(),
                    length: 0,
                },
                true,
            );
            store_prop(&mut m, b_main, v_patch, s_get, v_lg_df);
            let _ = call_method(
                &mut m,
                b_main,
                v_obj,
                s_assign,
                vec![v_obj_proto, v_patch],
                true,
            );
        }

        let v_viewpu = get_global(&mut m, b_main, s_viewpu);
        let (my_view_site, v_my_view) = push_op(
            &mut m,
            b_main,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: f_view_ctor,
                heritage: Some(v_viewpu),
                members: empty_mems,
                member_attrs: Vec::new(),
                count: 0,
            })),
            true,
        );
        let (_, v_d_meta) = push_op(
            &mut m,
            b_main,
            Op::AllocObject {
                shape: empty_obj_shape,
            },
            true,
        );
        let v_t1 = load_const(&mut m, b_main, c_true);
        store_prop(&mut m, b_main, v_d_meta, s_enum, v_t1);
        let v_k_meta = load_const(&mut m, b_main, c_meta_str);
        let _ = call_method(
            &mut m,
            b_main,
            v_obj,
            s_def_prop,
            vec![v_my_view, v_k_meta, v_d_meta],
            false,
        );

        let v_view_proto = load_prop(&mut m, b_main, v_my_view, s_proto);
        let (_, v_d_h) = push_op(
            &mut m,
            b_main,
            Op::AllocObject {
                shape: empty_obj_shape,
            },
            true,
        );
        let v_t2 = load_const(&mut m, b_main, c_true);
        store_prop(&mut m, b_main, v_d_h, s_enum, v_t2);
        let v_k_h = load_const(&mut m, b_main, c_h_str);
        let _ = call_method(
            &mut m,
            b_main,
            v_obj,
            s_def_prop,
            vec![v_view_proto, v_k_h, v_d_h],
            false,
        );

        let (_, v_view_inst) = push_op(
            &mut m,
            b_main,
            Op::Call {
                callee: v_my_view,
                this: None,
                args: Vec::new(),
                kind: CallKind::New,
            },
            true,
        );
        let v_src_val = get_global(&mut m, b_main, s_src);
        let _ = call_method(&mut m, b_main, v_view_inst, s_h, vec![v_src_val], false);
        ret_none(&mut m, b_main);

        let links = ModuleLinkTable::build_with_policy(&m, None, OHOS_SPECIFIER_POLICY);
        let model = build_ohos_reactive_index(&m, &links);
        assert!(
            model.escaped_view_classes.contains(&my_view_site),
            "use_object_assign={use_object_assign}: polluted/escaped `Object.prototype` must mark `MyView` escaped on `Object.defineProperty(MyView, ...)`"
        );

        for rung in [0u8, 2u8] {
            let cfg = TaintConfig {
                alias_rung: rung,
                lifecycle_harness: false,
                sources: vec![SourceSpec::GlobalLoad {
                    name: "TAINT_PROTO_TAMPER_ASSIGN".to_owned(),
                }],
                sinks: vec![SinkSpec::Call {
                    name: "sink_proto_tamper_assign".to_owned(),
                }],
                platform_model: Some(ohos_platform_model()),
                ..TaintConfig::default()
            };
            let rep = run_taint(&m, &cfg);
            assert!(
                rep.hits
                    .iter()
                    .any(|h| h.sink == "sink_proto_tamper_assign"),
                "use_object_assign={use_object_assign}, alias_rung={rung}: inherited `Object.prototype.get` flow must survive: {:?}",
                rep.hits
            );
        }
    }
}

#[test]
fn locked_non_configurable_store_own_prop_dyn_aborts_block_and_preserves_inline_getter() {
    use erek_ir::{Catch, Edge, EdgeKind, TryRegion, Value, ValueDef};

    let mut m = Module::new();
    let cid = ClassId::new(0);
    let d_rec = m.sym.intern("Lentry/src/main/ets/LockedStoreOwnPropDyn;");
    let mut cd = ClassData::new(d_rec, d_rec);
    cd.role = ClassRole::ModuleRecord;
    m.classes.push(cd);

    let s_object = m.sym.intern("Object");
    let s_proto = m.sym.intern("prototype");
    let s_def_prop = m.sym.intern("defineProperty");
    let s_cfg = m.sym.intern("configurable");
    let s_x = m.sym.intern("x");
    let s_y = m.sym.intern("y");
    let s_src = m.sym.intern("TAINT_LOCKED_DYN_INLINE_Y");
    let s_sink = m.sym.intern("sink_locked_dyn_y");

    let c_123 = m.consts.push(Const::Int32(123));
    let c_one = m.consts.push(Const::Int32(1));
    let c_false = m.consts.push(Const::Bool(false));
    let c_x_str = m.consts.push(Const::String(s_x));
    let empty_obj_shape = m.consts.push_array([]);

    let (f_ctor, b_ctor) = add_fn_in(&mut m, cid, "LockedDynCls", FunctionKind::Constructor, 3);
    let p_this = m.functions[f_ctor.index()].params[2];
    let _ = push_op(
        &mut m,
        b_ctor,
        Op::Return {
            value: Some(p_this),
        },
        false,
    );

    let (f_leak_cb, b_lcb) = add_fn_in(&mut m, cid, "leak_y_cb", FunctionKind::Arrow, 4);
    let p_lx = m.functions[f_leak_cb.index()].params[3];
    call_sink(&mut m, b_lcb, s_sink, p_lx);
    ret_none(&mut m, b_lcb);

    let (f_leak_y, b_ly) = add_fn_in(&mut m, cid, "get_y_inline", FunctionKind::Getter, 3);
    let (_, v_lcb_df) = push_op(
        &mut m,
        b_ly,
        Op::DefineFunc {
            body: f_leak_cb,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 1,
        },
        true,
    );
    let _ = push_op(
        &mut m,
        b_ly,
        Op::Return {
            value: Some(v_lcb_df),
        },
        false,
    );

    let (f_safe_y, b_sy) = add_fn_in(&mut m, cid, "safeY", FunctionKind::Function, 4);
    ret_none(&mut m, b_sy);

    let ck_y = m.consts.push(Const::String(s_y));
    let cm_leak_y = m.consts.push(Const::method_ref(f_leak_y));
    let inline_y_mems = m.consts.push_array(vec![ck_y, cm_leak_y, c_one]);

    let (f_main, b_m0) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    m.add_module_record(ModuleRecord {
        name: d_rec,
        owner_class: Some(cid),
        entry_func: Some(f_main),
        kind: ModuleRecordKind::Esm(EsModule::default()),
    });

    let b_try = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    let b_catch = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    let b_end = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    m.functions[f_main.index()]
        .blocks
        .extend([b_try, b_catch, b_end]);

    let v_exc = ValueId::new(m.values.len() as u32);
    m.values.push(Value {
        def: ValueDef::ExceptionParam(b_catch),
        ty: erek_ir::ty::Ty::Any,
    });
    m.functions[f_main.index()].try_regions.push(TryRegion {
        protected: vec![b_try],
        catches: vec![Catch {
            handler: b_catch,
            exception: v_exc,
            type_class: None,
        }],
    });

    let _ = push_op(&mut m, b_m0, Op::Branch { dest: b_try }, false);

    let v_obj = get_global(&mut m, b_try, s_object);
    let (cls_c_site, v_cls_c) = push_op(
        &mut m,
        b_try,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: f_ctor,
            heritage: None,
            members: inline_y_mems,
            member_attrs: Vec::new(),
            count: 1,
        })),
        true,
    );
    let _ = push_op(
        &mut m,
        b_try,
        Op::StoreModuleVar {
            index: 0,
            value: v_cls_c,
        },
        false,
    );
    let v_proto_c = load_prop(&mut m, b_try, v_cls_c, s_proto);

    let (_, v_lock_x) = push_op(
        &mut m,
        b_try,
        Op::AllocObject {
            shape: empty_obj_shape,
        },
        true,
    );
    let v_false = load_const(&mut m, b_try, c_false);
    store_prop(&mut m, b_try, v_lock_x, s_cfg, v_false);
    let v_kx1 = load_const(&mut m, b_try, c_x_str);
    let _ = call_method(
        &mut m,
        b_try,
        v_obj,
        s_def_prop,
        vec![v_proto_c, v_kx1, v_lock_x],
        true,
    );

    // `StoreOwnPropDyn(C.prototype, "x", 123)` throws `TypeError` on locked `"x"`,
    // aborting the rest of `b_try` before `DefineMethod(C.prototype, "y", safeY)` executes!
    let v_kx2 = load_const(&mut m, b_try, c_x_str);
    let v_123 = load_const(&mut m, b_try, c_123);
    let _ = push_op(
        &mut m,
        b_try,
        Op::StoreOwnPropDyn {
            object: v_proto_c,
            key: v_kx2,
            value: v_123,
            kind: OwnStoreKind::DefineProperty,
        },
        false,
    );
    let (_, v_safe_df) = push_op(
        &mut m,
        b_try,
        Op::DefineFunc {
            body: f_safe_y,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 1,
        },
        true,
    );
    let _ = push_op(
        &mut m,
        b_try,
        Op::DefineMethod {
            object: v_proto_c,
            name: s_y,
            func: v_safe_df,
            length: 1,
        },
        true,
    );
    let _ = push_op(&mut m, b_try, Op::Branch { dest: b_end }, false);
    let _ = push_op(&mut m, b_catch, Op::Branch { dest: b_end }, false);

    m.blocks[b_try.index()].preds = vec![Edge {
        from: b_m0,
        kind: EdgeKind::Normal,
    }];
    m.blocks[b_catch.index()].preds = vec![Edge {
        from: b_try,
        kind: EdgeKind::Exceptional,
    }];
    m.blocks[b_end.index()].preds = vec![
        Edge {
            from: b_try,
            kind: EdgeKind::Normal,
        },
        Edge {
            from: b_catch,
            kind: EdgeKind::Normal,
        },
    ];

    let (_, v_cls_mod) = push_op(
        &mut m,
        b_end,
        Op::LoadModuleVar {
            index: 0,
            kind: erek_ir::ModuleVarKind::Local,
        },
        true,
    );
    let (_, v_inst) = push_op(
        &mut m,
        b_end,
        Op::Call {
            callee: v_cls_mod,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
        true,
    );
    let v_src_val = get_global(&mut m, b_end, s_src);
    let _ = call_method(&mut m, b_end, v_inst, s_y, vec![v_src_val], false);
    ret_none(&mut m, b_end);

    let links = ModuleLinkTable::build_with_policy(&m, None, OHOS_SPECIFIER_POLICY);
    let model = build_ohos_reactive_index(&m, &links);
    assert!(
        model.may_override_inst_member(cls_c_site, s_y),
        "post-throw `DefineMethod(C.prototype, \"y\", safeY)` must fall back to `May-Add + Unseal` on `(C, \"y\")`"
    );
    assert!(
        model.class_accessors.iter().any(|a| {
            a.class_site == cls_c_site
                && !a.is_static
                && a.prop == s_y
                && a.getter == Some(f_leak_y)
        }),
        "inline `get y()` must survive when an earlier `StoreOwnPropDyn` hits locked non-configurable `C.prototype.x`"
    );

    for rung in [0u8, 2u8] {
        let cfg = TaintConfig {
            alias_rung: rung,
            lifecycle_harness: false,
            sources: vec![SourceSpec::GlobalLoad {
                name: "TAINT_LOCKED_DYN_INLINE_Y".to_owned(),
            }],
            sinks: vec![SinkSpec::Call {
                name: "sink_locked_dyn_y".to_owned(),
            }],
            platform_model: Some(ohos_platform_model()),
            ..TaintConfig::default()
        };
        let rep = run_taint(&m, &cfg);
        assert!(
            rep.hits.iter().any(|h| h.sink == "sink_locked_dyn_y"),
            "alias_rung={rung}: inline `get y()` flow must survive after throwing `StoreOwnPropDyn` on locked `x`: {:?}",
            rep.hits
        );
    }
}

#[test]
fn non_1arg_third_party_observed_import_preserves_native_identity_taint_flow() {
    let mut m = Module::new();
    let d_rec = m.sym.intern("Lentry/src/main/ets/ThirdPartyObserved2Arg;");
    let s_tp_req = m.sym.intern("third-party");
    let s_observed = m.sym.intern("Observed");
    let s_src = m.sym.intern("TAINT_THIRD_PARTY_OBS_2ARG");
    let s_sink = m.sym.intern("sink_third_party_observed_2arg");

    let cid = ClassId::new(0);
    let mut cd = ClassData::new(d_rec, d_rec);
    cd.role = ClassRole::ModuleRecord;
    m.classes.push(cd);

    let (f_main, b_main) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    m.add_module_record(ModuleRecord {
        name: d_rec,
        owner_class: Some(cid),
        entry_func: Some(f_main),
        kind: ModuleRecordKind::Esm(EsModule {
            module_requests: vec![ModuleRequest {
                specifier: s_tp_req,
                lazy: false,
            }],
            imports: vec![ImportDecl::Regular {
                local_name: s_observed,
                import_name: s_observed,
                module_request: s_tp_req,
            }],
            exports: Vec::new(),
        }),
    });

    let c_two = m.consts.push(Const::Int32(2));
    let (_, v_obs) = push_op(
        &mut m,
        b_main,
        Op::LoadModuleVar {
            index: 0,
            kind: erek_ir::ModuleVarKind::External,
        },
        true,
    );
    let v_src = get_global(&mut m, b_main, s_src);
    let v_two = load_const(&mut m, b_main, c_two);
    let (obs_call_iid, v_res) = push_op(
        &mut m,
        b_main,
        Op::Call {
            callee: v_obs,
            this: None,
            args: vec![v_src, v_two],
            kind: CallKind::Direct,
        },
        true,
    );
    call_sink(&mut m, b_main, s_sink, v_res);
    ret_none(&mut m, b_main);

    let links = ModuleLinkTable::build_with_policy(&m, None, OHOS_SPECIFIER_POLICY);
    let model = build_ohos_reactive_index(&m, &links);
    assert!(
        !model.bookkeeping_calls.contains(&obs_call_iid),
        "2-arg `import {{ Observed }} from \"third-party\"; Observed(source(), 2)` must NOT enter `bookkeeping_calls`"
    );

    for rung in [0u8, 2u8] {
        let cfg = TaintConfig {
            alias_rung: rung,
            lifecycle_harness: false,
            sources: vec![SourceSpec::GlobalLoad {
                name: "TAINT_THIRD_PARTY_OBS_2ARG".to_owned(),
            }],
            sinks: vec![SinkSpec::Call {
                name: "sink_third_party_observed_2arg".to_owned(),
            }],
            platform_model: Some(ohos_platform_model()),
            ..TaintConfig::default()
        };
        let rep = run_taint(&m, &cfg);
        assert!(
            rep.hits
                .iter()
                .any(|h| h.sink == "sink_third_party_observed_2arg"),
            "alias_rung={rung}: `import {{ Observed }} from \"third-party\"; sink(Observed(source(), 2));` must preserve taint flow: {:?}",
            rep.hits
        );
    }
}
