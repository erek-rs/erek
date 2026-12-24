//! Static and dynamic `DefineClass` / `DefineSendableClass` hierarchy, `super` calls,
//! prototype attachments, constructor field provenance, and 256 KiB stack tests.

use super::*;

#[test]
fn this_method_inherited_method_and_super_calls_resolve() {
    use erek_ir::op::SuperKey;

    let mut m = mk_module();
    let cid = ClassId::new(0);

    let (base_ctor, b_bc, _) = add_method_fn(&mut m, cid, "Base", FunctionKind::Constructor, 0);
    emit_void(&mut m, b_bc, Op::Return { value: None });

    let (base_only, b_bo, _) = add_method_fn(&mut m, cid, "baseMethod", FunctionKind::Function, 0);
    emit_void(&mut m, b_bo, Op::Return { value: None });

    let (base_greet, b_bg, _) = add_method_fn(&mut m, cid, "Base.greet", FunctionKind::Function, 0);
    emit_void(&mut m, b_bg, Op::Return { value: None });

    let (sub_ctor, b_sc, p_sc) = add_method_fn(&mut m, cid, "Sub", FunctionKind::Constructor, 0);
    let super_ctor_call = push_inst(
        &mut m,
        b_sc,
        Op::Call {
            callee: p_sc[0],
            this: Some(p_sc[2]),
            args: vec![],
            kind: CallKind::Super,
        },
    );
    emit_void(
        &mut m,
        b_sc,
        Op::Return {
            value: Some(p_sc[2]),
        },
    );

    let (sub_helper, b_sh, _) = add_method_fn(&mut m, cid, "helper", FunctionKind::Function, 0);
    emit_void(&mut m, b_sh, Op::Return { value: None });

    let (sub_greet, b_sg, p_sg) =
        add_method_fn(&mut m, cid, "Sub.greet", FunctionKind::Function, 0);
    let s_helper = intern(&mut m, "helper");
    let s_base_m = intern(&mut m, "baseMethod");
    let s_greet = intern(&mut m, "greet");

    // 1) `this.helper()`
    let c_self = emit(
        &mut m,
        b_sg,
        Op::LoadProp {
            object: p_sg[2],
            name: s_helper,
        },
    );
    let self_call = push_inst(
        &mut m,
        b_sg,
        Op::Call {
            callee: c_self,
            this: Some(p_sg[2]),
            args: vec![],
            kind: CallKind::Dynamic,
        },
    );

    // 2) `this.baseMethod()` (inherited on miss)
    let c_inh = emit(
        &mut m,
        b_sg,
        Op::LoadProp {
            object: p_sg[2],
            name: s_base_m,
        },
    );
    let inh_call = push_inst(
        &mut m,
        b_sg,
        Op::Call {
            callee: c_inh,
            this: Some(p_sg[2]),
            args: vec![],
            kind: CallKind::Dynamic,
        },
    );

    // 3) `super.greet()` -> resolves to `Base.greet`, not `Sub.greet`!
    let c_sup = emit(
        &mut m,
        b_sg,
        Op::LoadSuper {
            this_value: p_sg[2],
            key: SuperKey::Name(s_greet),
        },
    );
    let sup_method_call = push_inst(
        &mut m,
        b_sg,
        Op::Call {
            callee: c_sup,
            this: Some(p_sg[2]),
            args: vec![],
            kind: CallKind::Dynamic,
        },
    );
    emit_void(&mut m, b_sg, Op::Return { value: None });

    // Define Base and Sub in `main`.
    let (_, b_main, _) = add_method_fn(&mut m, cid, "func_main_0", FunctionKind::Function, 0);
    let c_s_base_m = m.consts.intern(Const::String(s_base_m));
    let c_base_only = m.consts.intern(Const::method_ref(base_only));
    let c_s_greet = m.consts.intern(Const::String(s_greet));
    let c_base_greet = m.consts.intern(Const::method_ref(base_greet));
    let c_two = m.consts.intern(Const::number(2.0));
    let base_members = m.consts.push_array(vec![
        c_s_base_m,
        c_base_only,
        c_s_greet,
        c_base_greet,
        c_two,
    ]);
    let base_cls = emit(
        &mut m,
        b_main,
        Op::DefineClass(Box::new(erek_ir::DefineClassData {
            ctor: base_ctor,
            heritage: None,
            members: base_members,
            member_attrs: vec![],
            count: 2,
        })),
    );
    let c_s_helper = m.consts.intern(Const::String(s_helper));
    let c_sub_helper = m.consts.intern(Const::method_ref(sub_helper));
    let c_sub_greet = m.consts.intern(Const::method_ref(sub_greet));
    let sub_members = m.consts.push_array(vec![
        c_s_helper,
        c_sub_helper,
        c_s_greet,
        c_sub_greet,
        c_two,
    ]);
    let _ = emit(
        &mut m,
        b_main,
        Op::DefineClass(Box::new(erek_ir::DefineClassData {
            ctor: sub_ctor,
            heritage: Some(base_cls),
            members: sub_members,
            member_attrs: vec![],
            count: 2,
        })),
    );
    emit_void(&mut m, b_main, Op::Return { value: None });

    let cg = CallGraph::build(&m);
    let check = |call: InstId, target: FuncId| {
        let edge = cg.edge_at(call).expect("edge");
        assert_eq!(edge.edge_kind, CallEdgeKind::ResolvedValueFlow);
        assert_eq!(edge.targets, CallTargets::Resolved(vec![target]));
        assert!(!edge.resolution_complete);
    };
    check(super_ctor_call, base_ctor);
    check(self_call, sub_helper);
    check(inh_call, base_only);
    check(sup_method_call, base_greet);
}

#[test]
fn constructor_field_provenance_resolves_service_method() {
    let mut m = mk_module();
    let cid = ClassId::new(0);
    let s_do_work = intern(&mut m, "doWork");
    let s_service = intern(&mut m, "service");
    let s_svc_name = intern(&mut m, "Service");

    let (svc_ctor, b_sc, _) = add_method_fn(&mut m, cid, "Service", FunctionKind::Constructor, 0);
    emit_void(&mut m, b_sc, Op::Return { value: None });

    let (do_work, b_dw, _) = add_method_fn(&mut m, cid, "doWork", FunctionKind::Function, 0);
    emit_void(&mut m, b_dw, Op::Return { value: None });

    // Controller constructor: `this.service = new Service()` (via ArkTS lexical self-binding).
    let (ctrl_ctor, b_cc, p_cc) =
        add_method_fn(&mut m, cid, "Controller", FunctionKind::Constructor, 0);
    let svc_lex = emit(
        &mut m,
        b_cc,
        Op::GetLexVar {
            env: erek_ir::EnvBase::Current,
            level: 0,
            slot: 0,
            kind: erek_ir::LexEnvKind::Plain,
        },
    );
    emit_void(
        &mut m,
        b_cc,
        Op::ThrowUndefinedIfHoleWithName {
            value: svc_lex,
            name: s_svc_name,
        },
    );
    let svc_inst = emit(
        &mut m,
        b_cc,
        Op::Call {
            callee: svc_lex,
            this: None,
            args: vec![],
            kind: CallKind::New,
        },
    );
    let new_svc_call = match m.value(svc_inst).unwrap().def {
        ValueDef::Inst(i) => i,
        _ => unreachable!(),
    };
    emit_void(
        &mut m,
        b_cc,
        Op::StoreProp {
            object: p_cc[2],
            name: s_service,
            value: svc_inst,
        },
    );
    emit_void(&mut m, b_cc, Op::Return { value: None });

    // Controller.run(): `this.service.doWork()`
    let (ctrl_run, b_cr, p_cr) = add_method_fn(&mut m, cid, "run", FunctionKind::Function, 0);
    let loaded_svc = emit(
        &mut m,
        b_cr,
        Op::LoadProp {
            object: p_cr[2],
            name: s_service,
        },
    );
    let loaded_dw = emit(
        &mut m,
        b_cr,
        Op::LoadProp {
            object: loaded_svc,
            name: s_do_work,
        },
    );
    let do_work_call = push_inst(
        &mut m,
        b_cr,
        Op::Call {
            callee: loaded_dw,
            this: Some(loaded_svc),
            args: vec![],
            kind: CallKind::Dynamic,
        },
    );
    emit_void(&mut m, b_cr, Op::Return { value: None });

    // `func_main_0`: lexical env storing `Service`, plus `DefineClass` for `Service` & `Controller`.
    let (_, b_main, _) = add_method_fn(&mut m, cid, "func_main_0", FunctionKind::Function, 0);
    let _ = emit(
        &mut m,
        b_main,
        Op::NewLexEnv {
            parent: erek_ir::EnvBase::Current,
            num_vars: 1,
            kind: erek_ir::LexEnvKind::Plain,
        },
    );
    let c_s_dw = m.consts.intern(Const::String(s_do_work));
    let c_dw = m.consts.intern(Const::method_ref(do_work));
    let c_one = m.consts.intern(Const::number(1.0));
    let svc_members = m.consts.push_array(vec![c_s_dw, c_dw, c_one]);
    let svc_cls = emit(
        &mut m,
        b_main,
        Op::DefineClass(Box::new(erek_ir::DefineClassData {
            ctor: svc_ctor,
            heritage: None,
            members: svc_members,
            member_attrs: vec![],
            count: 1,
        })),
    );
    emit_void(
        &mut m,
        b_main,
        Op::PutLexVar {
            env: erek_ir::EnvBase::Current,
            level: 0,
            slot: 0,
            value: svc_cls,
            kind: erek_ir::LexEnvKind::Plain,
        },
    );
    let s_run = intern(&mut m, "run");
    let c_s_run = m.consts.intern(Const::String(s_run));
    let c_ctrl_run = m.consts.intern(Const::method_ref(ctrl_run));
    let ctrl_members = m.consts.push_array(vec![c_s_run, c_ctrl_run, c_one]);
    let _ = emit(
        &mut m,
        b_main,
        Op::DefineClass(Box::new(erek_ir::DefineClassData {
            ctor: ctrl_ctor,
            heritage: None,
            members: ctrl_members,
            member_attrs: vec![],
            count: 1,
        })),
    );
    emit_void(&mut m, b_main, Op::PopLexEnv);
    emit_void(&mut m, b_main, Op::Return { value: None });

    let cg = CallGraph::build(&m);
    assert_eq!(
        cg.edge_at(new_svc_call).unwrap().targets,
        CallTargets::Resolved(vec![svc_ctor])
    );
    assert_eq!(
        cg.edge_at(do_work_call).unwrap().targets,
        CallTargets::Resolved(vec![do_work])
    );
}

#[test]
fn static_singleton_get_instance_fetch_resolves() {
    let mut m = mk_module();
    let cid = ClassId::new(0);
    let s_instance = intern(&mut m, "instance");
    let s_get_inst = intern(&mut m, "getInstance");
    let s_fetch = intern(&mut m, "fetch");

    let (repo_ctor, b_rc, _) = add_method_fn(&mut m, cid, "Repo", FunctionKind::Constructor, 0);
    emit_void(&mut m, b_rc, Op::Return { value: None });

    let (fetch_fn, b_fe, _) = add_method_fn(&mut m, cid, "fetch", FunctionKind::Function, 0);
    emit_void(&mut m, b_fe, Op::Return { value: None });

    // `static getInstance()`: `Repo.instance = new Repo(); return Repo.instance;`
    let (get_inst_fn, b_gi, _p_gi) =
        add_method_fn(&mut m, cid, "getInstance", FunctionKind::Function, 0);
    let repo_ref = emit(
        &mut m,
        b_gi,
        Op::GetLexVar {
            env: erek_ir::EnvBase::Current,
            level: 0,
            slot: 0,
            kind: erek_ir::LexEnvKind::Plain,
        },
    );
    let new_repo = emit(
        &mut m,
        b_gi,
        Op::Call {
            callee: repo_ref,
            this: None,
            args: vec![],
            kind: CallKind::New,
        },
    );
    emit_void(
        &mut m,
        b_gi,
        Op::StoreProp {
            object: repo_ref,
            name: s_instance,
            value: new_repo,
        },
    );
    let inst_field = emit(
        &mut m,
        b_gi,
        Op::LoadProp {
            object: repo_ref,
            name: s_instance,
        },
    );
    emit_void(
        &mut m,
        b_gi,
        Op::Return {
            value: Some(inst_field),
        },
    );

    // `caller()`: `Repo.getInstance().fetch()`
    let (caller_fn, b_ca, _) = add_method_fn(&mut m, cid, "caller", FunctionKind::Function, 0);
    let repo_in_caller = emit(
        &mut m,
        b_ca,
        Op::GetLexVar {
            env: erek_ir::EnvBase::Current,
            level: 0,
            slot: 0,
            kind: erek_ir::LexEnvKind::Plain,
        },
    );
    let gi_callee = emit(
        &mut m,
        b_ca,
        Op::LoadProp {
            object: repo_in_caller,
            name: s_get_inst,
        },
    );
    let singleton = emit(
        &mut m,
        b_ca,
        Op::Call {
            callee: gi_callee,
            this: Some(repo_in_caller),
            args: vec![],
            kind: CallKind::Dynamic,
        },
    );
    let gi_call = match m.value(singleton).unwrap().def {
        ValueDef::Inst(i) => i,
        _ => unreachable!(),
    };
    let fetch_callee = emit(
        &mut m,
        b_ca,
        Op::LoadProp {
            object: singleton,
            name: s_fetch,
        },
    );
    let fetch_call = push_inst(
        &mut m,
        b_ca,
        Op::Call {
            callee: fetch_callee,
            this: Some(singleton),
            args: vec![],
            kind: CallKind::Dynamic,
        },
    );
    emit_void(&mut m, b_ca, Op::Return { value: None });

    // `func_main_0` defines `Repo` (1 instance method `fetch`, 1 static method `getInstance`)
    // and captures the lexical env into `caller_fn`.
    let (_, b_main, _) = add_method_fn(&mut m, cid, "func_main_0", FunctionKind::Function, 0);
    let _ = emit(
        &mut m,
        b_main,
        Op::NewLexEnv {
            parent: erek_ir::EnvBase::Current,
            num_vars: 1,
            kind: erek_ir::LexEnvKind::Plain,
        },
    );
    let c_s_fetch = m.consts.intern(Const::String(s_fetch));
    let c_fetch = m.consts.intern(Const::method_ref(fetch_fn));
    let c_s_gi = m.consts.intern(Const::String(s_get_inst));
    let c_gi = m.consts.intern(Const::method_ref(get_inst_fn));
    let c_one = m.consts.intern(Const::number(1.0));
    let repo_members = m
        .consts
        .push_array(vec![c_s_fetch, c_fetch, c_s_gi, c_gi, c_one]);
    let repo_cls = emit(
        &mut m,
        b_main,
        Op::DefineClass(Box::new(erek_ir::DefineClassData {
            ctor: repo_ctor,
            heritage: None,
            members: repo_members,
            member_attrs: vec![],
            count: 1,
        })),
    );
    emit_void(
        &mut m,
        b_main,
        Op::PutLexVar {
            env: erek_ir::EnvBase::Current,
            level: 0,
            slot: 0,
            value: repo_cls,
            kind: erek_ir::LexEnvKind::Plain,
        },
    );
    let _ = emit(
        &mut m,
        b_main,
        Op::DefineFunc {
            env: erek_ir::EnvBase::Current,
            body: caller_fn,
            captures: vec![],
            length: 0,
        },
    );
    emit_void(&mut m, b_main, Op::PopLexEnv);
    emit_void(&mut m, b_main, Op::Return { value: None });

    let cg = CallGraph::build(&m);
    assert_eq!(
        cg.edge_at(gi_call).unwrap().targets,
        CallTargets::Resolved(vec![get_inst_fn])
    );
    assert_eq!(
        cg.edge_at(fetch_call).unwrap().targets,
        CallTargets::Resolved(vec![fetch_fn])
    );
}

#[test]
fn deep_500_inheritance_and_field_chain_runs_on_256k_stack() {
    const DEPTH: usize = 500;
    let handle = std::thread::Builder::new()
        .stack_size(256 * 1024)
        .spawn(|| {
            let mut m = mk_module();
            let cid = ClassId::new(0);
            let s_next = intern(&mut m, "next");
            let s_ping = intern(&mut m, "ping");

            let mut ctors = Vec::with_capacity(DEPTH);
            let mut ctor_blocks = Vec::with_capacity(DEPTH);
            let mut ctor_this = Vec::with_capacity(DEPTH);
            let (ping_fn, b_ping, _) =
                add_method_fn(&mut m, cid, "ping", FunctionKind::Function, 0);
            emit_void(&mut m, b_ping, Op::Return { value: None });

            for i in 0..DEPTH {
                let (ctor, b_c, p_c) =
                    add_method_fn(&mut m, cid, &format!("C{i}"), FunctionKind::Constructor, 0);
                ctors.push(ctor);
                ctor_blocks.push(b_c);
                ctor_this.push(p_c[2]);
            }

            let (_, b_main, _) =
                add_method_fn(&mut m, cid, "func_main_0", FunctionKind::Function, 0);
            let _ = emit(
                &mut m,
                b_main,
                Op::NewLexEnv {
                    parent: erek_ir::EnvBase::Current,
                    num_vars: DEPTH as u16,
                    kind: erek_ir::LexEnvKind::Plain,
                },
            );
            let c_s_ping = m.consts.intern(Const::String(s_ping));
            let c_ping = m.consts.intern(Const::method_ref(ping_fn));
            let c_one = m.consts.intern(Const::number(1.0));
            let m0 = m.consts.push_array(vec![c_s_ping, c_ping, c_one]);
            let empty_mem = m.consts.push_array(vec![]);
            let mut prev_cls = emit(
                &mut m,
                b_main,
                Op::DefineClass(Box::new(erek_ir::DefineClassData {
                    ctor: ctors[0],
                    heritage: None,
                    members: m0,
                    member_attrs: vec![],
                    count: 1,
                })),
            );
            emit_void(
                &mut m,
                b_main,
                Op::PutLexVar {
                    env: erek_ir::EnvBase::Current,
                    level: 0,
                    slot: 0,
                    value: prev_cls,
                    kind: erek_ir::LexEnvKind::Plain,
                },
            );
            emit_void(&mut m, ctor_blocks[0], Op::Return { value: None });

            for i in 1..DEPTH {
                prev_cls = emit(
                    &mut m,
                    b_main,
                    Op::DefineClass(Box::new(erek_ir::DefineClassData {
                        ctor: ctors[i],
                        heritage: Some(prev_cls),
                        members: empty_mem,
                        member_attrs: vec![],
                        count: 0,
                    })),
                );
                emit_void(
                    &mut m,
                    b_main,
                    Op::PutLexVar {
                        env: erek_ir::EnvBase::Current,
                        level: 0,
                        slot: i as u16,
                        value: prev_cls,
                        kind: erek_ir::LexEnvKind::Plain,
                    },
                );
                let prev_lex = emit(
                    &mut m,
                    ctor_blocks[i],
                    Op::GetLexVar {
                        env: erek_ir::EnvBase::Current,
                        level: 0,
                        slot: (i - 1) as u16,
                        kind: erek_ir::LexEnvKind::Plain,
                    },
                );
                let sub_inst = emit(
                    &mut m,
                    ctor_blocks[i],
                    Op::Call {
                        callee: prev_lex,
                        this: None,
                        args: vec![],
                        kind: CallKind::New,
                    },
                );
                emit_void(
                    &mut m,
                    ctor_blocks[i],
                    Op::StoreProp {
                        object: ctor_this[i],
                        name: s_next,
                        value: sub_inst,
                    },
                );
                emit_void(&mut m, ctor_blocks[i], Op::Return { value: None });
            }

            // 500-deep `LoadProp` chain on a constructed leaf instance (`inst.next.next...`).
            let leaf_inst = emit(
                &mut m,
                b_main,
                Op::Call {
                    callee: prev_cls,
                    this: None,
                    args: vec![],
                    kind: CallKind::New,
                },
            );
            let mut cur = leaf_inst;
            for _ in 0..DEPTH {
                cur = emit(
                    &mut m,
                    b_main,
                    Op::LoadProp {
                        object: cur,
                        name: s_next,
                    },
                );
            }
            let deep_callee = emit(
                &mut m,
                b_main,
                Op::LoadProp {
                    object: cur,
                    name: s_ping,
                },
            );
            let deep_call = push_inst(
                &mut m,
                b_main,
                Op::Call {
                    callee: deep_callee,
                    this: Some(cur),
                    args: vec![],
                    kind: CallKind::Dynamic,
                },
            );
            emit_void(&mut m, b_main, Op::Return { value: None });

            let cg = CallGraph::build(&m);
            // Bounded step cap cuts cleanly to `UnknownCallees` without stack overflow.
            assert_eq!(
                cg.edge_at(deep_call).unwrap().targets,
                CallTargets::UnknownCallees
            );
        })
        .expect("spawn 256k thread");
    handle.join().expect("256 KiB stack must not overflow");
}

#[test]
fn sendable_class_prototype_attachment_getter_and_object_literal_resolve() {
    use erek_ir::op::ModuleVarKind;

    let mut m = mk_module();
    let cid = ClassId::new(0);
    let s_work = intern(&mut m, "work");
    let s_extra = intern(&mut m, "extra");
    let s_shared = intern(&mut m, "shared");
    let s_proto = intern(&mut m, "prototype");
    let s_lit_fn = intern(&mut m, "litFn");
    let s_prop_get = intern(&mut m, "worker");

    let (send_ctor, b_sc, _) =
        add_method_fn(&mut m, cid, "SendWorker", FunctionKind::Constructor, 0);
    emit_void(&mut m, b_sc, Op::Return { value: None });
    let (work_fn, b_wk, _) = add_method_fn(&mut m, cid, "work", FunctionKind::Function, 0);
    emit_void(&mut m, b_wk, Op::Return { value: None });
    let (extra_fn, b_ex, _) = add_method_fn(&mut m, cid, "extra", FunctionKind::Function, 0);
    emit_void(&mut m, b_ex, Op::Return { value: None });
    let (lit_fn, b_lf, _) = add_method_fn(&mut m, cid, "litFn", FunctionKind::Function, 0);
    emit_void(&mut m, b_lf, Op::Return { value: None });

    // `shared()` inside `SendWorker` loads its own sendable class via `ModuleVarKind::SendableClass`,
    // constructs an instance, and returns it.
    let (shared_fn, b_sh, _) = add_method_fn(&mut m, cid, "shared", FunctionKind::Function, 0);
    let self_send_cls = emit(
        &mut m,
        b_sh,
        Op::LoadModuleVar {
            index: 0,
            kind: ModuleVarKind::SendableClass,
        },
    );
    let w_inst = emit(
        &mut m,
        b_sh,
        Op::Call {
            callee: self_send_cls,
            this: None,
            args: vec![],
            kind: CallKind::New,
        },
    );
    emit_void(
        &mut m,
        b_sh,
        Op::Return {
            value: Some(w_inst),
        },
    );

    // Getter `get worker()` calls `SendWorker.shared()` via `SendableClass`.
    let (getter_fn, b_gt, _) = add_method_fn(&mut m, cid, "worker", FunctionKind::Getter, 0);
    let cls_in_get = emit(
        &mut m,
        b_gt,
        Op::LoadModuleVar {
            index: 0,
            kind: ModuleVarKind::SendableClass,
        },
    );
    let sh_callee = emit(
        &mut m,
        b_gt,
        Op::LoadProp {
            object: cls_in_get,
            name: s_shared,
        },
    );
    let sh_res = emit(
        &mut m,
        b_gt,
        Op::Call {
            callee: sh_callee,
            this: Some(cls_in_get),
            args: vec![],
            kind: CallKind::Dynamic,
        },
    );
    emit_void(
        &mut m,
        b_gt,
        Op::Return {
            value: Some(sh_res),
        },
    );

    let (_, b_main, _) = add_method_fn(&mut m, cid, "func_main_0", FunctionKind::Function, 0);
    let c_s_work = m.consts.intern(Const::String(s_work));
    let c_work = m.consts.intern(Const::method_ref(work_fn));
    let c_s_pget = m.consts.intern(Const::String(s_prop_get));
    let c_get = m.consts.intern(Const::method_ref(getter_fn));
    let c_s_shared = m.consts.intern(Const::String(s_shared));
    let c_shared = m.consts.intern(Const::method_ref(shared_fn));
    let c_two = m.consts.intern(Const::number(2.0));
    let send_members = m.consts.push_array(vec![
        c_s_work, c_work, c_s_pget, c_get, c_s_shared, c_shared, c_two,
    ]);
    let send_cls = emit(
        &mut m,
        b_main,
        Op::DefineSendableClass(Box::new(erek_ir::DefineClassData {
            ctor: send_ctor,
            heritage: None,
            members: send_members,
            member_attrs: vec![],
            count: 2,
        })),
    );
    // Prototype attachment: `SendWorker.prototype.extra = extra_fn`
    let proto = emit(
        &mut m,
        b_main,
        Op::LoadProp {
            object: send_cls,
            name: s_proto,
        },
    );
    let df_extra = emit(
        &mut m,
        b_main,
        Op::DefineFunc {
            env: erek_ir::EnvBase::Current,
            body: extra_fn,
            captures: vec![],
            length: 0,
        },
    );
    let cl_extra = emit(&mut m, b_main, Op::AllocClosure { func: df_extra });
    emit_void(
        &mut m,
        b_main,
        Op::StoreProp {
            object: proto,
            name: s_extra,
            value: cl_extra,
        },
    );

    let inst = emit(
        &mut m,
        b_main,
        Op::Call {
            callee: send_cls,
            this: None,
            args: vec![],
            kind: CallKind::New,
        },
    );
    let w_from_getter = emit(
        &mut m,
        b_main,
        Op::LoadProp {
            object: inst,
            name: s_prop_get,
        },
    );
    let extra_callee = emit(
        &mut m,
        b_main,
        Op::LoadProp {
            object: w_from_getter,
            name: s_extra,
        },
    );
    let call_extra = push_inst(
        &mut m,
        b_main,
        Op::Call {
            callee: extra_callee,
            this: Some(w_from_getter),
            args: vec![],
            kind: CallKind::Dynamic,
        },
    );

    // Object literal method resolution
    let c_s_lit = m.consts.intern(Const::String(s_lit_fn));
    let c_lit = m.consts.intern(Const::method_ref(lit_fn));
    let shape = m.consts.push_object([ObjectEntry::new(c_s_lit, c_lit)]);
    let obj = emit(&mut m, b_main, Op::AllocObject { shape });
    let lit_callee = emit(
        &mut m,
        b_main,
        Op::LoadProp {
            object: obj,
            name: s_lit_fn,
        },
    );
    let call_lit = push_inst(
        &mut m,
        b_main,
        Op::Call {
            callee: lit_callee,
            this: Some(obj),
            args: vec![],
            kind: CallKind::Dynamic,
        },
    );
    emit_void(&mut m, b_main, Op::Return { value: None });

    let cg = CallGraph::build(&m);
    assert_eq!(
        cg.edge_at(call_extra).unwrap().targets,
        CallTargets::Resolved(vec![extra_fn])
    );
    assert_eq!(
        cg.edge_at(call_lit).unwrap().targets,
        CallTargets::Resolved(vec![lit_fn])
    );
}

#[test]
fn async_generator_new_spread_and_super_arrow_resolve() {
    let mut m = mk_module();
    let cid = ClassId::new(0);
    let s_run = intern(&mut m, "run");

    let (base_ctor, b_bc, _) = add_method_fn(&mut m, cid, "Base", FunctionKind::Constructor, 0);
    emit_void(&mut m, b_bc, Op::Return { value: None });

    let (run_fn, b_run, _) = add_method_fn(&mut m, cid, "run", FunctionKind::Function, 0);
    emit_void(&mut m, b_run, Op::Return { value: None });

    // Arrow inside derived constructor calls `super(...)` via `CallKind::SuperArrow`.
    let (sup_arrow, b_sa, _) = add_method_fn(&mut m, cid, "supArrow", FunctionKind::Arrow, 0);
    let sup_cls_lex = emit(
        &mut m,
        b_sa,
        Op::GetLexVar {
            env: erek_ir::EnvBase::Current,
            level: 0,
            slot: 0,
            kind: erek_ir::LexEnvKind::Plain,
        },
    );
    let call_sup_arrow = push_inst(
        &mut m,
        b_sa,
        Op::Call {
            callee: sup_cls_lex,
            this: None,
            args: vec![],
            kind: CallKind::SuperArrow,
        },
    );
    emit_void(&mut m, b_sa, Op::Return { value: None });

    let (sub_ctor, b_sc, _) = add_method_fn(&mut m, cid, "Sub", FunctionKind::Constructor, 0);
    emit_void(&mut m, b_sc, Op::Return { value: None });

    let (agen_fn, b_ag, _) = add_method_fn(&mut m, cid, "agen", FunctionKind::AsyncGenerator, 0);
    emit_void(&mut m, b_ag, Op::Return { value: None });

    let (_, b_main, _) = add_method_fn(&mut m, cid, "func_main_0", FunctionKind::Function, 0);
    let _ = emit(
        &mut m,
        b_main,
        Op::NewLexEnv {
            parent: erek_ir::EnvBase::Current,
            num_vars: 1,
            kind: erek_ir::LexEnvKind::Plain,
        },
    );
    let c_s_run = m.consts.intern(Const::String(s_run));
    let c_run = m.consts.intern(Const::method_ref(run_fn));
    let c_one = m.consts.intern(Const::Int32(1));
    let base_members = m.consts.push_array(vec![c_s_run, c_run, c_one]);
    let base_cls = emit(
        &mut m,
        b_main,
        Op::DefineClass(Box::new(erek_ir::DefineClassData {
            ctor: base_ctor,
            heritage: None,
            members: base_members,
            member_attrs: vec![],
            count: 1,
        })),
    );
    emit_void(
        &mut m,
        b_main,
        Op::PutLexVar {
            env: erek_ir::EnvBase::Current,
            level: 0,
            slot: 0,
            value: base_cls,
            kind: erek_ir::LexEnvKind::Plain,
        },
    );
    let _ = emit(
        &mut m,
        b_main,
        Op::DefineFunc {
            env: erek_ir::EnvBase::Current,
            body: sup_arrow,
            captures: vec![],
            length: 0,
        },
    );
    let empty_mem = m.consts.push_array(vec![]);
    let sub_cls = emit(
        &mut m,
        b_main,
        Op::DefineClass(Box::new(erek_ir::DefineClassData {
            ctor: sub_ctor,
            heritage: Some(base_cls),
            members: empty_mem,
            member_attrs: vec![],
            count: 0,
        })),
    );
    let spread_args = alloc_array(&mut m, b_main);
    let sub_inst = emit(
        &mut m,
        b_main,
        Op::Call {
            callee: sub_cls,
            this: None,
            args: vec![spread_args],
            kind: CallKind::NewSpread,
        },
    );
    let call_new_spread = match m.value(sub_inst).unwrap().def {
        ValueDef::Inst(i) => i,
        _ => unreachable!(),
    };
    let run_callee = emit(
        &mut m,
        b_main,
        Op::LoadProp {
            object: sub_inst,
            name: s_run,
        },
    );
    let call_run = push_inst(
        &mut m,
        b_main,
        Op::Call {
            callee: run_callee,
            this: Some(sub_inst),
            args: vec![],
            kind: CallKind::Dynamic,
        },
    );

    let df_agen = emit(
        &mut m,
        b_main,
        Op::DefineFunc {
            env: erek_ir::EnvBase::Current,
            body: agen_fn,
            captures: vec![],
            length: 0,
        },
    );
    let agen_obj = emit(&mut m, b_main, Op::CreateAsyncGenerator { func: df_agen });
    let call_agen = push_inst(
        &mut m,
        b_main,
        Op::Call {
            callee: agen_obj,
            this: None,
            args: vec![],
            kind: CallKind::Dynamic,
        },
    );
    emit_void(&mut m, b_main, Op::PopLexEnv);
    emit_void(&mut m, b_main, Op::Return { value: None });

    let cg = CallGraph::build(&m);
    assert_eq!(
        cg.edge_at(call_sup_arrow).unwrap().targets,
        CallTargets::Resolved(vec![base_ctor])
    );
    assert_eq!(
        cg.edge_at(call_new_spread).unwrap().targets,
        CallTargets::Resolved(vec![sub_ctor])
    );
    assert_eq!(
        cg.edge_at(call_run).unwrap().targets,
        CallTargets::Resolved(vec![run_fn])
    );
    assert_eq!(
        cg.edge_at(call_agen).unwrap().targets,
        CallTargets::Resolved(vec![agen_fn])
    );
}

#[test]
fn super_forward_all_args_static_hierarchy_and_sendable_loop_lex_resolve() {
    use erek_ir::module::{ClassData, SourceLang};
    use erek_ir::op::LexEnvKind;
    use erek_ir::ty::{StaticTy, Ty};

    let mut m = mk_module();
    let dyn_cid = ClassId::new(0);
    let s_greet = intern(&mut m, "greet");

    // 1) Dynamic `DefineClass` default derived ctor using `SuperForwardAllArgs`.
    let (dyn_base_ctor, b_dbc, _) =
        add_method_fn(&mut m, dyn_cid, "DynBase", FunctionKind::Constructor, 0);
    emit_void(&mut m, b_dbc, Op::Return { value: None });

    let (dyn_sub_ctor, b_dsc, p_dsc) =
        add_method_fn(&mut m, dyn_cid, "DynSub", FunctionKind::Constructor, 0);
    let call_dyn_fwd = push_inst(
        &mut m,
        b_dsc,
        Op::Call {
            callee: p_dsc[0],
            this: None,
            args: vec![p_dsc[0]],
            kind: CallKind::SuperForwardAllArgs,
        },
    );
    emit_void(&mut m, b_dsc, Op::Return { value: None });

    // 2) Static `ClassData::{super_class, interfaces}` (`SourceLang::ArkTS`) + `SuperForwardAllArgs`.
    let iface_cid = ClassId::new(m.classes.len() as u32);
    let mut iface_cls = ClassData::new(m.sym.intern("LIGreeter;"), m.sym.intern("IGreeter"));
    iface_cls.source_lang = SourceLang::ArkTS;
    iface_cls.modifiers = Modifiers::PUBLIC.union(Modifiers::INTERFACE);
    m.classes.push(iface_cls);

    let sbase_cid = ClassId::new(m.classes.len() as u32);
    let mut sbase_cls = ClassData::new(m.sym.intern("LStaticBase;"), m.sym.intern("StaticBase"));
    sbase_cls.source_lang = SourceLang::ArkTS;
    m.classes.push(sbase_cls);

    let ssub_cid = ClassId::new(m.classes.len() as u32);
    let mut ssub_cls = ClassData::new(m.sym.intern("LStaticSub;"), m.sym.intern("StaticSub"));
    ssub_cls.source_lang = SourceLang::ArkTS;
    ssub_cls.super_class = Some(sbase_cid);
    ssub_cls.interfaces = vec![iface_cid];
    m.classes.push(ssub_cls);

    let add_ark_fn = |m: &mut Module, cid: ClassId, name: &str, kind: FunctionKind| {
        let sym = m.sym.intern(name);
        let fid = FuncId::new(m.functions.len() as u32);
        let mut fd = FunctionData::new(cid, sym, kind);
        fd.modifiers = Modifiers::PUBLIC;
        m.functions.push(fd);
        m.classes[cid.index()].methods.push(fid);
        let b = add_block(m, fid);
        let this_p = add_param(m, fid, 0);
        (fid, b, this_p)
    };

    let (sbase_ctor, b_sbc, _) = add_ark_fn(&mut m, sbase_cid, "<ctor>", FunctionKind::Constructor);
    emit_void(&mut m, b_sbc, Op::Return { value: None });

    let (_ssub_ctor, b_ssc, ssub_this) =
        add_ark_fn(&mut m, ssub_cid, "<ctor>", FunctionKind::Constructor);
    let call_static_fwd = push_inst(
        &mut m,
        b_ssc,
        Op::Call {
            callee: ssub_this,
            this: None,
            args: vec![ssub_this],
            kind: CallKind::SuperForwardAllArgs,
        },
    );
    emit_void(&mut m, b_ssc, Op::Return { value: None });

    let (ssub_greet, b_ssg, _) = add_ark_fn(&mut m, ssub_cid, "greet", FunctionKind::Function);
    emit_void(&mut m, b_ssg, Op::Return { value: None });

    // 3) Driver: `Sendable` env survives `PopLexEnv`, loop back-edge propagates `Plain` env,
    //    and `StaticTy::Reference(iface_cid)` resolves `IGreeter.greet` -> `StaticSub.greet`.
    let (driver_fn, b_entry, p_drv) =
        add_method_fn(&mut m, dyn_cid, "func_main_0", FunctionKind::Function, 1);
    m.values[p_drv[3].index()].ty = Ty::Static(StaticTy::Reference(iface_cid));
    let b_hdr = add_block(&mut m, driver_fn);
    let b_exit = add_block(&mut m, driver_fn);

    let empty_mem = m.consts.push_array(vec![]);
    let dyn_base = emit(
        &mut m,
        b_entry,
        Op::DefineClass(Box::new(erek_ir::DefineClassData {
            ctor: dyn_base_ctor,
            heritage: None,
            members: empty_mem,
            member_attrs: vec![],
            count: 0,
        })),
    );
    let _ = emit(
        &mut m,
        b_entry,
        Op::NewLexEnv {
            parent: erek_ir::EnvBase::Current,
            num_vars: 1,
            kind: LexEnvKind::Sendable,
        },
    );
    emit_void(
        &mut m,
        b_entry,
        Op::PutLexVar {
            env: erek_ir::EnvBase::Current,
            level: 0,
            slot: 0,
            value: dyn_base,
            kind: LexEnvKind::Sendable,
        },
    );
    let _ = emit(
        &mut m,
        b_entry,
        Op::NewLexEnv {
            parent: erek_ir::EnvBase::Current,
            num_vars: 1,
            kind: LexEnvKind::Plain,
        },
    );
    emit_void(&mut m, b_entry, Op::PopLexEnv);
    emit_void(&mut m, b_entry, Op::Branch { dest: b_hdr });
    link(&mut m, b_entry, b_hdr);

    let base_from_sendable = emit(
        &mut m,
        b_hdr,
        Op::GetLexVar {
            env: erek_ir::EnvBase::Current,
            level: 0,
            slot: 0,
            kind: LexEnvKind::Sendable,
        },
    );
    let _ = emit(
        &mut m,
        b_hdr,
        Op::DefineClass(Box::new(erek_ir::DefineClassData {
            ctor: dyn_sub_ctor,
            heritage: Some(base_from_sendable),
            members: empty_mem,
            member_attrs: vec![],
            count: 0,
        })),
    );
    let cond = load_number(&mut m, b_hdr, 0.0);
    emit_void(
        &mut m,
        b_hdr,
        Op::CondBranch {
            cond,
            true_dest: b_hdr,
            false_dest: b_exit,
        },
    );
    link(&mut m, b_hdr, b_hdr);
    link(&mut m, b_hdr, b_exit);

    let iface_callee = emit(
        &mut m,
        b_exit,
        Op::LoadProp {
            object: p_drv[3],
            name: s_greet,
        },
    );
    let call_iface = push_inst(
        &mut m,
        b_exit,
        Op::Call {
            callee: iface_callee,
            this: Some(p_drv[3]),
            args: vec![],
            kind: CallKind::Dynamic,
        },
    );
    emit_void(&mut m, b_exit, Op::Return { value: None });

    let cg = CallGraph::build(&m);
    assert_eq!(
        cg.edge_at(call_dyn_fwd).unwrap().targets,
        CallTargets::Resolved(vec![dyn_base_ctor])
    );
    assert_eq!(
        cg.edge_at(call_static_fwd).unwrap().targets,
        CallTargets::Resolved(vec![sbase_ctor])
    );
    assert_eq!(
        cg.edge_at(call_iface).unwrap().targets,
        CallTargets::Resolved(vec![ssub_greet])
    );
}

#[test]
fn dynamic_define_class_extends_resolves_subtype_overrides_and_marks_incomplete() {
    let mut m = mk_module();
    let cid = ClassId::new(0);
    let s_run = intern(&mut m, "run");

    let add_cls_fn = |m: &mut Module, name: &str, kind: FunctionKind| {
        let sym = m.sym.intern(name);
        let fid = FuncId::new(m.functions.len() as u32);
        let mut fd = FunctionData::new(cid, sym, kind);
        fd.modifiers = Modifiers::PUBLIC.union(Modifiers::STATIC);
        m.functions.push(fd);
        m.classes[cid.index()].methods.push(fid);
        let b = add_block(m, fid);
        let p0 = add_param(m, fid, 0);
        let _ = add_param(m, fid, 1);
        let p_this = add_param(m, fid, 2);
        (fid, b, p0, p_this)
    };

    // `class Base { run() { ... }; dispatch() { return this.run(); } }`
    let (base_ctor, b_bc, _, _) = add_cls_fn(&mut m, "Base", FunctionKind::Constructor);
    emit_void(&mut m, b_bc, Op::Return { value: None });

    let (base_run, b_br, _, _) = add_cls_fn(&mut m, "Base_run", FunctionKind::Function);
    emit_void(&mut m, b_br, Op::Return { value: None });

    let (base_dispatch, b_bd, _, disp_this) =
        add_cls_fn(&mut m, "Base_dispatch", FunctionKind::Function);
    let callee_run = emit(
        &mut m,
        b_bd,
        Op::LoadProp {
            object: disp_this,
            name: s_run,
        },
    );
    let call_virtual = push_inst(
        &mut m,
        b_bd,
        Op::Call {
            callee: callee_run,
            this: Some(disp_this),
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );
    emit_void(&mut m, b_bd, Op::Return { value: None });

    // `class Sub extends Base { run() { ... } }`
    let (sub_ctor, b_sc, _, _) = add_cls_fn(&mut m, "Sub", FunctionKind::Constructor);
    emit_void(&mut m, b_sc, Op::Return { value: None });

    let (sub_run, b_sr, _, _) = add_cls_fn(&mut m, "Sub_run", FunctionKind::Function);
    emit_void(&mut m, b_sr, Op::Return { value: None });

    // `class UnresolvedSub extends dynamicBase() { constructor() { super(); } }`
    let (unres_ctor, b_uc, uc_p0, _) =
        add_cls_fn(&mut m, "UnresolvedSub", FunctionKind::Constructor);
    let call_unres_super = push_inst(
        &mut m,
        b_uc,
        Op::Call {
            callee: uc_p0,
            this: None,
            args: Vec::new(),
            kind: CallKind::Super,
        },
    );
    emit_void(&mut m, b_uc, Op::Return { value: None });

    let (_, b_main, _, _) = add_cls_fn(&mut m, "func_main_0", FunctionKind::Function);
    let s_disp = intern(&mut m, "dispatch");
    let c_s_run = m.consts.intern(Const::String(s_run));
    let c_s_disp = m.consts.intern(Const::String(s_disp));
    let c_br = m.consts.intern(Const::method_ref(base_run));
    let c_bd = m.consts.intern(Const::method_ref(base_dispatch));
    let c_sr = m.consts.intern(Const::method_ref(sub_run));
    let base_mem = m.consts.push_array(vec![c_s_run, c_br, c_s_disp, c_bd]);
    let sub_mem = m.consts.push_array(vec![c_s_run, c_sr]);
    let empty_mem = m.consts.push_array(Vec::new());

    let base_cls = emit(
        &mut m,
        b_main,
        Op::DefineClass(Box::new(erek_ir::DefineClassData {
            ctor: base_ctor,
            heritage: None,
            members: base_mem,
            member_attrs: Vec::new(),
            count: 0,
        })),
    );
    let _ = emit(
        &mut m,
        b_main,
        Op::DefineClass(Box::new(erek_ir::DefineClassData {
            ctor: sub_ctor,
            heritage: Some(base_cls),
            members: sub_mem,
            member_attrs: Vec::new(),
            count: 0,
        })),
    );

    let s_dyn = intern(&mut m, "getDynamicBase");
    let dyn_base = emit(
        &mut m,
        b_main,
        Op::TryGetGlobal {
            name: s_dyn,
            default: None,
        },
    );
    let _ = emit(
        &mut m,
        b_main,
        Op::DefineClass(Box::new(erek_ir::DefineClassData {
            ctor: unres_ctor,
            heritage: Some(dyn_base),
            members: empty_mem,
            member_attrs: Vec::new(),
            count: 0,
        })),
    );
    emit_void(&mut m, b_main, Op::Return { value: None });

    let cg = CallGraph::build(&m);
    let virt_edge = cg.edge_at(call_virtual).expect("virtual edge");
    let mut want = vec![base_run, sub_run];
    want.sort();
    assert_eq!(
        virt_edge.targets,
        CallTargets::Resolved(want),
        "dynamic DefineClass `extends` must include Sub.run override via sub_classes CHA"
    );
    assert!(
        !virt_edge.resolution_complete,
        "CHA virtual dispatch must mark resolution_complete == false"
    );

    let super_edge = cg.edge_at(call_unres_super).expect("unresolved super edge");
    assert_eq!(super_edge.targets, CallTargets::UnknownCallees);
    assert!(
        !super_edge.resolution_complete,
        "unresolved dynamic base expression must leave resolution_complete == false"
    );
}

#[expect(
    clippy::too_many_arguments,
    reason = "test fixture builder mirrors full static method metadata"
)]
fn add_static_arkts_test_method(
    m: &mut Module,
    class_id: ClassId,
    name: &str,
    kind: FunctionKind,
    modifiers: Modifiers,
    explicit_param_tys: Vec<erek_ir::Ty>,
    return_ty: Option<erek_ir::Ty>,
    has_body: bool,
) -> (FuncId, Vec<ValueId>, Option<erek_ir::BlockId>) {
    use erek_ir::frame::FrameAbi;
    use erek_ir::function::Value;
    use erek_ir::module::{Dialect, Signature};
    use erek_ir::ty::{StaticTy, Ty};

    let fid = FuncId::new(m.functions.len() as u32);
    let name_sym = m.sym.intern(name);
    let is_static = modifiers.contains(Modifiers::STATIC);
    let mut fd = FunctionData::with_dialect_and_modifiers(
        class_id,
        name_sym,
        kind,
        Dialect::StaticArkTS,
        modifiers,
    );
    fd.frame_abi = FrameAbi::for_static_arkts(is_static);

    let mut full_param_tys = Vec::with_capacity(usize::from(!is_static) + explicit_param_tys.len());
    if !is_static {
        full_param_tys.push(Ty::Static(StaticTy::Reference(class_id)));
    }
    full_param_tys.extend(explicit_param_tys);

    let mut param_vals = Vec::with_capacity(full_param_tys.len());
    for (idx, pty) in full_param_tys.iter().enumerate() {
        let vid = ValueId::new(m.values.len() as u32);
        m.values.push(Value {
            def: ValueDef::Param(idx as u16),
            ty: pty.clone(),
        });
        param_vals.push(vid);
    }
    fd.params = param_vals.clone();
    fd.sig = Some(Signature {
        return_ty,
        param_tys: full_param_tys,
    });
    m.functions.push(fd);
    m.classes[class_id.index()].methods.push(fid);

    let bb = has_body.then(|| add_block(m, fid));
    (fid, param_vals, bb)
}

#[test]
fn ets_call_by_name_and_call_virt_resolve_static_union_arms_and_completeness() {
    use erek_ir::function::{Inst, Value};
    use erek_ir::module::{
        ClassData, ClassRole, Dialect, SourceLang, StaticClassType, StaticNominalRole,
    };
    use erek_ir::ty::{DynPrim, StaticTy, Ty};

    let mut m = Module::with_dialect(Dialect::StaticArkTS);

    let push_static_cls = |m: &mut Module,
                           desc: &str,
                           name: &str,
                           modifiers: Modifiers,
                           role: ClassRole,
                           static_type: StaticClassType,
                           super_class: Option<ClassId>| {
        let cid = ClassId::new(m.classes.len() as u32);
        let d_sym = m.sym.intern(desc);
        let n_sym = m.sym.intern(name);
        let mut cls = ClassData::new(d_sym, n_sym);
        cls.modifiers = modifiers;
        cls.source_lang = SourceLang::ArkTS;
        cls.role = role;
        cls.static_type = static_type;
        cls.super_class = super_class;
        m.classes.push(cls);
        cid
    };

    let emit_static_val = |m: &mut Module, b: erek_ir::BlockId, op: Op, ty: Ty| -> InstId {
        let iid = InstId::new(m.insts.len() as u32);
        let vid = ValueId::new(m.values.len() as u32);
        m.insts.push(Inst {
            op,
            result: Some(vid),
            block: b,
            loc: None,
        });
        m.values.push(Value {
            def: ValueDef::Inst(iid),
            ty,
        });
        m.block_mut(b).expect("block").insts.push(iid);
        iid
    };

    let obj_cls = push_static_cls(
        &mut m,
        "Lstd/core/Object;",
        "std.core.Object",
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        ClassRole::Normal,
        StaticClassType::Nominal(StaticNominalRole::ObjectRoot),
        None,
    );
    let null_cls = push_static_cls(
        &mut m,
        "Lstd/core/Null;",
        "std.core.Null",
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        ClassRole::Normal,
        StaticClassType::Nominal(StaticNominalRole::NullType),
        None,
    );
    let animal_cls = push_static_cls(
        &mut m,
        "Lpkg/Animal;",
        "pkg.Animal",
        Modifiers::PUBLIC.union(Modifiers::ABSTRACT),
        ClassRole::Normal,
        StaticClassType::Nominal(StaticNominalRole::Regular),
        Some(obj_cls),
    );
    let (animal_speak, _, _) = add_static_arkts_test_method(
        &mut m,
        animal_cls,
        "speak",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::ABSTRACT),
        Vec::new(),
        Some(Ty::Static(StaticTy::I32)),
        false,
    );

    let cat_cls = push_static_cls(
        &mut m,
        "Lpkg/Cat;",
        "pkg.Cat",
        Modifiers::PUBLIC.union(Modifiers::FINAL),
        ClassRole::Normal,
        StaticClassType::Nominal(StaticNominalRole::Regular),
        Some(animal_cls),
    );
    let (cat_speak, _, b_cat) = add_static_arkts_test_method(
        &mut m,
        cat_cls,
        "speak",
        FunctionKind::Function,
        Modifiers::PUBLIC,
        Vec::new(),
        Some(Ty::Static(StaticTy::I32)),
        true,
    );
    let b_cat = b_cat.expect("cat body");
    let c1 = m.consts.push(Const::Int32(1));
    let v1 = ValueId::new(m.values.len() as u32);
    let i1 = push_inst(&mut m, b_cat, Op::LoadConst(c1));
    m.values.push(Value {
        def: ValueDef::Inst(i1),
        ty: Ty::Static(StaticTy::I32),
    });
    m.inst_mut(i1).expect("inst").result = Some(v1);
    emit_void(&mut m, b_cat, Op::Return { value: Some(v1) });

    let dog_cls = push_static_cls(
        &mut m,
        "Lpkg/Dog;",
        "pkg.Dog",
        Modifiers::PUBLIC.union(Modifiers::FINAL),
        ClassRole::Normal,
        StaticClassType::Nominal(StaticNominalRole::Regular),
        Some(animal_cls),
    );
    let (dog_speak, _, b_dog) = add_static_arkts_test_method(
        &mut m,
        dog_cls,
        "speak",
        FunctionKind::Function,
        Modifiers::PUBLIC,
        Vec::new(),
        Some(Ty::Static(StaticTy::I32)),
        true,
    );
    let b_dog = b_dog.expect("dog body");
    let c2 = m.consts.push(Const::Int32(2));
    let v2 = ValueId::new(m.values.len() as u32);
    let i2 = push_inst(&mut m, b_dog, Op::LoadConst(c2));
    m.values.push(Value {
        def: ValueDef::Inst(i2),
        ty: Ty::Static(StaticTy::I32),
    });
    m.inst_mut(i2).expect("inst").result = Some(v2);
    emit_void(&mut m, b_dog, Op::Return { value: Some(v2) });

    // Sibling `Animal` subclass NOT in `Cat | Dog` (must be excluded by union CHA).
    let wolf_cls = push_static_cls(
        &mut m,
        "Lpkg/Wolf;",
        "pkg.Wolf",
        Modifiers::PUBLIC.union(Modifiers::FINAL),
        ClassRole::Normal,
        StaticClassType::Nominal(StaticNominalRole::Regular),
        Some(animal_cls),
    );
    let (_wolf_speak, _, b_wolf) = add_static_arkts_test_method(
        &mut m,
        wolf_cls,
        "speak",
        FunctionKind::Function,
        Modifiers::PUBLIC,
        Vec::new(),
        Some(Ty::Static(StaticTy::I32)),
        true,
    );
    let b_wolf = b_wolf.expect("wolf body");
    let c3 = m.consts.push(Const::Int32(3));
    let v3 = ValueId::new(m.values.len() as u32);
    let i3 = push_inst(&mut m, b_wolf, Op::LoadConst(c3));
    m.values.push(Value {
        def: ValueDef::Inst(i3),
        ty: Ty::Static(StaticTy::I32),
    });
    m.inst_mut(i3).expect("inst").result = Some(v3);
    emit_void(&mut m, b_wolf, Op::Return { value: Some(v3) });

    // Non-FINAL `OpenBird` subclass (`resolution_complete == false`).
    let open_bird_cls = push_static_cls(
        &mut m,
        "Lpkg/OpenBird;",
        "pkg.OpenBird",
        Modifiers::PUBLIC,
        ClassRole::Normal,
        StaticClassType::Nominal(StaticNominalRole::Regular),
        Some(animal_cls),
    );
    let (open_bird_speak, _, b_bird) = add_static_arkts_test_method(
        &mut m,
        open_bird_cls,
        "speak",
        FunctionKind::Function,
        Modifiers::PUBLIC,
        Vec::new(),
        Some(Ty::Static(StaticTy::I32)),
        true,
    );
    let b_bird = b_bird.expect("bird body");
    let c4 = m.consts.push(Const::Int32(4));
    let v4 = ValueId::new(m.values.len() as u32);
    let i4 = push_inst(&mut m, b_bird, Op::LoadConst(c4));
    m.values.push(Value {
        def: ValueDef::Inst(i4),
        ty: Ty::Static(StaticTy::I32),
    });
    m.inst_mut(i4).expect("inst").result = Some(v4);
    emit_void(&mut m, b_bird, Op::Return { value: Some(v4) });

    // FINAL `SilentFish` lacking `speak` (`resolution_complete == false` when paired with `Cat`).
    let silent_fish_cls = push_static_cls(
        &mut m,
        "Lpkg/SilentFish;",
        "pkg.SilentFish",
        Modifiers::PUBLIC.union(Modifiers::FINAL),
        ClassRole::Normal,
        StaticClassType::Nominal(StaticNominalRole::Regular),
        Some(obj_cls),
    );

    let u_cat_dog = push_static_cls(
        &mut m,
        "{ULpkg/Cat;Lpkg/Dog;}",
        "{ULpkg/Cat;Lpkg/Dog;}",
        Modifiers::EXTERNAL,
        ClassRole::Normal,
        StaticClassType::Union {
            members: Box::new([
                Ty::Static(StaticTy::Reference(cat_cls)),
                Ty::Static(StaticTy::Reference(dog_cls)),
            ]),
        },
        None,
    );
    let u_cat_dog_ext_null = push_static_cls(
        &mut m,
        "{ULpkg/Cat;Lpkg/Dog;Lstd/core/Null;}",
        "{ULpkg/Cat;Lpkg/Dog;Lstd/core/Null;}",
        Modifiers::EXTERNAL,
        ClassRole::Normal,
        StaticClassType::Union {
            members: Box::new([
                Ty::Static(StaticTy::Reference(cat_cls)),
                Ty::Static(StaticTy::Reference(dog_cls)),
                Ty::Static(StaticTy::Reference(null_cls)),
            ]),
        },
        None,
    );
    let u_cat_open_bird = push_static_cls(
        &mut m,
        "{ULpkg/Cat;Lpkg/OpenBird;}",
        "{ULpkg/Cat;Lpkg/OpenBird;}",
        Modifiers::EXTERNAL,
        ClassRole::Normal,
        StaticClassType::Union {
            members: Box::new([
                Ty::Static(StaticTy::Reference(cat_cls)),
                Ty::Static(StaticTy::Reference(open_bird_cls)),
            ]),
        },
        None,
    );
    let u_cat_dog_any = push_static_cls(
        &mut m,
        "{ULpkg/Cat;Lpkg/Dog;A}",
        "{ULpkg/Cat;Lpkg/Dog;A}",
        Modifiers::EXTERNAL,
        ClassRole::Normal,
        StaticClassType::Union {
            members: Box::new([
                Ty::Static(StaticTy::Reference(cat_cls)),
                Ty::Static(StaticTy::Reference(dog_cls)),
                Ty::Any,
            ]),
        },
        None,
    );
    let u_cat_silent_fish = push_static_cls(
        &mut m,
        "{ULpkg/Cat;Lpkg/SilentFish;}",
        "{ULpkg/Cat;Lpkg/SilentFish;}",
        Modifiers::EXTERNAL,
        ClassRole::Normal,
        StaticClassType::Union {
            members: Box::new([
                Ty::Static(StaticTy::Reference(cat_cls)),
                Ty::Static(StaticTy::Reference(silent_fish_cls)),
            ]),
        },
        None,
    );

    let ets_global = push_static_cls(
        &mut m,
        "LETSGLOBAL;",
        "ETSGLOBAL",
        Modifiers::PUBLIC,
        ClassRole::Global,
        StaticClassType::Nominal(StaticNominalRole::Regular),
        Some(obj_cls),
    );
    let direct_ty_union_closed = Ty::union([
        Ty::Static(StaticTy::Reference(cat_cls)),
        Ty::Static(StaticTy::Reference(dog_cls)),
        Ty::DynPrim(DynPrim::Undefined),
    ]);
    let direct_ty_union_with_any = Ty::Union(Box::new([
        Ty::Static(StaticTy::Reference(cat_cls)),
        Ty::Static(StaticTy::Reference(dog_cls)),
        Ty::Any,
    ]));

    let (_driver_fn, p_drv, b_drv) = add_static_arkts_test_method(
        &mut m,
        ets_global,
        "driveUnions",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::STATIC),
        vec![
            Ty::Static(StaticTy::Reference(u_cat_dog)),
            Ty::Static(StaticTy::Reference(u_cat_open_bird)),
            Ty::Static(StaticTy::Reference(u_cat_dog_any)),
            Ty::Static(StaticTy::Reference(u_cat_silent_fish)),
            direct_ty_union_closed,
            direct_ty_union_with_any,
            Ty::Static(StaticTy::Reference(u_cat_dog_ext_null)),
        ],
        Some(Ty::Static(StaticTy::Void)),
        true,
    );
    let b_drv = b_drv.expect("driver body");
    let speak_sym = m.sym.intern("speak");

    let call_ets_closed = emit_static_val(
        &mut m,
        b_drv,
        Op::EtsCallByName {
            receiver: p_drv[0],
            method: speak_sym,
            args: Box::new([]),
        },
        Ty::Static(StaticTy::I32),
    );
    let call_ets_non_final = emit_static_val(
        &mut m,
        b_drv,
        Op::EtsCallByName {
            receiver: p_drv[1],
            method: speak_sym,
            args: Box::new([]),
        },
        Ty::Static(StaticTy::I32),
    );
    let call_ets_with_any = emit_static_val(
        &mut m,
        b_drv,
        Op::EtsCallByName {
            receiver: p_drv[2],
            method: speak_sym,
            args: Box::new([]),
        },
        Ty::Static(StaticTy::I32),
    );
    let call_ets_missing_arm = emit_static_val(
        &mut m,
        b_drv,
        Op::EtsCallByName {
            receiver: p_drv[3],
            method: speak_sym,
            args: Box::new([]),
        },
        Ty::Static(StaticTy::I32),
    );
    let call_ets_direct_ty_closed = emit_static_val(
        &mut m,
        b_drv,
        Op::EtsCallByName {
            receiver: p_drv[4],
            method: speak_sym,
            args: Box::new([]),
        },
        Ty::Static(StaticTy::I32),
    );
    let call_ets_direct_ty_any = emit_static_val(
        &mut m,
        b_drv,
        Op::EtsCallByName {
            receiver: p_drv[5],
            method: speak_sym,
            args: Box::new([]),
        },
        Ty::Static(StaticTy::I32),
    );
    let call_ets_ext_null = emit_static_val(
        &mut m,
        b_drv,
        Op::EtsCallByName {
            receiver: p_drv[6],
            method: speak_sym,
            args: Box::new([]),
        },
        Ty::Static(StaticTy::I32),
    );
    let call_virt_closed = emit_static_val(
        &mut m,
        b_drv,
        Op::CallVirt {
            callee: animal_speak,
            receiver: p_drv[0],
            args: Box::new([]),
        },
        Ty::Static(StaticTy::I32),
    );
    let call_virt_non_final = emit_static_val(
        &mut m,
        b_drv,
        Op::CallVirt {
            callee: animal_speak,
            receiver: p_drv[1],
            args: Box::new([]),
        },
        Ty::Static(StaticTy::I32),
    );
    emit_void(&mut m, b_drv, Op::Return { value: None });

    let verify = erek_ir::verify_module(&m);
    assert!(verify.is_ok(), "valid StaticArkTS IR: {:?}", verify.errors);

    let cg = CallGraph::build(&m);
    let cat_dog = vec![cat_speak, dog_speak];
    let cat_bird = vec![cat_speak, open_bird_speak];

    let e_closed = cg.edge_at(call_ets_closed).expect("closed union edge");
    assert_eq!(e_closed.edge_kind, CallEdgeKind::ResolvedValueFlow);
    assert_eq!(e_closed.targets, CallTargets::Resolved(cat_dog.clone()));
    assert!(
        e_closed.resolution_complete,
        "Cat | Dog with FINAL Cat and Dog must resolve completely"
    );

    let e_ext_null = cg
        .edge_at(call_ets_ext_null)
        .expect("external Null arm edge");
    assert_eq!(e_ext_null.targets, CallTargets::Resolved(cat_dog.clone()));
    assert!(
        !e_ext_null.resolution_complete,
        "EXTERNAL std.core.Null arm must keep resolution_complete == false"
    );

    let e_non_final = cg
        .edge_at(call_ets_non_final)
        .expect("non-final union edge");
    assert_eq!(e_non_final.targets, CallTargets::Resolved(cat_bird.clone()));
    assert!(
        !e_non_final.resolution_complete,
        "non-FINAL union arm OpenBird must keep resolution_complete == false"
    );

    let e_any = cg.edge_at(call_ets_with_any).expect("Cat | Dog | Any edge");
    assert_eq!(e_any.targets, CallTargets::Resolved(cat_dog.clone()));
    assert!(
        !e_any.resolution_complete,
        "Ty::Any union arm must keep resolution_complete == false"
    );

    let e_missing = cg
        .edge_at(call_ets_missing_arm)
        .expect("Cat | SilentFish edge");
    assert_eq!(e_missing.targets, CallTargets::Resolved(vec![cat_speak]));
    assert!(
        !e_missing.resolution_complete,
        "union arm lacking resolved internal method must keep resolution_complete == false"
    );

    let e_direct_closed = cg
        .edge_at(call_ets_direct_ty_closed)
        .expect("direct Ty::Union closed edge");
    assert_eq!(
        e_direct_closed.targets,
        CallTargets::Resolved(cat_dog.clone())
    );
    assert!(
        e_direct_closed.resolution_complete,
        "direct Ty::Union(Cat | Dog | Undefined) must match StaticClassType::Union"
    );

    let e_direct_any = cg
        .edge_at(call_ets_direct_ty_any)
        .expect("direct Ty::Union Any edge");
    assert_eq!(e_direct_any.targets, CallTargets::Resolved(cat_dog.clone()));
    assert!(!e_direct_any.resolution_complete);

    let e_virt_closed = cg
        .edge_at(call_virt_closed)
        .expect("CallVirt closed union edge");
    assert_eq!(e_virt_closed.targets, CallTargets::Resolved(cat_dog));
    assert!(
        e_virt_closed.resolution_complete,
        "CallVirt narrowed to FINAL union arms must exclude sibling Wolf and mark complete"
    );

    let e_virt_open = cg
        .edge_at(call_virt_non_final)
        .expect("CallVirt non-final union edge");
    assert_eq!(e_virt_open.targets, CallTargets::Resolved(cat_bird));
    assert!(!e_virt_open.resolution_complete);
}

#[test]
fn std_core_null_is_dispatchable_final_nominal_class_for_union_and_ets_null_value() {
    use erek_ir::function::{Inst, Value};
    use erek_ir::module::{
        ClassData, ClassRole, Dialect, SourceLang, StaticClassType, StaticNominalRole,
    };
    use erek_ir::op::PhiInput;
    use erek_ir::ty::{StaticTy, Ty};

    let build_string_null_case = |null_is_internal: bool| {
        let mut m = Module::with_dialect(Dialect::StaticArkTS);
        let push_cls = |m: &mut Module,
                        desc: &str,
                        modifiers: Modifiers,
                        role: ClassRole,
                        static_type: StaticClassType,
                        super_class: Option<ClassId>| {
            let cid = ClassId::new(m.classes.len() as u32);
            let sym = m.sym.intern(desc);
            let mut cls = ClassData::new(sym, sym);
            cls.modifiers = modifiers;
            cls.source_lang = SourceLang::ArkTS;
            cls.role = role;
            cls.static_type = static_type;
            cls.super_class = super_class;
            m.classes.push(cls);
            cid
        };

        let obj_cls = push_cls(
            &mut m,
            "Lstd/core/Object;",
            Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
            ClassRole::Normal,
            StaticClassType::Nominal(StaticNominalRole::ObjectRoot),
            None,
        );
        let (obj_to_string, _, _) = add_static_arkts_test_method(
            &mut m,
            obj_cls,
            "toString",
            FunctionKind::Function,
            Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
            Vec::new(),
            Some(Ty::Static(StaticTy::I32)),
            false,
        );

        let null_mods = if null_is_internal {
            Modifiers::PUBLIC.union(Modifiers::FINAL)
        } else {
            Modifiers::PUBLIC
                .union(Modifiers::FINAL)
                .union(Modifiers::EXTERNAL)
        };
        // Omit explicit `super_class` (`None`) so implicit `std.core.Object` inheritance is exercised!
        let null_cls = push_cls(
            &mut m,
            "Lstd/core/Null;",
            null_mods,
            ClassRole::Normal,
            StaticClassType::Nominal(StaticNominalRole::NullType),
            None,
        );
        let null_to_string = if null_is_internal {
            let (fid, _, b_null) = add_static_arkts_test_method(
                &mut m,
                null_cls,
                "toString",
                FunctionKind::Function,
                Modifiers::PUBLIC,
                Vec::new(),
                Some(Ty::Static(StaticTy::I32)),
                true,
            );
            let b_null = b_null.expect("null toString body");
            let c0 = m.consts.push(Const::Int32(0));
            let v0 = ValueId::new(m.values.len() as u32);
            let i0 = push_inst(&mut m, b_null, Op::LoadConst(c0));
            m.values.push(Value {
                def: ValueDef::Inst(i0),
                ty: Ty::Static(StaticTy::I32),
            });
            m.inst_mut(i0).expect("inst").result = Some(v0);
            emit_void(&mut m, b_null, Op::Return { value: Some(v0) });
            Some(fid)
        } else {
            None
        };

        let str_cls = push_cls(
            &mut m,
            "Lstd/core/String;",
            Modifiers::PUBLIC.union(Modifiers::FINAL),
            ClassRole::Normal,
            StaticClassType::Nominal(StaticNominalRole::StringType),
            Some(obj_cls),
        );
        let (str_to_string, _, b_str) = add_static_arkts_test_method(
            &mut m,
            str_cls,
            "toString",
            FunctionKind::Function,
            Modifiers::PUBLIC,
            Vec::new(),
            Some(Ty::Static(StaticTy::I32)),
            true,
        );
        let b_str = b_str.expect("string toString body");
        let c1 = m.consts.push(Const::Int32(1));
        let v1 = ValueId::new(m.values.len() as u32);
        let i1 = push_inst(&mut m, b_str, Op::LoadConst(c1));
        m.values.push(Value {
            def: ValueDef::Inst(i1),
            ty: Ty::Static(StaticTy::I32),
        });
        m.inst_mut(i1).expect("inst").result = Some(v1);
        emit_void(&mut m, b_str, Op::Return { value: Some(v1) });

        let u_str_null = push_cls(
            &mut m,
            "{ULstd/core/String;Lstd/core/Null;}",
            Modifiers::EXTERNAL,
            ClassRole::Normal,
            StaticClassType::Union {
                members: Box::new([
                    Ty::Static(StaticTy::Reference(str_cls)),
                    Ty::Static(StaticTy::Reference(null_cls)),
                ]),
            },
            None,
        );

        let ets_global = push_cls(
            &mut m,
            "LETSGLOBAL;",
            Modifiers::PUBLIC,
            ClassRole::Global,
            StaticClassType::Nominal(StaticNominalRole::Regular),
            Some(obj_cls),
        );
        let (drv_fn, p_drv, b_entry) = add_static_arkts_test_method(
            &mut m,
            ets_global,
            "driveNullUnion",
            FunctionKind::Function,
            Modifiers::PUBLIC.union(Modifiers::STATIC),
            vec![
                Ty::Static(StaticTy::Reference(u_str_null)),
                Ty::Static(StaticTy::U1),
            ],
            Some(Ty::Static(StaticTy::Void)),
            true,
        );
        let b_entry = b_entry.expect("entry");
        let b_then = add_block(&mut m, drv_fn);
        let b_else = add_block(&mut m, drv_fn);
        let b_join = add_block(&mut m, drv_fn);
        let to_string_sym = m.sym.intern("toString");

        let emit_val = |m: &mut Module, b: erek_ir::BlockId, op: Op, ty: Ty| -> (InstId, ValueId) {
            let iid = InstId::new(m.insts.len() as u32);
            let vid = ValueId::new(m.values.len() as u32);
            m.insts.push(Inst {
                op,
                result: Some(vid),
                block: b,
                loc: None,
            });
            m.values.push(Value {
                def: ValueDef::Inst(iid),
                ty,
            });
            m.block_mut(b).expect("block").insts.push(iid);
            (iid, vid)
        };

        let (call_ets_param, _) = emit_val(
            &mut m,
            b_entry,
            Op::EtsCallByName {
                receiver: p_drv[0],
                method: to_string_sym,
                args: Box::new([]),
            },
            Ty::Static(StaticTy::I32),
        );
        let (call_virt_param, _) = emit_val(
            &mut m,
            b_entry,
            Op::CallVirt {
                callee: obj_to_string,
                receiver: p_drv[0],
                args: Box::new([]),
            },
            Ty::Static(StaticTy::I32),
        );
        emit_void(
            &mut m,
            b_entry,
            Op::CondBranch {
                cond: p_drv[1],
                true_dest: b_then,
                false_dest: b_else,
            },
        );
        link(&mut m, b_entry, b_then);
        link(&mut m, b_entry, b_else);

        let (_, v_str) = emit_val(
            &mut m,
            b_then,
            Op::NewObject { class: str_cls },
            Ty::Static(StaticTy::Reference(str_cls)),
        );
        emit_void(&mut m, b_then, Op::Branch { dest: b_join });
        link(&mut m, b_then, b_join);

        let (_, v_null) = emit_val(&mut m, b_else, Op::EtsNullValue, Ty::Any);
        emit_void(&mut m, b_else, Op::Branch { dest: b_join });
        link(&mut m, b_else, b_join);

        let (_, v_phi) = emit_val(
            &mut m,
            b_join,
            Op::Phi {
                entries: vec![
                    PhiInput::normal(b_then, v_str),
                    PhiInput::normal(b_else, v_null),
                ],
            },
            Ty::Static(StaticTy::Reference(u_str_null)),
        );
        let (call_ets_phi, _) = emit_val(
            &mut m,
            b_join,
            Op::EtsCallByName {
                receiver: v_phi,
                method: to_string_sym,
                args: Box::new([]),
            },
            Ty::Static(StaticTy::I32),
        );
        emit_void(&mut m, b_join, Op::Return { value: None });

        let verify = erek_ir::verify_module(&m);
        assert!(verify.is_ok(), "valid IR: {:?}", verify.errors);

        (
            CallGraph::build(&m),
            call_ets_param,
            call_virt_param,
            call_ets_phi,
            null_to_string,
            str_to_string,
        )
    };

    // Case (a): internal `final std.core.Null` defining `toString` + internal `final std.core.String`.
    let (cg_int, ets_p_int, virt_p_int, ets_phi_int, null_ts_opt, str_ts_int) =
        build_string_null_case(true);
    let null_ts = null_ts_opt.expect("internal Null::toString");
    let mut both = vec![null_ts, str_ts_int];
    both.sort();
    for iid in [ets_p_int, virt_p_int, ets_phi_int] {
        let edge = cg_int.edge_at(iid).expect("internal Null edge");
        assert_eq!(edge.targets, CallTargets::Resolved(both.clone()));
        assert!(
            edge.resolution_complete,
            "internal final String | Null must resolve [Null::toString, String::toString] completely"
        );
    }

    // Case (b): external bodyless `std.core.Null` + internal `final std.core.String`.
    let (cg_ext, ets_p_ext, virt_p_ext, ets_phi_ext, _, str_ts_ext) = build_string_null_case(false);
    for iid in [ets_p_ext, virt_p_ext, ets_phi_ext] {
        let edge = cg_ext.edge_at(iid).expect("external Null edge");
        assert_eq!(edge.targets, CallTargets::Resolved(vec![str_ts_ext]));
        assert!(
            !edge.resolution_complete,
            "external bodyless std.core.Null must keep resolution_complete == false"
        );
    }
}

#[test]
fn deep_256_overlapping_inheritance_chain_union_cha_resolves_in_single_traversal() {
    use erek_ir::function::{Inst, Value};
    use erek_ir::module::{
        ClassData, ClassRole, Dialect, SourceLang, StaticClassType, StaticNominalRole,
    };
    use erek_ir::ty::{StaticTy, Ty};

    const CHAIN_MAX: usize = 256;
    let handle = std::thread::Builder::new()
        .stack_size(256 * 1024)
        .spawn(|| {
            let mut m = Module::with_dialect(Dialect::StaticArkTS);
            let obj_sym = m.sym.intern("Lstd/core/Object;");
            let mut obj_cls_data = ClassData::new(obj_sym, obj_sym);
            obj_cls_data.modifiers = Modifiers::PUBLIC.union(Modifiers::EXTERNAL);
            obj_cls_data.source_lang = SourceLang::ArkTS;
            obj_cls_data.static_type = StaticClassType::Nominal(StaticNominalRole::ObjectRoot);
            let obj_cls = ClassId::new(0);
            m.classes.push(obj_cls_data);

            let mut chain_cids = Vec::with_capacity(CHAIN_MAX + 1);
            let mut expected_targets = Vec::new();
            let mut c0_method = None;

            for i in 0..=CHAIN_MAX {
                let cid = ClassId::new(m.classes.len() as u32);
                let desc = format!("Lpkg/C{i};");
                let sym = m.sym.intern(&desc);
                let mut cls = ClassData::new(sym, sym);
                cls.modifiers = if i == CHAIN_MAX {
                    Modifiers::PUBLIC.union(Modifiers::FINAL)
                } else {
                    Modifiers::PUBLIC
                };
                cls.source_lang = SourceLang::ArkTS;
                cls.super_class = Some(if i == 0 { obj_cls } else { chain_cids[i - 1] });
                m.classes.push(cls);
                chain_cids.push(cid);

                if i % 64 == 0 {
                    let (mfid, _, bb) = add_static_arkts_test_method(
                        &mut m,
                        cid,
                        "m",
                        FunctionKind::Function,
                        Modifiers::PUBLIC,
                        Vec::new(),
                        Some(Ty::Static(StaticTy::I32)),
                        true,
                    );
                    let bb = bb.expect("body");
                    let c_val = m.consts.push(Const::Int32(i as u32));
                    let vid = ValueId::new(m.values.len() as u32);
                    let iid = push_inst(&mut m, bb, Op::LoadConst(c_val));
                    m.values.push(Value {
                        def: ValueDef::Inst(iid),
                        ty: Ty::Static(StaticTy::I32),
                    });
                    m.inst_mut(iid).expect("inst").result = Some(vid);
                    emit_void(&mut m, bb, Op::Return { value: Some(vid) });
                    if i == 0 {
                        c0_method = Some(mfid);
                    }
                    expected_targets.push(mfid);
                }
            }

            let union_cid = ClassId::new(m.classes.len() as u32);
            let u_sym = m.sym.intern("{ULpkg/C0_to_C256;}");
            let mut u_cls = ClassData::new(u_sym, u_sym);
            u_cls.modifiers = Modifiers::EXTERNAL;
            u_cls.source_lang = SourceLang::ArkTS;
            u_cls.static_type = StaticClassType::Union {
                members: chain_cids
                    .iter()
                    .map(|&cid| Ty::Static(StaticTy::Reference(cid)))
                    .collect(),
            };
            m.classes.push(u_cls);

            let g_cid = ClassId::new(m.classes.len() as u32);
            let g_sym = m.sym.intern("LETSGLOBAL;");
            let mut g_cls = ClassData::new(g_sym, g_sym);
            g_cls.modifiers = Modifiers::PUBLIC;
            g_cls.source_lang = SourceLang::ArkTS;
            g_cls.role = ClassRole::Global;
            g_cls.super_class = Some(obj_cls);
            m.classes.push(g_cls);

            let (_drv, p_drv, b_drv) = add_static_arkts_test_method(
                &mut m,
                g_cid,
                "driveChain",
                FunctionKind::Function,
                Modifiers::PUBLIC.union(Modifiers::STATIC),
                vec![Ty::Static(StaticTy::Reference(union_cid))],
                Some(Ty::Static(StaticTy::Void)),
                true,
            );
            let b_drv = b_drv.expect("body");
            let m_sym = m.sym.intern("m");

            let emit_call = |m: &mut Module, op: Op| {
                let iid = InstId::new(m.insts.len() as u32);
                let vid = ValueId::new(m.values.len() as u32);
                m.insts.push(Inst {
                    op,
                    result: Some(vid),
                    block: b_drv,
                    loc: None,
                });
                m.values.push(Value {
                    def: ValueDef::Inst(iid),
                    ty: Ty::Static(StaticTy::I32),
                });
                m.block_mut(b_drv).expect("block").insts.push(iid);
                iid
            };

            let call_ets = emit_call(
                &mut m,
                Op::EtsCallByName {
                    receiver: p_drv[0],
                    method: m_sym,
                    args: Box::new([]),
                },
            );
            let call_virt = emit_call(
                &mut m,
                Op::CallVirt {
                    callee: c0_method.expect("C0::m"),
                    receiver: p_drv[0],
                    args: Box::new([]),
                },
            );
            emit_void(&mut m, b_drv, Op::Return { value: None });

            let verify = erek_ir::verify_module(&m);
            assert!(verify.is_ok(), "valid IR: {:?}", verify.errors);

            let cg = CallGraph::build(&m);
            for iid in [call_ets, call_virt] {
                let edge = cg.edge_at(iid).expect("chain union edge");
                assert_eq!(
                    edge.targets,
                    CallTargets::Resolved(expected_targets.clone())
                );
                assert!(!edge.resolution_complete);
            }
        })
        .expect("spawn 256k thread");
    handle.join().expect("256 KiB stack must not overflow");
}

#[test]
fn call_virt_on_final_decl_owner_with_narrowed_union_receiver_and_diamond_union_dag_resolve() {
    use erek_ir::function::{Inst, Value};
    use erek_ir::module::{
        ClassData, ClassRole, Dialect, SourceLang, StaticClassType, StaticNominalRole,
    };
    use erek_ir::ty::{StaticTy, Ty};

    let mut m = Module::with_dialect(Dialect::StaticArkTS);
    let push_cls = |m: &mut Module,
                    desc: &str,
                    modifiers: Modifiers,
                    role: ClassRole,
                    static_type: StaticClassType,
                    super_class: Option<ClassId>| {
        let cid = ClassId::new(m.classes.len() as u32);
        let sym = m.sym.intern(desc);
        let mut cls = ClassData::new(sym, sym);
        cls.modifiers = modifiers;
        cls.source_lang = SourceLang::ArkTS;
        cls.role = role;
        cls.static_type = static_type;
        cls.super_class = super_class;
        m.classes.push(cls);
        cid
    };

    let obj_cls = push_cls(
        &mut m,
        "Lstd/core/Object;",
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        ClassRole::Normal,
        StaticClassType::Nominal(StaticNominalRole::ObjectRoot),
        None,
    );
    let null_cls = push_cls(
        &mut m,
        "Lstd/core/Null;",
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        ClassRole::Normal,
        StaticClassType::Nominal(StaticNominalRole::NullType),
        None,
    );

    let mut add_final_speaker = |desc: &str| {
        let cid = push_cls(
            &mut m,
            desc,
            Modifiers::PUBLIC.union(Modifiers::FINAL),
            ClassRole::Normal,
            StaticClassType::Nominal(StaticNominalRole::Regular),
            Some(obj_cls),
        );
        let (fid, _, bb) = add_static_arkts_test_method(
            &mut m,
            cid,
            "speak",
            FunctionKind::Function,
            Modifiers::PUBLIC,
            Vec::new(),
            Some(Ty::Static(StaticTy::Void)),
            true,
        );
        emit_void(&mut m, bb.expect("body"), Op::Return { value: None });
        (cid, fid)
    };

    let (cat_cls, cat_speak) = add_final_speaker("Lpkg/Cat;");
    let (dog_cls, dog_speak) = add_final_speaker("Lpkg/Dog;");
    let (bird_cls, bird_speak) = add_final_speaker("Lpkg/Bird;");
    let (fish_cls, fish_speak) = add_final_speaker("Lpkg/Fish;");

    // `Cat | Null` union receiver passed directly to `CallVirt(Cat::speak)` (`#146`).
    let u_cat_null = push_cls(
        &mut m,
        "{ULpkg/Cat;Lstd/core/Null;}",
        Modifiers::EXTERNAL,
        ClassRole::Normal,
        StaticClassType::Union {
            members: Box::new([
                Ty::Static(StaticTy::Reference(cat_cls)),
                Ty::Static(StaticTy::Reference(null_cls)),
            ]),
        },
        None,
    );

    // Diamond union DAG `U = Cat | Dog`, `V = U | Bird`, `W = U | Fish`, `Root = V | W` (`#146`).
    let u_shared = push_cls(
        &mut m,
        "{ULpkg/Cat;Lpkg/Dog;}",
        Modifiers::EXTERNAL,
        ClassRole::Normal,
        StaticClassType::Union {
            members: Box::new([
                Ty::Static(StaticTy::Reference(cat_cls)),
                Ty::Static(StaticTy::Reference(dog_cls)),
            ]),
        },
        None,
    );
    let v_left = push_cls(
        &mut m,
        "{UDiamondV}",
        Modifiers::EXTERNAL,
        ClassRole::Normal,
        StaticClassType::Union {
            members: Box::new([
                Ty::Static(StaticTy::Reference(u_shared)),
                Ty::Static(StaticTy::Reference(bird_cls)),
            ]),
        },
        None,
    );
    let w_right = push_cls(
        &mut m,
        "{UDiamondW}",
        Modifiers::EXTERNAL,
        ClassRole::Normal,
        StaticClassType::Union {
            members: Box::new([
                Ty::Static(StaticTy::Reference(u_shared)),
                Ty::Static(StaticTy::Reference(fish_cls)),
            ]),
        },
        None,
    );
    let root_diamond = push_cls(
        &mut m,
        "{UDiamondRoot}",
        Modifiers::EXTERNAL,
        ClassRole::Normal,
        StaticClassType::Union {
            members: Box::new([
                Ty::Static(StaticTy::Reference(v_left)),
                Ty::Static(StaticTy::Reference(w_right)),
            ]),
        },
        None,
    );

    let ets_global = push_cls(
        &mut m,
        "LETSGLOBAL;",
        Modifiers::PUBLIC,
        ClassRole::Global,
        StaticClassType::Nominal(StaticNominalRole::Regular),
        Some(obj_cls),
    );
    let (_drv, p_drv, b_drv) = add_static_arkts_test_method(
        &mut m,
        ets_global,
        "driveFinalOwnerAndDiamondUnion",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::STATIC),
        vec![
            Ty::Static(StaticTy::Reference(u_cat_null)),
            Ty::Static(StaticTy::Reference(root_diamond)),
        ],
        Some(Ty::Static(StaticTy::Void)),
        true,
    );
    let b_drv = b_drv.expect("body");
    let speak_sym = m.sym.intern("speak");

    let emit_void_ty_call = |m: &mut Module, op: Op| {
        let iid = InstId::new(m.insts.len() as u32);
        let vid = ValueId::new(m.values.len() as u32);
        m.insts.push(Inst {
            op,
            result: Some(vid),
            block: b_drv,
            loc: None,
        });
        m.values.push(Value {
            def: ValueDef::Inst(iid),
            ty: Ty::Static(StaticTy::Void),
        });
        m.block_mut(b_drv).expect("block").insts.push(iid);
        iid
    };

    let call_final_owner = emit_void_ty_call(
        &mut m,
        Op::CallVirt {
            callee: cat_speak,
            receiver: p_drv[0],
            args: Box::new([]),
        },
    );
    let call_diamond = emit_void_ty_call(
        &mut m,
        Op::EtsCallByName {
            receiver: p_drv[1],
            method: speak_sym,
            args: Box::new([]),
        },
    );
    emit_void(&mut m, b_drv, Op::Return { value: None });

    let verify = erek_ir::verify_module(&m);
    assert!(verify.is_ok(), "valid IR: {:?}", verify.errors);

    let cg = CallGraph::build(&m);

    let e_final_owner = cg
        .edge_at(call_final_owner)
        .expect("final-owner union edge");
    assert_eq!(
        e_final_owner.targets,
        CallTargets::Resolved(vec![cat_speak])
    );
    assert!(
        e_final_owner.resolution_complete,
        "FINAL declaring owner Cat must resolve CallVirt(Cat::speak) directly on Cat | Null receiver"
    );

    let e_diamond = cg.edge_at(call_diamond).expect("diamond union DAG edge");
    assert_eq!(
        e_diamond.targets,
        CallTargets::Resolved(vec![cat_speak, dog_speak, bird_speak, fish_speak])
    );
    assert!(
        e_diamond.resolution_complete,
        "shared union DAG node must not poison completeness as a false cycle"
    );
}

#[test]
fn check_cast_to_static_union_preserves_concrete_class_across_closed_and_open_provenance() {
    use erek_ir::function::{Inst, Value};
    use erek_ir::module::{
        ClassData, ClassRole, Dialect, SourceLang, StaticClassType, StaticNominalRole,
    };
    use erek_ir::op::PhiInput;
    use erek_ir::ty::{StaticTy, Ty};

    let mut m = Module::with_dialect(Dialect::StaticArkTS);
    let push_cls = |m: &mut Module,
                    desc: &str,
                    modifiers: Modifiers,
                    role: ClassRole,
                    static_type: StaticClassType,
                    super_class: Option<ClassId>| {
        let cid = ClassId::new(m.classes.len() as u32);
        let sym = m.sym.intern(desc);
        let mut cls = ClassData::new(sym, sym);
        cls.modifiers = modifiers;
        cls.source_lang = SourceLang::ArkTS;
        cls.role = role;
        cls.static_type = static_type;
        cls.super_class = super_class;
        m.classes.push(cls);
        cid
    };

    let obj_cls = push_cls(
        &mut m,
        "Lstd/core/Object;",
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        ClassRole::Normal,
        StaticClassType::Nominal(StaticNominalRole::ObjectRoot),
        None,
    );
    let cat_cls = push_cls(
        &mut m,
        "Lpkg/Cat;",
        Modifiers::PUBLIC.union(Modifiers::FINAL),
        ClassRole::Normal,
        StaticClassType::Nominal(StaticNominalRole::Regular),
        Some(obj_cls),
    );
    let (cat_speak, _, b_cat) = add_static_arkts_test_method(
        &mut m,
        cat_cls,
        "speak",
        FunctionKind::Function,
        Modifiers::PUBLIC,
        Vec::new(),
        Some(Ty::Static(StaticTy::Void)),
        true,
    );
    emit_void(&mut m, b_cat.expect("body"), Op::Return { value: None });

    let dog_cls = push_cls(
        &mut m,
        "Lpkg/Dog;",
        Modifiers::PUBLIC,
        ClassRole::Normal,
        StaticClassType::Nominal(StaticNominalRole::Regular),
        Some(obj_cls),
    );
    let (dog_speak, _, b_dog) = add_static_arkts_test_method(
        &mut m,
        dog_cls,
        "speak",
        FunctionKind::Function,
        Modifiers::PUBLIC,
        Vec::new(),
        Some(Ty::Static(StaticTy::Void)),
        true,
    );
    emit_void(&mut m, b_dog.expect("body"), Op::Return { value: None });

    let wolf_cls = push_cls(
        &mut m,
        "Lpkg/Wolf;",
        Modifiers::PUBLIC.union(Modifiers::FINAL),
        ClassRole::Normal,
        StaticClassType::Nominal(StaticNominalRole::Regular),
        Some(obj_cls),
    );
    let (wolf_speak, _, b_wolf) = add_static_arkts_test_method(
        &mut m,
        wolf_cls,
        "speak",
        FunctionKind::Function,
        Modifiers::PUBLIC,
        Vec::new(),
        Some(Ty::Static(StaticTy::Void)),
        true,
    );
    emit_void(&mut m, b_wolf.expect("body"), Op::Return { value: None });

    let u_cat_dog = push_cls(
        &mut m,
        "{ULpkg/Cat;Lpkg/Dog;}",
        Modifiers::EXTERNAL,
        ClassRole::Normal,
        StaticClassType::Union {
            members: Box::new([
                Ty::Static(StaticTy::Reference(cat_cls)),
                Ty::Static(StaticTy::Reference(dog_cls)),
            ]),
        },
        None,
    );

    let ets_global = push_cls(
        &mut m,
        "LETSGLOBAL;",
        Modifiers::PUBLIC,
        ClassRole::Global,
        StaticClassType::Nominal(StaticNominalRole::Regular),
        Some(obj_cls),
    );
    let (drv_fn, p_drv, b_entry) = add_static_arkts_test_method(
        &mut m,
        ets_global,
        "driveUnionCheckCast",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::STATIC),
        vec![Ty::Any, Ty::Static(StaticTy::U1)],
        Some(Ty::Static(StaticTy::Void)),
        true,
    );
    let b_entry = b_entry.expect("entry");
    let b_then = add_block(&mut m, drv_fn);
    let b_else = add_block(&mut m, drv_fn);
    let b_join = add_block(&mut m, drv_fn);
    let speak_sym = m.sym.intern("speak");

    let emit_val = |m: &mut Module, b: erek_ir::BlockId, op: Op, ty: Ty| -> (InstId, ValueId) {
        let iid = InstId::new(m.insts.len() as u32);
        let vid = ValueId::new(m.values.len() as u32);
        m.insts.push(Inst {
            op,
            result: Some(vid),
            block: b,
            loc: None,
        });
        m.values.push(Value {
            def: ValueDef::Inst(iid),
            ty,
        });
        m.block_mut(b).expect("block").insts.push(iid);
        (iid, vid)
    };

    // 1) Closed provenance: `x = new Cat(); y = checkcast x, Cat | Dog` (`y.ty = Ty::Any`).
    let (_, x_cat) = emit_val(
        &mut m,
        b_entry,
        Op::NewObject { class: cat_cls },
        Ty::Static(StaticTy::Reference(cat_cls)),
    );
    let (_, y_cast_any) = emit_val(
        &mut m,
        b_entry,
        Op::CheckCast {
            val: x_cat,
            target: u_cat_dog,
            non_null: false,
        },
        Ty::Any,
    );
    let (call_closed_cast, _) = emit_val(
        &mut m,
        b_entry,
        Op::EtsCallByName {
            receiver: y_cast_any,
            method: speak_sym,
            args: Box::new([]),
        },
        Ty::Static(StaticTy::Void),
    );
    emit_void(
        &mut m,
        b_entry,
        Op::CondBranch {
            cond: p_drv[1],
            true_dest: b_then,
            false_dest: b_else,
        },
    );
    link(&mut m, b_entry, b_then);
    link(&mut m, b_entry, b_else);

    emit_void(&mut m, b_then, Op::Branch { dest: b_join });
    link(&mut m, b_then, b_join);

    // Incompatible `Wolf` cast to `Cat | Dog` must be filtered out in general provenance.
    let (_, x_wolf) = emit_val(
        &mut m,
        b_else,
        Op::NewObject { class: wolf_cls },
        Ty::Static(StaticTy::Reference(wolf_cls)),
    );
    let (_, w_cast_any) = emit_val(
        &mut m,
        b_else,
        Op::CheckCast {
            val: x_wolf,
            target: u_cat_dog,
            non_null: false,
        },
        Ty::Any,
    );
    let (call_incompatible_wolf, _) = emit_val(
        &mut m,
        b_else,
        Op::EtsCallByName {
            receiver: w_cast_any,
            method: speak_sym,
            args: Box::new([]),
        },
        Ty::Static(StaticTy::Void),
    );
    emit_void(&mut m, b_else, Op::Branch { dest: b_join });
    link(&mut m, b_else, b_join);

    // 2) Open general provenance (`FrameCont::CheckCast`):
    //    - `z_open_phi = phi(y_cast_any, untyped_any_param)` preserves `Prov::ClassInst(Cat)`
    //    - `z_wolf_open_phi = phi(w_cast_any, untyped_any_param)` filters incompatible `Wolf` out (`UnknownCallees`).
    let (_, z_open_phi) = emit_val(
        &mut m,
        b_join,
        Op::Phi {
            entries: vec![
                PhiInput::normal(b_then, y_cast_any),
                PhiInput::normal(b_else, p_drv[0]),
            ],
        },
        Ty::Any,
    );
    let (_, z_wolf_open_phi) = emit_val(
        &mut m,
        b_join,
        Op::Phi {
            entries: vec![
                PhiInput::normal(b_then, p_drv[0]),
                PhiInput::normal(b_else, w_cast_any),
            ],
        },
        Ty::Any,
    );
    let (call_open_prov_cast, _) = emit_val(
        &mut m,
        b_join,
        Op::EtsCallByName {
            receiver: z_open_phi,
            method: speak_sym,
            args: Box::new([]),
        },
        Ty::Static(StaticTy::Void),
    );
    let (call_wolf_open_prov_cast, _) = emit_val(
        &mut m,
        b_join,
        Op::EtsCallByName {
            receiver: z_wolf_open_phi,
            method: speak_sym,
            args: Box::new([]),
        },
        Ty::Static(StaticTy::Void),
    );
    emit_void(&mut m, b_join, Op::Return { value: None });

    let verify = erek_ir::verify_module(&m);
    assert!(verify.is_ok(), "valid IR: {:?}", verify.errors);

    let cg = CallGraph::build(&m);

    let e_closed = cg.edge_at(call_closed_cast).expect("closed cast edge");
    assert_eq!(e_closed.targets, CallTargets::Resolved(vec![cat_speak]));
    assert!(e_closed.resolution_complete);

    let e_open = cg
        .edge_at(call_open_prov_cast)
        .expect("open prov cast edge");
    assert_eq!(
        e_open.targets,
        CallTargets::Resolved(vec![cat_speak]),
        "FrameCont::CheckCast must preserve Prov::ClassInst(Cat) across CheckCast to Cat | Dog"
    );
    assert!(!e_open.resolution_complete);

    let e_wolf_open = cg
        .edge_at(call_wolf_open_prov_cast)
        .expect("incompatible wolf open prov cast edge");
    assert_eq!(
        e_wolf_open.targets,
        CallTargets::UnknownCallees,
        "FrameCont::CheckCast must filter incompatible Prov::ClassInst(Wolf) out completely"
    );
    assert!(!e_wolf_open.resolution_complete);

    // On `w_cast_any` (`Ty::Any` with `def = CheckCast(new Wolf(), Cat | Dog)`), `ClosedCont::CheckCast`
    // filters `Wolf` out (`None`), while static `CheckCast.target` (`Cat | Dog`, where `Dog` is non-final)
    // falls back to union CHA (`[cat_speak, dog_speak]`, `resolution_complete == false`; `#146`).
    let e_wolf = cg.edge_at(call_incompatible_wolf).expect("wolf cast edge");
    let CallTargets::Resolved(ref wolf_fallback_targets) = e_wolf.targets else {
        panic!(
            "expected union CHA fallback targets on w_cast_any, got {:?}",
            e_wolf.targets
        );
    };
    assert!(
        !wolf_fallback_targets.contains(&wolf_speak),
        "wolf_speak must never survive CheckCast(new Wolf(), Cat | Dog): {wolf_fallback_targets:?}"
    );
    assert_eq!(
        e_wolf.targets,
        CallTargets::Resolved(vec![cat_speak, dog_speak]),
        "incompatible CheckCast must fall back cleanly to union CHA over Cat | Dog"
    );
    assert!(
        !e_wolf.resolution_complete,
        "union CHA fallback with non-FINAL Dog arm must keep resolution_complete == false"
    );
}

#[test]
fn malformed_cyclic_static_union_terminates_cleanly_via_visited_guard() {
    use erek_ir::function::{Inst, Value};
    use erek_ir::module::{
        ClassData, ClassRole, Dialect, SourceLang, StaticClassType, StaticNominalRole,
    };
    use erek_ir::ty::{StaticTy, Ty};

    let mut m = Module::with_dialect(Dialect::StaticArkTS);

    let push_cls = |m: &mut Module, desc: &str, modifiers: Modifiers| {
        let cid = ClassId::new(m.classes.len() as u32);
        let sym = m.sym.intern(desc);
        let mut cls = ClassData::new(sym, sym);
        cls.modifiers = modifiers;
        cls.source_lang = SourceLang::ArkTS;
        cls.role = ClassRole::Normal;
        cls.static_type = StaticClassType::Nominal(StaticNominalRole::Regular);
        m.classes.push(cls);
        cid
    };

    let cat_cls = push_cls(
        &mut m,
        "Lpkg/Cat;",
        Modifiers::PUBLIC.union(Modifiers::FINAL),
    );
    let (cat_speak, _, b_cat) = add_static_arkts_test_method(
        &mut m,
        cat_cls,
        "speak",
        FunctionKind::Function,
        Modifiers::PUBLIC,
        Vec::new(),
        Some(Ty::Static(StaticTy::Void)),
        true,
    );
    emit_void(&mut m, b_cat.expect("cat body"), Op::Return { value: None });

    let dog_cls = push_cls(
        &mut m,
        "Lpkg/Dog;",
        Modifiers::PUBLIC.union(Modifiers::FINAL),
    );
    let (dog_speak, _, b_dog) = add_static_arkts_test_method(
        &mut m,
        dog_cls,
        "speak",
        FunctionKind::Function,
        Modifiers::PUBLIC,
        Vec::new(),
        Some(Ty::Static(StaticTy::Void)),
        true,
    );
    emit_void(&mut m, b_dog.expect("dog body"), Op::Return { value: None });

    // Malformed mutual union cycle `u_cycle_a <-> u_cycle_b` containing `Cat` and `Dog`.
    let u_cycle_a = push_cls(&mut m, "{UCycleA}", Modifiers::EXTERNAL);
    let u_cycle_b = push_cls(&mut m, "{UCycleB}", Modifiers::EXTERNAL);
    m.classes[u_cycle_a.index()].static_type = StaticClassType::Union {
        members: Box::new([
            Ty::Static(StaticTy::Reference(cat_cls)),
            Ty::Static(StaticTy::Reference(u_cycle_b)),
        ]),
    };
    m.classes[u_cycle_b.index()].static_type = StaticClassType::Union {
        members: Box::new([
            Ty::Static(StaticTy::Reference(dog_cls)),
            Ty::Static(StaticTy::Reference(u_cycle_a)),
        ]),
    };

    // Malformed pure self/mutual cycle with zero nominal classes.
    let u_empty_cycle_a = push_cls(&mut m, "{UEmptyA}", Modifiers::EXTERNAL);
    let u_empty_cycle_b = push_cls(&mut m, "{UEmptyB}", Modifiers::EXTERNAL);
    m.classes[u_empty_cycle_a.index()].static_type = StaticClassType::Union {
        members: Box::new([Ty::Static(StaticTy::Reference(u_empty_cycle_b))]),
    };
    m.classes[u_empty_cycle_b.index()].static_type = StaticClassType::Union {
        members: Box::new([
            Ty::Static(StaticTy::Reference(u_empty_cycle_a)),
            Ty::Static(StaticTy::Reference(u_empty_cycle_b)),
        ]),
    };

    let ets_global = push_cls(&mut m, "LETSGLOBAL;", Modifiers::PUBLIC);
    m.classes[ets_global.index()].role = ClassRole::Global;
    let (_drv, p_drv, b_drv) = add_static_arkts_test_method(
        &mut m,
        ets_global,
        "driveCyclic",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::STATIC),
        vec![
            Ty::Static(StaticTy::Reference(u_cycle_a)),
            Ty::Static(StaticTy::Reference(u_empty_cycle_a)),
        ],
        Some(Ty::Static(StaticTy::Void)),
        true,
    );
    let b_drv = b_drv.expect("driver body");
    let speak_sym = m.sym.intern("speak");

    let emit_call = |m: &mut Module, recv: ValueId| {
        let iid = InstId::new(m.insts.len() as u32);
        let vid = ValueId::new(m.values.len() as u32);
        m.insts.push(Inst {
            op: Op::EtsCallByName {
                receiver: recv,
                method: speak_sym,
                args: Box::new([]),
            },
            result: Some(vid),
            block: b_drv,
            loc: None,
        });
        m.values.push(Value {
            def: ValueDef::Inst(iid),
            ty: Ty::Static(StaticTy::Void),
        });
        m.block_mut(b_drv).expect("block").insts.push(iid);
        iid
    };

    let call_cyclic_with_arms = emit_call(&mut m, p_drv[0]);
    let call_pure_cycle = emit_call(&mut m, p_drv[1]);
    emit_void(&mut m, b_drv, Op::Return { value: None });

    let cg = CallGraph::build(&m);

    let e_arms = cg
        .edge_at(call_cyclic_with_arms)
        .expect("cyclic union with arms");
    assert_eq!(
        e_arms.targets,
        CallTargets::Resolved(vec![cat_speak, dog_speak])
    );
    assert!(
        !e_arms.resolution_complete,
        "malformed cyclic union must conservatively keep resolution_complete == false"
    );

    let e_empty = cg.edge_at(call_pure_cycle).expect("pure union cycle");
    assert_eq!(e_empty.targets, CallTargets::UnknownCallees);
    assert!(!e_empty.resolution_complete);
}

#[test]
fn ets_null_value_completeness_and_check_cast_filtering_across_cha_rung1_and_pta() {
    use crate::dataflow::alias::Rung1AliasOracle;
    use crate::dataflow::pta::{PtaConfig, Rung2AliasOracle, analyze};
    use erek_ir::function::{Inst, Value};
    use erek_ir::module::{
        ClassData, ClassRole, Dialect, FuncRole, SourceLang, StaticClassType, StaticNominalRole,
    };
    use erek_ir::op::PhiInput;
    use erek_ir::ty::{StaticTy, Ty};

    for null_is_internal in [false, true] {
        let mut m = Module::with_dialect(Dialect::StaticArkTS);
        let push_cls = |m: &mut Module,
                        desc: &str,
                        modifiers: Modifiers,
                        role: ClassRole,
                        static_type: StaticClassType,
                        super_class: Option<ClassId>| {
            let cid = ClassId::new(m.classes.len() as u32);
            let sym = m.sym.intern(desc);
            let mut cls = ClassData::new(sym, sym);
            cls.modifiers = modifiers;
            cls.source_lang = SourceLang::ArkTS;
            cls.role = role;
            cls.static_type = static_type;
            cls.super_class = super_class;
            m.classes.push(cls);
            cid
        };

        let obj_cls = push_cls(
            &mut m,
            "Lstd/core/Object;",
            Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
            ClassRole::Normal,
            StaticClassType::Nominal(StaticNominalRole::ObjectRoot),
            None,
        );
        let null_mods = if null_is_internal {
            Modifiers::PUBLIC.union(Modifiers::FINAL)
        } else {
            Modifiers::PUBLIC
                .union(Modifiers::FINAL)
                .union(Modifiers::EXTERNAL)
        };
        let null_cls = push_cls(
            &mut m,
            "Lstd/core/Null;",
            null_mods,
            ClassRole::Normal,
            StaticClassType::Nominal(StaticNominalRole::NullType),
            Some(obj_cls),
        );
        let str_cls = push_cls(
            &mut m,
            "Lstd/core/String;",
            Modifiers::PUBLIC.union(Modifiers::FINAL),
            ClassRole::Normal,
            StaticClassType::Nominal(StaticNominalRole::StringType),
            Some(obj_cls),
        );
        let svc_cls = push_cls(
            &mut m,
            "Lpkg/Svc;",
            Modifiers::PUBLIC.union(Modifiers::FINAL),
            ClassRole::Normal,
            StaticClassType::Nominal(StaticNominalRole::Regular),
            Some(obj_cls),
        );

        let (obj_to_string, _, _) = add_static_arkts_test_method(
            &mut m,
            obj_cls,
            "toString",
            FunctionKind::Function,
            Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
            Vec::new(),
            Some(Ty::Static(StaticTy::Reference(str_cls))),
            false,
        );
        m.functions[obj_to_string.index()].is_external = true;

        let null_to_string_opt = if null_is_internal {
            let (fid, _, bb) = add_static_arkts_test_method(
                &mut m,
                null_cls,
                "toString",
                FunctionKind::Function,
                Modifiers::PUBLIC,
                Vec::new(),
                Some(Ty::Static(StaticTy::Reference(str_cls))),
                true,
            );
            let bb = bb.expect("Null::toString body");
            let iid = InstId::new(m.insts.len() as u32);
            let vid = ValueId::new(m.values.len() as u32);
            m.insts.push(Inst {
                op: Op::NewObject { class: str_cls },
                result: Some(vid),
                block: bb,
                loc: None,
            });
            m.values.push(Value {
                def: ValueDef::Inst(iid),
                ty: Ty::Static(StaticTy::Reference(str_cls)),
            });
            m.block_mut(bb).expect("block").insts.push(iid);
            emit_void(&mut m, bb, Op::Return { value: Some(vid) });
            Some(fid)
        } else {
            None
        };

        let (str_to_string, p_str_ts, b_str_ts) = add_static_arkts_test_method(
            &mut m,
            str_cls,
            "toString",
            FunctionKind::Function,
            Modifiers::PUBLIC,
            Vec::new(),
            Some(Ty::Static(StaticTy::Reference(str_cls))),
            true,
        );
        emit_void(
            &mut m,
            b_str_ts.expect("String::toString body"),
            Op::Return {
                value: Some(p_str_ts[0]),
            },
        );

        let (svc_run, _, b_svc_run) = add_static_arkts_test_method(
            &mut m,
            svc_cls,
            "run",
            FunctionKind::Function,
            Modifiers::PUBLIC,
            Vec::new(),
            Some(Ty::Static(StaticTy::Void)),
            true,
        );
        emit_void(
            &mut m,
            b_svc_run.expect("Svc::run body"),
            Op::Return { value: None },
        );

        let ets_global = push_cls(
            &mut m,
            "LETSGLOBAL;",
            Modifiers::PUBLIC,
            ClassRole::Global,
            StaticClassType::Nominal(StaticNominalRole::Regular),
            Some(obj_cls),
        );
        let to_string_sym = m.sym.intern("toString");

        let emit_val = |m: &mut Module, b: erek_ir::BlockId, op: Op, ty: Ty| -> (InstId, ValueId) {
            let iid = InstId::new(m.insts.len() as u32);
            let vid = ValueId::new(m.values.len() as u32);
            m.insts.push(Inst {
                op,
                result: Some(vid),
                block: b,
                loc: None,
            });
            m.values.push(Value {
                def: ValueDef::Inst(iid),
                ty,
            });
            m.block_mut(b).expect("block").insts.push(iid);
            (iid, vid)
        };

        // Private helper `fmtHelper(x: Object)` to exercise interprocedural Rung-1 and Rung-2 refinement!
        let (fmt_helper, p_fmt, b_fmt) = add_static_arkts_test_method(
            &mut m,
            ets_global,
            "fmtHelper",
            FunctionKind::Function,
            Modifiers::PRIVATE.union(Modifiers::STATIC),
            vec![Ty::Static(StaticTy::Reference(obj_cls))],
            Some(Ty::Static(StaticTy::Void)),
            true,
        );
        let b_fmt = b_fmt.expect("fmtHelper body");
        let (helper_virt_tostring, _) = emit_val(
            &mut m,
            b_fmt,
            Op::CallVirt {
                callee: obj_to_string,
                receiver: p_fmt[0],
                args: Box::new([]),
            },
            Ty::Static(StaticTy::Reference(str_cls)),
        );
        let (helper_byname_tostring, _) = emit_val(
            &mut m,
            b_fmt,
            Op::EtsCallByName {
                receiver: p_fmt[0],
                method: to_string_sym,
                args: Box::new([]),
            },
            Ty::Static(StaticTy::Reference(str_cls)),
        );
        emit_void(&mut m, b_fmt, Op::Return { value: None });

        let (main_fid, p_main, b_entry) = add_static_arkts_test_method(
            &mut m,
            ets_global,
            "func_main_0",
            FunctionKind::Function,
            Modifiers::PUBLIC.union(Modifiers::STATIC),
            vec![Ty::Static(StaticTy::U1)],
            Some(Ty::Static(StaticTy::Void)),
            true,
        );
        m.functions[main_fid.index()].role = FuncRole::ModuleInit;
        let b_entry = b_entry.expect("entry");
        let b_then = add_block(&mut m, main_fid);
        let b_else = add_block(&mut m, main_fid);
        let b_join = add_block(&mut m, main_fid);

        emit_void(
            &mut m,
            b_entry,
            Op::CondBranch {
                cond: p_main[0],
                true_dest: b_then,
                false_dest: b_else,
            },
        );
        link(&mut m, b_entry, b_then);
        link(&mut m, b_entry, b_else);

        let (_, v_str) = emit_val(
            &mut m,
            b_then,
            Op::NewObject { class: str_cls },
            Ty::Static(StaticTy::Reference(str_cls)),
        );
        let (svc_site, v_svc) = emit_val(
            &mut m,
            b_then,
            Op::NewObject { class: svc_cls },
            Ty::Static(StaticTy::Reference(svc_cls)),
        );
        emit_void(&mut m, b_then, Op::Branch { dest: b_join });
        link(&mut m, b_then, b_join);

        let (null_site, v_null) = emit_val(
            &mut m,
            b_else,
            Op::EtsNullValue,
            Ty::Static(StaticTy::Reference(null_cls)),
        );
        emit_void(&mut m, b_else, Op::Branch { dest: b_join });
        link(&mut m, b_else, b_join);

        let (_, phi_str_or_null) = emit_val(
            &mut m,
            b_join,
            Op::Phi {
                entries: vec![
                    PhiInput::normal(b_then, v_str),
                    PhiInput::normal(b_else, v_null),
                ],
            },
            Ty::Static(StaticTy::Reference(obj_cls)),
        );
        let (_, phi_svc_or_null) = emit_val(
            &mut m,
            b_join,
            Op::Phi {
                entries: vec![
                    PhiInput::normal(b_then, v_svc),
                    PhiInput::normal(b_else, v_null),
                ],
            },
            Ty::Static(StaticTy::Reference(obj_cls)),
        );
        let (direct_virt_tostring, _) = emit_val(
            &mut m,
            b_join,
            Op::CallVirt {
                callee: obj_to_string,
                receiver: phi_str_or_null,
                args: Box::new([]),
            },
            Ty::Static(StaticTy::Reference(str_cls)),
        );
        let (direct_byname_tostring, _) = emit_val(
            &mut m,
            b_join,
            Op::EtsCallByName {
                receiver: phi_str_or_null,
                method: to_string_sym,
                args: Box::new([]),
            },
            Ty::Static(StaticTy::Reference(str_cls)),
        );
        let _ = emit_val(
            &mut m,
            b_join,
            Op::CallStatic {
                callee: fmt_helper,
                args: Box::new([phi_str_or_null]),
            },
            Ty::Static(StaticTy::Void),
        );

        // `(cond ? new Svc() : EtsNullValue) as Svc` followed by `.run()` (`#146`).
        let (cast_svc_iid, cast_svc) = emit_val(
            &mut m,
            b_join,
            Op::CheckCast {
                val: phi_svc_or_null,
                target: svc_cls,
                non_null: false,
            },
            Ty::Static(StaticTy::Reference(svc_cls)),
        );
        let (call_cast_svc_run, _) = emit_val(
            &mut m,
            b_join,
            Op::CallVirt {
                callee: svc_run,
                receiver: cast_svc,
                args: Box::new([]),
            },
            Ty::Static(StaticTy::Void),
        );
        emit_void(&mut m, b_join, Op::Return { value: None });

        let verify = erek_ir::verify_module(&m);
        assert!(verify.is_ok(), "valid IR: {:?}", verify.errors);

        let base_cg = CallGraph::build(&m);
        let rung1 = Rung1AliasOracle::new(&m, &base_cg);
        assert!(
            !rung1.is_concrete_singleton_site(null_site),
            "Op::EtsNullValue must never be classified as a mutable strong-update singleton site"
        );
        assert_eq!(
            rung1.query(cast_svc, cast_svc_iid).sites.as_slice(),
            &[svc_site],
            "Rung-1 CheckCast(Svc) must filter out EtsNullValue"
        );

        let r1_cg = CallGraph::try_refine_with_points_to(&m, &base_cg, &rung1, None)
            .expect("uncancelled Rung-1 refinement");
        let pta_parts = analyze(&m, &base_cg, &PtaConfig::default()).into_parts();
        let pta_cg = pta_parts.graph;
        let rung2 = Rung2AliasOracle::new(&m, pta_parts.tables, pta_parts.stats);
        assert_eq!(
            rung2.query(cast_svc, cast_svc_iid).sites.as_slice(),
            &[svc_site],
            "Rung-2 PTA CheckCastFilter(Svc) must filter out EtsNullValue"
        );
        assert!(!rung2.query(cast_svc, cast_svc_iid).has_unknown);

        let expected_tostring = match null_to_string_opt {
            Some(null_ts) => {
                let mut v = vec![null_ts, str_to_string];
                v.sort();
                v
            }
            None => vec![str_to_string],
        };

        for (stage, cg) in [("CHA", &base_cg), ("Rung1", &r1_cg), ("PTA", &pta_cg)] {
            for call_iid in [direct_virt_tostring, direct_byname_tostring] {
                let edge = cg.edge_at(call_iid).expect("direct toString edge");
                assert_eq!(
                    edge.targets,
                    CallTargets::Resolved(expected_tostring.clone()),
                    "{stage} (null_is_internal={null_is_internal}) direct toString targets"
                );
                assert_eq!(
                    edge.resolution_complete, null_is_internal,
                    "{stage} (null_is_internal={null_is_internal}) direct toString completeness"
                );
            }
            let e_run = cg.edge_at(call_cast_svc_run).expect("cast Svc::run edge");
            assert_eq!(
                e_run.targets,
                CallTargets::Resolved(vec![svc_run]),
                "{stage} (null_is_internal={null_is_internal}) cast Svc::run targets"
            );
            assert!(
                e_run.resolution_complete,
                "{stage} (null_is_internal={null_is_internal}) cast Svc::run must be complete"
            );
        }

        for (stage, cg) in [("Rung1", &r1_cg), ("PTA", &pta_cg)] {
            for call_iid in [helper_virt_tostring, helper_byname_tostring] {
                let edge = cg.edge_at(call_iid).expect("helper toString edge");
                assert_eq!(
                    edge.targets,
                    CallTargets::Resolved(expected_tostring.clone()),
                    "{stage} (null_is_internal={null_is_internal}) helper toString targets"
                );
                assert_eq!(
                    edge.resolution_complete, null_is_internal,
                    "{stage} (null_is_internal={null_is_internal}) helper toString completeness"
                );
            }
        }
    }

    // Synthetic module with NO `NullType` class at all: Rung 0, Rung 1, and Rung 2
    // unify `Op::EtsNullValue` onto `canonical_ets_null_site` while dispatch stays
    // conservative (`#146`).
    let mut m_no_null = Module::with_dialect(Dialect::StaticArkTS);
    let g_sym = m_no_null.sym.intern("LETSGLOBAL;");
    let mut g_cls = ClassData::new(g_sym, g_sym);
    g_cls.modifiers = Modifiers::PUBLIC;
    g_cls.role = ClassRole::Global;
    g_cls.source_lang = SourceLang::ArkTS;
    let g_cid = ClassId::new(0);
    m_no_null.classes.push(g_cls);
    let (main_f, _, b_m) = add_static_arkts_test_method(
        &mut m_no_null,
        g_cid,
        "func_main_0",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::STATIC),
        Vec::new(),
        Some(Ty::Static(StaticTy::Void)),
        true,
    );
    m_no_null.functions[main_f.index()].role = FuncRole::ModuleInit;
    let b_m = b_m.expect("body");
    let null_iid = InstId::new(0);
    let null_vid = ValueId::new(m_no_null.values.len() as u32);
    m_no_null.insts.push(Inst {
        op: Op::EtsNullValue,
        result: Some(null_vid),
        block: b_m,
        loc: None,
    });
    m_no_null.values.push(Value {
        def: ValueDef::Inst(null_iid),
        ty: Ty::Any,
    });
    m_no_null
        .block_mut(b_m)
        .expect("block")
        .insts
        .push(null_iid);
    let ts_sym = m_no_null.sym.intern("toString");
    let call_iid = InstId::new(1);
    let call_vid = ValueId::new(m_no_null.values.len() as u32);
    m_no_null.insts.push(Inst {
        op: Op::EtsCallByName {
            receiver: null_vid,
            method: ts_sym,
            args: Box::new([]),
        },
        result: Some(call_vid),
        block: b_m,
        loc: None,
    });
    m_no_null.values.push(Value {
        def: ValueDef::Inst(call_iid),
        ty: Ty::Any,
    });
    m_no_null
        .block_mut(b_m)
        .expect("block")
        .insts
        .push(call_iid);
    emit_void(&mut m_no_null, b_m, Op::Return { value: None });

    let cg0 = CallGraph::build(&m_no_null);
    assert_eq!(
        cg0.static_dispatch_for(&m_no_null)
            .canonical_ets_null_site()
            .inst_id(),
        Some(null_iid)
    );
    let r0 = crate::dataflow::heap::Rung0AliasOracle::new(&m_no_null);
    assert_eq!(r0.canonical_ets_null_site().inst_id(), Some(null_iid));
    let r1 = Rung1AliasOracle::new(&m_no_null, &cg0);
    assert_eq!(r1.canonical_ets_null_site().inst_id(), Some(null_iid));
    let r1_ans = r1.query(null_vid, call_iid);
    assert!(!r1_ans.has_unknown);
    assert_eq!(r1_ans.sites.as_slice(), &[null_iid]);

    let r1_refined_cg = CallGraph::refine_with_points_to(&m_no_null, &cg0, &r1);
    assert!(
        !r1_refined_cg
            .edge_at(call_iid)
            .expect("edge")
            .resolution_complete,
        "absent NullType class must keep Rung-1 EtsCallByName incomplete"
    );

    let pta_no_null = analyze(&m_no_null, &cg0, &PtaConfig::default()).into_parts();
    assert!(
        !pta_no_null
            .graph
            .edge_at(call_iid)
            .expect("edge")
            .resolution_complete
    );
    let r2 = Rung2AliasOracle::new(&m_no_null, pta_no_null.tables, pta_no_null.stats);
    assert_eq!(r2.canonical_ets_null_site().inst_id(), Some(null_iid));
    let r2_ans = r2.query(null_vid, call_iid);
    assert!(!r2_ans.has_unknown);
    assert_eq!(r2_ans.sites.as_slice(), &[null_iid]);

    for (label, info) in [
        ("Rung0", r0.site_info_at(null_vid, call_iid)),
        ("Rung1", r1.site_info_at(null_vid, call_iid)),
        ("Rung2", r2.site_info_at(null_vid, call_iid)),
    ] {
        assert!(!info.has_unknown, "{label} absent-NullType EtsNullValue");
        assert!(info.has_phi, "{label} EtsNullValue must force weak updates");
        assert_eq!(info.sites.as_slice(), &[null_iid]);
    }
    let direct_info = crate::dataflow::heap::resolve_alloc_sites_with_canonical_null(
        &m_no_null,
        null_vid,
        r0.canonical_ets_null_site(),
    );
    assert!(!direct_info.has_unknown);
    assert_eq!(direct_info.sites.as_slice(), &[null_iid]);

    // Unbound `CallGraph::empty()` passed to `Rung1AliasOracle` still precomputes
    // `canonical_ets_null_site` once and handles Rung-0 fallback cleanly (`#146`).
    let empty_cg = CallGraph::empty();
    let r1_unbound = Rung1AliasOracle::new(&m_no_null, &empty_cg);
    assert_eq!(
        r1_unbound.canonical_ets_null_site().inst_id(),
        Some(null_iid)
    );
    let unbound_info = r1_unbound.site_info_at(null_vid, call_iid);
    assert!(!unbound_info.has_unknown);
    assert!(unbound_info.has_phi);
    assert_eq!(unbound_info.sites.as_slice(), &[null_iid]);
}

#[test]
fn ets_null_value_with_widened_object_ssa_type_dispatches_null_not_object() {
    use crate::dataflow::alias::Rung1AliasOracle;
    use crate::dataflow::pta::{PtaConfig, analyze};
    use erek_ir::function::{Inst, Value};
    use erek_ir::module::{
        ClassData, ClassRole, Dialect, FuncRole, SourceLang, StaticClassType, StaticNominalRole,
    };
    use erek_ir::ty::{StaticTy, Ty};

    let mut m = Module::with_dialect(Dialect::StaticArkTS);
    let push_cls = |m: &mut Module,
                    desc: &str,
                    modifiers: Modifiers,
                    role: ClassRole,
                    static_type: StaticClassType,
                    super_class: Option<ClassId>| {
        let cid = ClassId::new(m.classes.len() as u32);
        let sym = m.sym.intern(desc);
        let mut cls = ClassData::new(sym, sym);
        cls.modifiers = modifiers;
        cls.source_lang = SourceLang::ArkTS;
        cls.role = role;
        cls.static_type = static_type;
        cls.super_class = super_class;
        m.classes.push(cls);
        cid
    };

    let obj_cls = push_cls(
        &mut m,
        "Lstd/core/Object;",
        Modifiers::PUBLIC,
        ClassRole::Normal,
        StaticClassType::Nominal(StaticNominalRole::ObjectRoot),
        None,
    );
    let null_cls = push_cls(
        &mut m,
        "Lstd/core/Null;",
        Modifiers::PUBLIC.union(Modifiers::FINAL),
        ClassRole::Normal,
        StaticClassType::Nominal(StaticNominalRole::NullType),
        Some(obj_cls),
    );
    let ets_global = push_cls(
        &mut m,
        "LETSGLOBAL;",
        Modifiers::PUBLIC,
        ClassRole::Global,
        StaticClassType::Nominal(StaticNominalRole::Regular),
        Some(obj_cls),
    );

    let (obj_to_string, _, b_obj) = add_static_arkts_test_method(
        &mut m,
        obj_cls,
        "toString",
        FunctionKind::Function,
        Modifiers::PUBLIC,
        Vec::new(),
        Some(Ty::Static(StaticTy::Void)),
        true,
    );
    emit_void(
        &mut m,
        b_obj.expect("Object::toString"),
        Op::Return { value: None },
    );

    let (null_to_string, _, b_null) = add_static_arkts_test_method(
        &mut m,
        null_cls,
        "toString",
        FunctionKind::Function,
        Modifiers::PUBLIC,
        Vec::new(),
        Some(Ty::Static(StaticTy::Void)),
        true,
    );
    emit_void(
        &mut m,
        b_null.expect("Null::toString"),
        Op::Return { value: None },
    );

    let emit_val = |m: &mut Module, b: erek_ir::BlockId, op: Op, ty: Ty| -> (InstId, ValueId) {
        let iid = InstId::new(m.insts.len() as u32);
        let vid = ValueId::new(m.values.len() as u32);
        m.insts.push(Inst {
            op,
            result: Some(vid),
            block: b,
            loc: None,
        });
        m.values.push(Value {
            def: ValueDef::Inst(iid),
            ty,
        });
        m.block_mut(b).expect("block").insts.push(iid);
        (iid, vid)
    };

    let to_string_sym = m.sym.intern("toString");
    let (helper_fn, p_helper, b_helper) = add_static_arkts_test_method(
        &mut m,
        ets_global,
        "callOnWidened",
        FunctionKind::Function,
        Modifiers::PRIVATE.union(Modifiers::STATIC),
        vec![Ty::Static(StaticTy::Reference(obj_cls))],
        Some(Ty::Static(StaticTy::Void)),
        true,
    );
    let b_helper = b_helper.expect("helper");
    let (helper_virt, _) = emit_val(
        &mut m,
        b_helper,
        Op::CallVirt {
            callee: obj_to_string,
            receiver: p_helper[0],
            args: Box::new([]),
        },
        Ty::Static(StaticTy::Void),
    );
    emit_void(&mut m, b_helper, Op::Return { value: None });

    let (main_fid, _, b_main) = add_static_arkts_test_method(
        &mut m,
        ets_global,
        "func_main_0",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::STATIC),
        Vec::new(),
        Some(Ty::Static(StaticTy::Void)),
        true,
    );
    m.functions[main_fid.index()].role = FuncRole::ModuleInit;
    let b_main = b_main.expect("main");

    // `Op::EtsNullValue` annotated with widened `Reference(obj_cls)` (`#146`).
    let (_, v_widened_null) = emit_val(
        &mut m,
        b_main,
        Op::EtsNullValue,
        Ty::Static(StaticTy::Reference(obj_cls)),
    );
    let (direct_virt, _) = emit_val(
        &mut m,
        b_main,
        Op::CallVirt {
            callee: obj_to_string,
            receiver: v_widened_null,
            args: Box::new([]),
        },
        Ty::Static(StaticTy::Void),
    );
    let (direct_byname, _) = emit_val(
        &mut m,
        b_main,
        Op::EtsCallByName {
            receiver: v_widened_null,
            method: to_string_sym,
            args: Box::new([]),
        },
        Ty::Static(StaticTy::Void),
    );
    let _ = emit_val(
        &mut m,
        b_main,
        Op::CallStatic {
            callee: helper_fn,
            args: Box::new([v_widened_null]),
        },
        Ty::Static(StaticTy::Void),
    );
    emit_void(&mut m, b_main, Op::Return { value: None });

    let verify = erek_ir::verify_module(&m);
    assert!(verify.is_ok(), "valid IR: {:?}", verify.errors);

    let base_cg = CallGraph::build(&m);
    let rung1 = Rung1AliasOracle::new(&m, &base_cg);
    let r1_cg = CallGraph::refine_with_points_to(&m, &base_cg, &rung1);
    let pta_cg = analyze(&m, &base_cg, &PtaConfig::default())
        .into_parts()
        .graph;

    for (stage, cg) in [("CHA", &base_cg), ("Rung1", &r1_cg), ("PTA", &pta_cg)] {
        for call_iid in [direct_virt, direct_byname] {
            let edge = cg.edge_at(call_iid).expect("direct call edge");
            assert_eq!(
                edge.targets,
                CallTargets::Resolved(vec![null_to_string]),
                "{stage} must dispatch widened EtsNullValue to Null::toString, never Object::toString"
            );
            assert!(edge.resolution_complete);
        }
    }
    for (stage, cg) in [("Rung1", &r1_cg), ("PTA", &pta_cg)] {
        let edge = cg.edge_at(helper_virt).expect("helper call edge");
        assert_eq!(
            edge.targets,
            CallTargets::Resolved(vec![null_to_string]),
            "{stage} interprocedural dispatch on widened EtsNullValue must resolve Null::toString"
        );
        assert!(edge.resolution_complete);
    }
}

#[test]
fn field_sealing_preserves_precision_when_external_std_core_null_is_stored() {
    use crate::dataflow::alias::Rung1AliasOracle;
    use crate::dataflow::pta::{PtaConfig, analyze};
    use erek_ir::FieldId;
    use erek_ir::function::{Inst, Value};
    use erek_ir::module::{
        ClassData, ClassRole, Dialect, FieldData, FuncRole, SourceLang, StaticClassType,
        StaticNominalRole,
    };
    use erek_ir::ty::{StaticTy, Ty};

    let mut m = Module::with_dialect(Dialect::StaticArkTS);
    let push_cls = |m: &mut Module,
                    desc: &str,
                    modifiers: Modifiers,
                    role: ClassRole,
                    static_type: StaticClassType,
                    super_class: Option<ClassId>| {
        let cid = ClassId::new(m.classes.len() as u32);
        let sym = m.sym.intern(desc);
        let mut cls = ClassData::new(sym, sym);
        cls.modifiers = modifiers;
        cls.source_lang = SourceLang::ArkTS;
        cls.role = role;
        cls.static_type = static_type;
        cls.super_class = super_class;
        m.classes.push(cls);
        cid
    };

    let obj_cls = push_cls(
        &mut m,
        "Lstd/core/Object;",
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        ClassRole::Normal,
        StaticClassType::Nominal(StaticNominalRole::ObjectRoot),
        None,
    );
    let ext_null_cls = push_cls(
        &mut m,
        "Lstd/core/Null;",
        Modifiers::PUBLIC
            .union(Modifiers::FINAL)
            .union(Modifiers::EXTERNAL),
        ClassRole::Normal,
        StaticClassType::Nominal(StaticNominalRole::NullType),
        Some(obj_cls),
    );
    let svc_cls = push_cls(
        &mut m,
        "Lpkg/Svc;",
        Modifiers::PUBLIC.union(Modifiers::FINAL),
        ClassRole::Normal,
        StaticClassType::Nominal(StaticNominalRole::Regular),
        Some(obj_cls),
    );
    let holder_cls = push_cls(
        &mut m,
        "Lpkg/Holder;",
        Modifiers::PUBLIC.union(Modifiers::FINAL),
        ClassRole::Normal,
        StaticClassType::Nominal(StaticNominalRole::Regular),
        Some(obj_cls),
    );
    let svc_field_sym = m.sym.intern("svc");
    m.classes[holder_cls.index()].fields.push(FieldData {
        name: svc_field_sym,
        ty: Ty::Static(StaticTy::Reference(obj_cls)),
        modifiers: Modifiers::PUBLIC,
        initial_value: None,
        annotations: Vec::new(),
    });
    let svc_fid = FieldId::new(0);

    let (obj_to_string, _, _) = add_static_arkts_test_method(
        &mut m,
        obj_cls,
        "toString",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        Vec::new(),
        Some(Ty::Static(StaticTy::Void)),
        false,
    );
    m.functions[obj_to_string.index()].is_external = true;

    let (svc_run, _, b_run) = add_static_arkts_test_method(
        &mut m,
        svc_cls,
        "run",
        FunctionKind::Function,
        Modifiers::PUBLIC,
        Vec::new(),
        Some(Ty::Static(StaticTy::Void)),
        true,
    );
    emit_void(&mut m, b_run.expect("Svc::run"), Op::Return { value: None });

    let (svc_to_string, _, b_sts) = add_static_arkts_test_method(
        &mut m,
        svc_cls,
        "toString",
        FunctionKind::Function,
        Modifiers::PUBLIC,
        Vec::new(),
        Some(Ty::Static(StaticTy::Void)),
        true,
    );
    emit_void(
        &mut m,
        b_sts.expect("Svc::toString"),
        Op::Return { value: None },
    );

    let ets_global = push_cls(
        &mut m,
        "LETSGLOBAL;",
        Modifiers::PUBLIC,
        ClassRole::Global,
        StaticClassType::Nominal(StaticNominalRole::Regular),
        Some(obj_cls),
    );

    let emit_val = |m: &mut Module, b: erek_ir::BlockId, op: Op, ty: Ty| -> (InstId, ValueId) {
        let iid = InstId::new(m.insts.len() as u32);
        let vid = ValueId::new(m.values.len() as u32);
        m.insts.push(Inst {
            op,
            result: Some(vid),
            block: b,
            loc: None,
        });
        m.values.push(Value {
            def: ValueDef::Inst(iid),
            ty,
        });
        m.block_mut(b).expect("block").insts.push(iid);
        (iid, vid)
    };

    let (main_fid, _, b_main) = add_static_arkts_test_method(
        &mut m,
        ets_global,
        "func_main_0",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::STATIC),
        Vec::new(),
        Some(Ty::Static(StaticTy::Void)),
        true,
    );
    m.functions[main_fid.index()].role = FuncRole::ModuleInit;
    let b_main = b_main.expect("main");

    let (_, h_obj) = emit_val(
        &mut m,
        b_main,
        Op::NewObject { class: holder_cls },
        Ty::Static(StaticTy::Reference(holder_cls)),
    );
    let (_, v_null) = emit_val(
        &mut m,
        b_main,
        Op::EtsNullValue,
        Ty::Static(StaticTy::Reference(ext_null_cls)),
    );
    emit_void(
        &mut m,
        b_main,
        Op::StoreField {
            obj: h_obj,
            class: holder_cls,
            field: svc_fid,
            val: v_null,
        },
    );
    let (_, v_svc) = emit_val(
        &mut m,
        b_main,
        Op::NewObject { class: svc_cls },
        Ty::Static(StaticTy::Reference(svc_cls)),
    );
    emit_void(
        &mut m,
        b_main,
        Op::StoreField {
            obj: h_obj,
            class: holder_cls,
            field: svc_fid,
            val: v_svc,
        },
    );

    let (_, loaded_for_run) = emit_val(
        &mut m,
        b_main,
        Op::LoadField {
            obj: h_obj,
            class: holder_cls,
            field: svc_fid,
        },
        Ty::Static(StaticTy::Reference(svc_cls)),
    );
    let (call_svc_run, _) = emit_val(
        &mut m,
        b_main,
        Op::CallVirt {
            callee: svc_run,
            receiver: loaded_for_run,
            args: Box::new([]),
        },
        Ty::Static(StaticTy::Void),
    );

    let (_, loaded_for_tostring) = emit_val(
        &mut m,
        b_main,
        Op::LoadField {
            obj: h_obj,
            class: holder_cls,
            field: svc_fid,
        },
        Ty::Static(StaticTy::Reference(obj_cls)),
    );
    let (call_virt_tostring, _) = emit_val(
        &mut m,
        b_main,
        Op::CallVirt {
            callee: obj_to_string,
            receiver: loaded_for_tostring,
            args: Box::new([]),
        },
        Ty::Static(StaticTy::Void),
    );
    let to_string_sym = m.sym.intern("toString");
    let (call_byname_tostring, _) = emit_val(
        &mut m,
        b_main,
        Op::EtsCallByName {
            receiver: loaded_for_tostring,
            method: to_string_sym,
            args: Box::new([]),
        },
        Ty::Static(StaticTy::Void),
    );
    emit_void(&mut m, b_main, Op::Return { value: None });

    let verify = erek_ir::verify_module(&m);
    assert!(verify.is_ok(), "valid IR: {:?}", verify.errors);

    let base_cg = CallGraph::build(&m);
    let rung1 = Rung1AliasOracle::new(&m, &base_cg);
    let r1_cg = CallGraph::refine_with_points_to(&m, &base_cg, &rung1);
    let pta_cg = analyze(&m, &base_cg, &PtaConfig::default())
        .into_parts()
        .graph;

    for (stage, cg) in [("CHA", &base_cg), ("Rung1", &r1_cg), ("PTA", &pta_cg)] {
        let e_run = cg.edge_at(call_svc_run).expect("Holder.svc.run() edge");
        assert_eq!(
            e_run.targets,
            CallTargets::Resolved(vec![svc_run]),
            "{stage}: sealed Holder.svc must resolve Svc::run"
        );
        assert!(
            e_run.resolution_complete,
            "{stage}: external Null cannot reach Svc::run, so resolution_complete must be true"
        );

        for ts_call in [call_virt_tostring, call_byname_tostring] {
            let e_ts = cg.edge_at(ts_call).expect("Holder.svc.toString() edge");
            assert_eq!(
                e_ts.targets,
                CallTargets::Resolved(vec![svc_to_string]),
                "{stage}: sealed Holder.svc must resolve Svc::toString (not UnknownCallees)"
            );
            assert!(
                !e_ts.resolution_complete,
                "{stage}: external Null reaches Object::toString, so resolution_complete must stay false"
            );
        }
    }
}

#[test]
fn cha_256_class_inheritance_chain_default_interface_scaling() {
    use erek_ir::function::{Inst, Value};
    use erek_ir::module::{
        ClassData, ClassRole, Dialect, SourceLang, StaticClassType, StaticNominalRole,
    };
    use erek_ir::ty::{StaticTy, Ty};

    const CHAIN_LEN: usize = 256;

    #[derive(Clone, Copy)]
    enum ChainMode {
        ZeroMatchingMethods,
        RootInterfaceOnlyDefault,
        EveryLevelDistinctDefault,
        EveryLevelSubInterfaceOverride,
    }

    for mode in [
        ChainMode::ZeroMatchingMethods,
        ChainMode::RootInterfaceOnlyDefault,
        ChainMode::EveryLevelDistinctDefault,
        ChainMode::EveryLevelSubInterfaceOverride,
    ] {
        let mut m = Module::with_dialect(Dialect::StaticArkTS);
        let obj_sym = m.sym.intern("Lstd/core/Object;");
        let mut obj_data = ClassData::new(obj_sym, obj_sym);
        obj_data.modifiers = Modifiers::PUBLIC.union(Modifiers::EXTERNAL);
        obj_data.source_lang = SourceLang::ArkTS;
        obj_data.static_type = StaticClassType::Nominal(StaticNominalRole::ObjectRoot);
        let obj_cls = ClassId::new(0);
        m.classes.push(obj_data);

        let mut chain_classes = Vec::with_capacity(CHAIN_LEN);
        let mut expected_funcs = Vec::new();
        let mut root_ping_callee: Option<FuncId> = None;

        for k in 0..CHAIN_LEN {
            let iface_opt = match mode {
                ChainMode::ZeroMatchingMethods => None,
                ChainMode::RootInterfaceOnlyDefault
                | ChainMode::EveryLevelDistinctDefault
                | ChainMode::EveryLevelSubInterfaceOverride => {
                    let idesc = format!("Lpkg/I{k};");
                    let isym = m.sym.intern(&idesc);
                    let mut icls = ClassData::new(isym, isym);
                    icls.modifiers = Modifiers::PUBLIC.union(Modifiers::INTERFACE);
                    icls.source_lang = SourceLang::ArkTS;
                    icls.super_class = Some(obj_cls);
                    let icid = ClassId::new(m.classes.len() as u32);
                    m.classes.push(icls);

                    let add_default = matches!(
                        mode,
                        ChainMode::EveryLevelDistinctDefault
                            | ChainMode::EveryLevelSubInterfaceOverride
                    ) || k == 0;
                    if add_default {
                        let (ifid, _, ibb) = add_static_arkts_test_method(
                            &mut m,
                            icid,
                            "ping",
                            FunctionKind::Function,
                            Modifiers::PUBLIC,
                            Vec::new(),
                            Some(Ty::Static(StaticTy::Void)),
                            true,
                        );
                        emit_void(
                            &mut m,
                            ibb.expect("default body"),
                            Op::Return { value: None },
                        );
                        if root_ping_callee.is_none() {
                            root_ping_callee = Some(ifid);
                        }
                        if matches!(
                            mode,
                            ChainMode::RootInterfaceOnlyDefault
                                | ChainMode::EveryLevelDistinctDefault
                        ) {
                            expected_funcs.push(ifid);
                        }
                    }

                    if matches!(mode, ChainMode::EveryLevelSubInterfaceOverride) {
                        let sub_idesc = format!("Lpkg/ISub{k};");
                        let sub_isym = m.sym.intern(&sub_idesc);
                        let mut sub_icls = ClassData::new(sub_isym, sub_isym);
                        sub_icls.modifiers = Modifiers::PUBLIC.union(Modifiers::INTERFACE);
                        sub_icls.source_lang = SourceLang::ArkTS;
                        sub_icls.super_class = Some(obj_cls);
                        sub_icls.interfaces = vec![icid];
                        let sub_icid = ClassId::new(m.classes.len() as u32);
                        m.classes.push(sub_icls);
                        let (sub_ifid, _, sub_ibb) = add_static_arkts_test_method(
                            &mut m,
                            sub_icid,
                            "ping",
                            FunctionKind::Function,
                            Modifiers::PUBLIC,
                            Vec::new(),
                            Some(Ty::Static(StaticTy::Void)),
                            true,
                        );
                        emit_void(
                            &mut m,
                            sub_ibb.expect("sub-iface default body"),
                            Op::Return { value: None },
                        );
                        expected_funcs.push(sub_ifid);
                        Some(sub_icid)
                    } else {
                        Some(icid)
                    }
                }
            };

            let cdesc = format!("Lpkg/C{k};");
            let csym = m.sym.intern(&cdesc);
            let mut ccls = ClassData::new(csym, csym);
            ccls.modifiers = if k + 1 == CHAIN_LEN {
                Modifiers::PUBLIC.union(Modifiers::FINAL)
            } else {
                Modifiers::PUBLIC
            };
            ccls.source_lang = SourceLang::ArkTS;
            ccls.super_class = Some(if k == 0 {
                obj_cls
            } else {
                chain_classes[k - 1]
            });
            if let Some(icid) = iface_opt {
                ccls.interfaces.push(icid);
            }
            let ccid = ClassId::new(m.classes.len() as u32);
            m.classes.push(ccls);
            chain_classes.push(ccid);
        }

        let u_sym = m.sym.intern("{ULpkg/C0;Lpkg/C128;Lpkg/C255;}");
        let mut u_data = ClassData::new(u_sym, u_sym);
        u_data.modifiers = Modifiers::EXTERNAL;
        u_data.source_lang = SourceLang::ArkTS;
        u_data.static_type = StaticClassType::Union {
            members: Box::new([
                Ty::Static(StaticTy::Reference(chain_classes[0])),
                Ty::Static(StaticTy::Reference(chain_classes[128])),
                Ty::Static(StaticTy::Reference(chain_classes[255])),
            ]),
        };
        let u_cls = ClassId::new(m.classes.len() as u32);
        m.classes.push(u_data);

        let g_sym = m.sym.intern("LETSGLOBAL;");
        let mut g_data = ClassData::new(g_sym, g_sym);
        g_data.modifiers = Modifiers::PUBLIC;
        g_data.role = ClassRole::Global;
        g_data.source_lang = SourceLang::ArkTS;
        g_data.super_class = Some(obj_cls);
        let ets_global = ClassId::new(m.classes.len() as u32);
        m.classes.push(g_data);

        let (_drv, p_drv, b_drv) = add_static_arkts_test_method(
            &mut m,
            ets_global,
            "drive256Chain",
            FunctionKind::Function,
            Modifiers::PUBLIC.union(Modifiers::STATIC),
            vec![
                Ty::Static(StaticTy::Reference(chain_classes[0])),
                Ty::Static(StaticTy::Reference(u_cls)),
                Ty::Static(StaticTy::Reference(chain_classes[CHAIN_LEN - 1])),
            ],
            Some(Ty::Static(StaticTy::Void)),
            true,
        );
        let b_drv = b_drv.expect("driver");
        let ping_sym = m.sym.intern("ping");

        let emit_call = |m: &mut Module, op: Op| -> InstId {
            let iid = InstId::new(m.insts.len() as u32);
            let vid = ValueId::new(m.values.len() as u32);
            m.insts.push(Inst {
                op,
                result: Some(vid),
                block: b_drv,
                loc: None,
            });
            m.values.push(Value {
                def: ValueDef::Inst(iid),
                ty: Ty::Static(StaticTy::Void),
            });
            m.block_mut(b_drv).expect("block").insts.push(iid);
            iid
        };

        let single_byname = emit_call(
            &mut m,
            Op::EtsCallByName {
                receiver: p_drv[0],
                method: ping_sym,
                args: Box::new([]),
            },
        );
        let union_byname = emit_call(
            &mut m,
            Op::EtsCallByName {
                receiver: p_drv[1],
                method: ping_sym,
                args: Box::new([]),
            },
        );
        let leaf_byname = emit_call(
            &mut m,
            Op::EtsCallByName {
                receiver: p_drv[2],
                method: ping_sym,
                args: Box::new([]),
            },
        );
        let virt_calls = root_ping_callee.map(|cal| {
            (
                emit_call(
                    &mut m,
                    Op::CallVirt {
                        callee: cal,
                        receiver: p_drv[0],
                        args: Box::new([]),
                    },
                ),
                emit_call(
                    &mut m,
                    Op::CallVirt {
                        callee: cal,
                        receiver: p_drv[1],
                        args: Box::new([]),
                    },
                ),
            )
        });
        emit_void(&mut m, b_drv, Op::Return { value: None });

        let verify = erek_ir::verify_module(&m);
        assert!(verify.is_ok(), "valid IR: {:?}", verify.errors);

        crate::callgraph::reset_pers_bitset_arena_stats();
        let cg = CallGraph::build(&m);
        let peak_arena_nodes = crate::callgraph::peak_pers_bitset_arena_nodes();
        expected_funcs.sort();

        match mode {
            ChainMode::ZeroMatchingMethods => {
                for call_iid in [single_byname, union_byname, leaf_byname] {
                    let e = cg.edge_at(call_iid).expect("zero-method edge");
                    assert_eq!(e.targets, CallTargets::UnknownCallees);
                    assert!(!e.resolution_complete);
                }
            }
            ChainMode::RootInterfaceOnlyDefault
            | ChainMode::EveryLevelDistinctDefault
            | ChainMode::EveryLevelSubInterfaceOverride => {
                let expected_leaf = *expected_funcs.last().expect("leaf provider");
                for call_iid in [single_byname, union_byname] {
                    let e = cg.edge_at(call_iid).expect("cone default-iface edge");
                    assert_eq!(e.targets, CallTargets::Resolved(expected_funcs.clone()));
                    assert!(!e.resolution_complete);
                }
                if let Some((single_virt, union_virt)) = virt_calls {
                    let e_sv = cg.edge_at(single_virt).expect("single CallVirt");
                    assert_eq!(e_sv.targets, CallTargets::Resolved(expected_funcs.clone()));
                    assert!(!e_sv.resolution_complete);
                    let e_uv = cg.edge_at(union_virt).expect("union CallVirt");
                    assert_eq!(e_uv.targets, CallTargets::Resolved(expected_funcs.clone()));
                    assert!(!e_uv.resolution_complete);
                }
                if matches!(mode, ChainMode::EveryLevelSubInterfaceOverride) {
                    assert!(
                        peak_arena_nodes > 0 && peak_arena_nodes <= 8_192,
                        "256-class overriding chain PersBitSetArena node count {peak_arena_nodes} must stay O(N log N)"
                    );
                }
                let e_leaf = cg.edge_at(leaf_byname).expect("final leaf C255 edge");
                assert_eq!(e_leaf.targets, CallTargets::Resolved(vec![expected_leaf]));
                assert!(e_leaf.resolution_complete);
            }
        }
    }
}

#[test]
fn programmatic_descriptor_only_union_class_recognized_across_cha_rung1_pta_and_subtype_helper() {
    use crate::callgraph::is_static_subtype_of;
    use crate::dataflow::alias::Rung1AliasOracle;
    use crate::dataflow::pta::{PtaConfig, Rung2AliasOracle, analyze};
    use erek_ir::function::{Inst, Value};
    use erek_ir::module::{ClassData, ClassRole, Dialect, FuncRole, SourceLang};
    use erek_ir::ty::{StaticTy, Ty};

    let mut m = Module::with_dialect(Dialect::StaticArkTS);
    // Deliberately leave `ClassData::static_type` at its default `Nominal(Regular)` on EVERY class!
    let push_desc_only_cls = |m: &mut Module,
                              desc: &str,
                              modifiers: Modifiers,
                              role: ClassRole,
                              super_class: Option<ClassId>| {
        let cid = ClassId::new(m.classes.len() as u32);
        let sym = m.sym.intern(desc);
        let mut cls = ClassData::new(sym, sym);
        cls.modifiers = modifiers;
        cls.source_lang = SourceLang::ArkTS;
        cls.role = role;
        cls.super_class = super_class;
        assert!(cls.static_type.is_default_regular());
        m.classes.push(cls);
        cid
    };

    let obj_cls = push_desc_only_cls(
        &mut m,
        "Lstd/core/Object;",
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        ClassRole::Normal,
        None,
    );
    let cat_cls = push_desc_only_cls(
        &mut m,
        "Lpkg/Cat;",
        Modifiers::PUBLIC.union(Modifiers::FINAL),
        ClassRole::Normal,
        Some(obj_cls),
    );
    let dog_cls = push_desc_only_cls(
        &mut m,
        "Lpkg/Dog;",
        Modifiers::PUBLIC.union(Modifiers::FINAL),
        ClassRole::Normal,
        Some(obj_cls),
    );
    let wolf_cls = push_desc_only_cls(
        &mut m,
        "Lpkg/Wolf;",
        Modifiers::PUBLIC.union(Modifiers::FINAL),
        ClassRole::Normal,
        Some(obj_cls),
    );
    let u_cat_dog = push_desc_only_cls(
        &mut m,
        "{ULpkg/Cat;Lpkg/Dog;}",
        Modifiers::EXTERNAL,
        ClassRole::Normal,
        None,
    );
    let ets_global = push_desc_only_cls(
        &mut m,
        "LETSGLOBAL;",
        Modifiers::PUBLIC,
        ClassRole::Global,
        Some(obj_cls),
    );

    let (cat_speak, _, b_cat) = add_static_arkts_test_method(
        &mut m,
        cat_cls,
        "speak",
        FunctionKind::Function,
        Modifiers::PUBLIC,
        Vec::new(),
        Some(Ty::Static(StaticTy::Void)),
        true,
    );
    emit_void(
        &mut m,
        b_cat.expect("Cat::speak"),
        Op::Return { value: None },
    );

    let (dog_speak, _, b_dog) = add_static_arkts_test_method(
        &mut m,
        dog_cls,
        "speak",
        FunctionKind::Function,
        Modifiers::PUBLIC,
        Vec::new(),
        Some(Ty::Static(StaticTy::Void)),
        true,
    );
    emit_void(
        &mut m,
        b_dog.expect("Dog::speak"),
        Op::Return { value: None },
    );

    let (_wolf_speak, _, b_wolf) = add_static_arkts_test_method(
        &mut m,
        wolf_cls,
        "speak",
        FunctionKind::Function,
        Modifiers::PUBLIC,
        Vec::new(),
        Some(Ty::Static(StaticTy::Void)),
        true,
    );
    emit_void(
        &mut m,
        b_wolf.expect("Wolf::speak"),
        Op::Return { value: None },
    );

    // Public standalone `is_static_subtype_of` recognizes descriptor-only `{U...}` union & `ObjectRoot`.
    assert!(is_static_subtype_of(&m, cat_cls, u_cat_dog));
    assert!(is_static_subtype_of(&m, dog_cls, u_cat_dog));
    assert!(!is_static_subtype_of(&m, wolf_cls, u_cat_dog));
    assert!(is_static_subtype_of(&m, u_cat_dog, obj_cls));

    let emit_val = |m: &mut Module, b: erek_ir::BlockId, op: Op, ty: Ty| -> (InstId, ValueId) {
        let iid = InstId::new(m.insts.len() as u32);
        let vid = ValueId::new(m.values.len() as u32);
        m.insts.push(Inst {
            op,
            result: Some(vid),
            block: b,
            loc: None,
        });
        m.values.push(Value {
            def: ValueDef::Inst(iid),
            ty,
        });
        m.block_mut(b).expect("block").insts.push(iid);
        (iid, vid)
    };

    let (main_fid, p_main, b_main) = add_static_arkts_test_method(
        &mut m,
        ets_global,
        "func_main_0",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::STATIC),
        vec![Ty::Static(StaticTy::Reference(u_cat_dog))],
        Some(Ty::Static(StaticTy::Void)),
        true,
    );
    m.functions[main_fid.index()].role = FuncRole::ModuleInit;
    let b_main = b_main.expect("main");
    let speak_sym = m.sym.intern("speak");

    let (call_union_cha, _) = emit_val(
        &mut m,
        b_main,
        Op::EtsCallByName {
            receiver: p_main[0],
            method: speak_sym,
            args: Box::new([]),
        },
        Ty::Static(StaticTy::Void),
    );
    let (cat_site, v_cat) = emit_val(
        &mut m,
        b_main,
        Op::NewObject { class: cat_cls },
        Ty::Static(StaticTy::Reference(cat_cls)),
    );
    let (cat_cast_iid, v_cat_cast) = emit_val(
        &mut m,
        b_main,
        Op::CheckCast {
            val: v_cat,
            target: u_cat_dog,
            non_null: false,
        },
        Ty::Static(StaticTy::Reference(u_cat_dog)),
    );
    let (_wolf_site, v_wolf) = emit_val(
        &mut m,
        b_main,
        Op::NewObject { class: wolf_cls },
        Ty::Static(StaticTy::Reference(wolf_cls)),
    );
    let (wolf_cast_iid, v_wolf_cast) = emit_val(
        &mut m,
        b_main,
        Op::CheckCast {
            val: v_wolf,
            target: u_cat_dog,
            non_null: false,
        },
        Ty::Static(StaticTy::Reference(u_cat_dog)),
    );
    emit_void(&mut m, b_main, Op::Return { value: None });

    let verify = erek_ir::verify_module(&m);
    assert!(verify.is_ok(), "valid IR: {:?}", verify.errors);

    let base_cg = CallGraph::build(&m);
    let e_cha = base_cg.edge_at(call_union_cha).expect("union CHA edge");
    assert_eq!(
        e_cha.targets,
        CallTargets::Resolved(vec![cat_speak, dog_speak])
    );
    assert!(e_cha.resolution_complete);

    let rung1 = Rung1AliasOracle::new(&m, &base_cg);
    assert_eq!(
        rung1.query(v_cat_cast, cat_cast_iid).sites.as_slice(),
        &[cat_site]
    );
    assert!(rung1.query(v_wolf_cast, wolf_cast_iid).sites.is_empty());

    let pta_parts = analyze(&m, &base_cg, &PtaConfig::default()).into_parts();
    let rung2 = Rung2AliasOracle::new(&m, pta_parts.tables, pta_parts.stats);
    assert_eq!(
        rung2.query(v_cat_cast, cat_cast_iid).sites.as_slice(),
        &[cat_site]
    );
    assert!(rung2.query(v_wolf_cast, wolf_cast_iid).sites.is_empty());
}

#[test]
fn shared_static_type_index_pointer_identity_and_bounded_expanded_union_cache() {
    use std::sync::Arc;

    use crate::callgraph::{
        ClassHierarchyIndex, MAX_CACHED_EXPANDED_UNION_ARMS, ReactiveModelIndex,
    };
    use crate::dataflow::alias::Rung1AliasOracle;
    use crate::dataflow::lex_env::StaticLexEnvIndex;
    use crate::dataflow::pta::{PtaConfig, analyze};
    use crate::module_link::ModuleLinkTable;
    use erek_ir::function::{Inst, Value};
    use erek_ir::module::{
        ClassData, ClassRole, Dialect, FuncRole, SourceLang, StaticClassType, StaticNominalRole,
    };
    use erek_ir::ty::{StaticTy, Ty};

    const PREFIX_UNIONS: usize = 300;

    let mut m = Module::with_dialect(Dialect::StaticArkTS);
    let obj_sym = m.sym.intern("Lstd/core/Object;");
    let mut obj_data = ClassData::new(obj_sym, obj_sym);
    obj_data.modifiers = Modifiers::PUBLIC.union(Modifiers::EXTERNAL);
    obj_data.source_lang = SourceLang::ArkTS;
    obj_data.static_type = StaticClassType::Nominal(StaticNominalRole::ObjectRoot);
    let obj_cls = ClassId::new(0);
    m.classes.push(obj_data);

    let mut arm_classes = Vec::with_capacity(PREFIX_UNIONS + 1);
    let mut arm_funcs = Vec::with_capacity(PREFIX_UNIONS + 1);
    for i in 0..=PREFIX_UNIONS {
        let desc = format!("Lpkg/A{i};");
        let sym = m.sym.intern(&desc);
        let mut cls = ClassData::new(sym, sym);
        cls.modifiers = Modifiers::PUBLIC.union(Modifiers::FINAL);
        cls.source_lang = SourceLang::ArkTS;
        cls.super_class = Some(obj_cls);
        let cid = ClassId::new(m.classes.len() as u32);
        m.classes.push(cls);
        let (fid, _, bb) = add_static_arkts_test_method(
            &mut m,
            cid,
            "ping",
            FunctionKind::Function,
            Modifiers::PUBLIC,
            Vec::new(),
            Some(Ty::Static(StaticTy::Void)),
            true,
        );
        emit_void(&mut m, bb.expect("body"), Op::Return { value: None });
        arm_classes.push(cid);
        arm_funcs.push(fid);
    }

    // Chained prefix unions `U_1 = A_0 | A_1`, `U_k = U_{k-1} | A_k` (`k = 1..=300`):
    // uncached prefix arm total is `2 + 3 + ... + 301 = 45,450 > MAX_CACHED_EXPANDED_UNION_ARMS` (`32,768`).
    let mut union_classes = Vec::with_capacity(PREFIX_UNIONS);
    for k in 1..=PREFIX_UNIONS {
        let udesc = format!("{{UPrefix{k}}}");
        let usym = m.sym.intern(&udesc);
        let mut ucls = ClassData::new(usym, usym);
        ucls.modifiers = Modifiers::EXTERNAL;
        ucls.source_lang = SourceLang::ArkTS;
        let lhs = if k == 1 {
            Ty::Static(StaticTy::Reference(arm_classes[0]))
        } else {
            Ty::Static(StaticTy::Reference(union_classes[k - 2]))
        };
        ucls.static_type = StaticClassType::Union {
            members: Box::new([lhs, Ty::Static(StaticTy::Reference(arm_classes[k]))]),
        };
        let ucid = ClassId::new(m.classes.len() as u32);
        m.classes.push(ucls);
        union_classes.push(ucid);
    }

    let g_sym = m.sym.intern("LETSGLOBAL;");
    let mut g_data = ClassData::new(g_sym, g_sym);
    g_data.modifiers = Modifiers::PUBLIC;
    g_data.role = ClassRole::Global;
    g_data.source_lang = SourceLang::ArkTS;
    g_data.super_class = Some(obj_cls);
    let ets_global = ClassId::new(m.classes.len() as u32);
    m.classes.push(g_data);

    let param_tys: Vec<Ty> = union_classes
        .iter()
        .map(|&ucid| Ty::Static(StaticTy::Reference(ucid)))
        .collect();
    let (main_fid, p_main, b_main) = add_static_arkts_test_method(
        &mut m,
        ets_global,
        "func_main_0",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::STATIC),
        param_tys,
        Some(Ty::Static(StaticTy::Void)),
        true,
    );
    m.functions[main_fid.index()].role = FuncRole::ModuleInit;
    let b_main = b_main.expect("main");
    let ping_sym = m.sym.intern("ping");

    let mut calls = Vec::with_capacity(PREFIX_UNIONS);
    for (idx, &p_val) in p_main.iter().enumerate() {
        let iid = InstId::new(m.insts.len() as u32);
        let vid = ValueId::new(m.values.len() as u32);
        m.insts.push(Inst {
            op: Op::EtsCallByName {
                receiver: p_val,
                method: ping_sym,
                args: Box::new([]),
            },
            result: Some(vid),
            block: b_main,
            loc: None,
        });
        m.values.push(Value {
            def: ValueDef::Inst(iid),
            ty: Ty::Static(StaticTy::Void),
        });
        m.block_mut(b_main).expect("block").insts.push(iid);
        calls.push((idx + 1, iid));
    }
    emit_void(&mut m, b_main, Op::Return { value: None });

    let links = ModuleLinkTable::build(&m);
    let lex_env = StaticLexEnvIndex::build(&m, &links);
    let reactive = ReactiveModelIndex::from_es_accessors_only(&m, &links, &lex_env);
    let hierarchy = ClassHierarchyIndex::build_with_reactive(&m, &links, &reactive);

    for &(k, call_iid) in &calls {
        let inst = m.inst(call_iid).expect("call inst");
        let Op::EtsCallByName {
            receiver,
            method,
            args,
        } = &inst.op
        else {
            unreachable!();
        };
        let edge = hierarchy.resolve_ets_call_by_name(main_fid, *receiver, *method, args.len());
        assert_eq!(
            edge.targets,
            CallTargets::Resolved(arm_funcs[..=k].to_vec()),
            "prefix union U_{k} must resolve exact [A_0::ping .. A_{k}::ping]"
        );
        assert!(edge.resolution_complete);
    }

    let cached_arms = hierarchy.expanded_union_cached_arms();
    assert!(
        cached_arms > 0 && cached_arms <= MAX_CACHED_EXPANDED_UNION_ARMS,
        "expanded_union_cache retained {cached_arms} arms, exceeding cap {MAX_CACHED_EXPANDED_UNION_ARMS}"
    );

    // Determinism (`N20`) & `Arc<StaticTypeIndex>` pointer identity across CHA -> Rung 1 -> Rung 2 PTA!
    let base_cg = CallGraph::build_with_reactive(&m, &links, &reactive);
    let base_cg_second = CallGraph::build_with_reactive(&m, &links, &reactive);
    assert_eq!(base_cg, base_cg_second);

    let rung1 = Rung1AliasOracle::with_links(&m, &base_cg, &links, None);
    let refined_cg = CallGraph::refine_with_points_to(&m, &base_cg, &rung1);
    let pta_cg = analyze(&m, &base_cg, &PtaConfig::default())
        .into_parts()
        .graph;

    let base_st = base_cg.static_types(&m);
    assert!(
        Arc::ptr_eq(&base_st, rung1.static_types()),
        "Rung1AliasOracle must share CallGraph's Arc<StaticTypeIndex>"
    );
    assert!(
        Arc::ptr_eq(&base_st, &refined_cg.static_types(&m)),
        "refined CallGraph must preserve shared Arc<StaticTypeIndex>"
    );
    assert!(
        Arc::ptr_eq(&base_st, &pta_cg.static_types(&m)),
        "Pta co-evolved CallGraph must preserve shared Arc<StaticTypeIndex>"
    );
}

#[test]
fn cha_1024_provider_overriding_and_residual_tie_hierarchy_bounds_pers_bitset_arena() {
    use erek_ir::function::{Inst, Value};
    use erek_ir::module::{
        ClassData, ClassRole, Dialect, SourceLang, StaticClassType, StaticNominalRole,
    };
    use erek_ir::ty::{StaticTy, Ty};

    // Part A: 1,024-provider overriding & residual-tie hierarchy (`512` base interfaces +
    // `512` overriding sub-interfaces = `1,024` providers -> `w_len = 16`, `H = 4`),
    // including `24 > 16` distinct shadowed residual ties where each class directly
    // implements a shadowed `I_k` (`d = 0`) and reaches two overriding `ISub_k`, `ISub_{k+1}`
    // at `d = 1` via an intermediate carrier interface (`#146`).
    const PAIRS: usize = 512;
    const RESIDUAL_TIE_CLASSES: usize = 24;

    let mut m = Module::with_dialect(Dialect::StaticArkTS);
    let obj_sym = m.sym.intern("Lstd/core/Object;");
    let mut obj_data = ClassData::new(obj_sym, obj_sym);
    obj_data.modifiers = Modifiers::PUBLIC.union(Modifiers::EXTERNAL);
    obj_data.source_lang = SourceLang::ArkTS;
    obj_data.static_type = StaticClassType::Nominal(StaticNominalRole::ObjectRoot);
    let obj_cls = ClassId::new(0);
    m.classes.push(obj_data);

    let root_cone_sym = m.sym.intern("Lpkg/ConeBase;");
    let mut root_cone_cls = ClassData::new(root_cone_sym, root_cone_sym);
    root_cone_cls.modifiers = Modifiers::PUBLIC.union(Modifiers::ABSTRACT);
    root_cone_cls.source_lang = SourceLang::ArkTS;
    root_cone_cls.super_class = Some(obj_cls);
    let cone_base = ClassId::new(m.classes.len() as u32);
    m.classes.push(root_cone_cls);

    let mut base_ifaces = Vec::with_capacity(PAIRS);
    let mut sub_ifaces = Vec::with_capacity(PAIRS);
    let mut sub_funcs = Vec::with_capacity(PAIRS);

    for k in 0..PAIRS {
        let idesc = format!("Lpkg/I{k};");
        let isym = m.sym.intern(&idesc);
        let mut icls = ClassData::new(isym, isym);
        icls.modifiers = Modifiers::PUBLIC.union(Modifiers::INTERFACE);
        icls.source_lang = SourceLang::ArkTS;
        icls.super_class = Some(obj_cls);
        let icid = ClassId::new(m.classes.len() as u32);
        m.classes.push(icls);
        let (_, _, ibb) = add_static_arkts_test_method(
            &mut m,
            icid,
            "ping",
            FunctionKind::Function,
            Modifiers::PUBLIC,
            Vec::new(),
            Some(Ty::Static(StaticTy::Void)),
            true,
        );
        emit_void(
            &mut m,
            ibb.expect("base default"),
            Op::Return { value: None },
        );
        base_ifaces.push(icid);

        let sdesc = format!("Lpkg/ISub{k};");
        let ssym = m.sym.intern(&sdesc);
        let mut scls = ClassData::new(ssym, ssym);
        scls.modifiers = Modifiers::PUBLIC.union(Modifiers::INTERFACE);
        scls.source_lang = SourceLang::ArkTS;
        scls.super_class = Some(obj_cls);
        scls.interfaces = vec![icid];
        let scid = ClassId::new(m.classes.len() as u32);
        m.classes.push(scls);
        let (sfid, _, sbb) = add_static_arkts_test_method(
            &mut m,
            scid,
            "ping",
            FunctionKind::Function,
            Modifiers::PUBLIC,
            Vec::new(),
            Some(Ty::Static(StaticTy::Void)),
            true,
        );
        emit_void(
            &mut m,
            sbb.expect("sub default"),
            Op::Return { value: None },
        );
        sub_ifaces.push(scid);
        sub_funcs.push(sfid);
    }

    let mut chain_prev = cone_base;
    for (k, &sub_icid) in sub_ifaces.iter().enumerate() {
        let cdesc = format!("Lpkg/Leaf{k};");
        let csym = m.sym.intern(&cdesc);
        let mut ccls = ClassData::new(csym, csym);
        ccls.modifiers = Modifiers::PUBLIC;
        ccls.source_lang = SourceLang::ArkTS;
        ccls.super_class = Some(chain_prev);
        ccls.interfaces = vec![sub_icid];
        let ccid = ClassId::new(m.classes.len() as u32);
        m.classes.push(ccls);
        chain_prev = ccid;
    }

    // Add `24 > 16` distinct shadowed residual tie classes under `cone_base`:
    // `Tie_t` directly implements `I_{2*t}` (`d = 0`, shadowed!) and `Carrier_t`
    // (`d = 0`, no own `ping`), where `Carrier_t` extends `[ISub_{2*t+1}, ISub_{2*t}]`
    // (`d = 1`, `ISub_{2*t+1}` wins first-encountered BFS tie!).
    let mut tie_classes = Vec::with_capacity(RESIDUAL_TIE_CLASSES);
    for t in 0..RESIDUAL_TIE_CLASSES {
        let car_desc = format!("Lpkg/Carrier{t};");
        let car_sym = m.sym.intern(&car_desc);
        let mut car_cls = ClassData::new(car_sym, car_sym);
        car_cls.modifiers = Modifiers::PUBLIC.union(Modifiers::INTERFACE);
        car_cls.source_lang = SourceLang::ArkTS;
        car_cls.super_class = Some(obj_cls);
        car_cls.interfaces = vec![sub_ifaces[2 * t + 1], sub_ifaces[2 * t]];
        let car_cid = ClassId::new(m.classes.len() as u32);
        m.classes.push(car_cls);

        let tdesc = format!("Lpkg/Tie{t};");
        let tsym = m.sym.intern(&tdesc);
        let mut tcls = ClassData::new(tsym, tsym);
        tcls.modifiers = Modifiers::PUBLIC.union(Modifiers::FINAL);
        tcls.source_lang = SourceLang::ArkTS;
        tcls.super_class = Some(cone_base);
        tcls.interfaces = vec![base_ifaces[2 * t], car_cid];
        let tcid = ClassId::new(m.classes.len() as u32);
        m.classes.push(tcls);
        tie_classes.push((tcid, sub_funcs[2 * t + 1]));
    }

    let g_sym = m.sym.intern("LETSGLOBAL;");
    let mut g_data = ClassData::new(g_sym, g_sym);
    g_data.modifiers = Modifiers::PUBLIC;
    g_data.role = ClassRole::Global;
    g_data.source_lang = SourceLang::ArkTS;
    g_data.super_class = Some(obj_cls);
    let ets_global = ClassId::new(m.classes.len() as u32);
    m.classes.push(g_data);

    let mut drv_params = vec![Ty::Static(StaticTy::Reference(cone_base))];
    for &(tcid, _) in &tie_classes {
        drv_params.push(Ty::Static(StaticTy::Reference(tcid)));
    }
    let (_drv, p_drv, b_drv) = add_static_arkts_test_method(
        &mut m,
        ets_global,
        "drive1024",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::STATIC),
        drv_params,
        Some(Ty::Static(StaticTy::Void)),
        true,
    );
    let b_drv = b_drv.expect("driver");
    let ping_sym = m.sym.intern("ping");

    let emit_byname = |m: &mut Module, recv: ValueId| -> InstId {
        let iid = InstId::new(m.insts.len() as u32);
        let vid = ValueId::new(m.values.len() as u32);
        m.insts.push(Inst {
            op: Op::EtsCallByName {
                receiver: recv,
                method: ping_sym,
                args: Box::new([]),
            },
            result: Some(vid),
            block: b_drv,
            loc: None,
        });
        m.values.push(Value {
            def: ValueDef::Inst(iid),
            ty: Ty::Static(StaticTy::Void),
        });
        m.block_mut(b_drv).expect("block").insts.push(iid);
        iid
    };

    let cone_call = emit_byname(&mut m, p_drv[0]);
    let mut tie_calls = Vec::with_capacity(RESIDUAL_TIE_CLASSES);
    for (idx, &(_, expected_fid)) in tie_classes.iter().enumerate() {
        tie_calls.push((emit_byname(&mut m, p_drv[idx + 1]), expected_fid));
    }
    emit_void(&mut m, b_drv, Op::Return { value: None });

    crate::callgraph::reset_pers_bitset_arena_stats();
    let cg = CallGraph::build(&m);
    let peak_nodes = crate::callgraph::peak_pers_bitset_arena_nodes();

    // `1,024` providers (`H = 4`): persistent radix sharing keeps arena nodes
    // tightly bounded (`O(N log N) <= 20,000`), nowhere near `O(N²)` dense matrices.
    assert!(
        peak_nodes > 0 && peak_nodes <= 20_000,
        "1,024-provider PersBitSetArena node count {peak_nodes} must stay bounded O(N log N)"
    );

    let mut expected_all = sub_funcs.clone();
    expected_all.sort();
    let e_cone = cg.edge_at(cone_call).expect("1024-provider cone edge");
    assert_eq!(e_cone.targets, CallTargets::Resolved(expected_all));
    assert!(!e_cone.resolution_complete);

    for (tie_call, expected_fid) in tie_calls {
        let e_tie = cg.edge_at(tie_call).expect("residual tie edge");
        assert_eq!(e_tie.targets, CallTargets::Resolved(vec![expected_fid]));
        assert!(e_tie.resolution_complete);
    }

    // Part B: `num_providers <= 64` with `12 > 8` distinct shadowed residual tie
    // masks exercising `solve_residual_64_ties_ranked` (`#146`).
    let mut m64 = Module::with_dialect(Dialect::StaticArkTS);
    let obj_s = m64.sym.intern("Lstd/core/Object;");
    let mut obj_c = ClassData::new(obj_s, obj_s);
    obj_c.modifiers = Modifiers::PUBLIC.union(Modifiers::EXTERNAL);
    obj_c.source_lang = SourceLang::ArkTS;
    obj_c.static_type = StaticClassType::Nominal(StaticNominalRole::ObjectRoot);
    let obj64 = ClassId::new(0);
    m64.classes.push(obj_c);

    let root_s = m64.sym.intern("Lpkg/Root64;");
    let mut root_c = ClassData::new(root_s, root_s);
    root_c.modifiers = Modifiers::PUBLIC.union(Modifiers::ABSTRACT);
    root_c.source_lang = SourceLang::ArkTS;
    root_c.super_class = Some(obj64);
    let root64 = ClassId::new(1);
    m64.classes.push(root_c);

    let mut b64 = Vec::new();
    let mut s64 = Vec::new();
    let mut f64 = Vec::new();
    for k in 0..24 {
        let id = m64.sym.intern(&format!("Lpkg/J{k};"));
        let mut ic = ClassData::new(id, id);
        ic.modifiers = Modifiers::PUBLIC.union(Modifiers::INTERFACE);
        ic.source_lang = SourceLang::ArkTS;
        ic.super_class = Some(obj64);
        let icid = ClassId::new(m64.classes.len() as u32);
        m64.classes.push(ic);
        let (_, _, ib) = add_static_arkts_test_method(
            &mut m64,
            icid,
            "ping",
            FunctionKind::Function,
            Modifiers::PUBLIC,
            Vec::new(),
            Some(Ty::Static(StaticTy::Void)),
            true,
        );
        emit_void(&mut m64, ib.expect("body"), Op::Return { value: None });
        b64.push(icid);

        let sd = m64.sym.intern(&format!("Lpkg/JSub{k};"));
        let mut sc = ClassData::new(sd, sd);
        sc.modifiers = Modifiers::PUBLIC.union(Modifiers::INTERFACE);
        sc.source_lang = SourceLang::ArkTS;
        sc.super_class = Some(obj64);
        sc.interfaces = vec![icid];
        let scid = ClassId::new(m64.classes.len() as u32);
        m64.classes.push(sc);
        let (sfid, _, sb) = add_static_arkts_test_method(
            &mut m64,
            scid,
            "ping",
            FunctionKind::Function,
            Modifiers::PUBLIC,
            Vec::new(),
            Some(Ty::Static(StaticTy::Void)),
            true,
        );
        emit_void(&mut m64, sb.expect("body"), Op::Return { value: None });
        s64.push(scid);
        f64.push(sfid);
    }

    let mut expected64 = Vec::new();
    for t in 0..12 {
        let cd = m64.sym.intern(&format!("Lpkg/Car64_{t};"));
        let mut cc = ClassData::new(cd, cd);
        cc.modifiers = Modifiers::PUBLIC.union(Modifiers::INTERFACE);
        cc.source_lang = SourceLang::ArkTS;
        cc.super_class = Some(obj64);
        cc.interfaces = vec![s64[2 * t + 1], s64[2 * t]];
        let car_id = ClassId::new(m64.classes.len() as u32);
        m64.classes.push(cc);

        let td = m64.sym.intern(&format!("Lpkg/Impl64_{t};"));
        let mut tc = ClassData::new(td, td);
        tc.modifiers = Modifiers::PUBLIC.union(Modifiers::FINAL);
        tc.source_lang = SourceLang::ArkTS;
        tc.super_class = Some(root64);
        tc.interfaces = vec![b64[2 * t], car_id];
        m64.classes.push(tc);
        expected64.push(f64[2 * t + 1]);
    }
    expected64.sort();

    let gs64 = m64.sym.intern("LETSGLOBAL;");
    let mut gc64 = ClassData::new(gs64, gs64);
    gc64.modifiers = Modifiers::PUBLIC;
    gc64.role = ClassRole::Global;
    gc64.source_lang = SourceLang::ArkTS;
    gc64.super_class = Some(obj64);
    let eg64 = ClassId::new(m64.classes.len() as u32);
    m64.classes.push(gc64);

    let (_, p64, bb64) = add_static_arkts_test_method(
        &mut m64,
        eg64,
        "drive64",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::STATIC),
        vec![Ty::Static(StaticTy::Reference(root64))],
        Some(Ty::Static(StaticTy::Void)),
        true,
    );
    let bb64 = bb64.expect("body");
    let ps64 = m64.sym.intern("ping");
    let call64 = InstId::new(m64.insts.len() as u32);
    let vid64 = ValueId::new(m64.values.len() as u32);
    m64.insts.push(Inst {
        op: Op::EtsCallByName {
            receiver: p64[0],
            method: ps64,
            args: Box::new([]),
        },
        result: Some(vid64),
        block: bb64,
        loc: None,
    });
    m64.values.push(Value {
        def: ValueDef::Inst(call64),
        ty: Ty::Static(StaticTy::Void),
    });
    m64.block_mut(bb64).expect("block").insts.push(call64);
    emit_void(&mut m64, bb64, Op::Return { value: None });

    let cg64 = CallGraph::build(&m64);
    assert_eq!(
        cg64.edge_at(call64).expect("edge").targets,
        CallTargets::Resolved(expected64)
    );
}

#[test]
fn ets_null_value_singleton_heap_identity_aliases_across_instructions_and_1cfa_contexts() {
    use crate::dataflow::alias::Rung1AliasOracle;
    use crate::dataflow::heap::{
        DEFAULT_MAX_FIELD_CHAIN, FieldChain, FieldKey, HeapRef, Rung0AliasOracle, Tribool,
        UpdateKind, key_may_alias, update_kind,
    };
    use crate::dataflow::pta::{PtaConfig, Rung2AliasOracle, analyze};
    use erek_ir::PhiInput;
    use erek_ir::function::{Inst, Value};
    use erek_ir::module::{
        ClassData, ClassRole, Dialect, FuncRole, SourceLang, StaticClassType, StaticNominalRole,
    };
    use erek_ir::ty::{StaticTy, Ty};

    let mut m = Module::with_dialect(Dialect::StaticArkTS);
    let push_cls = |m: &mut Module,
                    desc: &str,
                    modifiers: Modifiers,
                    role: ClassRole,
                    static_type: StaticClassType,
                    super_class: Option<ClassId>| {
        let cid = ClassId::new(m.classes.len() as u32);
        let sym = m.sym.intern(desc);
        let mut cls = ClassData::new(sym, sym);
        cls.modifiers = modifiers;
        cls.source_lang = SourceLang::ArkTS;
        cls.role = role;
        cls.static_type = static_type;
        cls.super_class = super_class;
        m.classes.push(cls);
        cid
    };

    let obj_cls = push_cls(
        &mut m,
        "Lstd/core/Object;",
        Modifiers::PUBLIC,
        ClassRole::Normal,
        StaticClassType::Nominal(StaticNominalRole::ObjectRoot),
        None,
    );
    let null_cls = push_cls(
        &mut m,
        "Lstd/core/Null;",
        Modifiers::PUBLIC.union(Modifiers::FINAL),
        ClassRole::Normal,
        StaticClassType::Nominal(StaticNominalRole::NullType),
        Some(obj_cls),
    );
    let box_cls = push_cls(
        &mut m,
        "Lpkg/Box;",
        Modifiers::PUBLIC.union(Modifiers::FINAL),
        ClassRole::Normal,
        StaticClassType::Nominal(StaticNominalRole::Regular),
        Some(obj_cls),
    );
    let ets_global = push_cls(
        &mut m,
        "LETSGLOBAL;",
        Modifiers::PUBLIC,
        ClassRole::Global,
        StaticClassType::Nominal(StaticNominalRole::Regular),
        Some(obj_cls),
    );

    let emit_val = |m: &mut Module, b: erek_ir::BlockId, op: Op, ty: Ty| -> (InstId, ValueId) {
        let iid = InstId::new(m.insts.len() as u32);
        let vid = ValueId::new(m.values.len() as u32);
        m.insts.push(Inst {
            op,
            result: Some(vid),
            block: b,
            loc: None,
        });
        m.values.push(Value {
            def: ValueDef::Inst(iid),
            ty,
        });
        m.block_mut(b).expect("block").insts.push(iid);
        (iid, vid)
    };

    // Helper `makeNull()` called from two distinct `1-CFA` call sites (`#146`).
    let (make_null_fn, _, b_helper) = add_static_arkts_test_method(
        &mut m,
        ets_global,
        "makeNull",
        FunctionKind::Function,
        Modifiers::PRIVATE.union(Modifiers::STATIC),
        Vec::new(),
        Some(Ty::Static(StaticTy::Reference(null_cls))),
        true,
    );
    let b_helper = b_helper.expect("helper");
    let (canon_null_iid, v_helper_null) = emit_val(
        &mut m,
        b_helper,
        Op::EtsNullValue,
        Ty::Static(StaticTy::Reference(null_cls)),
    );
    emit_void(
        &mut m,
        b_helper,
        Op::Return {
            value: Some(v_helper_null),
        },
    );

    let (main_fid, p_main, b_entry) = add_static_arkts_test_method(
        &mut m,
        ets_global,
        "func_main_0",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::STATIC),
        vec![Ty::Static(StaticTy::U1)],
        Some(Ty::Static(StaticTy::Void)),
        true,
    );
    m.functions[main_fid.index()].role = FuncRole::ModuleInit;
    let b_entry = b_entry.expect("entry");
    let b_then = add_block(&mut m, main_fid);
    let b_else = add_block(&mut m, main_fid);
    let b_join = add_block(&mut m, main_fid);

    let (null_iid_a, v_null_a) = emit_val(
        &mut m,
        b_entry,
        Op::EtsNullValue,
        Ty::Static(StaticTy::Reference(null_cls)),
    );
    let (null_iid_b, v_null_b) = emit_val(
        &mut m,
        b_entry,
        Op::EtsNullValue,
        Ty::Static(StaticTy::Reference(obj_cls)),
    );
    assert_ne!(canon_null_iid, null_iid_a);
    assert_ne!(null_iid_a, null_iid_b);

    let (_, v_ctx1) = emit_val(
        &mut m,
        b_entry,
        Op::CallStatic {
            callee: make_null_fn,
            args: Box::new([]),
        },
        Ty::Static(StaticTy::Reference(null_cls)),
    );
    let (_, v_ctx2) = emit_val(
        &mut m,
        b_entry,
        Op::CallStatic {
            callee: make_null_fn,
            args: Box::new([]),
        },
        Ty::Static(StaticTy::Reference(null_cls)),
    );
    let (box_site, v_box) = emit_val(
        &mut m,
        b_entry,
        Op::NewObject { class: box_cls },
        Ty::Static(StaticTy::Reference(box_cls)),
    );
    let payload_sym = m.sym.intern("payload");
    let other_sym = m.sym.intern("other");

    // Store `v_box` onto `v_null_a.payload` and read `v_ctx2.payload` across `1-CFA` contexts.
    emit_void(
        &mut m,
        b_entry,
        Op::EtsStoreByName {
            obj: v_null_a,
            field: payload_sym,
            val: v_box,
        },
    );
    let (load_cross_ctx_iid, v_loaded_cross_ctx) = emit_val(
        &mut m,
        b_entry,
        Op::EtsLoadByName {
            obj: v_ctx2,
            field: payload_sym,
        },
        Ty::Static(StaticTy::Reference(obj_cls)),
    );

    emit_void(
        &mut m,
        b_entry,
        Op::CondBranch {
            cond: p_main[0],
            true_dest: b_then,
            false_dest: b_else,
        },
    );
    link(&mut m, b_entry, b_then);
    link(&mut m, b_entry, b_else);

    emit_void(&mut m, b_then, Op::Branch { dest: b_join });
    emit_void(&mut m, b_else, Op::Branch { dest: b_join });
    link(&mut m, b_then, b_join);
    link(&mut m, b_else, b_join);

    let (phi_iid, v_phi_box_or_null) = emit_val(
        &mut m,
        b_join,
        Op::Phi {
            entries: vec![
                PhiInput::normal(b_then, v_box),
                PhiInput::normal(b_else, v_null_b),
            ],
        },
        Ty::Static(StaticTy::Reference(obj_cls)),
    );
    let ret_iid = InstId::new(m.insts.len() as u32);
    emit_void(&mut m, b_join, Op::Return { value: None });

    let verify = erek_ir::verify_module(&m);
    assert!(verify.is_ok(), "valid IR: {:?}", verify.errors);

    let chain_payload =
        FieldChain::new().pushed(FieldKey::Named(payload_sym), DEFAULT_MAX_FIELD_CHAIN);
    let chain_other = FieldChain::new().pushed(FieldKey::Named(other_sym), DEFAULT_MAX_FIELD_CHAIN);

    let base_cg = CallGraph::build(&m);
    let rung0 = Rung0AliasOracle::new(&m);
    let rung1 = Rung1AliasOracle::new(&m, &base_cg);
    let pta_parts = analyze(&m, &base_cg, &PtaConfig::default()).into_parts();
    let rung2 = Rung2AliasOracle::new(&m, pta_parts.tables, pta_parts.stats);

    // Rung 0: direct `EtsNullValue` loads (`v_null_a`, `v_null_b`, `v_helper_null`) unify onto `canon_null_iid`.
    for v_null in [v_null_a, v_null_b, v_helper_null] {
        let info0 = rung0.site_info_at(v_null, ret_iid);
        assert_eq!(info0.sites.as_slice(), &[canon_null_iid]);
        assert!(!info0.has_unknown);
        assert!(
            info0.has_phi,
            "EtsNullValue must force weak updates via has_phi"
        );
        assert_eq!(update_kind(&info0), UpdateKind::Weak);
    }
    let r0_ref_a = HeapRef {
        sites: rung0.site_info_at(v_null_a, ret_iid).sites,
        fields: chain_payload.clone(),
    };
    let r0_ref_b = HeapRef {
        sites: rung0.site_info_at(v_null_b, ret_iid).sites,
        fields: chain_payload.clone(),
    };
    assert_eq!(key_may_alias(&r0_ref_a, &r0_ref_b), Tribool::True);

    // Rung 1 & Rung 2 PTA: all 4 loads (including cross-`1-CFA` `v_ctx1`, `v_ctx2`) unify onto `canon_null_iid`!
    for (label, infos, phi_sites, box_sites) in [
        (
            "Rung1",
            [
                rung1.site_info_at(v_null_a, ret_iid),
                rung1.site_info_at(v_null_b, ret_iid),
                rung1.site_info_at(v_ctx1, ret_iid),
                rung1.site_info_at(v_ctx2, ret_iid),
            ],
            rung1.site_info_at(v_phi_box_or_null, phi_iid).sites,
            rung1.site_info_at(v_box, ret_iid).sites,
        ),
        (
            "Rung2",
            [
                rung2.site_info_at(v_null_a, ret_iid),
                rung2.site_info_at(v_null_b, ret_iid),
                rung2.site_info_at(v_ctx1, ret_iid),
                rung2.site_info_at(v_ctx2, ret_iid),
            ],
            rung2.site_info_at(v_phi_box_or_null, phi_iid).sites,
            rung2.site_info_at(v_box, ret_iid).sites,
        ),
    ] {
        for info in &infos {
            assert_eq!(
                info.sites.as_slice(),
                &[canon_null_iid],
                "{label} canonical null site"
            );
            assert!(!info.has_unknown, "{label} EtsNullValue has_unknown");
            assert!(info.has_phi, "{label} EtsNullValue must force weak updates");
            assert_eq!(
                update_kind(info),
                UpdateKind::Weak,
                "{label} UpdateKind::Weak"
            );
        }
        for i in 0..infos.len() {
            for j in 0..infos.len() {
                let ha = HeapRef {
                    sites: infos[i].sites.clone(),
                    fields: chain_payload.clone(),
                };
                let hb = HeapRef {
                    sites: infos[j].sites.clone(),
                    fields: chain_payload.clone(),
                };
                assert_eq!(
                    key_may_alias(&ha, &hb),
                    Tribool::True,
                    "{label} pair ({i}, {j}) must alias as identical process-wide Null singleton"
                );
            }
        }
        let h_null_payload = HeapRef {
            sites: infos[0].sites.clone(),
            fields: chain_payload.clone(),
        };
        let h_null_other = HeapRef {
            sites: infos[1].sites.clone(),
            fields: chain_other.clone(),
        };
        let h_phi_payload = HeapRef {
            sites: phi_sites,
            fields: chain_payload.clone(),
        };
        let h_box_payload = HeapRef {
            sites: box_sites,
            fields: chain_payload.clone(),
        };
        assert_eq!(
            key_may_alias(&h_null_payload, &h_null_other),
            Tribool::False
        );
        assert_eq!(
            key_may_alias(&h_null_payload, &h_phi_payload),
            Tribool::Unknown
        );
        assert_eq!(
            key_may_alias(&h_null_payload, &h_box_payload),
            Tribool::False
        );
    }

    // Rung 2 PTA shares `ObjLoc::Site(canon_null_iid, PackedCtx::NONE)` across instructions and `1-CFA` contexts.
    let cross_ans = rung2.query(v_loaded_cross_ctx, load_cross_ctx_iid);
    assert_eq!(cross_ans.sites.as_slice(), &[box_site]);
    assert!(!cross_ans.has_unknown);
}

#[test]
fn external_std_core_null_as_field_load_receiver_preserves_incompleteness() {
    use crate::dataflow::alias::Rung1AliasOracle;
    use crate::dataflow::pta::{PtaConfig, analyze};
    use erek_ir::function::{Inst, Value};
    use erek_ir::module::{
        ClassData, ClassRole, Dialect, FieldData, FuncRole, SourceLang, StaticClassType,
        StaticNominalRole,
    };
    use erek_ir::ty::{StaticTy, Ty};
    use erek_ir::{FieldId, PhiInput};

    let mut m = Module::with_dialect(Dialect::StaticArkTS);
    let push_cls = |m: &mut Module,
                    desc: &str,
                    modifiers: Modifiers,
                    role: ClassRole,
                    static_type: StaticClassType,
                    super_class: Option<ClassId>| {
        let cid = ClassId::new(m.classes.len() as u32);
        let sym = m.sym.intern(desc);
        let mut cls = ClassData::new(sym, sym);
        cls.modifiers = modifiers;
        cls.source_lang = SourceLang::ArkTS;
        cls.role = role;
        cls.static_type = static_type;
        cls.super_class = super_class;
        m.classes.push(cls);
        cid
    };

    let obj_cls = push_cls(
        &mut m,
        "Lstd/core/Object;",
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        ClassRole::Normal,
        StaticClassType::Nominal(StaticNominalRole::ObjectRoot),
        None,
    );
    let ext_null_cls = push_cls(
        &mut m,
        "Lstd/core/Null;",
        Modifiers::PUBLIC
            .union(Modifiers::FINAL)
            .union(Modifiers::EXTERNAL),
        ClassRole::Normal,
        StaticClassType::Nominal(StaticNominalRole::NullType),
        Some(obj_cls),
    );
    let svc_cls = push_cls(
        &mut m,
        "Lpkg/Svc;",
        Modifiers::PUBLIC,
        ClassRole::Normal,
        StaticClassType::Nominal(StaticNominalRole::Regular),
        Some(obj_cls),
    );
    let holder_cls = push_cls(
        &mut m,
        "Lpkg/Holder;",
        Modifiers::PUBLIC.union(Modifiers::FINAL),
        ClassRole::Normal,
        StaticClassType::Nominal(StaticNominalRole::Regular),
        Some(obj_cls),
    );
    let svc_sym = m.sym.intern("svc");
    let run_sym = m.sym.intern("run");
    m.classes[holder_cls.index()].fields.push(FieldData {
        name: svc_sym,
        ty: Ty::Static(StaticTy::Reference(obj_cls)),
        modifiers: Modifiers::PUBLIC,
        initial_value: None,
        annotations: Vec::new(),
    });
    let svc_fid = FieldId::new(0);

    let (svc_run, _, b_run) = add_static_arkts_test_method(
        &mut m,
        svc_cls,
        "run",
        FunctionKind::Function,
        Modifiers::PUBLIC,
        Vec::new(),
        Some(Ty::Static(StaticTy::Void)),
        true,
    );
    emit_void(&mut m, b_run.expect("Svc::run"), Op::Return { value: None });

    let ets_global = push_cls(
        &mut m,
        "LETSGLOBAL;",
        Modifiers::PUBLIC,
        ClassRole::Global,
        StaticClassType::Nominal(StaticNominalRole::Regular),
        Some(obj_cls),
    );

    let emit_val = |m: &mut Module, b: erek_ir::BlockId, op: Op, ty: Ty| -> (InstId, ValueId) {
        let iid = InstId::new(m.insts.len() as u32);
        let vid = ValueId::new(m.values.len() as u32);
        m.insts.push(Inst {
            op,
            result: Some(vid),
            block: b,
            loc: None,
        });
        m.values.push(Value {
            def: ValueDef::Inst(iid),
            ty,
        });
        m.block_mut(b).expect("block").insts.push(iid);
        (iid, vid)
    };

    let (main_fid, p_main, b_entry) = add_static_arkts_test_method(
        &mut m,
        ets_global,
        "func_main_0",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::STATIC),
        vec![Ty::Static(StaticTy::U1)],
        Some(Ty::Static(StaticTy::Void)),
        true,
    );
    m.functions[main_fid.index()].role = FuncRole::ModuleInit;
    let b_entry = b_entry.expect("entry");
    let b_then = add_block(&mut m, main_fid);
    let b_else = add_block(&mut m, main_fid);
    let b_join = add_block(&mut m, main_fid);

    let (_, h_obj) = emit_val(
        &mut m,
        b_entry,
        Op::NewObject { class: holder_cls },
        Ty::Static(StaticTy::Reference(holder_cls)),
    );
    let (_, v_svc) = emit_val(
        &mut m,
        b_entry,
        Op::NewObject { class: svc_cls },
        Ty::Static(StaticTy::Reference(svc_cls)),
    );
    let (_, v_null) = emit_val(
        &mut m,
        b_entry,
        Op::EtsNullValue,
        Ty::Static(StaticTy::Reference(ext_null_cls)),
    );
    emit_void(
        &mut m,
        b_entry,
        Op::StoreField {
            obj: h_obj,
            class: holder_cls,
            field: svc_fid,
            val: v_svc,
        },
    );
    emit_void(
        &mut m,
        b_entry,
        Op::StoreField {
            obj: h_obj,
            class: holder_cls,
            field: svc_fid,
            val: v_null,
        },
    );

    emit_void(
        &mut m,
        b_entry,
        Op::CondBranch {
            cond: p_main[0],
            true_dest: b_then,
            false_dest: b_else,
        },
    );
    link(&mut m, b_entry, b_then);
    link(&mut m, b_entry, b_else);
    emit_void(&mut m, b_then, Op::Branch { dest: b_join });
    emit_void(&mut m, b_else, Op::Branch { dest: b_join });
    link(&mut m, b_then, b_join);
    link(&mut m, b_else, b_join);

    // `x = phi(new Holder(), EtsNullValue)` where `std.core.Null` is EXTERNAL (`#146`).
    let (_, x_recv) = emit_val(
        &mut m,
        b_join,
        Op::Phi {
            entries: vec![
                PhiInput::normal(b_then, h_obj),
                PhiInput::normal(b_else, v_null),
            ],
        },
        Ty::Static(StaticTy::Reference(obj_cls)),
    );

    let (_, y_byname) = emit_val(
        &mut m,
        b_join,
        Op::EtsLoadByName {
            obj: x_recv,
            field: svc_sym,
        },
        Ty::Any,
    );
    let (call_from_byname_load, _) = emit_val(
        &mut m,
        b_join,
        Op::EtsCallByName {
            receiver: y_byname,
            method: run_sym,
            args: Box::new([]),
        },
        Ty::Any,
    );

    let (_, y_field) = emit_val(
        &mut m,
        b_join,
        Op::LoadField {
            obj: x_recv,
            class: holder_cls,
            field: svc_fid,
        },
        Ty::Static(StaticTy::Reference(obj_cls)),
    );
    let (call_from_field_load, _) = emit_val(
        &mut m,
        b_join,
        Op::EtsCallByName {
            receiver: y_field,
            method: run_sym,
            args: Box::new([]),
        },
        Ty::Any,
    );

    // Internal `h_obj` alone keeps nullable field VALUE sealing intact (`Holder` is internal!).
    let (_, y_internal_holder) = emit_val(
        &mut m,
        b_join,
        Op::LoadField {
            obj: h_obj,
            class: holder_cls,
            field: svc_fid,
        },
        Ty::Static(StaticTy::Reference(svc_cls)),
    );
    let (call_internal_holder_virt, _) = emit_val(
        &mut m,
        b_join,
        Op::CallVirt {
            callee: svc_run,
            receiver: y_internal_holder,
            args: Box::new([]),
        },
        Ty::Static(StaticTy::Void),
    );
    emit_void(&mut m, b_join, Op::Return { value: None });

    let verify = erek_ir::verify_module(&m);
    assert!(verify.is_ok(), "valid IR: {:?}", verify.errors);

    let base_cg = CallGraph::build(&m);
    let rung1 = Rung1AliasOracle::new(&m, &base_cg);
    let r1_cg = CallGraph::refine_with_points_to(&m, &base_cg, &rung1);
    let pta_cg = analyze(&m, &base_cg, &PtaConfig::default())
        .into_parts()
        .graph;

    for (stage, cg) in [("CHA", &base_cg), ("Rung1", &r1_cg), ("PTA", &pta_cg)] {
        for open_call in [call_from_byname_load, call_from_field_load] {
            let e = cg
                .edge_at(open_call)
                .expect("external-null receiver load call");
            assert!(
                !e.resolution_complete,
                "{stage}: field/property load with external std.core.Null in receiver set must NOT be resolution_complete"
            );
        }
        let e_sealed = cg
            .edge_at(call_internal_holder_virt)
            .expect("internal Holder.svc CallVirt");
        assert_eq!(e_sealed.targets, CallTargets::Resolved(vec![svc_run]));
        assert!(
            e_sealed.resolution_complete,
            "{stage}: internal Holder receiver with nullable field value must stay sealed"
        );
    }
}

#[test]
fn standalone_and_callgraph_indexed_static_method_and_subtype_helpers_agree() {
    use crate::callgraph::{
        is_static_subtype_of, resolve_static_named_method_on_class,
        resolve_static_virtual_method_on_class,
    };
    use erek_ir::module::{
        ClassData, ClassRole, Dialect, SourceLang, StaticClassType, StaticNominalRole,
    };
    use erek_ir::ty::{StaticTy, Ty};

    let mut m = Module::with_dialect(Dialect::StaticArkTS);
    let push_cls = |m: &mut Module,
                    desc: &str,
                    modifiers: Modifiers,
                    super_class: Option<ClassId>,
                    interfaces: Vec<ClassId>| {
        let cid = ClassId::new(m.classes.len() as u32);
        let sym = m.sym.intern(desc);
        let mut cls = ClassData::new(sym, sym);
        cls.modifiers = modifiers;
        cls.source_lang = SourceLang::ArkTS;
        cls.role = ClassRole::Normal;
        cls.super_class = super_class;
        cls.interfaces = interfaces;
        m.classes.push(cls);
        cid
    };

    let obj_cls = push_cls(
        &mut m,
        "Lstd/core/Object;",
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        None,
        Vec::new(),
    );
    m.classes[obj_cls.index()].static_type =
        StaticClassType::Nominal(StaticNominalRole::ObjectRoot);

    let ia = push_cls(
        &mut m,
        "Lpkg/IA;",
        Modifiers::PUBLIC.union(Modifiers::INTERFACE),
        Some(obj_cls),
        Vec::new(),
    );
    let ib = push_cls(
        &mut m,
        "Lpkg/IB;",
        Modifiers::PUBLIC.union(Modifiers::INTERFACE),
        Some(obj_cls),
        vec![ia],
    );
    let isingle = push_cls(
        &mut m,
        "Lpkg/ISingle;",
        Modifiers::PUBLIC.union(Modifiers::INTERFACE),
        Some(obj_cls),
        Vec::new(),
    );
    let base_cls = push_cls(
        &mut m,
        "Lpkg/Base;",
        Modifiers::PUBLIC.union(Modifiers::ABSTRACT),
        Some(obj_cls),
        vec![isingle],
    );
    // External stub for `Lpkg/Sub;` placed BEFORE the concrete internal `Lpkg/Sub;` definition.
    let sub_ext_stub = push_cls(
        &mut m,
        "Lpkg/Sub;",
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        None,
        Vec::new(),
    );
    let sub_cls = push_cls(
        &mut m,
        "Lpkg/Sub;",
        Modifiers::PUBLIC.union(Modifiers::FINAL),
        Some(base_cls),
        vec![ia, ib],
    );

    let (ia_tag, _, b_ia) = add_static_arkts_test_method(
        &mut m,
        ia,
        "tag",
        FunctionKind::Function,
        Modifiers::PUBLIC,
        Vec::new(),
        Some(Ty::Static(StaticTy::Void)),
        true,
    );
    emit_void(&mut m, b_ia.expect("body"), Op::Return { value: None });

    let (ib_tag, _, b_ib) = add_static_arkts_test_method(
        &mut m,
        ib,
        "tag",
        FunctionKind::Function,
        Modifiers::PUBLIC,
        Vec::new(),
        Some(Ty::Static(StaticTy::Void)),
        true,
    );
    emit_void(&mut m, b_ib.expect("body"), Op::Return { value: None });

    let (isingle_solo, _, b_is) = add_static_arkts_test_method(
        &mut m,
        isingle,
        "solo",
        FunctionKind::Function,
        Modifiers::PUBLIC,
        Vec::new(),
        Some(Ty::Static(StaticTy::Void)),
        true,
    );
    emit_void(&mut m, b_is.expect("body"), Op::Return { value: None });

    let (base_inh, _, b_bi) = add_static_arkts_test_method(
        &mut m,
        base_cls,
        "inherited",
        FunctionKind::Function,
        Modifiers::PUBLIC,
        Vec::new(),
        Some(Ty::Static(StaticTy::Void)),
        true,
    );
    emit_void(&mut m, b_bi.expect("body"), Op::Return { value: None });

    let (base_abs, _, _) = add_static_arkts_test_method(
        &mut m,
        base_cls,
        "work",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::ABSTRACT),
        Vec::new(),
        Some(Ty::Static(StaticTy::Void)),
        false,
    );
    let (sub_work, _, b_sw) = add_static_arkts_test_method(
        &mut m,
        sub_cls,
        "work",
        FunctionKind::Function,
        Modifiers::PUBLIC,
        Vec::new(),
        Some(Ty::Static(StaticTy::Void)),
        true,
    );
    emit_void(&mut m, b_sw.expect("body"), Op::Return { value: None });

    let bound_cg = CallGraph::build(&m);
    let unbound_cg = CallGraph::empty();

    for &(lhs, rhs, expected) in &[
        (sub_cls, base_cls, true),
        (sub_ext_stub, base_cls, true),
        (sub_cls, ib, true),
        (sub_cls, ia, true),
        (base_cls, sub_cls, false),
        (ia, ib, false),
    ] {
        assert_eq!(is_static_subtype_of(&m, lhs, rhs), expected);
        assert_eq!(bound_cg.is_static_subtype_of(&m, lhs, rhs), expected);
        assert_eq!(unbound_cg.is_static_subtype_of(&m, lhs, rhs), expected);
    }

    let tag_sym = m.sym.intern("tag");
    let solo_sym = m.sym.intern("solo");
    let inh_sym = m.sym.intern("inherited");
    let work_sym = m.sym.intern("work");

    for &(cls, decl_callee, mname, expected) in &[
        (sub_cls, base_abs, work_sym, Some(sub_work)),
        (sub_ext_stub, base_abs, work_sym, Some(sub_work)),
        (sub_cls, base_inh, inh_sym, Some(base_inh)),
        (base_cls, base_abs, work_sym, None),
        (sub_cls, isingle_solo, solo_sym, Some(isingle_solo)),
        (sub_cls, ia_tag, tag_sym, Some(ib_tag)),
    ] {
        assert_eq!(
            resolve_static_virtual_method_on_class(&m, cls, decl_callee),
            expected
        );
        assert_eq!(
            bound_cg.resolve_static_virtual_method_on_class(&m, cls, decl_callee),
            expected
        );
        assert_eq!(
            unbound_cg.resolve_static_virtual_method_on_class(&m, cls, decl_callee),
            expected
        );

        assert_eq!(
            resolve_static_named_method_on_class(&m, cls, mname, Some(0)),
            expected
        );
        assert_eq!(
            bound_cg.resolve_static_named_method_on_class(&m, cls, mname, Some(0)),
            expected
        );
        assert_eq!(
            unbound_cg.resolve_static_named_method_on_class(&m, cls, mname, Some(0)),
            expected
        );
    }
}

#[test]
fn unbound_default_callgraph_reused_across_opposing_modules_never_cross_contaminates() {
    use crate::dataflow::alias::Rung1AliasOracle;
    use crate::dataflow::pta::{PtaConfig, Rung2AliasOracle, analyze};
    use erek_ir::function::{Inst, Value};
    use erek_ir::module::{
        ClassData, ClassRole, Dialect, FuncRole, SourceLang, StaticClassType, StaticNominalRole,
    };
    use erek_ir::ty::{StaticTy, Ty};

    // Build two distinct modules with the EXACT SAME `classes.len() == 4` and opposing
    // inheritance between `ClassId(1)` and `ClassId(2)` (`#146`).
    let build_opposing_module = |c1_extends_c2: bool| {
        let mut m = Module::with_dialect(Dialect::StaticArkTS);
        let push_cls = |m: &mut Module, desc: &str, role: ClassRole, sup: Option<ClassId>| {
            let cid = ClassId::new(m.classes.len() as u32);
            let sym = m.sym.intern(desc);
            let mut cls = ClassData::new(sym, sym);
            cls.modifiers = Modifiers::PUBLIC;
            cls.source_lang = SourceLang::ArkTS;
            cls.role = role;
            cls.super_class = sup;
            m.classes.push(cls);
            cid
        };
        let obj = push_cls(&mut m, "Lstd/core/Object;", ClassRole::Normal, None);
        m.classes[obj.index()].modifiers |= Modifiers::EXTERNAL;
        m.classes[obj.index()].static_type =
            StaticClassType::Nominal(StaticNominalRole::ObjectRoot);
        let c1 = push_cls(&mut m, "Lpkg/First;", ClassRole::Normal, Some(obj));
        let c2 = push_cls(&mut m, "Lpkg/Second;", ClassRole::Normal, Some(obj));
        if c1_extends_c2 {
            m.classes[c1.index()].super_class = Some(c2);
        } else {
            m.classes[c2.index()].super_class = Some(c1);
        }
        let ets_global = push_cls(&mut m, "LETSGLOBAL;", ClassRole::Global, Some(obj));

        let (main_fid, _, b_main) = add_static_arkts_test_method(
            &mut m,
            ets_global,
            "func_main_0",
            FunctionKind::Function,
            Modifiers::PUBLIC.union(Modifiers::STATIC),
            Vec::new(),
            Some(Ty::Static(StaticTy::Void)),
            true,
        );
        m.functions[main_fid.index()].role = FuncRole::ModuleInit;
        let b_main = b_main.expect("main");

        let emit_val = |m: &mut Module, op: Op, ty: Ty| -> (InstId, ValueId) {
            let iid = InstId::new(m.insts.len() as u32);
            let vid = ValueId::new(m.values.len() as u32);
            m.insts.push(Inst {
                op,
                result: Some(vid),
                block: b_main,
                loc: None,
            });
            m.values.push(Value {
                def: ValueDef::Inst(iid),
                ty,
            });
            m.block_mut(b_main).expect("block").insts.push(iid);
            (iid, vid)
        };

        let (c1_site, v_c1) = emit_val(
            &mut m,
            Op::NewObject { class: c1 },
            Ty::Static(StaticTy::Reference(c1)),
        );
        let (cast_c1_to_c2_iid, v_c1_as_c2) = emit_val(
            &mut m,
            Op::CheckCast {
                val: v_c1,
                target: c2,
                non_null: false,
            },
            Ty::Static(StaticTy::Reference(c2)),
        );
        let (c2_site, v_c2) = emit_val(
            &mut m,
            Op::NewObject { class: c2 },
            Ty::Static(StaticTy::Reference(c2)),
        );
        let (cast_c2_to_c1_iid, v_c2_as_c1) = emit_val(
            &mut m,
            Op::CheckCast {
                val: v_c2,
                target: c1,
                non_null: false,
            },
            Ty::Static(StaticTy::Reference(c1)),
        );
        emit_void(&mut m, b_main, Op::Return { value: None });

        (
            m,
            c1,
            c2,
            c1_site,
            c2_site,
            (cast_c1_to_c2_iid, v_c1_as_c2),
            (cast_c2_to_c1_iid, v_c2_as_c1),
        )
    };

    let (m_ab, ab_c1, ab_c2, ab_c1_site, _ab_c2_site, ab_c1_to_c2, ab_c2_to_c1) =
        build_opposing_module(true);
    let (m_ba, ba_c1, ba_c2, _ba_c1_site, ba_c2_site, ba_c1_to_c2, ba_c2_to_c1) =
        build_opposing_module(false);
    assert_eq!(m_ab.classes.len(), m_ba.classes.len());

    let shared_default_cg = CallGraph::default();
    assert!(shared_default_cg.bound_static_tables_for(&m_ab).is_none());
    assert!(shared_default_cg.bound_static_tables_for(&m_ba).is_none());

    // 1. Reusing `&shared_default_cg` across `m_ab` then `m_ba` in `Rung1AliasOracle` & `try_refine_with_points_to`.
    let r1_ab = Rung1AliasOracle::new(&m_ab, &shared_default_cg);
    assert_eq!(
        r1_ab.query(ab_c1_to_c2.1, ab_c1_to_c2.0).sites.as_slice(),
        &[ab_c1_site]
    );
    assert!(r1_ab.query(ab_c2_to_c1.1, ab_c2_to_c1.0).sites.is_empty());
    let _ref_ab =
        CallGraph::try_refine_with_points_to(&m_ab, &shared_default_cg, &r1_ab, None).expect("ok");

    // `shared_default_cg` must STILL remain unbound after `Rung1AliasOracle` and `try_refine_with_points_to`!
    assert!(shared_default_cg.bound_static_tables_for(&m_ab).is_none());

    let r1_ba = Rung1AliasOracle::new(&m_ba, &shared_default_cg);
    assert!(
        r1_ba.query(ba_c1_to_c2.1, ba_c1_to_c2.0).sites.is_empty(),
        "opposing hierarchy m_ba must NOT inherit m_ab's c1 <: c2 relation via CallGraph::default()"
    );
    assert_eq!(
        r1_ba.query(ba_c2_to_c1.1, ba_c2_to_c1.0).sites.as_slice(),
        &[ba_c2_site]
    );
    let _ref_ba =
        CallGraph::try_refine_with_points_to(&m_ba, &shared_default_cg, &r1_ba, None).expect("ok");

    // 2. Reusing `&shared_default_cg` across `m_ab` then `m_ba` in Rung-2 PTA `analyze`.
    let pta_ab = analyze(&m_ab, &shared_default_cg, &PtaConfig::default()).into_parts();
    let r2_ab = Rung2AliasOracle::new(&m_ab, pta_ab.tables, pta_ab.stats);
    assert_eq!(
        r2_ab.query(ab_c1_to_c2.1, ab_c1_to_c2.0).sites.as_slice(),
        &[ab_c1_site]
    );
    assert!(r2_ab.query(ab_c2_to_c1.1, ab_c2_to_c1.0).sites.is_empty());

    let pta_ba = analyze(&m_ba, &shared_default_cg, &PtaConfig::default()).into_parts();
    let r2_ba = Rung2AliasOracle::new(&m_ba, pta_ba.tables, pta_ba.stats);
    assert!(r2_ba.query(ba_c1_to_c2.1, ba_c1_to_c2.0).sites.is_empty());
    assert_eq!(
        r2_ba.query(ba_c2_to_c1.1, ba_c2_to_c1.0).sites.as_slice(),
        &[ba_c2_site]
    );

    // 3. Even if a bound `CallGraph` built for `m_ab` is queried against `m_ba`, snapshot mismatch prevents cross-contamination!
    let bound_ab = CallGraph::build(&m_ab);
    assert!(bound_ab.is_static_subtype_of(&m_ab, ab_c1, ab_c2));
    assert!(!bound_ab.is_static_subtype_of(&m_ba, ba_c1, ba_c2));
    assert!(bound_ab.is_static_subtype_of(&m_ba, ba_c2, ba_c1));
}

#[test]
fn external_super_ctor_rejects_non_this_receiver_and_extra_heap_arguments() {
    use crate::dataflow::pta::{PtaConfig, Rung2AliasOracle, analyze};
    use erek_ir::FieldId;
    use erek_ir::function::{Inst, Value};
    use erek_ir::module::{
        ClassData, ClassRole, Dialect, FieldData, FuncRole, SourceLang, StaticClassType,
        StaticNominalRole,
    };
    use erek_ir::ty::{StaticTy, Ty};

    #[derive(Clone, Copy, Debug)]
    enum SuperCtorShape {
        CleanThisAndScalar,
        NonThisReceiver,
        ThisPlusExtraHeapObj,
    }

    for shape in [
        SuperCtorShape::CleanThisAndScalar,
        SuperCtorShape::NonThisReceiver,
        SuperCtorShape::ThisPlusExtraHeapObj,
    ] {
        let mut m = Module::with_dialect(Dialect::StaticArkTS);
        let push_cls = |m: &mut Module,
                        desc: &str,
                        modifiers: Modifiers,
                        role: ClassRole,
                        sup: Option<ClassId>| {
            let cid = ClassId::new(m.classes.len() as u32);
            let sym = m.sym.intern(desc);
            let mut cls = ClassData::new(sym, sym);
            cls.modifiers = modifiers;
            cls.source_lang = SourceLang::ArkTS;
            cls.role = role;
            cls.super_class = sup;
            m.classes.push(cls);
            cid
        };

        let obj_cls = push_cls(
            &mut m,
            "Lstd/core/Object;",
            Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
            ClassRole::Normal,
            None,
        );
        m.classes[obj_cls.index()].static_type =
            StaticClassType::Nominal(StaticNominalRole::ObjectRoot);

        let ext_base = push_cls(
            &mut m,
            "Lext/ExtBase;",
            Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
            ClassRole::Normal,
            Some(obj_cls),
        );
        let svc_cls = push_cls(
            &mut m,
            "Lpkg/Svc;",
            Modifiers::PUBLIC,
            ClassRole::Normal,
            Some(obj_cls),
        );
        let box_cls = push_cls(
            &mut m,
            "Lpkg/ExtraBox;",
            Modifiers::PUBLIC.union(Modifiers::FINAL),
            ClassRole::Normal,
            Some(obj_cls),
        );
        let sub_cls = push_cls(
            &mut m,
            "Lpkg/Sub;",
            Modifiers::PUBLIC.union(Modifiers::FINAL),
            ClassRole::Normal,
            Some(ext_base),
        );
        let svc_sym = m.sym.intern("svc");
        let run_sym = m.sym.intern("run");
        m.classes[sub_cls.index()].fields.push(FieldData {
            name: svc_sym,
            ty: Ty::Static(StaticTy::Reference(obj_cls)),
            modifiers: Modifiers::PUBLIC,
            initial_value: None,
            annotations: Vec::new(),
        });
        let svc_fid = FieldId::new(0);

        let (svc_run, _, b_srun) = add_static_arkts_test_method(
            &mut m,
            svc_cls,
            "run",
            FunctionKind::Function,
            Modifiers::PUBLIC,
            Vec::new(),
            Some(Ty::Static(StaticTy::Void)),
            true,
        );
        emit_void(&mut m, b_srun.expect("body"), Op::Return { value: None });

        let ext_ctor_params = match shape {
            SuperCtorShape::CleanThisAndScalar => vec![Ty::Static(StaticTy::I32)],
            SuperCtorShape::NonThisReceiver => Vec::new(),
            SuperCtorShape::ThisPlusExtraHeapObj => vec![Ty::Static(StaticTy::Reference(box_cls))],
        };
        let (ext_base_ctor, _, _) = add_static_arkts_test_method(
            &mut m,
            ext_base,
            "<ctor>",
            FunctionKind::Constructor,
            Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
            ext_ctor_params,
            Some(Ty::Static(StaticTy::Void)),
            false,
        );
        m.functions[ext_base_ctor.index()].is_external = true;

        let emit_val = |m: &mut Module, b: erek_ir::BlockId, op: Op, ty: Ty| -> (InstId, ValueId) {
            let iid = InstId::new(m.insts.len() as u32);
            let vid = ValueId::new(m.values.len() as u32);
            m.insts.push(Inst {
                op,
                result: Some(vid),
                block: b,
                loc: None,
            });
            m.values.push(Value {
                def: ValueDef::Inst(iid),
                ty,
            });
            m.block_mut(b).expect("block").insts.push(iid);
            (iid, vid)
        };

        let (sub_ctor, p_sub_ctor, b_sub_ctor) = add_static_arkts_test_method(
            &mut m,
            sub_cls,
            "<ctor>",
            FunctionKind::Constructor,
            Modifiers::PUBLIC,
            Vec::new(),
            Some(Ty::Static(StaticTy::Void)),
            true,
        );
        let b_sub_ctor = b_sub_ctor.expect("Sub::<ctor>");
        let mut extra_site_opt: Option<InstId> = None;
        match shape {
            SuperCtorShape::CleanThisAndScalar => {
                let c42 = m.consts.push(Const::Int32(42));
                let (_, v_i32) = emit_val(
                    &mut m,
                    b_sub_ctor,
                    Op::LoadConst(c42),
                    Ty::Static(StaticTy::I32),
                );
                let _ = emit_val(
                    &mut m,
                    b_sub_ctor,
                    Op::CallStatic {
                        callee: ext_base_ctor,
                        args: Box::new([p_sub_ctor[0], v_i32]),
                    },
                    Ty::Static(StaticTy::Void),
                );
            }
            SuperCtorShape::NonThisReceiver => {
                let (other_base_site, v_other_base) = emit_val(
                    &mut m,
                    b_sub_ctor,
                    Op::NewObject { class: ext_base },
                    Ty::Static(StaticTy::Reference(ext_base)),
                );
                extra_site_opt = Some(other_base_site);
                let _ = emit_val(
                    &mut m,
                    b_sub_ctor,
                    Op::CallStatic {
                        callee: ext_base_ctor,
                        args: Box::new([v_other_base]),
                    },
                    Ty::Static(StaticTy::Void),
                );
            }
            SuperCtorShape::ThisPlusExtraHeapObj => {
                let (extra_box_site, v_extra_box) = emit_val(
                    &mut m,
                    b_sub_ctor,
                    Op::NewObject { class: box_cls },
                    Ty::Static(StaticTy::Reference(box_cls)),
                );
                extra_site_opt = Some(extra_box_site);
                let _ = emit_val(
                    &mut m,
                    b_sub_ctor,
                    Op::CallStatic {
                        callee: ext_base_ctor,
                        args: Box::new([p_sub_ctor[0], v_extra_box]),
                    },
                    Ty::Static(StaticTy::Void),
                );
            }
        }
        let (_, v_svc) = emit_val(
            &mut m,
            b_sub_ctor,
            Op::NewObject { class: svc_cls },
            Ty::Static(StaticTy::Reference(svc_cls)),
        );
        emit_void(
            &mut m,
            b_sub_ctor,
            Op::StoreField {
                obj: p_sub_ctor[0],
                class: sub_cls,
                field: svc_fid,
                val: v_svc,
            },
        );
        emit_void(&mut m, b_sub_ctor, Op::Return { value: None });

        let ets_global = push_cls(
            &mut m,
            "LETSGLOBAL;",
            Modifiers::PUBLIC,
            ClassRole::Global,
            Some(obj_cls),
        );
        let (main_fid, _, b_main) = add_static_arkts_test_method(
            &mut m,
            ets_global,
            "func_main_0",
            FunctionKind::Function,
            Modifiers::PUBLIC.union(Modifiers::STATIC),
            Vec::new(),
            Some(Ty::Static(StaticTy::Void)),
            true,
        );
        m.functions[main_fid.index()].role = FuncRole::ModuleInit;
        let b_main = b_main.expect("main");
        let (sub_site, v_sub) = emit_val(
            &mut m,
            b_main,
            Op::NewObject { class: sub_cls },
            Ty::Static(StaticTy::Reference(sub_cls)),
        );
        let _ = emit_val(
            &mut m,
            b_main,
            Op::CallStatic {
                callee: sub_ctor,
                args: Box::new([v_sub]),
            },
            Ty::Static(StaticTy::Void),
        );
        let (_, v_loaded_svc) = emit_val(
            &mut m,
            b_main,
            Op::LoadField {
                obj: v_sub,
                class: sub_cls,
                field: svc_fid,
            },
            Ty::Static(StaticTy::Reference(obj_cls)),
        );
        let (call_svc_run, _) = emit_val(
            &mut m,
            b_main,
            Op::EtsCallByName {
                receiver: v_loaded_svc,
                method: run_sym,
                args: Box::new([]),
            },
            Ty::Any,
        );
        emit_void(&mut m, b_main, Op::Return { value: None });

        let verify = erek_ir::verify_module(&m);
        assert!(verify.is_ok(), "valid IR ({shape:?}): {:?}", verify.errors);

        let base_cg = CallGraph::build(&m);
        let cha_edge = base_cg.edge_at(call_svc_run).expect("CHA Sub.svc.run()");
        let rung1 = Rung1AliasOracle::new(&m, &base_cg);
        let r1_cg = CallGraph::refine_with_points_to(&m, &base_cg, &rung1);
        let r1_edge = r1_cg.edge_at(call_svc_run).expect("Rung1 Sub.svc.run()");
        let pta_parts = analyze(&m, &base_cg, &PtaConfig::default()).into_parts();
        let pta_edge = pta_parts
            .graph
            .edge_at(call_svc_run)
            .expect("Rung2 PTA Sub.svc.run()");
        let rung2 = Rung2AliasOracle::new(&m, pta_parts.tables, pta_parts.stats);

        match shape {
            SuperCtorShape::CleanThisAndScalar => {
                assert_eq!(cha_edge.targets, CallTargets::Resolved(vec![svc_run]));
                assert!(
                    cha_edge.resolution_complete,
                    "clean super(this, 42_i32) must keep CHA field sealing intact"
                );
                assert!(r1_edge.resolution_complete);
                assert!(pta_edge.resolution_complete);
                assert_eq!(rung2.rung2_site_may_escape_to_host(sub_site), Some(false));
            }
            SuperCtorShape::NonThisReceiver => {
                assert!(
                    !cha_edge.resolution_complete,
                    "super(not_this) must NOT be exempted as clean super ctor in CHA field sealing"
                );
                assert!(
                    !r1_edge.resolution_complete,
                    "super(not_this) must keep Rung-1 refine_with_points_to edge incomplete"
                );
                let other_site = extra_site_opt.expect("other_base_site");
                assert_eq!(
                    rung2.rung2_site_may_escape_to_host(other_site),
                    Some(true),
                    "super(not_this) must mark non-this receiver escaped in Rung-2 PTA"
                );
            }
            SuperCtorShape::ThisPlusExtraHeapObj => {
                assert!(
                    !cha_edge.resolution_complete,
                    "super(this, extra_heap_obj) must NOT be exempted as clean super ctor in CHA field sealing"
                );
                assert!(
                    !r1_edge.resolution_complete,
                    "super(this, extra_heap_obj) must keep Rung-1 refine_with_points_to Sub.svc.run() incomplete"
                );
                assert!(
                    !pta_edge.resolution_complete,
                    "super(this, extra_heap_obj) must taint `this` during Rung-2 PTA solving so Sub.svc.run() stays incomplete"
                );
                let links = crate::module_link::ModuleLinkTable::build(&m);
                let cd_r2 = crate::callgraph::ClosedDispatchIndex::build_default(
                    &m,
                    &links,
                    &pta_parts.graph,
                    &rung2,
                    None,
                );
                let r2_cd_cg =
                    CallGraph::refine_with_closed_dispatch(&m, &links, &pta_parts.graph, &cd_r2);
                assert!(
                    !r2_cd_cg
                        .edge_at(call_svc_run)
                        .expect("ClosedDispatch(Rung2) Sub.svc.run()")
                        .resolution_complete,
                    "super(this, extra_heap_obj) must keep Rung-2 closed-dispatch Sub.svc.run() incomplete"
                );
                let extra_site = extra_site_opt.expect("extra_box_site");
                assert_eq!(
                    rung2.rung2_site_may_escape_to_host(extra_site),
                    Some(true),
                    "super(this, extra_heap_obj) must mark extra_heap_obj escaped"
                );
                assert_eq!(
                    rung2.rung2_site_may_escape_to_host(sub_site),
                    Some(true),
                    "super(this, extra_heap_obj) must also mark `this` escaped in compute_externally_invocable"
                );
            }
        }
    }
}

#[test]
fn external_super_ctor_rejects_duplicate_descriptor_self_alias_and_static_ctor() {
    use crate::dataflow::alias::Rung1AliasOracle;
    use crate::dataflow::pta::{PtaConfig, Rung2AliasOracle, analyze};
    use erek_ir::FieldId;
    use erek_ir::function::{Inst, Value};
    use erek_ir::module::{
        ClassData, ClassRole, Dialect, FieldData, FuncRole, SourceLang, StaticClassType,
        StaticNominalRole,
    };
    use erek_ir::ty::{ArrayVariance, StaticTy, Ty};

    for duplicate_self_alias in [true, false] {
        let mut m = Module::with_dialect(Dialect::StaticArkTS);
        let push_cls = |m: &mut Module,
                        desc: &str,
                        modifiers: Modifiers,
                        role: ClassRole,
                        sup: Option<ClassId>| {
            let cid = ClassId::new(m.classes.len() as u32);
            let sym = m.sym.intern(desc);
            let mut cls = ClassData::new(sym, sym);
            cls.modifiers = modifiers;
            cls.source_lang = SourceLang::ArkTS;
            cls.role = role;
            cls.super_class = sup;
            m.classes.push(cls);
            cid
        };

        let obj_cls = push_cls(
            &mut m,
            "Lstd/core/Object;",
            Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
            ClassRole::Normal,
            None,
        );
        m.classes[obj_cls.index()].static_type =
            StaticClassType::Nominal(StaticNominalRole::ObjectRoot);

        let ext_base = push_cls(
            &mut m,
            "Lext/ExtBase;",
            Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
            ClassRole::Normal,
            Some(obj_cls),
        );
        let svc_cls = push_cls(
            &mut m,
            "Lpkg/Svc;",
            Modifiers::PUBLIC,
            ClassRole::Normal,
            Some(obj_cls),
        );
        let sub_cls = push_cls(
            &mut m,
            "Lpkg/Sub;",
            Modifiers::PUBLIC.union(Modifiers::FINAL),
            ClassRole::Normal,
            Some(ext_base),
        );
        // Duplicate-descriptor external stub of `Lpkg/Sub;` sharing a nominal SCC with `sub_cls` (`#146`).
        let sub_ext_alias = push_cls(
            &mut m,
            "Lpkg/Sub;",
            Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
            ClassRole::Normal,
            Some(ext_base),
        );

        let svc_sym = m.sym.intern("svc");
        let run_sym = m.sym.intern("run");
        m.classes[sub_cls.index()].fields.push(FieldData {
            name: svc_sym,
            ty: Ty::Static(StaticTy::Reference(obj_cls)),
            modifiers: Modifiers::PUBLIC,
            initial_value: None,
            annotations: Vec::new(),
        });
        let svc_fid = FieldId::new(0);

        let (svc_run, _, b_srun) = add_static_arkts_test_method(
            &mut m,
            svc_cls,
            "run",
            FunctionKind::Function,
            Modifiers::PUBLIC,
            Vec::new(),
            Some(Ty::Static(StaticTy::Void)),
            true,
        );
        emit_void(&mut m, b_srun.expect("body"), Op::Return { value: None });

        let bogus_callee = if duplicate_self_alias {
            let (alias_ctor, _, _) = add_static_arkts_test_method(
                &mut m,
                sub_ext_alias,
                "<ctor>",
                FunctionKind::Constructor,
                Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
                Vec::new(),
                Some(Ty::Static(StaticTy::Void)),
                false,
            );
            m.functions[alias_ctor.index()].is_external = true;
            alias_ctor
        } else {
            let (static_ctor, _, _) = add_static_arkts_test_method(
                &mut m,
                ext_base,
                "<ctor>",
                FunctionKind::Function,
                Modifiers::PUBLIC
                    .union(Modifiers::STATIC)
                    .union(Modifiers::EXTERNAL),
                vec![Ty::Static(StaticTy::Reference(ext_base))],
                Some(Ty::Static(StaticTy::Void)),
                false,
            );
            m.functions[static_ctor.index()].is_external = true;
            static_ctor
        };

        let emit_val = |m: &mut Module, b: erek_ir::BlockId, op: Op, ty: Ty| -> (InstId, ValueId) {
            let iid = InstId::new(m.insts.len() as u32);
            let vid = ValueId::new(m.values.len() as u32);
            m.insts.push(Inst {
                op,
                result: Some(vid),
                block: b,
                loc: None,
            });
            m.values.push(Value {
                def: ValueDef::Inst(iid),
                ty,
            });
            m.block_mut(b).expect("block").insts.push(iid);
            (iid, vid)
        };

        let (sub_ctor, p_sub_ctor, b_sub_ctor) = add_static_arkts_test_method(
            &mut m,
            sub_cls,
            "<ctor>",
            FunctionKind::Constructor,
            Modifiers::PUBLIC,
            Vec::new(),
            Some(Ty::Static(StaticTy::Void)),
            true,
        );
        let b_sub_ctor = b_sub_ctor.expect("Sub::<ctor>");
        let _ = emit_val(
            &mut m,
            b_sub_ctor,
            Op::CallStatic {
                callee: bogus_callee,
                args: Box::new([p_sub_ctor[0]]),
            },
            Ty::Static(StaticTy::Void),
        );
        let (_, v_svc) = emit_val(
            &mut m,
            b_sub_ctor,
            Op::NewObject { class: svc_cls },
            Ty::Static(StaticTy::Reference(svc_cls)),
        );
        emit_void(
            &mut m,
            b_sub_ctor,
            Op::StoreField {
                obj: p_sub_ctor[0],
                class: sub_cls,
                field: svc_fid,
                val: v_svc,
            },
        );
        emit_void(&mut m, b_sub_ctor, Op::Return { value: None });

        let ets_global = push_cls(
            &mut m,
            "LETSGLOBAL;",
            Modifiers::PUBLIC,
            ClassRole::Global,
            Some(obj_cls),
        );
        let (main_fid, _, b_main) = add_static_arkts_test_method(
            &mut m,
            ets_global,
            "func_main_0",
            FunctionKind::Function,
            Modifiers::PUBLIC.union(Modifiers::STATIC),
            Vec::new(),
            Some(Ty::Static(StaticTy::Void)),
            true,
        );
        m.functions[main_fid.index()].role = FuncRole::ModuleInit;
        let b_main = b_main.expect("main");
        let (sub_site, v_sub) = emit_val(
            &mut m,
            b_main,
            Op::NewObject { class: sub_cls },
            Ty::Static(StaticTy::Reference(sub_cls)),
        );
        let _ = emit_val(
            &mut m,
            b_main,
            Op::CallStatic {
                callee: sub_ctor,
                args: Box::new([v_sub]),
            },
            Ty::Static(StaticTy::Void),
        );
        let (_, v_loaded_svc) = emit_val(
            &mut m,
            b_main,
            Op::LoadField {
                obj: v_sub,
                class: sub_cls,
                field: svc_fid,
            },
            Ty::Static(StaticTy::Reference(obj_cls)),
        );
        let (call_svc_run, _) = emit_val(
            &mut m,
            b_main,
            Op::EtsCallByName {
                receiver: v_loaded_svc,
                method: run_sym,
                args: Box::new([]),
            },
            Ty::Any,
        );
        emit_void(&mut m, b_main, Op::Return { value: None });

        let verify = erek_ir::verify_module(&m);
        assert!(verify.is_ok(), "valid IR: {:?}", verify.errors);

        let tables = crate::callgraph::SharedStaticTypeTables::build(&m);
        assert!(tables.static_types.is_class_subtype(
            sub_cls,
            sub_ext_alias,
            ArrayVariance::Covariant
        ));
        assert!(
            !crate::callgraph::is_clean_external_static_super_ctor_call(
                &m,
                sub_ctor,
                bogus_callee,
                &[p_sub_ctor[0]],
                &tables.static_types,
                &tables.canonical_static_record,
            ),
            "duplicate_self_alias={duplicate_self_alias} must NOT qualify as clean ancestor super ctor"
        );

        let base_cg = CallGraph::build(&m);
        let rung1 = Rung1AliasOracle::new(&m, &base_cg);
        let r1_cg = CallGraph::refine_with_points_to(&m, &base_cg, &rung1);
        let pta_parts = analyze(&m, &base_cg, &PtaConfig::default()).into_parts();
        let rung2 = Rung2AliasOracle::new(&m, pta_parts.tables, pta_parts.stats);

        for (stage, cg) in [
            ("CHA", &base_cg),
            ("Rung1", &r1_cg),
            ("Rung2PTA", &pta_parts.graph),
        ] {
            let e = cg.edge_at(call_svc_run).expect("Sub.svc.run()");
            assert!(
                !e.resolution_complete,
                "{stage} (duplicate_self_alias={duplicate_self_alias}): Sub.svc.run() must remain incomplete"
            );
        }
        assert_eq!(
            rung2.rung2_site_may_escape_to_host(sub_site),
            Some(true),
            "duplicate_self_alias={duplicate_self_alias}: `this` must be marked escaped in Rung-2 PTA"
        );
        let _ = svc_run;
    }
}

#[test]
fn static_arkts_prefixed_getters_and_setters_never_certify_holder_field_alone() {
    use crate::callgraph::{ClosedDispatchIndex, NoAliasOracle};
    use crate::dataflow::alias::Rung1AliasOracle;
    use crate::dataflow::heap::Rung0AliasOracle;
    use crate::dataflow::pta::{PtaConfig, Rung2AliasOracle, analyze};
    use erek_ir::FieldId;
    use erek_ir::function::{Inst, Value};
    use erek_ir::module::{
        ClassData, ClassRole, Dialect, FieldData, FuncRole, SourceLang, StaticCallableRole,
        StaticClassType, StaticNominalRole,
    };
    use erek_ir::op::PhiInput;
    use erek_ir::ty::{StaticTy, Ty};

    #[derive(Clone, Copy, Debug)]
    enum AccessorScenario {
        InternalNullGetter,
        InternalAltHolderGetter,
        BodylessExternalInterfaceGetter,
        InternalSetterSideEffect,
    }

    for scenario in [
        AccessorScenario::InternalNullGetter,
        AccessorScenario::InternalAltHolderGetter,
        AccessorScenario::BodylessExternalInterfaceGetter,
        AccessorScenario::InternalSetterSideEffect,
    ] {
        let mut m = Module::with_dialect(Dialect::StaticArkTS);
        let push_cls = |m: &mut Module,
                        desc: &str,
                        modifiers: Modifiers,
                        role: ClassRole,
                        sup: Option<ClassId>,
                        ifaces: Vec<ClassId>| {
            let cid = ClassId::new(m.classes.len() as u32);
            let sym = m.sym.intern(desc);
            let mut cls = ClassData::new(sym, sym);
            cls.modifiers = modifiers;
            cls.source_lang = SourceLang::ArkTS;
            cls.role = role;
            cls.super_class = sup;
            cls.interfaces = ifaces;
            m.classes.push(cls);
            cid
        };

        let obj_cls = push_cls(
            &mut m,
            "Lstd/core/Object;",
            Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
            ClassRole::Normal,
            None,
            Vec::new(),
        );
        m.classes[obj_cls.index()].static_type =
            StaticClassType::Nominal(StaticNominalRole::ObjectRoot);

        // Internal `std.core.Null` (`#146`).
        let null_cls = push_cls(
            &mut m,
            "Lstd/core/Null;",
            Modifiers::PUBLIC.union(Modifiers::FINAL),
            ClassRole::Normal,
            Some(obj_cls),
            Vec::new(),
        );
        m.classes[null_cls.index()].static_type =
            StaticClassType::Nominal(StaticNominalRole::NullType);

        let isvc_cls = push_cls(
            &mut m,
            "Lpkg/ISvc;",
            Modifiers::PUBLIC.union(Modifiers::INTERFACE),
            ClassRole::Normal,
            Some(obj_cls),
            Vec::new(),
        );
        let svc_cls = push_cls(
            &mut m,
            "Lpkg/Svc;",
            Modifiers::PUBLIC.union(Modifiers::FINAL),
            ClassRole::Normal,
            Some(obj_cls),
            vec![isvc_cls],
        );
        let other_svc_cls = push_cls(
            &mut m,
            "Lpkg/OtherSvc;",
            Modifiers::PUBLIC.union(Modifiers::FINAL),
            ClassRole::Normal,
            Some(obj_cls),
            vec![isvc_cls],
        );
        let holder_cls = push_cls(
            &mut m,
            "Lpkg/Holder;",
            Modifiers::PUBLIC.union(Modifiers::FINAL),
            ClassRole::Normal,
            Some(obj_cls),
            Vec::new(),
        );

        let iacc_cls = push_cls(
            &mut m,
            "Lpkg/ISvcProvider;",
            Modifiers::PUBLIC.union(Modifiers::INTERFACE),
            ClassRole::Normal,
            Some(obj_cls),
            Vec::new(),
        );
        let alt_holder_cls = push_cls(
            &mut m,
            "Lpkg/AltHolder;",
            Modifiers::PUBLIC.union(Modifiers::FINAL),
            ClassRole::Normal,
            Some(obj_cls),
            vec![iacc_cls],
        );

        let svc_sym = m.sym.intern("svc");
        let trigger_sym = m.sym.intern("trigger");
        let run_sym = m.sym.intern("run");

        m.classes[holder_cls.index()].fields.push(FieldData {
            name: svc_sym,
            ty: Ty::Static(StaticTy::Reference(isvc_cls)),
            modifiers: Modifiers::PUBLIC,
            initial_value: None,
            annotations: Vec::new(),
        });
        let holder_svc_fid = FieldId::new(0);

        let (isvc_run, _, _) = add_static_arkts_test_method(
            &mut m,
            isvc_cls,
            "run",
            FunctionKind::Function,
            Modifiers::PUBLIC.union(Modifiers::ABSTRACT),
            Vec::new(),
            Some(Ty::Static(StaticTy::Void)),
            false,
        );
        let (svc_run, _, b_svc_run) = add_static_arkts_test_method(
            &mut m,
            svc_cls,
            "run",
            FunctionKind::Function,
            Modifiers::PUBLIC,
            Vec::new(),
            Some(Ty::Static(StaticTy::Void)),
            true,
        );
        emit_void(&mut m, b_svc_run.expect("body"), Op::Return { value: None });

        let (other_svc_run, _, b_other_run) = add_static_arkts_test_method(
            &mut m,
            other_svc_cls,
            "run",
            FunctionKind::Function,
            Modifiers::PUBLIC,
            Vec::new(),
            Some(Ty::Static(StaticTy::Void)),
            true,
        );
        emit_void(
            &mut m,
            b_other_run.expect("body"),
            Op::Return { value: None },
        );

        let emit_val = |m: &mut Module, b: erek_ir::BlockId, op: Op, ty: Ty| -> (InstId, ValueId) {
            let iid = InstId::new(m.insts.len() as u32);
            let vid = ValueId::new(m.values.len() as u32);
            m.insts.push(Inst {
                op,
                result: Some(vid),
                block: b,
                loc: None,
            });
            m.values.push(Value {
                def: ValueDef::Inst(iid),
                ty,
            });
            m.block_mut(b).expect("block").insts.push(iid);
            (iid, vid)
        };

        match scenario {
            AccessorScenario::InternalNullGetter => {
                // `std.core.Null` defines `"%%get-svc"` with `FunctionKind::Function` and
                // `StaticCallableRole::Getter` returning `new OtherSvc()` (`#146`).
                let (get_fid, _, b_get) = add_static_arkts_test_method(
                    &mut m,
                    null_cls,
                    "%%get-svc",
                    FunctionKind::Function,
                    Modifiers::PUBLIC,
                    Vec::new(),
                    Some(Ty::Static(StaticTy::Reference(isvc_cls))),
                    true,
                );
                m.functions[get_fid.index()].static_role = StaticCallableRole::AccessorGetter;
                let b_get = b_get.expect("getter body");
                let (_, v_other) = emit_val(
                    &mut m,
                    b_get,
                    Op::NewObject {
                        class: other_svc_cls,
                    },
                    Ty::Static(StaticTy::Reference(other_svc_cls)),
                );
                emit_void(
                    &mut m,
                    b_get,
                    Op::Return {
                        value: Some(v_other),
                    },
                );
            }
            AccessorScenario::InternalAltHolderGetter => {
                // Interface `ISvcProvider` inherited by `AltHolder` defines `"%%get-svc"`.
                let (get_fid, _, b_get) = add_static_arkts_test_method(
                    &mut m,
                    iacc_cls,
                    "%%get-svc",
                    FunctionKind::Function,
                    Modifiers::PUBLIC,
                    Vec::new(),
                    Some(Ty::Static(StaticTy::Reference(isvc_cls))),
                    true,
                );
                m.functions[get_fid.index()].static_role = StaticCallableRole::AccessorGetter;
                let b_get = b_get.expect("getter body");
                let (_, v_other) = emit_val(
                    &mut m,
                    b_get,
                    Op::NewObject {
                        class: other_svc_cls,
                    },
                    Ty::Static(StaticTy::Reference(other_svc_cls)),
                );
                emit_void(
                    &mut m,
                    b_get,
                    Op::Return {
                        value: Some(v_other),
                    },
                );
            }
            AccessorScenario::BodylessExternalInterfaceGetter => {
                let (get_fid, _, _) = add_static_arkts_test_method(
                    &mut m,
                    iacc_cls,
                    "%%get-svc",
                    FunctionKind::Function,
                    Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
                    Vec::new(),
                    Some(Ty::Static(StaticTy::Reference(isvc_cls))),
                    false,
                );
                m.functions[get_fid.index()].is_external = true;
                m.functions[get_fid.index()].static_role = StaticCallableRole::AccessorGetter;
            }
            AccessorScenario::InternalSetterSideEffect => {
                // `Holder` defines `"%%set-trigger"` (`StaticCallableRole::Setter`) that
                // overwrites `this.svc = new OtherSvc()` when invoked via `EtsStoreByName`.
                let (set_fid, p_set, b_set) = add_static_arkts_test_method(
                    &mut m,
                    holder_cls,
                    "%%set-trigger",
                    FunctionKind::Function,
                    Modifiers::PUBLIC,
                    vec![Ty::Static(StaticTy::I32)],
                    Some(Ty::Static(StaticTy::Void)),
                    true,
                );
                m.functions[set_fid.index()].static_role = StaticCallableRole::AccessorSetter;
                let b_set = b_set.expect("setter body");
                let (_, v_other) = emit_val(
                    &mut m,
                    b_set,
                    Op::NewObject {
                        class: other_svc_cls,
                    },
                    Ty::Static(StaticTy::Reference(other_svc_cls)),
                );
                emit_void(
                    &mut m,
                    b_set,
                    Op::StoreField {
                        obj: p_set[0],
                        class: holder_cls,
                        field: holder_svc_fid,
                        val: v_other,
                    },
                );
                emit_void(&mut m, b_set, Op::Return { value: None });
            }
        }

        let ets_global = push_cls(
            &mut m,
            "LETSGLOBAL;",
            Modifiers::PUBLIC,
            ClassRole::Global,
            Some(obj_cls),
            Vec::new(),
        );
        let (main_fid, p_main, b_entry) = add_static_arkts_test_method(
            &mut m,
            ets_global,
            "func_main_0",
            FunctionKind::Function,
            Modifiers::PUBLIC.union(Modifiers::STATIC),
            vec![Ty::Static(StaticTy::U1)],
            Some(Ty::Static(StaticTy::Void)),
            true,
        );
        m.functions[main_fid.index()].role = FuncRole::ModuleInit;
        let b_entry = b_entry.expect("entry");
        let b_then = add_block(&mut m, main_fid);
        let b_else = add_block(&mut m, main_fid);
        let b_join = add_block(&mut m, main_fid);

        let (_, h_obj) = emit_val(
            &mut m,
            b_entry,
            Op::NewObject { class: holder_cls },
            Ty::Static(StaticTy::Reference(holder_cls)),
        );
        let (_, v_svc) = emit_val(
            &mut m,
            b_entry,
            Op::NewObject { class: svc_cls },
            Ty::Static(StaticTy::Reference(svc_cls)),
        );
        emit_void(
            &mut m,
            b_entry,
            Op::StoreField {
                obj: h_obj,
                class: holder_cls,
                field: holder_svc_fid,
                val: v_svc,
            },
        );

        let alt_recv = match scenario {
            AccessorScenario::InternalNullGetter => {
                let (_, vn) = emit_val(
                    &mut m,
                    b_entry,
                    Op::EtsNullValue,
                    Ty::Static(StaticTy::Reference(null_cls)),
                );
                vn
            }
            AccessorScenario::InternalAltHolderGetter
            | AccessorScenario::BodylessExternalInterfaceGetter => {
                let (_, va) = emit_val(
                    &mut m,
                    b_entry,
                    Op::NewObject {
                        class: alt_holder_cls,
                    },
                    Ty::Static(StaticTy::Reference(alt_holder_cls)),
                );
                va
            }
            AccessorScenario::InternalSetterSideEffect => {
                let c_one = m.consts.push(Const::Int32(1));
                let (_, v_one) = emit_val(
                    &mut m,
                    b_entry,
                    Op::LoadConst(c_one),
                    Ty::Static(StaticTy::I32),
                );
                emit_void(
                    &mut m,
                    b_entry,
                    Op::EtsStoreByName {
                        obj: h_obj,
                        field: trigger_sym,
                        val: v_one,
                    },
                );
                h_obj
            }
        };

        emit_void(
            &mut m,
            b_entry,
            Op::CondBranch {
                cond: p_main[0],
                true_dest: b_then,
                false_dest: b_else,
            },
        );
        link(&mut m, b_entry, b_then);
        link(&mut m, b_entry, b_else);
        emit_void(&mut m, b_then, Op::Branch { dest: b_join });
        emit_void(&mut m, b_else, Op::Branch { dest: b_join });
        link(&mut m, b_then, b_join);
        link(&mut m, b_else, b_join);

        let (_, recv_phi) = emit_val(
            &mut m,
            b_join,
            Op::Phi {
                entries: vec![
                    PhiInput::normal(b_then, h_obj),
                    PhiInput::normal(b_else, alt_recv),
                ],
            },
            Ty::Static(StaticTy::Reference(obj_cls)),
        );
        let (_, x_svc) = emit_val(
            &mut m,
            b_join,
            Op::EtsLoadByName {
                obj: recv_phi,
                field: svc_sym,
            },
            Ty::Static(StaticTy::Reference(isvc_cls)),
        );
        let (call_virt_iid, _) = emit_val(
            &mut m,
            b_join,
            Op::CallVirt {
                callee: isvc_run,
                receiver: x_svc,
                args: Box::new([]),
            },
            Ty::Static(StaticTy::Void),
        );
        let (call_byname_iid, _) = emit_val(
            &mut m,
            b_join,
            Op::EtsCallByName {
                receiver: x_svc,
                method: run_sym,
                args: Box::new([]),
            },
            Ty::Static(StaticTy::Void),
        );
        emit_void(&mut m, b_join, Op::Return { value: None });

        let verify = erek_ir::verify_module(&m);
        assert!(
            verify.is_ok(),
            "valid IR ({scenario:?}): {:?}",
            verify.errors
        );

        let links = crate::module_link::ModuleLinkTable::build(&m);
        let base_cg = CallGraph::build_with_links(&m, &links);
        let cd_none =
            ClosedDispatchIndex::build_default(&m, &links, &base_cg, &NoAliasOracle, None);
        let cd_none_cg = CallGraph::refine_with_closed_dispatch(&m, &links, &base_cg, &cd_none);
        let r0 = Rung0AliasOracle::with_links_and_graph(&m, &links, &base_cg, None);
        let cd_r0 = ClosedDispatchIndex::build_default(&m, &links, &base_cg, &r0, None);
        let cd_r0_cg = CallGraph::refine_with_closed_dispatch(&m, &links, &base_cg, &cd_r0);
        let r1 = Rung1AliasOracle::with_links(&m, &base_cg, &links, None);
        let r1_cg = CallGraph::refine_with_points_to(&m, &base_cg, &r1);
        let cd_r1 = ClosedDispatchIndex::build_default(&m, &links, &r1_cg, &r1, None);
        let cd_r1_cg = CallGraph::refine_with_closed_dispatch(&m, &links, &r1_cg, &cd_r1);
        let pta_parts = analyze(&m, &base_cg, &PtaConfig::default()).into_parts();
        let r2 = Rung2AliasOracle::new(&m, pta_parts.tables, pta_parts.stats);
        let cd_r2 = ClosedDispatchIndex::build_default(&m, &links, &pta_parts.graph, &r2, None);
        let cd_r2_cg = CallGraph::refine_with_closed_dispatch(&m, &links, &pta_parts.graph, &cd_r2);

        for (stage, cg) in [
            ("CHA", &base_cg),
            ("ClosedDispatch(NoAlias)", &cd_none_cg),
            ("ClosedDispatch(Rung0)", &cd_r0_cg),
            ("Rung1", &r1_cg),
            ("ClosedDispatch(Rung1)", &cd_r1_cg),
            ("Rung2PTA", &pta_parts.graph),
            ("ClosedDispatch(Rung2)", &cd_r2_cg),
        ] {
            for call_iid in [call_virt_iid, call_byname_iid] {
                let edge = cg.edge_at(call_iid).expect("dispatch edge");
                let certified_svc_alone = edge.resolution_complete
                    && edge.targets == CallTargets::Resolved(vec![svc_run]);
                assert!(
                    !certified_svc_alone,
                    "{stage} ({scenario:?}): x = recv.svc; x.run() must NEVER certify Svc::run alone (got {edge:?})"
                );
            }
        }

        match scenario {
            AccessorScenario::InternalNullGetter
            | AccessorScenario::InternalAltHolderGetter
            | AccessorScenario::InternalSetterSideEffect => {
                for call_iid in [call_virt_iid, call_byname_iid] {
                    let pta_edge = pta_parts.graph.edge_at(call_iid).expect("PTA edge");
                    assert_eq!(
                        pta_edge.targets,
                        CallTargets::Resolved(vec![svc_run, other_svc_run]),
                        "Rung-2 PTA ({scenario:?}) must include both Svc::run and OtherSvc::run"
                    );
                }
            }
            AccessorScenario::BodylessExternalInterfaceGetter => {
                for call_iid in [call_virt_iid, call_byname_iid] {
                    let pta_edge = pta_parts.graph.edge_at(call_iid).expect("PTA edge");
                    assert!(
                        !pta_edge.resolution_complete,
                        "bodyless external getter must keep Rung-2 PTA dispatch incomplete"
                    );
                }
            }
        }
    }
}

#[test]
fn cone_default_interface_resolver_scales_near_linearly_on_512_unshadowable_and_mixed_shadowable_chains()
 {
    use crate::callgraph::{
        peak_pers_bitset_arena_nodes, peak_pers_bitset_memo_entries, peak_pers_min_key_arena_nodes,
        peak_pers_min_key_memo_entries, reset_pers_bitset_arena_stats,
    };
    use erek_ir::function::{Inst, Value};
    use erek_ir::module::{
        ClassData, ClassRole, Dialect, FuncRole, SourceLang, StaticClassType, StaticNominalRole,
    };
    use erek_ir::ty::{StaticTy, Ty};

    let chain_len = 512usize;

    for mixed_shadowable_layer in [false, true] {
        let mut m = Module::with_dialect(Dialect::StaticArkTS);
        let push_cls = |m: &mut Module,
                        desc: &str,
                        modifiers: Modifiers,
                        role: ClassRole,
                        sup: Option<ClassId>,
                        ifaces: Vec<ClassId>| {
            let cid = ClassId::new(m.classes.len() as u32);
            let sym = m.sym.intern(desc);
            let mut cls = ClassData::new(sym, sym);
            cls.modifiers = modifiers;
            cls.source_lang = SourceLang::ArkTS;
            cls.role = role;
            cls.super_class = sup;
            cls.interfaces = ifaces;
            m.classes.push(cls);
            cid
        };

        let obj_cls = push_cls(
            &mut m,
            "Lstd/core/Object;",
            Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
            ClassRole::Normal,
            None,
            Vec::new(),
        );
        m.classes[obj_cls.index()].static_type =
            StaticClassType::Nominal(StaticNominalRole::ObjectRoot);

        let iface_b = push_cls(
            &mut m,
            "Lpkg/IBase;",
            Modifiers::PUBLIC.union(Modifiers::INTERFACE),
            ClassRole::Normal,
            Some(obj_cls),
            Vec::new(),
        );
        let (b_work, _, b_body) = add_static_arkts_test_method(
            &mut m,
            iface_b,
            "work",
            FunctionKind::Function,
            Modifiers::PUBLIC,
            Vec::new(),
            Some(Ty::Static(StaticTy::Void)),
            true,
        );
        emit_void(&mut m, b_body.expect("body"), Op::Return { value: None });

        let mut c0_ifaces = vec![iface_b];
        let mut other_cls_and_winner: Option<(ClassId, FuncId)> = None;
        if mixed_shadowable_layer {
            // Add shadowable provider `R` at `d = 2` on `C_0` via `MidOuter -> MidInner -> R`,
            // while an unrelated class `Other` in `IBase`'s cone implements `B` and `S <: R` (`#146`).
            let iface_r = push_cls(
                &mut m,
                "Lpkg/IRootShadowable;",
                Modifiers::PUBLIC.union(Modifiers::INTERFACE),
                ClassRole::Normal,
                Some(obj_cls),
                Vec::new(),
            );
            let (_, _, r_body) = add_static_arkts_test_method(
                &mut m,
                iface_r,
                "work",
                FunctionKind::Function,
                Modifiers::PUBLIC,
                Vec::new(),
                Some(Ty::Static(StaticTy::Void)),
                true,
            );
            emit_void(&mut m, r_body.expect("body"), Op::Return { value: None });

            let mid_inner = push_cls(
                &mut m,
                "Lpkg/IMidInner;",
                Modifiers::PUBLIC.union(Modifiers::INTERFACE),
                ClassRole::Normal,
                Some(obj_cls),
                vec![iface_r],
            );
            let mid_outer = push_cls(
                &mut m,
                "Lpkg/IMidOuter;",
                Modifiers::PUBLIC.union(Modifiers::INTERFACE),
                ClassRole::Normal,
                Some(obj_cls),
                vec![mid_inner],
            );
            c0_ifaces.push(mid_outer);

            let iface_s = push_cls(
                &mut m,
                "Lpkg/ISubShadow;",
                Modifiers::PUBLIC.union(Modifiers::INTERFACE),
                ClassRole::Normal,
                Some(obj_cls),
                vec![iface_r, iface_b],
            );
            let (s_work, _, s_body) = add_static_arkts_test_method(
                &mut m,
                iface_s,
                "work",
                FunctionKind::Function,
                Modifiers::PUBLIC,
                Vec::new(),
                Some(Ty::Static(StaticTy::Void)),
                true,
            );
            emit_void(&mut m, s_body.expect("body"), Op::Return { value: None });

            let other_cls = push_cls(
                &mut m,
                "Lpkg/OtherImpl;",
                Modifiers::PUBLIC.union(Modifiers::FINAL),
                ClassRole::Normal,
                Some(obj_cls),
                vec![iface_s],
            );
            other_cls_and_winner = Some((other_cls, s_work));
        }

        let c0 = push_cls(
            &mut m,
            "Lpkg/Chain0;",
            Modifiers::PUBLIC,
            ClassRole::Normal,
            Some(obj_cls),
            c0_ifaces,
        );

        let mut chain_classes = Vec::with_capacity(chain_len + 1);
        let mut expected_winners = Vec::with_capacity(chain_len + 1);
        chain_classes.push(c0);
        expected_winners.push(b_work);

        for step_idx in 1..=chain_len {
            let p_desc = format!("Lpkg/IProv{step_idx};");
            let p_iface = push_cls(
                &mut m,
                &p_desc,
                Modifiers::PUBLIC.union(Modifiers::INTERFACE),
                ClassRole::Normal,
                Some(obj_cls),
                vec![iface_b],
            );
            let (p_work, _, p_body) = add_static_arkts_test_method(
                &mut m,
                p_iface,
                "work",
                FunctionKind::Function,
                Modifiers::PUBLIC,
                Vec::new(),
                Some(Ty::Static(StaticTy::Void)),
                true,
            );
            emit_void(&mut m, p_body.expect("body"), Op::Return { value: None });

            let j_desc = format!("Lpkg/IWrap{step_idx};");
            let j_iface = push_cls(
                &mut m,
                &j_desc,
                Modifiers::PUBLIC.union(Modifiers::INTERFACE),
                ClassRole::Normal,
                Some(obj_cls),
                vec![p_iface],
            );

            let c_desc = format!("Lpkg/Chain{step_idx};");
            let prev_cls = chain_classes[step_idx - 1];
            let ci = push_cls(
                &mut m,
                &c_desc,
                Modifiers::PUBLIC,
                ClassRole::Normal,
                Some(prev_cls),
                vec![j_iface],
            );
            chain_classes.push(ci);
            expected_winners.push(p_work);
        }

        let ets_global = push_cls(
            &mut m,
            "LETSGLOBAL;",
            Modifiers::PUBLIC,
            ClassRole::Global,
            Some(obj_cls),
            Vec::new(),
        );
        let (main_fid, p_main, b_main) = add_static_arkts_test_method(
            &mut m,
            ets_global,
            "func_main_0",
            FunctionKind::Function,
            Modifiers::PUBLIC.union(Modifiers::STATIC),
            vec![Ty::Static(StaticTy::Reference(iface_b))],
            Some(Ty::Static(StaticTy::Void)),
            true,
        );
        m.functions[main_fid.index()].role = FuncRole::ModuleInit;
        let b_main = b_main.expect("main");
        let call_iid = InstId::new(m.insts.len() as u32);
        let call_vid = ValueId::new(m.values.len() as u32);
        m.insts.push(Inst {
            op: Op::CallVirt {
                callee: b_work,
                receiver: p_main[0],
                args: Box::new([]),
            },
            result: Some(call_vid),
            block: b_main,
            loc: None,
        });
        m.values.push(Value {
            def: ValueDef::Inst(call_iid),
            ty: Ty::Static(StaticTy::Void),
        });
        m.block_mut(b_main).expect("block").insts.push(call_iid);
        emit_void(&mut m, b_main, Op::Return { value: None });

        let verify = erek_ir::verify_module(&m);
        assert!(verify.is_ok(), "valid IR: {:?}", verify.errors);

        reset_pers_bitset_arena_stats();
        let cg = CallGraph::build(&m);
        let bitset_nodes = peak_pers_bitset_arena_nodes();
        let bitset_memos = peak_pers_bitset_memo_entries();
        let minkey_nodes = peak_pers_min_key_arena_nodes();
        let minkey_memos = peak_pers_min_key_memo_entries();

        let view = cg.static_dispatch_for(&m);
        for (idx, (&cls_id, &win_fid)) in chain_classes
            .iter()
            .zip(expected_winners.iter())
            .enumerate()
        {
            assert_eq!(
                view.resolve_virtual_method(cls_id, b_work),
                Some(win_fid),
                "mixed={mixed_shadowable_layer}: Chain{idx} winner mismatch"
            );
        }
        if let Some((other_cls, s_work)) = other_cls_and_winner {
            assert_eq!(
                view.resolve_virtual_method(other_cls, b_work),
                Some(s_work),
                "OtherImpl must resolve to ISubShadow::work"
            );
        }

        let cha_edge = cg.edge_at(call_iid).expect("cone CallVirt");
        let CallTargets::Resolved(ref resolved_vec) = cha_edge.targets else {
            panic!("expected resolved CHA cone targets");
        };
        for &win_fid in &expected_winners {
            assert!(
                resolved_vec.contains(&win_fid),
                "mixed={mixed_shadowable_layer}: missing winner {win_fid:?} in CHA cone"
            );
        }
        if let Some((_, s_work)) = other_cls_and_winner {
            assert!(resolved_vec.contains(&s_work));
        }

        // `512² = 262,144`: verify both arenas and their memos remain strictly near-linear (`O((V+E) log P)`).
        assert!(
            bitset_nodes > 0 && bitset_nodes < 20_000,
            "mixed={mixed_shadowable_layer}: PersBitSetArena nodes {bitset_nodes} exceeded near-linear budget"
        );
        assert!(
            bitset_memos < 25_000,
            "mixed={mixed_shadowable_layer}: PersBitSetArena memos {bitset_memos} exceeded near-linear budget"
        );
        if !mixed_shadowable_layer {
            assert_eq!(
                minkey_nodes, 0,
                "unshadowable-only layer must short-circuit before PersMinKeyArena"
            );
        } else {
            assert!(
                minkey_nodes > 0 && minkey_nodes < 35_000,
                "mixed shadowable chain PersMinKeyArena nodes {minkey_nodes} exceeded near-linear budget"
            );
            assert!(
                minkey_memos < 35_000,
                "mixed shadowable chain PersMinKeyArena memos {minkey_memos} exceeded near-linear budget"
            );
        }
    }
}

#[test]
fn static_dispatch_view_and_alias_oracles_detect_in_place_module_mutations() {
    use crate::dataflow::alias::Rung1AliasOracle;
    use crate::dataflow::pta::{PtaConfig, Rung2AliasOracle, analyze};
    use erek_ir::function::{Inst, Value};
    use erek_ir::module::{
        ClassData, ClassRole, Dialect, FuncRole, SourceLang, StaticClassType, StaticNominalRole,
    };
    use erek_ir::ty::{StaticTy, Ty};

    let mut m = Module::with_dialect(Dialect::StaticArkTS);
    let push_cls = |m: &mut Module, desc: &str, sup: Option<ClassId>| {
        let cid = ClassId::new(m.classes.len() as u32);
        let sym = m.sym.intern(desc);
        let mut cls = ClassData::new(sym, sym);
        cls.modifiers = Modifiers::PUBLIC;
        cls.source_lang = SourceLang::ArkTS;
        cls.role = ClassRole::Normal;
        cls.super_class = sup;
        m.classes.push(cls);
        cid
    };

    let obj_cls = push_cls(&mut m, "Lstd/core/Object;", None);
    m.classes[obj_cls.index()].modifiers |= Modifiers::EXTERNAL;
    m.classes[obj_cls.index()].static_type =
        StaticClassType::Nominal(StaticNominalRole::ObjectRoot);
    let target_cls = push_cls(&mut m, "Lpkg/MidTarget;", Some(obj_cls));
    let base_a = push_cls(&mut m, "Lpkg/BaseAlpha;", Some(obj_cls));
    let base_b = push_cls(&mut m, "Lpkg/BaseBeta;", Some(obj_cls));
    let union_carrier = push_cls(&mut m, "{ULpkg/BaseAlpha;Lpkg/BaseBeta;}", None);
    m.classes[union_carrier.index()].static_type = StaticClassType::Union {
        members: Box::from([Ty::Static(StaticTy::Reference(base_a))]),
    };
    let null_cls = push_cls(&mut m, "Lstd/core/Null;", Some(obj_cls));
    m.classes[null_cls.index()].static_type = StaticClassType::Nominal(StaticNominalRole::NullType);
    let ets_global = push_cls(&mut m, "LETSGLOBAL;", Some(obj_cls));
    m.classes[ets_global.index()].role = ClassRole::Global;
    assert!(m.classes.len() >= 5);

    // Start with `target_cls <: base_a`.
    m.classes[target_cls.index()].super_class = Some(base_a);

    let (main_fid, _, b_main) = add_static_arkts_test_method(
        &mut m,
        ets_global,
        "func_main_0",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::STATIC),
        Vec::new(),
        Some(Ty::Static(StaticTy::Void)),
        true,
    );
    m.functions[main_fid.index()].role = FuncRole::ModuleInit;
    let b_main = b_main.expect("main");

    let emit_val = |m: &mut Module, op: Op, ty: Ty| -> (InstId, ValueId) {
        let iid = InstId::new(m.insts.len() as u32);
        let vid = ValueId::new(m.values.len() as u32);
        m.insts.push(Inst {
            op,
            result: Some(vid),
            block: b_main,
            loc: None,
        });
        m.values.push(Value {
            def: ValueDef::Inst(iid),
            ty,
        });
        m.block_mut(b_main).expect("block").insts.push(iid);
        (iid, vid)
    };

    let (first_null_iid, first_null_vid) = emit_val(
        &mut m,
        Op::EtsNullValue,
        Ty::Static(StaticTy::Reference(null_cls)),
    );
    let (second_null_iid, second_null_vid) = emit_val(
        &mut m,
        Op::EtsNullValue,
        Ty::Static(StaticTy::Reference(null_cls)),
    );
    let (target_site, v_target) = emit_val(
        &mut m,
        Op::NewObject { class: target_cls },
        Ty::Static(StaticTy::Reference(target_cls)),
    );
    let (base_b_site, v_base_b) = emit_val(
        &mut m,
        Op::NewObject { class: base_b },
        Ty::Static(StaticTy::Reference(base_b)),
    );
    let (cast_to_b_iid, v_cast_b) = emit_val(
        &mut m,
        Op::CheckCast {
            val: v_target,
            target: base_b,
            non_null: false,
        },
        Ty::Static(StaticTy::Reference(base_b)),
    );
    let (cast_b_to_c1_iid, v_cast_b_to_c1) = emit_val(
        &mut m,
        Op::CheckCast {
            val: v_base_b,
            target: target_cls,
            non_null: false,
        },
        Ty::Static(StaticTy::Reference(target_cls)),
    );
    emit_void(&mut m, b_main, Op::Return { value: None });

    let classes_ptr_before = m.classes.as_ptr();
    let classes_len_before = m.classes.len();
    let insts_ptr_before = m.insts.as_ptr();
    let insts_len_before = m.insts.len();
    assert!(classes_len_before >= 5 && classes_len_before / 2 != 1);

    let stale_cg = CallGraph::build(&m);
    assert!(stale_cg.is_static_subtype_of(&m, target_cls, base_a));
    assert!(!stale_cg.is_static_subtype_of(&m, target_cls, base_b));
    assert!(!stale_cg.is_static_subtype_of(&m, base_b, target_cls));
    assert_eq!(
        stale_cg
            .static_dispatch_for(&m)
            .canonical_ets_null_site()
            .inst_id(),
        Some(first_null_iid)
    );

    // 1. Mutate ONLY `m.classes[1].super_class` (`target_cls`) in place from `base_a` to `base_b`.
    assert_eq!(target_cls.index(), 1);
    m.classes[1].super_class = Some(base_b);
    assert_eq!(m.classes.as_ptr(), classes_ptr_before);
    assert_eq!(m.classes.len(), classes_len_before);

    let fresh_after_sup = CallGraph::build(&m);
    let view_sup = stale_cg.static_dispatch_for(&m);
    assert!(!view_sup.is_static_subtype_of(target_cls, base_a));
    assert!(view_sup.is_static_subtype_of(target_cls, base_b));
    assert_eq!(
        stale_cg.is_static_subtype_of(&m, target_cls, base_b),
        fresh_after_sup.is_static_subtype_of(&m, target_cls, base_b)
    );
    let r1_sup = Rung1AliasOracle::new(&m, &stale_cg);
    assert_eq!(
        r1_sup.query(v_cast_b, cast_to_b_iid).sites.as_slice(),
        &[target_site]
    );
    assert!(
        r1_sup
            .query(v_cast_b_to_c1, cast_b_to_c1_iid)
            .sites
            .is_empty()
    );
    let pta_sup = analyze(&m, &stale_cg, &PtaConfig::default()).into_parts();
    let r2_sup = Rung2AliasOracle::new(&m, pta_sup.tables, pta_sup.stats);
    assert_eq!(
        r2_sup.query(v_cast_b, cast_to_b_iid).sites.as_slice(),
        &[target_site]
    );
    assert!(
        r2_sup
            .query(v_cast_b_to_c1, cast_b_to_c1_iid)
            .sites
            .is_empty()
    );

    // 2. Mutate ONLY `m.classes[1].static_type` (`StaticClassType::Union { members }`) in place.
    let stale_before_union = CallGraph::build(&m);
    assert!(!stale_before_union.is_static_subtype_of(&m, base_b, target_cls));
    m.classes[1].super_class = None;
    m.classes[1].static_type = StaticClassType::Union {
        members: Box::from([
            Ty::Static(StaticTy::Reference(base_a)),
            Ty::Static(StaticTy::Reference(base_b)),
        ]),
    };
    assert_eq!(m.classes.as_ptr(), classes_ptr_before);
    assert_eq!(m.classes.len(), classes_len_before);

    let fresh_after_union = CallGraph::build(&m);
    assert!(stale_before_union.is_static_subtype_of(&m, base_b, target_cls));
    assert_eq!(
        stale_before_union
            .static_dispatch_for(&m)
            .is_static_subtype_of(base_b, target_cls),
        fresh_after_union.is_static_subtype_of(&m, base_b, target_cls)
    );
    let r1_union = Rung1AliasOracle::new(&m, &stale_before_union);
    assert_eq!(
        r1_union
            .query(v_cast_b_to_c1, cast_b_to_c1_iid)
            .sites
            .as_slice(),
        &[base_b_site]
    );
    let pta_union = analyze(&m, &stale_before_union, &PtaConfig::default()).into_parts();
    let r2_union = Rung2AliasOracle::new(&m, pta_union.tables, pta_union.stats);
    assert_eq!(
        r2_union
            .query(v_cast_b_to_c1, cast_b_to_c1_iid)
            .sites
            .as_slice(),
        &[base_b_site]
    );

    // 3. Replace `first_null_iid` (`Op::EtsNullValue`) in `m.insts` in place with
    // `Op::Mov { src: second_null_vid }` without changing `m.insts.len()` or `m.insts.as_ptr()`.
    let stale_before_null = CallGraph::build(&m);
    assert_eq!(
        stale_before_null
            .static_dispatch_for(&m)
            .canonical_ets_null_site()
            .inst_id(),
        Some(first_null_iid)
    );
    m.insts[first_null_iid.index()].op = Op::Mov {
        src: second_null_vid,
    };
    assert_eq!(m.insts.as_ptr(), insts_ptr_before);
    assert_eq!(m.insts.len(), insts_len_before);

    let fresh_after_null = CallGraph::build(&m);
    assert_eq!(
        fresh_after_null
            .static_dispatch_for(&m)
            .canonical_ets_null_site()
            .inst_id(),
        Some(second_null_iid)
    );
    assert_eq!(
        stale_before_null
            .static_dispatch_for(&m)
            .canonical_ets_null_site()
            .inst_id(),
        Some(second_null_iid)
    );
    let r1_null = Rung1AliasOracle::new(&m, &stale_before_null);
    assert_eq!(
        r1_null.canonical_ets_null_site().inst_id(),
        Some(second_null_iid)
    );
    assert_eq!(
        r1_null
            .query(first_null_vid, cast_to_b_iid)
            .sites
            .as_slice(),
        &[second_null_iid]
    );
    let pta_null = analyze(&m, &stale_before_null, &PtaConfig::default()).into_parts();
    let r2_null = Rung2AliasOracle::new(&m, pta_null.tables, pta_null.stats);
    assert_eq!(
        r2_null.canonical_ets_null_site().inst_id(),
        Some(second_null_iid)
    );
    assert_eq!(
        r2_null
            .query(first_null_vid, cast_to_b_iid)
            .sites
            .as_slice(),
        &[second_null_iid]
    );
    let _ = union_carrier;
}

#[test]
fn standalone_static_method_lookup_handles_many_external_marker_interfaces_linearly() {
    use crate::callgraph::{
        resolve_static_named_method_on_class, resolve_static_virtual_method_on_class,
    };
    use erek_ir::module::{
        ClassData, ClassRole, Dialect, SourceLang, StaticClassType, StaticNominalRole,
    };
    use erek_ir::ty::{StaticTy, Ty};

    let mut m = Module::with_dialect(Dialect::StaticArkTS);
    let push_cls = |m: &mut Module,
                    desc: &str,
                    modifiers: Modifiers,
                    sup: Option<ClassId>,
                    ifaces: Vec<ClassId>| {
        let cid = ClassId::new(m.classes.len() as u32);
        let sym = m.sym.intern(desc);
        let mut cls = ClassData::new(sym, sym);
        cls.modifiers = modifiers;
        cls.source_lang = SourceLang::ArkTS;
        cls.role = ClassRole::Normal;
        cls.super_class = sup;
        cls.interfaces = ifaces;
        m.classes.push(cls);
        cid
    };

    let obj_cls = push_cls(
        &mut m,
        "Lstd/core/Object;",
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        None,
        Vec::new(),
    );
    m.classes[obj_cls.index()].static_type =
        StaticClassType::Nominal(StaticNominalRole::ObjectRoot);

    let mut marker_ifaces = Vec::with_capacity(65);
    for idx in 0..64 {
        let desc = format!("Lext/IMarker{idx};");
        let ext_marker = push_cls(
            &mut m,
            &desc,
            Modifiers::PUBLIC
                .union(Modifiers::INTERFACE)
                .union(Modifiers::EXTERNAL),
            Some(obj_cls),
            Vec::new(),
        );
        marker_ifaces.push(ext_marker);
    }

    // External stub redirecting to concrete internal `Lpkg/IDefault;` (`#146`).
    let ext_default_stub = push_cls(
        &mut m,
        "Lpkg/IDefault;",
        Modifiers::PUBLIC
            .union(Modifiers::INTERFACE)
            .union(Modifiers::EXTERNAL),
        Some(obj_cls),
        Vec::new(),
    );
    marker_ifaces.push(ext_default_stub);

    let def_iface = push_cls(
        &mut m,
        "Lpkg/IDefault;",
        Modifiers::PUBLIC.union(Modifiers::INTERFACE),
        Some(obj_cls),
        Vec::new(),
    );
    let (def_ping, _, b_ping) = add_static_arkts_test_method(
        &mut m,
        def_iface,
        "ping",
        FunctionKind::Function,
        Modifiers::PUBLIC,
        Vec::new(),
        Some(Ty::Static(StaticTy::Void)),
        true,
    );
    emit_void(&mut m, b_ping.expect("body"), Op::Return { value: None });

    let impl_cls = push_cls(
        &mut m,
        "Lpkg/ImplMany;",
        Modifiers::PUBLIC.union(Modifiers::FINAL),
        Some(obj_cls),
        marker_ifaces,
    );

    let verify = erek_ir::verify_module(&m);
    assert!(verify.is_ok(), "valid IR: {:?}", verify.errors);

    let ping_sym = m.sym.intern("ping");
    let cg = CallGraph::build(&m);
    let view = cg.static_dispatch_for(&m);
    assert_eq!(
        resolve_static_virtual_method_on_class(&m, impl_cls, def_ping),
        Some(def_ping)
    );
    assert_eq!(
        view.resolve_virtual_method(impl_cls, def_ping),
        Some(def_ping)
    );
    assert_eq!(
        resolve_static_named_method_on_class(&m, impl_cls, ping_sym, Some(0)),
        Some(def_ping)
    );
    assert_eq!(
        view.resolve_named_method(impl_cls, ping_sym, Some(0)),
        Some(def_ping)
    );
}

#[test]
fn persistent_static_accessor_arena_512_class_getter_chain_scales_log_linearly() {
    use crate::dataflow::pta::{PtaConfig, Rung2AliasOracle, analyze};
    use erek_ir::function::{Inst, Value};
    use erek_ir::module::{
        ClassData, ClassRole, Dialect, FuncRole, SourceLang, StaticCallableRole, StaticClassType,
        StaticNominalRole,
    };
    use erek_ir::ty::{StaticTy, Ty};

    const CHAIN_LEN: usize = 512;
    let mut m = Module::with_dialect(Dialect::StaticArkTS);

    let push_cls = |m: &mut Module,
                    desc: &str,
                    modifiers: Modifiers,
                    role: ClassRole,
                    sup: Option<ClassId>| {
        let cid = ClassId::new(m.classes.len() as u32);
        let sym = m.sym.intern(desc);
        let mut cls = ClassData::new(sym, sym);
        cls.modifiers = modifiers;
        cls.source_lang = SourceLang::ArkTS;
        cls.role = role;
        cls.super_class = sup;
        m.classes.push(cls);
        cid
    };

    let obj_cls = push_cls(
        &mut m,
        "Lstd/core/Object;",
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        ClassRole::Normal,
        None,
    );
    m.classes[obj_cls.index()].static_type =
        StaticClassType::Nominal(StaticNominalRole::ObjectRoot);

    let global_cls = push_cls(
        &mut m,
        "Lpkg/ETSGLOBAL;",
        Modifiers::PUBLIC,
        ClassRole::Global,
        Some(obj_cls),
    );
    let payload_cls = push_cls(
        &mut m,
        "Lpkg/Payload;",
        Modifiers::PUBLIC.union(Modifiers::FINAL),
        ClassRole::Normal,
        Some(obj_cls),
    );
    let payload_ty = Ty::Static(StaticTy::Reference(payload_cls));

    // Pre-intern stripped property symbols before getters to verify encounter-order slot
    // locality (`#146`).
    let mut prop_syms = Vec::with_capacity(CHAIN_LEN);
    for idx in 0..CHAIN_LEN {
        prop_syms.push(m.sym.intern(&format!("p_{idx}")));
    }

    let mut chain_classes = Vec::with_capacity(CHAIN_LEN);
    let mut getter_fids = Vec::with_capacity(CHAIN_LEN);
    let mut alloc_sites = Vec::with_capacity(CHAIN_LEN);
    let mut prev_sup = obj_cls;

    for idx in 0..CHAIN_LEN {
        let cid = push_cls(
            &mut m,
            &format!("Lpkg/Chain{idx};"),
            Modifiers::PUBLIC,
            ClassRole::Normal,
            Some(prev_sup),
        );
        let getter_name = format!("%%get-p_{idx}");
        let (gfid, _, b_opt) = add_static_arkts_test_method(
            &mut m,
            cid,
            &getter_name,
            FunctionKind::Function,
            Modifiers::PUBLIC,
            Vec::new(),
            Some(payload_ty.clone()),
            true,
        );
        m.functions[gfid.index()].static_role = StaticCallableRole::AccessorGetter;
        let blk = b_opt.expect("getter block");
        let alloc_iid = InstId::new(m.insts.len() as u32);
        let alloc_vid = ValueId::new(m.values.len() as u32);
        m.insts.push(Inst {
            op: Op::NewObject { class: payload_cls },
            result: Some(alloc_vid),
            block: blk,
            loc: None,
        });
        m.values.push(Value {
            def: ValueDef::Inst(alloc_iid),
            ty: payload_ty.clone(),
        });
        m.block_mut(blk).expect("block").insts.push(alloc_iid);
        emit_void(
            &mut m,
            blk,
            Op::Return {
                value: Some(alloc_vid),
            },
        );
        chain_classes.push(cid);
        getter_fids.push(gfid);
        alloc_sites.push(alloc_iid);
        prev_sup = cid;
    }

    let leaf_cls = chain_classes[CHAIN_LEN - 1];
    let leaf_ty = Ty::Static(StaticTy::Reference(leaf_cls));
    let (main_fid, _, b_main_opt) = add_static_arkts_test_method(
        &mut m,
        global_cls,
        "func_main_0",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::STATIC),
        Vec::new(),
        Some(Ty::Static(StaticTy::Void)),
        true,
    );
    m.functions[main_fid.index()].role = FuncRole::ModuleInit;
    let b_main = b_main_opt.expect("main block");
    let leaf_iid = InstId::new(m.insts.len() as u32);
    let leaf_vid = ValueId::new(m.values.len() as u32);
    m.insts.push(Inst {
        op: Op::NewObject { class: leaf_cls },
        result: Some(leaf_vid),
        block: b_main,
        loc: None,
    });
    m.values.push(Value {
        def: ValueDef::Inst(leaf_iid),
        ty: leaf_ty,
    });
    m.block_mut(b_main).expect("block").insts.push(leaf_iid);

    let load_first_iid = InstId::new(m.insts.len() as u32);
    let load_first_vid = ValueId::new(m.values.len() as u32);
    m.insts.push(Inst {
        op: Op::EtsLoadByName {
            obj: leaf_vid,
            field: prop_syms[0],
        },
        result: Some(load_first_vid),
        block: b_main,
        loc: None,
    });
    m.values.push(Value {
        def: ValueDef::Inst(load_first_iid),
        ty: payload_ty.clone(),
    });
    m.block_mut(b_main)
        .expect("block")
        .insts
        .push(load_first_iid);

    let load_last_iid = InstId::new(m.insts.len() as u32);
    let load_last_vid = ValueId::new(m.values.len() as u32);
    m.insts.push(Inst {
        op: Op::EtsLoadByName {
            obj: leaf_vid,
            field: prop_syms[CHAIN_LEN - 1],
        },
        result: Some(load_last_vid),
        block: b_main,
        loc: None,
    });
    m.values.push(Value {
        def: ValueDef::Inst(load_last_iid),
        ty: payload_ty,
    });
    m.block_mut(b_main)
        .expect("block")
        .insts
        .push(load_last_iid);
    let ret_iid = InstId::new(m.insts.len() as u32);
    emit_void(&mut m, b_main, Op::Return { value: None });

    let verify = erek_ir::verify_module(&m);
    assert!(verify.is_ok(), "valid IR: {:?}", verify.errors);

    let cg = CallGraph::build(&m);
    let tables = cg.shared_static_tables(&m);
    let leaf_acc = tables
        .static_accessors_of(leaf_cls)
        .expect("leaf class accessors");
    for idx in 0..CHAIN_LEN {
        assert_eq!(leaf_acc.getters_for(prop_syms[idx]), &[getter_fids[idx]]);
        let raw_get_sym = m
            .sym
            .get(&format!("%%get-p_{idx}"))
            .expect("getter sym exists");
        assert_eq!(leaf_acc.getters_for(raw_get_sym), &[getter_fids[idx]]);
    }
    assert_eq!(leaf_acc.all_getters(), getter_fids);

    let (prop_nodes, bit_nodes) = tables.accessor_arena_node_counts();
    assert!(
        prop_nodes + bit_nodes <= 16 * CHAIN_LEN,
        "expected O(N log N) persistent accessor arena nodes (<= {}), got prop={prop_nodes} + bit={bit_nodes} = {}",
        16 * CHAIN_LEN,
        prop_nodes + bit_nodes
    );

    let pta_parts = analyze(&m, &cg, &PtaConfig::default()).into_parts();
    let r2 = Rung2AliasOracle::new(&m, pta_parts.tables, pta_parts.stats);
    assert_eq!(
        r2.query(load_first_vid, ret_iid).sites.as_slice(),
        &[alloc_sites[0]]
    );
    assert_eq!(
        r2.query(load_last_vid, ret_iid).sites.as_slice(),
        &[alloc_sites[CHAIN_LEN - 1]]
    );
}

#[test]
fn static_accessor_arena_512_unrelated_interfaces_on_large_dag_retains_all_getters() {
    use erek_ir::module::{
        ClassData, ClassRole, Dialect, SourceLang, StaticCallableRole, StaticClassType,
        StaticNominalRole,
    };
    use erek_ir::ty::{StaticTy, Ty};

    const NUM_UNRELATED_IFACES: usize = 512;
    const EXTRA_DAG_CLASSES: usize = 1_600;
    let mut m = Module::with_dialect(Dialect::StaticArkTS);

    let push_cls = |m: &mut Module,
                    desc: &str,
                    modifiers: Modifiers,
                    sup: Option<ClassId>,
                    ifaces: Vec<ClassId>| {
        let cid = ClassId::new(m.classes.len() as u32);
        let sym = m.sym.intern(desc);
        let mut cls = ClassData::new(sym, sym);
        cls.modifiers = modifiers;
        cls.source_lang = SourceLang::ArkTS;
        cls.role = ClassRole::Normal;
        cls.super_class = sup;
        cls.interfaces = ifaces;
        m.classes.push(cls);
        cid
    };

    let obj_cls = push_cls(
        &mut m,
        "Lstd/core/Object;",
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        None,
        Vec::new(),
    );
    m.classes[obj_cls.index()].static_type =
        StaticClassType::Nominal(StaticNominalRole::ObjectRoot);

    // Populate > 2,048 distinct nominal SCCs so `StaticTypeIndex` runs in `LargeDag` mode (`#146`).
    for idx in 0..EXTRA_DAG_CLASSES {
        let _ = push_cls(
            &mut m,
            &format!("Lpkg/Filler{idx};"),
            Modifiers::PUBLIC,
            Some(obj_cls),
            Vec::new(),
        );
    }

    let shared_sym = m.sym.intern("shared");
    let mut iface_cids = Vec::with_capacity(NUM_UNRELATED_IFACES);
    let mut iface_getters = Vec::with_capacity(NUM_UNRELATED_IFACES);
    for idx in 0..NUM_UNRELATED_IFACES {
        let icid = push_cls(
            &mut m,
            &format!("Lpkg/IShared{idx};"),
            Modifiers::PUBLIC.union(Modifiers::INTERFACE),
            Some(obj_cls),
            Vec::new(),
        );
        let (gfid, _, b_opt) = add_static_arkts_test_method(
            &mut m,
            icid,
            "%%get-shared",
            FunctionKind::Function,
            Modifiers::PUBLIC,
            Vec::new(),
            Some(Ty::Static(StaticTy::I32)),
            true,
        );
        m.functions[gfid.index()].static_role = StaticCallableRole::AccessorGetter;
        let blk = b_opt.expect("default interface getter body");
        let zero_cid = m.consts.intern(erek_ir::consts::Const::Int32(idx as u32));
        let zero_vid = emit(&mut m, blk, Op::LoadConst(zero_cid));
        m.values[zero_vid.index()].ty = Ty::Static(StaticTy::I32);
        emit_void(
            &mut m,
            blk,
            Op::Return {
                value: Some(zero_vid),
            },
        );
        iface_cids.push(icid);
        iface_getters.push(gfid);
    }

    let sub_iface = push_cls(
        &mut m,
        "Lpkg/ISharedSub0;",
        Modifiers::PUBLIC.union(Modifiers::INTERFACE),
        Some(obj_cls),
        vec![iface_cids[0]],
    );
    let (sub_getter, _, b_sub_opt) = add_static_arkts_test_method(
        &mut m,
        sub_iface,
        "%%get-shared",
        FunctionKind::Function,
        Modifiers::PUBLIC,
        Vec::new(),
        Some(Ty::Static(StaticTy::I32)),
        true,
    );
    m.functions[sub_getter.index()].static_role = StaticCallableRole::AccessorGetter;
    let blk_sub = b_sub_opt.expect("sub getter body");
    let sub_const = m.consts.intern(erek_ir::consts::Const::Int32(999));
    let sub_val = emit(&mut m, blk_sub, Op::LoadConst(sub_const));
    m.values[sub_val.index()].ty = Ty::Static(StaticTy::I32);
    emit_void(
        &mut m,
        blk_sub,
        Op::Return {
            value: Some(sub_val),
        },
    );

    let impl_all = push_cls(
        &mut m,
        "Lpkg/ImplAll512;",
        Modifiers::PUBLIC.union(Modifiers::FINAL),
        Some(obj_cls),
        iface_cids.clone(),
    );
    let mut with_sub = iface_cids.clone();
    with_sub.push(sub_iface);
    let impl_shadowed = push_cls(
        &mut m,
        "Lpkg/ImplShadowed512;",
        Modifiers::PUBLIC.union(Modifiers::FINAL),
        Some(obj_cls),
        with_sub,
    );

    assert!(m.classes.len() > 2_048);
    let verify = erek_ir::verify_module(&m);
    assert!(verify.is_ok(), "valid IR: {:?}", verify.errors);

    let cg = CallGraph::build(&m);
    let tables = cg.shared_static_tables(&m);

    let acc_all = tables.static_accessors_of(impl_all).expect("ImplAll512");
    assert_eq!(acc_all.getters_for(shared_sym), iface_getters.as_slice());
    assert_eq!(acc_all.all_getters(), iface_getters);

    let acc_shad = tables
        .static_accessors_of(impl_shadowed)
        .expect("ImplShadowed512");
    let mut expected_shad: Vec<FuncId> = iface_getters[1..].to_vec();
    expected_shad.push(sub_getter);
    expected_shad.sort_unstable();
    assert_eq!(acc_shad.getters_for(shared_sym), expected_shad.as_slice());
}

#[test]
fn static_getters_resolve_after_symbol_table_drop_index_with_2048_symbols_and_256_getters() {
    use crate::dataflow::pta::{PtaConfig, Rung2AliasOracle, analyze};
    use erek_ir::function::{Inst, Value};
    use erek_ir::module::{
        ClassData, ClassRole, Dialect, FuncRole, SourceLang, StaticCallableRole, StaticClassType,
        StaticNominalRole,
    };
    use erek_ir::ty::{StaticTy, Ty};

    const NUM_GETTERS: usize = 256;
    let mut m = Module::with_dialect(Dialect::StaticArkTS);

    for idx in 0..2_048 {
        let _ = m.sym.intern(&format!("noise_symbol_padding_{idx}"));
    }

    let push_cls = |m: &mut Module, desc: &str, modifiers: Modifiers, role: ClassRole| {
        let cid = ClassId::new(m.classes.len() as u32);
        let sym = m.sym.intern(desc);
        let mut cls = ClassData::new(sym, sym);
        cls.modifiers = modifiers;
        cls.source_lang = SourceLang::ArkTS;
        cls.role = role;
        m.classes.push(cls);
        cid
    };

    let obj_cls = push_cls(
        &mut m,
        "Lstd/core/Object;",
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        ClassRole::Normal,
    );
    m.classes[obj_cls.index()].static_type =
        StaticClassType::Nominal(StaticNominalRole::ObjectRoot);

    let global_cls = push_cls(
        &mut m,
        "Lpkg/ETSGLOBAL;",
        Modifiers::PUBLIC,
        ClassRole::Global,
    );
    m.classes[global_cls.index()].super_class = Some(obj_cls);

    let item_cls = push_cls(
        &mut m,
        "Lpkg/Item;",
        Modifiers::PUBLIC.union(Modifiers::FINAL),
        ClassRole::Normal,
    );
    m.classes[item_cls.index()].super_class = Some(obj_cls);
    let item_ty = Ty::Static(StaticTy::Reference(item_cls));

    let holder_cls = push_cls(
        &mut m,
        "Lpkg/Holder;",
        Modifiers::PUBLIC.union(Modifiers::FINAL),
        ClassRole::Normal,
    );
    m.classes[holder_cls.index()].super_class = Some(obj_cls);
    let holder_ty = Ty::Static(StaticTy::Reference(holder_cls));

    let mut prop_syms = Vec::with_capacity(NUM_GETTERS);
    let mut getter_fids = Vec::with_capacity(NUM_GETTERS);
    let mut getter_sites = Vec::with_capacity(NUM_GETTERS);
    for idx in 0..NUM_GETTERS {
        let psym = m.sym.intern(&format!("g_{idx}"));
        let (gfid, _, b_opt) = add_static_arkts_test_method(
            &mut m,
            holder_cls,
            &format!("%%get-g_{idx}"),
            FunctionKind::Function,
            Modifiers::PUBLIC,
            Vec::new(),
            Some(item_ty.clone()),
            true,
        );
        m.functions[gfid.index()].static_role = StaticCallableRole::AccessorGetter;
        let blk = b_opt.expect("getter body");
        let site_iid = InstId::new(m.insts.len() as u32);
        let site_vid = ValueId::new(m.values.len() as u32);
        m.insts.push(Inst {
            op: Op::NewObject { class: item_cls },
            result: Some(site_vid),
            block: blk,
            loc: None,
        });
        m.values.push(Value {
            def: ValueDef::Inst(site_iid),
            ty: item_ty.clone(),
        });
        m.block_mut(blk).expect("block").insts.push(site_iid);
        emit_void(
            &mut m,
            blk,
            Op::Return {
                value: Some(site_vid),
            },
        );
        prop_syms.push(psym);
        getter_fids.push(gfid);
        getter_sites.push(site_iid);
    }

    let (main_fid, _, b_main_opt) = add_static_arkts_test_method(
        &mut m,
        global_cls,
        "func_main_0",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::STATIC),
        Vec::new(),
        Some(Ty::Static(StaticTy::Void)),
        true,
    );
    m.functions[main_fid.index()].role = FuncRole::ModuleInit;
    let b_main = b_main_opt.expect("main block");
    let holder_iid = InstId::new(m.insts.len() as u32);
    let holder_vid = ValueId::new(m.values.len() as u32);
    m.insts.push(Inst {
        op: Op::NewObject { class: holder_cls },
        result: Some(holder_vid),
        block: b_main,
        loc: None,
    });
    m.values.push(Value {
        def: ValueDef::Inst(holder_iid),
        ty: holder_ty,
    });
    m.block_mut(b_main).expect("block").insts.push(holder_iid);

    let sample_idx = NUM_GETTERS - 1;
    let load_iid = InstId::new(m.insts.len() as u32);
    let load_vid = ValueId::new(m.values.len() as u32);
    m.insts.push(Inst {
        op: Op::EtsLoadByName {
            obj: holder_vid,
            field: prop_syms[sample_idx],
        },
        result: Some(load_vid),
        block: b_main,
        loc: None,
    });
    m.values.push(Value {
        def: ValueDef::Inst(load_iid),
        ty: item_ty,
    });
    m.block_mut(b_main).expect("block").insts.push(load_iid);
    let ret_iid = InstId::new(m.insts.len() as u32);
    emit_void(&mut m, b_main, Op::Return { value: None });

    let verify = erek_ir::verify_module(&m);
    assert!(verify.is_ok(), "valid IR: {:?}", verify.errors);
    assert!(m.sym.len() >= 2_048);

    // Pre-drop `CallGraph` must retain valid bound tables after `drop_index()` (`#146`).
    let cg_before_drop = CallGraph::build(&m);
    m.sym.drop_index();
    assert!(!m.sym.has_index());
    assert!(cg_before_drop.bound_static_tables_for(&m).is_some());

    // Fresh `CallGraph::build` and Rung-2 PTA after `drop_index()` resolve all 256 stripped getters.
    let cg_after_drop = CallGraph::build(&m);
    assert!(
        !m.sym.has_index(),
        "analysis must not rebuild dropped index"
    );
    let tables = cg_after_drop.shared_static_tables(&m);
    let acc = tables.static_accessors_of(holder_cls).expect("Holder");
    for idx in 0..NUM_GETTERS {
        assert_eq!(acc.getters_for(prop_syms[idx]), &[getter_fids[idx]]);
    }

    let pta_parts = analyze(&m, &cg_after_drop, &PtaConfig::default()).into_parts();
    let r2 = Rung2AliasOracle::new(&m, pta_parts.tables, pta_parts.stats);
    assert_eq!(
        r2.query(load_vid, ret_iid).sites.as_slice(),
        &[getter_sites[sample_idx]]
    );
}

#[test]
fn lone_surrogate_raw_mutf8_static_getter_and_setter_match_stripped_raw_property() {
    use crate::dataflow::pta::{PtaConfig, Rung2AliasOracle, analyze};
    use erek_ir::frame::FrameAbi;
    use erek_ir::function::{Inst, Value};
    use erek_ir::module::{
        ClassData, ClassRole, Dialect, FieldData, FuncRole, Signature, SourceLang, StaticClassType,
        StaticNominalRole,
    };
    use erek_ir::ty::{StaticTy, Ty};

    let mut m = Module::with_dialect(Dialect::StaticArkTS);

    let push_cls = |m: &mut Module, desc: &str, modifiers: Modifiers, role: ClassRole| {
        let cid = ClassId::new(m.classes.len() as u32);
        let sym = m.sym.intern(desc);
        let mut cls = ClassData::new(sym, sym);
        cls.modifiers = modifiers;
        cls.source_lang = SourceLang::ArkTS;
        cls.role = role;
        m.classes.push(cls);
        cid
    };

    let obj_cls = push_cls(
        &mut m,
        "Lstd/core/Object;",
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        ClassRole::Normal,
    );
    m.classes[obj_cls.index()].static_type =
        StaticClassType::Nominal(StaticNominalRole::ObjectRoot);

    let global_cls = push_cls(
        &mut m,
        "Lpkg/ETSGLOBAL;",
        Modifiers::PUBLIC,
        ClassRole::Global,
    );
    m.classes[global_cls.index()].super_class = Some(obj_cls);

    let svc_cls = push_cls(
        &mut m,
        "Lpkg/RawSvc;",
        Modifiers::PUBLIC.union(Modifiers::FINAL),
        ClassRole::Normal,
    );
    m.classes[svc_cls.index()].super_class = Some(obj_cls);
    let (svc_run_fid, _, b_run_opt) = add_static_arkts_test_method(
        &mut m,
        svc_cls,
        "run",
        FunctionKind::Function,
        Modifiers::PUBLIC,
        Vec::new(),
        Some(Ty::Static(StaticTy::Void)),
        true,
    );
    emit_void(
        &mut m,
        b_run_opt.expect("run body"),
        Op::Return { value: None },
    );
    let svc_ty = Ty::Static(StaticTy::Reference(svc_cls));

    let box_cls = push_cls(
        &mut m,
        "Lpkg/RawBox;",
        Modifiers::PUBLIC.union(Modifiers::FINAL),
        ClassRole::Normal,
    );
    m.classes[box_cls.index()].super_class = Some(obj_cls);
    let backing_sym = m.sym.intern("_backing");
    let backing_fid = erek_ir::FieldId::new(0);
    m.classes[box_cls.index()].fields.push(FieldData {
        name: backing_sym,
        ty: svc_ty.clone(),
        modifiers: Modifiers::PRIVATE,
        initial_value: None,
        annotations: Vec::new(),
    });
    let box_ty = Ty::Static(StaticTy::Reference(box_cls));

    let raw_prop_sym = m.sym.intern_raw_mutf8(b"raw\xED\xA0\x80");
    let raw_get_sym = m.sym.intern_raw_mutf8(b"%%get-raw\xED\xA0\x80");
    let raw_set_sym = m.sym.intern_raw_mutf8(b"%%set-raw\xED\xA0\x80");
    assert!(m.sym.as_str(raw_prop_sym).is_none());
    assert!(m.sym.as_str(raw_get_sym).is_none());
    assert!(m.sym.as_str(raw_set_sym).is_none());

    // Getter & setter carry `FunctionKind::Function` and `StaticCallableRole::Regular`
    // so classification relies on `b"%%get-"` / `b"%%set-"` raw byte prefix matching (`#146`).
    let getter_fid = FuncId::new(m.functions.len() as u32);
    let getter_this = ValueId::new(m.values.len() as u32);
    m.values.push(Value {
        def: ValueDef::Param(0),
        ty: box_ty.clone(),
    });
    let b_get = erek_ir::BlockId::new(m.blocks.len() as u32);
    m.blocks.push(erek_ir::function::Block::default());
    let mut getter_fd = FunctionData::with_dialect_and_modifiers(
        box_cls,
        raw_get_sym,
        FunctionKind::Function,
        Dialect::StaticArkTS,
        Modifiers::PUBLIC,
    );
    getter_fd.frame_abi = FrameAbi::for_static_arkts(false);
    getter_fd.params = vec![getter_this];
    getter_fd.sig = Some(Signature {
        return_ty: Some(svc_ty.clone()),
        param_tys: vec![box_ty.clone()],
    });
    getter_fd.blocks = vec![b_get];
    m.functions.push(getter_fd);
    m.classes[box_cls.index()].methods.push(getter_fid);

    let get_load_iid = InstId::new(m.insts.len() as u32);
    let get_load_vid = ValueId::new(m.values.len() as u32);
    m.insts.push(Inst {
        op: Op::LoadField {
            obj: getter_this,
            class: box_cls,
            field: backing_fid,
        },
        result: Some(get_load_vid),
        block: b_get,
        loc: None,
    });
    m.values.push(Value {
        def: ValueDef::Inst(get_load_iid),
        ty: svc_ty.clone(),
    });
    m.block_mut(b_get).expect("block").insts.push(get_load_iid);
    emit_void(
        &mut m,
        b_get,
        Op::Return {
            value: Some(get_load_vid),
        },
    );

    let setter_fid = FuncId::new(m.functions.len() as u32);
    let setter_this = ValueId::new(m.values.len() as u32);
    m.values.push(Value {
        def: ValueDef::Param(0),
        ty: box_ty.clone(),
    });
    let setter_arg = ValueId::new(m.values.len() as u32);
    m.values.push(Value {
        def: ValueDef::Param(1),
        ty: svc_ty.clone(),
    });
    let b_set = erek_ir::BlockId::new(m.blocks.len() as u32);
    m.blocks.push(erek_ir::function::Block::default());
    let mut setter_fd = FunctionData::with_dialect_and_modifiers(
        box_cls,
        raw_set_sym,
        FunctionKind::Function,
        Dialect::StaticArkTS,
        Modifiers::PUBLIC,
    );
    setter_fd.frame_abi = FrameAbi::for_static_arkts(false);
    setter_fd.params = vec![setter_this, setter_arg];
    setter_fd.sig = Some(Signature {
        return_ty: Some(Ty::Static(StaticTy::Void)),
        param_tys: vec![box_ty.clone(), svc_ty.clone()],
    });
    setter_fd.blocks = vec![b_set];
    m.functions.push(setter_fd);
    m.classes[box_cls.index()].methods.push(setter_fid);
    emit_void(
        &mut m,
        b_set,
        Op::StoreField {
            obj: setter_this,
            class: box_cls,
            field: backing_fid,
            val: setter_arg,
        },
    );
    emit_void(&mut m, b_set, Op::Return { value: None });

    let (main_fid, _, b_main_opt) = add_static_arkts_test_method(
        &mut m,
        global_cls,
        "func_main_0",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::STATIC),
        Vec::new(),
        Some(Ty::Static(StaticTy::Void)),
        true,
    );
    m.functions[main_fid.index()].role = FuncRole::ModuleInit;
    let b_main = b_main_opt.expect("main block");

    let box_iid = InstId::new(m.insts.len() as u32);
    let box_vid = ValueId::new(m.values.len() as u32);
    m.insts.push(Inst {
        op: Op::NewObject { class: box_cls },
        result: Some(box_vid),
        block: b_main,
        loc: None,
    });
    m.values.push(Value {
        def: ValueDef::Inst(box_iid),
        ty: box_ty,
    });
    m.block_mut(b_main).expect("block").insts.push(box_iid);

    let svc_iid = InstId::new(m.insts.len() as u32);
    let svc_vid = ValueId::new(m.values.len() as u32);
    m.insts.push(Inst {
        op: Op::NewObject { class: svc_cls },
        result: Some(svc_vid),
        block: b_main,
        loc: None,
    });
    m.values.push(Value {
        def: ValueDef::Inst(svc_iid),
        ty: svc_ty.clone(),
    });
    m.block_mut(b_main).expect("block").insts.push(svc_iid);

    emit_void(
        &mut m,
        b_main,
        Op::EtsStoreByName {
            obj: box_vid,
            field: raw_prop_sym,
            val: svc_vid,
        },
    );
    let load_iid = InstId::new(m.insts.len() as u32);
    let load_vid = ValueId::new(m.values.len() as u32);
    m.insts.push(Inst {
        op: Op::EtsLoadByName {
            obj: box_vid,
            field: raw_prop_sym,
        },
        result: Some(load_vid),
        block: b_main,
        loc: None,
    });
    m.values.push(Value {
        def: ValueDef::Inst(load_iid),
        ty: Ty::Static(StaticTy::Reference(obj_cls)),
    });
    m.block_mut(b_main).expect("block").insts.push(load_iid);

    let run_sym = m.sym.intern("run");
    let call_iid = InstId::new(m.insts.len() as u32);
    let call_vid = ValueId::new(m.values.len() as u32);
    m.insts.push(Inst {
        op: Op::EtsCallByName {
            receiver: load_vid,
            method: run_sym,
            args: Box::new([]),
        },
        result: Some(call_vid),
        block: b_main,
        loc: None,
    });
    m.values.push(Value {
        def: ValueDef::Inst(call_iid),
        ty: Ty::Static(StaticTy::Void),
    });
    m.block_mut(b_main).expect("block").insts.push(call_iid);
    let ret_iid = InstId::new(m.insts.len() as u32);
    emit_void(&mut m, b_main, Op::Return { value: None });

    let verify = erek_ir::verify_module(&m);
    assert!(verify.is_ok(), "valid IR: {:?}", verify.errors);

    m.sym.drop_index();
    assert!(!m.sym.has_index());

    let cg = CallGraph::build(&m);
    let tables = cg.shared_static_tables(&m);
    let acc = tables
        .static_accessors_of(box_cls)
        .expect("RawBox accessors");
    assert_eq!(acc.getters_for(raw_prop_sym), &[getter_fid]);
    assert_eq!(acc.setters_for(raw_prop_sym), &[setter_fid]);

    let pta_parts = analyze(&m, &cg, &PtaConfig::default()).into_parts();
    assert_eq!(pta_parts.graph.callees_of_call_at(call_iid), &[svc_run_fid]);
    let r2 = Rung2AliasOracle::new(&m, pta_parts.tables, pta_parts.stats);
    assert_eq!(r2.query(load_vid, ret_iid).sites.as_slice(), &[svc_iid]);
}

#[test]
fn discarded_ets_load_by_name_on_open_external_hierarchy_escapes_receiver_before_svc_call() {
    use crate::dataflow::pta::{PtaConfig, Rung2AliasOracle, analyze};
    use erek_ir::function::{Inst, Value};
    use erek_ir::module::{
        ClassData, ClassRole, Dialect, FieldData, FuncRole, SourceLang, StaticClassType,
        StaticNominalRole,
    };
    use erek_ir::ty::{StaticTy, Ty};

    let mut m = Module::with_dialect(Dialect::StaticArkTS);

    let push_cls = |m: &mut Module,
                    desc: &str,
                    modifiers: Modifiers,
                    role: ClassRole,
                    sup: Option<ClassId>,
                    ifaces: Vec<ClassId>| {
        let cid = ClassId::new(m.classes.len() as u32);
        let sym = m.sym.intern(desc);
        let mut cls = ClassData::new(sym, sym);
        cls.modifiers = modifiers;
        cls.source_lang = SourceLang::ArkTS;
        cls.role = role;
        cls.super_class = sup;
        cls.interfaces = ifaces;
        m.classes.push(cls);
        cid
    };

    let obj_cls = push_cls(
        &mut m,
        "Lstd/core/Object;",
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        ClassRole::Normal,
        None,
        Vec::new(),
    );
    m.classes[obj_cls.index()].static_type =
        StaticClassType::Nominal(StaticNominalRole::ObjectRoot);

    let global_cls = push_cls(
        &mut m,
        "Lpkg/ETSGLOBAL;",
        Modifiers::PUBLIC,
        ClassRole::Global,
        Some(obj_cls),
        Vec::new(),
    );

    let ext_base = push_cls(
        &mut m,
        "Lext/OpenBase;",
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        ClassRole::Normal,
        Some(obj_cls),
        Vec::new(),
    );

    let isvc_cls = push_cls(
        &mut m,
        "Lpkg/ISvc;",
        Modifiers::PUBLIC.union(Modifiers::INTERFACE),
        ClassRole::Normal,
        Some(obj_cls),
        Vec::new(),
    );
    let (isvc_run, _, _) = add_static_arkts_test_method(
        &mut m,
        isvc_cls,
        "run",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::ABSTRACT),
        Vec::new(),
        Some(Ty::Static(StaticTy::Void)),
        false,
    );

    let good_svc = push_cls(
        &mut m,
        "Lpkg/GoodSvc;",
        Modifiers::PUBLIC.union(Modifiers::FINAL),
        ClassRole::Normal,
        Some(obj_cls),
        vec![isvc_cls],
    );
    let (_, _, b_good_run) = add_static_arkts_test_method(
        &mut m,
        good_svc,
        "run",
        FunctionKind::Function,
        Modifiers::PUBLIC,
        Vec::new(),
        Some(Ty::Static(StaticTy::Void)),
        true,
    );
    emit_void(
        &mut m,
        b_good_run.expect("body"),
        Op::Return { value: None },
    );

    let alt_svc = push_cls(
        &mut m,
        "Lpkg/AltSvc;",
        Modifiers::PUBLIC.union(Modifiers::FINAL),
        ClassRole::Normal,
        Some(obj_cls),
        vec![isvc_cls],
    );
    let (_, _, b_alt_run) = add_static_arkts_test_method(
        &mut m,
        alt_svc,
        "run",
        FunctionKind::Function,
        Modifiers::PUBLIC,
        Vec::new(),
        Some(Ty::Static(StaticTy::Void)),
        true,
    );
    emit_void(&mut m, b_alt_run.expect("body"), Op::Return { value: None });

    let _ = push_cls(
        &mut m,
        "Lext/ExtSvc;",
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        ClassRole::Normal,
        Some(obj_cls),
        vec![isvc_cls],
    );

    let isvc_ty = Ty::Static(StaticTy::Reference(isvc_cls));
    let host_cls = push_cls(
        &mut m,
        "Lpkg/Host;",
        Modifiers::PUBLIC.union(Modifiers::FINAL),
        ClassRole::Normal,
        Some(ext_base),
        Vec::new(),
    );
    let svc_sym = m.sym.intern("svc");
    let svc_field = erek_ir::FieldId::new(0);
    m.classes[host_cls.index()].fields.push(FieldData {
        name: svc_sym,
        ty: isvc_ty.clone(),
        modifiers: Modifiers::PUBLIC,
        initial_value: None,
        annotations: Vec::new(),
    });
    let host_ty = Ty::Static(StaticTy::Reference(host_cls));

    let ext_prop = m.sym.intern("extTrigger");
    let (exec_fid, exec_params, b_exec_opt) = add_static_arkts_test_method(
        &mut m,
        host_cls,
        "execute",
        FunctionKind::Function,
        Modifiers::PUBLIC,
        Vec::new(),
        Some(Ty::Static(StaticTy::Void)),
        true,
    );
    let b_exec = b_exec_opt.expect("execute block");
    // Discarded scalar-typed `EtsLoadByName` on `this` (`ExtBase` external getter may mutate `this.svc`!).
    let disc_iid = InstId::new(m.insts.len() as u32);
    let disc_vid = ValueId::new(m.values.len() as u32);
    m.insts.push(Inst {
        op: Op::EtsLoadByName {
            obj: exec_params[0],
            field: ext_prop,
        },
        result: Some(disc_vid),
        block: b_exec,
        loc: None,
    });
    m.values.push(Value {
        def: ValueDef::Inst(disc_iid),
        ty: Ty::Static(StaticTy::I32),
    });
    m.block_mut(b_exec).expect("block").insts.push(disc_iid);

    let loaded_svc_iid = InstId::new(m.insts.len() as u32);
    let loaded_svc_vid = ValueId::new(m.values.len() as u32);
    m.insts.push(Inst {
        op: Op::LoadField {
            obj: exec_params[0],
            class: host_cls,
            field: svc_field,
        },
        result: Some(loaded_svc_vid),
        block: b_exec,
        loc: None,
    });
    m.values.push(Value {
        def: ValueDef::Inst(loaded_svc_iid),
        ty: isvc_ty,
    });
    m.block_mut(b_exec)
        .expect("block")
        .insts
        .push(loaded_svc_iid);

    let run_call_iid = InstId::new(m.insts.len() as u32);
    let run_call_vid = ValueId::new(m.values.len() as u32);
    m.insts.push(Inst {
        op: Op::CallVirt {
            callee: isvc_run,
            receiver: loaded_svc_vid,
            args: Box::new([]),
        },
        result: Some(run_call_vid),
        block: b_exec,
        loc: None,
    });
    m.values.push(Value {
        def: ValueDef::Inst(run_call_iid),
        ty: Ty::Static(StaticTy::Void),
    });
    m.block_mut(b_exec).expect("block").insts.push(run_call_iid);
    emit_void(&mut m, b_exec, Op::Return { value: None });

    let (main_fid, _, b_main_opt) = add_static_arkts_test_method(
        &mut m,
        global_cls,
        "func_main_0",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::STATIC),
        Vec::new(),
        Some(Ty::Static(StaticTy::Void)),
        true,
    );
    m.functions[main_fid.index()].role = FuncRole::ModuleInit;
    let b_main = b_main_opt.expect("main block");

    let host_iid = InstId::new(m.insts.len() as u32);
    let host_vid = ValueId::new(m.values.len() as u32);
    m.insts.push(Inst {
        op: Op::NewObject { class: host_cls },
        result: Some(host_vid),
        block: b_main,
        loc: None,
    });
    m.values.push(Value {
        def: ValueDef::Inst(host_iid),
        ty: host_ty,
    });
    m.block_mut(b_main).expect("block").insts.push(host_iid);

    let good_iid = InstId::new(m.insts.len() as u32);
    let good_vid = ValueId::new(m.values.len() as u32);
    m.insts.push(Inst {
        op: Op::NewObject { class: good_svc },
        result: Some(good_vid),
        block: b_main,
        loc: None,
    });
    m.values.push(Value {
        def: ValueDef::Inst(good_iid),
        ty: Ty::Static(StaticTy::Reference(good_svc)),
    });
    m.block_mut(b_main).expect("block").insts.push(good_iid);

    emit_void(
        &mut m,
        b_main,
        Op::StoreField {
            obj: host_vid,
            class: host_cls,
            field: svc_field,
            val: good_vid,
        },
    );

    let exec_call_iid = InstId::new(m.insts.len() as u32);
    let exec_call_vid = ValueId::new(m.values.len() as u32);
    m.insts.push(Inst {
        op: Op::CallVirt {
            callee: exec_fid,
            receiver: host_vid,
            args: Box::new([]),
        },
        result: Some(exec_call_vid),
        block: b_main,
        loc: None,
    });
    m.values.push(Value {
        def: ValueDef::Inst(exec_call_iid),
        ty: Ty::Static(StaticTy::Void),
    });
    m.block_mut(b_main)
        .expect("block")
        .insts
        .push(exec_call_iid);
    emit_void(&mut m, b_main, Op::Return { value: None });

    let verify = erek_ir::verify_module(&m);
    assert!(verify.is_ok(), "valid IR: {:?}", verify.errors);

    let base_cg = CallGraph::build(&m);
    assert!(
        base_cg
            .shared_static_tables(&m)
            .has_open_external_hierarchy(host_cls)
    );
    let pta_parts = analyze(&m, &base_cg, &PtaConfig::default()).into_parts();
    let run_edge = pta_parts.graph.edge_at(run_call_iid).expect("run edge");
    assert!(
        !run_edge.resolution_complete,
        "discarded EtsLoadByName on open external hierarchy must escape receiver so this.svc.run() stays incomplete: {run_edge:?}"
    );
    let r2 = Rung2AliasOracle::new(&m, pta_parts.tables, pta_parts.stats);
    assert!(
        r2.query(loaded_svc_vid, run_call_iid).has_unknown,
        "escaped receiver must mark loaded this.svc as has_unknown"
    );
    if let Some(cd) = r2.closed_dispatch() {
        assert!(!cd.is_call_closed(run_call_iid));
    }
}

#[test]
fn hop_cut_static_getter_and_setter_escape_receiver_before_svc_call() {
    use crate::dataflow::pta::{
        PtaConfig, PtaSession, Rung2AliasOracle, analyze_with_links_and_roots,
    };
    use crate::module_link::ModuleLinkTable;
    use erek_ir::function::{Inst, Value};
    use erek_ir::module::{
        ClassData, ClassRole, Dialect, FieldData, FuncRole, SourceLang, StaticCallableRole,
        StaticClassType, StaticNominalRole,
    };
    use erek_ir::ty::{StaticTy, Ty};

    for test_setter in [false, true] {
        let mut m = Module::with_dialect(Dialect::StaticArkTS);

        let push_cls = |m: &mut Module,
                        desc: &str,
                        modifiers: Modifiers,
                        role: ClassRole,
                        sup: Option<ClassId>,
                        ifaces: Vec<ClassId>| {
            let cid = ClassId::new(m.classes.len() as u32);
            let sym = m.sym.intern(desc);
            let mut cls = ClassData::new(sym, sym);
            cls.modifiers = modifiers;
            cls.source_lang = SourceLang::ArkTS;
            cls.role = role;
            cls.super_class = sup;
            cls.interfaces = ifaces;
            m.classes.push(cls);
            cid
        };

        let obj_cls = push_cls(
            &mut m,
            "Lstd/core/Object;",
            Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
            ClassRole::Normal,
            None,
            Vec::new(),
        );
        m.classes[obj_cls.index()].static_type =
            StaticClassType::Nominal(StaticNominalRole::ObjectRoot);

        let global_cls = push_cls(
            &mut m,
            "Lpkg/ETSGLOBAL;",
            Modifiers::PUBLIC,
            ClassRole::Global,
            Some(obj_cls),
            Vec::new(),
        );

        let isvc_cls = push_cls(
            &mut m,
            "Lpkg/ISvc;",
            Modifiers::PUBLIC.union(Modifiers::INTERFACE),
            ClassRole::Normal,
            Some(obj_cls),
            Vec::new(),
        );
        let (isvc_run, _, _) = add_static_arkts_test_method(
            &mut m,
            isvc_cls,
            "run",
            FunctionKind::Function,
            Modifiers::PUBLIC.union(Modifiers::ABSTRACT),
            Vec::new(),
            Some(Ty::Static(StaticTy::Void)),
            false,
        );

        let good_svc = push_cls(
            &mut m,
            "Lpkg/GoodSvc;",
            Modifiers::PUBLIC.union(Modifiers::FINAL),
            ClassRole::Normal,
            Some(obj_cls),
            vec![isvc_cls],
        );
        let (good_run, _, b_good) = add_static_arkts_test_method(
            &mut m,
            good_svc,
            "run",
            FunctionKind::Function,
            Modifiers::PUBLIC,
            Vec::new(),
            Some(Ty::Static(StaticTy::Void)),
            true,
        );
        emit_void(&mut m, b_good.expect("body"), Op::Return { value: None });

        let alt_svc = push_cls(
            &mut m,
            "Lpkg/AltSvc;",
            Modifiers::PUBLIC.union(Modifiers::FINAL),
            ClassRole::Normal,
            Some(obj_cls),
            vec![isvc_cls],
        );
        let (alt_run, _, b_alt) = add_static_arkts_test_method(
            &mut m,
            alt_svc,
            "run",
            FunctionKind::Function,
            Modifiers::PUBLIC,
            Vec::new(),
            Some(Ty::Static(StaticTy::Void)),
            true,
        );
        emit_void(&mut m, b_alt.expect("body"), Op::Return { value: None });

        let _ = push_cls(
            &mut m,
            "Lext/ExtSvc;",
            Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
            ClassRole::Normal,
            Some(obj_cls),
            vec![isvc_cls],
        );

        let isvc_ty = Ty::Static(StaticTy::Reference(isvc_cls));
        let boxed_cls = push_cls(
            &mut m,
            "Lpkg/Boxed;",
            Modifiers::PUBLIC.union(Modifiers::FINAL),
            ClassRole::Normal,
            Some(obj_cls),
            Vec::new(),
        );
        let svc_sym = m.sym.intern("svc");
        let svc_field = erek_ir::FieldId::new(0);
        m.classes[boxed_cls.index()].fields.push(FieldData {
            name: svc_sym,
            ty: isvc_ty.clone(),
            modifiers: Modifiers::PUBLIC,
            initial_value: None,
            annotations: Vec::new(),
        });
        let boxed_ty = Ty::Static(StaticTy::Reference(boxed_cls));
        let poke_sym = m.sym.intern("poke");

        if !test_setter {
            let (gfid, g_params, b_get_opt) = add_static_arkts_test_method(
                &mut m,
                boxed_cls,
                "%%get-poke",
                FunctionKind::Function,
                Modifiers::PUBLIC,
                Vec::new(),
                Some(Ty::Static(StaticTy::I32)),
                true,
            );
            m.functions[gfid.index()].static_role = StaticCallableRole::AccessorGetter;
            let b_get = b_get_opt.expect("getter block");
            let alt_iid = InstId::new(m.insts.len() as u32);
            let alt_vid = ValueId::new(m.values.len() as u32);
            m.insts.push(Inst {
                op: Op::NewObject { class: alt_svc },
                result: Some(alt_vid),
                block: b_get,
                loc: None,
            });
            m.values.push(Value {
                def: ValueDef::Inst(alt_iid),
                ty: Ty::Static(StaticTy::Reference(alt_svc)),
            });
            m.block_mut(b_get).expect("block").insts.push(alt_iid);
            emit_void(
                &mut m,
                b_get,
                Op::StoreField {
                    obj: g_params[0],
                    class: boxed_cls,
                    field: svc_field,
                    val: alt_vid,
                },
            );
            let zero_c = m.consts.intern(erek_ir::consts::Const::Int32(0));
            let zero_v = emit(&mut m, b_get, Op::LoadConst(zero_c));
            m.values[zero_v.index()].ty = Ty::Static(StaticTy::I32);
            emit_void(
                &mut m,
                b_get,
                Op::Return {
                    value: Some(zero_v),
                },
            );
        } else {
            let (sfid, s_params, b_set_opt) = add_static_arkts_test_method(
                &mut m,
                boxed_cls,
                "%%set-poke",
                FunctionKind::Function,
                Modifiers::PUBLIC,
                vec![Ty::Static(StaticTy::Reference(obj_cls))],
                Some(Ty::Static(StaticTy::Void)),
                true,
            );
            m.functions[sfid.index()].static_role = StaticCallableRole::AccessorSetter;
            let b_set = b_set_opt.expect("setter block");
            let alt_iid = InstId::new(m.insts.len() as u32);
            let alt_vid = ValueId::new(m.values.len() as u32);
            m.insts.push(Inst {
                op: Op::NewObject { class: alt_svc },
                result: Some(alt_vid),
                block: b_set,
                loc: None,
            });
            m.values.push(Value {
                def: ValueDef::Inst(alt_iid),
                ty: Ty::Static(StaticTy::Reference(alt_svc)),
            });
            m.block_mut(b_set).expect("block").insts.push(alt_iid);
            emit_void(
                &mut m,
                b_set,
                Op::StoreField {
                    obj: s_params[0],
                    class: boxed_cls,
                    field: svc_field,
                    val: alt_vid,
                },
            );
            emit_void(&mut m, b_set, Op::Return { value: None });
        }

        let (exec_fid, exec_params, b_exec_opt) = add_static_arkts_test_method(
            &mut m,
            boxed_cls,
            "execute",
            FunctionKind::Function,
            Modifiers::PUBLIC,
            Vec::new(),
            Some(Ty::Static(StaticTy::Void)),
            true,
        );
        let b_exec = b_exec_opt.expect("execute block");
        if !test_setter {
            let poke_iid = InstId::new(m.insts.len() as u32);
            let poke_vid = ValueId::new(m.values.len() as u32);
            m.insts.push(Inst {
                op: Op::EtsLoadByName {
                    obj: exec_params[0],
                    field: poke_sym,
                },
                result: Some(poke_vid),
                block: b_exec,
                loc: None,
            });
            m.values.push(Value {
                def: ValueDef::Inst(poke_iid),
                ty: Ty::Static(StaticTy::I32),
            });
            m.block_mut(b_exec).expect("block").insts.push(poke_iid);
        } else {
            let arg_iid = InstId::new(m.insts.len() as u32);
            let arg_vid = ValueId::new(m.values.len() as u32);
            m.insts.push(Inst {
                op: Op::NewObject { class: good_svc },
                result: Some(arg_vid),
                block: b_exec,
                loc: None,
            });
            m.values.push(Value {
                def: ValueDef::Inst(arg_iid),
                ty: Ty::Static(StaticTy::Reference(good_svc)),
            });
            m.block_mut(b_exec).expect("block").insts.push(arg_iid);
            emit_void(
                &mut m,
                b_exec,
                Op::EtsStoreByName {
                    obj: exec_params[0],
                    field: poke_sym,
                    val: arg_vid,
                },
            );
        }

        let loaded_svc_iid = InstId::new(m.insts.len() as u32);
        let loaded_svc_vid = ValueId::new(m.values.len() as u32);
        m.insts.push(Inst {
            op: Op::LoadField {
                obj: exec_params[0],
                class: boxed_cls,
                field: svc_field,
            },
            result: Some(loaded_svc_vid),
            block: b_exec,
            loc: None,
        });
        m.values.push(Value {
            def: ValueDef::Inst(loaded_svc_iid),
            ty: isvc_ty,
        });
        m.block_mut(b_exec)
            .expect("block")
            .insts
            .push(loaded_svc_iid);

        let run_call_iid = InstId::new(m.insts.len() as u32);
        let run_call_vid = ValueId::new(m.values.len() as u32);
        m.insts.push(Inst {
            op: Op::CallVirt {
                callee: isvc_run,
                receiver: loaded_svc_vid,
                args: Box::new([]),
            },
            result: Some(run_call_vid),
            block: b_exec,
            loc: None,
        });
        m.values.push(Value {
            def: ValueDef::Inst(run_call_iid),
            ty: Ty::Static(StaticTy::Void),
        });
        m.block_mut(b_exec).expect("block").insts.push(run_call_iid);
        emit_void(&mut m, b_exec, Op::Return { value: None });

        // Build a 5-step static call chain `hop_0 -> ... -> hop_4`, and `hop_4` invokes
        // `boxed.execute()` (`Boxed::execute` is at `func_hop == 5 == MAX_SLICED_DYN_HOP`),
        // causing `this.poke` inside `Boxed::execute` to hop-cut (`#146`).
        let mut hops = Vec::with_capacity(5);
        let mut hop_blocks = Vec::with_capacity(5);
        for idx in 0..5 {
            let (hfid, _, b_hop) = add_static_arkts_test_method(
                &mut m,
                global_cls,
                &format!("hop_stage_{idx}"),
                FunctionKind::Function,
                Modifiers::PUBLIC.union(Modifiers::STATIC),
                Vec::new(),
                Some(Ty::Static(StaticTy::Void)),
                true,
            );
            if idx == 0 {
                m.functions[hfid.index()].role = FuncRole::ModuleInit;
            }
            hops.push(hfid);
            hop_blocks.push(b_hop.expect("hop block"));
        }
        for idx in 0..4 {
            let blk = hop_blocks[idx];
            let call_next_iid = InstId::new(m.insts.len() as u32);
            let call_next_vid = ValueId::new(m.values.len() as u32);
            m.insts.push(Inst {
                op: Op::CallStatic {
                    callee: hops[idx + 1],
                    args: Box::new([]),
                },
                result: Some(call_next_vid),
                block: blk,
                loc: None,
            });
            m.values.push(Value {
                def: ValueDef::Inst(call_next_iid),
                ty: Ty::Static(StaticTy::Void),
            });
            m.block_mut(blk).expect("block").insts.push(call_next_iid);
            emit_void(&mut m, blk, Op::Return { value: None });
        }

        let b_leaf = hop_blocks[4];
        let boxed_iid = InstId::new(m.insts.len() as u32);
        let boxed_vid = ValueId::new(m.values.len() as u32);
        m.insts.push(Inst {
            op: Op::NewObject { class: boxed_cls },
            result: Some(boxed_vid),
            block: b_leaf,
            loc: None,
        });
        m.values.push(Value {
            def: ValueDef::Inst(boxed_iid),
            ty: boxed_ty,
        });
        m.block_mut(b_leaf).expect("block").insts.push(boxed_iid);

        let good_iid = InstId::new(m.insts.len() as u32);
        let good_vid = ValueId::new(m.values.len() as u32);
        m.insts.push(Inst {
            op: Op::NewObject { class: good_svc },
            result: Some(good_vid),
            block: b_leaf,
            loc: None,
        });
        m.values.push(Value {
            def: ValueDef::Inst(good_iid),
            ty: Ty::Static(StaticTy::Reference(good_svc)),
        });
        m.block_mut(b_leaf).expect("block").insts.push(good_iid);

        emit_void(
            &mut m,
            b_leaf,
            Op::StoreField {
                obj: boxed_vid,
                class: boxed_cls,
                field: svc_field,
                val: good_vid,
            },
        );

        let exec_call_iid = InstId::new(m.insts.len() as u32);
        let exec_call_vid = ValueId::new(m.values.len() as u32);
        m.insts.push(Inst {
            op: Op::CallVirt {
                callee: exec_fid,
                receiver: boxed_vid,
                args: Box::new([]),
            },
            result: Some(exec_call_vid),
            block: b_leaf,
            loc: None,
        });
        m.values.push(Value {
            def: ValueDef::Inst(exec_call_iid),
            ty: Ty::Static(StaticTy::Void),
        });
        m.block_mut(b_leaf)
            .expect("block")
            .insts
            .push(exec_call_iid);
        emit_void(&mut m, b_leaf, Op::Return { value: None });

        let verify = erek_ir::verify_module(&m);
        assert!(verify.is_ok(), "valid IR: {:?}", verify.errors);

        let links = ModuleLinkTable::build(&m);
        let base_cg = CallGraph::build_with_links(&m, &links);
        let sliced_parts = analyze_with_links_and_roots(
            &m,
            &links,
            &base_cg,
            &PtaConfig::default(),
            Some(&[hops[0]]),
        )
        .into_parts();
        assert!(sliced_parts.stats.root_sliced);
        let sliced_edge = sliced_parts.graph.edge_at(run_call_iid).expect("run edge");
        assert!(
            !sliced_edge.resolution_complete,
            "hop-cut static accessor (setter={test_setter}) must escape receiver so this.svc.run() is not falsely certified complete: {sliced_edge:?}"
        );
        let sliced_r2 = Rung2AliasOracle::new(&m, sliced_parts.tables, sliced_parts.stats);
        assert!(sliced_r2.query(loaded_svc_vid, run_call_iid).has_unknown);

        // Promoting a `PtaSession` from sliced to whole-module replays `hop_cut_fires` (`#146`).
        let mut session = PtaSession::new(&m, &links, &base_cg, &PtaConfig::default());
        session.expand_roots(Some(&[hops[0]]));
        session.expand_roots(None);
        let full_parts = session.finish().into_parts();
        assert_eq!(
            full_parts.graph.callees_of_call_at(run_call_iid),
            &[good_run, alt_run]
        );
    }
}

#[test]
fn in_place_mutation_of_annotations_func_role_and_interned_accessor_prop_invalidates_digest() {
    use crate::callgraph::{ClosedDispatchIndex, NoAliasOracle};
    use crate::module_link::ModuleLinkTable;
    use erek_ir::consts::Const;
    use erek_ir::module::{
        AnnValue, Annotation, ClassData, ClassRole, Dialect, FuncRole, SourceLang, StaticClassType,
        StaticNominalRole,
    };
    use erek_ir::ty::{StaticTy, Ty};
    use std::sync::Arc;

    let mut m = Module::with_dialect(Dialect::StaticArkTS);

    let push_cls = |m: &mut Module,
                    desc: &str,
                    modifiers: Modifiers,
                    role: ClassRole,
                    sup: Option<ClassId>| {
        let cid = ClassId::new(m.classes.len() as u32);
        let sym = m.sym.intern(desc);
        let mut cls = ClassData::new(sym, sym);
        cls.modifiers = modifiers;
        cls.source_lang = SourceLang::ArkTS;
        cls.role = role;
        cls.super_class = sup;
        m.classes.push(cls);
        cid
    };

    let obj_cls = push_cls(
        &mut m,
        "Lstd/core/Object;",
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        ClassRole::Normal,
        None,
    );
    m.classes[obj_cls.index()].static_type =
        StaticClassType::Nominal(StaticNominalRole::ObjectRoot);

    let ann_cls = push_cls(
        &mut m,
        "Lpkg/TagAnn;",
        Modifiers::PUBLIC.union(Modifiers::ANNOTATION),
        ClassRole::Normal,
        Some(obj_cls),
    );

    // External `"I"` empty stub (`is_empty_external_stub == true` -> `PrimitiveReflect(I32)`,
    // NOT a subtype of `std.core.Object`). Pre-reserve `annotations` so pushing in place keeps
    // `m.classes.as_ptr()` and `m.classes.len()` identical (`#146`).
    let ext_prim_i = push_cls(&mut m, "I", Modifiers::EXTERNAL, ClassRole::Normal, None);
    m.classes[ext_prim_i.index()].annotations.reserve(1);

    let holder_cls = push_cls(
        &mut m,
        "Lpkg/Holder;",
        Modifiers::PUBLIC.union(Modifiers::FINAL),
        ClassRole::Normal,
        Some(obj_cls),
    );

    // Method named `"%%get-svc"` BEFORE `"svc"` is interned in `m.sym`, starting as
    // `FuncRole::ClassStaticInit` (excluded by `is_singleton_init_func`).
    let (getter_fid, _, b_get_opt) = add_static_arkts_test_method(
        &mut m,
        holder_cls,
        "%%get-svc",
        FunctionKind::Function,
        Modifiers::PUBLIC,
        Vec::new(),
        Some(Ty::Static(StaticTy::I32)),
        true,
    );
    m.functions[getter_fid.index()].role = FuncRole::ClassStaticInit;
    let b_get = b_get_opt.expect("getter block");
    let c_zero = m.consts.intern(Const::Int32(7));
    let c_alt = m.consts.intern(Const::Int32(8));
    let v_zero = emit(&mut m, b_get, Op::LoadConst(c_zero));
    m.values[v_zero.index()].ty = Ty::Static(StaticTy::I32);
    emit_void(
        &mut m,
        b_get,
        Op::Return {
            value: Some(v_zero),
        },
    );
    let elem_key_sym = m.sym.intern("tag");

    let classes_ptr_before = m.classes.as_ptr();
    let classes_len_before = m.classes.len();
    let funcs_ptr_before = m.functions.as_ptr();
    let funcs_len_before = m.functions.len();
    assert!(m.sym.get("svc").is_none());

    let stale_cg = CallGraph::build(&m);
    assert!(!stale_cg.is_static_subtype_of(&m, ext_prim_i, obj_cls));
    assert!(
        stale_cg
            .shared_static_tables(&m)
            .static_accessors_of(holder_cls)
            .is_none(),
        "ClassStaticInit must be excluded from static instance accessors"
    );

    // (a) Push an annotation onto `ext_prim_i.annotations` in place (`is_empty_external_stub`
    // flips from `true` to `false`, turning `"I"` into a nominal class `<: std.core.Object`).
    m.classes[ext_prim_i.index()].annotations.push(Annotation {
        class: ann_cls,
        elements: vec![(elem_key_sym, AnnValue::Const(c_zero))],
    });
    assert_eq!(m.classes.as_ptr(), classes_ptr_before);
    assert_eq!(m.classes.len(), classes_len_before);
    assert!(
        stale_cg.is_static_subtype_of(&m, ext_prim_i, obj_cls),
        "in-place annotation push on external primitive stub must invalidate digest"
    );
    let digest_ann_first = crate::callgraph::compute_module_static_digest(&m);
    m.classes[ext_prim_i.index()].annotations[0].elements[0].1 = AnnValue::Const(c_alt);
    let digest_ann_second = crate::callgraph::compute_module_static_digest(&m);
    assert_ne!(
        digest_ann_first, digest_ann_second,
        "in-place AnnValue::Const mutation must change module static digest"
    );

    // (b) Mutate `functions[getter_fid].role` in place from `ClassStaticInit` to `Normal`.
    let stale_before_role = CallGraph::build(&m);
    assert!(
        stale_before_role
            .shared_static_tables(&m)
            .static_accessors_of(holder_cls)
            .is_none()
    );
    m.functions[getter_fid.index()].role = FuncRole::Normal;
    assert_eq!(m.functions.as_ptr(), funcs_ptr_before);
    assert_eq!(m.functions.len(), funcs_len_before);
    let raw_getter_sym = m.sym.get("%%get-svc").expect("%%get-svc sym");
    assert_eq!(
        stale_before_role
            .shared_static_tables(&m)
            .static_accessors_of(holder_cls)
            .expect("normal role makes getter eligible")
            .getters_for(raw_getter_sym),
        &[getter_fid]
    );

    // (c) Intern `"svc"` in place AFTER `CallGraph::build` on a module that already had `"%%get-svc"`.
    let stale_before_intern = CallGraph::build(&m);
    let svc_sym = m.sym.intern("svc");
    assert_eq!(m.classes.as_ptr(), classes_ptr_before);
    assert_eq!(m.functions.as_ptr(), funcs_ptr_before);
    assert!(
        stale_before_intern.bound_static_tables_for(&m).is_none(),
        "interning stripped accessor property in place must invalidate bound tables"
    );
    assert_eq!(
        stale_before_intern
            .shared_static_tables(&m)
            .static_accessors_of(holder_cls)
            .expect("holder accessors")
            .getters_for(svc_sym),
        &[getter_fid]
    );

    // (d) `ClosedDispatchIndex` + `CallGraph::refine_with_closed_dispatch` on an unbound
    // base graph reuses `closed.shared_static_tables()` without rebuilding (`#146`).
    let links = ModuleLinkTable::build(&m);
    let empty_cg = CallGraph::empty();
    let closed = ClosedDispatchIndex::build_default(&m, &links, &empty_cg, &NoAliasOracle, None);
    let refined = CallGraph::refine_with_closed_dispatch(&m, &links, &empty_cg, &closed);
    let refined_tables = refined
        .bound_static_tables_for(&m)
        .expect("refined graph bound to module");
    assert!(
        Arc::ptr_eq(closed.shared_static_tables(), refined_tables),
        "refine_with_closed_dispatch must reuse closed.shared_static_tables() Arc directly"
    );
}

#[test]
fn cyclic_512_interface_scc_default_method_large_provider_residual_resolves_linearly() {
    use crate::callgraph::{peak_pers_min_key_arena_nodes, reset_pers_bitset_arena_stats};
    use erek_ir::function::{Inst, Value};
    use erek_ir::module::{
        ClassData, ClassRole, Dialect, FuncRole, SourceLang, StaticClassType, StaticNominalRole,
    };
    use erek_ir::ty::{StaticTy, Ty};

    const CYCLE_LEN: usize = 512;
    const NUM_CHAIN_PROVIDERS: usize = 70;

    // Cover simple 512-node cycle, multi-chord <= 8 exits, and multi-chord > 8 exits (`#146`).
    for mode in 0..3u8 {
        let mut m = Module::with_dialect(Dialect::StaticArkTS);

        let push_cls = |m: &mut Module,
                        desc: &str,
                        modifiers: Modifiers,
                        role: ClassRole,
                        sup: Option<ClassId>,
                        ifaces: Vec<ClassId>| {
            let cid = ClassId::new(m.classes.len() as u32);
            let sym = m.sym.intern(desc);
            let mut cls = ClassData::new(sym, sym);
            cls.modifiers = modifiers;
            cls.source_lang = SourceLang::ArkTS;
            cls.role = role;
            cls.super_class = sup;
            cls.interfaces = ifaces;
            m.classes.push(cls);
            cid
        };

        let obj_cls = push_cls(
            &mut m,
            "Lstd/core/Object;",
            Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
            ClassRole::Normal,
            None,
            Vec::new(),
        );
        m.classes[obj_cls.index()].static_type =
            StaticClassType::Nominal(StaticNominalRole::ObjectRoot);

        let global_cls = push_cls(
            &mut m,
            "Lpkg/ETSGLOBAL;",
            Modifiers::PUBLIC,
            ClassRole::Global,
            Some(obj_cls),
            Vec::new(),
        );

        let root_iface = push_cls(
            &mut m,
            "Lpkg/IRootTarget;",
            Modifiers::PUBLIC.union(Modifiers::INTERFACE),
            ClassRole::Normal,
            Some(obj_cls),
            Vec::new(),
        );
        let (root_action, _, b_root_act) = add_static_arkts_test_method(
            &mut m,
            root_iface,
            "act",
            FunctionKind::Function,
            Modifiers::PUBLIC,
            Vec::new(),
            Some(Ty::Static(StaticTy::Void)),
            true,
        );
        emit_void(
            &mut m,
            b_root_act.expect("root default"),
            Op::Return { value: None },
        );

        // Shadowable provider `iface_r` at `d = 2` on `Chain0` (`IMidOuter -> IMidInner -> IRootShadow`)
        // plus `OtherImpl` implementing `ISubShadow <: IRootShadow` so mixed-layer residual ties
        // enter `solve_large_residual_ties_min_tree` (`#146`).
        let iface_r = push_cls(
            &mut m,
            "Lpkg/IRootShadow;",
            Modifiers::PUBLIC.union(Modifiers::INTERFACE),
            ClassRole::Normal,
            Some(obj_cls),
            Vec::new(),
        );
        let (_, _, b_r) = add_static_arkts_test_method(
            &mut m,
            iface_r,
            "act",
            FunctionKind::Function,
            Modifiers::PUBLIC,
            Vec::new(),
            Some(Ty::Static(StaticTy::Void)),
            true,
        );
        emit_void(&mut m, b_r.expect("r body"), Op::Return { value: None });

        let mid_inner = push_cls(
            &mut m,
            "Lpkg/IMidInner;",
            Modifiers::PUBLIC.union(Modifiers::INTERFACE),
            ClassRole::Normal,
            Some(obj_cls),
            vec![iface_r],
        );
        let mid_outer = push_cls(
            &mut m,
            "Lpkg/IMidOuter;",
            Modifiers::PUBLIC.union(Modifiers::INTERFACE),
            ClassRole::Normal,
            Some(obj_cls),
            vec![mid_inner],
        );

        let iface_s = push_cls(
            &mut m,
            "Lpkg/ISubShadow;",
            Modifiers::PUBLIC.union(Modifiers::INTERFACE),
            ClassRole::Normal,
            Some(obj_cls),
            vec![iface_r, root_iface],
        );
        let (s_act, _, b_s) = add_static_arkts_test_method(
            &mut m,
            iface_s,
            "act",
            FunctionKind::Function,
            Modifiers::PUBLIC,
            Vec::new(),
            Some(Ty::Static(StaticTy::Void)),
            true,
        );
        emit_void(&mut m, b_s.expect("s body"), Op::Return { value: None });
        let _other_impl = push_cls(
            &mut m,
            "Lpkg/OtherImpl;",
            Modifiers::PUBLIC.union(Modifiers::FINAL),
            ClassRole::Normal,
            Some(obj_cls),
            vec![iface_s],
        );

        // Malformed 512-node cyclic interface SCC `ICyc_0 -> ICyc_1 -> ... -> ICyc_511 -> ICyc_0`.
        let mut cyc_ifaces = Vec::with_capacity(CYCLE_LEN);
        for idx in 0..CYCLE_LEN {
            let icid = push_cls(
                &mut m,
                &format!("Lpkg/ICyc{idx};"),
                Modifiers::PUBLIC.union(Modifiers::INTERFACE),
                ClassRole::Normal,
                Some(obj_cls),
                Vec::new(),
            );
            cyc_ifaces.push(icid);
        }
        let num_exits = match mode {
            0 | 1 => 4usize,
            _ => 12usize,
        };
        let mut cyc_exit_fids = Vec::with_capacity(num_exits);
        for e_idx in 0..num_exits {
            let node = cyc_ifaces[e_idx * 32];
            m.classes[node.index()].interfaces.push(root_iface);
            let (cfid, _, b_c) = add_static_arkts_test_method(
                &mut m,
                node,
                "act",
                FunctionKind::Function,
                Modifiers::PUBLIC,
                Vec::new(),
                Some(Ty::Static(StaticTy::Void)),
                true,
            );
            emit_void(&mut m, b_c.expect("cyc act"), Op::Return { value: None });
            cyc_exit_fids.push(cfid);
        }
        for idx in 0..CYCLE_LEN {
            let next_cyc = cyc_ifaces[(idx + 1) % CYCLE_LEN];
            m.classes[cyc_ifaces[idx].index()].interfaces.push(next_cyc);
            if mode >= 1 && idx % 64 == 0 {
                let chord = cyc_ifaces[(idx + 5) % CYCLE_LEN];
                m.classes[cyc_ifaces[idx].index()].interfaces.push(chord);
            }
        }

        let mut prev_cls = push_cls(
            &mut m,
            "Lpkg/Chain0;",
            Modifiers::PUBLIC,
            ClassRole::Normal,
            Some(obj_cls),
            vec![root_iface, mid_outer],
        );

        let mut chain_classes = Vec::with_capacity(NUM_CHAIN_PROVIDERS);
        let mut chain_winners = Vec::with_capacity(NUM_CHAIN_PROVIDERS);
        for step_idx in 1..=NUM_CHAIN_PROVIDERS {
            let p_iface = push_cls(
                &mut m,
                &format!("Lpkg/IProv{step_idx};"),
                Modifiers::PUBLIC.union(Modifiers::INTERFACE),
                ClassRole::Normal,
                Some(obj_cls),
                vec![root_iface],
            );
            let (p_act, _, b_p) = add_static_arkts_test_method(
                &mut m,
                p_iface,
                "act",
                FunctionKind::Function,
                Modifiers::PUBLIC,
                Vec::new(),
                Some(Ty::Static(StaticTy::Void)),
                true,
            );
            emit_void(&mut m, b_p.expect("p act"), Op::Return { value: None });
            let wrap_iface = push_cls(
                &mut m,
                &format!("Lpkg/IWrap{step_idx};"),
                Modifiers::PUBLIC.union(Modifiers::INTERFACE),
                ClassRole::Normal,
                Some(obj_cls),
                vec![p_iface, cyc_ifaces[(step_idx * 7) % CYCLE_LEN]],
            );
            prev_cls = push_cls(
                &mut m,
                &format!("Lpkg/Chain{step_idx};"),
                Modifiers::PUBLIC,
                ClassRole::Normal,
                Some(prev_cls),
                vec![wrap_iface],
            );
            chain_classes.push(prev_cls);
            chain_winners.push(p_act);
        }

        // Class entering the 512-node cycle at `ICyc_31` (`1` hop before `ICyc_32`, which provides `cyc_exit_fids[1]`).
        let cyc_user = push_cls(
            &mut m,
            "Lpkg/CycleUser;",
            Modifiers::PUBLIC.union(Modifiers::FINAL),
            ClassRole::Normal,
            Some(obj_cls),
            vec![cyc_ifaces[31]],
        );

        let (caller_fid, caller_params, b_caller_opt) = add_static_arkts_test_method(
            &mut m,
            global_cls,
            "dispatchCone",
            FunctionKind::Function,
            Modifiers::PUBLIC.union(Modifiers::STATIC),
            vec![Ty::Static(StaticTy::Reference(root_iface))],
            Some(Ty::Static(StaticTy::Void)),
            true,
        );
        m.functions[caller_fid.index()].role = FuncRole::ModuleInit;
        let b_caller = b_caller_opt.expect("caller block");
        let call_iid = InstId::new(m.insts.len() as u32);
        let call_vid = ValueId::new(m.values.len() as u32);
        m.insts.push(Inst {
            op: Op::CallVirt {
                callee: root_action,
                receiver: caller_params[0],
                args: Box::new([]),
            },
            result: Some(call_vid),
            block: b_caller,
            loc: None,
        });
        m.values.push(Value {
            def: ValueDef::Inst(call_iid),
            ty: Ty::Static(StaticTy::Void),
        });
        m.block_mut(b_caller).expect("block").insts.push(call_iid);
        emit_void(&mut m, b_caller, Op::Return { value: None });

        reset_pers_bitset_arena_stats();
        let cg = CallGraph::build(&m);
        let min_key_nodes = peak_pers_min_key_arena_nodes();
        let max_nodes = if mode == 1 { 65_536 } else { 24_576 };
        assert!(
            min_key_nodes > 0 && min_key_nodes < max_nodes,
            "expected large-residual min-key solver to run in O(K log P) bounded nodes (mode={mode}, max={max_nodes}), got {min_key_nodes}"
        );
        let view = cg.static_dispatch_for(&m);
        for (&cls_id, &win_fid) in chain_classes.iter().zip(chain_winners.iter()) {
            assert_eq!(
                view.resolve_virtual_method(cls_id, root_action),
                Some(win_fid)
            );
        }
        if mode <= 1 {
            assert_eq!(
                view.resolve_virtual_method(cyc_user, root_action),
                Some(cyc_exit_fids[1]),
                "ICyc_31 (1 step before ICyc_32) must resolve to ICyc_32's default method (mode={mode})"
            );
        } else {
            assert!(
                cyc_exit_fids.contains(
                    &view
                        .resolve_virtual_method(cyc_user, root_action)
                        .expect("resolved")
                )
            );
        }
        assert!(cg.callees_of_call_at(call_iid).contains(&s_act));
    }
}

#[test]
fn canonical_ets_null_site_handle_rejects_foreign_injection_and_rung0_scans_lazily() {
    use crate::dataflow::alias::Rung1AliasOracle;
    use crate::dataflow::heap::{
        CanonicalEtsNullSite, Rung0AliasOracle, canonical_ets_null_scan_count,
        resolve_alloc_sites_with_canonical_null, thread_canonical_ets_null_scan_count,
    };
    use crate::dataflow::pta::{PtaConfig, Rung2AliasOracle, analyze};
    use crate::module_link::ModuleLinkTable;
    use erek_ir::function::{Inst, Value};
    use erek_ir::module::{
        ClassData, ClassRole, Dialect, FuncRole, SourceLang, StaticClassType, StaticNominalRole,
    };
    use erek_ir::ty::{StaticTy, Ty};

    // 1. Non-static module: `Rung0AliasOracle::new` and `with_links_and_graph(..., empty)`
    // perform ZERO `module.insts` scans when no `Op::EtsNullValue` is queried (`#146`).
    let mut mod_dyn = mk_module();
    let dyn_fn = add_func_named(&mut mod_dyn, "dynEntry");
    let b_dyn = mod_dyn.func(dyn_fn).expect("fn").blocks[0];
    let dyn_obj = alloc_object(&mut mod_dyn, b_dyn);
    for _ in 0..256 {
        let _ = emit(&mut mod_dyn, b_dyn, Op::LoadGlobalObject);
    }
    let dyn_ret_iid = emit_void(
        &mut mod_dyn,
        b_dyn,
        Op::Return {
            value: Some(dyn_obj),
        },
    );
    let links_dyn = ModuleLinkTable::build(&mod_dyn);
    let empty_cg = CallGraph::empty();

    let global_start = canonical_ets_null_scan_count();
    let count_start = thread_canonical_ets_null_scan_count();
    let r0_dyn = Rung0AliasOracle::new(&mod_dyn);
    let _ = r0_dyn.resolve(dyn_obj);
    let r0_dyn_links =
        Rung0AliasOracle::with_links_and_graph(&mod_dyn, &links_dyn, &empty_cg, None);
    let _ = r0_dyn_links.resolve(dyn_obj);
    let _ = r0_dyn_links.site_info_at(dyn_obj, dyn_ret_iid);
    assert_eq!(
        thread_canonical_ets_null_scan_count(),
        count_start,
        "non-static Rung0AliasOracle usage must perform zero EtsNullValue inst scans"
    );

    // Build two distinct static modules:
    // - `mod_alpha` has `Op::EtsNullValue` at InstId(1) (canonical!) and InstId(2) (secondary!).
    // - `mod_beta` has `Op::EtsNullValue` first at InstId(2) (`inst_id() == Some(InstId(2))`!).
    let build_null_mod =
        |leading_nops: usize| -> (Module, InstId, ValueId, InstId, ValueId, InstId) {
            let mut m = Module::with_dialect(Dialect::StaticArkTS);
            let obj_sym = m.sym.intern("Lstd/core/Object;");
            let mut obj_cls_data = ClassData::new(obj_sym, obj_sym);
            obj_cls_data.modifiers = Modifiers::PUBLIC.union(Modifiers::EXTERNAL);
            obj_cls_data.source_lang = SourceLang::ArkTS;
            obj_cls_data.static_type = StaticClassType::Nominal(StaticNominalRole::ObjectRoot);
            let obj_cid = ClassId::new(0);
            m.classes.push(obj_cls_data);

            let null_sym = m.sym.intern("Lstd/core/Null;");
            let mut null_cls_data = ClassData::new(null_sym, null_sym);
            null_cls_data.modifiers = Modifiers::PUBLIC.union(Modifiers::EXTERNAL);
            null_cls_data.source_lang = SourceLang::ArkTS;
            null_cls_data.static_type = StaticClassType::Nominal(StaticNominalRole::NullType);
            let null_cid = ClassId::new(1);
            m.classes.push(null_cls_data);

            let g_sym = m.sym.intern("Lpkg/ETSGLOBAL;");
            let mut g_cls_data = ClassData::new(g_sym, g_sym);
            g_cls_data.modifiers = Modifiers::PUBLIC;
            g_cls_data.source_lang = SourceLang::ArkTS;
            g_cls_data.role = ClassRole::Global;
            g_cls_data.super_class = Some(obj_cid);
            let g_cid = ClassId::new(2);
            m.classes.push(g_cls_data);

            let (fid, _, b_opt) = add_static_arkts_test_method(
                &mut m,
                g_cid,
                "func_main_0",
                FunctionKind::Function,
                Modifiers::PUBLIC.union(Modifiers::STATIC),
                Vec::new(),
                Some(Ty::Static(StaticTy::Void)),
                true,
            );
            m.functions[fid.index()].role = FuncRole::ModuleInit;
            let blk = b_opt.expect("block");
            let c_zero = m.consts.intern(erek_ir::consts::Const::Int32(0));
            for _ in 0..leading_nops {
                let v_nop = emit(&mut m, blk, Op::LoadConst(c_zero));
                m.values[v_nop.index()].ty = Ty::Static(StaticTy::I32);
            }
            let null_ty = Ty::Static(StaticTy::Reference(null_cid));
            let first_iid = InstId::new(m.insts.len() as u32);
            let first_vid = ValueId::new(m.values.len() as u32);
            m.insts.push(Inst {
                op: Op::EtsNullValue,
                result: Some(first_vid),
                block: blk,
                loc: None,
            });
            m.values.push(Value {
                def: ValueDef::Inst(first_iid),
                ty: null_ty.clone(),
            });
            m.block_mut(blk).expect("block").insts.push(first_iid);

            let second_iid = InstId::new(m.insts.len() as u32);
            let second_vid = ValueId::new(m.values.len() as u32);
            m.insts.push(Inst {
                op: Op::EtsNullValue,
                result: Some(second_vid),
                block: blk,
                loc: None,
            });
            m.values.push(Value {
                def: ValueDef::Inst(second_iid),
                ty: null_ty,
            });
            m.block_mut(blk).expect("block").insts.push(second_iid);

            let ret_iid = InstId::new(m.insts.len() as u32);
            emit_void(&mut m, blk, Op::Return { value: None });
            let verify = erek_ir::verify_module(&m);
            assert!(verify.is_ok(), "valid IR: {:?}", verify.errors);
            (m, first_iid, first_vid, second_iid, second_vid, ret_iid)
        };

    let (
        mod_alpha,
        alpha_first_iid,
        alpha_first_vid,
        alpha_second_iid,
        alpha_second_vid,
        alpha_ret,
    ) = build_null_mod(1);
    let (mod_beta, beta_first_iid, _, _, _, _) = build_null_mod(2);
    assert_eq!(
        beta_first_iid, alpha_second_iid,
        "foreign mod_beta canonical null InstId deliberately matches mod_alpha's non-canonical second EtsNullValue"
    );

    // 2. Lazy `OnceLock` on `Rung0AliasOracle::new(&mod_alpha)`.
    let before_r0_alpha = thread_canonical_ets_null_scan_count();
    let r0_alpha = Rung0AliasOracle::new(&mod_alpha);
    assert_eq!(thread_canonical_ets_null_scan_count(), before_r0_alpha);
    let info_second = r0_alpha.resolve(alpha_second_vid);
    assert_eq!(thread_canonical_ets_null_scan_count(), before_r0_alpha + 1);
    assert_eq!(info_second.sites.as_slice(), &[alpha_first_iid]);
    let info_first = r0_alpha.resolve(alpha_first_vid);
    assert_eq!(info_first.sites.as_slice(), &[alpha_first_iid]);
    assert_eq!(
        r0_alpha.canonical_ets_null_site().inst_id(),
        Some(alpha_first_iid)
    );
    assert_eq!(
        thread_canonical_ets_null_scan_count(),
        before_r0_alpha + 1,
        "subsequent Rung0 resolves and canonical_ets_null_site() must reuse OnceLock with 0 extra scans"
    );

    // 3. Full pipeline (`CallGraph::build` -> `Rung0::with_links_and_graph` -> `Rung1` -> `Rung2`)
    // scans `mod_alpha.insts` ONCE total (`#146`).
    let before_pipeline = thread_canonical_ets_null_scan_count();
    let links_alpha = ModuleLinkTable::build(&mod_alpha);
    let cg_alpha = CallGraph::build_with_links(&mod_alpha, &links_alpha);
    assert_eq!(thread_canonical_ets_null_scan_count(), before_pipeline + 1);

    let view_handle = cg_alpha
        .static_dispatch_for(&mod_alpha)
        .canonical_ets_null_site();
    assert_eq!(view_handle.inst_id(), Some(alpha_first_iid));
    let r0_bound =
        Rung0AliasOracle::with_links_and_graph(&mod_alpha, &links_alpha, &cg_alpha, None);
    assert_eq!(r0_bound.canonical_ets_null_site(), view_handle);
    let r1_bound = Rung1AliasOracle::with_links(&mod_alpha, &cg_alpha, &links_alpha, None);
    assert_eq!(r1_bound.canonical_ets_null_site(), view_handle);
    let pta_alpha = analyze(&mod_alpha, &cg_alpha, &PtaConfig::default()).into_parts();
    let r2_bound = Rung2AliasOracle::new(&mod_alpha, pta_alpha.tables, pta_alpha.stats);
    assert_eq!(r2_bound.canonical_ets_null_site(), view_handle);
    let _ = r2_bound.site_info_at(alpha_second_vid, alpha_ret);
    let direct_alpha =
        resolve_alloc_sites_with_canonical_null(&mod_alpha, alpha_second_vid, view_handle);
    assert_eq!(direct_alpha.sites.as_slice(), &[alpha_first_iid]);
    assert_eq!(
        thread_canonical_ets_null_scan_count(),
        before_pipeline + 1,
        "bound pipeline and resolve_alloc_sites_with_canonical_null must perform 0 additional scans"
    );

    // 4. Foreign handle from `mod_beta` (carrying `Some(alpha_second_iid)`) cannot inject a
    // non-canonical second `Op::EtsNullValue` site into `mod_alpha` (`#146`).
    let beta_handle = CanonicalEtsNullSite::of_module(&mod_beta);
    assert_eq!(beta_handle.inst_id(), Some(alpha_second_iid));
    let before_foreign = thread_canonical_ets_null_scan_count();
    let rejected_foreign =
        resolve_alloc_sites_with_canonical_null(&mod_alpha, alpha_second_vid, beta_handle);
    assert_eq!(
        rejected_foreign.sites.as_slice(),
        &[alpha_first_iid],
        "foreign CanonicalEtsNullSite must be rejected and fall back to mod_alpha's true canonical site"
    );
    assert_eq!(thread_canonical_ets_null_scan_count(), before_foreign + 1);
    assert!(canonical_ets_null_scan_count() >= global_start + 4);
}
