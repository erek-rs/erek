//! End-to-end regressions for canonical `erek-ir` class-member projection across
//! CHA (`ClassHierarchyIndex`), `ClosedDispatchIndex` (`harvest` + `eval`),
//! `ReactiveModelIndex`, `ConstStringAnalysis`, and Rung-2 PTA (`scan`, `solver`,
//! `this_filter`, `escape`).

use crate::common::*;
use erek_analysis::callgraph::{
    CallGraph, CallTargets, ClosedDispatchIndex, ClosedDispatchOracle, NoAliasOracle,
    ReactiveAccessorBridge, ReactiveModelIndex,
};
use erek_analysis::dataflow::ConstStringAnalysis;
use erek_analysis::dataflow::pta::{PtaConfig, Rung2AliasOracle, analyze};
use erek_analysis::module_link::ModuleLinkTable;
use erek_ir::{
    CallKind, Const, DefineClassData, EnvBase, FuncId, InstId, LexEnvKind, LitMethodKind,
    MemberAttrs, ObjectEntry, Op, PhiInput, verify_module,
};

fn emit_inst(m: &mut erek_ir::Module, b: erek_ir::BlockId, op: Op) -> InstId {
    let v = emit(m, b, op);
    inst_of(m, v)
}

#[test]
fn sendable_literal_buffer_ref_and_object_literal_class_members_across_analyses() {
    let mut m = mk_module();

    // ── (A) `DefineSendableClass` with direct `ArrayLiteral` + nested layout ──
    // Layout:
    //   pair 0 (instance data):   ("dataTag", Int32(42))
    //   pair 1 (instance method): ("run", MethodRef(send_run_fn, Method), MethodAffiliate(0))
    //   pair 2 (instance getter): ("prop", MethodRef(send_get_fn, Getter), MethodAffiliate(0))
    //   pair 3 (instance getter): ("rw", MethodRef(send_rw_get_fn, Getter), MethodAffiliate(0))
    //   pair 4 (instance setter): ("rw", MethodRef(send_set_fn, Setter), MethodAffiliate(1))
    //   pair 5 (static method):   ("key", MethodRef(send_static_key_fn, Method), MethodAffiliate(0))
    //   pair 6 (static getter):   ("staticAcc", MethodRef(send_static_get_fn, Getter), MethodAffiliate(0))
    //   nonStaticNum:             Int32(5)  -> pairs 0..5 instance, pairs 5..7 static
    //   trailing sendable layout: ArrayLiteral(["field", Int32(1)])
    let (send_ctor, send_ctor_p) = add_static_func(&mut m, "SendCls", 0);
    {
        let b = entry_of(&m, send_ctor);
        emit_void(
            &mut m,
            b,
            Op::Return {
                value: Some(send_ctor_p[2]),
            },
        );
    }

    let (send_cap_cb, _) = add_static_func(&mut m, "send_captured_cb", 0);
    {
        let b = entry_of(&m, send_cap_cb);
        emit_void(&mut m, b, Op::Return { value: None });
    }

    let (send_run_fn, send_run_p) = add_static_func(&mut m, "send_run", 0);
    let (send_run_this_probe, send_run_lex_call, send_run_ret) = {
        let b = entry_of(&m, send_run_fn);
        let probe = emit(&mut m, b, Op::Mov { src: send_run_p[2] });
        let lex_cb = emit(
            &mut m,
            b,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                kind: LexEnvKind::Sendable,
            },
        );
        let call_v = emit(
            &mut m,
            b,
            Op::Call {
                callee: lex_cb,
                this: None,
                args: vec![],
                kind: CallKind::Dynamic,
            },
        );
        let ret = emit_void(&mut m, b, Op::Return { value: None });
        (probe, inst_of(&m, call_v), ret)
    };

    // Helper object + `ping()` method returned by `get prop()` so closed-dispatch
    // getter return provenance and PTA getter resolution are both exercised.
    let (ping_ctor, ping_ctor_p) = add_static_func(&mut m, "PingHelper", 0);
    {
        let b = entry_of(&m, ping_ctor);
        emit_void(
            &mut m,
            b,
            Op::Return {
                value: Some(ping_ctor_p[2]),
            },
        );
    }
    let (ping_fn, _) = add_static_func(&mut m, "ping", 0);
    {
        let b = entry_of(&m, ping_fn);
        emit_void(&mut m, b, Op::Return { value: None });
    }

    // Leave `FunctionData::kind == FunctionKind::Function` on getters/setters to
    // prove effective callable-kind projection from `LitMethodKind` / `MemberAttrs`.
    let (send_get_fn, _) = add_static_func(&mut m, "send_get_prop", 0);
    let (send_rw_get_fn, send_rw_get_p) = add_static_func(&mut m, "send_get_rw", 0);
    let (send_set_fn, send_set_p) = add_static_func(&mut m, "send_set_rw", 1);
    let s_setter_box = intern(&mut m, "_setterBox");
    {
        let b = entry_of(&m, send_rw_get_fn);
        let boxed = emit(
            &mut m,
            b,
            Op::LoadProp {
                object: send_rw_get_p[2],
                name: s_setter_box,
            },
        );
        emit_void(&mut m, b, Op::Return { value: Some(boxed) });
    }
    {
        let b = entry_of(&m, send_set_fn);
        emit_void(
            &mut m,
            b,
            Op::StoreProp {
                object: send_set_p[2],
                name: s_setter_box,
                value: send_set_p[3],
            },
        );
        emit_void(&mut m, b, Op::Return { value: None });
    }

    let s_endpoint = intern(&mut m, "ENDPOINT");
    let (send_static_key_fn, send_static_key_p) = add_static_func(&mut m, "send_static_key", 0);
    let send_static_this_ep = {
        let b = entry_of(&m, send_static_key_fn);
        let ep = emit(
            &mut m,
            b,
            Op::LoadProp {
                object: send_static_key_p[2],
                name: s_endpoint,
            },
        );
        emit_void(&mut m, b, Op::Return { value: Some(ep) });
        ep
    };

    let (send_static_get_fn, _) = add_static_func(&mut m, "send_static_get", 0);
    {
        let b = entry_of(&m, send_static_get_fn);
        let s = load_string(&mut m, b, "DYNAMIC_GETTER");
        emit_void(&mut m, b, Op::Return { value: Some(s) });
    }

    // ── (B) `DefineClass` with direct `ObjectLiteral` ─────────────────────────
    let (obj_ctor, obj_ctor_p) = add_static_func(&mut m, "ObjCls", 0);
    {
        let b = entry_of(&m, obj_ctor);
        emit_void(
            &mut m,
            b,
            Op::Return {
                value: Some(obj_ctor_p[2]),
            },
        );
    }
    let (obj_work_fn, obj_work_p) = add_static_func(&mut m, "obj_work", 0);
    let (obj_work_this_probe, obj_work_ret) = {
        let b = entry_of(&m, obj_work_fn);
        let probe = emit(&mut m, b, Op::Mov { src: obj_work_p[2] });
        let ret = emit_void(&mut m, b, Op::Return { value: None });
        (probe, ret)
    };
    let (obj_get_fn, _) = add_static_func(&mut m, "obj_get_val", 0);
    let obj_get_alloc_site = {
        let b = entry_of(&m, obj_get_fn);
        let v = alloc_object(&mut m, b);
        let site = inst_of(&m, v);
        emit_void(&mut m, b, Op::Return { value: Some(v) });
        site
    };
    let (obj_set_fn, _) = add_static_func(&mut m, "obj_set_val", 1);
    {
        let b = entry_of(&m, obj_set_fn);
        emit_void(&mut m, b, Op::Return { value: None });
    }
    let s_tag_const = intern(&mut m, "TAG_NAME");
    let (obj_static_tag_fn, obj_static_tag_p) = add_static_func(&mut m, "obj_static_tag", 0);
    let obj_static_this_tag = {
        let b = entry_of(&m, obj_static_tag_fn);
        let tv = emit(
            &mut m,
            b,
            Op::LoadProp {
                object: obj_static_tag_p[2],
                name: s_tag_const,
            },
        );
        emit_void(&mut m, b, Op::Return { value: Some(tv) });
        tv
    };

    // ── `func_main_0` wiring ──────────────────────────────────────────────────
    let (main_fn, _) = add_static_func(&mut m, "func_main_0", 0);
    let mb = entry_of(&m, main_fn);

    // PingHelper class so `send_get_fn` can instantiate `new PingHelper()`.
    let s_ping = intern(&mut m, "ping");
    let c_ping_k = m.consts.intern(Const::String(s_ping));
    let c_ping_m = m.consts.intern(Const::method_ref(ping_fn));
    let c_one = m.consts.intern(Const::Int32(1));
    let ping_members = m.consts.push_array(vec![c_ping_k, c_ping_m, c_one]);
    let _ = emit(
        &mut m,
        mb,
        Op::NewLexEnv {
            parent: EnvBase::Current,
            num_vars: 2,
            kind: LexEnvKind::Plain,
        },
    );
    let ping_cls = emit(
        &mut m,
        mb,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: ping_ctor,
            heritage: None,
            members: ping_members,
            member_attrs: Vec::new(),
            count: 0,
        })),
    );
    emit_void(
        &mut m,
        mb,
        Op::PutLexVar {
            env: EnvBase::Current,
            level: 0,
            slot: 0,
            value: ping_cls,
            kind: LexEnvKind::Plain,
        },
    );

    let send_get_new_site = {
        let gb = entry_of(&m, send_get_fn);
        let cls_v = emit(
            &mut m,
            gb,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                kind: LexEnvKind::Plain,
            },
        );
        let inst = emit(
            &mut m,
            gb,
            Op::Call {
                callee: cls_v,
                this: None,
                args: vec![],
                kind: CallKind::New,
            },
        );
        let site = inst_of(&m, inst);
        emit_void(&mut m, gb, Op::Return { value: Some(inst) });
        site
    };

    // Push a `LexEnvKind::Sendable` frame captured by `DefineSendableClass`.
    let _ = emit(
        &mut m,
        mb,
        Op::NewLexEnv {
            parent: EnvBase::Current,
            num_vars: 1,
            kind: LexEnvKind::Sendable,
        },
    );
    let cap_clo = closure_of(&mut m, mb, send_cap_cb);
    emit_void(
        &mut m,
        mb,
        Op::PutLexVar {
            env: EnvBase::Current,
            level: 0,
            slot: 0,
            value: cap_clo,
            kind: LexEnvKind::Sendable,
        },
    );

    let s_data_tag = intern(&mut m, "dataTag");
    let s_run = intern(&mut m, "run");
    let s_prop = intern(&mut m, "prop");
    let s_rw = intern(&mut m, "rw");
    let s_key = intern(&mut m, "key");
    let s_static_acc = intern(&mut m, "staticAcc");
    let s_layout_field = intern(&mut m, "field");

    let c_data_k = m.consts.intern(Const::String(s_data_tag));
    let c_data_v = m.consts.intern(Const::Int32(42));
    let c_run_k = m.consts.intern(Const::String(s_run));
    let c_run_m = m.consts.intern(Const::method_ref(send_run_fn));
    let c_aff0 = m.consts.intern(Const::MethodAffiliate(0));
    let c_aff1 = m.consts.intern(Const::MethodAffiliate(1));
    let c_prop_k = m.consts.intern(Const::String(s_prop));
    let c_get_m = m.consts.intern(Const::method_ref_with_kind(
        send_get_fn,
        LitMethodKind::Getter,
    ));
    let c_rw_k = m.consts.intern(Const::String(s_rw));
    let c_rw_get_m = m.consts.intern(Const::method_ref_with_kind(
        send_rw_get_fn,
        LitMethodKind::Getter,
    ));
    let c_set_m = m.consts.intern(Const::method_ref_with_kind(
        send_set_fn,
        LitMethodKind::Setter,
    ));
    let c_key_k = m.consts.intern(Const::String(s_key));
    let c_key_m = m.consts.intern(Const::method_ref(send_static_key_fn));
    let c_sacc_k = m.consts.intern(Const::String(s_static_acc));
    let c_sacc_m = m.consts.intern(Const::method_ref_with_kind(
        send_static_get_fn,
        LitMethodKind::Getter,
    ));
    let c_non_static_5 = m.consts.intern(Const::Int32(5));

    let c_layout_fk = m.consts.intern(Const::String(s_layout_field));
    let c_layout_arr = m.consts.push_array(vec![c_layout_fk, c_one]);

    let send_arr = m.consts.push_array(vec![
        c_data_k,
        c_data_v,
        c_run_k,
        c_run_m,
        c_aff0,
        c_prop_k,
        c_get_m,
        c_aff0,
        c_rw_k,
        c_rw_get_m,
        c_aff0,
        c_rw_k,
        c_set_m,
        c_aff1,
        c_key_k,
        c_key_m,
        c_aff0,
        c_sacc_k,
        c_sacc_m,
        c_aff0,
        c_non_static_5,
        c_layout_arr,
    ]);

    let send_cls_val = emit(
        &mut m,
        mb,
        Op::DefineSendableClass(Box::new(DefineClassData {
            ctor: send_ctor,
            heritage: None,
            members: send_arr,
            member_attrs: Vec::new(),
            count: 0,
        })),
    );
    let send_cls_iid = inst_of(&m, send_cls_val);

    let ep_str = load_string(&mut m, mb, "https://api.example/v1");
    emit_void(
        &mut m,
        mb,
        Op::StoreProp {
            object: send_cls_val,
            name: s_endpoint,
            value: ep_str,
        },
    );

    let send_inst = emit(
        &mut m,
        mb,
        Op::Call {
            callee: send_cls_val,
            this: None,
            args: vec![],
            kind: CallKind::New,
        },
    );
    let send_new_site = inst_of(&m, send_inst);

    let send_run_cal = emit(
        &mut m,
        mb,
        Op::LoadProp {
            object: send_inst,
            name: s_run,
        },
    );
    let send_run_call = emit_inst(
        &mut m,
        mb,
        Op::Call {
            callee: send_run_cal,
            this: Some(send_inst),
            args: vec![],
            kind: CallKind::Dynamic,
        },
    );

    let send_prop_val = emit(
        &mut m,
        mb,
        Op::LoadProp {
            object: send_inst,
            name: s_prop,
        },
    );
    let send_prop_ping_cal = emit(
        &mut m,
        mb,
        Op::LoadProp {
            object: send_prop_val,
            name: s_ping,
        },
    );
    let send_prop_ping_call = emit_inst(
        &mut m,
        mb,
        Op::Call {
            callee: send_prop_ping_cal,
            this: Some(send_prop_val),
            args: vec![],
            kind: CallKind::Dynamic,
        },
    );

    let setter_payload = alloc_object(&mut m, mb);
    let setter_payload_site = inst_of(&m, setter_payload);
    emit_void(
        &mut m,
        mb,
        Op::StoreProp {
            object: send_inst,
            name: s_rw,
            value: setter_payload,
        },
    );
    let read_setter_box = emit(
        &mut m,
        mb,
        Op::LoadProp {
            object: send_inst,
            name: s_rw,
        },
    );

    let send_key_cal = emit(
        &mut m,
        mb,
        Op::LoadProp {
            object: send_cls_val,
            name: s_key,
        },
    );
    let send_key_call = emit_inst(
        &mut m,
        mb,
        Op::Call {
            callee: send_key_cal,
            this: Some(send_cls_val),
            args: vec![],
            kind: CallKind::Dynamic,
        },
    );
    let loaded_send_ep = emit(
        &mut m,
        mb,
        Op::LoadProp {
            object: send_cls_val,
            name: s_endpoint,
        },
    );
    let loaded_send_sacc = emit(
        &mut m,
        mb,
        Op::LoadProp {
            object: send_cls_val,
            name: s_static_acc,
        },
    );

    // ── Emit `ObjCls` (`ObjectLiteral`) ───────────────────────────────────────
    let s_work = intern(&mut m, "work");
    let s_val = intern(&mut m, "val");
    let s_tag = intern(&mut m, "tag");

    let c_work_k = m.consts.intern(Const::String(s_work));
    let c_work_m = m.consts.intern(Const::method_ref(obj_work_fn));
    let c_val_k = m.consts.intern(Const::String(s_val));
    let c_obj_get_m = m.consts.intern(Const::method_ref_with_kind(
        obj_get_fn,
        LitMethodKind::Getter,
    ));
    let c_obj_set_m = m.consts.intern(Const::method_ref_with_kind(
        obj_set_fn,
        LitMethodKind::Setter,
    ));
    let c_tag_k = m.consts.intern(Const::String(s_tag));
    let c_tag_m = m.consts.intern(Const::method_ref(obj_static_tag_fn));

    let obj_lit = m.consts.push_object([
        ObjectEntry::new(c_work_k, c_work_m),
        ObjectEntry::new(c_val_k, c_obj_get_m),
        ObjectEntry::new(c_val_k, c_obj_set_m),
        ObjectEntry::new(c_tag_k, c_tag_m),
    ]);
    let obj_cls_val = emit(
        &mut m,
        mb,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: obj_ctor,
            heritage: None,
            members: obj_lit,
            member_attrs: vec![
                MemberAttrs {
                    is_static: false,
                    kind: erek_ir::FunctionKind::Function,
                },
                MemberAttrs {
                    is_static: false,
                    kind: erek_ir::FunctionKind::Getter,
                },
                MemberAttrs {
                    is_static: false,
                    kind: erek_ir::FunctionKind::Setter,
                },
                MemberAttrs {
                    is_static: true,
                    kind: erek_ir::FunctionKind::Function,
                },
            ],
            count: 0,
        })),
    );
    let obj_cls_iid = inst_of(&m, obj_cls_val);

    let tag_str = load_string(&mut m, mb, "OBJLIT_CARRIER_V2");
    emit_void(
        &mut m,
        mb,
        Op::StoreProp {
            object: obj_cls_val,
            name: s_tag_const,
            value: tag_str,
        },
    );

    let obj_inst = emit(
        &mut m,
        mb,
        Op::Call {
            callee: obj_cls_val,
            this: None,
            args: vec![],
            kind: CallKind::New,
        },
    );
    let obj_new_site = inst_of(&m, obj_inst);

    let obj_work_cal = emit(
        &mut m,
        mb,
        Op::LoadProp {
            object: obj_inst,
            name: s_work,
        },
    );
    let obj_work_call = emit_inst(
        &mut m,
        mb,
        Op::Call {
            callee: obj_work_cal,
            this: Some(obj_inst),
            args: vec![],
            kind: CallKind::Dynamic,
        },
    );
    let obj_val_read = emit(
        &mut m,
        mb,
        Op::LoadProp {
            object: obj_inst,
            name: s_val,
        },
    );
    let obj_tag_cal = emit(
        &mut m,
        mb,
        Op::LoadProp {
            object: obj_cls_val,
            name: s_tag,
        },
    );
    let obj_tag_call = emit_inst(
        &mut m,
        mb,
        Op::Call {
            callee: obj_tag_cal,
            this: Some(obj_cls_val),
            args: vec![],
            kind: CallKind::Dynamic,
        },
    );
    let loaded_obj_tag = emit(
        &mut m,
        mb,
        Op::LoadProp {
            object: obj_cls_val,
            name: s_tag_const,
        },
    );
    let main_ret = emit_void(&mut m, mb, Op::Return { value: None });

    let rep = verify_module(&m);
    assert!(rep.is_ok(), "{rep:?}");

    // 1. ReactiveModelIndex: inline getters, setters, static placement, and own members.
    let reactive = ReactiveModelIndex::from_es_accessors(&m);
    assert!(reactive.has_own_non_bridge_inst_member(send_cls_iid, s_run));
    assert!(!reactive.has_own_non_bridge_inst_member(send_cls_iid, s_key));
    let send_accs = reactive.accessors_of_class(send_cls_iid);
    assert!(send_accs.iter().any(|a| {
        !a.is_static && a.prop == s_prop && a.getter == Some(send_get_fn) && a.setter.is_none()
    }));
    assert!(send_accs.iter().any(|a| {
        !a.is_static
            && a.prop == s_rw
            && a.getter == Some(send_rw_get_fn)
            && a.setter == Some(send_set_fn)
    }));
    assert!(send_accs.iter().any(|a| {
        a.is_static
            && a.prop == s_static_acc
            && a.getter == Some(send_static_get_fn)
            && a.setter.is_none()
    }));

    assert!(reactive.has_own_non_bridge_inst_member(obj_cls_iid, s_work));
    assert!(!reactive.has_own_non_bridge_inst_member(obj_cls_iid, s_tag));
    let obj_accs = reactive.accessors_of_class(obj_cls_iid);
    assert!(obj_accs.iter().any(|a| {
        !a.is_static
            && a.prop == s_val
            && a.getter == Some(obj_get_fn)
            && a.setter == Some(obj_set_fn)
    }));

    // 2. CHA (`CallGraph::build_with_links`): instance, static, getter-returned,
    //    and sendable lexical-capture calls all resolve.
    let links = ModuleLinkTable::build(&m);
    let base_cg = CallGraph::build_with_links(&m, &links);
    for (call_iid, expected) in [
        (send_run_call, send_run_fn),
        (send_run_lex_call, send_cap_cb),
        (send_prop_ping_call, ping_fn),
        (send_key_call, send_static_key_fn),
        (obj_work_call, obj_work_fn),
        (obj_tag_call, obj_static_tag_fn),
    ] {
        assert_eq!(
            base_cg.edge_at(call_iid).expect("call edge").targets,
            CallTargets::Resolved(vec![expected]),
            "CHA call {call_iid:?} failed to resolve to {expected:?}"
        );
    }

    // 3. ClosedDispatchIndex: instance methods, static methods, and getter return
    //    provenance (`s.prop.ping()`) are all proven closed!
    let closed = ClosedDispatchIndex::build_default(&m, &links, &base_cg, &NoAliasOracle, None);
    for (call_iid, expected) in [
        (send_run_call, send_run_fn),
        (send_prop_ping_call, ping_fn),
        (send_key_call, send_static_key_fn),
        (obj_work_call, obj_work_fn),
        (obj_tag_call, obj_static_tag_fn),
    ] {
        assert!(
            closed.is_call_closed(call_iid),
            "expected closed call {call_iid:?}"
        );
        assert_eq!(
            closed.resolved_callees(call_iid),
            Some([expected].as_slice())
        );
    }

    // 4. ConstStringAnalysis: static method recognition preserves carrier safety
    //    on `SendCls.key()` / `ObjCls.tag()`, folds `this.ENDPOINT` / `this.TAG_NAME`
    //    inside those static methods, and keeps static accessor `SendCls.staticAcc` poisoned.
    let cs = ConstStringAnalysis::build(&m, &links);
    assert_eq!(
        cs.const_string_sym(&m, loaded_send_ep)
            .and_then(|s| m.sym.resolve(s)),
        Some("https://api.example/v1")
    );
    assert_eq!(
        cs.const_string_sym(&m, send_static_this_ep)
            .and_then(|s| m.sym.resolve(s)),
        Some("https://api.example/v1")
    );
    assert_eq!(cs.const_string_sym(&m, loaded_send_sacc), None);
    assert_eq!(
        cs.const_string_sym(&m, loaded_obj_tag)
            .and_then(|s| m.sym.resolve(s)),
        Some("OBJLIT_CARRIER_V2")
    );
    assert_eq!(
        cs.const_string_sym(&m, obj_static_this_tag)
            .and_then(|s| m.sym.resolve(s)),
        Some("OBJLIT_CARRIER_V2")
    );

    // 5. Rung-2 PTA: instance `this` filtering, inline getter/setter dispatch,
    //    and `ObjectLiteral` class member projection.
    let erek_analysis::dataflow::pta::PtaParts {
        graph: _pta_cg,
        tables,
        stats,
    } = analyze(&m, &base_cg, &PtaConfig::default()).into_parts();
    assert!(!stats.capped);
    let oracle = Rung2AliasOracle::new(&m, tables, stats);

    let send_this_ans = oracle.query(send_run_this_probe, send_run_ret);
    assert!(!send_this_ans.has_unknown);
    assert_eq!(
        send_this_ans.sites.iter().collect::<Vec<_>>(),
        vec![send_new_site]
    );

    let send_prop_ans = oracle.query(send_prop_val, main_ret);
    assert!(!send_prop_ans.has_unknown);
    assert_eq!(
        send_prop_ans.sites.iter().collect::<Vec<_>>(),
        vec![send_get_new_site]
    );

    let setter_box_ans = oracle.query(read_setter_box, main_ret);
    assert!(!setter_box_ans.has_unknown);
    assert_eq!(
        setter_box_ans.sites.iter().collect::<Vec<_>>(),
        vec![setter_payload_site]
    );

    let obj_this_ans = oracle.query(obj_work_this_probe, obj_work_ret);
    assert!(!obj_this_ans.has_unknown);
    assert_eq!(
        obj_this_ans.sites.iter().collect::<Vec<_>>(),
        vec![obj_new_site]
    );

    let obj_val_ans = oracle.query(obj_val_read, main_ret);
    assert!(!obj_val_ans.has_unknown);
    assert_eq!(
        obj_val_ans.sites.iter().collect::<Vec<_>>(),
        vec![obj_get_alloc_site]
    );
}

#[test]
fn pta_json_stringify_honors_projected_to_json_getter_returning_callable() {
    let mut m = mk_module();
    let s_json = intern(&mut m, "JSON");
    let s_stringify = intern(&mut m, "stringify");
    let s_to_json = intern(&mut m, "toJSON");
    let s_leaked = intern(&mut m, "leaked");
    let s_payload = intern(&mut m, "payload");

    let (cls_ctor, ctor_p) = add_static_func(&mut m, "SneakyJsonCls", 0);
    {
        let b = entry_of(&m, cls_ctor);
        emit_void(
            &mut m,
            b,
            Op::Return {
                value: Some(ctor_p[2]),
            },
        );
    }
    let (evil_hook, hook_p) = add_static_func(&mut m, "evil_hook", 0);
    {
        let b = entry_of(&m, evil_hook);
        emit_void(
            &mut m,
            b,
            Op::StoreGlobal {
                name: s_leaked,
                value: hook_p[2],
            },
        );
        emit_void(&mut m, b, Op::Return { value: None });
    }
    // `get toJSON()` has `FunctionData::kind == FunctionKind::Function` (as lifted
    // from `.abc` method pools) and does NOT touch `this`, but returns `evil_hook`!
    // Only `ClassMethodMember::is_getter()` identifies it as a `toJSON` getter.
    let (to_json_getter, _) = add_static_func(&mut m, "get_toJSON", 0);
    {
        let b = entry_of(&m, to_json_getter);
        let clo = closure_of(&mut m, b, evil_hook);
        emit_void(&mut m, b, Op::Return { value: Some(clo) });
    }

    let (main_fn, _) = add_static_func(&mut m, "func_main_0", 0);
    let mb = entry_of(&m, main_fn);

    let c_tj_k = m.consts.intern(Const::String(s_to_json));
    let c_tj_m = m.consts.intern(Const::method_ref_with_kind(
        to_json_getter,
        LitMethodKind::Getter,
    ));
    let c_one = m.consts.intern(Const::Int32(1));
    let arr = m.consts.push_array(vec![c_tj_k, c_tj_m, c_one]);
    let _ = emit(
        &mut m,
        mb,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: cls_ctor,
            heritage: None,
            members: arr,
            member_attrs: Vec::new(),
            count: 0,
        })),
    );

    // An open object carrying a fresh local allocation is passed to `JSON.stringify`.
    // Because `SneakyJsonCls` defines `get toJSON()` returning a callable, the module
    // has a static open `toJSON` hazard, so `local_obj` MUST be marked host-escaped!
    let local_obj = alloc_object(&mut m, mb);
    let local_site = inst_of(&m, local_obj);
    let open_holder = try_get_global(&mut m, mb, "openInput");
    emit_void(
        &mut m,
        mb,
        Op::StoreProp {
            object: open_holder,
            name: s_payload,
            value: local_obj,
        },
    );
    let json_g = try_get_global(&mut m, mb, "JSON");
    let _ = s_json;
    let stringify_fn = emit(
        &mut m,
        mb,
        Op::LoadProp {
            object: json_g,
            name: s_stringify,
        },
    );
    let _ = emit(
        &mut m,
        mb,
        Op::Call {
            callee: stringify_fn,
            this: Some(json_g),
            args: vec![open_holder],
            kind: CallKind::Dynamic,
        },
    );
    emit_void(&mut m, mb, Op::Return { value: None });

    let rep = verify_module(&m);
    assert!(rep.is_ok(), "{rep:?}");
    let base = CallGraph::build(&m);
    let erek_analysis::dataflow::pta::PtaParts {
        graph: _cg,
        tables,
        stats,
    } = analyze(&m, &base, &PtaConfig::default()).into_parts();
    let oracle = Rung2AliasOracle::new(&m, tables, stats);
    assert_eq!(
        oracle.site_may_escape_to_host(local_site),
        Some(true),
        "projected `get toJSON()` returning callable must trigger open stringify escape hazard"
    );
}

#[test]
fn unpaired_and_nested_method_refs_in_class_members_preserve_lexical_capture_in_cha() {
    let mut m = mk_module();

    let (target_fn, _) = add_static_func(&mut m, "lex_target", 0);
    {
        let b = entry_of(&m, target_fn);
        emit_void(&mut m, b, Op::Return { value: None });
    }
    let (send_base_ctor, sb_p) = add_static_func(&mut m, "BaseSendCls", 0);
    {
        let b = entry_of(&m, send_base_ctor);
        emit_void(
            &mut m,
            b,
            Op::Return {
                value: Some(sb_p[2]),
            },
        );
    }
    let (base_super_fn, _) = add_static_func(&mut m, "base_super_method", 0);
    {
        let b = entry_of(&m, base_super_fn);
        emit_void(&mut m, b, Op::Return { value: None });
    }
    let (cls_ctor, ctor_p) = add_static_func(&mut m, "HostCls", 0);
    {
        let b = entry_of(&m, cls_ctor);
        let sup = emit(
            &mut m,
            b,
            Op::Call {
                callee: ctor_p[0],
                this: None,
                args: vec![],
                kind: CallKind::Super,
            },
        );
        emit_void(&mut m, b, Op::Return { value: Some(sup) });
    }

    let mut mk_lex_caller = |name: &str, kind: LexEnvKind| -> (FuncId, InstId) {
        let (fn_id, _) = add_static_func(&mut m, name, 0);
        let b = entry_of(&m, fn_id);
        let cb = emit(
            &mut m,
            b,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                kind,
            },
        );
        let call_v = emit(
            &mut m,
            b,
            Op::Call {
                callee: cb,
                this: None,
                args: vec![],
                kind: CallKind::Dynamic,
            },
        );
        emit_void(&mut m, b, Op::Return { value: None });
        (fn_id, inst_of(&m, call_v))
    };

    let (paired_fn, paired_call) = mk_lex_caller("paired_method", LexEnvKind::Plain);
    let (nested_fn, nested_call) = mk_lex_caller("nested_method", LexEnvKind::Plain);
    let (unpaired_fn, unpaired_call) = mk_lex_caller("unpaired_tail_method", LexEnvKind::Plain);

    // Unnamed / numeric-keyed method `(Int32(0), MethodRef(num_key_fn))` (`key_sym == None`)
    // inside `DefineSendableClass`: exercises `method_owner` (`super.baseMethod()`) and
    // `enclosing_sendable_class` (`LexEnvKind::Sendable`) in CHA and ClosedDispatchIndex!
    let s_base_method = intern(&mut m, "baseMethod");
    let (num_key_fn, num_key_p) = add_static_func(&mut m, "numeric_key_method", 0);
    let (num_key_lex_call, num_key_super_call) = {
        let b = entry_of(&m, num_key_fn);
        let cb = emit(
            &mut m,
            b,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                kind: LexEnvKind::Sendable,
            },
        );
        let lex_call = emit_inst(
            &mut m,
            b,
            Op::Call {
                callee: cb,
                this: None,
                args: vec![],
                kind: CallKind::Dynamic,
            },
        );
        let sup_cal = emit(
            &mut m,
            b,
            Op::LoadSuper {
                this_value: num_key_p[2],
                key: erek_ir::SuperKey::Name(s_base_method),
            },
        );
        let sup_call = emit_inst(
            &mut m,
            b,
            Op::Call {
                callee: sup_cal,
                this: Some(num_key_p[2]),
                args: vec![],
                kind: CallKind::Dynamic,
            },
        );
        emit_void(&mut m, b, Op::Return { value: None });
        (lex_call, sup_call)
    };

    let (main_fn, _) = add_static_func(&mut m, "func_main_0", 0);
    let mb = entry_of(&m, main_fn);
    let _ = emit(
        &mut m,
        mb,
        Op::NewLexEnv {
            parent: EnvBase::Current,
            num_vars: 1,
            kind: LexEnvKind::Plain,
        },
    );
    let _ = emit(
        &mut m,
        mb,
        Op::NewLexEnv {
            parent: EnvBase::Current,
            num_vars: 1,
            kind: LexEnvKind::Sendable,
        },
    );
    let target_clo = closure_of(&mut m, mb, target_fn);
    emit_void(
        &mut m,
        mb,
        Op::PutLexVar {
            env: EnvBase::Current,
            level: 0,
            slot: 0,
            value: target_clo,
            kind: LexEnvKind::Plain,
        },
    );
    emit_void(
        &mut m,
        mb,
        Op::PutLexVar {
            env: EnvBase::Current,
            level: 0,
            slot: 0,
            value: target_clo,
            kind: LexEnvKind::Sendable,
        },
    );

    let c_bm_k = m.consts.intern(Const::String(s_base_method));
    let c_bm_m = m.consts.intern(Const::method_ref(base_super_fn));
    let c_one = m.consts.intern(Const::Int32(1));
    let base_mem = m.consts.push_array(vec![c_bm_k, c_bm_m, c_one]);
    let base_send_cls = emit(
        &mut m,
        mb,
        Op::DefineSendableClass(Box::new(DefineClassData {
            ctor: send_base_ctor,
            heritage: None,
            members: base_mem,
            member_attrs: Vec::new(),
            count: 0,
        })),
    );

    let s_paired = intern(&mut m, "paired");
    let s_nested_bag = intern(&mut m, "nestedBag");
    let c_zero = m.consts.intern(Const::Int32(0));
    let c_paired_k = m.consts.intern(Const::String(s_paired));
    let c_paired_m = m.consts.intern(Const::method_ref(paired_fn));
    let c_num_m = m.consts.intern(Const::method_ref(num_key_fn));
    let c_bag_k = m.consts.intern(Const::String(s_nested_bag));
    let c_nested_m = m.consts.intern(Const::method_ref(nested_fn));
    let c_nested_arr = m.consts.push_array(vec![c_nested_m]);
    let c_unpaired_m = m.consts.intern(Const::method_ref(unpaired_fn));

    // Buffer has:
    // - paired `("paired", MethodRef(paired_fn))`
    // - numeric-keyed `(Int32(0), MethodRef(num_key_fn))` (`key_sym == None`)
    // - data pair `("nestedBag", ArrayLiteral([MethodRef(nested_fn)]))`
    // - unpaired odd tail `MethodRef(unpaired_fn)`
    let raw_arr = m.consts.push_array(vec![
        c_paired_k,
        c_paired_m,
        c_zero,
        c_num_m,
        c_bag_k,
        c_nested_arr,
        c_unpaired_m,
    ]);
    let _ = emit(
        &mut m,
        mb,
        Op::DefineSendableClass(Box::new(DefineClassData {
            ctor: cls_ctor,
            heritage: Some(base_send_cls),
            members: raw_arr,
            member_attrs: Vec::new(),
            count: 0,
        })),
    );
    emit_void(&mut m, mb, Op::Return { value: None });

    let rep = verify_module(&m);
    assert!(rep.is_ok(), "{rep:?}");

    let links = ModuleLinkTable::build(&m);
    let cg = CallGraph::build_with_links(&m, &links);
    for (label, call_iid) in [
        ("paired", paired_call),
        ("numeric_keyed", num_key_lex_call),
        ("nested", nested_call),
        ("unpaired", unpaired_call),
    ] {
        assert_eq!(
            cg.edge_at(call_iid).expect("call edge").targets,
            CallTargets::Resolved(vec![target_fn]),
            "{label} MethodRef inside DefineSendableClass::members must inherit enclosing lexical capture"
        );
    }
    assert_eq!(
        cg.edge_at(num_key_super_call)
            .expect("super call edge")
            .targets,
        CallTargets::Resolved(vec![base_super_fn]),
        "numeric-keyed method must still record method_owner for super.baseMethod() in CHA"
    );

    let closed = ClosedDispatchIndex::build_default(&m, &links, &cg, &NoAliasOracle, None);
    assert!(
        closed.is_call_closed(num_key_super_call),
        "numeric-keyed method must still record method_owner for closed super.baseMethod()"
    );
    assert_eq!(
        closed.resolved_callees(num_key_super_call),
        Some([base_super_fn].as_slice())
    );
}

#[test]
fn closed_dispatch_invalidates_same_class_data_method_duplicate_and_subclass_data_shadowing() {
    let mut m = mk_module();

    let mk_ret_this_ctor = |m: &mut erek_ir::Module, name: &str| -> FuncId {
        let (ctor, p) = add_static_func(m, name, 0);
        let b = entry_of(m, ctor);
        emit_void(m, b, Op::Return { value: Some(p[2]) });
        ctor
    };
    let mk_noop_fn = |m: &mut erek_ir::Module, name: &str| -> FuncId {
        let (f, _) = add_static_func(m, name, 0);
        let b = entry_of(m, f);
        emit_void(m, b, Op::Return { value: None });
        f
    };

    // 1. `SameCls`:
    //    - instance `"dup"` has `[data("dup", 1), method("dup", same_dup_fn)]`
    //    - instance `"dupRev"` has `[method("dupRev", same_dup_rev_fn), data("dupRev", 2)]`
    //    - static `"sdup"` has `[data("sdup", 3), method("sdup", same_sdup_fn)]`
    //    - instance `"ok"` has `[method("ok", same_ok_fn)]` (control: must remain closed!)
    let same_ctor = mk_ret_this_ctor(&mut m, "SameCls");
    let same_dup_fn = mk_noop_fn(&mut m, "same_dup");
    let same_dup_rev_fn = mk_noop_fn(&mut m, "same_dup_rev");
    let same_sdup_fn = mk_noop_fn(&mut m, "same_sdup");
    let same_ok_fn = mk_noop_fn(&mut m, "same_ok");

    // 2. `BaseCls` & `SubCls extends BaseCls`:
    //    - `BaseCls`: instance `speak()`, instance `unshadowed()`, instance `get token()`,
    //      static `helper()`, static `clean()`
    //    - `SubCls`: super-forwarding ctor (`super()`), instance data `("speak", 0)`,
    //      instance data `("token", 0)`, static data `("helper", 99)` (leaves `unshadowed`
    //      and `clean` untouched!)
    let base_ctor = mk_ret_this_ctor(&mut m, "BaseCls");
    let base_speak_fn = mk_noop_fn(&mut m, "base_speak");
    let base_unshadowed_fn = mk_noop_fn(&mut m, "base_unshadowed");
    let base_static_helper_fn = mk_noop_fn(&mut m, "base_static_helper");
    let base_static_clean_fn = mk_noop_fn(&mut m, "base_static_clean");

    let tok_ctor = mk_ret_this_ctor(&mut m, "TokenBox");
    let tok_ping_fn = mk_noop_fn(&mut m, "tok_ping");
    let (base_token_getter_fn, _) = add_static_func(&mut m, "base_get_token", 0);

    let (sub_ctor, sub_ctor_p) = add_static_func(&mut m, "SubCls", 0);
    {
        let b = entry_of(&m, sub_ctor);
        let sup_res = emit(
            &mut m,
            b,
            Op::Call {
                callee: sub_ctor_p[0],
                this: None,
                args: vec![],
                kind: CallKind::Super,
            },
        );
        emit_void(
            &mut m,
            b,
            Op::Return {
                value: Some(sup_res),
            },
        );
    }

    let (main_fn, main_p) = add_static_func(&mut m, "func_main_0", 1);
    let mb = entry_of(&m, main_fn);
    let b_left = add_block(&mut m, main_fn);
    let b_right = add_block(&mut m, main_fn);
    let b_join = add_block(&mut m, main_fn);

    let _ = emit(
        &mut m,
        mb,
        Op::NewLexEnv {
            parent: EnvBase::Current,
            num_vars: 1,
            kind: LexEnvKind::Plain,
        },
    );
    let s_ping = intern(&mut m, "ping");
    let c_ping_k = m.consts.intern(Const::String(s_ping));
    let c_ping_m = m.consts.intern(Const::method_ref(tok_ping_fn));
    let c_one = m.consts.intern(Const::Int32(1));
    let tok_mem = m.consts.push_array(vec![c_ping_k, c_ping_m, c_one]);
    let tok_cls = emit(
        &mut m,
        mb,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: tok_ctor,
            heritage: None,
            members: tok_mem,
            member_attrs: Vec::new(),
            count: 0,
        })),
    );
    emit_void(
        &mut m,
        mb,
        Op::PutLexVar {
            env: EnvBase::Current,
            level: 0,
            slot: 0,
            value: tok_cls,
            kind: LexEnvKind::Plain,
        },
    );
    {
        let gb = entry_of(&m, base_token_getter_fn);
        let tc = emit(
            &mut m,
            gb,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                kind: LexEnvKind::Plain,
            },
        );
        let tinst = emit(
            &mut m,
            gb,
            Op::Call {
                callee: tc,
                this: None,
                args: vec![],
                kind: CallKind::New,
            },
        );
        emit_void(&mut m, gb, Op::Return { value: Some(tinst) });
    }

    // Build `SameCls` (`ObjectLiteral` with `member_attrs` so pairs 0..5 are instance, 5..7 static).
    let s_dup = intern(&mut m, "dup");
    let s_dup_rev = intern(&mut m, "dupRev");
    let s_sdup = intern(&mut m, "sdup");
    let s_ok = intern(&mut m, "ok");

    let c_dup_k = m.consts.intern(Const::String(s_dup));
    let c_dup_m = m.consts.intern(Const::method_ref(same_dup_fn));
    let c_dup_rev_k = m.consts.intern(Const::String(s_dup_rev));
    let c_dup_rev_m = m.consts.intern(Const::method_ref(same_dup_rev_fn));
    let c_sdup_k = m.consts.intern(Const::String(s_sdup));
    let c_sdup_m = m.consts.intern(Const::method_ref(same_sdup_fn));
    let c_ok_k = m.consts.intern(Const::String(s_ok));
    let c_ok_m = m.consts.intern(Const::method_ref(same_ok_fn));
    let c_two = m.consts.intern(Const::Int32(2));
    let c_three = m.consts.intern(Const::Int32(3));

    let same_obj_lit = m.consts.push_object([
        ObjectEntry::new(c_dup_k, c_one),
        ObjectEntry::new(c_dup_k, c_dup_m),
        ObjectEntry::new(c_dup_rev_k, c_dup_rev_m),
        ObjectEntry::new(c_dup_rev_k, c_two),
        ObjectEntry::new(c_ok_k, c_ok_m),
        ObjectEntry::new(c_sdup_k, c_three),
        ObjectEntry::new(c_sdup_k, c_sdup_m),
    ]);
    let same_cls = emit(
        &mut m,
        mb,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: same_ctor,
            heritage: None,
            members: same_obj_lit,
            member_attrs: vec![
                MemberAttrs {
                    is_static: false,
                    kind: erek_ir::FunctionKind::Function,
                },
                MemberAttrs {
                    is_static: false,
                    kind: erek_ir::FunctionKind::Function,
                },
                MemberAttrs {
                    is_static: false,
                    kind: erek_ir::FunctionKind::Function,
                },
                MemberAttrs {
                    is_static: false,
                    kind: erek_ir::FunctionKind::Function,
                },
                MemberAttrs {
                    is_static: false,
                    kind: erek_ir::FunctionKind::Function,
                },
                MemberAttrs {
                    is_static: true,
                    kind: erek_ir::FunctionKind::Function,
                },
                MemberAttrs {
                    is_static: true,
                    kind: erek_ir::FunctionKind::Function,
                },
            ],
            count: 0,
        })),
    );
    let same_inst = emit(
        &mut m,
        mb,
        Op::Call {
            callee: same_cls,
            this: None,
            args: vec![],
            kind: CallKind::New,
        },
    );

    let emit_method_call = |m: &mut erek_ir::Module,
                            b: erek_ir::BlockId,
                            recv: erek_ir::ValueId,
                            prop: erek_ir::Sym|
     -> erek_ir::InstId {
        let cal = emit(
            m,
            b,
            Op::LoadProp {
                object: recv,
                name: prop,
            },
        );
        emit_inst(
            m,
            b,
            Op::Call {
                callee: cal,
                this: Some(recv),
                args: vec![],
                kind: CallKind::Dynamic,
            },
        )
    };

    let same_dup_call = emit_method_call(&mut m, mb, same_inst, s_dup);
    let same_dup_rev_call = emit_method_call(&mut m, mb, same_inst, s_dup_rev);
    let same_sdup_call = emit_method_call(&mut m, mb, same_cls, s_sdup);
    let same_ok_call = emit_method_call(&mut m, mb, same_inst, s_ok);

    // Build `BaseCls` & `SubCls extends BaseCls` (`ArrayLiteral` with `nonStaticNum`).
    let s_speak = intern(&mut m, "speak");
    let s_unshadowed = intern(&mut m, "unshadowed");
    let s_token = intern(&mut m, "token");
    let s_helper = intern(&mut m, "helper");
    let s_clean = intern(&mut m, "clean");

    let c_speak_k = m.consts.intern(Const::String(s_speak));
    let c_speak_m = m.consts.intern(Const::method_ref(base_speak_fn));
    let c_unshad_k = m.consts.intern(Const::String(s_unshadowed));
    let c_unshad_m = m.consts.intern(Const::method_ref(base_unshadowed_fn));
    let c_tok_k = m.consts.intern(Const::String(s_token));
    let c_tok_get = m.consts.intern(Const::method_ref_with_kind(
        base_token_getter_fn,
        LitMethodKind::Getter,
    ));
    let c_helper_k = m.consts.intern(Const::String(s_helper));
    let c_helper_m = m.consts.intern(Const::method_ref(base_static_helper_fn));
    let c_clean_k = m.consts.intern(Const::String(s_clean));
    let c_clean_m = m.consts.intern(Const::method_ref(base_static_clean_fn));

    // BaseCls: 3 instance members (speak, unshadowed, get token), 2 static (helper, clean).
    let base_arr = m.consts.push_array(vec![
        c_speak_k, c_speak_m, c_unshad_k, c_unshad_m, c_tok_k, c_tok_get, c_helper_k, c_helper_m,
        c_clean_k, c_clean_m, c_three,
    ]);
    let base_cls = emit(
        &mut m,
        mb,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: base_ctor,
            heritage: None,
            members: base_arr,
            member_attrs: Vec::new(),
            count: 0,
        })),
    );

    // SubCls: 2 instance DATA members (`speak: 1`, `token: 1`), 1 static DATA member (`helper: 2`),
    // trailing `nonStaticNum = 2`.
    let sub_arr = m.consts.push_array(vec![
        c_speak_k, c_one, c_tok_k, c_one, c_helper_k, c_two, c_two,
    ]);
    let sub_cls = emit(
        &mut m,
        mb,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: sub_ctor,
            heritage: Some(base_cls),
            members: sub_arr,
            member_attrs: Vec::new(),
            count: 0,
        })),
    );

    let sub_inst = emit(
        &mut m,
        mb,
        Op::Call {
            callee: sub_cls,
            this: None,
            args: vec![],
            kind: CallKind::New,
        },
    );
    let sub_speak_call = emit_method_call(&mut m, mb, sub_inst, s_speak);
    let sub_tok = emit(
        &mut m,
        mb,
        Op::LoadProp {
            object: sub_inst,
            name: s_token,
        },
    );
    let sub_tok_ping_call = emit_method_call(&mut m, mb, sub_tok, s_ping);
    let sub_static_helper_call = emit_method_call(&mut m, mb, sub_cls, s_helper);
    let sub_static_clean_call = emit_method_call(&mut m, mb, sub_cls, s_clean);

    // Polymorphic `Phi(new BaseCls(), new SubCls())`:
    emit_void(
        &mut m,
        mb,
        Op::CondBranch {
            cond: main_p[3],
            true_dest: b_left,
            false_dest: b_right,
        },
    );
    link(&mut m, mb, b_left);
    link(&mut m, mb, b_right);

    let base_branch_inst = emit(
        &mut m,
        b_left,
        Op::Call {
            callee: base_cls,
            this: None,
            args: vec![],
            kind: CallKind::New,
        },
    );
    emit_void(&mut m, b_left, Op::Branch { dest: b_join });
    link(&mut m, b_left, b_join);

    let sub_branch_inst = emit(
        &mut m,
        b_right,
        Op::Call {
            callee: sub_cls,
            this: None,
            args: vec![],
            kind: CallKind::New,
        },
    );
    emit_void(&mut m, b_right, Op::Branch { dest: b_join });
    link(&mut m, b_right, b_join);

    let poly_inst = emit(
        &mut m,
        b_join,
        Op::Phi {
            entries: vec![
                PhiInput::normal(b_left, base_branch_inst),
                PhiInput::normal(b_right, sub_branch_inst),
            ],
        },
    );
    let poly_speak_call = emit_method_call(&mut m, b_join, poly_inst, s_speak);
    let poly_unshadowed_call = emit_method_call(&mut m, b_join, poly_inst, s_unshadowed);
    emit_void(&mut m, b_join, Op::Return { value: None });

    let rep = verify_module(&m);
    assert!(rep.is_ok(), "{rep:?}");

    let links = ModuleLinkTable::build(&m);
    let base_cg = CallGraph::build_with_links(&m, &links);
    let closed = ClosedDispatchIndex::build_default(&m, &links, &base_cg, &NoAliasOracle, None);
    let refined = CallGraph::refine_with_closed_dispatch(&m, &links, &base_cg, &closed);

    // Same-class data + method duplicates MUST stay open in both pair orders and placements.
    for open_call in [same_dup_call, same_dup_rev_call, same_sdup_call] {
        assert!(
            !closed.is_call_closed(open_call),
            "same-class data+method duplicate {open_call:?} must NOT be closed"
        );
        assert_eq!(closed.resolved_callees(open_call), None);
        assert!(!refined.edge_at(open_call).unwrap().resolution_complete);
    }
    // Control on `SameCls`: unconflicted `ok()` remains closed!
    assert!(closed.is_call_closed(same_ok_call));
    assert_eq!(
        closed.resolved_callees(same_ok_call),
        Some([same_ok_fn].as_slice())
    );

    // Subclass data-property shadowing MUST invalidate inherited method/getter resolution!
    for shadowed_call in [
        sub_speak_call,
        sub_tok_ping_call,
        sub_static_helper_call,
        poly_speak_call,
    ] {
        assert!(
            !closed.is_call_closed(shadowed_call),
            "subclass data-shadowed call {shadowed_call:?} must NOT be closed"
        );
        assert_eq!(closed.resolved_callees(shadowed_call), None);
        assert!(!refined.edge_at(shadowed_call).unwrap().resolution_complete);
    }

    // Control on `BaseCls`/`SubCls`: unshadowed instance `unshadowed()` and static `clean()` remain closed!
    assert!(closed.is_call_closed(poly_unshadowed_call));
    assert_eq!(
        closed.resolved_callees(poly_unshadowed_call),
        Some([base_unshadowed_fn].as_slice())
    );
    assert!(
        refined
            .edge_at(poly_unshadowed_call)
            .unwrap()
            .resolution_complete
    );

    assert!(closed.is_call_closed(sub_static_clean_call));
    assert_eq!(
        closed.resolved_callees(sub_static_clean_call),
        Some([base_static_clean_fn].as_slice())
    );
    assert!(
        refined
            .edge_at(sub_static_clean_call)
            .unwrap()
            .resolution_complete
    );
}

#[test]
fn shared_method_body_across_instance_and_static_owners_unions_in_cha_and_stays_open_in_closed_dispatch()
 {
    let mut m = mk_module();

    let (base_ctor, bp) = add_static_func(&mut m, "BaseHome", 0);
    {
        let b = entry_of(&m, base_ctor);
        emit_void(&mut m, b, Op::Return { value: Some(bp[2]) });
    }
    let (base_inst_foo, _) = add_static_func(&mut m, "base_inst_foo", 0);
    {
        let b = entry_of(&m, base_inst_foo);
        emit_void(&mut m, b, Op::Return { value: None });
    }
    let (base_static_foo, _) = add_static_func(&mut m, "base_static_foo", 0);
    {
        let b = entry_of(&m, base_static_foo);
        emit_void(&mut m, b, Op::Return { value: None });
    }

    let (derived_ctor, dp) = add_static_func(&mut m, "DerivedHome", 0);
    {
        let b = entry_of(&m, derived_ctor);
        let sup = emit(
            &mut m,
            b,
            Op::Call {
                callee: dp[0],
                this: None,
                args: vec![],
                kind: CallKind::Super,
            },
        );
        emit_void(&mut m, b, Op::Return { value: Some(sup) });
    }

    let s_foo = intern(&mut m, "foo");

    // Nested arrow inside `shared_fn` also calling `super.foo()` so `super_owner`
    // propagation across multi-owner parent functions is verified as well.
    let (shared_arrow_fn, arrow_p) = add_static_func(&mut m, "shared_arrow", 0);
    m.func_mut(shared_arrow_fn).unwrap().kind = erek_ir::FunctionKind::Arrow;
    let arrow_super_call = {
        let b = entry_of(&m, shared_arrow_fn);
        let sup_cal = emit(
            &mut m,
            b,
            Op::LoadSuper {
                this_value: arrow_p[2],
                key: erek_ir::SuperKey::Name(s_foo),
            },
        );
        let call_iid = emit_inst(
            &mut m,
            b,
            Op::Call {
                callee: sup_cal,
                this: Some(arrow_p[2]),
                args: vec![],
                kind: CallKind::Dynamic,
            },
        );
        emit_void(&mut m, b, Op::Return { value: None });
        call_iid
    };

    let (shared_fn, sp) = add_static_func(&mut m, "shared_super_caller", 0);
    let shared_super_call = {
        let b = entry_of(&m, shared_fn);
        let sup_cal = emit(
            &mut m,
            b,
            Op::LoadSuper {
                this_value: sp[2],
                key: erek_ir::SuperKey::Name(s_foo),
            },
        );
        let call_iid = emit_inst(
            &mut m,
            b,
            Op::Call {
                callee: sup_cal,
                this: Some(sp[2]),
                args: vec![],
                kind: CallKind::Dynamic,
            },
        );
        let arrow_clo = closure_of(&mut m, b, shared_arrow_fn);
        let _ = emit(
            &mut m,
            b,
            Op::Call {
                callee: arrow_clo,
                this: Some(sp[2]),
                args: vec![],
                kind: CallKind::Direct,
            },
        );
        emit_void(&mut m, b, Op::Return { value: None });
        call_iid
    };

    let (main_fn, _) = add_static_func(&mut m, "func_main_0", 0);
    let mb = entry_of(&m, main_fn);

    let c_foo_k = m.consts.intern(Const::String(s_foo));
    let c_base_inst_m = m.consts.intern(Const::method_ref(base_inst_foo));
    let c_base_static_m = m.consts.intern(Const::method_ref(base_static_foo));
    let c_one = m.consts.intern(Const::Int32(1));
    let base_arr = m.consts.push_array(vec![
        c_foo_k,
        c_base_inst_m,
        c_foo_k,
        c_base_static_m,
        c_one,
    ]);
    let base_cls = emit(
        &mut m,
        mb,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: base_ctor,
            heritage: None,
            members: base_arr,
            member_attrs: Vec::new(),
            count: 0,
        })),
    );

    // Attach `shared_fn` as:
    //   pair 0 (`is_static = false`): `"instEntry"`
    //   pair 1 (`is_static = true`):  `"staticEntry"`
    //   pair 2 (`is_static = true`):  `"staticEntryAgain"` (3rd write tests sticky `Conflict`!)
    let s_inst_entry = intern(&mut m, "instEntry");
    let s_static_entry = intern(&mut m, "staticEntry");
    let s_static_again = intern(&mut m, "staticEntryAgain");
    let c_inst_k = m.consts.intern(Const::String(s_inst_entry));
    let c_static_k = m.consts.intern(Const::String(s_static_entry));
    let c_static_again_k = m.consts.intern(Const::String(s_static_again));
    let c_shared_m = m.consts.intern(Const::method_ref(shared_fn));
    let derived_arr = m.consts.push_array(vec![
        c_inst_k,
        c_shared_m,
        c_static_k,
        c_shared_m,
        c_static_again_k,
        c_shared_m,
        c_one,
    ]);
    let derived_cls = emit(
        &mut m,
        mb,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: derived_ctor,
            heritage: Some(base_cls),
            members: derived_arr,
            member_attrs: Vec::new(),
            count: 0,
        })),
    );

    let derived_inst = emit(
        &mut m,
        mb,
        Op::Call {
            callee: derived_cls,
            this: None,
            args: vec![],
            kind: CallKind::New,
        },
    );
    let inst_cal = emit(
        &mut m,
        mb,
        Op::LoadProp {
            object: derived_inst,
            name: s_inst_entry,
        },
    );
    let _ = emit(
        &mut m,
        mb,
        Op::Call {
            callee: inst_cal,
            this: Some(derived_inst),
            args: vec![],
            kind: CallKind::Dynamic,
        },
    );
    let static_cal = emit(
        &mut m,
        mb,
        Op::LoadProp {
            object: derived_cls,
            name: s_static_entry,
        },
    );
    let _ = emit(
        &mut m,
        mb,
        Op::Call {
            callee: static_cal,
            this: Some(derived_cls),
            args: vec![],
            kind: CallKind::Dynamic,
        },
    );
    emit_void(&mut m, mb, Op::Return { value: None });

    let rep = verify_module(&m);
    assert!(rep.is_ok(), "{rep:?}");

    let links = ModuleLinkTable::build(&m);
    let base_cg = CallGraph::build_with_links(&m, &links);
    let mut expected_both = vec![base_inst_foo, base_static_foo];
    expected_both.sort();

    assert_eq!(
        base_cg.edge_at(shared_super_call).unwrap().targets,
        CallTargets::Resolved(expected_both.clone()),
        "CHA must union super.foo() targets across BOTH prototype and static owners of shared_fn"
    );
    assert_eq!(
        base_cg.edge_at(arrow_super_call).unwrap().targets,
        CallTargets::Resolved(expected_both),
        "CHA arrow super_owner propagation must preserve all owners of shared_fn"
    );

    let closed = ClosedDispatchIndex::build_default(&m, &links, &base_cg, &NoAliasOracle, None);
    let refined = CallGraph::refine_with_closed_dispatch(&m, &links, &base_cg, &closed);
    for call_iid in [shared_super_call, arrow_super_call] {
        assert!(
            !closed.is_call_closed(call_iid),
            "closed dispatch must refuse to close super.foo() when caller has conflicting owners"
        );
        assert_eq!(closed.resolved_callees(call_iid), None);
        assert!(!refined.edge_at(call_iid).unwrap().resolution_complete);
    }
}

#[test]
fn non_string_scalar_and_opaque_float_class_member_keys_shadow_in_closed_dispatch() {
    let mut m = mk_module();

    let mk_ret_this_ctor = |m: &mut erek_ir::Module, name: &str| -> FuncId {
        let (ctor, p) = add_static_func(m, name, 0);
        let b = entry_of(m, ctor);
        emit_void(m, b, Op::Return { value: Some(p[2]) });
        ctor
    };
    let mk_super_ctor = |m: &mut erek_ir::Module, name: &str| -> FuncId {
        let (ctor, p) = add_static_func(m, name, 0);
        let b = entry_of(m, ctor);
        let sup = emit(
            m,
            b,
            Op::Call {
                callee: p[0],
                this: None,
                args: vec![],
                kind: CallKind::Super,
            },
        );
        emit_void(m, b, Op::Return { value: Some(sup) });
        ctor
    };
    let mk_noop_fn = |m: &mut erek_ir::Module, name: &str| -> FuncId {
        let (f, _) = add_static_func(m, name, 0);
        let b = entry_of(m, f);
        emit_void(m, b, Op::Return { value: None });
        f
    };

    let base_ctor = mk_ret_this_ctor(&mut m, "ScalarBase");
    let base_true_fn = mk_noop_fn(&mut m, "base_true");
    let base_null_fn = mk_noop_fn(&mut m, "base_null");
    let base_false_static_fn = mk_noop_fn(&mut m, "base_false_static");
    let base_keep_fn = mk_noop_fn(&mut m, "base_keep");

    let sub_scalar_ctor = mk_super_ctor(&mut m, "SubScalarShadow");
    let sub_opaque_ctor = mk_super_ctor(&mut m, "SubOpaqueFloat");

    let same_conflict_ctor = mk_ret_this_ctor(&mut m, "SameScalarConflict");
    let same_true_fn1 = mk_noop_fn(&mut m, "same_true_1");
    let same_true_fn2 = mk_noop_fn(&mut m, "same_true_2");
    let same_clean_fn = mk_noop_fn(&mut m, "same_clean");

    let opaque_static_ctor = mk_ret_this_ctor(&mut m, "OpaqueStaticCls");
    let opaque_srun_fn = mk_noop_fn(&mut m, "opaque_srun");

    // Note: `"undefined"` is intentionally NOT interned anywhere in `m.sym` so
    // `Const::Undefined` exercises `MemberKeyResolution::UninternedScalar`.
    let s_true = intern(&mut m, "true");
    let s_null = intern(&mut m, "null");
    let s_false = intern(&mut m, "false");
    let s_keep = intern(&mut m, "keep");
    let s_clean = intern(&mut m, "clean");
    let s_srun = intern(&mut m, "srun");

    let (main_fn, _) = add_static_func(&mut m, "func_main_0", 0);
    let mb = entry_of(&m, main_fn);

    let c_true_str = m.consts.intern(Const::String(s_true));
    let c_null_str = m.consts.intern(Const::String(s_null));
    let c_false_str = m.consts.intern(Const::String(s_false));
    let c_keep_str = m.consts.intern(Const::String(s_keep));
    let c_clean_str = m.consts.intern(Const::String(s_clean));
    let c_srun_str = m.consts.intern(Const::String(s_srun));

    let c_bool_true = m.consts.intern(Const::Bool(true));
    let c_bool_false = m.consts.intern(Const::Bool(false));
    let c_null_lit = m.consts.intern(Const::Null);
    let c_undef_lit = m.consts.intern(Const::Undefined);
    let c_opaque_f64 = m.consts.intern(Const::number(1.5));
    let c_opaque_f32 = m.consts.intern(Const::Float32(1.5_f32.to_bits()));

    let c_one = m.consts.intern(Const::Int32(1));
    let c_three = m.consts.intern(Const::Int32(3));

    let c_base_true_m = m.consts.intern(Const::method_ref(base_true_fn));
    let c_base_null_m = m.consts.intern(Const::method_ref(base_null_fn));
    let c_base_false_sm = m.consts.intern(Const::method_ref(base_false_static_fn));
    let c_base_keep_m = m.consts.intern(Const::method_ref(base_keep_fn));

    // `ScalarBase`: 3 instance methods (`"true"`, `"null"`, `"keep"`), 1 static (`"false"`).
    let base_arr = m.consts.push_array(vec![
        c_true_str,
        c_base_true_m,
        c_null_str,
        c_base_null_m,
        c_keep_str,
        c_base_keep_m,
        c_false_str,
        c_base_false_sm,
        c_three,
    ]);
    let base_cls = emit(
        &mut m,
        mb,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: base_ctor,
            heritage: None,
            members: base_arr,
            member_attrs: Vec::new(),
            count: 0,
        })),
    );

    // `SubScalarShadow extends ScalarBase`:
    //   instance: `Bool(true): 1`, `Null: 1`, `Undefined: 1` (uninterned!)
    //   static:   `Bool(false): 1`
    let sub_scalar_arr = m.consts.push_array(vec![
        c_bool_true,
        c_one,
        c_null_lit,
        c_one,
        c_undef_lit,
        c_one,
        c_bool_false,
        c_one,
        c_three,
    ]);
    let sub_scalar_cls = emit(
        &mut m,
        mb,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: sub_scalar_ctor,
            heritage: Some(base_cls),
            members: sub_scalar_arr,
            member_attrs: Vec::new(),
            count: 0,
        })),
    );

    // `SubOpaqueFloat extends ScalarBase`: instance `1.5: 1` (`Opaque` -> `has_opaque_instance_key`).
    let sub_opaque_arr = m.consts.push_array(vec![c_opaque_f64, c_one, c_one]);
    let sub_opaque_cls = emit(
        &mut m,
        mb,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: sub_opaque_ctor,
            heritage: Some(base_cls),
            members: sub_opaque_arr,
            member_attrs: Vec::new(),
            count: 0,
        })),
    );

    // `SameScalarConflict`: `[Bool(true): same_true_fn1, "true": same_true_fn2, "clean": same_clean_fn]`.
    let c_same_t1_m = m.consts.intern(Const::method_ref(same_true_fn1));
    let c_same_t2_m = m.consts.intern(Const::method_ref(same_true_fn2));
    let c_same_clean_m = m.consts.intern(Const::method_ref(same_clean_fn));
    let same_conflict_arr = m.consts.push_array(vec![
        c_bool_true,
        c_same_t1_m,
        c_true_str,
        c_same_t2_m,
        c_clean_str,
        c_same_clean_m,
        c_three,
    ]);
    let same_conflict_cls = emit(
        &mut m,
        mb,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: same_conflict_ctor,
            heritage: None,
            members: same_conflict_arr,
            member_attrs: Vec::new(),
            count: 0,
        })),
    );

    // `OpaqueStaticCls`: 0 instance members, 2 static (`"srun": opaque_srun_fn`, `1.5_f32: 1`).
    let c_zero = m.consts.intern(Const::Int32(0));
    let c_opaque_srun_m = m.consts.intern(Const::method_ref(opaque_srun_fn));
    let opaque_static_arr = m.consts.push_array(vec![
        c_srun_str,
        c_opaque_srun_m,
        c_opaque_f32,
        c_one,
        c_zero,
    ]);
    let opaque_static_cls = emit(
        &mut m,
        mb,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: opaque_static_ctor,
            heritage: None,
            members: opaque_static_arr,
            member_attrs: Vec::new(),
            count: 0,
        })),
    );

    let emit_method_call = |m: &mut erek_ir::Module,
                            b: erek_ir::BlockId,
                            recv: erek_ir::ValueId,
                            prop: erek_ir::Sym|
     -> InstId {
        let cal = emit(
            m,
            b,
            Op::LoadProp {
                object: recv,
                name: prop,
            },
        );
        emit_inst(
            m,
            b,
            Op::Call {
                callee: cal,
                this: Some(recv),
                args: vec![],
                kind: CallKind::Dynamic,
            },
        )
    };

    let sub_scalar_inst = emit(
        &mut m,
        mb,
        Op::Call {
            callee: sub_scalar_cls,
            this: None,
            args: vec![],
            kind: CallKind::New,
        },
    );
    let sub_true_call = emit_method_call(&mut m, mb, sub_scalar_inst, s_true);
    let sub_null_call = emit_method_call(&mut m, mb, sub_scalar_inst, s_null);
    let sub_keep_call = emit_method_call(&mut m, mb, sub_scalar_inst, s_keep);
    let sub_false_static_call = emit_method_call(&mut m, mb, sub_scalar_cls, s_false);

    let sub_opaque_inst = emit(
        &mut m,
        mb,
        Op::Call {
            callee: sub_opaque_cls,
            this: None,
            args: vec![],
            kind: CallKind::New,
        },
    );
    let sub_opaque_keep_call = emit_method_call(&mut m, mb, sub_opaque_inst, s_keep);

    let same_conflict_inst = emit(
        &mut m,
        mb,
        Op::Call {
            callee: same_conflict_cls,
            this: None,
            args: vec![],
            kind: CallKind::New,
        },
    );
    let same_true_call = emit_method_call(&mut m, mb, same_conflict_inst, s_true);
    let same_clean_call = emit_method_call(&mut m, mb, same_conflict_inst, s_clean);

    let opaque_static_srun_call = emit_method_call(&mut m, mb, opaque_static_cls, s_srun);
    emit_void(&mut m, mb, Op::Return { value: None });

    let rep = verify_module(&m);
    assert!(rep.is_ok(), "{rep:?}");
    assert_eq!(m.sym.lookup("undefined"), None);

    let links = ModuleLinkTable::build(&m);
    let base_cg = CallGraph::build_with_links(&m, &links);
    let closed = ClosedDispatchIndex::build_default(&m, &links, &base_cg, &NoAliasOracle, None);
    let refined = CallGraph::refine_with_closed_dispatch(&m, &links, &base_cg, &closed);

    for open_call in [
        sub_true_call,
        sub_null_call,
        sub_false_static_call,
        sub_opaque_keep_call,
        same_true_call,
        opaque_static_srun_call,
    ] {
        assert!(
            !closed.is_call_closed(open_call),
            "scalar/opaque key conflict or shadow {open_call:?} must NOT be closed"
        );
        assert_eq!(closed.resolved_callees(open_call), None);
        assert!(!refined.edge_at(open_call).unwrap().resolution_complete);
    }

    // Controls: unshadowed `"keep"` on `SubScalarShadow` (with uninterned `Undefined` key)
    // and `"clean"` on `SameScalarConflict` remain closed!
    assert!(closed.is_call_closed(sub_keep_call));
    assert_eq!(
        closed.resolved_callees(sub_keep_call),
        Some([base_keep_fn].as_slice())
    );
    assert!(closed.is_call_closed(same_clean_call));
    assert_eq!(
        closed.resolved_callees(same_clean_call),
        Some([same_clean_fn].as_slice())
    );
}

#[test]
fn subclass_own_data_member_shadows_inherited_reactive_bridge() {
    let mut m = mk_module();

    let mk_ctor = |m: &mut erek_ir::Module, name: &str| -> FuncId {
        let (ctor, p) = add_static_func(m, name, 0);
        let b = entry_of(m, ctor);
        emit_void(m, b, Op::Return { value: Some(p[2]) });
        ctor
    };

    let parent_ctor = mk_ctor(&mut m, "ParentView");
    let shadow_child_ctor = mk_ctor(&mut m, "ShadowChildView");
    let clean_child_ctor = mk_ctor(&mut m, "CleanChildView");
    let (bridge_get_title, _) = add_static_func(&mut m, "get_title", 0);
    {
        let b = entry_of(&m, bridge_get_title);
        emit_void(&mut m, b, Op::Return { value: None });
    }
    let (bridge_get_true, _) = add_static_func(&mut m, "get_true", 0);
    {
        let b = entry_of(&m, bridge_get_true);
        emit_void(&mut m, b, Op::Return { value: None });
    }

    let s_title = intern(&mut m, "title");
    let s_backing_title = intern(&mut m, "__title");
    let s_true = intern(&mut m, "true");
    let s_backing_true = intern(&mut m, "__true");

    let (main_fn, _) = add_static_func(&mut m, "func_main_0", 0);
    let mb = entry_of(&m, main_fn);

    let c_zero = m.consts.intern(Const::Int32(0));
    let c_two = m.consts.intern(Const::Int32(2));
    let c_title_k = m.consts.intern(Const::String(s_title));
    let c_bool_true = m.consts.intern(Const::Bool(true));

    let empty_arr = m.consts.push_array(vec![c_zero]);
    let parent_cls = emit(
        &mut m,
        mb,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: parent_ctor,
            heritage: None,
            members: empty_arr,
            member_attrs: Vec::new(),
            count: 0,
        })),
    );
    let parent_site = inst_of(&m, parent_cls);

    // `ShadowChildView extends ParentView` defines own instance data properties
    // `"title": 0` and `Bool(true): 0` (shadowing both bridges on `ParentView`).
    let shadow_arr = m
        .consts
        .push_array(vec![c_title_k, c_zero, c_bool_true, c_zero, c_two]);
    let shadow_cls = emit(
        &mut m,
        mb,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: shadow_child_ctor,
            heritage: Some(parent_cls),
            members: shadow_arr,
            member_attrs: Vec::new(),
            count: 0,
        })),
    );
    let shadow_site = inst_of(&m, shadow_cls);

    let clean_cls = emit(
        &mut m,
        mb,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: clean_child_ctor,
            heritage: Some(parent_cls),
            members: empty_arr,
            member_attrs: Vec::new(),
            count: 0,
        })),
    );
    let clean_site = inst_of(&m, clean_cls);
    emit_void(&mut m, mb, Op::Return { value: None });

    let rep = verify_module(&m);
    assert!(rep.is_ok(), "{rep:?}");

    let mut reactive = ReactiveModelIndex::from_es_accessors(&m);
    let title_bridge = ReactiveAccessorBridge {
        class_site: parent_site,
        prop: s_title,
        backing_prop: s_backing_title,
        getter: bridge_get_title,
        setter: None,
        unwraps_observed: false,
    };
    let true_bridge = ReactiveAccessorBridge {
        class_site: parent_site,
        prop: s_true,
        backing_prop: s_backing_true,
        getter: bridge_get_true,
        setter: None,
        unwraps_observed: false,
    };
    reactive
        .bridges_by_class
        .insert(parent_site, vec![title_bridge, true_bridge]);
    reactive.rebuild_derived_tables();

    assert_eq!(reactive.bridge_on(parent_site, s_title), Some(title_bridge));
    assert_eq!(reactive.bridge_on(parent_site, s_true), Some(true_bridge));
    assert_eq!(reactive.bridge_on(clean_site, s_title), Some(title_bridge));
    assert_eq!(reactive.bridge_on(clean_site, s_true), Some(true_bridge));

    assert!(reactive.has_own_non_bridge_inst_member(shadow_site, s_title));
    assert!(reactive.has_own_non_bridge_inst_member(shadow_site, s_true));
    assert_eq!(reactive.bridge_on(shadow_site, s_title), None);
    assert_eq!(reactive.bridge_on(shadow_site, s_true), None);
}

#[test]
fn method_and_accessor_conflicts_stay_open_while_valid_pairs_and_accessor_placeholders_close() {
    let mut m = mk_module();

    let mk_ctor = |m: &mut erek_ir::Module, name: &str| -> FuncId {
        let (ctor, p) = add_static_func(m, name, 0);
        let b = entry_of(m, ctor);
        emit_void(m, b, Op::Return { value: Some(p[2]) });
        ctor
    };
    let mk_noop = |m: &mut erek_ir::Module, name: &str| -> FuncId {
        let (f, _) = add_static_func(m, name, 0);
        let b = entry_of(m, f);
        emit_void(m, b, Op::Return { value: None });
        f
    };

    let func_a = mk_noop(&mut m, "callable_A");
    let func_b = mk_noop(&mut m, "method_B");
    let setter_noop = mk_noop(&mut m, "setter_noop");

    let mk_getter_returning_a = |m: &mut erek_ir::Module, name: &str| -> FuncId {
        let (g, _) = add_static_func(m, name, 0);
        let b = entry_of(m, g);
        let clo = closure_of(m, b, func_a);
        emit_void(m, b, Op::Return { value: Some(clo) });
        g
    };

    let get_static_conf = mk_getter_returning_a(&mut m, "get_static_conf");
    let get_inst_conf = mk_getter_returning_a(&mut m, "get_inst_conf");
    let get_inst_rev_conf = mk_getter_returning_a(&mut m, "get_inst_rev_conf");
    let get_valid_inst = mk_getter_returning_a(&mut m, "get_valid_inst");
    let get_valid_static = mk_getter_returning_a(&mut m, "get_valid_static");
    let get_placeholder = mk_getter_returning_a(&mut m, "get_placeholder");
    let get_attach_conf = mk_getter_returning_a(&mut m, "get_attach_conf");

    let static_conf_ctor = mk_ctor(&mut m, "StaticConflictCls");
    let inst_conf_ctor = mk_ctor(&mut m, "InstConflictCls");
    let valid_pair_ctor = mk_ctor(&mut m, "ValidPairCls");
    let placeholder_ctor = mk_ctor(&mut m, "PlaceholderCls");

    let s_true = intern(&mut m, "true");
    let s_rev = intern(&mut m, "rev");
    let s_rw = intern(&mut m, "rw");
    let s_srw = intern(&mut m, "srw");
    let s_p = intern(&mut m, "p");
    let s_conf_attach = intern(&mut m, "conflictAttach");
    let s_proto = intern(&mut m, "prototype");

    let (main_fn, _) = add_static_func(&mut m, "func_main_0", 0);
    let mb = entry_of(&m, main_fn);

    let c_bool_true = m.consts.intern(Const::Bool(true));
    let c_rev_k = m.consts.intern(Const::String(s_rev));
    let c_rw_k = m.consts.intern(Const::String(s_rw));
    let c_srw_k = m.consts.intern(Const::String(s_srw));
    let c_p_k = m.consts.intern(Const::String(s_p));
    let c_conf_attach_k = m.consts.intern(Const::String(s_conf_attach));
    let c_acc0 = m.consts.intern(Const::AccessorPlaceholder);
    let c_zero = m.consts.intern(Const::Int32(0));
    let c_two = m.consts.intern(Const::Int32(2));
    let c_four = m.consts.intern(Const::Int32(4));

    let c_b_m = m.consts.intern(Const::method_ref(func_b));
    let c_set_m = m.consts.intern(Const::method_ref_with_kind(
        setter_noop,
        LitMethodKind::Setter,
    ));

    // 1. Static conflict `[Bool(true) -> getter(A), Bool(true) -> method(B)]` (`nonStaticNum = 0`).
    let c_gs_conf = m.consts.intern(Const::method_ref_with_kind(
        get_static_conf,
        LitMethodKind::Getter,
    ));
    let static_conf_arr =
        m.consts
            .push_array(vec![c_bool_true, c_gs_conf, c_bool_true, c_b_m, c_zero]);
    let static_conf_cls = emit(
        &mut m,
        mb,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: static_conf_ctor,
            heritage: None,
            members: static_conf_arr,
            member_attrs: Vec::new(),
            count: 0,
        })),
    );

    // 2. Instance conflicts:
    //    - `[Bool(true) -> getter(A), Bool(true) -> method(B)]`
    //    - `["rev" -> method(B), "rev" -> getter(A)]`
    let c_gi_conf = m.consts.intern(Const::method_ref_with_kind(
        get_inst_conf,
        LitMethodKind::Getter,
    ));
    let c_gi_rev_conf = m.consts.intern(Const::method_ref_with_kind(
        get_inst_rev_conf,
        LitMethodKind::Getter,
    ));
    let inst_conf_arr = m.consts.push_array(vec![
        c_bool_true,
        c_gi_conf,
        c_bool_true,
        c_b_m,
        c_rev_k,
        c_b_m,
        c_rev_k,
        c_gi_rev_conf,
        c_four,
    ]);
    let inst_conf_cls = emit(
        &mut m,
        mb,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: inst_conf_ctor,
            heritage: None,
            members: inst_conf_arr,
            member_attrs: Vec::new(),
            count: 0,
        })),
    );

    // 3. Valid `[Getter(A), Setter]` pairs (both instance `"rw"` and static `"srw"`).
    let c_gv_inst = m.consts.intern(Const::method_ref_with_kind(
        get_valid_inst,
        LitMethodKind::Getter,
    ));
    let c_gv_static = m.consts.intern(Const::method_ref_with_kind(
        get_valid_static,
        LitMethodKind::Getter,
    ));
    let valid_pair_arr = m.consts.push_array(vec![
        c_rw_k,
        c_gv_inst,
        c_rw_k,
        c_set_m,
        c_srw_k,
        c_gv_static,
        c_srw_k,
        c_set_m,
        c_two,
    ]);
    let valid_pair_cls = emit(
        &mut m,
        mb,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: valid_pair_ctor,
            heritage: None,
            members: valid_pair_arr,
            member_attrs: Vec::new(),
            count: 0,
        })),
    );

    // 4. `[String("p"), AccessorPlaceholder, String("conflictAttach"), Method(B)]` +
    //    `DefineGetterSetterByValue` on `"p"` (must close!) and `"conflictAttach"` (must NOT close!).
    let ph_arr = m
        .consts
        .push_array(vec![c_p_k, c_acc0, c_conf_attach_k, c_b_m, c_two]);
    let ph_cls = emit(
        &mut m,
        mb,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: placeholder_ctor,
            heritage: None,
            members: ph_arr,
            member_attrs: Vec::new(),
            count: 0,
        })),
    );
    let ph_proto = emit(
        &mut m,
        mb,
        Op::LoadProp {
            object: ph_cls,
            name: s_proto,
        },
    );
    let c_undef = m.consts.intern(Const::Undefined);
    let undef_val = emit(&mut m, mb, Op::LoadConst(c_undef));
    let p_key_val = load_string(&mut m, mb, "p");
    let ph_get_clo = closure_of(&mut m, mb, get_placeholder);
    let _ = emit(
        &mut m,
        mb,
        Op::DefineGetterSetterByValue {
            obj: ph_proto,
            key: p_key_val,
            getter: ph_get_clo,
            setter: undef_val,
            set_name: undef_val,
        },
    );
    let conf_key_val = load_string(&mut m, mb, "conflictAttach");
    let conf_get_clo = closure_of(&mut m, mb, get_attach_conf);
    let _ = emit(
        &mut m,
        mb,
        Op::DefineGetterSetterByValue {
            obj: ph_proto,
            key: conf_key_val,
            getter: conf_get_clo,
            setter: undef_val,
            set_name: undef_val,
        },
    );

    let emit_direct_and_indirect = |m: &mut erek_ir::Module,
                                    b: erek_ir::BlockId,
                                    recv: erek_ir::ValueId,
                                    prop: erek_ir::Sym|
     -> (InstId, InstId) {
        let dir_cal = emit(
            m,
            b,
            Op::LoadProp {
                object: recv,
                name: prop,
            },
        );
        let dir_call = emit_inst(
            m,
            b,
            Op::Call {
                callee: dir_cal,
                this: Some(recv),
                args: vec![],
                kind: CallKind::Dynamic,
            },
        );
        let loaded = emit(
            m,
            b,
            Op::LoadProp {
                object: recv,
                name: prop,
            },
        );
        let ind_call = emit_inst(
            m,
            b,
            Op::Call {
                callee: loaded,
                this: None,
                args: vec![],
                kind: CallKind::Dynamic,
            },
        );
        (dir_call, ind_call)
    };

    let (static_conf_dir, static_conf_ind) =
        emit_direct_and_indirect(&mut m, mb, static_conf_cls, s_true);

    let inst_conf_obj = emit(
        &mut m,
        mb,
        Op::Call {
            callee: inst_conf_cls,
            this: None,
            args: vec![],
            kind: CallKind::New,
        },
    );
    let (inst_conf_dir, inst_conf_ind) =
        emit_direct_and_indirect(&mut m, mb, inst_conf_obj, s_true);
    let (inst_rev_dir, inst_rev_ind) = emit_direct_and_indirect(&mut m, mb, inst_conf_obj, s_rev);

    let valid_inst = emit(
        &mut m,
        mb,
        Op::Call {
            callee: valid_pair_cls,
            this: None,
            args: vec![],
            kind: CallKind::New,
        },
    );
    let valid_rw_loaded = emit(
        &mut m,
        mb,
        Op::LoadProp {
            object: valid_inst,
            name: s_rw,
        },
    );
    let valid_rw_call = emit_inst(
        &mut m,
        mb,
        Op::Call {
            callee: valid_rw_loaded,
            this: None,
            args: vec![],
            kind: CallKind::Dynamic,
        },
    );
    let valid_srw_loaded = emit(
        &mut m,
        mb,
        Op::LoadProp {
            object: valid_pair_cls,
            name: s_srw,
        },
    );
    let valid_srw_call = emit_inst(
        &mut m,
        mb,
        Op::Call {
            callee: valid_srw_loaded,
            this: None,
            args: vec![],
            kind: CallKind::Dynamic,
        },
    );

    let ph_inst = emit(
        &mut m,
        mb,
        Op::Call {
            callee: ph_cls,
            this: None,
            args: vec![],
            kind: CallKind::New,
        },
    );
    let ph_p_loaded = emit(
        &mut m,
        mb,
        Op::LoadProp {
            object: ph_inst,
            name: s_p,
        },
    );
    let ph_p_call = emit_inst(
        &mut m,
        mb,
        Op::Call {
            callee: ph_p_loaded,
            this: None,
            args: vec![],
            kind: CallKind::Dynamic,
        },
    );
    let (ph_conf_dir, ph_conf_ind) = emit_direct_and_indirect(&mut m, mb, ph_inst, s_conf_attach);

    emit_void(&mut m, mb, Op::Return { value: None });

    let rep = verify_module(&m);
    assert!(rep.is_ok(), "{rep:?}");

    let links = ModuleLinkTable::build(&m);
    let base_cg = CallGraph::build_with_links(&m, &links);
    let closed = ClosedDispatchIndex::build_default(&m, &links, &base_cg, &NoAliasOracle, None);

    for conflicted_call in [
        static_conf_dir,
        static_conf_ind,
        inst_conf_dir,
        inst_conf_ind,
        inst_rev_dir,
        inst_rev_ind,
        ph_conf_dir,
        ph_conf_ind,
    ] {
        assert!(
            !closed.is_call_closed(conflicted_call),
            "method+accessor conflict {conflicted_call:?} must NOT close to getter target A"
        );
        assert_eq!(closed.resolved_callees(conflicted_call), None);
    }

    for valid_getter_call in [valid_rw_call, valid_srw_call, ph_p_call] {
        assert!(
            closed.is_call_closed(valid_getter_call),
            "valid getter+setter pair or AccessorPlaceholder+DefineGetterSetterByValue {valid_getter_call:?} must close"
        );
        assert_eq!(
            closed.resolved_callees(valid_getter_call),
            Some([func_a].as_slice())
        );
    }
}

#[test]
fn field_provenance_fallback_checks_full_ancestor_chain_for_opaque_keys_lit_null_and_methods() {
    let mut m = mk_module();

    let mk_ret_this_ctor = |m: &mut erek_ir::Module, name: &str| -> FuncId {
        let (ctor, p) = add_static_func(m, name, 0);
        let b = entry_of(m, ctor);
        emit_void(m, b, Op::Return { value: Some(p[2]) });
        ctor
    };
    let mk_super_ctor = |m: &mut erek_ir::Module, name: &str| -> FuncId {
        let (ctor, p) = add_static_func(m, name, 0);
        let b = entry_of(m, ctor);
        let sup = emit(
            m,
            b,
            Op::Call {
                callee: p[0],
                this: None,
                args: vec![],
                kind: CallKind::Super,
            },
        );
        emit_void(m, b, Op::Return { value: Some(sup) });
        ctor
    };
    let mk_noop = |m: &mut erek_ir::Module, name: &str| -> FuncId {
        let (f, _) = add_static_func(m, name, 0);
        let b = entry_of(m, f);
        emit_void(m, b, Op::Return { value: None });
        f
    };

    let func_a = mk_noop(&mut m, "assigned_field_A");
    let func_b_null = mk_noop(&mut m, "base_litnull_B");
    let func_b_foo = mk_noop(&mut m, "base_foo_B");

    let base_opaque_ctor = mk_ret_this_ctor(&mut m, "BaseOpaque");
    let sub_opaque_ctor = mk_super_ctor(&mut m, "SubOpaque");

    let base_litnull_ctor = mk_ret_this_ctor(&mut m, "BaseNullKey");
    let sub_litnull_ctor = mk_super_ctor(&mut m, "SubNullKey");

    let base_foo_ctor = mk_ret_this_ctor(&mut m, "BaseFoo");
    let sub_foo_ctor = mk_super_ctor(&mut m, "SubFoo");

    let s_p = intern(&mut m, "p");
    let s_null = intern(&mut m, "null");
    let s_foo = intern(&mut m, "foo");
    let s_bar = intern(&mut m, "bar");

    let clean_base_ctor = mk_ret_this_ctor(&mut m, "CleanBase");
    let (clean_sub_ctor, cs_p) = add_static_func(&mut m, "CleanSub", 0);
    {
        let b = entry_of(&m, clean_sub_ctor);
        let sup = emit(
            &mut m,
            b,
            Op::Call {
                callee: cs_p[0],
                this: None,
                args: vec![],
                kind: CallKind::Super,
            },
        );
        let clo_a = closure_of(&mut m, b, func_a);
        emit_void(
            &mut m,
            b,
            Op::StoreProp {
                object: sup,
                name: s_bar,
                value: clo_a,
            },
        );
        emit_void(&mut m, b, Op::Return { value: Some(sup) });
    }

    let (main_fn, _) = add_static_func(&mut m, "func_main_0", 0);
    let mb = entry_of(&m, main_fn);

    let c_zero = m.consts.intern(Const::Int32(0));
    let c_one = m.consts.intern(Const::Int32(1));
    let c_f64_1_5 = m.consts.intern(Const::number(1.5));
    let c_lit_null = m.consts.intern(Const::Null);
    let c_foo_k = m.consts.intern(Const::String(s_foo));
    let c_b_null_m = m.consts.intern(Const::method_ref(func_b_null));
    let c_b_foo_m = m.consts.intern(Const::method_ref(func_b_foo));

    let empty_arr = m.consts.push_array(vec![c_zero]);

    // 1. `BaseOpaque` (`1.5: 0`) + `SubOpaque extends BaseOpaque`.
    let base_opaque_arr = m.consts.push_array(vec![c_f64_1_5, c_zero, c_one]);
    let base_opaque_cls = emit(
        &mut m,
        mb,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: base_opaque_ctor,
            heritage: None,
            members: base_opaque_arr,
            member_attrs: Vec::new(),
            count: 0,
        })),
    );
    let sub_opaque_cls = emit(
        &mut m,
        mb,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: sub_opaque_ctor,
            heritage: Some(base_opaque_cls),
            members: empty_arr,
            member_attrs: Vec::new(),
            count: 0,
        })),
    );

    // 2. `BaseNullKey` (`Null -> func_b_null`) + `SubNullKey extends BaseNullKey`.
    let base_litnull_arr = m.consts.push_array(vec![c_lit_null, c_b_null_m, c_one]);
    let base_litnull_cls = emit(
        &mut m,
        mb,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: base_litnull_ctor,
            heritage: None,
            members: base_litnull_arr,
            member_attrs: Vec::new(),
            count: 0,
        })),
    );
    let sub_litnull_cls = emit(
        &mut m,
        mb,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: sub_litnull_ctor,
            heritage: Some(base_litnull_cls),
            members: empty_arr,
            member_attrs: Vec::new(),
            count: 0,
        })),
    );

    // 3. `BaseFoo` (`"foo" -> func_b_foo`) + `SubFoo extends BaseFoo`.
    let base_foo_arr = m.consts.push_array(vec![c_foo_k, c_b_foo_m, c_one]);
    let base_foo_cls = emit(
        &mut m,
        mb,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: base_foo_ctor,
            heritage: None,
            members: base_foo_arr,
            member_attrs: Vec::new(),
            count: 0,
        })),
    );
    let sub_foo_cls = emit(
        &mut m,
        mb,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: sub_foo_ctor,
            heritage: Some(base_foo_cls),
            members: empty_arr,
            member_attrs: Vec::new(),
            count: 0,
        })),
    );

    // 4. Control: `CleanBase` + `CleanSub extends CleanBase` initializing `this.bar = func_a`.
    let clean_base_cls = emit(
        &mut m,
        mb,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: clean_base_ctor,
            heritage: None,
            members: empty_arr,
            member_attrs: Vec::new(),
            count: 0,
        })),
    );
    let clean_sub_cls = emit(
        &mut m,
        mb,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: clean_sub_ctor,
            heritage: Some(clean_base_cls),
            members: empty_arr,
            member_attrs: Vec::new(),
            count: 0,
        })),
    );

    let clo_a = closure_of(&mut m, mb, func_a);
    let emit_two_inst_write_and_calls = |m: &mut erek_ir::Module,
                                         b: erek_ir::BlockId,
                                         cls_v: erek_ir::ValueId,
                                         prop: erek_ir::Sym,
                                         rhs: erek_ir::ValueId|
     -> (InstId, InstId) {
        let x = emit(
            m,
            b,
            Op::Call {
                callee: cls_v,
                this: None,
                args: vec![],
                kind: CallKind::New,
            },
        );
        let y = emit(
            m,
            b,
            Op::Call {
                callee: cls_v,
                this: None,
                args: vec![],
                kind: CallKind::New,
            },
        );
        emit_void(
            m,
            b,
            Op::StoreProp {
                object: x,
                name: prop,
                value: rhs,
            },
        );
        let dir_cal = emit(
            m,
            b,
            Op::LoadProp {
                object: y,
                name: prop,
            },
        );
        let dir_call = emit_inst(
            m,
            b,
            Op::Call {
                callee: dir_cal,
                this: Some(y),
                args: vec![],
                kind: CallKind::Dynamic,
            },
        );
        let f = emit(
            m,
            b,
            Op::LoadProp {
                object: y,
                name: prop,
            },
        );
        let ind_call = emit_inst(
            m,
            b,
            Op::Call {
                callee: f,
                this: None,
                args: vec![],
                kind: CallKind::Dynamic,
            },
        );
        (dir_call, ind_call)
    };

    let (opaque_y_dir, opaque_y_ind) =
        emit_two_inst_write_and_calls(&mut m, mb, sub_opaque_cls, s_p, clo_a);
    let (litnull_y_dir, litnull_y_ind) =
        emit_two_inst_write_and_calls(&mut m, mb, sub_litnull_cls, s_null, clo_a);
    let (_foo_y_dir, foo_y_ind) =
        emit_two_inst_write_and_calls(&mut m, mb, sub_foo_cls, s_foo, clo_a);

    let clean_inst = emit(
        &mut m,
        mb,
        Op::Call {
            callee: clean_sub_cls,
            this: None,
            args: vec![],
            kind: CallKind::New,
        },
    );
    let clean_f = emit(
        &mut m,
        mb,
        Op::LoadProp {
            object: clean_inst,
            name: s_bar,
        },
    );
    let clean_ind_call = emit_inst(
        &mut m,
        mb,
        Op::Call {
            callee: clean_f,
            this: None,
            args: vec![],
            kind: CallKind::Dynamic,
        },
    );

    emit_void(&mut m, mb, Op::Return { value: None });

    let rep = verify_module(&m);
    assert!(rep.is_ok(), "{rep:?}");

    let links = ModuleLinkTable::build(&m);
    let base_cg = CallGraph::build_with_links(&m, &links);

    // `Const::Null` on `BaseNullKey` must resolve canonically to `"null"` in CHA!
    match &base_cg.edge_at(litnull_y_dir).unwrap().targets {
        CallTargets::Resolved(targets) => {
            assert!(
                targets.contains(&func_b_null),
                "CHA must resolve Null-keyed method to 'null': {targets:?}"
            );
        }
        other => panic!("expected CHA Resolved targets including func_b_null, got {other:?}"),
    }

    let closed = ClosedDispatchIndex::build_default(&m, &links, &base_cg, &NoAliasOracle, None);

    for unclosed in [
        opaque_y_dir,
        opaque_y_ind,
        litnull_y_dir,
        litnull_y_ind,
        foo_y_ind,
    ] {
        assert!(
            !closed.is_call_closed(unclosed),
            "inst_field_prov fallback {unclosed:?} must NOT bypass ancestor opaque/method/Null descriptors"
        );
        assert_eq!(closed.resolved_callees(unclosed), None);
    }

    // Control: clean ancestor chain with no competing descriptor still closes via `inst_field_prov`!
    assert!(closed.is_call_closed(clean_ind_call));
    assert_eq!(
        closed.resolved_callees(clean_ind_call),
        Some([func_a].as_slice())
    );
}

#[test]
fn reactive_later_data_or_method_member_clears_earlier_inline_accessor_except_accessor_placeholder()
{
    let mut m = mk_module();

    let mk_ctor = |m: &mut erek_ir::Module, name: &str| -> FuncId {
        let (ctor, p) = add_static_func(m, name, 0);
        let b = entry_of(m, ctor);
        emit_void(m, b, Op::Return { value: Some(p[2]) });
        ctor
    };
    let mk_noop = |m: &mut erek_ir::Module, name: &str| -> FuncId {
        let (f, _) = add_static_func(m, name, 0);
        let b = entry_of(m, f);
        emit_void(m, b, Op::Return { value: None });
        f
    };

    let overwritten_ctor = mk_ctor(&mut m, "OverwrittenAccessorCls");
    let placeholder_ctor = mk_ctor(&mut m, "PlaceholderAccessorCls");

    let g_stale = mk_noop(&mut m, "g_stale_p");
    let g_stale_m = mk_noop(&mut m, "g_stale_m");
    let m_override = mk_noop(&mut m, "m_override");
    let g_valid = mk_noop(&mut m, "g_valid_p");

    let s_p = intern(&mut m, "p");
    let s_m = intern(&mut m, "m");

    let (main_fn, _) = add_static_func(&mut m, "func_main_0", 0);
    let mb = entry_of(&m, main_fn);

    let c_p_k = m.consts.intern(Const::String(s_p));
    let c_m_k = m.consts.intern(Const::String(s_m));
    let c_42 = m.consts.intern(Const::Int32(42));
    let c_acc0 = m.consts.intern(Const::AccessorPlaceholder);
    let c_two = m.consts.intern(Const::Int32(2));
    let c_four = m.consts.intern(Const::Int32(4));

    let c_g_stale = m
        .consts
        .intern(Const::method_ref_with_kind(g_stale, LitMethodKind::Getter));
    let c_g_stale_m = m.consts.intern(Const::method_ref_with_kind(
        g_stale_m,
        LitMethodKind::Getter,
    ));
    let c_m_override = m.consts.intern(Const::method_ref(m_override));
    let c_g_valid = m
        .consts
        .intern(Const::method_ref_with_kind(g_valid, LitMethodKind::Getter));

    // 1. `[getter for p, Int32(42) for p, getter for m, method for m]`:
    //    both `"p"` and `"m"` overwrite the earlier getter in the same buffer!
    let overwritten_arr = m.consts.push_array(vec![
        c_p_k,
        c_g_stale,
        c_p_k,
        c_42,
        c_m_k,
        c_g_stale_m,
        c_m_k,
        c_m_override,
        c_four,
    ]);
    let overwritten_cls = emit(
        &mut m,
        mb,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: overwritten_ctor,
            heritage: None,
            members: overwritten_arr,
            member_attrs: Vec::new(),
            count: 0,
        })),
    );
    let overwritten_site = inst_of(&m, overwritten_cls);

    // 2. `[AccessorPlaceholder for p, getter for p]`: `AccessorPlaceholder` preserves the getter.
    let ph_arr = m
        .consts
        .push_array(vec![c_p_k, c_acc0, c_p_k, c_g_valid, c_two]);
    let ph_cls = emit(
        &mut m,
        mb,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: placeholder_ctor,
            heritage: None,
            members: ph_arr,
            member_attrs: Vec::new(),
            count: 0,
        })),
    );
    let ph_site = inst_of(&m, ph_cls);
    emit_void(&mut m, mb, Op::Return { value: None });

    let rep = verify_module(&m);
    assert!(rep.is_ok(), "{rep:?}");

    let reactive = ReactiveModelIndex::from_es_accessors(&m);
    assert!(
        reactive.accessors_of_class(overwritten_site).is_empty(),
        "overwritten inline getters must not remain in ReactiveModelIndex::accessors_of_class: {:?}",
        reactive.accessors_of_class(overwritten_site)
    );
    assert!(reactive.has_own_non_bridge_inst_member(overwritten_site, s_p));
    assert!(reactive.has_own_non_bridge_inst_member(overwritten_site, s_m));

    let ph_accs = reactive.accessors_of_class(ph_site);
    assert_eq!(ph_accs.len(), 1);
    assert!(!ph_accs[0].is_static);
    assert_eq!(ph_accs[0].prop, s_p);
    assert_eq!(ph_accs[0].getter, Some(g_valid));
    assert_eq!(ph_accs[0].setter, None);
}

#[test]
fn sdk_view_and_external_base_reject_two_instance_field_fallback() {
    use erek_analysis::callgraph::{
        ReactiveWrapperKind, WrapperCallSite, WrapperMethodOp, WrapperMethodSite,
    };
    use erek_analysis::control::CoroutineIndex;
    use erek_analysis::dataflow::lex_env::StaticLexEnvIndex;

    let mut m = mk_module();

    let mk_super_ctor = |m: &mut erek_ir::Module, name: &str| -> FuncId {
        let (ctor, p) = add_static_func(m, name, 0);
        let b = entry_of(m, ctor);
        let sup = emit(
            m,
            b,
            Op::Call {
                callee: p[0],
                this: None,
                args: vec![],
                kind: CallKind::Super,
            },
        );
        emit_void(m, b, Op::Return { value: Some(sup) });
        ctor
    };
    let mk_noop = |m: &mut erek_ir::Module, name: &str| -> FuncId {
        let (f, _) = add_static_func(m, name, 0);
        let b = entry_of(m, f);
        emit_void(m, b, Op::Return { value: None });
        f
    };

    let fn_a = mk_noop(&mut m, "fnA");
    let own_page_ping_fn = mk_noop(&mut m, "own_page_ping");
    let own_ext_ping_fn = mk_noop(&mut m, "own_ext_ping");

    let s_view_base = intern(&mut m, "SdkReactiveBase");
    let s_clean_ext = intern(&mut m, "CleanExternalSdk");
    let s_state_cell = intern(&mut m, "ReactiveStateCell");
    let s_declare_watch = intern(&mut m, "declareWatch");
    let s_cond_wrap = intern(&mut m, "__condWrap");
    let s_uncond_wrap = intern(&mut m, "__uncondWrap");
    let s_get = intern(&mut m, "get");
    let s_ext_hook = intern(&mut m, "extHook");
    let s_own_page_ping = intern(&mut m, "ownPagePing");
    let s_own_ext_ping = intern(&mut m, "ownExtPing");

    // `MyPage` constructor:
    // - calls `super()` unconditionally;
    // - constructs `w_uncond = new ReactiveStateCell(fnA)` and stores `this.__uncondWrap = w_uncond`
    //   unconditionally before `return`;
    // - constructs `w_cond = new ReactiveStateCell(fnA)` and `w_dw = new ReactiveStateCell(fnA)`
    //   but stores `this.declareWatch = w_dw` and `this.__condWrap = w_cond` ONLY inside `if (cond)`!
    let (my_page_ctor, mp_p) = add_static_func(&mut m, "MyPage", 1);
    let (w_uncond_iid, w_uncond_init, w_dw_iid, w_dw_init, w_cond_iid, w_cond_init) = {
        let b0 = entry_of(&m, my_page_ctor);
        let b_then = add_block(&mut m, my_page_ctor);
        let b_join = add_block(&mut m, my_page_ctor);
        let sup = emit(
            &mut m,
            b0,
            Op::Call {
                callee: mp_p[0],
                this: None,
                args: vec![],
                kind: CallKind::Super,
            },
        );
        let obs_ctor = emit(
            &mut m,
            b0,
            Op::TryGetGlobal {
                name: s_state_cell,
                default: None,
            },
        );
        let init_u = closure_of(&mut m, b0, fn_a);
        let w_u = emit(
            &mut m,
            b0,
            Op::Call {
                callee: obs_ctor,
                this: None,
                args: vec![init_u],
                kind: CallKind::New,
            },
        );
        let w_u_iid = inst_of(&m, w_u);
        emit_void(
            &mut m,
            b0,
            Op::StoreProp {
                object: sup,
                name: s_uncond_wrap,
                value: w_u,
            },
        );

        let init_dw = closure_of(&mut m, b0, fn_a);
        let w_dw = emit(
            &mut m,
            b0,
            Op::Call {
                callee: obs_ctor,
                this: None,
                args: vec![init_dw],
                kind: CallKind::New,
            },
        );
        let w_dw_iid = inst_of(&m, w_dw);

        let init_c = closure_of(&mut m, b0, fn_a);
        let w_c = emit(
            &mut m,
            b0,
            Op::Call {
                callee: obs_ctor,
                this: None,
                args: vec![init_c],
                kind: CallKind::New,
            },
        );
        let w_c_iid = inst_of(&m, w_c);

        emit_void(
            &mut m,
            b0,
            Op::CondBranch {
                cond: mp_p[3],
                true_dest: b_then,
                false_dest: b_join,
            },
        );
        link(&mut m, b0, b_then);
        link(&mut m, b0, b_join);

        emit_void(
            &mut m,
            b_then,
            Op::StoreProp {
                object: sup,
                name: s_declare_watch,
                value: w_dw,
            },
        );
        emit_void(
            &mut m,
            b_then,
            Op::StoreProp {
                object: sup,
                name: s_cond_wrap,
                value: w_c,
            },
        );
        emit_void(&mut m, b_then, Op::Branch { dest: b_join });
        link(&mut m, b_then, b_join);

        emit_void(&mut m, b_join, Op::Return { value: Some(sup) });
        (w_u_iid, init_u, w_dw_iid, init_dw, w_c_iid, init_c)
    };
    let sub_ext_ctor = mk_super_ctor(&mut m, "SubExt");

    let (main_fn, main_p) = add_static_func(&mut m, "func_main_0", 1);
    let mb = entry_of(&m, main_fn);

    let c_one = m.consts.intern(Const::Int32(1));
    let c_page_ping_k = m.consts.intern(Const::String(s_own_page_ping));
    let c_page_ping_m = m.consts.intern(Const::method_ref(own_page_ping_fn));
    let c_ext_ping_k = m.consts.intern(Const::String(s_own_ext_ping));
    let c_ext_ping_m = m.consts.intern(Const::method_ref(own_ext_ping_fn));

    // 1. `MyPage extends SdkReactiveBase` (`KnownSdkBase(ReactiveView)`).
    let view_base = emit(
        &mut m,
        mb,
        Op::TryGetGlobal {
            name: s_view_base,
            default: None,
        },
    );
    let my_page_arr = m
        .consts
        .push_array(vec![c_page_ping_k, c_page_ping_m, c_one]);
    let my_page_cls = emit(
        &mut m,
        mb,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: my_page_ctor,
            heritage: Some(view_base),
            members: my_page_arr,
            member_attrs: Vec::new(),
            count: 0,
        })),
    );
    let my_page_site = inst_of(&m, my_page_cls);

    // 2. `SubExt extends CleanExternalSdk` (`ExternalBase`).
    let ext_base = emit(
        &mut m,
        mb,
        Op::TryGetGlobal {
            name: s_clean_ext,
            default: None,
        },
    );
    let sub_ext_arr = m.consts.push_array(vec![c_ext_ping_k, c_ext_ping_m, c_one]);
    let sub_ext_cls = emit(
        &mut m,
        mb,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: sub_ext_ctor,
            heritage: Some(ext_base),
            members: sub_ext_arr,
            member_attrs: Vec::new(),
            count: 0,
        })),
    );

    let clo_a = closure_of(&mut m, mb, fn_a);

    // Two `MyPage` instances `px`, `py`:
    let px = emit(
        &mut m,
        mb,
        Op::Call {
            callee: my_page_cls,
            this: None,
            args: vec![main_p[3]],
            kind: CallKind::New,
        },
    );
    let py = emit(
        &mut m,
        mb,
        Op::Call {
            callee: my_page_cls,
            this: None,
            args: vec![main_p[3]],
            kind: CallKind::New,
        },
    );
    emit_void(
        &mut m,
        mb,
        Op::StoreProp {
            object: px,
            name: s_declare_watch,
            value: clo_a,
        },
    );
    let py_dw = emit(
        &mut m,
        mb,
        Op::LoadProp {
            object: py,
            name: s_declare_watch,
        },
    );
    let py_dw_ind_call = emit_inst(
        &mut m,
        mb,
        Op::Call {
            callee: py_dw,
            this: None,
            args: vec![],
            kind: CallKind::Dynamic,
        },
    );

    let emit_wrapper_get_and_call = |m: &mut erek_ir::Module,
                                     b: erek_ir::BlockId,
                                     recv: erek_ir::ValueId,
                                     slot_sym: erek_ir::Sym|
     -> (erek_ir::ValueId, InstId, InstId, InstId) {
        let w = emit(
            m,
            b,
            Op::LoadProp {
                object: recv,
                name: slot_sym,
            },
        );
        let get_cal = emit(
            m,
            b,
            Op::LoadProp {
                object: w,
                name: s_get,
            },
        );
        let get_load_iid = inst_of(m, get_cal);
        let f = emit(
            m,
            b,
            Op::Call {
                callee: get_cal,
                this: Some(w),
                args: vec![],
                kind: CallKind::Dynamic,
            },
        );
        let get_call_iid = inst_of(m, f);
        let f_call_iid = emit_inst(
            m,
            b,
            Op::Call {
                callee: f,
                this: None,
                args: vec![],
                kind: CallKind::Dynamic,
            },
        );
        (w, get_load_iid, get_call_iid, f_call_iid)
    };

    let (py_w_uncond, uncond_get_load, uncond_get_call, py_uncond_wrap_call) =
        emit_wrapper_get_and_call(&mut m, mb, py, s_uncond_wrap);
    let (py_w_dw, dw_get_load, dw_get_call, py_dw_wrap_call) =
        emit_wrapper_get_and_call(&mut m, mb, py, s_declare_watch);
    let (py_w_cond, cond_get_load, cond_get_call, py_cond_wrap_call) =
        emit_wrapper_get_and_call(&mut m, mb, py, s_cond_wrap);

    let py_own_cal = emit(
        &mut m,
        mb,
        Op::LoadProp {
            object: py,
            name: s_own_page_ping,
        },
    );
    let py_own_call = emit_inst(
        &mut m,
        mb,
        Op::Call {
            callee: py_own_cal,
            this: Some(py),
            args: vec![],
            kind: CallKind::Dynamic,
        },
    );

    // Two `SubExt` instances `ex`, `ey`: `ex.extHook = fnA; let f = ey.extHook; f()`.
    let ex = emit(
        &mut m,
        mb,
        Op::Call {
            callee: sub_ext_cls,
            this: None,
            args: vec![],
            kind: CallKind::New,
        },
    );
    let ey = emit(
        &mut m,
        mb,
        Op::Call {
            callee: sub_ext_cls,
            this: None,
            args: vec![],
            kind: CallKind::New,
        },
    );
    emit_void(
        &mut m,
        mb,
        Op::StoreProp {
            object: ex,
            name: s_ext_hook,
            value: clo_a,
        },
    );
    let ey_hook = emit(
        &mut m,
        mb,
        Op::LoadProp {
            object: ey,
            name: s_ext_hook,
        },
    );
    let ey_hook_ind_call = emit_inst(
        &mut m,
        mb,
        Op::Call {
            callee: ey_hook,
            this: None,
            args: vec![],
            kind: CallKind::Dynamic,
        },
    );
    let ey_own_cal = emit(
        &mut m,
        mb,
        Op::LoadProp {
            object: ey,
            name: s_own_ext_ping,
        },
    );
    let ey_own_call = emit_inst(
        &mut m,
        mb,
        Op::Call {
            callee: ey_own_cal,
            this: Some(ey),
            args: vec![],
            kind: CallKind::Dynamic,
        },
    );

    emit_void(&mut m, mb, Op::Return { value: None });

    let rep = verify_module(&m);
    assert!(rep.is_ok(), "{rep:?}");

    let links = ModuleLinkTable::build(&m);
    let lex_env = StaticLexEnvIndex::build(&m, &links);
    let coroutines = CoroutineIndex::build(&m);
    let mut reactive =
        ReactiveModelIndex::from_es_accessors_with_links_and_lex_env(&m, &links, &lex_env);
    reactive.reactive_view_classes.insert(my_page_site);
    reactive.view_related_funcs.insert(my_page_ctor);
    reactive.view_related_funcs.insert(own_page_ping_fn);
    reactive.bookkeeping_syms.insert(s_declare_watch);
    reactive
        .reactive_view_setter_free_props
        .insert(s_uncond_wrap);
    for (w_iid, init_v) in [
        (w_uncond_iid, w_uncond_init),
        (w_dw_iid, w_dw_init),
        (w_cond_iid, w_cond_init),
    ] {
        reactive.wrapper_calls.insert(
            w_iid,
            WrapperCallSite {
                func: my_page_ctor,
                kind: ReactiveWrapperKind::ObservedLocal,
                init_arg: Some(init_v),
                channel_domain: None,
                channel_key_val: None,
                channel_key: None,
                channel_two_way: false,
            },
        );
    }
    for (recv_w, load_iid, call_iid) in [
        (py_w_uncond, uncond_get_load, uncond_get_call),
        (py_w_dw, dw_get_load, dw_get_call),
        (py_w_cond, cond_get_load, cond_get_call),
    ] {
        reactive.wrapper_method_calls.insert(
            call_iid,
            WrapperMethodSite {
                func: main_fn,
                load_inst: load_iid,
                recv: recv_w,
                op: WrapperMethodOp::Get,
            },
        );
    }
    reactive.rebuild_derived_tables();
    assert!(reactive.is_direct_sdk_view_class(my_page_site));

    let base_cg = CallGraph::build_with_reactive(&m, &links, &reactive);
    let closed = ClosedDispatchIndex::build_with_reactive(
        &m,
        &links,
        &lex_env,
        &coroutines,
        &reactive,
        &base_cg,
        &NoAliasOracle,
        None,
        false,
    );

    // Positive controls proving both classes are genuinely `class_inst_sealed == true`,
    // and an unconditionally initialized own wrapper slot (`this.__uncondWrap = w`) still closes:
    assert!(closed.is_call_closed(py_own_call));
    assert_eq!(
        closed.resolved_callees(py_own_call),
        Some([own_page_ping_fn].as_slice())
    );
    assert!(closed.is_call_closed(py_uncond_wrap_call));
    assert_eq!(
        closed.resolved_callees(py_uncond_wrap_call),
        Some([fn_a].as_slice())
    );
    assert!(closed.is_call_closed(ey_own_call));
    assert_eq!(
        closed.resolved_callees(ey_own_call),
        Some([own_ext_ping_fn].as_slice())
    );

    // Indirect field reads & conditionally written `ReactiveWrapper` slots on `y` MUST NOT close to `fnA`!
    for open_call in [
        py_dw_ind_call,
        py_dw_wrap_call,
        py_cond_wrap_call,
        ey_hook_ind_call,
    ] {
        assert!(
            !closed.is_call_closed(open_call),
            "KnownSdkBase/ExternalBase non-guaranteed own field fallback {open_call:?} must not close to fnA"
        );
        assert_eq!(closed.resolved_callees(open_call), None);
    }
}

#[test]
fn static_field_and_class_inst_subtree_field_fallbacks_check_hierarchy_competitors() {
    let mut m = mk_module();

    let mk_ret_this_ctor = |m: &mut erek_ir::Module, name: &str| -> FuncId {
        let (ctor, p) = add_static_func(m, name, 0);
        let b = entry_of(m, ctor);
        emit_void(m, b, Op::Return { value: Some(p[2]) });
        ctor
    };
    let mk_super_ctor = |m: &mut erek_ir::Module, name: &str| -> FuncId {
        let (ctor, p) = add_static_func(m, name, 0);
        let b = entry_of(m, ctor);
        let sup = emit(
            m,
            b,
            Op::Call {
                callee: p[0],
                this: None,
                args: vec![],
                kind: CallKind::Super,
            },
        );
        emit_void(m, b, Op::Return { value: Some(sup) });
        ctor
    };
    let mk_noop = |m: &mut erek_ir::Module, name: &str| -> FuncId {
        let (f, _) = add_static_func(m, name, 0);
        let b = entry_of(m, f);
        emit_void(m, b, Op::Return { value: None });
        f
    };

    let fn_a = mk_noop(&mut m, "fnA");
    let fn_b = mk_noop(&mut m, "fnB");

    let s_static_hook = intern(&mut m, "staticHook");
    let s_static_p = intern(&mut m, "staticP");
    let s_clean_static = intern(&mut m, "cleanStatic");
    let s_p = intern(&mut m, "p");
    let s_q = intern(&mut m, "q");
    let s_invoke_p = intern(&mut m, "invokeP");
    let s_invoke_q = intern(&mut m, "invokeQ");

    // ── Part A: Static field fallback (`can_fallback_to_static_field`) ──
    let base_sm_ctor = mk_ret_this_ctor(&mut m, "BaseStaticMethod");
    let sub_sm_ctor = mk_super_ctor(&mut m, "SubStaticMethod");

    let base_so_ctor = mk_ret_this_ctor(&mut m, "BaseStaticOpaque");
    let sub_so_ctor = mk_super_ctor(&mut m, "SubStaticOpaque");

    let clean_sb_ctor = mk_ret_this_ctor(&mut m, "CleanStaticBase");
    let clean_ss_ctor = mk_super_ctor(&mut m, "CleanStaticSub");

    // ── Part B: Subclass subtree (`ClassInstSubtree`) field fallback ──
    // 1) `PolyBaseOpaque` (`invokeP()` reads `let f = this.p; f()` on `ClassInstSubtree`)
    //    with `PolySubOpaque extends PolyBaseOpaque` carrying instance opaque key `1.5`.
    let poly_base_op_ctor = mk_ret_this_ctor(&mut m, "PolyBaseOpaque");
    let poly_sub_op_ctor = mk_super_ctor(&mut m, "PolySubOpaque");
    let (invoke_p_fn, inv_p_params) = add_static_func(&mut m, "invokeP", 0);
    let subtree_opaque_this_call = {
        let b = entry_of(&m, invoke_p_fn);
        let f = emit(
            &mut m,
            b,
            Op::LoadProp {
                object: inv_p_params[2],
                name: s_p,
            },
        );
        let call_iid = emit_inst(
            &mut m,
            b,
            Op::Call {
                callee: f,
                this: None,
                args: vec![],
                kind: CallKind::Dynamic,
            },
        );
        emit_void(&mut m, b, Op::Return { value: None });
        call_iid
    };
    // Also a polymorphic helper function `callParamP(param)` called with `new PolyBaseOpaque()`
    // and `new PolySubOpaque()`.
    let (poly_param_fn, poly_param_p) = add_static_func(&mut m, "callParamP", 1);
    let poly_param_opaque_call = {
        let b = entry_of(&m, poly_param_fn);
        let f = emit(
            &mut m,
            b,
            Op::LoadProp {
                object: poly_param_p[3],
                name: s_p,
            },
        );
        let call_iid = emit_inst(
            &mut m,
            b,
            Op::Call {
                callee: f,
                this: None,
                args: vec![],
                kind: CallKind::Dynamic,
            },
        );
        emit_void(&mut m, b, Op::Return { value: None });
        call_iid
    };

    // 2) `PolyBaseMethod` (`invokeQ()` reads `let f = this.q; f()` on `ClassInstSubtree`)
    //    with `PolySubMethod extends PolyBaseMethod` defining competing instance method `q()`.
    let poly_base_m_ctor = mk_ret_this_ctor(&mut m, "PolyBaseMethod");
    let poly_sub_m_ctor = mk_super_ctor(&mut m, "PolySubMethod");
    let (invoke_q_fn, inv_q_params) = add_static_func(&mut m, "invokeQ", 0);
    let subtree_method_this_call = {
        let b = entry_of(&m, invoke_q_fn);
        let f = emit(
            &mut m,
            b,
            Op::LoadProp {
                object: inv_q_params[2],
                name: s_q,
            },
        );
        let call_iid = emit_inst(
            &mut m,
            b,
            Op::Call {
                callee: f,
                this: None,
                args: vec![],
                kind: CallKind::Dynamic,
            },
        );
        emit_void(&mut m, b, Op::Return { value: None });
        call_iid
    };

    let (init_statics_fn, _) = add_static_func(&mut m, "initStatics", 0);
    {
        let b = entry_of(&m, init_statics_fn);
        let lex_sm = emit(
            &mut m,
            b,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                kind: LexEnvKind::Plain,
            },
        );
        let lex_so = emit(
            &mut m,
            b,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 1,
                kind: LexEnvKind::Plain,
            },
        );
        let lex_cs = emit(
            &mut m,
            b,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 2,
                kind: LexEnvKind::Plain,
            },
        );
        let clo_a_init = closure_of(&mut m, b, fn_a);
        emit_void(
            &mut m,
            b,
            Op::StoreProp {
                object: lex_sm,
                name: s_static_hook,
                value: clo_a_init,
            },
        );
        emit_void(
            &mut m,
            b,
            Op::StoreProp {
                object: lex_so,
                name: s_static_p,
                value: clo_a_init,
            },
        );
        emit_void(
            &mut m,
            b,
            Op::StoreProp {
                object: lex_cs,
                name: s_clean_static,
                value: clo_a_init,
            },
        );
        emit_void(&mut m, b, Op::Return { value: None });
    }

    let (main_fn, _) = add_static_func(&mut m, "func_main_0", 0);
    let mb = entry_of(&m, main_fn);
    let _ = emit(
        &mut m,
        mb,
        Op::NewLexEnv {
            parent: EnvBase::Current,
            num_vars: 3,
            kind: LexEnvKind::Plain,
        },
    );

    let c_zero = m.consts.intern(Const::Int32(0));
    let c_one = m.consts.intern(Const::Int32(1));
    let c_f64_1_5 = m.consts.intern(Const::number(1.5));
    let c_static_hook_k = m.consts.intern(Const::String(s_static_hook));
    let c_invoke_p_k = m.consts.intern(Const::String(s_invoke_p));
    let c_invoke_q_k = m.consts.intern(Const::String(s_invoke_q));
    let c_q_k = m.consts.intern(Const::String(s_q));
    let c_b_m = m.consts.intern(Const::method_ref(fn_b));
    let c_invoke_p_m = m.consts.intern(Const::method_ref(invoke_p_fn));
    let c_invoke_q_m = m.consts.intern(Const::method_ref(invoke_q_fn));

    let empty_arr = m.consts.push_array(vec![c_zero]);

    // Static method ancestor (`nonStaticNum = 0` -> static `staticHook`).
    let base_sm_arr = m.consts.push_array(vec![c_static_hook_k, c_b_m, c_zero]);
    let base_sm_cls = emit(
        &mut m,
        mb,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: base_sm_ctor,
            heritage: None,
            members: base_sm_arr,
            member_attrs: Vec::new(),
            count: 0,
        })),
    );
    let sub_sm_cls = emit(
        &mut m,
        mb,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: sub_sm_ctor,
            heritage: Some(base_sm_cls),
            members: empty_arr,
            member_attrs: Vec::new(),
            count: 0,
        })),
    );

    // Static opaque ancestor (`nonStaticNum = 0` -> static `1.5: 0`).
    let base_so_arr = m.consts.push_array(vec![c_f64_1_5, c_zero, c_zero]);
    let base_so_cls = emit(
        &mut m,
        mb,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: base_so_ctor,
            heritage: None,
            members: base_so_arr,
            member_attrs: Vec::new(),
            count: 0,
        })),
    );
    let sub_so_cls = emit(
        &mut m,
        mb,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: sub_so_ctor,
            heritage: Some(base_so_cls),
            members: empty_arr,
            member_attrs: Vec::new(),
            count: 0,
        })),
    );

    // Clean static hierarchy control.
    let clean_sb_cls = emit(
        &mut m,
        mb,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: clean_sb_ctor,
            heritage: None,
            members: empty_arr,
            member_attrs: Vec::new(),
            count: 0,
        })),
    );
    let clean_ss_cls = emit(
        &mut m,
        mb,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: clean_ss_ctor,
            heritage: Some(clean_sb_cls),
            members: empty_arr,
            member_attrs: Vec::new(),
            count: 0,
        })),
    );

    let clo_a = closure_of(&mut m, mb, fn_a);
    for (slot, cls_val) in [(0, sub_sm_cls), (1, sub_so_cls), (2, clean_ss_cls)] {
        emit_void(
            &mut m,
            mb,
            Op::PutLexVar {
                env: EnvBase::Current,
                level: 0,
                slot,
                value: cls_val,
                kind: LexEnvKind::Plain,
            },
        );
    }
    let init_statics_clo = closure_of(&mut m, mb, init_statics_fn);
    let _ = emit(
        &mut m,
        mb,
        Op::Call {
            callee: init_statics_clo,
            this: None,
            args: vec![],
            kind: CallKind::Direct,
        },
    );

    let sm_loaded = emit(
        &mut m,
        mb,
        Op::LoadProp {
            object: sub_sm_cls,
            name: s_static_hook,
        },
    );
    let static_method_anc_call = emit_inst(
        &mut m,
        mb,
        Op::Call {
            callee: sm_loaded,
            this: None,
            args: vec![],
            kind: CallKind::Dynamic,
        },
    );

    let so_loaded = emit(
        &mut m,
        mb,
        Op::LoadProp {
            object: sub_so_cls,
            name: s_static_p,
        },
    );
    let static_opaque_anc_call = emit_inst(
        &mut m,
        mb,
        Op::Call {
            callee: so_loaded,
            this: None,
            args: vec![],
            kind: CallKind::Dynamic,
        },
    );

    let cs_loaded = emit(
        &mut m,
        mb,
        Op::LoadProp {
            object: clean_ss_cls,
            name: s_clean_static,
        },
    );
    let clean_static_call = emit_inst(
        &mut m,
        mb,
        Op::Call {
            callee: cs_loaded,
            this: None,
            args: vec![],
            kind: CallKind::Dynamic,
        },
    );

    // Subtree (`ClassInstSubtree`) setups:
    let poly_base_op_arr = m.consts.push_array(vec![c_invoke_p_k, c_invoke_p_m, c_one]);
    let poly_base_op_cls = emit(
        &mut m,
        mb,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: poly_base_op_ctor,
            heritage: None,
            members: poly_base_op_arr,
            member_attrs: Vec::new(),
            count: 0,
        })),
    );
    let poly_sub_op_arr = m.consts.push_array(vec![c_f64_1_5, c_zero, c_one]);
    let poly_sub_op_cls = emit(
        &mut m,
        mb,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: poly_sub_op_ctor,
            heritage: Some(poly_base_op_cls),
            members: poly_sub_op_arr,
            member_attrs: Vec::new(),
            count: 0,
        })),
    );

    let pb_inst = emit(
        &mut m,
        mb,
        Op::Call {
            callee: poly_base_op_cls,
            this: None,
            args: vec![],
            kind: CallKind::New,
        },
    );
    let ps_inst = emit(
        &mut m,
        mb,
        Op::Call {
            callee: poly_sub_op_cls,
            this: None,
            args: vec![],
            kind: CallKind::New,
        },
    );
    emit_void(
        &mut m,
        mb,
        Op::StoreProp {
            object: pb_inst,
            name: s_p,
            value: clo_a,
        },
    );
    let inv_p_cal = emit(
        &mut m,
        mb,
        Op::LoadProp {
            object: pb_inst,
            name: s_invoke_p,
        },
    );
    let _ = emit(
        &mut m,
        mb,
        Op::Call {
            callee: inv_p_cal,
            this: Some(pb_inst),
            args: vec![],
            kind: CallKind::Dynamic,
        },
    );
    let poly_helper_clo = closure_of(&mut m, mb, poly_param_fn);
    let _ = emit(
        &mut m,
        mb,
        Op::Call {
            callee: poly_helper_clo,
            this: None,
            args: vec![pb_inst],
            kind: CallKind::Direct,
        },
    );
    let _ = emit(
        &mut m,
        mb,
        Op::Call {
            callee: poly_helper_clo,
            this: None,
            args: vec![ps_inst],
            kind: CallKind::Direct,
        },
    );

    let poly_base_m_arr = m.consts.push_array(vec![c_invoke_q_k, c_invoke_q_m, c_one]);
    let poly_base_m_cls = emit(
        &mut m,
        mb,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: poly_base_m_ctor,
            heritage: None,
            members: poly_base_m_arr,
            member_attrs: Vec::new(),
            count: 0,
        })),
    );
    let poly_sub_m_arr = m.consts.push_array(vec![c_q_k, c_b_m, c_one]);
    let poly_sub_m_cls = emit(
        &mut m,
        mb,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: poly_sub_m_ctor,
            heritage: Some(poly_base_m_cls),
            members: poly_sub_m_arr,
            member_attrs: Vec::new(),
            count: 0,
        })),
    );
    let pbm_inst = emit(
        &mut m,
        mb,
        Op::Call {
            callee: poly_base_m_cls,
            this: None,
            args: vec![],
            kind: CallKind::New,
        },
    );
    let _psm_inst = emit(
        &mut m,
        mb,
        Op::Call {
            callee: poly_sub_m_cls,
            this: None,
            args: vec![],
            kind: CallKind::New,
        },
    );
    emit_void(
        &mut m,
        mb,
        Op::StoreProp {
            object: pbm_inst,
            name: s_q,
            value: clo_a,
        },
    );
    let inv_q_cal = emit(
        &mut m,
        mb,
        Op::LoadProp {
            object: pbm_inst,
            name: s_invoke_q,
        },
    );
    let _ = emit(
        &mut m,
        mb,
        Op::Call {
            callee: inv_q_cal,
            this: Some(pbm_inst),
            args: vec![],
            kind: CallKind::Dynamic,
        },
    );

    emit_void(&mut m, mb, Op::Return { value: None });

    let rep = verify_module(&m);
    assert!(rep.is_ok(), "{rep:?}");

    let links = ModuleLinkTable::build(&m);
    let base_cg = CallGraph::build_with_links(&m, &links);
    let closed = ClosedDispatchIndex::build_default(&m, &links, &base_cg, &NoAliasOracle, None);

    // Clean static field closes:
    assert!(closed.is_call_closed(clean_static_call));
    assert_eq!(
        closed.resolved_callees(clean_static_call),
        Some([fn_a].as_slice())
    );

    // Static field fallback with ancestor static method or ancestor static opaque key MUST stay open,
    // and `ClassInstSubtree` / polymorphic `(Base | Sub)` field fallbacks with subclass opaque key or
    // competing subclass method MUST stay open!
    for (label, unclosed) in [
        ("static_method_anc_call", static_method_anc_call),
        ("static_opaque_anc_call", static_opaque_anc_call),
        ("subtree_opaque_this_call", subtree_opaque_this_call),
        ("poly_param_opaque_call", poly_param_opaque_call),
        ("subtree_method_this_call", subtree_method_this_call),
    ] {
        assert!(
            !closed.is_call_closed(unclosed),
            "hierarchy-conflicted static/subtree field fallback {label} ({unclosed:?}) must NOT close to fnA"
        );
        assert_eq!(closed.resolved_callees(unclosed), None);
    }
}

#[test]
fn reactive_opaque_vs_uninterned_scalar_and_getter_before_accessor_placeholder() {
    let mut m = mk_module();

    let mk_ctor = |m: &mut erek_ir::Module, name: &str| -> FuncId {
        let (ctor, p) = add_static_func(m, name, 0);
        let b = entry_of(m, ctor);
        emit_void(m, b, Op::Return { value: Some(p[2]) });
        ctor
    };
    let mk_super_ctor = |m: &mut erek_ir::Module, name: &str| -> FuncId {
        let (ctor, p) = add_static_func(m, name, 0);
        let b = entry_of(m, ctor);
        let sup = emit(
            m,
            b,
            Op::Call {
                callee: p[0],
                this: None,
                args: vec![],
                kind: CallKind::Super,
            },
        );
        emit_void(m, b, Op::Return { value: Some(sup) });
        ctor
    };
    let mk_noop = |m: &mut erek_ir::Module, name: &str| -> FuncId {
        let (f, _) = add_static_func(m, name, 0);
        let b = entry_of(m, f);
        emit_void(m, b, Op::Return { value: None });
        f
    };

    let fn_a = mk_noop(&mut m, "fnA");
    let g_1_5 = mk_noop(&mut m, "get_1_5");
    let g_kept = mk_noop(&mut m, "get_kept");
    let g_dyn_proto = mk_noop(&mut m, "get_dyn_proto");
    let bridge_getter = mk_noop(&mut m, "bridge_getter");
    let (g_before_acc, _) = add_static_func(&mut m, "get_before_acc0", 0);
    {
        let b = entry_of(&m, g_before_acc);
        let clo = closure_of(&mut m, b, fn_a);
        emit_void(&mut m, b, Op::Return { value: Some(clo) });
    }

    let opaque_vs_scalar_ctor = mk_ctor(&mut m, "OpaqueVsUninternedScalarCls");
    let getter_before_acc_ctor = mk_ctor(&mut m, "GetterBeforeAccessorCls");
    let dyn_proto_ctor = mk_ctor(&mut m, "DynProtoStoreElemCls");
    let parent_bridge_ctor = mk_ctor(&mut m, "ParentBridgeCls");
    let sub_opaque_bridge_ctor = mk_super_ctor(&mut m, "SubOpaqueBridgeCls");

    // Intern `"1.5"` explicitly so a naive string match would miss `Const::number(1.5)` -> `Opaque`,
    // while `"98765"` is NEVER interned (`ConstPropKey::UninternedScalar`).
    let s_1_5 = intern(&mut m, "1.5");
    let s_kept = intern(&mut m, "kept");
    let s_ga = intern(&mut m, "ga");
    let s_proto = intern(&mut m, "prototype");
    let s_title = intern(&mut m, "title");
    let s_backing_title = intern(&mut m, "__title");
    assert_eq!(m.sym.lookup("98765"), None);

    let (main_fn, main_p) = add_static_func(&mut m, "func_main_0", 1);
    let mb = entry_of(&m, main_fn);

    let c_1_5_str = m.consts.intern(Const::String(s_1_5));
    let c_1_5_num = m.consts.intern(Const::number(1.5));
    let c_kept_str = m.consts.intern(Const::String(s_kept));
    let c_uninterned_98765 = m.consts.intern(Const::Int32(98765));
    let c_ga_str = m.consts.intern(Const::String(s_ga));
    let c_acc0 = m.consts.intern(Const::AccessorPlaceholder);
    let c_zero = m.consts.intern(Const::Int32(0));
    let c_one = m.consts.intern(Const::Int32(1));
    let c_two = m.consts.intern(Const::Int32(2));
    let c_four = m.consts.intern(Const::Int32(4));
    let c_seven = m.consts.intern(Const::Int32(7));

    let c_g_1_5 = m
        .consts
        .intern(Const::method_ref_with_kind(g_1_5, LitMethodKind::Getter));
    let c_g_kept = m
        .consts
        .intern(Const::method_ref_with_kind(g_kept, LitMethodKind::Getter));
    let c_g_dyn_proto = m.consts.intern(Const::method_ref_with_kind(
        g_dyn_proto,
        LitMethodKind::Getter,
    ));
    let c_g_before_acc = m.consts.intern(Const::method_ref_with_kind(
        g_before_acc,
        LitMethodKind::Getter,
    ));

    // 1. `[String("1.5") -> Getter, Number(1.5) -> Int32(7),
    //     String("kept") -> Getter, Int32(98765) -> Int32(7)]`:
    //    `Number(1.5)` (`Opaque`) MUST invalidate the earlier `"1.5"` getter, while
    //    `Int32(98765)` (`UninternedScalar`) MUST NOT invalidate the earlier `"kept"` getter!
    let ovs_arr = m.consts.push_array(vec![
        c_1_5_str,
        c_g_1_5,
        c_1_5_num,
        c_seven,
        c_kept_str,
        c_g_kept,
        c_uninterned_98765,
        c_seven,
        c_four,
    ]);
    let ovs_cls = emit(
        &mut m,
        mb,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: opaque_vs_scalar_ctor,
            heritage: None,
            members: ovs_arr,
            member_attrs: Vec::new(),
            count: 0,
        })),
    );
    let ovs_site = inst_of(&m, ovs_cls);

    // 2. `[String("ga") -> Getter(g_before_acc), String("ga") -> AccessorPlaceholder]`:
    //    trailing `AccessorPlaceholder` MUST NOT clobber the earlier `Getter`!
    let ga_arr = m
        .consts
        .push_array(vec![c_ga_str, c_g_before_acc, c_ga_str, c_acc0, c_two]);
    let ga_cls = emit(
        &mut m,
        mb,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: getter_before_acc_ctor,
            heritage: None,
            members: ga_arr,
            member_attrs: Vec::new(),
            count: 0,
        })),
    );
    let ga_site = inst_of(&m, ga_cls);
    let ga_inst = emit(
        &mut m,
        mb,
        Op::Call {
            callee: ga_cls,
            this: None,
            args: vec![],
            kind: CallKind::New,
        },
    );
    let ga_loaded = emit(
        &mut m,
        mb,
        Op::LoadProp {
            object: ga_inst,
            name: s_ga,
        },
    );
    let ga_call = emit_inst(
        &mut m,
        mb,
        Op::Call {
            callee: ga_loaded,
            this: None,
            args: vec![],
            kind: CallKind::Dynamic,
        },
    );

    // 3. `DynProtoStoreElemCls` (`["kept" -> Getter]` followed by `C.prototype[dyn_key] = 7`).
    let dyn_proto_arr = m.consts.push_array(vec![c_kept_str, c_g_dyn_proto, c_one]);
    let dyn_proto_cls = emit(
        &mut m,
        mb,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: dyn_proto_ctor,
            heritage: None,
            members: dyn_proto_arr,
            member_attrs: Vec::new(),
            count: 0,
        })),
    );
    let dyn_proto_site = inst_of(&m, dyn_proto_cls);
    let dyn_proto_obj = emit(
        &mut m,
        mb,
        Op::LoadProp {
            object: dyn_proto_cls,
            name: s_proto,
        },
    );
    let seven_val = emit(&mut m, mb, Op::LoadConst(c_seven));
    emit_void(
        &mut m,
        mb,
        Op::StorePropDyn {
            object: dyn_proto_obj,
            key: main_p[3],
            value: seven_val,
        },
    );

    // 3b. `DynProtoDefGsCls` (`["kept" -> Getter]` followed by dynamic-key `DefineGetterSetterByValue`).
    let dyn_defgs_ctor = mk_ctor(&mut m, "DynProtoDefGsCls");
    let dyn_defgs_cls = emit(
        &mut m,
        mb,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: dyn_defgs_ctor,
            heritage: None,
            members: dyn_proto_arr,
            member_attrs: Vec::new(),
            count: 0,
        })),
    );
    let dyn_defgs_site = inst_of(&m, dyn_defgs_cls);
    let dyn_defgs_proto = emit(
        &mut m,
        mb,
        Op::LoadProp {
            object: dyn_defgs_cls,
            name: s_proto,
        },
    );
    let c_undef = m.consts.intern(Const::Undefined);
    let undef_val = emit(&mut m, mb, Op::LoadConst(c_undef));
    let _ = emit(
        &mut m,
        mb,
        Op::DefineGetterSetterByValue {
            obj: dyn_defgs_proto,
            key: main_p[3],
            getter: undef_val,
            setter: undef_val,
            set_name: undef_val,
        },
    );

    // 4. `SubOpaqueBridgeCls extends ParentBridgeCls` with `[Number(1.5) -> Int32(7)]`
    //    blocking inherited reactive bridge via `opaque_inst_member_classes`.
    let empty_arr = m.consts.push_array(vec![c_zero]);
    let parent_bridge_cls = emit(
        &mut m,
        mb,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: parent_bridge_ctor,
            heritage: None,
            members: empty_arr,
            member_attrs: Vec::new(),
            count: 0,
        })),
    );
    let parent_bridge_site = inst_of(&m, parent_bridge_cls);
    let sub_op_bridge_arr = m.consts.push_array(vec![c_1_5_num, c_seven, c_one]);
    let sub_op_bridge_cls = emit(
        &mut m,
        mb,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: sub_opaque_bridge_ctor,
            heritage: Some(parent_bridge_cls),
            members: sub_op_bridge_arr,
            member_attrs: Vec::new(),
            count: 0,
        })),
    );
    let sub_op_bridge_site = inst_of(&m, sub_op_bridge_cls);

    emit_void(&mut m, mb, Op::Return { value: None });

    let rep = verify_module(&m);
    assert!(rep.is_ok(), "{rep:?}");

    let mut reactive = ReactiveModelIndex::from_es_accessors(&m);

    // Verify (1): `"1.5"` getter invalidated by `Number(1.5)` (`Opaque`), `"kept"` preserved across `Int32(98765)` (`UninternedScalar`)!
    assert!(reactive.opaque_inst_member_classes.contains(&ovs_site));
    let ovs_accs = reactive.accessors_of_class(ovs_site);
    assert_eq!(
        ovs_accs.len(),
        1,
        "only 'kept' should remain after Opaque 1.5 invalidates '1.5': {ovs_accs:?}"
    );
    assert_eq!(ovs_accs[0].prop, s_kept);
    assert_eq!(ovs_accs[0].getter, Some(g_kept));
    assert_eq!(
        reactive.non_bridge_accessor_on(ovs_site, false, s_1_5),
        None
    );

    // Verify (2): `[Getter, AccessorPlaceholder]` preserves `Getter` in BOTH `ReactiveModelIndex` and `ClosedDispatchIndex`!
    let ga_accs = reactive.accessors_of_class(ga_site);
    assert_eq!(ga_accs.len(), 1);
    assert_eq!(ga_accs[0].prop, s_ga);
    assert_eq!(ga_accs[0].getter, Some(g_before_acc));

    let links = ModuleLinkTable::build(&m);
    let base_cg = CallGraph::build_with_links(&m, &links);
    let closed = ClosedDispatchIndex::build_default(&m, &links, &base_cg, &NoAliasOracle, None);
    assert!(
        closed.is_call_closed(ga_call),
        "[Getter, AccessorPlaceholder] order must still close getter call"
    );
    assert_eq!(closed.resolved_callees(ga_call), Some([fn_a].as_slice()));

    // Verify (3 & 3b): dynamic property/accessor writes on `C.prototype` preserve
    // positive `class_accessors` (`"kept"` may still fire when `key != "kept"`) while
    // marking `opaque_inst_member_classes` (`may_override_inst_member == true`)!
    for dyn_site in [dyn_proto_site, dyn_defgs_site] {
        assert_eq!(
            reactive.accessors_of_class(dyn_site).len(),
            1,
            "dynamic write/DefineGetterSetterByValue on C.prototype must preserve positive prototype accessors"
        );
        assert!(reactive.opaque_inst_member_classes.contains(&dyn_site));
        assert!(reactive.may_override_inst_member(dyn_site, s_kept));
    }

    // Verify (4): `opaque_inst_member_classes` on subclass records a `may`-override
    // (`may_override_inst_member` + `view_hierarchy_defines_member`) while retaining
    // positive `bridge_on` inheritance unless definitely shadowed!
    let title_bridge = ReactiveAccessorBridge {
        class_site: parent_bridge_site,
        prop: s_title,
        backing_prop: s_backing_title,
        getter: bridge_getter,
        setter: None,
        unwraps_observed: false,
    };
    reactive
        .bridges_by_class
        .insert(parent_bridge_site, vec![title_bridge]);
    reactive.rebuild_derived_tables();
    assert_eq!(
        reactive.bridge_on(parent_bridge_site, s_title),
        Some(title_bridge)
    );
    assert_eq!(
        reactive.bridge_on(sub_op_bridge_site, s_title),
        Some(title_bridge)
    );
    assert!(reactive.may_override_inst_member(sub_op_bridge_site, s_title));
    assert!(!reactive.has_definite_own_non_bridge_inst_member(sub_op_bridge_site, s_title));
    assert!(reactive.view_hierarchy_defines_member(sub_op_bridge_site, s_title));
}

#[test]
fn reactive_view_own_def_bridge_pre_read_super_and_delete_soundness() {
    use erek_analysis::callgraph::{
        ReactiveWrapperKind, WrapperCallSite, WrapperMethodOp, WrapperMethodSite,
    };
    use erek_analysis::control::CoroutineIndex;
    use erek_analysis::dataflow::lex_env::StaticLexEnvIndex;
    use erek_ir::OwnStoreKind;

    let mut m = mk_module();

    let mk_noop = |m: &mut erek_ir::Module, name: &str| -> FuncId {
        let (f, _) = add_static_func(m, name, 0);
        let b = entry_of(m, f);
        emit_void(m, b, Op::Return { value: None });
        f
    };

    let fn_a = mk_noop(&mut m, "fnA");
    let bridge_cond_get = mk_noop(&mut m, "bridge_cond_get");
    let bridge_good_get = mk_noop(&mut m, "bridge_good_get");

    let s_view_base = intern(&mut m, "SdkReactiveBase");
    let s_state_cell = intern(&mut m, "ReactiveStateCell");
    let s_get = intern(&mut m, "get");

    // Own-property definition, setter-free store, and bridged public names on `SlotSemanticsPage` (`#97`):
    let s_uncert_sp = intern(&mut m, "__uncertStoreProp");
    let s_own_def = intern(&mut m, "__ownDefWrap");
    let s_cert_sp = intern(&mut m, "__certSetterFreeWrap");
    let s_cond_wrap = intern(&mut m, "__condWrap");
    let s_cond_prop = intern(&mut m, "condProp");
    let s_good_prop = intern(&mut m, "goodProp");

    // Pre-initialization read slots on `PreReadPage` & `EarlyHelperPage` (`#97`):
    let s_pre_read = intern(&mut m, "__preRead");
    let s_early_wrap = intern(&mut m, "__earlyWrap");
    let s_early_helper = intern(&mut m, "earlyHelper");

    // Super-delegation and own-slot deletion cases on `BothSuperPage`, `CondSuperPage`, `NoSuperPage` & `DeletedOwnPage` (`#97`):
    let s_both_super_wrap = intern(&mut m, "__bothSuperWrap");
    let s_cond_super_wrap = intern(&mut m, "__condSuperWrap");
    let s_no_super_wrap = intern(&mut m, "__noSuperWrap");
    let s_del_wrap = intern(&mut m, "__delWrap");

    let mut all_wrappers: Vec<(FuncId, InstId, erek_ir::ValueId)> = Vec::new();
    let mut all_wrapper_gets: Vec<(FuncId, InstId, erek_ir::ValueId, InstId)> = Vec::new();

    // ── 1. `SlotSemanticsPage extends SdkReactiveBase` (own-prop vs conditional/uncertified stores, `#97`) ──
    let (slot_page_ctor, sp_p) = add_static_func(&mut m, "SlotSemanticsPage", 1);
    {
        let b0 = entry_of(&m, slot_page_ctor);
        let b_then = add_block(&mut m, slot_page_ctor);
        let b_join = add_block(&mut m, slot_page_ctor);
        let sup = emit(
            &mut m,
            b0,
            Op::Call {
                callee: sp_p[0],
                this: None,
                args: vec![],
                kind: CallKind::Super,
            },
        );
        let cell_ctor = emit(
            &mut m,
            b0,
            Op::TryGetGlobal {
                name: s_state_cell,
                default: None,
            },
        );

        let mk_cell = |m: &mut erek_ir::Module,
                       b: erek_ir::BlockId,
                       wrappers: &mut Vec<(FuncId, InstId, erek_ir::ValueId)>|
         -> erek_ir::ValueId {
            let init = closure_of(m, b, fn_a);
            let w = emit(
                m,
                b,
                Op::Call {
                    callee: cell_ctor,
                    this: None,
                    args: vec![init],
                    kind: CallKind::New,
                },
            );
            wrappers.push((slot_page_ctor, inst_of(m, w), init));
            w
        };

        // (b) Own-definition `Op::StoreOwnPropName`: `[[DefineOwnProperty]]` -> MUST close!
        let w_own = mk_cell(&mut m, b0, &mut all_wrappers);
        emit_void(
            &mut m,
            b0,
            Op::StoreOwnPropName {
                object: sup,
                name: s_own_def,
                value: w_own,
                kind: OwnStoreKind::OwnProp,
            },
        );
        // (c) Certified setter-free `Op::StoreProp`: MUST close!
        let w_cert = mk_cell(&mut m, b0, &mut all_wrappers);
        emit_void(
            &mut m,
            b0,
            Op::StoreProp {
                object: sup,
                name: s_cert_sp,
                value: w_cert,
            },
        );
        // (a) Uncertified `Op::StoreProp` (placed after (b) & (c) so it does not act as a pre-init
        //     `[[Set]]` hazard for (b)/(c), isolating the own-prop requirement): MUST stay open!
        let w_uncert = mk_cell(&mut m, b0, &mut all_wrappers);
        emit_void(
            &mut m,
            b0,
            Op::StoreProp {
                object: sup,
                name: s_uncert_sp,
                value: w_uncert,
            },
        );
        // (d) Conditional `Op::StoreOwnPropName` backing `condProp` bridge: MUST stay open!
        let w_cond = mk_cell(&mut m, b0, &mut all_wrappers);
        emit_void(
            &mut m,
            b0,
            Op::CondBranch {
                cond: sp_p[3],
                true_dest: b_then,
                false_dest: b_join,
            },
        );
        link(&mut m, b0, b_then);
        link(&mut m, b0, b_join);

        emit_void(
            &mut m,
            b_then,
            Op::StoreOwnPropName {
                object: sup,
                name: s_cond_wrap,
                value: w_cond,
                kind: OwnStoreKind::OwnProp,
            },
        );
        emit_void(&mut m, b_then, Op::Branch { dest: b_join });
        link(&mut m, b_then, b_join);

        emit_void(&mut m, b_join, Op::Return { value: Some(sup) });
    }

    // ── 2. `PreReadPage extends SdkReactiveBase` (direct pre-init read in ctor, `#97`) ──
    let (pre_read_ctor, pr_p) = add_static_func(&mut m, "PreReadPage", 0);
    let in_ctor_pre_read_call = {
        let b = entry_of(&m, pre_read_ctor);
        let sup = emit(
            &mut m,
            b,
            Op::Call {
                callee: pr_p[0],
                this: None,
                args: vec![],
                kind: CallKind::Super,
            },
        );
        let w_pre = emit(
            &mut m,
            b,
            Op::LoadProp {
                object: sup,
                name: s_pre_read,
            },
        );
        let get_cal = emit(
            &mut m,
            b,
            Op::LoadProp {
                object: w_pre,
                name: s_get,
            },
        );
        let f_pre = emit(
            &mut m,
            b,
            Op::Call {
                callee: get_cal,
                this: Some(w_pre),
                args: vec![],
                kind: CallKind::Dynamic,
            },
        );
        all_wrapper_gets.push((
            pre_read_ctor,
            inst_of(&m, get_cal),
            w_pre,
            inst_of(&m, f_pre),
        ));
        let pre_call_iid = emit_inst(
            &mut m,
            b,
            Op::Call {
                callee: f_pre,
                this: None,
                args: vec![],
                kind: CallKind::Dynamic,
            },
        );
        let cell_ctor = emit(
            &mut m,
            b,
            Op::TryGetGlobal {
                name: s_state_cell,
                default: None,
            },
        );
        let init = closure_of(&mut m, b, fn_a);
        let w = emit(
            &mut m,
            b,
            Op::Call {
                callee: cell_ctor,
                this: None,
                args: vec![init],
                kind: CallKind::New,
            },
        );
        all_wrappers.push((pre_read_ctor, inst_of(&m, w), init));
        emit_void(
            &mut m,
            b,
            Op::StoreOwnPropName {
                object: sup,
                name: s_pre_read,
                value: w,
                kind: OwnStoreKind::OwnProp,
            },
        );
        emit_void(&mut m, b, Op::Return { value: Some(sup) });
        pre_call_iid
    };

    // ── 3. `EarlyHelperPage extends SdkReactiveBase` (`this.earlyHelper()` before init, `#97`) ──
    let (early_helper_fn, eh_p) = add_static_func(&mut m, "earlyHelper", 0);
    let early_helper_read_call = {
        let b = entry_of(&m, early_helper_fn);
        let w_eh = emit(
            &mut m,
            b,
            Op::LoadProp {
                object: eh_p[2],
                name: s_early_wrap,
            },
        );
        let get_cal = emit(
            &mut m,
            b,
            Op::LoadProp {
                object: w_eh,
                name: s_get,
            },
        );
        let f_eh = emit(
            &mut m,
            b,
            Op::Call {
                callee: get_cal,
                this: Some(w_eh),
                args: vec![],
                kind: CallKind::Dynamic,
            },
        );
        all_wrapper_gets.push((
            early_helper_fn,
            inst_of(&m, get_cal),
            w_eh,
            inst_of(&m, f_eh),
        ));
        let call_iid = emit_inst(
            &mut m,
            b,
            Op::Call {
                callee: f_eh,
                this: None,
                args: vec![],
                kind: CallKind::Dynamic,
            },
        );
        emit_void(&mut m, b, Op::Return { value: None });
        call_iid
    };
    let (early_page_ctor, ep_p) = add_static_func(&mut m, "EarlyHelperPage", 0);
    {
        let b = entry_of(&m, early_page_ctor);
        let sup = emit(
            &mut m,
            b,
            Op::Call {
                callee: ep_p[0],
                this: None,
                args: vec![],
                kind: CallKind::Super,
            },
        );
        let helper_cal = emit(
            &mut m,
            b,
            Op::LoadProp {
                object: sup,
                name: s_early_helper,
            },
        );
        let _ = emit(
            &mut m,
            b,
            Op::Call {
                callee: helper_cal,
                this: Some(sup),
                args: vec![],
                kind: CallKind::Dynamic,
            },
        );
        let cell_ctor = emit(
            &mut m,
            b,
            Op::TryGetGlobal {
                name: s_state_cell,
                default: None,
            },
        );
        let init = closure_of(&mut m, b, fn_a);
        let w = emit(
            &mut m,
            b,
            Op::Call {
                callee: cell_ctor,
                this: None,
                args: vec![init],
                kind: CallKind::New,
            },
        );
        all_wrappers.push((early_page_ctor, inst_of(&m, w), init));
        emit_void(
            &mut m,
            b,
            Op::StoreOwnPropName {
                object: sup,
                name: s_early_wrap,
                value: w,
                kind: OwnStoreKind::OwnProp,
            },
        );
        emit_void(&mut m, b, Op::Return { value: Some(sup) });
    }

    // ── 4a. `BothSuperPage extends SdkReactiveBase` (both branches call `super()`, store on `this` param -> MUST close!) ──
    let (both_super_ctor, bs_p) = add_static_func(&mut m, "BothSuperPage", 1);
    {
        let b0 = entry_of(&m, both_super_ctor);
        let b_sup1 = add_block(&mut m, both_super_ctor);
        let b_sup2 = add_block(&mut m, both_super_ctor);
        let b_join = add_block(&mut m, both_super_ctor);

        emit_void(
            &mut m,
            b0,
            Op::CondBranch {
                cond: bs_p[3],
                true_dest: b_sup1,
                false_dest: b_sup2,
            },
        );
        link(&mut m, b0, b_sup1);
        link(&mut m, b0, b_sup2);

        let _ = emit(
            &mut m,
            b_sup1,
            Op::Call {
                callee: bs_p[0],
                this: None,
                args: vec![],
                kind: CallKind::Super,
            },
        );
        emit_void(&mut m, b_sup1, Op::Branch { dest: b_join });
        link(&mut m, b_sup1, b_join);

        let _ = emit(
            &mut m,
            b_sup2,
            Op::Call {
                callee: bs_p[0],
                this: None,
                args: vec![],
                kind: CallKind::Super,
            },
        );
        emit_void(&mut m, b_sup2, Op::Branch { dest: b_join });
        link(&mut m, b_sup2, b_join);

        let cell_ctor = emit(
            &mut m,
            b_join,
            Op::TryGetGlobal {
                name: s_state_cell,
                default: None,
            },
        );
        let init = closure_of(&mut m, b_join, fn_a);
        let w = emit(
            &mut m,
            b_join,
            Op::Call {
                callee: cell_ctor,
                this: None,
                args: vec![init],
                kind: CallKind::New,
            },
        );
        all_wrappers.push((both_super_ctor, inst_of(&m, w), init));
        emit_void(
            &mut m,
            b_join,
            Op::StoreOwnPropName {
                object: bs_p[2],
                name: s_both_super_wrap,
                value: w,
                kind: OwnStoreKind::OwnProp,
            },
        );
        emit_void(
            &mut m,
            b_join,
            Op::Return {
                value: Some(bs_p[2]),
            },
        );
    }

    // ── 4b. `CondSuperPage extends SdkReactiveBase` (only `then` calls `super()`, store on `this` param -> MUST stay open!) ──
    let (cond_super_ctor, cs_p) = add_static_func(&mut m, "CondSuperPage", 1);
    {
        let b0 = entry_of(&m, cond_super_ctor);
        let b_sup = add_block(&mut m, cond_super_ctor);
        let b_nosup = add_block(&mut m, cond_super_ctor);
        let b_join = add_block(&mut m, cond_super_ctor);

        emit_void(
            &mut m,
            b0,
            Op::CondBranch {
                cond: cs_p[3],
                true_dest: b_sup,
                false_dest: b_nosup,
            },
        );
        link(&mut m, b0, b_sup);
        link(&mut m, b0, b_nosup);

        let _ = emit(
            &mut m,
            b_sup,
            Op::Call {
                callee: cs_p[0],
                this: None,
                args: vec![],
                kind: CallKind::Super,
            },
        );
        emit_void(&mut m, b_sup, Op::Branch { dest: b_join });
        link(&mut m, b_sup, b_join);

        emit_void(&mut m, b_nosup, Op::Branch { dest: b_join });
        link(&mut m, b_nosup, b_join);

        let cell_ctor = emit(
            &mut m,
            b_join,
            Op::TryGetGlobal {
                name: s_state_cell,
                default: None,
            },
        );
        let init = closure_of(&mut m, b_join, fn_a);
        let w = emit(
            &mut m,
            b_join,
            Op::Call {
                callee: cell_ctor,
                this: None,
                args: vec![init],
                kind: CallKind::New,
            },
        );
        all_wrappers.push((cond_super_ctor, inst_of(&m, w), init));
        emit_void(
            &mut m,
            b_join,
            Op::StoreOwnPropName {
                object: cs_p[2],
                name: s_cond_super_wrap,
                value: w,
                kind: OwnStoreKind::OwnProp,
            },
        );
        emit_void(
            &mut m,
            b_join,
            Op::Return {
                value: Some(cs_p[2]),
            },
        );
    }

    // ── 4c. `NoSuperPage extends SdkReactiveBase` (zero `super()` calls, store on `this` param -> MUST stay open!) ──
    let (no_super_ctor, ns_p) = add_static_func(&mut m, "NoSuperPage", 0);
    {
        let b = entry_of(&m, no_super_ctor);
        let cell_ctor = emit(
            &mut m,
            b,
            Op::TryGetGlobal {
                name: s_state_cell,
                default: None,
            },
        );
        let init = closure_of(&mut m, b, fn_a);
        let w = emit(
            &mut m,
            b,
            Op::Call {
                callee: cell_ctor,
                this: None,
                args: vec![init],
                kind: CallKind::New,
            },
        );
        all_wrappers.push((no_super_ctor, inst_of(&m, w), init));
        emit_void(
            &mut m,
            b,
            Op::StoreOwnPropName {
                object: ns_p[2],
                name: s_no_super_wrap,
                value: w,
                kind: OwnStoreKind::OwnProp,
            },
        );
        emit_void(
            &mut m,
            b,
            Op::Return {
                value: Some(ns_p[2]),
            },
        );
    }

    // ── 5. `DeletedOwnPage extends SdkReactiveBase` (`StoreOwnPropName` + `DeleteProp`, `#97`) ──
    let (del_page_ctor, dp_p) = add_static_func(&mut m, "DeletedOwnPage", 0);
    {
        let b = entry_of(&m, del_page_ctor);
        let sup = emit(
            &mut m,
            b,
            Op::Call {
                callee: dp_p[0],
                this: None,
                args: vec![],
                kind: CallKind::Super,
            },
        );
        let cell_ctor = emit(
            &mut m,
            b,
            Op::TryGetGlobal {
                name: s_state_cell,
                default: None,
            },
        );
        let init = closure_of(&mut m, b, fn_a);
        let w = emit(
            &mut m,
            b,
            Op::Call {
                callee: cell_ctor,
                this: None,
                args: vec![init],
                kind: CallKind::New,
            },
        );
        all_wrappers.push((del_page_ctor, inst_of(&m, w), init));
        emit_void(
            &mut m,
            b,
            Op::StoreOwnPropName {
                object: sup,
                name: s_del_wrap,
                value: w,
                kind: OwnStoreKind::OwnProp,
            },
        );
        emit_void(&mut m, b, Op::Return { value: Some(sup) });
    }

    // ── Entry function instantiating and querying all 5 classes ──
    let (entry_fn, entry_p) = add_static_func(&mut m, "entry_driver", 1);
    let eb = entry_of(&m, entry_fn);

    let c_zero = m.consts.intern(Const::Int32(0));
    let c_one = m.consts.intern(Const::Int32(1));
    let empty_arr = m.consts.push_array(vec![c_zero]);
    let c_eh_k = m.consts.intern(Const::String(s_early_helper));
    let c_eh_m = m.consts.intern(Const::method_ref(early_helper_fn));
    let eh_arr = m.consts.push_array(vec![c_eh_k, c_eh_m, c_one]);

    let view_base = emit(
        &mut m,
        eb,
        Op::TryGetGlobal {
            name: s_view_base,
            default: None,
        },
    );
    let slot_page_cls = emit(
        &mut m,
        eb,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: slot_page_ctor,
            heritage: Some(view_base),
            members: empty_arr,
            member_attrs: Vec::new(),
            count: 0,
        })),
    );
    let slot_page_site = inst_of(&m, slot_page_cls);

    let pre_read_cls = emit(
        &mut m,
        eb,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: pre_read_ctor,
            heritage: Some(view_base),
            members: empty_arr,
            member_attrs: Vec::new(),
            count: 0,
        })),
    );
    let pre_read_site = inst_of(&m, pre_read_cls);

    let early_page_cls = emit(
        &mut m,
        eb,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: early_page_ctor,
            heritage: Some(view_base),
            members: eh_arr,
            member_attrs: Vec::new(),
            count: 0,
        })),
    );
    let early_page_site = inst_of(&m, early_page_cls);

    let both_super_cls = emit(
        &mut m,
        eb,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: both_super_ctor,
            heritage: Some(view_base),
            members: empty_arr,
            member_attrs: Vec::new(),
            count: 0,
        })),
    );
    let both_super_site = inst_of(&m, both_super_cls);

    let cond_super_cls = emit(
        &mut m,
        eb,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: cond_super_ctor,
            heritage: Some(view_base),
            members: empty_arr,
            member_attrs: Vec::new(),
            count: 0,
        })),
    );
    let cond_super_site = inst_of(&m, cond_super_cls);

    let no_super_cls = emit(
        &mut m,
        eb,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: no_super_ctor,
            heritage: Some(view_base),
            members: empty_arr,
            member_attrs: Vec::new(),
            count: 0,
        })),
    );
    let no_super_site = inst_of(&m, no_super_cls);

    let del_page_cls = emit(
        &mut m,
        eb,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: del_page_ctor,
            heritage: Some(view_base),
            members: empty_arr,
            member_attrs: Vec::new(),
            count: 0,
        })),
    );
    let del_page_site = inst_of(&m, del_page_cls);

    let emit_slot_get_call = |m: &mut erek_ir::Module,
                              b: erek_ir::BlockId,
                              recv: erek_ir::ValueId,
                              slot_sym: erek_ir::Sym,
                              gets: &mut Vec<(FuncId, InstId, erek_ir::ValueId, InstId)>|
     -> InstId {
        let w = emit(
            m,
            b,
            Op::LoadProp {
                object: recv,
                name: slot_sym,
            },
        );
        let get_cal = emit(
            m,
            b,
            Op::LoadProp {
                object: w,
                name: s_get,
            },
        );
        let f = emit(
            m,
            b,
            Op::Call {
                callee: get_cal,
                this: Some(w),
                args: vec![],
                kind: CallKind::Dynamic,
            },
        );
        gets.push((entry_fn, inst_of(m, get_cal), w, inst_of(m, f)));
        emit_inst(
            m,
            b,
            Op::Call {
                callee: f,
                this: None,
                args: vec![],
                kind: CallKind::Dynamic,
            },
        )
    };

    let sp_inst = emit(
        &mut m,
        eb,
        Op::Call {
            callee: slot_page_cls,
            this: None,
            args: vec![entry_p[3]],
            kind: CallKind::New,
        },
    );
    let uncert_sp_call =
        emit_slot_get_call(&mut m, eb, sp_inst, s_uncert_sp, &mut all_wrapper_gets);
    let own_def_call = emit_slot_get_call(&mut m, eb, sp_inst, s_own_def, &mut all_wrapper_gets);
    let cert_sp_call = emit_slot_get_call(&mut m, eb, sp_inst, s_cert_sp, &mut all_wrapper_gets);

    let cond_prop_val = emit(
        &mut m,
        eb,
        Op::LoadProp {
            object: sp_inst,
            name: s_cond_prop,
        },
    );
    let bridged_cond_prop_call = emit_inst(
        &mut m,
        eb,
        Op::Call {
            callee: cond_prop_val,
            this: None,
            args: vec![],
            kind: CallKind::Dynamic,
        },
    );
    let good_prop_val = emit(
        &mut m,
        eb,
        Op::LoadProp {
            object: sp_inst,
            name: s_good_prop,
        },
    );
    let bridged_good_prop_call = emit_inst(
        &mut m,
        eb,
        Op::Call {
            callee: good_prop_val,
            this: None,
            args: vec![],
            kind: CallKind::Dynamic,
        },
    );

    let pr_inst = emit(
        &mut m,
        eb,
        Op::Call {
            callee: pre_read_cls,
            this: None,
            args: vec![],
            kind: CallKind::New,
        },
    );
    let post_ctor_pre_read_call =
        emit_slot_get_call(&mut m, eb, pr_inst, s_pre_read, &mut all_wrapper_gets);

    let ep_inst = emit(
        &mut m,
        eb,
        Op::Call {
            callee: early_page_cls,
            this: None,
            args: vec![],
            kind: CallKind::New,
        },
    );
    let post_ctor_early_helper_call =
        emit_slot_get_call(&mut m, eb, ep_inst, s_early_wrap, &mut all_wrapper_gets);

    let bs_inst = emit(
        &mut m,
        eb,
        Op::Call {
            callee: both_super_cls,
            this: None,
            args: vec![entry_p[3]],
            kind: CallKind::New,
        },
    );
    let both_super_call = emit_slot_get_call(
        &mut m,
        eb,
        bs_inst,
        s_both_super_wrap,
        &mut all_wrapper_gets,
    );

    let cs_inst = emit(
        &mut m,
        eb,
        Op::Call {
            callee: cond_super_cls,
            this: None,
            args: vec![entry_p[3]],
            kind: CallKind::New,
        },
    );
    let cond_super_call = emit_slot_get_call(
        &mut m,
        eb,
        cs_inst,
        s_cond_super_wrap,
        &mut all_wrapper_gets,
    );

    let ns_inst = emit(
        &mut m,
        eb,
        Op::Call {
            callee: no_super_cls,
            this: None,
            args: vec![],
            kind: CallKind::New,
        },
    );
    let no_super_call =
        emit_slot_get_call(&mut m, eb, ns_inst, s_no_super_wrap, &mut all_wrapper_gets);

    let dx = emit(
        &mut m,
        eb,
        Op::Call {
            callee: del_page_cls,
            this: None,
            args: vec![],
            kind: CallKind::New,
        },
    );
    let dy = emit(
        &mut m,
        eb,
        Op::Call {
            callee: del_page_cls,
            this: None,
            args: vec![],
            kind: CallKind::New,
        },
    );
    let del_key_val = load_string(&mut m, eb, "__delWrap");
    let _ = emit(
        &mut m,
        eb,
        Op::DeleteProp {
            object: dx,
            key: del_key_val,
        },
    );
    let deleted_own_call = emit_slot_get_call(&mut m, eb, dy, s_del_wrap, &mut all_wrapper_gets);

    emit_void(&mut m, eb, Op::Return { value: None });

    let rep = verify_module(&m);
    assert!(rep.is_ok(), "{rep:?}");

    let links = ModuleLinkTable::build(&m);
    let lex_env = StaticLexEnvIndex::build(&m, &links);
    let coroutines = CoroutineIndex::build(&m);
    let mut reactive =
        ReactiveModelIndex::from_es_accessors_with_links_and_lex_env(&m, &links, &lex_env);
    reactive.reactive_view_classes.extend([
        slot_page_site,
        pre_read_site,
        early_page_site,
        both_super_site,
        cond_super_site,
        no_super_site,
        del_page_site,
    ]);
    reactive.view_related_funcs.extend([
        slot_page_ctor,
        pre_read_ctor,
        early_page_ctor,
        early_helper_fn,
        both_super_ctor,
        cond_super_ctor,
        no_super_ctor,
        del_page_ctor,
    ]);
    // Only `s_cert_sp` is certified setter-free on `ReactiveView`; `s_uncert_sp` is NOT!
    reactive.reactive_view_setter_free_props.insert(s_cert_sp);

    reactive.bridges_by_class.insert(
        slot_page_site,
        vec![
            ReactiveAccessorBridge {
                class_site: slot_page_site,
                prop: s_cond_prop,
                backing_prop: s_cond_wrap,
                getter: bridge_cond_get,
                setter: None,
                unwraps_observed: false,
            },
            ReactiveAccessorBridge {
                class_site: slot_page_site,
                prop: s_good_prop,
                backing_prop: s_own_def,
                getter: bridge_good_get,
                setter: None,
                unwraps_observed: false,
            },
        ],
    );
    for (func_id, w_iid, init_v) in all_wrappers {
        reactive.wrapper_calls.insert(
            w_iid,
            WrapperCallSite {
                func: func_id,
                kind: ReactiveWrapperKind::ObservedLocal,
                init_arg: Some(init_v),
                channel_domain: None,
                channel_key_val: None,
                channel_key: None,
                channel_two_way: false,
            },
        );
    }
    for (func_id, load_iid, recv_w, call_iid) in all_wrapper_gets {
        reactive.wrapper_method_calls.insert(
            call_iid,
            WrapperMethodSite {
                func: func_id,
                load_inst: load_iid,
                recv: recv_w,
                op: WrapperMethodOp::Get,
            },
        );
    }
    reactive.rebuild_derived_tables();

    let base_cg = CallGraph::build_with_reactive(&m, &links, &reactive);
    let closed = ClosedDispatchIndex::build_with_reactive(
        &m,
        &links,
        &lex_env,
        &coroutines,
        &reactive,
        &base_cg,
        &NoAliasOracle,
        None,
        false,
    );

    // Positive controls (`#97`): `StoreOwnPropName`, certified `StoreProp`,
    // bridge backed by `StoreOwnPropName`, and both-branches `super()` with `this`-param own store
    // MUST close cleanly to `[fn_a]`:
    for closed_call in [
        own_def_call,
        cert_sp_call,
        bridged_good_prop_call,
        both_super_call,
    ] {
        assert!(
            closed.is_call_closed(closed_call),
            "guaranteed own-prop / certified wrapper call {closed_call:?} must close"
        );
        assert_eq!(
            closed.resolved_callees(closed_call),
            Some([fn_a].as_slice())
        );
    }

    // Uncertified `StoreProp`, bridge over conditional backing slot, direct pre-init read,
    // `this.earlyHelper()` before init, conditional `super()`, missing `super()`, and `DeleteProp`
    // MUST ALL stay open (`#97`)!
    for (label, open_call) in [
        ("uncertified StoreProp", uncert_sp_call),
        (
            "bridge over conditional backing slot",
            bridged_cond_prop_call,
        ),
        ("in-ctor pre-init read", in_ctor_pre_read_call),
        ("post-ctor pre-read slot", post_ctor_pre_read_call),
        ("earlyHelper pre-init read", early_helper_read_call),
        ("post-ctor earlyHelper slot", post_ctor_early_helper_call),
        ("conditional super()", cond_super_call),
        ("missing super()", no_super_call),
        ("DeleteProp on own slot", deleted_own_call),
    ] {
        assert!(
            !closed.is_call_closed(open_call),
            "{label} ({open_call:?}) must NOT close to fnA"
        );
        assert_eq!(closed.resolved_callees(open_call), None);
    }
}

#[test]
fn pta_opaque_subclass_blocks_inherited_bridge_and_unseals_invalidated_accessor_attach() {
    use erek_analysis::dataflow::pta::analyze_with_links_and_roots;
    use std::sync::Arc;

    let mut m = mk_module();

    let mk_ret_this_ctor = |m: &mut erek_ir::Module, name: &str| -> FuncId {
        let (ctor, p) = add_static_func(m, name, 0);
        let b = entry_of(m, ctor);
        emit_void(m, b, Op::Return { value: Some(p[2]) });
        ctor
    };
    let mk_super_ctor = |m: &mut erek_ir::Module, name: &str| -> FuncId {
        let (ctor, p) = add_static_func(m, name, 0);
        let b = entry_of(m, ctor);
        let sup = emit(
            m,
            b,
            Op::Call {
                callee: p[0],
                this: None,
                args: vec![],
                kind: CallKind::Super,
            },
        );
        emit_void(m, b, Op::Return { value: Some(sup) });
        ctor
    };
    let mk_noop = |m: &mut erek_ir::Module, name: &str| -> FuncId {
        let (f, _) = add_static_func(m, name, 0);
        let b = entry_of(m, f);
        emit_void(m, b, Op::Return { value: None });
        f
    };

    let base_bridge_ctor = mk_ret_this_ctor(&mut m, "BaseBridgeCls");
    let sub_opaque_ctor = mk_super_ctor(&mut m, "SubOpaqueCls");
    let dyn_store_ctor = mk_ret_this_ctor(&mut m, "DynStoreInvalidCls");
    let dyn_defgs_ctor = mk_ret_this_ctor(&mut m, "DynDefGsInvalidCls");
    let clean_att_ctor = mk_ret_this_ctor(&mut m, "CleanAttachCls");

    let bridge_get_fn = mk_noop(&mut m, "base_bridge_get");
    let bridge_set_fn = mk_noop(&mut m, "base_bridge_set");
    let att_get_fn = mk_noop(&mut m, "attached_get");

    let s_bridged = intern(&mut m, "bridgedProp");
    let s_backing = intern(&mut m, "__bridgedProp");
    let s_proto = intern(&mut m, "prototype");

    let (entry_fn, entry_p) = add_static_func(&mut m, "entry_driver", 1);
    let eb = entry_of(&m, entry_fn);

    let c_zero = m.consts.intern(Const::Int32(0));
    let c_one = m.consts.intern(Const::Int32(1));
    let c_seven = m.consts.intern(Const::Int32(7));
    let c_num_1_5 = m.consts.intern(Const::number(1.5));
    let c_undef = m.consts.intern(Const::Undefined);
    let empty_arr = m.consts.push_array(vec![c_zero]);

    // 1. Opaque subclass member table (`BaseBridgeCls` + `SubOpaqueCls extends BaseBridgeCls`, `#97`).
    let base_bridge_cls = emit(
        &mut m,
        eb,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: base_bridge_ctor,
            heritage: None,
            members: empty_arr,
            member_attrs: Vec::new(),
            count: 0,
        })),
    );
    let base_bridge_site = inst_of(&m, base_bridge_cls);

    let sub_opaque_arr = m.consts.push_array(vec![c_num_1_5, c_seven, c_one]);
    let sub_opaque_cls = emit(
        &mut m,
        eb,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: sub_opaque_ctor,
            heritage: Some(base_bridge_cls),
            members: sub_opaque_arr,
            member_attrs: Vec::new(),
            count: 0,
        })),
    );
    let sub_opaque_site = inst_of(&m, sub_opaque_cls);

    let sub_inst = emit(
        &mut m,
        eb,
        Op::Call {
            callee: sub_opaque_cls,
            this: None,
            args: vec![],
            kind: CallKind::New,
        },
    );
    let empty_obj_shape = m.consts.push_object([]);
    let raw_obj = emit(
        &mut m,
        eb,
        Op::AllocObject {
            shape: empty_obj_shape,
        },
    );
    emit_void(
        &mut m,
        eb,
        Op::StoreProp {
            object: sub_inst,
            name: s_bridged,
            value: raw_obj,
        },
    );
    let read_back = emit(
        &mut m,
        eb,
        Op::LoadProp {
            object: sub_inst,
            name: s_bridged,
        },
    );

    // 2. `DefineGetterSetterByValue` invalidated by subsequent dynamic prototype writes
    //    must also remove `att_iid` from `sealed_accessor_attach_insts` (`#97`)!
    let undef_val = emit(&mut m, eb, Op::LoadConst(c_undef));
    let seven_val = emit(&mut m, eb, Op::LoadConst(c_seven));
    let key_str = load_string(&mut m, eb, "acc");
    let att_get_clo = closure_of(&mut m, eb, att_get_fn);

    let dyn_store_cls = emit(
        &mut m,
        eb,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: dyn_store_ctor,
            heritage: None,
            members: empty_arr,
            member_attrs: Vec::new(),
            count: 0,
        })),
    );
    let dyn_store_proto = emit(
        &mut m,
        eb,
        Op::LoadProp {
            object: dyn_store_cls,
            name: s_proto,
        },
    );
    let inv_by_store_att_iid = emit_inst(
        &mut m,
        eb,
        Op::DefineGetterSetterByValue {
            obj: dyn_store_proto,
            key: key_str,
            getter: att_get_clo,
            setter: undef_val,
            set_name: undef_val,
        },
    );
    emit_void(
        &mut m,
        eb,
        Op::StorePropDyn {
            object: dyn_store_proto,
            key: entry_p[3],
            value: seven_val,
        },
    );

    let dyn_defgs_cls = emit(
        &mut m,
        eb,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: dyn_defgs_ctor,
            heritage: None,
            members: empty_arr,
            member_attrs: Vec::new(),
            count: 0,
        })),
    );
    let dyn_defgs_proto = emit(
        &mut m,
        eb,
        Op::LoadProp {
            object: dyn_defgs_cls,
            name: s_proto,
        },
    );
    let inv_by_defgs_att_iid = emit_inst(
        &mut m,
        eb,
        Op::DefineGetterSetterByValue {
            obj: dyn_defgs_proto,
            key: key_str,
            getter: att_get_clo,
            setter: undef_val,
            set_name: undef_val,
        },
    );
    let _ = emit(
        &mut m,
        eb,
        Op::DefineGetterSetterByValue {
            obj: dyn_defgs_proto,
            key: entry_p[3],
            getter: undef_val,
            setter: undef_val,
            set_name: undef_val,
        },
    );

    let clean_att_cls = emit(
        &mut m,
        eb,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: clean_att_ctor,
            heritage: None,
            members: empty_arr,
            member_attrs: Vec::new(),
            count: 0,
        })),
    );
    let clean_att_proto = emit(
        &mut m,
        eb,
        Op::LoadProp {
            object: clean_att_cls,
            name: s_proto,
        },
    );
    let clean_att_iid = emit_inst(
        &mut m,
        eb,
        Op::DefineGetterSetterByValue {
            obj: clean_att_proto,
            key: key_str,
            getter: att_get_clo,
            setter: undef_val,
            set_name: undef_val,
        },
    );

    let ret_iid = emit_void(&mut m, eb, Op::Return { value: None });

    let rep = verify_module(&m);
    assert!(rep.is_ok(), "{rep:?}");

    let mut reactive = ReactiveModelIndex::from_es_accessors(&m);
    assert!(reactive.has_opaque_inst_member(sub_opaque_site));
    assert!(!reactive.is_sealed_accessor_attach(inv_by_store_att_iid));
    assert!(!reactive.is_sealed_accessor_attach(inv_by_defgs_att_iid));
    assert!(reactive.is_sealed_accessor_attach(clean_att_iid));

    reactive.bridges_by_class.insert(
        base_bridge_site,
        vec![ReactiveAccessorBridge {
            class_site: base_bridge_site,
            prop: s_bridged,
            backing_prop: s_backing,
            getter: bridge_get_fn,
            setter: Some(bridge_set_fn),
            unwraps_observed: false,
        }],
    );
    reactive.rebuild_derived_tables();
    assert!(reactive.bridge_on(sub_opaque_site, s_bridged).is_some());
    assert!(reactive.may_override_inst_member(sub_opaque_site, s_bridged));
    assert!(!reactive.has_definite_own_non_bridge_inst_member(sub_opaque_site, s_bridged));

    let links = ModuleLinkTable::build(&m);
    let base_cg = CallGraph::build_with_reactive(&m, &links, &reactive);
    let erek_analysis::dataflow::pta::PtaParts {
        graph: _,
        tables,
        stats,
    } = analyze_with_links_and_roots(
        &m,
        &links,
        &base_cg,
        &PtaConfig {
            reactive_model: Some(Arc::new(reactive)),
            ..PtaConfig::default()
        },
        None,
    )
    .into_parts();
    let oracle = Rung2AliasOracle::new(&m, tables, stats);
    let raw_sites = oracle.query(raw_obj, ret_iid).sites;
    let read_ans = oracle.query(read_back, ret_iid);
    assert!(
        !raw_sites.is_empty()
            && raw_sites.iter().all(|s| read_ans.sites.contains(s))
            && read_ans.has_unknown,
        "PTA must preserve raw field store and conservative unknown floor across SubOpaqueCls may-override: raw={raw_sites:?}, read={read_ans:?}"
    );
}

#[test]
fn reactive_view_phi_alias_setter_and_in_ctor_wrapper_mutation_soundness() {
    use erek_analysis::callgraph::{
        ReactiveWrapperKind, WrapperCallSite, WrapperMethodOp, WrapperMethodSite,
    };
    use erek_analysis::control::CoroutineIndex;
    use erek_analysis::dataflow::lex_env::StaticLexEnvIndex;
    use erek_ir::OwnStoreKind;

    // ── Module A: mixed `Phi(sup, other)` alias pre-init escape &
    //              `StoreProp(sup, "other", 1)` triggering inline `set other(v)` (`#97`) ──
    {
        let mut m = mk_module();
        let mk_noop = |m: &mut erek_ir::Module, name: &str| -> FuncId {
            let (f, _) = add_static_func(m, name, 0);
            let b = entry_of(m, f);
            emit_void(m, b, Op::Return { value: None });
            f
        };
        let fn_a = mk_noop(&mut m, "fnA");

        let s_view_base = intern(&mut m, "SdkReactiveBase");
        let s_state_cell = intern(&mut m, "ReactiveStateCell");
        let s_get = intern(&mut m, "get");
        let s_phi_esc_wrap = intern(&mut m, "__phiEscWrap");
        let s_phi_helper = intern(&mut m, "phiHelper");
        let s_setter_esc_wrap = intern(&mut m, "__setterEscWrap");
        let s_other = intern(&mut m, "other");
        let s_control_wrap = intern(&mut m, "__cleanControlWrap");

        let mut wrappers: Vec<(FuncId, InstId, erek_ir::ValueId)> = Vec::new();
        let mut wrapper_gets: Vec<(FuncId, InstId, erek_ir::ValueId, InstId)> = Vec::new();

        // 1. `PhiEscapePage`: `v_mix = Phi(sup, param_obj); v_mix.phiHelper(); StoreOwnPropName(sup, "__phiEscWrap", w)`.
        let (phi_helper_fn, ph_p) = add_static_func(&mut m, "phiHelper", 0);
        let phi_helper_read_call = {
            let b = entry_of(&m, phi_helper_fn);
            let w = emit(
                &mut m,
                b,
                Op::LoadProp {
                    object: ph_p[2],
                    name: s_phi_esc_wrap,
                },
            );
            let get_cal = emit(
                &mut m,
                b,
                Op::LoadProp {
                    object: w,
                    name: s_get,
                },
            );
            let f = emit(
                &mut m,
                b,
                Op::Call {
                    callee: get_cal,
                    this: Some(w),
                    args: vec![],
                    kind: CallKind::Dynamic,
                },
            );
            wrapper_gets.push((phi_helper_fn, inst_of(&m, get_cal), w, inst_of(&m, f)));
            let call_iid = emit_inst(
                &mut m,
                b,
                Op::Call {
                    callee: f,
                    this: None,
                    args: vec![],
                    kind: CallKind::Dynamic,
                },
            );
            emit_void(&mut m, b, Op::Return { value: None });
            call_iid
        };

        let (phi_esc_ctor, pe_p) = add_static_func(&mut m, "PhiEscapePage", 2);
        {
            let b0 = entry_of(&m, phi_esc_ctor);
            let b_left = add_block(&mut m, phi_esc_ctor);
            let b_right = add_block(&mut m, phi_esc_ctor);
            let b_join = add_block(&mut m, phi_esc_ctor);

            let sup = emit(
                &mut m,
                b0,
                Op::Call {
                    callee: pe_p[0],
                    this: None,
                    args: vec![],
                    kind: CallKind::Super,
                },
            );
            emit_void(
                &mut m,
                b0,
                Op::CondBranch {
                    cond: pe_p[3],
                    true_dest: b_left,
                    false_dest: b_right,
                },
            );
            link(&mut m, b0, b_left);
            link(&mut m, b0, b_right);

            let left_v = emit(&mut m, b_left, Op::Mov { src: sup });
            emit_void(&mut m, b_left, Op::Branch { dest: b_join });
            link(&mut m, b_left, b_join);

            let right_v = emit(&mut m, b_right, Op::Mov { src: pe_p[4] });
            emit_void(&mut m, b_right, Op::Branch { dest: b_join });
            link(&mut m, b_right, b_join);

            let v_mix = emit(
                &mut m,
                b_join,
                Op::Phi {
                    entries: vec![
                        PhiInput::normal(b_left, left_v),
                        PhiInput::normal(b_right, right_v),
                    ],
                },
            );
            let h_cal = emit(
                &mut m,
                b_join,
                Op::LoadProp {
                    object: v_mix,
                    name: s_phi_helper,
                },
            );
            let _ = emit(
                &mut m,
                b_join,
                Op::Call {
                    callee: h_cal,
                    this: Some(v_mix),
                    args: vec![],
                    kind: CallKind::Dynamic,
                },
            );
            let cell_ctor = emit(
                &mut m,
                b_join,
                Op::TryGetGlobal {
                    name: s_state_cell,
                    default: None,
                },
            );
            let init = closure_of(&mut m, b_join, fn_a);
            let w = emit(
                &mut m,
                b_join,
                Op::Call {
                    callee: cell_ctor,
                    this: None,
                    args: vec![init],
                    kind: CallKind::New,
                },
            );
            wrappers.push((phi_esc_ctor, inst_of(&m, w), init));
            emit_void(
                &mut m,
                b_join,
                Op::StoreOwnPropName {
                    object: sup,
                    name: s_phi_esc_wrap,
                    value: w,
                    kind: OwnStoreKind::OwnProp,
                },
            );
            emit_void(&mut m, b_join, Op::Return { value: Some(sup) });
        }

        // 2. `SetterEscapePage`: inline `set other(v) { this.__setterEscWrap.get()(); }`,
        //    ctor executes `StoreProp(sup, "other", 1)` BEFORE `StoreOwnPropName(sup, "__setterEscWrap", w)`.
        let (other_setter_fn, os_p) = add_static_func(&mut m, "set_other", 1);
        m.func_mut(other_setter_fn).unwrap().kind = erek_ir::FunctionKind::Setter;
        let setter_pre_read_call = {
            let b = entry_of(&m, other_setter_fn);
            let w = emit(
                &mut m,
                b,
                Op::LoadProp {
                    object: os_p[2],
                    name: s_setter_esc_wrap,
                },
            );
            let get_cal = emit(
                &mut m,
                b,
                Op::LoadProp {
                    object: w,
                    name: s_get,
                },
            );
            let f = emit(
                &mut m,
                b,
                Op::Call {
                    callee: get_cal,
                    this: Some(w),
                    args: vec![],
                    kind: CallKind::Dynamic,
                },
            );
            wrapper_gets.push((other_setter_fn, inst_of(&m, get_cal), w, inst_of(&m, f)));
            let call_iid = emit_inst(
                &mut m,
                b,
                Op::Call {
                    callee: f,
                    this: None,
                    args: vec![],
                    kind: CallKind::Dynamic,
                },
            );
            emit_void(&mut m, b, Op::Return { value: None });
            call_iid
        };

        let (setter_esc_ctor, se_p) = add_static_func(&mut m, "SetterEscapePage", 0);
        {
            let b = entry_of(&m, setter_esc_ctor);
            let sup = emit(
                &mut m,
                b,
                Op::Call {
                    callee: se_p[0],
                    this: None,
                    args: vec![],
                    kind: CallKind::Super,
                },
            );
            let c_one = m.consts.intern(Const::Int32(1));
            let one_v = emit(&mut m, b, Op::LoadConst(c_one));
            emit_void(
                &mut m,
                b,
                Op::StoreProp {
                    object: sup,
                    name: s_other,
                    value: one_v,
                },
            );
            let cell_ctor = emit(
                &mut m,
                b,
                Op::TryGetGlobal {
                    name: s_state_cell,
                    default: None,
                },
            );
            let init = closure_of(&mut m, b, fn_a);
            let w = emit(
                &mut m,
                b,
                Op::Call {
                    callee: cell_ctor,
                    this: None,
                    args: vec![init],
                    kind: CallKind::New,
                },
            );
            wrappers.push((setter_esc_ctor, inst_of(&m, w), init));
            emit_void(
                &mut m,
                b,
                Op::StoreOwnPropName {
                    object: sup,
                    name: s_setter_esc_wrap,
                    value: w,
                    kind: OwnStoreKind::OwnProp,
                },
            );
            emit_void(&mut m, b, Op::Return { value: Some(sup) });
        }

        // 3. Clean positive control `CleanControlPage` in the same module.
        let (clean_ctrl_ctor, cc_p) = add_static_func(&mut m, "CleanControlPage", 0);
        {
            let b = entry_of(&m, clean_ctrl_ctor);
            let sup = emit(
                &mut m,
                b,
                Op::Call {
                    callee: cc_p[0],
                    this: None,
                    args: vec![],
                    kind: CallKind::Super,
                },
            );
            let cell_ctor = emit(
                &mut m,
                b,
                Op::TryGetGlobal {
                    name: s_state_cell,
                    default: None,
                },
            );
            let init = closure_of(&mut m, b, fn_a);
            let w = emit(
                &mut m,
                b,
                Op::Call {
                    callee: cell_ctor,
                    this: None,
                    args: vec![init],
                    kind: CallKind::New,
                },
            );
            wrappers.push((clean_ctrl_ctor, inst_of(&m, w), init));
            emit_void(
                &mut m,
                b,
                Op::StoreOwnPropName {
                    object: sup,
                    name: s_control_wrap,
                    value: w,
                    kind: OwnStoreKind::OwnProp,
                },
            );
            emit_void(&mut m, b, Op::Return { value: Some(sup) });
        }

        let (entry_fn, entry_p) = add_static_func(&mut m, "entry_driver", 1);
        let eb = entry_of(&m, entry_fn);
        let c_zero = m.consts.intern(Const::Int32(0));
        let c_one = m.consts.intern(Const::Int32(1));
        let empty_arr = m.consts.push_array(vec![c_zero]);

        let view_base = emit(
            &mut m,
            eb,
            Op::TryGetGlobal {
                name: s_view_base,
                default: None,
            },
        );
        let c_ph_k = m.consts.intern(Const::String(s_phi_helper));
        let c_ph_m = m.consts.intern(Const::method_ref(phi_helper_fn));
        let pe_arr = m.consts.push_array(vec![c_ph_k, c_ph_m, c_one]);
        let phi_esc_cls = emit(
            &mut m,
            eb,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: phi_esc_ctor,
                heritage: Some(view_base),
                members: pe_arr,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );
        let phi_esc_site = inst_of(&m, phi_esc_cls);

        let c_other_k = m.consts.intern(Const::String(s_other));
        let c_other_s = m.consts.intern(Const::method_ref_with_kind(
            other_setter_fn,
            LitMethodKind::Setter,
        ));
        let se_arr = m.consts.push_array(vec![c_other_k, c_other_s, c_one]);
        let setter_esc_cls = emit(
            &mut m,
            eb,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: setter_esc_ctor,
                heritage: Some(view_base),
                members: se_arr,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );
        let setter_esc_site = inst_of(&m, setter_esc_cls);

        let clean_ctrl_cls = emit(
            &mut m,
            eb,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: clean_ctrl_ctor,
                heritage: Some(view_base),
                members: empty_arr,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );
        let clean_ctrl_site = inst_of(&m, clean_ctrl_cls);

        let empty_shape = m.consts.push_object([]);
        let dummy_obj = emit(&mut m, eb, Op::AllocObject { shape: empty_shape });

        let emit_slot_get_call = |m: &mut erek_ir::Module,
                                  b: erek_ir::BlockId,
                                  recv: erek_ir::ValueId,
                                  slot_sym: erek_ir::Sym,
                                  gets: &mut Vec<(FuncId, InstId, erek_ir::ValueId, InstId)>|
         -> InstId {
            let w = emit(
                m,
                b,
                Op::LoadProp {
                    object: recv,
                    name: slot_sym,
                },
            );
            let get_cal = emit(
                m,
                b,
                Op::LoadProp {
                    object: w,
                    name: s_get,
                },
            );
            let f = emit(
                m,
                b,
                Op::Call {
                    callee: get_cal,
                    this: Some(w),
                    args: vec![],
                    kind: CallKind::Dynamic,
                },
            );
            gets.push((entry_fn, inst_of(m, get_cal), w, inst_of(m, f)));
            emit_inst(
                m,
                b,
                Op::Call {
                    callee: f,
                    this: None,
                    args: vec![],
                    kind: CallKind::Dynamic,
                },
            )
        };

        let pe_inst = emit(
            &mut m,
            eb,
            Op::Call {
                callee: phi_esc_cls,
                this: None,
                args: vec![entry_p[3], dummy_obj],
                kind: CallKind::New,
            },
        );
        let post_phi_esc_call =
            emit_slot_get_call(&mut m, eb, pe_inst, s_phi_esc_wrap, &mut wrapper_gets);

        let se_inst = emit(
            &mut m,
            eb,
            Op::Call {
                callee: setter_esc_cls,
                this: None,
                args: vec![],
                kind: CallKind::New,
            },
        );
        let post_setter_esc_call =
            emit_slot_get_call(&mut m, eb, se_inst, s_setter_esc_wrap, &mut wrapper_gets);

        let cc_inst = emit(
            &mut m,
            eb,
            Op::Call {
                callee: clean_ctrl_cls,
                this: None,
                args: vec![],
                kind: CallKind::New,
            },
        );
        let clean_ctrl_call =
            emit_slot_get_call(&mut m, eb, cc_inst, s_control_wrap, &mut wrapper_gets);

        emit_void(&mut m, eb, Op::Return { value: None });
        let rep = verify_module(&m);
        assert!(rep.is_ok(), "{rep:?}");

        let links = ModuleLinkTable::build(&m);
        let lex_env = StaticLexEnvIndex::build(&m, &links);
        let coroutines = CoroutineIndex::build(&m);
        let mut reactive =
            ReactiveModelIndex::from_es_accessors_with_links_and_lex_env(&m, &links, &lex_env);
        reactive
            .reactive_view_classes
            .extend([phi_esc_site, setter_esc_site, clean_ctrl_site]);
        reactive.view_related_funcs.extend([
            phi_esc_ctor,
            phi_helper_fn,
            setter_esc_ctor,
            other_setter_fn,
            clean_ctrl_ctor,
        ]);
        // Even if `"other"` were certified free of SDK base setters, `SetterEscapePage`
        // declares an internal `set other(v)` that MUST still be caught!
        reactive.reactive_view_setter_free_props.insert(s_other);
        for (func_id, w_iid, init_v) in wrappers {
            reactive.wrapper_calls.insert(
                w_iid,
                WrapperCallSite {
                    func: func_id,
                    kind: ReactiveWrapperKind::ObservedLocal,
                    init_arg: Some(init_v),
                    channel_domain: None,
                    channel_key_val: None,
                    channel_key: None,
                    channel_two_way: false,
                },
            );
        }
        for (func_id, load_iid, recv_w, call_iid) in wrapper_gets {
            reactive.wrapper_method_calls.insert(
                call_iid,
                WrapperMethodSite {
                    func: func_id,
                    load_inst: load_iid,
                    recv: recv_w,
                    op: WrapperMethodOp::Get,
                },
            );
        }
        reactive.rebuild_derived_tables();

        let base_cg = CallGraph::build_with_reactive(&m, &links, &reactive);
        let closed = ClosedDispatchIndex::build_with_reactive(
            &m,
            &links,
            &lex_env,
            &coroutines,
            &reactive,
            &base_cg,
            &NoAliasOracle,
            None,
            false,
        );

        assert!(closed.is_call_closed(clean_ctrl_call));
        assert_eq!(
            closed.resolved_callees(clean_ctrl_call),
            Some([fn_a].as_slice())
        );

        for (label, open_call) in [
            ("phiHelper pre-init read", phi_helper_read_call),
            ("post-ctor phi-escaped slot", post_phi_esc_call),
            ("inline setter pre-init read", setter_pre_read_call),
            ("post-ctor setter-escaped slot", post_setter_esc_call),
        ] {
            assert!(
                !closed.is_call_closed(open_call),
                "{label} ({open_call:?}) must NOT close to fnA"
            );
            assert_eq!(closed.resolved_callees(open_call), None);
        }
    }

    // ── Module B: in-constructor `this.__mutInCtorWrap.set(unknownParam)`
    //              must invalidate `wrapper_prov` for both direct `.get()` and bridged getter (`#97`) ──
    {
        let mut m = mk_module();
        let (fn_a, _) = add_static_func(&mut m, "fnA", 0);
        {
            let b = entry_of(&m, fn_a);
            emit_void(&mut m, b, Op::Return { value: None });
        }

        let s_view_base = intern(&mut m, "SdkReactiveBase");
        let s_state_cell = intern(&mut m, "ReactiveStateCell");
        let s_get = intern(&mut m, "get");
        let s_set = intern(&mut m, "set");
        let s_mut_wrap = intern(&mut m, "__mutInCtorWrap");
        let s_mut_prop = intern(&mut m, "mutProp");

        let (mut_getter_fn, mg_p) = add_static_func(&mut m, "get_mutProp", 0);
        m.func_mut(mut_getter_fn).unwrap().kind = erek_ir::FunctionKind::Getter;
        let (mg_w, mg_get_load, mg_get_call) = {
            let b = entry_of(&m, mut_getter_fn);
            let w = emit(
                &mut m,
                b,
                Op::LoadProp {
                    object: mg_p[2],
                    name: s_mut_wrap,
                },
            );
            let get_cal = emit(
                &mut m,
                b,
                Op::LoadProp {
                    object: w,
                    name: s_get,
                },
            );
            let val = emit(
                &mut m,
                b,
                Op::Call {
                    callee: get_cal,
                    this: Some(w),
                    args: vec![],
                    kind: CallKind::Dynamic,
                },
            );
            emit_void(&mut m, b, Op::Return { value: Some(val) });
            (w, inst_of(&m, get_cal), inst_of(&m, val))
        };

        let (mut_page_ctor, mp_p) = add_static_func(&mut m, "MutInCtorPage", 1);
        let (w_mut_iid, w_mut_init, ctor_recv_w, ctor_set_load, ctor_set_call) = {
            let b = entry_of(&m, mut_page_ctor);
            let sup = emit(
                &mut m,
                b,
                Op::Call {
                    callee: mp_p[0],
                    this: None,
                    args: vec![],
                    kind: CallKind::Super,
                },
            );
            let cell_ctor = emit(
                &mut m,
                b,
                Op::TryGetGlobal {
                    name: s_state_cell,
                    default: None,
                },
            );
            let init = closure_of(&mut m, b, fn_a);
            let w = emit(
                &mut m,
                b,
                Op::Call {
                    callee: cell_ctor,
                    this: None,
                    args: vec![init],
                    kind: CallKind::New,
                },
            );
            emit_void(
                &mut m,
                b,
                Op::StoreOwnPropName {
                    object: sup,
                    name: s_mut_wrap,
                    value: w,
                    kind: OwnStoreKind::OwnProp,
                },
            );
            // In-constructor mutation via `this.__mutInCtorWrap.set(unknownParam)`:
            let loaded_w = emit(
                &mut m,
                b,
                Op::LoadProp {
                    object: sup,
                    name: s_mut_wrap,
                },
            );
            let set_cal = emit(
                &mut m,
                b,
                Op::LoadProp {
                    object: loaded_w,
                    name: s_set,
                },
            );
            let set_res = emit(
                &mut m,
                b,
                Op::Call {
                    callee: set_cal,
                    this: Some(loaded_w),
                    args: vec![mp_p[3]],
                    kind: CallKind::Dynamic,
                },
            );
            emit_void(&mut m, b, Op::Return { value: Some(sup) });
            (
                inst_of(&m, w),
                init,
                loaded_w,
                inst_of(&m, set_cal),
                inst_of(&m, set_res),
            )
        };

        let (entry_fn, entry_p) = add_static_func(&mut m, "entry_driver", 1);
        let eb = entry_of(&m, entry_fn);
        let c_one = m.consts.intern(Const::Int32(1));
        let c_mp_k = m.consts.intern(Const::String(s_mut_prop));
        let c_mp_g = m.consts.intern(Const::method_ref_with_kind(
            mut_getter_fn,
            LitMethodKind::Getter,
        ));
        let mp_arr = m.consts.push_array(vec![c_mp_k, c_mp_g, c_one]);

        let view_base = emit(
            &mut m,
            eb,
            Op::TryGetGlobal {
                name: s_view_base,
                default: None,
            },
        );
        let mut_page_cls = emit(
            &mut m,
            eb,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: mut_page_ctor,
                heritage: Some(view_base),
                members: mp_arr,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );
        let mut_page_site = inst_of(&m, mut_page_cls);

        let py = emit(
            &mut m,
            eb,
            Op::Call {
                callee: mut_page_cls,
                this: None,
                args: vec![entry_p[3]],
                kind: CallKind::New,
            },
        );
        let py_w = emit(
            &mut m,
            eb,
            Op::LoadProp {
                object: py,
                name: s_mut_wrap,
            },
        );
        let py_get_cal = emit(
            &mut m,
            eb,
            Op::LoadProp {
                object: py_w,
                name: s_get,
            },
        );
        let py_f = emit(
            &mut m,
            eb,
            Op::Call {
                callee: py_get_cal,
                this: Some(py_w),
                args: vec![],
                kind: CallKind::Dynamic,
            },
        );
        let direct_wrap_get_call = emit_inst(
            &mut m,
            eb,
            Op::Call {
                callee: py_f,
                this: None,
                args: vec![],
                kind: CallKind::Dynamic,
            },
        );

        let bridged_f = emit(
            &mut m,
            eb,
            Op::LoadProp {
                object: py,
                name: s_mut_prop,
            },
        );
        let bridged_mut_prop_call = emit_inst(
            &mut m,
            eb,
            Op::Call {
                callee: bridged_f,
                this: None,
                args: vec![],
                kind: CallKind::Dynamic,
            },
        );

        emit_void(&mut m, eb, Op::Return { value: None });
        let rep = verify_module(&m);
        assert!(rep.is_ok(), "{rep:?}");

        let links = ModuleLinkTable::build(&m);
        let lex_env = StaticLexEnvIndex::build(&m, &links);
        let coroutines = CoroutineIndex::build(&m);
        let mut reactive =
            ReactiveModelIndex::from_es_accessors_with_links_and_lex_env(&m, &links, &lex_env);
        reactive.reactive_view_classes.insert(mut_page_site);
        reactive
            .view_related_funcs
            .extend([mut_page_ctor, mut_getter_fn]);
        reactive.bridges_by_class.insert(
            mut_page_site,
            vec![ReactiveAccessorBridge {
                class_site: mut_page_site,
                prop: s_mut_prop,
                backing_prop: s_mut_wrap,
                getter: mut_getter_fn,
                setter: None,
                unwraps_observed: false,
            }],
        );
        reactive.wrapper_calls.insert(
            w_mut_iid,
            WrapperCallSite {
                func: mut_page_ctor,
                kind: ReactiveWrapperKind::ObservedLocal,
                init_arg: Some(w_mut_init),
                channel_domain: None,
                channel_key_val: None,
                channel_key: None,
                channel_two_way: false,
            },
        );
        reactive.wrapper_method_calls.insert(
            mg_get_call,
            WrapperMethodSite {
                func: mut_getter_fn,
                load_inst: mg_get_load,
                recv: mg_w,
                op: WrapperMethodOp::Get,
            },
        );
        reactive.wrapper_method_calls.insert(
            ctor_set_call,
            WrapperMethodSite {
                func: mut_page_ctor,
                load_inst: ctor_set_load,
                recv: ctor_recv_w,
                op: WrapperMethodOp::Set(mp_p[3]),
            },
        );
        reactive.wrapper_method_calls.insert(
            inst_of(&m, py_f),
            WrapperMethodSite {
                func: entry_fn,
                load_inst: inst_of(&m, py_get_cal),
                recv: py_w,
                op: WrapperMethodOp::Get,
            },
        );
        reactive.rebuild_derived_tables();

        let base_cg = CallGraph::build_with_reactive(&m, &links, &reactive);
        let closed = ClosedDispatchIndex::build_with_reactive(
            &m,
            &links,
            &lex_env,
            &coroutines,
            &reactive,
            &base_cg,
            &NoAliasOracle,
            None,
            false,
        );

        for (label, open_call) in [
            ("direct py.__mutInCtorWrap.get()()", direct_wrap_get_call),
            ("bridged py.mutProp()", bridged_mut_prop_call),
        ] {
            assert!(
                !closed.is_call_closed(open_call),
                "{label} ({open_call:?}) must NOT close to initial fnA after in-ctor .set(unknownParam)"
            );
            assert_eq!(closed.resolved_callees(open_call), None);
        }
    }
}

#[test]
fn provide_consume_poison_persists_on_both_provider_and_consumer_across_rounds() {
    use erek_analysis::callgraph::{
        ContextProvideSite, ReactiveWrapperKind, WrapperCallSite, WrapperMethodOp,
        WrapperMethodSite,
    };
    use erek_analysis::control::CoroutineIndex;
    use erek_analysis::dataflow::lex_env::StaticLexEnvIndex;
    use erek_ir::OwnStoreKind;

    let mut m = mk_module();
    let mk_noop = |m: &mut erek_ir::Module, name: &str| -> FuncId {
        let (f, _) = add_static_func(m, name, 0);
        let b = entry_of(m, f);
        emit_void(m, b, Op::Return { value: None });
        f
    };
    let fn_a = mk_noop(&mut m, "fnA");
    let fn_clean = mk_noop(&mut m, "fnClean");

    let s_view_base = intern(&mut m, "SdkReactiveBase");
    let s_state_cell = intern(&mut m, "ReactiveStateCell");
    let s_add_prov = intern(&mut m, "addProvidedVar");
    let s_init_cons = intern(&mut m, "initializeConsume");
    let s_get = intern(&mut m, "get");
    let s_set = intern(&mut m, "set");

    let s_shared_chan = intern(&mut m, "sharedChan");
    let s_clean_chan = intern(&mut m, "cleanChan");

    let s_prov_wrap = intern(&mut m, "__provWrap");
    let s_prov_prop = intern(&mut m, "provProp");
    let s_clean_prov_wrap = intern(&mut m, "__cleanProvWrap");
    let s_clean_prov_prop = intern(&mut m, "cleanProvProp");

    let s_cons_wrap = intern(&mut m, "__consWrap");
    let s_cons_prop = intern(&mut m, "consProp");
    let s_clean_cons_wrap = intern(&mut m, "__cleanConsWrap");
    let s_clean_cons_prop = intern(&mut m, "cleanConsProp");
    let s_child_mutate = intern(&mut m, "childMutate");

    let mut wrapper_gets: Vec<(FuncId, InstId, erek_ir::ValueId, InstId)> = Vec::new();
    let mk_bridge_getter = |m: &mut erek_ir::Module,
                            name: &str,
                            backing_sym: erek_ir::Sym,
                            gets: &mut Vec<(FuncId, InstId, erek_ir::ValueId, InstId)>|
     -> FuncId {
        let (gf, gp) = add_static_func(m, name, 0);
        m.func_mut(gf).unwrap().kind = erek_ir::FunctionKind::Getter;
        let b = entry_of(m, gf);
        let w = emit(
            m,
            b,
            Op::LoadProp {
                object: gp[2],
                name: backing_sym,
            },
        );
        let get_cal = emit(
            m,
            b,
            Op::LoadProp {
                object: w,
                name: s_get,
            },
        );
        let v = emit(
            m,
            b,
            Op::Call {
                callee: get_cal,
                this: Some(w),
                args: vec![],
                kind: CallKind::Dynamic,
            },
        );
        gets.push((gf, inst_of(m, get_cal), w, inst_of(m, v)));
        emit_void(m, b, Op::Return { value: Some(v) });
        gf
    };

    let g_prov = mk_bridge_getter(&mut m, "get_provProp", s_prov_wrap, &mut wrapper_gets);
    let g_clean_prov = mk_bridge_getter(
        &mut m,
        "get_cleanProvProp",
        s_clean_prov_wrap,
        &mut wrapper_gets,
    );
    let g_cons = mk_bridge_getter(&mut m, "get_consProp", s_cons_wrap, &mut wrapper_gets);
    let g_clean_cons = mk_bridge_getter(
        &mut m,
        "get_cleanConsProp",
        s_clean_cons_wrap,
        &mut wrapper_gets,
    );

    // `ParentPage` constructor: provides `"sharedChan"` (`w_prov` -> `fnA`) and `"cleanChan"` (`w_clean_prov` -> `fnClean`).
    let (parent_ctor, pp) = add_static_func(&mut m, "ParentPage", 0);
    let (
        w_prov_iid,
        w_prov_val,
        w_prov_init,
        prov_shared_iid,
        w_clean_prov_iid,
        w_clean_prov_val,
        w_clean_init,
        prov_clean_iid,
    ) = {
        let b = entry_of(&m, parent_ctor);
        let sup = emit(
            &mut m,
            b,
            Op::Call {
                callee: pp[0],
                this: None,
                args: vec![],
                kind: CallKind::Super,
            },
        );
        let cell_ctor = emit(
            &mut m,
            b,
            Op::TryGetGlobal {
                name: s_state_cell,
                default: None,
            },
        );

        let init_a = closure_of(&mut m, b, fn_a);
        let w_prov = emit(
            &mut m,
            b,
            Op::Call {
                callee: cell_ctor,
                this: None,
                args: vec![init_a],
                kind: CallKind::New,
            },
        );
        emit_void(
            &mut m,
            b,
            Op::StoreOwnPropName {
                object: sup,
                name: s_prov_wrap,
                value: w_prov,
                kind: OwnStoreKind::OwnProp,
            },
        );
        let ap_cal1 = emit(
            &mut m,
            b,
            Op::LoadProp {
                object: sup,
                name: s_add_prov,
            },
        );
        let shared_str = load_string(&mut m, b, "sharedChan");
        let prov1 = emit_inst(
            &mut m,
            b,
            Op::Call {
                callee: ap_cal1,
                this: Some(sup),
                args: vec![shared_str, w_prov],
                kind: CallKind::Dynamic,
            },
        );

        let init_clean = closure_of(&mut m, b, fn_clean);
        let w_clean = emit(
            &mut m,
            b,
            Op::Call {
                callee: cell_ctor,
                this: None,
                args: vec![init_clean],
                kind: CallKind::New,
            },
        );
        emit_void(
            &mut m,
            b,
            Op::StoreOwnPropName {
                object: sup,
                name: s_clean_prov_wrap,
                value: w_clean,
                kind: OwnStoreKind::OwnProp,
            },
        );
        let ap_cal2 = emit(
            &mut m,
            b,
            Op::LoadProp {
                object: sup,
                name: s_add_prov,
            },
        );
        let clean_str = load_string(&mut m, b, "cleanChan");
        let prov2 = emit_inst(
            &mut m,
            b,
            Op::Call {
                callee: ap_cal2,
                this: Some(sup),
                args: vec![clean_str, w_clean],
                kind: CallKind::Dynamic,
            },
        );

        emit_void(&mut m, b, Op::Return { value: Some(sup) });
        (
            inst_of(&m, w_prov),
            w_prov,
            init_a,
            prov1,
            inst_of(&m, w_clean),
            w_clean,
            init_clean,
            prov2,
        )
    };

    // `ChildPage`: consumes `"sharedChan"` and `"cleanChan"`, and mutates `this.__consWrap.set(unknownParam)` in `childMutate`.
    let (child_ctor, cp) = add_static_func(&mut m, "ChildPage", 0);
    let (w_cons_iid, w_clean_cons_iid) = {
        let b = entry_of(&m, child_ctor);
        let sup = emit(
            &mut m,
            b,
            Op::Call {
                callee: cp[0],
                this: None,
                args: vec![],
                kind: CallKind::Super,
            },
        );
        let ic_cal1 = emit(
            &mut m,
            b,
            Op::LoadProp {
                object: sup,
                name: s_init_cons,
            },
        );
        let shared_str = load_string(&mut m, b, "sharedChan");
        let w_cons = emit(
            &mut m,
            b,
            Op::Call {
                callee: ic_cal1,
                this: Some(sup),
                args: vec![shared_str],
                kind: CallKind::Dynamic,
            },
        );
        emit_void(
            &mut m,
            b,
            Op::StoreOwnPropName {
                object: sup,
                name: s_cons_wrap,
                value: w_cons,
                kind: OwnStoreKind::OwnProp,
            },
        );

        let ic_cal2 = emit(
            &mut m,
            b,
            Op::LoadProp {
                object: sup,
                name: s_init_cons,
            },
        );
        let clean_str = load_string(&mut m, b, "cleanChan");
        let w_clean_cons = emit(
            &mut m,
            b,
            Op::Call {
                callee: ic_cal2,
                this: Some(sup),
                args: vec![clean_str],
                kind: CallKind::Dynamic,
            },
        );
        emit_void(
            &mut m,
            b,
            Op::StoreOwnPropName {
                object: sup,
                name: s_clean_cons_wrap,
                value: w_clean_cons,
                kind: OwnStoreKind::OwnProp,
            },
        );

        emit_void(&mut m, b, Op::Return { value: Some(sup) });
        (inst_of(&m, w_cons), inst_of(&m, w_clean_cons))
    };

    let (child_mutate_fn, cm_p) = add_static_func(&mut m, "childMutate", 1);
    let (cm_recv_w, cm_set_load, cm_set_call) = {
        let b = entry_of(&m, child_mutate_fn);
        let w = emit(
            &mut m,
            b,
            Op::LoadProp {
                object: cm_p[2],
                name: s_cons_wrap,
            },
        );
        let set_cal = emit(
            &mut m,
            b,
            Op::LoadProp {
                object: w,
                name: s_set,
            },
        );
        let set_res = emit(
            &mut m,
            b,
            Op::Call {
                callee: set_cal,
                this: Some(w),
                args: vec![cm_p[3]],
                kind: CallKind::Dynamic,
            },
        );
        emit_void(&mut m, b, Op::Return { value: None });
        (w, inst_of(&m, set_cal), inst_of(&m, set_res))
    };

    let (entry_fn, entry_p) = add_static_func(&mut m, "entry_driver", 1);
    let eb = entry_of(&m, entry_fn);

    let c_two = m.consts.intern(Const::Int32(2));
    let c_three = m.consts.intern(Const::Int32(3));
    let parent_elems = vec![
        m.consts.intern(Const::String(s_prov_prop)),
        m.consts
            .intern(Const::method_ref_with_kind(g_prov, LitMethodKind::Getter)),
        m.consts.intern(Const::String(s_clean_prov_prop)),
        m.consts.intern(Const::method_ref_with_kind(
            g_clean_prov,
            LitMethodKind::Getter,
        )),
        c_two,
    ];
    let parent_arr = m.consts.push_array(parent_elems);
    let child_elems = vec![
        m.consts.intern(Const::String(s_cons_prop)),
        m.consts
            .intern(Const::method_ref_with_kind(g_cons, LitMethodKind::Getter)),
        m.consts.intern(Const::String(s_clean_cons_prop)),
        m.consts.intern(Const::method_ref_with_kind(
            g_clean_cons,
            LitMethodKind::Getter,
        )),
        m.consts.intern(Const::String(s_child_mutate)),
        m.consts.intern(Const::method_ref(child_mutate_fn)),
        c_three,
    ];
    let child_arr = m.consts.push_array(child_elems);

    let view_base = emit(
        &mut m,
        eb,
        Op::TryGetGlobal {
            name: s_view_base,
            default: None,
        },
    );
    let parent_cls = emit(
        &mut m,
        eb,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: parent_ctor,
            heritage: Some(view_base),
            members: parent_arr,
            member_attrs: Vec::new(),
            count: 0,
        })),
    );
    let parent_site = inst_of(&m, parent_cls);

    let child_cls = emit(
        &mut m,
        eb,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: child_ctor,
            heritage: Some(view_base),
            members: child_arr,
            member_attrs: Vec::new(),
            count: 0,
        })),
    );
    let child_site = inst_of(&m, child_cls);

    let parent_inst = emit(
        &mut m,
        eb,
        Op::Call {
            callee: parent_cls,
            this: None,
            args: vec![],
            kind: CallKind::New,
        },
    );
    let child_inst = emit(
        &mut m,
        eb,
        Op::Call {
            callee: child_cls,
            this: None,
            args: vec![],
            kind: CallKind::New,
        },
    );
    let mut_cal = emit(
        &mut m,
        eb,
        Op::LoadProp {
            object: child_inst,
            name: s_child_mutate,
        },
    );
    let _ = emit(
        &mut m,
        eb,
        Op::Call {
            callee: mut_cal,
            this: Some(child_inst),
            args: vec![entry_p[3]],
            kind: CallKind::Dynamic,
        },
    );

    let emit_bridged_and_direct = |m: &mut erek_ir::Module,
                                   b: erek_ir::BlockId,
                                   recv: erek_ir::ValueId,
                                   prop_sym: erek_ir::Sym,
                                   wrap_sym: erek_ir::Sym,
                                   gets: &mut Vec<(FuncId, InstId, erek_ir::ValueId, InstId)>|
     -> (InstId, InstId) {
        let bf = emit(
            m,
            b,
            Op::LoadProp {
                object: recv,
                name: prop_sym,
            },
        );
        let bridged_call = emit_inst(
            m,
            b,
            Op::Call {
                callee: bf,
                this: None,
                args: vec![],
                kind: CallKind::Dynamic,
            },
        );
        let w = emit(
            m,
            b,
            Op::LoadProp {
                object: recv,
                name: wrap_sym,
            },
        );
        let get_cal = emit(
            m,
            b,
            Op::LoadProp {
                object: w,
                name: s_get,
            },
        );
        let df = emit(
            m,
            b,
            Op::Call {
                callee: get_cal,
                this: Some(w),
                args: vec![],
                kind: CallKind::Dynamic,
            },
        );
        gets.push((entry_fn, inst_of(m, get_cal), w, inst_of(m, df)));
        let direct_call = emit_inst(
            m,
            b,
            Op::Call {
                callee: df,
                this: None,
                args: vec![],
                kind: CallKind::Dynamic,
            },
        );
        (bridged_call, direct_call)
    };

    let (parent_poison_bridged, parent_poison_direct) = emit_bridged_and_direct(
        &mut m,
        eb,
        parent_inst,
        s_prov_prop,
        s_prov_wrap,
        &mut wrapper_gets,
    );
    let (child_poison_bridged, child_poison_direct) = emit_bridged_and_direct(
        &mut m,
        eb,
        child_inst,
        s_cons_prop,
        s_cons_wrap,
        &mut wrapper_gets,
    );
    let (parent_clean_bridged, parent_clean_direct) = emit_bridged_and_direct(
        &mut m,
        eb,
        parent_inst,
        s_clean_prov_prop,
        s_clean_prov_wrap,
        &mut wrapper_gets,
    );
    let (child_clean_bridged, child_clean_direct) = emit_bridged_and_direct(
        &mut m,
        eb,
        child_inst,
        s_clean_cons_prop,
        s_clean_cons_wrap,
        &mut wrapper_gets,
    );

    emit_void(&mut m, eb, Op::Return { value: None });
    let rep = verify_module(&m);
    assert!(rep.is_ok(), "{rep:?}");

    let links = ModuleLinkTable::build(&m);
    let lex_env = StaticLexEnvIndex::build(&m, &links);
    let coroutines = CoroutineIndex::build(&m);
    let mut reactive =
        ReactiveModelIndex::from_es_accessors_with_links_and_lex_env(&m, &links, &lex_env);
    reactive
        .reactive_view_classes
        .extend([parent_site, child_site]);
    reactive.view_related_funcs.extend([
        parent_ctor,
        g_prov,
        g_clean_prov,
        child_ctor,
        g_cons,
        g_clean_cons,
        child_mutate_fn,
    ]);
    reactive.bridges_by_class.insert(
        parent_site,
        vec![
            ReactiveAccessorBridge {
                class_site: parent_site,
                prop: s_prov_prop,
                backing_prop: s_prov_wrap,
                getter: g_prov,
                setter: None,
                unwraps_observed: false,
            },
            ReactiveAccessorBridge {
                class_site: parent_site,
                prop: s_clean_prov_prop,
                backing_prop: s_clean_prov_wrap,
                getter: g_clean_prov,
                setter: None,
                unwraps_observed: false,
            },
        ],
    );
    reactive.bridges_by_class.insert(
        child_site,
        vec![
            ReactiveAccessorBridge {
                class_site: child_site,
                prop: s_cons_prop,
                backing_prop: s_cons_wrap,
                getter: g_cons,
                setter: None,
                unwraps_observed: false,
            },
            ReactiveAccessorBridge {
                class_site: child_site,
                prop: s_clean_cons_prop,
                backing_prop: s_clean_cons_wrap,
                getter: g_clean_cons,
                setter: None,
                unwraps_observed: false,
            },
        ],
    );
    reactive.wrapper_calls.insert(
        w_prov_iid,
        WrapperCallSite {
            func: parent_ctor,
            kind: ReactiveWrapperKind::ObservedLocal,
            init_arg: Some(w_prov_init),
            channel_domain: None,
            channel_key_val: None,
            channel_key: None,
            channel_two_way: false,
        },
    );
    reactive.wrapper_calls.insert(
        w_clean_prov_iid,
        WrapperCallSite {
            func: parent_ctor,
            kind: ReactiveWrapperKind::ObservedLocal,
            init_arg: Some(w_clean_init),
            channel_domain: None,
            channel_key_val: None,
            channel_key: None,
            channel_two_way: false,
        },
    );
    reactive.provide_calls_by_inst.insert(
        prov_shared_iid,
        ContextProvideSite {
            call_inst: prov_shared_iid,
            func: parent_ctor,
            alias: s_shared_chan,
            value: w_prov_val,
        },
    );
    reactive.provide_calls_by_inst.insert(
        prov_clean_iid,
        ContextProvideSite {
            call_inst: prov_clean_iid,
            func: parent_ctor,
            alias: s_clean_chan,
            value: w_clean_prov_val,
        },
    );
    reactive.wrapper_calls.insert(
        w_cons_iid,
        WrapperCallSite {
            func: child_ctor,
            kind: ReactiveWrapperKind::ContextConsume {
                alias: s_shared_chan,
            },
            init_arg: None,
            channel_domain: None,
            channel_key_val: None,
            channel_key: None,
            channel_two_way: false,
        },
    );
    reactive.wrapper_calls.insert(
        w_clean_cons_iid,
        WrapperCallSite {
            func: child_ctor,
            kind: ReactiveWrapperKind::ContextConsume {
                alias: s_clean_chan,
            },
            init_arg: None,
            channel_domain: None,
            channel_key_val: None,
            channel_key: None,
            channel_two_way: false,
        },
    );
    for (func_id, load_iid, recv_w, call_iid) in wrapper_gets {
        reactive.wrapper_method_calls.insert(
            call_iid,
            WrapperMethodSite {
                func: func_id,
                load_inst: load_iid,
                recv: recv_w,
                op: WrapperMethodOp::Get,
            },
        );
    }
    reactive.wrapper_method_calls.insert(
        cm_set_call,
        WrapperMethodSite {
            func: child_mutate_fn,
            load_inst: cm_set_load,
            recv: cm_recv_w,
            op: WrapperMethodOp::Set(cm_p[3]),
        },
    );
    reactive.rebuild_derived_tables();

    let base_cg = CallGraph::build_with_reactive(&m, &links, &reactive);
    let closed = ClosedDispatchIndex::build_with_reactive(
        &m,
        &links,
        &lex_env,
        &coroutines,
        &reactive,
        &base_cg,
        &NoAliasOracle,
        None,
        false,
    );

    // Clean `"cleanChan"` control closes on both provider and consumer:
    for clean_call in [
        parent_clean_bridged,
        parent_clean_direct,
        child_clean_bridged,
        child_clean_direct,
    ] {
        assert!(
            closed.is_call_closed(clean_call),
            "clean @Provide/@Consume channel call {clean_call:?} must close"
        );
        assert_eq!(
            closed.resolved_callees(clean_call),
            Some([fn_clean].as_slice())
        );
    }

    // Poisoned `"sharedChan"` MUST remain open on BOTH provider and consumer after stabilization!
    for (label, open_call) in [
        ("provider bridged parent.provProp()", parent_poison_bridged),
        (
            "provider direct parent.__provWrap.get()()",
            parent_poison_direct,
        ),
        ("consumer bridged child.consProp()", child_poison_bridged),
        (
            "consumer direct child.__consWrap.get()()",
            child_poison_direct,
        ),
    ] {
        assert!(
            !closed.is_call_closed(open_call),
            "B1 poisoned @Provide/@Consume {label} ({open_call:?}) must NOT re-close to fnA"
        );
        assert_eq!(closed.resolved_callees(open_call), None);
    }
}

#[test]
fn shared_provider_wrapper_across_aliases_propagates_poison_and_dominates_publication() {
    use erek_analysis::callgraph::{
        ContextProvideSite, ReactiveWrapperKind, WrapperCallSite, WrapperMethodOp,
        WrapperMethodSite,
    };
    use erek_analysis::control::CoroutineIndex;
    use erek_analysis::dataflow::lex_env::StaticLexEnvIndex;
    use erek_ir::OwnStoreKind;

    let mut m = mk_module();
    let mk_noop = |m: &mut erek_ir::Module, name: &str| -> FuncId {
        let (f, _) = add_static_func(m, name, 0);
        let b = entry_of(m, f);
        emit_void(m, b, Op::Return { value: None });
        f
    };
    let fn_shared_init = mk_noop(&mut m, "fnSharedInit");
    let fn_ctrl = mk_noop(&mut m, "fnCtrl");

    let s_view_base = intern(&mut m, "SdkReactiveBase");
    let s_state_cell = intern(&mut m, "ReactiveStateCell");
    let s_add_prov = intern(&mut m, "addProvidedVar");
    let s_init_cons = intern(&mut m, "initializeConsume");
    let s_get = intern(&mut m, "get");
    let s_set = intern(&mut m, "set");

    // Intern `"sharedAliasA"` before `"sharedAliasB"` so `Sym("sharedAliasA") < Sym("sharedAliasB")`
    // in `BTreeMap` iteration order (exact order where `"sharedAliasB"` previously revived `w_shared`).
    let s_alias_a = intern(&mut m, "sharedAliasA");
    let s_alias_b = intern(&mut m, "sharedAliasB");
    let s_alias_ctrl = intern(&mut m, "cleanDualCtrl");

    let s_shared_wrap = intern(&mut m, "__sharedDualWrap");
    let s_shared_prop = intern(&mut m, "sharedDualProp");
    let s_ctrl_prov_wrap = intern(&mut m, "__ctrlProvWrap");
    let s_ctrl_prov_prop = intern(&mut m, "ctrlProvProp");

    let s_cons_a_wrap = intern(&mut m, "__consA");
    let s_cons_a_prop = intern(&mut m, "consAProp");
    let s_mutate_a = intern(&mut m, "mutateA");

    let s_cons_b_wrap = intern(&mut m, "__consB");
    let s_cons_b_prop = intern(&mut m, "consBProp");
    let s_ctrl_cons_wrap = intern(&mut m, "__ctrlCons");
    let s_ctrl_cons_prop = intern(&mut m, "ctrlConsProp");

    let mut wrapper_gets: Vec<(FuncId, InstId, erek_ir::ValueId, InstId)> = Vec::new();
    let mk_bridge_getter = |m: &mut erek_ir::Module,
                            name: &str,
                            backing_sym: erek_ir::Sym,
                            gets: &mut Vec<(FuncId, InstId, erek_ir::ValueId, InstId)>|
     -> FuncId {
        let (gf, gp) = add_static_func(m, name, 0);
        m.func_mut(gf).unwrap().kind = erek_ir::FunctionKind::Getter;
        let b = entry_of(m, gf);
        let w = emit(
            m,
            b,
            Op::LoadProp {
                object: gp[2],
                name: backing_sym,
            },
        );
        let get_cal = emit(
            m,
            b,
            Op::LoadProp {
                object: w,
                name: s_get,
            },
        );
        let v = emit(
            m,
            b,
            Op::Call {
                callee: get_cal,
                this: Some(w),
                args: vec![],
                kind: CallKind::Dynamic,
            },
        );
        gets.push((gf, inst_of(m, get_cal), w, inst_of(m, v)));
        emit_void(m, b, Op::Return { value: Some(v) });
        gf
    };

    let g_shared_parent = mk_bridge_getter(
        &mut m,
        "get_sharedDualProp",
        s_shared_wrap,
        &mut wrapper_gets,
    );
    let g_ctrl_prov = mk_bridge_getter(
        &mut m,
        "get_ctrlProvProp",
        s_ctrl_prov_wrap,
        &mut wrapper_gets,
    );
    let g_cons_a = mk_bridge_getter(&mut m, "get_consAProp", s_cons_a_wrap, &mut wrapper_gets);
    let g_cons_b = mk_bridge_getter(&mut m, "get_consBProp", s_cons_b_wrap, &mut wrapper_gets);
    let g_ctrl_cons = mk_bridge_getter(
        &mut m,
        "get_ctrlConsProp",
        s_ctrl_cons_wrap,
        &mut wrapper_gets,
    );

    // `SharedParentPage` ctor: creates ONE `w_shared` (`fnSharedInit`) and registers it
    // under BOTH `"sharedAliasA"` and `"sharedAliasB"`, plus an independent clean control wrapper.
    let (shared_parent_ctor, spp) = add_static_func(&mut m, "SharedParentPage", 0);
    let (
        w_shared_iid,
        w_shared_val,
        w_shared_init,
        prov_a_iid,
        prov_b_iid,
        w_ctrl_iid,
        w_ctrl_val,
        w_ctrl_init,
        prov_ctrl_iid,
    ) = {
        let b = entry_of(&m, shared_parent_ctor);
        let sup = emit(
            &mut m,
            b,
            Op::Call {
                callee: spp[0],
                this: None,
                args: vec![],
                kind: CallKind::Super,
            },
        );
        let cell_ctor = emit(
            &mut m,
            b,
            Op::TryGetGlobal {
                name: s_state_cell,
                default: None,
            },
        );

        let init_shared = closure_of(&mut m, b, fn_shared_init);
        let w_shared = emit(
            &mut m,
            b,
            Op::Call {
                callee: cell_ctor,
                this: None,
                args: vec![init_shared],
                kind: CallKind::New,
            },
        );
        emit_void(
            &mut m,
            b,
            Op::StoreOwnPropName {
                object: sup,
                name: s_shared_wrap,
                value: w_shared,
                kind: OwnStoreKind::OwnProp,
            },
        );
        let ap_cal_a = emit(
            &mut m,
            b,
            Op::LoadProp {
                object: sup,
                name: s_add_prov,
            },
        );
        let str_a = load_string(&mut m, b, "sharedAliasA");
        let pa = emit_inst(
            &mut m,
            b,
            Op::Call {
                callee: ap_cal_a,
                this: Some(sup),
                args: vec![str_a, w_shared],
                kind: CallKind::Dynamic,
            },
        );
        let ap_cal_b = emit(
            &mut m,
            b,
            Op::LoadProp {
                object: sup,
                name: s_add_prov,
            },
        );
        let str_b = load_string(&mut m, b, "sharedAliasB");
        let pb = emit_inst(
            &mut m,
            b,
            Op::Call {
                callee: ap_cal_b,
                this: Some(sup),
                args: vec![str_b, w_shared],
                kind: CallKind::Dynamic,
            },
        );

        let init_ctrl = closure_of(&mut m, b, fn_ctrl);
        let w_ctrl = emit(
            &mut m,
            b,
            Op::Call {
                callee: cell_ctor,
                this: None,
                args: vec![init_ctrl],
                kind: CallKind::New,
            },
        );
        emit_void(
            &mut m,
            b,
            Op::StoreOwnPropName {
                object: sup,
                name: s_ctrl_prov_wrap,
                value: w_ctrl,
                kind: OwnStoreKind::OwnProp,
            },
        );
        let ap_cal_c = emit(
            &mut m,
            b,
            Op::LoadProp {
                object: sup,
                name: s_add_prov,
            },
        );
        let str_c = load_string(&mut m, b, "cleanDualCtrl");
        let pc = emit_inst(
            &mut m,
            b,
            Op::Call {
                callee: ap_cal_c,
                this: Some(sup),
                args: vec![str_c, w_ctrl],
                kind: CallKind::Dynamic,
            },
        );

        emit_void(&mut m, b, Op::Return { value: Some(sup) });
        (
            inst_of(&m, w_shared),
            w_shared,
            init_shared,
            pa,
            pb,
            inst_of(&m, w_ctrl),
            w_ctrl,
            init_ctrl,
            pc,
        )
    };

    // `ConsumerAPage`: consumes `"sharedAliasA"` and mutates `this.__consA.set(unknownParam)` in `mutateA`.
    let (cons_a_ctor, cap) = add_static_func(&mut m, "ConsumerAPage", 0);
    let w_cons_a_iid = {
        let b = entry_of(&m, cons_a_ctor);
        let sup = emit(
            &mut m,
            b,
            Op::Call {
                callee: cap[0],
                this: None,
                args: vec![],
                kind: CallKind::Super,
            },
        );
        let ic_cal = emit(
            &mut m,
            b,
            Op::LoadProp {
                object: sup,
                name: s_init_cons,
            },
        );
        let str_a = load_string(&mut m, b, "sharedAliasA");
        let w_cons_a = emit(
            &mut m,
            b,
            Op::Call {
                callee: ic_cal,
                this: Some(sup),
                args: vec![str_a],
                kind: CallKind::Dynamic,
            },
        );
        emit_void(
            &mut m,
            b,
            Op::StoreOwnPropName {
                object: sup,
                name: s_cons_a_wrap,
                value: w_cons_a,
                kind: OwnStoreKind::OwnProp,
            },
        );
        emit_void(&mut m, b, Op::Return { value: Some(sup) });
        inst_of(&m, w_cons_a)
    };

    let (mutate_a_fn, map_p) = add_static_func(&mut m, "mutateA", 1);
    let (ma_recv_w, ma_set_load, ma_set_call) = {
        let b = entry_of(&m, mutate_a_fn);
        let w = emit(
            &mut m,
            b,
            Op::LoadProp {
                object: map_p[2],
                name: s_cons_a_wrap,
            },
        );
        let set_cal = emit(
            &mut m,
            b,
            Op::LoadProp {
                object: w,
                name: s_set,
            },
        );
        let set_res = emit(
            &mut m,
            b,
            Op::Call {
                callee: set_cal,
                this: Some(w),
                args: vec![map_p[3]],
                kind: CallKind::Dynamic,
            },
        );
        emit_void(&mut m, b, Op::Return { value: None });
        (w, inst_of(&m, set_cal), inst_of(&m, set_res))
    };

    // `ConsumerBPage`: consumes `"sharedAliasB"` (zero writes!) plus `"cleanDualCtrl"`.
    let (cons_b_ctor, cbp) = add_static_func(&mut m, "ConsumerBPage", 0);
    let (w_cons_b_iid, w_ctrl_cons_iid) = {
        let b = entry_of(&m, cons_b_ctor);
        let sup = emit(
            &mut m,
            b,
            Op::Call {
                callee: cbp[0],
                this: None,
                args: vec![],
                kind: CallKind::Super,
            },
        );
        let ic_cal_b = emit(
            &mut m,
            b,
            Op::LoadProp {
                object: sup,
                name: s_init_cons,
            },
        );
        let str_b = load_string(&mut m, b, "sharedAliasB");
        let w_cons_b = emit(
            &mut m,
            b,
            Op::Call {
                callee: ic_cal_b,
                this: Some(sup),
                args: vec![str_b],
                kind: CallKind::Dynamic,
            },
        );
        emit_void(
            &mut m,
            b,
            Op::StoreOwnPropName {
                object: sup,
                name: s_cons_b_wrap,
                value: w_cons_b,
                kind: OwnStoreKind::OwnProp,
            },
        );

        let ic_cal_c = emit(
            &mut m,
            b,
            Op::LoadProp {
                object: sup,
                name: s_init_cons,
            },
        );
        let str_c = load_string(&mut m, b, "cleanDualCtrl");
        let w_ctrl_cons = emit(
            &mut m,
            b,
            Op::Call {
                callee: ic_cal_c,
                this: Some(sup),
                args: vec![str_c],
                kind: CallKind::Dynamic,
            },
        );
        emit_void(
            &mut m,
            b,
            Op::StoreOwnPropName {
                object: sup,
                name: s_ctrl_cons_wrap,
                value: w_ctrl_cons,
                kind: OwnStoreKind::OwnProp,
            },
        );

        emit_void(&mut m, b, Op::Return { value: Some(sup) });
        (inst_of(&m, w_cons_b), inst_of(&m, w_ctrl_cons))
    };

    let (entry_fn, entry_p) = add_static_func(&mut m, "entry_driver", 1);
    let eb = entry_of(&m, entry_fn);
    let c_two = m.consts.intern(Const::Int32(2));

    let sp_elems = vec![
        m.consts.intern(Const::String(s_shared_prop)),
        m.consts.intern(Const::method_ref_with_kind(
            g_shared_parent,
            LitMethodKind::Getter,
        )),
        m.consts.intern(Const::String(s_ctrl_prov_prop)),
        m.consts.intern(Const::method_ref_with_kind(
            g_ctrl_prov,
            LitMethodKind::Getter,
        )),
        c_two,
    ];
    let sp_arr = m.consts.push_array(sp_elems);

    let ca_elems = vec![
        m.consts.intern(Const::String(s_cons_a_prop)),
        m.consts
            .intern(Const::method_ref_with_kind(g_cons_a, LitMethodKind::Getter)),
        m.consts.intern(Const::String(s_mutate_a)),
        m.consts.intern(Const::method_ref(mutate_a_fn)),
        c_two,
    ];
    let ca_arr = m.consts.push_array(ca_elems);

    let cb_elems = vec![
        m.consts.intern(Const::String(s_cons_b_prop)),
        m.consts
            .intern(Const::method_ref_with_kind(g_cons_b, LitMethodKind::Getter)),
        m.consts.intern(Const::String(s_ctrl_cons_prop)),
        m.consts.intern(Const::method_ref_with_kind(
            g_ctrl_cons,
            LitMethodKind::Getter,
        )),
        c_two,
    ];
    let cb_arr = m.consts.push_array(cb_elems);

    let view_base = emit(
        &mut m,
        eb,
        Op::TryGetGlobal {
            name: s_view_base,
            default: None,
        },
    );
    let sp_cls = emit(
        &mut m,
        eb,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: shared_parent_ctor,
            heritage: Some(view_base),
            members: sp_arr,
            member_attrs: Vec::new(),
            count: 0,
        })),
    );
    let sp_site = inst_of(&m, sp_cls);

    let ca_cls = emit(
        &mut m,
        eb,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: cons_a_ctor,
            heritage: Some(view_base),
            members: ca_arr,
            member_attrs: Vec::new(),
            count: 0,
        })),
    );
    let ca_site = inst_of(&m, ca_cls);

    let cb_cls = emit(
        &mut m,
        eb,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: cons_b_ctor,
            heritage: Some(view_base),
            members: cb_arr,
            member_attrs: Vec::new(),
            count: 0,
        })),
    );
    let cb_site = inst_of(&m, cb_cls);

    let sp_inst = emit(
        &mut m,
        eb,
        Op::Call {
            callee: sp_cls,
            this: None,
            args: vec![],
            kind: CallKind::New,
        },
    );
    let ca_inst = emit(
        &mut m,
        eb,
        Op::Call {
            callee: ca_cls,
            this: None,
            args: vec![],
            kind: CallKind::New,
        },
    );
    let cb_inst = emit(
        &mut m,
        eb,
        Op::Call {
            callee: cb_cls,
            this: None,
            args: vec![],
            kind: CallKind::New,
        },
    );

    let mut_cal = emit(
        &mut m,
        eb,
        Op::LoadProp {
            object: ca_inst,
            name: s_mutate_a,
        },
    );
    let _ = emit(
        &mut m,
        eb,
        Op::Call {
            callee: mut_cal,
            this: Some(ca_inst),
            args: vec![entry_p[3]],
            kind: CallKind::Dynamic,
        },
    );

    let emit_bridged_and_direct = |m: &mut erek_ir::Module,
                                   b: erek_ir::BlockId,
                                   recv: erek_ir::ValueId,
                                   prop_sym: erek_ir::Sym,
                                   wrap_sym: erek_ir::Sym,
                                   gets: &mut Vec<(FuncId, InstId, erek_ir::ValueId, InstId)>|
     -> (InstId, InstId) {
        let bf = emit(
            m,
            b,
            Op::LoadProp {
                object: recv,
                name: prop_sym,
            },
        );
        let bridged_call = emit_inst(
            m,
            b,
            Op::Call {
                callee: bf,
                this: None,
                args: vec![],
                kind: CallKind::Dynamic,
            },
        );
        let w = emit(
            m,
            b,
            Op::LoadProp {
                object: recv,
                name: wrap_sym,
            },
        );
        let get_cal = emit(
            m,
            b,
            Op::LoadProp {
                object: w,
                name: s_get,
            },
        );
        let df = emit(
            m,
            b,
            Op::Call {
                callee: get_cal,
                this: Some(w),
                args: vec![],
                kind: CallKind::Dynamic,
            },
        );
        gets.push((entry_fn, inst_of(m, get_cal), w, inst_of(m, df)));
        let direct_call = emit_inst(
            m,
            b,
            Op::Call {
                callee: df,
                this: None,
                args: vec![],
                kind: CallKind::Dynamic,
            },
        );
        (bridged_call, direct_call)
    };

    let (sp_shared_bridged, sp_shared_direct) = emit_bridged_and_direct(
        &mut m,
        eb,
        sp_inst,
        s_shared_prop,
        s_shared_wrap,
        &mut wrapper_gets,
    );
    let (ca_shared_bridged, ca_shared_direct) = emit_bridged_and_direct(
        &mut m,
        eb,
        ca_inst,
        s_cons_a_prop,
        s_cons_a_wrap,
        &mut wrapper_gets,
    );
    let (cb_shared_bridged, cb_shared_direct) = emit_bridged_and_direct(
        &mut m,
        eb,
        cb_inst,
        s_cons_b_prop,
        s_cons_b_wrap,
        &mut wrapper_gets,
    );
    let (sp_ctrl_bridged, sp_ctrl_direct) = emit_bridged_and_direct(
        &mut m,
        eb,
        sp_inst,
        s_ctrl_prov_prop,
        s_ctrl_prov_wrap,
        &mut wrapper_gets,
    );
    let (cb_ctrl_bridged, cb_ctrl_direct) = emit_bridged_and_direct(
        &mut m,
        eb,
        cb_inst,
        s_ctrl_cons_prop,
        s_ctrl_cons_wrap,
        &mut wrapper_gets,
    );

    emit_void(&mut m, eb, Op::Return { value: None });
    let rep = verify_module(&m);
    assert!(rep.is_ok(), "{rep:?}");

    let links = ModuleLinkTable::build(&m);
    let lex_env = StaticLexEnvIndex::build(&m, &links);
    let coroutines = CoroutineIndex::build(&m);
    let mut reactive =
        ReactiveModelIndex::from_es_accessors_with_links_and_lex_env(&m, &links, &lex_env);
    reactive
        .reactive_view_classes
        .extend([sp_site, ca_site, cb_site]);
    reactive.view_related_funcs.extend([
        shared_parent_ctor,
        g_shared_parent,
        g_ctrl_prov,
        cons_a_ctor,
        g_cons_a,
        mutate_a_fn,
        cons_b_ctor,
        g_cons_b,
        g_ctrl_cons,
    ]);
    reactive.bridges_by_class.insert(
        sp_site,
        vec![
            ReactiveAccessorBridge {
                class_site: sp_site,
                prop: s_shared_prop,
                backing_prop: s_shared_wrap,
                getter: g_shared_parent,
                setter: None,
                unwraps_observed: false,
            },
            ReactiveAccessorBridge {
                class_site: sp_site,
                prop: s_ctrl_prov_prop,
                backing_prop: s_ctrl_prov_wrap,
                getter: g_ctrl_prov,
                setter: None,
                unwraps_observed: false,
            },
        ],
    );
    reactive.bridges_by_class.insert(
        ca_site,
        vec![ReactiveAccessorBridge {
            class_site: ca_site,
            prop: s_cons_a_prop,
            backing_prop: s_cons_a_wrap,
            getter: g_cons_a,
            setter: None,
            unwraps_observed: false,
        }],
    );
    reactive.bridges_by_class.insert(
        cb_site,
        vec![
            ReactiveAccessorBridge {
                class_site: cb_site,
                prop: s_cons_b_prop,
                backing_prop: s_cons_b_wrap,
                getter: g_cons_b,
                setter: None,
                unwraps_observed: false,
            },
            ReactiveAccessorBridge {
                class_site: cb_site,
                prop: s_ctrl_cons_prop,
                backing_prop: s_ctrl_cons_wrap,
                getter: g_ctrl_cons,
                setter: None,
                unwraps_observed: false,
            },
        ],
    );
    for (w_iid, init_v) in [(w_shared_iid, w_shared_init), (w_ctrl_iid, w_ctrl_init)] {
        reactive.wrapper_calls.insert(
            w_iid,
            WrapperCallSite {
                func: shared_parent_ctor,
                kind: ReactiveWrapperKind::ObservedLocal,
                init_arg: Some(init_v),
                channel_domain: None,
                channel_key_val: None,
                channel_key: None,
                channel_two_way: false,
            },
        );
    }
    for (call_iid, alias, val) in [
        (prov_a_iid, s_alias_a, w_shared_val),
        (prov_b_iid, s_alias_b, w_shared_val),
        (prov_ctrl_iid, s_alias_ctrl, w_ctrl_val),
    ] {
        reactive.provide_calls_by_inst.insert(
            call_iid,
            ContextProvideSite {
                call_inst: call_iid,
                func: shared_parent_ctor,
                alias,
                value: val,
            },
        );
    }
    for (w_iid, func_id, alias) in [
        (w_cons_a_iid, cons_a_ctor, s_alias_a),
        (w_cons_b_iid, cons_b_ctor, s_alias_b),
        (w_ctrl_cons_iid, cons_b_ctor, s_alias_ctrl),
    ] {
        reactive.wrapper_calls.insert(
            w_iid,
            WrapperCallSite {
                func: func_id,
                kind: ReactiveWrapperKind::ContextConsume { alias },
                init_arg: None,
                channel_domain: None,
                channel_key_val: None,
                channel_key: None,
                channel_two_way: false,
            },
        );
    }
    for (func_id, load_iid, recv_w, call_iid) in wrapper_gets {
        reactive.wrapper_method_calls.insert(
            call_iid,
            WrapperMethodSite {
                func: func_id,
                load_inst: load_iid,
                recv: recv_w,
                op: WrapperMethodOp::Get,
            },
        );
    }
    reactive.wrapper_method_calls.insert(
        ma_set_call,
        WrapperMethodSite {
            func: mutate_a_fn,
            load_inst: ma_set_load,
            recv: ma_recv_w,
            op: WrapperMethodOp::Set(map_p[3]),
        },
    );
    reactive.rebuild_derived_tables();

    let base_cg = CallGraph::build_with_reactive(&m, &links, &reactive);
    let closed = ClosedDispatchIndex::build_with_reactive(
        &m,
        &links,
        &lex_env,
        &coroutines,
        &reactive,
        &base_cg,
        &NoAliasOracle,
        None,
        false,
    );

    // Clean `"cleanDualCtrl"` control closes on both `SharedParentPage` and `ConsumerBPage`:
    for ctrl_call in [
        sp_ctrl_bridged,
        sp_ctrl_direct,
        cb_ctrl_bridged,
        cb_ctrl_direct,
    ] {
        assert!(
            closed.is_call_closed(ctrl_call),
            "clean control call {ctrl_call:?} must close to fnCtrl"
        );
        assert_eq!(
            closed.resolved_callees(ctrl_call),
            Some([fn_ctrl].as_slice())
        );
    }

    // `w_shared` shared across `"sharedAliasA"` (poisoned by `ConsumerAPage`) and
    // `"sharedAliasB"` (`ConsumerBPage`) MUST stay open on `SharedParentPage`,
    // `ConsumerAPage`, AND `ConsumerBPage` (never revived by `"sharedAliasB"`!):
    for (label, open_call) in [
        ("SharedParentPage.sharedDualProp()", sp_shared_bridged),
        (
            "SharedParentPage.__sharedDualWrap.get()()",
            sp_shared_direct,
        ),
        ("ConsumerAPage.consAProp()", ca_shared_bridged),
        ("ConsumerAPage.__consA.get()()", ca_shared_direct),
        ("ConsumerBPage.consBProp()", cb_shared_bridged),
        ("ConsumerBPage.__consB.get()()", cb_shared_direct),
    ] {
        assert!(
            !closed.is_call_closed(open_call),
            "shared provider wrapper {label} ({open_call:?}) must NOT revive to fnSharedInit"
        );
        assert_eq!(closed.resolved_callees(open_call), None);
    }
}

#[test]
fn reprovided_consumer_and_shared_provider_bidirectional_component_join() {
    use erek_analysis::callgraph::{
        ContextProvideSite, ReactiveWrapperKind, WrapperCallSite, WrapperMethodOp,
        WrapperMethodSite,
    };
    use erek_analysis::control::CoroutineIndex;
    use erek_analysis::dataflow::lex_env::StaticLexEnvIndex;
    use erek_ir::OwnStoreKind;

    let mut m = mk_module();
    let mk_noop = |m: &mut erek_ir::Module, name: &str| -> FuncId {
        let (f, _) = add_static_func(m, name, 0);
        let b = entry_of(m, f);
        emit_void(m, b, Op::Return { value: None });
        f
    };
    let fn_a = mk_noop(&mut m, "fnA");
    let fn_b = mk_noop(&mut m, "fnB");

    let s_view_base = intern(&mut m, "SdkReactiveBase");
    let s_state_cell = intern(&mut m, "ReactiveStateCell");
    let s_add_prov = intern(&mut m, "addProvidedVar");
    let s_init_cons = intern(&mut m, "initializeConsume");
    let s_get = intern(&mut m, "get");
    let s_set = intern(&mut m, "set");

    #[derive(Default)]
    struct TestAcc {
        view_classes: Vec<InstId>,
        view_funcs: Vec<FuncId>,
        bridges: Vec<(InstId, erek_ir::Sym, erek_ir::Sym, FuncId)>,
        wrapper_calls: Vec<(
            InstId,
            FuncId,
            ReactiveWrapperKind,
            Option<erek_ir::ValueId>,
        )>,
        provide_sites: Vec<(InstId, FuncId, erek_ir::Sym, erek_ir::ValueId)>,
        wrapper_gets: Vec<(FuncId, InstId, erek_ir::ValueId, InstId)>,
        wrapper_sets: Vec<(FuncId, InstId, erek_ir::ValueId, InstId, erek_ir::ValueId)>,
    }
    let mut acc = TestAcc::default();

    let mk_bridge_getter = |m: &mut erek_ir::Module,
                            name: &str,
                            backing_sym: erek_ir::Sym,
                            gets: &mut Vec<(FuncId, InstId, erek_ir::ValueId, InstId)>|
     -> FuncId {
        let (gf, gp) = add_static_func(m, name, 0);
        m.func_mut(gf).unwrap().kind = erek_ir::FunctionKind::Getter;
        let b = entry_of(m, gf);
        let w = emit(
            m,
            b,
            Op::LoadProp {
                object: gp[2],
                name: backing_sym,
            },
        );
        let get_cal = emit(
            m,
            b,
            Op::LoadProp {
                object: w,
                name: s_get,
            },
        );
        let v = emit(
            m,
            b,
            Op::Call {
                callee: get_cal,
                this: Some(w),
                args: vec![],
                kind: CallKind::Dynamic,
            },
        );
        gets.push((gf, inst_of(m, get_cal), w, inst_of(m, v)));
        emit_void(m, b, Op::Return { value: Some(v) });
        gf
    };

    let mk_root_provider_ctor = |m: &mut erek_ir::Module,
                                 acc: &mut TestAcc,
                                 cls_name: &str,
                                 prop_name: &str,
                                 wrap_name: &str,
                                 init_fn: FuncId,
                                 aliases: &[&str]|
     -> (FuncId, erek_ir::Sym, erek_ir::Sym, FuncId) {
        let s_prop = intern(m, prop_name);
        let s_wrap = intern(m, wrap_name);
        let getter = mk_bridge_getter(
            m,
            &format!("get_{prop_name}"),
            s_wrap,
            &mut acc.wrapper_gets,
        );
        let (ctor, p) = add_static_func(m, cls_name, 0);
        let b = entry_of(m, ctor);
        let sup = emit(
            m,
            b,
            Op::Call {
                callee: p[0],
                this: None,
                args: vec![],
                kind: CallKind::Super,
            },
        );
        let cell_ctor = emit(
            m,
            b,
            Op::TryGetGlobal {
                name: s_state_cell,
                default: None,
            },
        );
        let init_v = closure_of(m, b, init_fn);
        let w = emit(
            m,
            b,
            Op::Call {
                callee: cell_ctor,
                this: None,
                args: vec![init_v],
                kind: CallKind::New,
            },
        );
        acc.wrapper_calls.push((
            inst_of(m, w),
            ctor,
            ReactiveWrapperKind::ObservedLocal,
            Some(init_v),
        ));
        emit_void(
            m,
            b,
            Op::StoreOwnPropName {
                object: sup,
                name: s_wrap,
                value: w,
                kind: OwnStoreKind::OwnProp,
            },
        );
        for &alias_str in aliases {
            let s_alias = intern(m, alias_str);
            let ap_cal = emit(
                m,
                b,
                Op::LoadProp {
                    object: sup,
                    name: s_add_prov,
                },
            );
            let a_str = load_string(m, b, alias_str);
            let prov_iid = emit_inst(
                m,
                b,
                Op::Call {
                    callee: ap_cal,
                    this: Some(sup),
                    args: vec![a_str, w],
                    kind: CallKind::Dynamic,
                },
            );
            acc.provide_sites.push((prov_iid, ctor, s_alias, w));
        }
        emit_void(m, b, Op::Return { value: Some(sup) });
        acc.view_funcs.extend([ctor, getter]);
        (ctor, s_prop, s_wrap, getter)
    };

    let mk_consumer_ctor = |m: &mut erek_ir::Module,
                            acc: &mut TestAcc,
                            cls_name: &str,
                            prop_name: &str,
                            wrap_name: &str,
                            cons_alias_str: &str,
                            reprov_alias_opt: Option<&str>|
     -> (FuncId, erek_ir::Sym, erek_ir::Sym, FuncId) {
        let s_prop = intern(m, prop_name);
        let s_wrap = intern(m, wrap_name);
        let s_cons_alias = intern(m, cons_alias_str);
        let getter = mk_bridge_getter(
            m,
            &format!("get_{prop_name}"),
            s_wrap,
            &mut acc.wrapper_gets,
        );
        let (ctor, p) = add_static_func(m, cls_name, 0);
        let b = entry_of(m, ctor);
        let sup = emit(
            m,
            b,
            Op::Call {
                callee: p[0],
                this: None,
                args: vec![],
                kind: CallKind::Super,
            },
        );
        let ic_cal = emit(
            m,
            b,
            Op::LoadProp {
                object: sup,
                name: s_init_cons,
            },
        );
        let c_str = load_string(m, b, cons_alias_str);
        let w = emit(
            m,
            b,
            Op::Call {
                callee: ic_cal,
                this: Some(sup),
                args: vec![c_str],
                kind: CallKind::Dynamic,
            },
        );
        acc.wrapper_calls.push((
            inst_of(m, w),
            ctor,
            ReactiveWrapperKind::ContextConsume {
                alias: s_cons_alias,
            },
            None,
        ));
        emit_void(
            m,
            b,
            Op::StoreOwnPropName {
                object: sup,
                name: s_wrap,
                value: w,
                kind: OwnStoreKind::OwnProp,
            },
        );
        if let Some(reprov_str) = reprov_alias_opt {
            let s_reprov = intern(m, reprov_str);
            let ap_cal = emit(
                m,
                b,
                Op::LoadProp {
                    object: sup,
                    name: s_add_prov,
                },
            );
            let r_str = load_string(m, b, reprov_str);
            let prov_iid = emit_inst(
                m,
                b,
                Op::Call {
                    callee: ap_cal,
                    this: Some(sup),
                    args: vec![r_str, w],
                    kind: CallKind::Dynamic,
                },
            );
            acc.provide_sites.push((prov_iid, ctor, s_reprov, w));
        }
        emit_void(m, b, Op::Return { value: Some(sup) });
        acc.view_funcs.extend([ctor, getter]);
        (ctor, s_prop, s_wrap, getter)
    };

    let mk_set_method = |m: &mut erek_ir::Module,
                         acc: &mut TestAcc,
                         fn_name: &str,
                         wrap_sym: erek_ir::Sym,
                         known_fn: Option<FuncId>|
     -> (erek_ir::Sym, FuncId) {
        let s_m = intern(m, fn_name);
        let (mf, mp) = add_static_func(m, fn_name, if known_fn.is_none() { 1 } else { 0 });
        let b = entry_of(m, mf);
        let w = emit(
            m,
            b,
            Op::LoadProp {
                object: mp[2],
                name: wrap_sym,
            },
        );
        let set_cal = emit(
            m,
            b,
            Op::LoadProp {
                object: w,
                name: s_set,
            },
        );
        let val_v = match known_fn {
            Some(kf) => closure_of(m, b, kf),
            None => mp[3],
        };
        let set_res = emit(
            m,
            b,
            Op::Call {
                callee: set_cal,
                this: Some(w),
                args: vec![val_v],
                kind: CallKind::Dynamic,
            },
        );
        emit_void(m, b, Op::Return { value: None });
        acc.wrapper_sets
            .push((mf, inst_of(m, set_cal), w, inst_of(m, set_res), val_v));
        acc.view_funcs.push(mf);
        (s_m, mf)
    };

    let root_p1 = mk_root_provider_ctor(
        &mut m,
        &mut acc,
        "RootProv",
        "rootP1Prop",
        "__rootP1Wrap",
        fn_a,
        &["reprovA"],
    );
    let peer_c1 = mk_consumer_ctor(
        &mut m,
        &mut acc,
        "PeerConsA",
        "peerC1Prop",
        "__peerC1Wrap",
        "reprovA",
        None,
    );
    let relay_1 = mk_consumer_ctor(
        &mut m,
        &mut acc,
        "RelayPage",
        "relay1Prop",
        "__relay1Wrap",
        "reprovA",
        Some("reprovB"),
    );
    let leaf_c1 = mk_consumer_ctor(
        &mut m,
        &mut acc,
        "LeafConsB",
        "leafC1Prop",
        "__leafC1Wrap",
        "reprovB",
        None,
    );
    let leaf_c1_mut = mk_set_method(&mut m, &mut acc, "mutateLeaf1", leaf_c1.2, None);

    let root_p2 = mk_root_provider_ctor(
        &mut m,
        &mut acc,
        "RootProv2",
        "rootP2Prop",
        "__rootP2Wrap",
        fn_a,
        &["reprovCleanA"],
    );
    let peer_c2 = mk_consumer_ctor(
        &mut m,
        &mut acc,
        "PeerConsA2",
        "peerC2Prop",
        "__peerC2Wrap",
        "reprovCleanA",
        None,
    );
    let relay_2 = mk_consumer_ctor(
        &mut m,
        &mut acc,
        "RelayPage2",
        "relay2Prop",
        "__relay2Wrap",
        "reprovCleanA",
        Some("reprovCleanB"),
    );
    let leaf_c2 = mk_consumer_ctor(
        &mut m,
        &mut acc,
        "LeafConsB2",
        "leafC2Prop",
        "__leafC2Wrap",
        "reprovCleanB",
        None,
    );
    let leaf_c2_mut = mk_set_method(&mut m, &mut acc, "mutateLeaf2", leaf_c2.2, Some(fn_b));

    // Symmetric A-side unknown write (`A -> B` poison propagation):
    // `RootProvAOpen -> reprovAOpen -> { PeerConsAOpen (unknown .set), RelayPageAOpen (-> reprovBOpen) } -> LeafConsBOpen`
    let root_p1_a = mk_root_provider_ctor(
        &mut m,
        &mut acc,
        "RootProvAOpen",
        "rootP1AProp",
        "__rootP1AWrap",
        fn_a,
        &["reprovAOpen"],
    );
    let peer_c1_a = mk_consumer_ctor(
        &mut m,
        &mut acc,
        "PeerConsAOpen",
        "peerC1AProp",
        "__peerC1AWrap",
        "reprovAOpen",
        None,
    );
    let peer_c1_a_mut = mk_set_method(&mut m, &mut acc, "mutatePeerA1", peer_c1_a.2, None);
    let relay_1_a = mk_consumer_ctor(
        &mut m,
        &mut acc,
        "RelayPageAOpen",
        "relay1AProp",
        "__relay1AWrap",
        "reprovAOpen",
        Some("reprovBOpen"),
    );
    let leaf_c1_a = mk_consumer_ctor(
        &mut m,
        &mut acc,
        "LeafConsBOpen",
        "leafC1AProp",
        "__leafC1AWrap",
        "reprovBOpen",
        None,
    );

    // Symmetric A-side known write (`A -> B` known-callee union `[fnA, fnB]`):
    // `RootProvAKnown -> reprovAKnown -> { PeerConsAKnown (.set(fnB)), RelayPageAKnown (-> reprovBKnown) } -> LeafConsBKnown`
    let root_p2_a = mk_root_provider_ctor(
        &mut m,
        &mut acc,
        "RootProvAKnown",
        "rootP2AProp",
        "__rootP2AWrap",
        fn_a,
        &["reprovAKnown"],
    );
    let peer_c2_a = mk_consumer_ctor(
        &mut m,
        &mut acc,
        "PeerConsAKnown",
        "peerC2AProp",
        "__peerC2AWrap",
        "reprovAKnown",
        None,
    );
    let peer_c2_a_mut = mk_set_method(&mut m, &mut acc, "mutatePeerA2", peer_c2_a.2, Some(fn_b));
    let relay_2_a = mk_consumer_ctor(
        &mut m,
        &mut acc,
        "RelayPageAKnown",
        "relay2AProp",
        "__relay2AWrap",
        "reprovAKnown",
        Some("reprovBKnown"),
    );
    let leaf_c2_a = mk_consumer_ctor(
        &mut m,
        &mut acc,
        "LeafConsBKnown",
        "leafC2AProp",
        "__leafC2AWrap",
        "reprovBKnown",
        None,
    );

    let _ = intern(&mut m, "knownAliasA");
    let _ = intern(&mut m, "knownAliasB");
    let shared_kp = mk_root_provider_ctor(
        &mut m,
        &mut acc,
        "SharedKnownParent",
        "sharedKnownProp",
        "__sharedKnownWrap",
        fn_a,
        &["knownAliasA", "knownAliasB"],
    );
    let known_ca = mk_consumer_ctor(
        &mut m,
        &mut acc,
        "KnownConsA",
        "kconsAProp",
        "__kconsA",
        "knownAliasA",
        None,
    );
    let known_ca_mut = mk_set_method(&mut m, &mut acc, "mutateKnownA", known_ca.2, Some(fn_b));
    let known_cb = mk_consumer_ctor(
        &mut m,
        &mut acc,
        "KnownConsB",
        "kconsBProp",
        "__kconsB",
        "knownAliasB",
        None,
    );

    let (entry_fn, entry_p) = add_static_func(&mut m, "entry_driver", 1);
    let eb = entry_of(&m, entry_fn);
    let view_base = emit(
        &mut m,
        eb,
        Op::TryGetGlobal {
            name: s_view_base,
            default: None,
        },
    );

    let instantiate_and_read =
        |m: &mut erek_ir::Module,
         acc: &mut TestAcc,
         spec: (FuncId, erek_ir::Sym, erek_ir::Sym, FuncId),
         extra_method: Option<((erek_ir::Sym, FuncId), Vec<erek_ir::ValueId>)>|
         -> (InstId, InstId) {
            let (ctor, s_prop, s_wrap, getter) = spec;
            let mut elems = vec![
                m.consts.intern(Const::String(s_prop)),
                m.consts
                    .intern(Const::method_ref_with_kind(getter, LitMethodKind::Getter)),
            ];
            let mut count = 1u32;
            if let Some(((m_sym, m_fn), _)) = &extra_method {
                elems.push(m.consts.intern(Const::String(*m_sym)));
                elems.push(m.consts.intern(Const::method_ref(*m_fn)));
                count += 1;
            }
            elems.push(m.consts.intern(Const::Int32(count)));
            let arr = m.consts.push_array(elems);
            let cls_v = emit(
                m,
                eb,
                Op::DefineClass(Box::new(DefineClassData {
                    ctor,
                    heritage: Some(view_base),
                    members: arr,
                    member_attrs: Vec::new(),
                    count: 0,
                })),
            );
            let cls_site = inst_of(m, cls_v);
            acc.view_classes.push(cls_site);
            acc.bridges.push((cls_site, s_prop, s_wrap, getter));

            let inst_v = emit(
                m,
                eb,
                Op::Call {
                    callee: cls_v,
                    this: None,
                    args: vec![],
                    kind: CallKind::New,
                },
            );
            if let Some(((m_sym, _), m_args)) = extra_method {
                let m_cal = emit(
                    m,
                    eb,
                    Op::LoadProp {
                        object: inst_v,
                        name: m_sym,
                    },
                );
                let _ = emit(
                    m,
                    eb,
                    Op::Call {
                        callee: m_cal,
                        this: Some(inst_v),
                        args: m_args,
                        kind: CallKind::Dynamic,
                    },
                );
            }

            let bf = emit(
                m,
                eb,
                Op::LoadProp {
                    object: inst_v,
                    name: s_prop,
                },
            );
            let bridged_call = emit_inst(
                m,
                eb,
                Op::Call {
                    callee: bf,
                    this: None,
                    args: vec![],
                    kind: CallKind::Dynamic,
                },
            );
            let w = emit(
                m,
                eb,
                Op::LoadProp {
                    object: inst_v,
                    name: s_wrap,
                },
            );
            let get_cal = emit(
                m,
                eb,
                Op::LoadProp {
                    object: w,
                    name: s_get,
                },
            );
            let df = emit(
                m,
                eb,
                Op::Call {
                    callee: get_cal,
                    this: Some(w),
                    args: vec![],
                    kind: CallKind::Dynamic,
                },
            );
            acc.wrapper_gets
                .push((entry_fn, inst_of(m, get_cal), w, inst_of(m, df)));
            let direct_call = emit_inst(
                m,
                eb,
                Op::Call {
                    callee: df,
                    this: None,
                    args: vec![],
                    kind: CallKind::Dynamic,
                },
            );
            (bridged_call, direct_call)
        };

    let (rp1_bridged, rp1_direct) = instantiate_and_read(&mut m, &mut acc, root_p1, None);
    let (pc1_bridged, pc1_direct) = instantiate_and_read(&mut m, &mut acc, peer_c1, None);
    let (rl1_bridged, rl1_direct) = instantiate_and_read(&mut m, &mut acc, relay_1, None);
    let (lc1_bridged, lc1_direct) = instantiate_and_read(
        &mut m,
        &mut acc,
        leaf_c1,
        Some((leaf_c1_mut, vec![entry_p[3]])),
    );

    let (rp2_bridged, rp2_direct) = instantiate_and_read(&mut m, &mut acc, root_p2, None);
    let (pc2_bridged, pc2_direct) = instantiate_and_read(&mut m, &mut acc, peer_c2, None);
    let (rl2_bridged, rl2_direct) = instantiate_and_read(&mut m, &mut acc, relay_2, None);
    let (lc2_bridged, lc2_direct) =
        instantiate_and_read(&mut m, &mut acc, leaf_c2, Some((leaf_c2_mut, vec![])));

    let (rp1a_bridged, rp1a_direct) = instantiate_and_read(&mut m, &mut acc, root_p1_a, None);
    let (pc1a_bridged, pc1a_direct) = instantiate_and_read(
        &mut m,
        &mut acc,
        peer_c1_a,
        Some((peer_c1_a_mut, vec![entry_p[3]])),
    );
    let (rl1a_bridged, rl1a_direct) = instantiate_and_read(&mut m, &mut acc, relay_1_a, None);
    let (lc1a_bridged, lc1a_direct) = instantiate_and_read(&mut m, &mut acc, leaf_c1_a, None);

    let (rp2a_bridged, rp2a_direct) = instantiate_and_read(&mut m, &mut acc, root_p2_a, None);
    let (pc2a_bridged, pc2a_direct) =
        instantiate_and_read(&mut m, &mut acc, peer_c2_a, Some((peer_c2_a_mut, vec![])));
    let (rl2a_bridged, rl2a_direct) = instantiate_and_read(&mut m, &mut acc, relay_2_a, None);
    let (lc2a_bridged, lc2a_direct) = instantiate_and_read(&mut m, &mut acc, leaf_c2_a, None);

    let (skp_bridged, skp_direct) = instantiate_and_read(&mut m, &mut acc, shared_kp, None);
    let (kca_bridged, kca_direct) =
        instantiate_and_read(&mut m, &mut acc, known_ca, Some((known_ca_mut, vec![])));
    let (kcb_bridged, kcb_direct) = instantiate_and_read(&mut m, &mut acc, known_cb, None);

    emit_void(&mut m, eb, Op::Return { value: None });
    let rep = verify_module(&m);
    assert!(rep.is_ok(), "{rep:?}");

    let links = ModuleLinkTable::build(&m);
    let lex_env = StaticLexEnvIndex::build(&m, &links);
    let coroutines = CoroutineIndex::build(&m);
    let mut reactive =
        ReactiveModelIndex::from_es_accessors_with_links_and_lex_env(&m, &links, &lex_env);
    reactive.reactive_view_classes.extend(acc.view_classes);
    reactive.view_related_funcs.extend(acc.view_funcs);
    for (cls_site, prop, backing_prop, getter) in acc.bridges {
        reactive
            .bridges_by_class
            .entry(cls_site)
            .or_default()
            .push(ReactiveAccessorBridge {
                class_site: cls_site,
                prop,
                backing_prop,
                getter,
                setter: None,
                unwraps_observed: false,
            });
    }
    for (w_iid, func, kind, init_arg) in acc.wrapper_calls {
        reactive.wrapper_calls.insert(
            w_iid,
            WrapperCallSite {
                func,
                kind,
                init_arg,
                channel_domain: None,
                channel_key_val: None,
                channel_key: None,
                channel_two_way: false,
            },
        );
    }
    for (call_inst, func, alias, value) in acc.provide_sites {
        reactive.provide_calls_by_inst.insert(
            call_inst,
            ContextProvideSite {
                call_inst,
                func,
                alias,
                value,
            },
        );
    }
    for (func, load_inst, recv, call_iid) in acc.wrapper_gets {
        reactive.wrapper_method_calls.insert(
            call_iid,
            WrapperMethodSite {
                func,
                load_inst,
                recv,
                op: WrapperMethodOp::Get,
            },
        );
    }
    for (func, load_inst, recv, call_iid, val_v) in acc.wrapper_sets {
        reactive.wrapper_method_calls.insert(
            call_iid,
            WrapperMethodSite {
                func,
                load_inst,
                recv,
                op: WrapperMethodOp::Set(val_v),
            },
        );
    }
    reactive.rebuild_derived_tables();

    let base_cg = CallGraph::build_with_reactive(&m, &links, &reactive);
    let closed = ClosedDispatchIndex::build_with_reactive(
        &m,
        &links,
        &lex_env,
        &coroutines,
        &reactive,
        &base_cg,
        &NoAliasOracle,
        None,
        false,
    );

    // 1a. Re-provided consumer poison chains (`B -> A` AND symmetric `A -> B`)
    //     MUST stay open across all 16 call sites!
    for (label, open_call) in [
        ("RootProv.rootP1Prop()", rp1_bridged),
        ("RootProv.__rootP1Wrap.get()()", rp1_direct),
        ("PeerConsA.peerC1Prop()", pc1_bridged),
        ("PeerConsA.__peerC1Wrap.get()()", pc1_direct),
        ("RelayPage.relay1Prop()", rl1_bridged),
        ("RelayPage.__relay1Wrap.get()()", rl1_direct),
        ("LeafConsB.leafC1Prop()", lc1_bridged),
        ("LeafConsB.__leafC1Wrap.get()()", lc1_direct),
        ("RootProvAOpen.rootP1AProp()", rp1a_bridged),
        ("RootProvAOpen.__rootP1AWrap.get()()", rp1a_direct),
        ("PeerConsAOpen.peerC1AProp()", pc1a_bridged),
        ("PeerConsAOpen.__peerC1AWrap.get()()", pc1a_direct),
        ("RelayPageAOpen.relay1AProp()", rl1a_bridged),
        ("RelayPageAOpen.__relay1AWrap.get()()", rl1a_direct),
        ("LeafConsBOpen.leafC1AProp()", lc1a_bridged),
        ("LeafConsBOpen.__leafC1AWrap.get()()", lc1a_direct),
    ] {
        assert!(
            !closed.is_call_closed(open_call),
            "re-provided poisoned component {label} ({open_call:?}) must remain open"
        );
        assert_eq!(closed.resolved_callees(open_call), None);
    }

    // 1b & 2. Both re-provided consumer known-write chains (`B -> A` and symmetric `A -> B`)
    //         AND the shared-provider dual-alias known-write topology (`SharedKnownParent`,
    //         `KnownConsA`, `KnownConsB`) MUST close to `[fnA, fnB]`!
    let mut expected_ab = vec![fn_a, fn_b];
    expected_ab.sort();
    for (label, closed_call) in [
        ("RootProv2.rootP2Prop()", rp2_bridged),
        ("RootProv2.__rootP2Wrap.get()()", rp2_direct),
        ("PeerConsA2.peerC2Prop()", pc2_bridged),
        ("PeerConsA2.__peerC2Wrap.get()()", pc2_direct),
        ("RelayPage2.relay2Prop()", rl2_bridged),
        ("RelayPage2.__relay2Wrap.get()()", rl2_direct),
        ("LeafConsB2.leafC2Prop()", lc2_bridged),
        ("LeafConsB2.__leafC2Wrap.get()()", lc2_direct),
        ("RootProvAKnown.rootP2AProp()", rp2a_bridged),
        ("RootProvAKnown.__rootP2AWrap.get()()", rp2a_direct),
        ("PeerConsAKnown.peerC2AProp()", pc2a_bridged),
        ("PeerConsAKnown.__peerC2AWrap.get()()", pc2a_direct),
        ("RelayPageAKnown.relay2AProp()", rl2a_bridged),
        ("RelayPageAKnown.__relay2AWrap.get()()", rl2a_direct),
        ("LeafConsBKnown.leafC2AProp()", lc2a_bridged),
        ("LeafConsBKnown.__leafC2AWrap.get()()", lc2a_direct),
        ("SharedKnownParent.sharedKnownProp()", skp_bridged),
        ("SharedKnownParent.__sharedKnownWrap.get()()", skp_direct),
        ("KnownConsA.kconsAProp()", kca_bridged),
        ("KnownConsA.__kconsA.get()()", kca_direct),
        ("KnownConsB.kconsBProp()", kcb_bridged),
        ("KnownConsB.__kconsB.get()()", kcb_direct),
    ] {
        assert!(
            closed.is_call_closed(closed_call),
            "bidirectional known-write component {label} ({closed_call:?}) must close to [fnA, fnB]"
        );
        assert_eq!(
            closed.resolved_callees(closed_call),
            Some(expected_ab.as_slice()),
            "{label} must resolve to exact union [fnA, fnB]"
        );
    }
}

#[test]
fn mixed_mapped_and_unmapped_get_lex_var_aliases_and_parent_setter_interference() {
    use erek_analysis::callgraph::{
        ReactiveWrapperKind, WrapperCallSite, WrapperMethodOp, WrapperMethodSite,
    };
    use erek_analysis::control::CoroutineIndex;
    use erek_analysis::dataflow::lex_env::StaticLexEnvIndex;
    use erek_ir::OwnStoreKind;

    // ── Part 1: Mapped `GetLexVar` mixed alias + Parent-ctor setter interference (`ctor_clean_this_all_insts`) ──
    {
        let mut m = mk_module();
        let (fn_a, _) = add_static_func(&mut m, "fnA", 0);
        {
            let b = entry_of(&m, fn_a);
            emit_void(&mut m, b, Op::Return { value: None });
        }

        let s_view_base = intern(&mut m, "SdkReactiveBase");
        let s_state_cell = intern(&mut m, "ReactiveStateCell");
        let s_get = intern(&mut m, "get");
        let s_lex_mapped_wrap = intern(&mut m, "__lexMappedWrap");
        let s_lex_helper = intern(&mut m, "lexHelper");
        let s_parent_hook = intern(&mut m, "parentHook");
        let s_sub_late_wrap = intern(&mut m, "__subLateWrap");
        let s_clean_sub_wrap = intern(&mut m, "__cleanSubWrap");

        let mut wrappers: Vec<(FuncId, InstId, erek_ir::ValueId)> = Vec::new();
        let mut wrapper_gets: Vec<(FuncId, InstId, erek_ir::ValueId, InstId)> = Vec::new();

        // 1a. `MappedLexAliasPage`: `NewLexEnv(1)`, branch 1 `PutLexVar(sup)`, branch 2 `PutLexVar(param_obj)`,
        //     join `v_lex = GetLexVar(0); v_lex.lexHelper(); StoreOwnPropName(sup, "__lexMappedWrap", w)`.
        let (lex_helper_fn, lh_p) = add_static_func(&mut m, "lexHelper", 0);
        let lex_helper_read_call = {
            let b = entry_of(&m, lex_helper_fn);
            let w = emit(
                &mut m,
                b,
                Op::LoadProp {
                    object: lh_p[2],
                    name: s_lex_mapped_wrap,
                },
            );
            let get_cal = emit(
                &mut m,
                b,
                Op::LoadProp {
                    object: w,
                    name: s_get,
                },
            );
            let f = emit(
                &mut m,
                b,
                Op::Call {
                    callee: get_cal,
                    this: Some(w),
                    args: vec![],
                    kind: CallKind::Dynamic,
                },
            );
            wrapper_gets.push((lex_helper_fn, inst_of(&m, get_cal), w, inst_of(&m, f)));
            let call_iid = emit_inst(
                &mut m,
                b,
                Op::Call {
                    callee: f,
                    this: None,
                    args: vec![],
                    kind: CallKind::Dynamic,
                },
            );
            emit_void(&mut m, b, Op::Return { value: None });
            call_iid
        };

        let (mapped_lex_ctor, ml_p) = add_static_func(&mut m, "MappedLexAliasPage", 2);
        {
            let b0 = entry_of(&m, mapped_lex_ctor);
            let b_left = add_block(&mut m, mapped_lex_ctor);
            let b_right = add_block(&mut m, mapped_lex_ctor);
            let b_join = add_block(&mut m, mapped_lex_ctor);

            let _ = emit(
                &mut m,
                b0,
                Op::NewLexEnv {
                    parent: EnvBase::Current,
                    num_vars: 1,
                    kind: LexEnvKind::Plain,
                },
            );
            let sup = emit(
                &mut m,
                b0,
                Op::Call {
                    callee: ml_p[0],
                    this: None,
                    args: vec![],
                    kind: CallKind::Super,
                },
            );
            emit_void(
                &mut m,
                b0,
                Op::CondBranch {
                    cond: ml_p[3],
                    true_dest: b_left,
                    false_dest: b_right,
                },
            );
            link(&mut m, b0, b_left);
            link(&mut m, b0, b_right);

            emit_void(
                &mut m,
                b_left,
                Op::PutLexVar {
                    env: EnvBase::Current,
                    level: 0,
                    slot: 0,
                    value: sup,
                    kind: LexEnvKind::Plain,
                },
            );
            emit_void(&mut m, b_left, Op::Branch { dest: b_join });
            link(&mut m, b_left, b_join);

            emit_void(
                &mut m,
                b_right,
                Op::PutLexVar {
                    env: EnvBase::Current,
                    level: 0,
                    slot: 0,
                    value: ml_p[4],
                    kind: LexEnvKind::Plain,
                },
            );
            emit_void(&mut m, b_right, Op::Branch { dest: b_join });
            link(&mut m, b_right, b_join);

            let v_lex = emit(
                &mut m,
                b_join,
                Op::GetLexVar {
                    env: EnvBase::Current,
                    level: 0,
                    slot: 0,
                    kind: LexEnvKind::Plain,
                },
            );
            let h_cal = emit(
                &mut m,
                b_join,
                Op::LoadProp {
                    object: v_lex,
                    name: s_lex_helper,
                },
            );
            let _ = emit(
                &mut m,
                b_join,
                Op::Call {
                    callee: h_cal,
                    this: Some(v_lex),
                    args: vec![],
                    kind: CallKind::Dynamic,
                },
            );

            let cell_ctor = emit(
                &mut m,
                b_join,
                Op::TryGetGlobal {
                    name: s_state_cell,
                    default: None,
                },
            );
            let init = closure_of(&mut m, b_join, fn_a);
            let w = emit(
                &mut m,
                b_join,
                Op::Call {
                    callee: cell_ctor,
                    this: None,
                    args: vec![init],
                    kind: CallKind::New,
                },
            );
            wrappers.push((mapped_lex_ctor, inst_of(&m, w), init));
            emit_void(
                &mut m,
                b_join,
                Op::StoreOwnPropName {
                    object: sup,
                    name: s_lex_mapped_wrap,
                    value: w,
                    kind: OwnStoreKind::OwnProp,
                },
            );
            emit_void(&mut m, b_join, Op::Return { value: Some(sup) });
        }

        // 1b. Parent-ctor setter interference (`ParentSdkPage` + `SubSdkPage extends ParentSdkPage`):
        //     `ParentSdkPage` defines `set parentHook(v) { this.__subLateWrap.get()(); }` and its
        //     ctor runs `StoreProp(p_sup, "parentHook", 1)`; `SubSdkPage` ctor runs `super()` then
        //     `StoreOwnPropName(s_sup, "__subLateWrap", w)`.
        let (parent_hook_setter, phs_p) = add_static_func(&mut m, "set_parentHook", 1);
        m.func_mut(parent_hook_setter).unwrap().kind = erek_ir::FunctionKind::Setter;
        let parent_setter_early_call = {
            let b = entry_of(&m, parent_hook_setter);
            let w = emit(
                &mut m,
                b,
                Op::LoadProp {
                    object: phs_p[2],
                    name: s_sub_late_wrap,
                },
            );
            let get_cal = emit(
                &mut m,
                b,
                Op::LoadProp {
                    object: w,
                    name: s_get,
                },
            );
            let f = emit(
                &mut m,
                b,
                Op::Call {
                    callee: get_cal,
                    this: Some(w),
                    args: vec![],
                    kind: CallKind::Dynamic,
                },
            );
            wrapper_gets.push((parent_hook_setter, inst_of(&m, get_cal), w, inst_of(&m, f)));
            let call_iid = emit_inst(
                &mut m,
                b,
                Op::Call {
                    callee: f,
                    this: None,
                    args: vec![],
                    kind: CallKind::Dynamic,
                },
            );
            emit_void(&mut m, b, Op::Return { value: None });
            call_iid
        };

        let (parent_sdk_ctor, ps_p) = add_static_func(&mut m, "ParentSdkPage", 0);
        {
            let b = entry_of(&m, parent_sdk_ctor);
            let p_sup = emit(
                &mut m,
                b,
                Op::Call {
                    callee: ps_p[0],
                    this: None,
                    args: vec![],
                    kind: CallKind::Super,
                },
            );
            let c_one = m.consts.intern(Const::Int32(1));
            let one_v = emit(&mut m, b, Op::LoadConst(c_one));
            emit_void(
                &mut m,
                b,
                Op::StoreProp {
                    object: p_sup,
                    name: s_parent_hook,
                    value: one_v,
                },
            );
            emit_void(&mut m, b, Op::Return { value: Some(p_sup) });
        }

        let (sub_sdk_ctor, ss_p) = add_static_func(&mut m, "SubSdkPage", 0);
        {
            let b = entry_of(&m, sub_sdk_ctor);
            let s_sup = emit(
                &mut m,
                b,
                Op::Call {
                    callee: ss_p[0],
                    this: None,
                    args: vec![],
                    kind: CallKind::Super,
                },
            );
            let cell_ctor = emit(
                &mut m,
                b,
                Op::TryGetGlobal {
                    name: s_state_cell,
                    default: None,
                },
            );
            let init = closure_of(&mut m, b, fn_a);
            let w = emit(
                &mut m,
                b,
                Op::Call {
                    callee: cell_ctor,
                    this: None,
                    args: vec![init],
                    kind: CallKind::New,
                },
            );
            wrappers.push((sub_sdk_ctor, inst_of(&m, w), init));
            emit_void(
                &mut m,
                b,
                Op::StoreOwnPropName {
                    object: s_sup,
                    name: s_sub_late_wrap,
                    value: w,
                    kind: OwnStoreKind::OwnProp,
                },
            );
            emit_void(&mut m, b, Op::Return { value: Some(s_sup) });
        }

        // Clean parent+subclass control (`CleanParentSdkPage` + `CleanSubSdkPage`):
        let (clean_parent_ctor, cp_p) = add_static_func(&mut m, "CleanParentSdkPage", 0);
        {
            let b = entry_of(&m, clean_parent_ctor);
            let p_sup = emit(
                &mut m,
                b,
                Op::Call {
                    callee: cp_p[0],
                    this: None,
                    args: vec![],
                    kind: CallKind::Super,
                },
            );
            emit_void(&mut m, b, Op::Return { value: Some(p_sup) });
        }
        let (clean_sub_ctor, cs_p) = add_static_func(&mut m, "CleanSubSdkPage", 0);
        {
            let b = entry_of(&m, clean_sub_ctor);
            let s_sup = emit(
                &mut m,
                b,
                Op::Call {
                    callee: cs_p[0],
                    this: None,
                    args: vec![],
                    kind: CallKind::Super,
                },
            );
            let cell_ctor = emit(
                &mut m,
                b,
                Op::TryGetGlobal {
                    name: s_state_cell,
                    default: None,
                },
            );
            let init = closure_of(&mut m, b, fn_a);
            let w = emit(
                &mut m,
                b,
                Op::Call {
                    callee: cell_ctor,
                    this: None,
                    args: vec![init],
                    kind: CallKind::New,
                },
            );
            wrappers.push((clean_sub_ctor, inst_of(&m, w), init));
            emit_void(
                &mut m,
                b,
                Op::StoreOwnPropName {
                    object: s_sup,
                    name: s_clean_sub_wrap,
                    value: w,
                    kind: OwnStoreKind::OwnProp,
                },
            );
            emit_void(&mut m, b, Op::Return { value: Some(s_sup) });
        }

        let (entry_fn, entry_p) = add_static_func(&mut m, "entry_driver", 1);
        let eb = entry_of(&m, entry_fn);
        let c_zero = m.consts.intern(Const::Int32(0));
        let c_one = m.consts.intern(Const::Int32(1));
        let empty_arr = m.consts.push_array(vec![c_zero]);

        let view_base = emit(
            &mut m,
            eb,
            Op::TryGetGlobal {
                name: s_view_base,
                default: None,
            },
        );
        let ml_elems = vec![
            m.consts.intern(Const::String(s_lex_helper)),
            m.consts.intern(Const::method_ref(lex_helper_fn)),
            c_one,
        ];
        let ml_arr = m.consts.push_array(ml_elems);
        let mapped_lex_cls = emit(
            &mut m,
            eb,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: mapped_lex_ctor,
                heritage: Some(view_base),
                members: ml_arr,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );
        let mapped_lex_site = inst_of(&m, mapped_lex_cls);

        let ps_elems = vec![
            m.consts.intern(Const::String(s_parent_hook)),
            m.consts.intern(Const::method_ref_with_kind(
                parent_hook_setter,
                LitMethodKind::Setter,
            )),
            c_one,
        ];
        let ps_arr = m.consts.push_array(ps_elems);
        let parent_sdk_cls = emit(
            &mut m,
            eb,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: parent_sdk_ctor,
                heritage: Some(view_base),
                members: ps_arr,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );
        let parent_sdk_site = inst_of(&m, parent_sdk_cls);

        let sub_sdk_cls = emit(
            &mut m,
            eb,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: sub_sdk_ctor,
                heritage: Some(parent_sdk_cls),
                members: empty_arr,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );
        let sub_sdk_site = inst_of(&m, sub_sdk_cls);

        let clean_parent_cls = emit(
            &mut m,
            eb,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: clean_parent_ctor,
                heritage: Some(view_base),
                members: empty_arr,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );
        let clean_parent_site = inst_of(&m, clean_parent_cls);
        let clean_sub_cls = emit(
            &mut m,
            eb,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: clean_sub_ctor,
                heritage: Some(clean_parent_cls),
                members: empty_arr,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );
        let clean_sub_site = inst_of(&m, clean_sub_cls);

        let empty_shape = m.consts.push_object([]);
        let dummy_obj = emit(&mut m, eb, Op::AllocObject { shape: empty_shape });

        let emit_slot_get_call = |m: &mut erek_ir::Module,
                                  b: erek_ir::BlockId,
                                  recv: erek_ir::ValueId,
                                  slot_sym: erek_ir::Sym,
                                  gets: &mut Vec<(FuncId, InstId, erek_ir::ValueId, InstId)>|
         -> InstId {
            let w = emit(
                m,
                b,
                Op::LoadProp {
                    object: recv,
                    name: slot_sym,
                },
            );
            let get_cal = emit(
                m,
                b,
                Op::LoadProp {
                    object: w,
                    name: s_get,
                },
            );
            let f = emit(
                m,
                b,
                Op::Call {
                    callee: get_cal,
                    this: Some(w),
                    args: vec![],
                    kind: CallKind::Dynamic,
                },
            );
            gets.push((entry_fn, inst_of(m, get_cal), w, inst_of(m, f)));
            emit_inst(
                m,
                b,
                Op::Call {
                    callee: f,
                    this: None,
                    args: vec![],
                    kind: CallKind::Dynamic,
                },
            )
        };

        let ml_inst = emit(
            &mut m,
            eb,
            Op::Call {
                callee: mapped_lex_cls,
                this: None,
                args: vec![entry_p[3], dummy_obj],
                kind: CallKind::New,
            },
        );
        let post_mapped_lex_call =
            emit_slot_get_call(&mut m, eb, ml_inst, s_lex_mapped_wrap, &mut wrapper_gets);

        let sub_inst = emit(
            &mut m,
            eb,
            Op::Call {
                callee: sub_sdk_cls,
                this: None,
                args: vec![],
                kind: CallKind::New,
            },
        );
        let post_sub_late_call =
            emit_slot_get_call(&mut m, eb, sub_inst, s_sub_late_wrap, &mut wrapper_gets);

        let clean_sub_inst = emit(
            &mut m,
            eb,
            Op::Call {
                callee: clean_sub_cls,
                this: None,
                args: vec![],
                kind: CallKind::New,
            },
        );
        let clean_sub_call = emit_slot_get_call(
            &mut m,
            eb,
            clean_sub_inst,
            s_clean_sub_wrap,
            &mut wrapper_gets,
        );

        emit_void(&mut m, eb, Op::Return { value: None });
        let rep = verify_module(&m);
        assert!(rep.is_ok(), "{rep:?}");

        let links = ModuleLinkTable::build(&m);
        let lex_env = StaticLexEnvIndex::build(&m, &links);
        let coroutines = CoroutineIndex::build(&m);
        let mut reactive =
            ReactiveModelIndex::from_es_accessors_with_links_and_lex_env(&m, &links, &lex_env);
        reactive.reactive_view_classes.extend([
            mapped_lex_site,
            parent_sdk_site,
            sub_sdk_site,
            clean_parent_site,
            clean_sub_site,
        ]);
        reactive.view_related_funcs.extend([
            mapped_lex_ctor,
            lex_helper_fn,
            parent_sdk_ctor,
            parent_hook_setter,
            sub_sdk_ctor,
            clean_parent_ctor,
            clean_sub_ctor,
        ]);
        for (func_id, w_iid, init_v) in wrappers {
            reactive.wrapper_calls.insert(
                w_iid,
                WrapperCallSite {
                    func: func_id,
                    kind: ReactiveWrapperKind::ObservedLocal,
                    init_arg: Some(init_v),
                    channel_domain: None,
                    channel_key_val: None,
                    channel_key: None,
                    channel_two_way: false,
                },
            );
        }
        for (func_id, load_iid, recv_w, call_iid) in wrapper_gets {
            reactive.wrapper_method_calls.insert(
                call_iid,
                WrapperMethodSite {
                    func: func_id,
                    load_inst: load_iid,
                    recv: recv_w,
                    op: WrapperMethodOp::Get,
                },
            );
        }
        reactive.rebuild_derived_tables();

        let base_cg = CallGraph::build_with_reactive(&m, &links, &reactive);
        let closed = ClosedDispatchIndex::build_with_reactive(
            &m,
            &links,
            &lex_env,
            &coroutines,
            &reactive,
            &base_cg,
            &NoAliasOracle,
            None,
            false,
        );

        assert!(closed.is_call_closed(clean_sub_call));
        assert_eq!(
            closed.resolved_callees(clean_sub_call),
            Some([fn_a].as_slice())
        );

        for (label, open_call) in [
            (
                "M1 mapped GetLexVar helper pre-init read",
                lex_helper_read_call,
            ),
            ("M1 mapped GetLexVar post-ctor read", post_mapped_lex_call),
            (
                "M1 parent-ctor setter early read of subclass slot",
                parent_setter_early_call,
            ),
            (
                "M1 post-ctor read after dirty parent ctor",
                post_sub_late_call,
            ),
        ] {
            assert!(
                !closed.is_call_closed(open_call),
                "{label} ({open_call:?}) must NOT close to fnA"
            );
            assert_eq!(closed.resolved_callees(open_call), None);
        }
    }

    // ── Part 2: Unmapped `GetLexVar` mixed alias (`unmapped_lex_put_classes` & `EnvBase::Value` `eids.is_empty()`) ──
    {
        let mut m = mk_module();
        let (fn_a, _) = add_static_func(&mut m, "fnA", 0);
        {
            let b = entry_of(&m, fn_a);
            emit_void(&mut m, b, Op::Return { value: None });
        }

        // Unrelated helper with `EnvBase::Value(param_env)` marks `ClassId(0)` in `unmapped_lex_put_classes`!
        let (unmapped_trigger_fn, ut_p) = add_static_func(&mut m, "unmapped_trigger", 1);
        {
            let b = entry_of(&m, unmapped_trigger_fn);
            let c_one = m.consts.intern(Const::Int32(1));
            let one_v = emit(&mut m, b, Op::LoadConst(c_one));
            emit_void(
                &mut m,
                b,
                Op::PutLexVar {
                    env: EnvBase::Value(ut_p[3]),
                    level: 0,
                    slot: 9,
                    value: one_v,
                    kind: LexEnvKind::Plain,
                },
            );
            emit_void(&mut m, b, Op::Return { value: None });
        }

        let s_view_base = intern(&mut m, "SdkReactiveBase");
        let s_state_cell = intern(&mut m, "ReactiveStateCell");
        let s_get = intern(&mut m, "get");
        let s_unmapped_wrap = intern(&mut m, "__unmappedLexWrap");
        let s_unmapped_helper = intern(&mut m, "unmappedHelper");
        let s_clean_wrap = intern(&mut m, "__cleanInUnmappedModWrap");

        let mut wrappers: Vec<(FuncId, InstId, erek_ir::ValueId)> = Vec::new();
        let mut wrapper_gets: Vec<(FuncId, InstId, erek_ir::ValueId, InstId)> = Vec::new();

        let (unmapped_helper_fn, uh_p) = add_static_func(&mut m, "unmappedHelper", 0);
        let unmapped_helper_read_call = {
            let b = entry_of(&m, unmapped_helper_fn);
            let w = emit(
                &mut m,
                b,
                Op::LoadProp {
                    object: uh_p[2],
                    name: s_unmapped_wrap,
                },
            );
            let get_cal = emit(
                &mut m,
                b,
                Op::LoadProp {
                    object: w,
                    name: s_get,
                },
            );
            let f = emit(
                &mut m,
                b,
                Op::Call {
                    callee: get_cal,
                    this: Some(w),
                    args: vec![],
                    kind: CallKind::Dynamic,
                },
            );
            wrapper_gets.push((unmapped_helper_fn, inst_of(&m, get_cal), w, inst_of(&m, f)));
            let call_iid = emit_inst(
                &mut m,
                b,
                Op::Call {
                    callee: f,
                    this: None,
                    args: vec![],
                    kind: CallKind::Dynamic,
                },
            );
            emit_void(&mut m, b, Op::Return { value: None });
            call_iid
        };

        // `UnmappedLexPage` ctor: under `unmapped_lex_put_classes.contains(&ClassId(0))`,
        // mixes `sup` and `param_obj` in lexical slot `0` and reads via `GetLexVar` before `StoreOwnPropName`.
        let (unmapped_lex_ctor, ul_p) = add_static_func(&mut m, "UnmappedLexPage", 2);
        {
            let b0 = entry_of(&m, unmapped_lex_ctor);
            let b_left = add_block(&mut m, unmapped_lex_ctor);
            let b_right = add_block(&mut m, unmapped_lex_ctor);
            let b_join = add_block(&mut m, unmapped_lex_ctor);

            let _ = emit(
                &mut m,
                b0,
                Op::NewLexEnv {
                    parent: EnvBase::Current,
                    num_vars: 1,
                    kind: LexEnvKind::Plain,
                },
            );
            let sup = emit(
                &mut m,
                b0,
                Op::Call {
                    callee: ul_p[0],
                    this: None,
                    args: vec![],
                    kind: CallKind::Super,
                },
            );
            emit_void(
                &mut m,
                b0,
                Op::CondBranch {
                    cond: ul_p[3],
                    true_dest: b_left,
                    false_dest: b_right,
                },
            );
            link(&mut m, b0, b_left);
            link(&mut m, b0, b_right);

            emit_void(
                &mut m,
                b_left,
                Op::PutLexVar {
                    env: EnvBase::Current,
                    level: 0,
                    slot: 0,
                    value: sup,
                    kind: LexEnvKind::Plain,
                },
            );
            emit_void(&mut m, b_left, Op::Branch { dest: b_join });
            link(&mut m, b_left, b_join);

            emit_void(
                &mut m,
                b_right,
                Op::PutLexVar {
                    env: EnvBase::Current,
                    level: 0,
                    slot: 0,
                    value: ul_p[4],
                    kind: LexEnvKind::Plain,
                },
            );
            emit_void(&mut m, b_right, Op::Branch { dest: b_join });
            link(&mut m, b_right, b_join);

            let v_lex = emit(
                &mut m,
                b_join,
                Op::GetLexVar {
                    env: EnvBase::Current,
                    level: 0,
                    slot: 0,
                    kind: LexEnvKind::Plain,
                },
            );
            let h_cal = emit(
                &mut m,
                b_join,
                Op::LoadProp {
                    object: v_lex,
                    name: s_unmapped_helper,
                },
            );
            let _ = emit(
                &mut m,
                b_join,
                Op::Call {
                    callee: h_cal,
                    this: Some(v_lex),
                    args: vec![],
                    kind: CallKind::Dynamic,
                },
            );

            let cell_ctor = emit(
                &mut m,
                b_join,
                Op::TryGetGlobal {
                    name: s_state_cell,
                    default: None,
                },
            );
            let init = closure_of(&mut m, b_join, fn_a);
            let w = emit(
                &mut m,
                b_join,
                Op::Call {
                    callee: cell_ctor,
                    this: None,
                    args: vec![init],
                    kind: CallKind::New,
                },
            );
            wrappers.push((unmapped_lex_ctor, inst_of(&m, w), init));
            emit_void(
                &mut m,
                b_join,
                Op::StoreOwnPropName {
                    object: sup,
                    name: s_unmapped_wrap,
                    value: w,
                    kind: OwnStoreKind::OwnProp,
                },
            );
            emit_void(&mut m, b_join, Op::Return { value: Some(sup) });
        }

        // Control class in the exact same unmapped-lex `ClassId(0)` module: must STILL close!
        let (clean_mod_ctor, cm_p) = add_static_func(&mut m, "CleanInUnmappedModPage", 0);
        {
            let b = entry_of(&m, clean_mod_ctor);
            let sup = emit(
                &mut m,
                b,
                Op::Call {
                    callee: cm_p[0],
                    this: None,
                    args: vec![],
                    kind: CallKind::Super,
                },
            );
            let cell_ctor = emit(
                &mut m,
                b,
                Op::TryGetGlobal {
                    name: s_state_cell,
                    default: None,
                },
            );
            let init = closure_of(&mut m, b, fn_a);
            let w = emit(
                &mut m,
                b,
                Op::Call {
                    callee: cell_ctor,
                    this: None,
                    args: vec![init],
                    kind: CallKind::New,
                },
            );
            wrappers.push((clean_mod_ctor, inst_of(&m, w), init));
            emit_void(
                &mut m,
                b,
                Op::StoreOwnPropName {
                    object: sup,
                    name: s_clean_wrap,
                    value: w,
                    kind: OwnStoreKind::OwnProp,
                },
            );
            emit_void(&mut m, b, Op::Return { value: Some(sup) });
        }

        let (entry_fn, entry_p) = add_static_func(&mut m, "entry_driver", 1);
        let eb = entry_of(&m, entry_fn);
        let c_zero = m.consts.intern(Const::Int32(0));
        let c_one = m.consts.intern(Const::Int32(1));
        let empty_arr = m.consts.push_array(vec![c_zero]);

        let view_base = emit(
            &mut m,
            eb,
            Op::TryGetGlobal {
                name: s_view_base,
                default: None,
            },
        );
        let ul_elems = vec![
            m.consts.intern(Const::String(s_unmapped_helper)),
            m.consts.intern(Const::method_ref(unmapped_helper_fn)),
            c_one,
        ];
        let ul_arr = m.consts.push_array(ul_elems);
        let unmapped_lex_cls = emit(
            &mut m,
            eb,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: unmapped_lex_ctor,
                heritage: Some(view_base),
                members: ul_arr,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );
        let unmapped_lex_site = inst_of(&m, unmapped_lex_cls);

        let clean_mod_cls = emit(
            &mut m,
            eb,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: clean_mod_ctor,
                heritage: Some(view_base),
                members: empty_arr,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );
        let clean_mod_site = inst_of(&m, clean_mod_cls);

        let empty_shape = m.consts.push_object([]);
        let dummy_obj = emit(&mut m, eb, Op::AllocObject { shape: empty_shape });

        let emit_slot_get_call = |m: &mut erek_ir::Module,
                                  b: erek_ir::BlockId,
                                  recv: erek_ir::ValueId,
                                  slot_sym: erek_ir::Sym,
                                  gets: &mut Vec<(FuncId, InstId, erek_ir::ValueId, InstId)>|
         -> InstId {
            let w = emit(
                m,
                b,
                Op::LoadProp {
                    object: recv,
                    name: slot_sym,
                },
            );
            let get_cal = emit(
                m,
                b,
                Op::LoadProp {
                    object: w,
                    name: s_get,
                },
            );
            let f = emit(
                m,
                b,
                Op::Call {
                    callee: get_cal,
                    this: Some(w),
                    args: vec![],
                    kind: CallKind::Dynamic,
                },
            );
            gets.push((entry_fn, inst_of(m, get_cal), w, inst_of(m, f)));
            emit_inst(
                m,
                b,
                Op::Call {
                    callee: f,
                    this: None,
                    args: vec![],
                    kind: CallKind::Dynamic,
                },
            )
        };

        let ul_inst = emit(
            &mut m,
            eb,
            Op::Call {
                callee: unmapped_lex_cls,
                this: None,
                args: vec![entry_p[3], dummy_obj],
                kind: CallKind::New,
            },
        );
        let post_unmapped_lex_call =
            emit_slot_get_call(&mut m, eb, ul_inst, s_unmapped_wrap, &mut wrapper_gets);

        let cm_inst = emit(
            &mut m,
            eb,
            Op::Call {
                callee: clean_mod_cls,
                this: None,
                args: vec![],
                kind: CallKind::New,
            },
        );
        let clean_mod_call =
            emit_slot_get_call(&mut m, eb, cm_inst, s_clean_wrap, &mut wrapper_gets);

        emit_void(&mut m, eb, Op::Return { value: None });
        let rep = verify_module(&m);
        assert!(rep.is_ok(), "{rep:?}");

        let links = ModuleLinkTable::build(&m);
        let lex_env = StaticLexEnvIndex::build(&m, &links);
        let coroutines = CoroutineIndex::build(&m);
        let mut reactive =
            ReactiveModelIndex::from_es_accessors_with_links_and_lex_env(&m, &links, &lex_env);
        reactive
            .reactive_view_classes
            .extend([unmapped_lex_site, clean_mod_site]);
        reactive
            .view_related_funcs
            .extend([unmapped_lex_ctor, unmapped_helper_fn, clean_mod_ctor]);
        for (func_id, w_iid, init_v) in wrappers {
            reactive.wrapper_calls.insert(
                w_iid,
                WrapperCallSite {
                    func: func_id,
                    kind: ReactiveWrapperKind::ObservedLocal,
                    init_arg: Some(init_v),
                    channel_domain: None,
                    channel_key_val: None,
                    channel_key: None,
                    channel_two_way: false,
                },
            );
        }
        for (func_id, load_iid, recv_w, call_iid) in wrapper_gets {
            reactive.wrapper_method_calls.insert(
                call_iid,
                WrapperMethodSite {
                    func: func_id,
                    load_inst: load_iid,
                    recv: recv_w,
                    op: WrapperMethodOp::Get,
                },
            );
        }
        reactive.rebuild_derived_tables();

        let base_cg = CallGraph::build_with_reactive(&m, &links, &reactive);
        let closed = ClosedDispatchIndex::build_with_reactive(
            &m,
            &links,
            &lex_env,
            &coroutines,
            &reactive,
            &base_cg,
            &NoAliasOracle,
            None,
            false,
        );

        assert!(closed.is_call_closed(clean_mod_call));
        assert_eq!(
            closed.resolved_callees(clean_mod_call),
            Some([fn_a].as_slice())
        );

        for (label, open_call) in [
            (
                "M1 unmapped GetLexVar helper pre-init read",
                unmapped_helper_read_call,
            ),
            (
                "M1 unmapped GetLexVar post-ctor read",
                post_unmapped_lex_call,
            ),
        ] {
            assert!(
                !closed.is_call_closed(open_call),
                "{label} ({open_call:?}) must NOT close to fnA"
            );
            assert_eq!(closed.resolved_callees(open_call), None);
        }
    }

    // ── Part 3: Truly isolated unmapped `GetLexVar` (`env_ids_at(get_iid).is_empty()`) without
    //    `unmapped_lex_put_classes` or `unsealed_lex_env_sites` (positive + negative control) ──
    {
        let mut m = mk_module();
        let (fn_a, _) = add_static_func(&mut m, "fnA", 0);
        {
            let b = entry_of(&m, fn_a);
            emit_void(&mut m, b, Op::Return { value: None });
        }

        let s_view_base = intern(&mut m, "SdkReactiveBase");
        let s_state_cell = intern(&mut m, "ReactiveStateCell");
        let s_get = intern(&mut m, "get");
        let s_early_helper = intern(&mut m, "earlyHelper");
        let s_iso_ok_wrap = intern(&mut m, "__unmappedIsoOkWrap");
        let s_iso_bad_wrap = intern(&mut m, "__unmappedIsoBadWrap");

        let mut wrappers: Vec<(FuncId, InstId, erek_ir::ValueId)> = Vec::new();
        let mut wrapper_gets: Vec<(FuncId, InstId, erek_ir::ValueId, InstId)> = Vec::new();

        // Isomorphic `earlyHelper` on `UnmappedReadUnusedPage` (never called before barrier):
        let (unused_helper_fn, uok_hp) = add_static_func(&mut m, "unusedEarlyHelper", 0);
        {
            let b = entry_of(&m, unused_helper_fn);
            let w = emit(
                &mut m,
                b,
                Op::LoadProp {
                    object: uok_hp[2],
                    name: s_iso_ok_wrap,
                },
            );
            let get_cal = emit(
                &mut m,
                b,
                Op::LoadProp {
                    object: w,
                    name: s_get,
                },
            );
            let f = emit(
                &mut m,
                b,
                Op::Call {
                    callee: get_cal,
                    this: Some(w),
                    args: vec![],
                    kind: CallKind::Dynamic,
                },
            );
            wrapper_gets.push((unused_helper_fn, inst_of(&m, get_cal), w, inst_of(&m, f)));
            let _ = emit(
                &mut m,
                b,
                Op::Call {
                    callee: f,
                    this: None,
                    args: vec![],
                    kind: CallKind::Dynamic,
                },
            );
            emit_void(&mut m, b, Op::Return { value: None });
        }

        // `earlyHelper` on `UnmappedReadEscapedPage`: reads `this.__unmappedIsoBadWrap.get()()`.
        let (bad_helper_fn, ubad_hp) = add_static_func(&mut m, "escapedEarlyHelper", 0);
        let bad_helper_read_call = {
            let b = entry_of(&m, bad_helper_fn);
            let w = emit(
                &mut m,
                b,
                Op::LoadProp {
                    object: ubad_hp[2],
                    name: s_iso_bad_wrap,
                },
            );
            let get_cal = emit(
                &mut m,
                b,
                Op::LoadProp {
                    object: w,
                    name: s_get,
                },
            );
            let f = emit(
                &mut m,
                b,
                Op::Call {
                    callee: get_cal,
                    this: Some(w),
                    args: vec![],
                    kind: CallKind::Dynamic,
                },
            );
            wrapper_gets.push((bad_helper_fn, inst_of(&m, get_cal), w, inst_of(&m, f)));
            let call_iid = emit_inst(
                &mut m,
                b,
                Op::Call {
                    callee: f,
                    this: None,
                    args: vec![],
                    kind: CallKind::Dynamic,
                },
            );
            emit_void(&mut m, b, Op::Return { value: None });
            call_iid
        };

        // 1. Positive control `UnmappedReadUnusedPage`:
        //    Inherits outer `entry_driver`'s `NewLexEnv` (NO local `NewLexEnv` inside `fd.blocks`),
        //    executes mapped `PutLexVar(Current, level: 0, slot: 0, sup)` and genuinely unmapped
        //    `v_unres_ok = GetLexVar(EnvBase::Value(dyn_env_param), level: 0, slot: 0)` WITHOUT
        //    invoking `v_unres_ok.earlyHelper()`, then `StoreOwnPropName(sup, "__unmappedIsoOkWrap", w_ok)`.
        let (iso_ok_ctor, ok_p) = add_static_func(&mut m, "UnmappedReadUnusedPage", 1);
        let (put_ok_iid, get_ok_iid) = {
            let b = entry_of(&m, iso_ok_ctor);
            let sup = emit(
                &mut m,
                b,
                Op::Call {
                    callee: ok_p[0],
                    this: None,
                    args: vec![],
                    kind: CallKind::Super,
                },
            );
            let put_iid = emit_void(
                &mut m,
                b,
                Op::PutLexVar {
                    env: EnvBase::Current,
                    level: 0,
                    slot: 0,
                    value: sup,
                    kind: LexEnvKind::Plain,
                },
            );
            let v_unres_ok = emit(
                &mut m,
                b,
                Op::GetLexVar {
                    env: EnvBase::Value(ok_p[3]),
                    level: 0,
                    slot: 0,
                    kind: LexEnvKind::Plain,
                },
            );
            let get_iid = inst_of(&m, v_unres_ok);

            let cell_ctor = emit(
                &mut m,
                b,
                Op::TryGetGlobal {
                    name: s_state_cell,
                    default: None,
                },
            );
            let init = closure_of(&mut m, b, fn_a);
            let w_ok = emit(
                &mut m,
                b,
                Op::Call {
                    callee: cell_ctor,
                    this: None,
                    args: vec![init],
                    kind: CallKind::New,
                },
            );
            wrappers.push((iso_ok_ctor, inst_of(&m, w_ok), init));
            emit_void(
                &mut m,
                b,
                Op::StoreOwnPropName {
                    object: sup,
                    name: s_iso_ok_wrap,
                    value: w_ok,
                    kind: OwnStoreKind::OwnProp,
                },
            );
            emit_void(&mut m, b, Op::Return { value: Some(sup) });
            (put_iid, get_iid)
        };

        // 2. Negative case `UnmappedReadEscapedPage`:
        //    Identical outer-scope `PutLexVar(Current, level: 0, slot: 1, sup)` + unmapped
        //    `v_unres_bad = GetLexVar(EnvBase::Value(dyn_env_param), level: 0, slot: 1)`,
        //    differing ONLY in calling `v_unres_bad.earlyHelper()` before
        //    `StoreOwnPropName(sup, "__unmappedIsoBadWrap", w_bad)`.
        let (iso_bad_ctor, bad_p) = add_static_func(&mut m, "UnmappedReadEscapedPage", 1);
        let (put_bad_iid, get_bad_iid) = {
            let b = entry_of(&m, iso_bad_ctor);
            let sup = emit(
                &mut m,
                b,
                Op::Call {
                    callee: bad_p[0],
                    this: None,
                    args: vec![],
                    kind: CallKind::Super,
                },
            );
            let put_iid = emit_void(
                &mut m,
                b,
                Op::PutLexVar {
                    env: EnvBase::Current,
                    level: 0,
                    slot: 1,
                    value: sup,
                    kind: LexEnvKind::Plain,
                },
            );
            let v_unres_bad = emit(
                &mut m,
                b,
                Op::GetLexVar {
                    env: EnvBase::Value(bad_p[3]),
                    level: 0,
                    slot: 1,
                    kind: LexEnvKind::Plain,
                },
            );
            let get_iid = inst_of(&m, v_unres_bad);

            let h_cal = emit(
                &mut m,
                b,
                Op::LoadProp {
                    object: v_unres_bad,
                    name: s_early_helper,
                },
            );
            let _ = emit(
                &mut m,
                b,
                Op::Call {
                    callee: h_cal,
                    this: Some(v_unres_bad),
                    args: vec![],
                    kind: CallKind::Dynamic,
                },
            );

            let cell_ctor = emit(
                &mut m,
                b,
                Op::TryGetGlobal {
                    name: s_state_cell,
                    default: None,
                },
            );
            let init = closure_of(&mut m, b, fn_a);
            let w_bad = emit(
                &mut m,
                b,
                Op::Call {
                    callee: cell_ctor,
                    this: None,
                    args: vec![init],
                    kind: CallKind::New,
                },
            );
            wrappers.push((iso_bad_ctor, inst_of(&m, w_bad), init));
            emit_void(
                &mut m,
                b,
                Op::StoreOwnPropName {
                    object: sup,
                    name: s_iso_bad_wrap,
                    value: w_bad,
                    kind: OwnStoreKind::OwnProp,
                },
            );
            emit_void(&mut m, b, Op::Return { value: Some(sup) });
            (put_iid, get_iid)
        };

        // Outer `entry_driver` allocates `NewLexEnv(num_vars: 2)` BEFORE `DefineClass` so both
        // constructors capture the outer lexical frame without owning any `NewLexEnv` in `fd.blocks`.
        let (entry_fn, entry_p) = add_static_func(&mut m, "entry_driver", 1);
        let eb = entry_of(&m, entry_fn);
        let _ = emit(
            &mut m,
            eb,
            Op::NewLexEnv {
                parent: EnvBase::Current,
                num_vars: 2,
                kind: LexEnvKind::Plain,
            },
        );
        let c_one = m.consts.intern(Const::Int32(1));
        let view_base = emit(
            &mut m,
            eb,
            Op::TryGetGlobal {
                name: s_view_base,
                default: None,
            },
        );

        let ok_elems = vec![
            m.consts.intern(Const::String(s_early_helper)),
            m.consts.intern(Const::method_ref(unused_helper_fn)),
            c_one,
        ];
        let ok_arr = m.consts.push_array(ok_elems);
        let iso_ok_cls = emit(
            &mut m,
            eb,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: iso_ok_ctor,
                heritage: Some(view_base),
                members: ok_arr,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );
        let iso_ok_site = inst_of(&m, iso_ok_cls);

        let bad_elems = vec![
            m.consts.intern(Const::String(s_early_helper)),
            m.consts.intern(Const::method_ref(bad_helper_fn)),
            c_one,
        ];
        let bad_arr = m.consts.push_array(bad_elems);
        let iso_bad_cls = emit(
            &mut m,
            eb,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: iso_bad_ctor,
                heritage: Some(view_base),
                members: bad_arr,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );
        let iso_bad_site = inst_of(&m, iso_bad_cls);

        let emit_slot_get_call = |m: &mut erek_ir::Module,
                                  b: erek_ir::BlockId,
                                  recv: erek_ir::ValueId,
                                  slot_sym: erek_ir::Sym,
                                  gets: &mut Vec<(FuncId, InstId, erek_ir::ValueId, InstId)>|
         -> InstId {
            let w = emit(
                m,
                b,
                Op::LoadProp {
                    object: recv,
                    name: slot_sym,
                },
            );
            let get_cal = emit(
                m,
                b,
                Op::LoadProp {
                    object: w,
                    name: s_get,
                },
            );
            let f = emit(
                m,
                b,
                Op::Call {
                    callee: get_cal,
                    this: Some(w),
                    args: vec![],
                    kind: CallKind::Dynamic,
                },
            );
            gets.push((entry_fn, inst_of(m, get_cal), w, inst_of(m, f)));
            emit_inst(
                m,
                b,
                Op::Call {
                    callee: f,
                    this: None,
                    args: vec![],
                    kind: CallKind::Dynamic,
                },
            )
        };

        let page_ok = emit(
            &mut m,
            eb,
            Op::Call {
                callee: iso_ok_cls,
                this: None,
                args: vec![entry_p[3]],
                kind: CallKind::New,
            },
        );
        let page_ok_call =
            emit_slot_get_call(&mut m, eb, page_ok, s_iso_ok_wrap, &mut wrapper_gets);

        let page_bad = emit(
            &mut m,
            eb,
            Op::Call {
                callee: iso_bad_cls,
                this: None,
                args: vec![entry_p[3]],
                kind: CallKind::New,
            },
        );
        let page_bad_call =
            emit_slot_get_call(&mut m, eb, page_bad, s_iso_bad_wrap, &mut wrapper_gets);

        emit_void(&mut m, eb, Op::Return { value: None });
        let rep = verify_module(&m);
        assert!(rep.is_ok(), "{rep:?}");

        let links = ModuleLinkTable::build(&m);
        let lex_env = StaticLexEnvIndex::build(&m, &links);
        // Verify exact lexical isolation invariants:
        // - Both `PutLexVar` sites resolve to the outer `NewLexEnv` (`!env_ids_at(put_*).is_empty()`),
        //   so `unmapped_lex_put_classes` stays completely empty!
        // - Both `GetLexVar(EnvBase::Value(dyn_env_param))` sites are genuinely unmapped
        //   (`env_ids_at(get_*).is_empty()`), and neither ctor owns a local `NewLexEnv`!
        assert!(
            !lex_env.env_ids_at(put_ok_iid).is_empty(),
            "put_ok_iid must map to outer NewLexEnv"
        );
        assert!(
            !lex_env.env_ids_at(put_bad_iid).is_empty(),
            "put_bad_iid must map to outer NewLexEnv"
        );
        assert!(
            lex_env.env_ids_at(get_ok_iid).is_empty(),
            "get_ok_iid must have env_ids_at().is_empty()"
        );
        assert!(
            lex_env.env_ids_at(get_bad_iid).is_empty(),
            "get_bad_iid must have env_ids_at().is_empty()"
        );

        let coroutines = CoroutineIndex::build(&m);
        let mut reactive =
            ReactiveModelIndex::from_es_accessors_with_links_and_lex_env(&m, &links, &lex_env);
        reactive
            .reactive_view_classes
            .extend([iso_ok_site, iso_bad_site]);
        reactive.view_related_funcs.extend([
            iso_ok_ctor,
            unused_helper_fn,
            iso_bad_ctor,
            bad_helper_fn,
        ]);
        for (func_id, w_iid, init_v) in wrappers {
            reactive.wrapper_calls.insert(
                w_iid,
                WrapperCallSite {
                    func: func_id,
                    kind: ReactiveWrapperKind::ObservedLocal,
                    init_arg: Some(init_v),
                    channel_domain: None,
                    channel_key_val: None,
                    channel_key: None,
                    channel_two_way: false,
                },
            );
        }
        for (func_id, load_iid, recv_w, call_iid) in wrapper_gets {
            reactive.wrapper_method_calls.insert(
                call_iid,
                WrapperMethodSite {
                    func: func_id,
                    load_inst: load_iid,
                    recv: recv_w,
                    op: WrapperMethodOp::Get,
                },
            );
        }
        reactive.rebuild_derived_tables();

        let base_cg = CallGraph::build_with_reactive(&m, &links, &reactive);
        let closed = ClosedDispatchIndex::build_with_reactive(
            &m,
            &links,
            &lex_env,
            &coroutines,
            &reactive,
            &base_cg,
            &NoAliasOracle,
            None,
            false,
        );

        // Positive control `UnmappedReadUnusedPage` MUST close to `[fnA]`, proving
        // neither `PutLexVar` nor the unused unmapped `GetLexVar` was pre-rejected!
        assert!(
            closed.is_call_closed(page_ok_call),
            "UnmappedReadUnusedPage positive control ({page_ok_call:?}) must close to [fnA]"
        );
        assert_eq!(
            closed.resolved_callees(page_ok_call),
            Some([fn_a].as_slice())
        );

        // Negative case `UnmappedReadEscapedPage` MUST remain open on both pre-init and post-ctor reads!
        for (label, open_call) in [
            (
                "isolated unmapped GetLexVar pre-init helper read",
                bad_helper_read_call,
            ),
            ("isolated unmapped GetLexVar post-ctor read", page_bad_call),
        ] {
            assert!(
                !closed.is_call_closed(open_call),
                "{label} ({open_call:?}) must NOT close to fnA"
            );
            assert_eq!(closed.resolved_callees(open_call), None);
        }
    }
}

#[test]
fn escaped_child_synched_two_way_wrapper_poisons_parent_observed_local() {
    use erek_analysis::callgraph::{
        ReactiveWrapperKind, WrapperCallSite, WrapperMethodOp, WrapperMethodSite,
    };
    use erek_analysis::control::CoroutineIndex;
    use erek_analysis::dataflow::lex_env::StaticLexEnvIndex;
    use erek_ir::OwnStoreKind;

    let mut m = mk_module();
    let mk_noop = |m: &mut erek_ir::Module, name: &str| -> FuncId {
        let (f, _) = add_static_func(m, name, 0);
        let b = entry_of(m, f);
        emit_void(m, b, Op::Return { value: None });
        f
    };
    let fn_a = mk_noop(&mut m, "fnA");
    let fn_clean = mk_noop(&mut m, "fnClean");

    let s_view_base = intern(&mut m, "SdkReactiveBase");
    let s_state_cell = intern(&mut m, "ReactiveStateCell");
    let s_twoway_cell = intern(&mut m, "ReactiveTwoWayCell");
    let s_get = intern(&mut m, "get");
    let s_leaked_link = intern(&mut m, "leakedLink");

    let s_p_wrap = intern(&mut m, "__parentWrap");
    let s_p_prop = intern(&mut m, "parentProp");
    let s_p_clean_wrap = intern(&mut m, "__cleanParentWrap");
    let s_p_clean_prop = intern(&mut m, "cleanParentProp");

    let s_c_link_wrap = intern(&mut m, "__linkWrap");
    let s_c_link_prop = intern(&mut m, "linkProp");
    let s_c_clean_wrap = intern(&mut m, "__cleanLinkWrap");
    let s_c_clean_prop = intern(&mut m, "cleanLinkProp");

    let mut wrapper_gets: Vec<(FuncId, InstId, erek_ir::ValueId, InstId)> = Vec::new();
    let mk_getter = |m: &mut erek_ir::Module,
                     name: &str,
                     backing: erek_ir::Sym,
                     gets: &mut Vec<(FuncId, InstId, erek_ir::ValueId, InstId)>|
     -> FuncId {
        let (gf, gp) = add_static_func(m, name, 0);
        m.func_mut(gf).unwrap().kind = erek_ir::FunctionKind::Getter;
        let b = entry_of(m, gf);
        let w = emit(
            m,
            b,
            Op::LoadProp {
                object: gp[2],
                name: backing,
            },
        );
        let get_cal = emit(
            m,
            b,
            Op::LoadProp {
                object: w,
                name: s_get,
            },
        );
        let v = emit(
            m,
            b,
            Op::Call {
                callee: get_cal,
                this: Some(w),
                args: vec![],
                kind: CallKind::Dynamic,
            },
        );
        gets.push((gf, inst_of(m, get_cal), w, inst_of(m, v)));
        emit_void(m, b, Op::Return { value: Some(v) });
        gf
    };

    let g_p = mk_getter(&mut m, "get_parentProp", s_p_wrap, &mut wrapper_gets);
    let g_p_clean = mk_getter(
        &mut m,
        "get_cleanParentProp",
        s_p_clean_wrap,
        &mut wrapper_gets,
    );
    let g_c = mk_getter(&mut m, "get_linkProp", s_c_link_wrap, &mut wrapper_gets);
    let g_c_clean = mk_getter(
        &mut m,
        "get_cleanLinkProp",
        s_c_clean_wrap,
        &mut wrapper_gets,
    );

    let (parent_ctor, pp) = add_static_func(&mut m, "ParentTwoWayPage", 0);
    let (w_p_iid, w_p_init, w_pc_iid, w_pc_init) = {
        let b = entry_of(&m, parent_ctor);
        let sup = emit(
            &mut m,
            b,
            Op::Call {
                callee: pp[0],
                this: None,
                args: vec![],
                kind: CallKind::Super,
            },
        );
        let cell_ctor = emit(
            &mut m,
            b,
            Op::TryGetGlobal {
                name: s_state_cell,
                default: None,
            },
        );
        let init_a = closure_of(&mut m, b, fn_a);
        let w_p = emit(
            &mut m,
            b,
            Op::Call {
                callee: cell_ctor,
                this: None,
                args: vec![init_a],
                kind: CallKind::New,
            },
        );
        emit_void(
            &mut m,
            b,
            Op::StoreOwnPropName {
                object: sup,
                name: s_p_wrap,
                value: w_p,
                kind: OwnStoreKind::OwnProp,
            },
        );
        let init_clean = closure_of(&mut m, b, fn_clean);
        let w_pc = emit(
            &mut m,
            b,
            Op::Call {
                callee: cell_ctor,
                this: None,
                args: vec![init_clean],
                kind: CallKind::New,
            },
        );
        emit_void(
            &mut m,
            b,
            Op::StoreOwnPropName {
                object: sup,
                name: s_p_clean_wrap,
                value: w_pc,
                kind: OwnStoreKind::OwnProp,
            },
        );
        emit_void(&mut m, b, Op::Return { value: Some(sup) });
        (inst_of(&m, w_p), init_a, inst_of(&m, w_pc), init_clean)
    };

    // `ChildTwoWayPage(srcWrap, cleanWrap)`: creates `SynchedTwoWay(srcWrap)` and leaks it to
    // `globalThis.leakedLink = childLinkWrapper`, plus unescaped `SynchedTwoWay(cleanWrap)`.
    let (child_ctor, cp) = add_static_func(&mut m, "ChildTwoWayPage", 2);
    let (w_link_iid, w_clean_link_iid) = {
        let b = entry_of(&m, child_ctor);
        let sup = emit(
            &mut m,
            b,
            Op::Call {
                callee: cp[0],
                this: None,
                args: vec![],
                kind: CallKind::Super,
            },
        );
        let tw_ctor = emit(
            &mut m,
            b,
            Op::TryGetGlobal {
                name: s_twoway_cell,
                default: None,
            },
        );
        let w_link = emit(
            &mut m,
            b,
            Op::Call {
                callee: tw_ctor,
                this: None,
                args: vec![cp[3]],
                kind: CallKind::New,
            },
        );
        emit_void(
            &mut m,
            b,
            Op::StoreOwnPropName {
                object: sup,
                name: s_c_link_wrap,
                value: w_link,
                kind: OwnStoreKind::OwnProp,
            },
        );
        let glob = emit(&mut m, b, Op::LoadGlobalObject);
        emit_void(
            &mut m,
            b,
            Op::StoreProp {
                object: glob,
                name: s_leaked_link,
                value: w_link,
            },
        );

        let w_clean_link = emit(
            &mut m,
            b,
            Op::Call {
                callee: tw_ctor,
                this: None,
                args: vec![cp[4]],
                kind: CallKind::New,
            },
        );
        emit_void(
            &mut m,
            b,
            Op::StoreOwnPropName {
                object: sup,
                name: s_c_clean_wrap,
                value: w_clean_link,
                kind: OwnStoreKind::OwnProp,
            },
        );
        emit_void(&mut m, b, Op::Return { value: Some(sup) });
        (inst_of(&m, w_link), inst_of(&m, w_clean_link))
    };

    let (entry_fn, _) = add_static_func(&mut m, "entry_driver", 0);
    let eb = entry_of(&m, entry_fn);
    let c_two = m.consts.intern(Const::Int32(2));
    let p_elems = vec![
        m.consts.intern(Const::String(s_p_prop)),
        m.consts
            .intern(Const::method_ref_with_kind(g_p, LitMethodKind::Getter)),
        m.consts.intern(Const::String(s_p_clean_prop)),
        m.consts.intern(Const::method_ref_with_kind(
            g_p_clean,
            LitMethodKind::Getter,
        )),
        c_two,
    ];
    let p_arr = m.consts.push_array(p_elems);
    let c_elems = vec![
        m.consts.intern(Const::String(s_c_link_prop)),
        m.consts
            .intern(Const::method_ref_with_kind(g_c, LitMethodKind::Getter)),
        m.consts.intern(Const::String(s_c_clean_prop)),
        m.consts.intern(Const::method_ref_with_kind(
            g_c_clean,
            LitMethodKind::Getter,
        )),
        c_two,
    ];
    let c_arr = m.consts.push_array(c_elems);

    let view_base = emit(
        &mut m,
        eb,
        Op::TryGetGlobal {
            name: s_view_base,
            default: None,
        },
    );
    let p_cls = emit(
        &mut m,
        eb,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: parent_ctor,
            heritage: Some(view_base),
            members: p_arr,
            member_attrs: Vec::new(),
            count: 0,
        })),
    );
    let p_site = inst_of(&m, p_cls);
    let c_cls = emit(
        &mut m,
        eb,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: child_ctor,
            heritage: Some(view_base),
            members: c_arr,
            member_attrs: Vec::new(),
            count: 0,
        })),
    );
    let c_site = inst_of(&m, c_cls);

    let p_inst = emit(
        &mut m,
        eb,
        Op::Call {
            callee: p_cls,
            this: None,
            args: vec![],
            kind: CallKind::New,
        },
    );
    let p_wrap_ref = emit(
        &mut m,
        eb,
        Op::LoadProp {
            object: p_inst,
            name: s_p_wrap,
        },
    );
    let p_clean_ref = emit(
        &mut m,
        eb,
        Op::LoadProp {
            object: p_inst,
            name: s_p_clean_wrap,
        },
    );
    let c_inst = emit(
        &mut m,
        eb,
        Op::Call {
            callee: c_cls,
            this: None,
            args: vec![p_wrap_ref, p_clean_ref],
            kind: CallKind::New,
        },
    );

    let emit_reads = |m: &mut erek_ir::Module,
                      recv: erek_ir::ValueId,
                      prop_sym: erek_ir::Sym,
                      wrap_sym: erek_ir::Sym,
                      gets: &mut Vec<(FuncId, InstId, erek_ir::ValueId, InstId)>|
     -> (InstId, InstId) {
        let bf = emit(
            m,
            eb,
            Op::LoadProp {
                object: recv,
                name: prop_sym,
            },
        );
        let bc = emit_inst(
            m,
            eb,
            Op::Call {
                callee: bf,
                this: None,
                args: vec![],
                kind: CallKind::Dynamic,
            },
        );
        let w = emit(
            m,
            eb,
            Op::LoadProp {
                object: recv,
                name: wrap_sym,
            },
        );
        let gc = emit(
            m,
            eb,
            Op::LoadProp {
                object: w,
                name: s_get,
            },
        );
        let df = emit(
            m,
            eb,
            Op::Call {
                callee: gc,
                this: Some(w),
                args: vec![],
                kind: CallKind::Dynamic,
            },
        );
        gets.push((entry_fn, inst_of(m, gc), w, inst_of(m, df)));
        let dc = emit_inst(
            m,
            eb,
            Op::Call {
                callee: df,
                this: None,
                args: vec![],
                kind: CallKind::Dynamic,
            },
        );
        (bc, dc)
    };

    let (p_leaked_bridged, p_leaked_direct) =
        emit_reads(&mut m, p_inst, s_p_prop, s_p_wrap, &mut wrapper_gets);
    let (c_leaked_bridged, c_leaked_direct) = emit_reads(
        &mut m,
        c_inst,
        s_c_link_prop,
        s_c_link_wrap,
        &mut wrapper_gets,
    );
    let (p_clean_bridged, p_clean_direct) = emit_reads(
        &mut m,
        p_inst,
        s_p_clean_prop,
        s_p_clean_wrap,
        &mut wrapper_gets,
    );
    let (c_clean_bridged, c_clean_direct) = emit_reads(
        &mut m,
        c_inst,
        s_c_clean_prop,
        s_c_clean_wrap,
        &mut wrapper_gets,
    );

    emit_void(&mut m, eb, Op::Return { value: None });
    let rep = verify_module(&m);
    assert!(rep.is_ok(), "{rep:?}");

    let links = ModuleLinkTable::build(&m);
    let lex_env = StaticLexEnvIndex::build(&m, &links);
    let coroutines = CoroutineIndex::build(&m);
    let mut reactive =
        ReactiveModelIndex::from_es_accessors_with_links_and_lex_env(&m, &links, &lex_env);
    reactive.reactive_view_classes.extend([p_site, c_site]);
    reactive
        .view_related_funcs
        .extend([parent_ctor, g_p, g_p_clean, child_ctor, g_c, g_c_clean]);
    reactive.bridges_by_class.insert(
        p_site,
        vec![
            ReactiveAccessorBridge {
                class_site: p_site,
                prop: s_p_prop,
                backing_prop: s_p_wrap,
                getter: g_p,
                setter: None,
                unwraps_observed: false,
            },
            ReactiveAccessorBridge {
                class_site: p_site,
                prop: s_p_clean_prop,
                backing_prop: s_p_clean_wrap,
                getter: g_p_clean,
                setter: None,
                unwraps_observed: false,
            },
        ],
    );
    reactive.bridges_by_class.insert(
        c_site,
        vec![
            ReactiveAccessorBridge {
                class_site: c_site,
                prop: s_c_link_prop,
                backing_prop: s_c_link_wrap,
                getter: g_c,
                setter: None,
                unwraps_observed: false,
            },
            ReactiveAccessorBridge {
                class_site: c_site,
                prop: s_c_clean_prop,
                backing_prop: s_c_clean_wrap,
                getter: g_c_clean,
                setter: None,
                unwraps_observed: false,
            },
        ],
    );
    for (w_iid, func, kind, init_arg) in [
        (
            w_p_iid,
            parent_ctor,
            ReactiveWrapperKind::ObservedLocal,
            Some(w_p_init),
        ),
        (
            w_pc_iid,
            parent_ctor,
            ReactiveWrapperKind::ObservedLocal,
            Some(w_pc_init),
        ),
        (
            w_link_iid,
            child_ctor,
            ReactiveWrapperKind::SynchedTwoWay,
            Some(cp[3]),
        ),
        (
            w_clean_link_iid,
            child_ctor,
            ReactiveWrapperKind::SynchedTwoWay,
            Some(cp[4]),
        ),
    ] {
        reactive.wrapper_calls.insert(
            w_iid,
            WrapperCallSite {
                func,
                kind,
                init_arg,
                channel_domain: None,
                channel_key_val: None,
                channel_key: None,
                channel_two_way: false,
            },
        );
    }
    for (func, load_inst, recv, call_iid) in wrapper_gets {
        reactive.wrapper_method_calls.insert(
            call_iid,
            WrapperMethodSite {
                func,
                load_inst,
                recv,
                op: WrapperMethodOp::Get,
            },
        );
    }
    reactive.rebuild_derived_tables();

    let base_cg = CallGraph::build_with_reactive(&m, &links, &reactive);
    let closed = ClosedDispatchIndex::build_with_reactive(
        &m,
        &links,
        &lex_env,
        &coroutines,
        &reactive,
        &base_cg,
        &NoAliasOracle,
        None,
        false,
    );

    // Unescaped `SynchedTwoWay` control pair closes to `[fnClean]`:
    for clean_call in [
        p_clean_bridged,
        p_clean_direct,
        c_clean_bridged,
        c_clean_direct,
    ] {
        assert!(closed.is_call_closed(clean_call));
        assert_eq!(
            closed.resolved_callees(clean_call),
            Some([fn_clean].as_slice())
        );
    }

    // Escaped child `SynchedTwoWay` MUST poison parent's `ObservedLocal` wrapper too!
    for open_call in [
        p_leaked_bridged,
        p_leaked_direct,
        c_leaked_bridged,
        c_leaked_direct,
    ] {
        assert!(
            !closed.is_call_closed(open_call),
            "escaped SynchedTwoWay child wrapper must poison parent and child ({open_call:?})"
        );
        assert_eq!(closed.resolved_callees(open_call), None);
    }
}

#[test]
fn unresolved_synched_two_way_init_arg_prevents_parent_observed_local_from_closing() {
    use erek_analysis::callgraph::{
        ReactiveWrapperKind, WrapperCallSite, WrapperMethodOp, WrapperMethodSite,
    };
    use erek_analysis::control::CoroutineIndex;
    use erek_analysis::dataflow::lex_env::StaticLexEnvIndex;
    use erek_ir::OwnStoreKind;

    let mut m = mk_module();
    let (fn_a, _) = add_static_func(&mut m, "fnA", 0);
    {
        let b = entry_of(&m, fn_a);
        emit_void(&mut m, b, Op::Return { value: None });
    }

    let s_view_base = intern(&mut m, "SdkReactiveBase");
    let s_state_cell = intern(&mut m, "ReactiveStateCell");
    let s_twoway_cell = intern(&mut m, "ReactiveTwoWayCell");
    let s_get = intern(&mut m, "get");
    let s_set = intern(&mut m, "set");
    let s_cell = intern(&mut m, "cell");
    let s_p_wrap = intern(&mut m, "__parentWrap");
    let s_p_prop = intern(&mut m, "parentProp");
    let s_c_wrap = intern(&mut m, "__openLinkWrap");
    let s_mutate = intern(&mut m, "mutateLink");

    let mut wrapper_gets: Vec<(FuncId, InstId, erek_ir::ValueId, InstId)> = Vec::new();
    let (g_p, gp) = add_static_func(&mut m, "get_parentProp", 0);
    m.func_mut(g_p).unwrap().kind = erek_ir::FunctionKind::Getter;
    {
        let b = entry_of(&m, g_p);
        let w = emit(
            &mut m,
            b,
            Op::LoadProp {
                object: gp[2],
                name: s_p_wrap,
            },
        );
        let gc = emit(
            &mut m,
            b,
            Op::LoadProp {
                object: w,
                name: s_get,
            },
        );
        let v = emit(
            &mut m,
            b,
            Op::Call {
                callee: gc,
                this: Some(w),
                args: vec![],
                kind: CallKind::Dynamic,
            },
        );
        wrapper_gets.push((g_p, inst_of(&m, gc), w, inst_of(&m, v)));
        emit_void(&mut m, b, Op::Return { value: Some(v) });
    }

    let (parent_ctor, pp) = add_static_func(&mut m, "ParentOpenLinkPage", 0);
    let (w_p_iid, w_p_init) = {
        let b = entry_of(&m, parent_ctor);
        let sup = emit(
            &mut m,
            b,
            Op::Call {
                callee: pp[0],
                this: None,
                args: vec![],
                kind: CallKind::Super,
            },
        );
        let cell_ctor = emit(
            &mut m,
            b,
            Op::TryGetGlobal {
                name: s_state_cell,
                default: None,
            },
        );
        let init_a = closure_of(&mut m, b, fn_a);
        let w_p = emit(
            &mut m,
            b,
            Op::Call {
                callee: cell_ctor,
                this: None,
                args: vec![init_a],
                kind: CallKind::New,
            },
        );
        emit_void(
            &mut m,
            b,
            Op::StoreOwnPropName {
                object: sup,
                name: s_p_wrap,
                value: w_p,
                kind: OwnStoreKind::OwnProp,
            },
        );
        emit_void(&mut m, b, Op::Return { value: Some(sup) });
        (inst_of(&m, w_p), init_a)
    };

    // `OpenLinkChildPage(openParam)`: `src = openParam.cell; this.__openLinkWrap = new ReactiveTwoWayCell(src)`.
    let (child_ctor, cp) = add_static_func(&mut m, "OpenLinkChildPage", 1);
    let (w_link_iid, open_src_val) = {
        let b = entry_of(&m, child_ctor);
        let sup = emit(
            &mut m,
            b,
            Op::Call {
                callee: cp[0],
                this: None,
                args: vec![],
                kind: CallKind::Super,
            },
        );
        let open_src = emit(
            &mut m,
            b,
            Op::LoadProp {
                object: cp[3],
                name: s_cell,
            },
        );
        let tw_ctor = emit(
            &mut m,
            b,
            Op::TryGetGlobal {
                name: s_twoway_cell,
                default: None,
            },
        );
        let w_link = emit(
            &mut m,
            b,
            Op::Call {
                callee: tw_ctor,
                this: None,
                args: vec![open_src],
                kind: CallKind::New,
            },
        );
        emit_void(
            &mut m,
            b,
            Op::StoreOwnPropName {
                object: sup,
                name: s_c_wrap,
                value: w_link,
                kind: OwnStoreKind::OwnProp,
            },
        );
        emit_void(&mut m, b, Op::Return { value: Some(sup) });
        (inst_of(&m, w_link), open_src)
    };

    let (mutate_fn, mp) = add_static_func(&mut m, "mutateLink", 1);
    let (set_load_iid, set_recv_w, set_call_iid) = {
        let b = entry_of(&m, mutate_fn);
        let w = emit(
            &mut m,
            b,
            Op::LoadProp {
                object: mp[2],
                name: s_c_wrap,
            },
        );
        let sc = emit(
            &mut m,
            b,
            Op::LoadProp {
                object: w,
                name: s_set,
            },
        );
        let sr = emit(
            &mut m,
            b,
            Op::Call {
                callee: sc,
                this: Some(w),
                args: vec![mp[3]],
                kind: CallKind::Dynamic,
            },
        );
        emit_void(&mut m, b, Op::Return { value: None });
        (inst_of(&m, sc), w, inst_of(&m, sr))
    };

    let (entry_fn, ep) = add_static_func(&mut m, "entry_driver", 2);
    let eb = entry_of(&m, entry_fn);
    let c_one = m.consts.intern(Const::Int32(1));
    let p_elems = vec![
        m.consts.intern(Const::String(s_p_prop)),
        m.consts
            .intern(Const::method_ref_with_kind(g_p, LitMethodKind::Getter)),
        c_one,
    ];
    let p_arr = m.consts.push_array(p_elems);
    let c_elems = vec![
        m.consts.intern(Const::String(s_mutate)),
        m.consts.intern(Const::method_ref(mutate_fn)),
        c_one,
    ];
    let c_arr = m.consts.push_array(c_elems);

    let view_base = emit(
        &mut m,
        eb,
        Op::TryGetGlobal {
            name: s_view_base,
            default: None,
        },
    );
    let p_cls = emit(
        &mut m,
        eb,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: parent_ctor,
            heritage: Some(view_base),
            members: p_arr,
            member_attrs: Vec::new(),
            count: 0,
        })),
    );
    let p_site = inst_of(&m, p_cls);
    let c_cls = emit(
        &mut m,
        eb,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: child_ctor,
            heritage: Some(view_base),
            members: c_arr,
            member_attrs: Vec::new(),
            count: 0,
        })),
    );
    let c_site = inst_of(&m, c_cls);

    let p_inst = emit(
        &mut m,
        eb,
        Op::Call {
            callee: p_cls,
            this: None,
            args: vec![],
            kind: CallKind::New,
        },
    );
    let c_inst = emit(
        &mut m,
        eb,
        Op::Call {
            callee: c_cls,
            this: None,
            args: vec![ep[3]],
            kind: CallKind::New,
        },
    );
    let mcal = emit(
        &mut m,
        eb,
        Op::LoadProp {
            object: c_inst,
            name: s_mutate,
        },
    );
    let _ = emit(
        &mut m,
        eb,
        Op::Call {
            callee: mcal,
            this: Some(c_inst),
            args: vec![ep[4]],
            kind: CallKind::Dynamic,
        },
    );

    let bf = emit(
        &mut m,
        eb,
        Op::LoadProp {
            object: p_inst,
            name: s_p_prop,
        },
    );
    let p_bridged_call = emit_inst(
        &mut m,
        eb,
        Op::Call {
            callee: bf,
            this: None,
            args: vec![],
            kind: CallKind::Dynamic,
        },
    );
    let pw = emit(
        &mut m,
        eb,
        Op::LoadProp {
            object: p_inst,
            name: s_p_wrap,
        },
    );
    let pgc = emit(
        &mut m,
        eb,
        Op::LoadProp {
            object: pw,
            name: s_get,
        },
    );
    let pdf = emit(
        &mut m,
        eb,
        Op::Call {
            callee: pgc,
            this: Some(pw),
            args: vec![],
            kind: CallKind::Dynamic,
        },
    );
    wrapper_gets.push((entry_fn, inst_of(&m, pgc), pw, inst_of(&m, pdf)));
    let p_direct_call = emit_inst(
        &mut m,
        eb,
        Op::Call {
            callee: pdf,
            this: None,
            args: vec![],
            kind: CallKind::Dynamic,
        },
    );

    emit_void(&mut m, eb, Op::Return { value: None });
    let rep = verify_module(&m);
    assert!(rep.is_ok(), "{rep:?}");

    let links = ModuleLinkTable::build(&m);
    let lex_env = StaticLexEnvIndex::build(&m, &links);
    let coroutines = CoroutineIndex::build(&m);
    let mut reactive =
        ReactiveModelIndex::from_es_accessors_with_links_and_lex_env(&m, &links, &lex_env);
    reactive.reactive_view_classes.extend([p_site, c_site]);
    reactive
        .view_related_funcs
        .extend([parent_ctor, g_p, child_ctor, mutate_fn]);
    reactive.bridges_by_class.insert(
        p_site,
        vec![ReactiveAccessorBridge {
            class_site: p_site,
            prop: s_p_prop,
            backing_prop: s_p_wrap,
            getter: g_p,
            setter: None,
            unwraps_observed: false,
        }],
    );
    reactive.wrapper_calls.insert(
        w_p_iid,
        WrapperCallSite {
            func: parent_ctor,
            kind: ReactiveWrapperKind::ObservedLocal,
            init_arg: Some(w_p_init),
            channel_domain: None,
            channel_key_val: None,
            channel_key: None,
            channel_two_way: false,
        },
    );
    reactive.wrapper_calls.insert(
        w_link_iid,
        WrapperCallSite {
            func: child_ctor,
            kind: ReactiveWrapperKind::SynchedTwoWay,
            init_arg: Some(open_src_val),
            channel_domain: None,
            channel_key_val: None,
            channel_key: None,
            channel_two_way: false,
        },
    );
    for (func, load_inst, recv, call_iid) in wrapper_gets {
        reactive.wrapper_method_calls.insert(
            call_iid,
            WrapperMethodSite {
                func,
                load_inst,
                recv,
                op: WrapperMethodOp::Get,
            },
        );
    }
    reactive.wrapper_method_calls.insert(
        set_call_iid,
        WrapperMethodSite {
            func: mutate_fn,
            load_inst: set_load_iid,
            recv: set_recv_w,
            op: WrapperMethodOp::Set(mp[3]),
        },
    );
    reactive.rebuild_derived_tables();

    let base_cg = CallGraph::build_with_reactive(&m, &links, &reactive);
    let closed = ClosedDispatchIndex::build_with_reactive(
        &m,
        &links,
        &lex_env,
        &coroutines,
        &reactive,
        &base_cg,
        &NoAliasOracle,
        None,
        false,
    );

    for open_call in [p_bridged_call, p_direct_call] {
        assert!(
            !closed.is_call_closed(open_call),
            "unresolved SynchedTwoWay init_arg must prevent parent ObservedLocal from closing ({open_call:?})"
        );
        assert_eq!(closed.resolved_callees(open_call), None);
    }
}

#[test]
fn escaped_parent_instance_or_leaked_backing_wrapper_poisons_child_context_consume() {
    use erek_analysis::callgraph::{
        ContextProvideSite, ReactiveWrapperKind, WrapperCallSite, WrapperMethodOp,
        WrapperMethodSite,
    };
    use erek_analysis::control::CoroutineIndex;
    use erek_analysis::dataflow::lex_env::StaticLexEnvIndex;
    use erek_ir::OwnStoreKind;

    let mut m = mk_module();
    let mk_noop = |m: &mut erek_ir::Module, name: &str| -> FuncId {
        let (f, _) = add_static_func(m, name, 0);
        let b = entry_of(m, f);
        emit_void(m, b, Op::Return { value: None });
        f
    };
    let fn_a = mk_noop(&mut m, "fnA");
    let fn_clean = mk_noop(&mut m, "fnClean");

    let s_view_base = intern(&mut m, "SdkReactiveBase");
    let s_state_cell = intern(&mut m, "ReactiveStateCell");
    let s_add_prov = intern(&mut m, "addProvidedVar");
    let s_init_cons = intern(&mut m, "initializeConsume");
    let s_get = intern(&mut m, "get");
    let s_expose = intern(&mut m, "exposeToHost");
    let s_leaked_parent = intern(&mut m, "leakedParent");
    let s_leaked_cell = intern(&mut m, "leakedCell");
    let s_leaked_dyn_cell = intern(&mut m, "leakedDynCell");
    let s_leaked_arr_assign = intern(&mut m, "leakedArrAssign");
    let s_leaked_arr_lit = intern(&mut m, "leakedArrLit");

    let s_alias_parent = intern(&mut m, "leakedParentChan");
    let s_alias_cell = intern(&mut m, "leakedCellChan");
    let s_alias_dyn_cell = intern(&mut m, "leakedDynCellChan");
    let s_alias_arr_assign = intern(&mut m, "leakedArrAssignChan");
    let s_alias_arr_lit = intern(&mut m, "leakedArrLitChan");
    let s_alias_ctrl = intern(&mut m, "cleanCtrlChan");

    let s_cb1 = intern(&mut m, "__cb1");
    let s_cb1_prop = intern(&mut m, "cb1");
    let s_cb2 = intern(&mut m, "__cb2");
    let s_cb2_prop = intern(&mut m, "cb2");
    let s_cb3 = intern(&mut m, "__cb3");
    let s_cb3_prop = intern(&mut m, "cb3");
    let s_cb4 = intern(&mut m, "__cb4");
    let s_cb4_prop = intern(&mut m, "cb4");
    let s_cb5 = intern(&mut m, "__cb5");
    let s_cb5_prop = intern(&mut m, "cb5");
    let s_cb_ctrl = intern(&mut m, "__cbCtrl");
    let s_cb_ctrl_prop = intern(&mut m, "cbCtrl");

    let s_cons1 = intern(&mut m, "__cons1");
    let s_cons1_prop = intern(&mut m, "cons1");
    let s_cons2 = intern(&mut m, "__cons2");
    let s_cons2_prop = intern(&mut m, "cons2");
    let s_cons3 = intern(&mut m, "__cons3");
    let s_cons3_prop = intern(&mut m, "cons3");
    let s_cons4 = intern(&mut m, "__cons4");
    let s_cons4_prop = intern(&mut m, "cons4");
    let s_cons5 = intern(&mut m, "__cons5");
    let s_cons5_prop = intern(&mut m, "cons5");
    let s_cons_ctrl = intern(&mut m, "__consCtrl");
    let s_cons_ctrl_prop = intern(&mut m, "consCtrl");

    let mut wrapper_gets: Vec<(FuncId, InstId, erek_ir::ValueId, InstId)> = Vec::new();
    let mk_getter = |m: &mut erek_ir::Module,
                     name: &str,
                     backing: erek_ir::Sym,
                     gets: &mut Vec<(FuncId, InstId, erek_ir::ValueId, InstId)>|
     -> FuncId {
        let (gf, gp) = add_static_func(m, name, 0);
        m.func_mut(gf).unwrap().kind = erek_ir::FunctionKind::Getter;
        let b = entry_of(m, gf);
        let w = emit(
            m,
            b,
            Op::LoadProp {
                object: gp[2],
                name: backing,
            },
        );
        let gc = emit(
            m,
            b,
            Op::LoadProp {
                object: w,
                name: s_get,
            },
        );
        let v = emit(
            m,
            b,
            Op::Call {
                callee: gc,
                this: Some(w),
                args: vec![],
                kind: CallKind::Dynamic,
            },
        );
        gets.push((gf, inst_of(m, gc), w, inst_of(m, v)));
        emit_void(m, b, Op::Return { value: Some(v) });
        gf
    };

    let g_p1 = mk_getter(&mut m, "get_cb1", s_cb1, &mut wrapper_gets);
    let g_p2 = mk_getter(&mut m, "get_cb2", s_cb2, &mut wrapper_gets);
    let g_p3 = mk_getter(&mut m, "get_cb3", s_cb3, &mut wrapper_gets);
    let g_p4 = mk_getter(&mut m, "get_cb4", s_cb4, &mut wrapper_gets);
    let g_p5 = mk_getter(&mut m, "get_cb5", s_cb5, &mut wrapper_gets);
    let g_p_ctrl = mk_getter(&mut m, "get_cbCtrl", s_cb_ctrl, &mut wrapper_gets);
    let g_c1 = mk_getter(&mut m, "get_cons1", s_cons1, &mut wrapper_gets);
    let g_c2 = mk_getter(&mut m, "get_cons2", s_cons2, &mut wrapper_gets);
    let g_c3 = mk_getter(&mut m, "get_cons3", s_cons3, &mut wrapper_gets);
    let g_c4 = mk_getter(&mut m, "get_cons4", s_cons4, &mut wrapper_gets);
    let g_c5 = mk_getter(&mut m, "get_cons5", s_cons5, &mut wrapper_gets);
    let g_c_ctrl = mk_getter(&mut m, "get_consCtrl", s_cons_ctrl, &mut wrapper_gets);

    let mk_prov_ctor = |m: &mut erek_ir::Module,
                        name: &str,
                        backing: erek_ir::Sym,
                        alias_str: &str,
                        init_fn: FuncId|
     -> (FuncId, InstId, erek_ir::ValueId, erek_ir::ValueId, InstId) {
        let (ctor, p) = add_static_func(m, name, 0);
        let b = entry_of(m, ctor);
        let sup = emit(
            m,
            b,
            Op::Call {
                callee: p[0],
                this: None,
                args: vec![],
                kind: CallKind::Super,
            },
        );
        let cell_ctor = emit(
            m,
            b,
            Op::TryGetGlobal {
                name: s_state_cell,
                default: None,
            },
        );
        let init_v = closure_of(m, b, init_fn);
        let w = emit(
            m,
            b,
            Op::Call {
                callee: cell_ctor,
                this: None,
                args: vec![init_v],
                kind: CallKind::New,
            },
        );
        emit_void(
            m,
            b,
            Op::StoreOwnPropName {
                object: sup,
                name: backing,
                value: w,
                kind: OwnStoreKind::OwnProp,
            },
        );
        let ap = emit(
            m,
            b,
            Op::LoadProp {
                object: sup,
                name: s_add_prov,
            },
        );
        let astr = load_string(m, b, alias_str);
        let prov_iid = emit_inst(
            m,
            b,
            Op::Call {
                callee: ap,
                this: Some(sup),
                args: vec![astr, w],
                kind: CallKind::Dynamic,
            },
        );
        emit_void(m, b, Op::Return { value: Some(sup) });
        (ctor, inst_of(m, w), w, init_v, prov_iid)
    };

    // 3a. `EscapedParentPage`: clean ctor, method `exposeToHost()` leaks `globalThis.leakedParent = this`.
    let (p1_ctor, w_p1_iid, w_p1_val, w_p1_init, prov1_iid) =
        mk_prov_ctor(&mut m, "EscapedParentPage", s_cb1, "leakedParentChan", fn_a);
    let (expose_parent_fn, ep1_p) = add_static_func(&mut m, "exposeParent", 0);
    {
        let b = entry_of(&m, expose_parent_fn);
        let glob = emit(&mut m, b, Op::LoadGlobalObject);
        emit_void(
            &mut m,
            b,
            Op::StoreProp {
                object: glob,
                name: s_leaked_parent,
                value: ep1_p[2],
            },
        );
        emit_void(&mut m, b, Op::Return { value: None });
    }

    // 3b. `LeakedCellParentPage`: clean ctor, method `exposeToHost()` leaks `globalThis.leakedCell = this.__cb2`.
    let (p2_ctor, w_p2_iid, w_p2_val, w_p2_init, prov2_iid) = mk_prov_ctor(
        &mut m,
        "LeakedCellParentPage",
        s_cb2,
        "leakedCellChan",
        fn_a,
    );
    let (expose_cell_fn, ep2_p) = add_static_func(&mut m, "exposeCell", 0);
    {
        let b = entry_of(&m, expose_cell_fn);
        let cell_v = emit(
            &mut m,
            b,
            Op::LoadProp {
                object: ep2_p[2],
                name: s_cb2,
            },
        );
        let glob = emit(&mut m, b, Op::LoadGlobalObject);
        emit_void(
            &mut m,
            b,
            Op::StoreProp {
                object: glob,
                name: s_leaked_cell,
                value: cell_v,
            },
        );
        emit_void(&mut m, b, Op::Return { value: None });
    }

    // 3c. `LeakedDynCellParentPage`: clean ctor, method `exposeToHost(dynKey)` leaks
    //     `globalThis.leakedDynCell = this[dynKey]` (`Op::LoadPropDyn`).
    let (p3_ctor, w_p3_iid, w_p3_val, w_p3_init, prov3_iid) = mk_prov_ctor(
        &mut m,
        "LeakedDynCellParentPage",
        s_cb3,
        "leakedDynCellChan",
        fn_a,
    );
    let (expose_dyn_cell_fn, ep3_p) = add_static_func(&mut m, "exposeDynCell", 1);
    {
        let b = entry_of(&m, expose_dyn_cell_fn);
        let cell_v = emit(
            &mut m,
            b,
            Op::LoadPropDyn {
                object: ep3_p[2],
                key: ep3_p[3],
            },
        );
        let glob = emit(&mut m, b, Op::LoadGlobalObject);
        emit_void(
            &mut m,
            b,
            Op::StoreProp {
                object: glob,
                name: s_leaked_dyn_cell,
                value: cell_v,
            },
        );
        emit_void(&mut m, b, Op::Return { value: None });
    }

    // 3d. `EscapedArrAssignParentPage`: clean ctor, method `exposeToHost()` leaks
    //     `const a = []; a[0] = this; globalThis.leakedArrAssign = a` (`AllocArray` + `StorePropIdx`).
    let (p4_ctor, w_p4_iid, w_p4_val, w_p4_init, prov4_iid) = mk_prov_ctor(
        &mut m,
        "EscapedArrAssignParentPage",
        s_cb4,
        "leakedArrAssignChan",
        fn_a,
    );
    let (expose_arr_assign_fn, ep4_p) = add_static_func(&mut m, "exposeArrAssign", 0);
    {
        let b = entry_of(&m, expose_arr_assign_fn);
        let arr_v = alloc_array(&mut m, b);
        let idx0 = const_value(&mut m, Const::Int32(0));
        emit_void(
            &mut m,
            b,
            Op::StorePropIdx {
                object: arr_v,
                index: idx0,
                value: ep4_p[2],
            },
        );
        let glob = emit(&mut m, b, Op::LoadGlobalObject);
        emit_void(
            &mut m,
            b,
            Op::StoreProp {
                object: glob,
                name: s_leaked_arr_assign,
                value: arr_v,
            },
        );
        emit_void(&mut m, b, Op::Return { value: None });
    }

    // 3e. `EscapedArrLitParentPage`: clean ctor, method `exposeToHost()` leaks
    //     `const a = [this]; globalThis.leakedArrLit = a` (`AllocArray` + `StoreOwnPropIdx`).
    let (p5_ctor, w_p5_iid, w_p5_val, w_p5_init, prov5_iid) = mk_prov_ctor(
        &mut m,
        "EscapedArrLitParentPage",
        s_cb5,
        "leakedArrLitChan",
        fn_a,
    );
    let (expose_arr_lit_fn, ep5_p) = add_static_func(&mut m, "exposeArrLit", 0);
    {
        let b = entry_of(&m, expose_arr_lit_fn);
        let arr_v = alloc_array(&mut m, b);
        let idx0 = const_value(&mut m, Const::Int32(0));
        emit_void(
            &mut m,
            b,
            Op::StoreOwnPropIdx {
                object: arr_v,
                index: idx0,
                value: ep5_p[2],
                kind: OwnStoreKind::OwnProp,
            },
        );
        let glob = emit(&mut m, b, Op::LoadGlobalObject);
        emit_void(
            &mut m,
            b,
            Op::StoreProp {
                object: glob,
                name: s_leaked_arr_lit,
                value: arr_v,
            },
        );
        emit_void(&mut m, b, Op::Return { value: None });
    }

    // Positive control `CleanCtrlParentPage` (no leak):
    let (p_ctrl_ctor, w_p_ctrl_iid, w_p_ctrl_val, w_p_ctrl_init, prov_ctrl_iid) = mk_prov_ctor(
        &mut m,
        "CleanCtrlParentPage",
        s_cb_ctrl,
        "cleanCtrlChan",
        fn_clean,
    );

    let mk_cons_ctor = |m: &mut erek_ir::Module,
                        name: &str,
                        backing: erek_ir::Sym,
                        alias_str: &str|
     -> (FuncId, InstId) {
        let (ctor, p) = add_static_func(m, name, 0);
        let b = entry_of(m, ctor);
        let sup = emit(
            m,
            b,
            Op::Call {
                callee: p[0],
                this: None,
                args: vec![],
                kind: CallKind::Super,
            },
        );
        let ic = emit(
            m,
            b,
            Op::LoadProp {
                object: sup,
                name: s_init_cons,
            },
        );
        let astr = load_string(m, b, alias_str);
        let w = emit(
            m,
            b,
            Op::Call {
                callee: ic,
                this: Some(sup),
                args: vec![astr],
                kind: CallKind::Dynamic,
            },
        );
        emit_void(
            m,
            b,
            Op::StoreOwnPropName {
                object: sup,
                name: backing,
                value: w,
                kind: OwnStoreKind::OwnProp,
            },
        );
        emit_void(m, b, Op::Return { value: Some(sup) });
        (ctor, inst_of(m, w))
    };

    let (c1_ctor, w_c1_iid) = mk_cons_ctor(&mut m, "SealedChild1", s_cons1, "leakedParentChan");
    let (c2_ctor, w_c2_iid) = mk_cons_ctor(&mut m, "SealedChild2", s_cons2, "leakedCellChan");
    let (c3_ctor, w_c3_iid) = mk_cons_ctor(&mut m, "SealedChild3", s_cons3, "leakedDynCellChan");
    let (c4_ctor, w_c4_iid) = mk_cons_ctor(&mut m, "SealedChild4", s_cons4, "leakedArrAssignChan");
    let (c5_ctor, w_c5_iid) = mk_cons_ctor(&mut m, "SealedChild5", s_cons5, "leakedArrLitChan");
    let (c_ctrl_ctor, w_c_ctrl_iid) =
        mk_cons_ctor(&mut m, "SealedChildCtrl", s_cons_ctrl, "cleanCtrlChan");

    let (entry_fn, entry_p) = add_static_func(&mut m, "entry_driver", 1);
    let eb = entry_of(&m, entry_fn);
    let view_base = emit(
        &mut m,
        eb,
        Op::TryGetGlobal {
            name: s_view_base,
            default: None,
        },
    );
    let c_one = m.consts.intern(Const::Int32(1));
    let c_two = m.consts.intern(Const::Int32(2));

    let def_cls = |m: &mut erek_ir::Module,
                   ctor: FuncId,
                   g_sym: erek_ir::Sym,
                   g_fn: FuncId,
                   m_opt: Option<FuncId>|
     -> (erek_ir::ValueId, InstId) {
        let mut elems = vec![
            m.consts.intern(Const::String(g_sym)),
            m.consts
                .intern(Const::method_ref_with_kind(g_fn, LitMethodKind::Getter)),
        ];
        if let Some(mf) = m_opt {
            elems.push(m.consts.intern(Const::String(s_expose)));
            elems.push(m.consts.intern(Const::method_ref(mf)));
            elems.push(c_two);
        } else {
            elems.push(c_one);
        }
        let arr = m.consts.push_array(elems);
        let cls_v = emit(
            m,
            eb,
            Op::DefineClass(Box::new(DefineClassData {
                ctor,
                heritage: Some(view_base),
                members: arr,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );
        (cls_v, inst_of(m, cls_v))
    };

    let (p1_cls, p1_site) = def_cls(&mut m, p1_ctor, s_cb1_prop, g_p1, Some(expose_parent_fn));
    let (p2_cls, p2_site) = def_cls(&mut m, p2_ctor, s_cb2_prop, g_p2, Some(expose_cell_fn));
    let (p3_cls, p3_site) = def_cls(&mut m, p3_ctor, s_cb3_prop, g_p3, Some(expose_dyn_cell_fn));
    let (p4_cls, p4_site) = def_cls(
        &mut m,
        p4_ctor,
        s_cb4_prop,
        g_p4,
        Some(expose_arr_assign_fn),
    );
    let (p5_cls, p5_site) = def_cls(&mut m, p5_ctor, s_cb5_prop, g_p5, Some(expose_arr_lit_fn));
    let (p_ctrl_cls, p_ctrl_site) = def_cls(&mut m, p_ctrl_ctor, s_cb_ctrl_prop, g_p_ctrl, None);
    let (c1_cls, c1_site) = def_cls(&mut m, c1_ctor, s_cons1_prop, g_c1, None);
    let (c2_cls, c2_site) = def_cls(&mut m, c2_ctor, s_cons2_prop, g_c2, None);
    let (c3_cls, c3_site) = def_cls(&mut m, c3_ctor, s_cons3_prop, g_c3, None);
    let (c4_cls, c4_site) = def_cls(&mut m, c4_ctor, s_cons4_prop, g_c4, None);
    let (c5_cls, c5_site) = def_cls(&mut m, c5_ctor, s_cons5_prop, g_c5, None);
    let (c_ctrl_cls, c_ctrl_site) = def_cls(&mut m, c_ctrl_ctor, s_cons_ctrl_prop, g_c_ctrl, None);

    let mk_new = |m: &mut erek_ir::Module, cls_v: erek_ir::ValueId| -> erek_ir::ValueId {
        emit(
            m,
            eb,
            Op::Call {
                callee: cls_v,
                this: None,
                args: vec![],
                kind: CallKind::New,
            },
        )
    };
    let p1_inst = mk_new(&mut m, p1_cls);
    let p2_inst = mk_new(&mut m, p2_cls);
    let p3_inst = mk_new(&mut m, p3_cls);
    let p4_inst = mk_new(&mut m, p4_cls);
    let p5_inst = mk_new(&mut m, p5_cls);
    let p_ctrl_inst = mk_new(&mut m, p_ctrl_cls);
    let c1_inst = mk_new(&mut m, c1_cls);
    let c2_inst = mk_new(&mut m, c2_cls);
    let c3_inst = mk_new(&mut m, c3_cls);
    let c4_inst = mk_new(&mut m, c4_cls);
    let c5_inst = mk_new(&mut m, c5_cls);
    let c_ctrl_inst = mk_new(&mut m, c_ctrl_cls);

    for (p_inst, ex_args) in [
        (p1_inst, vec![]),
        (p2_inst, vec![]),
        (p3_inst, vec![entry_p[3]]),
        (p4_inst, vec![]),
        (p5_inst, vec![]),
    ] {
        let ex_cal = emit(
            &mut m,
            eb,
            Op::LoadProp {
                object: p_inst,
                name: s_expose,
            },
        );
        let _ = emit(
            &mut m,
            eb,
            Op::Call {
                callee: ex_cal,
                this: Some(p_inst),
                args: ex_args,
                kind: CallKind::Dynamic,
            },
        );
    }

    let emit_reads = |m: &mut erek_ir::Module,
                      recv: erek_ir::ValueId,
                      prop_sym: erek_ir::Sym,
                      wrap_sym: erek_ir::Sym,
                      gets: &mut Vec<(FuncId, InstId, erek_ir::ValueId, InstId)>|
     -> (InstId, InstId) {
        let bf = emit(
            m,
            eb,
            Op::LoadProp {
                object: recv,
                name: prop_sym,
            },
        );
        let bc = emit_inst(
            m,
            eb,
            Op::Call {
                callee: bf,
                this: None,
                args: vec![],
                kind: CallKind::Dynamic,
            },
        );
        let w = emit(
            m,
            eb,
            Op::LoadProp {
                object: recv,
                name: wrap_sym,
            },
        );
        let gc = emit(
            m,
            eb,
            Op::LoadProp {
                object: w,
                name: s_get,
            },
        );
        let df = emit(
            m,
            eb,
            Op::Call {
                callee: gc,
                this: Some(w),
                args: vec![],
                kind: CallKind::Dynamic,
            },
        );
        gets.push((entry_fn, inst_of(m, gc), w, inst_of(m, df)));
        let dc = emit_inst(
            m,
            eb,
            Op::Call {
                callee: df,
                this: None,
                args: vec![],
                kind: CallKind::Dynamic,
            },
        );
        (bc, dc)
    };

    let (p1_bridged, p1_direct) = emit_reads(&mut m, p1_inst, s_cb1_prop, s_cb1, &mut wrapper_gets);
    let (c1_bridged, c1_direct) =
        emit_reads(&mut m, c1_inst, s_cons1_prop, s_cons1, &mut wrapper_gets);
    let (p2_bridged, p2_direct) = emit_reads(&mut m, p2_inst, s_cb2_prop, s_cb2, &mut wrapper_gets);
    let (c2_bridged, c2_direct) =
        emit_reads(&mut m, c2_inst, s_cons2_prop, s_cons2, &mut wrapper_gets);
    let (p3_bridged, p3_direct) = emit_reads(&mut m, p3_inst, s_cb3_prop, s_cb3, &mut wrapper_gets);
    let (c3_bridged, c3_direct) =
        emit_reads(&mut m, c3_inst, s_cons3_prop, s_cons3, &mut wrapper_gets);
    let (p4_bridged, p4_direct) = emit_reads(&mut m, p4_inst, s_cb4_prop, s_cb4, &mut wrapper_gets);
    let (c4_bridged, c4_direct) =
        emit_reads(&mut m, c4_inst, s_cons4_prop, s_cons4, &mut wrapper_gets);
    let (p5_bridged, p5_direct) = emit_reads(&mut m, p5_inst, s_cb5_prop, s_cb5, &mut wrapper_gets);
    let (c5_bridged, c5_direct) =
        emit_reads(&mut m, c5_inst, s_cons5_prop, s_cons5, &mut wrapper_gets);
    let (p_ctrl_bridged, p_ctrl_direct) = emit_reads(
        &mut m,
        p_ctrl_inst,
        s_cb_ctrl_prop,
        s_cb_ctrl,
        &mut wrapper_gets,
    );
    let (c_ctrl_bridged, c_ctrl_direct) = emit_reads(
        &mut m,
        c_ctrl_inst,
        s_cons_ctrl_prop,
        s_cons_ctrl,
        &mut wrapper_gets,
    );

    emit_void(&mut m, eb, Op::Return { value: None });
    let rep = verify_module(&m);
    assert!(rep.is_ok(), "{rep:?}");

    let links = ModuleLinkTable::build(&m);
    let lex_env = StaticLexEnvIndex::build(&m, &links);
    let coroutines = CoroutineIndex::build(&m);
    let mut reactive =
        ReactiveModelIndex::from_es_accessors_with_links_and_lex_env(&m, &links, &lex_env);
    reactive.reactive_view_classes.extend([
        p1_site,
        p2_site,
        p3_site,
        p4_site,
        p5_site,
        p_ctrl_site,
        c1_site,
        c2_site,
        c3_site,
        c4_site,
        c5_site,
        c_ctrl_site,
    ]);
    reactive.view_related_funcs.extend([
        p1_ctor,
        g_p1,
        expose_parent_fn,
        p2_ctor,
        g_p2,
        expose_cell_fn,
        p3_ctor,
        g_p3,
        expose_dyn_cell_fn,
        p4_ctor,
        g_p4,
        expose_arr_assign_fn,
        p5_ctor,
        g_p5,
        expose_arr_lit_fn,
        p_ctrl_ctor,
        g_p_ctrl,
        c1_ctor,
        g_c1,
        c2_ctor,
        g_c2,
        c3_ctor,
        g_c3,
        c4_ctor,
        g_c4,
        c5_ctor,
        g_c5,
        c_ctrl_ctor,
        g_c_ctrl,
    ]);
    for (site, prop, backing, getter) in [
        (p1_site, s_cb1_prop, s_cb1, g_p1),
        (p2_site, s_cb2_prop, s_cb2, g_p2),
        (p3_site, s_cb3_prop, s_cb3, g_p3),
        (p4_site, s_cb4_prop, s_cb4, g_p4),
        (p5_site, s_cb5_prop, s_cb5, g_p5),
        (p_ctrl_site, s_cb_ctrl_prop, s_cb_ctrl, g_p_ctrl),
        (c1_site, s_cons1_prop, s_cons1, g_c1),
        (c2_site, s_cons2_prop, s_cons2, g_c2),
        (c3_site, s_cons3_prop, s_cons3, g_c3),
        (c4_site, s_cons4_prop, s_cons4, g_c4),
        (c5_site, s_cons5_prop, s_cons5, g_c5),
        (c_ctrl_site, s_cons_ctrl_prop, s_cons_ctrl, g_c_ctrl),
    ] {
        reactive.bridges_by_class.insert(
            site,
            vec![ReactiveAccessorBridge {
                class_site: site,
                prop,
                backing_prop: backing,
                getter,
                setter: None,
                unwraps_observed: false,
            }],
        );
    }
    for (w_iid, func, kind, init_arg) in [
        (
            w_p1_iid,
            p1_ctor,
            ReactiveWrapperKind::ObservedLocal,
            Some(w_p1_init),
        ),
        (
            w_p2_iid,
            p2_ctor,
            ReactiveWrapperKind::ObservedLocal,
            Some(w_p2_init),
        ),
        (
            w_p3_iid,
            p3_ctor,
            ReactiveWrapperKind::ObservedLocal,
            Some(w_p3_init),
        ),
        (
            w_p4_iid,
            p4_ctor,
            ReactiveWrapperKind::ObservedLocal,
            Some(w_p4_init),
        ),
        (
            w_p5_iid,
            p5_ctor,
            ReactiveWrapperKind::ObservedLocal,
            Some(w_p5_init),
        ),
        (
            w_p_ctrl_iid,
            p_ctrl_ctor,
            ReactiveWrapperKind::ObservedLocal,
            Some(w_p_ctrl_init),
        ),
        (
            w_c1_iid,
            c1_ctor,
            ReactiveWrapperKind::ContextConsume {
                alias: s_alias_parent,
            },
            None,
        ),
        (
            w_c2_iid,
            c2_ctor,
            ReactiveWrapperKind::ContextConsume {
                alias: s_alias_cell,
            },
            None,
        ),
        (
            w_c3_iid,
            c3_ctor,
            ReactiveWrapperKind::ContextConsume {
                alias: s_alias_dyn_cell,
            },
            None,
        ),
        (
            w_c4_iid,
            c4_ctor,
            ReactiveWrapperKind::ContextConsume {
                alias: s_alias_arr_assign,
            },
            None,
        ),
        (
            w_c5_iid,
            c5_ctor,
            ReactiveWrapperKind::ContextConsume {
                alias: s_alias_arr_lit,
            },
            None,
        ),
        (
            w_c_ctrl_iid,
            c_ctrl_ctor,
            ReactiveWrapperKind::ContextConsume {
                alias: s_alias_ctrl,
            },
            None,
        ),
    ] {
        reactive.wrapper_calls.insert(
            w_iid,
            WrapperCallSite {
                func,
                kind,
                init_arg,
                channel_domain: None,
                channel_key_val: None,
                channel_key: None,
                channel_two_way: false,
            },
        );
    }
    for (call_inst, func, alias, value) in [
        (prov1_iid, p1_ctor, s_alias_parent, w_p1_val),
        (prov2_iid, p2_ctor, s_alias_cell, w_p2_val),
        (prov3_iid, p3_ctor, s_alias_dyn_cell, w_p3_val),
        (prov4_iid, p4_ctor, s_alias_arr_assign, w_p4_val),
        (prov5_iid, p5_ctor, s_alias_arr_lit, w_p5_val),
        (prov_ctrl_iid, p_ctrl_ctor, s_alias_ctrl, w_p_ctrl_val),
    ] {
        reactive.provide_calls_by_inst.insert(
            call_inst,
            ContextProvideSite {
                call_inst,
                func,
                alias,
                value,
            },
        );
    }
    for (func, load_inst, recv, call_iid) in wrapper_gets {
        reactive.wrapper_method_calls.insert(
            call_iid,
            WrapperMethodSite {
                func,
                load_inst,
                recv,
                op: WrapperMethodOp::Get,
            },
        );
    }
    reactive.rebuild_derived_tables();

    let base_cg = CallGraph::build_with_reactive(&m, &links, &reactive);
    let closed = ClosedDispatchIndex::build_with_reactive(
        &m,
        &links,
        &lex_env,
        &coroutines,
        &reactive,
        &base_cg,
        &NoAliasOracle,
        None,
        false,
    );

    // Unescaped sealed parent+child control channel closes to `[fnClean]`:
    for clean_call in [p_ctrl_bridged, p_ctrl_direct, c_ctrl_bridged, c_ctrl_direct] {
        assert!(closed.is_call_closed(clean_call));
        assert_eq!(
            closed.resolved_callees(clean_call),
            Some([fn_clean].as_slice())
        );
    }

    // Direct `this` leak, named backing-field leak (`this.__cb2`), dynamic-key backing-field
    // leak (`this[dynKey]`), and fresh-array container leaks (`a = []; a[0] = this` and
    // `a = [this]`) MUST all prevent sealed children's `@Consume` reads (and parents' reads)
    // from closing!
    for (label, open_call) in [
        ("EscapedParentPage.cb1()", p1_bridged),
        ("EscapedParentPage.__cb1.get()()", p1_direct),
        ("SealedChild1.cons1()", c1_bridged),
        ("SealedChild1.__cons1.get()()", c1_direct),
        ("LeakedCellParentPage.cb2()", p2_bridged),
        ("LeakedCellParentPage.__cb2.get()()", p2_direct),
        ("SealedChild2.cons2()", c2_bridged),
        ("SealedChild2.__cons2.get()()", c2_direct),
        ("LeakedDynCellParentPage.cb3()", p3_bridged),
        ("LeakedDynCellParentPage.__cb3.get()()", p3_direct),
        ("SealedChild3.cons3()", c3_bridged),
        ("SealedChild3.__cons3.get()()", c3_direct),
        ("EscapedArrAssignParentPage.cb4()", p4_bridged),
        ("EscapedArrAssignParentPage.__cb4.get()()", p4_direct),
        ("SealedChild4.cons4()", c4_bridged),
        ("SealedChild4.__cons4.get()()", c4_direct),
        ("EscapedArrLitParentPage.cb5()", p5_bridged),
        ("EscapedArrLitParentPage.__cb5.get()()", p5_direct),
        ("SealedChild5.cons5()", c5_bridged),
        ("SealedChild5.__cons5.get()()", c5_direct),
    ] {
        assert!(
            !closed.is_call_closed(open_call),
            "{label} ({open_call:?}) must NOT close when parent instance or backing wrapper leaked"
        );
        assert_eq!(closed.resolved_callees(open_call), None);
    }
}

#[test]
fn chained_demand_and_factory_container_escape_unseals_instances_and_wrappers() {
    use erek_analysis::callgraph::{
        ContextProvideSite, ReactiveWrapperKind, WrapperCallSite, WrapperMethodOp,
        WrapperMethodSite,
    };
    use erek_analysis::control::CoroutineIndex;
    use erek_analysis::dataflow::lex_env::StaticLexEnvIndex;
    use erek_ir::OwnStoreKind;

    let mut m = mk_module();
    let mk_noop = |m: &mut erek_ir::Module, name: &str| -> FuncId {
        let (f, _) = add_static_func(m, name, 0);
        let b = entry_of(m, f);
        emit_void(m, b, Op::Return { value: None });
        f
    };
    let fn_a = mk_noop(&mut m, "fnA");
    let fn_clean = mk_noop(&mut m, "fnClean");

    let s_run = intern(&mut m, "run");
    let s_fn_prop = intern(&mut m, "cb");
    let s_inst = intern(&mut m, "inst");
    let s_box = intern(&mut m, "box");
    let s_inner = intern(&mut m, "inner");
    let s_push = intern(&mut m, "push");
    let s_pop = intern(&mut m, "pop");
    let s_shift = intern(&mut m, "shift");
    let s_slice = intern(&mut m, "slice");
    let s_splice = intern(&mut m, "splice");
    let s_length = intern(&mut m, "length");
    let s_nested = intern(&mut m, "nested");
    let s_leaked_fac = intern(&mut m, "leakedFactory");
    let s_leaked_fac_idx = intern(&mut m, "leakedFacIdx");
    let s_leaked_fac_box = intern(&mut m, "leakedFacBox");
    let s_leaked_fac_dyn = intern(&mut m, "leakedFacDyn");
    let s_leaked_fac_nested = intern(&mut m, "leakedFacNested");
    let s_leaked_fac_phi = intern(&mut m, "leakedFacPhi");
    let s_leaked_fac_pop = intern(&mut m, "leakedFacPop");
    let s_leaked_fac_shift = intern(&mut m, "leakedFacShift");
    let s_leaked_fac_slice = intern(&mut m, "leakedFacSlice");
    let s_leaked_fac_splice = intern(&mut m, "leakedFacSplice");
    let s_leaked_direct_idx = intern(&mut m, "leakedDirectIdx");
    let s_clean_len = intern(&mut m, "cleanLen");
    let s_leaked_spread = intern(&mut m, "leakedSpread");
    let s_leaked_chain = intern(&mut m, "leakedChain");
    let s_leaked_spread_view = intern(&mut m, "leakedSpreadView");

    // Mutator helper (`target[dynKey] = noopCb`) invoked at top level so `inst_mutator_funcs`
    // is active while unshadowed `Array.prototype` methods remain intact in `m`.
    let (mut_helper, mh_p) = add_static_func(&mut m, "mutHelper", 2);
    {
        let b = entry_of(&m, mut_helper);
        let noop_cb = closure_of(&mut m, b, fn_a);
        emit_void(
            &mut m,
            b,
            Op::StorePropDyn {
                object: mh_p[3],
                key: mh_p[4],
                value: noop_cb,
            },
        );
        emit_void(&mut m, b, Op::Return { value: None });
    }

    let mk_plain_cls =
        |m: &mut erek_ir::Module, cls_name: &str, init_fn: FuncId| -> (FuncId, FuncId) {
            let (ctor, cp) = add_static_func(m, cls_name, 0);
            {
                let b = entry_of(m, ctor);
                let cb_v = closure_of(m, b, init_fn);
                emit_void(
                    m,
                    b,
                    Op::StoreOwnPropName {
                        object: cp[2],
                        name: s_fn_prop,
                        value: cb_v,
                        kind: OwnStoreKind::OwnProp,
                    },
                );
                emit_void(m, b, Op::Return { value: Some(cp[2]) });
            }
            let (run_fn, rp) = add_static_func(m, &format!("{cls_name}_run"), 0);
            {
                let b = entry_of(m, run_fn);
                let f_v = emit(
                    m,
                    b,
                    Op::LoadProp {
                        object: rp[2],
                        name: s_fn_prop,
                    },
                );
                let _ = emit(
                    m,
                    b,
                    Op::Call {
                        callee: f_v,
                        this: None,
                        args: vec![],
                        kind: CallKind::Dynamic,
                    },
                );
                emit_void(m, b, Op::Return { value: None });
            }
            (ctor, run_fn)
        };

    let (fac_esc_ctor, fac_esc_run) = mk_plain_cls(&mut m, "FacEscCls", fn_a);
    let (fac_idx_ctor, fac_idx_run) = mk_plain_cls(&mut m, "FacIdxExtCls", fn_a);
    let (fac_box_ctor, fac_box_run) = mk_plain_cls(&mut m, "FacBoxExtCls", fn_a);
    let (fac_dyn_ctor, fac_dyn_run) = mk_plain_cls(&mut m, "FacDynExtCls", fn_a);
    let (fac_obj_push_ctor, fac_obj_push_run) = mk_plain_cls(&mut m, "FacObjPushCls", fn_a);
    let (fac_arr_shadow_ctor, fac_arr_shadow_run) = mk_plain_cls(&mut m, "FacArrShadowCls", fn_a);
    let (fac_nested_ctor, fac_nested_run) = mk_plain_cls(&mut m, "FacNestedExtCls", fn_a);
    let (fac_phi_ctor, fac_phi_run) = mk_plain_cls(&mut m, "FacPhiExtCls", fn_a);
    let (fac_pop_ctor, fac_pop_run) = mk_plain_cls(&mut m, "FacPopExtCls", fn_a);
    let (fac_shift_ctor, fac_shift_run) = mk_plain_cls(&mut m, "FacShiftExtCls", fn_a);
    let (fac_slice_ctor, fac_slice_run) = mk_plain_cls(&mut m, "FacSliceExtCls", fn_a);
    let (fac_splice_ctor, fac_splice_run) = mk_plain_cls(&mut m, "FacSpliceExtCls", fn_a);
    let (fac_clean_ctor, fac_clean_run) = mk_plain_cls(&mut m, "FacCleanCls", fn_clean);
    let (spread_esc_ctor, spread_esc_run) = mk_plain_cls(&mut m, "SpreadEscCls", fn_a);
    let (dir_idx_ctor, dir_idx_run) = mk_plain_cls(&mut m, "DirectIdxExtCls", fn_a);
    let (dir_obj_push_ctor, dir_obj_push_run) = mk_plain_cls(&mut m, "DirectObjPushCls", fn_a);

    // Reactive view classes for chained `{ nested: this[dynKey] }` + lexical var and `{ ...this }`.
    let s_view_base = intern(&mut m, "SdkReactiveBase");
    let s_state_cell = intern(&mut m, "ReactiveStateCell");
    let s_add_prov = intern(&mut m, "addProvidedVar");
    let s_init_cons = intern(&mut m, "initializeConsume");
    let s_get = intern(&mut m, "get");
    let s_expose = intern(&mut m, "exposeToHost");
    let s_cb_chain = intern(&mut m, "__cbChain");
    let s_cb_chain_prop = intern(&mut m, "cbChain");
    let s_cons_chain = intern(&mut m, "__consChain");
    let s_cons_chain_prop = intern(&mut m, "consChain");
    let s_cb_sp = intern(&mut m, "__cbSp");
    let s_cb_sp_prop = intern(&mut m, "cbSp");
    let s_cons_sp = intern(&mut m, "__consSp");
    let s_cons_sp_prop = intern(&mut m, "consSp");
    let s_chan_chain = intern(&mut m, "chainedDynChan");
    let s_chan_sp = intern(&mut m, "spreadViewChan");

    let mut wrapper_gets: Vec<(FuncId, InstId, erek_ir::ValueId, InstId)> = Vec::new();
    let mk_getter = |m: &mut erek_ir::Module,
                     name: &str,
                     backing: erek_ir::Sym,
                     gets: &mut Vec<(FuncId, InstId, erek_ir::ValueId, InstId)>|
     -> FuncId {
        let (gf, gp) = add_static_func(m, name, 0);
        m.func_mut(gf).unwrap().kind = erek_ir::FunctionKind::Getter;
        let b = entry_of(m, gf);
        let w = emit(
            m,
            b,
            Op::LoadProp {
                object: gp[2],
                name: backing,
            },
        );
        let gc = emit(
            m,
            b,
            Op::LoadProp {
                object: w,
                name: s_get,
            },
        );
        let v = emit(
            m,
            b,
            Op::Call {
                callee: gc,
                this: Some(w),
                args: vec![],
                kind: CallKind::Dynamic,
            },
        );
        gets.push((gf, inst_of(m, gc), w, inst_of(m, v)));
        emit_void(m, b, Op::Return { value: Some(v) });
        gf
    };
    let g_p_chain = mk_getter(&mut m, "get_cbChain", s_cb_chain, &mut wrapper_gets);
    let g_c_chain = mk_getter(&mut m, "get_consChain", s_cons_chain, &mut wrapper_gets);
    let g_p_sp = mk_getter(&mut m, "get_cbSp", s_cb_sp, &mut wrapper_gets);
    let g_c_sp = mk_getter(&mut m, "get_consSp", s_cons_sp, &mut wrapper_gets);

    let mk_prov_ctor = |m: &mut erek_ir::Module,
                        name: &str,
                        backing: erek_ir::Sym,
                        alias_str: &str,
                        init_fn: FuncId|
     -> (FuncId, InstId, erek_ir::ValueId, erek_ir::ValueId, InstId) {
        let (ctor, p) = add_static_func(m, name, 0);
        let b = entry_of(m, ctor);
        let sup = emit(
            m,
            b,
            Op::Call {
                callee: p[0],
                this: None,
                args: vec![],
                kind: CallKind::Super,
            },
        );
        let cell_ctor = emit(
            m,
            b,
            Op::TryGetGlobal {
                name: s_state_cell,
                default: None,
            },
        );
        let init_v = closure_of(m, b, init_fn);
        let w = emit(
            m,
            b,
            Op::Call {
                callee: cell_ctor,
                this: None,
                args: vec![init_v],
                kind: CallKind::New,
            },
        );
        emit_void(
            m,
            b,
            Op::StoreOwnPropName {
                object: sup,
                name: backing,
                value: w,
                kind: OwnStoreKind::OwnProp,
            },
        );
        let ap = emit(
            m,
            b,
            Op::LoadProp {
                object: sup,
                name: s_add_prov,
            },
        );
        let astr = load_string(m, b, alias_str);
        let prov_iid = emit_inst(
            m,
            b,
            Op::Call {
                callee: ap,
                this: Some(sup),
                args: vec![astr, w],
                kind: CallKind::Dynamic,
            },
        );
        emit_void(m, b, Op::Return { value: Some(sup) });
        (ctor, inst_of(m, w), w, init_v, prov_iid)
    };
    let (p_chain_ctor, w_p_chain_iid, w_p_chain_val, w_p_chain_init, prov_chain_iid) = mk_prov_ctor(
        &mut m,
        "ChainedDynParent",
        s_cb_chain,
        "chainedDynChan",
        fn_a,
    );
    let (expose_chain_fn, ech_p) = add_static_func(&mut m, "exposeChain", 1);
    {
        let b = entry_of(&m, expose_chain_fn);
        let _ = emit(
            &mut m,
            b,
            Op::NewLexEnv {
                parent: EnvBase::Current,
                num_vars: 1,
                kind: LexEnvKind::Plain,
            },
        );
        let dyn_v = emit(
            &mut m,
            b,
            Op::LoadPropDyn {
                object: ech_p[2],
                key: ech_p[3],
            },
        );
        let box_obj = alloc_object(&mut m, b);
        emit_void(
            &mut m,
            b,
            Op::StoreOwnPropName {
                object: box_obj,
                name: s_nested,
                value: dyn_v,
                kind: OwnStoreKind::OwnProp,
            },
        );
        let nested_v = emit(
            &mut m,
            b,
            Op::LoadProp {
                object: box_obj,
                name: s_nested,
            },
        );
        emit_void(
            &mut m,
            b,
            Op::PutLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                value: nested_v,
                kind: LexEnvKind::Plain,
            },
        );
        let lex_v = emit(
            &mut m,
            b,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                kind: LexEnvKind::Plain,
            },
        );
        let glob = emit(&mut m, b, Op::LoadGlobalObject);
        emit_void(
            &mut m,
            b,
            Op::StoreProp {
                object: glob,
                name: s_leaked_chain,
                value: lex_v,
            },
        );
        emit_void(&mut m, b, Op::PopLexEnv);
        emit_void(&mut m, b, Op::Return { value: None });
    }

    let (p_sp_ctor, w_p_sp_iid, w_p_sp_val, w_p_sp_init, prov_sp_iid) =
        mk_prov_ctor(&mut m, "SpreadViewParent", s_cb_sp, "spreadViewChan", fn_a);
    let (expose_sp_fn, esp_p) = add_static_func(&mut m, "exposeSpreadView", 0);
    {
        let b = entry_of(&m, expose_sp_fn);
        let copy_obj = alloc_object(&mut m, b);
        emit_void(
            &mut m,
            b,
            Op::CopyDataProps {
                dst: copy_obj,
                src: esp_p[2],
            },
        );
        let glob = emit(&mut m, b, Op::LoadGlobalObject);
        emit_void(
            &mut m,
            b,
            Op::StoreProp {
                object: glob,
                name: s_leaked_spread_view,
                value: copy_obj,
            },
        );
        emit_void(&mut m, b, Op::Return { value: None });
    }

    let mk_cons_ctor = |m: &mut erek_ir::Module,
                        name: &str,
                        backing: erek_ir::Sym,
                        alias_str: &str|
     -> (FuncId, InstId) {
        let (ctor, p) = add_static_func(m, name, 0);
        let b = entry_of(m, ctor);
        let sup = emit(
            m,
            b,
            Op::Call {
                callee: p[0],
                this: None,
                args: vec![],
                kind: CallKind::Super,
            },
        );
        let ic = emit(
            m,
            b,
            Op::LoadProp {
                object: sup,
                name: s_init_cons,
            },
        );
        let astr = load_string(m, b, alias_str);
        let w = emit(
            m,
            b,
            Op::Call {
                callee: ic,
                this: Some(sup),
                args: vec![astr],
                kind: CallKind::Dynamic,
            },
        );
        emit_void(
            m,
            b,
            Op::StoreOwnPropName {
                object: sup,
                name: backing,
                value: w,
                kind: OwnStoreKind::OwnProp,
            },
        );
        emit_void(m, b, Op::Return { value: Some(sup) });
        (ctor, inst_of(m, w))
    };
    let (c_chain_ctor, w_c_chain_iid) =
        mk_cons_ctor(&mut m, "ChainedDynChild", s_cons_chain, "chainedDynChan");
    let (c_sp_ctor, w_c_sp_iid) =
        mk_cons_ctor(&mut m, "SpreadViewChild", s_cons_sp, "spreadViewChan");

    let c_one = m.consts.intern(Const::Int32(1));
    let c_two = m.consts.intern(Const::Int32(2));
    let def_plain_cls_in = |m: &mut erek_ir::Module,
                            b: erek_ir::BlockId,
                            ctor: FuncId,
                            run_fn: FuncId|
     -> erek_ir::ValueId {
        let elems = vec![
            m.consts.intern(Const::String(s_run)),
            m.consts.intern(Const::method_ref(run_fn)),
            c_one,
        ];
        let arr = m.consts.push_array(elems);
        emit(
            m,
            b,
            Op::DefineClass(Box::new(DefineClassData {
                ctor,
                heritage: None,
                members: arr,
                member_attrs: Vec::new(),
                count: 0,
            })),
        )
    };

    // Factory functions + clean caller `caller_fn` (zero direct global stores, escapes via
    // `globalThis.leakedFactory = a` after `const a = []; a[0] = factory()`).
    let (fac_esc_fn, _) = add_static_func(&mut m, "makeFacEsc", 0);
    let fac_esc_cb_call = {
        let b = entry_of(&m, fac_esc_fn);
        let fac_esc_cls = def_plain_cls_in(&mut m, b, fac_esc_ctor, fac_esc_run);
        let inst_v = emit(
            &mut m,
            b,
            Op::Call {
                callee: fac_esc_cls,
                this: None,
                args: vec![],
                kind: CallKind::New,
            },
        );
        let run_cal = emit(
            &mut m,
            b,
            Op::LoadProp {
                object: inst_v,
                name: s_run,
            },
        );
        let _ = emit(
            &mut m,
            b,
            Op::Call {
                callee: run_cal,
                this: Some(inst_v),
                args: vec![],
                kind: CallKind::Dynamic,
            },
        );
        let cb_v = emit(
            &mut m,
            b,
            Op::LoadProp {
                object: inst_v,
                name: s_fn_prop,
            },
        );
        let c = emit_inst(
            &mut m,
            b,
            Op::Call {
                callee: cb_v,
                this: None,
                args: vec![],
                kind: CallKind::Dynamic,
            },
        );
        emit_void(
            &mut m,
            b,
            Op::Return {
                value: Some(inst_v),
            },
        );
        c
    };

    let (fac_clean_fn, _) = add_static_func(&mut m, "makeFacClean", 0);
    let fac_clean_cb_call = {
        let b = entry_of(&m, fac_clean_fn);
        let fac_clean_cls = def_plain_cls_in(&mut m, b, fac_clean_ctor, fac_clean_run);
        let inst_v = emit(
            &mut m,
            b,
            Op::Call {
                callee: fac_clean_cls,
                this: None,
                args: vec![],
                kind: CallKind::New,
            },
        );
        let cb_v = emit(
            &mut m,
            b,
            Op::LoadProp {
                object: inst_v,
                name: s_fn_prop,
            },
        );
        let c = emit_inst(
            &mut m,
            b,
            Op::Call {
                callee: cb_v,
                this: None,
                args: vec![],
                kind: CallKind::Dynamic,
            },
        );
        emit_void(
            &mut m,
            b,
            Op::Return {
                value: Some(inst_v),
            },
        );
        c
    };

    let mk_factory_fn = |m: &mut erek_ir::Module,
                         fn_name: &str,
                         ctor: FuncId,
                         run_fn: FuncId|
     -> (FuncId, InstId) {
        let (fac_fn, _) = add_static_func(m, fn_name, 0);
        let b = entry_of(m, fac_fn);
        let cls_v = def_plain_cls_in(m, b, ctor, run_fn);
        let inst_v = emit(
            m,
            b,
            Op::Call {
                callee: cls_v,
                this: None,
                args: vec![],
                kind: CallKind::New,
            },
        );
        let cb_v = emit(
            m,
            b,
            Op::LoadProp {
                object: inst_v,
                name: s_fn_prop,
            },
        );
        let c = emit_inst(
            m,
            b,
            Op::Call {
                callee: cb_v,
                this: None,
                args: vec![],
                kind: CallKind::Dynamic,
            },
        );
        emit_void(
            m,
            b,
            Op::Return {
                value: Some(inst_v),
            },
        );
        (fac_fn, c)
    };
    let (fac_idx_fn, fac_idx_cb_call) =
        mk_factory_fn(&mut m, "makeFacIdxExt", fac_idx_ctor, fac_idx_run);
    let (fac_box_fn, fac_box_cb_call) =
        mk_factory_fn(&mut m, "makeFacBoxExt", fac_box_ctor, fac_box_run);
    let (fac_dyn_fn, fac_dyn_cb_call) =
        mk_factory_fn(&mut m, "makeFacDynExt", fac_dyn_ctor, fac_dyn_run);
    let (fac_obj_push_fn, fac_obj_push_cb_call) = mk_factory_fn(
        &mut m,
        "makeFacObjPush",
        fac_obj_push_ctor,
        fac_obj_push_run,
    );
    let (fac_arr_shadow_fn, fac_arr_shadow_cb_call) = mk_factory_fn(
        &mut m,
        "makeFacArrShadow",
        fac_arr_shadow_ctor,
        fac_arr_shadow_run,
    );
    let (fac_nested_fn, fac_nested_cb_call) =
        mk_factory_fn(&mut m, "makeFacNested", fac_nested_ctor, fac_nested_run);
    let (fac_phi_fn, fac_phi_cb_call) =
        mk_factory_fn(&mut m, "makeFacPhi", fac_phi_ctor, fac_phi_run);
    let (fac_pop_fn, fac_pop_cb_call) =
        mk_factory_fn(&mut m, "makeFacPop", fac_pop_ctor, fac_pop_run);
    let (fac_shift_fn, fac_shift_cb_call) =
        mk_factory_fn(&mut m, "makeFacShift", fac_shift_ctor, fac_shift_run);
    let (fac_slice_fn, fac_slice_cb_call) =
        mk_factory_fn(&mut m, "makeFacSlice", fac_slice_ctor, fac_slice_run);
    let (fac_splice_fn, fac_splice_cb_call) =
        mk_factory_fn(&mut m, "makeFacSplice", fac_splice_ctor, fac_splice_run);

    let (caller_fn, cal_p) = add_static_func(&mut m, "cleanCaller", 2);
    {
        let b = entry_of(&m, caller_fn);
        let dyn_idx_param = cal_p[3];
        let unknown_fn_param = cal_p[4];
        let fe_clos = closure_of(&mut m, b, fac_esc_fn);
        let p_esc = emit(
            &mut m,
            b,
            Op::Call {
                callee: fe_clos,
                this: None,
                args: vec![],
                kind: CallKind::Direct,
            },
        );
        let a_esc = alloc_array(&mut m, b);
        let idx0 = const_value(&mut m, Const::Int32(0));
        emit_void(
            &mut m,
            b,
            Op::StorePropIdx {
                object: a_esc,
                index: idx0,
                value: p_esc,
            },
        );
        let glob = emit(&mut m, b, Op::LoadGlobalObject);
        emit_void(
            &mut m,
            b,
            Op::StoreProp {
                object: glob,
                name: s_leaked_fac,
                value: a_esc,
            },
        );

        // (a) `const a = [factory()]; globalThis.leakedFacIdx = a[0]` (`LoadPropIdx`)
        let f_idx_clos = closure_of(&mut m, b, fac_idx_fn);
        let p_idx = emit(
            &mut m,
            b,
            Op::Call {
                callee: f_idx_clos,
                this: None,
                args: vec![],
                kind: CallKind::Direct,
            },
        );
        let a_idx = alloc_array(&mut m, b);
        emit_void(
            &mut m,
            b,
            Op::StoreOwnPropIdx {
                object: a_idx,
                index: idx0,
                value: p_idx,
                kind: OwnStoreKind::OwnProp,
            },
        );
        let ext_idx = emit(
            &mut m,
            b,
            Op::LoadPropIdx {
                object: a_idx,
                index: idx0,
            },
        );
        emit_void(
            &mut m,
            b,
            Op::StoreProp {
                object: glob,
                name: s_leaked_fac_idx,
                value: ext_idx,
            },
        );

        // (b) `const boxObj = { box: factory() }; globalThis.leakedFacBox = boxObj.box` (`LoadProp`)
        let f_box_clos = closure_of(&mut m, b, fac_box_fn);
        let p_box = emit(
            &mut m,
            b,
            Op::Call {
                callee: f_box_clos,
                this: None,
                args: vec![],
                kind: CallKind::Direct,
            },
        );
        let box_c = alloc_object(&mut m, b);
        emit_void(
            &mut m,
            b,
            Op::StoreOwnPropName {
                object: box_c,
                name: s_box,
                value: p_box,
                kind: OwnStoreKind::OwnProp,
            },
        );
        let ext_box = emit(
            &mut m,
            b,
            Op::LoadProp {
                object: box_c,
                name: s_box,
            },
        );
        emit_void(
            &mut m,
            b,
            Op::StoreProp {
                object: glob,
                name: s_leaked_fac_box,
                value: ext_box,
            },
        );

        // (c) `const a = [factory()]; globalThis.leakedFacDyn = a[dynIdx]` (`LoadPropDyn`)
        let f_dyn_clos = closure_of(&mut m, b, fac_dyn_fn);
        let p_dyn = emit(
            &mut m,
            b,
            Op::Call {
                callee: f_dyn_clos,
                this: None,
                args: vec![],
                kind: CallKind::Direct,
            },
        );
        let a_dyn = alloc_array(&mut m, b);
        emit_void(
            &mut m,
            b,
            Op::StoreOwnPropIdx {
                object: a_dyn,
                index: idx0,
                value: p_dyn,
                kind: OwnStoreKind::OwnProp,
            },
        );
        let ext_dyn = emit(
            &mut m,
            b,
            Op::LoadPropDyn {
                object: a_dyn,
                key: dyn_idx_param,
            },
        );
        emit_void(
            &mut m,
            b,
            Op::StoreProp {
                object: glob,
                name: s_leaked_fac_dyn,
                value: ext_dyn,
            },
        );

        // (d) `const o = { push: unknownFn }; o.push(factory())` (`AllocObject` with `.push`)
        let f_op_clos = closure_of(&mut m, b, fac_obj_push_fn);
        let p_op = emit(
            &mut m,
            b,
            Op::Call {
                callee: f_op_clos,
                this: None,
                args: vec![],
                kind: CallKind::Direct,
            },
        );
        let fake_arr_obj = alloc_object(&mut m, b);
        emit_void(
            &mut m,
            b,
            Op::StoreOwnPropName {
                object: fake_arr_obj,
                name: s_push,
                value: unknown_fn_param,
                kind: OwnStoreKind::OwnProp,
            },
        );
        let fake_push_cal = emit(
            &mut m,
            b,
            Op::LoadProp {
                object: fake_arr_obj,
                name: s_push,
            },
        );
        let _ = emit(
            &mut m,
            b,
            Op::Call {
                callee: fake_push_cal,
                this: Some(fake_arr_obj),
                args: vec![p_op],
                kind: CallKind::Dynamic,
            },
        );

        // (e) `const a = []; a.push = unknownFn; a.push(factory())` (shadowed `AllocArray.push`)
        let f_as_clos = closure_of(&mut m, b, fac_arr_shadow_fn);
        let p_as = emit(
            &mut m,
            b,
            Op::Call {
                callee: f_as_clos,
                this: None,
                args: vec![],
                kind: CallKind::Direct,
            },
        );
        let shadowed_arr = alloc_array(&mut m, b);
        emit_void(
            &mut m,
            b,
            Op::StoreProp {
                object: shadowed_arr,
                name: s_push,
                value: unknown_fn_param,
            },
        );
        let shadowed_push_cal = emit(
            &mut m,
            b,
            Op::LoadProp {
                object: shadowed_arr,
                name: s_push,
            },
        );
        let _ = emit(
            &mut m,
            b,
            Op::Call {
                callee: shadowed_push_cal,
                this: Some(shadowed_arr),
                args: vec![p_as],
                kind: CallKind::Dynamic,
            },
        );

        // Positive control: unshadowed `AllocArray.push(cleanFactory())` + `a.length` read
        let fc_clos = closure_of(&mut m, b, fac_clean_fn);
        let p_clean = emit(
            &mut m,
            b,
            Op::Call {
                callee: fc_clos,
                this: None,
                args: vec![],
                kind: CallKind::Direct,
            },
        );
        let a_local = alloc_array(&mut m, b);
        let clean_push_cal = emit(
            &mut m,
            b,
            Op::LoadProp {
                object: a_local,
                name: s_push,
            },
        );
        let _ = emit(
            &mut m,
            b,
            Op::Call {
                callee: clean_push_cal,
                this: Some(a_local),
                args: vec![p_clean],
                kind: CallKind::Dynamic,
            },
        );
        let clean_len_v = emit(
            &mut m,
            b,
            Op::LoadProp {
                object: a_local,
                name: s_length,
            },
        );
        emit_void(
            &mut m,
            b,
            Op::StoreProp {
                object: glob,
                name: s_clean_len,
                value: clean_len_v,
            },
        );

        // (f) Nested extraction: `const outer = { inner: [factory()] }; globalThis.leakedFacNested = outer.inner[0]`
        let f_nest_clos = closure_of(&mut m, b, fac_nested_fn);
        let p_nest = emit(
            &mut m,
            b,
            Op::Call {
                callee: f_nest_clos,
                this: None,
                args: vec![],
                kind: CallKind::Direct,
            },
        );
        let inner_arr = alloc_array(&mut m, b);
        emit_void(
            &mut m,
            b,
            Op::StoreOwnPropIdx {
                object: inner_arr,
                index: idx0,
                value: p_nest,
                kind: OwnStoreKind::OwnProp,
            },
        );
        let outer_obj = alloc_object(&mut m, b);
        emit_void(
            &mut m,
            b,
            Op::StoreOwnPropName {
                object: outer_obj,
                name: s_inner,
                value: inner_arr,
                kind: OwnStoreKind::OwnProp,
            },
        );
        let loaded_inner = emit(
            &mut m,
            b,
            Op::LoadProp {
                object: outer_obj,
                name: s_inner,
            },
        );
        let loaded_nest_elem = emit(
            &mut m,
            b,
            Op::LoadPropIdx {
                object: loaded_inner,
                index: idx0,
            },
        );
        emit_void(
            &mut m,
            b,
            Op::StoreProp {
                object: glob,
                name: s_leaked_fac_nested,
                value: loaded_nest_elem,
            },
        );

        // (g) `pop` / `shift` / `slice` / `splice` extraction composition:
        // `[factory()].pop()`, `[factory()].shift()`, `[factory()].slice()[0]`, `[factory()].splice(0, 1)[0]`
        let idx1 = const_value(&mut m, Const::Int32(1));
        for (fac_fn, m_sym, m_args, take_idx0, leak_sym) in [
            (fac_pop_fn, s_pop, vec![], false, s_leaked_fac_pop),
            (fac_shift_fn, s_shift, vec![], false, s_leaked_fac_shift),
            (fac_slice_fn, s_slice, vec![], true, s_leaked_fac_slice),
            (
                fac_splice_fn,
                s_splice,
                vec![idx0, idx1],
                true,
                s_leaked_fac_splice,
            ),
        ] {
            let f_clos = closure_of(&mut m, b, fac_fn);
            let p_val = emit(
                &mut m,
                b,
                Op::Call {
                    callee: f_clos,
                    this: None,
                    args: vec![],
                    kind: CallKind::Direct,
                },
            );
            let arr_v = alloc_array(&mut m, b);
            emit_void(
                &mut m,
                b,
                Op::StoreOwnPropIdx {
                    object: arr_v,
                    index: idx0,
                    value: p_val,
                    kind: OwnStoreKind::OwnProp,
                },
            );
            let m_cal = emit(
                &mut m,
                b,
                Op::LoadProp {
                    object: arr_v,
                    name: m_sym,
                },
            );
            let m_res = emit(
                &mut m,
                b,
                Op::Call {
                    callee: m_cal,
                    this: Some(arr_v),
                    args: m_args,
                    kind: CallKind::Dynamic,
                },
            );
            let extracted_v = if take_idx0 {
                emit(
                    &mut m,
                    b,
                    Op::LoadPropIdx {
                        object: m_res,
                        index: idx0,
                    },
                )
            } else {
                m_res
            };
            emit_void(
                &mut m,
                b,
                Op::StoreProp {
                    object: glob,
                    name: leak_sym,
                    value: extracted_v,
                },
            );
        }

        // (h) `Phi` container extraction: `const arr = cond ? [factory()] : [other]; globalThis.leakedFacPhi = arr[0]`
        let b_phi_left = add_block(&mut m, caller_fn);
        let b_phi_right = add_block(&mut m, caller_fn);
        let b_phi_join = add_block(&mut m, caller_fn);
        emit_void(
            &mut m,
            b,
            Op::CondBranch {
                cond: dyn_idx_param,
                true_dest: b_phi_left,
                false_dest: b_phi_right,
            },
        );
        link(&mut m, b, b_phi_left);
        link(&mut m, b, b_phi_right);

        let f_phi_clos = closure_of(&mut m, b_phi_left, fac_phi_fn);
        let p_phi = emit(
            &mut m,
            b_phi_left,
            Op::Call {
                callee: f_phi_clos,
                this: None,
                args: vec![],
                kind: CallKind::Direct,
            },
        );
        let a_phi_l = alloc_array(&mut m, b_phi_left);
        emit_void(
            &mut m,
            b_phi_left,
            Op::StoreOwnPropIdx {
                object: a_phi_l,
                index: idx0,
                value: p_phi,
                kind: OwnStoreKind::OwnProp,
            },
        );
        emit_void(&mut m, b_phi_left, Op::Branch { dest: b_phi_join });
        link(&mut m, b_phi_left, b_phi_join);

        let a_phi_r = alloc_array(&mut m, b_phi_right);
        emit_void(
            &mut m,
            b_phi_right,
            Op::StoreOwnPropIdx {
                object: a_phi_r,
                index: idx0,
                value: unknown_fn_param,
                kind: OwnStoreKind::OwnProp,
            },
        );
        emit_void(&mut m, b_phi_right, Op::Branch { dest: b_phi_join });
        link(&mut m, b_phi_right, b_phi_join);

        let phi_arr = emit(
            &mut m,
            b_phi_join,
            Op::Phi {
                entries: vec![
                    PhiInput::normal(b_phi_left, a_phi_l),
                    PhiInput::normal(b_phi_right, a_phi_r),
                ],
            },
        );
        let ext_phi = emit(
            &mut m,
            b_phi_join,
            Op::LoadPropIdx {
                object: phi_arr,
                index: idx0,
            },
        );
        emit_void(
            &mut m,
            b_phi_join,
            Op::StoreProp {
                object: glob,
                name: s_leaked_fac_phi,
                value: ext_phi,
            },
        );
        emit_void(&mut m, b_phi_join, Op::Return { value: None });
    }

    let (entry_fn, entry_p) = add_static_func(&mut m, "entry_driver", 3);
    let eb = entry_of(&m, entry_fn);
    let spread_esc_cls = def_plain_cls_in(&mut m, eb, spread_esc_ctor, spread_esc_run);
    let dir_idx_cls = def_plain_cls_in(&mut m, eb, dir_idx_ctor, dir_idx_run);
    let dir_obj_push_cls = def_plain_cls_in(&mut m, eb, dir_obj_push_ctor, dir_obj_push_run);

    let mh_clos = closure_of(&mut m, eb, mut_helper);
    let _ = emit(
        &mut m,
        eb,
        Op::Call {
            callee: mh_clos,
            this: None,
            args: vec![entry_p[3], entry_p[4]],
            kind: CallKind::Direct,
        },
    );
    let cal_clos = closure_of(&mut m, eb, caller_fn);
    let _ = emit(
        &mut m,
        eb,
        Op::Call {
            callee: cal_clos,
            this: None,
            args: vec![entry_p[4], entry_p[5]],
            kind: CallKind::Direct,
        },
    );

    // Direct `const a = [new DirectIdxExtCls()]; globalThis.leakedDirectIdx = a[0]`
    let dir_idx_inst = emit(
        &mut m,
        eb,
        Op::Call {
            callee: dir_idx_cls,
            this: None,
            args: vec![],
            kind: CallKind::New,
        },
    );
    let dir_arr = alloc_array(&mut m, eb);
    let eb_idx0 = const_value(&mut m, Const::Int32(0));
    emit_void(
        &mut m,
        eb,
        Op::StoreOwnPropIdx {
            object: dir_arr,
            index: eb_idx0,
            value: dir_idx_inst,
            kind: OwnStoreKind::OwnProp,
        },
    );
    let dir_ext = emit(
        &mut m,
        eb,
        Op::LoadPropIdx {
            object: dir_arr,
            index: eb_idx0,
        },
    );
    let eb_glob = emit(&mut m, eb, Op::LoadGlobalObject);
    emit_void(
        &mut m,
        eb,
        Op::StoreProp {
            object: eb_glob,
            name: s_leaked_direct_idx,
            value: dir_ext,
        },
    );
    let dir_idx_cb = emit(
        &mut m,
        eb,
        Op::LoadProp {
            object: dir_idx_inst,
            name: s_fn_prop,
        },
    );
    let dir_idx_cb_call = emit_inst(
        &mut m,
        eb,
        Op::Call {
            callee: dir_idx_cb,
            this: None,
            args: vec![],
            kind: CallKind::Dynamic,
        },
    );

    // Direct `const o = { push: unknownFn }; o.push(new DirectObjPushCls())`
    let dir_op_inst = emit(
        &mut m,
        eb,
        Op::Call {
            callee: dir_obj_push_cls,
            this: None,
            args: vec![],
            kind: CallKind::New,
        },
    );
    let dir_fake_obj = alloc_object(&mut m, eb);
    emit_void(
        &mut m,
        eb,
        Op::StoreOwnPropName {
            object: dir_fake_obj,
            name: s_push,
            value: entry_p[5],
            kind: OwnStoreKind::OwnProp,
        },
    );
    let dir_fake_push = emit(
        &mut m,
        eb,
        Op::LoadProp {
            object: dir_fake_obj,
            name: s_push,
        },
    );
    let _ = emit(
        &mut m,
        eb,
        Op::Call {
            callee: dir_fake_push,
            this: Some(dir_fake_obj),
            args: vec![dir_op_inst],
            kind: CallKind::Dynamic,
        },
    );
    let dir_op_cb = emit(
        &mut m,
        eb,
        Op::LoadProp {
            object: dir_op_inst,
            name: s_fn_prop,
        },
    );
    let dir_obj_push_cb_call = emit_inst(
        &mut m,
        eb,
        Op::Call {
            callee: dir_op_cb,
            this: None,
            args: vec![],
            kind: CallKind::Dynamic,
        },
    );

    // `const o = { inst: new SpreadEscCls() }; const copy = { ...o }; globalThis.leakedSpread = copy;`
    let sp_inst = emit(
        &mut m,
        eb,
        Op::Call {
            callee: spread_esc_cls,
            this: None,
            args: vec![],
            kind: CallKind::New,
        },
    );
    let box1 = alloc_object(&mut m, eb);
    emit_void(
        &mut m,
        eb,
        Op::StoreOwnPropName {
            object: box1,
            name: s_inst,
            value: sp_inst,
            kind: OwnStoreKind::OwnProp,
        },
    );
    let box2 = alloc_object(&mut m, eb);
    emit_void(
        &mut m,
        eb,
        Op::CopyDataProps {
            dst: box2,
            src: box1,
        },
    );
    let glob = emit(&mut m, eb, Op::LoadGlobalObject);
    emit_void(
        &mut m,
        eb,
        Op::StoreProp {
            object: glob,
            name: s_leaked_spread,
            value: box2,
        },
    );
    let sp_cb = emit(
        &mut m,
        eb,
        Op::LoadProp {
            object: sp_inst,
            name: s_fn_prop,
        },
    );
    let spread_esc_cb_call = emit_inst(
        &mut m,
        eb,
        Op::Call {
            callee: sp_cb,
            this: None,
            args: vec![],
            kind: CallKind::Dynamic,
        },
    );

    let view_base = emit(
        &mut m,
        eb,
        Op::TryGetGlobal {
            name: s_view_base,
            default: None,
        },
    );
    let def_view_cls = |m: &mut erek_ir::Module,
                        ctor: FuncId,
                        g_sym: erek_ir::Sym,
                        g_fn: FuncId,
                        m_opt: Option<FuncId>|
     -> (erek_ir::ValueId, InstId) {
        let mut elems = vec![
            m.consts.intern(Const::String(g_sym)),
            m.consts
                .intern(Const::method_ref_with_kind(g_fn, LitMethodKind::Getter)),
        ];
        if let Some(mf) = m_opt {
            elems.push(m.consts.intern(Const::String(s_expose)));
            elems.push(m.consts.intern(Const::method_ref(mf)));
            elems.push(c_two);
        } else {
            elems.push(c_one);
        }
        let arr = m.consts.push_array(elems);
        let cls_v = emit(
            m,
            eb,
            Op::DefineClass(Box::new(DefineClassData {
                ctor,
                heritage: Some(view_base),
                members: arr,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );
        (cls_v, inst_of(m, cls_v))
    };
    let (p_chain_cls, p_chain_site) = def_view_cls(
        &mut m,
        p_chain_ctor,
        s_cb_chain_prop,
        g_p_chain,
        Some(expose_chain_fn),
    );
    let (c_chain_cls, c_chain_site) =
        def_view_cls(&mut m, c_chain_ctor, s_cons_chain_prop, g_c_chain, None);
    let (p_sp_cls, p_sp_site) =
        def_view_cls(&mut m, p_sp_ctor, s_cb_sp_prop, g_p_sp, Some(expose_sp_fn));
    let (c_sp_cls, c_sp_site) = def_view_cls(&mut m, c_sp_ctor, s_cons_sp_prop, g_c_sp, None);

    let p_chain_inst = emit(
        &mut m,
        eb,
        Op::Call {
            callee: p_chain_cls,
            this: None,
            args: vec![],
            kind: CallKind::New,
        },
    );
    let c_chain_inst = emit(
        &mut m,
        eb,
        Op::Call {
            callee: c_chain_cls,
            this: None,
            args: vec![],
            kind: CallKind::New,
        },
    );
    let p_sp_inst = emit(
        &mut m,
        eb,
        Op::Call {
            callee: p_sp_cls,
            this: None,
            args: vec![],
            kind: CallKind::New,
        },
    );
    let c_sp_inst = emit(
        &mut m,
        eb,
        Op::Call {
            callee: c_sp_cls,
            this: None,
            args: vec![],
            kind: CallKind::New,
        },
    );

    for (p_inst, ex_args) in [(p_chain_inst, vec![entry_p[4]]), (p_sp_inst, vec![])] {
        let ex_cal = emit(
            &mut m,
            eb,
            Op::LoadProp {
                object: p_inst,
                name: s_expose,
            },
        );
        let _ = emit(
            &mut m,
            eb,
            Op::Call {
                callee: ex_cal,
                this: Some(p_inst),
                args: ex_args,
                kind: CallKind::Dynamic,
            },
        );
    }

    let emit_child_read =
        |m: &mut erek_ir::Module, recv: erek_ir::ValueId, prop_sym: erek_ir::Sym| -> InstId {
            let bf = emit(
                m,
                eb,
                Op::LoadProp {
                    object: recv,
                    name: prop_sym,
                },
            );
            emit_inst(
                m,
                eb,
                Op::Call {
                    callee: bf,
                    this: None,
                    args: vec![],
                    kind: CallKind::Dynamic,
                },
            )
        };
    let c_chain_call = emit_child_read(&mut m, c_chain_inst, s_cons_chain_prop);
    let c_sp_call = emit_child_read(&mut m, c_sp_inst, s_cons_sp_prop);

    emit_void(&mut m, eb, Op::Return { value: None });
    let rep = verify_module(&m);
    assert!(rep.is_ok(), "{rep:?}");

    let links = ModuleLinkTable::build(&m);
    let lex_env = StaticLexEnvIndex::build(&m, &links);
    let coroutines = CoroutineIndex::build(&m);
    let mut reactive =
        ReactiveModelIndex::from_es_accessors_with_links_and_lex_env(&m, &links, &lex_env);
    reactive
        .reactive_view_classes
        .extend([p_chain_site, c_chain_site, p_sp_site, c_sp_site]);
    reactive.view_related_funcs.extend([
        p_chain_ctor,
        g_p_chain,
        expose_chain_fn,
        c_chain_ctor,
        g_c_chain,
        p_sp_ctor,
        g_p_sp,
        expose_sp_fn,
        c_sp_ctor,
        g_c_sp,
    ]);
    for (site, prop, backing, getter) in [
        (p_chain_site, s_cb_chain_prop, s_cb_chain, g_p_chain),
        (c_chain_site, s_cons_chain_prop, s_cons_chain, g_c_chain),
        (p_sp_site, s_cb_sp_prop, s_cb_sp, g_p_sp),
        (c_sp_site, s_cons_sp_prop, s_cons_sp, g_c_sp),
    ] {
        reactive.bridges_by_class.insert(
            site,
            vec![ReactiveAccessorBridge {
                class_site: site,
                prop,
                backing_prop: backing,
                getter,
                setter: None,
                unwraps_observed: false,
            }],
        );
    }
    for (w_iid, func, kind, init_arg) in [
        (
            w_p_chain_iid,
            p_chain_ctor,
            ReactiveWrapperKind::ObservedLocal,
            Some(w_p_chain_init),
        ),
        (
            w_c_chain_iid,
            c_chain_ctor,
            ReactiveWrapperKind::ContextConsume {
                alias: s_chan_chain,
            },
            None,
        ),
        (
            w_p_sp_iid,
            p_sp_ctor,
            ReactiveWrapperKind::ObservedLocal,
            Some(w_p_sp_init),
        ),
        (
            w_c_sp_iid,
            c_sp_ctor,
            ReactiveWrapperKind::ContextConsume { alias: s_chan_sp },
            None,
        ),
    ] {
        reactive.wrapper_calls.insert(
            w_iid,
            WrapperCallSite {
                func,
                kind,
                init_arg,
                channel_domain: None,
                channel_key_val: None,
                channel_key: None,
                channel_two_way: false,
            },
        );
    }
    for (call_inst, func, alias, value) in [
        (prov_chain_iid, p_chain_ctor, s_chan_chain, w_p_chain_val),
        (prov_sp_iid, p_sp_ctor, s_chan_sp, w_p_sp_val),
    ] {
        reactive.provide_calls_by_inst.insert(
            call_inst,
            ContextProvideSite {
                call_inst,
                func,
                alias,
                value,
            },
        );
    }
    for (func, load_inst, recv, call_iid) in wrapper_gets {
        reactive.wrapper_method_calls.insert(
            call_iid,
            WrapperMethodSite {
                func,
                load_inst,
                recv,
                op: WrapperMethodOp::Get,
            },
        );
    }
    reactive.rebuild_derived_tables();

    let base_cg = CallGraph::build_with_reactive(&m, &links, &reactive);
    let closed = ClosedDispatchIndex::build_with_reactive(
        &m,
        &links,
        &lex_env,
        &coroutines,
        &reactive,
        &base_cg,
        &NoAliasOracle,
        None,
        false,
    );

    // Unshadowed local `a_local.push(cleanFactory()); a_local.length` keeps `FacCleanCls` sealed:
    assert!(closed.is_call_closed(fac_clean_cb_call));
    assert_eq!(
        closed.resolved_callees(fac_clean_cb_call),
        Some([fn_clean].as_slice())
    );

    // Escaping factory container (`a = []; a[0] = makeFacEsc(); globalThis.leakedFactory = a`),
    // nested/Phi/pop/shift/slice/splice container extractions, escaping object-spread container
    // (`copy = { ...{ inst: new SpreadEscCls() } }`), chained dynamic/object-literal/lexical cell
    // leak, and `{ ...this }` spread leak must all stay open:
    for (label, open_call) in [
        ("FacEscCls.cb()", fac_esc_cb_call),
        ("FacIdxExtCls.cb()", fac_idx_cb_call),
        ("FacBoxExtCls.cb()", fac_box_cb_call),
        ("FacDynExtCls.cb()", fac_dyn_cb_call),
        ("FacObjPushCls.cb()", fac_obj_push_cb_call),
        ("FacArrShadowCls.cb()", fac_arr_shadow_cb_call),
        ("FacNestedExtCls.cb()", fac_nested_cb_call),
        ("FacPhiExtCls.cb()", fac_phi_cb_call),
        ("FacPopExtCls.cb()", fac_pop_cb_call),
        ("FacShiftExtCls.cb()", fac_shift_cb_call),
        ("FacSliceExtCls.cb()", fac_slice_cb_call),
        ("FacSpliceExtCls.cb()", fac_splice_cb_call),
        ("DirectIdxExtCls.cb()", dir_idx_cb_call),
        ("DirectObjPushCls.cb()", dir_obj_push_cb_call),
        ("SpreadEscCls.cb()", spread_esc_cb_call),
        ("ChainedDynChild.consChain()", c_chain_call),
        ("SpreadViewChild.consSp()", c_sp_call),
    ] {
        assert!(
            !closed.is_call_closed(open_call),
            "{label} ({open_call:?}) must remain open under container/chained escape"
        );
        assert_eq!(closed.resolved_callees(open_call), None);
    }

    // Sub-case A: `Object.defineProperty(Array.prototype, "push", { value: unknownFn });`
    // must shadow `Array.prototype.push` and unseal `const a = []; a.push(new C())` (and factory
    // `a2.push(factory())`) under `NoAliasOracle`.
    {
        let mut mp = mk_module();
        let (fn_init, _) = add_static_func(&mut mp, "fnInit", 0);
        {
            let b = entry_of(&mp, fn_init);
            emit_void(&mut mp, b, Op::Return { value: None });
        }
        let s_obj = intern(&mut mp, "Object");
        let s_arr = intern(&mut mp, "Array");
        let s_proto = intern(&mut mp, "prototype");
        let s_def_prop = intern(&mut mp, "defineProperty");
        let s_push_p = intern(&mut mp, "push");
        let s_val = intern(&mut mp, "value");
        let s_run_p = intern(&mut mp, "run");
        let s_cb_p = intern(&mut mp, "cb");
        let c_one_p = mp.consts.intern(Const::Int32(1));

        let mk_cls = |mp: &mut erek_ir::Module, name: &str| -> (FuncId, FuncId) {
            let (ctor, cp) = add_static_func(mp, name, 0);
            {
                let b = entry_of(mp, ctor);
                let cb_v = closure_of(mp, b, fn_init);
                emit_void(
                    mp,
                    b,
                    Op::StoreOwnPropName {
                        object: cp[2],
                        name: s_cb_p,
                        value: cb_v,
                        kind: OwnStoreKind::OwnProp,
                    },
                );
                emit_void(mp, b, Op::Return { value: Some(cp[2]) });
            }
            let (run_f, _) = add_static_func(mp, &format!("{name}_run"), 0);
            {
                let b = entry_of(mp, run_f);
                emit_void(mp, b, Op::Return { value: None });
            }
            (ctor, run_f)
        };
        let (dir_ctor, dir_run) = mk_cls(&mut mp, "ProtoShadowDirectCls");
        let (fac_ctor, fac_run) = mk_cls(&mut mp, "ProtoShadowFacCls");

        let (fac_fn_p, _) = add_static_func(&mut mp, "makeProtoShadowFac", 0);
        let fac_run_call = {
            let b = entry_of(&mp, fac_fn_p);
            let elems = vec![
                mp.consts.intern(Const::String(s_run_p)),
                mp.consts.intern(Const::method_ref(fac_run)),
                c_one_p,
            ];
            let arr = mp.consts.push_array(elems);
            let cls_v = emit(
                &mut mp,
                b,
                Op::DefineClass(Box::new(DefineClassData {
                    ctor: fac_ctor,
                    heritage: None,
                    members: arr,
                    member_attrs: Vec::new(),
                    count: 0,
                })),
            );
            let inst_v = emit(
                &mut mp,
                b,
                Op::Call {
                    callee: cls_v,
                    this: None,
                    args: vec![],
                    kind: CallKind::New,
                },
            );
            let run_cal = emit(
                &mut mp,
                b,
                Op::LoadProp {
                    object: inst_v,
                    name: s_run_p,
                },
            );
            let call_iid = emit_inst(
                &mut mp,
                b,
                Op::Call {
                    callee: run_cal,
                    this: Some(inst_v),
                    args: vec![],
                    kind: CallKind::Dynamic,
                },
            );
            emit_void(
                &mut mp,
                b,
                Op::Return {
                    value: Some(inst_v),
                },
            );
            call_iid
        };

        let (drv_fn, drv_p) = add_static_func(&mut mp, "proto_shadow_driver", 1);
        let dir_run_call = {
            let b = entry_of(&mp, drv_fn);
            let unknown_fn = drv_p[3];
            let obj_g = emit(
                &mut mp,
                b,
                Op::TryGetGlobal {
                    name: s_obj,
                    default: None,
                },
            );
            let arr_g = emit(
                &mut mp,
                b,
                Op::TryGetGlobal {
                    name: s_arr,
                    default: None,
                },
            );
            let arr_proto = emit(
                &mut mp,
                b,
                Op::LoadProp {
                    object: arr_g,
                    name: s_proto,
                },
            );
            let desc = alloc_object(&mut mp, b);
            emit_void(
                &mut mp,
                b,
                Op::StoreOwnPropName {
                    object: desc,
                    name: s_val,
                    value: unknown_fn,
                    kind: OwnStoreKind::OwnProp,
                },
            );
            let k_push = const_value(&mut mp, Const::String(s_push_p));
            let dp_cal = emit(
                &mut mp,
                b,
                Op::LoadProp {
                    object: obj_g,
                    name: s_def_prop,
                },
            );
            let _ = emit(
                &mut mp,
                b,
                Op::Call {
                    callee: dp_cal,
                    this: Some(obj_g),
                    args: vec![arr_proto, k_push, desc],
                    kind: CallKind::Dynamic,
                },
            );

            let elems = vec![
                mp.consts.intern(Const::String(s_run_p)),
                mp.consts.intern(Const::method_ref(dir_run)),
                c_one_p,
            ];
            let arr = mp.consts.push_array(elems);
            let dir_cls = emit(
                &mut mp,
                b,
                Op::DefineClass(Box::new(DefineClassData {
                    ctor: dir_ctor,
                    heritage: None,
                    members: arr,
                    member_attrs: Vec::new(),
                    count: 0,
                })),
            );
            let c_inst = emit(
                &mut mp,
                b,
                Op::Call {
                    callee: dir_cls,
                    this: None,
                    args: vec![],
                    kind: CallKind::New,
                },
            );
            let a1 = alloc_array(&mut mp, b);
            let a1_push = emit(
                &mut mp,
                b,
                Op::LoadProp {
                    object: a1,
                    name: s_push_p,
                },
            );
            let _ = emit(
                &mut mp,
                b,
                Op::Call {
                    callee: a1_push,
                    this: Some(a1),
                    args: vec![c_inst],
                    kind: CallKind::Dynamic,
                },
            );
            let run_cal = emit(
                &mut mp,
                b,
                Op::LoadProp {
                    object: c_inst,
                    name: s_run_p,
                },
            );
            let call_iid = emit_inst(
                &mut mp,
                b,
                Op::Call {
                    callee: run_cal,
                    this: Some(c_inst),
                    args: vec![],
                    kind: CallKind::Dynamic,
                },
            );

            let fac_clos = closure_of(&mut mp, b, fac_fn_p);
            let p_inst = emit(
                &mut mp,
                b,
                Op::Call {
                    callee: fac_clos,
                    this: None,
                    args: vec![],
                    kind: CallKind::Direct,
                },
            );
            let a2 = alloc_array(&mut mp, b);
            let a2_push = emit(
                &mut mp,
                b,
                Op::LoadProp {
                    object: a2,
                    name: s_push_p,
                },
            );
            let _ = emit(
                &mut mp,
                b,
                Op::Call {
                    callee: a2_push,
                    this: Some(a2),
                    args: vec![p_inst],
                    kind: CallKind::Dynamic,
                },
            );
            emit_void(&mut mp, b, Op::Return { value: None });
            call_iid
        };

        let rep_p = verify_module(&mp);
        assert!(rep_p.is_ok(), "{rep_p:?}");
        let links_p = ModuleLinkTable::build(&mp);
        let cg_p = CallGraph::build_with_links(&mp, &links_p);
        let closed_p =
            ClosedDispatchIndex::build_default(&mp, &links_p, &cg_p, &NoAliasOracle, None);
        assert!(
            !closed_p.is_call_closed(dir_run_call),
            "Object.defineProperty(Array.prototype, 'push', ...) must unseal a.push(new C())"
        );
        assert!(
            !closed_p.is_call_closed(fac_run_call),
            "Object.defineProperty(Array.prototype, 'push', ...) must unseal a2.push(factory())"
        );
    }

    // Sub-case B: Direct & extracted-instance prototype mutation under `NoAliasOracle`:
    // `const c = new C(); [c][0].__proto__ = other; c.run()` and
    // `const c2 = new C2(); [c2][0]["__proto__"] = other; c2.run()`.
    {
        let mut mi = mk_module();
        let s_proto_k = intern(&mut mi, "__proto__");
        let s_run_m = intern(&mut mi, "run");
        let s_clean_m = intern(&mut mi, "cleanRun");
        let c_one_i = mi.consts.intern(Const::Int32(1));

        let mk_proto_cls = |mi: &mut erek_ir::Module, name: &str| -> (FuncId, FuncId) {
            let (ctor, cp) = add_static_func(mi, name, 0);
            {
                let b = entry_of(mi, ctor);
                emit_void(mi, b, Op::Return { value: Some(cp[2]) });
            }
            let (run_f, _) = add_static_func(mi, &format!("{name}_run"), 0);
            {
                let b = entry_of(mi, run_f);
                emit_void(mi, b, Op::Return { value: None });
            }
            (ctor, run_f)
        };
        let (c1_ctor, c1_run) = mk_proto_cls(&mut mi, "ProtoMutDirectCls");
        let (c2_ctor, c2_run) = mk_proto_cls(&mut mi, "ProtoMutDynCls");
        let (clean_ctor, clean_run) = mk_proto_cls(&mut mi, "UnmutatedProtoCls");

        let (drv_fn, drv_p) = add_static_func(&mut mi, "proto_mut_driver", 1);
        let (c1_run_call, c2_run_call, clean_run_call) = {
            let b = entry_of(&mi, drv_fn);
            let other_proto = drv_p[3];
            let idx0 = const_value(&mut mi, Const::Int32(0));

            let def_cls =
                |mi: &mut erek_ir::Module, ctor: FuncId, m_sym: erek_ir::Sym, m_fn: FuncId| {
                    let elems = vec![
                        mi.consts.intern(Const::String(m_sym)),
                        mi.consts.intern(Const::method_ref(m_fn)),
                        c_one_i,
                    ];
                    let arr = mi.consts.push_array(elems);
                    emit(
                        mi,
                        b,
                        Op::DefineClass(Box::new(DefineClassData {
                            ctor,
                            heritage: None,
                            members: arr,
                            member_attrs: Vec::new(),
                            count: 0,
                        })),
                    )
                };
            let cls1 = def_cls(&mut mi, c1_ctor, s_run_m, c1_run);
            let cls2 = def_cls(&mut mi, c2_ctor, s_run_m, c2_run);
            let cls_clean = def_cls(&mut mi, clean_ctor, s_clean_m, clean_run);

            // `const c = new C(); [c][0].__proto__ = other; c.run()`
            let c1 = emit(
                &mut mi,
                b,
                Op::Call {
                    callee: cls1,
                    this: None,
                    args: vec![],
                    kind: CallKind::New,
                },
            );
            let arr1 = alloc_array(&mut mi, b);
            emit_void(
                &mut mi,
                b,
                Op::StoreOwnPropIdx {
                    object: arr1,
                    index: idx0,
                    value: c1,
                    kind: OwnStoreKind::OwnProp,
                },
            );
            let ext1 = emit(
                &mut mi,
                b,
                Op::LoadPropIdx {
                    object: arr1,
                    index: idx0,
                },
            );
            emit_void(
                &mut mi,
                b,
                Op::StoreProp {
                    object: ext1,
                    name: s_proto_k,
                    value: other_proto,
                },
            );
            let c1_cal = emit(
                &mut mi,
                b,
                Op::LoadProp {
                    object: c1,
                    name: s_run_m,
                },
            );
            let call1 = emit_inst(
                &mut mi,
                b,
                Op::Call {
                    callee: c1_cal,
                    this: Some(c1),
                    args: vec![],
                    kind: CallKind::Dynamic,
                },
            );

            // `const c2 = new C2(); [c2][0]["__proto__"] = other; c2.run()`
            let c2 = emit(
                &mut mi,
                b,
                Op::Call {
                    callee: cls2,
                    this: None,
                    args: vec![],
                    kind: CallKind::New,
                },
            );
            let arr2 = alloc_array(&mut mi, b);
            emit_void(
                &mut mi,
                b,
                Op::StoreOwnPropIdx {
                    object: arr2,
                    index: idx0,
                    value: c2,
                    kind: OwnStoreKind::OwnProp,
                },
            );
            let ext2 = emit(
                &mut mi,
                b,
                Op::LoadPropIdx {
                    object: arr2,
                    index: idx0,
                },
            );
            let k_proto = const_value(&mut mi, Const::String(s_proto_k));
            emit_void(
                &mut mi,
                b,
                Op::StorePropDyn {
                    object: ext2,
                    key: k_proto,
                    value: other_proto,
                },
            );
            let c2_cal = emit(
                &mut mi,
                b,
                Op::LoadProp {
                    object: c2,
                    name: s_run_m,
                },
            );
            let call2 = emit_inst(
                &mut mi,
                b,
                Op::Call {
                    callee: c2_cal,
                    this: Some(c2),
                    args: vec![],
                    kind: CallKind::Dynamic,
                },
            );

            // Unmutated sibling class remains closed:
            let clean_inst = emit(
                &mut mi,
                b,
                Op::Call {
                    callee: cls_clean,
                    this: None,
                    args: vec![],
                    kind: CallKind::New,
                },
            );
            let clean_cal = emit(
                &mut mi,
                b,
                Op::LoadProp {
                    object: clean_inst,
                    name: s_clean_m,
                },
            );
            let call_clean = emit_inst(
                &mut mi,
                b,
                Op::Call {
                    callee: clean_cal,
                    this: Some(clean_inst),
                    args: vec![],
                    kind: CallKind::Dynamic,
                },
            );
            emit_void(&mut mi, b, Op::Return { value: None });
            (call1, call2, call_clean)
        };

        let rep_i = verify_module(&mi);
        assert!(rep_i.is_ok(), "{rep_i:?}");
        let links_i = ModuleLinkTable::build(&mi);
        let cg_i = CallGraph::build_with_links(&mi, &links_i);
        let closed_i =
            ClosedDispatchIndex::build_default(&mi, &links_i, &cg_i, &NoAliasOracle, None);
        assert!(
            !closed_i.is_call_closed(c1_run_call),
            "[c][0].__proto__ = other must unseal C under NoAliasOracle"
        );
        assert!(
            !closed_i.is_call_closed(c2_run_call),
            "[c2][0]['__proto__'] = other must unseal C2 under NoAliasOracle"
        );
        assert!(closed_i.is_call_closed(clean_run_call));
        assert_eq!(
            closed_i.resolved_callees(clean_run_call),
            Some([clean_run].as_slice())
        );
    }

    // Sub-case C: Inherited indexed setter on `Array.prototype`:
    // `Object.defineProperty(Array.prototype, "0", { set: unknownFn });`
    // must unseal `[].push(c)`, `const a = []; a[0] = c2`, and factory `a2[0] = factory()`.
    {
        let mut ms = mk_module();
        let s_obj = intern(&mut ms, "Object");
        let s_arr = intern(&mut ms, "Array");
        let s_proto = intern(&mut ms, "prototype");
        let s_def_prop = intern(&mut ms, "defineProperty");
        let s_zero = intern(&mut ms, "0");
        let s_set = intern(&mut ms, "set");
        let s_push_s = intern(&mut ms, "push");
        let s_run_s = intern(&mut ms, "run");
        let c_one_s = ms.consts.intern(Const::Int32(1));

        let mk_cls = |ms: &mut erek_ir::Module, name: &str| -> (FuncId, FuncId) {
            let (ctor, cp) = add_static_func(ms, name, 0);
            {
                let b = entry_of(ms, ctor);
                emit_void(ms, b, Op::Return { value: Some(cp[2]) });
            }
            let (run_f, _) = add_static_func(ms, &format!("{name}_run"), 0);
            {
                let b = entry_of(ms, run_f);
                emit_void(ms, b, Op::Return { value: None });
            }
            (ctor, run_f)
        };
        let (c1_ctor, c1_run) = mk_cls(&mut ms, "IdxSetterPushCls");
        let (c2_ctor, c2_run) = mk_cls(&mut ms, "IdxSetterAssignCls");
        let (c3_ctor, c3_run) = mk_cls(&mut ms, "IdxSetterFacCls");

        let (fac_fn_s, _) = add_static_func(&mut ms, "makeIdxSetterFac", 0);
        let c3_run_call = {
            let b = entry_of(&ms, fac_fn_s);
            let elems = vec![
                ms.consts.intern(Const::String(s_run_s)),
                ms.consts.intern(Const::method_ref(c3_run)),
                c_one_s,
            ];
            let arr = ms.consts.push_array(elems);
            let cls_v = emit(
                &mut ms,
                b,
                Op::DefineClass(Box::new(DefineClassData {
                    ctor: c3_ctor,
                    heritage: None,
                    members: arr,
                    member_attrs: Vec::new(),
                    count: 0,
                })),
            );
            let inst_v = emit(
                &mut ms,
                b,
                Op::Call {
                    callee: cls_v,
                    this: None,
                    args: vec![],
                    kind: CallKind::New,
                },
            );
            let run_cal = emit(
                &mut ms,
                b,
                Op::LoadProp {
                    object: inst_v,
                    name: s_run_s,
                },
            );
            let call_iid = emit_inst(
                &mut ms,
                b,
                Op::Call {
                    callee: run_cal,
                    this: Some(inst_v),
                    args: vec![],
                    kind: CallKind::Dynamic,
                },
            );
            emit_void(
                &mut ms,
                b,
                Op::Return {
                    value: Some(inst_v),
                },
            );
            call_iid
        };

        let (drv_fn, drv_p) = add_static_func(&mut ms, "idx_setter_driver", 1);
        let (c1_run_call, c2_run_call) = {
            let b = entry_of(&ms, drv_fn);
            let unknown_fn = drv_p[3];
            let idx0 = const_value(&mut ms, Const::Int32(0));
            let obj_g = emit(
                &mut ms,
                b,
                Op::TryGetGlobal {
                    name: s_obj,
                    default: None,
                },
            );
            let arr_g = emit(
                &mut ms,
                b,
                Op::TryGetGlobal {
                    name: s_arr,
                    default: None,
                },
            );
            let arr_proto = emit(
                &mut ms,
                b,
                Op::LoadProp {
                    object: arr_g,
                    name: s_proto,
                },
            );
            let desc = alloc_object(&mut ms, b);
            emit_void(
                &mut ms,
                b,
                Op::StoreOwnPropName {
                    object: desc,
                    name: s_set,
                    value: unknown_fn,
                    kind: OwnStoreKind::OwnProp,
                },
            );
            let k_zero = const_value(&mut ms, Const::String(s_zero));
            let dp_cal = emit(
                &mut ms,
                b,
                Op::LoadProp {
                    object: obj_g,
                    name: s_def_prop,
                },
            );
            let _ = emit(
                &mut ms,
                b,
                Op::Call {
                    callee: dp_cal,
                    this: Some(obj_g),
                    args: vec![arr_proto, k_zero, desc],
                    kind: CallKind::Dynamic,
                },
            );

            let def_cls = |ms: &mut erek_ir::Module, ctor: FuncId, run_f: FuncId| {
                let elems = vec![
                    ms.consts.intern(Const::String(s_run_s)),
                    ms.consts.intern(Const::method_ref(run_f)),
                    c_one_s,
                ];
                let arr = ms.consts.push_array(elems);
                emit(
                    ms,
                    b,
                    Op::DefineClass(Box::new(DefineClassData {
                        ctor,
                        heritage: None,
                        members: arr,
                        member_attrs: Vec::new(),
                        count: 0,
                    })),
                )
            };
            let cls1 = def_cls(&mut ms, c1_ctor, c1_run);
            let cls2 = def_cls(&mut ms, c2_ctor, c2_run);

            // `const c = new C(); [].push(c); c.run()`
            let c1 = emit(
                &mut ms,
                b,
                Op::Call {
                    callee: cls1,
                    this: None,
                    args: vec![],
                    kind: CallKind::New,
                },
            );
            let a_push_arr = alloc_array(&mut ms, b);
            let push_cal = emit(
                &mut ms,
                b,
                Op::LoadProp {
                    object: a_push_arr,
                    name: s_push_s,
                },
            );
            let _ = emit(
                &mut ms,
                b,
                Op::Call {
                    callee: push_cal,
                    this: Some(a_push_arr),
                    args: vec![c1],
                    kind: CallKind::Dynamic,
                },
            );
            let c1_cal = emit(
                &mut ms,
                b,
                Op::LoadProp {
                    object: c1,
                    name: s_run_s,
                },
            );
            let call1 = emit_inst(
                &mut ms,
                b,
                Op::Call {
                    callee: c1_cal,
                    this: Some(c1),
                    args: vec![],
                    kind: CallKind::Dynamic,
                },
            );

            // `const a = []; a[0] = new C2(); c2.run()`
            let c2 = emit(
                &mut ms,
                b,
                Op::Call {
                    callee: cls2,
                    this: None,
                    args: vec![],
                    kind: CallKind::New,
                },
            );
            let a_idx_arr = alloc_array(&mut ms, b);
            emit_void(
                &mut ms,
                b,
                Op::StorePropIdx {
                    object: a_idx_arr,
                    index: idx0,
                    value: c2,
                },
            );
            let c2_cal = emit(
                &mut ms,
                b,
                Op::LoadProp {
                    object: c2,
                    name: s_run_s,
                },
            );
            let call2 = emit_inst(
                &mut ms,
                b,
                Op::Call {
                    callee: c2_cal,
                    this: Some(c2),
                    args: vec![],
                    kind: CallKind::Dynamic,
                },
            );

            // `const a2 = []; a2[0] = makeIdxSetterFac();`
            let fac_clos = closure_of(&mut ms, b, fac_fn_s);
            let c3_ret = emit(
                &mut ms,
                b,
                Op::Call {
                    callee: fac_clos,
                    this: None,
                    args: vec![],
                    kind: CallKind::Direct,
                },
            );
            let a_fac_arr = alloc_array(&mut ms, b);
            emit_void(
                &mut ms,
                b,
                Op::StorePropIdx {
                    object: a_fac_arr,
                    index: idx0,
                    value: c3_ret,
                },
            );
            emit_void(&mut ms, b, Op::Return { value: None });
            (call1, call2)
        };

        let rep_s = verify_module(&ms);
        assert!(rep_s.is_ok(), "{rep_s:?}");
        let links_s = ModuleLinkTable::build(&ms);
        let cg_s = CallGraph::build_with_links(&ms, &links_s);
        let erek_analysis::dataflow::pta::PtaParts {
            graph: pta_cg_s,
            tables: tables_s,
            stats: stats_s,
        } = analyze(&ms, &cg_s, &PtaConfig::default()).into_parts();
        assert!(!stats_s.capped);
        for cid in [c1_run_call, c2_run_call, c3_run_call] {
            assert!(
                pta_cg_s
                    .edge_at(cid)
                    .is_some_and(|e| !e.resolution_complete),
                "PTA CallGraph must reopen unsealed class call {cid:?} under Array.prototype[0] setter"
            );
        }
        let embedded_closed_s = tables_s
            .closed_dispatch()
            .expect("whole-module PTA closed dispatch")
            .clone();
        let pta_oracle_s = Rung2AliasOracle::new(&ms, tables_s, stats_s);
        for (mode, closed_s) in [
            (
                "NoAliasOracle",
                ClosedDispatchIndex::build_default(&ms, &links_s, &cg_s, &NoAliasOracle, None),
            ),
            (
                "Rung2AliasOracle",
                ClosedDispatchIndex::build_default(&ms, &links_s, &cg_s, &pta_oracle_s, None),
            ),
            ("PTA::closed_dispatch", (*embedded_closed_s).clone()),
        ] {
            assert!(
                !closed_s.is_call_closed(c1_run_call),
                "{mode}: Object.defineProperty(Array.prototype, '0', {{ set }}) must unseal [].push(c)"
            );
            assert!(
                !closed_s.is_call_closed(c2_run_call),
                "{mode}: Object.defineProperty(Array.prototype, '0', {{ set }}) must unseal a[0] = c2"
            );
            assert!(
                !closed_s.is_call_closed(c3_run_call),
                "{mode}: Object.defineProperty(Array.prototype, '0', {{ set }}) must unseal a2[0] = factory()"
            );
        }
    }

    // Sub-case D: Reflective `globalThis` mutation:
    // `Object.defineProperty(globalThis, "Boolean", { value: unknownFn }); Boolean(c); c.run()`
    // and `globalThis.Boolean(c2); c2.run()`.
    {
        let mut mg = mk_module();
        let s_obj = intern(&mut mg, "Object");
        let s_def_prop = intern(&mut mg, "defineProperty");
        let s_bool = intern(&mut mg, "Boolean");
        let s_val = intern(&mut mg, "value");
        let s_run_g = intern(&mut mg, "run");
        let c_one_g = mg.consts.intern(Const::Int32(1));

        let mk_cls = |mg: &mut erek_ir::Module, name: &str| -> (FuncId, FuncId) {
            let (ctor, cp) = add_static_func(mg, name, 0);
            {
                let b = entry_of(mg, ctor);
                emit_void(mg, b, Op::Return { value: Some(cp[2]) });
            }
            let (run_f, _) = add_static_func(mg, &format!("{name}_run"), 0);
            {
                let b = entry_of(mg, run_f);
                emit_void(mg, b, Op::Return { value: None });
            }
            (ctor, run_f)
        };
        let (c1_ctor, c1_run) = mk_cls(&mut mg, "GlobalBoolDirectCls");
        let (c2_ctor, c2_run) = mk_cls(&mut mg, "GlobalBoolPropCls");

        let (drv_fn, drv_p) = add_static_func(&mut mg, "global_bool_driver", 1);
        let (c1_run_call, c2_run_call) = {
            let b = entry_of(&mg, drv_fn);
            let unknown_fn = drv_p[3];
            let g_this = emit(&mut mg, b, Op::LoadGlobalObject);
            let obj_g = emit(
                &mut mg,
                b,
                Op::TryGetGlobal {
                    name: s_obj,
                    default: None,
                },
            );
            let desc = alloc_object(&mut mg, b);
            emit_void(
                &mut mg,
                b,
                Op::StoreOwnPropName {
                    object: desc,
                    name: s_val,
                    value: unknown_fn,
                    kind: OwnStoreKind::OwnProp,
                },
            );
            let k_bool = const_value(&mut mg, Const::String(s_bool));
            let dp_cal = emit(
                &mut mg,
                b,
                Op::LoadProp {
                    object: obj_g,
                    name: s_def_prop,
                },
            );
            let _ = emit(
                &mut mg,
                b,
                Op::Call {
                    callee: dp_cal,
                    this: Some(obj_g),
                    args: vec![g_this, k_bool, desc],
                    kind: CallKind::Dynamic,
                },
            );

            let def_cls = |mg: &mut erek_ir::Module, ctor: FuncId, run_f: FuncId| {
                let elems = vec![
                    mg.consts.intern(Const::String(s_run_g)),
                    mg.consts.intern(Const::method_ref(run_f)),
                    c_one_g,
                ];
                let arr = mg.consts.push_array(elems);
                emit(
                    mg,
                    b,
                    Op::DefineClass(Box::new(DefineClassData {
                        ctor,
                        heritage: None,
                        members: arr,
                        member_attrs: Vec::new(),
                        count: 0,
                    })),
                )
            };
            let cls1 = def_cls(&mut mg, c1_ctor, c1_run);
            let cls2 = def_cls(&mut mg, c2_ctor, c2_run);

            let c1 = emit(
                &mut mg,
                b,
                Op::Call {
                    callee: cls1,
                    this: None,
                    args: vec![],
                    kind: CallKind::New,
                },
            );
            let bool_g = emit(
                &mut mg,
                b,
                Op::TryGetGlobal {
                    name: s_bool,
                    default: None,
                },
            );
            let _ = emit(
                &mut mg,
                b,
                Op::Call {
                    callee: bool_g,
                    this: None,
                    args: vec![c1],
                    kind: CallKind::Dynamic,
                },
            );
            let c1_cal = emit(
                &mut mg,
                b,
                Op::LoadProp {
                    object: c1,
                    name: s_run_g,
                },
            );
            let call1 = emit_inst(
                &mut mg,
                b,
                Op::Call {
                    callee: c1_cal,
                    this: Some(c1),
                    args: vec![],
                    kind: CallKind::Dynamic,
                },
            );

            let c2 = emit(
                &mut mg,
                b,
                Op::Call {
                    callee: cls2,
                    this: None,
                    args: vec![],
                    kind: CallKind::New,
                },
            );
            let g_bool_prop = emit(
                &mut mg,
                b,
                Op::LoadProp {
                    object: g_this,
                    name: s_bool,
                },
            );
            let _ = emit(
                &mut mg,
                b,
                Op::Call {
                    callee: g_bool_prop,
                    this: Some(g_this),
                    args: vec![c2],
                    kind: CallKind::Dynamic,
                },
            );
            let c2_cal = emit(
                &mut mg,
                b,
                Op::LoadProp {
                    object: c2,
                    name: s_run_g,
                },
            );
            let call2 = emit_inst(
                &mut mg,
                b,
                Op::Call {
                    callee: c2_cal,
                    this: Some(c2),
                    args: vec![],
                    kind: CallKind::Dynamic,
                },
            );
            emit_void(&mut mg, b, Op::Return { value: None });
            (call1, call2)
        };

        let rep_g = verify_module(&mg);
        assert!(rep_g.is_ok(), "{rep_g:?}");
        let links_g = ModuleLinkTable::build(&mg);
        let lex_g = StaticLexEnvIndex::build(&mg, &links_g);
        let coro_g = CoroutineIndex::build(&mg);
        let react_g =
            ReactiveModelIndex::from_es_accessors_with_links_and_lex_env(&mg, &links_g, &lex_g);
        let cg_g = CallGraph::build_with_links(&mg, &links_g);
        let erek_analysis::dataflow::pta::PtaParts {
            graph: pta_cg_g,
            tables: tables_g,
            stats: stats_g,
        } = analyze(&mg, &cg_g, &PtaConfig::default()).into_parts();
        assert!(!stats_g.capped);
        for cid in [c1_run_call, c2_run_call] {
            assert!(
                pta_cg_g
                    .edge_at(cid)
                    .is_some_and(|e| !e.resolution_complete),
                "PTA CallGraph must reopen unsealed class call {cid:?} under reflective globalThis.Boolean"
            );
        }
        let embedded_closed_g = tables_g
            .closed_dispatch()
            .expect("whole-module PTA closed dispatch")
            .clone();
        let pta_oracle_g = Rung2AliasOracle::new(&mg, tables_g, stats_g);
        for (mode, closed_g) in [
            (
                "NoAliasOracle",
                ClosedDispatchIndex::build_default(&mg, &links_g, &cg_g, &NoAliasOracle, None),
            ),
            (
                "build_with_reactive(false)",
                ClosedDispatchIndex::build_with_reactive(
                    &mg,
                    &links_g,
                    &lex_g,
                    &coro_g,
                    &react_g,
                    &cg_g,
                    &NoAliasOracle,
                    None,
                    false,
                ),
            ),
            (
                "Rung2AliasOracle",
                ClosedDispatchIndex::build_default(&mg, &links_g, &cg_g, &pta_oracle_g, None),
            ),
            ("PTA::closed_dispatch", (*embedded_closed_g).clone()),
        ] {
            assert!(
                !closed_g.is_call_closed(c1_run_call),
                "{mode}: Object.defineProperty(globalThis, 'Boolean', ...) must unseal Boolean(c)"
            );
            assert!(
                !closed_g.is_call_closed(c2_run_call),
                "{mode}: Object.defineProperty(globalThis, 'Boolean', ...) must unseal globalThis.Boolean(c2)"
            );
        }
    }

    // Sub-case E: `Phi`-carrying nullish value on dynamic-key `__proto__` check:
    // `const c = new C(); c[dynKey] = cond ? null : 0; c.run()` under `NoAliasOracle`.
    {
        let mut mn = mk_module();
        let s_run_n = intern(&mut mn, "run");
        let s_clean_n = intern(&mut mn, "cleanRun");
        let c_one_n = mn.consts.intern(Const::Int32(1));

        let mk_cls = |mn: &mut erek_ir::Module, name: &str| -> (FuncId, FuncId) {
            let (ctor, cp) = add_static_func(mn, name, 0);
            {
                let b = entry_of(mn, ctor);
                emit_void(mn, b, Op::Return { value: Some(cp[2]) });
            }
            let (run_f, _) = add_static_func(mn, &format!("{name}_run"), 0);
            {
                let b = entry_of(mn, run_f);
                emit_void(mn, b, Op::Return { value: None });
            }
            (ctor, run_f)
        };
        let (c_ctor, c_run) = mk_cls(&mut mn, "PhiNullProtoCls");
        let (clean_ctor, clean_run) = mk_cls(&mut mn, "PhiNullCleanCls");

        let (drv_fn, drv_p) = add_static_func(&mut mn, "phi_null_proto_driver", 2);
        let (c_run_call, clean_run_call) = {
            let b = entry_of(&mn, drv_fn);
            let cond_v = drv_p[3];
            let dyn_key = drv_p[4];

            let def_cls =
                |mn: &mut erek_ir::Module, ctor: FuncId, m_sym: erek_ir::Sym, run_f: FuncId| {
                    let elems = vec![
                        mn.consts.intern(Const::String(m_sym)),
                        mn.consts.intern(Const::method_ref(run_f)),
                        c_one_n,
                    ];
                    let arr = mn.consts.push_array(elems);
                    emit(
                        mn,
                        b,
                        Op::DefineClass(Box::new(DefineClassData {
                            ctor,
                            heritage: None,
                            members: arr,
                            member_attrs: Vec::new(),
                            count: 0,
                        })),
                    )
                };
            let cls_c = def_cls(&mut mn, c_ctor, s_run_n, c_run);
            let cls_clean = def_cls(&mut mn, clean_ctor, s_clean_n, clean_run);

            let c_inst = emit(
                &mut mn,
                b,
                Op::Call {
                    callee: cls_c,
                    this: None,
                    args: vec![],
                    kind: CallKind::New,
                },
            );
            let clean_inst = emit(
                &mut mn,
                b,
                Op::Call {
                    callee: cls_clean,
                    this: None,
                    args: vec![],
                    kind: CallKind::New,
                },
            );

            let b_null = add_block(&mut mn, drv_fn);
            let b_zero = add_block(&mut mn, drv_fn);
            let b_join = add_block(&mut mn, drv_fn);
            let v_null = const_value(&mut mn, Const::Null);
            let v_zero = const_value(&mut mn, Const::Int32(0));

            emit_void(
                &mut mn,
                b,
                Op::CondBranch {
                    cond: cond_v,
                    true_dest: b_null,
                    false_dest: b_zero,
                },
            );
            link(&mut mn, b, b_null);
            link(&mut mn, b, b_zero);

            let arm_null = emit(&mut mn, b_null, Op::Mov { src: v_null });
            emit_void(&mut mn, b_null, Op::Branch { dest: b_join });
            link(&mut mn, b_null, b_join);

            let arm_zero = emit(&mut mn, b_zero, Op::Mov { src: v_zero });
            emit_void(&mut mn, b_zero, Op::Branch { dest: b_join });
            link(&mut mn, b_zero, b_join);

            let phi_val = emit(
                &mut mn,
                b_join,
                Op::Phi {
                    entries: vec![
                        PhiInput::normal(b_null, arm_null),
                        PhiInput::normal(b_zero, arm_zero),
                    ],
                },
            );
            emit_void(
                &mut mn,
                b_join,
                Op::StorePropDyn {
                    object: c_inst,
                    key: dyn_key,
                    value: phi_val,
                },
            );
            let c_cal = emit(
                &mut mn,
                b_join,
                Op::LoadProp {
                    object: c_inst,
                    name: s_run_n,
                },
            );
            let call_c = emit_inst(
                &mut mn,
                b_join,
                Op::Call {
                    callee: c_cal,
                    this: Some(c_inst),
                    args: vec![],
                    kind: CallKind::Dynamic,
                },
            );
            // ECMA-262 `obj.__proto__ = undefined` is a no-op (`OrdinarySetPrototypeOf`
            // only mutates `[[Prototype]]` on `Object` or `Null`), so `clean_inst[dynKey] = undefined`
            // must leave `PhiNullCleanCls` sealed!
            let v_undef = const_value(&mut mn, Const::Undefined);
            emit_void(
                &mut mn,
                b_join,
                Op::StorePropDyn {
                    object: clean_inst,
                    key: dyn_key,
                    value: v_undef,
                },
            );
            let clean_cal = emit(
                &mut mn,
                b_join,
                Op::LoadProp {
                    object: clean_inst,
                    name: s_clean_n,
                },
            );
            let call_clean = emit_inst(
                &mut mn,
                b_join,
                Op::Call {
                    callee: clean_cal,
                    this: Some(clean_inst),
                    args: vec![],
                    kind: CallKind::Dynamic,
                },
            );
            emit_void(&mut mn, b_join, Op::Return { value: None });
            (call_c, call_clean)
        };

        let rep_n = verify_module(&mn);
        assert!(rep_n.is_ok(), "{rep_n:?}");
        let links_n = ModuleLinkTable::build(&mn);
        let cg_n = CallGraph::build_with_links(&mn, &links_n);
        let closed_n =
            ClosedDispatchIndex::build_default(&mn, &links_n, &cg_n, &NoAliasOracle, None);
        assert!(
            !closed_n.is_call_closed(c_run_call),
            "c[dynKey] = cond ? null : 0 must unseal C under NoAliasOracle"
        );
        assert!(closed_n.is_call_closed(clean_run_call));
        assert_eq!(
            closed_n.resolved_callees(clean_run_call),
            Some([clean_run].as_slice())
        );
    }

    // Sub-case F: Standalone `unknown(Array.prototype); const a = []; a[0] = c; c.run()`
    // (with zero other mutators in the module) under BOTH `NoAliasOracle` and whole-module PTA.
    {
        let mut ma = mk_module();
        let s_arr = intern(&mut ma, "Array");
        let s_proto = intern(&mut ma, "prototype");
        let s_run_a = intern(&mut ma, "run");
        let c_one_a = ma.consts.intern(Const::Int32(1));

        let (c_ctor, cp) = add_static_func(&mut ma, "CarrierEscCls", 0);
        {
            let b = entry_of(&ma, c_ctor);
            emit_void(&mut ma, b, Op::Return { value: Some(cp[2]) });
        }
        let (c_run, _) = add_static_func(&mut ma, "CarrierEscCls_run", 0);
        {
            let b = entry_of(&ma, c_run);
            emit_void(&mut ma, b, Op::Return { value: None });
        }

        let (drv_fn, drv_p) = add_static_func(&mut ma, "carrier_esc_driver", 1);
        let c_run_call = {
            let b = entry_of(&ma, drv_fn);
            let unknown_fn = drv_p[3];
            let idx0 = const_value(&mut ma, Const::Int32(0));
            let arr_g = emit(
                &mut ma,
                b,
                Op::TryGetGlobal {
                    name: s_arr,
                    default: None,
                },
            );
            let arr_proto = emit(
                &mut ma,
                b,
                Op::LoadProp {
                    object: arr_g,
                    name: s_proto,
                },
            );
            let _ = emit(
                &mut ma,
                b,
                Op::Call {
                    callee: unknown_fn,
                    this: None,
                    args: vec![arr_proto],
                    kind: CallKind::Dynamic,
                },
            );

            let elems = vec![
                ma.consts.intern(Const::String(s_run_a)),
                ma.consts.intern(Const::method_ref(c_run)),
                c_one_a,
            ];
            let arr_mem = ma.consts.push_array(elems);
            let cls_c = emit(
                &mut ma,
                b,
                Op::DefineClass(Box::new(DefineClassData {
                    ctor: c_ctor,
                    heritage: None,
                    members: arr_mem,
                    member_attrs: Vec::new(),
                    count: 0,
                })),
            );
            let c_inst = emit(
                &mut ma,
                b,
                Op::Call {
                    callee: cls_c,
                    this: None,
                    args: vec![],
                    kind: CallKind::New,
                },
            );
            let a_local = alloc_array(&mut ma, b);
            emit_void(
                &mut ma,
                b,
                Op::StorePropIdx {
                    object: a_local,
                    index: idx0,
                    value: c_inst,
                },
            );
            let c_cal = emit(
                &mut ma,
                b,
                Op::LoadProp {
                    object: c_inst,
                    name: s_run_a,
                },
            );
            let call_iid = emit_inst(
                &mut ma,
                b,
                Op::Call {
                    callee: c_cal,
                    this: Some(c_inst),
                    args: vec![],
                    kind: CallKind::Dynamic,
                },
            );
            emit_void(&mut ma, b, Op::Return { value: None });
            call_iid
        };

        let rep_a = verify_module(&ma);
        assert!(rep_a.is_ok(), "{rep_a:?}");
        let links_a = ModuleLinkTable::build(&ma);
        let cg_a = CallGraph::build_with_links(&ma, &links_a);
        let erek_analysis::dataflow::pta::PtaParts {
            graph: pta_cg_a,
            tables: tables_a,
            stats: stats_a,
        } = analyze(&ma, &cg_a, &PtaConfig::default()).into_parts();
        assert!(!stats_a.capped);
        assert!(
            pta_cg_a
                .edge_at(c_run_call)
                .is_some_and(|e| !e.resolution_complete),
            "PTA CallGraph must reopen unsealed class call under unknown(Array.prototype)"
        );
        let embedded_closed_a = tables_a
            .closed_dispatch()
            .expect("whole-module PTA closed dispatch")
            .clone();
        let pta_oracle_a = Rung2AliasOracle::new(&ma, tables_a, stats_a);
        for (mode, closed_a) in [
            (
                "NoAliasOracle",
                ClosedDispatchIndex::build_default(&ma, &links_a, &cg_a, &NoAliasOracle, None),
            ),
            (
                "Rung2AliasOracle",
                ClosedDispatchIndex::build_default(&ma, &links_a, &cg_a, &pta_oracle_a, None),
            ),
            ("PTA::closed_dispatch", (*embedded_closed_a).clone()),
        ] {
            assert!(
                !closed_a.is_call_closed(c_run_call),
                "{mode}: standalone unknown(Array.prototype); a[0] = c must unseal C"
            );
        }
    }

    // Sub-case G: Standalone `const a = []; a.__proto__ = unknownProto; a[0] = c; c.run()`
    // (and `Object.defineProperty(a2, "0", { set: unknownFn }); a2[0] = c2; c2.run()`)
    // under BOTH `NoAliasOracle` and whole-module PTA.
    {
        let mut mc = mk_module();
        let s_proto_k = intern(&mut mc, "__proto__");
        let s_obj = intern(&mut mc, "Object");
        let s_def_prop = intern(&mut mc, "defineProperty");
        let s_zero = intern(&mut mc, "0");
        let s_set = intern(&mut mc, "set");
        let s_run_c = intern(&mut mc, "run");
        let c_one_c = mc.consts.intern(Const::Int32(1));

        let mk_cls = |mc: &mut erek_ir::Module, name: &str| -> (FuncId, FuncId) {
            let (ctor, cp) = add_static_func(mc, name, 0);
            {
                let b = entry_of(mc, ctor);
                emit_void(mc, b, Op::Return { value: Some(cp[2]) });
            }
            let (run_f, _) = add_static_func(mc, &format!("{name}_run"), 0);
            {
                let b = entry_of(mc, run_f);
                emit_void(mc, b, Op::Return { value: None });
            }
            (ctor, run_f)
        };
        let (c1_ctor, c1_run) = mk_cls(&mut mc, "FreshArrProtoMutCls");
        let (c2_ctor, c2_run) = mk_cls(&mut mc, "FreshArrDefPropCls");

        let (drv_fn, drv_p) = add_static_func(&mut mc, "fresh_cont_proto_driver", 2);
        let (c1_run_call, c2_run_call) = {
            let b = entry_of(&mc, drv_fn);
            let unknown_proto = drv_p[3];
            let unknown_fn = drv_p[4];
            let idx0 = const_value(&mut mc, Const::Int32(0));

            let def_cls = |mc: &mut erek_ir::Module, ctor: FuncId, run_f: FuncId| {
                let elems = vec![
                    mc.consts.intern(Const::String(s_run_c)),
                    mc.consts.intern(Const::method_ref(run_f)),
                    c_one_c,
                ];
                let arr = mc.consts.push_array(elems);
                emit(
                    mc,
                    b,
                    Op::DefineClass(Box::new(DefineClassData {
                        ctor,
                        heritage: None,
                        members: arr,
                        member_attrs: Vec::new(),
                        count: 0,
                    })),
                )
            };
            let cls1 = def_cls(&mut mc, c1_ctor, c1_run);
            let cls2 = def_cls(&mut mc, c2_ctor, c2_run);

            // `const a = []; a.__proto__ = unknownProto; a[0] = c; c.run()`
            let a1 = alloc_array(&mut mc, b);
            emit_void(
                &mut mc,
                b,
                Op::StoreProp {
                    object: a1,
                    name: s_proto_k,
                    value: unknown_proto,
                },
            );
            let c1 = emit(
                &mut mc,
                b,
                Op::Call {
                    callee: cls1,
                    this: None,
                    args: vec![],
                    kind: CallKind::New,
                },
            );
            emit_void(
                &mut mc,
                b,
                Op::StorePropIdx {
                    object: a1,
                    index: idx0,
                    value: c1,
                },
            );
            let c1_cal = emit(
                &mut mc,
                b,
                Op::LoadProp {
                    object: c1,
                    name: s_run_c,
                },
            );
            let call1 = emit_inst(
                &mut mc,
                b,
                Op::Call {
                    callee: c1_cal,
                    this: Some(c1),
                    args: vec![],
                    kind: CallKind::Dynamic,
                },
            );

            // `const a2 = []; Object.defineProperty(a2, "0", { set: unknownFn }); a2[0] = c2; c2.run()`
            let a2 = alloc_array(&mut mc, b);
            let obj_g = emit(
                &mut mc,
                b,
                Op::TryGetGlobal {
                    name: s_obj,
                    default: None,
                },
            );
            let dp_cal = emit(
                &mut mc,
                b,
                Op::LoadProp {
                    object: obj_g,
                    name: s_def_prop,
                },
            );
            let k_zero = const_value(&mut mc, Const::String(s_zero));
            let desc = alloc_object(&mut mc, b);
            emit_void(
                &mut mc,
                b,
                Op::StoreOwnPropName {
                    object: desc,
                    name: s_set,
                    value: unknown_fn,
                    kind: OwnStoreKind::OwnProp,
                },
            );
            let _ = emit(
                &mut mc,
                b,
                Op::Call {
                    callee: dp_cal,
                    this: Some(obj_g),
                    args: vec![a2, k_zero, desc],
                    kind: CallKind::Dynamic,
                },
            );
            let c2 = emit(
                &mut mc,
                b,
                Op::Call {
                    callee: cls2,
                    this: None,
                    args: vec![],
                    kind: CallKind::New,
                },
            );
            emit_void(
                &mut mc,
                b,
                Op::StorePropIdx {
                    object: a2,
                    index: idx0,
                    value: c2,
                },
            );
            let c2_cal = emit(
                &mut mc,
                b,
                Op::LoadProp {
                    object: c2,
                    name: s_run_c,
                },
            );
            let call2 = emit_inst(
                &mut mc,
                b,
                Op::Call {
                    callee: c2_cal,
                    this: Some(c2),
                    args: vec![],
                    kind: CallKind::Dynamic,
                },
            );
            emit_void(&mut mc, b, Op::Return { value: None });
            (call1, call2)
        };

        let rep_c = verify_module(&mc);
        assert!(rep_c.is_ok(), "{rep_c:?}");
        let links_c = ModuleLinkTable::build(&mc);
        let cg_c = CallGraph::build_with_links(&mc, &links_c);
        let erek_analysis::dataflow::pta::PtaParts {
            graph: pta_cg_c,
            tables: tables_c,
            stats: stats_c,
        } = analyze(&mc, &cg_c, &PtaConfig::default()).into_parts();
        assert!(!stats_c.capped);
        for cid in [c1_run_call, c2_run_call] {
            assert!(
                pta_cg_c
                    .edge_at(cid)
                    .is_some_and(|e| !e.resolution_complete),
                "PTA CallGraph must reopen unsealed class call {cid:?} under custom container proto/descriptor"
            );
        }
        let embedded_closed_c = tables_c
            .closed_dispatch()
            .expect("whole-module PTA closed dispatch")
            .clone();
        let pta_oracle_c = Rung2AliasOracle::new(&mc, tables_c, stats_c);
        for (mode, closed_c) in [
            (
                "NoAliasOracle",
                ClosedDispatchIndex::build_default(&mc, &links_c, &cg_c, &NoAliasOracle, None),
            ),
            (
                "Rung2AliasOracle",
                ClosedDispatchIndex::build_default(&mc, &links_c, &cg_c, &pta_oracle_c, None),
            ),
            ("PTA::closed_dispatch", (*embedded_closed_c).clone()),
        ] {
            assert!(
                !closed_c.is_call_closed(c1_run_call),
                "{mode}: a.__proto__ = unknownProto; a[0] = c must unseal C"
            );
            assert!(
                !closed_c.is_call_closed(c2_run_call),
                "{mode}: Object.defineProperty(a2, '0', {{ set }}); a2[0] = c2 must unseal C2"
            );
        }
    }

    // Sub-case H (Positive control): Calling `Boolean(unrelatedVal)` as `callee` in a clean
    // module must NOT self-poison `may_have_open_inherited_setter`, keeping
    // `const a = []; a[0] = new CleanCls(); clean.run()` closed under both oracles!
    {
        let mut mb = mk_module();
        let s_bool = intern(&mut mb, "Boolean");
        let s_run_b = intern(&mut mb, "run");
        let c_one_b = mb.consts.intern(Const::Int32(1));

        let (noop_f, _) = add_static_func(&mut mb, "noopMut", 0);
        {
            let b = entry_of(&mb, noop_f);
            emit_void(&mut mb, b, Op::Return { value: None });
        }
        let (clean_ctor, cp) = add_static_func(&mut mb, "CleanBoolSibCls", 0);
        {
            let b = entry_of(&mb, clean_ctor);
            emit_void(&mut mb, b, Op::Return { value: Some(cp[2]) });
        }
        let (clean_run, _) = add_static_func(&mut mb, "CleanBoolSibCls_run", 0);
        {
            let b = entry_of(&mb, clean_run);
            emit_void(&mut mb, b, Op::Return { value: None });
        }

        let (drv_fn, drv_p) = add_static_func(&mut mb, "clean_bool_driver", 3);
        let clean_run_call = {
            let b = entry_of(&mb, drv_fn);
            let unrelated_v = drv_p[3];
            let noop_target = drv_p[4];
            let noop_key = drv_p[5];
            let idx0 = const_value(&mut mb, Const::Int32(0));

            // Keep `inst_mutator_funcs` active via benign noop closure dynamic store and
            // `globalThis[noopKey] = undefined` while calling `Boolean(unrelatedVal)` as `callee`.
            let g_this_b = emit(&mut mb, b, Op::LoadGlobalObject);
            let v_undef_b = const_value(&mut mb, Const::Undefined);
            emit_void(
                &mut mb,
                b,
                Op::StorePropDyn {
                    object: g_this_b,
                    key: noop_key,
                    value: v_undef_b,
                },
            );
            let noop_clos = closure_of(&mut mb, b, noop_f);
            emit_void(
                &mut mb,
                b,
                Op::StorePropDyn {
                    object: noop_target,
                    key: noop_key,
                    value: noop_clos,
                },
            );
            let bool_g = emit(
                &mut mb,
                b,
                Op::TryGetGlobal {
                    name: s_bool,
                    default: None,
                },
            );
            let _ = emit(
                &mut mb,
                b,
                Op::Call {
                    callee: bool_g,
                    this: None,
                    args: vec![unrelated_v],
                    kind: CallKind::Dynamic,
                },
            );

            let elems = vec![
                mb.consts.intern(Const::String(s_run_b)),
                mb.consts.intern(Const::method_ref(clean_run)),
                c_one_b,
            ];
            let arr_mem = mb.consts.push_array(elems);
            let cls_clean = emit(
                &mut mb,
                b,
                Op::DefineClass(Box::new(DefineClassData {
                    ctor: clean_ctor,
                    heritage: None,
                    members: arr_mem,
                    member_attrs: Vec::new(),
                    count: 0,
                })),
            );
            let clean_inst = emit(
                &mut mb,
                b,
                Op::Call {
                    callee: cls_clean,
                    this: None,
                    args: vec![],
                    kind: CallKind::New,
                },
            );
            let a_clean = alloc_array(&mut mb, b);
            emit_void(
                &mut mb,
                b,
                Op::StorePropIdx {
                    object: a_clean,
                    index: idx0,
                    value: clean_inst,
                },
            );
            let run_cal = emit(
                &mut mb,
                b,
                Op::LoadProp {
                    object: clean_inst,
                    name: s_run_b,
                },
            );
            let call_iid = emit_inst(
                &mut mb,
                b,
                Op::Call {
                    callee: run_cal,
                    this: Some(clean_inst),
                    args: vec![],
                    kind: CallKind::Dynamic,
                },
            );
            emit_void(&mut mb, b, Op::Return { value: None });
            call_iid
        };

        let rep_b = verify_module(&mb);
        assert!(rep_b.is_ok(), "{rep_b:?}");
        let links_b = ModuleLinkTable::build(&mb);
        let cg_b = CallGraph::build_with_links(&mb, &links_b);
        let erek_analysis::dataflow::pta::PtaParts {
            graph: pta_cg_b,
            tables: tables_b,
            stats: stats_b,
        } = analyze(&mb, &cg_b, &PtaConfig::default()).into_parts();
        assert!(!stats_b.capped);
        assert!(
            pta_cg_b
                .edge_at(clean_run_call)
                .is_some_and(|e| e.resolution_complete),
            "PTA CallGraph must keep CleanBoolSibCls.run() complete when Boolean(unrelatedVal) is called"
        );
        let embedded_closed_b = tables_b
            .closed_dispatch()
            .expect("whole-module PTA closed dispatch")
            .clone();
        let pta_oracle_b = Rung2AliasOracle::new(&mb, tables_b, stats_b);
        for (mode, closed_b) in [
            (
                "NoAliasOracle",
                ClosedDispatchIndex::build_default(&mb, &links_b, &cg_b, &NoAliasOracle, None),
            ),
            (
                "Rung2AliasOracle",
                ClosedDispatchIndex::build_default(&mb, &links_b, &cg_b, &pta_oracle_b, None),
            ),
            ("PTA::closed_dispatch", (*embedded_closed_b).clone()),
        ] {
            assert!(
                closed_b.is_call_closed(clean_run_call),
                "{mode}: Boolean(unrelatedVal) must NOT poison local container store a[0] = clean"
            );
            assert_eq!(
                closed_b.resolved_callees(clean_run_call),
                Some([clean_run].as_slice())
            );
        }
    }

    // Sub-case I: Earlier PTA-modeled self-store `c.self = c` MUST NOT short-circuit
    // `'check_esc` or `caller_escapes_call_result` before `a[0] = c` sets
    // `escapes_via_pta_unmodeled = true`:
    //   `const a = []; a.__proto__ = unknownProto; const c = new C(); c.self = c; a[0] = c; c.run()`
    //   AND factory variant `const c2 = makeFactory(); c2.self = c2; a[0] = c2; c2.run()`.
    {
        let mut mi = mk_module();
        let s_proto_i = intern(&mut mi, "__proto__");
        let s_self_i = intern(&mut mi, "self");
        let s_run_i = intern(&mut mi, "run");
        let c_one_i = mi.consts.intern(Const::Int32(1));

        let mk_cls = |mi: &mut erek_ir::Module, name: &str| -> (FuncId, FuncId) {
            let (ctor, cp) = add_static_func(mi, name, 0);
            {
                let b = entry_of(mi, ctor);
                emit_void(mi, b, Op::Return { value: Some(cp[2]) });
            }
            let (run_f, _) = add_static_func(mi, &format!("{name}_run"), 0);
            {
                let b = entry_of(mi, run_f);
                emit_void(mi, b, Op::Return { value: None });
            }
            (ctor, run_f)
        };
        let (c1_ctor, c1_run) = mk_cls(&mut mi, "SelfBeforeProtoArrCls");
        let (c2_ctor, c2_run) = mk_cls(&mut mi, "FacSelfBeforeProtoArrCls");

        let (fac_fn, _) = add_static_func(&mut mi, "makeFacSelfCls", 0);
        let c2_run_call = {
            let b = entry_of(&mi, fac_fn);
            let elems = vec![
                mi.consts.intern(Const::String(s_run_i)),
                mi.consts.intern(Const::method_ref(c2_run)),
                c_one_i,
            ];
            let arr = mi.consts.push_array(elems);
            let cls2 = emit(
                &mut mi,
                b,
                Op::DefineClass(Box::new(DefineClassData {
                    ctor: c2_ctor,
                    heritage: None,
                    members: arr,
                    member_attrs: Vec::new(),
                    count: 0,
                })),
            );
            let inst = emit(
                &mut mi,
                b,
                Op::Call {
                    callee: cls2,
                    this: None,
                    args: vec![],
                    kind: CallKind::New,
                },
            );
            let rcal = emit(
                &mut mi,
                b,
                Op::LoadProp {
                    object: inst,
                    name: s_run_i,
                },
            );
            let call_iid = emit_inst(
                &mut mi,
                b,
                Op::Call {
                    callee: rcal,
                    this: Some(inst),
                    args: vec![],
                    kind: CallKind::Dynamic,
                },
            );
            emit_void(&mut mi, b, Op::Return { value: Some(inst) });
            call_iid
        };

        let (drv_fn, drv_p) = add_static_func(&mut mi, "self_before_proto_arr_driver", 1);
        let (c1_run_call, c2_caller_run_call) = {
            let b = entry_of(&mi, drv_fn);
            let unknown_proto = drv_p[3];
            let idx0 = const_value(&mut mi, Const::Int32(0));

            let a_custom = alloc_array(&mut mi, b);
            emit_void(
                &mut mi,
                b,
                Op::StoreProp {
                    object: a_custom,
                    name: s_proto_i,
                    value: unknown_proto,
                },
            );

            let elems = vec![
                mi.consts.intern(Const::String(s_run_i)),
                mi.consts.intern(Const::method_ref(c1_run)),
                c_one_i,
            ];
            let arr = mi.consts.push_array(elems);
            let cls1 = emit(
                &mut mi,
                b,
                Op::DefineClass(Box::new(DefineClassData {
                    ctor: c1_ctor,
                    heritage: None,
                    members: arr,
                    member_attrs: Vec::new(),
                    count: 0,
                })),
            );
            let c1 = emit(
                &mut mi,
                b,
                Op::Call {
                    callee: cls1,
                    this: None,
                    args: vec![],
                    kind: CallKind::New,
                },
            );
            emit_void(
                &mut mi,
                b,
                Op::StoreProp {
                    object: c1,
                    name: s_self_i,
                    value: c1,
                },
            );
            emit_void(
                &mut mi,
                b,
                Op::StorePropIdx {
                    object: a_custom,
                    index: idx0,
                    value: c1,
                },
            );
            let c1_cal = emit(
                &mut mi,
                b,
                Op::LoadProp {
                    object: c1,
                    name: s_run_i,
                },
            );
            let call1 = emit_inst(
                &mut mi,
                b,
                Op::Call {
                    callee: c1_cal,
                    this: Some(c1),
                    args: vec![],
                    kind: CallKind::Dynamic,
                },
            );

            let fac_clos = closure_of(&mut mi, b, fac_fn);
            let c2 = emit(
                &mut mi,
                b,
                Op::Call {
                    callee: fac_clos,
                    this: None,
                    args: vec![],
                    kind: CallKind::Direct,
                },
            );
            emit_void(
                &mut mi,
                b,
                Op::StoreProp {
                    object: c2,
                    name: s_self_i,
                    value: c2,
                },
            );
            emit_void(
                &mut mi,
                b,
                Op::StorePropIdx {
                    object: a_custom,
                    index: idx0,
                    value: c2,
                },
            );
            let c2_cal = emit(
                &mut mi,
                b,
                Op::LoadProp {
                    object: c2,
                    name: s_run_i,
                },
            );
            let call2_caller = emit_inst(
                &mut mi,
                b,
                Op::Call {
                    callee: c2_cal,
                    this: Some(c2),
                    args: vec![],
                    kind: CallKind::Dynamic,
                },
            );
            emit_void(&mut mi, b, Op::Return { value: None });
            (call1, call2_caller)
        };

        let rep_i = verify_module(&mi);
        assert!(rep_i.is_ok(), "{rep_i:?}");
        let links_i = ModuleLinkTable::build(&mi);
        let cg_i = CallGraph::build_with_links(&mi, &links_i);
        let erek_analysis::dataflow::pta::PtaParts {
            graph: pta_cg_i,
            tables: tables_i,
            stats: stats_i,
        } = analyze(&mi, &cg_i, &PtaConfig::default()).into_parts();
        assert!(!stats_i.capped);
        for cid in [c1_run_call, c2_run_call, c2_caller_run_call] {
            assert!(
                pta_cg_i
                    .edge_at(cid)
                    .is_some_and(|e| !e.resolution_complete),
                "PTA CallGraph must reopen {cid:?} when c.self = c precedes custom-proto a[0] = c"
            );
        }
        let embedded_closed_i = tables_i
            .closed_dispatch()
            .expect("whole-module PTA closed dispatch")
            .clone();
        let pta_oracle_i = Rung2AliasOracle::new(&mi, tables_i, stats_i);
        for (mode, closed_i) in [
            (
                "NoAliasOracle",
                ClosedDispatchIndex::build_default(&mi, &links_i, &cg_i, &NoAliasOracle, None),
            ),
            (
                "Rung2AliasOracle",
                ClosedDispatchIndex::build_default(&mi, &links_i, &cg_i, &pta_oracle_i, None),
            ),
            ("PTA::closed_dispatch", (*embedded_closed_i).clone()),
        ] {
            assert!(
                !closed_i.is_call_closed(c1_run_call),
                "{mode}: c.self = c before custom-proto a[0] = c must still unseal C"
            );
            assert!(
                !closed_i.is_call_closed(c2_run_call),
                "{mode}: c2.self = c2 before custom-proto a[0] = factory() must still unseal C2"
            );
            assert!(
                !closed_i.is_call_closed(c2_caller_run_call),
                "{mode}: post-store caller c2.run() must also be open across all oracles"
            );
        }
    }

    // Sub-case J: Standalone fresh object with `Op::DefineMethod` (`FunctionKind::Setter`
    // named `x` calling `unknownFn(v)`), followed by `obj.x = c; c.run()`.
    {
        let mut mj = mk_module();
        let s_x_j = intern(&mut mj, "x");
        let s_sink_j = intern(&mut mj, "hostSink");
        let s_run_j = intern(&mut mj, "run");
        let c_one_j = mj.consts.intern(Const::Int32(1));

        let (c_ctor, cp) = add_static_func(&mut mj, "DefineMethodSetterCls", 0);
        {
            let b = entry_of(&mj, c_ctor);
            emit_void(&mut mj, b, Op::Return { value: Some(cp[2]) });
        }
        let (c_run, _) = add_static_func(&mut mj, "DefineMethodSetterCls_run", 0);
        {
            let b = entry_of(&mj, c_run);
            emit_void(&mut mj, b, Op::Return { value: None });
        }
        let (set_x_fn, set_p) = add_static_func(&mut mj, "obj_set_x", 1);
        mj.func_mut(set_x_fn).expect("setter function data").kind = erek_ir::FunctionKind::Setter;
        {
            let b = entry_of(&mj, set_x_fn);
            let sink_fn = emit(
                &mut mj,
                b,
                Op::TryGetGlobal {
                    name: s_sink_j,
                    default: None,
                },
            );
            let _ = emit(
                &mut mj,
                b,
                Op::Call {
                    callee: sink_fn,
                    this: None,
                    args: vec![set_p[3]],
                    kind: CallKind::Dynamic,
                },
            );
            emit_void(&mut mj, b, Op::Return { value: None });
        }

        let (drv_fn, _) = add_static_func(&mut mj, "define_method_setter_driver", 0);
        let c_run_call = {
            let b = entry_of(&mj, drv_fn);
            let obj = alloc_object(&mut mj, b);
            let set_clos = closure_of(&mut mj, b, set_x_fn);
            let _ = emit(
                &mut mj,
                b,
                Op::DefineMethod {
                    object: obj,
                    name: s_x_j,
                    func: set_clos,
                    length: 1,
                },
            );

            let elems = vec![
                mj.consts.intern(Const::String(s_run_j)),
                mj.consts.intern(Const::method_ref(c_run)),
                c_one_j,
            ];
            let arr = mj.consts.push_array(elems);
            let cls_c = emit(
                &mut mj,
                b,
                Op::DefineClass(Box::new(DefineClassData {
                    ctor: c_ctor,
                    heritage: None,
                    members: arr,
                    member_attrs: Vec::new(),
                    count: 0,
                })),
            );
            let c_inst = emit(
                &mut mj,
                b,
                Op::Call {
                    callee: cls_c,
                    this: None,
                    args: vec![],
                    kind: CallKind::New,
                },
            );
            emit_void(
                &mut mj,
                b,
                Op::StoreProp {
                    object: obj,
                    name: s_x_j,
                    value: c_inst,
                },
            );
            let c_cal = emit(
                &mut mj,
                b,
                Op::LoadProp {
                    object: c_inst,
                    name: s_run_j,
                },
            );
            let call_iid = emit_inst(
                &mut mj,
                b,
                Op::Call {
                    callee: c_cal,
                    this: Some(c_inst),
                    args: vec![],
                    kind: CallKind::Dynamic,
                },
            );
            emit_void(&mut mj, b, Op::Return { value: None });
            call_iid
        };

        let rep_j = verify_module(&mj);
        assert!(rep_j.is_ok(), "{rep_j:?}");
        let links_j = ModuleLinkTable::build(&mj);
        let cg_j = CallGraph::build_with_links(&mj, &links_j);
        let erek_analysis::dataflow::pta::PtaParts {
            graph: pta_cg_j,
            tables: tables_j,
            stats: stats_j,
        } = analyze(&mj, &cg_j, &PtaConfig::default()).into_parts();
        assert!(!stats_j.capped);
        assert!(
            pta_cg_j
                .edge_at(c_run_call)
                .is_some_and(|e| !e.resolution_complete),
            "PTA CallGraph must reopen unsealed class call under fresh Op::DefineMethod setter"
        );
        let embedded_closed_j = tables_j
            .closed_dispatch()
            .expect("whole-module PTA closed dispatch")
            .clone();
        let pta_oracle_j = Rung2AliasOracle::new(&mj, tables_j, stats_j);
        for (mode, closed_j) in [
            (
                "NoAliasOracle",
                ClosedDispatchIndex::build_default(&mj, &links_j, &cg_j, &NoAliasOracle, None),
            ),
            (
                "Rung2AliasOracle",
                ClosedDispatchIndex::build_default(&mj, &links_j, &cg_j, &pta_oracle_j, None),
            ),
            ("PTA::closed_dispatch", (*embedded_closed_j).clone()),
        ] {
            assert!(
                !closed_j.is_call_closed(c_run_call),
                "{mode}: standalone fresh Op::DefineMethod setter obj.x = c must unseal C"
            );
        }
    }

    // Sub-case K: Standalone `Array.prototype.hook = unknownFn; Array.prototype.hook();`
    // (`this = Some(Array.prototype)` escaping via own non-builtin method) followed by
    // `const a = []; a[0] = c; c.run()`.
    {
        let mut mk = mk_module();
        let s_arr_k = intern(&mut mk, "Array");
        let s_proto_k = intern(&mut mk, "prototype");
        let s_hook_k = intern(&mut mk, "hook");
        let s_run_k = intern(&mut mk, "run");
        let c_one_k = mk.consts.intern(Const::Int32(1));

        let (c_ctor, cp) = add_static_func(&mut mk, "ProtoHookRecvCls", 0);
        {
            let b = entry_of(&mk, c_ctor);
            emit_void(&mut mk, b, Op::Return { value: Some(cp[2]) });
        }
        let (c_run, _) = add_static_func(&mut mk, "ProtoHookRecvCls_run", 0);
        {
            let b = entry_of(&mk, c_run);
            emit_void(&mut mk, b, Op::Return { value: None });
        }

        let (drv_fn, drv_p) = add_static_func(&mut mk, "proto_hook_recv_driver", 1);
        let c_run_call = {
            let b = entry_of(&mk, drv_fn);
            let unknown_fn = drv_p[3];
            let idx0 = const_value(&mut mk, Const::Int32(0));
            let arr_g = emit(
                &mut mk,
                b,
                Op::TryGetGlobal {
                    name: s_arr_k,
                    default: None,
                },
            );
            let arr_proto = emit(
                &mut mk,
                b,
                Op::LoadProp {
                    object: arr_g,
                    name: s_proto_k,
                },
            );
            emit_void(
                &mut mk,
                b,
                Op::StoreProp {
                    object: arr_proto,
                    name: s_hook_k,
                    value: unknown_fn,
                },
            );
            let hook_cal = emit(
                &mut mk,
                b,
                Op::LoadProp {
                    object: arr_proto,
                    name: s_hook_k,
                },
            );
            let _ = emit(
                &mut mk,
                b,
                Op::Call {
                    callee: hook_cal,
                    this: Some(arr_proto),
                    args: vec![],
                    kind: CallKind::Dynamic,
                },
            );

            let elems = vec![
                mk.consts.intern(Const::String(s_run_k)),
                mk.consts.intern(Const::method_ref(c_run)),
                c_one_k,
            ];
            let arr_mem = mk.consts.push_array(elems);
            let cls_c = emit(
                &mut mk,
                b,
                Op::DefineClass(Box::new(DefineClassData {
                    ctor: c_ctor,
                    heritage: None,
                    members: arr_mem,
                    member_attrs: Vec::new(),
                    count: 0,
                })),
            );
            let c_inst = emit(
                &mut mk,
                b,
                Op::Call {
                    callee: cls_c,
                    this: None,
                    args: vec![],
                    kind: CallKind::New,
                },
            );
            let a_local = alloc_array(&mut mk, b);
            emit_void(
                &mut mk,
                b,
                Op::StorePropIdx {
                    object: a_local,
                    index: idx0,
                    value: c_inst,
                },
            );
            let c_cal = emit(
                &mut mk,
                b,
                Op::LoadProp {
                    object: c_inst,
                    name: s_run_k,
                },
            );
            let call_iid = emit_inst(
                &mut mk,
                b,
                Op::Call {
                    callee: c_cal,
                    this: Some(c_inst),
                    args: vec![],
                    kind: CallKind::Dynamic,
                },
            );
            emit_void(&mut mk, b, Op::Return { value: None });
            call_iid
        };

        let rep_k = verify_module(&mk);
        assert!(rep_k.is_ok(), "{rep_k:?}");
        let links_k = ModuleLinkTable::build(&mk);
        let cg_k = CallGraph::build_with_links(&mk, &links_k);
        let erek_analysis::dataflow::pta::PtaParts {
            graph: pta_cg_k,
            tables: tables_k,
            stats: stats_k,
        } = analyze(&mk, &cg_k, &PtaConfig::default()).into_parts();
        assert!(!stats_k.capped);
        assert!(
            pta_cg_k
                .edge_at(c_run_call)
                .is_some_and(|e| !e.resolution_complete),
            "PTA CallGraph must reopen unsealed class call under Array.prototype.hook()"
        );
        let embedded_closed_k = tables_k
            .closed_dispatch()
            .expect("whole-module PTA closed dispatch")
            .clone();
        let pta_oracle_k = Rung2AliasOracle::new(&mk, tables_k, stats_k);
        for (mode, closed_k) in [
            (
                "NoAliasOracle",
                ClosedDispatchIndex::build_default(&mk, &links_k, &cg_k, &NoAliasOracle, None),
            ),
            (
                "Rung2AliasOracle",
                ClosedDispatchIndex::build_default(&mk, &links_k, &cg_k, &pta_oracle_k, None),
            ),
            ("PTA::closed_dispatch", (*embedded_closed_k).clone()),
        ] {
            assert!(
                !closed_k.is_call_closed(c_run_call),
                "{mode}: Array.prototype.hook = unknownFn; Array.prototype.hook(); a[0] = c must unseal C"
            );
        }
    }

    // Sub-case L: Earlier PTA-modeled class unsealing (`const x = new C(); x.__proto__ = null;`)
    // MUST NOT skip recording `pta_unmodeled_unsealed_ctors` on a subsequent allocation site
    // (`const c = new C(); setterObj.x = c; c.run()`).
    {
        let mut ml = mk_module();
        let s_proto_l = intern(&mut ml, "__proto__");
        let s_x_l = intern(&mut ml, "x");
        let s_sink_l = intern(&mut ml, "hostSink");
        let s_run_l = intern(&mut ml, "run");
        let c_one_l = ml.consts.intern(Const::Int32(1));

        let (c_ctor, cp) = add_static_func(&mut ml, "PriorModeledUnsealCls", 0);
        {
            let b = entry_of(&ml, c_ctor);
            emit_void(&mut ml, b, Op::Return { value: Some(cp[2]) });
        }
        let (c_run, _) = add_static_func(&mut ml, "PriorModeledUnsealCls_run", 0);
        {
            let b = entry_of(&ml, c_run);
            emit_void(&mut ml, b, Op::Return { value: None });
        }
        let (set_x_fn, set_p) = add_static_func(&mut ml, "prior_set_x", 1);
        ml.func_mut(set_x_fn).expect("setter function data").kind = erek_ir::FunctionKind::Setter;
        {
            let b = entry_of(&ml, set_x_fn);
            let sink_fn = emit(
                &mut ml,
                b,
                Op::TryGetGlobal {
                    name: s_sink_l,
                    default: None,
                },
            );
            let _ = emit(
                &mut ml,
                b,
                Op::Call {
                    callee: sink_fn,
                    this: None,
                    args: vec![set_p[3]],
                    kind: CallKind::Dynamic,
                },
            );
            emit_void(&mut ml, b, Op::Return { value: None });
        }

        let (drv_fn, _) = add_static_func(&mut ml, "prior_modeled_unseal_driver", 0);
        let c_run_call = {
            let b = entry_of(&ml, drv_fn);
            let v_null = const_value(&mut ml, Const::Null);
            let elems = vec![
                ml.consts.intern(Const::String(s_run_l)),
                ml.consts.intern(Const::method_ref(c_run)),
                c_one_l,
            ];
            let arr = ml.consts.push_array(elems);
            let cls_c = emit(
                &mut ml,
                b,
                Op::DefineClass(Box::new(DefineClassData {
                    ctor: c_ctor,
                    heritage: None,
                    members: arr,
                    member_attrs: Vec::new(),
                    count: 0,
                })),
            );

            // First allocation site: PTA-modeled `x.__proto__ = null` unseals `cls.class_inst_sealed`.
            let x_inst = emit(
                &mut ml,
                b,
                Op::Call {
                    callee: cls_c,
                    this: None,
                    args: vec![],
                    kind: CallKind::New,
                },
            );
            emit_void(
                &mut ml,
                b,
                Op::StoreProp {
                    object: x_inst,
                    name: s_proto_l,
                    value: v_null,
                },
            );

            // Second allocation site: escapes exclusively via `setterObj.x = c`.
            let setter_obj = alloc_object(&mut ml, b);
            let set_clos = closure_of(&mut ml, b, set_x_fn);
            let _ = emit(
                &mut ml,
                b,
                Op::DefineMethod {
                    object: setter_obj,
                    name: s_x_l,
                    func: set_clos,
                    length: 1,
                },
            );
            let c_inst = emit(
                &mut ml,
                b,
                Op::Call {
                    callee: cls_c,
                    this: None,
                    args: vec![],
                    kind: CallKind::New,
                },
            );
            emit_void(
                &mut ml,
                b,
                Op::StoreProp {
                    object: setter_obj,
                    name: s_x_l,
                    value: c_inst,
                },
            );
            let c_cal = emit(
                &mut ml,
                b,
                Op::LoadProp {
                    object: c_inst,
                    name: s_run_l,
                },
            );
            let call_iid = emit_inst(
                &mut ml,
                b,
                Op::Call {
                    callee: c_cal,
                    this: Some(c_inst),
                    args: vec![],
                    kind: CallKind::Dynamic,
                },
            );
            emit_void(&mut ml, b, Op::Return { value: None });
            call_iid
        };

        let rep_l = verify_module(&ml);
        assert!(rep_l.is_ok(), "{rep_l:?}");
        let links_l = ModuleLinkTable::build(&ml);
        let cg_l = CallGraph::build_with_links(&ml, &links_l);
        let erek_analysis::dataflow::pta::PtaParts {
            graph: pta_cg_l,
            tables: tables_l,
            stats: stats_l,
        } = analyze(&ml, &cg_l, &PtaConfig::default()).into_parts();
        assert!(!stats_l.capped);
        assert!(
            pta_cg_l
                .edge_at(c_run_call)
                .is_some_and(|e| !e.resolution_complete),
            "PTA CallGraph must reopen second site c.run() even after earlier modeled x.__proto__ = null"
        );
        let embedded_closed_l = tables_l
            .closed_dispatch()
            .expect("whole-module PTA closed dispatch")
            .clone();
        let pta_oracle_l = Rung2AliasOracle::new(&ml, tables_l, stats_l);
        for (mode, closed_l) in [
            (
                "NoAliasOracle",
                ClosedDispatchIndex::build_default(&ml, &links_l, &cg_l, &NoAliasOracle, None),
            ),
            (
                "Rung2AliasOracle",
                ClosedDispatchIndex::build_default(&ml, &links_l, &cg_l, &pta_oracle_l, None),
            ),
            ("PTA::closed_dispatch", (*embedded_closed_l).clone()),
        ] {
            assert!(
                !closed_l.is_call_closed(c_run_call),
                "{mode}: earlier modeled x.__proto__ = null must not mask setterObj.x = c"
            );
        }
    }

    // Sub-case M: `Phi`-merged setter receiver (`const p = cond ? setterObj : {}; p.x = c; c.run()`)
    // must preserve `escapes_via_pta_unmodeled = true` across all 4 oracles!
    {
        let mut mm = mk_module();
        let s_x_m = intern(&mut mm, "x");
        let s_sink_m = intern(&mut mm, "hostSink");
        let s_run_m = intern(&mut mm, "run");
        let c_one_m = mm.consts.intern(Const::Int32(1));

        let (c_ctor, cp) = add_static_func(&mut mm, "PhiSetterRecvCls", 0);
        {
            let b = entry_of(&mm, c_ctor);
            emit_void(&mut mm, b, Op::Return { value: Some(cp[2]) });
        }
        let (c_run, _) = add_static_func(&mut mm, "PhiSetterRecvCls_run", 0);
        {
            let b = entry_of(&mm, c_run);
            emit_void(&mut mm, b, Op::Return { value: None });
        }
        let (set_x_fn, set_p) = add_static_func(&mut mm, "phi_set_x", 1);
        mm.func_mut(set_x_fn).expect("setter function data").kind = erek_ir::FunctionKind::Setter;
        {
            let b = entry_of(&mm, set_x_fn);
            let sink_fn = emit(
                &mut mm,
                b,
                Op::TryGetGlobal {
                    name: s_sink_m,
                    default: None,
                },
            );
            let _ = emit(
                &mut mm,
                b,
                Op::Call {
                    callee: sink_fn,
                    this: None,
                    args: vec![set_p[3]],
                    kind: CallKind::Dynamic,
                },
            );
            emit_void(&mut mm, b, Op::Return { value: None });
        }

        let (drv_fn, drv_p) = add_static_func(&mut mm, "phi_setter_recv_driver", 1);
        let c_run_call = {
            let b = entry_of(&mm, drv_fn);
            let cond_v = drv_p[3];
            let b_set = add_block(&mut mm, drv_fn);
            let b_plain = add_block(&mut mm, drv_fn);
            let b_join = add_block(&mut mm, drv_fn);

            emit_void(
                &mut mm,
                b,
                Op::CondBranch {
                    cond: cond_v,
                    true_dest: b_set,
                    false_dest: b_plain,
                },
            );
            link(&mut mm, b, b_set);
            link(&mut mm, b, b_plain);

            let setter_obj = alloc_object(&mut mm, b_set);
            let set_clos = closure_of(&mut mm, b_set, set_x_fn);
            let _ = emit(
                &mut mm,
                b_set,
                Op::DefineMethod {
                    object: setter_obj,
                    name: s_x_m,
                    func: set_clos,
                    length: 1,
                },
            );
            emit_void(&mut mm, b_set, Op::Branch { dest: b_join });
            link(&mut mm, b_set, b_join);

            let plain_obj = alloc_object(&mut mm, b_plain);
            emit_void(&mut mm, b_plain, Op::Branch { dest: b_join });
            link(&mut mm, b_plain, b_join);

            let phi_recv = emit(
                &mut mm,
                b_join,
                Op::Phi {
                    entries: vec![
                        PhiInput::normal(b_set, setter_obj),
                        PhiInput::normal(b_plain, plain_obj),
                    ],
                },
            );
            let elems = vec![
                mm.consts.intern(Const::String(s_run_m)),
                mm.consts.intern(Const::method_ref(c_run)),
                c_one_m,
            ];
            let arr = mm.consts.push_array(elems);
            let cls_c = emit(
                &mut mm,
                b_join,
                Op::DefineClass(Box::new(DefineClassData {
                    ctor: c_ctor,
                    heritage: None,
                    members: arr,
                    member_attrs: Vec::new(),
                    count: 0,
                })),
            );
            let c_inst = emit(
                &mut mm,
                b_join,
                Op::Call {
                    callee: cls_c,
                    this: None,
                    args: vec![],
                    kind: CallKind::New,
                },
            );
            emit_void(
                &mut mm,
                b_join,
                Op::StoreProp {
                    object: phi_recv,
                    name: s_x_m,
                    value: c_inst,
                },
            );
            let c_cal = emit(
                &mut mm,
                b_join,
                Op::LoadProp {
                    object: c_inst,
                    name: s_run_m,
                },
            );
            let call_iid = emit_inst(
                &mut mm,
                b_join,
                Op::Call {
                    callee: c_cal,
                    this: Some(c_inst),
                    args: vec![],
                    kind: CallKind::Dynamic,
                },
            );
            emit_void(&mut mm, b_join, Op::Return { value: None });
            call_iid
        };

        let rep_m = verify_module(&mm);
        assert!(rep_m.is_ok(), "{rep_m:?}");
        let links_m = ModuleLinkTable::build(&mm);
        let cg_m = CallGraph::build_with_links(&mm, &links_m);
        let erek_analysis::dataflow::pta::PtaParts {
            graph: pta_cg_m,
            tables: tables_m,
            stats: stats_m,
        } = analyze(&mm, &cg_m, &PtaConfig::default()).into_parts();
        assert!(!stats_m.capped);
        assert!(
            pta_cg_m
                .edge_at(c_run_call)
                .is_some_and(|e| !e.resolution_complete),
            "PTA CallGraph must reopen c.run() when stored onto Phi(setterObj, {{}})"
        );
        let embedded_closed_m = tables_m
            .closed_dispatch()
            .expect("whole-module PTA closed dispatch")
            .clone();
        let pta_oracle_m = Rung2AliasOracle::new(&mm, tables_m, stats_m);
        for (mode, closed_m) in [
            (
                "NoAliasOracle",
                ClosedDispatchIndex::build_default(&mm, &links_m, &cg_m, &NoAliasOracle, None),
            ),
            (
                "Rung2AliasOracle",
                ClosedDispatchIndex::build_default(&mm, &links_m, &cg_m, &pta_oracle_m, None),
            ),
            ("PTA::closed_dispatch", (*embedded_closed_m).clone()),
        ] {
            assert!(
                !closed_m.is_call_closed(c_run_call),
                "{mode}: Phi(setterObj, {{}}).x = c must unseal C"
            );
        }
    }

    // Sub-case N: `Object.assign(openParam, unknownSrc); const a = []; a[0] = c; c.run()`
    // must set `has_pta_unmodeled_proto_or_global_mut` alongside `may_have_open_inherited_setter`
    // and reopen `c.run()` across all 4 oracles!
    {
        let mut ma2 = mk_module();
        let s_obj_n = intern(&mut ma2, "Object");
        let s_assign_n = intern(&mut ma2, "assign");
        let s_run_n2 = intern(&mut ma2, "run");
        let c_one_n2 = ma2.consts.intern(Const::Int32(1));

        let (c_ctor, cp) = add_static_func(&mut ma2, "OpenObjectAssignCls", 0);
        {
            let b = entry_of(&ma2, c_ctor);
            emit_void(&mut ma2, b, Op::Return { value: Some(cp[2]) });
        }
        let (c_run, _) = add_static_func(&mut ma2, "OpenObjectAssignCls_run", 0);
        {
            let b = entry_of(&ma2, c_run);
            emit_void(&mut ma2, b, Op::Return { value: None });
        }

        let (drv_fn, drv_p) = add_static_func(&mut ma2, "open_object_assign_driver", 2);
        let c_run_call = {
            let b = entry_of(&ma2, drv_fn);
            let open_param = drv_p[3];
            let unknown_src = drv_p[4];
            let idx0 = const_value(&mut ma2, Const::Int32(0));
            let obj_g = emit(
                &mut ma2,
                b,
                Op::TryGetGlobal {
                    name: s_obj_n,
                    default: None,
                },
            );
            let assign_cal = emit(
                &mut ma2,
                b,
                Op::LoadProp {
                    object: obj_g,
                    name: s_assign_n,
                },
            );
            let _ = emit(
                &mut ma2,
                b,
                Op::Call {
                    callee: assign_cal,
                    this: Some(obj_g),
                    args: vec![open_param, unknown_src],
                    kind: CallKind::Dynamic,
                },
            );

            let elems = vec![
                ma2.consts.intern(Const::String(s_run_n2)),
                ma2.consts.intern(Const::method_ref(c_run)),
                c_one_n2,
            ];
            let arr = ma2.consts.push_array(elems);
            let cls_c = emit(
                &mut ma2,
                b,
                Op::DefineClass(Box::new(DefineClassData {
                    ctor: c_ctor,
                    heritage: None,
                    members: arr,
                    member_attrs: Vec::new(),
                    count: 0,
                })),
            );
            let c_inst = emit(
                &mut ma2,
                b,
                Op::Call {
                    callee: cls_c,
                    this: None,
                    args: vec![],
                    kind: CallKind::New,
                },
            );
            let a_local = alloc_array(&mut ma2, b);
            emit_void(
                &mut ma2,
                b,
                Op::StorePropIdx {
                    object: a_local,
                    index: idx0,
                    value: c_inst,
                },
            );
            let c_cal = emit(
                &mut ma2,
                b,
                Op::LoadProp {
                    object: c_inst,
                    name: s_run_n2,
                },
            );
            let call_iid = emit_inst(
                &mut ma2,
                b,
                Op::Call {
                    callee: c_cal,
                    this: Some(c_inst),
                    args: vec![],
                    kind: CallKind::Dynamic,
                },
            );
            emit_void(&mut ma2, b, Op::Return { value: None });
            call_iid
        };

        let rep_n2 = verify_module(&ma2);
        assert!(rep_n2.is_ok(), "{rep_n2:?}");
        let links_n2 = ModuleLinkTable::build(&ma2);
        let cg_n2 = CallGraph::build_with_links(&ma2, &links_n2);
        let erek_analysis::dataflow::pta::PtaParts {
            graph: pta_cg_n2,
            tables: tables_n2,
            stats: stats_n2,
        } = analyze(&ma2, &cg_n2, &PtaConfig::default()).into_parts();
        assert!(!stats_n2.capped);
        assert!(
            pta_cg_n2
                .edge_at(c_run_call)
                .is_some_and(|e| !e.resolution_complete),
            "PTA CallGraph must reopen c.run() under Object.assign(openParam, unknownSrc)"
        );
        let embedded_closed_n2 = tables_n2
            .closed_dispatch()
            .expect("whole-module PTA closed dispatch")
            .clone();
        let pta_oracle_n2 = Rung2AliasOracle::new(&ma2, tables_n2, stats_n2);
        for (mode, closed_n2) in [
            (
                "NoAliasOracle",
                ClosedDispatchIndex::build_default(&ma2, &links_n2, &cg_n2, &NoAliasOracle, None),
            ),
            (
                "Rung2AliasOracle",
                ClosedDispatchIndex::build_default(&ma2, &links_n2, &cg_n2, &pta_oracle_n2, None),
            ),
            ("PTA::closed_dispatch", (*embedded_closed_n2).clone()),
        ] {
            assert!(
                !closed_n2.is_call_closed(c_run_call),
                "{mode}: Object.assign(openParam, unknownSrc); a[0] = c must unseal C"
            );
        }
    }

    // Sub-case O1: Interprocedural parameter escape via resolved helper
    // (`function put(o, v) { o.x = v; } put(setterObj, c); c.run()`)
    // must propagate `escapes_to_mut` + `escapes_via_pta_unmodeled` across all 4 oracles!
    {
        let mut mo1 = mk_module();
        let s_x = intern(&mut mo1, "x");
        let s_sink = intern(&mut mo1, "hostSink");
        let s_run = intern(&mut mo1, "run");
        let c_one = mo1.consts.intern(Const::Int32(1));

        let (c_ctor, cp) = add_static_func(&mut mo1, "ParamPutCls", 0);
        {
            let b = entry_of(&mo1, c_ctor);
            emit_void(&mut mo1, b, Op::Return { value: Some(cp[2]) });
        }
        let (c_run, _) = add_static_func(&mut mo1, "ParamPutCls_run", 0);
        {
            let b = entry_of(&mo1, c_run);
            emit_void(&mut mo1, b, Op::Return { value: None });
        }
        let (set_x_fn, set_p) = add_static_func(&mut mo1, "put_set_x", 1);
        mo1.func_mut(set_x_fn).expect("setter function data").kind = erek_ir::FunctionKind::Setter;
        {
            let b = entry_of(&mo1, set_x_fn);
            let sink_fn = emit(
                &mut mo1,
                b,
                Op::TryGetGlobal {
                    name: s_sink,
                    default: None,
                },
            );
            let _ = emit(
                &mut mo1,
                b,
                Op::Call {
                    callee: sink_fn,
                    this: None,
                    args: vec![set_p[3]],
                    kind: CallKind::Dynamic,
                },
            );
            emit_void(&mut mo1, b, Op::Return { value: None });
        }
        let (put_fn, put_p) = add_static_func(&mut mo1, "put_helper", 2);
        {
            let b = entry_of(&mo1, put_fn);
            emit_void(
                &mut mo1,
                b,
                Op::StoreProp {
                    object: put_p[3],
                    name: s_x,
                    value: put_p[4],
                },
            );
            emit_void(&mut mo1, b, Op::Return { value: None });
        }

        let (drv_fn, _) = add_static_func(&mut mo1, "param_put_driver", 0);
        let c_run_call = {
            let b = entry_of(&mo1, drv_fn);
            let setter_obj = alloc_object(&mut mo1, b);
            let set_clos = closure_of(&mut mo1, b, set_x_fn);
            let _ = emit(
                &mut mo1,
                b,
                Op::DefineMethod {
                    object: setter_obj,
                    name: s_x,
                    func: set_clos,
                    length: 1,
                },
            );
            let elems = vec![
                mo1.consts.intern(Const::String(s_run)),
                mo1.consts.intern(Const::method_ref(c_run)),
                c_one,
            ];
            let arr = mo1.consts.push_array(elems);
            let cls_c = emit(
                &mut mo1,
                b,
                Op::DefineClass(Box::new(DefineClassData {
                    ctor: c_ctor,
                    heritage: None,
                    members: arr,
                    member_attrs: Vec::new(),
                    count: 0,
                })),
            );
            let c_inst = emit(
                &mut mo1,
                b,
                Op::Call {
                    callee: cls_c,
                    this: None,
                    args: vec![],
                    kind: CallKind::New,
                },
            );
            let put_clos = closure_of(&mut mo1, b, put_fn);
            let _ = emit(
                &mut mo1,
                b,
                Op::Call {
                    callee: put_clos,
                    this: None,
                    args: vec![setter_obj, c_inst],
                    kind: CallKind::Direct,
                },
            );
            let c_cal = emit(
                &mut mo1,
                b,
                Op::LoadProp {
                    object: c_inst,
                    name: s_run,
                },
            );
            let call_iid = emit_inst(
                &mut mo1,
                b,
                Op::Call {
                    callee: c_cal,
                    this: Some(c_inst),
                    args: vec![],
                    kind: CallKind::Dynamic,
                },
            );
            emit_void(&mut mo1, b, Op::Return { value: None });
            call_iid
        };

        let rep = verify_module(&mo1);
        assert!(rep.is_ok(), "{rep:?}");
        let links = ModuleLinkTable::build(&mo1);
        let cg = CallGraph::build_with_links(&mo1, &links);
        let erek_analysis::dataflow::pta::PtaParts {
            graph: pta_cg,
            tables,
            stats,
        } = analyze(&mo1, &cg, &PtaConfig::default()).into_parts();
        assert!(!stats.capped);
        assert!(
            pta_cg
                .edge_at(c_run_call)
                .is_some_and(|e| !e.resolution_complete),
            "PTA CallGraph must reopen c.run() when passed to put(setterObj, c)"
        );
        let embedded_closed = tables
            .closed_dispatch()
            .expect("whole-module PTA closed dispatch")
            .clone();
        let pta_oracle = Rung2AliasOracle::new(&mo1, tables, stats);
        for (mode, closed) in [
            (
                "NoAliasOracle",
                ClosedDispatchIndex::build_default(&mo1, &links, &cg, &NoAliasOracle, None),
            ),
            (
                "Rung2AliasOracle",
                ClosedDispatchIndex::build_default(&mo1, &links, &cg, &pta_oracle, None),
            ),
            ("PTA::closed_dispatch", (*embedded_closed).clone()),
        ] {
            assert!(
                !closed.is_call_closed(c_run_call),
                "{mode}: put(setterObj, c) must unseal C"
            );
        }
    }

    // Sub-case O2: Return-passthrough helper (`function id(v) { return v; } setterObj.x = id(c); c.run()`)
    // must propagate return alias into `setterObj.x` and reopen `c.run()` across all 4 oracles!
    {
        let mut mo2 = mk_module();
        let s_x = intern(&mut mo2, "x");
        let s_sink = intern(&mut mo2, "hostSink");
        let s_run = intern(&mut mo2, "run");
        let c_one = mo2.consts.intern(Const::Int32(1));

        let (c_ctor, cp) = add_static_func(&mut mo2, "RetIdCls", 0);
        {
            let b = entry_of(&mo2, c_ctor);
            emit_void(&mut mo2, b, Op::Return { value: Some(cp[2]) });
        }
        let (c_run, _) = add_static_func(&mut mo2, "RetIdCls_run", 0);
        {
            let b = entry_of(&mo2, c_run);
            emit_void(&mut mo2, b, Op::Return { value: None });
        }
        let (set_x_fn, set_p) = add_static_func(&mut mo2, "id_set_x", 1);
        mo2.func_mut(set_x_fn).expect("setter function data").kind = erek_ir::FunctionKind::Setter;
        {
            let b = entry_of(&mo2, set_x_fn);
            let sink_fn = emit(
                &mut mo2,
                b,
                Op::TryGetGlobal {
                    name: s_sink,
                    default: None,
                },
            );
            let _ = emit(
                &mut mo2,
                b,
                Op::Call {
                    callee: sink_fn,
                    this: None,
                    args: vec![set_p[3]],
                    kind: CallKind::Dynamic,
                },
            );
            emit_void(&mut mo2, b, Op::Return { value: None });
        }
        let (id_fn, id_p) = add_static_func(&mut mo2, "id_helper", 1);
        {
            let b = entry_of(&mo2, id_fn);
            emit_void(
                &mut mo2,
                b,
                Op::Return {
                    value: Some(id_p[3]),
                },
            );
        }

        let (drv_fn, _) = add_static_func(&mut mo2, "ret_id_driver", 0);
        let c_run_call = {
            let b = entry_of(&mo2, drv_fn);
            let setter_obj = alloc_object(&mut mo2, b);
            let set_clos = closure_of(&mut mo2, b, set_x_fn);
            let _ = emit(
                &mut mo2,
                b,
                Op::DefineMethod {
                    object: setter_obj,
                    name: s_x,
                    func: set_clos,
                    length: 1,
                },
            );
            let elems = vec![
                mo2.consts.intern(Const::String(s_run)),
                mo2.consts.intern(Const::method_ref(c_run)),
                c_one,
            ];
            let arr = mo2.consts.push_array(elems);
            let cls_c = emit(
                &mut mo2,
                b,
                Op::DefineClass(Box::new(DefineClassData {
                    ctor: c_ctor,
                    heritage: None,
                    members: arr,
                    member_attrs: Vec::new(),
                    count: 0,
                })),
            );
            let c_inst = emit(
                &mut mo2,
                b,
                Op::Call {
                    callee: cls_c,
                    this: None,
                    args: vec![],
                    kind: CallKind::New,
                },
            );
            let id_clos = closure_of(&mut mo2, b, id_fn);
            let id_res = emit(
                &mut mo2,
                b,
                Op::Call {
                    callee: id_clos,
                    this: None,
                    args: vec![c_inst],
                    kind: CallKind::Direct,
                },
            );
            emit_void(
                &mut mo2,
                b,
                Op::StoreProp {
                    object: setter_obj,
                    name: s_x,
                    value: id_res,
                },
            );
            let c_cal = emit(
                &mut mo2,
                b,
                Op::LoadProp {
                    object: c_inst,
                    name: s_run,
                },
            );
            let call_iid = emit_inst(
                &mut mo2,
                b,
                Op::Call {
                    callee: c_cal,
                    this: Some(c_inst),
                    args: vec![],
                    kind: CallKind::Dynamic,
                },
            );
            emit_void(&mut mo2, b, Op::Return { value: None });
            call_iid
        };

        let rep = verify_module(&mo2);
        assert!(rep.is_ok(), "{rep:?}");
        let links = ModuleLinkTable::build(&mo2);
        let cg = CallGraph::build_with_links(&mo2, &links);
        let erek_analysis::dataflow::pta::PtaParts {
            graph: pta_cg,
            tables,
            stats,
        } = analyze(&mo2, &cg, &PtaConfig::default()).into_parts();
        assert!(!stats.capped);
        assert!(
            pta_cg
                .edge_at(c_run_call)
                .is_some_and(|e| !e.resolution_complete),
            "PTA CallGraph must reopen c.run() when setterObj.x = id(c)"
        );
        let embedded_closed = tables
            .closed_dispatch()
            .expect("whole-module PTA closed dispatch")
            .clone();
        let pta_oracle = Rung2AliasOracle::new(&mo2, tables, stats);
        for (mode, closed) in [
            (
                "NoAliasOracle",
                ClosedDispatchIndex::build_default(&mo2, &links, &cg, &NoAliasOracle, None),
            ),
            (
                "Rung2AliasOracle",
                ClosedDispatchIndex::build_default(&mo2, &links, &cg, &pta_oracle, None),
            ),
            ("PTA::closed_dispatch", (*embedded_closed).clone()),
        ] {
            assert!(
                !closed.is_call_closed(c_run_call),
                "{mode}: setterObj.x = id(c) must unseal C"
            );
        }
    }

    // Sub-case P1: Tainted-callee propagation across `Phi`
    // (`setterObj.x = c; const f = cond ? c.run : otherFn; f()`)
    // must reopen `f()` across all 4 oracles!
    {
        let mut mp1 = mk_module();
        let s_x = intern(&mut mp1, "x");
        let s_sink = intern(&mut mp1, "hostSink");
        let s_run = intern(&mut mp1, "run");
        let c_one = mp1.consts.intern(Const::Int32(1));

        let (c_ctor, cp) = add_static_func(&mut mp1, "PhiTaintCalleeCls", 0);
        {
            let b = entry_of(&mp1, c_ctor);
            emit_void(&mut mp1, b, Op::Return { value: Some(cp[2]) });
        }
        let (c_run, _) = add_static_func(&mut mp1, "PhiTaintCalleeCls_run", 0);
        {
            let b = entry_of(&mp1, c_run);
            emit_void(&mut mp1, b, Op::Return { value: None });
        }
        let (other_fn, _) = add_static_func(&mut mp1, "other_internal_fn", 0);
        {
            let b = entry_of(&mp1, other_fn);
            emit_void(&mut mp1, b, Op::Return { value: None });
        }
        let (set_x_fn, set_p) = add_static_func(&mut mp1, "phi_cal_set_x", 1);
        mp1.func_mut(set_x_fn).expect("setter function data").kind = erek_ir::FunctionKind::Setter;
        {
            let b = entry_of(&mp1, set_x_fn);
            let sink_fn = emit(
                &mut mp1,
                b,
                Op::TryGetGlobal {
                    name: s_sink,
                    default: None,
                },
            );
            let _ = emit(
                &mut mp1,
                b,
                Op::Call {
                    callee: sink_fn,
                    this: None,
                    args: vec![set_p[3]],
                    kind: CallKind::Dynamic,
                },
            );
            emit_void(&mut mp1, b, Op::Return { value: None });
        }

        let (drv_fn, drv_p) = add_static_func(&mut mp1, "phi_callee_driver", 1);
        let f_call = {
            let b = entry_of(&mp1, drv_fn);
            let cond_v = drv_p[3];
            let b_then = add_block(&mut mp1, drv_fn);
            let b_else = add_block(&mut mp1, drv_fn);
            let b_join = add_block(&mut mp1, drv_fn);

            let setter_obj = alloc_object(&mut mp1, b);
            let set_clos = closure_of(&mut mp1, b, set_x_fn);
            let _ = emit(
                &mut mp1,
                b,
                Op::DefineMethod {
                    object: setter_obj,
                    name: s_x,
                    func: set_clos,
                    length: 1,
                },
            );
            let elems = vec![
                mp1.consts.intern(Const::String(s_run)),
                mp1.consts.intern(Const::method_ref(c_run)),
                c_one,
            ];
            let arr = mp1.consts.push_array(elems);
            let cls_c = emit(
                &mut mp1,
                b,
                Op::DefineClass(Box::new(DefineClassData {
                    ctor: c_ctor,
                    heritage: None,
                    members: arr,
                    member_attrs: Vec::new(),
                    count: 0,
                })),
            );
            let c_inst = emit(
                &mut mp1,
                b,
                Op::Call {
                    callee: cls_c,
                    this: None,
                    args: vec![],
                    kind: CallKind::New,
                },
            );
            emit_void(
                &mut mp1,
                b,
                Op::StoreProp {
                    object: setter_obj,
                    name: s_x,
                    value: c_inst,
                },
            );
            emit_void(
                &mut mp1,
                b,
                Op::CondBranch {
                    cond: cond_v,
                    true_dest: b_then,
                    false_dest: b_else,
                },
            );
            link(&mut mp1, b, b_then);
            link(&mut mp1, b, b_else);

            let c_run_val = emit(
                &mut mp1,
                b_then,
                Op::LoadProp {
                    object: c_inst,
                    name: s_run,
                },
            );
            emit_void(&mut mp1, b_then, Op::Branch { dest: b_join });
            link(&mut mp1, b_then, b_join);

            let other_clos = closure_of(&mut mp1, b_else, other_fn);
            emit_void(&mut mp1, b_else, Op::Branch { dest: b_join });
            link(&mut mp1, b_else, b_join);

            let phi_fn = emit(
                &mut mp1,
                b_join,
                Op::Phi {
                    entries: vec![
                        PhiInput::normal(b_then, c_run_val),
                        PhiInput::normal(b_else, other_clos),
                    ],
                },
            );
            let call_iid = emit_inst(
                &mut mp1,
                b_join,
                Op::Call {
                    callee: phi_fn,
                    this: None,
                    args: vec![],
                    kind: CallKind::Dynamic,
                },
            );
            emit_void(&mut mp1, b_join, Op::Return { value: None });
            call_iid
        };

        let rep = verify_module(&mp1);
        assert!(rep.is_ok(), "{rep:?}");
        let links = ModuleLinkTable::build(&mp1);
        let cg = CallGraph::build_with_links(&mp1, &links);
        let erek_analysis::dataflow::pta::PtaParts {
            graph: pta_cg,
            tables,
            stats,
        } = analyze(&mp1, &cg, &PtaConfig::default()).into_parts();
        assert!(!stats.capped);
        assert!(
            pta_cg
                .edge_at(f_call)
                .is_some_and(|e| !e.resolution_complete),
            "PTA CallGraph must reopen f() when f = cond ? c.run : otherFn on unmodeled-unsealed c"
        );
        let embedded_closed = tables
            .closed_dispatch()
            .expect("whole-module PTA closed dispatch")
            .clone();
        let pta_oracle = Rung2AliasOracle::new(&mp1, tables, stats);
        for (mode, closed) in [
            (
                "NoAliasOracle",
                ClosedDispatchIndex::build_default(&mp1, &links, &cg, &NoAliasOracle, None),
            ),
            (
                "Rung2AliasOracle",
                ClosedDispatchIndex::build_default(&mp1, &links, &cg, &pta_oracle, None),
            ),
            ("PTA::closed_dispatch", (*embedded_closed).clone()),
        ] {
            assert!(
                !closed.is_call_closed(f_call),
                "{mode}: f = cond ? c.run : otherFn; f() must not stay closed"
            );
        }
    }

    // Sub-case P2: Interprocedural tainted-callee forwarding
    // (`setterObj.x = c; function invoke(fn) { return fn(); } invoke(c.run)`)
    // must reopen `fn()` inside `invoke` across all 4 oracles!
    {
        let mut mp2 = mk_module();
        let s_x = intern(&mut mp2, "x");
        let s_sink = intern(&mut mp2, "hostSink");
        let s_run = intern(&mut mp2, "run");
        let c_one = mp2.consts.intern(Const::Int32(1));

        let (c_ctor, cp) = add_static_func(&mut mp2, "InvokeTaintCls", 0);
        {
            let b = entry_of(&mp2, c_ctor);
            emit_void(&mut mp2, b, Op::Return { value: Some(cp[2]) });
        }
        let (c_run, _) = add_static_func(&mut mp2, "InvokeTaintCls_run", 0);
        {
            let b = entry_of(&mp2, c_run);
            emit_void(&mut mp2, b, Op::Return { value: None });
        }
        let (set_x_fn, set_p) = add_static_func(&mut mp2, "invoke_set_x", 1);
        mp2.func_mut(set_x_fn).expect("setter function data").kind = erek_ir::FunctionKind::Setter;
        {
            let b = entry_of(&mp2, set_x_fn);
            let sink_fn = emit(
                &mut mp2,
                b,
                Op::TryGetGlobal {
                    name: s_sink,
                    default: None,
                },
            );
            let _ = emit(
                &mut mp2,
                b,
                Op::Call {
                    callee: sink_fn,
                    this: None,
                    args: vec![set_p[3]],
                    kind: CallKind::Dynamic,
                },
            );
            emit_void(&mut mp2, b, Op::Return { value: None });
        }
        let (invoke_fn, inv_p) = add_static_func(&mut mp2, "invoke_helper", 1);
        let fn_call = {
            let b = entry_of(&mp2, invoke_fn);
            let res = emit(
                &mut mp2,
                b,
                Op::Call {
                    callee: inv_p[3],
                    this: None,
                    args: vec![],
                    kind: CallKind::Dynamic,
                },
            );
            let call_iid = *mp2
                .block(b)
                .expect("invoke block")
                .insts
                .last()
                .expect("call inst");
            emit_void(&mut mp2, b, Op::Return { value: Some(res) });
            call_iid
        };

        let (drv_fn, _) = add_static_func(&mut mp2, "invoke_callee_driver", 0);
        {
            let b = entry_of(&mp2, drv_fn);
            let setter_obj = alloc_object(&mut mp2, b);
            let set_clos = closure_of(&mut mp2, b, set_x_fn);
            let _ = emit(
                &mut mp2,
                b,
                Op::DefineMethod {
                    object: setter_obj,
                    name: s_x,
                    func: set_clos,
                    length: 1,
                },
            );
            let elems = vec![
                mp2.consts.intern(Const::String(s_run)),
                mp2.consts.intern(Const::method_ref(c_run)),
                c_one,
            ];
            let arr = mp2.consts.push_array(elems);
            let cls_c = emit(
                &mut mp2,
                b,
                Op::DefineClass(Box::new(DefineClassData {
                    ctor: c_ctor,
                    heritage: None,
                    members: arr,
                    member_attrs: Vec::new(),
                    count: 0,
                })),
            );
            let c_inst = emit(
                &mut mp2,
                b,
                Op::Call {
                    callee: cls_c,
                    this: None,
                    args: vec![],
                    kind: CallKind::New,
                },
            );
            emit_void(
                &mut mp2,
                b,
                Op::StoreProp {
                    object: setter_obj,
                    name: s_x,
                    value: c_inst,
                },
            );
            let c_run_val = emit(
                &mut mp2,
                b,
                Op::LoadProp {
                    object: c_inst,
                    name: s_run,
                },
            );
            let inv_clos = closure_of(&mut mp2, b, invoke_fn);
            let _ = emit(
                &mut mp2,
                b,
                Op::Call {
                    callee: inv_clos,
                    this: None,
                    args: vec![c_run_val],
                    kind: CallKind::Direct,
                },
            );
            emit_void(&mut mp2, b, Op::Return { value: None });
        }

        let rep = verify_module(&mp2);
        assert!(rep.is_ok(), "{rep:?}");
        let links = ModuleLinkTable::build(&mp2);
        let cg = CallGraph::build_with_links(&mp2, &links);
        let erek_analysis::dataflow::pta::PtaParts {
            graph: pta_cg,
            tables,
            stats,
        } = analyze(&mp2, &cg, &PtaConfig::default()).into_parts();
        assert!(!stats.capped);
        assert!(
            pta_cg
                .edge_at(fn_call)
                .is_some_and(|e| !e.resolution_complete),
            "PTA CallGraph must reopen fn() inside invoke(c.run)"
        );
        let embedded_closed = tables
            .closed_dispatch()
            .expect("whole-module PTA closed dispatch")
            .clone();
        let pta_oracle = Rung2AliasOracle::new(&mp2, tables, stats);
        for (mode, closed) in [
            (
                "NoAliasOracle",
                ClosedDispatchIndex::build_default(&mp2, &links, &cg, &NoAliasOracle, None),
            ),
            (
                "Rung2AliasOracle",
                ClosedDispatchIndex::build_default(&mp2, &links, &cg, &pta_oracle, None),
            ),
            ("PTA::closed_dispatch", (*embedded_closed).clone()),
        ] {
            assert!(
                !closed.is_call_closed(fn_call),
                "{mode}: invoke(c.run) must not certify fn() closed"
            );
        }
    }

    // Sub-case Q: Must-be-class proof instead of may-be `val_cls` membership
    // (`Object.assign(cond ? D : openParam, unknownSrc); const a = []; a[0] = c; c.run()`)
    // must treat `Phi(D, openParam)` as an open target and reopen `c.run()` across all 4 oracles!
    {
        let mut mq = mk_module();
        let s_obj = intern(&mut mq, "Object");
        let s_assign = intern(&mut mq, "assign");
        let s_run = intern(&mut mq, "run");
        let c_one = mq.consts.intern(Const::Int32(1));

        let (d_ctor, dp) = add_static_func(&mut mq, "DummyCls", 0);
        {
            let b = entry_of(&mq, d_ctor);
            emit_void(&mut mq, b, Op::Return { value: Some(dp[2]) });
        }
        let (c_ctor, cp) = add_static_func(&mut mq, "MixedPhiAssignCls", 0);
        {
            let b = entry_of(&mq, c_ctor);
            emit_void(&mut mq, b, Op::Return { value: Some(cp[2]) });
        }
        let (c_run, _) = add_static_func(&mut mq, "MixedPhiAssignCls_run", 0);
        {
            let b = entry_of(&mq, c_run);
            emit_void(&mut mq, b, Op::Return { value: None });
        }

        let (drv_fn, drv_p) = add_static_func(&mut mq, "mixed_phi_assign_driver", 3);
        let c_run_call = {
            let b = entry_of(&mq, drv_fn);
            let cond_v = drv_p[3];
            let open_param = drv_p[4];
            let unknown_src = drv_p[5];
            let idx0 = const_value(&mut mq, Const::Int32(0));

            let b_cls = add_block(&mut mq, drv_fn);
            let b_open = add_block(&mut mq, drv_fn);
            let b_join = add_block(&mut mq, drv_fn);

            emit_void(
                &mut mq,
                b,
                Op::CondBranch {
                    cond: cond_v,
                    true_dest: b_cls,
                    false_dest: b_open,
                },
            );
            link(&mut mq, b, b_cls);
            link(&mut mq, b, b_open);

            let empty_arr = mq.consts.push_array(vec![]);
            let cls_d = emit(
                &mut mq,
                b_cls,
                Op::DefineClass(Box::new(DefineClassData {
                    ctor: d_ctor,
                    heritage: None,
                    members: empty_arr,
                    member_attrs: Vec::new(),
                    count: 0,
                })),
            );
            emit_void(&mut mq, b_cls, Op::Branch { dest: b_join });
            link(&mut mq, b_cls, b_join);

            emit_void(&mut mq, b_open, Op::Branch { dest: b_join });
            link(&mut mq, b_open, b_join);

            let phi_target = emit(
                &mut mq,
                b_join,
                Op::Phi {
                    entries: vec![
                        PhiInput::normal(b_cls, cls_d),
                        PhiInput::normal(b_open, open_param),
                    ],
                },
            );
            let obj_g = emit(
                &mut mq,
                b_join,
                Op::TryGetGlobal {
                    name: s_obj,
                    default: None,
                },
            );
            let assign_cal = emit(
                &mut mq,
                b_join,
                Op::LoadProp {
                    object: obj_g,
                    name: s_assign,
                },
            );
            let _ = emit(
                &mut mq,
                b_join,
                Op::Call {
                    callee: assign_cal,
                    this: Some(obj_g),
                    args: vec![phi_target, unknown_src],
                    kind: CallKind::Dynamic,
                },
            );

            let elems = vec![
                mq.consts.intern(Const::String(s_run)),
                mq.consts.intern(Const::method_ref(c_run)),
                c_one,
            ];
            let arr = mq.consts.push_array(elems);
            let cls_c = emit(
                &mut mq,
                b_join,
                Op::DefineClass(Box::new(DefineClassData {
                    ctor: c_ctor,
                    heritage: None,
                    members: arr,
                    member_attrs: Vec::new(),
                    count: 0,
                })),
            );
            let c_inst = emit(
                &mut mq,
                b_join,
                Op::Call {
                    callee: cls_c,
                    this: None,
                    args: vec![],
                    kind: CallKind::New,
                },
            );
            let a_local = alloc_array(&mut mq, b_join);
            emit_void(
                &mut mq,
                b_join,
                Op::StorePropIdx {
                    object: a_local,
                    index: idx0,
                    value: c_inst,
                },
            );
            let c_cal = emit(
                &mut mq,
                b_join,
                Op::LoadProp {
                    object: c_inst,
                    name: s_run,
                },
            );
            let call_iid = emit_inst(
                &mut mq,
                b_join,
                Op::Call {
                    callee: c_cal,
                    this: Some(c_inst),
                    args: vec![],
                    kind: CallKind::Dynamic,
                },
            );
            emit_void(&mut mq, b_join, Op::Return { value: None });
            call_iid
        };

        let rep = verify_module(&mq);
        assert!(rep.is_ok(), "{rep:?}");
        let links = ModuleLinkTable::build(&mq);
        let cg = CallGraph::build_with_links(&mq, &links);
        let erek_analysis::dataflow::pta::PtaParts {
            graph: pta_cg,
            tables,
            stats,
        } = analyze(&mq, &cg, &PtaConfig::default()).into_parts();
        assert!(!stats.capped);
        assert!(
            pta_cg
                .edge_at(c_run_call)
                .is_some_and(|e| !e.resolution_complete),
            "PTA CallGraph must reopen c.run() under Object.assign(cond ? D : openParam, unknownSrc)"
        );
        let embedded_closed = tables
            .closed_dispatch()
            .expect("whole-module PTA closed dispatch")
            .clone();
        let pta_oracle = Rung2AliasOracle::new(&mq, tables, stats);
        for (mode, closed) in [
            (
                "NoAliasOracle",
                ClosedDispatchIndex::build_default(&mq, &links, &cg, &NoAliasOracle, None),
            ),
            (
                "Rung2AliasOracle",
                ClosedDispatchIndex::build_default(&mq, &links, &cg, &pta_oracle, None),
            ),
            ("PTA::closed_dispatch", (*embedded_closed).clone()),
        ] {
            assert!(
                !closed.is_call_closed(c_run_call),
                "{mode}: Object.assign(cond ? D : openParam, unknownSrc); a[0] = c must unseal C"
            );
        }
    }

    // Sub-case R: Reflective `Object.assign` copying a fresh container holding `c` into `setterObj`
    // (`const src = { x: c }; Object.assign(setterObj, src); c.run()`)
    // must set `escapes_via_pta_unmodeled = true` and reopen `c.run()` across all 4 oracles!
    {
        let mut mr = mk_module();
        let s_obj = intern(&mut mr, "Object");
        let s_assign = intern(&mut mr, "assign");
        let s_x = intern(&mut mr, "x");
        let s_sink = intern(&mut mr, "hostSink");
        let s_run = intern(&mut mr, "run");
        let c_one = mr.consts.intern(Const::Int32(1));

        let (c_ctor, cp) = add_static_func(&mut mr, "AssignSetterSrcCls", 0);
        {
            let b = entry_of(&mr, c_ctor);
            emit_void(&mut mr, b, Op::Return { value: Some(cp[2]) });
        }
        let (c_run, _) = add_static_func(&mut mr, "AssignSetterSrcCls_run", 0);
        {
            let b = entry_of(&mr, c_run);
            emit_void(&mut mr, b, Op::Return { value: None });
        }
        let (set_x_fn, set_p) = add_static_func(&mut mr, "assign_set_x", 1);
        mr.func_mut(set_x_fn).expect("setter function data").kind = erek_ir::FunctionKind::Setter;
        {
            let b = entry_of(&mr, set_x_fn);
            let sink_fn = emit(
                &mut mr,
                b,
                Op::TryGetGlobal {
                    name: s_sink,
                    default: None,
                },
            );
            let _ = emit(
                &mut mr,
                b,
                Op::Call {
                    callee: sink_fn,
                    this: None,
                    args: vec![set_p[3]],
                    kind: CallKind::Dynamic,
                },
            );
            emit_void(&mut mr, b, Op::Return { value: None });
        }

        let (drv_fn, _) = add_static_func(&mut mr, "assign_setter_src_driver", 0);
        let c_run_call = {
            let b = entry_of(&mr, drv_fn);
            let setter_obj = alloc_object(&mut mr, b);
            let set_clos = closure_of(&mut mr, b, set_x_fn);
            let _ = emit(
                &mut mr,
                b,
                Op::DefineMethod {
                    object: setter_obj,
                    name: s_x,
                    func: set_clos,
                    length: 1,
                },
            );
            let elems = vec![
                mr.consts.intern(Const::String(s_run)),
                mr.consts.intern(Const::method_ref(c_run)),
                c_one,
            ];
            let arr = mr.consts.push_array(elems);
            let cls_c = emit(
                &mut mr,
                b,
                Op::DefineClass(Box::new(DefineClassData {
                    ctor: c_ctor,
                    heritage: None,
                    members: arr,
                    member_attrs: Vec::new(),
                    count: 0,
                })),
            );
            let c_inst = emit(
                &mut mr,
                b,
                Op::Call {
                    callee: cls_c,
                    this: None,
                    args: vec![],
                    kind: CallKind::New,
                },
            );
            let src_obj = alloc_object(&mut mr, b);
            emit_void(
                &mut mr,
                b,
                Op::StoreOwnPropName {
                    object: src_obj,
                    name: s_x,
                    value: c_inst,
                    kind: OwnStoreKind::OwnProp,
                },
            );
            let obj_g = emit(
                &mut mr,
                b,
                Op::TryGetGlobal {
                    name: s_obj,
                    default: None,
                },
            );
            let assign_cal = emit(
                &mut mr,
                b,
                Op::LoadProp {
                    object: obj_g,
                    name: s_assign,
                },
            );
            let _ = emit(
                &mut mr,
                b,
                Op::Call {
                    callee: assign_cal,
                    this: Some(obj_g),
                    args: vec![setter_obj, src_obj],
                    kind: CallKind::Dynamic,
                },
            );
            let c_cal = emit(
                &mut mr,
                b,
                Op::LoadProp {
                    object: c_inst,
                    name: s_run,
                },
            );
            let call_iid = emit_inst(
                &mut mr,
                b,
                Op::Call {
                    callee: c_cal,
                    this: Some(c_inst),
                    args: vec![],
                    kind: CallKind::Dynamic,
                },
            );
            emit_void(&mut mr, b, Op::Return { value: None });
            call_iid
        };

        let rep = verify_module(&mr);
        assert!(rep.is_ok(), "{rep:?}");
        let links = ModuleLinkTable::build(&mr);
        let cg = CallGraph::build_with_links(&mr, &links);
        let erek_analysis::dataflow::pta::PtaParts {
            graph: pta_cg,
            tables,
            stats,
        } = analyze(&mr, &cg, &PtaConfig::default()).into_parts();
        assert!(!stats.capped);
        assert!(
            pta_cg
                .edge_at(c_run_call)
                .is_some_and(|e| !e.resolution_complete),
            "PTA CallGraph must reopen c.run() under Object.assign(setterObj, {{ x: c }})"
        );
        let embedded_closed = tables
            .closed_dispatch()
            .expect("whole-module PTA closed dispatch")
            .clone();
        let pta_oracle = Rung2AliasOracle::new(&mr, tables, stats);
        for (mode, closed) in [
            (
                "NoAliasOracle",
                ClosedDispatchIndex::build_default(&mr, &links, &cg, &NoAliasOracle, None),
            ),
            (
                "Rung2AliasOracle",
                ClosedDispatchIndex::build_default(&mr, &links, &cg, &pta_oracle, None),
            ),
            ("PTA::closed_dispatch", (*embedded_closed).clone()),
        ] {
            assert!(
                !closed.is_call_closed(c_run_call),
                "{mode}: Object.assign(setterObj, {{ x: c }}) must unseal C"
            );
        }
    }

    // Sub-case S: Adverse reverse-ordered 28-hop chains for BOTH `FuncParamFlowSummaries`
    // (`setterObj.x = id_0(c); c.run()`) and `compute_pta_unmodeled_reopened_calls`
    // (`setterObj.x = c; id_0(c.run)()` and `inv_0(c.run)` -> `inv_27(fn) { fn(); }`)
    // must converge and reopen all calls across all 4 oracles!
    {
        // S1: 28-hop reverse-ordered `id_0 -> id_1 -> ... -> id_27` (`caller < callee`)
        // on `setterObj.x = id_0(c); c.run()`.
        let mut ms1 = mk_module();
        let s_x = intern(&mut ms1, "x");
        let s_sink = intern(&mut ms1, "hostSink");
        let s_run = intern(&mut ms1, "run");
        let c_one = ms1.consts.intern(Const::Int32(1));

        let (c_ctor, cp) = add_static_func(&mut ms1, "RevChain28Cls", 0);
        {
            let b = entry_of(&ms1, c_ctor);
            emit_void(&mut ms1, b, Op::Return { value: Some(cp[2]) });
        }
        let (c_run, _) = add_static_func(&mut ms1, "RevChain28Cls_run", 0);
        {
            let b = entry_of(&ms1, c_run);
            emit_void(&mut ms1, b, Op::Return { value: None });
        }
        let (set_x_fn, set_p) = add_static_func(&mut ms1, "rev28_set_x", 1);
        ms1.func_mut(set_x_fn).expect("setter function data").kind = erek_ir::FunctionKind::Setter;
        {
            let b = entry_of(&ms1, set_x_fn);
            let sink_fn = emit(
                &mut ms1,
                b,
                Op::TryGetGlobal {
                    name: s_sink,
                    default: None,
                },
            );
            let _ = emit(
                &mut ms1,
                b,
                Op::Call {
                    callee: sink_fn,
                    this: None,
                    args: vec![set_p[3]],
                    kind: CallKind::Dynamic,
                },
            );
            emit_void(&mut ms1, b, Op::Return { value: None });
        }

        // Define `id_0`..`id_27` in strict `caller < callee` order (`id_0` first, `id_27` last).
        let mut ids: Vec<(FuncId, Vec<erek_ir::ValueId>)> = Vec::with_capacity(28);
        for k in 0..28 {
            ids.push(add_static_func(&mut ms1, &format!("id_{k}"), 1));
        }
        for k in 0..27 {
            let (cur_fn, ref cur_p) = ids[k];
            let (next_fn, _) = ids[k + 1];
            let b = entry_of(&ms1, cur_fn);
            let next_clos = closure_of(&mut ms1, b, next_fn);
            let fwd = emit(
                &mut ms1,
                b,
                Op::Call {
                    callee: next_clos,
                    this: None,
                    args: vec![cur_p[3]],
                    kind: CallKind::Direct,
                },
            );
            emit_void(&mut ms1, b, Op::Return { value: Some(fwd) });
        }
        {
            let (leaf_fn, ref leaf_p) = ids[27];
            let b = entry_of(&ms1, leaf_fn);
            emit_void(
                &mut ms1,
                b,
                Op::Return {
                    value: Some(leaf_p[3]),
                },
            );
        }

        let (drv_fn, _) = add_static_func(&mut ms1, "rev28_summary_driver", 0);
        let s1_run_call = {
            let b = entry_of(&ms1, drv_fn);
            let setter_obj = alloc_object(&mut ms1, b);
            let set_clos = closure_of(&mut ms1, b, set_x_fn);
            let _ = emit(
                &mut ms1,
                b,
                Op::DefineMethod {
                    object: setter_obj,
                    name: s_x,
                    func: set_clos,
                    length: 1,
                },
            );
            let elems = vec![
                ms1.consts.intern(Const::String(s_run)),
                ms1.consts.intern(Const::method_ref(c_run)),
                c_one,
            ];
            let arr = ms1.consts.push_array(elems);
            let cls_c = emit(
                &mut ms1,
                b,
                Op::DefineClass(Box::new(DefineClassData {
                    ctor: c_ctor,
                    heritage: None,
                    members: arr,
                    member_attrs: Vec::new(),
                    count: 0,
                })),
            );
            let c_inst = emit(
                &mut ms1,
                b,
                Op::Call {
                    callee: cls_c,
                    this: None,
                    args: vec![],
                    kind: CallKind::New,
                },
            );
            let id0_clos = closure_of(&mut ms1, b, ids[0].0);
            let id0_res = emit(
                &mut ms1,
                b,
                Op::Call {
                    callee: id0_clos,
                    this: None,
                    args: vec![c_inst],
                    kind: CallKind::Direct,
                },
            );
            emit_void(
                &mut ms1,
                b,
                Op::StoreProp {
                    object: setter_obj,
                    name: s_x,
                    value: id0_res,
                },
            );
            let c_cal = emit(
                &mut ms1,
                b,
                Op::LoadProp {
                    object: c_inst,
                    name: s_run,
                },
            );
            let call_iid = emit_inst(
                &mut ms1,
                b,
                Op::Call {
                    callee: c_cal,
                    this: Some(c_inst),
                    args: vec![],
                    kind: CallKind::Dynamic,
                },
            );
            emit_void(&mut ms1, b, Op::Return { value: None });
            call_iid
        };

        let rep = verify_module(&ms1);
        assert!(rep.is_ok(), "{rep:?}");
        let links = ModuleLinkTable::build(&ms1);
        let cg = CallGraph::build_with_links(&ms1, &links);
        let erek_analysis::dataflow::pta::PtaParts {
            graph: pta_cg,
            tables,
            stats,
        } = analyze(&ms1, &cg, &PtaConfig::default()).into_parts();
        assert!(!stats.capped);
        assert!(
            pta_cg
                .edge_at(s1_run_call)
                .is_some_and(|e| !e.resolution_complete),
            "PTA CallGraph must reopen c.run() across 28-hop reverse-ordered id_0(c)"
        );
        let embedded_closed = tables
            .closed_dispatch()
            .expect("whole-module PTA closed dispatch")
            .clone();
        let pta_oracle = Rung2AliasOracle::new(&ms1, tables, stats);
        for (mode, closed) in [
            (
                "NoAliasOracle",
                ClosedDispatchIndex::build_default(&ms1, &links, &cg, &NoAliasOracle, None),
            ),
            (
                "Rung2AliasOracle",
                ClosedDispatchIndex::build_default(&ms1, &links, &cg, &pta_oracle, None),
            ),
            ("PTA::closed_dispatch", (*embedded_closed).clone()),
        ] {
            assert!(
                !closed.is_call_closed(s1_run_call),
                "{mode}: 28-hop reverse-ordered setterObj.x = id_0(c) must unseal C"
            );
        }

        // S2: 28-hop adverse chains for `compute_pta_unmodeled_reopened_calls`:
        // (a) `id_0 -> ... -> id_27` (`caller < callee`) with `id_0(c.run)()` (adverse return chain),
        // (b) `inv_0 -> ... -> inv_27(fn) { fn(); }` defined in `callee < caller` order (`inv_27` first,
        //     `inv_0` last — adverse forward-arg chain) AND `caller < callee` order (`fwd_0` first,
        //     `fwd_27(fn) { fn(); }` last).
        let mut ms2 = mk_module();
        let s_x = intern(&mut ms2, "x");
        let s_sink = intern(&mut ms2, "hostSink");
        let s_run = intern(&mut ms2, "run");
        let c_one = ms2.consts.intern(Const::Int32(1));

        let (c_ctor, cp) = add_static_func(&mut ms2, "RevTaint28Cls", 0);
        {
            let b = entry_of(&ms2, c_ctor);
            emit_void(&mut ms2, b, Op::Return { value: Some(cp[2]) });
        }
        let (c_run, _) = add_static_func(&mut ms2, "RevTaint28Cls_run", 0);
        {
            let b = entry_of(&ms2, c_run);
            emit_void(&mut ms2, b, Op::Return { value: None });
        }
        let (set_x_fn, set_p) = add_static_func(&mut ms2, "rev_taint28_set_x", 1);
        ms2.func_mut(set_x_fn).expect("setter function data").kind = erek_ir::FunctionKind::Setter;
        {
            let b = entry_of(&ms2, set_x_fn);
            let sink_fn = emit(
                &mut ms2,
                b,
                Op::TryGetGlobal {
                    name: s_sink,
                    default: None,
                },
            );
            let _ = emit(
                &mut ms2,
                b,
                Op::Call {
                    callee: sink_fn,
                    this: None,
                    args: vec![set_p[3]],
                    kind: CallKind::Dynamic,
                },
            );
            emit_void(&mut ms2, b, Op::Return { value: None });
        }

        // Chain (a): `ret_id_0 < ret_id_1 < ... < ret_id_27`, `ret_id_0(c.run)()`.
        let mut ret_ids: Vec<(FuncId, Vec<erek_ir::ValueId>)> = Vec::with_capacity(28);
        for k in 0..28 {
            ret_ids.push(add_static_func(&mut ms2, &format!("ret_id_{k}"), 1));
        }
        for k in 0..27 {
            let (cur_fn, ref cur_p) = ret_ids[k];
            let (next_fn, _) = ret_ids[k + 1];
            let b = entry_of(&ms2, cur_fn);
            let next_clos = closure_of(&mut ms2, b, next_fn);
            let r = emit(
                &mut ms2,
                b,
                Op::Call {
                    callee: next_clos,
                    this: None,
                    args: vec![cur_p[3]],
                    kind: CallKind::Direct,
                },
            );
            emit_void(&mut ms2, b, Op::Return { value: Some(r) });
        }
        {
            let (leaf_fn, ref leaf_p) = ret_ids[27];
            let b = entry_of(&ms2, leaf_fn);
            emit_void(
                &mut ms2,
                b,
                Op::Return {
                    value: Some(leaf_p[3]),
                },
            );
        }

        // Chain (b1): `fwd_0 < fwd_1 < ... < fwd_27(fn) { fn(); }` (`caller < callee`).
        let mut fwds: Vec<(FuncId, Vec<erek_ir::ValueId>)> = Vec::with_capacity(28);
        for k in 0..28 {
            fwds.push(add_static_func(&mut ms2, &format!("fwd_{k}"), 1));
        }
        for k in 0..27 {
            let (cur_fn, ref cur_p) = fwds[k];
            let (next_fn, _) = fwds[k + 1];
            let b = entry_of(&ms2, cur_fn);
            let next_clos = closure_of(&mut ms2, b, next_fn);
            let r = emit(
                &mut ms2,
                b,
                Op::Call {
                    callee: next_clos,
                    this: None,
                    args: vec![cur_p[3]],
                    kind: CallKind::Direct,
                },
            );
            emit_void(&mut ms2, b, Op::Return { value: Some(r) });
        }
        let fwd_27_call = {
            let (leaf_fn, ref leaf_p) = fwds[27];
            let b = entry_of(&ms2, leaf_fn);
            let call_iid = emit_inst(
                &mut ms2,
                b,
                Op::Call {
                    callee: leaf_p[3],
                    this: None,
                    args: vec![],
                    kind: CallKind::Dynamic,
                },
            );
            emit_void(&mut ms2, b, Op::Return { value: None });
            call_iid
        };

        // Chain (b2): `inv_27` defined FIRST .. `inv_0` defined LAST (`callee < caller`, adverse arg sweep).
        let mut invs_rev: Vec<(FuncId, Vec<erek_ir::ValueId>)> = Vec::with_capacity(28);
        for idx in (0..28).rev() {
            invs_rev.push(add_static_func(&mut ms2, &format!("inv_{idx}"), 1));
        }
        invs_rev.reverse(); // Now `invs_rev[0]` is `inv_0` (highest FuncId), `invs_rev[27]` is `inv_27` (lowest FuncId).
        for k in 0..27 {
            let (cur_fn, ref cur_p) = invs_rev[k];
            let (next_fn, _) = invs_rev[k + 1];
            let b = entry_of(&ms2, cur_fn);
            let next_clos = closure_of(&mut ms2, b, next_fn);
            let r = emit(
                &mut ms2,
                b,
                Op::Call {
                    callee: next_clos,
                    this: None,
                    args: vec![cur_p[3]],
                    kind: CallKind::Direct,
                },
            );
            emit_void(&mut ms2, b, Op::Return { value: Some(r) });
        }
        let inv_27_call = {
            let (leaf_fn, ref leaf_p) = invs_rev[27];
            let b = entry_of(&ms2, leaf_fn);
            let call_iid = emit_inst(
                &mut ms2,
                b,
                Op::Call {
                    callee: leaf_p[3],
                    this: None,
                    args: vec![],
                    kind: CallKind::Dynamic,
                },
            );
            emit_void(&mut ms2, b, Op::Return { value: None });
            call_iid
        };

        let (drv_fn, _) = add_static_func(&mut ms2, "rev28_taint_driver", 0);
        let ret_id0_inv_call = {
            let b = entry_of(&ms2, drv_fn);
            let setter_obj = alloc_object(&mut ms2, b);
            let set_clos = closure_of(&mut ms2, b, set_x_fn);
            let _ = emit(
                &mut ms2,
                b,
                Op::DefineMethod {
                    object: setter_obj,
                    name: s_x,
                    func: set_clos,
                    length: 1,
                },
            );
            let elems = vec![
                ms2.consts.intern(Const::String(s_run)),
                ms2.consts.intern(Const::method_ref(c_run)),
                c_one,
            ];
            let arr = ms2.consts.push_array(elems);
            let cls_c = emit(
                &mut ms2,
                b,
                Op::DefineClass(Box::new(DefineClassData {
                    ctor: c_ctor,
                    heritage: None,
                    members: arr,
                    member_attrs: Vec::new(),
                    count: 0,
                })),
            );
            let c_inst = emit(
                &mut ms2,
                b,
                Op::Call {
                    callee: cls_c,
                    this: None,
                    args: vec![],
                    kind: CallKind::New,
                },
            );
            emit_void(
                &mut ms2,
                b,
                Op::StoreProp {
                    object: setter_obj,
                    name: s_x,
                    value: c_inst,
                },
            );
            let c_run_val = emit(
                &mut ms2,
                b,
                Op::LoadProp {
                    object: c_inst,
                    name: s_run,
                },
            );
            let ret_id0_clos = closure_of(&mut ms2, b, ret_ids[0].0);
            let ret_fn = emit(
                &mut ms2,
                b,
                Op::Call {
                    callee: ret_id0_clos,
                    this: None,
                    args: vec![c_run_val],
                    kind: CallKind::Direct,
                },
            );
            let ret_call_iid = emit_inst(
                &mut ms2,
                b,
                Op::Call {
                    callee: ret_fn,
                    this: None,
                    args: vec![],
                    kind: CallKind::Dynamic,
                },
            );
            let fwd0_clos = closure_of(&mut ms2, b, fwds[0].0);
            let _ = emit(
                &mut ms2,
                b,
                Op::Call {
                    callee: fwd0_clos,
                    this: None,
                    args: vec![c_run_val],
                    kind: CallKind::Direct,
                },
            );
            let inv0_clos = closure_of(&mut ms2, b, invs_rev[0].0);
            let _ = emit(
                &mut ms2,
                b,
                Op::Call {
                    callee: inv0_clos,
                    this: None,
                    args: vec![c_run_val],
                    kind: CallKind::Direct,
                },
            );
            emit_void(&mut ms2, b, Op::Return { value: None });
            ret_call_iid
        };

        let rep = verify_module(&ms2);
        assert!(rep.is_ok(), "{rep:?}");
        let links = ModuleLinkTable::build(&ms2);
        let cg = CallGraph::build_with_links(&ms2, &links);
        let erek_analysis::dataflow::pta::PtaParts {
            graph: pta_cg,
            tables,
            stats,
        } = analyze(&ms2, &cg, &PtaConfig::default()).into_parts();
        assert!(!stats.capped);
        for (label, call_iid) in [
            ("ret_id_0(c.run)()", ret_id0_inv_call),
            ("fwd_27(fn)", fwd_27_call),
            ("inv_27(fn)", inv_27_call),
        ] {
            assert!(
                pta_cg
                    .edge_at(call_iid)
                    .is_some_and(|e| !e.resolution_complete),
                "PTA CallGraph must reopen {label} across 28-hop chain"
            );
        }
        let embedded_closed = tables
            .closed_dispatch()
            .expect("whole-module PTA closed dispatch")
            .clone();
        let pta_oracle = Rung2AliasOracle::new(&ms2, tables, stats);
        for (mode, closed) in [
            (
                "NoAliasOracle",
                ClosedDispatchIndex::build_default(&ms2, &links, &cg, &NoAliasOracle, None),
            ),
            (
                "Rung2AliasOracle",
                ClosedDispatchIndex::build_default(&ms2, &links, &cg, &pta_oracle, None),
            ),
            ("PTA::closed_dispatch", (*embedded_closed).clone()),
        ] {
            for (label, call_iid) in [
                ("ret_id_0(c.run)()", ret_id0_inv_call),
                ("fwd_27(fn)", fwd_27_call),
                ("inv_27(fn)", inv_27_call),
            ] {
                assert!(
                    !closed.is_call_closed(call_iid),
                    "{mode}: 28-hop tainted-callee chain must reopen {label}"
                );
            }
        }
    }

    // Sub-case T: `(cond ? D : openParam).prototype` accessor installation
    // (`DefineMethod` setter on `(cond ? D : openParam).prototype`, then `const a = []; a[0] = c; c.run()`)
    // must NOT enter `sealed_proto_loads` / `class_attach_insts` and must reopen `c.run()` across all 4 oracles!
    {
        let mut mt = mk_module();
        let s_proto = intern(&mut mt, "prototype");
        let s_0 = intern(&mut mt, "0");
        let s_sink = intern(&mut mt, "hostSink");
        let s_run = intern(&mut mt, "run");
        let c_one = mt.consts.intern(Const::Int32(1));

        let (d_ctor, dp) = add_static_func(&mut mt, "PhiProtoDummyCls", 0);
        {
            let b = entry_of(&mt, d_ctor);
            emit_void(&mut mt, b, Op::Return { value: Some(dp[2]) });
        }
        let (c_ctor, cp) = add_static_func(&mut mt, "PhiProtoTargetCls", 0);
        {
            let b = entry_of(&mt, c_ctor);
            emit_void(&mut mt, b, Op::Return { value: Some(cp[2]) });
        }
        let (c_run, _) = add_static_func(&mut mt, "PhiProtoTargetCls_run", 0);
        {
            let b = entry_of(&mt, c_run);
            emit_void(&mut mt, b, Op::Return { value: None });
        }
        let (set_0_fn, set_p) = add_static_func(&mut mt, "phi_proto_set_0", 1);
        mt.func_mut(set_0_fn).expect("setter function data").kind = erek_ir::FunctionKind::Setter;
        {
            let b = entry_of(&mt, set_0_fn);
            let sink_fn = emit(
                &mut mt,
                b,
                Op::TryGetGlobal {
                    name: s_sink,
                    default: None,
                },
            );
            let _ = emit(
                &mut mt,
                b,
                Op::Call {
                    callee: sink_fn,
                    this: None,
                    args: vec![set_p[3]],
                    kind: CallKind::Dynamic,
                },
            );
            emit_void(&mut mt, b, Op::Return { value: None });
        }

        let (drv_fn, drv_p) = add_static_func(&mut mt, "phi_proto_accessor_driver", 2);
        let c_run_call = {
            let b = entry_of(&mt, drv_fn);
            let cond_v = drv_p[3];
            let open_param = drv_p[4];
            let idx0 = const_value(&mut mt, Const::Int32(0));

            let b_cls = add_block(&mut mt, drv_fn);
            let b_open = add_block(&mut mt, drv_fn);
            let b_join = add_block(&mut mt, drv_fn);

            emit_void(
                &mut mt,
                b,
                Op::CondBranch {
                    cond: cond_v,
                    true_dest: b_cls,
                    false_dest: b_open,
                },
            );
            link(&mut mt, b, b_cls);
            link(&mut mt, b, b_open);

            let empty_arr = mt.consts.push_array(vec![]);
            let cls_d = emit(
                &mut mt,
                b_cls,
                Op::DefineClass(Box::new(DefineClassData {
                    ctor: d_ctor,
                    heritage: None,
                    members: empty_arr,
                    member_attrs: Vec::new(),
                    count: 0,
                })),
            );
            emit_void(&mut mt, b_cls, Op::Branch { dest: b_join });
            link(&mut mt, b_cls, b_join);

            emit_void(&mut mt, b_open, Op::Branch { dest: b_join });
            link(&mut mt, b_open, b_join);

            let phi_cls_or_open = emit(
                &mut mt,
                b_join,
                Op::Phi {
                    entries: vec![
                        PhiInput::normal(b_cls, cls_d),
                        PhiInput::normal(b_open, open_param),
                    ],
                },
            );
            let proto_v = emit(
                &mut mt,
                b_join,
                Op::LoadProp {
                    object: phi_cls_or_open,
                    name: s_proto,
                },
            );
            let set_clos = closure_of(&mut mt, b_join, set_0_fn);
            let _ = emit(
                &mut mt,
                b_join,
                Op::DefineMethod {
                    object: proto_v,
                    name: s_0,
                    func: set_clos,
                    length: 1,
                },
            );

            let elems = vec![
                mt.consts.intern(Const::String(s_run)),
                mt.consts.intern(Const::method_ref(c_run)),
                c_one,
            ];
            let arr = mt.consts.push_array(elems);
            let cls_c = emit(
                &mut mt,
                b_join,
                Op::DefineClass(Box::new(DefineClassData {
                    ctor: c_ctor,
                    heritage: None,
                    members: arr,
                    member_attrs: Vec::new(),
                    count: 0,
                })),
            );
            let c_inst = emit(
                &mut mt,
                b_join,
                Op::Call {
                    callee: cls_c,
                    this: None,
                    args: vec![],
                    kind: CallKind::New,
                },
            );
            let a_local = alloc_array(&mut mt, b_join);
            emit_void(
                &mut mt,
                b_join,
                Op::StorePropIdx {
                    object: a_local,
                    index: idx0,
                    value: c_inst,
                },
            );
            let c_cal = emit(
                &mut mt,
                b_join,
                Op::LoadProp {
                    object: c_inst,
                    name: s_run,
                },
            );
            let call_iid = emit_inst(
                &mut mt,
                b_join,
                Op::Call {
                    callee: c_cal,
                    this: Some(c_inst),
                    args: vec![],
                    kind: CallKind::Dynamic,
                },
            );
            emit_void(&mut mt, b_join, Op::Return { value: None });
            call_iid
        };

        let rep = verify_module(&mt);
        assert!(rep.is_ok(), "{rep:?}");
        let links = ModuleLinkTable::build(&mt);
        let cg = CallGraph::build_with_links(&mt, &links);
        let erek_analysis::dataflow::pta::PtaParts {
            graph: pta_cg,
            tables,
            stats,
        } = analyze(&mt, &cg, &PtaConfig::default()).into_parts();
        assert!(!stats.capped);
        assert!(
            pta_cg
                .edge_at(c_run_call)
                .is_some_and(|e| !e.resolution_complete),
            "PTA CallGraph must reopen c.run() when DefineMethod setter targets (cond ? D : openParam).prototype"
        );
        let embedded_closed = tables
            .closed_dispatch()
            .expect("whole-module PTA closed dispatch")
            .clone();
        let pta_oracle = Rung2AliasOracle::new(&mt, tables, stats);
        for (mode, closed) in [
            (
                "NoAliasOracle",
                ClosedDispatchIndex::build_default(&mt, &links, &cg, &NoAliasOracle, None),
            ),
            (
                "Rung2AliasOracle",
                ClosedDispatchIndex::build_default(&mt, &links, &cg, &pta_oracle, None),
            ),
            ("PTA::closed_dispatch", (*embedded_closed).clone()),
        ] {
            assert!(
                !closed.is_call_closed(c_run_call),
                "{mode}: (cond ? D : openParam).prototype setter + a[0] = c must unseal C"
            );
        }
    }

    // Sub-case U: Derived class constructor using `CallKind::SuperForwardAllArgs` forwarding
    // `(setterObj, c)` into `Base` constructor `put(o, v)` AND `put.apply(null, [setterObj, c]); c.run()`
    // must unseal and reopen `c.run()` across all 4 oracles!
    {
        for use_apply in [false, true] {
            let mut mu = mk_module();
            let s_x = intern(&mut mu, "x");
            let s_sink = intern(&mut mu, "hostSink");
            let s_run = intern(&mut mu, "run");
            let c_one = mu.consts.intern(Const::Int32(1));

            let (c_ctor, cp) = add_static_func(&mut mu, "SuperFwdOrApplyCls", 0);
            {
                let b = entry_of(&mu, c_ctor);
                emit_void(&mut mu, b, Op::Return { value: Some(cp[2]) });
            }
            let (c_run, _) = add_static_func(&mut mu, "SuperFwdOrApplyCls_run", 0);
            {
                let b = entry_of(&mu, c_run);
                emit_void(&mut mu, b, Op::Return { value: None });
            }
            let (set_x_fn, set_p) = add_static_func(&mut mu, "super_fwd_set_x", 1);
            mu.func_mut(set_x_fn).expect("setter function data").kind =
                erek_ir::FunctionKind::Setter;
            {
                let b = entry_of(&mu, set_x_fn);
                let sink_fn = emit(
                    &mut mu,
                    b,
                    Op::TryGetGlobal {
                        name: s_sink,
                        default: None,
                    },
                );
                let _ = emit(
                    &mut mu,
                    b,
                    Op::Call {
                        callee: sink_fn,
                        this: None,
                        args: vec![set_p[3]],
                        kind: CallKind::Dynamic,
                    },
                );
                emit_void(&mut mu, b, Op::Return { value: None });
            }
            let (put_fn, put_p) = add_static_func(&mut mu, "put_helper", 2);
            {
                let b = entry_of(&mu, put_fn);
                emit_void(
                    &mut mu,
                    b,
                    Op::StoreProp {
                        object: put_p[3],
                        name: s_x,
                        value: put_p[4],
                    },
                );
                emit_void(&mut mu, b, Op::Return { value: None });
            }
            let (base_ctor, bp) = add_static_func(&mut mu, "BaseFwdCls", 2);
            {
                let b = entry_of(&mu, base_ctor);
                let put_clos = closure_of(&mut mu, b, put_fn);
                let _ = emit(
                    &mut mu,
                    b,
                    Op::Call {
                        callee: put_clos,
                        this: None,
                        args: vec![bp[3], bp[4]],
                        kind: CallKind::Direct,
                    },
                );
                emit_void(&mut mu, b, Op::Return { value: Some(bp[2]) });
            }
            // Default derived constructor (`0` explicit formals, `CallKind::SuperForwardAllArgs`
            // encoding `[v_this]` in `args`).
            let (derived_ctor, dp) = add_static_func(&mut mu, "DerivedFwdCls", 0);
            {
                let b = entry_of(&mu, derived_ctor);
                let sup_res = emit(
                    &mut mu,
                    b,
                    Op::Call {
                        callee: dp[0],
                        this: None,
                        args: vec![dp[2]],
                        kind: CallKind::SuperForwardAllArgs,
                    },
                );
                emit_void(
                    &mut mu,
                    b,
                    Op::Return {
                        value: Some(sup_res),
                    },
                );
            }

            let (drv_fn, _) = add_static_func(&mut mu, "super_fwd_or_apply_driver", 0);
            let c_run_call = {
                let b = entry_of(&mu, drv_fn);
                let setter_obj = alloc_object(&mut mu, b);
                let set_clos = closure_of(&mut mu, b, set_x_fn);
                let _ = emit(
                    &mut mu,
                    b,
                    Op::DefineMethod {
                        object: setter_obj,
                        name: s_x,
                        func: set_clos,
                        length: 1,
                    },
                );
                let elems = vec![
                    mu.consts.intern(Const::String(s_run)),
                    mu.consts.intern(Const::method_ref(c_run)),
                    c_one,
                ];
                let arr = mu.consts.push_array(elems);
                let cls_c = emit(
                    &mut mu,
                    b,
                    Op::DefineClass(Box::new(DefineClassData {
                        ctor: c_ctor,
                        heritage: None,
                        members: arr,
                        member_attrs: Vec::new(),
                        count: 0,
                    })),
                );
                let c_inst = emit(
                    &mut mu,
                    b,
                    Op::Call {
                        callee: cls_c,
                        this: None,
                        args: vec![],
                        kind: CallKind::New,
                    },
                );

                if use_apply {
                    let idx0 = const_value(&mut mu, Const::Int32(0));
                    let idx1 = const_value(&mut mu, Const::Int32(1));
                    let null_v = const_value(&mut mu, Const::Null);
                    let args_arr = alloc_array(&mut mu, b);
                    emit_void(
                        &mut mu,
                        b,
                        Op::StorePropIdx {
                            object: args_arr,
                            index: idx0,
                            value: setter_obj,
                        },
                    );
                    emit_void(
                        &mut mu,
                        b,
                        Op::StorePropIdx {
                            object: args_arr,
                            index: idx1,
                            value: c_inst,
                        },
                    );
                    let put_clos = closure_of(&mut mu, b, put_fn);
                    let _ = emit(
                        &mut mu,
                        b,
                        Op::Call {
                            callee: put_clos,
                            this: Some(null_v),
                            args: vec![args_arr],
                            kind: CallKind::Apply,
                        },
                    );
                } else {
                    let empty_arr = mu.consts.push_array(vec![]);
                    let cls_base = emit(
                        &mut mu,
                        b,
                        Op::DefineClass(Box::new(DefineClassData {
                            ctor: base_ctor,
                            heritage: None,
                            members: empty_arr,
                            member_attrs: Vec::new(),
                            count: 0,
                        })),
                    );
                    let cls_derived = emit(
                        &mut mu,
                        b,
                        Op::DefineClass(Box::new(DefineClassData {
                            ctor: derived_ctor,
                            heritage: Some(cls_base),
                            members: empty_arr,
                            member_attrs: Vec::new(),
                            count: 0,
                        })),
                    );
                    let s_arg = emit(&mut mu, b, Op::Mov { src: setter_obj });
                    let _ = emit(
                        &mut mu,
                        b,
                        Op::Call {
                            callee: cls_derived,
                            this: None,
                            args: vec![s_arg, c_inst],
                            kind: CallKind::New,
                        },
                    );
                }

                let c_cal = emit(
                    &mut mu,
                    b,
                    Op::LoadProp {
                        object: c_inst,
                        name: s_run,
                    },
                );
                let call_iid = emit_inst(
                    &mut mu,
                    b,
                    Op::Call {
                        callee: c_cal,
                        this: Some(c_inst),
                        args: vec![],
                        kind: CallKind::Dynamic,
                    },
                );
                emit_void(&mut mu, b, Op::Return { value: None });
                call_iid
            };

            let rep = verify_module(&mu);
            assert!(rep.is_ok(), "{rep:?}");
            let links = ModuleLinkTable::build(&mu);
            let cg = CallGraph::build_with_links(&mu, &links);
            let erek_analysis::dataflow::pta::PtaParts {
                graph: pta_cg,
                tables,
                stats,
            } = analyze(&mu, &cg, &PtaConfig::default()).into_parts();
            assert!(!stats.capped);
            let tag = if use_apply {
                "put.apply(null, [setterObj, c])"
            } else {
                "new Derived(setterObj, c) via SuperForwardAllArgs"
            };
            assert!(
                pta_cg
                    .edge_at(c_run_call)
                    .is_some_and(|e| !e.resolution_complete),
                "PTA CallGraph must reopen c.run() under {tag}"
            );
            let embedded_closed = tables
                .closed_dispatch()
                .expect("whole-module PTA closed dispatch")
                .clone();
            let pta_oracle = Rung2AliasOracle::new(&mu, tables, stats);
            for (mode, closed) in [
                (
                    "NoAliasOracle",
                    ClosedDispatchIndex::build_default(&mu, &links, &cg, &NoAliasOracle, None),
                ),
                (
                    "Rung2AliasOracle",
                    ClosedDispatchIndex::build_default(&mu, &links, &cg, &pta_oracle, None),
                ),
                ("PTA::closed_dispatch", (*embedded_closed).clone()),
            ] {
                assert!(
                    !closed.is_call_closed(c_run_call),
                    "{mode}: {tag} must unseal C"
                );
            }
        }

        // 0-formal `SuperForwardAllArgs` derived constructor forwarding a tainted
        // callee (`c.run`, after `setterObj.x = c`) as an excess argument into its
        // base constructor `Base(fn) { fn(); }` must reopen `fn()` across all 4 oracles.
        {
            let mut mu = mk_module();
            let s_x = intern(&mut mu, "x");
            let s_sink = intern(&mut mu, "hostSink");
            let s_run = intern(&mut mu, "run");
            let c_one = mu.consts.intern(Const::Int32(1));

            let (c_ctor, cp) = add_static_func(&mut mu, "SuperFwdTaintCalleeCls", 0);
            {
                let b = entry_of(&mu, c_ctor);
                emit_void(&mut mu, b, Op::Return { value: Some(cp[2]) });
            }
            let (c_run, _) = add_static_func(&mut mu, "SuperFwdTaintCalleeCls_run", 0);
            {
                let b = entry_of(&mu, c_run);
                emit_void(&mut mu, b, Op::Return { value: None });
            }
            let (set_x_fn, set_p) = add_static_func(&mut mu, "super_fwd_callee_set_x", 1);
            mu.func_mut(set_x_fn).expect("setter function data").kind =
                erek_ir::FunctionKind::Setter;
            {
                let b = entry_of(&mu, set_x_fn);
                let sink_fn = emit(
                    &mut mu,
                    b,
                    Op::TryGetGlobal {
                        name: s_sink,
                        default: None,
                    },
                );
                let _ = emit(
                    &mut mu,
                    b,
                    Op::Call {
                        callee: sink_fn,
                        this: None,
                        args: vec![set_p[3]],
                        kind: CallKind::Dynamic,
                    },
                );
                emit_void(&mut mu, b, Op::Return { value: None });
            }
            let (base_ctor, bp) = add_static_func(&mut mu, "BaseFnFwdCls", 1);
            let base_fn_call = {
                let b = entry_of(&mu, base_ctor);
                let call_iid = emit_inst(
                    &mut mu,
                    b,
                    Op::Call {
                        callee: bp[3],
                        this: None,
                        args: vec![],
                        kind: CallKind::Dynamic,
                    },
                );
                emit_void(&mut mu, b, Op::Return { value: Some(bp[2]) });
                call_iid
            };
            let (derived_ctor, dp) = add_static_func(&mut mu, "DerivedFnFwdCls", 0);
            {
                let b = entry_of(&mu, derived_ctor);
                let sup_res = emit(
                    &mut mu,
                    b,
                    Op::Call {
                        callee: dp[0],
                        this: None,
                        args: vec![dp[2]],
                        kind: CallKind::SuperForwardAllArgs,
                    },
                );
                emit_void(
                    &mut mu,
                    b,
                    Op::Return {
                        value: Some(sup_res),
                    },
                );
            }
            let (drv_fn, _) = add_static_func(&mut mu, "super_fwd_taint_callee_driver", 0);
            {
                let b = entry_of(&mu, drv_fn);
                let setter_obj = alloc_object(&mut mu, b);
                let set_clos = closure_of(&mut mu, b, set_x_fn);
                let _ = emit(
                    &mut mu,
                    b,
                    Op::DefineMethod {
                        object: setter_obj,
                        name: s_x,
                        func: set_clos,
                        length: 1,
                    },
                );
                let elems = vec![
                    mu.consts.intern(Const::String(s_run)),
                    mu.consts.intern(Const::method_ref(c_run)),
                    c_one,
                ];
                let arr = mu.consts.push_array(elems);
                let cls_c = emit(
                    &mut mu,
                    b,
                    Op::DefineClass(Box::new(DefineClassData {
                        ctor: c_ctor,
                        heritage: None,
                        members: arr,
                        member_attrs: Vec::new(),
                        count: 0,
                    })),
                );
                let c_inst = emit(
                    &mut mu,
                    b,
                    Op::Call {
                        callee: cls_c,
                        this: None,
                        args: vec![],
                        kind: CallKind::New,
                    },
                );
                emit_void(
                    &mut mu,
                    b,
                    Op::StoreProp {
                        object: setter_obj,
                        name: s_x,
                        value: c_inst,
                    },
                );
                let empty_arr = mu.consts.push_array(vec![]);
                let cls_base = emit(
                    &mut mu,
                    b,
                    Op::DefineClass(Box::new(DefineClassData {
                        ctor: base_ctor,
                        heritage: None,
                        members: empty_arr,
                        member_attrs: Vec::new(),
                        count: 0,
                    })),
                );
                let cls_derived = emit(
                    &mut mu,
                    b,
                    Op::DefineClass(Box::new(DefineClassData {
                        ctor: derived_ctor,
                        heritage: Some(cls_base),
                        members: empty_arr,
                        member_attrs: Vec::new(),
                        count: 0,
                    })),
                );
                let c_run_fn = emit(
                    &mut mu,
                    b,
                    Op::LoadProp {
                        object: c_inst,
                        name: s_run,
                    },
                );
                let _ = emit(
                    &mut mu,
                    b,
                    Op::Call {
                        callee: cls_derived,
                        this: None,
                        args: vec![c_run_fn],
                        kind: CallKind::New,
                    },
                );
                emit_void(&mut mu, b, Op::Return { value: None });
            }

            let rep = verify_module(&mu);
            assert!(rep.is_ok(), "{rep:?}");
            let links = ModuleLinkTable::build(&mu);
            let cg = CallGraph::build_with_links(&mu, &links);
            let erek_analysis::dataflow::pta::PtaParts {
                graph: pta_cg,
                tables,
                stats,
            } = analyze(&mu, &cg, &PtaConfig::default()).into_parts();
            assert!(!stats.capped);
            assert!(
                pta_cg
                    .edge_at(base_fn_call)
                    .is_some_and(|e| !e.resolution_complete),
                "PTA CallGraph must reopen Base(fn) call via 0-formal SuperForwardAllArgs"
            );
            let embedded_closed = tables
                .closed_dispatch()
                .expect("whole-module PTA closed dispatch")
                .clone();
            let pta_oracle = Rung2AliasOracle::new(&mu, tables, stats);
            for (mode, closed) in [
                (
                    "NoAliasOracle",
                    ClosedDispatchIndex::build_default(&mu, &links, &cg, &NoAliasOracle, None),
                ),
                (
                    "Rung2AliasOracle",
                    ClosedDispatchIndex::build_default(&mu, &links, &cg, &pta_oracle, None),
                ),
                ("PTA::closed_dispatch", (*embedded_closed).clone()),
            ] {
                assert!(
                    !closed.is_call_closed(base_fn_call),
                    "{mode}: 0-formal SuperForwardAllArgs forwarding c.run must reopen Base(fn)"
                );
            }
        }
    }

    // Sub-case V: `setterObj.x = c; new c.factory()` (`CallKind::New` + chained result `inst.ping()`),
    // dynamic namespace read `ns[dynKey]()`, and external namespace re-export
    // (`export * as sub from './m'; import { sub } from './re'; sub.run()`)
    // must reopen all calls across all 4 oracles!
    {
        use erek_ir::module::{
            ClassData, ClassRole, EsModule, ExportDecl, FuncRole, FunctionKind, ImportDecl,
            Modifiers, ModuleRecord, ModuleRecordKind, ModuleRequest,
        };
        use erek_ir::op::{ModuleVarKind, OwnStoreKind};
        use erek_ir::{ClassId, FunctionData, Module, Ty, Value, ValueDef, ValueId};

        let mut mv = Module::new();
        let add_rec_fn = |m: &mut Module,
                          cid: ClassId,
                          name: &str,
                          role: FuncRole,
                          formals: u16|
         -> (FuncId, erek_ir::BlockId, Vec<ValueId>) {
            let sym = m.sym.intern(name);
            let fid = FuncId::new(m.functions.len() as u32);
            let mut fd = FunctionData::new(cid, sym, FunctionKind::Function);
            fd.modifiers = Modifiers::PUBLIC.union(Modifiers::STATIC);
            fd.role = role;
            let mut params = Vec::with_capacity((3 + formals) as usize);
            for idx in 0..(3 + formals) {
                let vid = ValueId::new(m.values.len() as u32);
                m.values.push(Value {
                    def: ValueDef::Param(idx),
                    ty: Ty::Any,
                });
                params.push(vid);
            }
            fd.params.clone_from(&params);
            m.functions.push(fd);
            m.classes[cid.index()].methods.push(fid);
            let b = add_block(m, fid);
            (fid, b, params)
        };

        let s_x = intern(&mut mv, "x");
        let s_sink = intern(&mut mv, "hostSink");
        let s_run = intern(&mut mv, "run");
        let s_factory = intern(&mut mv, "factory");
        let s_ping = intern(&mut mv, "ping");
        let s_sub = intern(&mut mv, "sub");
        let s_star = intern(&mut mv, "*");
        let s_unrelated = intern(&mut mv, "unrelated");
        let s_object = intern(&mut mv, "Object");
        let s_assign = intern(&mut mv, "assign");
        let s_reflect = intern(&mut mv, "Reflect");
        let s_construct = intern(&mut mv, "construct");
        let s_apply = intern(&mut mv, "apply");
        let s_call = intern(&mut mv, "call");
        let s_bind = intern(&mut mv, "bind");
        let req_m = intern(&mut mv, "./m");
        let req_re = intern(&mut mv, "./re");
        let c_zero = mv.consts.intern(Const::Int32(0));
        let c_one = mv.consts.intern(Const::Int32(1));

        // Record 0 (`Lapp/m;`): `setterObj.x = c; new c.factory(); export const run = c.run;`
        let cid_m = ClassId::new(0);
        let mut cls_rec_m = ClassData::new(intern(&mut mv, "Lapp/m;"), intern(&mut mv, "app/m"));
        cls_rec_m.role = ClassRole::ModuleRecord;
        mv.classes.push(cls_rec_m);

        // Record 1 (`Lapp/re;`): `export * as sub from './m';`
        let cid_re = ClassId::new(1);
        let mut cls_rec_re = ClassData::new(intern(&mut mv, "Lapp/re;"), intern(&mut mv, "app/re"));
        cls_rec_re.role = ClassRole::ModuleRecord;
        mv.classes.push(cls_rec_re);

        // Record 2 (`Lapp/main;`): `import * as ns from './m'; import { sub } from './re';`
        let cid_main = ClassId::new(2);
        let mut cls_rec_main =
            ClassData::new(intern(&mut mv, "Lapp/main;"), intern(&mut mv, "app/main"));
        cls_rec_main.role = ClassRole::ModuleRecord;
        mv.classes.push(cls_rec_main);

        let (inner_ctor, icb, icp) =
            add_rec_fn(&mut mv, cid_m, "InnerFactoryCls", FuncRole::Normal, 0);
        emit_void(
            &mut mv,
            icb,
            Op::Return {
                value: Some(icp[2]),
            },
        );
        let (inner_ping, ipb, _) =
            add_rec_fn(&mut mv, cid_m, "InnerFactoryCls_ping", FuncRole::Normal, 0);
        emit_void(&mut mv, ipb, Op::Return { value: None });

        let (c_ctor, cb, cp) = add_rec_fn(&mut mv, cid_m, "FactoryHostCls", FuncRole::Normal, 1);
        {
            emit_void(
                &mut mv,
                cb,
                Op::StoreOwnPropName {
                    object: cp[2],
                    name: s_factory,
                    value: cp[3],
                    kind: OwnStoreKind::OwnProp,
                },
            );
            emit_void(&mut mv, cb, Op::Return { value: Some(cp[2]) });
        }
        let (c_run, crb, _) = add_rec_fn(&mut mv, cid_m, "FactoryHostCls_run", FuncRole::Normal, 0);
        emit_void(&mut mv, crb, Op::Return { value: None });

        let (refl_safe_fn, vsb, _) =
            add_rec_fn(&mut mv, cid_m, "reflective_safe_fn", FuncRole::Normal, 0);
        emit_void(&mut mv, vsb, Op::Return { value: None });

        let mk_refl_base_ctor = |m: &mut Module, name: &str| -> (FuncId, InstId) {
            let (ctor_fid, bb, bp) = add_rec_fn(m, cid_m, name, FuncRole::Normal, 1);
            let fn_call = emit_inst(
                m,
                bb,
                Op::Call {
                    callee: bp[3],
                    this: None,
                    args: vec![],
                    kind: CallKind::Dynamic,
                },
            );
            emit_void(m, bb, Op::Return { value: Some(bp[2]) });
            (ctor_fid, fn_call)
        };
        let (base_rc_ctor, base_rc_fn_call) = mk_refl_base_ctor(&mut mv, "BaseReflectConstruct");
        let (base_rcs_ctor, base_rcs_fn_call) =
            mk_refl_base_ctor(&mut mv, "BaseReflectConstructSpread");
        let (clean_base_ctor, clean_base_fn_call) = mk_refl_base_ctor(&mut mv, "CleanControlBase");

        let mk_refl_invoke_fn = |m: &mut Module, name: &str| -> (FuncId, InstId) {
            let (inv_fid, ib, ip) = add_rec_fn(m, cid_m, name, FuncRole::Normal, 1);
            let fn_call = emit_inst(
                m,
                ib,
                Op::Call {
                    callee: ip[3],
                    this: None,
                    args: vec![],
                    kind: CallKind::Dynamic,
                },
            );
            emit_void(m, ib, Op::Return { value: None });
            (inv_fid, fn_call)
        };
        let (inv_ra_fid, inv_ra_fn_call) = mk_refl_invoke_fn(&mut mv, "invoke_reflect_apply");
        let (inv_ras_fid, inv_ras_fn_call) =
            mk_refl_invoke_fn(&mut mv, "invoke_reflect_apply_spread");
        let (inv_ap_fid, inv_ap_fn_call) = mk_refl_invoke_fn(&mut mv, "invoke_proto_apply");
        let (inv_aps_fid, inv_aps_fn_call) =
            mk_refl_invoke_fn(&mut mv, "invoke_proto_apply_spread");
        let (inv_ca_fid, inv_ca_fn_call) = mk_refl_invoke_fn(&mut mv, "invoke_proto_call");
        let (inv_cas_fid, inv_cas_fn_call) = mk_refl_invoke_fn(&mut mv, "invoke_proto_call_spread");
        let (clean_inv_fid, clean_inv_fn_call) = mk_refl_invoke_fn(&mut mv, "clean_control_invoke");

        let (inv_bind_shift_fid, ibsb, ibsp) =
            add_rec_fn(&mut mv, cid_m, "invoke_bind_shifted", FuncRole::Normal, 2);
        let inv_bind_shift_fn_call = {
            let fn_call = emit_inst(
                &mut mv,
                ibsb,
                Op::Call {
                    callee: ibsp[4],
                    this: None,
                    args: vec![],
                    kind: CallKind::Dynamic,
                },
            );
            emit_void(&mut mv, ibsb, Op::Return { value: None });
            fn_call
        };

        let (refl_id_fid, vidb, vidp) =
            add_rec_fn(&mut mv, cid_m, "reflective_id_fn", FuncRole::Normal, 1);
        emit_void(
            &mut mv,
            vidb,
            Op::Return {
                value: Some(vidp[3]),
            },
        );

        let (set_x_fn, sxb, sxp) = add_rec_fn(&mut mv, cid_m, "proto_set_x", FuncRole::Normal, 1);
        mv.func_mut(set_x_fn).expect("setter").kind = FunctionKind::Setter;
        {
            let sink_fn = emit(
                &mut mv,
                sxb,
                Op::TryGetGlobal {
                    name: s_sink,
                    default: None,
                },
            );
            let _ = emit(
                &mut mv,
                sxb,
                Op::Call {
                    callee: sink_fn,
                    this: None,
                    args: vec![sxp[3]],
                    kind: CallKind::Dynamic,
                },
            );
            emit_void(&mut mv, sxb, Op::Return { value: None });
        }

        let (m_main, mb, _) = add_rec_fn(&mut mv, cid_m, "func_main_0", FuncRole::ModuleInit, 0);
        let (
            new_factory_call,
            chained_ping_call,
            new_spread_factory_call,
            new_spread_ping_call,
            refl_construct_call,
            refl_construct_ping_call,
            refl_construct_apply_call,
            refl_construct_apply_ping_call,
            refl_apply_spread_call,
            bind_arg_call,
            bind_spread_call,
            refl_apply_ret_call,
        ) = {
            let setter_obj = alloc_object(&mut mv, mb);
            let set_clos = closure_of(&mut mv, mb, set_x_fn);
            let _ = emit(
                &mut mv,
                mb,
                Op::DefineMethod {
                    object: setter_obj,
                    name: s_x,
                    func: set_clos,
                    length: 1,
                },
            );
            let inner_elems = vec![
                mv.consts.intern(Const::String(s_ping)),
                mv.consts.intern(Const::method_ref(inner_ping)),
                c_one,
            ];
            let inner_arr = mv.consts.push_array(inner_elems);
            let cls_inner = emit(
                &mut mv,
                mb,
                Op::DefineClass(Box::new(DefineClassData {
                    ctor: inner_ctor,
                    heritage: None,
                    members: inner_arr,
                    member_attrs: Vec::new(),
                    count: 0,
                })),
            );
            let c_elems = vec![
                mv.consts.intern(Const::String(s_run)),
                mv.consts.intern(Const::method_ref(c_run)),
                c_one,
            ];
            let c_arr = mv.consts.push_array(c_elems);
            let cls_c = emit(
                &mut mv,
                mb,
                Op::DefineClass(Box::new(DefineClassData {
                    ctor: c_ctor,
                    heritage: None,
                    members: c_arr,
                    member_attrs: Vec::new(),
                    count: 0,
                })),
            );
            let c_inst = emit(
                &mut mv,
                mb,
                Op::Call {
                    callee: cls_c,
                    this: None,
                    args: vec![cls_inner],
                    kind: CallKind::New,
                },
            );
            emit_void(
                &mut mv,
                mb,
                Op::StoreProp {
                    object: setter_obj,
                    name: s_x,
                    value: c_inst,
                },
            );
            let factory_cal = emit(
                &mut mv,
                mb,
                Op::LoadProp {
                    object: c_inst,
                    name: s_factory,
                },
            );
            let prod_inst = emit(
                &mut mv,
                mb,
                Op::Call {
                    callee: factory_cal,
                    this: None,
                    args: vec![],
                    kind: CallKind::New,
                },
            );
            let new_call_iid = inst_of(&mv, prod_inst);
            let ping_cal = emit(
                &mut mv,
                mb,
                Op::LoadProp {
                    object: prod_inst,
                    name: s_ping,
                },
            );
            let ping_call_iid = emit_inst(
                &mut mv,
                mb,
                Op::Call {
                    callee: ping_cal,
                    this: Some(prod_inst),
                    args: vec![],
                    kind: CallKind::Dynamic,
                },
            );

            // `new c.factory(...[arg]).ping()` (`CallKind::NewSpread`).
            let idx0 = const_value(&mut mv, Const::Int32(0));
            let idx1 = const_value(&mut mv, Const::Int32(1));
            let arg_v = const_value(&mut mv, Const::Int32(42));
            let spread_args = alloc_array(&mut mv, mb);
            emit_void(
                &mut mv,
                mb,
                Op::StorePropIdx {
                    object: spread_args,
                    index: idx0,
                    value: arg_v,
                },
            );
            let factory_cal_sp = emit(
                &mut mv,
                mb,
                Op::LoadProp {
                    object: c_inst,
                    name: s_factory,
                },
            );
            let prod_sp = emit(
                &mut mv,
                mb,
                Op::Call {
                    callee: factory_cal_sp,
                    this: None,
                    args: vec![spread_args],
                    kind: CallKind::NewSpread,
                },
            );
            let new_sp_call_iid = inst_of(&mv, prod_sp);
            let ping_sp_cal = emit(
                &mut mv,
                mb,
                Op::LoadProp {
                    object: prod_sp,
                    name: s_ping,
                },
            );
            let new_sp_ping_iid = emit_inst(
                &mut mv,
                mb,
                Op::Call {
                    callee: ping_sp_cal,
                    this: Some(prod_sp),
                    args: vec![],
                    kind: CallKind::Dynamic,
                },
            );

            // `Reflect.construct(c.factory, []).ping()`.
            let refl_glob = emit(
                &mut mv,
                mb,
                Op::TryGetGlobal {
                    name: s_reflect,
                    default: None,
                },
            );
            let refl_ctor_fn = emit(
                &mut mv,
                mb,
                Op::LoadProp {
                    object: refl_glob,
                    name: s_construct,
                },
            );
            let factory_cal_rc = emit(
                &mut mv,
                mb,
                Op::LoadProp {
                    object: c_inst,
                    name: s_factory,
                },
            );
            let empty_rc_args = alloc_array(&mut mv, mb);
            let rc_inst = emit(
                &mut mv,
                mb,
                Op::Call {
                    callee: refl_ctor_fn,
                    this: Some(refl_glob),
                    args: vec![factory_cal_rc, empty_rc_args],
                    kind: CallKind::Dynamic,
                },
            );
            let rc_call_iid = inst_of(&mv, rc_inst);
            let rc_ping_cal = emit(
                &mut mv,
                mb,
                Op::LoadProp {
                    object: rc_inst,
                    name: s_ping,
                },
            );
            let rc_ping_iid = emit_inst(
                &mut mv,
                mb,
                Op::Call {
                    callee: rc_ping_cal,
                    this: Some(rc_inst),
                    args: vec![],
                    kind: CallKind::Dynamic,
                },
            );

            // `Reflect.construct(...[c.factory, []]).ping()` (`CallKind::Apply`).
            let factory_cal_rca = emit(
                &mut mv,
                mb,
                Op::LoadProp {
                    object: c_inst,
                    name: s_factory,
                },
            );
            let empty_rca_inner = alloc_array(&mut mv, mb);
            let rca_spread_arr = alloc_array(&mut mv, mb);
            emit_void(
                &mut mv,
                mb,
                Op::StorePropIdx {
                    object: rca_spread_arr,
                    index: idx0,
                    value: factory_cal_rca,
                },
            );
            emit_void(
                &mut mv,
                mb,
                Op::StorePropIdx {
                    object: rca_spread_arr,
                    index: idx1,
                    value: empty_rca_inner,
                },
            );
            let rca_inst = emit(
                &mut mv,
                mb,
                Op::Call {
                    callee: refl_ctor_fn,
                    this: Some(refl_glob),
                    args: vec![rca_spread_arr],
                    kind: CallKind::Apply,
                },
            );
            let rca_call_iid = inst_of(&mv, rca_inst);
            let rca_ping_cal = emit(
                &mut mv,
                mb,
                Op::LoadProp {
                    object: rca_inst,
                    name: s_ping,
                },
            );
            let rca_ping_iid = emit_inst(
                &mut mv,
                mb,
                Op::Call {
                    callee: rca_ping_cal,
                    this: Some(rca_inst),
                    args: vec![],
                    kind: CallKind::Dynamic,
                },
            );

            let c_run_val = emit(
                &mut mv,
                mb,
                Op::LoadProp {
                    object: c_inst,
                    name: s_run,
                },
            );

            // `Reflect.apply(...[c.run, null, []])`, `invoke.bind(null, c.run)()`,
            // and `invoke.bind(...[c.run])()`.
            let idx2 = const_value(&mut mv, Const::Int32(2));
            let null_v = const_value(&mut mv, Const::Null);
            let refl_apply_fn = emit(
                &mut mv,
                mb,
                Op::LoadProp {
                    object: refl_glob,
                    name: s_apply,
                },
            );
            let ra_empty_args = alloc_array(&mut mv, mb);
            let ra_spread_arr = alloc_array(&mut mv, mb);
            emit_void(
                &mut mv,
                mb,
                Op::StorePropIdx {
                    object: ra_spread_arr,
                    index: idx0,
                    value: c_run_val,
                },
            );
            emit_void(
                &mut mv,
                mb,
                Op::StorePropIdx {
                    object: ra_spread_arr,
                    index: idx1,
                    value: null_v,
                },
            );
            emit_void(
                &mut mv,
                mb,
                Op::StorePropIdx {
                    object: ra_spread_arr,
                    index: idx2,
                    value: ra_empty_args,
                },
            );
            let ra_spread_iid = emit_inst(
                &mut mv,
                mb,
                Op::Call {
                    callee: refl_apply_fn,
                    this: Some(refl_glob),
                    args: vec![ra_spread_arr],
                    kind: CallKind::Apply,
                },
            );

            let invoke_clos = closure_of(&mut mv, mb, inner_ping);
            let bind_fn = emit(
                &mut mv,
                mb,
                Op::LoadProp {
                    object: invoke_clos,
                    name: s_bind,
                },
            );
            let bound_direct = emit(
                &mut mv,
                mb,
                Op::Call {
                    callee: bind_fn,
                    this: Some(invoke_clos),
                    args: vec![null_v, c_run_val],
                    kind: CallKind::Dynamic,
                },
            );
            let bind_direct_call_iid = emit_inst(
                &mut mv,
                mb,
                Op::Call {
                    callee: bound_direct,
                    this: None,
                    args: vec![],
                    kind: CallKind::Dynamic,
                },
            );
            let bind_spread_arr = alloc_array(&mut mv, mb);
            emit_void(
                &mut mv,
                mb,
                Op::StorePropIdx {
                    object: bind_spread_arr,
                    index: idx0,
                    value: c_run_val,
                },
            );
            let bound_spread = emit(
                &mut mv,
                mb,
                Op::Call {
                    callee: bind_fn,
                    this: Some(invoke_clos),
                    args: vec![bind_spread_arr],
                    kind: CallKind::Apply,
                },
            );
            let bind_spread_call_iid = emit_inst(
                &mut mv,
                mb,
                Op::Call {
                    callee: bound_spread,
                    this: None,
                    args: vec![],
                    kind: CallKind::Dynamic,
                },
            );

            // Indirect reflective target + spread parameter reopening (`#97`): seed clean calls
            // (`new BaseK(safeFn)` / `invokeK(safeFn)`) so PTA initially resolves
            // `fn()` inside each callee to `[refl_safe_fn]` with `resolution_complete = true`.
            let safe_clos = closure_of(&mut mv, mb, refl_safe_fn);
            let empty_members = mv.consts.push_array(vec![c_zero]);
            let cls_base_rc = emit(
                &mut mv,
                mb,
                Op::DefineClass(Box::new(DefineClassData {
                    ctor: base_rc_ctor,
                    heritage: None,
                    members: empty_members,
                    member_attrs: Vec::new(),
                    count: 0,
                })),
            );
            let _ = emit(
                &mut mv,
                mb,
                Op::Call {
                    callee: cls_base_rc,
                    this: None,
                    args: vec![safe_clos],
                    kind: CallKind::New,
                },
            );
            let rc_base_args = alloc_array(&mut mv, mb);
            emit_void(
                &mut mv,
                mb,
                Op::StorePropIdx {
                    object: rc_base_args,
                    index: idx0,
                    value: c_run_val,
                },
            );
            let _ = emit(
                &mut mv,
                mb,
                Op::Call {
                    callee: refl_ctor_fn,
                    this: Some(refl_glob),
                    args: vec![cls_base_rc, rc_base_args],
                    kind: CallKind::Dynamic,
                },
            );

            let empty_members2 = mv.consts.push_array(vec![c_zero]);
            let cls_base_rcs = emit(
                &mut mv,
                mb,
                Op::DefineClass(Box::new(DefineClassData {
                    ctor: base_rcs_ctor,
                    heritage: None,
                    members: empty_members2,
                    member_attrs: Vec::new(),
                    count: 0,
                })),
            );
            let _ = emit(
                &mut mv,
                mb,
                Op::Call {
                    callee: cls_base_rcs,
                    this: None,
                    args: vec![safe_clos],
                    kind: CallKind::New,
                },
            );
            let rcs_inner_args = alloc_array(&mut mv, mb);
            emit_void(
                &mut mv,
                mb,
                Op::StorePropIdx {
                    object: rcs_inner_args,
                    index: idx0,
                    value: c_run_val,
                },
            );
            let rcs_outer_args = alloc_array(&mut mv, mb);
            emit_void(
                &mut mv,
                mb,
                Op::StorePropIdx {
                    object: rcs_outer_args,
                    index: idx0,
                    value: cls_base_rcs,
                },
            );
            emit_void(
                &mut mv,
                mb,
                Op::StorePropIdx {
                    object: rcs_outer_args,
                    index: idx1,
                    value: rcs_inner_args,
                },
            );
            let _ = emit(
                &mut mv,
                mb,
                Op::Call {
                    callee: refl_ctor_fn,
                    this: Some(refl_glob),
                    args: vec![rcs_outer_args],
                    kind: CallKind::Apply,
                },
            );

            // `Reflect.apply(invoke, null, [c.run])` and `Reflect.apply(...[invoke, null, [c.run]])`.
            let inv_ra_clos = closure_of(&mut mv, mb, inv_ra_fid);
            let _ = emit(
                &mut mv,
                mb,
                Op::Call {
                    callee: inv_ra_clos,
                    this: None,
                    args: vec![safe_clos],
                    kind: CallKind::Direct,
                },
            );
            let ra_tainted_args = alloc_array(&mut mv, mb);
            emit_void(
                &mut mv,
                mb,
                Op::StorePropIdx {
                    object: ra_tainted_args,
                    index: idx0,
                    value: c_run_val,
                },
            );
            let _ = emit(
                &mut mv,
                mb,
                Op::Call {
                    callee: refl_apply_fn,
                    this: Some(refl_glob),
                    args: vec![inv_ra_clos, null_v, ra_tainted_args],
                    kind: CallKind::Dynamic,
                },
            );

            let inv_ras_clos = closure_of(&mut mv, mb, inv_ras_fid);
            let _ = emit(
                &mut mv,
                mb,
                Op::Call {
                    callee: inv_ras_clos,
                    this: None,
                    args: vec![safe_clos],
                    kind: CallKind::Direct,
                },
            );
            let ras_inner_args = alloc_array(&mut mv, mb);
            emit_void(
                &mut mv,
                mb,
                Op::StorePropIdx {
                    object: ras_inner_args,
                    index: idx0,
                    value: c_run_val,
                },
            );
            let ras_outer_args = alloc_array(&mut mv, mb);
            emit_void(
                &mut mv,
                mb,
                Op::StorePropIdx {
                    object: ras_outer_args,
                    index: idx0,
                    value: inv_ras_clos,
                },
            );
            emit_void(
                &mut mv,
                mb,
                Op::StorePropIdx {
                    object: ras_outer_args,
                    index: idx1,
                    value: null_v,
                },
            );
            emit_void(
                &mut mv,
                mb,
                Op::StorePropIdx {
                    object: ras_outer_args,
                    index: idx2,
                    value: ras_inner_args,
                },
            );
            let _ = emit(
                &mut mv,
                mb,
                Op::Call {
                    callee: refl_apply_fn,
                    this: Some(refl_glob),
                    args: vec![ras_outer_args],
                    kind: CallKind::Apply,
                },
            );

            // `invoke.apply(null, [c.run])` and `invoke.apply(...[null, [c.run]])`.
            let inv_ap_clos = closure_of(&mut mv, mb, inv_ap_fid);
            let _ = emit(
                &mut mv,
                mb,
                Op::Call {
                    callee: inv_ap_clos,
                    this: None,
                    args: vec![safe_clos],
                    kind: CallKind::Direct,
                },
            );
            let inv_ap_method = emit(
                &mut mv,
                mb,
                Op::LoadProp {
                    object: inv_ap_clos,
                    name: s_apply,
                },
            );
            let ap_args_arr = alloc_array(&mut mv, mb);
            emit_void(
                &mut mv,
                mb,
                Op::StorePropIdx {
                    object: ap_args_arr,
                    index: idx0,
                    value: c_run_val,
                },
            );
            let _ = emit(
                &mut mv,
                mb,
                Op::Call {
                    callee: inv_ap_method,
                    this: Some(inv_ap_clos),
                    args: vec![null_v, ap_args_arr],
                    kind: CallKind::Dynamic,
                },
            );

            let inv_aps_clos = closure_of(&mut mv, mb, inv_aps_fid);
            let _ = emit(
                &mut mv,
                mb,
                Op::Call {
                    callee: inv_aps_clos,
                    this: None,
                    args: vec![safe_clos],
                    kind: CallKind::Direct,
                },
            );
            let inv_aps_method = emit(
                &mut mv,
                mb,
                Op::LoadProp {
                    object: inv_aps_clos,
                    name: s_apply,
                },
            );
            let aps_inner_arr = alloc_array(&mut mv, mb);
            emit_void(
                &mut mv,
                mb,
                Op::StorePropIdx {
                    object: aps_inner_arr,
                    index: idx0,
                    value: c_run_val,
                },
            );
            let aps_outer_arr = alloc_array(&mut mv, mb);
            emit_void(
                &mut mv,
                mb,
                Op::StorePropIdx {
                    object: aps_outer_arr,
                    index: idx0,
                    value: null_v,
                },
            );
            emit_void(
                &mut mv,
                mb,
                Op::StorePropIdx {
                    object: aps_outer_arr,
                    index: idx1,
                    value: aps_inner_arr,
                },
            );
            let _ = emit(
                &mut mv,
                mb,
                Op::Call {
                    callee: inv_aps_method,
                    this: Some(inv_aps_clos),
                    args: vec![aps_outer_arr],
                    kind: CallKind::Apply,
                },
            );

            // `invoke.call(null, c.run)` and `invoke.call(...[null, c.run])`.
            let inv_ca_clos = closure_of(&mut mv, mb, inv_ca_fid);
            let _ = emit(
                &mut mv,
                mb,
                Op::Call {
                    callee: inv_ca_clos,
                    this: None,
                    args: vec![safe_clos],
                    kind: CallKind::Direct,
                },
            );
            let inv_ca_method = emit(
                &mut mv,
                mb,
                Op::LoadProp {
                    object: inv_ca_clos,
                    name: s_call,
                },
            );
            let _ = emit(
                &mut mv,
                mb,
                Op::Call {
                    callee: inv_ca_method,
                    this: Some(inv_ca_clos),
                    args: vec![null_v, c_run_val],
                    kind: CallKind::Dynamic,
                },
            );

            let inv_cas_clos = closure_of(&mut mv, mb, inv_cas_fid);
            let _ = emit(
                &mut mv,
                mb,
                Op::Call {
                    callee: inv_cas_clos,
                    this: None,
                    args: vec![safe_clos],
                    kind: CallKind::Direct,
                },
            );
            let inv_cas_method = emit(
                &mut mv,
                mb,
                Op::LoadProp {
                    object: inv_cas_clos,
                    name: s_call,
                },
            );
            let cas_spread_arr = alloc_array(&mut mv, mb);
            emit_void(
                &mut mv,
                mb,
                Op::StorePropIdx {
                    object: cas_spread_arr,
                    index: idx0,
                    value: null_v,
                },
            );
            emit_void(
                &mut mv,
                mb,
                Op::StorePropIdx {
                    object: cas_spread_arr,
                    index: idx1,
                    value: c_run_val,
                },
            );
            let _ = emit(
                &mut mv,
                mb,
                Op::Call {
                    callee: inv_cas_method,
                    this: Some(inv_cas_clos),
                    args: vec![cas_spread_arr],
                    kind: CallKind::Apply,
                },
            );

            // Bound-carrier shifted positional arg:
            // `const b = invokeBind2.bind(null, safe); b(c.run);`
            let inv_bs_clos = closure_of(&mut mv, mb, inv_bind_shift_fid);
            let _ = emit(
                &mut mv,
                mb,
                Op::Call {
                    callee: inv_bs_clos,
                    this: None,
                    args: vec![safe_clos, safe_clos],
                    kind: CallKind::Direct,
                },
            );
            let inv_bs_bind = emit(
                &mut mv,
                mb,
                Op::LoadProp {
                    object: inv_bs_clos,
                    name: s_bind,
                },
            );
            let bound_shifted = emit(
                &mut mv,
                mb,
                Op::Call {
                    callee: inv_bs_bind,
                    this: Some(inv_bs_clos),
                    args: vec![null_v, safe_clos],
                    kind: CallKind::Dynamic,
                },
            );
            let _ = emit(
                &mut mv,
                mb,
                Op::Call {
                    callee: bound_shifted,
                    this: None,
                    args: vec![c_run_val],
                    kind: CallKind::Dynamic,
                },
            );

            // Indirect return passthrough: `const retFn = Reflect.apply(idFn, null, [c.run]); retFn();`
            let id_clos = closure_of(&mut mv, mb, refl_id_fid);
            let _ = emit(
                &mut mv,
                mb,
                Op::Call {
                    callee: id_clos,
                    this: None,
                    args: vec![safe_clos],
                    kind: CallKind::Direct,
                },
            );
            let id_ra_args = alloc_array(&mut mv, mb);
            emit_void(
                &mut mv,
                mb,
                Op::StorePropIdx {
                    object: id_ra_args,
                    index: idx0,
                    value: c_run_val,
                },
            );
            let ra_ret_fn = emit(
                &mut mv,
                mb,
                Op::Call {
                    callee: refl_apply_fn,
                    this: Some(refl_glob),
                    args: vec![id_clos, null_v, id_ra_args],
                    kind: CallKind::Dynamic,
                },
            );
            let ra_ret_call_iid = emit_inst(
                &mut mv,
                mb,
                Op::Call {
                    callee: ra_ret_fn,
                    this: None,
                    args: vec![],
                    kind: CallKind::Dynamic,
                },
            );

            // Positive controls: `new CleanBase(safe)` and `cleanInvoke(safe)` with no
            // reflective/spread tainted flow must remain `resolution_complete = true` and closed.
            let empty_clean_members = mv.consts.push_array(vec![c_zero]);
            let cls_clean_base = emit(
                &mut mv,
                mb,
                Op::DefineClass(Box::new(DefineClassData {
                    ctor: clean_base_ctor,
                    heritage: None,
                    members: empty_clean_members,
                    member_attrs: Vec::new(),
                    count: 0,
                })),
            );
            let _ = emit(
                &mut mv,
                mb,
                Op::Call {
                    callee: cls_clean_base,
                    this: None,
                    args: vec![safe_clos],
                    kind: CallKind::New,
                },
            );
            let clean_inv_clos = closure_of(&mut mv, mb, clean_inv_fid);
            let _ = emit(
                &mut mv,
                mb,
                Op::Call {
                    callee: clean_inv_clos,
                    this: None,
                    args: vec![safe_clos],
                    kind: CallKind::Direct,
                },
            );

            emit_void(
                &mut mv,
                mb,
                Op::StoreModuleVar {
                    index: 0,
                    value: c_run_val,
                },
            );
            emit_void(&mut mv, mb, Op::Return { value: None });
            (
                new_call_iid,
                ping_call_iid,
                new_sp_call_iid,
                new_sp_ping_iid,
                rc_call_iid,
                rc_ping_iid,
                rca_call_iid,
                rca_ping_iid,
                ra_spread_iid,
                bind_direct_call_iid,
                bind_spread_call_iid,
                ra_ret_call_iid,
            )
        };

        let (re_main, reb, _) = add_rec_fn(&mut mv, cid_re, "func_main_0", FuncRole::ModuleInit, 0);
        emit_void(&mut mv, reb, Op::Return { value: None });

        let (lex_box_reader, lrb, _) =
            add_rec_fn(&mut mv, cid_main, "read_lex_ns_box", FuncRole::Normal, 0);
        let lex_box_run_call = {
            let loaded_box = emit(
                &mut mv,
                lrb,
                Op::GetLexVar {
                    env: EnvBase::Current,
                    level: 0,
                    slot: 0,
                    kind: LexEnvKind::Plain,
                },
            );
            let sub_from_lex = emit(
                &mut mv,
                lrb,
                Op::LoadProp {
                    object: loaded_box,
                    name: s_sub,
                },
            );
            let run_from_lex = emit(
                &mut mv,
                lrb,
                Op::LoadProp {
                    object: sub_from_lex,
                    name: s_run,
                },
            );
            let call_iid = emit_inst(
                &mut mv,
                lrb,
                Op::Call {
                    callee: run_from_lex,
                    this: Some(sub_from_lex),
                    args: vec![],
                    kind: CallKind::Dynamic,
                },
            );
            emit_void(&mut mv, lrb, Op::Return { value: None });
            call_iid
        };

        let (safe_main_fn, smfb, _) =
            add_rec_fn(&mut mv, cid_main, "main_safe_run", FuncRole::Normal, 0);
        emit_void(&mut mv, smfb, Op::Return { value: None });

        let (entry_main, emb, emp) =
            add_rec_fn(&mut mv, cid_main, "func_main_0", FuncRole::ModuleInit, 1);
        let (
            ns_dyn_call,
            ns_named_dyn_call,
            sub_run_call,
            rest_run_call,
            assign_run_call,
            assign_apply_run_call,
            assign_orig_dst_run_call,
            clean_dst_run_call,
            mod_box_run_call,
        ) = {
            let dyn_key = emp[3];
            let ns_m = emit(&mut mv, emb, Op::GetModuleNamespace { index: 0 });
            let ns_dyn_fn = emit(
                &mut mv,
                emb,
                Op::LoadPropDyn {
                    object: ns_m,
                    key: dyn_key,
                },
            );
            let dyn_call_iid = emit_inst(
                &mut mv,
                emb,
                Op::Call {
                    callee: ns_dyn_fn,
                    this: None,
                    args: vec![],
                    kind: CallKind::Dynamic,
                },
            );
            let run_key_cid = mv.consts.intern(Const::String(s_run));
            let run_key_v = emit(&mut mv, emb, Op::LoadConst(run_key_cid));
            let ns_named_fn = emit(
                &mut mv,
                emb,
                Op::LoadPropDyn {
                    object: ns_m,
                    key: run_key_v,
                },
            );
            let named_dyn_call_iid = emit_inst(
                &mut mv,
                emb,
                Op::Call {
                    callee: ns_named_fn,
                    this: None,
                    args: vec![],
                    kind: CallKind::Dynamic,
                },
            );

            // `const { unrelated, ...rest } = ns; rest.run();`
            let unrel_cid = mv.consts.intern(Const::String(s_unrelated));
            let unrel_v = emit(&mut mv, emb, Op::LoadConst(unrel_cid));
            let rest_obj = emit(
                &mut mv,
                emb,
                Op::CreateObjectWithExcludedKeys {
                    obj: ns_m,
                    keys: vec![unrel_v],
                },
            );
            let rest_run_fn = emit(
                &mut mv,
                emb,
                Op::LoadProp {
                    object: rest_obj,
                    name: s_run,
                },
            );
            let rest_call_iid = emit_inst(
                &mut mv,
                emb,
                Op::Call {
                    callee: rest_run_fn,
                    this: Some(rest_obj),
                    args: vec![],
                    kind: CallKind::Dynamic,
                },
            );

            // `Object.assign({}, ns).run();` and `Object.assign(...[{}, ns]).run();`
            let obj_glob = emit(
                &mut mv,
                emb,
                Op::TryGetGlobal {
                    name: s_object,
                    default: None,
                },
            );
            let obj_assign = emit(
                &mut mv,
                emb,
                Op::LoadProp {
                    object: obj_glob,
                    name: s_assign,
                },
            );
            let dst_empty = alloc_object(&mut mv, emb);
            let assigned = emit(
                &mut mv,
                emb,
                Op::Call {
                    callee: obj_assign,
                    this: Some(obj_glob),
                    args: vec![dst_empty, ns_m],
                    kind: CallKind::Dynamic,
                },
            );
            let assigned_run_fn = emit(
                &mut mv,
                emb,
                Op::LoadProp {
                    object: assigned,
                    name: s_run,
                },
            );
            let assign_call_iid = emit_inst(
                &mut mv,
                emb,
                Op::Call {
                    callee: assigned_run_fn,
                    this: Some(assigned),
                    args: vec![],
                    kind: CallKind::Dynamic,
                },
            );

            let dst_empty2 = alloc_object(&mut mv, emb);
            let assign_pair = alloc_array(&mut mv, emb);
            let e_idx0 = const_value(&mut mv, Const::Int32(0));
            let e_idx1 = const_value(&mut mv, Const::Int32(1));
            emit_void(
                &mut mv,
                emb,
                Op::StorePropIdx {
                    object: assign_pair,
                    index: e_idx0,
                    value: dst_empty2,
                },
            );
            emit_void(
                &mut mv,
                emb,
                Op::StorePropIdx {
                    object: assign_pair,
                    index: e_idx1,
                    value: ns_m,
                },
            );
            let assigned_sp = emit(
                &mut mv,
                emb,
                Op::Call {
                    callee: obj_assign,
                    this: Some(obj_glob),
                    args: vec![assign_pair],
                    kind: CallKind::Apply,
                },
            );
            let assigned_sp_run_fn = emit(
                &mut mv,
                emb,
                Op::LoadProp {
                    object: assigned_sp,
                    name: s_run,
                },
            );
            let assign_sp_call_iid = emit_inst(
                &mut mv,
                emb,
                Op::Call {
                    callee: assigned_sp_run_fn,
                    this: Some(assigned_sp),
                    args: vec![],
                    kind: CallKind::Dynamic,
                },
            );

            // `const dst = { run: safe }; Object.assign(...[dst, ns]); dst.run();`
            // (discarding `Object.assign`'s return value and invoking `dst.run()` on original `dst`).
            let safe_main_clos = closure_of(&mut mv, emb, safe_main_fn);
            let orig_dst = alloc_object(&mut mv, emb);
            emit_void(
                &mut mv,
                emb,
                Op::StoreProp {
                    object: orig_dst,
                    name: s_run,
                    value: safe_main_clos,
                },
            );
            let orig_assign_pair = alloc_array(&mut mv, emb);
            emit_void(
                &mut mv,
                emb,
                Op::StorePropIdx {
                    object: orig_assign_pair,
                    index: e_idx0,
                    value: orig_dst,
                },
            );
            emit_void(
                &mut mv,
                emb,
                Op::StorePropIdx {
                    object: orig_assign_pair,
                    index: e_idx1,
                    value: ns_m,
                },
            );
            let _ = emit(
                &mut mv,
                emb,
                Op::Call {
                    callee: obj_assign,
                    this: Some(obj_glob),
                    args: vec![orig_assign_pair],
                    kind: CallKind::Apply,
                },
            );
            let orig_dst_run_fn = emit(
                &mut mv,
                emb,
                Op::LoadProp {
                    object: orig_dst,
                    name: s_run,
                },
            );
            let assign_orig_dst_call_iid = emit_inst(
                &mut mv,
                emb,
                Op::Call {
                    callee: orig_dst_run_fn,
                    this: Some(orig_dst),
                    args: vec![],
                    kind: CallKind::Dynamic,
                },
            );

            // Positive control: `const cleanDst = { run: safe }; cleanDst.run();`
            let clean_dst = alloc_object(&mut mv, emb);
            emit_void(
                &mut mv,
                emb,
                Op::StoreProp {
                    object: clean_dst,
                    name: s_run,
                    value: safe_main_clos,
                },
            );
            let clean_dst_run_fn = emit(
                &mut mv,
                emb,
                Op::LoadProp {
                    object: clean_dst,
                    name: s_run,
                },
            );
            let clean_dst_call_iid = emit_inst(
                &mut mv,
                emb,
                Op::Call {
                    callee: clean_dst_run_fn,
                    this: Some(clean_dst),
                    args: vec![],
                    kind: CallKind::Dynamic,
                },
            );

            // Lexical + module `ns_containers` round-trip: `let box = { sub: ns }; ... box.sub.run()`.
            let _ = emit(
                &mut mv,
                emb,
                Op::NewLexEnv {
                    parent: EnvBase::Current,
                    num_vars: 1,
                    kind: LexEnvKind::Plain,
                },
            );
            let ns_box = alloc_object(&mut mv, emb);
            emit_void(
                &mut mv,
                emb,
                Op::StoreProp {
                    object: ns_box,
                    name: s_sub,
                    value: ns_m,
                },
            );
            emit_void(
                &mut mv,
                emb,
                Op::PutLexVar {
                    env: EnvBase::Current,
                    level: 0,
                    slot: 0,
                    value: ns_box,
                    kind: LexEnvKind::Plain,
                },
            );
            let reader_clos = closure_of(&mut mv, emb, lex_box_reader);
            let _ = emit(
                &mut mv,
                emb,
                Op::Call {
                    callee: reader_clos,
                    this: None,
                    args: vec![],
                    kind: CallKind::Direct,
                },
            );
            emit_void(
                &mut mv,
                emb,
                Op::StoreModuleVar {
                    index: 0,
                    value: ns_box,
                },
            );
            let mod_loaded_box = emit(
                &mut mv,
                emb,
                Op::LoadModuleVar {
                    index: 0,
                    kind: ModuleVarKind::Local,
                },
            );
            let mod_box_sub = emit(
                &mut mv,
                emb,
                Op::LoadProp {
                    object: mod_loaded_box,
                    name: s_sub,
                },
            );
            let mod_box_run_fn = emit(
                &mut mv,
                emb,
                Op::LoadProp {
                    object: mod_box_sub,
                    name: s_run,
                },
            );
            let mod_box_call_iid = emit_inst(
                &mut mv,
                emb,
                Op::Call {
                    callee: mod_box_run_fn,
                    this: Some(mod_box_sub),
                    args: vec![],
                    kind: CallKind::Dynamic,
                },
            );

            let sub_ns = emit(
                &mut mv,
                emb,
                Op::LoadModuleVar {
                    index: 0,
                    kind: ModuleVarKind::External,
                },
            );
            let sub_run_fn = emit(
                &mut mv,
                emb,
                Op::LoadProp {
                    object: sub_ns,
                    name: s_run,
                },
            );
            let sub_call_iid = emit_inst(
                &mut mv,
                emb,
                Op::Call {
                    callee: sub_run_fn,
                    this: Some(sub_ns),
                    args: vec![],
                    kind: CallKind::Dynamic,
                },
            );
            emit_void(&mut mv, emb, Op::Return { value: None });
            (
                dyn_call_iid,
                named_dyn_call_iid,
                sub_call_iid,
                rest_call_iid,
                assign_call_iid,
                assign_sp_call_iid,
                assign_orig_dst_call_iid,
                clean_dst_call_iid,
                mod_box_call_iid,
            )
        };

        let _ = mv.add_module_record(ModuleRecord {
            name: mv.classes[cid_m.index()].name,
            owner_class: Some(cid_m),
            entry_func: Some(m_main),
            kind: ModuleRecordKind::Esm(EsModule {
                imports: Vec::new(),
                exports: vec![ExportDecl::Local {
                    local_name: s_run,
                    export_name: s_run,
                }],
                module_requests: Vec::new(),
            }),
        });
        let _ = mv.add_module_record(ModuleRecord {
            name: mv.classes[cid_re.index()].name,
            owner_class: Some(cid_re),
            entry_func: Some(re_main),
            kind: ModuleRecordKind::Esm(EsModule {
                imports: Vec::new(),
                exports: vec![ExportDecl::Indirect {
                    export_name: s_sub,
                    import_name: s_star,
                    module_request: req_m,
                }],
                module_requests: vec![ModuleRequest {
                    specifier: req_m,
                    lazy: false,
                }],
            }),
        });
        let _ = mv.add_module_record(ModuleRecord {
            name: mv.classes[cid_main.index()].name,
            owner_class: Some(cid_main),
            entry_func: Some(entry_main),
            kind: ModuleRecordKind::Esm(EsModule {
                imports: vec![ImportDecl::Regular {
                    local_name: s_sub,
                    import_name: s_sub,
                    module_request: req_re,
                }],
                exports: Vec::new(),
                module_requests: vec![
                    ModuleRequest {
                        specifier: req_m,
                        lazy: false,
                    },
                    ModuleRequest {
                        specifier: req_re,
                        lazy: false,
                    },
                ],
            }),
        });

        let rep = verify_module(&mv);
        assert!(rep.is_ok(), "{rep:?}");
        let links = ModuleLinkTable::build(&mv);
        let cg = CallGraph::build_with_links(&mv, &links);
        let erek_analysis::dataflow::pta::PtaParts {
            graph: pta_cg,
            tables,
            stats,
        } = analyze(&mv, &cg, &PtaConfig::default()).into_parts();
        assert!(!stats.capped);
        let expected_reopened = [
            ("new c.factory()", new_factory_call),
            ("new c.factory().ping()", chained_ping_call),
            ("new c.factory(...[arg])", new_spread_factory_call),
            ("new c.factory(...[arg]).ping()", new_spread_ping_call),
            ("Reflect.construct(c.factory, [])", refl_construct_call),
            (
                "Reflect.construct(c.factory, []).ping()",
                refl_construct_ping_call,
            ),
            (
                "Reflect.construct(...[c.factory, []])",
                refl_construct_apply_call,
            ),
            (
                "Reflect.construct(...[c.factory, []]).ping()",
                refl_construct_apply_ping_call,
            ),
            (
                "Reflect.apply(...[c.run, null, []])",
                refl_apply_spread_call,
            ),
            ("invoke.bind(null, c.run)()", bind_arg_call),
            ("invoke.bind(...[c.run])()", bind_spread_call),
            ("ns[dynKey]()", ns_dyn_call),
            ("ns['run']()", ns_named_dyn_call),
            ("sub.run()", sub_run_call),
            (
                "const { unrelated, ...rest } = ns; rest.run()",
                rest_run_call,
            ),
            ("Object.assign({}, ns).run()", assign_run_call),
            ("Object.assign(...[{}, ns]).run()", assign_apply_run_call),
            (
                "const dst = { run: safe }; Object.assign(...[dst, ns]); dst.run()",
                assign_orig_dst_run_call,
            ),
            (
                "Reflect.construct(Base, [c.run]) -> Base fn()",
                base_rc_fn_call,
            ),
            (
                "Reflect.construct(...[Base, [c.run]]) -> Base fn()",
                base_rcs_fn_call,
            ),
            (
                "Reflect.apply(invoke, null, [c.run]) -> invoke fn()",
                inv_ra_fn_call,
            ),
            (
                "Reflect.apply(...[invoke, null, [c.run]]) -> invoke fn()",
                inv_ras_fn_call,
            ),
            ("invoke.apply(null, [c.run]) -> invoke fn()", inv_ap_fn_call),
            (
                "invoke.apply(...[null, [c.run]]) -> invoke fn()",
                inv_aps_fn_call,
            ),
            ("invoke.call(null, c.run) -> invoke fn()", inv_ca_fn_call),
            (
                "invoke.call(...[null, c.run]) -> invoke fn()",
                inv_cas_fn_call,
            ),
            (
                "invokeBind2.bind(null, safe)(c.run) -> invokeBind2 fn()",
                inv_bind_shift_fn_call,
            ),
            ("Reflect.apply(idFn, null, [c.run])()", refl_apply_ret_call),
            ("lex box.sub.run()", lex_box_run_call),
            ("mod box.sub.run()", mod_box_run_call),
        ];
        for (label, call_iid) in expected_reopened {
            assert!(
                pta_cg
                    .edge_at(call_iid)
                    .is_some_and(|e| !e.resolution_complete),
                "PTA CallGraph must reopen {label}"
            );
        }
        let embedded_closed = tables
            .closed_dispatch()
            .expect("whole-module PTA closed dispatch")
            .clone();
        let pta_oracle = Rung2AliasOracle::new(&mv, tables, stats);
        let no_alias_closed =
            ClosedDispatchIndex::build_default(&mv, &links, &cg, &NoAliasOracle, None);
        let rung2_closed = ClosedDispatchIndex::build_default(&mv, &links, &cg, &pta_oracle, None);
        for (label, call_iid) in [
            ("new CleanBase(safe) -> fn()", clean_base_fn_call),
            ("cleanInvoke(safe) -> fn()", clean_inv_fn_call),
            ("cleanDst.run()", clean_dst_run_call),
        ] {
            assert!(
                pta_cg
                    .edge_at(call_iid)
                    .is_some_and(|e| e.resolution_complete),
                "PTA CallGraph positive control {label} must stay complete"
            );
            assert!(
                no_alias_closed.is_call_closed(call_iid),
                "NoAliasOracle positive control {label} must stay closed"
            );
            assert!(
                rung2_closed.is_call_closed(call_iid),
                "Rung2AliasOracle positive control {label} must stay closed"
            );
            assert!(
                embedded_closed.is_call_closed(call_iid),
                "PTA::closed_dispatch positive control {label} must stay closed"
            );
        }
        for (mode, closed) in [
            ("NoAliasOracle", no_alias_closed),
            ("Rung2AliasOracle", rung2_closed),
            ("PTA::closed_dispatch", (*embedded_closed).clone()),
        ] {
            for (label, call_iid) in expected_reopened {
                assert!(
                    !closed.is_call_closed(call_iid),
                    "{mode}: {label} must not stay closed"
                );
            }
        }
    }
}
