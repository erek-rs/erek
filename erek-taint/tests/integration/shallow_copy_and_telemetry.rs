//! Shallow-copy (`Object.assign`, `CopyDataProps`, `CreateObjectWithExcludedKeys`,
//! `ArraySpread`) vs element-store separation and platform telemetry writer
//! (`@ext.telemetry.write`) escape regression suite (`#98`).

use erek_ir::consts::Const;
use erek_ir::module::{ClassData, EsModule, FunctionKind, ImportDecl, Modifiers, ModuleRequest};
use erek_ir::{
    BlockId, CallKind, ClassId, DefineClassData, FuncId, InstId, LexEnvKind, LitMethodKind,
    MemberAttrs, Module, ModuleVarKind, Op, Sym, ValueId,
};
use erek_taint::{PreparedModule, SinkSpec, SourceSpec, TaintConfig, run_taint_prepared};

use crate::common::{
    add_block, add_param, alloc_array, alloc_object, emit, emit_void, intern, link, load_string,
    push_const, try_get_global,
};

fn add_static_fn(
    m: &mut Module,
    cid: ClassId,
    name: &str,
    kind: FunctionKind,
    formals: usize,
) -> (FuncId, BlockId, ValueId, Vec<ValueId>) {
    let sym = m.sym.intern(name);
    let fid = FuncId::new(m.functions.len() as u32);
    let mut fd = erek_ir::function::FunctionData::new(cid, sym, kind);
    fd.modifiers = Modifiers::STATIC;
    m.functions.push(fd);
    m.classes[cid.index()].methods.push(fid);
    let b = add_block(m, fid);
    let _func_slot = add_param(m, fid, 0);
    let _new_target = add_param(m, fid, 1);
    let this_v = add_param(m, fid, 2);
    let mut args = Vec::with_capacity(formals);
    for i in 0..formals {
        args.push(add_param(m, fid, (3 + i) as u16));
    }
    (fid, b, this_v, args)
}

fn emit_inst(m: &mut Module, b: BlockId, op: Op) -> InstId {
    let v = emit(m, b, op);
    match m.value(v).unwrap().def {
        erek_ir::ValueDef::Inst(iid) => iid,
        _ => unreachable!(),
    }
}

fn load_method_const(m: &mut Module, b: BlockId, body: FuncId) -> ValueId {
    let cid = push_const(
        m,
        Const::MethodRef {
            func: body,
            kind: LitMethodKind::Method,
        },
    );
    let val = ValueId::new(m.values.len() as u32);
    m.values.push(erek_ir::function::Value {
        def: erek_ir::ValueDef::Const(cid),
        ty: erek_ir::ty::Ty::Any,
    });
    let owner = m
        .functions
        .iter()
        .position(|fd| fd.blocks.contains(&b))
        .map(|i| FuncId::new(i as u32))
        .unwrap();
    m.func_mut(owner).unwrap().frame_init_consts.push(val);
    val
}

fn emit_object_assign(m: &mut Module, b: BlockId, args: Vec<ValueId>) -> ValueId {
    let obj_ctor = try_get_global(m, b, "Object");
    let assign_sym = intern(m, "assign");
    let assign_fn = emit(
        m,
        b,
        Op::LoadProp {
            object: obj_ctor,
            name: assign_sym,
        },
    );
    emit(
        m,
        b,
        Op::Call {
            callee: assign_fn,
            this: Some(obj_ctor),
            args,
            kind: CallKind::Dynamic,
        },
    )
}

fn mk_two_esm_records(m: &mut Module, import_telemetry_in_a: bool) -> (ClassId, ClassId) {
    let req_perf_kit = m.sym.intern("@ext:telemetryKit");
    let req_tracer = m.sym.intern("@ext:trace");
    let tel_sym = m.sym.intern("telemetry");
    let trace_sym = m.sym.intern("traceMeter");
    let tracer_sym = m.sym.intern("tracer");
    let default_sym = m.sym.intern("default");
    let d_a = m.sym.intern("LrecA;");
    let mut cls_a = ClassData::new(d_a, d_a);
    cls_a.role = erek_ir::ClassRole::ModuleRecord;
    m.classes.push(cls_a);
    m.add_module_record(erek_ir::ModuleRecord {
        name: d_a,
        owner_class: Some(ClassId::new(0)),
        entry_func: None,
        kind: erek_ir::ModuleRecordKind::Esm(if import_telemetry_in_a {
            EsModule {
                imports: vec![
                    ImportDecl::Regular {
                        local_name: tel_sym,
                        import_name: tel_sym,
                        module_request: req_perf_kit,
                    },
                    ImportDecl::Regular {
                        local_name: trace_sym,
                        import_name: trace_sym,
                        module_request: req_perf_kit,
                    },
                    ImportDecl::Regular {
                        local_name: tracer_sym,
                        import_name: default_sym,
                        module_request: req_tracer,
                    },
                ],
                exports: vec![],
                module_requests: vec![
                    ModuleRequest {
                        specifier: req_perf_kit,
                        lazy: false,
                    },
                    ModuleRequest {
                        specifier: req_tracer,
                        lazy: false,
                    },
                ],
            }
        } else {
            EsModule {
                imports: vec![],
                exports: vec![],
                module_requests: vec![],
            }
        }),
    });

    let d_b = m.sym.intern("LrecB;");
    let mut cls_b = ClassData::new(d_b, d_b);
    cls_b.role = erek_ir::ClassRole::ModuleRecord;
    m.classes.push(cls_b);
    m.add_module_record(erek_ir::ModuleRecord {
        name: d_b,
        owner_class: Some(ClassId::new(1)),
        entry_func: None,
        kind: erek_ir::ModuleRecordKind::Esm(EsModule {
            imports: vec![],
            exports: vec![],
            module_requests: vec![],
        }),
    });
    (ClassId::new(0), ClassId::new(1))
}

fn store_prop(m: &mut Module, b: BlockId, object: ValueId, name: Sym, value: ValueId) {
    emit_void(
        m,
        b,
        Op::StoreProp {
            object,
            name,
            value,
        },
    );
}

#[test]
fn plain_shallow_copy_into_telemetry_hits_sink_without_leaking_to_unknown_dyn_or_losing_closure_env()
 {
    let run_telemetry_case = |with_closure_taint: bool| {
        let mut m = Module::new();
        let (cid_a, cid_b) = mk_two_esm_records(&mut m, true);
        let entry_sym = intern(&mut m, "entryPayload");
        let params_sym = intern(&mut m, "params");
        let cap_sym = intern(&mut m, "capSecret");
        let write_sym = intern(&mut m, "write");
        let start_trace_sym = intern(&mut m, "startTrace");

        // Async callback `(err) => capturedObj` passed as `args[1]` of `@ext.telemetry.write`:
        // private `[[Environment]]` capture alone does not host-escape lexical slots, whereas
        // returning `captured` from the host-invoked callback escapes `cap_obj` -> `cap_inner`.
        let (cb_fid, b_cb, _, _) =
            add_static_fn(&mut m, cid_a, "onWriteErr", FunctionKind::Function, 1);
        {
            let captured = emit(
                &mut m,
                b_cb,
                Op::GetLexVar {
                    env: erek_ir::EnvBase::Current,
                    level: 0,
                    slot: 0,
                    kind: LexEnvKind::Plain,
                },
            );
            emit_void(
                &mut m,
                b_cb,
                Op::Return {
                    value: Some(captured),
                },
            );
        }

        let (probe_b_fid, b_main_b, _, _) =
            add_static_fn(&mut m, cid_b, "probeUnknowns", FunctionKind::Function, 0);
        let (unk_dyn_sink_iid, cap_unk_sink_iid) = {
            let get_unk = try_get_global(&mut m, b_main_b, "getUnknown");
            let unk_arr = emit(
                &mut m,
                b_main_b,
                Op::Call {
                    callee: get_unk,
                    this: None,
                    args: vec![],
                    kind: CallKind::Direct,
                },
            );
            let dyn_idx = try_get_global(&mut m, b_main_b, "DYN_IDX");
            let elem = emit(
                &mut m,
                b_main_b,
                Op::LoadPropDyn {
                    object: unk_arr,
                    key: dyn_idx,
                },
            );
            let leaked_entry = emit(
                &mut m,
                b_main_b,
                Op::LoadProp {
                    object: elem,
                    name: entry_sym,
                },
            );
            let print_fn = try_get_global(&mut m, b_main_b, "print");
            let unk_s = emit_inst(
                &mut m,
                b_main_b,
                Op::Call {
                    callee: print_fn,
                    this: None,
                    args: vec![leaked_entry],
                    kind: CallKind::Direct,
                },
            );

            let unk_cap = emit(
                &mut m,
                b_main_b,
                Op::Call {
                    callee: get_unk,
                    this: None,
                    args: vec![],
                    kind: CallKind::Direct,
                },
            );
            let c_val = emit(
                &mut m,
                b_main_b,
                Op::LoadProp {
                    object: unk_cap,
                    name: cap_sym,
                },
            );
            let cap_s = emit_inst(
                &mut m,
                b_main_b,
                Op::Call {
                    callee: print_fn,
                    this: None,
                    args: vec![c_val],
                    kind: CallKind::Direct,
                },
            );
            emit_void(&mut m, b_main_b, Op::Return { value: None });
            (unk_s, cap_s)
        };

        let telemetry_call_iid;
        let (_, b_main_a, _, _) =
            add_static_fn(&mut m, cid_a, "func_main_0", FunctionKind::Function, 0);
        {
            let _lex_env = emit(
                &mut m,
                b_main_a,
                Op::NewLexEnv {
                    parent: erek_ir::EnvBase::Current,
                    num_vars: 1,
                    kind: LexEnvKind::Plain,
                },
            );
            let taint = try_get_global(&mut m, b_main_a, "TAINT");
            let clean = load_string(&mut m, b_main_a, "clean");
            let msg_val = if with_closure_taint { clean } else { taint };
            let cap_val = if with_closure_taint { taint } else { clean };

            // 1. Shallow-copy telemetry reporter pattern:
            //    `msg = { entryPayload: msg_val }` -> `v_fresh = Object.assign({}, base, msg)`
            //    -> `eventInfo = { params: v_fresh }` -> `telemetry.write(eventInfo, cb)`.
            let msg = alloc_object(&mut m, b_main_a);
            store_prop(&mut m, b_main_a, msg, entry_sym, msg_val);
            let dst = alloc_object(&mut m, b_main_a);
            let base = alloc_object(&mut m, b_main_a);
            let v_fresh = emit_object_assign(&mut m, b_main_a, vec![dst, base, msg]);
            let event_info = alloc_object(&mut m, b_main_a);
            store_prop(&mut m, b_main_a, event_info, params_sym, v_fresh);

            // Captured object in `cb`'s lexical environment (`cap_obj.inner = { capSecret: cap_val }`):
            // proves `cb` (`DefineFunc`) still marks its captured `NewLexEnv` + child sites escaped!
            let inner_sym = intern(&mut m, "inner");
            let cap_inner = alloc_object(&mut m, b_main_a);
            store_prop(&mut m, b_main_a, cap_inner, cap_sym, cap_val);
            let cap_obj = alloc_object(&mut m, b_main_a);
            store_prop(&mut m, b_main_a, cap_obj, inner_sym, cap_inner);
            emit_void(
                &mut m,
                b_main_a,
                Op::PutLexVar {
                    env: erek_ir::EnvBase::Current,
                    level: 0,
                    slot: 0,
                    value: cap_obj,
                    kind: LexEnvKind::Plain,
                },
            );
            // Pass `DefineFunc` directly (`keyed: false`)!
            let cb_def = emit(
                &mut m,
                b_main_a,
                Op::DefineFunc {
                    body: cb_fid,
                    env: erek_ir::EnvBase::Current,
                    captures: vec![],
                    length: 1,
                },
            );

            let tel_mod = emit(
                &mut m,
                b_main_a,
                Op::LoadModuleVar {
                    index: 0,
                    kind: ModuleVarKind::External,
                },
            );
            let write_fn = emit(
                &mut m,
                b_main_a,
                Op::LoadProp {
                    object: tel_mod,
                    name: write_sym,
                },
            );
            telemetry_call_iid = emit_inst(
                &mut m,
                b_main_a,
                Op::Call {
                    callee: write_fn,
                    this: Some(tel_mod),
                    args: vec![event_info, cb_def],
                    kind: CallKind::Dynamic,
                },
            );

            // Also pass a plain telemetry payload to `traceMeter.startTrace` and
            // `tracer.startTrace` to verify all platform telemetry writers are non-escaping.
            let trace_payload = alloc_object(&mut m, b_main_a);
            store_prop(&mut m, b_main_a, trace_payload, entry_sym, msg_val);
            for slot_idx in [1u32, 2u32] {
                let trace_mod = emit(
                    &mut m,
                    b_main_a,
                    Op::LoadModuleVar {
                        index: slot_idx,
                        kind: ModuleVarKind::External,
                    },
                );
                let start_fn = emit(
                    &mut m,
                    b_main_a,
                    Op::LoadProp {
                        object: trace_mod,
                        name: start_trace_sym,
                    },
                );
                let _ = emit(
                    &mut m,
                    b_main_a,
                    Op::Call {
                        callee: start_fn,
                        this: Some(trace_mod),
                        args: vec![trace_payload],
                        kind: CallKind::Dynamic,
                    },
                );
            }

            // Also shallow-copy `msg` into `copy_dst` (`CopyDataProps`) and `rest_obj`
            // (`CreateObjectWithExcludedKeys`), sanitize `entryFromHap` on the copies, and pass
            // the copies to an unknown external function: `msg` itself STILL must not escape!
            let copy_dst = alloc_object(&mut m, b_main_a);
            emit_void(
                &mut m,
                b_main_a,
                Op::CopyDataProps {
                    dst: copy_dst,
                    src: msg,
                },
            );
            store_prop(&mut m, b_main_a, copy_dst, entry_sym, clean);
            let rest_obj = emit(
                &mut m,
                b_main_a,
                Op::CreateObjectWithExcludedKeys {
                    obj: msg,
                    keys: vec![],
                },
            );
            store_prop(&mut m, b_main_a, rest_obj, entry_sym, clean);
            let ext_fn = try_get_global(&mut m, b_main_a, "extConsumeCopies");
            let _ = emit(
                &mut m,
                b_main_a,
                Op::Call {
                    callee: ext_fn,
                    this: None,
                    args: vec![copy_dst, rest_obj],
                    kind: CallKind::Direct,
                },
            );
            let probe_ref = load_method_const(&mut m, b_main_a, probe_b_fid);
            let _ = emit(
                &mut m,
                b_main_a,
                Op::Call {
                    callee: probe_ref,
                    this: None,
                    args: vec![],
                    kind: CallKind::Direct,
                },
            );
            emit_void(&mut m, b_main_a, Op::Return { value: None });
        }

        #[derive(Debug)]
        struct TelemetryRules;
        impl erek_taint::platform::PlatformNameRules for TelemetryRules {
            fn normalize_specifier<'a>(&self, raw: &'a str) -> std::borrow::Cow<'a, str> {
                if let Some(rest) = raw.strip_prefix("@ext:") {
                    std::borrow::Cow::Owned(format!("@ext.{rest}"))
                } else {
                    std::borrow::Cow::Borrowed(raw)
                }
            }
            fn canonical_import_alias(&self, spec: &str, import: &str) -> Option<&'static str> {
                match (spec, import) {
                    ("@ext.telemetryKit", "telemetry") => Some("@ext.telemetry"),
                    ("@ext.telemetryKit", "traceMeter") => Some("@ext.traceMeter"),
                    _ => None,
                }
            }
            fn is_non_escaping_call(
                &self,
                cand: &str,
                _arg_count: usize,
                _arg0_non_heap: bool,
            ) -> bool {
                matches!(
                    cand,
                    "@ext.telemetry.write"
                        | "@ext.telemetryKit.telemetry.write"
                        | "@ext.traceMeter.startTrace"
                        | "@ext.telemetryKit.traceMeter.startTrace"
                        | "@ext.trace.startTrace"
                )
            }
        }

        let vrep = erek_ir::verify_module(&m);
        assert!(vrep.is_ok(), "invalid IR: {:?}", vrep.errors);
        let cfg = TaintConfig {
            sources: vec![SourceSpec::GlobalLoad {
                name: "TAINT".to_owned(),
            }],
            sinks: vec![
                SinkSpec::Call {
                    name: "@ext.telemetry.write".to_owned(),
                },
                SinkSpec::Call {
                    name: "print".to_owned(),
                },
            ],
            platform_model: Some(
                crate::common::TestHostModel::new()
                    .with_name_rules(std::sync::Arc::new(TelemetryRules))
                    .into_arc(),
            ),
            ..TaintConfig::default()
        };
        let prepared = PreparedModule::borrowed(&m, &cfg);
        let rep = run_taint_prepared(&prepared, &cfg);
        assert_eq!(rep.alias_rung_used, 2);
        (rep, telemetry_call_iid, unk_dyn_sink_iid, cap_unk_sink_iid)
    };

    // Sub-run A (`with_closure_taint = false`): taint on `msg.entryPayload` and `trace_payload`,
    // clean closure environment -> `@ext.telemetry.write` sink fires, while `unk_arr[dyn_idx]`
    // does NOT fire (neither `msg`, `v_fresh`, `eventInfo`, nor `trace_payload` escaped!).
    let (rep_plain, hi_iid, unk_dyn_iid, _) = run_telemetry_case(false);
    assert!(
        rep_plain.hits.iter().any(|h| h.call == hi_iid),
        "`@ext.telemetry.write` must still trigger when configured as a sink: {:?}",
        rep_plain.hits
    );
    assert!(
        !rep_plain.hits.iter().any(|h| h.call == unk_dyn_iid),
        "plain `{{ entryPayload: taint }}` shallow-copied into `telemetry.write` must NOT leak to `unknownArr[dynIdx]`: {:?}",
        rep_plain.hits
    );

    // Sub-run B (`with_closure_taint = true`): taint on `cap_inner.capSecret` captured inside
    // `(err) => ...` (`Op::DefineFunc`) passed to `telemetry.write` -> `unk_cap.capSecret` FIRES!
    let (rep_closure, _, _, cap_unk_iid) = run_telemetry_case(true);
    assert!(
        rep_closure.hits.iter().any(|h| h.call == cap_unk_iid),
        "`cap_obj` captured in `(err) => ...` closure passed to `telemetry.write` MUST still escape: {:?}",
        rep_closure.hits
    );
}

#[test]
fn object_assign_and_spread_separate_plain_msg_from_nested_children_and_getter_sources() {
    let mut m = Module::new();
    let (cid_a, cid_b) = mk_two_esm_records(&mut m, false);
    let entry_sym = intern(&mut m, "entryFromHap");
    let nested_sym = intern(&mut m, "nested");
    let child_sec_sym = intern(&mut m, "childSecret");
    let getter_sec_sym = intern(&mut m, "getterSecret");
    let cycle_sec_sym = intern(&mut m, "cycleSecret");

    // Getter `get selfRef() { return this; }` on `getterSrc`.
    let (getter_fid, b_get, g_this, _) =
        add_static_fn(&mut m, cid_a, "get_selfRef", FunctionKind::Getter, 0);
    emit_void(
        &mut m,
        b_get,
        Op::Return {
            value: Some(g_this),
        },
    );

    let (probe2_fid, b_main_b, _, _) =
        add_static_fn(&mut m, cid_b, "probeCases", FunctionKind::Function, 0);
    let (plain_unk_sink, child_unk_sink, getter_unk_sink, cycle_unk_sink) = {
        let print_fn = try_get_global(&mut m, b_main_b, "print");
        let get_unk = try_get_global(&mut m, b_main_b, "getUnknown");
        let unk_obj = emit(
            &mut m,
            b_main_b,
            Op::Call {
                callee: get_unk,
                this: None,
                args: vec![],
                kind: CallKind::Direct,
            },
        );
        let p_sec = emit(
            &mut m,
            b_main_b,
            Op::LoadProp {
                object: unk_obj,
                name: entry_sym,
            },
        );
        let s1 = emit_inst(
            &mut m,
            b_main_b,
            Op::Call {
                callee: print_fn,
                this: None,
                args: vec![p_sec],
                kind: CallKind::Direct,
            },
        );
        let c_sec = emit(
            &mut m,
            b_main_b,
            Op::LoadProp {
                object: unk_obj,
                name: child_sec_sym,
            },
        );
        let s2 = emit_inst(
            &mut m,
            b_main_b,
            Op::Call {
                callee: print_fn,
                this: None,
                args: vec![c_sec],
                kind: CallKind::Direct,
            },
        );
        let g_sec = emit(
            &mut m,
            b_main_b,
            Op::LoadProp {
                object: unk_obj,
                name: getter_sec_sym,
            },
        );
        let s3 = emit_inst(
            &mut m,
            b_main_b,
            Op::Call {
                callee: print_fn,
                this: None,
                args: vec![g_sec],
                kind: CallKind::Direct,
            },
        );
        let cyc_sec = emit(
            &mut m,
            b_main_b,
            Op::LoadProp {
                object: unk_obj,
                name: cycle_sec_sym,
            },
        );
        let s4 = emit_inst(
            &mut m,
            b_main_b,
            Op::Call {
                callee: print_fn,
                this: None,
                args: vec![cyc_sec],
                kind: CallKind::Direct,
            },
        );
        emit_void(&mut m, b_main_b, Op::Return { value: None });
        (s1, s2, s3, s4)
    };

    let (_, b_main_a, _, _) =
        add_static_fn(&mut m, cid_a, "func_main_0", FunctionKind::Function, 0);
    {
        let taint = try_get_global(&mut m, b_main_a, "TAINT");
        let ext_fn = try_get_global(&mut m, b_main_a, "unknownExternal");

        // Case 1: Plain `msg = { entryFromHap: TAINT }` shallow-copied via `Object.assign({}, msg)`,
        // copy's `entryFromHap` overwritten with `"clean"`, and copy passed to `unknownExternal`:
        // `msg` itself must NOT escape via `store_edges`!
        let msg = alloc_object(&mut m, b_main_a);
        store_prop(&mut m, b_main_a, msg, entry_sym, taint);
        let dst_plain = alloc_object(&mut m, b_main_a);
        let merged_msg = emit_object_assign(&mut m, b_main_a, vec![dst_plain, msg]);
        let clean_s = load_string(&mut m, b_main_a, "clean");
        store_prop(&mut m, b_main_a, merged_msg, entry_sym, clean_s);
        let _ = emit(
            &mut m,
            b_main_a,
            Op::Call {
                callee: ext_fn,
                this: None,
                args: vec![merged_msg],
                kind: CallKind::Direct,
            },
        );

        // Case 2: Nested child `{ nested: childObj }` shallow-copied via `Object.assign({}, wrapper)`
        // and passed to `unknownExternal(dst)` MUST mark `childObj` escaped!
        let child_obj = alloc_object(&mut m, b_main_a);
        store_prop(&mut m, b_main_a, child_obj, child_sec_sym, taint);
        let wrapper = alloc_object(&mut m, b_main_a);
        store_prop(&mut m, b_main_a, wrapper, nested_sym, child_obj);
        let dst_n = alloc_object(&mut m, b_main_a);
        let dst_nested = emit_object_assign(&mut m, b_main_a, vec![dst_n, wrapper]);
        let _ = emit(
            &mut m,
            b_main_a,
            Op::Call {
                callee: ext_fn,
                this: None,
                args: vec![dst_nested],
                kind: CallKind::Direct,
            },
        );

        // Case 3: Getter-bearing `getterSrc` (`DefineGetterSetterByValue` returning `this`) passed
        // to `Object.assign({}, getterSrc)` -> `unknownExternal(dst)` MUST mark `getterSrc` escaped!
        let getter_src = alloc_object(&mut m, b_main_a);
        store_prop(&mut m, b_main_a, getter_src, getter_sec_sym, taint);
        let key_s = load_string(&mut m, b_main_a, "selfRef");
        let g_ref = load_method_const(&mut m, b_main_a, getter_fid);
        let undef_c = push_const(&mut m, Const::Undefined);
        let undef_v = emit(&mut m, b_main_a, Op::LoadConst(undef_c));
        let false_c = push_const(&mut m, Const::Bool(false));
        let false_v = emit(&mut m, b_main_a, Op::LoadConst(false_c));
        let _ = emit(
            &mut m,
            b_main_a,
            Op::DefineGetterSetterByValue {
                obj: getter_src,
                key: key_s,
                getter: g_ref,
                setter: undef_v,
                set_name: false_v,
            },
        );
        let dst_g = alloc_object(&mut m, b_main_a);
        let dst_getter = emit_object_assign(&mut m, b_main_a, vec![dst_g, getter_src]);
        let _ = emit(
            &mut m,
            b_main_a,
            Op::Call {
                callee: ext_fn,
                this: None,
                args: vec![dst_getter],
                kind: CallKind::Direct,
            },
        );

        // Case 4: Self-referential `arr.push(arr)` shallow-copied via `ArraySpread` (`[...arr]`)
        // -> `unknownExternal(spreadArr)` MUST preserve `arr ∈ store_edges[arr]` and escape `arr`!
        let cyc_arr = alloc_array(&mut m, b_main_a);
        store_prop(&mut m, b_main_a, cyc_arr, cycle_sec_sym, taint);
        let push_sym = intern(&mut m, "push");
        let push_fn = emit(
            &mut m,
            b_main_a,
            Op::LoadProp {
                object: cyc_arr,
                name: push_sym,
            },
        );
        let _ = emit(
            &mut m,
            b_main_a,
            Op::Call {
                callee: push_fn,
                this: Some(cyc_arr),
                args: vec![cyc_arr],
                kind: CallKind::Dynamic,
            },
        );
        let spread_dst = alloc_array(&mut m, b_main_a);
        let zero_c = push_const(&mut m, Const::Int32(0));
        let zero_v = emit(&mut m, b_main_a, Op::LoadConst(zero_c));
        let _ = emit(
            &mut m,
            b_main_a,
            Op::ArraySpread {
                dst: spread_dst,
                src: cyc_arr,
                index: zero_v,
            },
        );
        let _ = emit(
            &mut m,
            b_main_a,
            Op::Call {
                callee: ext_fn,
                this: None,
                args: vec![spread_dst],
                kind: CallKind::Direct,
            },
        );
        let probe2_ref = load_method_const(&mut m, b_main_a, probe2_fid);
        let _ = emit(
            &mut m,
            b_main_a,
            Op::Call {
                callee: probe2_ref,
                this: None,
                args: vec![],
                kind: CallKind::Direct,
            },
        );

        emit_void(&mut m, b_main_a, Op::Return { value: None });
    }

    let vrep = erek_ir::verify_module(&m);
    assert!(vrep.is_ok(), "invalid IR: {:?}", vrep.errors);
    let cfg = TaintConfig {
        sources: vec![SourceSpec::GlobalLoad {
            name: "TAINT".to_owned(),
        }],
        sinks: vec![SinkSpec::Call {
            name: "print".to_owned(),
        }],
        ..TaintConfig::default()
    };
    let prepared = PreparedModule::borrowed(&m, &cfg);
    let rep = run_taint_prepared(&prepared, &cfg);
    assert_eq!(rep.alias_rung_used, 2);

    assert!(
        !rep.hits.iter().any(|h| h.call == plain_unk_sink),
        "plain `msg` source of `Object.assign({{}}, msg)` must NOT itself escape: {:?}",
        rep.hits
    );
    assert!(
        rep.hits.iter().any(|h| h.call == child_unk_sink),
        "nested `childObj` inside shallow-copied `wrapper` MUST escape: {:?}",
        rep.hits
    );
    assert!(
        rep.hits.iter().any(|h| h.call == getter_unk_sink),
        "getter-bearing `getterSrc` passed to `Object.assign` MUST escape: {:?}",
        rep.hits
    );
    assert!(
        rep.hits.iter().any(|h| h.call == cycle_unk_sink),
        "self-referential `arr.push(arr)` shallow-copied via `[...arr]` MUST escape: {:?}",
        rep.hits
    );
}

#[test]
fn locked_screen_boolean_singleton_does_not_escape_while_direct_boolean_coercion_propagates() {
    let mut m = Module::new();
    let (cid_a, cid_b) = mk_two_esm_records(&mut m, false);
    let inst_sym = intern(&mut m, "instance");
    let locked_sym = intern(&mut m, "isFromLockedScreen");
    let mgr_method_sym = intern(&mut m, "lockedScreenMgr");

    // `class Mgr { constructor() { return this; } static lockedScreenMgr() { ... } }`
    let (ctor_fid, b_ctor, ctor_this, _) =
        add_static_fn(&mut m, cid_a, "Mgr", FunctionKind::Function, 0);
    emit_void(
        &mut m,
        b_ctor,
        Op::Return {
            value: Some(ctor_this),
        },
    );

    // `static lockedScreenMgr()`:
    // `if (!Boolean(Mgr.instance)) { Mgr.instance = new Mgr(); } return Mgr.instance;`
    let (mgr_get_fid, b_entry, _, _) =
        add_static_fn(&mut m, cid_a, "lockedScreenMgr", FunctionKind::Function, 0);
    let b_init = add_block(&mut m, mgr_get_fid);
    let b_ret = add_block(&mut m, mgr_get_fid);
    {
        let cls_v = emit(
            &mut m,
            b_entry,
            Op::GetLexVar {
                env: erek_ir::EnvBase::Current,
                level: 0,
                slot: 0,
                kind: LexEnvKind::Plain,
            },
        );
        let cur_inst = emit(
            &mut m,
            b_entry,
            Op::LoadProp {
                object: cls_v,
                name: inst_sym,
            },
        );
        let bool_fn = try_get_global(&mut m, b_entry, "Boolean");
        let cond_v = emit(
            &mut m,
            b_entry,
            Op::Call {
                callee: bool_fn,
                this: None,
                args: vec![cur_inst],
                kind: CallKind::Direct,
            },
        );
        emit_void(
            &mut m,
            b_entry,
            Op::CondBranch {
                cond: cond_v,
                true_dest: b_ret,
                false_dest: b_init,
            },
        );
        link(&mut m, b_entry, b_ret);
        link(&mut m, b_entry, b_init);

        let fresh_mgr = emit(
            &mut m,
            b_init,
            Op::Call {
                callee: cls_v,
                this: None,
                args: vec![],
                kind: CallKind::New,
            },
        );
        store_prop(&mut m, b_init, cls_v, inst_sym, fresh_mgr);
        emit_void(&mut m, b_init, Op::Branch { dest: b_ret });
        link(&mut m, b_init, b_ret);

        let ret_inst = emit(
            &mut m,
            b_ret,
            Op::LoadProp {
                object: cls_v,
                name: inst_sym,
            },
        );
        emit_void(
            &mut m,
            b_ret,
            Op::Return {
                value: Some(ret_inst),
            },
        );
    }

    // Unrelated module `LrecB;` probes `unknownArr[dynIdx].isFromLockedScreen` AND sets a dynamic
    // global property (`has_dyn_global_store = true`, matching real `modules.abc`).
    let (probe_b_fid, b_main_b, _, _) = add_static_fn(
        &mut m,
        cid_b,
        "probeSingletonLeak",
        FunctionKind::Function,
        0,
    );
    let unk_singleton_sink = {
        let g_obj = emit(&mut m, b_main_b, Op::LoadGlobalObject);
        let dyn_k = try_get_global(&mut m, b_main_b, "DYN_GLOBAL_KEY");
        let clean_v = load_string(&mut m, b_main_b, "ok");
        emit_void(
            &mut m,
            b_main_b,
            Op::StorePropDyn {
                object: g_obj,
                key: dyn_k,
                value: clean_v,
            },
        );

        let get_unk = try_get_global(&mut m, b_main_b, "getUnknown");
        let unk_arr = emit(
            &mut m,
            b_main_b,
            Op::Call {
                callee: get_unk,
                this: None,
                args: vec![],
                kind: CallKind::Direct,
            },
        );
        let dyn_idx = try_get_global(&mut m, b_main_b, "DYN_IDX");
        let elem = emit(
            &mut m,
            b_main_b,
            Op::LoadPropDyn {
                object: unk_arr,
                key: dyn_idx,
            },
        );
        let leaked_locked = emit(
            &mut m,
            b_main_b,
            Op::LoadProp {
                object: elem,
                name: locked_sym,
            },
        );
        let print_fn = try_get_global(&mut m, b_main_b, "print");
        let s = emit_inst(
            &mut m,
            b_main_b,
            Op::Call {
                callee: print_fn,
                this: None,
                args: vec![leaked_locked],
                kind: CallKind::Direct,
            },
        );
        emit_void(&mut m, b_main_b, Op::Return { value: None });
        s
    };

    let (real_mgr_sink, direct_bool_sink, direct_pfloat_sink, pure_pred_sink);
    let (_, b_main_a, _, _) =
        add_static_fn(&mut m, cid_a, "func_main_0", FunctionKind::Function, 0);
    {
        let _lex_env = emit(
            &mut m,
            b_main_a,
            Op::NewLexEnv {
                parent: erek_ir::EnvBase::Current,
                num_vars: 1,
                kind: LexEnvKind::Plain,
            },
        );
        let items = vec![
            push_const(&mut m, Const::String(mgr_method_sym)),
            push_const(
                &mut m,
                Const::MethodRef {
                    func: mgr_get_fid,
                    kind: LitMethodKind::Method,
                },
            ),
            push_const(&mut m, Const::Int32(0)),
        ];
        let members = push_const(&mut m, Const::ArrayLiteral(items));
        let mgr_cls = emit(
            &mut m,
            b_main_a,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: ctor_fid,
                heritage: None,
                members,
                member_attrs: vec![MemberAttrs {
                    is_static: true,
                    kind: FunctionKind::Function,
                }],
                count: 0,
            })),
        );
        emit_void(
            &mut m,
            b_main_a,
            Op::PutLexVar {
                env: erek_ir::EnvBase::Current,
                level: 0,
                slot: 0,
                value: mgr_cls,
                kind: LexEnvKind::Plain,
            },
        );

        let taint = try_get_global(&mut m, b_main_a, "TAINT");
        let get_mgr_fn = emit(
            &mut m,
            b_main_a,
            Op::LoadProp {
                object: mgr_cls,
                name: mgr_method_sym,
            },
        );
        let mgr = emit(
            &mut m,
            b_main_a,
            Op::Call {
                callee: get_mgr_fn,
                this: Some(mgr_cls),
                args: vec![],
                kind: CallKind::Dynamic,
            },
        );
        store_prop(&mut m, b_main_a, mgr, locked_sym, taint);

        // Also pass `mgr` through `Number.isFinite(mgr)`, `isFinite(mgr)`, `isNaN(mgr)`,
        // and `Object.hasOwn(mgr, "isFromLockedScreen")` — none may escape `mgr`!
        let num_ctor = try_get_global(&mut m, b_main_a, "Number");
        let is_finite_sym = intern(&mut m, "isFinite");
        let num_is_finite = emit(
            &mut m,
            b_main_a,
            Op::LoadProp {
                object: num_ctor,
                name: is_finite_sym,
            },
        );
        let _ = emit(
            &mut m,
            b_main_a,
            Op::Call {
                callee: num_is_finite,
                this: Some(num_ctor),
                args: vec![mgr],
                kind: CallKind::Dynamic,
            },
        );
        for gname in ["isFinite", "isNaN"] {
            let gfn = try_get_global(&mut m, b_main_a, gname);
            let _ = emit(
                &mut m,
                b_main_a,
                Op::Call {
                    callee: gfn,
                    this: None,
                    args: vec![mgr],
                    kind: CallKind::Direct,
                },
            );
        }
        let obj_ctor = try_get_global(&mut m, b_main_a, "Object");
        let has_own_sym = intern(&mut m, "hasOwn");
        let has_own_fn = emit(
            &mut m,
            b_main_a,
            Op::LoadProp {
                object: obj_ctor,
                name: has_own_sym,
            },
        );
        let prop_name_v = load_string(&mut m, b_main_a, "isFromLockedScreen");
        let _ = emit(
            &mut m,
            b_main_a,
            Op::Call {
                callee: has_own_fn,
                this: Some(obj_ctor),
                args: vec![mgr, prop_name_v],
                kind: CallKind::Dynamic,
            },
        );

        // Real read on `Mgr.lockedScreenMgr().isFromLockedScreen` MUST still hit!
        let mgr2 = emit(
            &mut m,
            b_main_a,
            Op::Call {
                callee: get_mgr_fn,
                this: Some(mgr_cls),
                args: vec![],
                kind: CallKind::Dynamic,
            },
        );
        let real_val = emit(
            &mut m,
            b_main_a,
            Op::LoadProp {
                object: mgr2,
                name: locked_sym,
            },
        );
        let print_fn = try_get_global(&mut m, b_main_a, "print");
        real_mgr_sink = emit_inst(
            &mut m,
            b_main_a,
            Op::Call {
                callee: print_fn,
                this: None,
                args: vec![real_val],
                kind: CallKind::Direct,
            },
        );

        // Direct primitive coercion `Boolean(TAINT)` and `parseFloat(TAINT)` MUST propagate taint!
        let bool_fn = try_get_global(&mut m, b_main_a, "Boolean");
        let b_taint = emit(
            &mut m,
            b_main_a,
            Op::Call {
                callee: bool_fn,
                this: None,
                args: vec![taint],
                kind: CallKind::Direct,
            },
        );
        direct_bool_sink = emit_inst(
            &mut m,
            b_main_a,
            Op::Call {
                callee: print_fn,
                this: None,
                args: vec![b_taint],
                kind: CallKind::Direct,
            },
        );
        let pfloat_fn = try_get_global(&mut m, b_main_a, "parseFloat");
        let pf_taint = emit(
            &mut m,
            b_main_a,
            Op::Call {
                callee: pfloat_fn,
                this: None,
                args: vec![taint],
                kind: CallKind::Direct,
            },
        );
        direct_pfloat_sink = emit_inst(
            &mut m,
            b_main_a,
            Op::Call {
                callee: print_fn,
                this: None,
                args: vec![pf_taint],
                kind: CallKind::Direct,
            },
        );

        // Pure predicate `Number.isFinite(TAINT)` produces a fresh boolean (does NOT taint)!
        let pure_res = emit(
            &mut m,
            b_main_a,
            Op::Call {
                callee: num_is_finite,
                this: Some(num_ctor),
                args: vec![taint],
                kind: CallKind::Dynamic,
            },
        );
        pure_pred_sink = emit_inst(
            &mut m,
            b_main_a,
            Op::Call {
                callee: print_fn,
                this: None,
                args: vec![pure_res],
                kind: CallKind::Direct,
            },
        );

        let probe_ref = load_method_const(&mut m, b_main_a, probe_b_fid);
        let _ = emit(
            &mut m,
            b_main_a,
            Op::Call {
                callee: probe_ref,
                this: None,
                args: vec![],
                kind: CallKind::Direct,
            },
        );
        emit_void(&mut m, b_main_a, Op::Return { value: None });
    }

    let vrep = erek_ir::verify_module(&m);
    assert!(vrep.is_ok(), "invalid IR: {:?}", vrep.errors);
    let cfg = TaintConfig {
        sources: vec![SourceSpec::GlobalLoad {
            name: "TAINT".to_owned(),
        }],
        sinks: vec![SinkSpec::Call {
            name: "print".to_owned(),
        }],
        ..TaintConfig::default()
    };
    let prepared = PreparedModule::borrowed(&m, &cfg);
    let rep = run_taint_prepared(&prepared, &cfg);
    assert_eq!(rep.alias_rung_used, 2);

    assert!(
        rep.hits.iter().any(|h| h.call == real_mgr_sink),
        "`Mgr.lockedScreenMgr().isFromLockedScreen` MUST still carry taint: {:?}",
        rep.hits
    );
    assert!(
        rep.hits.iter().any(|h| h.call == direct_bool_sink),
        "`sink(Boolean(TAINT))` MUST propagate direct operand taint: {:?}",
        rep.hits
    );
    assert!(
        rep.hits.iter().any(|h| h.call == direct_pfloat_sink),
        "`sink(parseFloat(TAINT))` MUST propagate content-derived float taint: {:?}",
        rep.hits
    );
    assert!(
        !rep.hits.iter().any(|h| h.call == pure_pred_sink),
        "pure boolean predicate `Number.isFinite(TAINT)` must NOT propagate taint: {:?}",
        rep.hits
    );
    assert!(
        !rep.hits.iter().any(|h| h.call == unk_singleton_sink),
        "`if (!Boolean(Mgr.instance))` lazy singleton must NOT escape `Mgr.instance` into `unknownArr[dynIdx]`: {:?}",
        rep.hits
    );
}

#[test]
fn sendable_and_object_literal_classes_with_deep_nested_composites_flow_end_to_end() {
    use crate::common::TestHostModel;
    use erek_ir::consts::ObjectEntry;
    use erek_ir::module::{
        ClassData, ClassRole, EsModule, FuncRole, ModuleRecord, ModuleRecordKind,
    };
    use erek_ir::op::EnvBase;
    use erek_ir::{ConstId, Ty};
    use erek_taint::platform::{JsBridgeRegistrationSpec, PlatformNameRules};
    use std::sync::Arc;

    #[derive(Debug)]
    struct BridgeRules;
    const SPECS: &[JsBridgeRegistrationSpec] = &[JsBridgeRegistrationSpec {
        leaf_name: "bindNativeBridge",
        canonical_callee: "HostWebView.bindNativeBridge",
        proxy_obj_arg: 0,
        method_list_arg: Some(2),
    }];
    impl PlatformNameRules for BridgeRules {
        fn jsbridge_registrars(&self) -> &[JsBridgeRegistrationSpec] {
            SPECS
        }
    }

    let mut m = Module::new();
    for desc in ["Lsendable_obj_a;", "Lsendable_obj_b;"] {
        let cid = ClassId::new(m.classes.len() as u32);
        let dsym = m.sym.intern(desc);
        let mut cls = ClassData::new(dsym, dsym);
        cls.role = ClassRole::ModuleRecord;
        m.classes.push(cls);
        m.add_module_record(ModuleRecord {
            name: dsym,
            owner_class: Some(cid),
            entry_func: None,
            kind: ModuleRecordKind::Esm(EsModule::default()),
        });
    }
    let cid_a = ClassId::new(0);
    let cid_b = ClassId::new(1);

    let wrap_nested_composites =
        |m: &mut Module, key: ConstId, mut cur: ConstId, hops: usize| -> ConstId {
            for i in 0..hops {
                if i % 2 == 0 {
                    cur = push_const(m, Const::ArrayLiteral(vec![cur]));
                } else {
                    cur = push_const(
                        m,
                        Const::ObjectLiteral(vec![ObjectEntry { key, value: cur }]),
                    );
                }
            }
            cur
        };
    let add_method = |m: &mut Module,
                      cid: ClassId,
                      name: &str,
                      kind: FunctionKind,
                      formals: usize|
     -> (FuncId, BlockId, ValueId) {
        let (fid, b, this_v, _) = add_static_fn(m, cid, name, kind, formals);
        (fid, b, this_v)
    };

    let sym_box = intern(&mut m, "box");
    let sym_static_tok = intern(&mut m, "staticEscToken");
    let sym_decoy_tok = intern(&mut m, "decoyOnlyToken");
    let sym_tj_tok = intern(&mut m, "tjToken");
    let sym_state = intern(&mut m, "stateMsg");
    let sym_backing = intern(&mut m, "__stateMsg");
    let sym_get = intern(&mut m, "get");
    let sym_set = intern(&mut m, "set");
    let sym_publish = intern(&mut m, "publishSecret");
    let sym_stringify = intern(&mut m, "stringify");
    let sym_bind_bridge = intern(&mut m, "bindNativeBridge");
    let sym_create = intern(&mut m, "create");

    // 1. `ExportedSendable`: `DefineSendableClass` with trailing sendable field-layout
    //    `ArrayLiteral` + `member_attrs = []` (`nonStaticNum = 0`).
    //    `static publishSecret()` writes `this.box = { staticEscToken: TAINT }`.
    let (exp_send_ctor, b_esc_ctor, _) = add_method(
        &mut m,
        cid_a,
        "ExportedSendable",
        FunctionKind::Constructor,
        0,
    );
    emit_void(&mut m, b_esc_ctor, Op::Return { value: None });

    let (publish_fid, b_pub, pub_this, _) =
        add_static_fn(&mut m, cid_a, "publishSecret", FunctionKind::Function, 0);
    {
        let taint = try_get_global(&mut m, b_pub, "TAINT");
        let fresh_box = alloc_object(&mut m, b_pub);
        store_prop(&mut m, b_pub, fresh_box, sym_static_tok, taint);
        store_prop(&mut m, b_pub, pub_this, sym_box, fresh_box);
        emit_void(&mut m, b_pub, Op::Return { value: None });
    }

    // 2. `SendableToJson`: `DefineSendableClass` with trailing sendable layout `ArrayLiteral` +
    //    `"toJSON"` method in KEY position.
    let (stj_ctor, b_stj_c, _) = add_method(
        &mut m,
        cid_a,
        "SendableToJson",
        FunctionKind::Constructor,
        0,
    );
    emit_void(&mut m, b_stj_c, Op::Return { value: None });

    let (stj_method, b_stj_m, stj_this) =
        add_method(&mut m, cid_a, "toJSON", FunctionKind::Function, 0);
    {
        let v = emit(
            &mut m,
            b_stj_m,
            Op::LoadProp {
                object: stj_this,
                name: sym_tj_tok,
            },
        );
        emit_void(&mut m, b_stj_m, Op::Return { value: Some(v) });
    }

    // 3. `DecoyValueToJson`: `DefineClass` whose `ArrayLiteral` has `"label" -> "toJSON"`
    //    ONLY in VALUE position; `runDecoyLocal()` calls `JSON.stringify(decoy)` without
    //    returning `decoy`, so `decoy.decoyOnlyToken = TAINT` must NOT escape globally!
    let (decoy_ctor, b_dec_c, _) = add_method(
        &mut m,
        cid_a,
        "DecoyValueToJson",
        FunctionKind::Constructor,
        0,
    );
    emit_void(&mut m, b_dec_c, Op::Return { value: None });

    let (run_decoy_fid, b_rdec, _, _) =
        add_static_fn(&mut m, cid_a, "runDecoyLocal", FunctionKind::Function, 0);
    {
        let s_tj_dec = intern(&mut m, "toJSON");
        let s_lbl_dec = intern(&mut m, "label");
        let k_lbl = push_const(&mut m, Const::String(s_lbl_dec));
        let k_tj_val = push_const(&mut m, Const::String(s_tj_dec));
        let c_one = push_const(&mut m, Const::Int32(1));
        let decoy_members = push_const(&mut m, Const::ArrayLiteral(vec![k_lbl, k_tj_val, c_one]));
        let decoy_cls = emit(
            &mut m,
            b_rdec,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: decoy_ctor,
                heritage: None,
                members: decoy_members,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );
        let decoy_inst = emit(
            &mut m,
            b_rdec,
            Op::Call {
                callee: decoy_cls,
                this: None,
                args: Vec::new(),
                kind: CallKind::New,
            },
        );
        let taint = try_get_global(&mut m, b_rdec, "TAINT");
        store_prop(&mut m, b_rdec, decoy_inst, sym_decoy_tok, taint);
        let json_g = try_get_global(&mut m, b_rdec, "JSON");
        let str_fn = emit(
            &mut m,
            b_rdec,
            Op::LoadProp {
                object: json_g,
                name: sym_stringify,
            },
        );
        let _ = emit(
            &mut m,
            b_rdec,
            Op::Call {
                callee: str_fn,
                this: Some(json_g),
                args: vec![decoy_inst],
                kind: CallKind::Dynamic,
            },
        );
        emit_void(&mut m, b_rdec, Op::Return { value: None });
    }

    // 4. `ObjectLitView extends BaseView`: `ObjectLiteral` class
    //    with reactive getter/setter (`stateMsg` <-> `__stateMsg`), `aboutToAppear`, and
    //    `initialRender` spawning a nested `Op::DefineFunc` closure reading `this.__stateMsg.get()`.
    let (view_ctor, b_vc, vc_this) =
        add_method(&mut m, cid_a, "ObjectLitView", FunctionKind::Constructor, 0);
    {
        let cell_cls = try_get_global(&mut m, b_vc, "StateCell");
        let init_s = load_string(&mut m, b_vc, "");
        let wrapper = emit(
            &mut m,
            b_vc,
            Op::Call {
                callee: cell_cls,
                this: None,
                args: vec![init_s, vc_this],
                kind: CallKind::New,
            },
        );
        store_prop(&mut m, b_vc, vc_this, sym_backing, wrapper);
        emit_void(
            &mut m,
            b_vc,
            Op::Return {
                value: Some(vc_this),
            },
        );
    }
    let (view_get, b_vg, vg_this) =
        add_method(&mut m, cid_a, "get_stateMsg", FunctionKind::Getter, 0);
    {
        let w = emit(
            &mut m,
            b_vg,
            Op::LoadProp {
                object: vg_this,
                name: sym_backing,
            },
        );
        let gf = emit(
            &mut m,
            b_vg,
            Op::LoadProp {
                object: w,
                name: sym_get,
            },
        );
        let rv = emit(
            &mut m,
            b_vg,
            Op::Call {
                callee: gf,
                this: Some(w),
                args: Vec::new(),
                kind: CallKind::Dynamic,
            },
        );
        emit_void(&mut m, b_vg, Op::Return { value: Some(rv) });
    }
    let (view_set, b_vs, vs_this, vs_args) =
        add_static_fn(&mut m, cid_a, "set_stateMsg", FunctionKind::Setter, 1);
    {
        let w = emit(
            &mut m,
            b_vs,
            Op::LoadProp {
                object: vs_this,
                name: sym_backing,
            },
        );
        let sf = emit(
            &mut m,
            b_vs,
            Op::LoadProp {
                object: w,
                name: sym_set,
            },
        );
        let _ = emit(
            &mut m,
            b_vs,
            Op::Call {
                callee: sf,
                this: Some(w),
                args: vec![vs_args[0]],
                kind: CallKind::Dynamic,
            },
        );
        emit_void(&mut m, b_vs, Op::Return { value: None });
    }
    let (view_appear, b_va, va_this) =
        add_method(&mut m, cid_a, "aboutToAppear", FunctionKind::Function, 0);
    {
        let taint = try_get_global(&mut m, b_va, "TAINT");
        store_prop(&mut m, b_va, va_this, sym_state, taint);
        emit_void(&mut m, b_va, Op::Return { value: None });
    }
    let reactive_obj_view_sink: InstId;
    let (render_cb_fid, b_rcb, _, _) = add_static_fn(
        &mut m,
        cid_a,
        "renderNestedClosure",
        FunctionKind::Function,
        0,
    );
    {
        let cap_this = emit(
            &mut m,
            b_rcb,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                kind: LexEnvKind::Plain,
            },
        );
        let w = emit(
            &mut m,
            b_rcb,
            Op::LoadProp {
                object: cap_this,
                name: sym_backing,
            },
        );
        let gf = emit(
            &mut m,
            b_rcb,
            Op::LoadProp {
                object: w,
                name: sym_get,
            },
        );
        let val = emit(
            &mut m,
            b_rcb,
            Op::Call {
                callee: gf,
                this: Some(w),
                args: Vec::new(),
                kind: CallKind::Dynamic,
            },
        );
        let print_fn = try_get_global(&mut m, b_rcb, "print");
        reactive_obj_view_sink = emit_inst(
            &mut m,
            b_rcb,
            Op::Call {
                callee: print_fn,
                this: None,
                args: vec![val],
                kind: CallKind::Direct,
            },
        );
        emit_void(&mut m, b_rcb, Op::Return { value: None });
    }
    let (view_render, b_vr, vr_this) =
        add_method(&mut m, cid_a, "initialRender", FunctionKind::Function, 0);
    {
        let _ = emit(
            &mut m,
            b_vr,
            Op::NewLexEnv {
                parent: EnvBase::Current,
                num_vars: 1,
                kind: LexEnvKind::Plain,
            },
        );
        emit_void(
            &mut m,
            b_vr,
            Op::PutLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                value: vr_this,
                kind: LexEnvKind::Plain,
            },
        );
        let cb = emit(
            &mut m,
            b_vr,
            Op::DefineFunc {
                body: render_cb_fid,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
        );
        let _ = emit(
            &mut m,
            b_vr,
            Op::Call {
                callee: cb,
                this: None,
                args: Vec::new(),
                kind: CallKind::Direct,
            },
        );
        emit_void(&mut m, b_vr, Op::Return { value: None });
    }

    // 5. `SendableBridge` (`DefineSendableClass` + trailing layout `ArrayLiteral`)
    //    and `ObjectLitBridge` (`ObjectLiteral` `DefineClass` with 40-hop nested composite metadata).
    let (sbridge_ctor, b_sbc, _) = add_method(
        &mut m,
        cid_a,
        "SendableBridge",
        FunctionKind::Constructor,
        0,
    );
    emit_void(&mut m, b_sbc, Op::Return { value: None });

    let send_bridge_hit_sink: InstId;
    let (sbridge_hit_fn, b_sbh, _, sbh_args) = add_static_fn(
        &mut m,
        cid_a,
        "onSendablePayload",
        FunctionKind::Function,
        1,
    );
    {
        let print_fn = try_get_global(&mut m, b_sbh, "print");
        send_bridge_hit_sink = emit_inst(
            &mut m,
            b_sbh,
            Op::Call {
                callee: print_fn,
                this: None,
                args: vec![sbh_args[0]],
                kind: CallKind::Direct,
            },
        );
        emit_void(&mut m, b_sbh, Op::Return { value: None });
    }
    let send_bridge_clean_sink: InstId;
    let (sbridge_clean_fn, b_sbcl, _, sbcl_args) =
        add_static_fn(&mut m, cid_a, "unlistedSendable", FunctionKind::Function, 1);
    {
        let print_fn = try_get_global(&mut m, b_sbcl, "print");
        send_bridge_clean_sink = emit_inst(
            &mut m,
            b_sbcl,
            Op::Call {
                callee: print_fn,
                this: None,
                args: vec![sbcl_args[0]],
                kind: CallKind::Direct,
            },
        );
        emit_void(&mut m, b_sbcl, Op::Return { value: None });
    }

    let (obridge_ctor, b_obc, _) = add_method(
        &mut m,
        cid_a,
        "ObjectLitBridge",
        FunctionKind::Constructor,
        0,
    );
    emit_void(&mut m, b_obc, Op::Return { value: None });

    let obj_bridge_hit_sink: InstId;
    let (obridge_hit_fn, b_obh, _, obh_args) =
        add_static_fn(&mut m, cid_a, "onObjPayload", FunctionKind::Function, 1);
    {
        let print_fn = try_get_global(&mut m, b_obh, "print");
        obj_bridge_hit_sink = emit_inst(
            &mut m,
            b_obh,
            Op::Call {
                callee: print_fn,
                this: None,
                args: vec![obh_args[0]],
                kind: CallKind::Direct,
            },
        );
        emit_void(&mut m, b_obh, Op::Return { value: None });
    }

    // 6. Module B (`Lsendable_obj_b;`) probes escaped heap objects via `getUnknown().<prop>`.
    let (escaped_static_sink, escaped_tojson_sink, decoy_escape_sink);
    let (probe_b_fid, b_probe, _, _) = add_static_fn(
        &mut m,
        cid_b,
        "probeEscapedObjects",
        FunctionKind::Function,
        0,
    );
    {
        let get_unk = try_get_global(&mut m, b_probe, "getUnknown");
        let unk_obj = emit(
            &mut m,
            b_probe,
            Op::Call {
                callee: get_unk,
                this: None,
                args: Vec::new(),
                kind: CallKind::Direct,
            },
        );
        let print_fn = try_get_global(&mut m, b_probe, "print");

        let v_stat = emit(
            &mut m,
            b_probe,
            Op::LoadProp {
                object: unk_obj,
                name: sym_static_tok,
            },
        );
        escaped_static_sink = emit_inst(
            &mut m,
            b_probe,
            Op::Call {
                callee: print_fn,
                this: None,
                args: vec![v_stat],
                kind: CallKind::Direct,
            },
        );

        let v_tj = emit(
            &mut m,
            b_probe,
            Op::LoadProp {
                object: unk_obj,
                name: sym_tj_tok,
            },
        );
        escaped_tojson_sink = emit_inst(
            &mut m,
            b_probe,
            Op::Call {
                callee: print_fn,
                this: None,
                args: vec![v_tj],
                kind: CallKind::Direct,
            },
        );

        let v_dec = emit(
            &mut m,
            b_probe,
            Op::LoadProp {
                object: unk_obj,
                name: sym_decoy_tok,
            },
        );
        decoy_escape_sink = emit_inst(
            &mut m,
            b_probe,
            Op::Call {
                callee: print_fn,
                this: None,
                args: vec![v_dec],
                kind: CallKind::Direct,
            },
        );
        emit_void(&mut m, b_probe, Op::Return { value: None });
    }

    // Helper running `new SendableToJson()` + `JSON.stringify(box_tj)` in a non-main function
    // so upward escape is decided strictly by `to_json_hazard`!
    let (run_stj_fid, b_rstj, _, _) = add_static_fn(
        &mut m,
        cid_a,
        "runSendableToJsonLocal",
        FunctionKind::Function,
        0,
    );
    {
        let layout_arr_stj = push_const(&mut m, Const::ArrayLiteral(Vec::new()));
        let c_aff0_stj = push_const(&mut m, Const::MethodAffiliate(0));
        let c_one_stj = push_const(&mut m, Const::Int32(1));
        let sym_to_json = intern(&mut m, "toJSON");
        let k_tj = push_const(&mut m, Const::String(sym_to_json));
        let v_stj = push_const(&mut m, Const::method_ref(stj_method));
        let stj_members = push_const(
            &mut m,
            Const::ArrayLiteral(vec![k_tj, v_stj, c_aff0_stj, c_one_stj, layout_arr_stj]),
        );
        let stj_cls = emit(
            &mut m,
            b_rstj,
            Op::DefineSendableClass(Box::new(DefineClassData {
                ctor: stj_ctor,
                heritage: None,
                members: stj_members,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );
        let stj_inst = emit(
            &mut m,
            b_rstj,
            Op::Call {
                callee: stj_cls,
                this: None,
                args: Vec::new(),
                kind: CallKind::New,
            },
        );
        let taint = try_get_global(&mut m, b_rstj, "TAINT");
        store_prop(&mut m, b_rstj, stj_inst, sym_tj_tok, taint);
        let json_g = try_get_global(&mut m, b_rstj, "JSON");
        let str_fn = emit(
            &mut m,
            b_rstj,
            Op::LoadProp {
                object: json_g,
                name: sym_stringify,
            },
        );
        let _ = emit(
            &mut m,
            b_rstj,
            Op::Call {
                callee: str_fn,
                this: Some(json_g),
                args: vec![stj_inst],
                kind: CallKind::Dynamic,
            },
        );
        emit_void(&mut m, b_rstj, Op::Return { value: None });
    }

    // 7. Module A `func_main_0`: defines all classes, exports `ExportedSendable` globally,
    //    invokes `ExportedSendable.publishSecret()`, `runSendableToJsonLocal`, `runDecoyLocal`,
    //    `BaseView.create(new ObjectLitView())`, and `HostWebView.bindNativeBridge(...)`.
    let (main_a_fid, b_ma, _, _) =
        add_static_fn(&mut m, cid_a, "func_main_0", FunctionKind::Function, 0);
    m.func_mut(main_a_fid).unwrap().role = FuncRole::ModuleInit;
    m.module_records[0].entry_func = Some(main_a_fid);
    {
        let layout_arr = push_const(&mut m, Const::ArrayLiteral(Vec::new()));
        let c_aff0 = push_const(&mut m, Const::MethodAffiliate(0));
        let c_aff1 = push_const(&mut m, Const::MethodAffiliate(1));
        let c_zero = push_const(&mut m, Const::Int32(0));
        let c_two = push_const(&mut m, Const::Int32(2));

        // `ExportedSendable` (`nonStaticNum = 0`, trailing `layout_arr`).
        let k_pub = push_const(&mut m, Const::String(sym_publish));
        let v_pub = push_const(&mut m, Const::method_ref(publish_fid));
        let exp_members = push_const(
            &mut m,
            Const::ArrayLiteral(vec![k_pub, v_pub, c_aff0, c_zero, layout_arr]),
        );
        let exp_cls = emit(
            &mut m,
            b_ma,
            Op::DefineSendableClass(Box::new(DefineClassData {
                ctor: exp_send_ctor,
                heritage: None,
                members: exp_members,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );
        let s_exp_global = intern(&mut m, "ExportedSendable");
        emit_void(
            &mut m,
            b_ma,
            Op::StoreGlobal {
                name: s_exp_global,
                value: exp_cls,
            },
        );
        let pub_fn = emit(
            &mut m,
            b_ma,
            Op::LoadProp {
                object: exp_cls,
                name: sym_publish,
            },
        );
        let _ = emit(
            &mut m,
            b_ma,
            Op::Call {
                callee: pub_fn,
                this: Some(exp_cls),
                args: Vec::new(),
                kind: CallKind::Dynamic,
            },
        );

        let rstj_ref = load_method_const(&mut m, b_ma, run_stj_fid);
        let _ = emit(
            &mut m,
            b_ma,
            Op::Call {
                callee: rstj_ref,
                this: None,
                args: Vec::new(),
                kind: CallKind::Direct,
            },
        );

        let rdec_ref = load_method_const(&mut m, b_ma, run_decoy_fid);
        let _ = emit(
            &mut m,
            b_ma,
            Op::Call {
                callee: rdec_ref,
                this: None,
                args: Vec::new(),
                kind: CallKind::Direct,
            },
        );

        // `ObjectLitView extends BaseView` (`ObjectLiteral` + 24-hop nested composite metadata).
        let base_view = try_get_global(&mut m, b_ma, "BaseView");
        let k_st = push_const(&mut m, Const::String(sym_state));
        let v_vg = push_const(
            &mut m,
            Const::MethodRef {
                func: view_get,
                kind: LitMethodKind::Getter,
            },
        );
        let v_vs = push_const(
            &mut m,
            Const::MethodRef {
                func: view_set,
                kind: LitMethodKind::Setter,
            },
        );
        let s_va = intern(&mut m, "aboutToAppear");
        let k_va = push_const(&mut m, Const::String(s_va));
        let v_va = push_const(&mut m, Const::method_ref(view_appear));
        let s_vr = intern(&mut m, "initialRender");
        let k_vr = push_const(&mut m, Const::String(s_vr));
        let v_vr = push_const(&mut m, Const::method_ref(view_render));
        let s_view_meta = intern(&mut m, "viewMeta");
        let k_view_meta = push_const(&mut m, Const::String(s_view_meta));
        let c_acc_ph = push_const(&mut m, Const::AccessorPlaceholder);
        let v_view_meta = wrap_nested_composites(&mut m, k_view_meta, c_acc_ph, 24);
        let view_members = push_const(
            &mut m,
            Const::ObjectLiteral(vec![
                ObjectEntry {
                    key: k_st,
                    value: v_vg,
                },
                ObjectEntry {
                    key: k_st,
                    value: v_vs,
                },
                ObjectEntry {
                    key: k_va,
                    value: v_va,
                },
                ObjectEntry {
                    key: k_vr,
                    value: v_vr,
                },
                ObjectEntry {
                    key: k_view_meta,
                    value: v_view_meta,
                },
            ]),
        );
        let view_cls = emit(
            &mut m,
            b_ma,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: view_ctor,
                heritage: Some(base_view),
                members: view_members,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );
        let view_inst = emit(
            &mut m,
            b_ma,
            Op::Call {
                callee: view_cls,
                this: None,
                args: Vec::new(),
                kind: CallKind::New,
            },
        );
        let create_fn = emit(
            &mut m,
            b_ma,
            Op::LoadProp {
                object: base_view,
                name: sym_create,
            },
        );
        let _ = emit(
            &mut m,
            b_ma,
            Op::Call {
                callee: create_fn,
                this: Some(base_view),
                args: vec![view_inst],
                kind: CallKind::Dynamic,
            },
        );

        // `SendableBridge` (trailing `layout_arr`) & `ObjectLitBridge` (`ObjectLiteral` + 40-hop nested composite metadata).
        let s_sb_hit = intern(&mut m, "onSendablePayload");
        let k_sb_hit = push_const(&mut m, Const::String(s_sb_hit));
        let v_sb_hit = push_const(&mut m, Const::method_ref(sbridge_hit_fn));
        let s_sb_cln = intern(&mut m, "unlistedSendable");
        let k_sb_cln = push_const(&mut m, Const::String(s_sb_cln));
        let v_sb_cln = push_const(&mut m, Const::method_ref(sbridge_clean_fn));
        let sb_members = push_const(
            &mut m,
            Const::ArrayLiteral(vec![
                k_sb_hit, v_sb_hit, c_aff1, k_sb_cln, v_sb_cln, c_aff1, c_two, layout_arr,
            ]),
        );
        let sb_cls = emit(
            &mut m,
            b_ma,
            Op::DefineSendableClass(Box::new(DefineClassData {
                ctor: sbridge_ctor,
                heritage: None,
                members: sb_members,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );
        let sb_inst = emit(
            &mut m,
            b_ma,
            Op::Call {
                callee: sb_cls,
                this: None,
                args: Vec::new(),
                kind: CallKind::New,
            },
        );

        let s_ob_hit = intern(&mut m, "onObjPayload");
        let k_ob_hit = push_const(&mut m, Const::String(s_ob_hit));
        let v_ob_hit = push_const(&mut m, Const::method_ref(obridge_hit_fn));
        let s_ob_meta = intern(&mut m, "bridgeMeta");
        let k_ob_meta = push_const(&mut m, Const::String(s_ob_meta));
        let v_ob_meta = wrap_nested_composites(&mut m, k_ob_meta, c_acc_ph, 40);
        let ob_members = push_const(
            &mut m,
            Const::ObjectLiteral(vec![
                ObjectEntry {
                    key: k_ob_hit,
                    value: v_ob_hit,
                },
                ObjectEntry {
                    key: k_ob_meta,
                    value: v_ob_meta,
                },
            ]),
        );
        let ob_cls = emit(
            &mut m,
            b_ma,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: obridge_ctor,
                heritage: None,
                members: ob_members,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );
        let ob_cls_mov = emit(&mut m, b_ma, Op::Mov { src: ob_cls });
        let ob_inst = emit(
            &mut m,
            b_ma,
            Op::Call {
                callee: ob_cls_mov,
                this: None,
                args: Vec::new(),
                kind: CallKind::New,
            },
        );

        let host_wv = try_get_global(&mut m, b_ma, "HostWebView");
        let bind_fn = emit(
            &mut m,
            b_ma,
            Op::LoadProp {
                object: host_wv,
                name: sym_bind_bridge,
            },
        );
        let bridge_name = load_string(&mut m, b_ma, "NativeBridge");
        let sb_list_cid = push_const(&mut m, Const::ArrayLiteral(vec![k_sb_hit]));
        let sb_list = emit(
            &mut m,
            b_ma,
            Op::AllocArray {
                shape: Some(sb_list_cid),
            },
        );
        let _ = emit(
            &mut m,
            b_ma,
            Op::Call {
                callee: bind_fn,
                this: Some(host_wv),
                args: vec![sb_inst, bridge_name, sb_list],
                kind: CallKind::Dynamic,
            },
        );

        let ob_list_cid = push_const(&mut m, Const::ArrayLiteral(vec![k_ob_hit]));
        let ob_list = emit(
            &mut m,
            b_ma,
            Op::AllocArray {
                shape: Some(ob_list_cid),
            },
        );
        let _ = emit(
            &mut m,
            b_ma,
            Op::Call {
                callee: bind_fn,
                this: Some(host_wv),
                args: vec![ob_inst, bridge_name, ob_list],
                kind: CallKind::Dynamic,
            },
        );

        let probe_ref = load_method_const(&mut m, b_ma, probe_b_fid);
        let _ = emit(
            &mut m,
            b_ma,
            Op::Call {
                callee: probe_ref,
                this: None,
                args: Vec::new(),
                kind: CallKind::Direct,
            },
        );
        let _ = Ty::Any;
        emit_void(&mut m, b_ma, Op::Return { value: None });
    }

    let vrep = erek_ir::verify_module(&m);
    assert!(vrep.is_ok(), "invalid IR: {:?}", vrep.errors);

    let model = TestHostModel::new()
        .with_name_rules(Arc::new(BridgeRules))
        .into_arc();
    let cfg = TaintConfig {
        sources: vec![SourceSpec::GlobalLoad {
            name: "TAINT".to_owned(),
        }],
        sinks: vec![SinkSpec::Call {
            name: "print".to_owned(),
        }],
        lifecycle_harness: true,
        platform_model: Some(model),
        ..TaintConfig::default()
    };
    let prepared = PreparedModule::borrowed(&m, &cfg);
    let rep = run_taint_prepared(&prepared, &cfg);
    assert_eq!(rep.alias_rung_used, 2);

    assert!(
        rep.hits.iter().any(|h| h.call == escaped_static_sink),
        "DefineSendableClass static method (`nonStaticNum` fallback + trailing layout) must propagate container escape to `escaped_static_sink`: {:?}",
        rep.hits
    );
    assert!(
        rep.hits.iter().any(|h| h.call == escaped_tojson_sink),
        "DefineSendableClass `toJSON` hazard must mark `JSON.stringify` operand escaped: {:?}",
        rep.hits
    );
    assert!(
        !rep.hits.iter().any(|h| h.call == decoy_escape_sink),
        "`\"toJSON\"` in ArrayLiteral VALUE position must NOT mark `JSON.stringify(decoy)` operand escaped: {:?}",
        rep.hits
    );
    assert!(
        rep.hits.iter().any(|h| h.call == reactive_obj_view_sink),
        "ObjectLiteral BaseView reactive bridge must flow `this.stateMsg = TAINT` to nested closure `this.__stateMsg.get()`: {:?}",
        rep.hits
    );
    assert!(
        rep.hits.iter().any(|h| h.call == send_bridge_hit_sink),
        "DefineSendableClass JSBridge method must be seeded: {:?}",
        rep.hits
    );
    assert!(
        !rep.hits.iter().any(|h| h.call == send_bridge_clean_sink),
        "unlisted DefineSendableClass JSBridge method must stay clean: {:?}",
        rep.hits
    );
    assert!(
        rep.hits.iter().any(|h| h.call == obj_bridge_hit_sink),
        "ObjectLiteral JSBridge method must be seeded: {:?}",
        rep.hits
    );
}
