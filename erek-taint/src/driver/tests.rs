use super::*;
use crate::platform::test_support::{TEST_HOST_CTX_GLOBAL, TEST_HOST_INTENT_GLOBAL, TestHostModel};
use erek_analysis::dataflow::heap::FieldKey;
use erek_analysis::lifecycle::DEFAULT_LIFECYCLE_HARNESS_FUNC;
use erek_ir::consts::Const;
use erek_ir::function::{Block, FunctionData, Inst, Value};
use erek_ir::module::{ClassData, FunctionKind, Modifiers};
use erek_ir::ty::Ty;
use erek_ir::{BlockId, CallKind, ClassId, DefineClassData, ValueDef, ValueId};

fn add_fn(
    m: &mut Module,
    cid: ClassId,
    name: &str,
    kind: FunctionKind,
    num_params: u16,
) -> (FuncId, BlockId, Vec<ValueId>) {
    let sym = m.sym.intern(name);
    let fid = FuncId::new(m.functions.len() as u32);
    let mut fd = FunctionData::new(cid, sym, kind);
    fd.modifiers = Modifiers::PUBLIC.union(Modifiers::STATIC);
    if name == "func_main_0" {
        fd.role = erek_ir::FuncRole::ModuleInit;
    } else if name == "<cctor>" {
        fd.role = erek_ir::FuncRole::ClassStaticInit;
    }
    let bid = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    fd.blocks.push(bid);
    let mut params = Vec::with_capacity(num_params as usize);
    for idx in 0..num_params {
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
    (fid, bid, params)
}

fn emit_val(m: &mut Module, block: BlockId, op: Op) -> ValueId {
    let iid = InstId::new(m.insts.len() as u32);
    let vid = ValueId::new(m.values.len() as u32);
    m.insts.push(Inst {
        op,
        result: Some(vid),
        block,
        loc: None,
    });
    m.values.push(Value {
        def: ValueDef::Inst(iid),
        ty: Ty::Any,
    });
    m.blocks[block.index()].insts.push(iid);
    vid
}

fn emit_void(m: &mut Module, block: BlockId, op: Op) -> InstId {
    let iid = InstId::new(m.insts.len() as u32);
    m.insts.push(Inst {
        op,
        result: None,
        block,
        loc: None,
    });
    m.blocks[block.index()].insts.push(iid);
    iid
}

/// `#73`: Verify `report.hits` sorts strictly by `(call, position, fact, sink)`
/// when multiple distinct `TaintFact`s and matching `SinkSpec`s collide on the
/// exact same `(call, position)`.
#[test]
fn hits_sort_strictly_by_fact_and_sink_at_same_call_and_position() {
    let mut m = Module::new();
    let d_glob = m.sym.intern("L_GLOBAL;");
    let n_glob = m.sym.intern("_GLOBAL");
    let cid = ClassId::new(0);
    m.classes.push(ClassData::new(d_glob, n_glob));

    // Intern `first_prop` before `second_prop` so `Sym(first_prop) < Sym(second_prop)`.
    let sym_first = m.sym.intern("first_prop");
    let sym_second = m.sym.intern("second_prop");
    assert!(sym_first < sym_second);

    // Internal sink body named `"alpha_sink"` loaded via `LoadConst(MethodRef)` and
    // stored on `globalThis.zeta_sink` so callee-name resolution yields BOTH
    // `"zeta_sink"` and `"alpha_sink"` at the exact same call site.
    let (sink_fn, b_sink, _) = add_fn(&mut m, cid, "alpha_sink", FunctionKind::Function, 4);
    emit_void(&mut m, b_sink, Op::Return { value: None });

    let (_main_fn, b_main, _) = add_fn(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    let src_sym = m.sym.intern("TAINT_SRC");
    let taint = emit_val(
        &mut m,
        b_main,
        Op::TryGetGlobal {
            name: src_sym,
            default: None,
        },
    );
    let empty_shape = m.consts.push_object([]);
    let obj = emit_val(&mut m, b_main, Op::AllocObject { shape: empty_shape });

    // Store `second_prop` FIRST and `first_prop` SECOND so solver arrival order
    // at the sink is `[second_prop, first_prop]` (`fact[0] > fact[1]` prior to sort).
    emit_void(
        &mut m,
        b_main,
        Op::StoreProp {
            object: obj,
            name: sym_second,
            value: taint,
        },
    );
    emit_void(
        &mut m,
        b_main,
        Op::StoreProp {
            object: obj,
            name: sym_first,
            value: taint,
        },
    );

    let zeta_sym = m.sym.intern("zeta_sink");
    let sink_ref_cid = m.consts.push(Const::method_ref(sink_fn));
    let sink_ref_v = emit_val(&mut m, b_main, Op::LoadConst(sink_ref_cid));
    emit_void(
        &mut m,
        b_main,
        Op::StoreGlobal {
            name: zeta_sym,
            value: sink_ref_v,
        },
    );
    let dyn_callee = emit_val(
        &mut m,
        b_main,
        Op::TryGetGlobal {
            name: zeta_sym,
            default: None,
        },
    );
    // Phi merges `dyn_callee` (`TryGetGlobal("zeta_sink")`) and `sink_ref_v` (`alpha_sink`)
    // in a straight-line block? Simpler: call `sink_ref_v` directly while registering
    // duplicate/distinct sinks? Better: `DefineClass` / `TryGetGlobal`: a direct call to
    // `dyn_callee` when `Rung2` resolves `StoreGlobal`? Let's pass `sink_ref_v` via `Mov`
    // or test two `SinkSpec::Call`s matching `"console.log"` vs `"Console.log"` or
    // `TryGetGlobal("zeta_sink")` resolved via module var!
    let _ = dyn_callee;
    let mod_slot = 0u32;
    emit_void(
        &mut m,
        b_main,
        Op::StoreModuleVar {
            index: mod_slot,
            value: sink_ref_v,
        },
    );
    // Calling `sink_ref_v` directly resolves `FunctionData::name` == `"alpha_sink"`;
    // calling a `LoadProp` on `TryGetGlobal("zeta_ns")` that PTA resolves to `sink_fn`
    // yields BOTH `"zeta_ns.run"` (from global load chain) and `"alpha_sink"` (from
    // resolved callee `FunctionData::name`)!
    let ns_sym = m.sym.intern("zeta_ns");
    let run_sym = m.sym.intern("run");
    let ns_obj = emit_val(&mut m, b_main, Op::AllocObject { shape: empty_shape });
    emit_void(
        &mut m,
        b_main,
        Op::StoreProp {
            object: ns_obj,
            name: run_sym,
            value: sink_ref_v,
        },
    );
    emit_void(
        &mut m,
        b_main,
        Op::StoreGlobal {
            name: ns_sym,
            value: ns_obj,
        },
    );
    let ns_loaded = emit_val(
        &mut m,
        b_main,
        Op::TryGetGlobal {
            name: ns_sym,
            default: None,
        },
    );
    let callee_v = emit_val(
        &mut m,
        b_main,
        Op::LoadProp {
            object: ns_loaded,
            name: run_sym,
        },
    );
    let sink_call = InstId::new(m.insts.len() as u32);
    let _ = emit_val(
        &mut m,
        b_main,
        Op::Call {
            callee: callee_v,
            this: Some(ns_loaded),
            args: vec![obj],
            kind: CallKind::Dynamic,
        },
    );
    emit_void(&mut m, b_main, Op::Return { value: None });

    let cfg = TaintConfig {
        sources: vec![SourceSpec::GlobalLoad {
            name: "TAINT_SRC".to_owned(),
        }],
        // Intentionally list `"zeta_ns.run"` BEFORE `"alpha_sink"`.
        sinks: vec![
            SinkSpec::Call {
                name: "zeta_ns.run".to_owned(),
            },
            SinkSpec::Call {
                name: "alpha_sink".to_owned(),
            },
        ],
        lifecycle_harness: false,
        ..TaintConfig::default()
    };

    let rep = run_taint(&m, &cfg);
    let arg0_hits: Vec<&SinkHit> = rep
        .hits
        .iter()
        .filter(|h| h.call == sink_call && h.position == "arg 0")
        .collect();
    assert!(
        arg0_hits.len() >= 4,
        "expected >= 4 hits (2 field facts x 2 sink names), got {}",
        arg0_hits.len()
    );
    for pair in arg0_hits.windows(2) {
        let lhs = (
            pair[0].call,
            &pair[0].position,
            &pair[0].fact,
            &pair[0].sink,
        );
        let rhs = (
            pair[1].call,
            &pair[1].position,
            &pair[1].fact,
            &pair[1].sink,
        );
        assert!(
            lhs <= rhs,
            "SinkHit slice must be strictly sorted by (call, position, fact, sink): {lhs:?} > {rhs:?}"
        );
    }
    // Verify `sym_first` appears strictly before `sym_second` among field-bearing hits,
    // and `"alpha_sink"` appears before `"zeta_ns.run"` for identical facts.
    let named_hits: Vec<(erek_ir::Sym, &str)> = arg0_hits
        .iter()
        .filter_map(|h| match h.fact.fields.elements() {
            [FieldKey::Named(s)] => Some((*s, h.sink.as_str())),
            _ => None,
        })
        .collect();
    assert!(named_hits.contains(&(sym_first, "alpha_sink")));
    assert!(named_hits.contains(&(sym_first, "zeta_ns.run")));
    assert!(named_hits.contains(&(sym_second, "alpha_sink")));
    assert!(named_hits.contains(&(sym_second, "zeta_ns.run")));
    for w in named_hits.windows(2) {
        assert!(w[0] <= w[1], "unsorted (field_sym, sink): {w:?}");
    }
}

/// `#71`, `#74` & `#166`: HostAbility module WITHOUT `"context"` pre-interned in `module.sym`:
/// `PreparedModule::owned` synthesizes the harness in-place, retains the `module.sym`
/// reverse index while dropping `module.consts`'s deduplication index, resolves
/// `"context"` without `<sym N>`, and matches `run_taint(&orig, &cfg)`.
#[test]
fn prepared_module_owned_and_borrowed_preserve_harness_context_sym_and_parity() {
    let mut m = Module::new();
    let d_glob = m.sym.intern("L_GLOBAL;");
    let n_glob = m.sym.intern("_GLOBAL");
    let cid = ClassId::new(0);
    m.classes.push(ClassData::new(d_glob, n_glob));

    let (ctor, b_ctor, _) = add_fn(&mut m, cid, "EntryAbility", FunctionKind::Constructor, 3);
    emit_void(&mut m, b_ctor, Op::Return { value: None });

    // `onCreate(this, intent)` forwards `this` (whose `.context` slot is initialized
    // by `__erek_lifecycle_harness__`) directly to `sink(this)` WITHOUT mentioning `"context"`!
    let (on_create, b_oc, p_oc) = add_fn(&mut m, cid, "onCreate", FunctionKind::Function, 5);
    let s_sink = m.sym.intern("sink");
    let sink_callee = emit_val(
        &mut m,
        b_oc,
        Op::TryGetGlobal {
            name: s_sink,
            default: None,
        },
    );
    let _ = emit_val(
        &mut m,
        b_oc,
        Op::Call {
            callee: sink_callee,
            this: None,
            args: vec![p_oc[2]],
            kind: CallKind::Direct,
        },
    );
    emit_void(&mut m, b_oc, Op::Return { value: None });

    let (_main_fn, b_main, _) = add_fn(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    let s_host_ab = m.sym.intern("HostAbility");
    let host_ab = emit_val(
        &mut m,
        b_main,
        Op::TryGetGlobal {
            name: s_host_ab,
            default: None,
        },
    );
    let s_oc = m.sym.intern("onCreate");
    let c_oc_name = m.consts.push(Const::String(s_oc));
    let c_oc_ref = m.consts.push(Const::method_ref(on_create));
    let c_aff = m.consts.push(Const::MethodAffiliate(2));
    let c_cnt = m.consts.push(Const::Int32(1));
    let members = m.consts.push_array(vec![c_oc_name, c_oc_ref, c_aff, c_cnt]);
    let _ = emit_val(
        &mut m,
        b_main,
        Op::DefineClass(Box::new(DefineClassData {
            ctor,
            heritage: Some(host_ab),
            members,
            member_attrs: Vec::new(),
            count: 1,
        })),
    );
    emit_void(&mut m, b_main, Op::Return { value: None });

    // Precondition: `"context"` is NOT interned in `m.sym` prior to preparation!
    assert_eq!(m.sym.get("context"), None);

    let cfg = TaintConfig {
        sources: vec![SourceSpec::GlobalLoad {
            name: TEST_HOST_CTX_GLOBAL.to_owned(),
        }],
        sinks: vec![SinkSpec::Call {
            name: "sink".to_owned(),
        }],
        lifecycle_harness: true,
        platform_model: Some(TestHostModel::arc()),
        ..TaintConfig::default()
    };

    let orig_rep = run_taint(&m, &cfg);
    let borrowed_prep = PreparedModule::borrowed(&m, &cfg);
    let borrowed_rep = run_taint_prepared(&borrowed_prep, &cfg);

    let owned_prep = PreparedModule::owned(m.clone(), &cfg);
    assert!(owned_prep.harness().and_then(|h| h.func).is_some());
    assert!(owned_prep.module().sym.has_index());
    assert!(!owned_prep.module().consts.has_index());
    let owned_rep = run_taint_prepared(&owned_prep, &cfg);

    assert!(
        !owned_rep.hits.is_empty(),
        "expected tainted this.context hit"
    );
    assert_eq!(owned_rep.hits, orig_rep.hits);
    assert_eq!(owned_rep.hits, borrowed_rep.hits);
    assert_eq!(owned_rep.path_edges, orig_rep.path_edges);
    assert_eq!(owned_rep.alias_rung_used, orig_rep.alias_rung_used);

    let mut saw_context_field = false;
    for hit in &owned_rep.hits {
        for key in hit.fact.fields.elements() {
            if let FieldKey::Named(sym) = key {
                let resolved_owned = owned_prep.module().sym.resolve(*sym);
                let resolved_borrowed = borrowed_prep.module().sym.resolve(*sym);
                assert!(
                    resolved_owned.is_some(),
                    "Sym {sym:?} must resolve on PreparedModule::module() (no <sym N>)"
                );
                assert_eq!(resolved_owned, resolved_borrowed);
                if resolved_owned == Some("context") {
                    saw_context_field = true;
                }
            }
        }
    }
    assert!(
        saw_context_field,
        "expected TaintFact carrying harness-interned `.context` field"
    );

    // Also verify `PreparedModule::borrowed` on a plain single-record module does ZERO clone.
    let mut plain = Module::new();
    let pd = plain.sym.intern("L_GLOBAL;");
    let pn = plain.sym.intern("_GLOBAL");
    plain.classes.push(ClassData::new(pd, pn));
    let (_, pb, _) = add_fn(
        &mut plain,
        ClassId::new(0),
        "func_main_0",
        FunctionKind::Function,
        3,
    );
    emit_void(&mut plain, pb, Op::Return { value: None });
    let plain_prep = PreparedModule::borrowed(&plain, &cfg);
    assert!(plain_prep.harness().is_some_and(|h| h.func.is_none()));
    assert!(
        std::ptr::eq(plain_prep.module(), &plain),
        "PreparedModule::borrowed must borrow in-place when !plan.needs_harness()"
    );
}

/// `#75`: A user function literally named `"__erek_lifecycle_harness__"` must never be
/// suppressed or scrubbed, both standalone and alongside a genuine synthesized
/// HostAbility lifecycle harness.
#[test]
fn decoy_user_func_named_lifecycle_harness_is_never_suppressed_or_scrubbed() {
    let build_module = |with_real_ability: bool| -> (Module, FuncId) {
        let mut m = Module::new();
        let d_glob = m.sym.intern("L_GLOBAL;");
        let n_glob = m.sym.intern("_GLOBAL");
        let cid = ClassId::new(0);
        m.classes.push(ClassData::new(d_glob, n_glob));

        // User decoy function literally named `"__erek_lifecycle_harness__"` reading a global
        // source AND forwarding to `sink`.
        let (decoy_fn, b_decoy, _) = add_fn(
            &mut m,
            cid,
            DEFAULT_LIFECYCLE_HARNESS_FUNC,
            FunctionKind::Function,
            3,
        );
        let s_src = m.sym.intern("USER_SECRET");
        let s_sink = m.sym.intern("sink");
        let secret = emit_val(
            &mut m,
            b_decoy,
            Op::TryGetGlobal {
                name: s_src,
                default: None,
            },
        );
        let sink_fn = emit_val(
            &mut m,
            b_decoy,
            Op::TryGetGlobal {
                name: s_sink,
                default: None,
            },
        );
        let _ = emit_val(
            &mut m,
            b_decoy,
            Op::Call {
                callee: sink_fn,
                this: None,
                args: vec![secret],
                kind: CallKind::Direct,
            },
        );
        emit_void(&mut m, b_decoy, Op::Return { value: None });

        if with_real_ability {
            let (ctor, b_ctor, _) =
                add_fn(&mut m, cid, "RealAbility", FunctionKind::Constructor, 3);
            emit_void(&mut m, b_ctor, Op::Return { value: None });

            let (on_create, b_oc, p_oc) =
                add_fn(&mut m, cid, "onCreate", FunctionKind::Function, 5);
            let sink_oc = emit_val(
                &mut m,
                b_oc,
                Op::TryGetGlobal {
                    name: s_sink,
                    default: None,
                },
            );
            let _ = emit_val(
                &mut m,
                b_oc,
                Op::Call {
                    callee: sink_oc,
                    this: None,
                    args: vec![p_oc[3]],
                    kind: CallKind::Direct,
                },
            );
            emit_void(&mut m, b_oc, Op::Return { value: None });

            let (_main_fn, b_main, _) =
                add_fn(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
            let s_host_ab = m.sym.intern("HostAbility");
            let host_ab = emit_val(
                &mut m,
                b_main,
                Op::TryGetGlobal {
                    name: s_host_ab,
                    default: None,
                },
            );
            let s_oc = m.sym.intern("onCreate");
            let c_oc_name = m.consts.push(Const::String(s_oc));
            let c_oc_ref = m.consts.push(Const::method_ref(on_create));
            let c_aff = m.consts.push(Const::MethodAffiliate(2));
            let c_cnt = m.consts.push(Const::Int32(1));
            let members = m.consts.push_array(vec![c_oc_name, c_oc_ref, c_aff, c_cnt]);
            let _ = emit_val(
                &mut m,
                b_main,
                Op::DefineClass(Box::new(DefineClassData {
                    ctor,
                    heritage: Some(host_ab),
                    members,
                    member_attrs: Vec::new(),
                    count: 1,
                })),
            );
            // Invoke user's decoy `__erek_lifecycle_harness__` from `func_main_0`.
            let decoy_ref_cid = m.consts.push(Const::method_ref(decoy_fn));
            let decoy_callee = emit_val(&mut m, b_main, Op::LoadConst(decoy_ref_cid));
            let _ = emit_val(
                &mut m,
                b_main,
                Op::Call {
                    callee: decoy_callee,
                    this: None,
                    args: Vec::new(),
                    kind: CallKind::Direct,
                },
            );
            emit_void(&mut m, b_main, Op::Return { value: None });
        } else {
            let (_main_fn, b_main, _) =
                add_fn(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
            let decoy_ref_cid = m.consts.push(Const::method_ref(decoy_fn));
            let decoy_callee = emit_val(&mut m, b_main, Op::LoadConst(decoy_ref_cid));
            let _ = emit_val(
                &mut m,
                b_main,
                Op::Call {
                    callee: decoy_callee,
                    this: None,
                    args: Vec::new(),
                    kind: CallKind::Direct,
                },
            );
            emit_void(&mut m, b_main, Op::Return { value: None });
        }

        (m, decoy_fn)
    };

    let cfg = TaintConfig {
        sources: vec![
            SourceSpec::GlobalLoad {
                name: "USER_SECRET".to_owned(),
            },
            SourceSpec::GlobalLoad {
                name: TEST_HOST_INTENT_GLOBAL.to_owned(),
            },
        ],
        sinks: vec![SinkSpec::Call {
            name: "sink".to_owned(),
        }],
        lifecycle_harness: true,
        platform_model: Some(TestHostModel::arc()),
        ..TaintConfig::default()
    };

    // 1. Standalone module with decoy `"__erek_lifecycle_harness__"`.
    let (m_standalone, decoy_standalone) = build_module(false);
    let prep_standalone = PreparedModule::owned(m_standalone, &cfg);
    assert!(prep_standalone.harness().is_some_and(|h| h.func.is_none()));
    let rep_standalone = run_taint_prepared(&prep_standalone, &cfg);
    assert!(
        rep_standalone
            .hits
            .iter()
            .any(|h| h.seed.0 == decoy_standalone),
        "standalone decoy __erek_lifecycle_harness__ hit must not be suppressed: {:?}",
        rep_standalone.hits
    );

    // 2. Module with BOTH user decoy `"__erek_lifecycle_harness__"` AND a real Ability
    //    (so a genuine synthetic harness is ALSO synthesized at `FuncId(base_funcs)`).
    let (m_both, decoy_both) = build_module(true);
    let prep_both = PreparedModule::owned(m_both, &cfg);
    let synth_fid = prep_both
        .harness()
        .and_then(|h| h.func)
        .expect("genuine harness synthesized");
    assert_ne!(synth_fid, decoy_both);
    let rep_both = run_taint_prepared(&prep_both, &cfg);
    assert!(
        rep_both.hits.iter().any(|h| h.seed.0 == decoy_both),
        "user decoy __erek_lifecycle_harness__ hit must survive alongside synthetic harness: {:?}",
        rep_both.hits
    );
    assert!(
        rep_both.hits.len() >= 2,
        "both decoy USER_SECRET flow and Ability onCreate(intent) flow must fire"
    );
    assert!(
        rep_both.hits.iter().all(|h| h.seed.0 != synth_fid),
        "synthetic harness FuncId must still be scrubbed from user-facing seeds"
    );
}

#[test]
fn local_new_lex_env_does_not_leak_across_harness_or_shared_base_caller() {
    use erek_ir::LexEnvKind;
    use erek_ir::module::{EsModule, ExportDecl};

    let mut m = Module::new();
    let rec_sym = m.sym.intern("Lpages;");
    let mut cls_rec = ClassData::new(rec_sym, rec_sym);
    cls_rec.role = erek_ir::ClassRole::ModuleRecord;
    let ds_exp = m.sym.intern("sharedDs");
    let cid = ClassId::new(0);
    m.classes.push(cls_rec);
    m.add_module_record(erek_ir::ModuleRecord {
        name: rec_sym,
        owner_class: Some(cid),
        entry_func: None,
        kind: erek_ir::ModuleRecordKind::Esm(EsModule {
            module_requests: Vec::new(),
            imports: Vec::new(),
            exports: vec![ExportDecl::Local {
                local_name: ds_exp,
                export_name: ds_exp,
            }],
        }),
    });

    let s_secret = m.sym.intern("SECRET_SRC");
    let s_sink = m.sym.intern("sink");
    let s_load = m.sym.intern("loadData");
    let s_reload = m.sym.intern("reload");
    let s_for_each = m.sym.intern("forEach");

    // `BaseDataSource.reload(this)` -> `this.loadData()` (shared polymorphic caller of A and B).
    let (base_ctor, b_base_ctor, _) =
        add_fn(&mut m, cid, "BaseDataSource", FunctionKind::Constructor, 3);
    emit_void(&mut m, b_base_ctor, Op::Return { value: None });

    let (reload_fn, b_reload, p_reload) = add_fn(&mut m, cid, "reload", FunctionKind::Function, 3);
    let ld_callee = emit_val(
        &mut m,
        b_reload,
        Op::LoadProp {
            object: p_reload[2],
            name: s_load,
        },
    );
    let _ = emit_val(
        &mut m,
        b_reload,
        Op::Call {
            callee: ld_callee,
            this: Some(p_reload[2]),
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );
    emit_void(&mut m, b_reload, Op::Return { value: None });

    // Local synchronous arrow callback inside `SmartAlbumDataSource.loadData` reading `slot 1` (no sink).
    let (local_arrow, b_arrow, _) = add_fn(&mut m, cid, "smartLocalArrow", FunctionKind::Arrow, 4);
    let _ = emit_val(
        &mut m,
        b_arrow,
        Op::GetLexVar {
            env: erek_ir::EnvBase::Current,
            level: 0,
            slot: 1,
            kind: LexEnvKind::Plain,
        },
    );
    emit_void(&mut m, b_arrow, Op::Return { value: None });

    // `SmartAlbumDataSource.loadData` (`A`): async method with local `NewLexEnv` + `PutLexVar(0, 1, secret)`
    // + synchronous `arr.forEach(local_arrow)` reading `slot 1`.
    let (ctor_a, b_ctor_a, _) = add_fn(
        &mut m,
        cid,
        "SmartAlbumDataSource",
        FunctionKind::Constructor,
        3,
    );
    emit_void(&mut m, b_ctor_a, Op::Return { value: None });

    let (load_a, b_load_a, _) = add_fn(&mut m, cid, "loadDataA", FunctionKind::Async, 3);
    let _ = emit_val(&mut m, b_load_a, Op::AsyncFunctionEnter);
    let _ = emit_val(
        &mut m,
        b_load_a,
        Op::NewLexEnv {
            parent: erek_ir::EnvBase::Current,
            num_vars: 2,
            kind: LexEnvKind::Plain,
        },
    );
    let secret_val = emit_val(
        &mut m,
        b_load_a,
        Op::TryGetGlobal {
            name: s_secret,
            default: None,
        },
    );
    emit_void(
        &mut m,
        b_load_a,
        Op::PutLexVar {
            env: erek_ir::EnvBase::Current,
            level: 0,
            slot: 1,
            value: secret_val,
            kind: LexEnvKind::Plain,
        },
    );
    let empty_arr_lit = m.consts.push_array(Vec::new());
    let arr_v = emit_val(
        &mut m,
        b_load_a,
        Op::AllocArray {
            shape: Some(empty_arr_lit),
        },
    );
    let fe_callee = emit_val(
        &mut m,
        b_load_a,
        Op::LoadProp {
            object: arr_v,
            name: s_for_each,
        },
    );
    let arrow_v = emit_val(
        &mut m,
        b_load_a,
        Op::DefineFunc {
            body: local_arrow,
            env: erek_ir::EnvBase::Current,
            captures: Vec::new(),
            length: 1,
        },
    );
    let _ = emit_val(
        &mut m,
        b_load_a,
        Op::Call {
            callee: fe_callee,
            this: Some(arr_v),
            args: vec![arrow_v],
            kind: CallKind::Dynamic,
        },
    );
    emit_void(&mut m, b_load_a, Op::Return { value: None });

    // `MoreAlbumsDataSource.loadData` (`B`, in the SAME ES module record `cid` and sharing `reload`!):
    // reads imprecise `slot 0` (slot mismatch!) AND its own local `NewLexEnv` `slot 1`, passing both to `sink`.
    let (ctor_b, b_ctor_b, _) = add_fn(
        &mut m,
        cid,
        "MoreAlbumsDataSource",
        FunctionKind::Constructor,
        3,
    );
    emit_void(&mut m, b_ctor_b, Op::Return { value: None });

    let (load_b, b_load_b, _) = add_fn(&mut m, cid, "loadDataB", FunctionKind::Async, 3);
    let imp_slot0 = emit_val(
        &mut m,
        b_load_b,
        Op::GetLexVar {
            env: erek_ir::EnvBase::Current,
            level: 0,
            slot: 0,
            kind: LexEnvKind::Plain,
        },
    );
    let _ = emit_val(
        &mut m,
        b_load_b,
        Op::NewLexEnv {
            parent: erek_ir::EnvBase::Current,
            num_vars: 2,
            kind: LexEnvKind::Plain,
        },
    );
    let own_slot1 = emit_val(
        &mut m,
        b_load_b,
        Op::GetLexVar {
            env: erek_ir::EnvBase::Current,
            level: 0,
            slot: 1,
            kind: LexEnvKind::Plain,
        },
    );
    let sink_b = emit_val(
        &mut m,
        b_load_b,
        Op::TryGetGlobal {
            name: s_sink,
            default: None,
        },
    );
    let _ = emit_val(
        &mut m,
        b_load_b,
        Op::Call {
            callee: sink_b,
            this: None,
            args: vec![imp_slot0, own_slot1],
            kind: CallKind::Direct,
        },
    );
    emit_void(&mut m, b_load_b, Op::Return { value: None });

    // Two `BaseView` components `CompA` and `CompB` dispatched by `__erek_lifecycle_harness__`.
    let (comp_a_ctor, b_ca_ctor, _) = add_fn(&mut m, cid, "CompA", FunctionKind::Constructor, 3);
    emit_void(&mut m, b_ca_ctor, Op::Return { value: None });
    let (comp_a_appear, b_ca_app, _) =
        add_fn(&mut m, cid, "aboutToAppearA", FunctionKind::Function, 3);
    let cls_a_mod = emit_val(
        &mut m,
        b_ca_app,
        Op::LoadModuleVar {
            index: 0,
            kind: erek_ir::ModuleVarKind::Local,
        },
    );
    let ds_a = emit_val(
        &mut m,
        b_ca_app,
        Op::Call {
            callee: cls_a_mod,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
    );
    let rel_a = emit_val(
        &mut m,
        b_ca_app,
        Op::LoadProp {
            object: ds_a,
            name: s_reload,
        },
    );
    let _ = emit_val(
        &mut m,
        b_ca_app,
        Op::Call {
            callee: rel_a,
            this: Some(ds_a),
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );
    emit_void(&mut m, b_ca_app, Op::Return { value: None });

    let (comp_b_ctor, b_cb_ctor, _) = add_fn(&mut m, cid, "CompB", FunctionKind::Constructor, 3);
    emit_void(&mut m, b_cb_ctor, Op::Return { value: None });
    let (comp_b_appear, b_cb_app, _) =
        add_fn(&mut m, cid, "aboutToAppearB", FunctionKind::Function, 3);
    let cls_b_mod = emit_val(
        &mut m,
        b_cb_app,
        Op::LoadModuleVar {
            index: 1,
            kind: erek_ir::ModuleVarKind::Local,
        },
    );
    let ds_b = emit_val(
        &mut m,
        b_cb_app,
        Op::Call {
            callee: cls_b_mod,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
    );
    let rel_b = emit_val(
        &mut m,
        b_cb_app,
        Op::LoadProp {
            object: ds_b,
            name: s_reload,
        },
    );
    let _ = emit_val(
        &mut m,
        b_cb_app,
        Op::Call {
            callee: rel_b,
            this: Some(ds_b),
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );
    emit_void(&mut m, b_cb_app, Op::Return { value: None });

    // `func_main_0`: defines `BaseDataSource`, `SmartAlbumDataSource`, `MoreAlbumsDataSource`, `CompA`, `CompB`.
    let (_main_fn, b_main, _) = add_fn(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    let push_single_method_members =
        |m: &mut Module, method_sym: erek_ir::Sym, method_fid: FuncId| -> erek_ir::ConstId {
            let c_name = m.consts.push(Const::String(method_sym));
            let c_ref = m.consts.push(Const::method_ref(method_fid));
            let c_aff = m.consts.push(Const::MethodAffiliate(2));
            let c_cnt = m.consts.push(Const::Int32(1));
            m.consts.push_array(vec![c_name, c_ref, c_aff, c_cnt])
        };
    let base_members = push_single_method_members(&mut m, s_reload, reload_fn);
    let base_cls_v = emit_val(
        &mut m,
        b_main,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: base_ctor,
            heritage: None,
            members: base_members,
            member_attrs: Vec::new(),
            count: 1,
        })),
    );
    let a_members = push_single_method_members(&mut m, s_load, load_a);
    let cls_a_v = emit_val(
        &mut m,
        b_main,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: ctor_a,
            heritage: Some(base_cls_v),
            members: a_members,
            member_attrs: Vec::new(),
            count: 1,
        })),
    );
    emit_void(
        &mut m,
        b_main,
        Op::StoreModuleVar {
            index: 0,
            value: cls_a_v,
        },
    );
    let b_members = push_single_method_members(&mut m, s_load, load_b);
    let cls_b_v = emit_val(
        &mut m,
        b_main,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: ctor_b,
            heritage: Some(base_cls_v),
            members: b_members,
            member_attrs: Vec::new(),
            count: 1,
        })),
    );
    emit_void(
        &mut m,
        b_main,
        Op::StoreModuleVar {
            index: 1,
            value: cls_b_v,
        },
    );

    let s_base_view = m.sym.intern("BaseView");
    let s_about = m.sym.intern("aboutToAppear");
    let base_view_v = emit_val(
        &mut m,
        b_main,
        Op::TryGetGlobal {
            name: s_base_view,
            default: None,
        },
    );
    let ca_members = push_single_method_members(&mut m, s_about, comp_a_appear);
    let _ = emit_val(
        &mut m,
        b_main,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: comp_a_ctor,
            heritage: Some(base_view_v),
            members: ca_members,
            member_attrs: Vec::new(),
            count: 1,
        })),
    );
    let cb_members = push_single_method_members(&mut m, s_about, comp_b_appear);
    let _ = emit_val(
        &mut m,
        b_main,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: comp_b_ctor,
            heritage: Some(base_view_v),
            members: cb_members,
            member_attrs: Vec::new(),
            count: 1,
        })),
    );
    emit_void(&mut m, b_main, Op::Return { value: None });

    let cfg = TaintConfig {
        sources: vec![SourceSpec::GlobalLoad {
            name: "SECRET_SRC".to_owned(),
        }],
        sinks: vec![SinkSpec::Call {
            name: "sink".to_owned(),
        }],
        lifecycle_harness: true,
        platform_model: Some(TestHostModel::arc()),
        ..TaintConfig::default()
    };
    let rep = run_taint(&m, &cfg);
    assert_eq!(rep.alias_rung_used, 2);
    assert!(
        rep.hits.is_empty(),
        "function-local NewLexEnv in A.loadData must NOT leak to B.loadData: {:?}",
        rep.hits
    );
}

#[test]
fn escaped_lex_env_closures_on_global_module_var_this_and_loop_reentry_reach_sink() {
    use erek_ir::module::{EsModule, ExportDecl, ImportDecl, ModuleRequest};
    use erek_ir::{LexEnvKind, ModuleVarKind};

    #[derive(Clone, Copy)]
    enum EscapeMode {
        Global,
        ModuleVar,
        ComponentThis,
        LoopReentry,
    }

    let run_case = |mode: EscapeMode| -> TaintReport {
        let mut m = Module::new();
        let a_sym = m.sym.intern("LcompA;");
        let b_sym = m.sym.intern("LcompB;");
        let a_req = m.sym.intern("./compA");
        let exp_cb_sym = m.sym.intern("exportedCb");

        let mut cls_a = ClassData::new(a_sym, a_sym);
        cls_a.role = erek_ir::ClassRole::ModuleRecord;
        let cid_a = ClassId::new(0);
        m.classes.push(cls_a);
        m.add_module_record(erek_ir::ModuleRecord {
            name: a_sym,
            owner_class: Some(cid_a),
            entry_func: None,
            kind: erek_ir::ModuleRecordKind::Esm(EsModule {
                module_requests: Vec::new(),
                imports: Vec::new(),
                exports: vec![ExportDecl::Local {
                    local_name: exp_cb_sym,
                    export_name: exp_cb_sym,
                }],
            }),
        });

        let mut cls_b = ClassData::new(b_sym, b_sym);
        cls_b.role = erek_ir::ClassRole::ModuleRecord;
        let cid_b = ClassId::new(1);
        m.classes.push(cls_b);
        m.add_module_record(erek_ir::ModuleRecord {
            name: b_sym,
            owner_class: Some(cid_b),
            entry_func: None,
            kind: erek_ir::ModuleRecordKind::Esm(EsModule {
                module_requests: vec![ModuleRequest {
                    specifier: a_req,
                    lazy: false,
                }],
                imports: vec![ImportDecl::Regular {
                    module_request: a_req,
                    import_name: exp_cb_sym,
                    local_name: exp_cb_sym,
                }],
                exports: Vec::new(),
            }),
        });

        let s_secret = m.sym.intern("SECRET_SRC");
        let s_sink_a = m.sym.intern("sink_a");
        let s_sink_b = m.sym.intern("sink_b");
        let s_gcb = m.sym.intern("gCb");
        let s_saved = m.sym.intern("savedCb");
        let s_about = m.sym.intern("aboutToAppear");
        let s_render = m.sym.intern("initialRender");
        let s_show = m.sym.intern("onPageShow");
        let s_base_view = m.sym.intern("BaseView");

        // Escaped bare `DefineFunc` closure in `cid_a` capturing `slot 1` -> `sink_a(v)`.
        let (esc_cb_a, b_esc_a, _) = add_fn(&mut m, cid_a, "escapedCbA", FunctionKind::Arrow, 3);
        let cap_v = emit_val(
            &mut m,
            b_esc_a,
            Op::GetLexVar {
                env: erek_ir::EnvBase::Current,
                level: 0,
                slot: 1,
                kind: LexEnvKind::Plain,
            },
        );
        let sink_a_fn = emit_val(
            &mut m,
            b_esc_a,
            Op::TryGetGlobal {
                name: s_sink_a,
                default: None,
            },
        );
        let _ = emit_val(
            &mut m,
            b_esc_a,
            Op::Call {
                callee: sink_a_fn,
                this: None,
                args: vec![cap_v],
                kind: CallKind::Direct,
            },
        );
        emit_void(&mut m, b_esc_a, Op::Return { value: None });

        // Clean closure in `cid_b` -> `sink_b("clean")` for `ComponentThis` negative control.
        let (clean_cb_b, b_clean_b, _) = add_fn(&mut m, cid_b, "cleanCbB", FunctionKind::Arrow, 3);
        let s_clean = m.sym.intern("clean");
        let c_clean = m.consts.push(Const::String(s_clean));
        let v_clean = emit_val(&mut m, b_clean_b, Op::LoadConst(c_clean));
        let sink_b_fn = emit_val(
            &mut m,
            b_clean_b,
            Op::TryGetGlobal {
                name: s_sink_b,
                default: None,
            },
        );
        let _ = emit_val(
            &mut m,
            b_clean_b,
            Op::Call {
                callee: sink_b_fn,
                this: None,
                args: vec![v_clean],
                kind: CallKind::Direct,
            },
        );
        emit_void(&mut m, b_clean_b, Op::Return { value: None });

        let (ca_ctor, b_ca_ctor, _) = add_fn(&mut m, cid_a, "CompA", FunctionKind::Constructor, 3);
        emit_void(&mut m, b_ca_ctor, Op::Return { value: None });
        let (ca_method, b_ca_m, p_ca_m) =
            add_fn(&mut m, cid_a, "methodA", FunctionKind::Function, 3);
        if matches!(mode, EscapeMode::LoopReentry) {
            // Re-entering `owner` in harness loop invokes `globalThis.gCb()` BEFORE allocating fresh env!
            let prev_cb = emit_val(
                &mut m,
                b_ca_m,
                Op::TryGetGlobal {
                    name: s_gcb,
                    default: None,
                },
            );
            let _ = emit_val(
                &mut m,
                b_ca_m,
                Op::Call {
                    callee: prev_cb,
                    this: None,
                    args: Vec::new(),
                    kind: CallKind::Dynamic,
                },
            );
        }
        let _ = emit_val(
            &mut m,
            b_ca_m,
            Op::NewLexEnv {
                parent: erek_ir::EnvBase::Current,
                num_vars: 2,
                kind: LexEnvKind::Plain,
            },
        );
        let secret = emit_val(
            &mut m,
            b_ca_m,
            Op::TryGetGlobal {
                name: s_secret,
                default: None,
            },
        );
        emit_void(
            &mut m,
            b_ca_m,
            Op::PutLexVar {
                env: erek_ir::EnvBase::Current,
                level: 0,
                slot: 1,
                value: secret,
                kind: LexEnvKind::Plain,
            },
        );
        let cb_v = emit_val(
            &mut m,
            b_ca_m,
            Op::DefineFunc {
                body: esc_cb_a,
                env: erek_ir::EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
        );
        match mode {
            EscapeMode::Global | EscapeMode::LoopReentry => {
                emit_void(
                    &mut m,
                    b_ca_m,
                    Op::StoreGlobal {
                        name: s_gcb,
                        value: cb_v,
                    },
                );
            }
            EscapeMode::ModuleVar => {
                emit_void(
                    &mut m,
                    b_ca_m,
                    Op::StoreModuleVar {
                        index: 0,
                        value: cb_v,
                    },
                );
            }
            EscapeMode::ComponentThis => {
                emit_void(
                    &mut m,
                    b_ca_m,
                    Op::StoreProp {
                        object: p_ca_m[2],
                        name: s_saved,
                        value: cb_v,
                    },
                );
            }
        }
        emit_void(&mut m, b_ca_m, Op::Return { value: None });

        let (ca_render, b_ca_r, p_ca_r) =
            add_fn(&mut m, cid_a, "renderA", FunctionKind::Function, 3);
        if matches!(mode, EscapeMode::ComponentThis) {
            let fn_v = emit_val(
                &mut m,
                b_ca_r,
                Op::LoadProp {
                    object: p_ca_r[2],
                    name: s_saved,
                },
            );
            let _ = emit_val(
                &mut m,
                b_ca_r,
                Op::Call {
                    callee: fn_v,
                    this: Some(p_ca_r[2]),
                    args: Vec::new(),
                    kind: CallKind::Dynamic,
                },
            );
        }
        emit_void(&mut m, b_ca_r, Op::Return { value: None });

        let (cb_ctor, b_cb_ctor, _) = add_fn(&mut m, cid_b, "CompB", FunctionKind::Constructor, 3);
        emit_void(&mut m, b_cb_ctor, Op::Return { value: None });
        let (cb_about, b_cb_ab, p_cb_ab) =
            add_fn(&mut m, cid_b, "aboutB", FunctionKind::Function, 3);
        if matches!(mode, EscapeMode::ComponentThis) {
            let clean_v = emit_val(
                &mut m,
                b_cb_ab,
                Op::DefineFunc {
                    body: clean_cb_b,
                    env: erek_ir::EnvBase::Current,
                    captures: Vec::new(),
                    length: 0,
                },
            );
            emit_void(
                &mut m,
                b_cb_ab,
                Op::StoreProp {
                    object: p_cb_ab[2],
                    name: s_saved,
                    value: clean_v,
                },
            );
        }
        emit_void(&mut m, b_cb_ab, Op::Return { value: None });

        let (cb_render, b_cb_r, p_cb_r) =
            add_fn(&mut m, cid_b, "renderB", FunctionKind::Function, 3);
        match mode {
            EscapeMode::Global => {
                let fn_v = emit_val(
                    &mut m,
                    b_cb_r,
                    Op::TryGetGlobal {
                        name: s_gcb,
                        default: None,
                    },
                );
                let _ = emit_val(
                    &mut m,
                    b_cb_r,
                    Op::Call {
                        callee: fn_v,
                        this: None,
                        args: Vec::new(),
                        kind: CallKind::Dynamic,
                    },
                );
            }
            EscapeMode::ModuleVar => {
                let fn_v = emit_val(
                    &mut m,
                    b_cb_r,
                    Op::LoadModuleVar {
                        index: 0,
                        kind: ModuleVarKind::External,
                    },
                );
                let _ = emit_val(
                    &mut m,
                    b_cb_r,
                    Op::Call {
                        callee: fn_v,
                        this: None,
                        args: Vec::new(),
                        kind: CallKind::Dynamic,
                    },
                );
            }
            EscapeMode::ComponentThis => {
                let fn_v = emit_val(
                    &mut m,
                    b_cb_r,
                    Op::LoadProp {
                        object: p_cb_r[2],
                        name: s_saved,
                    },
                );
                let _ = emit_val(
                    &mut m,
                    b_cb_r,
                    Op::Call {
                        callee: fn_v,
                        this: Some(p_cb_r[2]),
                        args: Vec::new(),
                        kind: CallKind::Dynamic,
                    },
                );
            }
            EscapeMode::LoopReentry => {}
        }
        emit_void(&mut m, b_cb_r, Op::Return { value: None });

        // `cid_a::func_main_0` and `cid_b::func_main_0`.
        let (_main_a, b_ma, _) = add_fn(&mut m, cid_a, "func_main_0", FunctionKind::Function, 3);
        let vpu_a = emit_val(
            &mut m,
            b_ma,
            Op::TryGetGlobal {
                name: s_base_view,
                default: None,
            },
        );
        let m1_sym = if matches!(mode, EscapeMode::LoopReentry) {
            s_show
        } else {
            s_about
        };
        let c_m1_n = m.consts.push(Const::String(m1_sym));
        let c_m1_r = m.consts.push(Const::method_ref(ca_method));
        let c_m2_n = m.consts.push(Const::String(s_render));
        let c_m2_r = m.consts.push(Const::method_ref(ca_render));
        let c_aff = m.consts.push(Const::MethodAffiliate(2));
        let c_cnt2 = m.consts.push(Const::Int32(2));
        let ca_members = m
            .consts
            .push_array(vec![c_m1_n, c_m1_r, c_aff, c_m2_n, c_m2_r, c_aff, c_cnt2]);
        let _ = emit_val(
            &mut m,
            b_ma,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: ca_ctor,
                heritage: Some(vpu_a),
                members: ca_members,
                member_attrs: Vec::new(),
                count: 2,
            })),
        );
        emit_void(&mut m, b_ma, Op::Return { value: None });

        let (_main_b, b_mb, _) = add_fn(&mut m, cid_b, "func_main_0", FunctionKind::Function, 3);
        let vpu_b = emit_val(
            &mut m,
            b_mb,
            Op::TryGetGlobal {
                name: s_base_view,
                default: None,
            },
        );
        let c_b1_n = m.consts.push(Const::String(s_about));
        let c_b1_r = m.consts.push(Const::method_ref(cb_about));
        let c_b2_n = m.consts.push(Const::String(s_render));
        let c_b2_r = m.consts.push(Const::method_ref(cb_render));
        let cb_members = m
            .consts
            .push_array(vec![c_b1_n, c_b1_r, c_aff, c_b2_n, c_b2_r, c_aff, c_cnt2]);
        let _ = emit_val(
            &mut m,
            b_mb,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: cb_ctor,
                heritage: Some(vpu_b),
                members: cb_members,
                member_attrs: Vec::new(),
                count: 2,
            })),
        );
        emit_void(&mut m, b_mb, Op::Return { value: None });

        let cfg = TaintConfig {
            sources: vec![SourceSpec::GlobalLoad {
                name: "SECRET_SRC".to_owned(),
            }],
            sinks: vec![
                SinkSpec::Call {
                    name: "sink_a".to_owned(),
                },
                SinkSpec::Call {
                    name: "sink_b".to_owned(),
                },
            ],
            lifecycle_harness: true,
            platform_model: Some(TestHostModel::arc()),
            ..TaintConfig::default()
        };
        run_taint(&m, &cfg)
    };

    for (label, mode) in [
        ("Global", EscapeMode::Global),
        ("ModuleVar", EscapeMode::ModuleVar),
        ("ComponentThis", EscapeMode::ComponentThis),
        ("LoopReentry", EscapeMode::LoopReentry),
    ] {
        let rep = run_case(mode);
        assert_eq!(rep.alias_rung_used, 2, "{label}: expected Rung 2");
        assert!(
            rep.hits.iter().any(|h| h.sink == "sink_a"),
            "{label}: escaped closure capturing slot 1 must reach sink_a: {:?}",
            rep.hits
        );
        assert!(
            !rep.hits.iter().any(|h| h.sink == "sink_b"),
            "{label}: CompA's closure must not cross-pollute CompB's sink_b: {:?}",
            rep.hits
        );
    }
}

#[test]
fn local_new_lex_env_downward_callbacks_and_sibling_isolation() {
    use erek_ir::LexEnvKind;
    use erek_ir::module::{EsModule, ExportDecl, ImportDecl, ModuleRequest};
    use erek_ir::op::ModuleVarKind;

    #[derive(Clone, Copy)]
    enum Mode {
        NonOutliving,
        HelperStoresOnThis,
        ReturnedFromOwner,
    }

    let run_case = |mode: Mode| -> TaintReport {
        let mut m = Module::new();
        let spec_h = m.sym.intern("Lhelper;");
        let req_h = m.sym.intern("./helper");
        let spec_a = m.sym.intern("LcompA;");
        let spec_b = m.sym.intern("LcompB;");
        let s_svc = m.sym.intern("sharedSvc");

        let mut cls_h = ClassData::new(spec_h, spec_h);
        cls_h.role = erek_ir::ClassRole::ModuleRecord;
        let cid_h = ClassId::new(0);
        m.classes.push(cls_h);
        m.add_module_record(erek_ir::ModuleRecord {
            name: spec_h,
            owner_class: Some(cid_h),
            entry_func: None,
            kind: erek_ir::ModuleRecordKind::Esm(EsModule {
                module_requests: Vec::new(),
                imports: Vec::new(),
                exports: vec![ExportDecl::Local {
                    local_name: s_svc,
                    export_name: s_svc,
                }],
            }),
        });

        let mut add_consumer_cls = |spec| {
            let cid = ClassId::new(m.classes.len() as u32);
            let mut cls = ClassData::new(spec, spec);
            cls.role = erek_ir::ClassRole::ModuleRecord;
            m.classes.push(cls);
            m.add_module_record(erek_ir::ModuleRecord {
                name: spec,
                owner_class: Some(cid),
                entry_func: None,
                kind: erek_ir::ModuleRecordKind::Esm(EsModule {
                    module_requests: vec![ModuleRequest {
                        specifier: req_h,
                        lazy: false,
                    }],
                    imports: vec![ImportDecl::Regular {
                        module_request: req_h,
                        import_name: s_svc,
                        local_name: s_svc,
                    }],
                    exports: Vec::new(),
                }),
            });
            cid
        };
        let cid_a = add_consumer_cls(spec_a);
        let cid_b = add_consumer_cls(spec_b);

        let s_base_view = m.sym.intern("BaseView");
        let s_about = m.sym.intern("aboutToAppear");
        let s_render = m.sym.intern("initialRender");
        let s_load = m.sym.intern("loadData");
        let s_run = m.sym.intern("run");
        let s_saved = m.sym.intern("saved");
        let s_promise = m.sym.intern("Promise");
        let s_resolve = m.sym.intern("resolve");
        let s_then = m.sym.intern("then");
        let s_secret = m.sym.intern("SECRET_SRC");
        let s_sink_then = m.sym.intern("sink_then");
        let s_sink_help = m.sym.intern("sink_help");
        let s_sink_imp = m.sym.intern("sink_imprecise");
        let s_sink_b = m.sym.intern("sink_sibling_b");

        // HelperSvc in `cid_h`: `run(cb)` calls `cb()` in NonOutliving, or stores `this.saved = cb` in HelperStoresOnThis.
        let (h_ctor, b_h_ctor, _) =
            add_fn(&mut m, cid_h, "HelperSvc", FunctionKind::Constructor, 3);
        emit_void(&mut m, b_h_ctor, Op::Return { value: None });

        let (h_run, b_h_run, p_h_run) = add_fn(&mut m, cid_h, "run", FunctionKind::Function, 4);
        match mode {
            Mode::NonOutliving => {
                let _ = emit_val(
                    &mut m,
                    b_h_run,
                    Op::Call {
                        callee: p_h_run[3],
                        this: None,
                        args: Vec::new(),
                        kind: CallKind::Dynamic,
                    },
                );
            }
            Mode::HelperStoresOnThis => {
                emit_void(
                    &mut m,
                    b_h_run,
                    Op::StoreProp {
                        object: p_h_run[2],
                        name: s_saved,
                        value: p_h_run[3],
                    },
                );
            }
            Mode::ReturnedFromOwner => {}
        }
        emit_void(&mut m, b_h_run, Op::Return { value: None });

        let (_main_h, b_mh, _) = add_fn(&mut m, cid_h, "func_main_0", FunctionKind::Function, 3);
        let c_run_n = m.consts.push(Const::String(s_run));
        let c_run_r = m.consts.push(Const::method_ref(h_run));
        let c_aff = m.consts.push(Const::MethodAffiliate(2));
        let c_cnt1 = m.consts.push(Const::Int32(1));
        let h_members = m.consts.push_array(vec![c_run_n, c_run_r, c_aff, c_cnt1]);
        let h_cls_v = emit_val(
            &mut m,
            b_mh,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: h_ctor,
                heritage: None,
                members: h_members,
                member_attrs: Vec::new(),
                count: 1,
            })),
        );
        let h_inst = emit_val(
            &mut m,
            b_mh,
            Op::Call {
                callee: h_cls_v,
                this: None,
                args: Vec::new(),
                kind: CallKind::New,
            },
        );
        emit_void(
            &mut m,
            b_mh,
            Op::StoreModuleVar {
                index: 0,
                value: h_inst,
            },
        );
        emit_void(&mut m, b_mh, Op::Return { value: None });

        // `cid_a`: `cb_then_a`, `cb_help_a`, non-descendant `sibling_imprecise_a`, `loadDataA`, `renderA`.
        let (cb_then_a, b_then_a, _) = add_fn(&mut m, cid_a, "cbThenA", FunctionKind::Arrow, 4);
        let cap_then = emit_val(
            &mut m,
            b_then_a,
            Op::GetLexVar {
                env: erek_ir::EnvBase::Current,
                level: 0,
                slot: 1,
                kind: LexEnvKind::Plain,
            },
        );
        let sink_then_fn = emit_val(
            &mut m,
            b_then_a,
            Op::TryGetGlobal {
                name: s_sink_then,
                default: None,
            },
        );
        let _ = emit_val(
            &mut m,
            b_then_a,
            Op::Call {
                callee: sink_then_fn,
                this: None,
                args: vec![cap_then],
                kind: CallKind::Direct,
            },
        );
        emit_void(&mut m, b_then_a, Op::Return { value: None });

        let (cb_help_a, b_help_a, _) = add_fn(&mut m, cid_a, "cbHelpA", FunctionKind::Arrow, 3);
        let cap_help = emit_val(
            &mut m,
            b_help_a,
            Op::GetLexVar {
                env: erek_ir::EnvBase::Current,
                level: 0,
                slot: 1,
                kind: LexEnvKind::Plain,
            },
        );
        let sink_help_fn = emit_val(
            &mut m,
            b_help_a,
            Op::TryGetGlobal {
                name: s_sink_help,
                default: None,
            },
        );
        let _ = emit_val(
            &mut m,
            b_help_a,
            Op::Call {
                callee: sink_help_fn,
                this: None,
                args: vec![cap_help],
                kind: CallKind::Direct,
            },
        );
        emit_void(&mut m, b_help_a, Op::Return { value: None });

        // Non-descendant function in `cid_a` with an imprecise `GetLexVar(level=4, slot=1)`.
        let (sib_imp_a, b_sib_a, _) =
            add_fn(&mut m, cid_a, "sibImpreciseA", FunctionKind::Function, 3);
        let imp_v = emit_val(
            &mut m,
            b_sib_a,
            Op::GetLexVar {
                env: erek_ir::EnvBase::Current,
                level: 4,
                slot: 1,
                kind: LexEnvKind::Plain,
            },
        );
        let sink_imp_fn = emit_val(
            &mut m,
            b_sib_a,
            Op::TryGetGlobal {
                name: s_sink_imp,
                default: None,
            },
        );
        let _ = emit_val(
            &mut m,
            b_sib_a,
            Op::Call {
                callee: sink_imp_fn,
                this: None,
                args: vec![imp_v],
                kind: CallKind::Direct,
            },
        );
        emit_void(&mut m, b_sib_a, Op::Return { value: None });

        let (ca_ctor, b_ca_ctor, _) = add_fn(&mut m, cid_a, "CompA", FunctionKind::Constructor, 3);
        emit_void(&mut m, b_ca_ctor, Op::Return { value: None });

        let (ca_load, b_ca_l, _) = add_fn(&mut m, cid_a, "loadDataA", FunctionKind::Function, 3);
        let _ = emit_val(
            &mut m,
            b_ca_l,
            Op::NewLexEnv {
                parent: erek_ir::EnvBase::Current,
                num_vars: 2,
                kind: LexEnvKind::Plain,
            },
        );
        let secret = emit_val(
            &mut m,
            b_ca_l,
            Op::TryGetGlobal {
                name: s_secret,
                default: None,
            },
        );
        emit_void(
            &mut m,
            b_ca_l,
            Op::PutLexVar {
                env: erek_ir::EnvBase::Current,
                level: 0,
                slot: 1,
                value: secret,
                kind: LexEnvKind::Plain,
            },
        );
        let v_cb_then = emit_val(
            &mut m,
            b_ca_l,
            Op::DefineFunc {
                body: cb_then_a,
                env: erek_ir::EnvBase::Current,
                captures: Vec::new(),
                length: 1,
            },
        );
        let prom_g = emit_val(
            &mut m,
            b_ca_l,
            Op::TryGetGlobal {
                name: s_promise,
                default: None,
            },
        );
        let res_fn = emit_val(
            &mut m,
            b_ca_l,
            Op::LoadProp {
                object: prom_g,
                name: s_resolve,
            },
        );
        let c0 = m.consts.push(Const::Int32(0));
        let v0 = emit_val(&mut m, b_ca_l, Op::LoadConst(c0));
        let prom_v = emit_val(
            &mut m,
            b_ca_l,
            Op::Call {
                callee: res_fn,
                this: Some(prom_g),
                args: vec![v0],
                kind: CallKind::Dynamic,
            },
        );
        let then_fn = emit_val(
            &mut m,
            b_ca_l,
            Op::LoadProp {
                object: prom_v,
                name: s_then,
            },
        );
        let _ = emit_val(
            &mut m,
            b_ca_l,
            Op::Call {
                callee: then_fn,
                this: Some(prom_v),
                args: vec![v_cb_then],
                kind: CallKind::Dynamic,
            },
        );

        let v_cb_help = emit_val(
            &mut m,
            b_ca_l,
            Op::DefineFunc {
                body: cb_help_a,
                env: erek_ir::EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
        );
        match mode {
            Mode::NonOutliving | Mode::HelperStoresOnThis => {
                let svc_v = emit_val(
                    &mut m,
                    b_ca_l,
                    Op::LoadModuleVar {
                        index: 0,
                        kind: ModuleVarKind::External,
                    },
                );
                let run_v = emit_val(
                    &mut m,
                    b_ca_l,
                    Op::LoadProp {
                        object: svc_v,
                        name: s_run,
                    },
                );
                let _ = emit_val(
                    &mut m,
                    b_ca_l,
                    Op::Call {
                        callee: run_v,
                        this: Some(svc_v),
                        args: vec![v_cb_help],
                        kind: CallKind::Dynamic,
                    },
                );
                emit_void(&mut m, b_ca_l, Op::Return { value: None });
            }
            Mode::ReturnedFromOwner => {
                emit_void(
                    &mut m,
                    b_ca_l,
                    Op::Return {
                        value: Some(v_cb_help),
                    },
                );
            }
        }

        let (ca_render, b_ca_r, p_ca_r) =
            add_fn(&mut m, cid_a, "renderA", FunctionKind::Function, 3);
        let load_fn = emit_val(
            &mut m,
            b_ca_r,
            Op::LoadProp {
                object: p_ca_r[2],
                name: s_load,
            },
        );
        let ret_cb = emit_val(
            &mut m,
            b_ca_r,
            Op::Call {
                callee: load_fn,
                this: Some(p_ca_r[2]),
                args: Vec::new(),
                kind: CallKind::Dynamic,
            },
        );
        let c_sib = m.consts.push(Const::method_ref(sib_imp_a));
        let v_sib = emit_val(&mut m, b_ca_r, Op::LoadConst(c_sib));
        let _ = emit_val(
            &mut m,
            b_ca_r,
            Op::Call {
                callee: v_sib,
                this: None,
                args: Vec::new(),
                kind: CallKind::Direct,
            },
        );
        match mode {
            Mode::NonOutliving => {}
            Mode::HelperStoresOnThis => {
                let svc_v = emit_val(
                    &mut m,
                    b_ca_r,
                    Op::LoadModuleVar {
                        index: 0,
                        kind: ModuleVarKind::External,
                    },
                );
                let saved_fn = emit_val(
                    &mut m,
                    b_ca_r,
                    Op::LoadProp {
                        object: svc_v,
                        name: s_saved,
                    },
                );
                let _ = emit_val(
                    &mut m,
                    b_ca_r,
                    Op::Call {
                        callee: saved_fn,
                        this: Some(svc_v),
                        args: Vec::new(),
                        kind: CallKind::Dynamic,
                    },
                );
            }
            Mode::ReturnedFromOwner => {
                let _ = emit_val(
                    &mut m,
                    b_ca_r,
                    Op::Call {
                        callee: ret_cb,
                        this: None,
                        args: Vec::new(),
                        kind: CallKind::Dynamic,
                    },
                );
            }
        }
        emit_void(&mut m, b_ca_r, Op::Return { value: None });

        // `cid_b`: sibling caller of `sharedSvc.run(cb_help_b)` with clean local `NewLexEnv`.
        let (cb_help_b, b_help_b, _) = add_fn(&mut m, cid_b, "cbHelpB", FunctionKind::Arrow, 3);
        let cap_b = emit_val(
            &mut m,
            b_help_b,
            Op::GetLexVar {
                env: erek_ir::EnvBase::Current,
                level: 0,
                slot: 1,
                kind: LexEnvKind::Plain,
            },
        );
        let sink_b_fn = emit_val(
            &mut m,
            b_help_b,
            Op::TryGetGlobal {
                name: s_sink_b,
                default: None,
            },
        );
        let _ = emit_val(
            &mut m,
            b_help_b,
            Op::Call {
                callee: sink_b_fn,
                this: None,
                args: vec![cap_b],
                kind: CallKind::Direct,
            },
        );
        emit_void(&mut m, b_help_b, Op::Return { value: None });

        let (cb_ctor, b_cb_ctor, _) = add_fn(&mut m, cid_b, "CompB", FunctionKind::Constructor, 3);
        emit_void(&mut m, b_cb_ctor, Op::Return { value: None });
        let (cb_about, b_cb_ab, _) = add_fn(&mut m, cid_b, "aboutB", FunctionKind::Function, 3);
        let _ = emit_val(
            &mut m,
            b_cb_ab,
            Op::NewLexEnv {
                parent: erek_ir::EnvBase::Current,
                num_vars: 2,
                kind: LexEnvKind::Plain,
            },
        );
        let s_clean = m.sym.intern("clean");
        let c_clean = m.consts.push(Const::String(s_clean));
        let v_clean = emit_val(&mut m, b_cb_ab, Op::LoadConst(c_clean));
        emit_void(
            &mut m,
            b_cb_ab,
            Op::PutLexVar {
                env: erek_ir::EnvBase::Current,
                level: 0,
                slot: 1,
                value: v_clean,
                kind: LexEnvKind::Plain,
            },
        );
        let v_cb_b = emit_val(
            &mut m,
            b_cb_ab,
            Op::DefineFunc {
                body: cb_help_b,
                env: erek_ir::EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
        );
        let svc_b = emit_val(
            &mut m,
            b_cb_ab,
            Op::LoadModuleVar {
                index: 0,
                kind: ModuleVarKind::External,
            },
        );
        let run_b = emit_val(
            &mut m,
            b_cb_ab,
            Op::LoadProp {
                object: svc_b,
                name: s_run,
            },
        );
        let _ = emit_val(
            &mut m,
            b_cb_ab,
            Op::Call {
                callee: run_b,
                this: Some(svc_b),
                args: vec![v_cb_b],
                kind: CallKind::Dynamic,
            },
        );
        emit_void(&mut m, b_cb_ab, Op::Return { value: None });

        let (_main_a, b_ma, _) = add_fn(&mut m, cid_a, "func_main_0", FunctionKind::Function, 3);
        let vpu_a = emit_val(
            &mut m,
            b_ma,
            Op::TryGetGlobal {
                name: s_base_view,
                default: None,
            },
        );
        let c_a1_n = m.consts.push(Const::String(s_load));
        let c_a1_r = m.consts.push(Const::method_ref(ca_load));
        let c_a2_n = m.consts.push(Const::String(s_render));
        let c_a2_r = m.consts.push(Const::method_ref(ca_render));
        let c_cnt2 = m.consts.push(Const::Int32(2));
        let ca_members = m
            .consts
            .push_array(vec![c_a1_n, c_a1_r, c_aff, c_a2_n, c_a2_r, c_aff, c_cnt2]);
        let _ = emit_val(
            &mut m,
            b_ma,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: ca_ctor,
                heritage: Some(vpu_a),
                members: ca_members,
                member_attrs: Vec::new(),
                count: 2,
            })),
        );
        emit_void(&mut m, b_ma, Op::Return { value: None });

        let (_main_b, b_mb, _) = add_fn(&mut m, cid_b, "func_main_0", FunctionKind::Function, 3);
        let vpu_b = emit_val(
            &mut m,
            b_mb,
            Op::TryGetGlobal {
                name: s_base_view,
                default: None,
            },
        );
        let c_b1_n = m.consts.push(Const::String(s_about));
        let c_b1_r = m.consts.push(Const::method_ref(cb_about));
        let cb_members = m.consts.push_array(vec![c_b1_n, c_b1_r, c_aff, c_cnt1]);
        let _ = emit_val(
            &mut m,
            b_mb,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: cb_ctor,
                heritage: Some(vpu_b),
                members: cb_members,
                member_attrs: Vec::new(),
                count: 1,
            })),
        );
        emit_void(&mut m, b_mb, Op::Return { value: None });

        let cfg = TaintConfig {
            sources: vec![SourceSpec::GlobalLoad {
                name: "SECRET_SRC".to_owned(),
            }],
            sinks: vec![
                SinkSpec::Call {
                    name: "sink_then".to_owned(),
                },
                SinkSpec::Call {
                    name: "sink_help".to_owned(),
                },
                SinkSpec::Call {
                    name: "sink_imprecise".to_owned(),
                },
                SinkSpec::Call {
                    name: "sink_sibling_b".to_owned(),
                },
            ],
            lifecycle_harness: true,
            platform_model: Some(TestHostModel::arc()),
            ..TaintConfig::default()
        };
        run_taint(&m, &cfg)
    };

    for (label, mode) in [
        ("NonOutliving", Mode::NonOutliving),
        ("HelperStoresOnThis", Mode::HelperStoresOnThis),
        ("ReturnedFromOwner", Mode::ReturnedFromOwner),
    ] {
        let rep = run_case(mode);
        assert_eq!(rep.alias_rung_used, 2, "{label}: expected Rung 2");
        assert!(
            rep.hits.iter().any(|h| h.sink == "sink_then"),
            "{label}: Promise.prototype.then callback must receive slot 1 taint: {:?}",
            rep.hits
        );
        assert!(
            rep.hits.iter().any(|h| h.sink == "sink_help"),
            "{label}: helper callback must fire sink_help: {:?}",
            rep.hits
        );
        assert!(
            !rep.hits.iter().any(|h| h.sink == "sink_imprecise"),
            "{label}: non-descendant sibling imprecise GetLexVar must not be seeded: {:?}",
            rep.hits
        );
        assert!(
            !rep.hits.iter().any(|h| h.sink == "sink_sibling_b"),
            "{label}: sibling caller of shared helper must not receive CompA's local env: {:?}",
            rep.hits
        );
    }
}

#[test]
fn prepared_module_pins_platform_model_across_bare_run_taint_prepared() {
    #[derive(Debug)]
    struct PinnedNameRules;

    impl PlatformNameRules for PinnedNameRules {
        fn global_alias(&self, global_name: &str) -> Option<&'static str> {
            match global_name {
                "__raw_sdk_xform__" => Some("PinnedSdk.Transform"),
                "__raw_sdk_sink__" => Some("PinnedSdk.Sink"),
                _ => None,
            }
        }
    }

    let mut m = Module::new();
    let d_glob = m.sym.intern("L_GLOBAL;");
    let n_glob = m.sym.intern("_GLOBAL");
    let cid = ClassId::new(0);
    m.classes.push(ClassData::new(d_glob, n_glob));

    let (_main_fn, b_main, _) = add_fn(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    let s_src = m.sym.intern("TAINT_SRC");
    let s_xform_g = m.sym.intern("__raw_sdk_xform__");
    let s_encode = m.sym.intern("encode");
    let s_sink_g = m.sym.intern("__raw_sdk_sink__");
    let s_send = m.sym.intern("send");

    let v_src = emit_val(
        &mut m,
        b_main,
        Op::TryGetGlobal {
            name: s_src,
            default: None,
        },
    );
    let v_xform_recv = emit_val(
        &mut m,
        b_main,
        Op::TryGetGlobal {
            name: s_xform_g,
            default: None,
        },
    );
    let v_encode = emit_val(
        &mut m,
        b_main,
        Op::LoadProp {
            object: v_xform_recv,
            name: s_encode,
        },
    );
    let v_encoded = emit_val(
        &mut m,
        b_main,
        Op::Call {
            callee: v_encode,
            this: Some(v_xform_recv),
            args: vec![v_src],
            kind: CallKind::Dynamic,
        },
    );
    let v_sink_recv = emit_val(
        &mut m,
        b_main,
        Op::TryGetGlobal {
            name: s_sink_g,
            default: None,
        },
    );
    let v_send = emit_val(
        &mut m,
        b_main,
        Op::LoadProp {
            object: v_sink_recv,
            name: s_send,
        },
    );
    let sink_iid = emit_void(
        &mut m,
        b_main,
        Op::Call {
            callee: v_send,
            this: Some(v_sink_recv),
            args: vec![v_encoded],
            kind: CallKind::Dynamic,
        },
    );
    emit_void(&mut m, b_main, Op::Return { value: None });

    let model = TestHostModel::new()
        .with_name_rules(Arc::new(PinnedNameRules))
        .with_summary(
            "PinnedSdk.Transform.encode",
            Some(1),
            crate::summary::Summary::new("PinnedSdk.Transform.encode")
                .flow(
                    crate::summary::Endpoint::Param(0),
                    crate::summary::Endpoint::Return,
                )
                .exclusive(),
        )
        .into_arc();

    let prep_cfg = TaintConfig {
        platform_model: Some(Arc::clone(&model)),
        lifecycle_harness: false,
        ..TaintConfig::default()
    };
    let prepared_borrowed = PreparedModule::borrowed(&m, &prep_cfg);
    assert!(prepared_borrowed.platform_model().is_some());
    let prepared_owned = PreparedModule::owned(m.clone(), &prep_cfg);
    assert!(prepared_owned.platform_model().is_some());

    // Omit `platform_model` and disable `native_identity` so flow from `v_src` ->
    // `v_encoded` -> `PinnedSdk.Sink.send` requires BOTH the pinned framework summary
    // (`PinnedSdk.Transform.encode`) AND the pinned `PlatformNameRules` in `TaintProblem`
    // and `collect_hits`.
    let run_cfg = TaintConfig {
        sources: vec![SourceSpec::GlobalLoad {
            name: "TAINT_SRC".to_owned(),
        }],
        sinks: vec![SinkSpec::Call {
            name: "PinnedSdk.Sink.send".to_owned(),
        }],
        native_identity: false,
        lifecycle_harness: false,
        platform_model: None,
        ..TaintConfig::default()
    };
    for prepared in [&prepared_borrowed, &prepared_owned] {
        let rep = run_taint_prepared(prepared, &run_cfg);
        assert!(
            rep.hits
                .iter()
                .any(|h| h.call == sink_iid && h.sink == "PinnedSdk.Sink.send"),
            "run_taint_prepared with bare TaintConfig must preserve pinned platform_model: {:?}",
            rep.hits
        );
        assert_eq!(
            rep.summary_hits.get("PinnedSdk.Transform.encode").copied(),
            Some(1)
        );
    }
}

/// Verify `SourceSpec::CallbackParam` on `sub = sensor.subscribe(onData, onError)`:
/// - `onData(pos, meta)` (`args[0]`, visible formal `0`) is tainted and reaches the sink
///   with a valid multi-step witness path;
/// - `onData`'s non-selected formal `meta` (`param 1`), `onError(err)` (`args[1]`), and
///   the registration call's own return value `sub` are NOT tainted (even when `onData`
///   returns `pos`);
/// - `sparse == dense` report equivalence holds across alias rungs `0`, `1`, and `2` and
///   under both 3-implicit-slot (`FrameSlots::DEFAULT`) and 1-implicit-slot
///   (`FrameSlots::THIS_ONLY`) callback frame conventions.
#[test]
fn callback_param_source_taints_only_selected_callback_formal_and_matches_dense() {
    use erek_ir::frame::{FrameAbi, FrameSlots};

    for this_only_abi in [false, true] {
        let mut m = Module::new();
        let d_root = m.sym.intern("RootMod");
        let cid = ClassId::new(0);
        let mut c0 = ClassData::new(d_root, d_root);
        c0.role = erek_ir::ClassRole::Global;
        m.classes.push(c0);

        let implicit_slots: u16 = if this_only_abi { 1 } else { 3 };
        let sym_coords = m.sym.intern("coords");
        let sym_sensor = m.sym.intern("sensor");
        let sym_subscribe = m.sym.intern("subscribe");
        let sym_sink_data = m.sym.intern("sink_data");
        let sym_sink_meta = m.sym.intern("sink_meta");
        let sym_sink_err = m.sym.intern("sink_err");
        let sym_sink_sub = m.sym.intern("sink_sub");

        // `onData(pos, meta)`: visible formal 0 (`pos`) -> `pos.coords` -> `sink_data`;
        // visible formal 1 (`meta`) -> `sink_meta`; returns `pos`.
        let (on_data_fn, b_data, data_params) = add_fn(
            &mut m,
            cid,
            "onData",
            FunctionKind::Arrow,
            implicit_slots + 2,
        );
        if this_only_abi {
            m.functions[on_data_fn.index()].modifiers = Modifiers::PUBLIC;
            m.functions[on_data_fn.index()].frame_abi = FrameAbi {
                slots: FrameSlots::THIS_ONLY,
                explicit: true,
                has_extra_argc: false,
            };
        }
        let v_pos = data_params[usize::from(implicit_slots)];
        let v_meta = data_params[usize::from(implicit_slots) + 1];
        let v_coords = emit_val(
            &mut m,
            b_data,
            Op::LoadProp {
                object: v_pos,
                name: sym_coords,
            },
        );
        let v_sink_data = emit_val(
            &mut m,
            b_data,
            Op::TryGetGlobal {
                name: sym_sink_data,
                default: None,
            },
        );
        let sink_data_iid = emit_void(
            &mut m,
            b_data,
            Op::Call {
                callee: v_sink_data,
                this: None,
                args: vec![v_coords],
                kind: CallKind::Direct,
            },
        );
        let v_sink_meta = emit_val(
            &mut m,
            b_data,
            Op::TryGetGlobal {
                name: sym_sink_meta,
                default: None,
            },
        );
        emit_void(
            &mut m,
            b_data,
            Op::Call {
                callee: v_sink_meta,
                this: None,
                args: vec![v_meta],
                kind: CallKind::Direct,
            },
        );
        emit_void(&mut m, b_data, Op::Return { value: Some(v_pos) });

        // `onError(err)`: `args[1]` callback -> `sink_err(err)` (must stay untainted).
        let (on_error_fn, b_err, err_params) = add_fn(
            &mut m,
            cid,
            "onError",
            FunctionKind::Arrow,
            implicit_slots + 1,
        );
        if this_only_abi {
            m.functions[on_error_fn.index()].modifiers = Modifiers::PUBLIC;
            m.functions[on_error_fn.index()].frame_abi = FrameAbi {
                slots: FrameSlots::THIS_ONLY,
                explicit: true,
                has_extra_argc: false,
            };
        }
        let v_err = err_params[usize::from(implicit_slots)];
        let v_sink_err = emit_val(
            &mut m,
            b_err,
            Op::TryGetGlobal {
                name: sym_sink_err,
                default: None,
            },
        );
        emit_void(
            &mut m,
            b_err,
            Op::Call {
                callee: v_sink_err,
                this: None,
                args: vec![v_err],
                kind: CallKind::Direct,
            },
        );
        emit_void(&mut m, b_err, Op::Return { value: None });

        // Module entry: `const sub = sensor.subscribe(onData, onError); sink_sub(sub);`
        let (entry_fn, b_entry, _) = add_fn(&mut m, cid, "entry_main", FunctionKind::Function, 3);
        m.functions[entry_fn.index()].role = erek_ir::FuncRole::ModuleInit;
        let v_sensor = emit_val(
            &mut m,
            b_entry,
            Op::TryGetGlobal {
                name: sym_sensor,
                default: None,
            },
        );
        let v_subscribe = emit_val(
            &mut m,
            b_entry,
            Op::LoadProp {
                object: v_sensor,
                name: sym_subscribe,
            },
        );
        let v_on_data = emit_val(
            &mut m,
            b_entry,
            Op::DefineFunc {
                body: on_data_fn,
                env: erek_ir::EnvBase::Current,
                captures: Vec::new(),
                length: 2,
            },
        );
        let v_on_error = emit_val(
            &mut m,
            b_entry,
            Op::DefineFunc {
                body: on_error_fn,
                env: erek_ir::EnvBase::Current,
                captures: Vec::new(),
                length: 1,
            },
        );
        let v_sub = emit_val(
            &mut m,
            b_entry,
            Op::Call {
                callee: v_subscribe,
                this: Some(v_sensor),
                args: vec![v_on_data, v_on_error],
                kind: CallKind::Dynamic,
            },
        );
        let v_sink_sub = emit_val(
            &mut m,
            b_entry,
            Op::TryGetGlobal {
                name: sym_sink_sub,
                default: None,
            },
        );
        emit_void(
            &mut m,
            b_entry,
            Op::Call {
                callee: v_sink_sub,
                this: None,
                args: vec![v_sub],
                kind: CallKind::Direct,
            },
        );
        emit_void(&mut m, b_entry, Op::Return { value: None });

        for rung in [0u8, 1, 2] {
            let cfg = TaintConfig {
                sources: vec![SourceSpec::CallbackParam {
                    name: "sensor.subscribe".into(),
                    callback_arg: 0,
                    tainted_params: vec![0],
                }],
                sinks: vec![
                    SinkSpec::Call {
                        name: "sink_data".into(),
                    },
                    SinkSpec::Call {
                        name: "sink_meta".into(),
                    },
                    SinkSpec::Call {
                        name: "sink_err".into(),
                    },
                    SinkSpec::Call {
                        name: "sink_sub".into(),
                    },
                ],
                alias_rung: rung,
                ..TaintConfig::default()
            };

            let (sparse_rep, _) = run_taint_with_sparse_for_test(&m, &cfg, true);
            let (dense_rep, _) = run_taint_with_sparse_for_test(&m, &cfg, false);

            assert_eq!(
                sparse_rep.hits.len(),
                dense_rep.hits.len(),
                "sparse vs dense hit count mismatch (this_only_abi={this_only_abi}, rung={rung})"
            );
            for (sh, dh) in sparse_rep.hits.iter().zip(dense_rep.hits.iter()) {
                assert_eq!(sh.sink, dh.sink);
                assert_eq!(sh.call, dh.call);
                assert_eq!(sh.loc, dh.loc);
                assert_eq!(sh.position, dh.position);
                assert_eq!(sh.fact, dh.fact);
                assert_eq!(sh.seed, dh.seed);
                assert_eq!(sh.path.first(), dh.path.first());
                assert_eq!(sh.path.last(), dh.path.last());
            }
            assert_eq!(
                sparse_rep.summaries_applied, dense_rep.summaries_applied,
                "sparse vs dense summaries_applied mismatch (this_only_abi={this_only_abi}, rung={rung})"
            );
            assert_eq!(
                sparse_rep.summary_hits, dense_rep.summary_hits,
                "sparse vs dense summary_hits mismatch (this_only_abi={this_only_abi}, rung={rung})"
            );
            assert_eq!(
                sparse_rep.summary_misses, dense_rep.summary_misses,
                "sparse vs dense summary_misses mismatch (this_only_abi={this_only_abi}, rung={rung})"
            );
            assert_eq!(
                sparse_rep.gap_sites_resolved, dense_rep.gap_sites_resolved,
                "sparse vs dense gap_sites_resolved mismatch"
            );
            assert_eq!(
                sparse_rep.gap_sites_unresolved, dense_rep.gap_sites_unresolved,
                "sparse vs dense gap_sites_unresolved mismatch"
            );

            assert_eq!(
                sparse_rep.hits.len(),
                1,
                "expected exactly sink_data hit (this_only_abi={this_only_abi}, rung={rung}), got: {:?}",
                sparse_rep.hits
            );
            let hit = &sparse_rep.hits[0];
            assert_eq!(hit.sink, "sink_data");
            assert_eq!(hit.call, sink_data_iid);
            assert_eq!(hit.position, "arg 0");
            assert_eq!(hit.seed, (on_data_fn, Fact::of(TaintFact::local(v_pos))));
            assert!(
                hit.path.len() >= 2,
                "expected multi-step witness path in callback body, got: {:?}",
                hit.path
            );
            assert_eq!(
                hit.path.last().map(|s| s.inst),
                Some(sink_data_iid),
                "witness path must end at sink_data call: {:?}",
                hit.path
            );
            assert!(
                hit.path.iter().any(|s| s.op == "LoadProp"),
                "witness path must include LoadProp step `pos.coords`: {:?}",
                hit.path
            );
        }
    }
}

#[test]
fn summary_rule_arity_match_and_composite_first_model_wins_e2e() {
    use std::collections::HashSet;

    use crate::platform::{CompositePlatform, EmptyPlatformNameRules};
    use crate::summary::{ArityMatch, Endpoint, Summary, SummaryRule, builtin_summaries};

    assert_eq!(ArityMatch::from_option(None), ArityMatch::Any);
    assert_eq!(ArityMatch::from_option(Some(2)), ArityMatch::Exact(2));
    assert_eq!(ArityMatch::Any.to_option(), None);
    assert_eq!(ArityMatch::Exact(3).to_option(), Some(3));
    assert!(ArityMatch::Any.matches(0) && ArityMatch::Any.matches(5));
    assert!(ArityMatch::Exact(2).matches(2) && !ArityMatch::Exact(2).matches(1));

    let builtins = builtin_summaries();
    assert!(!builtins.is_empty());
    assert!(builtins.iter().any(|r| r.arity == ArityMatch::Any));
    assert!(
        builtins
            .iter()
            .any(|r| matches!(r.arity, ArityMatch::Exact(_)))
    );
    let mut seen_keys = HashSet::new();
    for rule in &builtins {
        assert!(
            seen_keys.insert((rule.name.as_ref(), rule.arity)),
            "duplicate builtin SummaryRule key: ({}, {:?})",
            rule.name,
            rule.arity
        );
    }

    // Build a module exercising 1-arg, 2-arg, and 3-arg calls to `pipeOp`, plus
    // a 1-arg call to `extBridgePipe` resolved via `CompositePlatform::framework_summaries`.
    let mut m = Module::new();
    let d_mod = m.sym.intern("LMod;");
    let n_mod = m.sym.intern("Mod");
    let cid = ClassId::new(0);
    m.classes.push(ClassData::new(d_mod, n_mod));
    let (main_fn, b, _) = add_fn(&mut m, cid, "entry", FunctionKind::Function, 3);
    m.func_mut(main_fn).unwrap().role = erek_ir::FuncRole::ModuleInit;

    let s_src = m.sym.intern("HOST_SRC");
    let s_clean = m.sym.intern("CLEAN_VAL");
    let s_pipe = m.sym.intern("pipeOp");
    let s_ext = m.sym.intern("extBridgePipe");
    let s_sink1 = m.sym.intern("sink_one");
    let s_sink2 = m.sym.intern("sink_two");
    let s_sink3 = m.sym.intern("sink_three");
    let s_sink_ext = m.sym.intern("sink_ext");

    let tainted = emit_val(
        &mut m,
        b,
        Op::TryGetGlobal {
            name: s_src,
            default: None,
        },
    );
    let clean = emit_val(
        &mut m,
        b,
        Op::TryGetGlobal {
            name: s_clean,
            default: None,
        },
    );
    let pipe_fn = emit_val(
        &mut m,
        b,
        Op::TryGetGlobal {
            name: s_pipe,
            default: None,
        },
    );

    let r1 = emit_val(
        &mut m,
        b,
        Op::Call {
            callee: pipe_fn,
            this: None,
            args: vec![tainted],
            kind: CallKind::Dynamic,
        },
    );
    let sink1_fn = emit_val(
        &mut m,
        b,
        Op::TryGetGlobal {
            name: s_sink1,
            default: None,
        },
    );
    let _ = emit_val(
        &mut m,
        b,
        Op::Call {
            callee: sink1_fn,
            this: None,
            args: vec![r1],
            kind: CallKind::Dynamic,
        },
    );

    let r2 = emit_val(
        &mut m,
        b,
        Op::Call {
            callee: pipe_fn,
            this: None,
            args: vec![tainted, clean],
            kind: CallKind::Dynamic,
        },
    );
    let sink2_fn = emit_val(
        &mut m,
        b,
        Op::TryGetGlobal {
            name: s_sink2,
            default: None,
        },
    );
    let _ = emit_val(
        &mut m,
        b,
        Op::Call {
            callee: sink2_fn,
            this: None,
            args: vec![r2],
            kind: CallKind::Dynamic,
        },
    );

    let r3 = emit_val(
        &mut m,
        b,
        Op::Call {
            callee: pipe_fn,
            this: None,
            args: vec![clean, clean, tainted],
            kind: CallKind::Dynamic,
        },
    );
    let sink3_fn = emit_val(
        &mut m,
        b,
        Op::TryGetGlobal {
            name: s_sink3,
            default: None,
        },
    );
    let _ = emit_val(
        &mut m,
        b,
        Op::Call {
            callee: sink3_fn,
            this: None,
            args: vec![r3],
            kind: CallKind::Dynamic,
        },
    );

    let ext_fn = emit_val(
        &mut m,
        b,
        Op::TryGetGlobal {
            name: s_ext,
            default: None,
        },
    );
    let rext = emit_val(
        &mut m,
        b,
        Op::Call {
            callee: ext_fn,
            this: None,
            args: vec![tainted],
            kind: CallKind::Dynamic,
        },
    );
    let sink_ext_fn = emit_val(
        &mut m,
        b,
        Op::TryGetGlobal {
            name: s_sink_ext,
            default: None,
        },
    );
    let _ = emit_val(
        &mut m,
        b,
        Op::Call {
            callee: sink_ext_fn,
            this: None,
            args: vec![rext],
            kind: CallKind::Dynamic,
        },
    );
    emit_void(&mut m, b, Op::Return { value: None });

    #[derive(Debug)]
    struct SummaryModel {
        rules: Vec<SummaryRule>,
    }
    impl AnalysisPlatform for SummaryModel {}
    impl TaintPlatformModel for SummaryModel {
        fn name_rules(&self) -> &dyn PlatformNameRules {
            &EmptyPlatformNameRules
        }
        fn framework_summaries(&self) -> Vec<SummaryRule> {
            self.rules.clone()
        }
    }

    let flow_model: Arc<dyn TaintPlatformModel> = Arc::new(SummaryModel {
        rules: vec![SummaryRule::exact(
            "extBridgePipe",
            1,
            Summary::new("flow-first")
                .flow(Endpoint::Param(0), Endpoint::Return)
                .exclusive(),
        )],
    });
    let block_model: Arc<dyn TaintPlatformModel> = Arc::new(SummaryModel {
        rules: vec![
            SummaryRule::exact("extBridgePipe", 1, Summary::new("block-second").exclusive()),
            SummaryRule::any("extBridgeOther", Summary::new("other")),
        ],
    });

    let comp_flow_first = Arc::new(CompositePlatform::new(vec![
        Arc::clone(&flow_model),
        Arc::clone(&block_model),
    ]));
    let dedup_rules = comp_flow_first.framework_summaries();
    assert_eq!(dedup_rules.len(), 2);
    assert_eq!(
        dedup_rules
            .iter()
            .find(|r| r.name == "extBridgePipe")
            .expect("extBridgePipe present")
            .summary
            .doc,
        "flow-first"
    );

    let comp_block_first = Arc::new(CompositePlatform::new(vec![block_model, flow_model]));
    assert_eq!(
        comp_block_first
            .framework_summaries()
            .iter()
            .find(|r| r.name == "extBridgePipe")
            .expect("extBridgePipe present")
            .summary
            .doc,
        "block-second"
    );

    let make_cfg = |platform: Arc<dyn TaintPlatformModel>| TaintConfig {
        sources: vec![SourceSpec::GlobalLoad {
            name: "HOST_SRC".to_owned(),
        }],
        sinks: vec![
            SinkSpec::Call {
                name: "sink_one".to_owned(),
            },
            SinkSpec::Call {
                name: "sink_two".to_owned(),
            },
            SinkSpec::Call {
                name: "sink_three".to_owned(),
            },
            SinkSpec::Call {
                name: "sink_ext".to_owned(),
            },
        ],
        native_identity: false,
        lifecycle_harness: false,
        platform_model: Some(platform),
        extra_summaries: vec![
            SummaryRule::exact(
                "pipeOp",
                1,
                Summary::new("exact-1: param0 -> return")
                    .flow(Endpoint::Param(0), Endpoint::Return)
                    .exclusive(),
            ),
            SummaryRule::exact("pipeOp", 2, Summary::new("exact-2: sanitize").exclusive()),
            SummaryRule::new(
                "pipeOp",
                ArityMatch::from_option(None),
                Summary::new("variadic: param2 -> return")
                    .flow(Endpoint::Param(2), Endpoint::Return)
                    .exclusive(),
            ),
        ],
        ..TaintConfig::default()
    };

    let out_flow = try_run_taint(&m, &make_cfg(comp_flow_first)).expect("flow_first run");
    assert_eq!(out_flow.completion, Completion::Complete);
    let hits_flow: Vec<&str> = out_flow
        .value
        .hits
        .iter()
        .map(|h| h.sink.as_str())
        .collect();
    assert_eq!(hits_flow, vec!["sink_one", "sink_three", "sink_ext"]);

    let out_block = try_run_taint(&m, &make_cfg(comp_block_first)).expect("block_first run");
    assert_eq!(out_block.completion, Completion::Complete);
    let hits_block: Vec<&str> = out_block
        .value
        .hits
        .iter()
        .map(|h| h.sink.as_str())
        .collect();
    assert_eq!(hits_block, vec!["sink_one", "sink_three"]);
}

#[test]
fn try_run_taint_pta_execution_status_and_ifds_budget_completion() {
    let mut m = Module::new();
    let d_mod = m.sym.intern("LMod;");
    let n_mod = m.sym.intern("Mod");
    let cid = ClassId::new(0);
    m.classes.push(ClassData::new(d_mod, n_mod));

    // Shared helper `idBox(x)` with an internal property/copy chain invoked from
    // 12 distinct call sites (`< DEFAULT_CONTEXT_COLLAPSE_THRESHOLD = 16`) on a
    // single shared object, so `1-CFA` evaluates 12 activations while `0-CFA`
    // evaluates 1 collapsed activation (`steps_0cfa << steps_1cfa`).
    let s_prop = m.sym.intern("payload");
    let s_hop = m.sym.intern("hop");
    let empty_shape = m.consts.push_object([]);
    let (id_fn, b_id, id_params) = add_fn(&mut m, cid, "idBox", FunctionKind::Function, 4);
    let mut cur = id_params[3];
    for _ in 0..8 {
        let box_obj = emit_val(&mut m, b_id, Op::AllocObject { shape: empty_shape });
        emit_void(
            &mut m,
            b_id,
            Op::StoreProp {
                object: box_obj,
                name: s_hop,
                value: cur,
            },
        );
        cur = emit_val(
            &mut m,
            b_id,
            Op::LoadProp {
                object: box_obj,
                name: s_hop,
            },
        );
    }
    emit_void(&mut m, b_id, Op::Return { value: Some(cur) });

    let (main_fn, b_main, _) = add_fn(&mut m, cid, "entry", FunctionKind::Function, 3);
    m.func_mut(main_fn).unwrap().role = erek_ir::FuncRole::ModuleInit;
    let s_src = m.sym.intern("HOST_SRC");
    let s_sink = m.sym.intern("sink");
    let id_ref = m.consts.push(Const::method_ref(id_fn));
    let id_callee = emit_val(&mut m, b_main, Op::LoadConst(id_ref));
    let src_val = emit_val(
        &mut m,
        b_main,
        Op::TryGetGlobal {
            name: s_src,
            default: None,
        },
    );

    let shared_obj = emit_val(&mut m, b_main, Op::AllocObject { shape: empty_shape });
    emit_void(
        &mut m,
        b_main,
        Op::StoreProp {
            object: shared_obj,
            name: s_prop,
            value: src_val,
        },
    );
    let mut first_res = None;
    for site_idx in 0..12 {
        let boxed = emit_val(
            &mut m,
            b_main,
            Op::Call {
                callee: id_callee,
                this: None,
                args: vec![shared_obj],
                kind: CallKind::Direct,
            },
        );
        if site_idx == 0 {
            first_res = Some(boxed);
        }
    }
    let loaded = emit_val(
        &mut m,
        b_main,
        Op::LoadProp {
            object: first_res.expect("site 0 result"),
            name: s_prop,
        },
    );
    let sink_callee = emit_val(
        &mut m,
        b_main,
        Op::TryGetGlobal {
            name: s_sink,
            default: None,
        },
    );
    let _ = emit_val(
        &mut m,
        b_main,
        Op::Call {
            callee: sink_callee,
            this: None,
            args: vec![loaded],
            kind: CallKind::Dynamic,
        },
    );
    emit_void(&mut m, b_main, Op::Return { value: None });

    let base_cfg = TaintConfig {
        sources: vec![SourceSpec::GlobalLoad {
            name: "HOST_SRC".to_owned(),
        }],
        sinks: vec![SinkSpec::Call {
            name: "sink".to_owned(),
        }],
        lifecycle_harness: false,
        ..TaintConfig::default()
    };

    // 1. Rung 0 & Rung 1 report `PtaExecutionStatus::Skipped`.
    for rung in [0u8, 1u8] {
        let cfg_r = TaintConfig {
            alias_rung: rung,
            ..base_cfg.clone()
        };
        let out_r = try_run_taint(&m, &cfg_r).expect("rung 0/1 ok");
        assert_eq!(out_r.completion, Completion::Complete);
        assert_eq!(out_r.value.alias_rung_used, rung);
        assert_eq!(
            out_r.value.pta_status,
            PtaExecutionStatus::Skipped { alias_rung: rung }
        );
        assert_eq!(out_r.value.hits.len(), 1);
    }

    // 2. Uncapped Rung 2 reports `PtaExecutionStatus::Converged1Cfa` + `Completion::Complete`.
    let prepared = PreparedModule::borrowed(&m, &base_cfg);
    let out_1cfa = try_run_taint_prepared(&prepared, &base_cfg).expect("1-CFA ok");
    assert_eq!(out_1cfa.completion, Completion::Complete);
    assert_eq!(out_1cfa.value.alias_rung_used, 2);
    assert_eq!(out_1cfa.value.hits.len(), 1);
    let steps_1cfa = match out_1cfa.value.pta_status {
        PtaExecutionStatus::Converged1Cfa(stats) => {
            assert!(!stats.capped);
            stats.steps_taken
        }
        other => panic!("expected Converged1Cfa, got {other:?}"),
    };

    // 3. `Converged0CfaRetry`: measure 0-CFA steps and pick `mid_budget` in `(steps_0cfa, steps_1cfa)`.
    let base_graph = CallGraph::build_with_reactive(
        prepared.module(),
        prepared.links(),
        prepared.reactive_model(),
    );
    let steps_0cfa = erek_analysis::dataflow::pta::analyze_with_links_and_roots(
        prepared.module(),
        prepared.links(),
        &base_graph,
        &PtaConfig {
            context_collapse_threshold: Some(0),
            reactive_model: Some(Arc::clone(prepared.reactive_model())),
            ..PtaConfig::default()
        },
        None,
    )
    .stats()
    .steps_taken;
    assert!(
        steps_0cfa + 4 < steps_1cfa,
        "expected 0-CFA steps ({steps_0cfa}) < 1-CFA steps ({steps_1cfa})"
    );
    let mid_budget = (steps_0cfa + steps_1cfa) / 2;
    let mid_cfg = TaintConfig {
        pta_step_budget: Some(mid_budget),
        ..base_cfg.clone()
    };
    let boxed_base_graph = Box::new(base_graph);
    let converged_retry = {
        let retry_stage = build_graph_stage_with_retry(
            prepared.module(),
            prepared.links(),
            &boxed_base_graph,
            prepared.reactive_model(),
            &mid_cfg,
            None,
            true,
        )
        .expect("0-CFA retry stage");
        assert_eq!(retry_stage.rung_used(), 2);
        match retry_stage.pta_status() {
            PtaExecutionStatus::Converged0CfaRetry {
                first_capped,
                final_stats,
            } => {
                assert!(first_capped.capped);
                assert_eq!(first_capped.steps_taken, mid_budget);
                assert!(!final_stats.capped);
                assert_eq!(final_stats.steps_taken, steps_0cfa);
            }
            other => panic!("expected Converged0CfaRetry, got {other:?}"),
        }
        match retry_stage {
            ResolvedGraphStage::ConvergedRung2(converged) => converged,
            ResolvedGraphStage::BorrowedBase { .. } => {
                panic!("expected ConvergedRung2 stage to own its co-evolved graph")
            }
        }
    };
    // Prove at compile time and runtime that converged Rung-2 holds zero borrow of
    // `base_graph`, allowing `base_graph` to drop before unpacking `Rung2AliasOracle`
    // and running IFDS.
    drop(boxed_base_graph);
    let unpacked_retry = unpack_converged_rung2(prepared.module(), converged_retry);
    assert_eq!(unpacked_retry.telemetry.rung_used, 2);

    // 4. `FellBackToRung1`: tiny `pta_step_budget: Some(1)` falls back to Rung 1 while
    //    `Outcome::completion` MUST remain `Completion::Complete`!
    let pta_fallback_cfg = TaintConfig {
        pta_step_budget: Some(1),
        ..base_cfg.clone()
    };
    for out_fb in [
        try_run_taint(&m, &pta_fallback_cfg).expect("try_run_taint fallback"),
        try_run_taint_prepared(&prepared, &pta_fallback_cfg)
            .expect("try_run_taint_prepared fallback"),
    ] {
        assert_eq!(
            out_fb.completion,
            Completion::Complete,
            "PTA Rung-1 fallback is sound and must NOT mark Outcome as BudgetExceeded"
        );
        assert_eq!(out_fb.value.alias_rung_used, 1);
        assert!(!out_fb.value.ifds_capped);
        assert_eq!(out_fb.value.hits.len(), 1);
        match out_fb.value.pta_status {
            PtaExecutionStatus::FellBackToRung1 { capped_stats } => {
                assert!(capped_stats.capped);
                assert_eq!(capped_stats.steps_taken, 1);
            }
            other => panic!("expected FellBackToRung1, got {other:?}"),
        }
    }

    // 5. `ifds_step_budget: Some(1)` marks `Outcome::completion == Completion::BudgetExceeded { steps: 1 }`.
    let ifds_cap_cfg = TaintConfig {
        ifds_step_budget: Some(1),
        ..base_cfg
    };
    for out_cap in [
        try_run_taint(&m, &ifds_cap_cfg).expect("try_run_taint ifds cap"),
        try_run_taint_prepared(&prepared, &ifds_cap_cfg).expect("try_run_taint_prepared ifds cap"),
    ] {
        assert!(out_cap.is_budget_exceeded());
        assert_eq!(out_cap.completion, Completion::BudgetExceeded { steps: 1 });
        assert!(out_cap.value.ifds_capped);
        assert_eq!(out_cap.value.ifds_steps, 1);
    }
}

#[test]
fn cancel_token_precancelled_mid_run_and_witness_replay_return_cancelled() {
    use std::borrow::Cow;

    use crate::platform::{EmptyPlatformNameRules, PlatformNameRules, ReactiveTaintBuildCtx};
    use crate::reactive::ReactiveTaintIndex;

    let mut m = Module::new();
    let d_mod = m.sym.intern("LMod;");
    let n_mod = m.sym.intern("Mod");
    let cid = ClassId::new(0);
    m.classes.push(ClassData::new(d_mod, n_mod));

    let (hop_fn, b_hop, hop_params) = add_fn(&mut m, cid, "forwardHop", FunctionKind::Function, 4);
    emit_void(
        &mut m,
        b_hop,
        Op::Return {
            value: Some(hop_params[3]),
        },
    );

    let (main_fn, b_main, _) = add_fn(&mut m, cid, "entry", FunctionKind::Function, 3);
    m.func_mut(main_fn).unwrap().role = erek_ir::FuncRole::ModuleInit;
    let s_src = m.sym.intern("HOST_SRC");
    let s_sink = m.sym.intern("sink");
    let hop_ref = m.consts.push(Const::method_ref(hop_fn));
    let hop_callee = emit_val(&mut m, b_main, Op::LoadConst(hop_ref));
    let raw = emit_val(
        &mut m,
        b_main,
        Op::TryGetGlobal {
            name: s_src,
            default: None,
        },
    );
    let forwarded = emit_val(
        &mut m,
        b_main,
        Op::Call {
            callee: hop_callee,
            this: None,
            args: vec![raw],
            kind: CallKind::Direct,
        },
    );
    let sink_callee = emit_val(
        &mut m,
        b_main,
        Op::TryGetGlobal {
            name: s_sink,
            default: None,
        },
    );
    let _ = emit_val(
        &mut m,
        b_main,
        Op::Call {
            callee: sink_callee,
            this: None,
            args: vec![forwarded],
            kind: CallKind::Dynamic,
        },
    );
    emit_void(&mut m, b_main, Op::Return { value: None });

    let base_cfg = TaintConfig {
        sources: vec![SourceSpec::GlobalLoad {
            name: "HOST_SRC".to_owned(),
        }],
        sinks: vec![SinkSpec::Call {
            name: "sink".to_owned(),
        }],
        lifecycle_harness: false,
        ..TaintConfig::default()
    };

    // 1. Pre-cancelled `CancelToken` across every prepare & run entrypoint.
    let pre_token = CancelToken::new();
    pre_token.cancel();
    let pre_cfg = TaintConfig {
        cancel: Some(pre_token.clone()),
        ..base_cfg.clone()
    };
    assert!(matches!(
        PreparedModule::try_prepare_borrowed(&m, &pre_cfg),
        Err(ExecutionError::Cancelled)
    ));
    assert!(matches!(
        PreparedModule::try_prepare_owned(m.clone(), &pre_cfg),
        Err(ExecutionError::Cancelled)
    ));
    let prepared = PreparedModule::borrowed(&m, &base_cfg);
    assert_eq!(
        try_run_taint(&m, &pre_cfg).unwrap_err(),
        ExecutionError::Cancelled
    );
    assert_eq!(
        try_run_taint_full(&m, &pre_cfg).unwrap_err(),
        ExecutionError::Cancelled
    );
    assert_eq!(
        try_run_taint_prepared(&prepared, &pre_cfg).unwrap_err(),
        ExecutionError::Cancelled
    );
    assert_eq!(
        try_run_taint_prepared_full(&prepared, &pre_cfg).unwrap_err(),
        ExecutionError::Cancelled
    );

    // 2. Mid-run cancellation triggered inside `TaintProblem` setup (`build_reactive_taint`).
    #[derive(Debug)]
    struct MidSetupCancelModel {
        token: CancelToken,
    }
    impl AnalysisPlatform for MidSetupCancelModel {}
    impl TaintPlatformModel for MidSetupCancelModel {
        fn name_rules(&self) -> &dyn PlatformNameRules {
            &EmptyPlatformNameRules
        }
        fn build_reactive_taint(&self, _ctx: &ReactiveTaintBuildCtx<'_>) -> ReactiveTaintIndex {
            self.token.cancel();
            ReactiveTaintIndex::default()
        }
    }

    let mid_token = CancelToken::new();
    let mid_cfg = TaintConfig {
        platform_model: Some(Arc::new(MidSetupCancelModel {
            token: mid_token.clone(),
        })),
        cancel: Some(mid_token),
        ..base_cfg.clone()
    };
    assert_eq!(
        try_run_taint(&m, &mid_cfg).unwrap_err(),
        ExecutionError::Cancelled
    );

    // 3. Post-IFDS witness-replay cancellation:
    //    (a) End-to-end via `PlatformNameRules` firing `token.cancel()` inside `collect_hits`
    //        at the sink call site AFTER `solve_ifds_boxed` completes, causing witness replay
    //        (`PathIndex::build` / `reconstruct_path`) to abort with `ExecutionError::Cancelled`.
    #[derive(Debug)]
    struct PostSolveReplayCancelRules {
        token: CancelToken,
        armed: std::sync::atomic::AtomicBool,
    }
    impl PlatformNameRules for PostSolveReplayCancelRules {
        fn global_alias_cow(&self, name: &str) -> Option<Cow<'static, str>> {
            if self.armed.load(std::sync::atomic::Ordering::Relaxed) && name == "sink" {
                self.token.cancel();
            }
            None
        }
    }
    #[derive(Debug)]
    struct PostSolveReplayCancelModel {
        rules: PostSolveReplayCancelRules,
    }
    impl AnalysisPlatform for PostSolveReplayCancelModel {}
    impl TaintPlatformModel for PostSolveReplayCancelModel {
        fn name_rules(&self) -> &dyn PlatformNameRules {
            &self.rules
        }
        fn build_reactive_taint(&self, _ctx: &ReactiveTaintBuildCtx<'_>) -> ReactiveTaintIndex {
            // `build_reactive_taint` runs at the end of `TaintProblem` indexing;
            // arming here ensures the next `"sink"` global lookup occurs inside
            // post-IFDS `collect_hits` right before witness replay!
            self.rules
                .armed
                .store(true, std::sync::atomic::Ordering::Relaxed);
            ReactiveTaintIndex::default()
        }
    }

    let replay_token = CancelToken::new();
    let replay_model: Arc<dyn TaintPlatformModel> = Arc::new(PostSolveReplayCancelModel {
        rules: PostSolveReplayCancelRules {
            token: replay_token.clone(),
            armed: std::sync::atomic::AtomicBool::new(false),
        },
    });
    let replay_prep = PreparedModule::borrowed(
        &m,
        &TaintConfig {
            platform_model: Some(Arc::clone(&replay_model)),
            ..base_cfg.clone()
        },
    );
    let replay_cfg = TaintConfig {
        platform_model: Some(replay_model),
        cancel: Some(replay_token),
        ..base_cfg.clone()
    };
    assert_eq!(
        try_run_taint_prepared(&replay_prep, &replay_cfg).unwrap_err(),
        ExecutionError::Cancelled
    );

    //    (b) Direct `PathIndex::build` and `reconstruct_path` cancellation checks on a
    //        solved multi-hop `(TaintReport, IfdsResult<Fact>)`.
    let full_out = try_run_taint_prepared_full(&prepared, &base_cfg)
        .expect("uncancelled full solve")
        .into_value();
    let (solved_rep, solved_res) = full_out;
    assert_eq!(solved_rep.hits.len(), 1);
    assert!(solved_rep.hits[0].path.len() >= 3);

    assert!(matches!(
        PathIndex::build(
            prepared.module(),
            prepared.links(),
            &solved_res,
            Some(&pre_token)
        ),
        Err(ExecutionError::Cancelled)
    ));
    let path_index =
        PathIndex::build(prepared.module(), prepared.links(), &solved_res, None).expect("index");
    let prop_stores = build_driver_prop_stores(
        prepared.module(),
        prepared.links(),
        prepared.static_lex_env(),
    );
    let cg = CallGraph::build_with_reactive(
        prepared.module(),
        prepared.links(),
        prepared.reactive_model(),
    );
    let registry = build_driver_registry(&base_cfg);
    let oracle = Box::new(Oracle::Rung0(Rung0AliasOracle::with_links_and_graph(
        prepared.module(),
        prepared.links(),
        &cg,
        None,
    )));
    let problem = TaintProblem::try_new_boxed_with_indexed_reactive_and_lex_env(
        prepared.module(),
        Cow::Borrowed(prepared.links()),
        prop_stores,
        &cg,
        oracle,
        &registry,
        &base_cfg,
        None,
        Some(Arc::clone(prepared.reactive_model())),
        Some(Arc::clone(prepared.static_lex_env())),
        None,
    )
    .expect("problem");
    let gap_graph = GapCallGraph::new(&cg, problem.gap_edges());
    assert!(matches!(
        reconstruct_path(
            prepared.module(),
            &problem,
            &gap_graph,
            &solved_res,
            &path_index,
            &solved_rep.hits[0],
            Some(&pre_token),
        ),
        Err(ExecutionError::Cancelled)
    ));
}

#[test]
fn pta_execution_status_distinguishes_initial_0cfa_from_1cfa_and_retry() {
    let mut m_small = Module::new();
    let d_mod = m_small.sym.intern("LMod0Cfa;");
    let n_mod = m_small.sym.intern("Mod0Cfa");
    let cid = ClassId::new(0);
    m_small.classes.push(ClassData::new(d_mod, n_mod));

    let empty_shape = m_small.consts.push_object([]);
    let s_hop = m_small.sym.intern("hop");
    let s_prop = m_small.sym.intern("secret");

    let (id_fn, b_id, id_params) = add_fn(&mut m_small, cid, "boxChain", FunctionKind::Function, 4);
    let mut cur = id_params[3];
    for _ in 0..8 {
        let box_obj = emit_val(&mut m_small, b_id, Op::AllocObject { shape: empty_shape });
        emit_void(
            &mut m_small,
            b_id,
            Op::StoreProp {
                object: box_obj,
                name: s_hop,
                value: cur,
            },
        );
        cur = emit_val(
            &mut m_small,
            b_id,
            Op::LoadProp {
                object: box_obj,
                name: s_hop,
            },
        );
    }
    emit_void(&mut m_small, b_id, Op::Return { value: Some(cur) });

    let (main_fn, b_main, _) = add_fn(&mut m_small, cid, "entry", FunctionKind::Function, 3);
    m_small.func_mut(main_fn).unwrap().role = erek_ir::FuncRole::ModuleInit;
    let s_src = m_small.sym.intern("HOST_SRC");
    let s_sink = m_small.sym.intern("sink");
    let id_ref = m_small.consts.push(Const::method_ref(id_fn));
    let id_callee = emit_val(&mut m_small, b_main, Op::LoadConst(id_ref));
    let src_val = emit_val(
        &mut m_small,
        b_main,
        Op::TryGetGlobal {
            name: s_src,
            default: None,
        },
    );
    let shared_obj = emit_val(&mut m_small, b_main, Op::AllocObject { shape: empty_shape });
    emit_void(
        &mut m_small,
        b_main,
        Op::StoreProp {
            object: shared_obj,
            name: s_prop,
            value: src_val,
        },
    );
    let mut first_res = None;
    for site_idx in 0..8 {
        let boxed = emit_val(
            &mut m_small,
            b_main,
            Op::Call {
                callee: id_callee,
                this: None,
                args: vec![shared_obj],
                kind: CallKind::Direct,
            },
        );
        if site_idx == 0 {
            first_res = Some(boxed);
        }
    }
    let loaded = emit_val(
        &mut m_small,
        b_main,
        Op::LoadProp {
            object: first_res.expect("site 0 result"),
            name: s_prop,
        },
    );
    let sink_callee = emit_val(
        &mut m_small,
        b_main,
        Op::TryGetGlobal {
            name: s_sink,
            default: None,
        },
    );
    let _ = emit_val(
        &mut m_small,
        b_main,
        Op::Call {
            callee: sink_callee,
            this: None,
            args: vec![loaded],
            kind: CallKind::Dynamic,
        },
    );
    emit_void(&mut m_small, b_main, Op::Return { value: None });

    let base_cfg = TaintConfig {
        sources: vec![SourceSpec::GlobalLoad {
            name: "HOST_SRC".to_owned(),
        }],
        sinks: vec![SinkSpec::Call {
            name: "sink".to_owned(),
        }],
        lifecycle_harness: false,
        ..TaintConfig::default()
    };

    // 1. `< 16_384` functions: whole-module PTA runs in `1-CFA` (`!stats.global_0cfa`)
    //    and reports `PtaExecutionStatus::Converged1Cfa`.
    let prep_small = PreparedModule::borrowed(&m_small, &base_cfg);
    let out_1cfa = try_run_taint_prepared(&prep_small, &base_cfg).expect("1-CFA ok");
    assert_eq!(out_1cfa.completion, Completion::Complete);
    assert_eq!(out_1cfa.value.alias_rung_used, 2);
    assert_eq!(out_1cfa.value.hits.len(), 1);
    let steps_1cfa = match out_1cfa.value.pta_status {
        PtaExecutionStatus::Converged1Cfa(stats) => {
            assert!(!stats.capped);
            assert!(!stats.global_0cfa);
            stats.steps_taken
        }
        other => panic!("expected Converged1Cfa, got {other:?}"),
    };

    // 2. `1-CFA -> 0-CFA` retry reports `PtaExecutionStatus::Converged0CfaRetry`
    //    with `!first_capped.global_0cfa` and `final_stats.global_0cfa`.
    let cg_small = CallGraph::build_with_reactive(
        prep_small.module(),
        prep_small.links(),
        prep_small.reactive_model(),
    );
    let steps_0cfa = erek_analysis::dataflow::pta::analyze_with_links_and_roots(
        prep_small.module(),
        prep_small.links(),
        &cg_small,
        &PtaConfig {
            context_collapse_threshold: Some(0),
            reactive_model: Some(Arc::clone(prep_small.reactive_model())),
            ..PtaConfig::default()
        },
        None,
    )
    .stats()
    .steps_taken;
    assert!(steps_0cfa + 4 < steps_1cfa);
    let mid_budget = (steps_0cfa + steps_1cfa) / 2;
    let mid_cfg = TaintConfig {
        pta_step_budget: Some(mid_budget),
        ..base_cfg.clone()
    };
    let retry_stage = build_graph_stage_with_retry(
        prep_small.module(),
        prep_small.links(),
        &cg_small,
        prep_small.reactive_model(),
        &mid_cfg,
        None,
        true,
    )
    .expect("retry stage");
    match retry_stage.pta_status() {
        PtaExecutionStatus::Converged0CfaRetry {
            first_capped,
            final_stats,
        } => {
            assert!(first_capped.capped);
            assert!(!first_capped.global_0cfa);
            assert!(!final_stats.capped);
            assert!(final_stats.global_0cfa);
        }
        other => panic!("expected Converged0CfaRetry, got {other:?}"),
    }

    // 3. `>= 16_384` functions: whole-module PTA automatically starts directly in
    //    collapsed `0-CFA` (`stats.global_0cfa == true`) and MUST report
    //    `PtaExecutionStatus::Converged0CfaInitial(stats)`, never `Converged1Cfa`.
    let mut m_mega = m_small.clone();
    let stub_sym = m_mega.sym.intern("ext_stub");
    while m_mega.functions.len() < 16_384 {
        let mut ext = FunctionData::new(cid, stub_sym, FunctionKind::Function);
        ext.is_external = true;
        m_mega.functions.push(ext);
    }
    let prep_mega = PreparedModule::borrowed(&m_mega, &base_cfg);
    for out_init_0cfa in [
        try_run_taint(&m_mega, &base_cfg).expect("mega try_run_taint"),
        try_run_taint_prepared(&prep_mega, &base_cfg).expect("mega try_run_taint_prepared"),
    ] {
        assert_eq!(out_init_0cfa.completion, Completion::Complete);
        assert_eq!(out_init_0cfa.value.alias_rung_used, 2);
        assert_eq!(out_init_0cfa.value.hits.len(), 1);
        match out_init_0cfa.value.pta_status {
            PtaExecutionStatus::Converged0CfaInitial(stats) => {
                assert!(!stats.capped);
                assert!(stats.global_0cfa);
                assert_eq!(stats.steps_taken, steps_0cfa);
            }
            other => panic!("expected Converged0CfaInitial, got {other:?}"),
        }
    }

    // 4. Budget-capped `>= 16_384`-fn module skips redundant `0-CFA` retry and
    //    degrades cleanly to `FellBackToRung1` with `capped_stats.global_0cfa == true`.
    let tiny_cfg = TaintConfig {
        pta_step_budget: Some(1),
        ..base_cfg
    };
    let out_mega_fb = try_run_taint_prepared(&prep_mega, &tiny_cfg).expect("mega fallback");
    assert_eq!(out_mega_fb.completion, Completion::Complete);
    assert_eq!(out_mega_fb.value.alias_rung_used, 1);
    match out_mega_fb.value.pta_status {
        PtaExecutionStatus::FellBackToRung1 { capped_stats } => {
            assert!(capped_stats.capped);
            assert!(capped_stats.global_0cfa);
        }
        other => panic!("expected FellBackToRung1, got {other:?}"),
    }
}

#[test]
fn late_cancel_token_after_ifds_before_report_publication_returns_cancelled() {
    use std::borrow::Cow;
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};

    use crate::platform::{PlatformNameRules, ReactiveTaintBuildCtx};
    use crate::reactive::ReactiveTaintIndex;
    use crate::summary::{Endpoint, Summary};

    // 1. Post-IFDS cancellation during `reconcile_sparse_skipped_calls` on a 0-sink run.
    {
        let mut m = Module::new();
        let d_mod = m.sym.intern("LPostIfdsSparseCancel;");
        let n_mod = m.sym.intern("PostIfdsSparseCancel");
        let cid = ClassId::new(0);
        m.classes.push(ClassData::new(d_mod, n_mod));
        let (main_fn, b_main, _) = add_fn(&mut m, cid, "entry", FunctionKind::Function, 3);
        m.func_mut(main_fn).unwrap().role = erek_ir::FuncRole::ModuleInit;

        let s_src = m.sym.intern("HOST_SRC");
        let s_skipped = m.sym.intern("skippedHelper");
        let c_one = m.consts.push(Const::Int32(1));

        let raw = emit_val(
            &mut m,
            b_main,
            Op::TryGetGlobal {
                name: s_src,
                default: None,
            },
        );
        let one = emit_val(&mut m, b_main, Op::LoadConst(c_one));
        let skipped_callee = emit_val(
            &mut m,
            b_main,
            Op::TryGetGlobal {
                name: s_skipped,
                default: None,
            },
        );
        let _ = emit_val(
            &mut m,
            b_main,
            Op::Call {
                callee: skipped_callee,
                this: None,
                args: vec![one],
                kind: CallKind::Dynamic,
            },
        );
        emit_void(&mut m, b_main, Op::Return { value: Some(raw) });

        #[derive(Debug)]
        struct SparseReconcileCancelRules {
            token: CancelToken,
            armed: AtomicBool,
            fired: AtomicBool,
        }
        impl PlatformNameRules for SparseReconcileCancelRules {
            fn global_alias_cow(&self, name: &str) -> Option<Cow<'static, str>> {
                if self.armed.load(Ordering::Relaxed) && name == "skippedHelper" {
                    self.fired.store(true, Ordering::Relaxed);
                    self.token.cancel();
                }
                None
            }
        }
        #[derive(Debug)]
        struct SparseReconcileCancelModel {
            rules: Arc<SparseReconcileCancelRules>,
        }
        impl AnalysisPlatform for SparseReconcileCancelModel {}
        impl TaintPlatformModel for SparseReconcileCancelModel {
            fn name_rules(&self) -> &dyn PlatformNameRules {
                &*self.rules
            }
            fn build_reactive_taint(&self, _ctx: &ReactiveTaintBuildCtx<'_>) -> ReactiveTaintIndex {
                self.rules.armed.store(true, Ordering::Relaxed);
                ReactiveTaintIndex::default()
            }
        }

        let token = CancelToken::new();
        let rules = Arc::new(SparseReconcileCancelRules {
            token: token.clone(),
            armed: AtomicBool::new(false),
            fired: AtomicBool::new(false),
        });
        let model: Arc<dyn TaintPlatformModel> = Arc::new(SparseReconcileCancelModel {
            rules: Arc::clone(&rules),
        });
        let base_cfg = TaintConfig {
            sources: vec![SourceSpec::GlobalLoad {
                name: "HOST_SRC".to_owned(),
            }],
            sinks: Vec::new(),
            lifecycle_harness: false,
            platform_model: Some(Arc::clone(&model)),
            ..TaintConfig::default()
        };
        let prep = PreparedModule::borrowed(&m, &base_cfg);
        let cancel_cfg = TaintConfig {
            cancel: Some(token),
            ..base_cfg
        };
        assert_eq!(
            try_run_taint_prepared_full(&prep, &cancel_cfg).unwrap_err(),
            ExecutionError::Cancelled
        );
        assert!(
            rules.fired.load(Ordering::Relaxed),
            "expected cancellation to fire inside post-IFDS reconcile_sparse_skipped_calls"
        );
    }

    // 2. Post-IFDS cancellation during `collect_hits` on a ZERO-hit report
    //    (where `PathIndex::build` and `reconstruct_path` are never entered).
    {
        let mut m = Module::new();
        let d_mod = m.sym.intern("LPostIfdsZeroHitCancel;");
        let n_mod = m.sym.intern("PostIfdsZeroHitCancel");
        let cid = ClassId::new(0);
        m.classes.push(ClassData::new(d_mod, n_mod));
        let (main_fn, b_main, _) = add_fn(&mut m, cid, "entry", FunctionKind::Function, 3);
        m.func_mut(main_fn).unwrap().role = erek_ir::FuncRole::ModuleInit;

        let s_src = m.sym.intern("HOST_SRC");
        let s_sink = m.sym.intern("sink");
        let c_clean = m.consts.push(Const::Int32(42));

        let tainted = emit_val(
            &mut m,
            b_main,
            Op::TryGetGlobal {
                name: s_src,
                default: None,
            },
        );
        let clean = emit_val(&mut m, b_main, Op::LoadConst(c_clean));
        let sink_callee = emit_val(
            &mut m,
            b_main,
            Op::TryGetGlobal {
                name: s_sink,
                default: None,
            },
        );
        // `tainted` is live across `sink(clean)` to `Return(tainted)`, so
        // `has_non_zero_fact_at(sink_call)` is true while `hits` remains empty!
        let _ = emit_val(
            &mut m,
            b_main,
            Op::Call {
                callee: sink_callee,
                this: None,
                args: vec![clean],
                kind: CallKind::Dynamic,
            },
        );
        emit_void(
            &mut m,
            b_main,
            Op::Return {
                value: Some(tainted),
            },
        );

        #[derive(Debug)]
        struct ZeroHitPostSolveRules {
            token: CancelToken,
            armed: AtomicBool,
            fired: AtomicBool,
        }
        impl PlatformNameRules for ZeroHitPostSolveRules {
            fn global_alias_cow(&self, name: &str) -> Option<Cow<'static, str>> {
                if self.armed.load(Ordering::Relaxed) && name == "sink" {
                    self.fired.store(true, Ordering::Relaxed);
                    self.token.cancel();
                }
                None
            }
        }
        #[derive(Debug)]
        struct ZeroHitPostSolveModel {
            rules: Arc<ZeroHitPostSolveRules>,
        }
        impl AnalysisPlatform for ZeroHitPostSolveModel {}
        impl TaintPlatformModel for ZeroHitPostSolveModel {
            fn name_rules(&self) -> &dyn PlatformNameRules {
                &*self.rules
            }
            fn build_reactive_taint(&self, _ctx: &ReactiveTaintBuildCtx<'_>) -> ReactiveTaintIndex {
                self.rules.armed.store(true, Ordering::Relaxed);
                ReactiveTaintIndex::default()
            }
        }

        let base_cfg = TaintConfig {
            sources: vec![SourceSpec::GlobalLoad {
                name: "HOST_SRC".to_owned(),
            }],
            sinks: vec![SinkSpec::Call {
                name: "sink".to_owned(),
            }],
            lifecycle_harness: false,
            ..TaintConfig::default()
        };
        let baseline = try_run_taint(&m, &base_cfg).expect("baseline ok");
        assert!(baseline.value.hits.is_empty());

        let token = CancelToken::new();
        let rules = Arc::new(ZeroHitPostSolveRules {
            token: token.clone(),
            armed: AtomicBool::new(false),
            fired: AtomicBool::new(false),
        });
        let model: Arc<dyn TaintPlatformModel> = Arc::new(ZeroHitPostSolveModel {
            rules: Arc::clone(&rules),
        });
        let prep_cfg = TaintConfig {
            platform_model: Some(Arc::clone(&model)),
            ..base_cfg.clone()
        };
        let prep = PreparedModule::borrowed(&m, &prep_cfg);
        let run_cfg = TaintConfig {
            cancel: Some(token),
            ..prep_cfg
        };
        assert_eq!(
            try_run_taint_prepared(&prep, &run_cfg).unwrap_err(),
            ExecutionError::Cancelled
        );
        assert!(
            rules.fired.load(Ordering::Relaxed),
            "expected cancellation to fire on zero-hit sink scan after IFDS"
        );
    }

    // 3. Late cancellation INSIDE `reconstruct_path` (after `collect_hits`,
    //    `shrink_for_path_replay`, and `PathIndex::build` have already succeeded)
    //    right before `hits.sort_by` and `Ok(Outcome)` publication.
    {
        let mut m = Module::new();
        let d_mod = m.sym.intern("LLateWitnessReplayCancel;");
        let n_mod = m.sym.intern("LateWitnessReplayCancel");
        let cid = ClassId::new(0);
        m.classes.push(ClassData::new(d_mod, n_mod));
        let (main_fn, b_main, _) = add_fn(&mut m, cid, "entry", FunctionKind::Function, 3);
        m.func_mut(main_fn).unwrap().role = erek_ir::FuncRole::ModuleInit;

        let s_src = m.sym.intern("HOST_SRC");
        let s_relay = m.sym.intern("fwRelay");
        let s_sink = m.sym.intern("sink");

        let raw = emit_val(
            &mut m,
            b_main,
            Op::TryGetGlobal {
                name: s_src,
                default: None,
            },
        );
        let relay_callee = emit_val(
            &mut m,
            b_main,
            Op::TryGetGlobal {
                name: s_relay,
                default: None,
            },
        );
        let relayed = emit_val(
            &mut m,
            b_main,
            Op::Call {
                callee: relay_callee,
                this: None,
                args: vec![raw],
                kind: CallKind::Dynamic,
            },
        );
        let sink_callee = emit_val(
            &mut m,
            b_main,
            Op::TryGetGlobal {
                name: s_sink,
                default: None,
            },
        );
        let _ = emit_val(
            &mut m,
            b_main,
            Op::Call {
                callee: sink_callee,
                this: None,
                args: vec![relayed],
                kind: CallKind::Dynamic,
            },
        );
        emit_void(&mut m, b_main, Op::Return { value: None });

        // `stage`: 0 = pre-IFDS setup, 1 = IFDS running / awaiting `collect_hits`,
        // 2 = inside post-`collect_hits` witness replay (`reconstruct_path`).
        #[derive(Debug)]
        struct LateReplayState {
            token: CancelToken,
            stage: AtomicU8,
            fired_in_replay: AtomicBool,
            relay_summary: OnceLock<Summary>,
        }
        #[derive(Debug)]
        struct LateReplayRules {
            state: Arc<LateReplayState>,
        }
        impl PlatformNameRules for LateReplayRules {
            fn global_alias_cow(&self, name: &str) -> Option<Cow<'static, str>> {
                if name == "sink" && self.state.stage.load(Ordering::Relaxed) == 1 {
                    self.state.stage.store(2, Ordering::Relaxed);
                }
                None
            }
        }
        #[derive(Debug)]
        struct LateReplayModel {
            state: Arc<LateReplayState>,
            rules: LateReplayRules,
        }
        impl AnalysisPlatform for LateReplayModel {}
        impl TaintPlatformModel for LateReplayModel {
            fn name_rules(&self) -> &dyn PlatformNameRules {
                &self.rules
            }
            fn build_reactive_taint(&self, _ctx: &ReactiveTaintBuildCtx<'_>) -> ReactiveTaintIndex {
                self.state.stage.store(1, Ordering::Relaxed);
                ReactiveTaintIndex::default()
            }
            fn lookup_framework_summary(&self, name: &str, argc: usize) -> Option<&Summary> {
                if name == "fwRelay" && argc == 1 {
                    if self.state.stage.load(Ordering::Relaxed) == 2 {
                        self.state.fired_in_replay.store(true, Ordering::Relaxed);
                        self.state.token.cancel();
                    }
                    return Some(self.state.relay_summary.get_or_init(|| {
                        Summary::new("param0 -> return").flow(Endpoint::Param(0), Endpoint::Return)
                    }));
                }
                None
            }
            fn has_any_framework_summary(&self, name: &str) -> bool {
                name == "fwRelay"
            }
        }

        let token = CancelToken::new();
        let state = Arc::new(LateReplayState {
            token: token.clone(),
            stage: AtomicU8::new(0),
            fired_in_replay: AtomicBool::new(false),
            relay_summary: OnceLock::new(),
        });
        let model: Arc<dyn TaintPlatformModel> = Arc::new(LateReplayModel {
            state: Arc::clone(&state),
            rules: LateReplayRules {
                state: Arc::clone(&state),
            },
        });
        let base_cfg = TaintConfig {
            sources: vec![SourceSpec::GlobalLoad {
                name: "HOST_SRC".to_owned(),
            }],
            sinks: vec![SinkSpec::Call {
                name: "sink".to_owned(),
            }],
            lifecycle_harness: false,
            platform_model: Some(Arc::clone(&model)),
            ..TaintConfig::default()
        };
        let prep = PreparedModule::borrowed(&m, &base_cfg);
        let run_cfg = TaintConfig {
            cancel: Some(token),
            ..base_cfg
        };
        assert_eq!(
            try_run_taint_prepared_full(&prep, &run_cfg).unwrap_err(),
            ExecutionError::Cancelled
        );
        assert!(
            state.fired_in_replay.load(Ordering::Relaxed),
            "expected cancellation to trigger inside reconstruct_path after PathIndex::build"
        );
    }
}

#[test]
fn cancellable_hit_sort_matches_std_sort_by_and_cancels_promptly_mid_sort() {
    use crate::fact::{HeapKey, TaintBase};

    const TOTAL_HITS: usize = 2_803;

    let positions = ["arg 0", "arg 1", "this", "base", "callee"];
    let sinks = ["zeta_sink", "alpha_sink", "gamma_sink", "beta_sink"];

    let mut state: u64 = 0xD1B5_4A32_D192_ED03;
    let mut next_u64 = || -> u64 {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };

    let mut synthetic_hits = Vec::with_capacity(TOTAL_HITS);
    for idx in 0..TOTAL_HITS {
        // Every 11th entry duplicates the exact sort key `(call, position, fact, sink)` of an
        // earlier hit while carrying a distinct `(seed, path)` payload to verify sort stability.
        if idx >= 17 && idx % 11 == 0 {
            let prev: &SinkHit = &synthetic_hits[idx - 17];
            synthetic_hits.push(SinkHit {
                sink: prev.sink.clone(),
                call: prev.call,
                loc: prev.loc,
                position: prev.position.clone(),
                fact: prev.fact.clone(),
                seed: (FuncId::new(idx as u32), Fact::Zero),
                path: vec![PathStep {
                    inst: InstId::new(idx as u32),
                    loc: None,
                    op: format!("TieStep{idx}"),
                }],
            });
            continue;
        }

        let r0 = next_u64();
        let r1 = next_u64();
        let call = InstId::new((r0 % 37) as u32);
        let position = positions[(r0 as usize >> 8) % positions.len()].to_owned();
        let sink = sinks[(r0 as usize >> 16) % sinks.len()].to_owned();
        let base = match (r1 % 7) as u8 {
            0 => TaintBase::Local(ValueId::new(((r1 >> 8) % 9) as u32)),
            1 => TaintBase::Heap(HeapKey::Unknown),
            2 => TaintBase::Heap(HeapKey::strong(InstId::new(((r1 >> 8) % 7) as u32))),
            3 => TaintBase::Heap(HeapKey::weak(InstId::new(((r1 >> 8) % 7) as u32))),
            4 => TaintBase::Global(erek_ir::Sym::new(((r1 >> 8) % 6) as u32)),
            5 => TaintBase::ModuleVar(
                ClassId::new(((r1 >> 8) % 3) as u32),
                ((r1 >> 16) % 4) as u32,
            ),
            _ => TaintBase::LexVar(((r1 >> 8) % 4) as u32, ((r1 >> 16) % 4) as u16),
        };
        let mut fact = TaintFact::local(ValueId::new(0)).rebased(base);
        let depth = ((r1 >> 24) % 4) as usize;
        for step in 0..depth {
            let key = match ((r1 >> (28 + step * 4)) % 3) as u8 {
                0 => FieldKey::Named(erek_ir::Sym::new(((r0 >> (24 + step * 4)) % 5) as u32)),
                1 => FieldKey::AnyIndex,
                _ => FieldKey::AnyDynamic,
            };
            fact = fact.pushed(key, 5);
        }

        synthetic_hits.push(SinkHit {
            sink,
            call,
            loc: None,
            position,
            fact,
            seed: (FuncId::new(idx as u32), Fact::Zero),
            path: vec![PathStep {
                inst: InstId::new(idx as u32),
                loc: None,
                op: format!("Step{idx}"),
            }],
        });
    }

    assert_eq!(synthetic_hits.len(), TOTAL_HITS);
    assert!(synthetic_hits.len() > 2_500 && synthetic_hits.len() > CANCELLABLE_SORT_THRESHOLD);

    let mut expected = synthetic_hits.clone();
    expected.sort_by(cmp_sink_hit);

    // 1. Exact `N20` ordering & stability parity without a cancel token.
    let mut actual_none = synthetic_hits.clone();
    sort_hits_cancellable(&mut actual_none, None).expect("uncancelled sort must succeed");
    assert_eq!(actual_none, expected);

    // 2. Exact `N20` ordering & stability parity with an active, uncancelled token.
    let live_token = CancelToken::new();
    let mut actual_live = synthetic_hits.clone();
    sort_hits_cancellable(&mut actual_live, Some(&live_token))
        .expect("sort with live uncancelled token must succeed");
    assert_eq!(actual_live, expected);

    // 3. Prompt mid-sort `Err(ExecutionError::Cancelled)` within one 1024-op poll window.
    let mut full_comparisons = 0usize;
    let mut full_probe = synthetic_hits.clone();
    sort_vec_cancellable_by(&mut full_probe, None, empty_sink_hit, |a, b| {
        full_comparisons += 1;
        cmp_sink_hit(a, b)
    })
    .expect("probe sort must succeed");
    assert_eq!(full_probe, expected);
    assert!(
        full_comparisons > 20_000,
        "expected > 20,000 merge comparisons across {TOTAL_HITS} hits, got {full_comparisons}"
    );

    let mid_token = CancelToken::new();
    let trigger_at = 2_048usize;
    let mut mid_comparisons = 0usize;
    let mut mid_hits = synthetic_hits.clone();
    let err = sort_vec_cancellable_by(&mut mid_hits, Some(&mid_token), empty_sink_hit, |a, b| {
        mid_comparisons += 1;
        if mid_comparisons == trigger_at {
            mid_token.cancel();
        }
        cmp_sink_hit(a, b)
    })
    .expect_err("mid-sort CancelToken trigger must abort sort with Cancelled");
    assert_eq!(err, ExecutionError::Cancelled);
    assert!(
        (trigger_at..=trigger_at + CANCELLABLE_SORT_THRESHOLD).contains(&mid_comparisons),
        "expected prompt cancellation within <= {CANCELLABLE_SORT_THRESHOLD} ops after {trigger_at}, got {mid_comparisons} (full sort = {full_comparisons})"
    );

    // 4. Pre-triggered `CancelToken` aborts immediately on `sort_hits_cancellable`.
    let pre_cancelled = CancelToken::new();
    pre_cancelled.cancel();
    let mut pre_hits = synthetic_hits;
    assert_eq!(
        sort_hits_cancellable(&mut pre_hits, Some(&pre_cancelled)).unwrap_err(),
        ExecutionError::Cancelled
    );
}

#[test]
fn path_replay_anchor_and_fact_enumerators_short_circuit_underlying_csr_on_cancel() {
    const ARITY: u16 = 16;

    let mut m = Module::new();
    let d_glob = m.sym.intern("LPathReplayShortCircuit;");
    let n_glob = m.sym.intern("PathReplayShortCircuit");
    let cid = ClassId::new(0);
    m.classes.push(ClassData::new(d_glob, n_glob));

    let (helper_fn, b_h, p_h) = add_fn(&mut m, cid, "helper", FunctionKind::Function, 3 + ARITY);
    let mut acc = p_h[3];
    for &arg in &p_h[4..] {
        acc = emit_val(
            &mut m,
            b_h,
            Op::BinaryOp {
                op: erek_ir::BinOp::Add,
                lhs: acc,
                rhs: arg,
            },
        );
    }
    let s_sink = m.sym.intern("sink");
    let sink_callee = emit_val(
        &mut m,
        b_h,
        Op::TryGetGlobal {
            name: s_sink,
            default: None,
        },
    );
    let sink_call = InstId::new(m.insts.len() as u32);
    let _ = emit_val(
        &mut m,
        b_h,
        Op::Call {
            callee: sink_callee,
            this: None,
            args: vec![acc],
            kind: CallKind::Dynamic,
        },
    );
    emit_void(&mut m, b_h, Op::Return { value: Some(acc) });

    let (_main_fn, b_main, _) = add_fn(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    let s_src = m.sym.intern("HOST_SRC");
    let mut call_args = Vec::with_capacity(ARITY as usize);
    for _ in 0..ARITY {
        call_args.push(emit_val(
            &mut m,
            b_main,
            Op::TryGetGlobal {
                name: s_src,
                default: None,
            },
        ));
    }
    let helper_ref = m.consts.push(Const::method_ref(helper_fn));
    let helper_callee = emit_val(&mut m, b_main, Op::LoadConst(helper_ref));
    let main_call = InstId::new(m.insts.len() as u32);
    let _ = emit_val(
        &mut m,
        b_main,
        Op::Call {
            callee: helper_callee,
            this: None,
            args: call_args,
            kind: CallKind::Dynamic,
        },
    );
    emit_void(&mut m, b_main, Op::Return { value: None });

    let cfg = TaintConfig {
        sources: vec![SourceSpec::GlobalLoad {
            name: "HOST_SRC".to_owned(),
        }],
        sinks: vec![SinkSpec::Call {
            name: "sink".to_owned(),
        }],
        lifecycle_harness: false,
        ..TaintConfig::default()
    };

    let (rep, ifds) = run_taint_full(&m, &cfg);
    assert_eq!(rep.hits.len(), 1);
    let zero_id = ifds.id_of_fact(&Fact::Zero).expect("Zero fact interned");
    let acc_fact_id = ifds
        .id_of_fact(&Fact::Taint(TaintFact::local(acc)))
        .expect("acc taint fact interned");
    let helper_param0_fact_id = ifds
        .id_of_fact(&Fact::Taint(TaintFact::local(p_h[3])))
        .expect("helper param0 fact interned");

    // 1. Baseline uncancelled `try_for_each_anchor_at` visits all 16 procedure-entry anchors.
    let mut baseline_anchors = Vec::new();
    let mut steps = 0usize;
    path_replay::try_for_each_anchor_at(
        &ifds,
        sink_call,
        acc_fact_id,
        &mut steps,
        None,
        |src_id| baseline_anchors.push(src_id),
    )
    .expect("uncancelled anchor scan must succeed");
    assert_eq!(baseline_anchors.len(), ARITY as usize);

    // Mid-scan cancellation at the `poll_step` boundary short-circuits `IfdsResult` immediately
    // on the 2nd anchor instead of draining all remaining anchors.
    let mid_anchor_token = CancelToken::new();
    let mut visited_anchors = 0usize;
    let mut anchor_steps = 1023usize;
    let err = path_replay::try_for_each_anchor_at(
        &ifds,
        sink_call,
        acc_fact_id,
        &mut anchor_steps,
        Some(&mid_anchor_token),
        |_src_id| {
            visited_anchors += 1;
            mid_anchor_token.cancel();
        },
    )
    .expect_err("mid-scan CancelToken must abort anchor enumeration");
    assert_eq!(err, ExecutionError::Cancelled);
    assert_eq!(visited_anchors, 1);

    // Pre-cancelled token aborts immediately even when 0 anchors match `(main_call, helper_param0_fact_id)`.
    let pre_cancelled = CancelToken::new();
    pre_cancelled.cancel();
    let mut zero_match_steps = 1usize;
    assert_eq!(
        path_replay::try_for_each_anchor_at(
            &ifds,
            main_call,
            helper_param0_fact_id,
            &mut zero_match_steps,
            Some(&pre_cancelled),
            |_| panic!("closure must never run when pre-cancelled"),
        )
        .unwrap_err(),
        ExecutionError::Cancelled
    );

    // 2. Baseline uncancelled `try_for_each_fact_with_anchor_at` visits all Zero-anchored facts at `main_call`.
    let mut baseline_facts = Vec::new();
    let mut fact_steps = 0usize;
    path_replay::try_for_each_fact_with_anchor_at(
        &ifds,
        main_call,
        zero_id,
        &mut fact_steps,
        None,
        |dst_id| baseline_facts.push(dst_id),
    )
    .expect("uncancelled fact scan must succeed");
    assert!(
        baseline_facts.len() >= ARITY as usize,
        "expected >= {ARITY} Zero-anchored facts at main_call, got {}",
        baseline_facts.len()
    );

    // Mid-scan cancellation at the `poll_step` boundary short-circuits `IfdsResult` immediately
    // on the 2nd matching CSR row instead of scanning all remaining rows.
    let mid_fact_token = CancelToken::new();
    let mut visited_facts = 0usize;
    let mut mid_fact_steps = 1023usize;
    let err = path_replay::try_for_each_fact_with_anchor_at(
        &ifds,
        main_call,
        zero_id,
        &mut mid_fact_steps,
        Some(&mid_fact_token),
        |_dst_id| {
            visited_facts += 1;
            mid_fact_token.cancel();
        },
    )
    .expect_err("mid-scan CancelToken must abort fact enumeration");
    assert_eq!(err, ExecutionError::Cancelled);
    assert_eq!(visited_facts, 1);

    // Pre-cancelled token aborts with `Cancelled` even when scanning a node whose CSR rows
    // never match `helper_param0_fact_id` (where the closure is never invoked).
    let mut non_matching_steps = 1usize;
    assert_eq!(
        path_replay::try_for_each_fact_with_anchor_at(
            &ifds,
            main_call,
            helper_param0_fact_id,
            &mut non_matching_steps,
            Some(&pre_cancelled),
            |_| panic!("closure must never run on non-matching pre-cancelled scan"),
        )
        .unwrap_err(),
        ExecutionError::Cancelled
    );

    // 3. `try_has_any_fact_with_anchor_at` matches `Zero` at `main_call`, returns `false` for
    // an unreached anchor, and aborts with `Cancelled` when `cancel` is tripped.
    assert_eq!(
        ifds.try_has_any_fact_with_anchor_at(main_call, zero_id, None),
        Ok(true)
    );
    assert_eq!(
        ifds.try_has_any_fact_with_anchor_at(main_call, helper_param0_fact_id, None),
        Ok(false)
    );
    assert_eq!(
        ifds.try_has_any_fact_with_anchor_at(
            main_call,
            helper_param0_fact_id,
            Some(&pre_cancelled)
        ),
        Err(ExecutionError::Cancelled)
    );
}

#[derive(Debug)]
struct CountingReactivePlatformModel {
    needs_prepare: bool,
    prepare_calls: std::sync::atomic::AtomicUsize,
    build_reactive_calls: std::sync::atomic::AtomicUsize,
    build_reactive_with_lex_env_calls: std::sync::atomic::AtomicUsize,
}

impl CountingReactivePlatformModel {
    fn new(needs_prepare: bool) -> Arc<Self> {
        Arc::new(Self {
            needs_prepare,
            prepare_calls: std::sync::atomic::AtomicUsize::new(0),
            build_reactive_calls: std::sync::atomic::AtomicUsize::new(0),
            build_reactive_with_lex_env_calls: std::sync::atomic::AtomicUsize::new(0),
        })
    }

    fn prepare_count(&self) -> usize {
        self.prepare_calls.load(std::sync::atomic::Ordering::SeqCst)
    }

    fn build_reactive_count(&self) -> usize {
        self.build_reactive_calls
            .load(std::sync::atomic::Ordering::SeqCst)
    }

    fn build_reactive_with_lex_env_count(&self) -> usize {
        self.build_reactive_with_lex_env_calls
            .load(std::sync::atomic::Ordering::SeqCst)
    }
}

impl AnalysisPlatform for CountingReactivePlatformModel {
    fn needs_prepare_module(&self, _module: &Module) -> bool {
        self.needs_prepare
    }

    fn prepare_module(&self, _module: &mut Module) {
        self.prepare_calls
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    }

    fn build_reactive_model(&self, module: &Module, links: &ModuleLinkTable) -> ReactiveModelIndex {
        self.build_reactive_calls
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let lex_env = StaticLexEnvIndex::build(module, links);
        ReactiveModelIndex::from_es_accessors_with_links_and_lex_env(module, links, &lex_env)
    }
}

impl TaintPlatformModel for CountingReactivePlatformModel {
    fn build_reactive_model_with_lex_env(
        &self,
        module: &Module,
        links: &ModuleLinkTable,
        lex_env: &StaticLexEnvIndex,
    ) -> ReactiveModelIndex {
        self.build_reactive_with_lex_env_calls
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        ReactiveModelIndex::from_es_accessors_with_links_and_lex_env(module, links, lex_env)
    }
}

/// `#166`: Every `PreparedModule::owned` and `PreparedModule::borrowed` preparation path
/// (`needs_prepare_module` `true`/`false`, `lifecycle_harness` `true`/`false`, and
/// `plan.needs_harness()` `true`/`false`) reuses the prebuilt `StaticLexEnvIndex` via
/// `TaintPlatformModel::build_reactive_model_with_lex_env` (`1` call, `0` calls to
/// `build_reactive_model`) and retains `module.sym`'s reverse index on owned modules
/// while dropping `module.consts`'s deduplication index.
#[test]
fn prepared_module_reuses_lex_env_for_reactive_model_and_retains_sym_index() {
    let build_test_module = |record_count: usize| -> Module {
        let mut m = Module::new();
        for i in 0..record_count {
            let desc = m.sym.intern(&format!("Lrec_{i};"));
            let name = m.sym.intern(&format!("rec_{i}"));
            let cid = ClassId::new(m.classes.len() as u32);
            m.classes.push(ClassData::new(desc, name));
            let (_fid, bid, _) = add_fn(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
            let c_num = m.consts.push(Const::Int32(i as u32));
            let _ = emit_val(&mut m, bid, Op::LoadConst(c_num));
            emit_void(&mut m, bid, Op::Return { value: None });
        }
        assert!(m.sym.has_index());
        assert!(m.consts.has_index());
        m
    };

    let single_mod = build_test_module(1);
    let multi_mod = build_test_module(2);

    // 1. `PreparedModule::owned` (both with `lifecycle_harness = true` and `false`).
    for (base_mod, lifecycle_harness, expect_synth_harness) in
        [(&multi_mod, true, true), (&single_mod, false, false)]
    {
        let model = CountingReactivePlatformModel::new(false);
        let cfg = TaintConfig {
            lifecycle_harness,
            platform_model: Some(Arc::clone(&model) as Arc<dyn TaintPlatformModel>),
            ..TaintConfig::default()
        };
        let prep = PreparedModule::owned(base_mod.clone(), &cfg);
        assert_eq!(model.prepare_count(), 1);
        assert_eq!(model.build_reactive_with_lex_env_count(), 1);
        assert_eq!(model.build_reactive_count(), 0);
        assert_eq!(
            prep.harness().and_then(|h| h.func).is_some(),
            expect_synth_harness
        );
        assert!(prep.module().sym.has_index());
        assert_eq!(
            prep.module().sym.get("func_main_0"),
            base_mod.sym.get("func_main_0")
        );
        assert!(!prep.module().consts.has_index());

        let _ = run_taint_prepared(&prep, &cfg);
        assert_eq!(model.build_reactive_with_lex_env_count(), 1);
        assert_eq!(model.build_reactive_count(), 0);
    }

    // 2. `PreparedModule::borrowed` with `needs_prepare_module == true`
    //    (delegates to owned preparation path).
    for lifecycle_harness in [false, true] {
        let model = CountingReactivePlatformModel::new(true);
        let cfg = TaintConfig {
            lifecycle_harness,
            platform_model: Some(Arc::clone(&model) as Arc<dyn TaintPlatformModel>),
            ..TaintConfig::default()
        };
        let prep = PreparedModule::borrowed(&single_mod, &cfg);
        assert!(!prep.is_borrowed());
        assert_eq!(model.prepare_count(), 1);
        assert_eq!(model.build_reactive_with_lex_env_count(), 1);
        assert_eq!(model.build_reactive_count(), 0);
        assert!(prep.module().sym.has_index());
        assert!(!prep.module().consts.has_index());
    }

    // 3. `PreparedModule::borrowed` with `needs_prepare_module == false`,
    //    `lifecycle_harness == true`, and `plan.needs_harness() == true` (multi-record clone branch).
    {
        let model = CountingReactivePlatformModel::new(false);
        let cfg = TaintConfig {
            lifecycle_harness: true,
            platform_model: Some(Arc::clone(&model) as Arc<dyn TaintPlatformModel>),
            ..TaintConfig::default()
        };
        let prep = PreparedModule::borrowed(&multi_mod, &cfg);
        assert!(!prep.is_borrowed());
        assert!(prep.harness().and_then(|h| h.func).is_some());
        assert_eq!(model.prepare_count(), 0);
        assert_eq!(model.build_reactive_with_lex_env_count(), 1);
        assert_eq!(model.build_reactive_count(), 0);
        assert!(prep.module().sym.has_index());
        assert!(
            prep.module()
                .sym
                .get(DEFAULT_LIFECYCLE_HARNESS_FUNC)
                .is_some()
        );
        assert!(!prep.module().consts.has_index());

        let _ = run_taint_prepared(&prep, &cfg);
        assert_eq!(model.build_reactive_with_lex_env_count(), 1);
        assert_eq!(model.build_reactive_count(), 0);
    }

    // 4. `PreparedModule::borrowed` with `needs_prepare_module == false`,
    //    `lifecycle_harness == true`, and `!plan.needs_harness()` (zero-clone noop-harness branch).
    {
        let model = CountingReactivePlatformModel::new(false);
        let cfg = TaintConfig {
            lifecycle_harness: true,
            platform_model: Some(Arc::clone(&model) as Arc<dyn TaintPlatformModel>),
            ..TaintConfig::default()
        };
        let prep = PreparedModule::borrowed(&single_mod, &cfg);
        assert!(prep.is_borrowed());
        assert!(prep.harness().is_some_and(|h| h.func.is_none()));
        assert_eq!(model.prepare_count(), 0);
        assert_eq!(model.build_reactive_with_lex_env_count(), 1);
        assert_eq!(model.build_reactive_count(), 0);
    }

    // 5. `PreparedModule::borrowed` with `needs_prepare_module == false`
    //    and `lifecycle_harness == false` (zero-clone unaugmented branch).
    for base_mod in [&single_mod, &multi_mod] {
        let model = CountingReactivePlatformModel::new(false);
        let cfg = TaintConfig {
            lifecycle_harness: false,
            platform_model: Some(Arc::clone(&model) as Arc<dyn TaintPlatformModel>),
            ..TaintConfig::default()
        };
        let prep = PreparedModule::borrowed(base_mod, &cfg);
        assert!(prep.is_borrowed());
        assert!(prep.harness().is_none());
        assert_eq!(model.prepare_count(), 0);
        assert_eq!(model.build_reactive_with_lex_env_count(), 1);
        assert_eq!(model.build_reactive_count(), 0);
    }
}

/// `#166`: Verify `TaintReport::closed_dispatch_status` across Rungs `0`, `1`, and `2`,
/// skipping `ClosedDispatchIndex` construction at Rungs `0`/`1` when no incomplete
/// internal call exists (`ClosedDispatchStatus::NotBuilt`), building it cancellably
/// (`ClosedDispatchStatus::Converged`) when an incomplete internal dynamic call exists,
/// and propagating `Err(ExecutionError::Cancelled)` from `try_run_taint` when cancelled
/// at the closed-dispatch construction stage.
#[test]
fn closed_dispatch_status_and_cancellable_eager_build_on_rung0_rung1_and_rung2() {
    use crate::platform::ReactiveTaintViewCtx;
    use crate::reactive::ReactiveTaintIndex;

    let build_module = |with_incomplete_internal_call: bool| -> Module {
        let mut m = Module::new();
        let desc = m.sym.intern("L_GLOBAL;");
        let name = m.sym.intern("_GLOBAL");
        let cid = ClassId::new(0);
        m.classes.push(ClassData::new(desc, name));
        let s_src = m.sym.intern("HOST_SRC");
        let s_sink = m.sym.intern("sink");
        let s_cond = m.sym.intern("HOST_COND");
        let s_ext = m.sym.intern("HOST_MAYBE_CALLEE");

        // Internal helper `forward(func, new_target, this, x) -> x`.
        let (helper_fn, b_helper, p_helper) =
            add_fn(&mut m, cid, "forward", FunctionKind::Function, 4);
        emit_void(
            &mut m,
            b_helper,
            Op::Return {
                value: Some(p_helper[3]),
            },
        );

        let (main_fn, b_entry, _) = add_fn(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
        let taint_v = emit_val(
            &mut m,
            b_entry,
            Op::TryGetGlobal {
                name: s_src,
                default: None,
            },
        );

        if with_incomplete_internal_call {
            let alloc_block = |m: &mut Module, fid: FuncId| -> BlockId {
                let bid = BlockId::new(m.blocks.len() as u32);
                m.blocks.push(Block::default());
                m.functions[fid.index()].blocks.push(bid);
                bid
            };
            let link_norm = |m: &mut Module, from: BlockId, to: BlockId| {
                m.blocks[to.index()].preds.push(erek_ir::Edge {
                    from,
                    kind: erek_ir::EdgeKind::Normal,
                });
            };

            let b_left = alloc_block(&mut m, main_fn);
            let b_right = alloc_block(&mut m, main_fn);
            let b_join = alloc_block(&mut m, main_fn);

            let cond_v = emit_val(
                &mut m,
                b_entry,
                Op::TryGetGlobal {
                    name: s_cond,
                    default: None,
                },
            );
            emit_void(
                &mut m,
                b_entry,
                Op::CondBranch {
                    cond: cond_v,
                    true_dest: b_left,
                    false_dest: b_right,
                },
            );
            link_norm(&mut m, b_entry, b_left);
            link_norm(&mut m, b_entry, b_right);

            let v_known = emit_val(
                &mut m,
                b_left,
                Op::DefineFunc {
                    body: helper_fn,
                    env: erek_ir::EnvBase::Current,
                    captures: Vec::new(),
                    length: 1,
                },
            );
            emit_void(&mut m, b_left, Op::Branch { dest: b_join });
            link_norm(&mut m, b_left, b_join);

            let v_unknown = emit_val(
                &mut m,
                b_right,
                Op::TryGetGlobal {
                    name: s_ext,
                    default: None,
                },
            );
            emit_void(&mut m, b_right, Op::Branch { dest: b_join });
            link_norm(&mut m, b_right, b_join);

            // `Phi(DefineFunc(helper_fn), TryGetGlobal("HOST_MAYBE_CALLEE"))` produces
            // `CallTargets::Resolved([helper_fn])` with `resolution_complete == false`
            // at both Rung 0 and Rung 1.
            let v_callee = emit_val(
                &mut m,
                b_join,
                Op::Phi {
                    entries: vec![
                        erek_ir::PhiInput::normal(b_left, v_known),
                        erek_ir::PhiInput::normal(b_right, v_unknown),
                    ],
                },
            );
            let forwarded = emit_val(
                &mut m,
                b_join,
                Op::Call {
                    callee: v_callee,
                    this: None,
                    args: vec![taint_v],
                    kind: CallKind::Dynamic,
                },
            );
            let sink_fn = emit_val(
                &mut m,
                b_join,
                Op::TryGetGlobal {
                    name: s_sink,
                    default: None,
                },
            );
            let _ = emit_val(
                &mut m,
                b_join,
                Op::Call {
                    callee: sink_fn,
                    this: None,
                    args: vec![forwarded],
                    kind: CallKind::Direct,
                },
            );
            emit_void(&mut m, b_join, Op::Return { value: None });
        } else {
            let v_known = emit_val(
                &mut m,
                b_entry,
                Op::DefineFunc {
                    body: helper_fn,
                    env: erek_ir::EnvBase::Current,
                    captures: Vec::new(),
                    length: 1,
                },
            );
            let forwarded = emit_val(
                &mut m,
                b_entry,
                Op::Call {
                    callee: v_known,
                    this: None,
                    args: vec![taint_v],
                    kind: CallKind::Direct,
                },
            );
            let sink_fn = emit_val(
                &mut m,
                b_entry,
                Op::TryGetGlobal {
                    name: s_sink,
                    default: None,
                },
            );
            let _ = emit_val(
                &mut m,
                b_entry,
                Op::Call {
                    callee: sink_fn,
                    this: None,
                    args: vec![forwarded],
                    kind: CallKind::Direct,
                },
            );
            emit_void(&mut m, b_entry, Op::Return { value: None });
        }
        m
    };

    let m_complete = build_module(false);
    let m_incomplete = build_module(true);

    let mk_cfg = |alias_rung: u8| TaintConfig {
        sources: vec![SourceSpec::GlobalLoad {
            name: "HOST_SRC".to_owned(),
        }],
        sinks: vec![SinkSpec::Call {
            name: "sink".to_owned(),
        }],
        alias_rung,
        lifecycle_harness: false,
        ..TaintConfig::default()
    };

    // 1. Rung 2 always exposes `ClosedDispatchStatus::Converged` from whole-module PTA.
    for m in [&m_complete, &m_incomplete] {
        let out = try_run_taint(m, &mk_cfg(2)).expect("uncancelled Rung-2 run");
        assert_eq!(out.completion, Completion::Complete);
        assert_eq!(out.value.alias_rung_used, 2);
        assert_eq!(
            out.value.closed_dispatch_status,
            ClosedDispatchStatus::Converged
        );
        assert_eq!(out.value.hits.len(), 1);
    }

    // 2. Without incomplete internal dynamic calls, Rung 0 and Rung 1 skip building
    //    `ClosedDispatchIndex` (`ClosedDispatchStatus::NotBuilt`).
    for rung in [0u8, 1] {
        let out = try_run_taint(&m_complete, &mk_cfg(rung)).expect("uncancelled complete-call run");
        assert_eq!(out.completion, Completion::Complete);
        assert_eq!(out.value.alias_rung_used, rung);
        assert_eq!(
            out.value.closed_dispatch_status,
            ClosedDispatchStatus::NotBuilt
        );
        assert_eq!(out.value.hits.len(), 1);
    }

    // 3. With an incomplete internal dynamic call, Rung 0 and Rung 1 eagerly build
    //    `ClosedDispatchIndex` (`ClosedDispatchStatus::Converged`), and cancelling at
    //    the closed-dispatch construction stage aborts `try_run_taint` with `Cancelled`.
    #[derive(Debug)]
    struct ClosedDispatchPhaseCancelModel {
        token: CancelToken,
    }
    impl AnalysisPlatform for ClosedDispatchPhaseCancelModel {}
    impl TaintPlatformModel for ClosedDispatchPhaseCancelModel {
        fn populate_reactive_view_edges(
            &self,
            _ctx: &ReactiveTaintViewCtx<'_, '_>,
            _index: &mut ReactiveTaintIndex,
            _gap_edges: &mut std::collections::BTreeMap<InstId, Vec<FuncId>>,
        ) {
            // Fires immediately prior to `TaintProblem::try_ensure_closed_dispatch(cancel)`
            // so `ClosedDispatchIndex::try_build_with_reactive` aborts on `self.token`.
            self.token.cancel();
        }
    }

    for rung in [0u8, 1] {
        let out =
            try_run_taint(&m_incomplete, &mk_cfg(rung)).expect("uncancelled incomplete-call run");
        assert_eq!(out.completion, Completion::Complete);
        assert_eq!(out.value.alias_rung_used, rung);
        assert_eq!(
            out.value.closed_dispatch_status,
            ClosedDispatchStatus::Converged
        );
        assert_eq!(out.value.hits.len(), 1);

        let token = CancelToken::new();
        let mut cancel_cfg = mk_cfg(rung);
        cancel_cfg.platform_model = Some(Arc::new(ClosedDispatchPhaseCancelModel {
            token: token.clone(),
        }));
        cancel_cfg.cancel = Some(token);
        assert_eq!(
            try_run_taint(&m_incomplete, &cancel_cfg).unwrap_err(),
            ExecutionError::Cancelled
        );
    }

    // 4. Direct `TaintProblem::try_ensure_closed_dispatch` cancellation check on Rung 0 / Rung 1.
    let prepared = PreparedModule::borrowed(&m_incomplete, &mk_cfg(0));
    let prop_stores = build_driver_prop_stores(
        prepared.module(),
        prepared.links(),
        prepared.static_lex_env(),
    );
    let base_cg = CallGraph::build_with_reactive(
        prepared.module(),
        prepared.links(),
        prepared.reactive_model(),
    );
    let cfg_r0 = mk_cfg(0);
    let registry = build_driver_registry(&cfg_r0);
    let oracle = Box::new(Oracle::Rung0(Rung0AliasOracle::with_links_and_graph(
        prepared.module(),
        prepared.links(),
        &base_cg,
        None,
    )));
    let problem = TaintProblem::try_new_boxed_with_indexed_reactive_and_lex_env(
        prepared.module(),
        Cow::Borrowed(prepared.links()),
        prop_stores,
        &base_cg,
        oracle,
        &registry,
        &cfg_r0,
        None,
        Some(Arc::clone(prepared.reactive_model())),
        Some(Arc::clone(prepared.static_lex_env())),
        None,
    )
    .expect("uncancelled problem");
    assert_eq!(
        problem.closed_dispatch_status(),
        ClosedDispatchStatus::Converged
    );
    problem.clear_closed_dispatch_for_test();
    assert_eq!(
        problem.closed_dispatch_status(),
        ClosedDispatchStatus::NotBuilt
    );
    let cancelled = CancelToken::new();
    cancelled.cancel();
    assert_eq!(
        problem.try_ensure_closed_dispatch(Some(&cancelled)),
        Err(ExecutionError::Cancelled)
    );
    assert_eq!(
        problem.closed_dispatch_status(),
        ClosedDispatchStatus::NotBuilt
    );
    problem
        .try_ensure_closed_dispatch(None)
        .expect("uncancelled rebuild");
    assert_eq!(
        problem.closed_dispatch_status(),
        ClosedDispatchStatus::Converged
    );
}
