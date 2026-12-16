//! Unit & integration tests for `OhosNameRules`, `OhosPlatformModel`, `ohos_preset`,
//! `apply_ohos_preset` idempotency, and decoy user-function harness safety.

use erek_analysis::callgraph::{ChannelDomain, ChannelRegistry};
use erek_analysis::dataflow::StaticLexEnvIndex;
use erek_analysis::module_link::ModuleLinkTable;
use erek_ir::function::{Block, FunctionData, Inst, Value};
use erek_ir::module::{
    ClassData, ClassRole, EsModule, FuncRole, FunctionKind, ImportDecl, Modifiers, ModuleRecord,
    ModuleRecordKind, ModuleRequest,
};
use erek_ir::op::{DefineClassData, ModuleVarKind};
use erek_ir::ty::Ty;
use erek_ir::{BlockId, CallKind, ClassId, Const, FuncId, InstId, Module, Op, ValueDef, ValueId};
use erek_model_ohos::taint::{
    kit_canonical_alias, normalize_sdk_specifier, sdk_factory_return_type,
};
use erek_model_ohos::{
    OHOS_PRESET_VERSION, OHOS_SPECIFIER_POLICY, OhosBridgeHostNameRules, OhosChannelDomains,
    OhosChannels, OhosNameRules, OhosPlatformModel, OhosSymbols, apply_ohos_preset,
    attach_ohos_model, ohos_bridge_host_platform_model, ohos_platform_model, ohos_preset,
    ohos_sinks, ohos_sources, ohos_summaries,
};
use erek_taint::driver::{SinkSpec, SourceSpec, TaintConfig, run_taint};
use erek_taint::names::{
    ClassPropStores, callee_name_candidates_indexed_with_rules, normalize_specifier_with_rules,
    quick_callee_leaf_sym_with_rules,
};
use erek_taint::platform::{PlatformNameRules, TaintPlatformModel};
use erek_taint::summary::SummaryRegistry;

fn add_fn(
    m: &mut Module,
    cid: ClassId,
    name: &str,
    kind: FunctionKind,
    total_params: usize,
) -> (FuncId, BlockId, Vec<ValueId>) {
    let raw = name;
    let sym = m.sym.intern(name);
    let fid = FuncId::new(m.functions.len() as u32);
    let mut fd = FunctionData::new(cid, sym, kind);
    fd.modifiers = Modifiers::PUBLIC.union(Modifiers::STATIC);
    if raw == "func_main_0" {
        fd.role = FuncRole::ModuleInit;
    }
    let bid = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    fd.blocks.push(bid);
    let mut params = Vec::with_capacity(total_params);
    for i in 0..total_params {
        let vid = ValueId::new(m.values.len() as u32);
        m.values.push(Value {
            def: ValueDef::Param(i as u16),
            ty: Ty::Any,
        });
        fd.params.push(vid);
        params.push(vid);
    }
    m.functions.push(fd);
    m.classes[cid.index()].methods.push(fid);
    (fid, bid, params)
}

fn emit_val(m: &mut Module, b: BlockId, op: Op) -> ValueId {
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
        ty: Ty::Any,
    });
    m.blocks[b.index()].insts.push(iid);
    vid
}

fn emit_void(m: &mut Module, b: BlockId, op: Op) -> InstId {
    let iid = InstId::new(m.insts.len() as u32);
    m.insts.push(Inst {
        op,
        result: None,
        block: b,
        loc: None,
    });
    m.blocks[b.index()].insts.push(iid);
    iid
}

#[test]
fn ohos_preset_and_apply_ohos_preset_are_idempotent_and_wire_platform_model() {
    assert_eq!(OHOS_PRESET_VERSION, "2.0.0");
    let p = ohos_preset();
    assert!(p.lifecycle_harness);
    assert!(p.platform_model.is_some());
    assert_eq!(p.sources.len(), ohos_sources().len());
    assert_eq!(p.sinks.len(), ohos_sinks().len());
    assert!(
        p.extra_summaries.is_empty(),
        "ohos_preset must serve framework summaries zero-alloc via lookup_framework_summary"
    );

    // Applying `apply_ohos_preset` twice must NOT duplicate sources, sinks, or summaries.
    let mut cfg = ohos_preset();
    let n_src = cfg.sources.len();
    let n_snk = cfg.sinks.len();
    apply_ohos_preset(&mut cfg);
    assert_eq!(cfg.sources.len(), n_src);
    assert_eq!(cfg.sinks.len(), n_snk);
    assert!(cfg.extra_summaries.is_empty());

    let model = ohos_platform_model();
    assert!(model.framework_summaries().is_empty());
    let all_sums = ohos_summaries();
    assert!(all_sums.len() >= 1_900);
    for rule in &all_sums {
        let name = rule.name.as_ref();
        let arity = rule.arity;
        let sum = &rule.summary;
        assert!(
            model.has_any_framework_summary(name),
            "missing has_any_framework_summary for {name}"
        );
        let probe_argc = arity.to_option().unwrap_or(99);
        let resolved = model
            .lookup_framework_summary(name, probe_argc)
            .unwrap_or_else(|| panic!("missing lookup_framework_summary({name}, {probe_argc})"));
        assert_eq!(
            resolved, sum,
            "catalog mismatch for ({name}, {arity:?}) at probe_argc={probe_argc}"
        );
        if sum.callback.is_some() {
            assert!(
                model.has_framework_callback_leaf(name),
                "missing callback full-name leaf {name}"
            );
            let tail = name.rsplit('.').next().unwrap_or(name);
            assert!(
                model.has_framework_callback_leaf(tail),
                "missing callback trailing leaf {tail} for {name}"
            );
        }
    }

    // JSON stringify summaries carry both `json_stringify_like` and `returns_primitive`.
    let reg = SummaryRegistry::with_builtins_and_platform(Some(ohos_platform_model()));
    for json_name in ["@ohos.util.json.stringify", "@kit.ArkTS.JSON.stringify"] {
        let s = reg
            .peek(json_name, 1)
            .unwrap_or_else(|| panic!("missing {json_name} in platform SummaryRegistry"));
        assert!(s.json_stringify_like && s.returns_primitive && s.exclusive);
    }
    assert!(
        ohos_platform_model()
            .name_rules()
            .is_sdk_receiver_candidate("UIAbilityContext")
    );
    assert!(
        !ohos_platform_model()
            .name_rules()
            .is_sdk_receiver_candidate("RNOHTurboModuleContext")
    );
    assert!(
        ohos_bridge_host_platform_model()
            .name_rules()
            .is_sdk_receiver_candidate("RNOHTurboModuleContext")
    );
    assert!(
        ohos_platform_model()
            .name_rules()
            .is_sdk_receiver_candidate("@ohos.app.ability.UIAbilityContext")
    );
    let sinks = ohos_sinks();
    let sink_names: Vec<&str> = sinks
        .iter()
        .map(|SinkSpec::Call { name }| name.as_str())
        .collect();
    for expected_fs_sink in [
        "@ohos.file.fs.open",
        "@ohos.file.fs.openSync",
        "@ohos.file.fs.write",
        "@ohos.file.fs.writeSync",
    ] {
        assert!(
            sink_names.contains(&expected_fs_sink),
            "missing {expected_fs_sink} in ohos_sinks()"
        );
    }
}

#[test]
fn ohos_name_rules_normalize_kits_factories_context_and_telemetry() {
    let rules = OhosNameRules;
    assert_eq!(
        normalize_sdk_specifier("@kit:NetworkKit"),
        "@kit.NetworkKit"
    );
    assert_eq!(
        normalize_specifier_with_rules("@hms:net.http", Some(&rules)),
        "@hms.net.http"
    );
    assert_eq!(
        kit_canonical_alias("@kit.NetworkKit", "http"),
        Some("@ohos.net.http")
    );
    assert_eq!(
        sdk_factory_return_type("@ohos.net.http.createHttp"),
        Some("@ohos.net.http.HttpRequest")
    );
    assert!(rules.is_non_escaping_call("@ohos.hilog.info", 3, false));
    assert!(rules.is_non_escaping_call("@ohos.hiSysEvent.write", 2, false));
    assert!(rules.is_non_escaping_call("If.branchId", 1, true));
    assert!(!rules.is_non_escaping_call("If.branchId", 1, false));
    assert_eq!(
        rules.intrinsic_method_prefix("observeComponentCreation2"),
        Some("ViewPU")
    );
    assert!(!rules.jsbridge_registrars().is_empty());
    assert_eq!(
        rules.global_source_wildcard_depth(OhosSymbols::WANT_GLOBAL),
        2
    );
    assert!(rules.is_unshadowable_sdk_global("AppStorage"));
    assert!(rules.is_unshadowable_sdk_global("LocalStorage"));
    assert!(rules.is_unshadowable_sdk_global("Environment"));
    assert!(rules.is_unshadowable_sdk_global("PersistentStorage"));
    assert!(rules.is_unshadowable_sdk_global("console"));
    assert!(!rules.is_unshadowable_sdk_global("hilog"));
    for has_name in ["has", "Has", "hasProp", "HasProp"] {
        assert!(rules.is_channel_has_method_name(has_name));
    }
    assert!(!rules.is_channel_has_method_name("get"));

    // Build an ESM record importing `{ http } from "@kit.NetworkKit"` and calling
    // `http.createHttp().request(...)` + `this.context.startAbility(...)`.
    let mut m = Module::new();
    let d_rec = m.sym.intern("L@bundle:com.app/entry/ets/Page;");
    let n_rec = m.sym.intern("@bundle:com.app/entry/ets/Page");
    let cid = ClassId::new(0);
    let mut c0 = ClassData::new(d_rec, n_rec);
    c0.role = ClassRole::ModuleRecord;
    m.classes.push(c0);

    let s_kit_net = m.sym.intern("@kit.NetworkKit");
    let s_http = m.sym.intern("http");
    m.add_module_record(ModuleRecord {
        name: n_rec,
        owner_class: Some(cid),
        entry_func: None,
        kind: ModuleRecordKind::Esm(EsModule {
            imports: vec![ImportDecl::Regular {
                local_name: s_http,
                import_name: s_http,
                module_request: s_kit_net,
            }],
            exports: Vec::new(),
            module_requests: vec![ModuleRequest {
                specifier: s_kit_net,
                lazy: false,
            }],
        }),
    });

    let (f_m, b_m, p_m) = add_fn(&mut m, cid, "doFetch", FunctionKind::Function, 3);
    let v_http = emit_val(
        &mut m,
        b_m,
        Op::LoadModuleVar {
            index: 0,
            kind: ModuleVarKind::External,
        },
    );
    let s_create_http = m.sym.intern("createHttp");
    let v_create = emit_val(
        &mut m,
        b_m,
        Op::LoadProp {
            object: v_http,
            name: s_create_http,
        },
    );
    let v_req_obj = emit_val(
        &mut m,
        b_m,
        Op::Call {
            callee: v_create,
            this: Some(v_http),
            args: Vec::new(),
            kind: CallKind::Direct,
        },
    );
    let s_request = m.sym.intern("request");
    let v_request = emit_val(
        &mut m,
        b_m,
        Op::LoadProp {
            object: v_req_obj,
            name: s_request,
        },
    );

    let s_context = m.sym.intern("context");
    let v_ctx = emit_val(
        &mut m,
        b_m,
        Op::LoadProp {
            object: p_m[2],
            name: s_context,
        },
    );
    let s_start_ability = m.sym.intern("startAbility");
    let v_start = emit_val(
        &mut m,
        b_m,
        Op::LoadProp {
            object: v_ctx,
            name: s_start_ability,
        },
    );
    emit_void(&mut m, b_m, Op::Return { value: None });

    let links = ModuleLinkTable::build_with_policy(&m, None, OHOS_SPECIFIER_POLICY);
    let ps = ClassPropStores::build(&m);
    assert_eq!(
        quick_callee_leaf_sym_with_rules(&m, &links, &ps, Some(&rules), f_m, v_ctx),
        None
    );
    let req_cands = callee_name_candidates_indexed_with_rules(
        &m,
        &links,
        Some(&ps),
        Some(&rules),
        f_m,
        v_request,
    );
    assert!(
        req_cands
            .iter()
            .any(|c| c == "@ohos.net.http.HttpRequest.request"),
        "req_cands: {req_cands:?}"
    );
    let ctx_cands = callee_name_candidates_indexed_with_rules(
        &m,
        &links,
        Some(&ps),
        Some(&rules),
        f_m,
        v_start,
    );
    assert!(
        ctx_cands
            .iter()
            .any(|c| c == "UIAbilityContext.startAbility"),
        "ctx_cands: {ctx_cands:?}"
    );

    // Standalone `OhosNameRules` stays 100% pure OHOS (`P0-1`): `ctx`, `uiAbilityContext`,
    // `abilityContext`, `rnInstance`, and `RNOHTurboModuleContext` are NOT aliased here.
    assert_eq!(
        rules.this_prop_receiver_alias("context"),
        Some("UIAbilityContext")
    );
    assert_eq!(rules.this_prop_receiver_alias("ctx"), None);
    assert_eq!(rules.this_prop_receiver_alias("uiAbilityContext"), None);
    assert_eq!(rules.this_prop_receiver_alias("abilityContext"), None);
    assert_eq!(
        rules.canonical_import_alias("RNOHTurboModuleContext", "uiAbilityContext"),
        None
    );
    assert!(!rules.is_sdk_receiver_candidate("RNOHTurboModuleContext"));
    for leaf in ["ctx", "uiAbilityContext", "abilityContext", "rnInstance"] {
        assert!(!rules.may_alias_class_prop_leaf(leaf));
    }
    for leaf in ["context", "fileIo", "identifier", "dataPreferences"] {
        assert!(rules.may_alias_class_prop_leaf(leaf));
    }

    // `OhosBridgeHostNameRules` adds RNOH `TurboModule` host context receiver aliases while
    // forwarding `startAbility*` / `connectServiceExtensionAbility` on `RNOHTurboModuleContext`.
    let bridge_rules = OhosBridgeHostNameRules;
    assert_eq!(
        bridge_rules.this_prop_receiver_alias("ctx"),
        Some("RNOHTurboModuleContext")
    );
    assert_eq!(
        bridge_rules.this_prop_receiver_alias("uiAbilityContext"),
        Some("@ohos.app.ability.UIAbilityContext")
    );
    assert_eq!(
        bridge_rules.this_prop_receiver_alias("abilityContext"),
        Some("@ohos.app.ability.UIAbilityContext")
    );
    assert_eq!(
        bridge_rules.this_prop_receiver_alias("context"),
        Some("UIAbilityContext")
    );
    assert_eq!(
        bridge_rules.canonical_import_alias("RNOHTurboModuleContext", "uiAbilityContext"),
        Some("@ohos.app.ability.UIAbilityContext")
    );
    assert_eq!(
        bridge_rules.canonical_import_alias("RNOHTurboModuleContext", "abilityContext"),
        Some("@ohos.app.ability.UIAbilityContext")
    );
    assert_eq!(
        bridge_rules.canonical_import_alias("RNOHTurboModuleContext", "startAbility"),
        Some("UIAbilityContext.startAbility")
    );
    assert_eq!(
        bridge_rules.canonical_import_alias("RNOHTurboModuleContext", "startAbilityForResult"),
        Some("UIAbilityContext.startAbilityForResult")
    );
    assert_eq!(
        bridge_rules
            .canonical_import_alias("RNOHTurboModuleContext", "connectServiceExtensionAbility"),
        Some("UIAbilityContext.connectServiceExtensionAbility")
    );
    assert_eq!(
        bridge_rules.canonical_import_alias("@ohos.app.ability.UIAbilityContext", "startAbility"),
        Some("UIAbilityContext.startAbility")
    );
    assert!(bridge_rules.is_sdk_receiver_candidate("RNOHTurboModuleContext"));
    for leaf in [
        "ctx",
        "uiAbilityContext",
        "abilityContext",
        "rnInstance",
        "context",
    ] {
        assert!(bridge_rules.may_alias_class_prop_leaf(leaf));
    }

    let bridge_surface =
        ohos_platform_model().extract_bridge_surface_in_range(&m, &links, 0..m.functions.len());
    assert!(bridge_surface.is_empty());
}

#[test]
fn decoy_user_func_named_ohos_harness_is_never_suppressed_or_scrubbed() {
    let build_module = |with_real_ability: bool| -> (Module, FuncId) {
        let mut m = Module::new();
        let d_glob = m.sym.intern("L_GLOBAL;");
        let n_glob = m.sym.intern("_GLOBAL");
        let cid = ClassId::new(0);
        m.classes.push(ClassData::new(d_glob, n_glob));

        let (decoy_fn, b_decoy, _) = add_fn(
            &mut m,
            cid,
            OhosSymbols::HARNESS_FUNC,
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
            let s_uiab = m.sym.intern("UIAbility");
            let uiab = emit_val(
                &mut m,
                b_main,
                Op::TryGetGlobal {
                    name: s_uiab,
                    default: None,
                },
            );
            let s_oc = m.sym.intern("onCreate");
            let c_oc_name = m.consts.push(Const::String(s_oc));
            let c_oc_ref = m.consts.push(Const::method_ref(on_create));
            let c_aff = m.consts.push(Const::Int32(2));
            let c_cnt = m.consts.push(Const::Int32(1));
            let members = m.consts.push_array(vec![c_oc_name, c_oc_ref, c_aff, c_cnt]);
            let _ = emit_val(
                &mut m,
                b_main,
                Op::DefineClass(Box::new(DefineClassData {
                    ctor,
                    heritage: Some(uiab),
                    members,
                    member_attrs: Vec::new(),
                    count: 1,
                })),
            );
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

    for with_real_ability in [false, true] {
        let (m, decoy_fn) = build_module(with_real_ability);
        let mut cfg = TaintConfig {
            sources: vec![
                SourceSpec::GlobalLoad {
                    name: "USER_SECRET".to_owned(),
                },
                SourceSpec::GlobalLoad {
                    name: OhosSymbols::WANT_GLOBAL.to_owned(),
                },
            ],
            sinks: vec![SinkSpec::Call {
                name: "sink".to_owned(),
            }],
            lifecycle_harness: true,
            ..TaintConfig::default()
        };
        attach_ohos_model(&mut cfg);
        let rep = run_taint(&m, &cfg);
        assert!(
            rep.hits.iter().any(|h| h.seed.0 == decoy_fn),
            "decoy __erek_ohos_harness__ sink hit must never be suppressed (with_real_ability={with_real_ability}): {:?}",
            rep.hits
        );
        if with_real_ability {
            assert!(
                rep.hits.iter().any(|h| h.seed.0 != decoy_fn),
                "expected real Ability want hits alongside decoy hit: {:?}",
                rep.hits
            );
            assert_eq!(rep.hits.len(), 4);
        } else {
            assert_eq!(rep.hits.len(), 1);
        }
    }
}

#[test]
fn context_animate_to_summary_path_spawns_on_finish_prop_callback() {
    use erek_ir::{EnvBase, LexEnvKind};

    let mut m = Module::new();
    let d_rec = m.sym.intern("L_GLOBAL;");
    let n_rec = m.sym.intern("_GLOBAL");
    let cid = ClassId::new(0);
    let mut c0 = ClassData::new(d_rec, n_rec);
    c0.role = ClassRole::Global;
    m.classes.push(c0);

    let s_secret = m.sym.intern("ANIM_SECRET");
    let s_sink = m.sym.intern("sink");
    let s_context = m.sym.intern("Context");
    let s_anim = m.sym.intern("animateTo");
    let s_anim_imm = m.sym.intern("animateToImmediately");
    let s_on_finish = m.sym.intern("onFinish");
    let empty_shape = m.consts.push_array(Vec::new());

    // Store `.animateTo` and `.animateToImmediately` on a formal parameter of a
    // helper function so `view.rs` sets `shadowed_animate_to = true` /
    // `shadowed_animate_to_imm = true` and delegates `Context.animateTo*` to the
    // summary path (`OhosPlatformModel::lookup_framework_summary`).
    let (_shadow_fn, b_shadow, p_shadow) = add_fn(
        &mut m,
        cid,
        "shadow_animate_props",
        FunctionKind::Function,
        4,
    );
    let c_zero = m.consts.push(Const::Int32(0));
    let v_zero = emit_val(&mut m, b_shadow, Op::LoadConst(c_zero));
    emit_void(
        &mut m,
        b_shadow,
        Op::StoreProp {
            object: p_shadow[3],
            name: s_anim,
            value: v_zero,
        },
    );
    emit_void(
        &mut m,
        b_shadow,
        Op::StoreProp {
            object: p_shadow[3],
            name: s_anim_imm,
            value: v_zero,
        },
    );
    emit_void(&mut m, b_shadow, Op::Return { value: None });

    let (noop_cb, b_noop, _) = add_fn(&mut m, cid, "noop_anim_cb", FunctionKind::Arrow, 3);
    emit_void(&mut m, b_noop, Op::Return { value: None });

    let make_finish_cb = |m: &mut Module, name: &str| -> (FuncId, InstId) {
        let (cb_fn, b_cb, _) = add_fn(m, cid, name, FunctionKind::Arrow, 3);
        let tainted = emit_val(
            m,
            b_cb,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                kind: LexEnvKind::Plain,
            },
        );
        let sink_fn = emit_val(
            m,
            b_cb,
            Op::TryGetGlobal {
                name: s_sink,
                default: None,
            },
        );
        let sink_iid = InstId::new(m.insts.len() as u32);
        let _ = emit_val(
            m,
            b_cb,
            Op::Call {
                callee: sink_fn,
                this: None,
                args: vec![tainted],
                kind: CallKind::Direct,
            },
        );
        emit_void(m, b_cb, Op::Return { value: None });
        (cb_fn, sink_iid)
    };

    let (finish_cb_1, sink_iid_1) = make_finish_cb(&mut m, "on_finish_1");
    let (finish_cb_2, sink_iid_2) = make_finish_cb(&mut m, "on_finish_2");

    let (_main_fn, b_main, _) = add_fn(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    let _ = emit_val(
        &mut m,
        b_main,
        Op::NewLexEnv {
            parent: EnvBase::Current,
            num_vars: 1,
            kind: LexEnvKind::Plain,
        },
    );
    let secret = emit_val(
        &mut m,
        b_main,
        Op::TryGetGlobal {
            name: s_secret,
            default: None,
        },
    );
    emit_void(
        &mut m,
        b_main,
        Op::PutLexVar {
            env: EnvBase::Current,
            level: 0,
            slot: 0,
            value: secret,
            kind: LexEnvKind::Plain,
        },
    );

    let ctx_obj = emit_val(
        &mut m,
        b_main,
        Op::TryGetGlobal {
            name: s_context,
            default: None,
        },
    );
    let v_noop = emit_val(
        &mut m,
        b_main,
        Op::DefineFunc {
            env: EnvBase::Current,
            body: noop_cb,
            captures: Vec::new(),
            length: 0,
        },
    );

    for (method_sym, finish_fn) in [(s_anim, finish_cb_1), (s_anim_imm, finish_cb_2)] {
        let param_obj = emit_val(&mut m, b_main, Op::AllocObject { shape: empty_shape });
        let v_finish = emit_val(
            &mut m,
            b_main,
            Op::DefineFunc {
                env: EnvBase::Current,
                body: finish_fn,
                captures: Vec::new(),
                length: 0,
            },
        );
        emit_void(
            &mut m,
            b_main,
            Op::StoreProp {
                object: param_obj,
                name: s_on_finish,
                value: v_finish,
            },
        );
        let anim_fn = emit_val(
            &mut m,
            b_main,
            Op::LoadProp {
                object: ctx_obj,
                name: method_sym,
            },
        );
        let _ = emit_val(
            &mut m,
            b_main,
            Op::Call {
                callee: anim_fn,
                this: Some(ctx_obj),
                args: vec![param_obj, v_noop],
                kind: CallKind::Dynamic,
            },
        );
    }
    emit_void(&mut m, b_main, Op::Return { value: None });

    // 1) `attach_ohos_model` (`OhosPlatformModel::lookup_framework_summary`)
    let mut cfg_model = TaintConfig {
        sources: vec![SourceSpec::GlobalLoad {
            name: "ANIM_SECRET".to_owned(),
        }],
        sinks: vec![SinkSpec::Call {
            name: "sink".to_owned(),
        }],
        ..TaintConfig::default()
    };
    attach_ohos_model(&mut cfg_model);
    let rep_model = run_taint(&m, &cfg_model);
    let hits_model: Vec<InstId> = rep_model.hits.iter().map(|h| h.call).collect();
    assert!(
        hits_model.contains(&sink_iid_1) && hits_model.contains(&sink_iid_2),
        "expected both Context.animateTo and Context.animateToImmediately onFinish sink hits via lookup_framework_summary, got {hits_model:?}"
    );

    // 2) `ohos_preset` (`OhosPlatformModel::lookup_framework_summary` + preset sources/sinks)
    let mut cfg_preset = ohos_preset();
    cfg_preset.sources.push(SourceSpec::GlobalLoad {
        name: "ANIM_SECRET".to_owned(),
    });
    cfg_preset.sinks.push(SinkSpec::Call {
        name: "sink".to_owned(),
    });
    let rep_preset = run_taint(&m, &cfg_preset);
    let hits_preset: Vec<InstId> = rep_preset.hits.iter().map(|h| h.call).collect();
    assert!(
        hits_preset.contains(&sink_iid_1) && hits_preset.contains(&sink_iid_2),
        "expected both Context.animateTo and Context.animateToImmediately onFinish sink hits via ohos_preset, got {hits_preset:?}"
    );
}

#[test]
fn pure_arkts_this_ctx_get_context_start_ability_hits_sink_under_both_ohos_and_bridge_host_models()
{
    // Models:
    //   class NavHelper {
    //     private ctx = getContext(this);
    //     open(want) { this.ctx.startAbility(want); }
    //   }
    //   func_main_0() {
    //     const nav = new NavHelper();
    //     nav.open(TAINTED_WANT);
    //   }
    let mut m = Module::new();
    let d_glob = m.sym.intern("L_GLOBAL;");
    let n_glob = m.sym.intern("_GLOBAL");
    let cid = ClassId::new(0);
    m.classes.push(ClassData::new(d_glob, n_glob));

    let (ctor, b_ctor, p_ctor) = add_fn(&mut m, cid, "NavHelper", FunctionKind::Constructor, 3);
    let s_get_context = m.sym.intern("getContext");
    let fn_get_ctx = emit_val(
        &mut m,
        b_ctor,
        Op::TryGetGlobal {
            name: s_get_context,
            default: None,
        },
    );
    let ctx_obj = emit_val(
        &mut m,
        b_ctor,
        Op::Call {
            callee: fn_get_ctx,
            this: None,
            args: vec![p_ctor[2]],
            kind: CallKind::Direct,
        },
    );
    let s_ctx = m.sym.intern("ctx");
    emit_void(
        &mut m,
        b_ctor,
        Op::StoreProp {
            object: p_ctor[2],
            name: s_ctx,
            value: ctx_obj,
        },
    );
    emit_void(&mut m, b_ctor, Op::Return { value: None });

    let (open_fn, b_open, p_open) = add_fn(&mut m, cid, "open", FunctionKind::Function, 4);
    let loaded_ctx = emit_val(
        &mut m,
        b_open,
        Op::LoadProp {
            object: p_open[2],
            name: s_ctx,
        },
    );
    let s_start_ability = m.sym.intern("startAbility");
    let fn_start = emit_val(
        &mut m,
        b_open,
        Op::LoadProp {
            object: loaded_ctx,
            name: s_start_ability,
        },
    );
    let call_val = emit_val(
        &mut m,
        b_open,
        Op::Call {
            callee: fn_start,
            this: Some(loaded_ctx),
            args: vec![p_open[3]],
            kind: CallKind::Direct,
        },
    );
    let ValueDef::Inst(start_call_iid) = m.value(call_val).expect("call val").def else {
        panic!("expected Call InstId");
    };
    emit_void(&mut m, b_open, Op::Return { value: None });

    let (_, b_main, _) = add_fn(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    let s_open = m.sym.intern("open");
    let c_open_s = m.consts.push(Const::String(s_open));
    let c_open_m = m.consts.push(Const::method_ref(open_fn));
    let c_aff = m.consts.push(Const::Int32(1));
    let c_count = m.consts.push(Const::Int32(1));
    let members = m
        .consts
        .push_array(vec![c_open_s, c_open_m, c_aff, c_count]);
    let cls_val = emit_val(
        &mut m,
        b_main,
        Op::DefineClass(Box::new(DefineClassData {
            ctor,
            heritage: None,
            members,
            member_attrs: Vec::new(),
            count: 1,
        })),
    );
    let inst_val = emit_val(
        &mut m,
        b_main,
        Op::Call {
            callee: cls_val,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
    );
    let s_tainted = m.sym.intern("TAINTED_WANT");
    let tainted_want = emit_val(
        &mut m,
        b_main,
        Op::TryGetGlobal {
            name: s_tainted,
            default: None,
        },
    );
    let fn_open_m = emit_val(
        &mut m,
        b_main,
        Op::LoadProp {
            object: inst_val,
            name: s_open,
        },
    );
    let _ = emit_val(
        &mut m,
        b_main,
        Op::Call {
            callee: fn_open_m,
            this: Some(inst_val),
            args: vec![tainted_want],
            kind: CallKind::Direct,
        },
    );
    emit_void(&mut m, b_main, Op::Return { value: None });

    for (label, model) in [
        ("standalone ohos_platform_model", ohos_platform_model()),
        (
            "hybrid ohos_bridge_host_platform_model",
            ohos_bridge_host_platform_model(),
        ),
    ] {
        let mut cfg = ohos_preset();
        cfg.platform_model = Some(model);
        cfg.sources.push(SourceSpec::GlobalLoad {
            name: "TAINTED_WANT".to_owned(),
        });
        let rep = run_taint(&m, &cfg);
        assert!(
            rep.hits
                .iter()
                .any(|h| { h.call == start_call_iid && h.sink == "UIAbilityContext.startAbility" }),
            "[{label}] expected UIAbilityContext.startAbility sink hit on this.ctx.startAbility(want), got {:?}",
            rep.hits
        );
    }
}

#[test]
fn bind_channels_shifts_app_and_local_storage_domains_and_reuses_lex_env() {
    let mut reg = ChannelRegistry::new();
    assert_eq!(reg.register("guest.events"), Some(ChannelDomain::DOMAIN_0));
    assert_eq!(reg.register("guest.async"), Some(ChannelDomain::DOMAIN_1));

    let rebound = ohos_platform_model()
        .bind_channels(&mut reg)
        .expect("allocate shifted OHOS channel domains");
    let d_app = reg
        .lookup(OhosChannels::APP_STORAGE)
        .expect("app_storage registered");
    let d_local = reg
        .lookup(OhosChannels::LOCAL_STORAGE)
        .expect("local_storage registered");
    assert_eq!(d_app, ChannelDomain::new(2).expect("domain 2"));
    assert_eq!(d_local, ChannelDomain::new(3).expect("domain 3"));

    // Verify `OhosPlatformModel::bridge_host()` preserves `is_bridge_host` across `bind_channels`.
    let mut reg_bh = ChannelRegistry::new();
    let _ = reg_bh.register("slot0");
    let bh_model = OhosPlatformModel::bridge_host();
    assert!(bh_model.is_bridge_host());
    let bh_rebound = bh_model
        .bind_channels(&mut reg_bh)
        .expect("rebind bridge_host model");
    assert_eq!(
        bh_rebound.name_rules().this_prop_receiver_alias("ctx"),
        Some("RNOHTurboModuleContext")
    );
    assert_eq!(
        OhosChannelDomains::default(),
        OhosChannelDomains {
            app_storage: ChannelDomain::DOMAIN_0,
            local_storage: ChannelDomain::DOMAIN_1,
        }
    );

    // Build a module exercising BOTH `AppStorage` (`DOMAIN_2`) and `LocalStorage` (`DOMAIN_3`)
    // under the rebound model:
    //   func_main_0():
    //     AppStorage.setOrCreate("tok", SECRET_APP);
    //     sinkApp(AppStorage.get("tok"));
    //     const ls = new LocalStorage();
    //     ls.setOrCreate("pin", SECRET_LS);
    //     sinkLs(ls.get("pin"));
    let mut m = Module::new();
    let d_glob = m.sym.intern("L_GLOBAL;");
    let n_glob = m.sym.intern("_GLOBAL");
    let cid = ClassId::new(0);
    m.classes.push(ClassData::new(d_glob, n_glob));

    let (_, b0, _) = add_fn(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    let s_app = m.sym.intern("AppStorage");
    let s_ls = m.sym.intern("LocalStorage");
    let s_set_or_create = m.sym.intern("setOrCreate");
    let s_get = m.sym.intern("get");
    let s_tok = m.sym.intern("tok");
    let s_pin = m.sym.intern("pin");
    let s_sec_app = m.sym.intern("SECRET_APP");
    let s_sec_ls = m.sym.intern("SECRET_LS");
    let s_sink_app = m.sym.intern("sinkApp");
    let s_sink_ls = m.sym.intern("sinkLs");

    let c_tok = m.consts.push(Const::String(s_tok));
    let c_pin = m.consts.push(Const::String(s_pin));
    let v_tok = emit_val(&mut m, b0, Op::LoadConst(c_tok));
    let v_pin = emit_val(&mut m, b0, Op::LoadConst(c_pin));

    let app_obj = emit_val(
        &mut m,
        b0,
        Op::TryGetGlobal {
            name: s_app,
            default: None,
        },
    );
    let sec_app = emit_val(
        &mut m,
        b0,
        Op::TryGetGlobal {
            name: s_sec_app,
            default: None,
        },
    );
    let app_set_fn = emit_val(
        &mut m,
        b0,
        Op::LoadProp {
            object: app_obj,
            name: s_set_or_create,
        },
    );
    let _ = emit_val(
        &mut m,
        b0,
        Op::Call {
            callee: app_set_fn,
            this: Some(app_obj),
            args: vec![v_tok, sec_app],
            kind: CallKind::Direct,
        },
    );
    let app_get_fn = emit_val(
        &mut m,
        b0,
        Op::LoadProp {
            object: app_obj,
            name: s_get,
        },
    );
    let got_app = emit_val(
        &mut m,
        b0,
        Op::Call {
            callee: app_get_fn,
            this: Some(app_obj),
            args: vec![v_tok],
            kind: CallKind::Direct,
        },
    );
    let fn_sink_app = emit_val(
        &mut m,
        b0,
        Op::TryGetGlobal {
            name: s_sink_app,
            default: None,
        },
    );
    let sink_app_v = emit_val(
        &mut m,
        b0,
        Op::Call {
            callee: fn_sink_app,
            this: None,
            args: vec![got_app],
            kind: CallKind::Direct,
        },
    );
    let ValueDef::Inst(sink_app_iid) = m.value(sink_app_v).expect("sink app").def else {
        panic!("expected Inst");
    };

    let ls_ctor = emit_val(
        &mut m,
        b0,
        Op::TryGetGlobal {
            name: s_ls,
            default: None,
        },
    );
    let ls_inst = emit_val(
        &mut m,
        b0,
        Op::Call {
            callee: ls_ctor,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
    );
    let sec_ls = emit_val(
        &mut m,
        b0,
        Op::TryGetGlobal {
            name: s_sec_ls,
            default: None,
        },
    );
    let ls_set_fn = emit_val(
        &mut m,
        b0,
        Op::LoadProp {
            object: ls_inst,
            name: s_set_or_create,
        },
    );
    let _ = emit_val(
        &mut m,
        b0,
        Op::Call {
            callee: ls_set_fn,
            this: Some(ls_inst),
            args: vec![v_pin, sec_ls],
            kind: CallKind::Direct,
        },
    );
    let ls_get_fn = emit_val(
        &mut m,
        b0,
        Op::LoadProp {
            object: ls_inst,
            name: s_get,
        },
    );
    let got_ls = emit_val(
        &mut m,
        b0,
        Op::Call {
            callee: ls_get_fn,
            this: Some(ls_inst),
            args: vec![v_pin],
            kind: CallKind::Direct,
        },
    );
    let fn_sink_ls = emit_val(
        &mut m,
        b0,
        Op::TryGetGlobal {
            name: s_sink_ls,
            default: None,
        },
    );
    let sink_ls_v = emit_val(
        &mut m,
        b0,
        Op::Call {
            callee: fn_sink_ls,
            this: None,
            args: vec![got_ls],
            kind: CallKind::Direct,
        },
    );
    let ValueDef::Inst(sink_ls_iid) = m.value(sink_ls_v).expect("sink ls").def else {
        panic!("expected Inst");
    };
    emit_void(&mut m, b0, Op::Return { value: None });

    // Verify `build_reactive_model_with_lex_env` populates shifted domains `d_app` (2) and `d_local` (3)
    // while leaving `DOMAIN_0` and `DOMAIN_1` untouched!
    let links = ModuleLinkTable::build_with_policy(&m, None, rebound.specifier_policy());
    let lex_env = StaticLexEnvIndex::build(&m, &links);
    let rmodel = rebound.build_reactive_model_with_lex_env(&m, &links, &lex_env);
    assert_eq!(rmodel.channel_write_site_count(ChannelDomain::DOMAIN_0), 0);
    assert_eq!(rmodel.channel_write_site_count(ChannelDomain::DOMAIN_1), 0);
    assert_eq!(rmodel.channel_write_site_count(d_app), 1);
    assert_eq!(rmodel.channel_write_site_count(d_local), 1);
    assert!(
        rmodel
            .channel_registry
            .lookup(OhosChannels::APP_STORAGE)
            .is_some()
    );
    assert!(
        rmodel
            .channel_registry
            .lookup(OhosChannels::LOCAL_STORAGE)
            .is_some()
    );

    let cfg = TaintConfig {
        platform_model: Some(rebound),
        lifecycle_harness: true,
        sources: vec![
            SourceSpec::GlobalLoad {
                name: "SECRET_APP".to_owned(),
            },
            SourceSpec::GlobalLoad {
                name: "SECRET_LS".to_owned(),
            },
        ],
        sinks: vec![
            SinkSpec::Call {
                name: "sinkApp".to_owned(),
            },
            SinkSpec::Call {
                name: "sinkLs".to_owned(),
            },
        ],
        ..TaintConfig::default()
    };
    let rep = run_taint(&m, &cfg);
    let hit_calls: Vec<InstId> = rep.hits.iter().map(|h| h.call).collect();
    assert!(
        hit_calls.contains(&sink_app_iid) && hit_calls.contains(&sink_ls_iid),
        "expected both shifted AppStorage (domain 2) and LocalStorage (domain 3) sink hits, got {:?}",
        rep.hits
    );
}
