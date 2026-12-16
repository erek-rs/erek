//! End-to-end L1 integration tests for `generated::sdk_tables`, zero-allocation
//! `OhosPlatformModel::lookup_framework_summary`, `OhosNameRules` binary-search
//! canonicalization, and `ohos_preset` (`2.0.0`) (`#130`).

use std::cell::RefCell;
use std::collections::HashMap;

use erek_analysis::dataflow::heap::Rung0AliasOracle;
use erek_analysis::module_link::ModuleLinkTable;
use erek_ir::function::{Block, FunctionData, Inst, Value};
use erek_ir::module::{
    ClassData, ClassRole, EsModule, FuncRole, FunctionKind, ImportDecl, Modifiers, ModuleRecord,
    ModuleRecordKind, ModuleRequest,
};
use erek_ir::op::{DefineClassData, EnvBase, LexEnvKind, ModuleVarKind};
use erek_ir::ty::Ty;
use erek_ir::{BlockId, CallKind, ClassId, Const, FuncId, InstId, Module, Op, ValueDef, ValueId};
use erek_model_ohos::generated::sdk_tables::{
    ARKUI_EVENT_CALLBACKS, ARKUI_POP_VOID_CALLEES, KIT_ALIASES, SDK_CALLBACK_LEAVES,
    SDK_FACTORY_RETURNS, SDK_KNOWN_MODULES, SDK_PROMISE_CALLEES, SDK_PROPERTY_RETURNS,
    STATIC_ONLY_KIT_ALIASES,
};
use erek_model_ohos::taint::{
    canonicalize_kit_callee, sdk_factory_callback_payload_formal, sdk_factory_return_type,
    sdk_property_return_type,
};
use erek_model_ohos::{
    OHOS_SPECIFIER_POLICY, OhosBridgeHostNameRules, OhosNameRules, OhosSymbols,
    ohos_bridge_host_platform_model, ohos_platform_model, ohos_preset,
};
use erek_taint::driver::run_taint;
use erek_taint::names::{ClassPropStores, callee_name_candidates_indexed_with_rules};
use erek_taint::oracle::Oracle;
use erek_taint::platform::{CallbackPayloadSlot, PlatformNameRules};
use erek_taint::prototype::{ProtoFamily, PrototypeResolver};

fn new_esm_module(imports_spec: &[(&str, &str, &str)]) -> (Module, ClassId) {
    let mut m = Module::new();
    let d_rec = m.sym.intern("L@bundle:com.demo.app/entry/ets/Main;");
    let n_rec = m.sym.intern("@bundle:com.demo.app/entry/ets/Main");
    let cid = ClassId::new(0);
    let mut c0 = ClassData::new(d_rec, n_rec);
    c0.role = ClassRole::ModuleRecord;
    m.classes.push(c0);

    let mut req_syms = Vec::new();
    let mut module_requests = Vec::new();
    let mut imports = Vec::new();

    for &(spec, import_name, local_name) in imports_spec {
        let s_spec = m.sym.intern(spec);
        if !req_syms.contains(&s_spec) {
            req_syms.push(s_spec);
            module_requests.push(ModuleRequest {
                specifier: s_spec,
                lazy: false,
            });
        }
        let s_imp = m.sym.intern(import_name);
        let s_loc = m.sym.intern(local_name);
        imports.push(ImportDecl::Regular {
            local_name: s_loc,
            import_name: s_imp,
            module_request: s_spec,
        });
    }

    m.add_module_record(ModuleRecord {
        name: n_rec,
        owner_class: Some(cid),
        entry_func: None,
        kind: ModuleRecordKind::Esm(EsModule {
            imports,
            exports: Vec::new(),
            module_requests,
        }),
    });
    (m, cid)
}

fn add_fn(
    m: &mut Module,
    cid: ClassId,
    name: &str,
    kind: FunctionKind,
    total_params: usize,
) -> (FuncId, BlockId, Vec<ValueId>) {
    let sym = m.sym.intern(name);
    let fid = FuncId::new(m.functions.len() as u32);
    let mut fd = FunctionData::new(cid, sym, kind);
    fd.modifiers = Modifiers::PUBLIC.union(Modifiers::STATIC);
    if name == "func_main_0" {
        fd.role = FuncRole::ModuleInit;
        if !m.module_records.is_empty() {
            m.module_records[0].entry_func = Some(fid);
        }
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

fn emit_val_with_iid(m: &mut Module, b: BlockId, op: Op) -> (ValueId, InstId) {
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
    (vid, iid)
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

fn emit_str(m: &mut Module, b: BlockId, s: &str) -> ValueId {
    let sym = m.sym.intern(s);
    let cid = m.consts.push(Const::String(sym));
    emit_val(m, b, Op::LoadConst(cid))
}

fn emit_i32(m: &mut Module, b: BlockId, n: u32) -> ValueId {
    let cid = m.consts.push(Const::Int32(n));
    emit_val(m, b, Op::LoadConst(cid))
}

fn emit_null(m: &mut Module, b: BlockId) -> ValueId {
    let cid = m.consts.push(Const::Null);
    emit_val(m, b, Op::LoadConst(cid))
}

fn emit_ext_import(m: &mut Module, b: BlockId, index: u32) -> ValueId {
    emit_val(
        m,
        b,
        Op::LoadModuleVar {
            index,
            kind: ModuleVarKind::External,
        },
    )
}

fn emit_prop(m: &mut Module, b: BlockId, object: ValueId, prop: &str) -> ValueId {
    let name = m.sym.intern(prop);
    emit_val(m, b, Op::LoadProp { object, name })
}

fn emit_method_call(
    m: &mut Module,
    b: BlockId,
    recv: ValueId,
    method: &str,
    args: Vec<ValueId>,
) -> (ValueId, InstId) {
    let callee = emit_prop(m, b, recv, method);
    emit_val_with_iid(
        m,
        b,
        Op::Call {
            callee,
            this: Some(recv),
            args,
            kind: CallKind::Direct,
        },
    )
}

fn emit_hilog_info(m: &mut Module, b: BlockId, hilog_mod: ValueId, payload: ValueId) -> InstId {
    let domain = emit_i32(m, b, 0);
    let tag = emit_str(m, b, "TAG");
    emit_method_call(m, b, hilog_mod, "info", vec![domain, tag, payload]).1
}

#[test]
fn generated_tables_sorted_invariants_and_name_rules_coverage() {
    assert!(SDK_KNOWN_MODULES.is_sorted());
    assert!(KIT_ALIASES.is_sorted_by_key(|&(s, b, _)| (s, b)));
    assert!(STATIC_ONLY_KIT_ALIASES.is_sorted_by_key(|&(s, b, _)| (s, b)));
    assert!(SDK_FACTORY_RETURNS.is_sorted_by_key(|&(c, _, _)| c));
    assert!(SDK_PROPERTY_RETURNS.is_sorted_by_key(|&(p, _)| p));
    assert!(SDK_PROMISE_CALLEES.is_sorted());
    assert!(ARKUI_POP_VOID_CALLEES.is_sorted());
    assert!(ARKUI_EVENT_CALLBACKS.is_sorted_by_key(|&(ev, _)| ev));
    assert!(SDK_CALLBACK_LEAVES.is_sorted());

    assert_eq!(
        canonicalize_kit_callee("@kit.ArkTS.HashMap"),
        "@ohos.util.HashMap"
    );
    assert_eq!(
        canonicalize_kit_callee("@kit.ArkData.relationalStore.getRdbStore"),
        "@ohos.data.relationalStore.getRdbStore"
    );
    assert_eq!(
        sdk_factory_return_type("@kit.ArkData.relationalStore.getRdbStore"),
        Some("@ohos.data.relationalStore.RdbStore")
    );
    assert_eq!(
        sdk_factory_return_type("@kit.ArkTS.ArrayList.convertToArray"),
        Some("Array.prototype")
    );
    assert_eq!(
        sdk_factory_return_type("@ohos.uri.URI.getQueryValues"),
        Some("Array.prototype")
    );
    assert_eq!(
        sdk_factory_return_type("@ohos.url.URLParams.getAll"),
        Some("Array.prototype")
    );
    assert_eq!(
        sdk_factory_callback_payload_formal("@kit.ArkData.relationalStore.getRdbStore"),
        CallbackPayloadSlot::Formal(1)
    );
    assert_eq!(
        sdk_factory_callback_payload_formal("@ohos.file.fs.createWatcher"),
        CallbackPayloadSlot::None
    );
    assert_eq!(
        sdk_factory_callback_payload_formal("@ohos.secureElement.newSEService"),
        CallbackPayloadSlot::None
    );
    assert_eq!(
        sdk_factory_callback_payload_formal("@kit.ArkTS.ArrayList.convertToArray"),
        CallbackPayloadSlot::None
    );
    assert_eq!(
        sdk_factory_callback_payload_formal("@ohos.unknown.notAFactory"),
        CallbackPayloadSlot::Unknown
    );
    for ctx_factory in [
        "UIAbilityContext.getApplicationContext",
        "@ohos.app.ability.UIAbilityContext.getApplicationContext",
        "@ohos.app.ability.common.UIAbilityContext.getApplicationContext",
        "@kit.AbilityKit.common.UIAbilityContext.getApplicationContext",
    ] {
        assert_eq!(
            sdk_factory_return_type(ctx_factory),
            Some("@ohos.app.ability.common.ApplicationContext"),
            "expected ApplicationContext return type for {ctx_factory}"
        );
        assert_eq!(
            sdk_factory_callback_payload_formal(ctx_factory),
            CallbackPayloadSlot::None,
            "synchronous {ctx_factory} must report CallbackPayloadSlot::None"
        );
    }
    for ctx_prop in [
        "UIAbilityContext.eventHub",
        "@ohos.app.ability.UIAbilityContext.eventHub",
        "@ohos.app.ability.common.UIAbilityContext.eventHub",
        "@kit.AbilityKit.common.UIAbilityContext.eventHub",
    ] {
        assert_eq!(
            sdk_property_return_type(ctx_prop),
            Some("@ohos.app.ability.common.EventHub"),
            "expected EventHub return type for {ctx_prop}"
        );
    }
    assert_eq!(
        sdk_property_return_type("@ohos.url.URL.params"),
        Some("@ohos.url.URLParams")
    );
    assert_eq!(
        sdk_property_return_type("@kit.ArkTS.url.URL.params"),
        Some("@ohos.url.URLParams")
    );

    let rules = OhosNameRules;
    let bridge_rules = OhosBridgeHostNameRules;
    assert!(!rules.may_alias_class_prop_leaf("on"));
    assert!(!rules.may_alias_class_prop_leaf("data"));
    assert!(rules.may_alias_class_prop_leaf("context"));
    assert!(rules.may_alias_class_prop_leaf("fileIo"));
    assert_eq!(
        rules.factory_callback_payload_formal("@ohos.data.relationalStore.getRdbStore", 2),
        CallbackPayloadSlot::Formal(1)
    );
    assert_eq!(
        bridge_rules.factory_callback_payload_formal("@ohos.data.relationalStore.getRdbStore", 2),
        CallbackPayloadSlot::Formal(1)
    );
    assert_eq!(
        rules.factory_callback_payload_formal("@ohos.file.fs.createWatcher", 2),
        CallbackPayloadSlot::None
    );
    assert_eq!(
        bridge_rules.factory_callback_payload_formal("@ohos.file.fs.createWatcher", 2),
        CallbackPayloadSlot::None
    );
    assert_eq!(
        rules.property_return_type("RNOHTurboModuleContext.eventHub"),
        None
    );
    assert_eq!(
        bridge_rules.property_return_type("RNOHTurboModuleContext.eventHub"),
        Some("@ohos.app.ability.common.EventHub")
    );
    assert_eq!(
        bridge_rules.property_return_type("RNOHTurboModuleContext.uiAbilityContext"),
        Some("@ohos.app.ability.UIAbilityContext")
    );
    assert_eq!(
        bridge_rules.property_return_type("UIAbilityContext.eventHub"),
        Some("@ohos.app.ability.common.EventHub")
    );

    for cand in [
        "@ohos.net.http.HttpRequest",
        "@kit.ArkTS.HashMap",
        "@arkts.collections.Array",
        "@hms.security.ifaa",
        "UIAbilityContext",
    ] {
        assert!(rules.is_sdk_receiver_candidate(cand), "expected {cand}");
    }

    // Synchronous SDK methods inside known modules must NOT be misclassified as Promise-returning.
    for sync_callee in [
        "@ohos.util.json.stringify",
        "@kit.ArkTS.JSON.stringify",
        "@ohos.buffer.from",
        "@kit.ArkTS.buffer.from",
        "@ohos.util.ArrayList.convertToArray",
        "@kit.ArkTS.ArrayList.convertToArray",
        "@ohos.router.getParams",
        "@ohos.url.URL.parseURL",
        "@hms.core.push.pushService.receiveMessage",
        "UIAbilityContext.getApplicationContext",
        "@ohos.app.ability.UIAbilityContext.getApplicationContext",
        "@ohos.app.ability.common.UIAbilityContext.getApplicationContext",
    ] {
        assert!(
            !rules.returns_async_promise_unless_callback(sync_callee),
            "sync SDK callee {sync_callee} must NOT be classified as Promise"
        );
    }
    // Promise-returning SDK methods (including inherited methods & `export default class|interface`)
    // and unlisted future `@ohos.*` non-Sync fallbacks return true.
    for async_callee in [
        "@ohos.data.relationalStore.getRdbStore",
        "@kit.ArkData.relationalStore.getRdbStore",
        "@ohos.security.cryptoFramework.Cipher.doFinal",
        "@ohos.taskpool.execute",
        "@ohos.wifiManager.getLinkedInfo",
        "@hms.security.ifaa.getAnonymousId",
        "@ohos.app.ability.common.ApplicationContext.getGroupDir",
        "@ohos.data.distributedKVStore.DeviceKVStore.put",
        "UIAbilityContext.startAbility",
        "@ohos.app.ability.UIAbilityContext.startAbility",
        "@ohos.app.ability.common.UIAbilityContext.startAbility",
        "@ohos.unlistedCustomVendorModule.fetchToken",
    ] {
        assert!(
            rules.returns_async_promise_unless_callback(async_callee),
            "async SDK callee {async_callee} must be classified as Promise"
        );
    }
    assert!(
        !rules.returns_async_promise_unless_callback("@ohos.unlistedCustomVendorModule.getSync")
    );

    // Expanded ArkUI pop voids & ViewV2 non-storing UI callees.
    assert!(rules.is_non_escaping_call("WaterFlow.pop", 0, false));
    assert!(rules.is_non_escaping_call("Web.pop", 0, false));
    for v2 in [
        "ViewV2.observeComponentCreation",
        "ViewV2.observeComponentCreation2",
        "ViewV2.observeRecycleComponentCreation",
        "ViewV2.ifElseBranchUpdateFunction",
        "ViewV2.forEachUpdateFunction",
        "ViewV2.declareWatch",
    ] {
        assert!(rules.is_non_storing_ui_callee(v2), "missing {v2}");
    }

    // `@kit.*` canonical fallback in `OhosPlatformModel` zero-alloc catalog hooks.
    for model in [ohos_platform_model(), ohos_bridge_host_platform_model()] {
        assert!(model.has_any_framework_summary("@kit.ArkTS.ArrayList.add"));
        assert!(model.has_any_framework_summary("@kit.ArkTS.HashMap.set"));
        assert!(
            model
                .lookup_framework_summary("@kit.ArkTS.util.TextEncoder.encodeInto", 2)
                .is_some()
        );
        assert!(model.has_framework_callback_leaf("@kit.ArkTS.ArrayList.forEach"));
        assert!(model.has_framework_callback_leaf("onReachEnd"));
        assert!(model.has_framework_callback_leaf("WaterFlow.onReachEnd"));
    }
}

#[test]
fn stateless_codec_non_pollution_and_two_arg_encode_into() {
    // Imports:
    //   import { util } from "@kit.ArkTS";
    //   import { hilog } from "@kit.PerformanceAnalysisKit";
    let (mut m, cid) = new_esm_module(&[
        ("@kit.ArkTS", "util", "util"),
        ("@kit.PerformanceAnalysisKit", "hilog", "hilog"),
    ]);

    let (_, b0, _) = add_fn(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    let v_util = emit_ext_import(&mut m, b0, 0);
    let v_hilog = emit_ext_import(&mut m, b0, 1);

    let s_want = m.sym.intern(OhosSymbols::WANT_GLOBAL);
    let v_want = emit_val(
        &mut m,
        b0,
        Op::TryGetGlobal {
            name: s_want,
            default: None,
        },
    );
    let v_secret = emit_prop(&mut m, b0, v_want, "uri");

    // 1) Shared `new util.Base64Helper()`:
    //    `b64.encodeToStringSync(secret)` taints return, while subsequent
    //    `b64.decodeSync("PUBLIC")` on the same `b64` receiver stays untainted!
    let b64_ctor = emit_prop(&mut m, b0, v_util, "Base64Helper");
    let v_b64 = emit_val(
        &mut m,
        b0,
        Op::Call {
            callee: b64_ctor,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
    );
    let (v_enc, _) = emit_method_call(&mut m, b0, v_b64, "encodeToStringSync", vec![v_secret]);
    let sink_b64_tainted = emit_hilog_info(&mut m, b0, v_hilog, v_enc);

    let v_public = emit_str(&mut m, b0, "PUBLIC");
    let (v_pub_dec, _) = emit_method_call(&mut m, b0, v_b64, "decodeSync", vec![v_public]);
    let sink_b64_clean = emit_hilog_info(&mut m, b0, v_hilog, v_pub_dec);

    // 2) `util.TextEncoder.create()` -> 2-arg `encodeInto(secret, dest)` taints `dest`
    //    (without tainting its `{ read, written }` count return), whereas 1-arg
    //    `encodeInto(secret)` taints its returned `Uint8Array`.
    let te_cls = emit_prop(&mut m, b0, v_util, "TextEncoder");
    let (v_te, _) = emit_method_call(&mut m, b0, te_cls, "create", Vec::new());
    let empty_shape = m.consts.push_array(Vec::new());
    let v_dest = emit_val(&mut m, b0, Op::AllocObject { shape: empty_shape });
    let (v_enc2_ret, _) = emit_method_call(&mut m, b0, v_te, "encodeInto", vec![v_secret, v_dest]);
    let sink_encode_into_dest = emit_hilog_info(&mut m, b0, v_hilog, v_dest);
    let sink_encode_into_ret2 = emit_hilog_info(&mut m, b0, v_hilog, v_enc2_ret);

    let (v_enc1_ret, _) = emit_method_call(&mut m, b0, v_te, "encodeInto", vec![v_secret]);
    let sink_encode_into_ret1 = emit_hilog_info(&mut m, b0, v_hilog, v_enc1_ret);

    emit_void(&mut m, b0, Op::Return { value: None });

    let rep = run_taint(&m, &ohos_preset());
    let hit_calls: Vec<InstId> = rep.hits.iter().map(|h| h.call).collect();

    assert!(
        hit_calls.contains(&sink_b64_tainted),
        "expected Base64Helper.encodeToStringSync(secret) to taint return: {hit_calls:?}"
    );
    assert!(
        !hit_calls.contains(&sink_b64_clean),
        "stateless Base64Helper receiver must NOT stay tainted across decodeSync(\"PUBLIC\"): {:?}",
        rep.hits
    );
    assert!(
        hit_calls.contains(&sink_encode_into_dest),
        "expected 2-arg TextEncoder.encodeInto(secret, dest) to taint dest: {hit_calls:?}"
    );
    assert!(
        !hit_calls.contains(&sink_encode_into_ret2),
        "2-arg TextEncoder.encodeInto count return must NOT be tainted: {:?}",
        rep.hits
    );
    assert!(
        hit_calls.contains(&sink_encode_into_ret1),
        "expected 1-arg TextEncoder.encodeInto(secret) to taint return: {hit_calls:?}"
    );
}

#[test]
fn arkts_collections_hashmap_arraylist_convert_to_array_and_boolean_queries() {
    // Imports:
    //   import { HashMap, ArrayList } from "@kit.ArkTS";
    //   import { hilog } from "@kit.PerformanceAnalysisKit";
    let (mut m, cid) = new_esm_module(&[
        ("@kit.ArkTS", "HashMap", "HashMap"),
        ("@kit.ArkTS", "ArrayList", "ArrayList"),
        ("@kit.PerformanceAnalysisKit", "hilog", "hilog"),
    ]);

    // Callback for `map.forEach((val, key) => hilog.info(0, "TAG", val))`
    let (cb_map_fn, b_cb_map, p_cb_map) = add_fn(&mut m, cid, "on_map_val", FunctionKind::Arrow, 5);
    let hilog_in_map_cb = emit_ext_import(&mut m, b_cb_map, 2);
    let sink_map_foreach = emit_hilog_info(&mut m, b_cb_map, hilog_in_map_cb, p_cb_map[3]);
    emit_void(&mut m, b_cb_map, Op::Return { value: None });

    // Callback for `arr.forEach((elem) => hilog.info(0, "TAG", elem))`
    let (cb_arr_fn, b_cb_arr, p_cb_arr) =
        add_fn(&mut m, cid, "on_arr_elem", FunctionKind::Arrow, 4);
    let hilog_in_arr_cb = emit_ext_import(&mut m, b_cb_arr, 2);
    let sink_arr_foreach = emit_hilog_info(&mut m, b_cb_arr, hilog_in_arr_cb, p_cb_arr[3]);
    emit_void(&mut m, b_cb_arr, Op::Return { value: None });

    // Spurious `.then` callback on synchronous `convertToArray()` (must NOT fire!)
    let (cb_then_fn, b_cb_then, p_cb_then) =
        add_fn(&mut m, cid, "spurious_then", FunctionKind::Arrow, 4);
    let hilog_in_then_cb = emit_ext_import(&mut m, b_cb_then, 2);
    let sink_spurious_then = emit_hilog_info(&mut m, b_cb_then, hilog_in_then_cb, p_cb_then[3]);
    emit_void(&mut m, b_cb_then, Op::Return { value: None });

    let (_, b0, _) = add_fn(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    let v_hm_ctor = emit_ext_import(&mut m, b0, 0);
    let v_al_ctor = emit_ext_import(&mut m, b0, 1);
    let v_hilog = emit_ext_import(&mut m, b0, 2);

    let s_want = m.sym.intern(OhosSymbols::WANT_GLOBAL);
    let v_want = emit_val(
        &mut m,
        b0,
        Op::TryGetGlobal {
            name: s_want,
            default: None,
        },
    );
    let v_secret = emit_prop(&mut m, b0, v_want, "uri");

    // 1) `HashMap.set` -> `get` / `forEach` / boolean `hasKey`
    let v_map = emit_val(
        &mut m,
        b0,
        Op::Call {
            callee: v_hm_ctor,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
    );
    let v_key = emit_str(&mut m, b0, "tok");
    let _ = emit_method_call(&mut m, b0, v_map, "set", vec![v_key, v_secret]);

    let (v_got, _) = emit_method_call(&mut m, b0, v_map, "get", vec![v_key]);
    let sink_map_get = emit_hilog_info(&mut m, b0, v_hilog, v_got);

    let (v_has_key, _) = emit_method_call(&mut m, b0, v_map, "hasKey", vec![v_key]);
    let sink_map_haskey = emit_hilog_info(&mut m, b0, v_hilog, v_has_key);

    let v_cb_map = emit_val(
        &mut m,
        b0,
        Op::DefineFunc {
            env: EnvBase::Current,
            body: cb_map_fn,
            captures: Vec::new(),
            length: 2,
        },
    );
    let _ = emit_method_call(&mut m, b0, v_map, "forEach", vec![v_cb_map]);

    // 2) `ArrayList.add` -> `isEmpty` (clean boolean) & `convertToArray().forEach(...)`
    let v_list = emit_val(
        &mut m,
        b0,
        Op::Call {
            callee: v_al_ctor,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
    );
    let _ = emit_method_call(&mut m, b0, v_list, "add", vec![v_secret]);
    let (v_is_empty, _) = emit_method_call(&mut m, b0, v_list, "isEmpty", Vec::new());
    let sink_list_isempty = emit_hilog_info(&mut m, b0, v_hilog, v_is_empty);

    let (v_arr, _) = emit_method_call(&mut m, b0, v_list, "convertToArray", Vec::new());
    let v_cb_arr = emit_val(
        &mut m,
        b0,
        Op::DefineFunc {
            env: EnvBase::Current,
            body: cb_arr_fn,
            captures: Vec::new(),
            length: 1,
        },
    );
    let (_, foreach_call_iid) = emit_method_call(&mut m, b0, v_arr, "forEach", vec![v_cb_arr]);

    let v_cb_then = emit_val(
        &mut m,
        b0,
        Op::DefineFunc {
            env: EnvBase::Current,
            body: cb_then_fn,
            captures: Vec::new(),
            length: 1,
        },
    );
    let _ = emit_method_call(&mut m, b0, v_arr, "then", vec![v_cb_then]);

    emit_void(&mut m, b0, Op::Return { value: None });

    // Prove directly that `PrototypeResolver` does NOT misclassify `v_arr` as `ProtoFamily::Promise`.
    {
        let oracle = Oracle::Rung0(Rung0AliasOracle::new(&m));
        let memo = RefCell::new(HashMap::new());
        let _links = ModuleLinkTable::build_with_policy(&m, None, OHOS_SPECIFIER_POLICY);
        let resolver =
            PrototypeResolver::new(&m, &oracle, &memo).with_name_rules(Some(&OhosNameRules));
        let fam = resolver.families_of(v_arr, foreach_call_iid);
        assert!(
            !fam.families.contains(&ProtoFamily::Promise),
            "synchronous convertToArray() must NOT be typed as ProtoFamily::Promise: {fam:?}"
        );
    }

    let rep = run_taint(&m, &ohos_preset());
    let hit_calls: Vec<InstId> = rep.hits.iter().map(|h| h.call).collect();

    assert!(hit_calls.contains(&sink_map_get), "missing HashMap.get hit");
    assert!(
        hit_calls.contains(&sink_map_foreach),
        "missing HashMap.forEach hit"
    );
    assert!(
        !hit_calls.contains(&sink_map_haskey),
        "boolean HashMap.hasKey must NOT taint: {:?}",
        rep.hits
    );
    assert!(
        !hit_calls.contains(&sink_list_isempty),
        "boolean ArrayList.isEmpty must NOT taint: {:?}",
        rep.hits
    );
    assert!(
        hit_calls.contains(&sink_arr_foreach),
        "expected ArrayList.convertToArray().forEach(...) to hit sink: {hit_calls:?}"
    );
    assert!(
        rep.summaries_applied
            .contains(&(foreach_call_iid, "Array.prototype.forEach".to_owned())),
        "expected Array.prototype.forEach summary at convertToArray().forEach: {:?}",
        rep.summaries_applied
    );
    assert!(
        !hit_calls.contains(&sink_spurious_then),
        "synchronous convertToArray() must NOT fire Promise.prototype.then: {:?}",
        rep.hits
    );
}

#[test]
fn multi_step_factory_and_property_handle_chains() {
    // Imports:
    //   0: UIAbility from "@kit.AbilityKit"
    //   1: relationalStore from "@kit.ArkData"
    //   2: url from "@kit.ArkTS"
    //   3: hilog from "@kit.PerformanceAnalysisKit"
    let (mut m, cid) = new_esm_module(&[
        ("@kit.AbilityKit", "UIAbility", "UIAbility"),
        ("@kit.ArkData", "relationalStore", "relationalStore"),
        ("@kit.ArkTS", "url", "url"),
        ("@kit.PerformanceAnalysisKit", "hilog", "hilog"),
    ]);

    // 1) AsyncCallback `(err, rdb) => { err.querySql(sql); rdb.querySql(sql); }`
    //    `factory_callback_payload_formal` = `CallbackPayloadSlot::Formal(1)` binds `rdb` (`params[4]`), NOT `err` (`params[3]`)!
    let (cb_rdb_async, b_rdb_async, p_rdb_async) =
        add_fn(&mut m, cid, "on_rdb_async", FunctionKind::Arrow, 5);
    let sql_in_async = emit_val(
        &mut m,
        b_rdb_async,
        Op::GetLexVar {
            env: EnvBase::Current,
            level: 0,
            slot: 0,
            kind: LexEnvKind::Plain,
        },
    );
    let (_, err_query_iid) = emit_method_call(
        &mut m,
        b_rdb_async,
        p_rdb_async[3],
        "querySql",
        vec![sql_in_async],
    );
    let (_, rdb_async_query_iid) = emit_method_call(
        &mut m,
        b_rdb_async,
        p_rdb_async[4],
        "querySql",
        vec![sql_in_async],
    );
    emit_void(&mut m, b_rdb_async, Op::Return { value: None });

    // 2) Promise `.then((rdb) => rdb.querySql(sql))`
    let (cb_rdb_then, b_rdb_then, p_rdb_then) =
        add_fn(&mut m, cid, "on_rdb_then", FunctionKind::Arrow, 4);
    let sql_in_then = emit_val(
        &mut m,
        b_rdb_then,
        Op::GetLexVar {
            env: EnvBase::Current,
            level: 0,
            slot: 0,
            kind: LexEnvKind::Plain,
        },
    );
    let (_, rdb_then_query_iid) = emit_method_call(
        &mut m,
        b_rdb_then,
        p_rdb_then[3],
        "querySql",
        vec![sql_in_then],
    );
    emit_void(&mut m, b_rdb_then, Op::Return { value: None });

    // 4) `this.context.eventHub.on("ev", () => hilog.info(0, "TAG", capturedSecret))`
    let (cb_ev_hub, b_ev_hub, _) = add_fn(&mut m, cid, "on_event_hub", FunctionKind::Arrow, 3);
    let sec_in_ev = emit_val(
        &mut m,
        b_ev_hub,
        Op::GetLexVar {
            env: EnvBase::Current,
            level: 0,
            slot: 0,
            kind: LexEnvKind::Plain,
        },
    );
    let hilog_in_ev = emit_ext_import(&mut m, b_ev_hub, 3);
    let sink_event_hub = emit_hilog_info(&mut m, b_ev_hub, hilog_in_ev, sec_in_ev);
    emit_void(&mut m, b_ev_hub, Op::Return { value: None });

    // `EntryAbility extends UIAbility { onCreate(want, launchParam) { ... } }`
    let (ctor_fn, b_ctor, _) = add_fn(&mut m, cid, "EntryAbility", FunctionKind::Constructor, 3);
    emit_void(&mut m, b_ctor, Op::Return { value: None });

    let (on_create_fn, b_oc, p_oc) = add_fn(&mut m, cid, "onCreate", FunctionKind::Function, 5);
    let _ = emit_val(
        &mut m,
        b_oc,
        Op::NewLexEnv {
            parent: EnvBase::Current,
            num_vars: 1,
            kind: LexEnvKind::Plain,
        },
    );
    // `p_oc[2]` = `this`, `p_oc[3]` = `want` (seeded by `lifecycle_harness = true` under `ohos_preset()`)
    let v_tainted_uri = emit_prop(&mut m, b_oc, p_oc[3], "uri");
    emit_void(
        &mut m,
        b_oc,
        Op::PutLexVar {
            env: EnvBase::Current,
            level: 0,
            slot: 0,
            value: v_tainted_uri,
            kind: LexEnvKind::Plain,
        },
    );

    let v_rdb_mod = emit_ext_import(&mut m, b_oc, 1);
    let v_url_mod = emit_ext_import(&mut m, b_oc, 2);
    let v_hilog = emit_ext_import(&mut m, b_oc, 3);
    let v_ctx = emit_prop(&mut m, b_oc, p_oc[2], "context");
    let empty_shape = m.consts.push_array(Vec::new());
    let v_store_cfg = emit_val(&mut m, b_oc, Op::AllocObject { shape: empty_shape });

    // (a) `relationalStore.getRdbStore(ctx, cfg, (err, rdb) => ...)`
    let v_cb_async = emit_val(
        &mut m,
        b_oc,
        Op::DefineFunc {
            env: EnvBase::Current,
            body: cb_rdb_async,
            captures: Vec::new(),
            length: 2,
        },
    );
    let _ = emit_method_call(
        &mut m,
        b_oc,
        v_rdb_mod,
        "getRdbStore",
        vec![v_ctx, v_store_cfg, v_cb_async],
    );

    // (b) `relationalStore.getRdbStore(ctx, cfg).then(rdb => ...)`
    let (v_rdb_prom, _) = emit_method_call(
        &mut m,
        b_oc,
        v_rdb_mod,
        "getRdbStore",
        vec![v_ctx, v_store_cfg],
    );
    let v_cb_then = emit_val(
        &mut m,
        b_oc,
        Op::DefineFunc {
            env: EnvBase::Current,
            body: cb_rdb_then,
            captures: Vec::new(),
            length: 1,
        },
    );
    let _ = emit_method_call(&mut m, b_oc, v_rdb_prom, "then", vec![v_cb_then]);

    // (c) `url.URL.parseURL(want.uri).params.get("token")` -> sink
    let v_url_cls = emit_prop(&mut m, b_oc, v_url_mod, "URL");
    let (v_parsed_url, _) =
        emit_method_call(&mut m, b_oc, v_url_cls, "parseURL", vec![v_tainted_uri]);
    let v_url_params = emit_prop(&mut m, b_oc, v_parsed_url, "params");
    let v_tok_name = emit_str(&mut m, b_oc, "token");
    let (v_tok_val, _) = emit_method_call(&mut m, b_oc, v_url_params, "get", vec![v_tok_name]);
    let sink_url_params_get = emit_hilog_info(&mut m, b_oc, v_hilog, v_tok_val);

    let (v_tok_has, _) = emit_method_call(&mut m, b_oc, v_url_params, "has", vec![v_tok_name]);
    let sink_url_params_has = emit_hilog_info(&mut m, b_oc, v_hilog, v_tok_has);

    // (d) `this.context.eventHub.on("ev", () => hilog.info(0, "TAG", capturedSecret))`
    let v_event_hub = emit_prop(&mut m, b_oc, v_ctx, "eventHub");
    let v_ev_name = emit_str(&mut m, b_oc, "ev");
    let v_cb_ev = emit_val(
        &mut m,
        b_oc,
        Op::DefineFunc {
            env: EnvBase::Current,
            body: cb_ev_hub,
            captures: Vec::new(),
            length: 0,
        },
    );
    let _ = emit_method_call(&mut m, b_oc, v_event_hub, "on", vec![v_ev_name, v_cb_ev]);

    emit_void(&mut m, b_oc, Op::Return { value: None });

    // `func_main_0`: define `EntryAbility extends UIAbility`
    let (_, b_main, _) = add_fn(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    let v_uiability = emit_ext_import(&mut m, b_main, 0);
    let s_oc = m.sym.intern("onCreate");
    let c_oc_name = m.consts.push(Const::String(s_oc));
    let c_oc_ref = m.consts.push(Const::method_ref(on_create_fn));
    let c_aff = m.consts.push(Const::Int32(2));
    let c_cnt = m.consts.push(Const::Int32(1));
    let members = m.consts.push_array(vec![c_oc_name, c_oc_ref, c_aff, c_cnt]);
    let _ = emit_val(
        &mut m,
        b_main,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: ctor_fn,
            heritage: Some(v_uiability),
            members,
            member_attrs: Vec::new(),
            count: 1,
        })),
    );
    emit_void(&mut m, b_main, Op::Return { value: None });

    let rep = run_taint(&m, &ohos_preset());
    let hit_calls: Vec<InstId> = rep.hits.iter().map(|h| h.call).collect();

    assert!(
        !hit_calls.contains(&err_query_iid),
        "AsyncCallback formal 0 (`err`) must NOT be typed as RdbStore: {:?}",
        rep.hits
    );
    assert!(
        rep.hits.iter().any(|h| {
            h.call == rdb_async_query_iid
                && h.sink == "@ohos.data.relationalStore.RdbStore.querySql"
        }),
        "expected AsyncCallback formal 1 (`rdb`) RdbStore.querySql sink hit: {:?}",
        rep.hits
    );
    assert!(
        rep.hits.iter().any(|h| {
            h.call == rdb_then_query_iid && h.sink == "@ohos.data.relationalStore.RdbStore.querySql"
        }),
        "expected getRdbStore(...).then(rdb => rdb.querySql(...)) sink hit: {:?}",
        rep.hits
    );
    assert!(
        hit_calls.contains(&sink_url_params_get),
        "expected URL.parseURL(want.uri).params.get(\"token\") sink hit: {hit_calls:?}"
    );
    assert!(
        !hit_calls.contains(&sink_url_params_has),
        "boolean URLParams.has(\"token\") must NOT taint: {:?}",
        rep.hits
    );
    assert!(
        hit_calls.contains(&sink_event_hub),
        "expected this.context.eventHub.on(...) callback sink hit: {hit_calls:?}"
    );
}

#[test]
fn stateful_crypto_buffer_taskpool_wifi_arkui_events_and_clean_room_hms() {
    // Imports:
    //   0: cryptoFramework from "@kit.CryptoArchitectureKit"
    //   1: buffer from "@kit.ArkTS"
    //   2: taskpool from "@kit.ArkTS"
    //   3: wifiManager from "@ohos.wifiManager"
    //   4: ifaa from "@kit.OnlineAuthenticationKit"
    //   5: pushService from "@kit.PushKit"
    //   6: hilog from "@kit.PerformanceAnalysisKit"
    let (mut m, cid) = new_esm_module(&[
        (
            "@kit.CryptoArchitectureKit",
            "cryptoFramework",
            "cryptoFramework",
        ),
        ("@kit.ArkTS", "buffer", "buffer"),
        ("@kit.ArkTS", "taskpool", "taskpool"),
        ("@ohos.wifiManager", "default", "wifiManager"),
        ("@kit.OnlineAuthenticationKit", "ifaa", "ifaa"),
        ("@kit.PushKit", "pushService", "pushService"),
        ("@kit.PerformanceAnalysisKit", "hilog", "hilog"),
    ]);

    // Callback for `cipher.doFinal(null).then(out => hilog.info(0, "TAG", out))`
    let (cb_cipher_then, b_ct, p_ct) =
        add_fn(&mut m, cid, "on_cipher_final", FunctionKind::Arrow, 4);
    let hilog_ct = emit_ext_import(&mut m, b_ct, 6);
    let sink_crypto_promise = emit_hilog_info(&mut m, b_ct, hilog_ct, p_ct[3]);
    emit_void(&mut m, b_ct, Op::Return { value: None });

    // Worker function for `new taskpool.Task(workerFn, secret)`
    let (worker_fn, b_wk, p_wk) = add_fn(&mut m, cid, "task_worker", FunctionKind::Function, 4);
    let hilog_wk = emit_ext_import(&mut m, b_wk, 6);
    let sink_task_worker = emit_hilog_info(&mut m, b_wk, hilog_wk, p_wk[3]);
    emit_void(
        &mut m,
        b_wk,
        Op::Return {
            value: Some(p_wk[3]),
        },
    );

    // Callback for `taskpool.execute(task).then(res => hilog.info(0, "TAG", res))`
    let (cb_tp_then, b_tp, p_tp) = add_fn(&mut m, cid, "on_task_done", FunctionKind::Arrow, 4);
    let hilog_tp = emit_ext_import(&mut m, b_tp, 6);
    let sink_task_exec = emit_hilog_info(&mut m, b_tp, hilog_tp, p_tp[3]);
    emit_void(&mut m, b_tp, Op::Return { value: None });

    // Callback for `wifiManager.getLinkedInfo().then(info => hilog.info(0, "TAG", info))`
    let (cb_wifi_then, b_wf, p_wf) = add_fn(&mut m, cid, "on_wifi_info", FunctionKind::Arrow, 4);
    let hilog_wf = emit_ext_import(&mut m, b_wf, 6);
    let sink_wifi = emit_hilog_info(&mut m, b_wf, hilog_wf, p_wf[3]);
    emit_void(&mut m, b_wf, Op::Return { value: None });

    // Callback for `WaterFlow.onReachEnd(() => hilog.info(0, "TAG", capturedSecret))`
    let (cb_waterflow, b_wfl, _) = add_fn(&mut m, cid, "on_reach_end", FunctionKind::Arrow, 3);
    let sec_wfl = emit_val(
        &mut m,
        b_wfl,
        Op::GetLexVar {
            env: EnvBase::Current,
            level: 0,
            slot: 0,
            kind: LexEnvKind::Plain,
        },
    );
    let hilog_wfl = emit_ext_import(&mut m, b_wfl, 6);
    let sink_waterflow = emit_hilog_info(&mut m, b_wfl, hilog_wfl, sec_wfl);
    emit_void(&mut m, b_wfl, Op::Return { value: None });

    // Callback for `Web.onLoadIntercept((ev) => hilog.info(0, "TAG", capturedSecret))`
    let (cb_web_intercept, b_web, _) =
        add_fn(&mut m, cid, "on_load_intercept", FunctionKind::Arrow, 4);
    let sec_web = emit_val(
        &mut m,
        b_web,
        Op::GetLexVar {
            env: EnvBase::Current,
            level: 0,
            slot: 0,
            kind: LexEnvKind::Plain,
        },
    );
    let hilog_web = emit_ext_import(&mut m, b_web, 6);
    let sink_web_intercept = emit_hilog_info(&mut m, b_web, hilog_web, sec_web);
    emit_void(&mut m, b_web, Op::Return { value: None });

    // Callback for `ifaa.getAnonymousId(arg).then(id => hilog.info(0, "TAG", id))`
    let (cb_ifaa_then, b_ifaa, p_ifaa) = add_fn(&mut m, cid, "on_ifaa_id", FunctionKind::Arrow, 4);
    let hilog_ifaa = emit_ext_import(&mut m, b_ifaa, 6);
    let sink_ifaa = emit_hilog_info(&mut m, b_ifaa, hilog_ifaa, p_ifaa[3]);
    emit_void(&mut m, b_ifaa, Op::Return { value: None });

    // Callback for `pushService.receiveMessage("BACKGROUND", ctx, (payload, extra) => ...)`
    let (cb_push, b_push, p_push) = add_fn(&mut m, cid, "on_push_msg", FunctionKind::Arrow, 5);
    let hilog_push = emit_ext_import(&mut m, b_push, 6);
    let sink_push_payload = emit_hilog_info(&mut m, b_push, hilog_push, p_push[3]);
    let sink_push_untainted_extra = emit_hilog_info(&mut m, b_push, hilog_push, p_push[4]);
    emit_void(&mut m, b_push, Op::Return { value: None });

    let (_, b0, p0) = add_fn(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    let _ = emit_val(
        &mut m,
        b0,
        Op::NewLexEnv {
            parent: EnvBase::Current,
            num_vars: 1,
            kind: LexEnvKind::Plain,
        },
    );

    let v_crypto = emit_ext_import(&mut m, b0, 0);
    let v_buffer = emit_ext_import(&mut m, b0, 1);
    let v_taskpool = emit_ext_import(&mut m, b0, 2);
    let v_wifi = emit_ext_import(&mut m, b0, 3);
    let v_ifaa = emit_ext_import(&mut m, b0, 4);
    let v_push = emit_ext_import(&mut m, b0, 5);
    let v_hilog = emit_ext_import(&mut m, b0, 6);

    let s_want = m.sym.intern(OhosSymbols::WANT_GLOBAL);
    let v_want = emit_val(
        &mut m,
        b0,
        Op::TryGetGlobal {
            name: s_want,
            default: None,
        },
    );
    let v_secret = emit_prop(&mut m, b0, v_want, "uri");
    emit_void(
        &mut m,
        b0,
        Op::PutLexVar {
            env: EnvBase::Current,
            level: 0,
            slot: 0,
            value: v_secret,
            kind: LexEnvKind::Plain,
        },
    );

    // 1) Stateful Crypto: `createCipher` -> `update(secret)` -> `doFinal()` & `doFinalSync(null)`
    let v_alg = emit_str(&mut m, b0, "AES128|GCM|PKCS7");
    let (v_cipher, _) = emit_method_call(&mut m, b0, v_crypto, "createCipher", vec![v_alg]);
    let _ = emit_method_call(&mut m, b0, v_cipher, "update", vec![v_secret]);
    let (v_final_prom, _) = emit_method_call(&mut m, b0, v_cipher, "doFinal", Vec::new());
    let v_cb_ct = emit_val(
        &mut m,
        b0,
        Op::DefineFunc {
            env: EnvBase::Current,
            body: cb_cipher_then,
            captures: Vec::new(),
            length: 1,
        },
    );
    let _ = emit_method_call(&mut m, b0, v_final_prom, "then", vec![v_cb_ct]);
    let v_null = emit_null(&mut m, b0);
    let (v_final_sync, _) = emit_method_call(&mut m, b0, v_cipher, "doFinalSync", vec![v_null]);
    let sink_crypto_sync = emit_hilog_info(&mut m, b0, v_hilog, v_final_sync);

    // 2) Buffer: `buffer.from(secret).toString()` -> sink (and `buffer.isBuffer` clean)
    let (v_buf, _) = emit_method_call(&mut m, b0, v_buffer, "from", vec![v_secret]);
    let (v_buf_str, _) = emit_method_call(&mut m, b0, v_buf, "toString", Vec::new());
    let sink_buffer = emit_hilog_info(&mut m, b0, v_hilog, v_buf_str);
    let (v_is_buf, _) = emit_method_call(&mut m, b0, v_buffer, "isBuffer", vec![v_buf]);
    let sink_is_buffer = emit_hilog_info(&mut m, b0, v_hilog, v_is_buf);

    // 3) TaskPool: `new taskpool.Task(workerFn, secret)` -> `taskpool.execute(task).then(...)`
    let v_task_ctor = emit_prop(&mut m, b0, v_taskpool, "Task");
    let v_worker_fn = emit_val(
        &mut m,
        b0,
        Op::DefineFunc {
            env: EnvBase::Current,
            body: worker_fn,
            captures: Vec::new(),
            length: 1,
        },
    );
    let v_task = emit_val(
        &mut m,
        b0,
        Op::Call {
            callee: v_task_ctor,
            this: None,
            args: vec![v_worker_fn, v_secret],
            kind: CallKind::New,
        },
    );
    let (v_tp_prom, _) = emit_method_call(&mut m, b0, v_taskpool, "execute", vec![v_task]);
    let v_cb_tp = emit_val(
        &mut m,
        b0,
        Op::DefineFunc {
            env: EnvBase::Current,
            body: cb_tp_then,
            captures: Vec::new(),
            length: 1,
        },
    );
    let _ = emit_method_call(&mut m, b0, v_tp_prom, "then", vec![v_cb_tp]);

    // 4) Wi-Fi: `@ohos.wifiManager.getLinkedInfo().then(...)`
    let (v_wifi_prom, _) = emit_method_call(&mut m, b0, v_wifi, "getLinkedInfo", Vec::new());
    let v_cb_wf = emit_val(
        &mut m,
        b0,
        Op::DefineFunc {
            env: EnvBase::Current,
            body: cb_wifi_then,
            captures: Vec::new(),
            length: 1,
        },
    );
    let _ = emit_method_call(&mut m, b0, v_wifi_prom, "then", vec![v_cb_wf]);

    // 5) Expanded ArkUI Events: `WaterFlow.onReachEnd` & `Web.onLoadIntercept`
    let s_waterflow = m.sym.intern("WaterFlow");
    let v_waterflow_glob = emit_val(
        &mut m,
        b0,
        Op::TryGetGlobal {
            name: s_waterflow,
            default: None,
        },
    );
    let v_cb_wfl = emit_val(
        &mut m,
        b0,
        Op::DefineFunc {
            env: EnvBase::Current,
            body: cb_waterflow,
            captures: Vec::new(),
            length: 0,
        },
    );
    let _ = emit_method_call(&mut m, b0, v_waterflow_glob, "onReachEnd", vec![v_cb_wfl]);

    let s_web = m.sym.intern("Web");
    let v_web_glob = emit_val(
        &mut m,
        b0,
        Op::TryGetGlobal {
            name: s_web,
            default: None,
        },
    );
    let v_cb_web = emit_val(
        &mut m,
        b0,
        Op::DefineFunc {
            env: EnvBase::Current,
            body: cb_web_intercept,
            captures: Vec::new(),
            length: 1,
        },
    );
    let _ = emit_method_call(&mut m, b0, v_web_glob, "onLoadIntercept", vec![v_cb_web]);

    // 6) Clean-Room `@hms.*`:
    //    `@hms.security.ifaa.getAnonymousId` (via `@kit.OnlineAuthenticationKit`)
    //    `@hms.core.push.pushService.receiveMessage` (via `@kit.PushKit`)
    let v_ifaa_arg = emit_str(&mut m, b0, "arg");
    let (v_ifaa_prom, _) = emit_method_call(&mut m, b0, v_ifaa, "getAnonymousId", vec![v_ifaa_arg]);
    let v_cb_ifaa = emit_val(
        &mut m,
        b0,
        Op::DefineFunc {
            env: EnvBase::Current,
            body: cb_ifaa_then,
            captures: Vec::new(),
            length: 1,
        },
    );
    let _ = emit_method_call(&mut m, b0, v_ifaa_prom, "then", vec![v_cb_ifaa]);

    let v_push_type = emit_str(&mut m, b0, "BACKGROUND");
    let v_cb_push = emit_val(
        &mut m,
        b0,
        Op::DefineFunc {
            env: EnvBase::Current,
            body: cb_push,
            captures: Vec::new(),
            length: 2,
        },
    );
    let _ = emit_method_call(
        &mut m,
        b0,
        v_push,
        "receiveMessage",
        vec![v_push_type, p0[2], v_cb_push],
    );

    emit_void(&mut m, b0, Op::Return { value: None });

    let rep = run_taint(&m, &ohos_preset());
    let hit_calls: Vec<InstId> = rep.hits.iter().map(|h| h.call).collect();

    for (label, expected_iid) in [
        ("Cipher.doFinal Promise", sink_crypto_promise),
        ("Cipher.doFinalSync", sink_crypto_sync),
        ("buffer.from.toString", sink_buffer),
        ("taskpool.Task worker formal 0", sink_task_worker),
        ("taskpool.execute(task).then", sink_task_exec),
        ("wifiManager.getLinkedInfo", sink_wifi),
        ("WaterFlow.onReachEnd", sink_waterflow),
        ("Web.onLoadIntercept", sink_web_intercept),
        ("ifaa.getAnonymousId", sink_ifaa),
        ("pushService.receiveMessage payload", sink_push_payload),
    ] {
        assert!(
            hit_calls.contains(&expected_iid),
            "missing sink hit for {label} ({expected_iid:?}); got {hit_calls:?}"
        );
    }

    assert!(
        !hit_calls.contains(&sink_is_buffer),
        "boolean buffer.isBuffer must NOT taint: {:?}",
        rep.hits
    );
    assert!(
        !hit_calls.contains(&sink_push_untainted_extra),
        "pushService.receiveMessage formal 1 must NOT be tainted: {:?}",
        rep.hits
    );
}

#[test]
fn linked_list_insert_lightweight_set_remove_and_encode_into_uint8array() {
    let (mut m, cid) = new_esm_module(&[
        ("@ohos.util.LinkedList", "default", "LinkedList"),
        ("@ohos.util.ArrayList", "default", "ArrayList"),
        ("@ohos.util.LightWeightSet", "default", "LightWeightSet"),
        ("@ohos.util", "default", "util"),
        ("@kit.PerformanceAnalysisKit", "hilog", "hilog"),
    ]);

    let (_, b0, _) = add_fn(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    let v_ll_ctor = emit_ext_import(&mut m, b0, 0);
    let v_al_ctor = emit_ext_import(&mut m, b0, 1);
    let v_lws_ctor = emit_ext_import(&mut m, b0, 2);
    let v_util = emit_ext_import(&mut m, b0, 3);
    let v_hilog = emit_ext_import(&mut m, b0, 4);

    let s_want = m.sym.intern(OhosSymbols::WANT_GLOBAL);
    let v_want = emit_val(
        &mut m,
        b0,
        Op::TryGetGlobal {
            name: s_want,
            default: None,
        },
    );
    let v_secret = emit_prop(&mut m, b0, v_want, "uri");
    let v_zero = emit_i32(&mut m, b0, 0);
    let v_clean = emit_str(&mut m, b0, "CLEAN_ELEM");

    // 1a) `LinkedList.insert(0, secret)` taints container -> `list.get(0)` hits sink.
    let v_ll_tainted = emit_val(
        &mut m,
        b0,
        Op::Call {
            callee: v_ll_ctor,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
    );
    let _ = emit_method_call(&mut m, b0, v_ll_tainted, "insert", vec![v_zero, v_secret]);
    let (v_ll_got_tainted, _) = emit_method_call(&mut m, b0, v_ll_tainted, "get", vec![v_zero]);
    let sink_ll_tainted = emit_hilog_info(&mut m, b0, v_hilog, v_ll_got_tainted);

    // 1b) `LinkedList.insert(secretIdx, cleanElem)` must NOT taint `list.get(0)`.
    let v_ll_clean = emit_val(
        &mut m,
        b0,
        Op::Call {
            callee: v_ll_ctor,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
    );
    let _ = emit_method_call(&mut m, b0, v_ll_clean, "insert", vec![v_secret, v_clean]);
    let (v_ll_got_clean, _) = emit_method_call(&mut m, b0, v_ll_clean, "get", vec![v_zero]);
    let sink_ll_clean_elem = emit_hilog_info(&mut m, b0, v_hilog, v_ll_got_clean);

    // 1c) `ArrayList.insert(secret, 0)` (item first, index second) still taints `ArrayList`,
    //     whereas `ArrayList.insert(cleanElem, secretIdx)` stays clean.
    let v_al_tainted = emit_val(
        &mut m,
        b0,
        Op::Call {
            callee: v_al_ctor,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
    );
    let _ = emit_method_call(&mut m, b0, v_al_tainted, "insert", vec![v_secret, v_zero]);
    let (v_al_got_tainted, _) =
        emit_method_call(&mut m, b0, v_al_tainted, "removeByIndex", vec![v_zero]);
    let sink_al_tainted = emit_hilog_info(&mut m, b0, v_hilog, v_al_got_tainted);

    let v_al_clean = emit_val(
        &mut m,
        b0,
        Op::Call {
            callee: v_al_ctor,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
    );
    let _ = emit_method_call(&mut m, b0, v_al_clean, "insert", vec![v_clean, v_secret]);
    let (v_al_got_clean, _) =
        emit_method_call(&mut m, b0, v_al_clean, "removeByIndex", vec![v_zero]);
    let sink_al_clean_elem = emit_hilog_info(&mut m, b0, v_hilog, v_al_got_clean);

    // 2) `@ohos.util.LightWeightSet.remove` propagates set element taint to return.
    let v_lws = emit_val(
        &mut m,
        b0,
        Op::Call {
            callee: v_lws_ctor,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
    );
    let _ = emit_method_call(&mut m, b0, v_lws, "add", vec![v_secret]);
    let v_probe = emit_str(&mut m, b0, "probe");
    let (v_removed, _) = emit_method_call(&mut m, b0, v_lws, "remove", vec![v_probe]);
    let sink_lws_remove = emit_hilog_info(&mut m, b0, v_hilog, v_removed);

    // 3) `@ohos.util.TextEncoder.encodeIntoUint8Array(secret, dest)` mutates `dest` (void return).
    let v_te_cls = emit_prop(&mut m, b0, v_util, "TextEncoder");
    let (v_te, _) = emit_method_call(&mut m, b0, v_te_cls, "create", Vec::new());
    let empty_shape = m.consts.push_array(Vec::new());
    let v_dest = emit_val(&mut m, b0, Op::AllocObject { shape: empty_shape });
    let (v_u8_ret, _) = emit_method_call(
        &mut m,
        b0,
        v_te,
        "encodeIntoUint8Array",
        vec![v_secret, v_dest],
    );
    let sink_u8_dest = emit_hilog_info(&mut m, b0, v_hilog, v_dest);
    let sink_u8_ret = emit_hilog_info(&mut m, b0, v_hilog, v_u8_ret);

    emit_void(&mut m, b0, Op::Return { value: None });

    let rep = run_taint(&m, &ohos_preset());
    let hit_calls: Vec<InstId> = rep.hits.iter().map(|h| h.call).collect();

    assert!(
        hit_calls.contains(&sink_ll_tainted),
        "LinkedList.insert(0, secret) -> get(0) must hit sink: {hit_calls:?}"
    );
    assert!(
        !hit_calls.contains(&sink_ll_clean_elem),
        "LinkedList.insert(secretIdx, cleanElem) must NOT taint get(0): {:?}",
        rep.hits
    );
    assert!(
        hit_calls.contains(&sink_al_tainted),
        "ArrayList.insert(secret, 0) must still taint ArrayList: {hit_calls:?}"
    );
    assert!(
        !hit_calls.contains(&sink_al_clean_elem),
        "ArrayList.insert(cleanElem, secretIdx) must NOT taint ArrayList: {:?}",
        rep.hits
    );
    assert!(
        hit_calls.contains(&sink_lws_remove),
        "LightWeightSet.remove must propagate set element taint to return: {hit_calls:?}"
    );
    assert!(
        hit_calls.contains(&sink_u8_dest),
        "TextEncoder.encodeIntoUint8Array(secret, dest) must taint dest: {hit_calls:?}"
    );
    assert!(
        !hit_calls.contains(&sink_u8_ret),
        "void TextEncoder.encodeIntoUint8Array return must NOT be tainted: {:?}",
        rep.hits
    );
}

#[test]
fn colliding_two_arg_promise_and_async_callback_overloads_kvstore_and_fs_open() {
    let (mut m, cid) = new_esm_module(&[
        (
            "@ohos.data.distributedKVStore",
            "default",
            "distributedKVStore",
        ),
        ("@ohos.file.fs", "default", "fs"),
        ("@kit.PerformanceAnalysisKit", "hilog", "hilog"),
    ]);

    // `kv.get(k, (err, v) => { hilog.info(0, "TAG", err); hilog.info(0, "TAG", v); })`
    let (cb_kv_async, b_kv_cb, p_kv_cb) =
        add_fn(&mut m, cid, "on_kv_get_cb", FunctionKind::Arrow, 5);
    let hilog_kv_cb = emit_ext_import(&mut m, b_kv_cb, 2);
    let sink_kv_cb_err = emit_hilog_info(&mut m, b_kv_cb, hilog_kv_cb, p_kv_cb[3]);
    let sink_kv_cb_val = emit_hilog_info(&mut m, b_kv_cb, hilog_kv_cb, p_kv_cb[4]);
    emit_void(&mut m, b_kv_cb, Op::Return { value: None });

    // `kv.get(devId, k).then(v => hilog.info(0, "TAG", v))`
    let (cb_kv_then, b_kv_then, p_kv_then) =
        add_fn(&mut m, cid, "on_kv_get_then", FunctionKind::Arrow, 4);
    let hilog_kv_then = emit_ext_import(&mut m, b_kv_then, 2);
    let sink_kv_then = emit_hilog_info(&mut m, b_kv_then, hilog_kv_then, p_kv_then[3]);
    emit_void(&mut m, b_kv_then, Op::Return { value: None });

    let (_, b0, _) = add_fn(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    let v_dkv = emit_ext_import(&mut m, b0, 0);
    let v_fs = emit_ext_import(&mut m, b0, 1);
    let v_hilog = emit_ext_import(&mut m, b0, 2);

    let s_want = m.sym.intern(OhosSymbols::WANT_GLOBAL);
    let v_want = emit_val(
        &mut m,
        b0,
        Op::TryGetGlobal {
            name: s_want,
            default: None,
        },
    );
    let v_secret = emit_prop(&mut m, b0, v_want, "uri");

    // 1) `DeviceKVStore.put(k, secret)` (inherited from `SingleKVStore`!) ->
    //    both 2-arg Promise `await kv.get(devId, k)` (and `.then`) AND 2-arg
    //    `AsyncCallback` `kv.get(k, (err, v) => ...)` report findings.
    let v_dkv_ctor = emit_prop(&mut m, b0, v_dkv, "DeviceKVStore");
    let v_kv = emit_val(
        &mut m,
        b0,
        Op::Call {
            callee: v_dkv_ctor,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
    );
    let v_dev = emit_str(&mut m, b0, "dev0");
    let v_key = emit_str(&mut m, b0, "tok");
    let (_, kv_put_iid) = emit_method_call(&mut m, b0, v_kv, "put", vec![v_key, v_secret]);

    let (v_kv_prom_await, _) = emit_method_call(&mut m, b0, v_kv, "get", vec![v_dev, v_key]);
    let v_kv_awaited = emit_val(
        &mut m,
        b0,
        Op::Await {
            value: v_kv_prom_await,
        },
    );
    let sink_kv_await = emit_hilog_info(&mut m, b0, v_hilog, v_kv_awaited);

    let (v_kv_prom_then, _) = emit_method_call(&mut m, b0, v_kv, "get", vec![v_dev, v_key]);
    let v_cb_kv_then = emit_val(
        &mut m,
        b0,
        Op::DefineFunc {
            env: EnvBase::Current,
            body: cb_kv_then,
            captures: Vec::new(),
            length: 1,
        },
    );
    let _ = emit_method_call(&mut m, b0, v_kv_prom_then, "then", vec![v_cb_kv_then]);

    let v_cb_kv_async = emit_val(
        &mut m,
        b0,
        Op::DefineFunc {
            env: EnvBase::Current,
            body: cb_kv_async,
            captures: Vec::new(),
            length: 2,
        },
    );
    let _ = emit_method_call(&mut m, b0, v_kv, "get", vec![v_key, v_cb_kv_async]);

    // 2) `@ohos.file.fs.open(taintedPath, mode)` (2-arg Promise) propagates `taintedPath`
    //    onto its returned `Promise<File>` / awaited `File`.
    let v_mode = emit_i32(&mut m, b0, 0);
    let (v_fs_prom, _) = emit_method_call(&mut m, b0, v_fs, "open", vec![v_secret, v_mode]);
    let sink_fs_open_prom = emit_hilog_info(&mut m, b0, v_hilog, v_fs_prom);
    let v_fs_file = emit_val(&mut m, b0, Op::Await { value: v_fs_prom });
    let sink_fs_open_await = emit_hilog_info(&mut m, b0, v_hilog, v_fs_file);

    emit_void(&mut m, b0, Op::Return { value: None });

    let rep = run_taint(&m, &ohos_preset());
    let hit_calls: Vec<InstId> = rep.hits.iter().map(|h| h.call).collect();

    assert!(
        rep.summaries_applied.contains(&(
            kv_put_iid,
            "@ohos.data.distributedKVStore.DeviceKVStore.put".to_owned(),
        )),
        "expected inherited DeviceKVStore.put summary application: {:?}",
        rep.summaries_applied
    );
    assert!(
        hit_calls.contains(&sink_kv_await),
        "expected 2-arg Promise `await kv.get(devId, k)` sink hit: {hit_calls:?}"
    );
    assert!(
        hit_calls.contains(&sink_kv_then),
        "expected 2-arg Promise `kv.get(devId, k).then(...)` sink hit: {hit_calls:?}"
    );
    assert!(
        hit_calls.contains(&sink_kv_cb_val),
        "expected 2-arg AsyncCallback `kv.get(k, (err, v) => ...)` formal 1 sink hit: {hit_calls:?}"
    );
    assert!(
        !hit_calls.contains(&sink_kv_cb_err),
        "2-arg AsyncCallback formal 0 (`err`) must NOT be tainted: {:?}",
        rep.hits
    );
    assert!(
        hit_calls.contains(&sink_fs_open_prom) && hit_calls.contains(&sink_fs_open_await),
        "2-arg Promise fs.open(taintedPath, mode) must propagate taintedPath to return: {hit_calls:?}"
    );
}

#[test]
fn builtin_summaries_false_preserves_viewpu_button_and_arraylist_catalog_summaries() {
    let (mut m, cid) = new_esm_module(&[
        ("@ohos.util.ArrayList", "default", "ArrayList"),
        ("@kit.PerformanceAnalysisKit", "hilog", "hilog"),
    ]);

    // `list.forEach(x => hilog.info(0, "TAG", x))`
    let (cb_foreach, b_fe, p_fe) = add_fn(&mut m, cid, "on_list_item", FunctionKind::Arrow, 4);
    let hilog_fe = emit_ext_import(&mut m, b_fe, 1);
    let sink_foreach = emit_hilog_info(&mut m, b_fe, hilog_fe, p_fe[3]);
    emit_void(&mut m, b_fe, Op::Return { value: None });

    // `Button.onClick(() => { const list = new ArrayList(); list.add(secret); ... })`
    let (cb_click, b_clk, _) = add_fn(&mut m, cid, "on_btn_click", FunctionKind::Arrow, 3);
    let v_al_ctor = emit_ext_import(&mut m, b_clk, 0);
    let hilog_clk = emit_ext_import(&mut m, b_clk, 1);
    let sec_clk = emit_val(
        &mut m,
        b_clk,
        Op::GetLexVar {
            env: EnvBase::Current,
            level: 0,
            slot: 0,
            kind: LexEnvKind::Plain,
        },
    );
    let v_list = emit_val(
        &mut m,
        b_clk,
        Op::Call {
            callee: v_al_ctor,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
    );
    let (_, al_add_iid) = emit_method_call(&mut m, b_clk, v_list, "add", vec![sec_clk]);
    let (v_empty, al_empty_iid) = emit_method_call(&mut m, b_clk, v_list, "isEmpty", Vec::new());
    let sink_is_empty = emit_hilog_info(&mut m, b_clk, hilog_clk, v_empty);
    let v_cb_fe = emit_val(
        &mut m,
        b_clk,
        Op::DefineFunc {
            env: EnvBase::Current,
            body: cb_foreach,
            captures: Vec::new(),
            length: 1,
        },
    );
    let (_, al_foreach_iid) = emit_method_call(&mut m, b_clk, v_list, "forEach", vec![v_cb_fe]);
    emit_void(&mut m, b_clk, Op::Return { value: None });

    // `(elmtId, isInitialRender) => { Button.onClick(cb_click); }`
    let (cb_render, b_rnd, _) = add_fn(&mut m, cid, "render_btn", FunctionKind::Arrow, 5);
    let s_button = m.sym.intern("Button");
    let v_btn_in_rnd = emit_val(
        &mut m,
        b_rnd,
        Op::TryGetGlobal {
            name: s_button,
            default: None,
        },
    );
    let v_cb_click = emit_val(
        &mut m,
        b_rnd,
        Op::DefineFunc {
            env: EnvBase::Current,
            body: cb_click,
            captures: Vec::new(),
            length: 0,
        },
    );
    let _ = emit_method_call(&mut m, b_rnd, v_btn_in_rnd, "onClick", vec![v_cb_click]);
    emit_void(&mut m, b_rnd, Op::Return { value: None });

    let (_, b0, p0) = add_fn(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    let _ = emit_val(
        &mut m,
        b0,
        Op::NewLexEnv {
            parent: EnvBase::Current,
            num_vars: 1,
            kind: LexEnvKind::Plain,
        },
    );
    let s_want = m.sym.intern(OhosSymbols::WANT_GLOBAL);
    let v_want = emit_val(
        &mut m,
        b0,
        Op::TryGetGlobal {
            name: s_want,
            default: None,
        },
    );
    let v_secret = emit_prop(&mut m, b0, v_want, "uri");
    emit_void(
        &mut m,
        b0,
        Op::PutLexVar {
            env: EnvBase::Current,
            level: 0,
            slot: 0,
            value: v_secret,
            kind: LexEnvKind::Plain,
        },
    );
    let v_btn_glob = emit_val(
        &mut m,
        b0,
        Op::TryGetGlobal {
            name: s_button,
            default: None,
        },
    );
    let v_cb_render = emit_val(
        &mut m,
        b0,
        Op::DefineFunc {
            env: EnvBase::Current,
            body: cb_render,
            captures: Vec::new(),
            length: 2,
        },
    );
    let (_, obs_iid) = emit_method_call(
        &mut m,
        b0,
        p0[2],
        "observeComponentCreation2",
        vec![v_cb_render, v_btn_glob],
    );
    emit_void(&mut m, b0, Op::Return { value: None });

    let mut cfg = ohos_preset();
    cfg.builtin_summaries = false;
    let rep = run_taint(&m, &cfg);
    let hit_calls: Vec<InstId> = rep.hits.iter().map(|h| h.call).collect();

    for expected_summary in [
        (obs_iid, "ViewPU.observeComponentCreation2"),
        (al_add_iid, "@ohos.util.ArrayList.add"),
        (al_empty_iid, "@ohos.util.ArrayList.isEmpty"),
        (al_foreach_iid, "@ohos.util.ArrayList.forEach"),
    ] {
        assert!(
            rep.summaries_applied
                .contains(&(expected_summary.0, expected_summary.1.to_owned())),
            "missing framework summary {:?} with builtin_summaries=false; got {:?}",
            expected_summary,
            rep.summaries_applied
        );
    }
    assert!(
        hit_calls.contains(&sink_foreach),
        "expected ViewPU.observeComponentCreation2 -> Button.onClick -> ArrayList.forEach sink hit with builtin_summaries=false: {hit_calls:?}"
    );
    assert!(
        !hit_calls.contains(&sink_is_empty),
        "ArrayList.isEmpty must remain clean with builtin_summaries=false: {:?}",
        rep.hits
    );
}

#[test]
fn create_watcher_none_payload_slot_and_taskpool_execute_direct_worker_args() {
    let (mut m, cid) = new_esm_module(&[
        ("@ohos.file.fs", "default", "fs"),
        ("@ohos.taskpool", "default", "taskpool"),
        ("@kit.PerformanceAnalysisKit", "hilog", "hilog"),
    ]);

    // 1) Listener callback for `fs.createWatcher(path, events, (watchEvent) => ...)`:
    //    `watchEvent.start()` must NOT misbind `watchEvent` (`p_wc[3]`) to `@ohos.file.fs.Watcher`!
    let (cb_watcher, b_wc, p_wc) = add_fn(&mut m, cid, "on_watch_event", FunctionKind::Arrow, 4);
    let ev_start_callee = emit_prop(&mut m, b_wc, p_wc[3], "start");
    let _ = emit_val(
        &mut m,
        b_wc,
        Op::Call {
            callee: ev_start_callee,
            this: Some(p_wc[3]),
            args: Vec::new(),
            kind: CallKind::Direct,
        },
    );
    let sec_wc = emit_val(
        &mut m,
        b_wc,
        Op::GetLexVar {
            env: EnvBase::Current,
            level: 0,
            slot: 0,
            kind: LexEnvKind::Plain,
        },
    );
    let hilog_wc = emit_ext_import(&mut m, b_wc, 2);
    let sink_watcher_cb = emit_hilog_info(&mut m, b_wc, hilog_wc, sec_wc);
    emit_void(&mut m, b_wc, Op::Return { value: None });

    // 2) 1-arg `taskpool.execute(worker1)` spawns `worker1` directly.
    let (worker1_fn, b_w1, _) = add_fn(&mut m, cid, "tp_worker_1arg", FunctionKind::Function, 3);
    let sec_w1 = emit_val(
        &mut m,
        b_w1,
        Op::GetLexVar {
            env: EnvBase::Current,
            level: 0,
            slot: 0,
            kind: LexEnvKind::Plain,
        },
    );
    let hilog_w1 = emit_ext_import(&mut m, b_w1, 2);
    let sink_tp_1arg = emit_hilog_info(&mut m, b_w1, hilog_w1, sec_w1);
    emit_void(&mut m, b_w1, Op::Return { value: None });

    // 3) 3-arg `taskpool.execute(worker3, clean0, tainted1)` taints `worker3` formal 1
    //    (`p_w3[4]`) without tainting formal 0 (`p_w3[3]`).
    let (worker3_fn, b_w3, p_w3) = add_fn(&mut m, cid, "tp_worker_args", FunctionKind::Function, 5);
    let hilog_w3 = emit_ext_import(&mut m, b_w3, 2);
    let sink_tp_formal0 = emit_hilog_info(&mut m, b_w3, hilog_w3, p_w3[3]);
    let sink_tp_formal1 = emit_hilog_info(&mut m, b_w3, hilog_w3, p_w3[4]);
    emit_void(&mut m, b_w3, Op::Return { value: None });

    let (main_fn, b0, _) = add_fn(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    let _ = emit_val(
        &mut m,
        b0,
        Op::NewLexEnv {
            parent: EnvBase::Current,
            num_vars: 1,
            kind: LexEnvKind::Plain,
        },
    );
    let v_fs = emit_ext_import(&mut m, b0, 0);
    let v_tp = emit_ext_import(&mut m, b0, 1);

    let s_want = m.sym.intern(OhosSymbols::WANT_GLOBAL);
    let v_want = emit_val(
        &mut m,
        b0,
        Op::TryGetGlobal {
            name: s_want,
            default: None,
        },
    );
    let v_secret = emit_prop(&mut m, b0, v_want, "uri");
    emit_void(
        &mut m,
        b0,
        Op::PutLexVar {
            env: EnvBase::Current,
            level: 0,
            slot: 0,
            value: v_secret,
            kind: LexEnvKind::Plain,
        },
    );

    let v_watch_path = emit_str(&mut m, b0, "/data/storage/el2/base/files");
    let v_events = emit_i32(&mut m, b0, 1);
    let v_cb_watcher = emit_val(
        &mut m,
        b0,
        Op::DefineFunc {
            env: EnvBase::Current,
            body: cb_watcher,
            captures: Vec::new(),
            length: 1,
        },
    );
    let (v_watcher, _) = emit_method_call(
        &mut m,
        b0,
        v_fs,
        "createWatcher",
        vec![v_watch_path, v_events, v_cb_watcher],
    );
    let w_start_callee = emit_prop(&mut m, b0, v_watcher, "start");
    let _ = emit_val(
        &mut m,
        b0,
        Op::Call {
            callee: w_start_callee,
            this: Some(v_watcher),
            args: Vec::new(),
            kind: CallKind::Direct,
        },
    );

    let v_worker1 = emit_val(
        &mut m,
        b0,
        Op::DefineFunc {
            env: EnvBase::Current,
            body: worker1_fn,
            captures: Vec::new(),
            length: 0,
        },
    );
    let _ = emit_method_call(&mut m, b0, v_tp, "execute", vec![v_worker1]);

    let v_worker3 = emit_val(
        &mut m,
        b0,
        Op::DefineFunc {
            env: EnvBase::Current,
            body: worker3_fn,
            captures: Vec::new(),
            length: 2,
        },
    );
    let v_clean0 = emit_str(&mut m, b0, "CLEAN_ARG0");
    let _ = emit_method_call(
        &mut m,
        b0,
        v_tp,
        "execute",
        vec![v_worker3, v_clean0, v_secret],
    );

    emit_void(&mut m, b0, Op::Return { value: None });

    // Direct name-resolution proof that `createWatcher` return binds `@ohos.file.fs.Watcher`
    // while `CallbackPayloadSlot::None` prevents misbinding `watchEvent` (`p_wc[3]`).
    {
        let links = ModuleLinkTable::build_with_policy(&m, None, OHOS_SPECIFIER_POLICY);
        let ps = ClassPropStores::build(&m);
        let w_cands = callee_name_candidates_indexed_with_rules(
            &m,
            &links,
            Some(&ps),
            Some(&OhosNameRules),
            main_fn,
            w_start_callee,
        );
        assert!(
            w_cands.iter().any(|c| c == "@ohos.file.fs.Watcher.start"),
            "expected fs.createWatcher return handle to bind @ohos.file.fs.Watcher.start, got {w_cands:?}"
        );
        let ev_cands = callee_name_candidates_indexed_with_rules(
            &m,
            &links,
            Some(&ps),
            Some(&OhosNameRules),
            cb_watcher,
            ev_start_callee,
        );
        assert!(
            !ev_cands.iter().any(|c| c == "@ohos.file.fs.Watcher.start"),
            "CallbackPayloadSlot::None on fs.createWatcher must NOT misbind WatchEvent param to @ohos.file.fs.Watcher: {ev_cands:?}"
        );
    }

    let rep = run_taint(&m, &ohos_preset());
    let hit_calls: Vec<InstId> = rep.hits.iter().map(|h| h.call).collect();

    assert!(
        hit_calls.contains(&sink_watcher_cb),
        "fs.createWatcher listener callback must still be spawned: {hit_calls:?}"
    );
    assert!(
        hit_calls.contains(&sink_tp_1arg),
        "1-arg taskpool.execute(workerFn) must spawn workerFn: {hit_calls:?}"
    );
    assert!(
        hit_calls.contains(&sink_tp_formal1),
        "taskpool.execute(workerFn, clean0, tainted1) must taint formal 1: {hit_calls:?}"
    );
    assert!(
        !hit_calls.contains(&sink_tp_formal0),
        "taskpool.execute(workerFn, clean0, tainted1) must NOT taint formal 0: {:?}",
        rep.hits
    );
}
