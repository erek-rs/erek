//! Hermetic L1 integration tests for ArkTS 1.2 (`Dialect::StaticArkTS`) support in
//! `erek-model-ohos` (`#67`):
//! - OpenHarmony SDK & `@kit.*` static descriptor name rules (`OhosNameRules`,
//!   `OhosBridgeHostNameRules`);
//! - `std.interop.ESValue` & `std.interop.js.*` built-in framework summaries;
//! - Pure Static 1.2 taint with CHA/PTA virtual dispatch narrowing & sibling
//!   negative control;
//! - Static `UIAbility` & ArkUI `@Entry @Component` lifecycle discovery and
//!   exact-arity harness synthesis (`erek_ir::verify_module`-clean);
//! - Bidirectional 1.1 ↔ 1.2 interop bridging (`ESValue.load` + `NewArray` /
//!   `StoreElem` varargs `invokeMethod`, 2-step `getProperty` + `invoke`,
//!   dynamic ES `import` & `Panda.getClass` -> static `ETSGLOBAL` / class
//!   constructors & methods);
//! - Cross-dialect `AppStorage` / `InteropAppStorage` channel bridging.

use erek_analysis::bridge::AnalysisPlatform;
use erek_analysis::module_link::ModuleLinkTable;
use erek_ir::consts::{Const, ConstView};
use erek_ir::function::{Block, Edge, EdgeKind, FunctionData, Inst, Value, ValueDef};
use erek_ir::id::{BlockId, ClassId, FieldId, FuncId, InstId, ModuleRecordId, ValueId};
use erek_ir::module::{
    Annotation, ClassData, ClassRole, Dialect, EsModule, ExportDecl, FieldData, FuncRole,
    FunctionKind, ImportDecl, Modifiers, Module, ModuleRecord, ModuleRecordKind, ModuleRequest,
    Signature, SourceLang,
};
use erek_ir::op::{CallKind, EnvBase, ModuleVarKind, Op, StaticElemTy};
use erek_ir::ty::{StaticTy, Ty};
use erek_ir::verify_module;
use erek_model_ohos::{
    OhosAnalysisModel, OhosBridgeHostNameRules, OhosNameRules, apply_ohos_preset,
    ohos_platform_model, ohos_preset, ohos_summaries,
};
use erek_taint::driver::{SinkSpec, SourceSpec, TaintConfig, run_taint};
use erek_taint::platform::PlatformNameRules;

// ── Hermetic IR Builders ──────────────────────────────────────────────────────

fn assert_verifies_clean(m: &Module, label: &str) {
    let rep = verify_module(m);
    assert!(
        rep.errors.is_empty(),
        "{label} failed IR verification: {:?}",
        rep.errors
    );
}

fn add_static_class(
    m: &mut Module,
    descriptor: &str,
    short_name: &str,
    modifiers: Modifiers,
    super_class: Option<ClassId>,
) -> ClassId {
    let cid = ClassId::new(m.classes.len() as u32);
    let desc_sym = m.sym.intern(descriptor);
    let name_sym = m.sym.intern(short_name);
    let mut cls = ClassData::new(desc_sym, name_sym);
    cls.modifiers = modifiers;
    cls.role = ClassRole::Normal;
    cls.super_class = super_class;
    cls.source_lang = SourceLang::ArkTS;
    m.classes.push(cls);
    cid
}

fn add_field(m: &mut Module, cid: ClassId, name: &str, ty: Ty, modifiers: Modifiers) -> FieldId {
    let fid = FieldId::new(m.classes[cid.index()].fields.len() as u32);
    let name_sym = m.sym.intern(name);
    m.classes[cid.index()].fields.push(FieldData {
        name: name_sym,
        ty,
        modifiers,
        initial_value: None,
        annotations: Vec::new(),
    });
    fid
}

fn add_static_fn(
    m: &mut Module,
    cid: ClassId,
    name: &str,
    kind: FunctionKind,
    modifiers: Modifiers,
    explicit_arity: usize,
    return_ty: Option<Ty>,
) -> (FuncId, Option<BlockId>, Vec<ValueId>) {
    let fid = FuncId::new(m.functions.len() as u32);
    let name_sym = m.sym.intern(name);
    let mut fd = FunctionData::with_dialect_and_modifiers(
        cid,
        name_sym,
        kind,
        Dialect::StaticArkTS,
        modifiers,
    );
    if matches!(name, "<cctor>" | "_cctor_") && modifiers.contains(Modifiers::STATIC) {
        fd.role = FuncRole::ClassStaticInit;
    }
    let has_this = !modifiers.contains(Modifiers::STATIC);
    let total_params = usize::from(has_this) + explicit_arity;
    let mut params = Vec::with_capacity(total_params);
    for i in 0..total_params {
        let vid = ValueId::new(m.values.len() as u32);
        let ty = if has_this && i == 0 {
            Ty::Static(StaticTy::Reference(cid))
        } else {
            Ty::Any
        };
        m.values.push(Value {
            def: ValueDef::Param(i as u16),
            ty,
        });
        params.push(vid);
    }
    fd.params = params.clone();
    fd.sig = Some(Signature {
        return_ty,
        param_tys: vec![Ty::Any; explicit_arity],
    });

    let bodyless = modifiers.intersects(
        Modifiers::EXTERNAL
            .union(Modifiers::NATIVE)
            .union(Modifiers::ABSTRACT),
    );
    let bid = if bodyless {
        None
    } else {
        let b = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        fd.blocks.push(b);
        Some(b)
    };
    m.functions.push(fd);
    m.classes[cid.index()].methods.push(fid);
    (fid, bid, params)
}

fn add_dynamic_esm_class(
    m: &mut Module,
    descriptor: &str,
    record_path: &str,
    esm: EsModule,
) -> (ClassId, FuncId, BlockId) {
    let cid = ClassId::new(m.classes.len() as u32);
    let rid = ModuleRecordId::new(m.module_records.len() as u32);
    let desc_sym = m.sym.intern(descriptor);
    let name_sym = m.sym.intern(record_path);
    let mut cls = ClassData::new(desc_sym, name_sym);
    cls.modifiers = Modifiers::PUBLIC;
    cls.role = ClassRole::ModuleRecord;
    cls.module_record = Some(rid);
    cls.source_lang = SourceLang::ArkTS;
    m.classes.push(cls);
    let (init_fid, init_bid, _) = add_dynamic_fn(m, cid, "func_main_0", FunctionKind::Function, 0);
    m.functions[init_fid.index()].role = FuncRole::ModuleInit;
    m.module_records.push(ModuleRecord {
        name: name_sym,
        owner_class: Some(cid),
        entry_func: Some(init_fid),
        kind: ModuleRecordKind::Esm(esm),
    });
    (cid, init_fid, init_bid)
}

fn add_dynamic_fn(
    m: &mut Module,
    cid: ClassId,
    name: &str,
    kind: FunctionKind,
    explicit_arity: usize,
) -> (FuncId, BlockId, Vec<ValueId>) {
    let fid = FuncId::new(m.functions.len() as u32);
    let name_sym = m.sym.intern(name);
    let mut fd = FunctionData::new(cid, name_sym, kind);
    fd.modifiers = Modifiers::PUBLIC.union(Modifiers::STATIC);
    let bid = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    fd.blocks.push(bid);
    let total_params = 3 + explicit_arity;
    let mut params = Vec::with_capacity(total_params);
    for i in 0..total_params {
        let vid = ValueId::new(m.values.len() as u32);
        m.values.push(Value {
            def: ValueDef::Param(i as u16),
            ty: Ty::Any,
        });
        params.push(vid);
    }
    fd.params = params.clone();
    m.functions.push(fd);
    m.classes[cid.index()].methods.push(fid);
    (fid, bid, params)
}

fn emit_val_ty(m: &mut Module, b: BlockId, op: Op, ty: Ty) -> ValueId {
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
    m.blocks[b.index()].insts.push(iid);
    vid
}

fn emit_val(m: &mut Module, b: BlockId, op: Op) -> ValueId {
    emit_val_ty(m, b, op, Ty::Any)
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

// ── 1. Static SDK & @kit.* Name Rules + Framework Summaries + Pure 1.2 Taint ─

#[test]
fn static_sdk_and_kit_name_rules_cover_ohos_and_bridge_host_models() {
    for rules in [
        &OhosNameRules as &dyn PlatformNameRules,
        &OhosBridgeHostNameRules as &dyn PlatformNameRules,
    ] {
        let collect = |desc: &str, method: &str, is_static: bool| -> Vec<String> {
            let mut out = Vec::new();
            rules.static_callee_candidates(desc, method, is_static, false, &mut out);
            out
        };

        let http_create = collect("L@ohos/net/http/ETSGLOBAL;", "createHttp", true);
        assert!(
            http_create.iter().any(|c| c == "@ohos.net.http.createHttp"),
            "expected @ohos.net.http.createHttp in {http_create:?}"
        );

        let http_req = collect("L@ohos/net/http/HttpRequest;", "request", false);
        assert!(
            http_req
                .iter()
                .any(|c| c == "@ohos.net.http.HttpRequest.request"),
            "expected full class path in {http_req:?}"
        );
        assert!(
            http_req.iter().any(|c| c == "@ohos.net.http.request"),
            "expected module-collapsed alias in {http_req:?}"
        );

        let prefs_put = collect("L@ohos/data/preferences/Preferences;", "put", false);
        assert!(
            prefs_put
                .iter()
                .any(|c| c == "@ohos.data.preferences.Preferences.put"),
            "expected Preferences.put in {prefs_put:?}"
        );
        assert!(
            prefs_put.iter().any(|c| c == "@ohos.data.preferences.put"),
            "expected collapsed preferences.put in {prefs_put:?}"
        );

        let webview_load = collect("L@ohos/web/webview/WebviewController;", "loadUrl", false);
        assert!(
            webview_load
                .iter()
                .any(|c| c == "@ohos.web.webview.WebviewController.loadUrl"),
            "expected WebviewController.loadUrl in {webview_load:?}"
        );
        assert!(
            webview_load
                .iter()
                .any(|c| c == "@ohos.web.webview.loadUrl"),
            "expected collapsed webview.loadUrl in {webview_load:?}"
        );

        let kit_http = collect("L@kit/NetworkKit/http;", "createHttp", true);
        assert!(
            kit_http.iter().any(|c| c == "@ohos.net.http.createHttp"),
            "expected @kit.NetworkKit -> @ohos.net.http.createHttp in {kit_http:?}"
        );

        let ui_ctx = collect(
            "L@ohos/app/ability/common/UIAbilityContext;",
            "startAbility",
            false,
        );
        assert!(
            ui_ctx.iter().any(|c| c == "UIAbilityContext.startAbility"),
            "expected UIAbilityContext.startAbility in {ui_ctx:?}"
        );
        assert!(
            ui_ctx
                .iter()
                .any(|c| c == "@ohos.app.ability.common.UIAbilityContext.startAbility"),
            "expected full UIAbilityContext path in {ui_ctx:?}"
        );

        let sim = collect(
            "Lohos/telephony/sim/ETSGLOBAL;",
            "getSimTelephoneNumber",
            true,
        );
        assert!(
            sim.iter()
                .any(|c| c == "@ohos.telephony.sim.getSimTelephoneNumber"),
            "expected ohos/ -> @ohos.telephony.sim.getSimTelephoneNumber in {sim:?}"
        );
    }
}

#[test]
fn esvalue_and_jsruntime_summaries_are_registered_under_qualified_and_short_names() {
    let model = ohos_platform_model();
    for name in [
        "std.interop.ESValue.wrap",
        "ESValue.wrap",
        "std.interop.ESValue.wrapString",
        "ESValue.wrapString",
        "std.interop.ESValue.unwrap",
        "ESValue.unwrap",
        "std.interop.ESValue.toString",
        "ESValue.toString",
        "std.interop.ESValue.toNumber",
        "ESValue.toNumber",
        "std.interop.ESValue.toBoolean",
        "ESValue.toBoolean",
        "std.interop.ESValue.getProperty",
        "ESValue.getProperty",
        "std.interop.ESValue.setProperty",
        "ESValue.setProperty",
        "std.interop.ESValue.invokeMethod",
        "ESValue.invokeMethod",
        "std.interop.ESValue.invoke",
        "ESValue.invoke",
        "std.interop.js.JSRuntime.newJSValueString",
        "JSRuntime.newJSValueString",
        "std.interop.js.JSRuntime.newJSValueInt32",
        "JSRuntime.newJSValueInt32",
        "std.interop.js.JSRuntime.getValueString",
        "JSRuntime.getValueString",
        "std.interop.js.JSRuntime.getPropertyString",
        "JSRuntime.getPropertyString",
        "std.interop.js.JSRuntime.setPropertyString",
        "JSRuntime.setPropertyString",
        "std.interop.js.JSRuntime.invoke",
        "JSRuntime.invoke",
        "std.interop.js.DynamicFunction.fromJSFunction",
        "DynamicFunction.fromJSFunction",
        "std.interop.js.DynamicFunction.invoke",
        "DynamicFunction.invoke",
        "std.interop.js.InteropTransferHelper.transferArrayBufferToDynamic",
        "InteropTransferHelper.transferCustomObject",
    ] {
        assert!(
            model.lookup_framework_summary(name, 2).is_some(),
            "missing built-in interop summary for {name}"
        );
    }

    let to_num = model
        .lookup_framework_summary("std.interop.ESValue.toNumber", 0)
        .expect("ESValue.toNumber summary");
    assert!(
        to_num.returns_primitive,
        "ESValue.toNumber must mark returns_primitive"
    );
    for prim_str_name in [
        "std.interop.ESValue.toString",
        "std.interop.js.ESValue.toString",
        "std.interop.esvalue.ESValue.toString",
        "ESValue.toString",
        "std.interop.js.JSRuntime.getValueString",
        "JSRuntime.getValueString",
        "std.interop.js.JSRuntime.getPropertyString",
        "JSRuntime.getPropertyString",
    ] {
        let sum = model
            .lookup_framework_summary(prim_str_name, 1)
            .unwrap_or_else(|| panic!("missing summary for {prim_str_name}"));
        assert!(
            sum.returns_primitive,
            "{prim_str_name} must mark returns_primitive matching erek-taint"
        );
    }

    let inv_method = model
        .lookup_framework_summary("std.interop.ESValue.invokeMethod", 3)
        .expect("ESValue.invokeMethod summary");
    assert!(
        inv_method
            .flows
            .iter()
            .any(|f| f.from == erek_taint::Endpoint::Base && f.to == erek_taint::Endpoint::Return)
            && inv_method.flows.iter().any(|f| {
                f.from == erek_taint::Endpoint::AnyParamFrom(1)
                    && f.to == erek_taint::Endpoint::Return
            })
            && !inv_method
                .flows
                .iter()
                .any(|f| f.from == erek_taint::Endpoint::AnyParamFrom(0)),
        "ESValue.invokeMethod must propagate Base + AnyParamFrom(1) (skipping method-name arg0), got {:?}",
        inv_method.flows
    );
    assert!(
        ohos_summaries()
            .iter()
            .any(|rule| rule.name == "std.interop.ESValue.wrapString")
    );
}

#[test]
fn pure_static_arkts_sdk_taint_narrows_callvirt_and_isolates_sibling_subclass() {
    let mut m = Module::with_dialect(Dialect::StaticArkTS);

    // External SDK source: Lohos/telephony/sim/ETSGLOBAL;::getSimTelephoneNumber
    // (maps to built-in ohos_preset source `@ohos.telephony.sim.getSimTelephoneNumber`).
    let sim_cls = add_static_class(
        &mut m,
        "Lohos/telephony/sim/ETSGLOBAL;",
        "ETSGLOBAL",
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        None,
    );
    let (get_phone_fid, _, _) = add_static_fn(
        &mut m,
        sim_cls,
        "getSimTelephoneNumber",
        FunctionKind::Function,
        Modifiers::PUBLIC
            .union(Modifiers::STATIC)
            .union(Modifiers::EXTERNAL),
        1,
        Some(Ty::Any),
    );

    // External SDK sinks:
    // 1) L@ohos/web/webview/WebviewController;::loadUrl (real sink hit)
    // 2) L@ohos/data/preferences/Preferences;::putSync (sibling negative control)
    let webview_cls = add_static_class(
        &mut m,
        "L@ohos/web/webview/WebviewController;",
        "WebviewController",
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        None,
    );
    let (load_url_fid, _, _) = add_static_fn(
        &mut m,
        webview_cls,
        "loadUrl",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        1,
        Some(Ty::Static(StaticTy::Void)),
    );

    let prefs_cls = add_static_class(
        &mut m,
        "L@ohos/data/preferences/Preferences;",
        "Preferences",
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        None,
    );
    let (put_sync_fid, _, _) = add_static_fn(
        &mut m,
        prefs_cls,
        "putSync",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        2,
        Some(Ty::Static(StaticTy::Void)),
    );

    // BaseSender -> { WebSender (instantiated with secret), PrefsSender (sibling control) }
    let base_cls = add_static_class(
        &mut m,
        "Lapp/BaseSender;",
        "BaseSender",
        Modifiers::PUBLIC,
        None,
    );
    let (base_deliver_fid, Some(base_b), _) = add_static_fn(
        &mut m,
        base_cls,
        "deliver",
        FunctionKind::Function,
        Modifiers::PUBLIC,
        0,
        Some(Ty::Static(StaticTy::Void)),
    ) else {
        panic!("expected body block");
    };
    emit_void(&mut m, base_b, Op::Return { value: None });

    // WebSender extends BaseSender
    let web_sender_cls = add_static_class(
        &mut m,
        "Lapp/WebSender;",
        "WebSender",
        Modifiers::PUBLIC,
        Some(base_cls),
    );
    let payload_field = add_field(
        &mut m,
        web_sender_cls,
        "payload",
        Ty::Any,
        Modifiers::PUBLIC,
    );
    let ctrl_field = add_field(
        &mut m,
        web_sender_cls,
        "ctrl",
        Ty::Static(StaticTy::Reference(webview_cls)),
        Modifiers::PUBLIC,
    );
    let (web_ctor_fid, Some(wctor_b), wctor_p) = add_static_fn(
        &mut m,
        web_sender_cls,
        "<ctor>",
        FunctionKind::Constructor,
        Modifiers::PUBLIC,
        2,
        Some(Ty::Static(StaticTy::Void)),
    ) else {
        panic!("expected body block");
    };
    emit_void(
        &mut m,
        wctor_b,
        Op::StoreField {
            obj: wctor_p[0],
            class: web_sender_cls,
            field: payload_field,
            val: wctor_p[1],
        },
    );
    emit_void(
        &mut m,
        wctor_b,
        Op::StoreField {
            obj: wctor_p[0],
            class: web_sender_cls,
            field: ctrl_field,
            val: wctor_p[2],
        },
    );
    emit_void(&mut m, wctor_b, Op::Return { value: None });

    let (_, Some(wdel_b), wdel_p) = add_static_fn(
        &mut m,
        web_sender_cls,
        "deliver",
        FunctionKind::Function,
        Modifiers::PUBLIC,
        0,
        Some(Ty::Static(StaticTy::Void)),
    ) else {
        panic!("expected body block");
    };
    let loaded_url = emit_val(
        &mut m,
        wdel_b,
        Op::LoadField {
            obj: wdel_p[0],
            class: web_sender_cls,
            field: payload_field,
        },
    );
    let loaded_ctrl = emit_val_ty(
        &mut m,
        wdel_b,
        Op::LoadField {
            obj: wdel_p[0],
            class: web_sender_cls,
            field: ctrl_field,
        },
        Ty::Static(StaticTy::Reference(webview_cls)),
    );
    let _ = emit_val(
        &mut m,
        wdel_b,
        Op::CallVirt {
            callee: load_url_fid,
            receiver: loaded_ctrl,
            args: Box::new([loaded_url]),
        },
    );
    emit_void(&mut m, wdel_b, Op::Return { value: None });

    // Sibling PrefsSender extends BaseSender (never receives tainted phone number!)
    let prefs_sender_cls = add_static_class(
        &mut m,
        "Lapp/PrefsSender;",
        "PrefsSender",
        Modifiers::PUBLIC,
        Some(base_cls),
    );
    let benign_field = add_field(&mut m, prefs_sender_cls, "msg", Ty::Any, Modifiers::PUBLIC);
    let prefs_ref_field = add_field(
        &mut m,
        prefs_sender_cls,
        "prefs",
        Ty::Static(StaticTy::Reference(prefs_cls)),
        Modifiers::PUBLIC,
    );
    let (_, Some(pdel_b), pdel_p) = add_static_fn(
        &mut m,
        prefs_sender_cls,
        "deliver",
        FunctionKind::Function,
        Modifiers::PUBLIC,
        0,
        Some(Ty::Static(StaticTy::Void)),
    ) else {
        panic!("expected body block");
    };
    let benign_val = emit_val(
        &mut m,
        pdel_b,
        Op::LoadField {
            obj: pdel_p[0],
            class: prefs_sender_cls,
            field: benign_field,
        },
    );
    let prefs_obj = emit_val_ty(
        &mut m,
        pdel_b,
        Op::LoadField {
            obj: pdel_p[0],
            class: prefs_sender_cls,
            field: prefs_ref_field,
        },
        Ty::Static(StaticTy::Reference(prefs_cls)),
    );
    let key_str = emit_str(&mut m, pdel_b, "k");
    let _ = emit_val(
        &mut m,
        pdel_b,
        Op::CallVirt {
            callee: put_sync_fid,
            receiver: prefs_obj,
            args: Box::new([key_str, benign_val]),
        },
    );
    emit_void(&mut m, pdel_b, Op::Return { value: None });

    // Static module init: Lapp/ETSGLOBAL;::<cctor> instantiates ONLY WebSender with tainted SIM number.
    let global_cls = add_static_class(
        &mut m,
        "Lapp/ETSGLOBAL;",
        "ETSGLOBAL",
        Modifiers::PUBLIC,
        None,
    );
    let (_, Some(entry_b), _) = add_static_fn(
        &mut m,
        global_cls,
        "<cctor>",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::STATIC),
        0,
        Some(Ty::Static(StaticTy::Void)),
    ) else {
        panic!("expected body block");
    };
    let slot0 = emit_i32(&mut m, entry_b, 0);
    let secret = emit_val(
        &mut m,
        entry_b,
        Op::CallStatic {
            callee: get_phone_fid,
            args: Box::new([slot0]),
        },
    );
    let ctrl_inst = emit_val_ty(
        &mut m,
        entry_b,
        Op::NewObject { class: webview_cls },
        Ty::Static(StaticTy::Reference(webview_cls)),
    );
    let sender = emit_val_ty(
        &mut m,
        entry_b,
        Op::NewObject {
            class: web_sender_cls,
        },
        Ty::Static(StaticTy::Reference(web_sender_cls)),
    );
    let _ = emit_val(
        &mut m,
        entry_b,
        Op::CallStatic {
            callee: web_ctor_fid,
            args: Box::new([sender, secret, ctrl_inst]),
        },
    );
    let _ = emit_val(
        &mut m,
        entry_b,
        Op::CallVirt {
            callee: base_deliver_fid,
            receiver: sender,
            args: Box::new([]),
        },
    );
    emit_void(&mut m, entry_b, Op::Return { value: None });

    assert_verifies_clean(&m, "pure static ArkTS module");

    let cfg = ohos_preset();
    let report = run_taint(&m, &cfg);
    assert!(
        report
            .hits
            .iter()
            .any(|h| h.sink.contains("loadUrl") && !h.path.is_empty()),
        "expected WebviewController.loadUrl taint hit with witness path, got {:?}",
        report.hits
    );
    assert!(
        !report.hits.iter().any(|h| h.sink.contains("putSync")),
        "sibling PrefsSender::deliver must NOT fire false-positive putSync hit: {:?}",
        report.hits
    );
}

// ── 2. Static UIAbility & ArkUI @Component Lifecycle Discovery & Harness ──────

#[test]
fn static_uiability_and_arkui_component_lifecycle_harness_is_verifier_clean_and_fires_taint() {
    let mut m = Module::with_dialect(Dialect::StaticArkTS);

    // External SDK base class UIAbility + UIAbilityContext + @kit.TelephonyKit + WebviewController
    let ui_ability_base = add_static_class(
        &mut m,
        "L@ohos/app/ability/UIAbility/UIAbility;",
        "UIAbility",
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        None,
    );
    let ui_ctx_cls = add_static_class(
        &mut m,
        "L@ohos/app/ability/common/UIAbilityContext;",
        "UIAbilityContext",
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        None,
    );
    let (start_ability_fid, _, _) = add_static_fn(
        &mut m,
        ui_ctx_cls,
        "startAbility",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        1,
        Some(Ty::Static(StaticTy::Void)),
    );

    // EntryAbility extends UIAbility:
    // - 0-arg `<ctor>(this)`
    // - 1-arg `onCreate(this, want)` (verifies exact formal truncation from 2-arg ability preamble!)
    let entry_ability_cls = add_static_class(
        &mut m,
        "Lentry/EntryAbility;",
        "EntryAbility",
        Modifiers::PUBLIC,
        Some(ui_ability_base),
    );
    let ctx_field = add_field(
        &mut m,
        entry_ability_cls,
        "context",
        Ty::Static(StaticTy::Reference(ui_ctx_cls)),
        Modifiers::PUBLIC,
    );
    let (_, Some(ab_ctor_b), _) = add_static_fn(
        &mut m,
        entry_ability_cls,
        "<ctor>",
        FunctionKind::Constructor,
        Modifiers::PUBLIC,
        0,
        Some(Ty::Static(StaticTy::Void)),
    ) else {
        panic!("expected body block");
    };
    emit_void(&mut m, ab_ctor_b, Op::Return { value: None });

    let (_, Some(on_create_b), on_create_p) = add_static_fn(
        &mut m,
        entry_ability_cls,
        "onCreate",
        FunctionKind::Function,
        Modifiers::PUBLIC,
        1,
        Some(Ty::Static(StaticTy::Void)),
    ) else {
        panic!("expected body block");
    };
    let ctx_val = emit_val_ty(
        &mut m,
        on_create_b,
        Op::LoadField {
            obj: on_create_p[0],
            class: entry_ability_cls,
            field: ctx_field,
        },
        Ty::Static(StaticTy::Reference(ui_ctx_cls)),
    );
    let _ = emit_val(
        &mut m,
        on_create_b,
        Op::CallVirt {
            callee: start_ability_fid,
            receiver: ctx_val,
            args: Box::new([on_create_p[1]]),
        },
    );
    emit_void(&mut m, on_create_b, Op::Return { value: None });

    // Static ArkUI view annotated with `@Entry` and `@Component`, implementing 1-arg `_build(this, builder)`:
    let entry_ann_cls = add_static_class(
        &mut m,
        "Larkui/component/customComponent/Entry;",
        "Entry",
        Modifiers::PUBLIC
            .union(Modifiers::ANNOTATION)
            .union(Modifiers::EXTERNAL),
        None,
    );
    let comp_ann_cls = add_static_class(
        &mut m,
        "Larkui/component/customComponent/Component;",
        "Component",
        Modifiers::PUBLIC
            .union(Modifiers::ANNOTATION)
            .union(Modifiers::EXTERNAL),
        None,
    );
    let sim_cls = add_static_class(
        &mut m,
        "L@kit/TelephonyKit/sim;",
        "sim",
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        None,
    );
    let (sim_src_fid, _, _) = add_static_fn(
        &mut m,
        sim_cls,
        "getSimTelephoneNumber",
        FunctionKind::Function,
        Modifiers::PUBLIC
            .union(Modifiers::STATIC)
            .union(Modifiers::EXTERNAL),
        1,
        Some(Ty::Any),
    );
    let webview_cls = add_static_class(
        &mut m,
        "L@ohos/web/webview/WebviewController;",
        "WebviewController",
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        None,
    );
    let (load_url_fid, _, _) = add_static_fn(
        &mut m,
        webview_cls,
        "loadUrl",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        1,
        Some(Ty::Static(StaticTy::Void)),
    );

    let page_cls = add_static_class(
        &mut m,
        "Lentry/pages/Index;",
        "Index",
        Modifiers::PUBLIC,
        None,
    );
    m.classes[page_cls.index()].annotations.push(Annotation {
        class: entry_ann_cls,
        elements: Vec::new(),
    });
    m.classes[page_cls.index()].annotations.push(Annotation {
        class: comp_ann_cls,
        elements: Vec::new(),
    });
    // 1-arg constructor `<ctor>(this, parent)` to exercise static non-zero ctor_args padding!
    let (_, Some(page_ctor_b), _) = add_static_fn(
        &mut m,
        page_cls,
        "<ctor>",
        FunctionKind::Constructor,
        Modifiers::PUBLIC,
        1,
        Some(Ty::Static(StaticTy::Void)),
    ) else {
        panic!("expected body block");
    };
    emit_void(&mut m, page_ctor_b, Op::Return { value: None });

    // 1-arg `_build(this, memoCtx)` to exercise `_build` steady hook + exact static formal padding!
    let (_, Some(build_b), _) = add_static_fn(
        &mut m,
        page_cls,
        "_build",
        FunctionKind::Function,
        Modifiers::PUBLIC,
        1,
        Some(Ty::Static(StaticTy::Void)),
    ) else {
        panic!("expected body block");
    };
    let zero = emit_i32(&mut m, build_b, 0);
    let phone = emit_val(
        &mut m,
        build_b,
        Op::CallStatic {
            callee: sim_src_fid,
            args: Box::new([zero]),
        },
    );
    let ctrl = emit_val_ty(
        &mut m,
        build_b,
        Op::NewObject { class: webview_cls },
        Ty::Static(StaticTy::Reference(webview_cls)),
    );
    let _ = emit_val(
        &mut m,
        build_b,
        Op::CallVirt {
            callee: load_url_fid,
            receiver: ctrl,
            args: Box::new([phone]),
        },
    );
    emit_void(&mut m, build_b, Op::Return { value: None });

    assert_verifies_clean(&m, "pre-harness static lifecycle module");

    // Verify synthesized lifecycle harness passes `erek_ir::verify_module` with 0 errors!
    let analysis_model = OhosAnalysisModel::default();
    let links = ModuleLinkTable::build(&m);
    let plan = analysis_model.plan_entry(&m, &links, None);
    assert!(
        plan.components.len() >= 2,
        "expected static UIAbility + @Component lifecycle components, got {}",
        plan.components.len()
    );
    let mut harnessed = m.clone();
    let _ = plan.append(&mut harnessed);
    assert_verifies_clean(
        &harnessed,
        "synthesized static UIAbility + @Component lifecycle harness",
    );

    let cfg = ohos_preset();
    let report = run_taint(&m, &cfg);
    assert!(
        report
            .hits
            .iter()
            .any(|h| h.sink.contains("startAbility") && !h.path.is_empty()),
        "expected static EntryAbility.onCreate(want) -> UIAbilityContext.startAbility taint hit, got {:?}",
        report.hits
    );
    assert!(
        report
            .hits
            .iter()
            .any(|h| h.sink.contains("loadUrl") && !h.path.is_empty()),
        "expected static @Component Index._build -> WebviewController.loadUrl taint hit, got {:?}",
        report.hits
    );
}

// ── 3. Bidirectional 1.1 ↔ 1.2 Hybrid Interop Taint ───────────────────────────

#[test]
fn hybrid_dyn_to_static_esvalue_load_varargs_invoke_method_and_get_property_invoke() {
    let mut m = Module::new();

    // Dynamic 1.1 module: `&entry/src/main/ets/dyn_provider&` exporting `readDynamicSecret`.
    let mut esm = EsModule::default();
    let exp_sym = m.sym.intern("readDynamicSecret");
    esm.exports.push(ExportDecl::Local {
        export_name: exp_sym,
        local_name: exp_sym,
    });
    let (dyn_cid, _, dyn_init_b) = add_dynamic_esm_class(
        &mut m,
        "L&entry/src/main/ets/dyn_provider&;",
        "&entry/src/main/ets/dyn_provider&",
        esm,
    );
    let (read_secret_fid, read_secret_b, _) = add_dynamic_fn(
        &mut m,
        dyn_cid,
        "readDynamicSecret",
        FunctionKind::Function,
        0,
    );
    // Inside `readDynamicSecret`: `let t = dynReadHostSecret(); return t;`
    let src_sym = m.sym.intern("dynReadHostSecret");
    let src_fn = emit_val(
        &mut m,
        read_secret_b,
        Op::TryGetGlobal {
            name: src_sym,
            default: None,
        },
    );
    let tok = emit_val(
        &mut m,
        read_secret_b,
        Op::Call {
            callee: src_fn,
            this: None,
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );
    emit_void(&mut m, read_secret_b, Op::Return { value: Some(tok) });

    // `func_main_0`: `DefineFunc(readDynamicSecret)` -> `StoreModuleVar(0)`
    let fn_val = emit_val(
        &mut m,
        dyn_init_b,
        Op::DefineFunc {
            body: read_secret_fid,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 0,
        },
    );
    emit_void(
        &mut m,
        dyn_init_b,
        Op::StoreModuleVar {
            index: 0,
            value: fn_val,
        },
    );
    emit_void(&mut m, dyn_init_b, Op::Return { value: None });

    // External `std.interop.ESValue` matching exact `ets2panda` 0.1.0.7 declarations:
    let esvalue_cls = add_static_class(
        &mut m,
        "Lstd/interop/ESValue;",
        "ESValue",
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        None,
    );
    let esvalue_ref_ty = Ty::Static(StaticTy::Reference(esvalue_cls));
    let (es_load_fid, _, _) = add_static_fn(
        &mut m,
        esvalue_cls,
        "load",
        FunctionKind::Function,
        Modifiers::PUBLIC
            .union(Modifiers::STATIC)
            .union(Modifiers::EXTERNAL),
        2,
        Some(esvalue_ref_ty.clone()),
    );
    let (es_invoke_method_fid, _, _) = add_static_fn(
        &mut m,
        esvalue_cls,
        "invokeMethod",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        2,
        Some(esvalue_ref_ty.clone()),
    );
    let (es_get_prop_fid, _, _) = add_static_fn(
        &mut m,
        esvalue_cls,
        "getProperty",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        1,
        Some(esvalue_ref_ty.clone()),
    );
    let (es_invoke_fid, _, _) = add_static_fn(
        &mut m,
        esvalue_cls,
        "invoke",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        1,
        Some(esvalue_ref_ty.clone()),
    );
    let (es_to_string_fid, _, _) = add_static_fn(
        &mut m,
        esvalue_cls,
        "toString",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        0,
        Some(Ty::Any),
    );

    // Static `<native>` sinks:
    let native_cls = add_static_class(
        &mut m,
        "Lentry/static_consumer/NativeBridge;",
        "NativeBridge",
        Modifiers::PUBLIC,
        None,
    );
    let (native_sink_a, _, _) = add_static_fn(
        &mut m,
        native_cls,
        "leakViaInvokeMethod",
        FunctionKind::Function,
        Modifiers::PUBLIC
            .union(Modifiers::STATIC)
            .union(Modifiers::NATIVE),
        1,
        Some(Ty::Static(StaticTy::Void)),
    );
    let (native_sink_b, _, _) = add_static_fn(
        &mut m,
        native_cls,
        "leakViaGetPropertyInvoke",
        FunctionKind::Function,
        Modifiers::PUBLIC
            .union(Modifiers::STATIC)
            .union(Modifiers::NATIVE),
        1,
        Some(Ty::Static(StaticTy::Void)),
    );

    // Static consumer `Lentry/static_consumer/ETSGLOBAL;::<cctor>`:
    // Uses `Op::CallStatic` with explicit receiver `args[0]` for non-STATIC `ESValue`
    // methods, matching the exact non-virtual `call.acc` lowering of `ets2panda` 0.1.0.7!
    let consumer_cls = add_static_class(
        &mut m,
        "Lentry/static_consumer/ETSGLOBAL;",
        "ETSGLOBAL",
        Modifiers::PUBLIC,
        None,
    );
    let (_, Some(cb), _) = add_static_fn(
        &mut m,
        consumer_cls,
        "<cctor>",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::STATIC),
        0,
        Some(Ty::Static(StaticTy::Void)),
    ) else {
        panic!("expected body block");
    };
    let spec_v = emit_str(&mut m, cb, "./dyn_provider");
    let null_v = emit_null(&mut m, cb);
    let mod_v = emit_val_ty(
        &mut m,
        cb,
        Op::CallStatic {
            callee: es_load_fid,
            args: Box::new([spec_v, null_v]),
        },
        esvalue_ref_ty.clone(),
    );

    // Path A: `mod.invokeMethod("readDynamicSecret", ...[])` -> `ESValue.toString()` -> `leakViaInvokeMethod`
    let esvalue_arr_cls = add_static_class(
        &mut m,
        "[Lstd/interop/ESValue;",
        "ESValue[]",
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        None,
    );
    let fn_name_v = emit_str(&mut m, cb, "readDynamicSecret");
    let zero_len = emit_i32(&mut m, cb, 0);
    let empty_varargs = emit_val(
        &mut m,
        cb,
        Op::NewArray {
            array_class: esvalue_arr_cls,
            len: zero_len,
        },
    );
    let raw_ret_a = emit_val_ty(
        &mut m,
        cb,
        Op::CallStatic {
            callee: es_invoke_method_fid,
            args: Box::new([mod_v, fn_name_v, empty_varargs]),
        },
        esvalue_ref_ty.clone(),
    );
    let str_a = emit_val(
        &mut m,
        cb,
        Op::CallStatic {
            callee: es_to_string_fid,
            args: Box::new([raw_ret_a]),
        },
    );
    let _ = emit_val(
        &mut m,
        cb,
        Op::CallStatic {
            callee: native_sink_a,
            args: Box::new([str_a]),
        },
    );

    // Path B: `let f = mod.getProperty("readDynamicSecret"); f.invoke(...[])` -> `leakViaGetPropertyInvoke`
    let prop_fn = emit_val_ty(
        &mut m,
        cb,
        Op::CallVirt {
            callee: es_get_prop_fid,
            receiver: mod_v,
            args: Box::new([fn_name_v]),
        },
        esvalue_ref_ty.clone(),
    );
    let empty_varargs_b = emit_val(
        &mut m,
        cb,
        Op::NewArray {
            array_class: esvalue_arr_cls,
            len: zero_len,
        },
    );
    let raw_ret_b = emit_val_ty(
        &mut m,
        cb,
        Op::CallVirt {
            callee: es_invoke_fid,
            receiver: prop_fn,
            args: Box::new([empty_varargs_b]),
        },
        esvalue_ref_ty,
    );
    let str_b = emit_val(
        &mut m,
        cb,
        Op::CallStatic {
            callee: es_to_string_fid,
            args: Box::new([raw_ret_b]),
        },
    );
    let _ = emit_val(
        &mut m,
        cb,
        Op::CallStatic {
            callee: native_sink_b,
            args: Box::new([str_b]),
        },
    );
    emit_void(&mut m, cb, Op::Return { value: None });

    assert_verifies_clean(&m, "pre-bridge hybrid dyn -> static module");

    // Check `OhosAnalysisModel::{needs_prepare_module, prepare_module}` + IR verification + idempotence.
    let analysis_model = OhosAnalysisModel::default();
    assert!(analysis_model.needs_prepare_module(&m));
    let mut lowered = m.clone();
    analysis_model.prepare_module(&mut lowered);
    assert_verifies_clean(&lowered, "bridged 1.1 -> 1.2 ESValue module");
    assert!(
        !analysis_model.needs_prepare_module(&lowered),
        "needs_prepare_module must become false once all ESValue sites are rewritten"
    );

    let mut cfg = TaintConfig::default();
    apply_ohos_preset(&mut cfg);
    cfg.sources.push(SourceSpec::CallReturn {
        name: "dynReadHostSecret".into(),
    });
    cfg.sinks.push(SinkSpec::Call {
        name: "NativeBridge.leakViaInvokeMethod".into(),
    });
    cfg.sinks.push(SinkSpec::Call {
        name: "NativeBridge.leakViaGetPropertyInvoke".into(),
    });

    let report = run_taint(&m, &cfg);
    assert!(
        report
            .hits
            .iter()
            .any(|h| h.sink == "NativeBridge.leakViaInvokeMethod" && !h.path.is_empty()),
        "expected dyn -> static ESValue.invokeMethod taint hit with witness path, got {:?}",
        report.hits
    );
    assert!(
        report
            .hits
            .iter()
            .any(|h| h.sink == "NativeBridge.leakViaGetPropertyInvoke" && !h.path.is_empty()),
        "expected dyn -> static ESValue.getProperty + invoke taint hit with witness path, got {:?}",
        report.hits
    );
}

#[test]
fn hybrid_static_to_dyn_esvalue_wrap_and_varargs_invoke_method_reaches_dynamic_sink() {
    let mut m = Module::new();

    // Dynamic 1.1 module: `&entry/src/main/ets/dyn_sink&` exporting `forwardToJsSink(payload)`.
    let mut esm = EsModule::default();
    let fwd_sym = m.sym.intern("forwardToJsSink");
    esm.exports.push(ExportDecl::Local {
        export_name: fwd_sym,
        local_name: fwd_sym,
    });
    let (dyn_cid, _, dyn_init_b) = add_dynamic_esm_class(
        &mut m,
        "L&entry/src/main/ets/dyn_sink&;",
        "&entry/src/main/ets/dyn_sink&",
        esm,
    );
    let (fwd_fid, fwd_b, fwd_p) = add_dynamic_fn(
        &mut m,
        dyn_cid,
        "forwardToJsSink",
        FunctionKind::Function,
        1,
    );
    // `forwardToJsSink(payload)` receives `payload` at `params[3]` (`FrameAbi::DYNAMIC_DEFAULT`).
    let sink_sym = m.sym.intern("jsDynamicLeakSink");
    let sink_fn = emit_val(
        &mut m,
        fwd_b,
        Op::TryGetGlobal {
            name: sink_sym,
            default: None,
        },
    );
    let _ = emit_val(
        &mut m,
        fwd_b,
        Op::Call {
            callee: sink_fn,
            this: None,
            args: vec![fwd_p[3]],
            kind: CallKind::Dynamic,
        },
    );
    emit_void(&mut m, fwd_b, Op::Return { value: None });

    let fn_val = emit_val(
        &mut m,
        dyn_init_b,
        Op::DefineFunc {
            body: fwd_fid,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 1,
        },
    );
    emit_void(
        &mut m,
        dyn_init_b,
        Op::StoreModuleVar {
            index: 0,
            value: fn_val,
        },
    );
    emit_void(&mut m, dyn_init_b, Op::Return { value: None });

    // External `std.interop.ESValue`:
    let esvalue_cls = add_static_class(
        &mut m,
        "Lstd/interop/ESValue;",
        "ESValue",
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        None,
    );
    let esvalue_ref_ty = Ty::Static(StaticTy::Reference(esvalue_cls));
    let (es_wrap_str_fid, _, _) = add_static_fn(
        &mut m,
        esvalue_cls,
        "wrapString",
        FunctionKind::Function,
        Modifiers::PUBLIC
            .union(Modifiers::STATIC)
            .union(Modifiers::EXTERNAL),
        1,
        Some(esvalue_ref_ty.clone()),
    );
    let (es_load_fid, _, _) = add_static_fn(
        &mut m,
        esvalue_cls,
        "load",
        FunctionKind::Function,
        Modifiers::PUBLIC
            .union(Modifiers::STATIC)
            .union(Modifiers::EXTERNAL),
        2,
        Some(esvalue_ref_ty.clone()),
    );
    let (es_invoke_method_fid, _, _) = add_static_fn(
        &mut m,
        esvalue_cls,
        "invokeMethod",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        2,
        Some(esvalue_ref_ty.clone()),
    );

    // Static `<native>` source: `StaticTokenSource.readDeviceSecret()`
    let src_cls = add_static_class(
        &mut m,
        "Lentry/static_producer/StaticTokenSource;",
        "StaticTokenSource",
        Modifiers::PUBLIC,
        None,
    );
    let (native_src_fid, _, _) = add_static_fn(
        &mut m,
        src_cls,
        "readDeviceSecret",
        FunctionKind::Function,
        Modifiers::PUBLIC
            .union(Modifiers::STATIC)
            .union(Modifiers::NATIVE),
        0,
        Some(Ty::Any),
    );

    // Static producer `<cctor>`:
    let prod_cls = add_static_class(
        &mut m,
        "Lentry/static_producer/ETSGLOBAL;",
        "ETSGLOBAL",
        Modifiers::PUBLIC,
        None,
    );
    let (_, Some(pb), _) = add_static_fn(
        &mut m,
        prod_cls,
        "<cctor>",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::STATIC),
        0,
        Some(Ty::Static(StaticTy::Void)),
    ) else {
        panic!("expected body block");
    };
    let raw_secret = emit_val(
        &mut m,
        pb,
        Op::CallStatic {
            callee: native_src_fid,
            args: Box::new([]),
        },
    );
    let wrapped = emit_val_ty(
        &mut m,
        pb,
        Op::CallStatic {
            callee: es_wrap_str_fid,
            args: Box::new([raw_secret]),
        },
        esvalue_ref_ty.clone(),
    );
    let esvalue_arr_cls = add_static_class(
        &mut m,
        "[Lstd/interop/ESValue;",
        "ESValue[]",
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        None,
    );
    let one_len = emit_i32(&mut m, pb, 1);
    let idx0 = emit_i32(&mut m, pb, 0);
    let varargs = emit_val(
        &mut m,
        pb,
        Op::NewArray {
            array_class: esvalue_arr_cls,
            len: one_len,
        },
    );
    emit_void(
        &mut m,
        pb,
        Op::StoreElem {
            elem_ty: StaticElemTy::Ref,
            arr: varargs,
            idx: idx0,
            val: wrapped,
        },
    );
    let spec_v = emit_str(&mut m, pb, "./dyn_sink");
    let null_v = emit_null(&mut m, pb);
    let dyn_mod = emit_val_ty(
        &mut m,
        pb,
        Op::CallStatic {
            callee: es_load_fid,
            args: Box::new([spec_v, null_v]),
        },
        esvalue_ref_ty.clone(),
    );
    let fn_v = emit_str(&mut m, pb, "forwardToJsSink");
    let _ = emit_val_ty(
        &mut m,
        pb,
        Op::CallStatic {
            callee: es_invoke_method_fid,
            args: Box::new([dyn_mod, fn_v, varargs]),
        },
        esvalue_ref_ty,
    );
    emit_void(&mut m, pb, Op::Return { value: None });

    assert_verifies_clean(&m, "pre-bridge static -> dyn module");
    let analysis_model = OhosAnalysisModel::default();
    let mut lowered = m.clone();
    analysis_model.prepare_module(&mut lowered);
    assert_verifies_clean(&lowered, "bridged static -> dyn module");

    let mut cfg = TaintConfig::default();
    apply_ohos_preset(&mut cfg);
    cfg.sources.push(SourceSpec::CallReturn {
        name: "StaticTokenSource.readDeviceSecret".into(),
    });
    cfg.sinks.push(SinkSpec::Call {
        name: "jsDynamicLeakSink".into(),
    });

    let report = run_taint(&m, &cfg);
    assert_eq!(
        report.hits.len(),
        1,
        "expected exactly 1 static -> dyn taint hit, got {:?}",
        report.hits
    );
    assert_eq!(report.hits[0].sink, "jsDynamicLeakSink");
    assert!(
        !report.hits[0].path.is_empty(),
        "expected non-empty witness path on static -> dyn ESValue flow"
    );
}

#[test]
fn hybrid_dynamic_import_and_panda_get_class_call_static_etsglobal_and_class_methods() {
    let mut m = Module::new();

    // Static 1.2 package `Lstatic_pkg/ETSGLOBAL;` with `forwardStaticSink(x)` -> `<native>` `nativeStaticFnSink(x)`
    // AND static class `Lstatic_pkg/StaticVault;` with `<ctor>(this, secret)` + `flush(this)` -> `<native>` `nativeStaticVaultSink(x)`.
    let static_global = add_static_class(
        &mut m,
        "Lstatic_pkg/ETSGLOBAL;",
        "ETSGLOBAL",
        Modifiers::PUBLIC,
        None,
    );
    let (native_fn_sink, _, _) = add_static_fn(
        &mut m,
        static_global,
        "nativeStaticFnSink",
        FunctionKind::Function,
        Modifiers::PUBLIC
            .union(Modifiers::STATIC)
            .union(Modifiers::NATIVE),
        1,
        Some(Ty::Static(StaticTy::Void)),
    );
    let (_, Some(fwd_b), fwd_p) = add_static_fn(
        &mut m,
        static_global,
        "forwardStaticSink",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::STATIC),
        1,
        Some(Ty::Static(StaticTy::Void)),
    ) else {
        panic!("expected body block");
    };
    let _ = emit_val(
        &mut m,
        fwd_b,
        Op::CallStatic {
            callee: native_fn_sink,
            args: Box::new([fwd_p[0]]),
        },
    );
    emit_void(&mut m, fwd_b, Op::Return { value: None });

    let vault_cls = add_static_class(
        &mut m,
        "Lstatic_pkg/StaticVault;",
        "StaticVault",
        Modifiers::PUBLIC,
        None,
    );
    let token_field = add_field(&mut m, vault_cls, "token", Ty::Any, Modifiers::PUBLIC);
    let (native_vault_sink, _, _) = add_static_fn(
        &mut m,
        vault_cls,
        "nativeStaticVaultSink",
        FunctionKind::Function,
        Modifiers::PUBLIC
            .union(Modifiers::STATIC)
            .union(Modifiers::NATIVE),
        1,
        Some(Ty::Static(StaticTy::Void)),
    );
    let (_, Some(vctor_b), vctor_p) = add_static_fn(
        &mut m,
        vault_cls,
        "<ctor>",
        FunctionKind::Constructor,
        Modifiers::PUBLIC,
        1,
        Some(Ty::Static(StaticTy::Void)),
    ) else {
        panic!("expected body block");
    };
    emit_void(
        &mut m,
        vctor_b,
        Op::StoreField {
            obj: vctor_p[0],
            class: vault_cls,
            field: token_field,
            val: vctor_p[1],
        },
    );
    emit_void(&mut m, vctor_b, Op::Return { value: None });

    let (_, Some(vflush_b), vflush_p) = add_static_fn(
        &mut m,
        vault_cls,
        "flush",
        FunctionKind::Function,
        Modifiers::PUBLIC,
        0,
        Some(Ty::Static(StaticTy::Void)),
    ) else {
        panic!("expected body block");
    };
    let tok_loaded = emit_val(
        &mut m,
        vflush_b,
        Op::LoadField {
            obj: vflush_p[0],
            class: vault_cls,
            field: token_field,
        },
    );
    let _ = emit_val(
        &mut m,
        vflush_b,
        Op::CallStatic {
            callee: native_vault_sink,
            args: Box::new([tok_loaded]),
        },
    );
    emit_void(&mut m, vflush_b, Op::Return { value: None });

    // Dynamic 1.1 caller:
    // 1) `import { forwardStaticSink } from "static_pkg"; forwardStaticSink(dynReadSecret());`
    // 2) `const VaultCls = Panda.getClass("Lstatic_pkg/StaticVault;"); const v = new VaultCls(dynReadSecret()); v.flush();`
    let mut esm = EsModule::default();
    let req_sym = m.sym.intern("static_pkg");
    let imp_sym = m.sym.intern("forwardStaticSink");
    esm.module_requests.push(ModuleRequest {
        specifier: req_sym,
        lazy: false,
    });
    esm.imports.push(ImportDecl::Regular {
        local_name: imp_sym,
        import_name: imp_sym,
        module_request: req_sym,
    });
    let (_, _, dyn_b) = add_dynamic_esm_class(
        &mut m,
        "L&entry/src/main/ets/index&;",
        "&entry/src/main/ets/index&",
        esm,
    );

    let src_sym = m.sym.intern("dynReadSecret");
    let src_fn = emit_val(
        &mut m,
        dyn_b,
        Op::TryGetGlobal {
            name: src_sym,
            default: None,
        },
    );
    let secret = emit_val(
        &mut m,
        dyn_b,
        Op::Call {
            callee: src_fn,
            this: None,
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );

    // 1) Direct ES import `LoadModuleVar(0)` -> `Call`
    let imported_fn = emit_val(
        &mut m,
        dyn_b,
        Op::LoadModuleVar {
            index: 0,
            kind: ModuleVarKind::External,
        },
    );
    let _ = emit_val(
        &mut m,
        dyn_b,
        Op::Call {
            callee: imported_fn,
            this: None,
            args: vec![secret],
            kind: CallKind::Dynamic,
        },
    );

    // 2) `Panda.getClass("Lstatic_pkg/StaticVault;")` -> `new` -> `.flush()`
    let panda_sym = m.sym.intern("Panda");
    let get_class_sym = m.sym.intern("getClass");
    let flush_sym = m.sym.intern("flush");
    let panda_obj = emit_val(
        &mut m,
        dyn_b,
        Op::TryGetGlobal {
            name: panda_sym,
            default: None,
        },
    );
    let get_class_fn = emit_val(
        &mut m,
        dyn_b,
        Op::LoadProp {
            object: panda_obj,
            name: get_class_sym,
        },
    );
    let vault_desc = emit_str(&mut m, dyn_b, "Lstatic_pkg/StaticVault;");
    let vault_ctor = emit_val(
        &mut m,
        dyn_b,
        Op::Call {
            callee: get_class_fn,
            this: Some(panda_obj),
            args: vec![vault_desc],
            kind: CallKind::Direct,
        },
    );
    let vault_inst = emit_val(
        &mut m,
        dyn_b,
        Op::Call {
            callee: vault_ctor,
            this: None,
            args: vec![secret],
            kind: CallKind::New,
        },
    );
    let flush_fn = emit_val(
        &mut m,
        dyn_b,
        Op::LoadProp {
            object: vault_inst,
            name: flush_sym,
        },
    );
    let _ = emit_val(
        &mut m,
        dyn_b,
        Op::Call {
            callee: flush_fn,
            this: Some(vault_inst),
            args: Vec::new(),
            kind: CallKind::Direct,
        },
    );
    emit_void(&mut m, dyn_b, Op::Return { value: None });

    assert_verifies_clean(&m, "pre-bridge dynamic -> static module");
    let analysis_model = OhosAnalysisModel::default();
    assert!(analysis_model.needs_prepare_module(&m));
    let mut lowered = m.clone();
    analysis_model.prepare_module(&mut lowered);
    assert_verifies_clean(&lowered, "bridged dynamic import + Panda.getClass module");

    let mut cfg = TaintConfig::default();
    apply_ohos_preset(&mut cfg);
    cfg.sources.push(SourceSpec::CallReturn {
        name: "dynReadSecret".into(),
    });
    cfg.sinks.push(SinkSpec::Call {
        name: "nativeStaticFnSink".into(),
    });
    cfg.sinks.push(SinkSpec::Call {
        name: "StaticVault.nativeStaticVaultSink".into(),
    });

    let report = run_taint(&m, &cfg);
    assert!(
        report
            .hits
            .iter()
            .any(|h| h.sink == "nativeStaticFnSink" && !h.path.is_empty()),
        "expected ES import -> static ETSGLOBAL::forwardStaticSink taint hit, got {:?}",
        report.hits
    );
    assert!(
        report
            .hits
            .iter()
            .any(|h| h.sink == "StaticVault.nativeStaticVaultSink" && !h.path.is_empty()),
        "expected Panda.getClass -> new StaticVault(secret).flush() taint hit, got {:?}",
        report.hits
    );
}

// ── 4. Cross-Dialect AppStorage / InteropAppStorage Channel Bridging ──────────

#[test]
fn cross_dialect_app_storage_bridges_matching_keys_and_isolates_distinct_keys() {
    let mut m = Module::new();

    // External Static 1.2 `AppStorage` & `InteropAppStorage`:
    let app_storage_cls = add_static_class(
        &mut m,
        "Larkui/stateManagement/storages/appStorage/AppStorage;",
        "AppStorage",
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        None,
    );
    let (static_set_or_create, _, _) = add_static_fn(
        &mut m,
        app_storage_cls,
        "setOrCreate",
        FunctionKind::Function,
        Modifiers::PUBLIC
            .union(Modifiers::STATIC)
            .union(Modifiers::EXTERNAL),
        2,
        Some(Ty::Static(StaticTy::Void)),
    );
    let interop_storage_cls = add_static_class(
        &mut m,
        "Larkui/stateManagement/interop/InteropAppStorage;",
        "InteropAppStorage",
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        None,
    );
    let (static_get, _, _) = add_static_fn(
        &mut m,
        interop_storage_cls,
        "get",
        FunctionKind::Function,
        Modifiers::PUBLIC
            .union(Modifiers::STATIC)
            .union(Modifiers::EXTERNAL),
        1,
        Some(Ty::Any),
    );

    // 1) Static writer `<cctor>` (`pos = 0` in init_order):
    //    writes `AppStorage.setOrCreate("static_to_dyn_token", staticSecretSource())`
    let static_writer = add_static_class(
        &mut m,
        "Lentry/storage_static_writer/ETSGLOBAL;",
        "ETSGLOBAL",
        Modifiers::PUBLIC,
        None,
    );
    let (static_src, _, _) = add_static_fn(
        &mut m,
        static_writer,
        "staticSecretSource",
        FunctionKind::Function,
        Modifiers::PUBLIC
            .union(Modifiers::STATIC)
            .union(Modifiers::NATIVE),
        0,
        Some(Ty::Any),
    );
    let (_, Some(swb), _) = add_static_fn(
        &mut m,
        static_writer,
        "<cctor>",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::STATIC),
        0,
        Some(Ty::Static(StaticTy::Void)),
    ) else {
        panic!("expected body block");
    };
    let s_tok = emit_val(
        &mut m,
        swb,
        Op::CallStatic {
            callee: static_src,
            args: Box::new([]),
        },
    );
    let k_s2d = emit_str(&mut m, swb, "static_to_dyn_token");
    let _ = emit_val(
        &mut m,
        swb,
        Op::CallStatic {
            callee: static_set_or_create,
            args: Box::new([k_s2d, s_tok]),
        },
    );
    emit_void(&mut m, swb, Op::Return { value: None });

    // 2) Dynamic 1.1 `func_main_0` (`pos = 1` in init_order):
    //    - writes `AppStorage.setOrCreate("dyn_to_static_token", dynSecretSource())`
    //    - reads `AppStorage.get("static_to_dyn_token")` -> `dynStorageSinkHit`
    //    - reads `AppStorage.get("other_dyn_key")` -> `dynStorageSinkBenign`
    let (_, _, db) = add_dynamic_esm_class(
        &mut m,
        "L&entry/src/main/ets/storage_dyn&;",
        "&entry/src/main/ets/storage_dyn&",
        EsModule::default(),
    );
    let app_sym = m.sym.intern("AppStorage");
    let set_sym = m.sym.intern("setOrCreate");
    let get_sym = m.sym.intern("get");
    let dyn_src_sym = m.sym.intern("dynSecretSource");
    let dyn_hit_sym = m.sym.intern("dynStorageSinkHit");
    let dyn_benign_sym = m.sym.intern("dynStorageSinkBenign");

    let dyn_src_fn = emit_val(
        &mut m,
        db,
        Op::TryGetGlobal {
            name: dyn_src_sym,
            default: None,
        },
    );
    let d_tok = emit_val(
        &mut m,
        db,
        Op::Call {
            callee: dyn_src_fn,
            this: None,
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );
    let app_obj = emit_val(
        &mut m,
        db,
        Op::TryGetGlobal {
            name: app_sym,
            default: None,
        },
    );
    let set_fn = emit_val(
        &mut m,
        db,
        Op::LoadProp {
            object: app_obj,
            name: set_sym,
        },
    );
    let dk_d2s = emit_str(&mut m, db, "dyn_to_static_token");
    let _ = emit_val(
        &mut m,
        db,
        Op::Call {
            callee: set_fn,
            this: Some(app_obj),
            args: vec![dk_d2s, d_tok],
            kind: CallKind::Direct,
        },
    );

    let get_fn = emit_val(
        &mut m,
        db,
        Op::LoadProp {
            object: app_obj,
            name: get_sym,
        },
    );
    let dk_s2d = emit_str(&mut m, db, "static_to_dyn_token");
    let got_from_static = emit_val(
        &mut m,
        db,
        Op::Call {
            callee: get_fn,
            this: Some(app_obj),
            args: vec![dk_s2d],
            kind: CallKind::Direct,
        },
    );
    let dyn_hit_fn = emit_val(
        &mut m,
        db,
        Op::TryGetGlobal {
            name: dyn_hit_sym,
            default: None,
        },
    );
    let _ = emit_val(
        &mut m,
        db,
        Op::Call {
            callee: dyn_hit_fn,
            this: None,
            args: vec![got_from_static],
            kind: CallKind::Dynamic,
        },
    );

    let dk_other = emit_str(&mut m, db, "other_dyn_key");
    let got_benign = emit_val(
        &mut m,
        db,
        Op::Call {
            callee: get_fn,
            this: Some(app_obj),
            args: vec![dk_other],
            kind: CallKind::Direct,
        },
    );
    let dyn_benign_fn = emit_val(
        &mut m,
        db,
        Op::TryGetGlobal {
            name: dyn_benign_sym,
            default: None,
        },
    );
    let _ = emit_val(
        &mut m,
        db,
        Op::Call {
            callee: dyn_benign_fn,
            this: None,
            args: vec![got_benign],
            kind: CallKind::Dynamic,
        },
    );
    emit_void(&mut m, db, Op::Return { value: None });

    // 3) Static reader `<cctor>` (`pos = 2` in init_order, after dynamic `func_main_0`):
    //    - reads `InteropAppStorage.get("dyn_to_static_token")` -> `staticStorageSinkHit`
    //    - reads `InteropAppStorage.get("unrelated_key")` -> `staticStorageSinkBenign`
    let static_reader = add_static_class(
        &mut m,
        "Lentry/storage_static_reader/ETSGLOBAL;",
        "ETSGLOBAL",
        Modifiers::PUBLIC,
        None,
    );
    let (static_sink_hit, _, _) = add_static_fn(
        &mut m,
        static_reader,
        "staticStorageSinkHit",
        FunctionKind::Function,
        Modifiers::PUBLIC
            .union(Modifiers::STATIC)
            .union(Modifiers::NATIVE),
        1,
        Some(Ty::Static(StaticTy::Void)),
    );
    let (static_sink_benign, _, _) = add_static_fn(
        &mut m,
        static_reader,
        "staticStorageSinkBenign",
        FunctionKind::Function,
        Modifiers::PUBLIC
            .union(Modifiers::STATIC)
            .union(Modifiers::NATIVE),
        1,
        Some(Ty::Static(StaticTy::Void)),
    );
    let (_, Some(srb), _) = add_static_fn(
        &mut m,
        static_reader,
        "<cctor>",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::STATIC),
        0,
        Some(Ty::Static(StaticTy::Void)),
    ) else {
        panic!("expected body block");
    };
    let k_d2s = emit_str(&mut m, srb, "dyn_to_static_token");
    let from_dyn = emit_val(
        &mut m,
        srb,
        Op::CallStatic {
            callee: static_get,
            args: Box::new([k_d2s]),
        },
    );
    let _ = emit_val(
        &mut m,
        srb,
        Op::CallStatic {
            callee: static_sink_hit,
            args: Box::new([from_dyn]),
        },
    );

    let k_other = emit_str(&mut m, srb, "unrelated_key");
    let benign_v = emit_val(
        &mut m,
        srb,
        Op::CallStatic {
            callee: static_get,
            args: Box::new([k_other]),
        },
    );
    let _ = emit_val(
        &mut m,
        srb,
        Op::CallStatic {
            callee: static_sink_benign,
            args: Box::new([benign_v]),
        },
    );
    emit_void(&mut m, srb, Op::Return { value: None });

    assert_verifies_clean(&m, "cross-dialect AppStorage module");

    let mut cfg = TaintConfig::default();
    apply_ohos_preset(&mut cfg);
    cfg.sources.push(SourceSpec::CallReturn {
        name: "staticSecretSource".into(),
    });
    cfg.sources.push(SourceSpec::CallReturn {
        name: "dynSecretSource".into(),
    });
    cfg.sinks.push(SinkSpec::Call {
        name: "dynStorageSinkHit".into(),
    });
    cfg.sinks.push(SinkSpec::Call {
        name: "dynStorageSinkBenign".into(),
    });
    cfg.sinks.push(SinkSpec::Call {
        name: "staticStorageSinkHit".into(),
    });
    cfg.sinks.push(SinkSpec::Call {
        name: "staticStorageSinkBenign".into(),
    });

    let report = run_taint(&m, &cfg);
    assert!(
        report.hits.iter().any(|h| h.sink == "dynStorageSinkHit"),
        "expected Static 1.2 AppStorage.setOrCreate -> Dynamic 1.1 AppStorage.get hit, got {:?}",
        report.hits
    );
    assert!(
        report.hits.iter().any(|h| h.sink == "staticStorageSinkHit"),
        "expected Dynamic 1.1 AppStorage.setOrCreate -> Static 1.2 InteropAppStorage.get hit, got {:?}",
        report.hits
    );
    assert!(
        !report.hits.iter().any(|h| h.sink == "dynStorageSinkBenign"),
        "distinct dynamic AppStorage key must NOT false-positive: {:?}",
        report.hits
    );
    assert!(
        !report
            .hits
            .iter()
            .any(|h| h.sink == "staticStorageSinkBenign"),
        "distinct static InteropAppStorage key must NOT false-positive: {:?}",
        report.hits
    );
}

#[test]
fn hybrid_esvalue_global_lookup_branching_varargs_and_dynamic_namespace_import_verify_clean() {
    let mut m = Module::new();

    // Dynamic 1.1 module installing `globalThis.globalDynSink = function(x) { globalSink(x); }`
    // AND importing `import * as StaticPkg from "static_ns_pkg"`.
    let mut esm = EsModule::default();
    let req_sym = m.sym.intern("static_ns_pkg");
    let ns_local = m.sym.intern("StaticPkg");
    esm.module_requests.push(ModuleRequest {
        specifier: req_sym,
        lazy: false,
    });
    esm.imports.push(ImportDecl::Namespace {
        local_name: ns_local,
        module_request: req_sym,
    });
    let (dyn_cid, _, dyn_b) = add_dynamic_esm_class(
        &mut m,
        "L&entry/src/main/ets/global_and_ns&;",
        "&entry/src/main/ets/global_and_ns&",
        esm,
    );
    let (gsink_fid, gsink_b, gsink_p) =
        add_dynamic_fn(&mut m, dyn_cid, "globalDynSink", FunctionKind::Function, 1);
    let inner_sink_sym = m.sym.intern("jsGlobalInnerSink");
    let inner_sink_fn = emit_val(
        &mut m,
        gsink_b,
        Op::TryGetGlobal {
            name: inner_sink_sym,
            default: None,
        },
    );
    let _ = emit_val(
        &mut m,
        gsink_b,
        Op::Call {
            callee: inner_sink_fn,
            this: None,
            args: vec![gsink_p[3]],
            kind: CallKind::Dynamic,
        },
    );
    emit_void(&mut m, gsink_b, Op::Return { value: None });

    let gsink_def = emit_val(
        &mut m,
        dyn_b,
        Op::DefineFunc {
            body: gsink_fid,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 1,
        },
    );
    let gname_sym = m.sym.intern("globalDynSink");
    emit_void(
        &mut m,
        dyn_b,
        Op::StoreGlobal {
            name: gname_sym,
            value: gsink_def,
        },
    );

    // Namespace import call: `StaticPkg.nsForward(dynNsSecret())`
    let dyn_src_sym = m.sym.intern("dynNsSecret");
    let dyn_src_fn = emit_val(
        &mut m,
        dyn_b,
        Op::TryGetGlobal {
            name: dyn_src_sym,
            default: None,
        },
    );
    let ns_secret = emit_val(
        &mut m,
        dyn_b,
        Op::Call {
            callee: dyn_src_fn,
            this: None,
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );
    let ns_obj = emit_val(&mut m, dyn_b, Op::GetModuleNamespace { index: 0 });
    let ns_fwd_sym = m.sym.intern("nsForward");
    let ns_fwd_fn = emit_val(
        &mut m,
        dyn_b,
        Op::LoadProp {
            object: ns_obj,
            name: ns_fwd_sym,
        },
    );
    let _ = emit_val(
        &mut m,
        dyn_b,
        Op::Call {
            callee: ns_fwd_fn,
            this: Some(ns_obj),
            args: vec![ns_secret],
            kind: CallKind::Direct,
        },
    );
    emit_void(&mut m, dyn_b, Op::Return { value: None });

    // Static `Lstatic_ns_pkg/ETSGLOBAL;` providing `nsForward` AND calling
    // `ESValue.getGlobal().getProperty("globalDynSink").invoke(branching_varargs)`!
    let static_ns_cls = add_static_class(
        &mut m,
        "Lstatic_ns_pkg/ETSGLOBAL;",
        "ETSGLOBAL",
        Modifiers::PUBLIC,
        None,
    );
    let (ns_native_sink, _, _) = add_static_fn(
        &mut m,
        static_ns_cls,
        "nsNativeSink",
        FunctionKind::Function,
        Modifiers::PUBLIC
            .union(Modifiers::STATIC)
            .union(Modifiers::NATIVE),
        1,
        Some(Ty::Static(StaticTy::Void)),
    );
    let (_, Some(nsf_b), nsf_p) = add_static_fn(
        &mut m,
        static_ns_cls,
        "nsForward",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::STATIC),
        1,
        Some(Ty::Static(StaticTy::Void)),
    ) else {
        panic!("expected body block");
    };
    let _ = emit_val(
        &mut m,
        nsf_b,
        Op::CallStatic {
            callee: ns_native_sink,
            args: Box::new([nsf_p[0]]),
        },
    );
    emit_void(&mut m, nsf_b, Op::Return { value: None });

    // External ESValue with `getGlobal`, `getProperty`, `invoke`, `wrapString`
    let esvalue_cls = add_static_class(
        &mut m,
        "Lstd/interop/ESValue;",
        "ESValue",
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        None,
    );
    let esvalue_arr_cls = add_static_class(
        &mut m,
        "[Lstd/interop/ESValue;",
        "ESValue[]",
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        None,
    );
    let es_ty = Ty::Static(StaticTy::Reference(esvalue_cls));
    let (es_get_global, _, _) = add_static_fn(
        &mut m,
        esvalue_cls,
        "getGlobal",
        FunctionKind::Function,
        Modifiers::PUBLIC
            .union(Modifiers::STATIC)
            .union(Modifiers::EXTERNAL),
        0,
        Some(es_ty.clone()),
    );
    let (es_get_prop, _, _) = add_static_fn(
        &mut m,
        esvalue_cls,
        "getProperty",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        1,
        Some(es_ty.clone()),
    );
    let (es_invoke, _, _) = add_static_fn(
        &mut m,
        esvalue_cls,
        "invoke",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        1,
        Some(es_ty.clone()),
    );
    let (es_wrap_str, _, _) = add_static_fn(
        &mut m,
        esvalue_cls,
        "wrapString",
        FunctionKind::Function,
        Modifiers::PUBLIC
            .union(Modifiers::STATIC)
            .union(Modifiers::EXTERNAL),
        1,
        Some(es_ty.clone()),
    );

    let (static_branch_src, _, _) = add_static_fn(
        &mut m,
        static_ns_cls,
        "staticBranchSecret",
        FunctionKind::Function,
        Modifiers::PUBLIC
            .union(Modifiers::STATIC)
            .union(Modifiers::NATIVE),
        0,
        Some(Ty::Any),
    );
    let (static_flag_fn, _, _) = add_static_fn(
        &mut m,
        static_ns_cls,
        "runtimeFlag",
        FunctionKind::Function,
        Modifiers::PUBLIC
            .union(Modifiers::STATIC)
            .union(Modifiers::NATIVE),
        0,
        Some(Ty::Static(StaticTy::U1)),
    );

    // Diamond CFG in `<cctor>` where `arr[0]` is written in non-dominating `then_b` / `else_b`,
    // forcing `interop.rs` to synthesize `Op::LoadElem` in `join_b` rather than referencing a
    // non-dominating branch SSA value!
    let (cctor_fid, Some(entry_b), _) = add_static_fn(
        &mut m,
        static_ns_cls,
        "<cctor>",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::STATIC),
        0,
        Some(Ty::Static(StaticTy::Void)),
    ) else {
        panic!("expected body block");
    };
    let then_b = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    let else_b = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    let join_b = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    m.functions[cctor_fid.index()]
        .blocks
        .extend([then_b, else_b, join_b]);
    m.blocks[then_b.index()].preds.push(Edge {
        from: entry_b,
        kind: EdgeKind::Normal,
    });
    m.blocks[else_b.index()].preds.push(Edge {
        from: entry_b,
        kind: EdgeKind::Normal,
    });
    m.blocks[join_b.index()].preds.extend([
        Edge {
            from: then_b,
            kind: EdgeKind::Normal,
        },
        Edge {
            from: else_b,
            kind: EdgeKind::Normal,
        },
    ]);

    let one_v = emit_i32(&mut m, entry_b, 1);
    let zero_v = emit_i32(&mut m, entry_b, 0);
    let arr_v = emit_val(
        &mut m,
        entry_b,
        Op::NewArray {
            array_class: esvalue_arr_cls,
            len: one_v,
        },
    );
    let cond_v = emit_val_ty(
        &mut m,
        entry_b,
        Op::CallStatic {
            callee: static_flag_fn,
            args: Box::new([]),
        },
        Ty::Static(StaticTy::U1),
    );
    emit_void(
        &mut m,
        entry_b,
        Op::CondBranch {
            cond: cond_v,
            true_dest: then_b,
            false_dest: else_b,
        },
    );

    // `then_b`: stores tainted secret into `arr[0]`
    let br_secret = emit_val(
        &mut m,
        then_b,
        Op::CallStatic {
            callee: static_branch_src,
            args: Box::new([]),
        },
    );
    let wrapped_secret = emit_val_ty(
        &mut m,
        then_b,
        Op::CallStatic {
            callee: es_wrap_str,
            args: Box::new([br_secret]),
        },
        es_ty.clone(),
    );
    emit_void(
        &mut m,
        then_b,
        Op::StoreElem {
            elem_ty: StaticElemTy::Ref,
            arr: arr_v,
            idx: zero_v,
            val: wrapped_secret,
        },
    );
    emit_void(&mut m, then_b, Op::Branch { dest: join_b });

    // `else_b`: stores benign literal into `arr[0]`
    let benign_s = emit_str(&mut m, else_b, "benign");
    let wrapped_benign = emit_val_ty(
        &mut m,
        else_b,
        Op::CallStatic {
            callee: es_wrap_str,
            args: Box::new([benign_s]),
        },
        es_ty.clone(),
    );
    emit_void(
        &mut m,
        else_b,
        Op::StoreElem {
            elem_ty: StaticElemTy::Ref,
            arr: arr_v,
            idx: zero_v,
            val: wrapped_benign,
        },
    );
    emit_void(&mut m, else_b, Op::Branch { dest: join_b });

    // `join_b`: `ESValue.getGlobal().getProperty("globalDynSink").invoke(arr_v)`
    let g_obj = emit_val_ty(
        &mut m,
        join_b,
        Op::CallStatic {
            callee: es_get_global,
            args: Box::new([]),
        },
        es_ty.clone(),
    );
    let g_key = emit_str(&mut m, join_b, "globalDynSink");
    let g_fn = emit_val_ty(
        &mut m,
        join_b,
        Op::CallVirt {
            callee: es_get_prop,
            receiver: g_obj,
            args: Box::new([g_key]),
        },
        es_ty.clone(),
    );
    let _ = emit_val_ty(
        &mut m,
        join_b,
        Op::CallVirt {
            callee: es_invoke,
            receiver: g_fn,
            args: Box::new([arr_v]),
        },
        es_ty,
    );
    emit_void(&mut m, join_b, Op::Return { value: None });

    assert_verifies_clean(&m, "pre-bridge diamond varargs + namespace import module");
    let analysis_model = OhosAnalysisModel::default();
    let mut lowered = m.clone();
    analysis_model.prepare_module(&mut lowered);
    assert_verifies_clean(
        &lowered,
        "bridged diamond varargs (LoadElem fallback) + namespace import module",
    );

    let mut cfg = TaintConfig::default();
    apply_ohos_preset(&mut cfg);
    cfg.sources.push(SourceSpec::CallReturn {
        name: "dynNsSecret".into(),
    });
    cfg.sources.push(SourceSpec::CallReturn {
        name: "staticBranchSecret".into(),
    });
    cfg.sinks.push(SinkSpec::Call {
        name: "nsNativeSink".into(),
    });
    cfg.sinks.push(SinkSpec::Call {
        name: "jsGlobalInnerSink".into(),
    });

    let report = run_taint(&m, &cfg);
    assert!(
        report.hits.iter().any(|h| h.sink == "nsNativeSink"),
        "expected dynamic GetModuleNamespace -> static ETSGLOBAL::nsForward taint hit, got {:?}",
        report.hits
    );
    assert!(
        report.hits.iter().any(|h| h.sink == "jsGlobalInnerSink"),
        "expected ESValue.getGlobal().getProperty().invoke(diamond_varargs) taint hit, got {:?}",
        report.hits
    );
}

#[test]
fn static_extension_ability_discovery_wires_on_add_form_want_into_sink() {
    let mut m = Module::with_dialect(Dialect::StaticArkTS);

    let form_ext_base = add_static_class(
        &mut m,
        "L@ohos/app/form/FormExtensionAbility/FormExtensionAbility;",
        "FormExtensionAbility",
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        None,
    );
    let webview_cls = add_static_class(
        &mut m,
        "L@ohos/web/webview/WebviewController;",
        "WebviewController",
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        None,
    );
    let (load_url_fid, _, _) = add_static_fn(
        &mut m,
        webview_cls,
        "loadUrl",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        1,
        Some(Ty::Static(StaticTy::Void)),
    );

    let my_form_cls = add_static_class(
        &mut m,
        "Lentry/MyFormExtension;",
        "MyFormExtension",
        Modifiers::PUBLIC,
        Some(form_ext_base),
    );
    let (_, Some(ctor_b), _) = add_static_fn(
        &mut m,
        my_form_cls,
        "<ctor>",
        FunctionKind::Constructor,
        Modifiers::PUBLIC,
        0,
        Some(Ty::Static(StaticTy::Void)),
    ) else {
        panic!("expected body block");
    };
    emit_void(&mut m, ctor_b, Op::Return { value: None });

    let (_, Some(add_form_b), add_form_p) = add_static_fn(
        &mut m,
        my_form_cls,
        "onAddForm",
        FunctionKind::Function,
        Modifiers::PUBLIC,
        1,
        Some(Ty::Any),
    ) else {
        panic!("expected body block");
    };
    let ctrl = emit_val_ty(
        &mut m,
        add_form_b,
        Op::NewObject { class: webview_cls },
        Ty::Static(StaticTy::Reference(webview_cls)),
    );
    let _ = emit_val(
        &mut m,
        add_form_b,
        Op::CallVirt {
            callee: load_url_fid,
            receiver: ctrl,
            args: Box::new([add_form_p[1]]),
        },
    );
    emit_void(
        &mut m,
        add_form_b,
        Op::Return {
            value: Some(add_form_p[1]),
        },
    );

    assert_verifies_clean(&m, "pre-harness static FormExtensionAbility module");
    let analysis_model = OhosAnalysisModel::default();
    let links = ModuleLinkTable::build(&m);
    let plan = analysis_model.plan_entry(&m, &links, None);
    assert_eq!(plan.components.len(), 1);
    let mut harnessed = m.clone();
    let _ = plan.append(&mut harnessed);
    assert_verifies_clean(
        &harnessed,
        "synthesized static FormExtensionAbility harness",
    );

    let report = run_taint(&m, &ohos_preset());
    assert!(
        report
            .hits
            .iter()
            .any(|h| h.sink.contains("loadUrl") && !h.path.is_empty()),
        "expected FormExtensionAbility.onAddForm(want) -> WebviewController.loadUrl hit, got {:?}",
        report.hits
    );
}

#[test]
fn varargs_unpack_preserves_non_dominating_side_branch_stores_and_rejects_escaping_or_dynamic_index_arrays()
 {
    let mut m = Module::new();

    // Dynamic 1.1 module exporting `invokeSinkFn(x)` and `invokeMethodSinkFn(x)`.
    let mut esm = EsModule::default();
    let inv_sym = m.sym.intern("invokeSinkFn");
    let inv_m_sym = m.sym.intern("invokeMethodSinkFn");
    esm.exports.push(ExportDecl::Local {
        export_name: inv_sym,
        local_name: inv_sym,
    });
    esm.exports.push(ExportDecl::Local {
        export_name: inv_m_sym,
        local_name: inv_m_sym,
    });
    let (dyn_cid, _, dyn_init_b) = add_dynamic_esm_class(
        &mut m,
        "L&entry/src/main/ets/branch_varargs_dyn&;",
        "&entry/src/main/ets/branch_varargs_dyn&",
        esm,
    );

    let (inv_fid, inv_b, inv_p) =
        add_dynamic_fn(&mut m, dyn_cid, "invokeSinkFn", FunctionKind::Function, 1);
    let sink_a_sym = m.sym.intern("jsInvokeBranchSink");
    let sink_a_fn = emit_val(
        &mut m,
        inv_b,
        Op::TryGetGlobal {
            name: sink_a_sym,
            default: None,
        },
    );
    let _ = emit_val(
        &mut m,
        inv_b,
        Op::Call {
            callee: sink_a_fn,
            this: None,
            args: vec![inv_p[3]],
            kind: CallKind::Dynamic,
        },
    );
    emit_void(&mut m, inv_b, Op::Return { value: None });

    let (inv_m_fid, inv_m_b, inv_m_p) = add_dynamic_fn(
        &mut m,
        dyn_cid,
        "invokeMethodSinkFn",
        FunctionKind::Function,
        1,
    );
    let sink_b_sym = m.sym.intern("jsInvokeMethodBranchSink");
    let sink_b_fn = emit_val(
        &mut m,
        inv_m_b,
        Op::TryGetGlobal {
            name: sink_b_sym,
            default: None,
        },
    );
    let _ = emit_val(
        &mut m,
        inv_m_b,
        Op::Call {
            callee: sink_b_fn,
            this: None,
            args: vec![inv_m_p[3]],
            kind: CallKind::Dynamic,
        },
    );
    emit_void(&mut m, inv_m_b, Op::Return { value: None });

    let fn_a_val = emit_val(
        &mut m,
        dyn_init_b,
        Op::DefineFunc {
            body: inv_fid,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 1,
        },
    );
    emit_void(
        &mut m,
        dyn_init_b,
        Op::StoreModuleVar {
            index: 0,
            value: fn_a_val,
        },
    );
    let fn_b_val = emit_val(
        &mut m,
        dyn_init_b,
        Op::DefineFunc {
            body: inv_m_fid,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 1,
        },
    );
    emit_void(
        &mut m,
        dyn_init_b,
        Op::StoreModuleVar {
            index: 1,
            value: fn_b_val,
        },
    );
    emit_void(&mut m, dyn_init_b, Op::Return { value: None });

    // External stdlib `Lstd/interop/esvalue/ESValue;`
    let esvalue_cls = add_static_class(
        &mut m,
        "Lstd/interop/esvalue/ESValue;",
        "ESValue",
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        None,
    );
    let esvalue_arr_cls = add_static_class(
        &mut m,
        "[Lstd/interop/esvalue/ESValue;",
        "ESValue[]",
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        None,
    );
    let es_ty = Ty::Static(StaticTy::Reference(esvalue_cls));
    let es_arr_ty = Ty::Static(StaticTy::Reference(esvalue_arr_cls));
    let (es_load, _, _) = add_static_fn(
        &mut m,
        esvalue_cls,
        "load",
        FunctionKind::Function,
        Modifiers::PUBLIC
            .union(Modifiers::STATIC)
            .union(Modifiers::EXTERNAL),
        2,
        Some(es_ty.clone()),
    );
    let (es_wrap, _, _) = add_static_fn(
        &mut m,
        esvalue_cls,
        "wrap",
        FunctionKind::Function,
        Modifiers::PUBLIC
            .union(Modifiers::STATIC)
            .union(Modifiers::EXTERNAL),
        1,
        Some(es_ty.clone()),
    );
    let (es_get_prop, _, _) = add_static_fn(
        &mut m,
        esvalue_cls,
        "getProperty",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        1,
        Some(es_ty.clone()),
    );
    let (es_invoke, _, _) = add_static_fn(
        &mut m,
        esvalue_cls,
        "invoke",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        1,
        Some(es_ty.clone()),
    );
    let (es_invoke_method, _, _) = add_static_fn(
        &mut m,
        esvalue_cls,
        "invokeMethod",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        2,
        Some(es_ty.clone()),
    );

    let caller_cls = add_static_class(
        &mut m,
        "Lentry/branch_caller/ETSGLOBAL;",
        "ETSGLOBAL",
        Modifiers::PUBLIC,
        None,
    );
    let (tainted_src, _, _) = add_static_fn(
        &mut m,
        caller_cls,
        "taintedSideBranchSource",
        FunctionKind::Function,
        Modifiers::PUBLIC
            .union(Modifiers::STATIC)
            .union(Modifiers::NATIVE),
        0,
        Some(Ty::Any),
    );
    let (cond_fn, _, _) = add_static_fn(
        &mut m,
        caller_cls,
        "branchCond",
        FunctionKind::Function,
        Modifiers::PUBLIC
            .union(Modifiers::STATIC)
            .union(Modifiers::NATIVE),
        0,
        Some(Ty::Static(StaticTy::U1)),
    );
    let (dyn_idx_fn, _, _) = add_static_fn(
        &mut m,
        caller_cls,
        "dynamicIndex",
        FunctionKind::Function,
        Modifiers::PUBLIC
            .union(Modifiers::STATIC)
            .union(Modifiers::NATIVE),
        0,
        Some(Ty::Static(StaticTy::I32)),
    );
    let (escape_helper, _, _) = add_static_fn(
        &mut m,
        caller_cls,
        "escapeArrayHelper",
        FunctionKind::Function,
        Modifiers::PUBLIC
            .union(Modifiers::STATIC)
            .union(Modifiers::NATIVE),
        1,
        Some(Ty::Static(StaticTy::Void)),
    );

    // CFG: `entry_b` writes `arr1[0] = wrap("benign")`, `arr2[0] = wrap("benign")` (dominating stores!),
    // then branches to `side_b` (which overwrites `arr1[0] = wrap(taintedSource())` and
    // `arr2[0] = wrap(taintedSource())` on a non-dominating side path!) or directly to `join_b`.
    let (cctor_fid, Some(entry_b), _) = add_static_fn(
        &mut m,
        caller_cls,
        "<cctor>",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::STATIC),
        0,
        Some(Ty::Static(StaticTy::Void)),
    ) else {
        panic!("expected body block");
    };
    let side_b = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    let join_b = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    m.functions[cctor_fid.index()]
        .blocks
        .extend([side_b, join_b]);
    m.blocks[side_b.index()].preds.push(Edge {
        from: entry_b,
        kind: EdgeKind::Normal,
    });
    m.blocks[join_b.index()].preds.extend([
        Edge {
            from: entry_b,
            kind: EdgeKind::Normal,
        },
        Edge {
            from: side_b,
            kind: EdgeKind::Normal,
        },
    ]);

    let one_v = emit_i32(&mut m, entry_b, 1);
    let zero_v = emit_i32(&mut m, entry_b, 0);
    let benign_s = emit_str(&mut m, entry_b, "benign");
    let benign_wrapped = emit_val_ty(
        &mut m,
        entry_b,
        Op::CallStatic {
            callee: es_wrap,
            args: Box::new([benign_s]),
        },
        es_ty.clone(),
    );

    let arr1 = emit_val_ty(
        &mut m,
        entry_b,
        Op::NewArray {
            array_class: esvalue_arr_cls,
            len: one_v,
        },
        es_arr_ty.clone(),
    );
    emit_void(
        &mut m,
        entry_b,
        Op::StoreElem {
            elem_ty: StaticElemTy::Ref,
            arr: arr1,
            idx: zero_v,
            val: benign_wrapped,
        },
    );

    let arr2 = emit_val_ty(
        &mut m,
        entry_b,
        Op::NewArray {
            array_class: esvalue_arr_cls,
            len: one_v,
        },
        es_arr_ty.clone(),
    );
    emit_void(
        &mut m,
        entry_b,
        Op::StoreElem {
            elem_ty: StaticElemTy::Ref,
            arr: arr2,
            idx: zero_v,
            val: benign_wrapped,
        },
    );

    let cond_v = emit_val_ty(
        &mut m,
        entry_b,
        Op::CallStatic {
            callee: cond_fn,
            args: Box::new([]),
        },
        Ty::Static(StaticTy::U1),
    );
    emit_void(
        &mut m,
        entry_b,
        Op::CondBranch {
            cond: cond_v,
            true_dest: side_b,
            false_dest: join_b,
        },
    );

    // Non-dominating `side_b`: overwrites `arr1[0]` and `arr2[0]` with `ESValue.wrap(taintedSource())`!
    let secret = emit_val(
        &mut m,
        side_b,
        Op::CallStatic {
            callee: tainted_src,
            args: Box::new([]),
        },
    );
    let secret_wrapped = emit_val_ty(
        &mut m,
        side_b,
        Op::CallStatic {
            callee: es_wrap,
            args: Box::new([secret]),
        },
        es_ty.clone(),
    );
    emit_void(
        &mut m,
        side_b,
        Op::StoreElem {
            elem_ty: StaticElemTy::Ref,
            arr: arr1,
            idx: zero_v,
            val: secret_wrapped,
        },
    );
    emit_void(
        &mut m,
        side_b,
        Op::StoreElem {
            elem_ty: StaticElemTy::Ref,
            arr: arr2,
            idx: zero_v,
            val: secret_wrapped,
        },
    );
    emit_void(&mut m, side_b, Op::Branch { dest: join_b });

    // `join_b`:
    // 1) `fnVal.invoke(arr1)`
    // 2) `modVal.invokeMethod("invokeMethodSinkFn", arr2)`
    // 3) `escapedArr` passed to `escapeArrayHelper(escapedArr)` -> must NOT be unpacked!
    // 4) `dynIdxArr` with dynamic `StoreElem(dynIdxArr, dynIdx, ...)` -> must NOT be unpacked!
    let spec_v = emit_str(&mut m, join_b, "./branch_varargs_dyn");
    let null_v = emit_null(&mut m, join_b);
    let mod_val = emit_val_ty(
        &mut m,
        join_b,
        Op::CallStatic {
            callee: es_load,
            args: Box::new([spec_v, null_v]),
        },
        es_ty.clone(),
    );
    let inv_name_v = emit_str(&mut m, join_b, "invokeSinkFn");
    let fn_val = emit_val_ty(
        &mut m,
        join_b,
        Op::CallVirt {
            callee: es_get_prop,
            receiver: mod_val,
            args: Box::new([inv_name_v]),
        },
        es_ty.clone(),
    );
    let _ = emit_val_ty(
        &mut m,
        join_b,
        Op::CallVirt {
            callee: es_invoke,
            receiver: fn_val,
            args: Box::new([arr1]),
        },
        es_ty.clone(),
    );

    let inv_m_name_v = emit_str(&mut m, join_b, "invokeMethodSinkFn");
    let _ = emit_val_ty(
        &mut m,
        join_b,
        Op::CallVirt {
            callee: es_invoke_method,
            receiver: mod_val,
            args: Box::new([inv_m_name_v, arr2]),
        },
        es_ty.clone(),
    );

    let escaped_arr = emit_val_ty(
        &mut m,
        join_b,
        Op::NewArray {
            array_class: esvalue_arr_cls,
            len: one_v,
        },
        es_arr_ty.clone(),
    );
    emit_void(
        &mut m,
        join_b,
        Op::StoreElem {
            elem_ty: StaticElemTy::Ref,
            arr: escaped_arr,
            idx: zero_v,
            val: benign_wrapped,
        },
    );
    let _ = emit_val_ty(
        &mut m,
        join_b,
        Op::CallStatic {
            callee: escape_helper,
            args: Box::new([escaped_arr]),
        },
        Ty::Static(StaticTy::Void),
    );
    let escaped_call_iid = InstId::new(m.insts.len() as u32);
    let _ = emit_val_ty(
        &mut m,
        join_b,
        Op::CallVirt {
            callee: es_invoke,
            receiver: fn_val,
            args: Box::new([escaped_arr]),
        },
        es_ty.clone(),
    );

    let dyn_idx_arr = emit_val_ty(
        &mut m,
        join_b,
        Op::NewArray {
            array_class: esvalue_arr_cls,
            len: one_v,
        },
        es_arr_ty,
    );
    let dyn_idx_v = emit_val_ty(
        &mut m,
        join_b,
        Op::CallStatic {
            callee: dyn_idx_fn,
            args: Box::new([]),
        },
        Ty::Static(StaticTy::I32),
    );
    emit_void(
        &mut m,
        join_b,
        Op::StoreElem {
            elem_ty: StaticElemTy::Ref,
            arr: dyn_idx_arr,
            idx: dyn_idx_v,
            val: benign_wrapped,
        },
    );
    let dyn_idx_call_iid = InstId::new(m.insts.len() as u32);
    let _ = emit_val_ty(
        &mut m,
        join_b,
        Op::CallVirt {
            callee: es_invoke,
            receiver: fn_val,
            args: Box::new([dyn_idx_arr]),
        },
        es_ty.clone(),
    );

    // 5) Zero-store primitive `[I` `NewArray(1)` passed to `fnVal.invoke(prim_i32_arr)` ->
    //    must unpack via `Op::LoadElem { elem_ty: StaticElemTy::I32 }` with result `Ty::Static(StaticTy::I32)`!
    let i32_arr_cls = add_static_class(
        &mut m,
        "[I",
        "i32[]",
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        None,
    );
    let prim_i32_arr = emit_val_ty(
        &mut m,
        join_b,
        Op::NewArray {
            array_class: i32_arr_cls,
            len: one_v,
        },
        Ty::Static(StaticTy::Reference(i32_arr_cls)),
    );
    let _ = emit_val_ty(
        &mut m,
        join_b,
        Op::CallVirt {
            callee: es_invoke,
            receiver: fn_val,
            args: Box::new([prim_i32_arr]),
        },
        es_ty,
    );
    emit_void(&mut m, join_b, Op::Return { value: None });

    assert_verifies_clean(&m, "pre-bridge non-dominating side-branch varargs module");

    let analysis_model = OhosAnalysisModel::default();
    let mut lowered = m.clone();
    analysis_model.prepare_module(&mut lowered);
    assert_verifies_clean(
        &lowered,
        "post-bridge non-dominating side-branch varargs module",
    );

    // Verify `join_b` emitted `Op::LoadElem` for `arr1`, `arr2`, and `prim_i32_arr` with exact
    // descriptor-derived `(elem_ty, result Value.ty)` AND left `escaped_call_iid` and
    // `dyn_idx_call_iid` un-unpacked (`Op::CallVirt` to `es_invoke`)!
    let load_elems: Vec<(ValueId, StaticElemTy, Ty)> = lowered.blocks[join_b.index()]
        .insts
        .iter()
        .filter_map(|&iid| {
            let inst = lowered.inst(iid)?;
            let Op::LoadElem { arr, elem_ty, .. } = &inst.op else {
                return None;
            };
            let res_ty = lowered.value(inst.result?)?.ty.clone();
            Some((*arr, *elem_ty, res_ty))
        })
        .collect();
    assert!(
        load_elems.contains(&(
            arr1,
            StaticElemTy::Ref,
            Ty::Static(StaticTy::Reference(esvalue_cls))
        )) && load_elems.contains(&(
            arr2,
            StaticElemTy::Ref,
            Ty::Static(StaticTy::Reference(esvalue_cls))
        )),
        "expected descriptor-derived Reference(esvalue_cls) LoadElem unpack for arr1 and arr2, got {load_elems:?}"
    );
    assert!(
        load_elems.contains(&(prim_i32_arr, StaticElemTy::I32, Ty::Static(StaticTy::I32))),
        "expected descriptor-derived I32 LoadElem unpack for zero-store [I NewArray, got {load_elems:?}"
    );
    assert!(
        matches!(
            lowered.inst(escaped_call_iid).map(|i| &i.op),
            Some(Op::CallVirt { callee, .. }) if *callee == es_invoke
        ),
        "escaping varargs array must NOT be unpacked away"
    );
    assert!(
        matches!(
            lowered.inst(dyn_idx_call_iid).map(|i| &i.op),
            Some(Op::CallVirt { callee, .. }) if *callee == es_invoke
        ),
        "dynamic-index StoreElem varargs array must NOT be unpacked away"
    );

    let mut cfg = TaintConfig::default();
    apply_ohos_preset(&mut cfg);
    cfg.sources.push(SourceSpec::CallReturn {
        name: "taintedSideBranchSource".into(),
    });
    cfg.sinks.push(SinkSpec::Call {
        name: "jsInvokeBranchSink".into(),
    });
    cfg.sinks.push(SinkSpec::Call {
        name: "jsInvokeMethodBranchSink".into(),
    });

    let report = run_taint(&m, &cfg);
    assert!(
        report
            .hits
            .iter()
            .any(|h| h.sink == "jsInvokeBranchSink" && !h.path.is_empty()),
        "expected taint hit through fnVal.invoke(...arr) from non-dominating side branch store, got {:?}",
        report.hits
    );
    assert!(
        report
            .hits
            .iter()
            .any(|h| h.sink == "jsInvokeMethodBranchSink" && !h.path.is_empty()),
        "expected taint hit through modVal.invokeMethod(\"invokeMethodSinkFn\", ...arr) from non-dominating side branch store, got {:?}",
        report.hits
    );
}

#[test]
fn static_component_v2_initialize_struct_runs_before_about_to_appear_and_build_reporting_hilog_taint()
 {
    let mut m = Module::with_dialect(Dialect::StaticArkTS);

    let entry_ann_cls = add_static_class(
        &mut m,
        "Larkui/component/customComponent/Entry;",
        "Entry",
        Modifiers::PUBLIC
            .union(Modifiers::ANNOTATION)
            .union(Modifiers::EXTERNAL),
        None,
    );
    let comp_v2_ann_cls = add_static_class(
        &mut m,
        "Larkui/stateManagement/decorator/ComponentV2;",
        "ComponentV2",
        Modifiers::PUBLIC
            .union(Modifiers::ANNOTATION)
            .union(Modifiers::EXTERNAL),
        None,
    );
    let options_cls = add_static_class(
        &mut m,
        "Lentry/pages/__Options_SecretV2Page;",
        "__Options_SecretV2Page",
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        None,
    );
    let hilog_cls = add_static_class(
        &mut m,
        "L@ohos/hilog/ETSGLOBAL;",
        "ETSGLOBAL",
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        None,
    );
    let (hilog_info_fid, _, _) = add_static_fn(
        &mut m,
        hilog_cls,
        "info",
        FunctionKind::Function,
        Modifiers::PUBLIC
            .union(Modifiers::STATIC)
            .union(Modifiers::EXTERNAL),
        3,
        Some(Ty::Static(StaticTy::Void)),
    );

    let etsglobal_cls = add_static_class(
        &mut m,
        "Lentry/pages/ETSGLOBAL;",
        "ETSGLOBAL",
        Modifiers::PUBLIC,
        None,
    );
    let (get_secret_fid, _, _) = add_static_fn(
        &mut m,
        etsglobal_cls,
        "getSecretSource",
        FunctionKind::Function,
        Modifiers::PUBLIC
            .union(Modifiers::STATIC)
            .union(Modifiers::NATIVE),
        0,
        Some(Ty::Any),
    );

    let view_cls = add_static_class(
        &mut m,
        "Lentry/pages/SecretV2Page;",
        "SecretV2Page",
        Modifiers::PUBLIC,
        None,
    );
    m.classes[view_cls.index()].annotations.push(Annotation {
        class: entry_ann_cls,
        elements: Vec::new(),
    });
    m.classes[view_cls.index()].annotations.push(Annotation {
        class: comp_v2_ann_cls,
        elements: Vec::new(),
    });
    let secret_field = add_field(&mut m, view_cls, "secret", Ty::Any, Modifiers::PRIVATE);

    // `<ctor>(this)` does NOT initialize `@Local secret` (matching `ets2panda` 1.2 lowering).
    let (_, Some(ctor_b), _) = add_static_fn(
        &mut m,
        view_cls,
        "<ctor>",
        FunctionKind::Constructor,
        Modifiers::PUBLIC,
        0,
        Some(Ty::Static(StaticTy::Void)),
    ) else {
        panic!("expected ctor block");
    };
    emit_void(&mut m, ctor_b, Op::Return { value: None });

    // `__initializeStruct(this, initializers: __Options_SecretV2Page, reuseFlag: u1)`:
    // initializes `this.secret = getSecretSource()`.
    let (init_struct_fid, Some(init_b), init_p) = add_static_fn(
        &mut m,
        view_cls,
        "__initializeStruct",
        FunctionKind::Function,
        Modifiers::PUBLIC,
        2,
        Some(Ty::Static(StaticTy::Void)),
    ) else {
        panic!("expected __initializeStruct block");
    };
    m.values[init_p[1].index()].ty = Ty::Static(StaticTy::Reference(options_cls));
    m.values[init_p[2].index()].ty = Ty::Static(StaticTy::U1);
    if let Some(sig) = m.functions[init_struct_fid.index()].sig.as_mut() {
        sig.param_tys = vec![
            Ty::Static(StaticTy::Reference(view_cls)),
            Ty::Static(StaticTy::Reference(options_cls)),
            Ty::Static(StaticTy::U1),
        ];
    }
    let tok = emit_val(
        &mut m,
        init_b,
        Op::CallStatic {
            callee: get_secret_fid,
            args: Box::new([]),
        },
    );
    emit_void(
        &mut m,
        init_b,
        Op::StoreField {
            obj: init_p[0],
            class: view_cls,
            field: secret_field,
            val: tok,
        },
    );
    emit_void(&mut m, init_b, Op::Return { value: None });

    let (about_fid, Some(about_b), _) = add_static_fn(
        &mut m,
        view_cls,
        "aboutToAppear",
        FunctionKind::Function,
        Modifiers::PUBLIC,
        0,
        Some(Ty::Static(StaticTy::Void)),
    ) else {
        panic!("expected aboutToAppear block");
    };
    emit_void(&mut m, about_b, Op::Return { value: None });

    // `_build(this, memoCtx)` reads `this.secret` and logs to `hilog.info(0, "V2", this.secret)`.
    let (build_fid, Some(build_b), build_p) = add_static_fn(
        &mut m,
        view_cls,
        "_build",
        FunctionKind::Function,
        Modifiers::PUBLIC,
        1,
        Some(Ty::Static(StaticTy::Void)),
    ) else {
        panic!("expected _build block");
    };
    let loaded_secret = emit_val(
        &mut m,
        build_b,
        Op::LoadField {
            obj: build_p[0],
            class: view_cls,
            field: secret_field,
        },
    );
    let domain = emit_i32(&mut m, build_b, 0);
    let tag = emit_str(&mut m, build_b, "V2");
    let _ = emit_val(
        &mut m,
        build_b,
        Op::CallStatic {
            callee: hilog_info_fid,
            args: Box::new([domain, tag, loaded_secret]),
        },
    );
    emit_void(&mut m, build_b, Op::Return { value: None });

    assert_verifies_clean(
        &m,
        "pre-harness static @ComponentV2 __initializeStruct module",
    );

    let analysis_model = OhosAnalysisModel::default();
    let links = ModuleLinkTable::build(&m);
    let plan = analysis_model.plan_entry(&m, &links, None);
    assert_eq!(plan.components.len(), 1);
    let comp_spec = &plan.components[0];
    let creation_fids: Vec<FuncId> = comp_spec.creation_calls.iter().map(|c| c.func).collect();
    assert_eq!(
        creation_fids,
        vec![init_struct_fid, about_fid],
        "__initializeStruct must run in creation_calls BEFORE aboutToAppear"
    );
    assert_eq!(
        comp_spec.creation_calls[0].args,
        vec![
            erek_analysis::lifecycle::LifecycleArgSpec::FreshEmptyObject,
            erek_analysis::lifecycle::LifecycleArgSpec::Undefined,
        ],
        "__initializeStruct dummy args must match reference vs primitive formal types"
    );
    assert!(
        comp_spec.steady_calls.iter().any(|c| c.func == build_fid),
        "_build must be scheduled in steady_calls"
    );

    let mut harnessed = m.clone();
    let _ = plan.append(&mut harnessed);
    assert_verifies_clean(
        &harnessed,
        "synthesized static @ComponentV2 __initializeStruct harness",
    );

    let mut cfg = ohos_preset();
    cfg.sources.push(SourceSpec::CallReturn {
        name: "getSecretSource".into(),
    });
    let report = run_taint(&m, &cfg);
    assert!(
        report
            .hits
            .iter()
            .any(|h| h.sink.contains("hilog.info") && !h.path.is_empty()),
        "expected __initializeStruct -> this.secret -> _build -> hilog.info taint hit, got {:?}",
        report.hits
    );
}

#[test]
fn interop_hygiene_filters_compiler_helpers_ignores_user_esvalue_rejects_ambiguous_exports_and_handles_bodyless_instance_sig()
 {
    let mut m = Module::new();

    // 1) User-defined non-external `Lapp/custom/ESValue;` with concrete `load` / `invoke` bodies:
    //    must NEVER be misclassified as `std.interop.ESValue`!
    let user_esval_cls = add_static_class(
        &mut m,
        "Lapp/custom/ESValue;",
        "ESValue",
        Modifiers::PUBLIC,
        None,
    );
    let (user_load_fid, Some(ul_b), ul_p) = add_static_fn(
        &mut m,
        user_esval_cls,
        "load",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::STATIC),
        1,
        Some(Ty::Static(StaticTy::Reference(user_esval_cls))),
    ) else {
        panic!("expected body");
    };
    let uobj = emit_val_ty(
        &mut m,
        ul_b,
        Op::NewObject {
            class: user_esval_cls,
        },
        Ty::Static(StaticTy::Reference(user_esval_cls)),
    );
    let _ = ul_p;
    emit_void(&mut m, ul_b, Op::Return { value: Some(uobj) });

    let (user_invoke_fid, Some(ui_b), _) = add_static_fn(
        &mut m,
        user_esval_cls,
        "invoke",
        FunctionKind::Function,
        Modifiers::PUBLIC,
        0,
        Some(Ty::Static(StaticTy::Void)),
    ) else {
        panic!("expected body");
    };
    emit_void(&mut m, ui_b, Op::Return { value: None });

    let static_caller_cls = add_static_class(
        &mut m,
        "Lapp/custom/ETSGLOBAL;",
        "ETSGLOBAL",
        Modifiers::PUBLIC,
        None,
    );
    let (_, Some(sc_b), _) = add_static_fn(
        &mut m,
        static_caller_cls,
        "<cctor>",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::STATIC),
        0,
        Some(Ty::Static(StaticTy::Void)),
    ) else {
        panic!("expected body");
    };
    let s_arg = emit_str(&mut m, sc_b, "./dyn_target");
    let loaded_user = emit_val_ty(
        &mut m,
        sc_b,
        Op::CallStatic {
            callee: user_load_fid,
            args: Box::new([s_arg]),
        },
        Ty::Static(StaticTy::Reference(user_esval_cls)),
    );
    let user_invoke_call_iid = InstId::new(m.insts.len() as u32);
    let _ = emit_val_ty(
        &mut m,
        sc_b,
        Op::CallVirt {
            callee: user_invoke_fid,
            receiver: loaded_user,
            args: Box::new([]),
        },
        Ty::Static(StaticTy::Void),
    );
    emit_void(&mut m, sc_b, Op::Return { value: None });

    // 2) Static package `Lpkg_clean/ETSGLOBAL;` with:
    //    - legitimate underscore user export `_legitExport(x)`
    //    - compiler synthetic helpers `%%lambda-0` and `gensym%%_helper` (must be filtered!)
    let clean_pkg_cls = add_static_class(
        &mut m,
        "Lpkg_clean/ETSGLOBAL;",
        "ETSGLOBAL",
        Modifiers::PUBLIC,
        None,
    );
    let (clean_sink_fid, _, _) = add_static_fn(
        &mut m,
        clean_pkg_cls,
        "cleanNativeSink",
        FunctionKind::Function,
        Modifiers::PUBLIC
            .union(Modifiers::STATIC)
            .union(Modifiers::NATIVE),
        1,
        Some(Ty::Static(StaticTy::Void)),
    );
    let (_, Some(legit_b), legit_p) = add_static_fn(
        &mut m,
        clean_pkg_cls,
        "_legitExport",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::STATIC),
        1,
        Some(Ty::Static(StaticTy::Void)),
    ) else {
        panic!("expected body");
    };
    let _ = emit_val(
        &mut m,
        legit_b,
        Op::CallStatic {
            callee: clean_sink_fid,
            args: Box::new([legit_p[0]]),
        },
    );
    emit_void(&mut m, legit_b, Op::Return { value: None });

    let (_, Some(synth1_b), _) = add_static_fn(
        &mut m,
        clean_pkg_cls,
        "%%lambda-0",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::STATIC),
        0,
        Some(Ty::Static(StaticTy::Void)),
    ) else {
        panic!("expected body");
    };
    emit_void(&mut m, synth1_b, Op::Return { value: None });

    let (_, Some(synth2_b), _) = add_static_fn(
        &mut m,
        clean_pkg_cls,
        "gensym%%_helper",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::STATIC),
        0,
        Some(Ty::Static(StaticTy::Void)),
    ) else {
        panic!("expected body");
    };
    emit_void(&mut m, synth2_b, Op::Return { value: None });

    // 3) Static class `Lpkg_clean/NativeWorker;` with a bodyless `NATIVE` instance method
    //    `send(this, payload)` whose `fd.params` is empty and `fd.sig.param_tys` includes
    //    `[Ref(NativeWorker), Any]` (matching real `erek-abc-ir` static_lift headers!).
    let worker_cls = add_static_class(
        &mut m,
        "Lpkg_clean/NativeWorker;",
        "NativeWorker",
        Modifiers::PUBLIC,
        None,
    );
    let (_, Some(wctor_b), _) = add_static_fn(
        &mut m,
        worker_cls,
        "<ctor>",
        FunctionKind::Constructor,
        Modifiers::PUBLIC,
        0,
        Some(Ty::Static(StaticTy::Void)),
    ) else {
        panic!("expected body");
    };
    emit_void(&mut m, wctor_b, Op::Return { value: None });

    let send_fid = FuncId::new(m.functions.len() as u32);
    let send_sym = m.sym.intern("send");
    let mut send_fd = FunctionData::with_dialect_and_modifiers(
        worker_cls,
        send_sym,
        FunctionKind::Function,
        Dialect::StaticArkTS,
        Modifiers::PUBLIC.union(Modifiers::NATIVE),
    );
    send_fd.sig = Some(Signature {
        return_ty: Some(Ty::Static(StaticTy::Void)),
        param_tys: vec![Ty::Static(StaticTy::Reference(worker_cls)), Ty::Any],
    });
    m.functions.push(send_fd);
    m.classes[worker_cls.index()].methods.push(send_fid);

    // 4) Two distinct static `ETSGLOBAL` packages `Lteam_a/shared/ETSGLOBAL;` and
    //    `Lteam_b/shared/ETSGLOBAL;` both exporting `collideFn`: ambiguous suffix import
    //    `import { collideFn } from "./shared"` must NOT silently bind `team_a`!
    for desc in ["Lteam_a/shared/ETSGLOBAL;", "Lteam_b/shared/ETSGLOBAL;"] {
        let gcid = add_static_class(&mut m, desc, "ETSGLOBAL", Modifiers::PUBLIC, None);
        let (_, Some(cb), _) = add_static_fn(
            &mut m,
            gcid,
            "collideFn",
            FunctionKind::Function,
            Modifiers::PUBLIC.union(Modifiers::STATIC),
            1,
            Some(Ty::Static(StaticTy::Void)),
        ) else {
            panic!("expected body");
        };
        emit_void(&mut m, cb, Op::Return { value: None });
    }

    // Dynamic 1.1 importer:
    // - `import * as CleanNs from "pkg_clean"` -> calls `CleanNs._legitExport(src())`
    // - `import { NativeWorker } from "pkg_clean"` -> `new NativeWorker().send(src())`
    // - `import { collideFn } from "./shared"` -> ambiguous, must stay `LoadModuleVar`!
    let mut esm = EsModule::default();
    let req_clean = m.sym.intern("pkg_clean");
    let req_shared = m.sym.intern("./shared");
    let ns_sym = m.sym.intern("CleanNs");
    let worker_sym = m.sym.intern("NativeWorker");
    let collide_sym = m.sym.intern("collideFn");
    esm.module_requests.push(ModuleRequest {
        specifier: req_clean,
        lazy: false,
    });
    esm.module_requests.push(ModuleRequest {
        specifier: req_shared,
        lazy: false,
    });
    esm.imports.push(ImportDecl::Namespace {
        local_name: ns_sym,
        module_request: req_clean,
    });
    esm.imports.push(ImportDecl::Regular {
        local_name: worker_sym,
        import_name: worker_sym,
        module_request: req_clean,
    });
    esm.imports.push(ImportDecl::Regular {
        local_name: collide_sym,
        import_name: collide_sym,
        module_request: req_shared,
    });
    let (_, _, dyn_b) = add_dynamic_esm_class(
        &mut m,
        "L&entry/src/main/ets/dyn_target&;",
        "&entry/src/main/ets/dyn_target&",
        esm,
    );
    let ns_val = emit_val(&mut m, dyn_b, Op::GetModuleNamespace { index: 0 });
    let worker_ctor_val = emit_val(
        &mut m,
        dyn_b,
        Op::LoadModuleVar {
            index: 0,
            kind: ModuleVarKind::External,
        },
    );
    let ambig_load_iid = InstId::new(m.insts.len() as u32);
    let _ambig_val = emit_val(
        &mut m,
        dyn_b,
        Op::LoadModuleVar {
            index: 1,
            kind: ModuleVarKind::External,
        },
    );

    let src_sym = m.sym.intern("dynHygieneSource");
    let src_fn = emit_val(
        &mut m,
        dyn_b,
        Op::TryGetGlobal {
            name: src_sym,
            default: None,
        },
    );
    let secret = emit_val(
        &mut m,
        dyn_b,
        Op::Call {
            callee: src_fn,
            this: None,
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );
    let legit_sym = m.sym.intern("_legitExport");
    let legit_fn = emit_val(
        &mut m,
        dyn_b,
        Op::LoadProp {
            object: ns_val,
            name: legit_sym,
        },
    );
    let _ = emit_val(
        &mut m,
        dyn_b,
        Op::Call {
            callee: legit_fn,
            this: Some(ns_val),
            args: vec![secret],
            kind: CallKind::Direct,
        },
    );

    let w_inst = emit_val(
        &mut m,
        dyn_b,
        Op::Call {
            callee: worker_ctor_val,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
    );
    let w_send = emit_val(
        &mut m,
        dyn_b,
        Op::LoadProp {
            object: w_inst,
            name: send_sym,
        },
    );
    let _ = emit_val(
        &mut m,
        dyn_b,
        Op::Call {
            callee: w_send,
            this: Some(w_inst),
            args: vec![secret],
            kind: CallKind::Direct,
        },
    );
    emit_void(&mut m, dyn_b, Op::Return { value: None });

    assert_verifies_clean(&m, "pre-bridge interop hygiene module");

    let analysis_model = OhosAnalysisModel::default();
    assert!(analysis_model.needs_prepare_module(&m));
    let mut lowered = m.clone();
    analysis_model.prepare_module(&mut lowered);
    assert_verifies_clean(&lowered, "post-bridge interop hygiene module");

    // a) User `Lapp/custom/ESValue;::invoke` must NOT be rewritten!
    assert!(
        matches!(
            lowered.inst(user_invoke_call_iid).map(|i| &i.op),
            Some(Op::CallVirt { callee, .. }) if *callee == user_invoke_fid
        ),
        "user-defined Lapp/custom/ESValue;::invoke must not be misclassified as stdlib ESValue"
    );

    // b) Ambiguous `./shared` `collideFn` import must NOT be rewritten!
    assert!(
        matches!(
            lowered.inst(ambig_load_iid).map(|i| &i.op),
            Some(Op::LoadModuleVar { index: 1, .. })
        ),
        "ambiguous named import across multiple ETSGLOBAL classes must not bind arbitrary first match"
    );

    // c) Bridged `CleanNs` object literal must contain `_legitExport` and exclude `%%lambda-0`, `gensym%%_helper`, `<cctor>`!
    let ns_shape = lowered.blocks[dyn_b.index()]
        .insts
        .iter()
        .find_map(|&iid| match &lowered.inst(iid)?.op {
            Op::AllocObject { shape } => Some(*shape),
            _ => None,
        })
        .expect("CleanNs rewritten to AllocObject");
    let Some(ConstView::ObjectLiteral(entries)) = lowered.consts.get(ns_shape) else {
        panic!("expected ObjectLiteral shape");
    };
    let exported_keys: Vec<&str> = entries
        .iter()
        .filter_map(|entry| match lowered.consts.get(entry.key) {
            Some(ConstView::String(s)) => lowered.sym.resolve(s),
            _ => None,
        })
        .collect();
    assert!(
        exported_keys.contains(&"_legitExport"),
        "expected underscore-prefixed user export _legitExport in {exported_keys:?}"
    );
    for forbidden in ["%%lambda-0", "gensym%%_helper", "<cctor>"] {
        assert!(
            !exported_keys.contains(&forbidden),
            "compiler helper {forbidden} must be filtered from {exported_keys:?}"
        );
    }

    // d) Bodyless instance `NativeWorker::send(this, payload)` trampoline must have `3 + 1 = 4` params (subtracting 1 for implicit `this`)!
    let send_tramp_name = format!("__erek_ohos_static_inst${}", send_fid.index());
    let send_tramp_fd = lowered
        .functions
        .iter()
        .find(|fd| lowered.sym.resolve(fd.name) == Some(send_tramp_name.as_str()))
        .expect("synthesized instance trampoline for NativeWorker::send");
    assert_eq!(
        send_tramp_fd.params.len(),
        4,
        "bodyless non-STATIC StaticArkTS method with 2 sig.param_tys (this + 1 arg) must produce 3 + 1 = 4 dynamic trampoline params"
    );

    // e) Pure-1.2 module interning `"ESValue"` has `needs_prepare_module == false`!
    let mut pure_static = Module::with_dialect(Dialect::StaticArkTS);
    let _ = pure_static.sym.intern("ESValue");
    let _ = pure_static.sym.intern("Lstd/interop/ESValue;");
    let ps_cls = add_static_class(
        &mut pure_static,
        "Lpure/ETSGLOBAL;",
        "ETSGLOBAL",
        Modifiers::PUBLIC,
        None,
    );
    let (_, Some(ps_b), _) = add_static_fn(
        &mut pure_static,
        ps_cls,
        "<cctor>",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::STATIC),
        0,
        Some(Ty::Static(StaticTy::Void)),
    ) else {
        panic!("expected body");
    };
    emit_void(&mut pure_static, ps_b, Op::Return { value: None });
    assert!(
        !analysis_model.needs_prepare_module(&pure_static),
        "pure-1.2 module without DynamicEcma functions must return false from needs_prepare_module"
    );

    // f) End-to-end taint hits BOTH `cleanNativeSink` (via `_legitExport`) and `NativeWorker.send`!
    let mut cfg = TaintConfig::default();
    apply_ohos_preset(&mut cfg);
    cfg.sources.push(SourceSpec::CallReturn {
        name: "dynHygieneSource".into(),
    });
    cfg.sinks.push(SinkSpec::Call {
        name: "cleanNativeSink".into(),
    });
    cfg.sinks.push(SinkSpec::Call {
        name: "NativeWorker.send".into(),
    });
    let report = run_taint(&m, &cfg);
    assert!(
        report.hits.iter().any(|h| h.sink == "cleanNativeSink"),
        "expected CleanNs._legitExport -> cleanNativeSink taint hit, got {:?}",
        report.hits
    );
    assert!(
        report.hits.iter().any(|h| h.sink == "NativeWorker.send"),
        "expected new NativeWorker().send -> NativeWorker.send taint hit, got {:?}",
        report.hits
    );
}

#[test]
fn interop_phi_worklist_preserves_conflict_and_param_taint_and_bridges_deep_reverse_chain() {
    use erek_ir::{FuncBuilder, frame::FrameAbi};

    fn build_sfn<'a>(m: &'a mut Module, c: ClassId, name: &str, ps: &[Ty]) -> FuncBuilder<'a> {
        let fk = FunctionKind::Function;
        let (sym, abi) = (m.sym.intern(name), FrameAbi::for_static_arkts(true));
        let mut b = FuncBuilder::in_class(m, c, sym, fk, Dialect::StaticArkTS, abi, ps);
        if name == "<cctor>" {
            b.set_role(FuncRole::ClassStaticInit);
        }
        b.set_modifiers(Modifiers::PUBLIC.union(Modifiers::STATIC));
        let return_ty = Some(Ty::Static(StaticTy::Void));
        b.set_sig(Some(Signature {
            return_ty,
            param_tys: ps.to_vec(),
        }));
        b
    }

    #[derive(Clone, Copy)]
    enum Dyn {
        Clean,
        Arg0,
        Sink(&'static str, usize, bool),
        Mut(&'static str, &'static str),
        Prop(&'static str, &'static str),
    }
    let dyn_specs = [
        ("safeSanitizer", Dyn::Clean),
        ("passthroughFn", Dyn::Arg0),
        ("paramKnownTarget", Dyn::Sink("jsParamKnownSink", 1, true)),
        ("lazyCacheTarget", Dyn::Sink("jsLazyCacheSink", 1, false)),
        ("deepChainTarget", Dyn::Sink("jsDeepSink", 1, false)),
        ("fillToken", Dyn::Mut("token", "jsMutSource")),
        ("sinkObjProp", Dyn::Prop("secret", "jsPropSink")),
        ("sinkFirst", Dyn::Sink("jsRtFirstSink", 2, false)),
    ];
    let (mut m, fk, mut esm) = (Module::new(), FunctionKind::Function, EsModule::default());
    for (exp, _) in dyn_specs {
        let s = m.sym.intern(exp);
        esm.exports.push(ExportDecl::Local {
            export_name: s,
            local_name: s,
        });
    }
    let rec = "&entry/src/main/ets/dyn_phi_targets&";
    let (dyn_cid, _, dyn_init_b) =
        add_dynamic_esm_class(&mut m, "L&entry/src/main/ets/dyn_phi_targets&;", rec, esm);

    let call_g = |m: &mut Module, blk: BlockId, g: &str, args: Vec<ValueId>| {
        let (name, default) = (m.sym.intern(g), None);
        let callee = emit_val(m, blk, Op::TryGetGlobal { name, default });
        let op = Op::Call {
            callee,
            this: None,
            args,
            kind: CallKind::Dynamic,
        };
        emit_val(m, blk, op)
    };
    let mut deep_fid = FuncId::new(0);
    for (slot, (fn_name, body)) in dyn_specs.into_iter().enumerate() {
        let arity = if let Dyn::Sink(_, a, _) = body { a } else { 1 };
        let (fid, blk, ps) = add_dynamic_fn(&mut m, dyn_cid, fn_name, fk, arity);
        let object = ps[3];
        let value = match body {
            Dyn::Clean => Some(emit_str(&mut m, blk, "clean")),
            Dyn::Arg0 => Some(object),
            Dyn::Sink(g, _, clean) => {
                let _ = call_g(&mut m, blk, g, vec![object]);
                clean.then(|| emit_str(&mut m, blk, "clean"))
            }
            Dyn::Mut(prop, src_g) => {
                let (name, value) = (m.sym.intern(prop), call_g(&mut m, blk, src_g, Vec::new()));
                let op = Op::StoreProp {
                    object,
                    name,
                    value,
                };
                emit_void(&mut m, blk, op);
                None
            }
            Dyn::Prop(prop, sink_g) => {
                let name = m.sym.intern(prop);
                let v = emit_val(&mut m, blk, Op::LoadProp { object, name });
                let _ = call_g(&mut m, blk, sink_g, vec![v]);
                None
            }
        };
        emit_void(&mut m, blk, Op::Return { value });
        let df = Op::DefineFunc {
            body: fid,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: arity as u16,
        };
        let (index, value) = (slot as u32, emit_val(&mut m, dyn_init_b, df));
        emit_void(&mut m, dyn_init_b, Op::StoreModuleVar { index, value });
        if fn_name == "deepChainTarget" {
            deep_fid = fid;
        }
    }
    emit_void(&mut m, dyn_init_b, Op::Return { value: None });
    let (pub_m, void_ty) = (Modifiers::PUBLIC, Ty::Static(StaticTy::Void));
    let pub_s = pub_m.union(Modifiers::STATIC);
    let ext = pub_m.union(Modifiers::EXTERNAL);
    let (ext_s, nat_s) = (ext.union(Modifiers::STATIC), pub_s.union(Modifiers::NATIVE));
    let es_cls = add_static_class(&mut m, "Lstd/interop/ESValue;", "ESValue", ext, None);
    let es_arr_cls = add_static_class(&mut m, "[Lstd/interop/ESValue;", "ESValue[]", ext, None);
    let jsr_cls = add_static_class(&mut m, "Lstd/interop/js/JSRuntime;", "JSRuntime", ext, None);
    let es_ty = Ty::Static(StaticTy::Reference(es_cls));
    let host_cls = add_static_class(&mut m, "Lentry/phi/ETSGLOBAL;", "ETSGLOBAL", pub_m, None);
    let cached_fld = add_field(&mut m, host_cls, "cachedMod", es_ty.clone(), pub_s);
    let es_fn = |m: &mut Module, n, md, a, r| add_static_fn(m, es_cls, n, fk, md, a, Some(r)).0;
    let es1 = |m: &mut Module, n, md| es_fn(m, n, md, 1, es_ty.clone());
    let host_fn = |m: &mut Module, n, a, r| add_static_fn(m, host_cls, n, fk, nat_s, a, Some(r)).0;
    let [es_load, es_wrap] = ["load", "wrapString"].map(|n| es1(&mut m, n, ext_s));
    let [es_prop, es_invoke] = ["getProperty", "invoke"].map(|n| es1(&mut m, n, ext));
    let es_empty_obj = es_fn(&mut m, "instantiateEmptyObject", ext_s, 0, es_ty.clone());
    let es_set_prop = es_fn(&mut m, "setProperty", ext, 2, void_ty.clone());
    let es_inv_method = es_fn(&mut m, "invokeMethod", ext, 2, es_ty.clone());
    let es_to_str = es_fn(&mut m, "toString", ext, 0, Ty::Any);
    let jsr_invoke = add_static_fn(&mut m, jsr_cls, "invoke", fk, ext_s, 3, Some(es_ty.clone())).0;
    let flag_fn = host_fn(&mut m, "flag", 0, Ty::Static(StaticTy::U1));
    let unknown_cb_fn = host_fn(&mut m, "opaqueCb", 0, es_ty.clone());
    let srcs_a = ["srcConflict", "srcParam", "srcCache"];
    let srcs_b = ["srcDeep", "srcPosProp", "srcJsRt"];
    let [src_conflict, src_param, src_cache] = srcs_a.map(|n| host_fn(&mut m, n, 0, Ty::Any));
    let [src_deep, src_pos_prop, src_js_rt] = srcs_b.map(|n| host_fn(&mut m, n, 0, Ty::Any));
    let sk_fns = ["sinkConflict", "sinkParam", "sinkMutArg"];
    let [sink_conflict, sink_param, sink_mut_arg] =
        sk_fns.map(|n| host_fn(&mut m, n, 1, void_ty.clone()));
    let load_split = |b: &mut FuncBuilder<'_>, t: BlockId, f: BlockId| {
        let sp = b.const_str("./dyn_phi_targets");
        let mv = b.call_static(es_load, [sp]);
        let cond = b.call_static(flag_fn, []);
        b.cond_branch(cond, t, f);
        mv
    };
    let prop_arm = |b: &mut FuncBuilder<'_>, blk: BlockId, mv: ValueId, key: &str, dst: BlockId| {
        b.switch_to_block(blk);
        let k = b.const_str(key);
        let v = b.call_virt(es_prop, mv, [k]);
        b.branch(dst);
        v
    };
    let mixed_phi = |b: &mut FuncBuilder<'_>, key: Option<&str>| {
        let (ent, [th, jn]) = (b.entry_block(), std::array::from_fn(|_| b.new_block()));
        let (p0, mut kv) = (b.param(0).unwrap(), load_split(b, th, jn));
        if let Some(k) = key {
            kv = prop_arm(b, th, kv, k, jn);
        } else {
            b.switch_to_block(th);
            b.branch(jn);
        }
        b.switch_to_block(jn);
        b.emit_phi(vec![(th, kv), (ent, p0)], es_ty.clone())
    };
    let pack_arr = |b: &mut FuncBuilder<'_>, elem: ValueId| {
        let (one, zero) = (b.const_i32(1), b.const_i32(0));
        let arr = b.new_array(es_arr_cls, one);
        b.store_elem(arr, zero, elem, StaticElemTy::Ref);
        arr
    };
    let wrap_src = |b: &mut FuncBuilder<'_>, src: FuncId| {
        let sec = b.call_static(src, []);
        b.call_static(es_wrap, [sec])
    };
    let vcall_id = |b: &mut FuncBuilder<'_>, callee, recv, args: &[ValueId]| {
        let iid = InstId::new(b.module().insts.len() as u32);
        (iid, b.call_virt(callee, recv, args))
    };
    let fin = |mut b: FuncBuilder<'_>, iid: InstId| {
        b.ret(None);
        (b.finish(), iid)
    };
    let invoke_to_sink = |mut b: FuncBuilder<'_>, recv: ValueId, src: FuncId, sink: FuncId| {
        let wrap = wrap_src(&mut b, src);
        let arr = pack_arr(&mut b, wrap);
        let (iid, ret) = vcall_id(&mut b, es_invoke, recv, &[arr]);
        let s = b.call_virt(es_to_str, ret, []);
        let _ = b.call_static(sink, [s]);
        fin(b, iid)
    };
    let p_tys = std::slice::from_ref(&es_ty);

    let (fn_conflict, conflict_invoke_iid) = {
        let mut b = build_sfn(&mut m, host_cls, "runReverseConflictPhi", &[]);
        let [c_then, c_join, c_else] = std::array::from_fn(|_| b.new_block());
        let mv = load_split(&mut b, c_then, c_else);
        let safe_v = prop_arm(&mut b, c_then, mv, "safeSanitizer", c_join);
        let pass_v = prop_arm(&mut b, c_else, mv, "passthroughFn", c_join);
        b.switch_to_block(c_join);
        let phi_v = b.emit_phi(vec![(c_then, safe_v), (c_else, pass_v)], es_ty.clone());
        invoke_to_sink(b, phi_v, src_conflict, sink_conflict)
    };
    let (fn_param, param_invoke_iid) = {
        let mut b = build_sfn(&mut m, host_cls, "runUnknownParamPhi", p_tys);
        let phi_v = mixed_phi(&mut b, Some("paramKnownTarget"));
        invoke_to_sink(b, phi_v, src_param, sink_param)
    };
    let (fn_cache, cache_invoke_iid) = {
        let mut b = build_sfn(&mut m, host_cls, "runLazyStaticCachePhi", &[]);
        let (l_entry, [l_init, l_join]) = (b.entry_block(), std::array::from_fn(|_| b.new_block()));
        let m0 = b.load_static_field(host_cls, cached_fld);
        let cond = b.call_static(flag_fn, []);
        b.cond_branch(cond, l_init, l_join);
        b.switch_to_block(l_init);
        let sp = b.const_str("./dyn_phi_targets");
        let m1 = b.call_static(es_load, [sp]);
        b.store_static_field(host_cls, cached_fld, m1);
        b.branch(l_join);
        b.switch_to_block(l_join);
        let phi_m = b.emit_phi(vec![(l_entry, m0), (l_init, m1)], es_ty.clone());
        let (mname, w) = (b.const_str("lazyCacheTarget"), wrap_src(&mut b, src_cache));
        let arr = pack_arr(&mut b, w);
        let (iid, _) = vcall_id(&mut b, es_inv_method, phi_m, &[mname, arr]);
        fin(b, iid)
    };
    let (fn_deep, deep_invoke_iid) = {
        let mut b = build_sfn(&mut m, host_cls, "runDeepReverseChain", &[]);
        let [b6, b5, b4, b3, b2, b1a, b1b] = std::array::from_fn(|_| b.new_block());
        let mv = load_split(&mut b, b1a, b1b);
        let h1 = prop_arm(&mut b, b1a, mv, "deepChainTarget", b2);
        let h1b = prop_arm(&mut b, b1b, mv, "deepChainTarget", b4);
        b.switch_to_block(b2);
        let h2 = b.emit_val(Op::Mov { src: h1 }, es_ty.clone());
        b.branch(b3);
        b.switch_to_block(b3);
        let h3 = b.check_cast(h2, es_cls, false);
        b.ets_null_check(h3);
        b.branch(b4);
        b.switch_to_block(b4);
        let h4 = b.emit_phi(vec![(b3, h3), (b1b, h1b)], es_ty.clone());
        b.branch(b5);
        b.switch_to_block(b5);
        let receiver = b.emit_val(Op::Mov { src: h4 }, es_ty.clone());
        b.branch(b6);
        b.switch_to_block(b6);
        let w = wrap_src(&mut b, src_deep);
        let arr = pack_arr(&mut b, w);
        let (iid, _) = vcall_id(&mut b, es_invoke, receiver, &[arr]);
        fin(b, iid)
    };
    let (fn_mut, mut_invoke_iid) = {
        let mut b = build_sfn(&mut m, host_cls, "runMutateArgPhi", p_tys);
        let phi_f = mixed_phi(&mut b, Some("fillToken"));
        let out = b.call_static(es_empty_obj, []);
        let (arr, k_tok) = (pack_arr(&mut b, out), b.const_str("token"));
        let (iid, _) = vcall_id(&mut b, es_invoke, phi_f, &[arr]);
        let tok = b.call_virt(es_prop, out, [k_tok]);
        let s = b.call_virt(es_to_str, tok, []);
        let _ = b.call_static(sink_mut_arg, [s]);
        fin(b, iid)
    };
    let (fn_pos, pos_invoke_iid) = {
        let mut b = build_sfn(&mut m, host_cls, "runPosPropPhi", p_tys);
        let (phi_m, obj) = (mixed_phi(&mut b, None), b.call_static(es_empty_obj, []));
        let (k_sec, w_sec) = (b.const_str("secret"), wrap_src(&mut b, src_pos_prop));
        let _ = b.call_virt(es_set_prop, obj, [k_sec, w_sec]);
        let mname = b.const_str("sinkObjProp");
        let (iid, _) = vcall_id(&mut b, es_inv_method, phi_m, &[mname, obj]);
        fin(b, iid)
    };
    let (fn_jsr, jsr_invoke_iid) = {
        let mut b = build_sfn(&mut m, host_cls, "runJsRtInvokePhi", p_tys);
        let phi_f = mixed_phi(&mut b, Some("sinkFirst"));
        let (tainted_v, clean_s) = (wrap_src(&mut b, src_js_rt), b.const_str("clean"));
        let clean_v = b.call_static(es_wrap, [clean_s]);
        let iid = InstId::new(b.module().insts.len() as u32);
        let _ = b.call_static(jsr_invoke, [phi_f, tainted_v, clean_v]);
        fin(b, iid)
    };
    let mut cc = build_sfn(&mut m, host_cls, "<cctor>", &[]);
    let cb = cc.call_static(unknown_cb_fn, []);
    for f in [fn_conflict, fn_cache, fn_deep] {
        let _ = cc.call_static(f, []);
    }
    for f in [fn_param, fn_mut, fn_pos, fn_jsr] {
        let _ = cc.call_static(f, [cb]);
    }
    let _ = fin(cc, InstId::new(0));

    assert_verifies_clean(&m, "pre-bridge interop Phi soundness module");
    let mut lowered = m.clone();
    OhosAnalysisModel::default().prepare_module(&mut lowered);
    assert_verifies_clean(&lowered, "post-bridge interop Phi soundness module");
    let chk_v = |id, exp| matches!(&lowered.inst(id).unwrap().op, Op::CallVirt { callee, .. } if *callee == exp);
    let chk_s = |id, exp| matches!(&lowered.inst(id).unwrap().op, Op::CallStatic { callee, .. } if *callee == exp);
    assert!(chk_v(conflict_invoke_iid, es_invoke) && chk_v(param_invoke_iid, es_invoke));
    assert!(chk_v(mut_invoke_iid, es_invoke) && chk_v(cache_invoke_iid, es_inv_method));
    assert!(chk_v(pos_invoke_iid, es_inv_method));
    assert!(chk_s(jsr_invoke_iid, jsr_invoke) && chk_s(deep_invoke_iid, deep_fid));

    let mut cfg = TaintConfig::default();
    apply_ohos_preset(&mut cfg);
    for s in srcs_a.into_iter().chain(srcs_b).chain(["jsMutSource"]) {
        cfg.sources.push(SourceSpec::CallReturn { name: s.into() });
    }
    let sk_a = ["sinkConflict", "sinkParam", "jsParamKnownSink"];
    let sk_b = ["jsLazyCacheSink", "jsDeepSink", "sinkMutArg"];
    let sk_c = ["jsPropSink", "jsRtFirstSink"];
    for &s in sk_a.iter().chain(&sk_b).chain(&sk_c) {
        cfg.sinks.push(SinkSpec::Call { name: s.into() });
    }
    let hits = run_taint(&m, &cfg).hits;
    for &s in sk_a.iter().chain(&sk_b).chain(&sk_c) {
        assert!(hits.iter().any(|h| h.sink == s && !h.path.is_empty()));
    }
}
