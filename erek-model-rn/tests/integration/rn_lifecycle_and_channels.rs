//! React Native `AppRegistry`, `Linking.getInitialURL().then(...)`, React class
//! & navigation components, `BatchedBridge`, `DeviceEventEmitter` (`rn.device_event`),
//! and `MMKV` (`rn.async_storage`) end-to-end taint & key-isolation tests.

use crate::common::IrTestBuilder;
use erek_analysis::callgraph::{CallGraph, ChannelDomain, ChannelRegistry};
use erek_analysis::dataflow::StaticLexEnvIndex;
use erek_analysis::dataflow::ifds::CallGraphOracle;
use erek_analysis::module_link::ModuleLinkTable;
use erek_ir::frame::FrameAbi;
use erek_ir::module::{
    EsModule, ExportDecl, FuncRole, FunctionKind, ModuleRecord, ModuleRecordKind, ModuleRequest,
};
use erek_ir::op::{Op, PhiInput};
use erek_ir::verify_module;
use erek_model_rn::{
    RN_SPECIFIER_POLICY, RnChannelDomains, RnSymbols, attach_rn_model, build_rn_reactive_index,
    build_rn_reactive_index_with_lex_env_and_channels, extract_rn_bridge_surface,
    recover_metro_modules, rn_preset, synthesize_rn_harness,
};
use erek_taint::driver::{SinkSpec, SourceSpec, TaintConfig, run_taint};

#[test]
fn app_registry_and_linking_get_initial_url_promise_then_flows_to_fetch() {
    let mut b = IrTestBuilder::new();
    let gcid = b.global_cid;
    let abi = FrameAbi::HERMES_DEFAULT;

    // `func_main_0`: `AppRegistry.registerComponent("Main", () => App)`
    let (_f_main, b_main, _) = b.add_func(
        gcid,
        "func_main_0",
        FunctionKind::Function,
        FuncRole::ModuleInit,
        abi,
        0,
    );
    // `App`: `Linking.getInitialURL().then(url => fetch(url))`
    let (f_app, b_app, _p_app) = b.add_func(
        gcid,
        "App",
        FunctionKind::Function,
        FuncRole::Normal,
        abi,
        1,
    );
    let (f_then_cb, b_then_cb, p_then_cb) =
        b.add_func(gcid, "onUrl", FunctionKind::Arrow, FuncRole::Normal, abi, 1);
    let (f_provider, b_provider, _) = b.add_func(
        gcid,
        "provider",
        FunctionKind::Arrow,
        FuncRole::Normal,
        abi,
        0,
    );

    {
        let fetch_fn = b.get_global(b_then_cb, "fetch");
        let undef = b.const_undef(b_then_cb);
        let _ = b.call(b_then_cb, fetch_fn, Some(undef), vec![p_then_cb[1]]);
        b.ret(b_then_cb, None);
    }
    {
        let linking = b.get_global(b_app, "Linking");
        let prom = b.call_method(b_app, linking, "getInitialURL", Vec::new());
        let cb = b.define_func(b_app, f_then_cb, 1);
        let _ = b.call_method(b_app, prom, "then", vec![cb]);
        b.ret(b_app, None);
    }
    {
        let _ = b.new_lex_env(b_main, 1);
        let app_cls = b.define_func(b_main, f_app, 1);
        b.put_lex(b_main, 0, 0, app_cls);

        let app_ref = b.get_lex(b_provider, 0, 0);
        b.ret(b_provider, Some(app_ref));

        let prov_cls = b.define_func(b_main, f_provider, 0);
        let app_reg = b.get_global(b_main, "AppRegistry");
        let app_key = b.const_str(b_main, "Main");
        let _ = b.call_method(
            b_main,
            app_reg,
            "registerComponent",
            vec![app_key, prov_cls],
        );
        b.ret(b_main, None);
    }

    assert!(verify_module(&b.module).is_ok());
    let report = run_taint(&b.module, &rn_preset());
    assert_eq!(
        report.hits.len(),
        1,
        "expected 1 finding (Linking.getInitialURL -> then -> fetch), got: {:?}",
        report.hits
    );
    assert_eq!(report.hits[0].sink, "fetch");
}

#[test]
fn app_registry_constant_and_boolean_sanitized_urls_produce_zero_findings() {
    let mut b = IrTestBuilder::new();
    let gcid = b.global_cid;
    let abi = FrameAbi::HERMES_DEFAULT;

    let (_f_main, b_main, _) = b.add_func(
        gcid,
        "func_main_0",
        FunctionKind::Function,
        FuncRole::ModuleInit,
        abi,
        0,
    );
    let (f_app, b_app, _) = b.add_func(
        gcid,
        "CleanApp",
        FunctionKind::Function,
        FuncRole::Normal,
        abi,
        1,
    );
    let (f_then_cb, b_then_cb, p_then_cb) = b.add_func(
        gcid,
        "onCleanUrl",
        FunctionKind::Arrow,
        FuncRole::Normal,
        abi,
        1,
    );
    let (f_prov, b_prov, _) =
        b.add_func(gcid, "prov", FunctionKind::Arrow, FuncRole::Normal, abi, 0);

    {
        // Pure test `Object.is(url, "https://trusted")` kills taint; `fetch` receives constant URL.
        let obj = b.get_global(b_then_cb, "Object");
        let trusted = b.const_str(b_then_cb, "https://trusted.example");
        let _ = b.call_method(b_then_cb, obj, "is", vec![p_then_cb[1], trusted]);

        let fetch_fn = b.get_global(b_then_cb, "fetch");
        let undef = b.const_undef(b_then_cb);
        let static_url = b.const_str(b_then_cb, "https://api.example/v1/ping");
        let _ = b.call(b_then_cb, fetch_fn, Some(undef), vec![static_url]);
        b.ret(b_then_cb, None);
    }
    {
        let linking = b.get_global(b_app, "Linking");
        let prom = b.call_method(b_app, linking, "getInitialURL", Vec::new());
        let cb = b.define_func(b_app, f_then_cb, 1);
        let _ = b.call_method(b_app, prom, "then", vec![cb]);
        b.ret(b_app, None);
    }
    {
        let app_cls = b.define_func(b_prov, f_app, 1);
        b.ret(b_prov, Some(app_cls));

        let prov_cls = b.define_func(b_main, f_prov, 0);
        let app_reg = b.get_global(b_main, "AppRegistry");
        let app_key = b.const_str(b_main, "Main");
        let _ = b.call_method(
            b_main,
            app_reg,
            "registerComponent",
            vec![app_key, prov_cls],
        );
        b.ret(b_main, None);
    }

    assert!(verify_module(&b.module).is_ok());
    let report = run_taint(&b.module, &rn_preset());
    assert!(
        report.hits.is_empty(),
        "constant URL must produce 0 findings, got: {:?}",
        report.hits
    );
}

#[test]
fn react_class_component_batched_bridge_and_navigation_screen_taint() {
    let mut b = IrTestBuilder::new();
    let gcid = b.global_cid;
    let abi = FrameAbi::HERMES_DEFAULT;

    let (_f_main, b_main, _) = b.add_func(
        gcid,
        "func_main_0",
        FunctionKind::Function,
        FuncRole::ModuleInit,
        abi,
        0,
    );

    // 1. React class component `RootScreen` reading `this.props.launchUrl` in `componentDidMount`
    let (f_ctor, b_ctor, p_ctor) = b.add_func(
        gcid,
        "RootScreen",
        FunctionKind::Constructor,
        FuncRole::Normal,
        abi,
        1,
    );
    b.ret(b_ctor, Some(p_ctor[0]));

    let (f_did_mount, b_did_mount, p_did_mount) = b.add_func(
        gcid,
        "componentDidMount",
        FunctionKind::Function,
        FuncRole::Normal,
        abi,
        0,
    );
    {
        let props = b.load_prop(b_did_mount, p_did_mount[0], "props");
        let launch_url = b.load_prop(b_did_mount, props, "launchUrl");
        let linking = b.get_global(b_did_mount, "Linking");
        let _ = b.call_method(b_did_mount, linking, "openURL", vec![launch_url]);
        b.ret(b_did_mount, None);
    }

    let (f_prov, b_prov, _) = b.add_func(
        gcid,
        "rootProv",
        FunctionKind::Arrow,
        FuncRole::Normal,
        abi,
        0,
    );

    // 2. `BatchedBridge.registerCallableModule("BridgeMod", { onMessage(payload) { eval(payload); } })`
    let (f_bridge_fn, b_bridge_fn, p_bridge_fn) = b.add_func(
        gcid,
        "onBridgeMsg",
        FunctionKind::Function,
        FuncRole::Normal,
        abi,
        1,
    );
    {
        let eval_fn = b.get_global(b_bridge_fn, "eval");
        let undef = b.const_undef(b_bridge_fn);
        let _ = b.call(b_bridge_fn, eval_fn, Some(undef), vec![p_bridge_fn[1]]);
        b.ret(b_bridge_fn, None);
    }

    // 3. React Navigation `React.createElement(Stack.Screen, { name: "Profile", component: ProfileScreen })`
    //    where `ProfileScreen(props)` reads `props.route.params.deeplink` -> `fetch(...)`
    let (f_screen, b_screen, p_screen) = b.add_func(
        gcid,
        "ProfileScreen",
        FunctionKind::Function,
        FuncRole::Normal,
        abi,
        1,
    );
    {
        let route = b.load_prop(b_screen, p_screen[1], "route");
        let params = b.load_prop(b_screen, route, "params");
        let dl = b.load_prop(b_screen, params, "deeplink");
        let fetch_fn = b.get_global(b_screen, "fetch");
        let undef = b.const_undef(b_screen);
        let _ = b.call(b_screen, fetch_fn, Some(undef), vec![dl]);
        b.ret(b_screen, None);
    }

    {
        let _ = b.new_lex_env(b_main, 1);
        let react = b.get_global(b_main, "React");
        let react_comp = b.load_prop(b_main, react, "Component");
        let cls_val = b.define_class(
            b_main,
            f_ctor,
            Some(react_comp),
            &[("componentDidMount", f_did_mount)],
        );
        b.put_lex(b_main, 0, 0, cls_val);

        let cls_ref = b.get_lex(b_prov, 0, 0);
        b.ret(b_prov, Some(cls_ref));

        let app_reg = b.get_global(b_main, "AppRegistry");
        let key = b.const_str(b_main, "Root");
        let prov = b.define_func(b_main, f_prov, 0);
        let _ = b.call_method(b_main, app_reg, "registerComponent", vec![key, prov]);

        let bridge = b.get_global(b_main, "BatchedBridge");
        let bname = b.const_str(b_main, "BridgeMod");
        let bobj = b.empty_object(b_main);
        let bfn = b.define_func(b_main, f_bridge_fn, 1);
        b.store_prop(b_main, bobj, "onBridgeMsg", bfn);
        let _ = b.call_method(b_main, bridge, "registerCallableModule", vec![bname, bobj]);

        let stack = b.get_global(b_main, "Stack");
        let stack_screen = b.load_prop(b_main, stack, "Screen");
        let sprops = b.empty_object(b_main);
        let sname = b.const_str(b_main, "Profile");
        let scomp = b.define_func(b_main, f_screen, 1);
        b.store_prop(b_main, sprops, "name", sname);
        b.store_prop(b_main, sprops, "component", scomp);
        let _ = b.call_method(b_main, react, "createElement", vec![stack_screen, sprops]);

        b.ret(b_main, None);
    }

    assert!(verify_module(&b.module).is_ok());

    let mut m_harness = b.module.clone();
    let links = erek_analysis::module_link::ModuleLinkTable::build_with_policy(
        &m_harness,
        None,
        erek_model_rn::RN_SPECIFIER_POLICY,
    );
    let h = synthesize_rn_harness(&mut m_harness, &links, None);
    assert!(h.func.is_some());
    assert!(verify_module(&m_harness).is_ok());
    let hfid = h.func.unwrap();
    assert_eq!(
        m_harness
            .sym
            .resolve(m_harness.functions[hfid.index()].name),
        Some(RnSymbols::HARNESS_FUNC)
    );

    let report = run_taint(&b.module, &rn_preset());
    let sinks: Vec<&str> = report.hits.iter().map(|hit| hit.sink.as_str()).collect();
    assert!(
        sinks.contains(&"Linking.openURL"),
        "missing class props hit: {sinks:?}"
    );
    assert!(
        sinks.contains(&"eval"),
        "missing BatchedBridge hit: {sinks:?}"
    );
    assert!(
        sinks.contains(&"fetch"),
        "missing Stack.Screen hit: {sinks:?}"
    );
}

fn build_device_event_emitter_cross_module(listen_event_name: &str) -> erek_ir::Module {
    let mut b = IrTestBuilder::new();
    let gcid = b.global_cid;
    let abi = FrameAbi::HERMES_DEFAULT;

    let (_f_global, b_global, _) = b.add_func(
        gcid,
        "global",
        FunctionKind::Function,
        FuncRole::ModuleInit,
        abi,
        0,
    );

    // Module A (id = 1): `const secret = Clipboard.getString(); DeviceEventEmitter.emit("auth_token", secret);`
    let (f_mod_a, b_mod_a, _) = b.add_func(
        gcid,
        "mod_a",
        FunctionKind::Function,
        FuncRole::Normal,
        abi,
        7,
    );
    {
        let clip = b.get_global(b_mod_a, "Clipboard");
        let secret = b.call_method(b_mod_a, clip, "getString", Vec::new());
        let emitter = b.get_global(b_mod_a, "DeviceEventEmitter");
        let ev_key = b.const_str(b_mod_a, "auth_token");
        let _ = b.call_method(b_mod_a, emitter, "emit", vec![ev_key, secret]);
        b.ret(b_mod_a, None);
    }

    // Module B (id = 2): `DeviceEventEmitter.addListener(listen_event_name, tok => WebView.injectJavaScript(tok));`
    let (f_mod_b, b_mod_b, _) = b.add_func(
        gcid,
        "mod_b",
        FunctionKind::Function,
        FuncRole::Normal,
        abi,
        7,
    );
    let (f_listener, b_listener, p_listener) = b.add_func(
        gcid,
        "onToken",
        FunctionKind::Arrow,
        FuncRole::Normal,
        abi,
        1,
    );
    {
        let wv = b.get_global(b_listener, "WebView");
        let _ = b.call_method(b_listener, wv, "injectJavaScript", vec![p_listener[1]]);
        b.ret(b_listener, None);

        let emitter = b.get_global(b_mod_b, "DeviceEventEmitter");
        let ev_key = b.const_str(b_mod_b, listen_event_name);
        let cb = b.define_func(b_mod_b, f_listener, 1);
        let _ = b.call_method(b_mod_b, emitter, "addListener", vec![ev_key, cb]);
        b.ret(b_mod_b, None);
    }

    // Entry module 0 requires module B then module A.
    let (f_mod_0, b_mod_0, p_mod_0) = b.add_func(
        gcid,
        "mod_0",
        FunctionKind::Function,
        FuncRole::Normal,
        abi,
        7,
    );
    {
        let d0 = b.load_idx(b_mod_0, p_mod_0[7], 0);
        let d1 = b.load_idx(b_mod_0, p_mod_0[7], 1);
        let undef = b.const_undef(b_mod_0);
        let _ = b.call(b_mod_0, p_mod_0[2], Some(undef), vec![d0]);
        let _ = b.call(b_mod_0, p_mod_0[2], Some(undef), vec![d1]);
        b.ret(b_mod_0, None);
    }

    {
        let d_fn = b.get_global(b_global, "__d");
        let undef = b.const_undef(b_global);

        let c0 = b.define_func(b_global, f_mod_0, 7);
        let id0 = b.const_i32(b_global, 0);
        let dm0 = b.const_u32_array(b_global, &[2, 1]);
        let _ = b.call(b_global, d_fn, Some(undef), vec![c0, id0, dm0]);

        let c1 = b.define_func(b_global, f_mod_a, 7);
        let id1 = b.const_i32(b_global, 1);
        let dm1 = b.const_u32_array(b_global, &[]);
        let _ = b.call(b_global, d_fn, Some(undef), vec![c1, id1, dm1]);

        let c2 = b.define_func(b_global, f_mod_b, 7);
        let id2 = b.const_i32(b_global, 2);
        let dm2 = b.const_u32_array(b_global, &[]);
        let _ = b.call(b_global, d_fn, Some(undef), vec![c2, id2, dm2]);

        let r_fn = b.get_global(b_global, "__r");
        let z = b.const_i32(b_global, 0);
        let _ = b.call(b_global, r_fn, Some(undef), vec![z]);
        b.ret(b_global, None);
    }

    let stats = recover_metro_modules(&mut b.module);
    assert_eq!(stats.modules_recovered, 3);
    assert!(verify_module(&b.module).is_ok());
    b.module
}

#[test]
fn device_event_emitter_cross_module_matching_key_flows_to_webview_sink() {
    let m = build_device_event_emitter_cross_module("auth_token");
    let links = ModuleLinkTable::build_with_policy(&m, None, RN_SPECIFIER_POLICY);
    let default_ch = RnChannelDomains::default();
    assert_eq!(default_ch.device_event, ChannelDomain::DOMAIN_0);
    assert_eq!(default_ch.async_storage, ChannelDomain::DOMAIN_1);

    let idx = build_rn_reactive_index(&m, &links);
    assert_eq!(
        idx.channel_write_site_count[default_ch.device_event.idx()],
        1
    );
    assert_eq!(
        idx.channel_write_site_count[default_ch.async_storage.idx()],
        0
    );

    // Also verify dynamic `ChannelRegistry` allocation onto `(DOMAIN_2, DOMAIN_3)`.
    let mut reg = ChannelRegistry::new();
    let _ = reg.register("ohos.app_storage");
    let _ = reg.register("ohos.local_storage");
    let shifted_ch = RnChannelDomains::allocate(&mut reg).expect("allocate shifted RN domains");
    assert_eq!(shifted_ch.device_event, ChannelDomain::DOMAIN_2);
    assert_eq!(shifted_ch.async_storage, ChannelDomain::DOMAIN_3);
    let lex_env = StaticLexEnvIndex::build(&m, &links);
    let idx_shifted =
        build_rn_reactive_index_with_lex_env_and_channels(&m, &links, &lex_env, shifted_ch);
    assert_eq!(
        idx_shifted.channel_write_site_count[ChannelDomain::DOMAIN_2.idx()],
        1
    );

    let report = run_taint(&m, &rn_preset());
    assert_eq!(
        report.hits.len(),
        1,
        "expected auth_token listener to receive emitted secret, got: {:?}",
        report.hits
    );
    assert_eq!(report.hits[0].sink, "WebView.injectJavaScript");
}

#[test]
fn device_event_emitter_cross_module_mismatched_key_produces_zero_findings() {
    let m = build_device_event_emitter_cross_module("other_event");
    let report = run_taint(&m, &rn_preset());
    assert!(
        report.hits.is_empty(),
        "mismatched DeviceEventEmitter event 'other_event' must produce 0 findings, got: {:?}",
        report.hits
    );
}

#[test]
fn mmkv_storage_channel_propagates_matching_key_and_isolates_other_keys() {
    let run_case = |read_key: &str| -> usize {
        let mut b = IrTestBuilder::new();
        let gcid = b.global_cid;
        let abi = FrameAbi::HERMES_DEFAULT;

        let (_f_main, b_main, _) = b.add_func(
            gcid,
            "func_main_0",
            FunctionKind::Function,
            FuncRole::ModuleInit,
            abi,
            0,
        );
        let mmkv_ctor = b.get_global(b_main, "MMKV");
        let storage = b.call_new(b_main, mmkv_ctor, Vec::new());

        let clip = b.get_global(b_main, "Clipboard");
        let secret = b.call_method(b_main, clip, "getString", Vec::new());

        let k_write = b.const_str(b_main, "session_jwt");
        let _ = b.call_method(b_main, storage, "set", vec![k_write, secret]);

        let k_read = b.const_str(b_main, read_key);
        let loaded = b.call_method(b_main, storage, "getString", vec![k_read]);

        let fetch_fn = b.get_global(b_main, "fetch");
        let undef = b.const_undef(b_main);
        let _ = b.call(b_main, fetch_fn, Some(undef), vec![loaded]);
        b.ret(b_main, None);

        assert!(verify_module(&b.module).is_ok());

        let default_ch = RnChannelDomains::default();
        let links = ModuleLinkTable::build_with_policy(&b.module, None, RN_SPECIFIER_POLICY);
        let idx = build_rn_reactive_index(&b.module, &links);
        assert_eq!(
            idx.channel_write_site_count[default_ch.device_event.idx()],
            0
        );
        assert_eq!(
            idx.channel_write_site_count[default_ch.async_storage.idx()],
            1
        );

        // Test pure `rn.async_storage` channel flow with `Clipboard.getString` as the sole source.
        let mut cfg = TaintConfig::default();
        attach_rn_model(&mut cfg);
        cfg.sources.push(SourceSpec::CallReturn {
            name: "Clipboard.getString".to_owned(),
        });
        cfg.sinks.push(SinkSpec::Call {
            name: "fetch".to_owned(),
        });
        run_taint(&b.module, &cfg).hits.len()
    };

    assert_eq!(
        run_case("session_jwt"),
        1,
        "matching MMKV key must propagate taint"
    );
    assert_eq!(
        run_case("ui_theme"),
        0,
        "distinct MMKV key must not pollute reader"
    );
}

#[test]
fn merged_ark_func0_is_not_scheduled_while_hermes_func1_module_init_runs() {
    let mut b = IrTestBuilder::new();
    let gcid = b.global_cid;

    // `FuncId(0)`: ArkTS `.abc` method (`DYNAMIC_DEFAULT`, `FuncRole::Normal`).
    let (f_ark0, b_ark0, p_ark0) = b.add_func(
        gcid,
        "ark_ability_method",
        FunctionKind::Function,
        FuncRole::Normal,
        FrameAbi::DYNAMIC_DEFAULT,
        1,
    );
    {
        let lnk = b.get_global(b_ark0, "Linking");
        let _ = b.call_method(b_ark0, lnk, "openURL", vec![p_ark0[3]]);
        b.ret(b_ark0, None);
    }

    // `FuncId(1)`: Hermes `.hbc` global entry (`HERMES_DEFAULT`, `FuncRole::ModuleInit`)
    // registering `AppRegistry.registerComponent("Main", () => App)` where `App(props)`
    // forwards `props.launchUrl` (`__rn_initial_props__`) into `fetch`.
    let (f_hermes1, b_hermes1, _) = b.add_func(
        gcid,
        "hermes_global",
        FunctionKind::Function,
        FuncRole::ModuleInit,
        FrameAbi::HERMES_DEFAULT,
        0,
    );
    let (f_app, b_app, p_app) = b.add_func(
        gcid,
        "App",
        FunctionKind::Function,
        FuncRole::Normal,
        FrameAbi::HERMES_DEFAULT,
        1,
    );
    let (f_prov, b_prov, _) = b.add_func(
        gcid,
        "prov",
        FunctionKind::Arrow,
        FuncRole::Normal,
        FrameAbi::HERMES_DEFAULT,
        0,
    );
    {
        let url = b.load_prop(b_app, p_app[1], "launchUrl");
        let fetch_fn = b.get_global(b_app, "fetch");
        let undef = b.const_undef(b_app);
        let _ = b.call(b_app, fetch_fn, Some(undef), vec![url]);
        b.ret(b_app, None);

        let app_cls = b.define_func(b_prov, f_app, 1);
        b.ret(b_prov, Some(app_cls));

        let app_reg = b.get_global(b_hermes1, "AppRegistry");
        let key = b.const_str(b_hermes1, "Main");
        let prov_cls = b.define_func(b_hermes1, f_prov, 0);
        let _ = b.call_method(b_hermes1, app_reg, "registerComponent", vec![key, prov_cls]);
        b.ret(b_hermes1, None);
    }

    assert_eq!(f_ark0, erek_ir::FuncId::new(0));
    assert_eq!(f_hermes1, erek_ir::FuncId::new(1));
    assert!(verify_module(&b.module).is_ok());

    let mut m_h = b.module.clone();
    let links = ModuleLinkTable::build_with_policy(&m_h, None, RN_SPECIFIER_POLICY);
    let plan = erek_model_rn::plan_rn_entry_model(&m_h, &links, None);
    assert_eq!(plan.init_funcs(), &[f_hermes1]);

    let h = synthesize_rn_harness(&mut m_h, &links, None);
    let hfid = h.func.expect("RN harness must be synthesized");
    assert!(verify_module(&m_h).is_ok());
    for &hb in &m_h.functions[hfid.index()].blocks {
        for &iid in &m_h.blocks[hb.index()].insts {
            if let Some(erek_ir::Op::LoadConst(cid)) = m_h.inst(iid).map(|i| &i.op)
                && let Some(erek_ir::ConstView::MethodRef { func, .. }) = m_h.consts.get(*cid)
            {
                assert_ne!(func, f_ark0, "RN harness must never schedule Ark FuncId(0)");
            }
        }
    }

    let report = run_taint(&b.module, &rn_preset());
    let sinks: Vec<&str> = report.hits.iter().map(|h| h.sink.as_str()).collect();
    assert!(
        !sinks.is_empty() && sinks.iter().all(|&s| s == "fetch"),
        "expected only fetch hits from Hermes FuncId(1), got: {sinks:?}"
    );
}

#[test]
fn mmkv_taint_survives_24_reverse_and_cyclic_carrier_hops_and_isolates_keys() {
    let run_case = |read_key: &str| -> usize {
        let mut b = IrTestBuilder::new();
        b.build_reverse_esm_chain(
            "mmkv_taint_hop",
            25,
            &[],
            |b, b_leaf, h_cyc| {
                let loaded = b.call_m_s(b_leaf, h_cyc, "getString", read_key).1;
                let _ = b.call_global(b_leaf, "fetch", vec![loaded]);
                b.ret(b_leaf, None);
            },
            |b, f_last, b_last| {
                let s0 = b.call_global(b_last, "createMMKV", Vec::new());
                let (b_end, s_cyc) = b.cyclic_phi_hop(f_last, b_last, s0);
                let clip = b.get_global(b_end, "Clipboard");
                let secret = b.call_method(b_end, clip, "getString", Vec::new());
                let _ = b.call_m_kv(b_end, s_cyc, "set", "session_jwt", secret);
                (b_end, s_cyc)
            },
        );

        assert!(verify_module(&b.module).is_ok());
        let links = ModuleLinkTable::build_with_policy(&b.module, None, RN_SPECIFIER_POLICY);
        let idx = build_rn_reactive_index(&b.module, &links);
        assert!(idx.cand_channel_handle_calls.is_empty());

        let mut cfg = TaintConfig::default();
        attach_rn_model(&mut cfg);
        let (src, sink) = ("Clipboard.getString".to_owned(), "fetch".to_owned());
        cfg.sources.push(SourceSpec::CallReturn { name: src });
        cfg.sinks.push(SinkSpec::Call { name: sink });
        run_taint(&b.module, &cfg).hits.len()
    };

    assert_eq!(run_case("session_jwt"), 1);
    assert_eq!(run_case("ui_theme"), 0);
}

#[test]
fn cjs_require_callable_taint_survives_24_reverse_and_cyclic_carrier_hops() {
    let run_case = |tainted_input: bool| -> usize {
        let mut b = IrTestBuilder::new();
        b.build_reverse_esm_chain(
            "cjs_call_fn",
            13,
            &[("in_bag", "v", "./cjs_call_bag_0.js")],
            |b, b_leaf, fn_cyc| {
                let arg = if tainted_input {
                    let clip = b.get_global(b_leaf, "Clipboard");
                    b.call_method(b_leaf, clip, "getString", Vec::new())
                } else {
                    b.const_str(b_leaf, "void 0")
                };
                let undef = b.const_undef(b_leaf);
                let _ = b.call(b_leaf, fn_cyc, Some(undef), vec![arg]);
                b.ret(b_leaf, None);
            },
            |b, f_mid, b_mid| {
                let ext_bag = b.load_external_var(b_mid, 0);
                let wrapped = b.call_global(b_mid, "_interopRequireDefault", vec![ext_bag]);
                let (b_end, bag_cyc) = b.cyclic_phi_hop(f_mid, b_mid, wrapped);
                let def_bag = b.load_prop(b_end, bag_cyc, "default");
                (b_end, b.load_prop_dyn_str(b_end, def_bag, "forwardToEval"))
            },
        );
        b.build_reverse_esm_chain(
            "cjs_call_bag",
            12,
            &[],
            |b, b_leaf, bag_cyc| {
                b.store_local_var(b_leaf, 0, bag_cyc);
                b.ret(b_leaf, None);
            },
            |b, f_last, b_last| {
                let req_bag = b.require_id(b_last, 700);
                b.cyclic_phi_hop(f_last, b_last, req_bag)
            },
        );

        b.add_reverse_cjs_reexport_chain("cjs_call_wrap", 700, 2);
        let (f_leaf, b_leaf, p_leaf) = b.add_cjs_fn("src/cjs_call_leaf_702.js", 702);
        let leaf_cid = b.module.functions[f_leaf.index()].class_id;
        let (f_sink, b_sink, p_sink) = b.add_fn(leaf_cid, "forwardToEval", 1);
        let _ = b.call_global(b_sink, "eval", vec![p_sink[1]]);
        b.ret(b_sink, None);

        let (b_store, b_load_ex) = (b.add_block(f_leaf), b.add_block(f_leaf));
        b.branch(b_leaf, b_load_ex);
        let ex_alias = b.load_prop(b_load_ex, p_leaf[5], "exports");
        let sink_fn = b.define_func(b_load_ex, f_sink, 1);
        b.branch(b_load_ex, b_store);
        b.store_prop(b_store, ex_alias, "forwardToEval", sink_fn);
        b.ret(b_store, Some(ex_alias));

        assert!(verify_module(&b.module).is_ok());
        let report = run_taint(&b.module, &rn_preset());
        if tainted_input {
            assert_eq!(report.hits.len(), 1);
            assert_eq!(report.hits[0].sink, "eval");
        }
        report.hits.len()
    };

    assert_eq!(run_case(true), 1);
    assert_eq!(run_case(false), 0);
}

#[test]
fn colliding_cjs_module_ids_past_32_preserve_named_and_direct_callable_taint() {
    let mut b = IrTestBuilder::new();
    let (f_main, b_main, _) = b.add_fn(b.global_cid, "func_main_0", 0);
    b.module.functions[f_main.index()].role = FuncRole::ModuleInit;
    let (req0, clip0) = (b.require_id(b_main, 700), b.get_global(b_main, "Clipboard"));
    let req1 = b.mov(b_main, req0);
    let (b_end, req_cyc) = b.cyclic_phi_hop(f_main, b_main, req1);
    let secret = b.call_m(b_end, clip0, "getString", &[]).1;
    let prop_fn = b.load_prop(b_end, req_cyc, "forwardToEval");
    let (named_fn, undef) = (b.mov(b_end, prop_fn), b.const_undef(b_end));
    let _ = b.call(b_end, named_fn, Some(undef), vec![secret]);
    let _ = b.call(b_end, req_cyc, Some(undef), vec![secret]);
    b.ret(b_end, None);

    for idx in 0..35u32 {
        let (f_cjs, b_cjs, p_cjs) = b.add_cjs_fn(&format!("src/colliding_700_{idx}.js"), 700);
        let (f_fn, b_fn, p_fn) = b.add_fn(b.module.functions[f_cjs.index()].class_id, "fn", 1);
        if idx >= 33 {
            let _ = b.call_global(b_fn, "eval", vec![p_fn[1]]);
        }
        b.ret(b_fn, None);
        let raw_cls = b.define_func(b_cjs, f_fn, 1);
        let cls = b.mov(b_cjs, raw_cls);
        let (obj, prop, rv) = if idx == 33 {
            (p_cjs[5], "exports", cls)
        } else {
            (p_cjs[6], "forwardToEval", p_cjs[6])
        };
        b.store_prop(b_cjs, obj, prop, cls);
        b.ret(b_cjs, Some(rv));
    }

    assert!(verify_module(&b.module).is_ok());
    let report = run_taint(&b.module, &rn_preset());
    assert_eq!(report.hits.len(), 2);
    assert!(report.hits.iter().all(|h| h.sink == "eval"));
}

#[test]
fn pairwise_helper_cjs_modules_past_32_phi_arms_preserve_eval_callable_taint() {
    let mut b = IrTestBuilder::new();
    let mut fns = Vec::with_capacity(10);
    for i in 0..10 {
        let (f, bb, p) = b.add_fn(b.global_cid, &format!("fn_{i}"), 1);
        let _ = (i == 9).then(|| b.call_global(bb, "eval", vec![p[1]]));
        b.ret(bb, None);
        fns.push(f);
    }
    let mut pairs = (0..9).flat_map(|i| ((i + 1)..9).map(move |j| (i, j)));
    for idx in 0..33u32 {
        let (_, b_cjs, p_cjs) = b.add_cjs_fn(&format!("src/pair_{idx}.js"), 800 + idx);
        let (a, c) = pairs.next().filter(|_| idx < 32).unwrap_or((9, 9));
        for k in [a, c].into_iter().take(2 - usize::from(idx == 32)) {
            let cls = b.define_func(b_cjs, fns[k], 1);
            b.store_prop(b_cjs, p_cjs[6], "run", cls);
        }
        b.ret(b_cjs, Some(p_cjs[6]));
    }
    let (f_main, mut cur, _) = b.add_fn(b.global_cid, "func_main_0", 0);
    b.module.functions[f_main.index()].role = FuncRole::ModuleInit;
    let (b_join, mut entries) = (b.add_block(f_main), Vec::with_capacity(33));
    for idx in 0..33u32 {
        let arm = b.next_cond_arm(f_main, &mut cur, idx < 32);
        let req = b.require_id(arm, 800 + idx);
        entries.push(PhiInput::normal(arm, b.load_prop(arm, req, "run")));
        b.branch(arm, b_join);
    }
    let (_, run_fn) = b.emit_val(b_join, Op::Phi { entries });
    let (clip, undef) = (b.get_global(b_join, "Clipboard"), b.const_undef(b_join));
    let secret = b.call_m(b_join, clip, "getString", &[]).1;
    let _ = b.call(b_join, run_fn, Some(undef), vec![secret]);
    b.ret(b_join, None);
    assert!(verify_module(&b.module).is_ok());
    let hits = run_taint(&b.module, &rn_preset()).hits;
    assert_eq!((hits.len(), hits[0].sink.as_str()), (1, "eval"));
}

#[test]
fn metro_high_u32_module_id_above_i32_max_resolves_links_bridge_and_cjs_callable_taint() {
    const HIGH_ID: u32 = 3_000_000_000;
    const NEG_ONE_BITS: u32 = (-1_i32) as u32;

    let mut b = IrTestBuilder::new();
    let gcid = b.global_cid;
    let abi = FrameAbi::HERMES_DEFAULT;

    let (f_global, b_global, _) = b.add_func(
        gcid,
        "global",
        FunctionKind::Function,
        FuncRole::ModuleInit,
        abi,
        0,
    );

    // `__d(f_mod_high, 3_000_000_000, [])`:
    //   exports.forwardToEval = function(x) { eval(x); };
    //   exports.TurboModuleRegistry = global.TurboModuleRegistry;
    let (f_mod_high, b_mod_high, p_mod_high) = b.add_func(
        gcid,
        "mod_3b_factory",
        FunctionKind::Function,
        FuncRole::Normal,
        abi,
        7,
    );
    let (f_fwd_eval, b_fwd_eval, p_fwd_eval) = b.add_func(
        gcid,
        "forwardToEval",
        FunctionKind::Function,
        FuncRole::Normal,
        abi,
        1,
    );
    {
        let _ = b.call_global(b_fwd_eval, "eval", vec![p_fwd_eval[1]]);
        b.ret(b_fwd_eval, None);

        let fwd_cls = b.define_func(b_mod_high, f_fwd_eval, 1);
        b.store_prop(b_mod_high, p_mod_high[6], "forwardToEval", fwd_cls);
        let glob_obj = b.emit_val(b_mod_high, Op::LoadGlobalObject).1;
        let tmr = b.load_prop(b_mod_high, glob_obj, "TurboModuleRegistry");
        b.store_prop(b_mod_high, p_mod_high[6], "TurboModuleRegistry", tmr);
        b.ret(b_mod_high, Some(p_mod_high[6]));
    }

    // `__d(f_mod_u32_max, u32::MAX, [])`: ensures signed `-1` (`Const::Int32(0xFFFF_FFFF)`)
    // in `_dependencyMap` or `__r(-1)` is NEVER coerced to `u32::MAX`.
    let (f_mod_max, b_mod_max, p_mod_max) = b.add_func(
        gcid,
        "mod_u32_max_factory",
        FunctionKind::Function,
        FuncRole::Normal,
        abi,
        7,
    );
    let (f_never, b_never, p_never) = b.add_func(
        gcid,
        "neverCalled",
        FunctionKind::Function,
        FuncRole::Normal,
        abi,
        1,
    );
    {
        let wv = b.get_global(b_never, "WebView");
        let _ = b.call_method(b_never, wv, "injectJavaScript", vec![p_never[1]]);
        b.ret(b_never, None);

        let never_cls = b.define_func(b_mod_max, f_never, 1);
        b.store_prop(b_mod_max, p_mod_max[6], "neverCalled", never_cls);
        b.ret(b_mod_max, Some(p_mod_max[6]));
    }

    // `__d(f_mod_entry, 0, [3_000_000_000, -1])`:
    //   _$$_REQUIRE(_dependencyMap[0]).TurboModuleRegistry.getEnforcing("HighIdBridge");
    //   _$$_REQUIRE(_dependencyMap[1]).neverCalled(Clipboard.getString()); // slot 1 = -1 (unmapped)
    let (f_mod_entry, b_mod_entry, p_mod_entry) = b.add_func(
        gcid,
        "mod_0_factory",
        FunctionKind::Function,
        FuncRole::Normal,
        abi,
        7,
    );
    {
        let undef = b.const_undef(b_mod_entry);
        let d0 = b.load_idx(b_mod_entry, p_mod_entry[7], 0);
        let req_high = b.call(b_mod_entry, p_mod_entry[2], Some(undef), vec![d0]);
        let tmr = b.load_prop(b_mod_entry, req_high, "TurboModuleRegistry");
        let _ = b.call_m_s(b_mod_entry, tmr, "getEnforcing", "HighIdBridge");

        let d1 = b.load_idx(b_mod_entry, p_mod_entry[7], 1);
        let req_neg1 = b.call(b_mod_entry, p_mod_entry[2], Some(undef), vec![d1]);
        let clip = b.get_global(b_mod_entry, "Clipboard");
        let sec = b.call_method(b_mod_entry, clip, "getString", Vec::new());
        let _ = b.call_method(b_mod_entry, req_neg1, "neverCalled", vec![sec]);
        b.ret(b_mod_entry, None);
    }

    let global_r_high_iid;
    {
        let d_fn = b.get_global(b_global, "__d");
        let undef = b.const_undef(b_global);

        // `depMap0 = [3_000_000_000, -1]` (where `-1` is signed `Const::Int32(0xFFFF_FFFF)`).
        let c_high = b.intern_u32_const(HIGH_ID);
        let c_neg1 = b.module.consts.intern(erek_ir::Const::Int32(NEG_ONE_BITS));
        let dm0_shape = b.module.consts.push_array([c_high, c_neg1]);
        let dm0 = b
            .emit_val(
                b_global,
                Op::AllocArray {
                    shape: Some(dm0_shape),
                },
            )
            .1;
        let c0 = b.define_func(b_global, f_mod_entry, 7);
        let id0 = b.const_u32(b_global, 0);
        let _ = b.call(b_global, d_fn, Some(undef), vec![c0, id0, dm0]);

        let c_high_fn = b.define_func(b_global, f_mod_high, 7);
        let id_high = b.const_u32(b_global, HIGH_ID);
        let dm_empty1 = b.const_u32_array(b_global, &[]);
        let _ = b.call(
            b_global,
            d_fn,
            Some(undef),
            vec![c_high_fn, id_high, dm_empty1],
        );

        let c_max_fn = b.define_func(b_global, f_mod_max, 7);
        let id_max = b.const_u32(b_global, u32::MAX);
        let dm_empty2 = b.const_u32_array(b_global, &[]);
        let _ = b.call(
            b_global,
            d_fn,
            Some(undef),
            vec![c_max_fn, id_max, dm_empty2],
        );

        // `__r(0)` + `__r(-1)` + `__r(3000000000).forwardToEval(Clipboard.getString())`
        let r_fn = b.get_global(b_global, "__r");
        let _ = b.call(b_global, r_fn, Some(undef), vec![id0]);

        let v_neg1 = b.const_i32(b_global, NEG_ONE_BITS);
        let bad_mod = b.call(b_global, r_fn, Some(undef), vec![v_neg1]);

        let id_high_r = b.const_u32(b_global, HIGH_ID);
        let (riid, high_mod) = b.emit_val(
            b_global,
            Op::Call {
                callee: r_fn,
                this: Some(undef),
                args: vec![id_high_r],
                kind: erek_ir::op::CallKind::Direct,
            },
        );
        global_r_high_iid = riid;

        let clip = b.get_global(b_global, "Clipboard");
        let secret = b.call_method(b_global, clip, "getString", Vec::new());
        let _ = b.call_method(b_global, high_mod, "forwardToEval", vec![secret]);
        let _ = b.call_method(b_global, bad_mod, "neverCalled", vec![secret]);
        b.ret(b_global, None);
    }

    let stats = recover_metro_modules(&mut b.module);
    assert_eq!(stats.modules_recovered, 3);
    assert_eq!(
        stats.factory_requires_rewritten, 1,
        "slot 0 (3_000_000_000) must rewrite while slot 1 (-1) stays unrewritten"
    );
    assert_eq!(
        stats.global_requires_rewritten, 2,
        "__r(0) and __r(3_000_000_000) must rewrite while __r(-1) stays unrewritten"
    );
    assert!(verify_module(&b.module).is_ok());

    // Rewritten `Op::RequireModule` for `3_000_000_000` must carry `ConstView::Number(3e9)`
    // (NOT a negative `ConstView::Int32`) and resolve through `ModuleLinkTable` and `CallGraph`.
    let spec_3b = match b.module.inst(global_r_high_iid).map(|i| &i.op) {
        Some(Op::RequireModule { specifier }) => *specifier,
        other => panic!("expected rewritten Op::RequireModule, got {other:?}"),
    };
    let spec_cid = match b.module.value(spec_3b).map(|v| v.def) {
        Some(erek_ir::ValueDef::Const(cid)) => cid,
        other => panic!("expected ValueDef::Const specifier, got {other:?}"),
    };
    assert_eq!(
        b.module.consts.get(spec_cid),
        Some(erek_ir::ConstView::Number(f64::from(HIGH_ID).to_bits()))
    );

    let links = ModuleLinkTable::build_with_policy(&b.module, None, RN_SPECIFIER_POLICY);
    assert_eq!(
        links.resolve_require_module(&b.module, Some(f_global), spec_3b),
        vec![f_mod_high]
    );
    let cg = CallGraph::build_with_links(&b.module, &links);
    assert_eq!(cg.callees_of_call_at(global_r_high_iid), &[f_mod_high]);

    let surface = extract_rn_bridge_surface(&b.module);
    let bridge_mods: Vec<&str> = surface
        .module_imports
        .iter()
        .map(|s| s.module_name.as_str())
        .collect();
    assert_eq!(bridge_mods, vec!["HighIdBridge"]);

    let report = run_taint(&b.module, &rn_preset());
    let sinks: Vec<&str> = report.hits.iter().map(|h| h.sink.as_str()).collect();
    assert_eq!(
        sinks,
        vec!["eval"],
        "__r(3_000_000_000).forwardToEval(Clipboard.getString()) must hit eval with zero -1/u32::MAX confusion: {:?}",
        report.hits
    );
}

#[test]
fn shared_record_mmkv_this_storage_does_not_suppress_custom_get_string_method_taint() {
    // Opus P0-2 counterexample in a single shared module record (`gcid`):
    //   function A() { this.storage = new MMKV(); }
    //   A.prototype.roundtrip = function() {
    //     this.storage.set("mmkv_key", Clipboard.getString());
    //     WebView.injectJavaScript(this.storage.getString("mmkv_key"));
    //   };
    //   function B() { this.storage = { getString: v => v }; }
    //   B.prototype.run = function() {
    //     fetch(this.storage.getString(Clipboard.getString()));
    //   };
    let mut b = IrTestBuilder::new();
    let gcid = b.global_cid;
    let abi = FrameAbi::HERMES_DEFAULT;

    let (_f_main, b_main, _) = b.add_func(
        gcid,
        "func_main_0",
        FunctionKind::Function,
        FuncRole::ModuleInit,
        abi,
        0,
    );

    let (f_a_ctor, b_a_ctor, p_a_ctor) =
        b.add_func(gcid, "A", FunctionKind::Function, FuncRole::Normal, abi, 0);
    {
        let mmkv_ctor = b.get_global(b_a_ctor, "MMKV");
        let mmkv = b.call_new(b_a_ctor, mmkv_ctor, Vec::new());
        b.store_prop(b_a_ctor, p_a_ctor[0], "storage", mmkv);
        b.ret(b_a_ctor, None);
    }

    let (f_a_rt, b_a_rt, p_a_rt) = b.add_func(
        gcid,
        "A_roundtrip",
        FunctionKind::Function,
        FuncRole::Normal,
        abi,
        0,
    );
    let (a_set_iid, a_get_iid);
    {
        let clip = b.get_global(b_a_rt, "Clipboard");
        let secret = b.call_method(b_a_rt, clip, "getString", Vec::new());
        let st_w = b.load_prop(b_a_rt, p_a_rt[0], "storage");
        let k_w = b.const_str(b_a_rt, "mmkv_key");
        a_set_iid = b.call_m(b_a_rt, st_w, "set", &[k_w, secret]).0;

        let st_r = b.load_prop(b_a_rt, p_a_rt[0], "storage");
        let (giid, loaded) = b.call_m_s(b_a_rt, st_r, "getString", "mmkv_key");
        a_get_iid = giid;
        let wv = b.get_global(b_a_rt, "WebView");
        let _ = b.call_method(b_a_rt, wv, "injectJavaScript", vec![loaded]);
        b.ret(b_a_rt, None);
    }

    let (f_id, b_id, p_id) = b.add_func(
        gcid,
        "id_getString",
        FunctionKind::Arrow,
        FuncRole::Normal,
        abi,
        1,
    );
    b.ret(b_id, Some(p_id[1]));

    let (f_b_ctor, b_b_ctor, p_b_ctor) =
        b.add_func(gcid, "B", FunctionKind::Function, FuncRole::Normal, abi, 0);
    {
        let custom_storage = b.empty_object(b_b_ctor);
        let id_fn = b.define_func(b_b_ctor, f_id, 1);
        b.store_prop(b_b_ctor, custom_storage, "getString", id_fn);
        b.store_prop(b_b_ctor, p_b_ctor[0], "storage", custom_storage);
        b.ret(b_b_ctor, None);
    }

    let (f_b_run, b_b_run, p_b_run) = b.add_func(
        gcid,
        "B_run",
        FunctionKind::Function,
        FuncRole::Normal,
        abi,
        0,
    );
    let b_get_iid;
    {
        let clip = b.get_global(b_b_run, "Clipboard");
        let secret = b.call_method(b_b_run, clip, "getString", Vec::new());
        let st = b.load_prop(b_b_run, p_b_run[0], "storage");
        let (giid, echoed) = b.call_m(b_b_run, st, "getString", &[secret]);
        b_get_iid = giid;
        let _ = b.call_global(b_b_run, "fetch", vec![echoed]);
        b.ret(b_b_run, None);
    }

    {
        let cls_a = b.define_func(b_main, f_a_ctor, 0);
        let proto_a = b.empty_object(b_main);
        b.store_prop(b_main, cls_a, "prototype", proto_a);
        let fn_a_rt = b.define_func(b_main, f_a_rt, 0);
        b.store_prop(b_main, proto_a, "roundtrip", fn_a_rt);

        let cls_b = b.define_func(b_main, f_b_ctor, 0);
        let proto_b = b.empty_object(b_main);
        b.store_prop(b_main, cls_b, "prototype", proto_b);
        let fn_b_run = b.define_func(b_main, f_b_run, 0);
        b.store_prop(b_main, proto_b, "run", fn_b_run);

        let inst_a = b.call_new(b_main, cls_a, Vec::new());
        let _ = b.call_method(b_main, inst_a, "roundtrip", Vec::new());

        let inst_b = b.call_new(b_main, cls_b, Vec::new());
        let _ = b.call_method(b_main, inst_b, "run", Vec::new());
        b.ret(b_main, None);
    }

    assert!(verify_module(&b.module).is_ok());

    let links = ModuleLinkTable::build_with_policy(&b.module, None, RN_SPECIFIER_POLICY);
    let idx = build_rn_reactive_index(&b.module, &links);
    for iid in [a_set_iid, a_get_iid, b_get_iid] {
        assert!(
            !idx.channel_api_calls.contains_key(&iid),
            "this.storage call {iid:?} must not be pre-confirmed in channel_api_calls"
        );
        assert!(
            idx.cand_channel_handle_calls.contains_key(&iid),
            "this.storage call {iid:?} must be registered in cand_channel_handle_calls"
        );
    }

    let mut cfg = TaintConfig {
        native_identity: false,
        ..TaintConfig::default()
    };
    attach_rn_model(&mut cfg);
    cfg.sources.push(SourceSpec::CallReturn {
        name: "Clipboard.getString".to_owned(),
    });
    cfg.sinks.push(SinkSpec::Call {
        name: "fetch".to_owned(),
    });
    cfg.sinks.push(SinkSpec::Call {
        name: "WebView.injectJavaScript".to_owned(),
    });
    let report = run_taint(&b.module, &cfg);
    let mut sinks: Vec<&str> = report.hits.iter().map(|h| h.sink.as_str()).collect();
    sinks.sort_unstable();
    sinks.dedup();
    assert_eq!(
        sinks,
        vec!["WebView.injectJavaScript", "fetch"],
        "both A's Rung-2 MMKV channel flow and B's custom getString method flow must survive: {:?}",
        report.hits
    );
}

#[test]
fn mmkv_create_merged_with_external_handle_propagates_and_isolates_keys_at_rung0_and_rung2() {
    let run_case = |read_key: &str, alias_rung: u8| -> usize {
        let mut b = IrTestBuilder::new();
        let gcid = b.global_cid;
        let abi = FrameAbi::HERMES_DEFAULT;

        let (f_main, b_main, _) = b.add_func(
            gcid,
            "func_main_0",
            FunctionKind::Function,
            FuncRole::ModuleInit,
            abi,
            0,
        );
        // `const s = useShared ? sharedStorage : createMMKV();`
        let use_shared = b.get_global(b_main, "useShared");
        let (b_ext, b_mmkv, b_join) = (
            b.add_block(f_main),
            b.add_block(f_main),
            b.add_block(f_main),
        );
        b.cond_branch(b_main, use_shared, b_ext, b_mmkv);
        let shared_storage = b.get_global(b_ext, "sharedStorage");
        b.branch(b_ext, b_join);
        let created_mmkv = b.call_global(b_mmkv, "createMMKV", Vec::new());
        b.branch(b_mmkv, b_join);
        let (_, s_phi) = b.emit_val(
            b_join,
            Op::Phi {
                entries: vec![
                    PhiInput::normal(b_ext, shared_storage),
                    PhiInput::normal(b_mmkv, created_mmkv),
                ],
            },
        );

        let clip = b.get_global(b_join, "Clipboard");
        let secret = b.call_method(b_join, clip, "getString", Vec::new());
        let k_write = b.const_str(b_join, "tok");
        let (set_iid, _) = b.call_m(b_join, s_phi, "set", &[k_write, secret]);
        let (get_iid, loaded) = b.call_m_s(b_join, s_phi, "getString", read_key);
        let _ = b.call_global(b_join, "fetch", vec![loaded]);
        b.ret(b_join, None);

        assert!(verify_module(&b.module).is_ok());
        let links = ModuleLinkTable::build_with_policy(&b.module, None, RN_SPECIFIER_POLICY);
        let idx = build_rn_reactive_index(&b.module, &links);
        for iid in [set_iid, get_iid] {
            assert!(
                !idx.channel_api_calls.contains_key(&iid),
                "mixed handle call {iid:?} must stay out of definite channel_api_calls"
            );
            assert!(
                idx.cand_channel_handle_calls.contains_key(&iid),
                "mixed handle call {iid:?} must enter cand_channel_handle_calls"
            );
        }

        let mut cfg = TaintConfig {
            alias_rung,
            ..TaintConfig::default()
        };
        attach_rn_model(&mut cfg);
        cfg.sources.push(SourceSpec::CallReturn {
            name: "Clipboard.getString".to_owned(),
        });
        cfg.sinks.push(SinkSpec::Call {
            name: "fetch".to_owned(),
        });
        run_taint(&b.module, &cfg).hits.len()
    };

    for rung in [0u8, 2u8] {
        assert_eq!(
            run_case("tok", rung),
            1,
            "alias_rung={rung}: matching key 'tok' on useShared ? sharedStorage : createMMKV() must propagate taint"
        );
        assert_eq!(
            run_case("other", rung),
            0,
            "alias_rung={rung}: clean key 'other' on useShared ? sharedStorage : createMMKV() must produce 0 hits"
        );
    }
}

#[test]
fn mixed_class_this_storage_with_external_branch_preserves_native_identity_and_mmkv_channel() {
    // `(flag ? new A() : new B()).storage.getString(...)` where `B.storage = global.extStore`
    // (no internal JS body): `mark_uncertain_reactive_call` must keep `native_identity` active
    // for `B` while preserving `A`'s MMKV channel read.
    let mut b = IrTestBuilder::new();
    let gcid = b.global_cid;
    let abi = FrameAbi::HERMES_DEFAULT;

    let (f_main, b_main, _) = b.add_func(
        gcid,
        "func_main_0",
        FunctionKind::Function,
        FuncRole::ModuleInit,
        abi,
        0,
    );

    let (f_a_ctor, b_a_ctor, p_a_ctor) =
        b.add_func(gcid, "A", FunctionKind::Function, FuncRole::Normal, abi, 0);
    {
        let mmkv_ctor = b.get_global(b_a_ctor, "MMKV");
        let mmkv = b.call_new(b_a_ctor, mmkv_ctor, Vec::new());
        b.store_prop(b_a_ctor, p_a_ctor[0], "storage", mmkv);
        b.ret(b_a_ctor, None);
    }

    let (f_b_ctor, b_b_ctor, p_b_ctor) =
        b.add_func(gcid, "B", FunctionKind::Function, FuncRole::Normal, abi, 0);
    {
        let ext_storage = b.get_global(b_b_ctor, "extStorage");
        b.store_prop(b_b_ctor, p_b_ctor[0], "storage", ext_storage);
        b.ret(b_b_ctor, None);
    }

    let cls_a = b.define_func(b_main, f_a_ctor, 0);
    let cls_b = b.define_func(b_main, f_b_ctor, 0);

    let seed_a = b.call_new(b_main, cls_a, Vec::new());
    let seed_st = b.load_prop(b_main, seed_a, "storage");
    let clip0 = b.get_global(b_main, "Clipboard");
    let mmkv_secret = b.call_method(b_main, clip0, "getString", Vec::new());
    let _ = b.call_m_kv(b_main, seed_st, "set", "tok", mmkv_secret);

    let flag = b.get_global(b_main, "flag");
    let (b_arm_a, b_arm_b, b_join) = (
        b.add_block(f_main),
        b.add_block(f_main),
        b.add_block(f_main),
    );
    b.cond_branch(b_main, flag, b_arm_a, b_arm_b);
    let inst_a = b.call_new(b_arm_a, cls_a, Vec::new());
    b.branch(b_arm_a, b_join);
    let inst_b = b.call_new(b_arm_b, cls_b, Vec::new());
    b.branch(b_arm_b, b_join);
    let (_, inst_phi) = b.emit_val(
        b_join,
        Op::Phi {
            entries: vec![
                PhiInput::normal(b_arm_a, inst_a),
                PhiInput::normal(b_arm_b, inst_b),
            ],
        },
    );
    let mixed_storage = b.load_prop(b_join, inst_phi, "storage");

    // 1. Constant clean key `"tok"` -> `WebView.injectJavaScript` strictly witnesses `A`'s MMKV channel read.
    let (_, mmkv_out) = b.call_m_s(b_join, mixed_storage, "getString", "tok");
    let wv = b.get_global(b_join, "WebView");
    let _ = b.call_method(b_join, wv, "injectJavaScript", vec![mmkv_out]);

    // 2. Tainted arg on clean key / non-written key -> `fetch` witnesses `native_identity` on `B`'s external storage.
    let (_, clean_mmkv_check) = b.call_m_s(b_join, seed_st, "getString", "unwritten");
    let _ = clean_mmkv_check;
    let clip1 = b.get_global(b_join, "Clipboard");
    let arg_secret = b.call_method(b_join, clip1, "getString", Vec::new());
    let (_, ext_out) = b.call_m(b_join, mixed_storage, "contains", &[arg_secret]);
    let _ = b.call_global(b_join, "fetch", vec![ext_out]);
    b.ret(b_join, None);

    assert!(verify_module(&b.module).is_ok());

    let mut cfg = TaintConfig {
        alias_rung: 2,
        native_identity: true,
        ..TaintConfig::default()
    };
    attach_rn_model(&mut cfg);
    cfg.sources.push(SourceSpec::CallReturn {
        name: "Clipboard.getString".to_owned(),
    });
    cfg.sinks.push(SinkSpec::Call {
        name: "fetch".to_owned(),
    });
    cfg.sinks.push(SinkSpec::Call {
        name: "WebView.injectJavaScript".to_owned(),
    });
    let report = run_taint(&b.module, &cfg);
    let mut sinks: Vec<&str> = report.hits.iter().map(|h| h.sink.as_str()).collect();
    sinks.sort_unstable();
    sinks.dedup();
    assert_eq!(
        sinks,
        vec!["WebView.injectJavaScript", "fetch"],
        "mixed external + MMKV this.storage must preserve both MMKV channel read and un-suppressed native_identity: {:?}",
        report.hits
    );
}

#[test]
fn mixed_class_this_storage_phi_preserves_both_custom_get_string_and_mmkv_channel_flows() {
    // `(flag ? new A() : new B()).storage.getString(Clipboard.getString())`:
    //   - `A`: `this.storage = new MMKV()`, with `new A().storage.set("tok", Clipboard.getString())`
    //     writing into MMKV channel `"tok"` -> dynamic-key read on `.getString(...)` flows to `fetch`.
    //   - `B`: `this.storage = { getString: v => { WebView.injectJavaScript(v); return "clean"; } }`,
    //     passing `Clipboard.getString()` into `B`'s custom `getString` -> hits `WebView.injectJavaScript`
    //     without flowing to `fetch` (so `fetch` strictly witnesses `A`'s MMKV channel flow!).
    let mut b = IrTestBuilder::new();
    let gcid = b.global_cid;
    let abi = FrameAbi::HERMES_DEFAULT;

    let (f_main, b_main, _) = b.add_func(
        gcid,
        "func_main_0",
        FunctionKind::Function,
        FuncRole::ModuleInit,
        abi,
        0,
    );

    let (f_a_ctor, b_a_ctor, p_a_ctor) =
        b.add_func(gcid, "A", FunctionKind::Function, FuncRole::Normal, abi, 0);
    {
        let mmkv_ctor = b.get_global(b_a_ctor, "MMKV");
        let mmkv = b.call_new(b_a_ctor, mmkv_ctor, Vec::new());
        b.store_prop(b_a_ctor, p_a_ctor[0], "storage", mmkv);
        b.ret(b_a_ctor, None);
    }

    let (f_b_get, b_b_get, p_b_get) = b.add_func(
        gcid,
        "customGetString",
        FunctionKind::Arrow,
        FuncRole::Normal,
        abi,
        1,
    );
    {
        let wv = b.get_global(b_b_get, "WebView");
        let _ = b.call_method(b_b_get, wv, "injectJavaScript", vec![p_b_get[1]]);
        let clean = b.const_str(b_b_get, "clean");
        b.ret(b_b_get, Some(clean));
    }

    let (f_b_ctor, b_b_ctor, p_b_ctor) =
        b.add_func(gcid, "B", FunctionKind::Function, FuncRole::Normal, abi, 0);
    {
        let custom_storage = b.empty_object(b_b_ctor);
        let custom_fn = b.define_func(b_b_ctor, f_b_get, 1);
        b.store_prop(b_b_ctor, custom_storage, "getString", custom_fn);
        b.store_prop(b_b_ctor, p_b_ctor[0], "storage", custom_storage);
        b.ret(b_b_ctor, None);
    }

    let cls_a = b.define_func(b_main, f_a_ctor, 0);
    let cls_b = b.define_func(b_main, f_b_ctor, 0);

    // Seed MMKV channel via `new A().storage.set("tok", Clipboard.getString())`.
    let seed_a = b.call_new(b_main, cls_a, Vec::new());
    let seed_st = b.load_prop(b_main, seed_a, "storage");
    let clip0 = b.get_global(b_main, "Clipboard");
    let mmkv_secret = b.call_method(b_main, clip0, "getString", Vec::new());
    let _ = b.call_m_kv(b_main, seed_st, "set", "tok", mmkv_secret);

    // `(flag ? new A() : new B()).storage.getString(Clipboard.getString())`
    let flag = b.get_global(b_main, "flag");
    let (b_arm_a, b_arm_b, b_join) = (
        b.add_block(f_main),
        b.add_block(f_main),
        b.add_block(f_main),
    );
    b.cond_branch(b_main, flag, b_arm_a, b_arm_b);
    let inst_a = b.call_new(b_arm_a, cls_a, Vec::new());
    b.branch(b_arm_a, b_join);
    let inst_b = b.call_new(b_arm_b, cls_b, Vec::new());
    b.branch(b_arm_b, b_join);
    let (_, inst_phi) = b.emit_val(
        b_join,
        Op::Phi {
            entries: vec![
                PhiInput::normal(b_arm_a, inst_a),
                PhiInput::normal(b_arm_b, inst_b),
            ],
        },
    );
    let mixed_storage = b.load_prop(b_join, inst_phi, "storage");
    let clip = b.get_global(b_join, "Clipboard");
    let arg_secret = b.call_method(b_join, clip, "getString", Vec::new());
    let (_, res) = b.call_m(b_join, mixed_storage, "getString", &[arg_secret]);
    let _ = b.call_global(b_join, "fetch", vec![res]);
    b.ret(b_join, None);

    assert!(verify_module(&b.module).is_ok());

    let mut cfg = TaintConfig {
        alias_rung: 2,
        native_identity: false,
        ..TaintConfig::default()
    };
    attach_rn_model(&mut cfg);
    cfg.sources.push(SourceSpec::CallReturn {
        name: "Clipboard.getString".to_owned(),
    });
    cfg.sinks.push(SinkSpec::Call {
        name: "fetch".to_owned(),
    });
    cfg.sinks.push(SinkSpec::Call {
        name: "WebView.injectJavaScript".to_owned(),
    });
    let report = run_taint(&b.module, &cfg);
    let mut sinks: Vec<&str> = report.hits.iter().map(|h| h.sink.as_str()).collect();
    sinks.sort_unstable();
    sinks.dedup();
    assert_eq!(
        sinks,
        vec!["WebView.injectJavaScript", "fetch"],
        "both B's custom getString flow and A's MMKV channel flow must survive on (flag ? new A() : new B()).storage: {:?}",
        report.hits
    );
}

#[test]
fn mmkv_partly_external_esm_barrel_propagates_and_isolates_keys_at_rung0_and_rung2() {
    let run_case = |read_key: &str, alias_rung: u8| -> usize {
        let mut b = IrTestBuilder::new();

        let c_store = b.add_esm_class("src/store.js");
        let c_barrel = b.add_esm_class("src/barrel.js");
        let c_writer = b.add_esm_class("src/writer.js");
        let c_reader = b.add_esm_class("src/reader.js");

        // `store.js`: `export const s = createMMKV();`
        let (f_store, b_store, _) = b.add_fn(c_store, "func_main_0", 0);
        b.module.functions[f_store.index()].role = FuncRole::ModuleInit;
        b.attach_esm_record(c_store, "src/store.js", f_store, &[], &[("s", "s")]);
        let s_handle = b.call_global(b_store, "createMMKV", Vec::new());
        b.store_local_var(b_store, 0, s_handle);
        b.ret(b_store, None);

        // `barrel.js`: `export * from './store.js'; export * from 'unbundled-ext-pkg';`
        let (f_barrel, b_barrel, _) = b.add_fn(c_barrel, "func_main_0", 0);
        b.module.functions[f_barrel.index()].role = FuncRole::ModuleInit;
        let name_barrel = b.intern("src/barrel.js");
        let req_store = b.intern("./store.js");
        let req_ext = b.intern("unbundled-ext-pkg");
        b.module.add_module_record(ModuleRecord {
            name: name_barrel,
            owner_class: Some(c_barrel),
            entry_func: Some(f_barrel),
            kind: ModuleRecordKind::Esm(EsModule {
                imports: Vec::new(),
                exports: vec![
                    ExportDecl::Star {
                        module_request: req_store,
                    },
                    ExportDecl::Star {
                        module_request: req_ext,
                    },
                ],
                module_requests: vec![
                    ModuleRequest {
                        specifier: req_store,
                        lazy: false,
                    },
                    ModuleRequest {
                        specifier: req_ext,
                        lazy: false,
                    },
                ],
            }),
        });
        b.ret(b_barrel, None);

        // `writer.js`: `import { s } from './barrel.js'; s.set("tok", Clipboard.getString());`
        let (f_writer, b_writer, _) = b.add_fn(c_writer, "func_main_0", 0);
        b.module.functions[f_writer.index()].role = FuncRole::ModuleInit;
        b.attach_esm_record(
            c_writer,
            "src/writer.js",
            f_writer,
            &[("s", "s", "./barrel.js")],
            &[],
        );
        let s_w = b.load_external_var(b_writer, 0);
        let clip = b.get_global(b_writer, "Clipboard");
        let secret = b.call_method(b_writer, clip, "getString", Vec::new());
        let k_write = b.const_str(b_writer, "tok");
        let (set_iid, _) = b.call_m(b_writer, s_w, "set", &[k_write, secret]);
        b.ret(b_writer, None);

        // `reader.js`: `import { s } from './barrel.js'; fetch(s.getString(read_key));`
        let (f_reader, b_reader, _) = b.add_fn(c_reader, "func_main_0", 0);
        b.module.functions[f_reader.index()].role = FuncRole::ModuleInit;
        b.attach_esm_record(
            c_reader,
            "src/reader.js",
            f_reader,
            &[("s", "s", "./barrel.js")],
            &[],
        );
        let s_r = b.load_external_var(b_reader, 0);
        let (get_iid, loaded) = b.call_m_s(b_reader, s_r, "getString", read_key);
        let _ = b.call_global(b_reader, "fetch", vec![loaded]);
        b.ret(b_reader, None);

        assert!(verify_module(&b.module).is_ok());
        let links = ModuleLinkTable::build_with_policy(&b.module, None, RN_SPECIFIER_POLICY);
        let idx = build_rn_reactive_index(&b.module, &links);
        for iid in [set_iid, get_iid] {
            assert!(
                !idx.channel_api_calls.contains_key(&iid),
                "partly-external barrel call {iid:?} must stay out of definite channel_api_calls"
            );
            assert!(
                idx.cand_channel_handle_calls.contains_key(&iid),
                "partly-external barrel call {iid:?} must enter cand_channel_handle_calls"
            );
        }

        let mut cfg = TaintConfig {
            alias_rung,
            ..TaintConfig::default()
        };
        attach_rn_model(&mut cfg);
        cfg.sources.push(SourceSpec::CallReturn {
            name: "Clipboard.getString".to_owned(),
        });
        cfg.sinks.push(SinkSpec::Call {
            name: "fetch".to_owned(),
        });
        run_taint(&b.module, &cfg).hits.len()
    };

    for rung in [0u8, 2u8] {
        assert_eq!(
            run_case("tok", rung),
            1,
            "alias_rung={rung}: matching key 'tok' through partly external ESM barrel must propagate taint"
        );
        assert_eq!(
            run_case("other", rung),
            0,
            "alias_rung={rung}: clean key 'other' through partly external ESM barrel must produce 0 hits"
        );
    }
}
