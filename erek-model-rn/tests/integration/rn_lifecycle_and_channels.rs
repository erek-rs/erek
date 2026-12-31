//! React Native `AppRegistry`, `Linking.getInitialURL().then(...)`, React class
//! & navigation components, `BatchedBridge`, `DeviceEventEmitter` (`rn.device_event`),
//! and `MMKV` (`rn.async_storage`) end-to-end taint & key-isolation tests.

use crate::common::IrTestBuilder;
use erek_analysis::callgraph::{ChannelDomain, ChannelRegistry};
use erek_analysis::dataflow::StaticLexEnvIndex;
use erek_analysis::module_link::ModuleLinkTable;
use erek_ir::frame::FrameAbi;
use erek_ir::module::{FuncRole, FunctionKind};
use erek_ir::op::{Op, PhiInput};
use erek_ir::verify_module;
use erek_model_rn::{
    RN_SPECIFIER_POLICY, RnChannelDomains, RnSymbols, attach_rn_model, build_rn_reactive_index,
    build_rn_reactive_index_with_lex_env_and_channels, recover_metro_modules, rn_preset,
    synthesize_rn_harness,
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
