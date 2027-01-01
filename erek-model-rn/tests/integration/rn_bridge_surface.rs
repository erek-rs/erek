//! Zero-`erek-taint` React Native guest `BridgeSurface` extraction and
//! `RnAnalysisModel` (`AnalysisPlatform`) integration tests (`feature = "analysis"`).

use std::collections::BTreeMap;
use std::ops::Range;

use crate::common::IrTestBuilder;
use erek_analysis::bridge::{
    AnalysisPlatform, BridgeEventEmitSite, BridgeEventPayload, BridgeModuleExport, BridgeSurface,
    link_bridge_modules,
};
use erek_analysis::callgraph::{
    CallGraph, CandChannelOp, ChannelApiCall, ChannelDomain, ChannelRegistry,
};
use erek_analysis::dataflow::pta::{PtaConfig, PtaParts, analyze_with_links_and_roots};
use erek_analysis::module_link::ModuleLinkTable;
use erek_ir::frame::FrameAbi;
use erek_ir::id::FuncId;
use erek_ir::module::{FuncRole, FunctionKind, Module};
use erek_ir::op::{Op, PhiInput};
use erek_ir::verify_module;
use erek_model_rn::{
    RN_SPECIFIER_POLICY, RnAnalysisModel, RnChannelDomains, RnChannels, RnSymbols,
    build_rn_reactive_index, extract_rn_bridge_surface, recover_metro_modules,
};

#[test]
fn rn_bridge_surface_extracts_metro_numeric_cjs_lexical_interop_and_events() {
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

    // Metro module 42 (no verboseName):
    //   exports.TurboModuleRegistry = global.TurboModuleRegistry;
    //   exports.NativeModules = global.NativeModules;
    let (f_mod42, b_mod42, p_mod42) = b.add_func(
        gcid,
        "mod42_factory",
        FunctionKind::Function,
        FuncRole::Normal,
        abi,
        7,
    );
    {
        let glob_obj = b.emit_val(b_mod42, Op::LoadGlobalObject).1;
        let tmr = b.load_prop(b_mod42, glob_obj, "TurboModuleRegistry");
        let nm = b.load_prop(b_mod42, glob_obj, "NativeModules");
        b.store_prop(b_mod42, p_mod42[6], "TurboModuleRegistry", tmr);
        b.store_prop(b_mod42, p_mod42[6], "NativeModules", nm);
        b.ret(b_mod42, Some(p_mod42[6]));
    }

    // Listener callbacks
    let (f_cb1, b_cb1, _) = b.add_func(
        gcid,
        "onPushSecret",
        FunctionKind::Arrow,
        FuncRole::Normal,
        abi,
        1,
    );
    b.ret(b_cb1, None);
    let (f_cb2, b_cb2, _) = b.add_func(
        gcid,
        "onNativeTick",
        FunctionKind::Arrow,
        FuncRole::Normal,
        abi,
        1,
    );
    b.ret(b_cb2, None);

    // Metro module 0 (`depMap = [42]`): captures `_$$_REQUIRE`, `_dependencyMap`,
    // and `DeviceEventEmitter` into lexical slots read by nested `inner_bridge`.
    let (f_mod0, b_mod0, p_mod0) = b.add_func(
        gcid,
        "mod0_factory",
        FunctionKind::Function,
        FuncRole::Normal,
        abi,
        7,
    );
    let (f_inner, b_inner, p_inner) = b.add_func(
        gcid,
        "inner_bridge",
        FunctionKind::Function,
        FuncRole::Normal,
        abi,
        1,
    );
    {
        let _ = b.new_lex_env(b_mod0, 3);
        let dee = b.get_global(b_mod0, "DeviceEventEmitter");
        b.put_lex(b_mod0, 0, 0, p_mod0[2]); // _$$_REQUIRE
        b.put_lex(b_mod0, 0, 1, p_mod0[7]); // _dependencyMap
        b.put_lex(b_mod0, 0, 2, dee); // DeviceEventEmitter
        let inner_cls = b.define_func(b_mod0, f_inner, 1);
        let undef = b.const_undef(b_mod0);
        let dyn_name = b.get_global(b_mod0, "__dyn_mod_name__");
        let _ = b.call(b_mod0, inner_cls, Some(undef), vec![dyn_name]);
        b.ret(b_mod0, None);
    }

    let payload_val;
    {
        let req_fn = b.get_lex(b_inner, 0, 0);
        let dep_map = b.get_lex(b_inner, 0, 1);
        let dee = b.get_lex(b_inner, 0, 2);
        let slot0 = b.load_idx(b_inner, dep_map, 0);
        let undef = b.const_undef(b_inner);
        let m42 = b.call(b_inner, req_fn, Some(undef), vec![slot0]);

        // Babel interop wrapper around `m42`
        let interop = b.get_global(b_inner, "_interopRequireDefault");
        let m42_wrapped = b.call(b_inner, interop, Some(undef), vec![m42]);
        let m42_def = b.load_prop(b_inner, m42_wrapped, "default");

        let tmr = b.load_prop(b_inner, m42_def, "TurboModuleRegistry");
        let nm = b.load_prop(b_inner, m42, "NativeModules");

        // 1. Static `tmr.getEnforcing("BridgeLauncher")`
        let s_launcher = b.const_str(b_inner, "BridgeLauncher");
        let _ = b.call_method(b_inner, tmr, "getEnforcing", vec![s_launcher]);

        // 2. Static `global.__turboModuleProxy("SecureKeystore")`
        let glob = b.get_global(b_inner, "global");
        let proxy_fn = b.load_prop(b_inner, glob, "__turboModuleProxy");
        let s_keystore = b.const_str(b_inner, "SecureKeystore");
        let _ = b.call(b_inner, proxy_fn, Some(glob), vec![s_keystore]);

        // 3. Static `nm.LinkingManager` & `nm["Clipboard"]`, plus ignored metadata props
        let _ = b.load_prop(b_inner, nm, "LinkingManager");
        let s_clip = b.const_str(b_inner, "Clipboard");
        let clip_mod = b.load_prop_dyn(b_inner, nm, s_clip);
        let _ = b.load_prop(b_inner, nm, "default");
        let s_esmod = b.const_str(b_inner, "__esModule");
        let _ = b.load_prop_dyn(b_inner, nm, s_esmod);

        // 4. Dynamic `tmr.get(dynKey)` & `nm[dynKey]`
        let dyn_key = p_inner[1];
        let _ = b.call_method(b_inner, tmr, "get", vec![dyn_key]);
        let _ = b.load_prop_dyn(b_inner, nm, dyn_key);

        // 5. `DeviceEventEmitter.addListener("onPushSecret", cb1)`
        let ev1 = b.const_str(b_inner, "onPushSecret");
        let cb1 = b.define_func(b_inner, f_cb1, 1);
        let _ = b.call_method(b_inner, dee, "addListener", vec![ev1, cb1]);

        // 6. `new NativeEventEmitter(clip_mod).addListener("onNativeTick", cb2)`
        let nee_ctor = b.get_global(b_inner, "NativeEventEmitter");
        let nee = b.call_new(b_inner, nee_ctor, vec![clip_mod]);
        let ev2 = b.const_str(b_inner, "onNativeTick");
        let cb2 = b.define_func(b_inner, f_cb2, 1);
        let _ = b.call_method(b_inner, nee, "addListener", vec![ev2, cb2]);

        // 7. `RCTDeviceEventEmitter.emit("jsPing", payload)`
        let rct_dee = b.get_global(b_inner, "RCTDeviceEventEmitter");
        let ev_emit = b.const_str(b_inner, "jsPing");
        payload_val = b.const_str(b_inner, "hello-host");
        let _ = b.call_method(b_inner, rct_dee, "emit", vec![ev_emit, payload_val]);

        b.ret(b_inner, None);
    }

    {
        let d_fn = b.get_global(b_global, "__d");
        let undef = b.const_undef(b_global);

        let c0 = b.define_func(b_global, f_mod0, 7);
        let id0 = b.const_i32(b_global, 0);
        let dm0 = b.const_u32_array(b_global, &[42]);
        let _ = b.call(b_global, d_fn, Some(undef), vec![c0, id0, dm0]);

        let c42 = b.define_func(b_global, f_mod42, 7);
        let id42 = b.const_i32(b_global, 42);
        let dm42 = b.const_u32_array(b_global, &[]);
        let _ = b.call(b_global, d_fn, Some(undef), vec![c42, id42, dm42]);

        let r_fn = b.get_global(b_global, "__r");
        let z = b.const_i32(b_global, 0);
        let _ = b.call(b_global, r_fn, Some(undef), vec![z]);
        b.ret(b_global, None);
    }

    let model_default = RnAnalysisModel::new();
    assert!(
        model_default.needs_prepare_module(&b.module),
        "unprepared Metro module with __d/__r must report needs_prepare_module = true"
    );

    let stats = recover_metro_modules(&mut b.module);
    assert_eq!(stats.modules_recovered, 2);
    assert!(verify_module(&b.module).is_ok());
    assert!(
        !model_default.needs_prepare_module(&b.module),
        "recovered Metro module must report needs_prepare_module = false"
    );

    let default_domains = RnChannelDomains::default();
    assert_eq!(default_domains.device_event, ChannelDomain::DOMAIN_0);
    assert_eq!(default_domains.async_storage, ChannelDomain::DOMAIN_1);

    let surface = extract_rn_bridge_surface(&b.module);
    let import_names: Vec<&str> = surface
        .module_imports
        .iter()
        .map(|s| s.module_name.as_str())
        .collect();
    assert_eq!(
        import_names,
        vec![
            "BridgeLauncher",
            "SecureKeystore",
            "LinkingManager",
            "Clipboard"
        ]
    );
    assert_eq!(surface.dynamic_module_imports.len(), 2);

    assert_eq!(surface.event_listeners.len(), 2);
    assert_eq!(
        surface.event_listeners[0].event_name.as_deref(),
        Some("onPushSecret")
    );
    assert_eq!(
        surface.event_listeners[0].unwired_payload_global,
        Some(RnSymbols::BRIDGE_PAYLOAD_GLOBAL)
    );
    assert_eq!(
        surface.event_listeners[0].channel_domain,
        default_domains.device_event
    );
    assert_eq!(
        surface.event_listeners[1].event_name.as_deref(),
        Some("onNativeTick")
    );
    assert_eq!(surface.event_listeners[1].unwired_payload_global, None);
    assert_eq!(
        surface.event_listeners[1].channel_domain,
        default_domains.device_event
    );

    // Dynamic allocation after 2 host channels yields `(DOMAIN_2, DOMAIN_3)`.
    let mut reg = ChannelRegistry::new();
    assert_eq!(
        reg.register("host.app_storage"),
        Some(ChannelDomain::DOMAIN_0)
    );
    assert_eq!(
        reg.register("host.local_storage"),
        Some(ChannelDomain::DOMAIN_1)
    );
    let rebound_domains = RnChannelDomains::allocate(&mut reg).expect("allocate RN domains");
    assert_eq!(rebound_domains.device_event, ChannelDomain::DOMAIN_2);
    assert_eq!(rebound_domains.async_storage, ChannelDomain::DOMAIN_3);
    assert_eq!(
        reg.lookup(RnChannels::DEVICE_EVENT),
        Some(ChannelDomain::DOMAIN_2)
    );
    assert_eq!(
        reg.lookup(RnChannels::ASYNC_STORAGE),
        Some(ChannelDomain::DOMAIN_3)
    );

    let links = ModuleLinkTable::build_with_policy(&b.module, None, RN_SPECIFIER_POLICY);
    assert!(
        (RN_SPECIFIER_POLICY.normalized_bundle_parts)("src/App.tsx").is_none(),
        "RN_SPECIFIER_POLICY does not decompose multi-bundle @normalized parts"
    );
    let base_cg = CallGraph::build_with_links(&b.module, &links);
    let pta_cfg = PtaConfig {
        canary_policy: RnChannels::CANARY_POLICY,
        ..PtaConfig::default()
    };
    let PtaParts {
        graph: pta_graph,
        tables: _pta_tables,
        stats: pta_stats,
    } = analyze_with_links_and_roots(&b.module, &links, &base_cg, &pta_cfg, None).into_parts();
    assert!(!pta_stats.capped);
    assert_eq!(pta_graph.site_count(), base_cg.site_count());
    let rebound_model = RnAnalysisModel::with_channels(rebound_domains);
    let rebound_surface = rebound_model.extract_bridge_surface(&b.module, &links);
    assert_eq!(
        rebound_surface.event_listeners[0].channel_domain,
        ChannelDomain::DOMAIN_2
    );

    assert_eq!(surface.event_emits.len(), 1);
    assert_eq!(surface.event_emits[0].event_name.as_deref(), Some("jsPing"));
    assert!(surface.event_emits[0].event_sym.is_some());
    assert_eq!(
        surface.event_emits[0].payload,
        BridgeEventPayload::Direct(payload_val)
    );
    assert!(!surface.event_emits[0].from_host);
}

#[derive(Debug)]
struct SyntheticHostPlatform;

impl AnalysisPlatform for SyntheticHostPlatform {
    fn extract_bridge_surface_in_range(
        &self,
        module: &Module,
        _links: &ModuleLinkTable,
        func_range: Range<usize>,
    ) -> BridgeSurface {
        let mut surface = BridgeSurface::default();
        if func_range.is_empty() {
            return surface;
        }
        let f_open = FuncId::new(func_range.start as u32);
        let mut methods = BTreeMap::new();
        methods.insert("openWant".to_owned(), vec![f_open]);
        surface.module_exports.push(BridgeModuleExport {
            class_name: "BridgeLauncherHost".to_owned(),
            registered_names: vec!["BridgeLauncher".to_owned()],
            ctor: None,
            methods,
            host_context: None,
        });

        let b0 = module.functions[f_open.index()].blocks[0];
        let emit_iid = module.blocks[b0.index()].insts[0];
        let payload = module.insts[emit_iid.index()]
            .result
            .expect("host payload result");
        surface.event_emits.push(BridgeEventEmitSite {
            func: f_open,
            block: b0,
            inst: emit_iid,
            event_name: Some("onPushSecret".to_owned()),
            event_sym: module.sym.get("onPushSecret"),
            payload: BridgeEventPayload::Direct(payload),
            from_host: true,
        });
        surface
    }
}

#[test]
fn rn_analysis_model_links_guest_bridge_with_synthetic_host_exports() {
    let host_mod = {
        let mut hb = IrTestBuilder::new();
        let (_f_open, b_open, _) = hb.add_func(
            hb.global_cid,
            "openWant",
            FunctionKind::Function,
            FuncRole::Normal,
            FrameAbi::DYNAMIC_DEFAULT,
            1,
        );
        let _ = hb.intern("onPushSecret");
        let msg = hb.const_str(b_open, "host-secret");
        hb.ret(b_open, Some(msg));
        assert!(verify_module(&hb.module).is_ok());
        hb.module
    };

    let guest_mod = {
        let mut gb = IrTestBuilder::new();
        let abi = FrameAbi::HERMES_DEFAULT;
        let (_f_global, b_global, _) = gb.add_func(
            gb.global_cid,
            "global",
            FunctionKind::Function,
            FuncRole::ModuleInit,
            abi,
            0,
        );
        let (f_mod0, b_mod0, _) = gb.add_func(
            gb.global_cid,
            "mod0",
            FunctionKind::Function,
            FuncRole::Normal,
            abi,
            7,
        );
        let (f_cb, b_cb, _) = gb.add_func(
            gb.global_cid,
            "onSecret",
            FunctionKind::Arrow,
            FuncRole::Normal,
            abi,
            1,
        );
        gb.ret(b_cb, None);

        let tmr = gb.get_global(b_mod0, "TurboModuleRegistry");
        let s_launcher = gb.const_str(b_mod0, "BridgeLauncher");
        let launcher = gb.call_method(b_mod0, tmr, "getEnforcing", vec![s_launcher]);
        let arg = gb.const_str(b_mod0, "ohos://detail");
        let _ = gb.call_method(b_mod0, launcher, "openWant", vec![arg]);

        let dee = gb.get_global(b_mod0, "DeviceEventEmitter");
        let ev = gb.const_str(b_mod0, "onPushSecret");
        let cb = gb.define_func(b_mod0, f_cb, 1);
        let _ = gb.call_method(b_mod0, dee, "addListener", vec![ev, cb]);
        gb.ret(b_mod0, None);

        let d_fn = gb.get_global(b_global, "__d");
        let undef = gb.const_undef(b_global);
        let c0 = gb.define_func(b_global, f_mod0, 7);
        let id0 = gb.const_i32(b_global, 0);
        let dm0 = gb.const_u32_array(b_global, &[]);
        let _ = gb.call(b_global, d_fn, Some(undef), vec![c0, id0, dm0]);
        let r_fn = gb.get_global(b_global, "__r");
        let _ = gb.call(b_global, r_fn, Some(undef), vec![id0]);
        gb.ret(b_global, None);
        assert!(verify_module(&gb.module).is_ok());
        gb.module
    };

    let (linked, report) = link_bridge_modules(
        &SyntheticHostPlatform,
        &RnAnalysisModel::new(),
        vec![("host.abc".to_owned(), host_mod)],
        vec![("index.android.bundle".to_owned(), guest_mod)],
    );
    assert!(
        verify_module(&linked).is_ok(),
        "linked bridge module must pass verify_module"
    );
    assert_eq!(report.linked_bridge_modules, vec!["BridgeLauncher"]);
    assert_eq!(report.rewritten_import_sites, 1);
    assert_eq!(report.linked_event_channels, vec!["onPushSecret"]);
}

#[test]
fn rn_bridge_surface_propagates_past_20_reverse_and_cyclic_carrier_hops() {
    let mut b = IrTestBuilder::new();
    let holder_cid = b.add_normal_class("BridgeHolder");
    let (f_con, b_con, p_con) = b.add_fn(holder_cid, "consumeBridge", 0);
    let (f_cb_dev, b_cb_dev, _) = b.add_fn(b.global_cid, "onDev", 1);
    b.ret(b_cb_dev, None);
    let (f_cb_nat, b_cb_nat, _) = b.add_fn(b.global_cid, "onNat", 1);
    b.ret(b_cb_nat, None);
    {
        let this_v = p_con[0];
        let tmr0 = b.load_prop(b_con, this_v, "tmr");
        let nm0 = b.load_prop_dyn_str(b_con, this_v, "nm");
        let dee = b.load_prop(b_con, this_v, "dee");
        let nee = b.load_prop(b_con, this_v, "nee");
        let (b1, tmr) = b.cyclic_phi_hop(f_con, b_con, tmr0);
        let (b2, nm) = b.cyclic_phi_hop(f_con, b1, nm0);
        b.store_prop(b2, this_v, "tmr", tmr);

        let _ = b.call_m_s(b2, tmr, "getEnforcing", "DeepChainTurbo");
        let _ = b.load_prop(b2, nm, "DeepChainNative");
        let _ = b.load_prop_dyn_str(b2, nm, "DeepChainDynNative");
        let cb_dev = b.define_func(b2, f_cb_dev, 1);
        let _ = b.call_m_kv(b2, dee, "addListener", "deepDeviceEvent", cb_dev);
        let cb_nat = b.define_func(b2, f_cb_nat, 1);
        let _ = b.call_m_kv(b2, nee, "addListener", "deepNativeEvent", cb_nat);
        let payload = b.const_str(b2, "payload");
        let _ = b.call_m_kv(b2, dee, "emit", "deepGuestEmit", payload);
        b.ret(b2, None);
    }

    let (f_seed, b_seed, p_seed) = b.add_fn(holder_cid, "seedBridge", 0);
    {
        let (this_v, bag) = (p_seed[0], b.get_lex(b_seed, 0, 0));
        let wrapped = b.call_global(b_seed, "_interopRequireDefault", vec![bag]);
        let def_bag = b.load_prop(b_seed, wrapped, "default");
        let tmr = b.load_prop(b_seed, def_bag, "TurboModuleRegistry");
        let nm = b.load_prop_dyn_str(b_seed, bag, "NativeModules");
        let dee = b.load_prop(b_seed, bag, "DeviceEventEmitter");
        let nee_ctor = b.load_prop(b_seed, bag, "NativeEventEmitter");
        let seed_bridge = b.load_prop(b_seed, nm, "SeedBridge");
        let nee = b.call_new(b_seed, nee_ctor, vec![seed_bridge]);
        b.store_prop(b_seed, this_v, "tmr", tmr);
        b.store_prop_dyn_str(b_seed, this_v, "nm", nm);
        b.store_prop(b_seed, this_v, "dee", dee);
        b.store_prop(b_seed, this_v, "nee", nee);
        b.ret(b_seed, None);
    }

    b.build_reverse_esm_chain(
        "bridge_hop",
        22,
        &[],
        |b, b_leaf, bag| {
            let _ = b.new_lex_env(b_leaf, 1);
            b.put_lex(b_leaf, 0, 0, bag);
            let holder = b.empty_object(b_leaf);
            let seed_fn = b.define_func(b_leaf, f_seed, 0);
            let con_fn = b.define_func(b_leaf, f_con, 0);
            let _ = b.call(b_leaf, seed_fn, Some(holder), Vec::new());
            let _ = b.call(b_leaf, con_fn, Some(holder), Vec::new());
            b.ret(b_leaf, None);
        },
        |b, f_last, b_last| {
            let req_bag = b.require_id(b_last, 500);
            b.cyclic_phi_hop(f_last, b_last, req_bag)
        },
    );

    b.add_reverse_cjs_reexport_chain("cjs_reexport", 500, 3);
    let (f_leaf, b_leaf, p_leaf) = b.add_cjs_fn("src/cjs_leaf_503.js", 503);
    let glob_obj = b.emit_val(b_leaf, Op::LoadGlobalObject).1;
    let tmr0 = b.load_prop(b_leaf, glob_obj, "TurboModuleRegistry");
    let nm0 = b.load_prop_dyn_str(b_leaf, glob_obj, "NativeModules");
    let dee0 = b.get_global(b_leaf, "DeviceEventEmitter");
    let nee0 = b.get_global(b_leaf, "NativeEventEmitter");
    let (b_after, tmr) = b.cyclic_phi_hop(f_leaf, b_leaf, tmr0);
    let ex_obj = b.load_prop(b_after, p_leaf[5], "exports");
    b.store_prop(b_after, ex_obj, "TurboModuleRegistry", tmr);
    b.store_prop_dyn_str(b_after, ex_obj, "NativeModules", nm0);
    b.store_prop(b_after, p_leaf[6], "DeviceEventEmitter", dee0);
    b.store_prop(b_after, p_leaf[6], "NativeEventEmitter", nee0);
    b.ret(b_after, Some(p_leaf[6]));

    assert!(verify_module(&b.module).is_ok());

    let s = extract_rn_bridge_surface(&b.module);
    let names: Vec<_> = s.module_imports.iter().map(|i| &*i.module_name).collect();
    assert_eq!(names[..2], ["DeepChainTurbo", "DeepChainNative"]);
    assert_eq!(names[2..], ["DeepChainDynNative", "SeedBridge"]);
    assert!(s.module_imports[..3].iter().all(|i| i.func == f_con));
    assert_eq!([s.event_listeners.len(), s.event_emits.len()], [2, 1]);
    let (l0, l1) = (&s.event_listeners[0], &s.event_listeners[1]);
    let e0 = &s.event_emits[0];
    assert_eq!([l0.func, l1.func, e0.func], [f_con, f_con, f_con]);
    assert_eq!(l0.event_name.as_deref(), Some("deepDeviceEvent"));
    let bg = Some(RnSymbols::BRIDGE_PAYLOAD_GLOBAL);
    assert_eq!(
        [l0.unwired_payload_global, l1.unwired_payload_global],
        [bg, None]
    );
    assert_eq!(l1.event_name.as_deref(), Some("deepNativeEvent"));
    assert_eq!(e0.event_name.as_deref(), Some("deepGuestEmit"));
}

#[test]
fn rn_reactive_index_mmkv_handle_propagates_past_20_reverse_and_cyclic_carrier_hops() {
    let mut b = IrTestBuilder::new();
    let (mut noop_iid, mut read_iid, mut write_iid) = (None, None, None);
    b.build_reverse_esm_chain(
        "mmkv_hop",
        25,
        &[],
        |b, b_leaf, h_cyc| {
            noop_iid = Some(b.call_m_s(b_leaf, h_cyc, "contains", "session_jwt").0);
            let (riid, val) = b.call_m_s(b_leaf, h_cyc, "getString", "session_jwt");
            read_iid = Some(riid);
            b.ret(b_leaf, Some(val));
        },
        |b, f_last, b_last| {
            let mmkv_ctor = b.get_global(b_last, "MMKV");
            let s0 = b.call_new(b_last, mmkv_ctor, Vec::new());
            let (b_end, s_cyc) = b.cyclic_phi_hop(f_last, b_last, s0);
            let (k_w, secret) = (b.const_str(b_end, "session_jwt"), b.const_str(b_end, "tok"));
            write_iid = Some(b.call_m(b_end, s_cyc, "set", &[k_w, secret]).0);
            (b_end, s_cyc)
        },
    );

    assert!(verify_module(&b.module).is_ok());

    let links = ModuleLinkTable::build_with_policy(&b.module, None, RN_SPECIFIER_POLICY);
    let idx = build_rn_reactive_index(&b.module, &links);
    let (dom, key) = (
        RnChannelDomains::default().async_storage,
        b.module.sym.get("session_jwt"),
    );
    let (api, jwt) = (&idx.channel_api_calls, key.unwrap());
    assert!(idx.cand_channel_handle_calls.is_empty());
    assert_eq!(idx.channel_write_site_count[dom.idx()], 1);
    assert!(matches!(
        api.get(&write_iid.unwrap()),
        Some(ChannelApiCall::Write { domain, key: Some(k), .. }) if *domain == dom && *k == jwt
    ));
    let (rd, noop) = (
        ChannelApiCall::Read { domain: dom, key },
        ChannelApiCall::PrimitiveNoop,
    );
    assert_eq!(api.get(&read_iid.unwrap()), Some(&rd));
    assert_eq!(api.get(&noop_iid.unwrap()), Some(&noop));
}

#[test]
fn rn_reactive_index_mmkv_handle_propagates_across_interop_wrapper_and_this_prop() {
    let mut b = IrTestBuilder::new();
    let svc_cid = b.add_normal_class("MmkvService");

    let (f_init, b_init, p_init) = b.add_fn(svc_cid, "initStorage", 0);
    let (alloc_iid, direct_write_iid);
    {
        let this_v = p_init[0];
        let mmkv_ctor = b.get_global(b_init, "MMKV");
        let s0 = b.call_new(b_init, mmkv_ctor, Vec::new());
        alloc_iid = match b.module.value(s0).expect("mmkv val").def {
            erek_ir::ValueDef::Inst(iid) => iid,
            other => panic!("expected inst value, got {other:?}"),
        };
        let s_wrapped = b.call_global(b_init, "_interopRequireDefault", vec![s0]);

        // Grounded `Phi([_interopRequireDefault(new MMKV()), undefined])` must still
        // confirm as a definite MMKV handle in `channel_api_calls`.
        let cond = b.get_global(b_init, "__cond__");
        let (b_null_arm, b_join) = (b.add_block(f_init), b.add_block(f_init));
        b.cond_branch(b_init, cond, b_join, b_null_arm);
        let undef_arm = b.const_undef(b_null_arm);
        b.branch(b_null_arm, b_join);
        let (_, s_phi) = b.emit_val(
            b_join,
            Op::Phi {
                entries: vec![
                    PhiInput::normal(b_init, s_wrapped),
                    PhiInput::normal(b_null_arm, undef_arm),
                ],
            },
        );
        let k_init = b.const_str(b_join, "init_key");
        let v_init = b.const_str(b_join, "init_tok");
        direct_write_iid = b.call_m(b_join, s_phi, "set", &[k_init, v_init]).0;

        b.store_prop(b_join, this_v, "storage", s_wrapped);
        b.store_prop_dyn_str(b_join, this_v, "backup", s_wrapped);
        b.ret(b_join, None);
    }

    let (f_use, b_use, p_use) = b.add_fn(svc_cid, "useStorage", 0);
    let (write_iid, read_iid, unmapped_read_iid, mixed_read_iid, alloc2_iid);
    {
        let this_v = p_use[0];
        let h0 = b.load_prop(b_use, this_v, "storage");
        let h1 = b.load_prop_dyn_str(b_use, this_v, "backup");
        let (b_after, h_cyc) = b.cyclic_phi_hop(f_use, b_use, h0);
        let k_w = b.const_str(b_after, "auth_key");
        let secret = b.const_str(b_after, "tok");
        write_iid = b.call_m(b_after, h_cyc, "set", &[k_w, secret]).0;
        let (riid, _) = b.call_m_s(b_after, h1, "getString", "auth_key");
        read_iid = riid;

        // Unmapped `GetLexVar` (`eids.is_empty()`) must stay out of `channel_api_calls`
        // and register in `cand_channel_handle_calls`.
        let unmapped_lex = b.get_lex(b_after, 2, 0);
        unmapped_read_iid = b.call_m_s(b_after, unmapped_lex, "getString", "auth_key").0;

        // Mixed `Phi([createMMKV(), customObj])` must also stay out of `channel_api_calls`
        // and register in `cand_channel_handle_calls`.
        let cond = b.get_global(b_after, "__mix_cond__");
        let (b_mmkv_arm, b_obj_arm, b_mix_join) =
            (b.add_block(f_use), b.add_block(f_use), b.add_block(f_use));
        b.cond_branch(b_after, cond, b_mmkv_arm, b_obj_arm);
        let s_create = b.call_global(b_mmkv_arm, "createMMKV", Vec::new());
        alloc2_iid = match b.module.value(s_create).expect("createMMKV val").def {
            erek_ir::ValueDef::Inst(iid) => iid,
            other => panic!("expected inst value, got {other:?}"),
        };
        b.branch(b_mmkv_arm, b_mix_join);
        let custom_obj = b.empty_object(b_obj_arm);
        b.branch(b_obj_arm, b_mix_join);
        let (_, mixed_phi) = b.emit_val(
            b_mix_join,
            Op::Phi {
                entries: vec![
                    PhiInput::normal(b_mmkv_arm, s_create),
                    PhiInput::normal(b_obj_arm, custom_obj),
                ],
            },
        );
        let (mriid, loaded) = b.call_m_s(b_mix_join, mixed_phi, "getString", "auth_key");
        mixed_read_iid = mriid;
        b.ret(b_mix_join, Some(loaded));
    }

    assert!(verify_module(&b.module).is_ok());

    let links = ModuleLinkTable::build_with_policy(&b.module, None, RN_SPECIFIER_POLICY);
    let idx = build_rn_reactive_index(&b.module, &links);
    let dom = RnChannelDomains::default().async_storage;
    let init_key = b.module.sym.get("init_key");
    let auth_key = b.module.sym.get("auth_key");

    for aid in [alloc_iid, alloc2_iid] {
        assert_eq!(
            idx.channel_api_calls.get(&aid),
            Some(&ChannelApiCall::NewHandle {
                domain: dom,
                init_obj: None,
            })
        );
    }
    assert!(matches!(
        idx.channel_api_calls.get(&direct_write_iid),
        Some(ChannelApiCall::Write { domain, key: k, .. }) if *domain == dom && *k == init_key
    ));
    assert!(
        !idx.cand_channel_handle_calls
            .contains_key(&direct_write_iid)
    );

    // `this.<prop>`, unmapped `GetLexVar`, and mixed `Phi([createMMKV(), customObj])`
    // must NOT be pre-confirmed in `channel_api_calls`; they must register as
    // candidate handle calls for per-allocation Rung-2 PTA resolution.
    for cand_iid in [write_iid, read_iid, unmapped_read_iid, mixed_read_iid] {
        assert!(
            !idx.channel_api_calls.contains_key(&cand_iid),
            "site {cand_iid:?} must not be pre-confirmed in channel_api_calls"
        );
    }
    assert!(matches!(
        idx.cand_channel_handle_calls.get(&write_iid),
        Some(c) if c.domain == dom && matches!(c.op, CandChannelOp::Write { key, .. } if key == auth_key)
    ));
    for read_cand_iid in [read_iid, unmapped_read_iid, mixed_read_iid] {
        assert!(matches!(
            idx.cand_channel_handle_calls.get(&read_cand_iid),
            Some(c) if c.domain == dom && c.op == CandChannelOp::Read { key: auth_key }
        ));
    }
}
