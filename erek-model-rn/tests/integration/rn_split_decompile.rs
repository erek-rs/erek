//! Metro & React Native `RN_SPLIT_POLICY` (`feature = "decompile"`) L1
//! integration tests (`ADR-27`, `#125` — zero `erek-analysis` / `erek-taint` dependency).

use crate::common::IrTestBuilder;
use erek_decompile::{decompile_module_split, normalize_record_path_with_policy};
use erek_ir::frame::FrameAbi;
use erek_ir::module::{FuncRole, FunctionKind};
use erek_ir::verify_module;
use erek_model_rn::{RN_SPLIT_POLICY, recover_metro_modules, rn_emit_options};

#[test]
fn rn_split_policy_splits_recovered_metro_modules_and_rewrites_numeric_requires() {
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

    // Module 42 (no verboseName -> `metro_module_42.js`)
    let (f_mod42, b_mod42, p_mod42) = b.add_func(
        gcid,
        "mod42_factory",
        FunctionKind::Function,
        FuncRole::Normal,
        abi,
        7,
    );
    let tag = b.const_str(b_mod42, "v42");
    b.store_prop(b_mod42, p_mod42[6], "version", tag);
    b.ret(b_mod42, None);

    // Module 1 (`metro://./src/utils/index.ts`, depMap = [42])
    let (f_mod1, b_mod1, p_mod1) = b.add_func(
        gcid,
        "utils_factory",
        FunctionKind::Function,
        FuncRole::Normal,
        abi,
        7,
    );
    let d1_0 = b.load_idx(b_mod1, p_mod1[7], 0);
    let u1 = b.const_undef(b_mod1);
    let m42 = b.call(b_mod1, p_mod1[2], Some(u1), vec![d1_0]);
    b.store_prop(b_mod1, p_mod1[6], "leaf", m42);
    b.ret(b_mod1, None);

    // Module 0 (`metro://src/screens/Home.ios.tsx`, depMap = [1])
    let (f_mod0, b_mod0, p_mod0) = b.add_func(
        gcid,
        "home_factory",
        FunctionKind::Function,
        FuncRole::Normal,
        abi,
        7,
    );
    let d0_0 = b.load_idx(b_mod0, p_mod0[7], 0);
    let u0 = b.const_undef(b_mod0);
    let _ = b.call(b_mod0, p_mod0[2], Some(u0), vec![d0_0]);
    b.ret(b_mod0, None);

    {
        let d_fn = b.get_global(b_global, "__d");
        let undef = b.const_undef(b_global);

        let c0 = b.define_func(b_global, f_mod0, 7);
        let id0 = b.const_i32(b_global, 0);
        let dm0 = b.const_u32_array(b_global, &[1]);
        let vn0 = b.const_str(b_global, "metro://src/screens/Home.ios.tsx");
        let _ = b.call(b_global, d_fn, Some(undef), vec![c0, id0, dm0, vn0]);

        let c1 = b.define_func(b_global, f_mod1, 7);
        let id1 = b.const_i32(b_global, 1);
        let dm1 = b.const_u32_array(b_global, &[42]);
        let vn1 = b.const_str(b_global, "metro://./src/utils/index.ts");
        let _ = b.call(b_global, d_fn, Some(undef), vec![c1, id1, dm1, vn1]);

        let c42 = b.define_func(b_global, f_mod42, 7);
        let id42 = b.const_i32(b_global, 42);
        let dm42 = b.const_u32_array(b_global, &[]);
        let _ = b.call(b_global, d_fn, Some(undef), vec![c42, id42, dm42]);

        let r_fn = b.get_global(b_global, "__r");
        let z = b.const_i32(b_global, 0);
        let _ = b.call(b_global, r_fn, Some(undef), vec![z]);
        b.ret(b_global, None);
    }

    // Synthetic external TurboModule record must be filtered out by `RN_SPLIT_POLICY`.
    let ext_cid = b.add_esm_class("native://TurboModule/Clipboard");
    let (_f_ext, b_ext, _) = b.add_func(
        ext_cid,
        "stub",
        FunctionKind::Function,
        FuncRole::Normal,
        abi,
        0,
    );
    b.ret(b_ext, None);

    // Bundled ESM screen importing directory specifier `"metro://src/utils"` -> `"../utils/index"`.
    let page_cid = b.add_esm_class("metro://src/screens/Page.ts");
    let (f_page, b_page, _) = b.add_func(
        page_cid,
        "func_main_0",
        FunctionKind::Function,
        FuncRole::ModuleInit,
        abi,
        0,
    );
    b.attach_esm_record(
        page_cid,
        "metro://src/screens/Page.ts",
        f_page,
        &[("utils", "default", "metro://src/utils")],
        &[],
    );
    let _ = b.load_external_var(b_page, 0);
    b.ret(b_page, None);

    let stats = recover_metro_modules(&mut b.module);
    assert_eq!(stats.modules_recovered, 3);
    assert!(verify_module(&b.module).is_ok());

    assert_eq!(
        normalize_record_path_with_policy(
            "Lnative://TurboModule/Clipboard;",
            false,
            "js",
            &RN_SPLIT_POLICY
        ),
        None
    );
    assert_eq!(
        normalize_record_path_with_policy(
            "Lmetro://./src/utils/index.ts;",
            false,
            "js",
            &RN_SPLIT_POLICY
        )
        .as_deref(),
        Some("src/utils/index.js")
    );

    let split = decompile_module_split(&b.module, &rn_emit_options());
    let paths: Vec<&str> = split.files.iter().map(|f| f.rel_path.as_str()).collect();
    assert!(paths.contains(&"src/screens/Home.ios.js"), "got: {paths:?}");
    assert!(paths.contains(&"src/screens/Page.js"), "got: {paths:?}");
    assert!(paths.contains(&"src/utils/index.js"), "got: {paths:?}");
    assert!(paths.contains(&"metro_module_42.js"), "got: {paths:?}");
    assert!(
        !paths.iter().any(|p| p.contains("TurboModule")),
        "external native:// record must be excluded: {paths:?}"
    );

    let page_file = split
        .files
        .iter()
        .find(|f| f.rel_path == "src/screens/Page.js")
        .expect("Page.js");
    assert!(
        page_file.text.contains("../utils/index"),
        "expected metro://src/utils directory import rewrite in Page.js:\n{}",
        page_file.text
    );

    let home_file = split
        .files
        .iter()
        .find(|f| f.rel_path == "src/screens/Home.ios.js")
        .expect("Home.ios.js");
    assert!(
        home_file.text.contains("../utils/index.js"),
        "expected relative require rewrite in Home.ios.js:\n{}",
        home_file.text
    );

    let utils_file = split
        .files
        .iter()
        .find(|f| f.rel_path == "src/utils/index.js")
        .expect("src/utils/index.js");
    assert!(
        utils_file.text.contains("../../metro_module_42.js"),
        "expected relative require rewrite to metro_module_42.js:\n{}",
        utils_file.text
    );
}

#[test]
fn rn_split_policy_resolves_bare_and_nested_node_modules_subpaths() {
    let mut b = IrTestBuilder::new();
    let abi = FrameAbi::HERMES_DEFAULT;

    // 1. Bundled `node_modules/lodash/debounce.js`
    let lodash_cid = b.add_esm_class("node_modules/lodash/debounce.js");
    let (_f_lodash, b_lodash, _) = b.add_func(
        lodash_cid,
        "func_main_0",
        FunctionKind::Function,
        FuncRole::ModuleInit,
        abi,
        0,
    );
    let one = b.const_i32(b_lodash, 1);
    b.ret(b_lodash, Some(one));

    // 2. Nested `node_modules/foo/node_modules/bar/index.js`
    let bar_cid = b.add_esm_class("node_modules/foo/node_modules/bar/index.js");
    let (_f_bar, b_bar, _) = b.add_func(
        bar_cid,
        "func_main_0",
        FunctionKind::Function,
        FuncRole::ModuleInit,
        abi,
        0,
    );
    let two = b.const_i32(b_bar, 2);
    b.ret(b_bar, Some(two));

    // 3. App module `src/App.ts` requiring `"lodash/debounce"` and `"bar"` via `Op::RequireModule`
    let app_cid = b.add_esm_class("src/App.ts");
    let (_f_app, b_app, _) = b.add_func(
        app_cid,
        "func_main_0",
        FunctionKind::Function,
        FuncRole::ModuleInit,
        abi,
        0,
    );
    let s_debounce = b.const_str(b_app, "lodash/debounce");
    let _ = b.emit_val(
        b_app,
        erek_ir::op::Op::RequireModule {
            specifier: s_debounce,
        },
    );
    let s_bar = b.const_str(b_app, "bar");
    let _ = b.emit_val(b_app, erek_ir::op::Op::RequireModule { specifier: s_bar });
    b.ret(b_app, None);

    assert!(verify_module(&b.module).is_ok());

    let split = decompile_module_split(&b.module, &rn_emit_options());
    let app_file = split
        .files
        .iter()
        .find(|f| f.rel_path == "src/App.js")
        .expect("src/App.js");
    assert!(
        app_file.text.contains("../node_modules/lodash/debounce"),
        "expected bare `lodash/debounce` require to rewrite to bundled node_modules path:\n{}",
        app_file.text
    );
    assert!(
        app_file
            .text
            .contains("../node_modules/foo/node_modules/bar/index"),
        "expected bare `bar` require to rewrite to nested node_modules path:\n{}",
        app_file.text
    );
}
