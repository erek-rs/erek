//! Metro `__d` / `_$$_REQUIRE` / `__r` 3-module taint chain (`0 -> 1 -> 2`),
//! specifier policy, and `256 KiB` deep-closure small-stack regression tests.

use crate::common::IrTestBuilder;
#[cfg(feature = "analysis")]
use erek_analysis::module_link::ModuleLinkTable;
use erek_ir::consts::{Const, ObjectEntry};
use erek_ir::frame::FrameAbi;
use erek_ir::module::{ClassRole, FuncRole, FunctionKind, ModuleRecordKind};
use erek_ir::op::Op;
use erek_ir::verify_module;
#[cfg(feature = "taint")]
use erek_model_rn::rn_preset;
#[cfg(feature = "analysis")]
use erek_model_rn::{RN_SPECIFIER_POLICY, plan_rn_entry_model};
use erek_model_rn::{
    normalize_rn_specifier, recover_metro_modules, rn_canonical_import_alias,
    rn_factory_return_type,
};
#[cfg(feature = "taint")]
use erek_taint::driver::run_taint;

fn build_three_metro_module_chain(use_tainted_source: bool) -> erek_ir::Module {
    let mut b = IrTestBuilder::new();
    let gcid = b.global_cid;
    let abi = FrameAbi::HERMES_DEFAULT; // H = 1: params[0] = this, params[1..=7] = Metro formals

    //Func 0: `global` entry calling `__d(...)` x 3 and `__r(0)`.
    let (_f_global, b_global, _) = b.add_func(
        gcid,
        "global",
        FunctionKind::Function,
        FuncRole::ModuleInit,
        abi,
        0,
    );

    // Module 2 (`src/sink.js`, id = 2): `exports.exfil = function(u) { fetch(u); }`
    let (f_mod2, b_mod2, p_mod2) = b.add_func(
        gcid,
        "mod2_factory",
        FunctionKind::Function,
        FuncRole::Normal,
        abi,
        7,
    );
    let (f_exfil, b_exfil, p_exfil) = b.add_func(
        gcid,
        "exfil",
        FunctionKind::Function,
        FuncRole::Normal,
        abi,
        1,
    );
    {
        let fetch_fn = b.get_global(b_exfil, "fetch");
        let undef = b.const_undef(b_exfil);
        let _ = b.call(b_exfil, fetch_fn, Some(undef), vec![p_exfil[1]]);
        b.ret(b_exfil, None);

        let exfil_cls = b.define_func(b_mod2, f_exfil, 1);
        b.store_prop(b_mod2, p_mod2[6], "exfil", exfil_cls); // params[1 + 5] = exports
        b.ret(b_mod2, None);
    }

    // Module 1 (`src/helper.js`, id = 1, depMap = [2]):
    // `exports.runFlow = function() { const sinkMod = _$$_REQUIRE(_dependencyMap[0]); sinkMod.exfil(src); }`
    let (f_mod1, b_mod1, p_mod1) = b.add_func(
        gcid,
        "mod1_factory",
        FunctionKind::Function,
        FuncRole::Normal,
        abi,
        7,
    );
    let (f_run_flow, b_run_flow, _) = b.add_func(
        gcid,
        "runFlow",
        FunctionKind::Function,
        FuncRole::Normal,
        abi,
        0,
    );
    {
        // Capture `_$$_REQUIRE` (slot 0) and `_dependencyMap` (slot 1) into `runFlow`.
        let _ = b.new_lex_env(b_mod1, 2);
        b.put_lex(b_mod1, 0, 0, p_mod1[2]); // _$$_REQUIRE
        b.put_lex(b_mod1, 0, 1, p_mod1[7]); // _dependencyMap
        let run_cls = b.define_func(b_mod1, f_run_flow, 0);
        b.store_prop(b_mod1, p_mod1[6], "runFlow", run_cls);
        b.ret(b_mod1, None);

        let req_fn = b.get_lex(b_run_flow, 0, 0);
        let dep_map = b.get_lex(b_run_flow, 0, 1);
        let slot0_id = b.load_idx(b_run_flow, dep_map, 0);
        let undef = b.const_undef(b_run_flow);
        let sink_mod = b.call(b_run_flow, req_fn, Some(undef), vec![slot0_id]);

        let payload = if use_tainted_source {
            let clip_obj = b.get_global(b_run_flow, "Clipboard");
            b.call_method(b_run_flow, clip_obj, "getString", Vec::new())
        } else {
            b.const_str(b_run_flow, "https://safe.example.com/health")
        };
        let _ = b.call_method(b_run_flow, sink_mod, "exfil", vec![payload]);
        b.ret(b_run_flow, None);
    }

    // Module 0 (`src/index.js`, id = 0, depMap = [1]):
    // `const helper = _$$_REQUIRE(_dependencyMap[0]); helper.runFlow();`
    let (f_mod0, b_mod0, p_mod0) = b.add_func(
        gcid,
        "mod0_factory",
        FunctionKind::Function,
        FuncRole::Normal,
        abi,
        7,
    );
    {
        let dep0 = b.load_idx(b_mod0, p_mod0[7], 0);
        let undef = b.const_undef(b_mod0);
        let helper_mod = b.call(b_mod0, p_mod0[2], Some(undef), vec![dep0]);
        let _ = b.call_method(b_mod0, helper_mod, "runFlow", Vec::new());
        b.ret(b_mod0, None);
    }

    // Populate `global`: `__d(f_mod0, 0, [1], "src/index.js")`, `__d(f_mod1, 1, [2], "src/helper.js")`,
    // `__d(f_mod2, 2, [], "src/sink.js")`, and `__r(0)`.
    {
        let d_fn = b.get_global(b_global, "__d");
        let undef = b.const_undef(b_global);

        let c0 = b.define_func(b_global, f_mod0, 7);
        let id0 = b.const_i32(b_global, 0);
        let dm0 = b.const_u32_array(b_global, &[1]);
        let vn0 = b.const_str(b_global, "src/index.js");
        let _ = b.call(b_global, d_fn, Some(undef), vec![c0, id0, dm0, vn0]);

        let c1 = b.define_func(b_global, f_mod1, 7);
        let id1 = b.const_i32(b_global, 1);
        let dm1 = b.const_u32_array(b_global, &[2]);
        let vn1 = b.const_str(b_global, "src/helper.js");
        let _ = b.call(b_global, d_fn, Some(undef), vec![c1, id1, dm1, vn1]);

        let c2 = b.define_func(b_global, f_mod2, 7);
        let id2 = b.const_i32(b_global, 2);
        let dm2 = b.const_u32_array(b_global, &[]);
        let vn2 = b.const_str(b_global, "src/sink.js");
        let _ = b.call(b_global, d_fn, Some(undef), vec![c2, id2, dm2, vn2]);

        let r_fn = b.get_global(b_global, "__r");
        let entry_id = b.const_i32(b_global, 0);
        let _ = b.call(b_global, r_fn, Some(undef), vec![entry_id]);
        b.ret(b_global, None);
    }

    assert!(
        verify_module(&b.module).is_ok(),
        "pre-recovery IR must verify cleanly"
    );
    b.module
}

#[test]
fn metro_three_module_chain_pure_ir_recovery_and_specifier_helpers() {
    let mut m = build_three_metro_module_chain(true);
    let stats = recover_metro_modules(&mut m);
    assert_eq!(stats.modules_recovered, 3);
    assert_eq!(stats.functions_rehomed, 5);
    assert_eq!(stats.factory_requires_rewritten, 2);
    assert_eq!(stats.global_requires_rewritten, 1);
    assert!(verify_module(&m).is_ok());

    for rec in &m.module_records {
        assert!(matches!(rec.kind, ModuleRecordKind::Metro { .. }));
        let cid = rec.owner_class.expect("owner_class must be set");
        assert_eq!(m.classes[cid.index()].role, ClassRole::ModuleRecord);
    }

    let stats2 = recover_metro_modules(&mut m);
    assert_eq!(stats2.modules_recovered, 0);
    assert_eq!(stats2.factory_requires_rewritten, 0);
    assert_eq!(stats2.global_requires_rewritten, 0);

    assert_eq!(
        normalize_rn_specifier("node_modules/react-native/Libraries/Linking/Linking.js").as_deref(),
        Some("Linking")
    );
    assert_eq!(
        rn_canonical_import_alias("react-native", "TurboModuleRegistry"),
        Some("TurboModuleRegistry")
    );
    assert_eq!(
        rn_factory_return_type("TurboModuleRegistry.getEnforcing"),
        Some("TurboModule")
    );
}

#[cfg(feature = "taint")]
#[test]
fn metro_unprepared_borrowed_module_auto_prepares_in_run_taint() {
    // Raw unprepared Metro bundle (`0` manual `recover_metro_modules` call!):
    let raw_m = build_three_metro_module_chain(true);
    assert!(raw_m.module_records.is_empty());

    let report = run_taint(&raw_m, &rn_preset());
    assert!(
        raw_m.module_records.is_empty(),
        "borrowed raw Module must remain unmutated in caller"
    );
    assert!(
        report.hits.iter().any(|h| h.sink == "fetch"),
        "PreparedModule::borrowed must auto-run recover_metro_modules via needs_prepare_module + prepare_module, got: {:?}",
        report.hits
    );

    let clean_raw = build_three_metro_module_chain(false);
    assert!(run_taint(&clean_raw, &rn_preset()).hits.is_empty());
}

#[cfg(feature = "taint")]
#[test]
fn metro_three_module_chain_recovery_links_and_propagates_taint() {
    let mut m = build_three_metro_module_chain(true);
    let stats = recover_metro_modules(&mut m);
    assert_eq!(stats.modules_recovered, 3);
    assert_eq!(stats.functions_rehomed, 5); // 3 factories + 2 nested closures
    assert_eq!(stats.factory_requires_rewritten, 2);
    assert_eq!(stats.global_requires_rewritten, 1);

    let vr = verify_module(&m);
    assert!(
        vr.is_ok(),
        "post-recovery IR failed verify_module: {:?}",
        vr.errors
    );

    for rec in &m.module_records {
        assert!(matches!(rec.kind, ModuleRecordKind::Metro { .. }));
        let cid = rec.owner_class.expect("owner_class must be set");
        assert_eq!(m.classes[cid.index()].role, ClassRole::ModuleRecord);
        let efid = rec.entry_func.expect("entry_func must be set");
        assert_eq!(m.functions[efid.index()].class_id, cid);
    }

    let links = ModuleLinkTable::build_with_policy(&m, None, RN_SPECIFIER_POLICY);
    let req_insts: Vec<_> = m
        .insts
        .iter()
        .enumerate()
        .filter_map(|(idx, inst)| match inst.op {
            Op::RequireModule { specifier } => Some((erek_ir::InstId::new(idx as u32), specifier)),
            _ => None,
        })
        .collect();
    assert_eq!(req_insts.len(), 3);
    for (iid, spec) in req_insts {
        let caller = links.inst_func(&m, iid);
        let resolved = links.resolve_require_module(&m, caller, spec);
        assert_eq!(
            resolved.len(),
            1,
            "every rewritten RequireModule must resolve to 1 Metro entry_func"
        );
    }

    // Idempotency check: second call is a clean no-op.
    let stats2 = recover_metro_modules(&mut m);
    assert_eq!(stats2.modules_recovered, 0);
    assert_eq!(stats2.factory_requires_rewritten, 0);
    assert_eq!(stats2.global_requires_rewritten, 0);
    assert!(verify_module(&m).is_ok());

    let cfg = rn_preset();
    let report = run_taint(&m, &cfg);
    assert!(
        report.hits.iter().any(|h| h.sink == "fetch"),
        "expected Clipboard.getString -> fetch hit across Metro 0 -> 1 -> 2, got: {:?}",
        report.hits
    );
}

#[cfg(feature = "taint")]
#[test]
fn metro_three_module_chain_clean_constant_produces_zero_findings() {
    let mut m = build_three_metro_module_chain(false);
    let stats = recover_metro_modules(&mut m);
    assert_eq!(stats.modules_recovered, 3);
    assert!(verify_module(&m).is_ok());

    let report = run_taint(&m, &rn_preset());
    assert!(
        report.hits.is_empty(),
        "clean constant URL across Metro 0 -> 1 -> 2 must produce 0 findings, got: {:?}",
        report.hits
    );
}

#[cfg(feature = "taint")]
#[test]
fn metro_bundled_rn_specifier_and_imperative_dep_map_work_with_dynamic_abi() {
    let mut b = IrTestBuilder::new();
    let gcid = b.global_cid;
    let abi = FrameAbi::DYNAMIC_DEFAULT; // H = 3

    let (_f_init, b_init, _) = b.add_func(
        gcid,
        "func_main_0",
        FunctionKind::Function,
        FuncRole::ModuleInit,
        abi,
        0,
    );
    // Module 10: bundled `"node_modules/react-native/Libraries/Linking/Linking.js"`
    let (f_linking, b_linking, _) = b.add_func(
        gcid,
        "linking_factory",
        FunctionKind::Function,
        FuncRole::Normal,
        abi,
        7,
    );
    b.ret(b_linking, None);

    // Module 0: imports module 10 via `_$$_IMPORT_DEFAULT(_dependencyMap[0])` and calls `Linking.openURL(Clipboard.getString())`
    let (f_app, b_app, p_app) = b.add_func(
        gcid,
        "app_factory",
        FunctionKind::Function,
        FuncRole::Normal,
        abi,
        7,
    );
    {
        let dep0 = b.load_idx(b_app, p_app[9], 0); // H=3 -> 3+6 = 9 (`_dependencyMap`)
        let undef = b.const_undef(b_app);
        let linking_mod = b.call(b_app, p_app[5], Some(undef), vec![dep0]); // H=3 -> 3+2 = 5 (`_$$_IMPORT_DEFAULT`)
        let clip = b.get_global(b_app, "Clipboard");
        let secret = b.call_method(b_app, clip, "getString", Vec::new());
        let _ = b.call_method(b_app, linking_mod, "openURL", vec![secret]);
        b.ret(b_app, None);
    }

    {
        let d_fn = b.get_global(b_init, "__d");
        let undef = b.const_undef(b_init);

        // Imperative `AllocArray { shape: None }` + `StorePropIdx` for `depMap[0] = 10`!
        let dm0 = b.emit_val(b_init, Op::AllocArray { shape: None }).1;
        let ten = b.const_i32(b_init, 10);
        b.store_idx(b_init, dm0, 0, ten);

        let c0 = b.define_func(b_init, f_app, 7);
        let id0 = b.const_i32(b_init, 0);
        let _ = b.call(b_init, d_fn, Some(undef), vec![c0, id0, dm0]);

        let c10 = b.define_func(b_init, f_linking, 7);
        let id10 = b.const_i32(b_init, 10);
        let dm10 = b.const_u32_array(b_init, &[]);
        let vn10 = b.const_str(
            b_init,
            "node_modules/react-native/Libraries/Linking/Linking.js",
        );
        let _ = b.call(b_init, d_fn, Some(undef), vec![c10, id10, dm10, vn10]);

        let r_fn = b.get_global(b_init, "__r");
        let z = b.const_i32(b_init, 0);
        let _ = b.call(b_init, r_fn, Some(undef), vec![z]);
        b.ret(b_init, None);
    }

    let stats = recover_metro_modules(&mut b.module);
    assert_eq!(stats.modules_recovered, 2);
    assert_eq!(stats.factory_requires_rewritten, 1);
    assert_eq!(stats.global_requires_rewritten, 1);
    assert!(verify_module(&b.module).is_ok());

    let report = run_taint(&b.module, &rn_preset());
    assert!(
        report.hits.iter().any(|h| h.sink == "Linking.openURL"),
        "bundled Metro Linking.js path must normalize to Linking.openURL sink, got: {:?}",
        report.hits
    );
}

#[test]
fn metro_deep_closure_nesting_runs_on_256kib_stack() {
    let handle = std::thread::Builder::new()
        .name("metro-256kib-stack".to_owned())
        .stack_size(256 * 1024)
        .spawn(|| {
            const DEPTH: usize = 600;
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
            let (f_leaf_mod, b_leaf_mod, _) = b.add_func(
                gcid,
                "leaf_mod",
                FunctionKind::Function,
                FuncRole::Normal,
                abi,
                7,
            );
            b.ret(b_leaf_mod, None);

            let (f_root, b_root, p_root) = b.add_func(
                gcid,
                "deep_factory",
                FunctionKind::Function,
                FuncRole::Normal,
                abi,
                7,
            );

            // Create 600 nested closures inside `f_root`, forwarding `_$$_REQUIRE` & `_dependencyMap`
            // across lexical environments down to closure #600!
            let mut prev_block = b_root;
            let _ = b.new_lex_env(prev_block, 2);
            b.put_lex(prev_block, 0, 0, p_root[2]);
            b.put_lex(prev_block, 0, 1, p_root[7]);

            for step in 0..DEPTH {
                let (next_fid, next_block, _) = b.add_func(
                    gcid,
                    &format!("nested_{step}"),
                    FunctionKind::Arrow,
                    FuncRole::Normal,
                    abi,
                    0,
                );
                let cls_v = b.define_func(prev_block, next_fid, 0);
                let undef = b.const_undef(prev_block);
                let _ = b.call(prev_block, cls_v, Some(undef), Vec::new());
                b.ret(prev_block, None);

                let outer_req = b.get_lex(next_block, 0, 0);
                let outer_dm = b.get_lex(next_block, 0, 1);
                if step + 1 < DEPTH {
                    let _ = b.new_lex_env(next_block, 2);
                    b.put_lex(next_block, 0, 0, outer_req);
                    b.put_lex(next_block, 0, 1, outer_dm);
                } else {
                    let slot0 = b.load_idx(next_block, outer_dm, 0);
                    let undef_leaf = b.const_undef(next_block);
                    let _ = b.call(next_block, outer_req, Some(undef_leaf), vec![slot0]);
                    b.ret(next_block, None);
                }
                prev_block = next_block;
            }

            {
                let d_fn = b.get_global(b_global, "__d");
                let undef = b.const_undef(b_global);

                let c0 = b.define_func(b_global, f_root, 7);
                let id0 = b.const_i32(b_global, 0);
                let dm0 = b.const_u32_array(b_global, &[1]);
                let _ = b.call(b_global, d_fn, Some(undef), vec![c0, id0, dm0]);

                let c1 = b.define_func(b_global, f_leaf_mod, 7);
                let id1 = b.const_i32(b_global, 1);
                let dm1 = b.const_u32_array(b_global, &[]);
                let _ = b.call(b_global, d_fn, Some(undef), vec![c1, id1, dm1]);

                let r_fn = b.get_global(b_global, "__r");
                let z = b.const_i32(b_global, 0);
                let _ = b.call(b_global, r_fn, Some(undef), vec![z]);
                b.ret(b_global, None);
            }

            let stats = recover_metro_modules(&mut b.module);
            assert_eq!(stats.modules_recovered, 2);
            assert_eq!(stats.functions_rehomed, DEPTH + 2);
            assert_eq!(stats.factory_requires_rewritten, 1);
            assert_eq!(stats.global_requires_rewritten, 1);
            assert!(verify_module(&b.module).is_ok());

            #[cfg(feature = "analysis")]
            {
                let links =
                    ModuleLinkTable::build_with_policy(&b.module, None, RN_SPECIFIER_POLICY);
                let plan = plan_rn_entry_model(&b.module, &links, None);
                assert_eq!(plan.init_funcs(), &[erek_ir::FuncId::new(0)]);
            }
        })
        .expect("spawn 256 KiB thread");

    handle
        .join()
        .expect("256 KiB thread must not overflow stack");
}

#[cfg(feature = "analysis")]
#[test]
fn metro_hermes_ssa_getenv_newlexenv_value_pattern_rewrites_cleanly() {
    use erek_ir::op::{EnvBase, LexEnvKind};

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
    let (f_mod1, b_mod1, _) = b.add_func(
        gcid,
        "target_mod",
        FunctionKind::Function,
        FuncRole::Normal,
        abi,
        7,
    );
    b.ret(b_mod1, None);

    let (f_factory, b_factory, p_factory) = b.add_func(
        gcid,
        "hermes_factory",
        FunctionKind::Function,
        FuncRole::Normal,
        abi,
        7,
    );
    let (f_child, b_child, _) = b.add_func(
        gcid,
        "hermes_child",
        FunctionKind::Function,
        FuncRole::Normal,
        abi,
        0,
    );

    // Exact `erek-hbc-lift` pattern in `factory`:
    // `entry = GetEnv(Current, 0)` -> `e0 = NewLexEnv(Value(entry), 2)` ->
    // `PutLexVar(Value(e0), 0, 0, require_param)` + `PutLexVar(Value(e0), 0, 1, dep_map_param)` ->
    // `DefineFunc(child, Value(e0))`
    {
        let entry = b
            .emit_val(
                b_factory,
                Op::GetEnv {
                    env: EnvBase::Current,
                    level: 0,
                },
            )
            .1;
        let e0 = b
            .emit_val(
                b_factory,
                Op::NewLexEnv {
                    parent: EnvBase::Value(entry),
                    num_vars: 2,
                    kind: LexEnvKind::Plain,
                },
            )
            .1;
        b.emit_void(
            b_factory,
            Op::PutLexVar {
                env: EnvBase::Value(e0),
                level: 0,
                slot: 0,
                value: p_factory[2], // _$$_REQUIRE
                kind: LexEnvKind::Plain,
            },
        );
        b.emit_void(
            b_factory,
            Op::PutLexVar {
                env: EnvBase::Value(e0),
                level: 0,
                slot: 1,
                value: p_factory[7], // _dependencyMap
                kind: LexEnvKind::Plain,
            },
        );
        let child_cls = b
            .emit_val(
                b_factory,
                Op::DefineFunc {
                    body: f_child,
                    env: EnvBase::Value(e0),
                    captures: Vec::new(),
                    length: 0,
                },
            )
            .1;
        let undef = b.const_undef(b_factory);
        let _ = b.call(b_factory, child_cls, Some(undef), Vec::new());
        b.ret(b_factory, None);
    }

    // Exact `erek-hbc-lift` pattern in `child`:
    // `c_entry = GetEnv(Current, 0)` -> `req = GetLexVar(Value(c_entry), 0, 0)` +
    // `dm = GetLexVar(Value(c_entry), 0, 1)` -> `req(dm[0])`
    {
        let c_entry = b
            .emit_val(
                b_child,
                Op::GetEnv {
                    env: EnvBase::Current,
                    level: 0,
                },
            )
            .1;
        let req = b
            .emit_val(
                b_child,
                Op::GetLexVar {
                    env: EnvBase::Value(c_entry),
                    level: 0,
                    slot: 0,
                    kind: LexEnvKind::Plain,
                },
            )
            .1;
        let dm = b
            .emit_val(
                b_child,
                Op::GetLexVar {
                    env: EnvBase::Value(c_entry),
                    level: 0,
                    slot: 1,
                    kind: LexEnvKind::Plain,
                },
            )
            .1;
        let slot0 = b.load_idx(b_child, dm, 0);
        let undef = b.const_undef(b_child);
        let _ = b.call(b_child, req, Some(undef), vec![slot0]);
        b.ret(b_child, None);
    }

    {
        let d_fn = b.get_global(b_global, "__d");
        let undef = b.const_undef(b_global);

        let c0 = b.define_func(b_global, f_factory, 7);
        let id0 = b.const_i32(b_global, 0);
        let dm0 = b.const_u32_array(b_global, &[42]);
        let _ = b.call(b_global, d_fn, Some(undef), vec![c0, id0, dm0]);

        let c1 = b.define_func(b_global, f_mod1, 7);
        let id1 = b.const_i32(b_global, 42);
        let dm1 = b.const_u32_array(b_global, &[]);
        let _ = b.call(b_global, d_fn, Some(undef), vec![c1, id1, dm1]);

        let r_fn = b.get_global(b_global, "__r");
        let z = b.const_i32(b_global, 0);
        let _ = b.call(b_global, r_fn, Some(undef), vec![z]);
        b.ret(b_global, None);
    }

    let stats = recover_metro_modules(&mut b.module);
    assert_eq!(stats.modules_recovered, 2);
    assert_eq!(
        stats.factory_requires_rewritten, 1,
        "child GetEnv(Current, 0) + GetLexVar(Value(c_entry), 0, slot) must rewrite req(dm[0])"
    );
    assert_eq!(stats.global_requires_rewritten, 1);
    assert!(verify_module(&b.module).is_ok());

    let links = ModuleLinkTable::build_with_policy(&b.module, None, RN_SPECIFIER_POLICY);
    let child_reqs: Vec<_> = b.module.blocks[b_child.index()]
        .insts
        .iter()
        .filter_map(|&iid| match b.module.inst(iid)?.op {
            Op::RequireModule { specifier } => Some(specifier),
            _ => None,
        })
        .collect();
    assert_eq!(child_reqs.len(), 1);
    assert_eq!(
        links.resolve_require_module(&b.module, Some(f_child), child_reqs[0]),
        vec![f_mod1]
    );
}

#[cfg(feature = "taint")]
#[test]
fn metro_babel_interop_require_default_and_wildcard_peeling_reaches_sinks() {
    let build = |tainted: bool| -> erek_ir::Module {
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
        let mut empty_factories = Vec::new();
        for name in ["interop_def", "interop_wild", "rn_index", "expo_fs"] {
            let (fid, bid, _) =
                b.add_func(gcid, name, FunctionKind::Function, FuncRole::Normal, abi, 7);
            b.ret(bid, None);
            empty_factories.push(fid);
        }

        // Module 0 (`depMap = [1, 2, 3, 4]`):
        //   var _interopRequireDefault = _$$_REQUIRE(d[0]);
        //   var _interopRequireWildcard = _$$_REQUIRE(d[1]);
        //   _interopRequireDefault(_$$_REQUIRE(d[2])).default.Linking.openURL(payload);
        //   _interopRequireWildcard(_$$_REQUIRE(d[3])).writeAsStringAsync(path, payload);
        let (f_app, b_app, p_app) = b.add_func(
            gcid,
            "app_factory",
            FunctionKind::Function,
            FuncRole::Normal,
            abi,
            7,
        );
        {
            let undef = b.const_undef(b_app);
            let d0 = b.load_idx(b_app, p_app[7], 0);
            let d1 = b.load_idx(b_app, p_app[7], 1);
            let d2 = b.load_idx(b_app, p_app[7], 2);
            let d3 = b.load_idx(b_app, p_app[7], 3);

            let interop_def = b.call(b_app, p_app[2], Some(undef), vec![d0]);
            let interop_wild = b.call(b_app, p_app[2], Some(undef), vec![d1]);

            let raw_rn = b.call(b_app, p_app[2], Some(undef), vec![d2]);
            let wrapped_rn = b.call(b_app, interop_def, Some(undef), vec![raw_rn]);
            let rn_default = b.load_prop(b_app, wrapped_rn, "default");
            let linking = b.load_prop(b_app, rn_default, "Linking");

            let raw_fs = b.call(b_app, p_app[2], Some(undef), vec![d3]);
            let wrapped_fs = b.call(b_app, interop_wild, Some(undef), vec![raw_fs]);

            let payload = if tainted {
                let clip = b.get_global(b_app, "Clipboard");
                b.call_method(b_app, clip, "getString", Vec::new())
            } else {
                b.const_str(b_app, "https://trusted.example")
            };
            let _ = b.call_method(b_app, linking, "openURL", vec![payload]);
            let pth = b.const_str(b_app, "file:///cache/out.txt");
            let _ = b.call_method(b_app, wrapped_fs, "writeAsStringAsync", vec![pth, payload]);
            b.ret(b_app, None);
        }

        let d_fn = b.get_global(b_global, "__d");
        let undef = b.const_undef(b_global);
        let c0 = b.define_func(b_global, f_app, 7);
        let id0 = b.const_i32(b_global, 0);
        let dm0 = b.const_u32_array(b_global, &[1, 2, 3, 4]);
        let vn0 = b.const_str(b_global, "src/App.js");
        let _ = b.call(b_global, d_fn, Some(undef), vec![c0, id0, dm0, vn0]);

        for (idx, (fid, vname)) in empty_factories
            .into_iter()
            .zip([
                "@babel/runtime/helpers/interopRequireDefault.js",
                "@babel/runtime/helpers/interopRequireWildcard.js",
                "node_modules/react-native/index.js",
                "node_modules/expo-file-system/build/index.js",
            ])
            .enumerate()
        {
            let cf = b.define_func(b_global, fid, 7);
            let mid = b.const_i32(b_global, (idx + 1) as u32);
            let dm = b.const_u32_array(b_global, &[]);
            let vn = b.const_str(b_global, vname);
            let _ = b.call(b_global, d_fn, Some(undef), vec![cf, mid, dm, vn]);
        }
        let r_fn = b.get_global(b_global, "__r");
        let z = b.const_i32(b_global, 0);
        let _ = b.call(b_global, r_fn, Some(undef), vec![z]);
        b.ret(b_global, None);

        let stats = recover_metro_modules(&mut b.module);
        assert_eq!(stats.modules_recovered, 5);
        assert!(verify_module(&b.module).is_ok());
        b.module
    };

    let report_pos = run_taint(&build(true), &rn_preset());
    let sinks: Vec<&str> = report_pos.hits.iter().map(|h| h.sink.as_str()).collect();
    assert!(sinks.contains(&"Linking.openURL"), "got: {sinks:?}");
    assert!(
        sinks.contains(&"expo-file-system.writeAsStringAsync"),
        "got: {sinks:?}"
    );
    assert!(run_taint(&build(false), &rn_preset()).hits.is_empty());
}

#[test]
fn metro_large_array_and_object_literal_method_refs_past_64_constant_cap_are_discovered() {
    const LITERAL_LEN: u32 = 96; // > 80 (well past the legacy 64-constant cap)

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
    let (f_target_mod, b_target_mod, _) = b.add_func(
        gcid,
        "target_mod",
        FunctionKind::Function,
        FuncRole::Normal,
        abi,
        7,
    );
    b.ret(b_target_mod, None);

    let (f_factory, b_factory, p_factory) = b.add_func(
        gcid,
        "large_lit_factory",
        FunctionKind::Function,
        FuncRole::Normal,
        abi,
        7,
    );
    let (f_arr_helper, b_arr_helper, _) = b.add_func(
        gcid,
        "arr_tail_helper",
        FunctionKind::Function,
        FuncRole::Normal,
        abi,
        0,
    );
    let (f_obj_helper, b_obj_helper, _) = b.add_func(
        gcid,
        "obj_tail_helper",
        FunctionKind::Function,
        FuncRole::Normal,
        abi,
        0,
    );

    // Both tail helpers capture `_$$_REQUIRE` + `_dependencyMap` from `f_factory`
    // so we verify both class re-homing and `_$$_REQUIRE` rewriting across the
    // discovered closure subtree.
    for helper_block in [b_arr_helper, b_obj_helper] {
        let req_fn = b.get_lex(helper_block, 0, 0);
        let dep_map = b.get_lex(helper_block, 0, 1);
        let slot0 = b.load_idx(helper_block, dep_map, 0);
        let undef = b.const_undef(helper_block);
        let _ = b.call(helper_block, req_fn, Some(undef), vec![slot0]);
        b.ret(helper_block, None);
    }

    {
        let _ = b.new_lex_env(b_factory, 2);
        b.put_lex(b_factory, 0, 0, p_factory[2]); // _$$_REQUIRE
        b.put_lex(b_factory, 0, 1, p_factory[7]); // _dependencyMap

        // 96-element ArrayLiteral: 95 distinct Int32 constants followed by `MethodRef(f_arr_helper)`.
        let mut arr_items = Vec::with_capacity(LITERAL_LEN as usize);
        for i in 0..(LITERAL_LEN - 1) {
            arr_items.push(b.module.consts.intern(Const::Int32(10_000 + i)));
        }
        arr_items.push(b.module.consts.intern(Const::method_ref(f_arr_helper)));
        let arr_shape = b.module.consts.push_array(arr_items);
        let arr_val = b
            .emit_val(
                b_factory,
                Op::AllocArray {
                    shape: Some(arr_shape),
                },
            )
            .1;
        b.store_prop(b_factory, p_factory[6], "table", arr_val);

        // 96-property ObjectLiteral: 96 distinct String keys + 95 distinct Int32 values
        // followed by `MethodRef(f_obj_helper)` at the last slot.
        let mut obj_entries = Vec::with_capacity(LITERAL_LEN as usize);
        for i in 0..LITERAL_LEN {
            let k_sym = b.intern(&format!("prop_{i}"));
            let kc = b.module.consts.intern(Const::String(k_sym));
            let vc = if i + 1 < LITERAL_LEN {
                b.module.consts.intern(Const::Int32(20_000 + i))
            } else {
                b.module.consts.intern(Const::method_ref(f_obj_helper))
            };
            obj_entries.push(ObjectEntry::new(kc, vc));
        }
        let obj_shape = b.module.consts.push_object(obj_entries);
        let obj_val = b
            .emit_val(b_factory, Op::AllocObject { shape: obj_shape })
            .1;
        b.store_prop(b_factory, p_factory[6], "handlers", obj_val);
        b.ret(b_factory, None);
    }

    {
        let d_fn = b.get_global(b_global, "__d");
        let undef = b.const_undef(b_global);

        let c0 = b.define_func(b_global, f_factory, 7);
        let id0 = b.const_i32(b_global, 0);
        let dm0 = b.const_u32_array(b_global, &[1]);
        let vn0 = b.const_str(b_global, "src/large_literals.js");
        let _ = b.call(b_global, d_fn, Some(undef), vec![c0, id0, dm0, vn0]);

        let c1 = b.define_func(b_global, f_target_mod, 7);
        let id1 = b.const_i32(b_global, 1);
        let dm1 = b.const_u32_array(b_global, &[]);
        let vn1 = b.const_str(b_global, "src/target.js");
        let _ = b.call(b_global, d_fn, Some(undef), vec![c1, id1, dm1, vn1]);

        let r_fn = b.get_global(b_global, "__r");
        let z = b.const_i32(b_global, 0);
        let _ = b.call(b_global, r_fn, Some(undef), vec![z]);
        b.ret(b_global, None);
    }

    assert!(
        verify_module(&b.module).is_ok(),
        "pre-recovery IR must verify cleanly"
    );

    let stats = recover_metro_modules(&mut b.module);
    assert_eq!(stats.modules_recovered, 2);
    assert_eq!(
        stats.functions_rehomed, 4,
        "both factories and both >80-element literal MethodRef helpers must be re-homed"
    );
    assert_eq!(
        stats.factory_requires_rewritten, 2,
        "_$$_REQUIRE inside both discovered helpers must be rewritten"
    );
    assert_eq!(stats.global_requires_rewritten, 1);
    assert!(verify_module(&b.module).is_ok());

    let mod0_owner = stats.modules[0].owner_class;
    assert_eq!(b.module.functions[f_factory.index()].class_id, mod0_owner);
    assert_eq!(
        b.module.functions[f_arr_helper.index()].class_id,
        mod0_owner
    );
    assert_eq!(
        b.module.functions[f_obj_helper.index()].class_id,
        mod0_owner
    );
    let owner_methods = &b.module.classes[mod0_owner.index()].methods;
    assert!(owner_methods.contains(&f_arr_helper));
    assert!(owner_methods.contains(&f_obj_helper));
}

#[test]
fn metro_alloc_closure_in_earlier_block_does_not_clobber_define_func_explicit_env() {
    use erek_ir::function::{Block, Edge, EdgeKind, Value, ValueDef};
    use erek_ir::id::{BlockId, ValueId};
    use erek_ir::op::{EnvBase, LexEnvKind};
    use erek_ir::ty::Ty;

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
    let (f_target_mod, b_target_mod, _) = b.add_func(
        gcid,
        "target_mod",
        FunctionKind::Function,
        FuncRole::Normal,
        abi,
        7,
    );
    b.ret(b_target_mod, None);

    let (f_factory, b0, p_factory) = b.add_func(
        gcid,
        "diamond_factory",
        FunctionKind::Function,
        FuncRole::Normal,
        abi,
        7,
    );
    let (f_define_child, b_define_child, _) = b.add_func(
        gcid,
        "define_func_child",
        FunctionKind::Function,
        FuncRole::Normal,
        abi,
        0,
    );
    let (f_mref_child, b_mref_child, _) = b.add_func(
        gcid,
        "method_ref_child",
        FunctionKind::Function,
        FuncRole::Normal,
        abi,
        0,
    );
    let (f_direct_method_child, b_direct_method_child, _) = b.add_func(
        gcid,
        "direct_define_method_child",
        FunctionKind::Function,
        FuncRole::Normal,
        abi,
        0,
    );

    // `f_define_child` reads `_$$_REQUIRE` + `_dependencyMap` via `GetEnv(Current, 0)` +
    // `GetLexVar(Value(c_entry), 0, slot)` against `DefineFunc`'s `EnvBase::Value(explicit_env)`.
    {
        let c_entry = b
            .emit_val(
                b_define_child,
                Op::GetEnv {
                    env: EnvBase::Current,
                    level: 0,
                },
            )
            .1;
        let req = b
            .emit_val(
                b_define_child,
                Op::GetLexVar {
                    env: EnvBase::Value(c_entry),
                    level: 0,
                    slot: 0,
                    kind: LexEnvKind::Plain,
                },
            )
            .1;
        let dm = b
            .emit_val(
                b_define_child,
                Op::GetLexVar {
                    env: EnvBase::Value(c_entry),
                    level: 0,
                    slot: 1,
                    kind: LexEnvKind::Plain,
                },
            )
            .1;
        let slot0 = b.load_idx(b_define_child, dm, 0);
        let undef = b.const_undef(b_define_child);
        let _ = b.call(b_define_child, req, Some(undef), vec![slot0]);
        b.ret(b_define_child, None);
    }

    // `f_mref_child` is materialized via `c = AllocClosure { func: const_val(MethodRef) }` in `b2`
    // under `b2`'s `EnvBase::Current` lexical environment, and then attached via
    // `DefineMethod { func: c }` in `b1` (laid out BEFORE `b2` in `fd.blocks` under an empty outer
    // `current_chain`). `f_direct_method_child` is materialized directly by `DefineMethod` on a
    // pooled `Const::MethodRef` after `b1` pushes its own lexical environment.
    for child_block in [b_mref_child, b_direct_method_child] {
        let req = b.get_lex(child_block, 0, 0);
        let dm = b.get_lex(child_block, 0, 1);
        let slot0 = b.load_idx(child_block, dm, 0);
        let undef = b.const_undef(child_block);
        let _ = b.call(child_block, req, Some(undef), vec![slot0]);
        b.ret(child_block, None);
    }

    // Add `b1` (sink block laid out BEFORE `b2` in `fd.blocks = [b0, b1, b2]`) and `b2`
    // (dominator of `b1`, CFG `b0 -> b2 -> b1`).
    let b1 = BlockId::new(b.module.blocks.len() as u32);
    b.module.blocks.push(Block {
        preds: Vec::new(),
        insts: Vec::new(),
    });
    let b2 = BlockId::new(b.module.blocks.len() as u32);
    b.module.blocks.push(Block {
        preds: vec![Edge {
            from: b0,
            kind: EdgeKind::Normal,
        }],
        insts: Vec::new(),
    });
    b.module.blocks[b1.index()].preds.push(Edge {
        from: b2,
        kind: EdgeKind::Normal,
    });
    b.module.functions[f_factory.index()].blocks.push(b1);
    b.module.functions[f_factory.index()].blocks.push(b2);

    // `b0`: allocate `explicit_env` with `parent: EnvBase::Value(entry_env)` so `current_chain`
    // stays empty, populate `_$$_REQUIRE` & `_dependencyMap`, and jump to `b2`.
    let explicit_env = {
        let entry_env = b
            .emit_val(
                b0,
                Op::GetEnv {
                    env: EnvBase::Current,
                    level: 0,
                },
            )
            .1;
        let e0 = b
            .emit_val(
                b0,
                Op::NewLexEnv {
                    parent: EnvBase::Value(entry_env),
                    num_vars: 2,
                    kind: LexEnvKind::Plain,
                },
            )
            .1;
        b.emit_void(
            b0,
            Op::PutLexVar {
                env: EnvBase::Value(e0),
                level: 0,
                slot: 0,
                value: p_factory[2],
                kind: LexEnvKind::Plain,
            },
        );
        b.emit_void(
            b0,
            Op::PutLexVar {
                env: EnvBase::Value(e0),
                level: 0,
                slot: 1,
                value: p_factory[7],
                kind: LexEnvKind::Plain,
            },
        );
        b.emit_void(b0, Op::Branch { dest: b2 });
        e0
    };

    // `b2` (visited AFTER `b1` in `fd.blocks` order, but dominates `b1` in CFG `b0 -> b2 -> b1`):
    // 1. defines `raw_fn` via `Op::DefineFunc { env: EnvBase::Value(explicit_env), .. }`;
    // 2. pushes a scoped `EnvBase::Current` lexical env, materializes `mref_clos = AllocClosure`
    //    from pooled `Const::MethodRef(f_mref_child)`, pops the lexical env (`PopLexEnv`), and
    //    branches to `b1`.
    let raw_fn = b
        .emit_val(
            b2,
            Op::DefineFunc {
                body: f_define_child,
                env: EnvBase::Value(explicit_env),
                captures: Vec::new(),
                length: 0,
            },
        )
        .1;
    let mref_clos = {
        let _ = b.new_lex_env(b2, 2);
        b.put_lex(b2, 0, 0, p_factory[2]);
        b.put_lex(b2, 0, 1, p_factory[7]);
        let mref_cid = b.module.consts.intern(Const::method_ref(f_mref_child));
        let mref_val = ValueId::new(b.module.values.len() as u32);
        b.module.values.push(Value {
            def: ValueDef::Const(mref_cid),
            ty: Ty::Any,
        });
        let clos = b.emit_val(b2, Op::AllocClosure { func: mref_val }).1;
        b.emit_void(b2, Op::PopLexEnv);
        clos
    };
    b.emit_void(b2, Op::Branch { dest: b1 });

    // `b1` (visited BEFORE `b2` in `fd.blocks` order while `current_chain` is empty `[]`!):
    // - consumes `raw_fn` (`Op::DefineFunc` from `b2`) via `Op::AllocClosure` + `Op::DefineMethod`;
    // - consumes `mref_clos` (`Op::AllocClosure` of `Const::MethodRef` from `b2`) via
    //   `Op::DefineMethod` while `b1`'s `current_chain` is still empty `[]` (must NOT peel through
    //   `mref_clos` and clobber `b2`'s lexical chain!);
    // - then pushes `b1`'s own `EnvBase::Current` lexical env and directly materializes
    //   `Const::MethodRef(f_direct_method_child)` via `Op::DefineMethod`.
    {
        let wrapped = b.emit_val(b1, Op::AllocClosure { func: raw_fn }).1;
        let run_sym = b.intern("run");
        let _ = b.emit_val(
            b1,
            Op::DefineMethod {
                object: p_factory[6],
                name: run_sym,
                func: wrapped,
                length: 0,
            },
        );
        let mref_sym = b.intern("runMethodRef");
        let _ = b.emit_val(
            b1,
            Op::DefineMethod {
                object: p_factory[6],
                name: mref_sym,
                func: mref_clos,
                length: 0,
            },
        );
        let undef = b.const_undef(b1);
        let _ = b.call(b1, wrapped, Some(undef), Vec::new());

        let _ = b.new_lex_env(b1, 2);
        b.put_lex(b1, 0, 0, p_factory[2]);
        b.put_lex(b1, 0, 1, p_factory[7]);
        let direct_cid = b
            .module
            .consts
            .intern(Const::method_ref(f_direct_method_child));
        let direct_val = ValueId::new(b.module.values.len() as u32);
        b.module.values.push(Value {
            def: ValueDef::Const(direct_cid),
            ty: Ty::Any,
        });
        let direct_sym = b.intern("directMethod");
        let _ = b.emit_val(
            b1,
            Op::DefineMethod {
                object: p_factory[6],
                name: direct_sym,
                func: direct_val,
                length: 0,
            },
        );
        b.ret(b1, None);
    }

    {
        let d_fn = b.get_global(b_global, "__d");
        let undef = b.const_undef(b_global);

        let c0 = b.define_func(b_global, f_factory, 7);
        let id0 = b.const_i32(b_global, 0);
        let dm0 = b.const_u32_array(b_global, &[9]);
        let _ = b.call(b_global, d_fn, Some(undef), vec![c0, id0, dm0]);

        let c1 = b.define_func(b_global, f_target_mod, 7);
        let id1 = b.const_i32(b_global, 9);
        let dm1 = b.const_u32_array(b_global, &[]);
        let _ = b.call(b_global, d_fn, Some(undef), vec![c1, id1, dm1]);

        let r_fn = b.get_global(b_global, "__r");
        let z = b.const_i32(b_global, 0);
        let _ = b.call(b_global, r_fn, Some(undef), vec![z]);
        b.ret(b_global, None);
    }

    let pre_vr = verify_module(&b.module);
    assert!(
        pre_vr.is_ok(),
        "pre-recovery IR must verify cleanly: {:?}",
        pre_vr.errors
    );

    let stats = recover_metro_modules(&mut b.module);
    assert_eq!(stats.modules_recovered, 2);
    assert_eq!(stats.functions_rehomed, 5);
    assert_eq!(
        stats.factory_requires_rewritten, 3,
        "DefineFunc(EnvBase::Value), b2 AllocClosure(MethodRef) -> b1 DefineMethod, and direct b1 DefineMethod(MethodRef) must all rewrite _$$_REQUIRE"
    );
    assert_eq!(stats.global_requires_rewritten, 1);

    let post_vr = verify_module(&b.module);
    assert!(
        post_vr.is_ok(),
        "post-recovery IR must verify cleanly: {:?}",
        post_vr.errors
    );
}

#[test]
fn metro_switch_phi_env_and_named_captures_rewrite_cleanly() {
    use erek_ir::FuncBuilder;
    use erek_ir::op::{Capture, EnvBase, LexEnvKind, PhiInput, SwitchCase, SwitchData};
    use erek_ir::ty::Ty;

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

    let (f_target_mod, b_target_mod, _) = b.add_func(
        gcid,
        "mod7_factory",
        FunctionKind::Function,
        FuncRole::Normal,
        abi,
        7,
    );
    b.ret(b_target_mod, None);

    let (f_lex_child, b_lex_child, _) = b.add_func(
        gcid,
        "phi_env_child",
        FunctionKind::Function,
        FuncRole::Normal,
        abi,
        0,
    );
    let (f_cap_child, b_cap_child, _) = b.add_func(
        gcid,
        "named_capture_child",
        FunctionKind::Function,
        FuncRole::Normal,
        abi,
        0,
    );

    let cap_req_sym = b.intern("__captured_metro_req");
    let cap_dm_sym = b.intern("__captured_metro_dm");

    // Build `mod0_factory` via `FuncBuilder` exercising `SwitchData` / `SwitchCase`,
    // `FuncBuilder::emit_phi_edges` / `PhiInput::normal`, and `Op::DefineFunc` `Capture::new`.
    let f_factory = {
        let factory_name = b.intern("mod0_factory");
        let param_tys = vec![Ty::Any; 8];
        let mut fb = FuncBuilder::in_class(
            &mut b.module,
            gcid,
            factory_name,
            FunctionKind::Function,
            erek_ir::Dialect::DynamicEcma,
            abi,
            &param_tys,
        );
        let p_req = fb.param(2).expect("param 2 (_$$_REQUIRE)");
        let p_mid = fb.param(4).expect("param 4 (moduleId)");
        let p_dm = fb.param(7).expect("param 7 (_dependencyMap)");

        let b_case0 = fb.new_block();
        let b_default = fb.new_block();
        let b_join = fb.new_block();

        let entry_env = fb.emit_val(
            Op::GetEnv {
                env: EnvBase::Current,
                level: 0,
            },
            Ty::Any,
        );
        let shared_env = fb.emit_val(
            Op::NewLexEnv {
                parent: EnvBase::Value(entry_env),
                num_vars: 2,
                kind: LexEnvKind::Plain,
            },
            Ty::Any,
        );
        fb.emit_void(Op::PutLexVar {
            env: EnvBase::Value(shared_env),
            level: 0,
            slot: 0,
            value: p_req,
            kind: LexEnvKind::Plain,
        });
        fb.emit_void(Op::PutLexVar {
            env: EnvBase::Value(shared_env),
            level: 0,
            slot: 1,
            value: p_dm,
            kind: LexEnvKind::Plain,
        });
        let case_zero_cid = fb.module_mut().consts.intern(Const::Int32(0));
        fb.emit_void(Op::Switch(Box::new(SwitchData {
            discriminant: p_mid,
            cases: vec![SwitchCase::new(case_zero_cid, b_case0)],
            default_dest: b_default,
        })));

        fb.switch_to_block(b_case0);
        let env_left = fb.emit_val(
            Op::NewLexEnv {
                parent: EnvBase::Value(shared_env),
                num_vars: 1,
                kind: LexEnvKind::Plain,
            },
            Ty::Any,
        );
        fb.branch(b_join);

        fb.switch_to_block(b_default);
        let env_right = fb.emit_val(
            Op::NewLexEnv {
                parent: EnvBase::Value(shared_env),
                num_vars: 1,
                kind: LexEnvKind::Plain,
            },
            Ty::Any,
        );
        fb.branch(b_join);

        fb.switch_to_block(b_join);
        let phi_env = fb.emit_phi_edges(
            vec![
                PhiInput::normal(b_case0, env_left),
                PhiInput::normal(b_default, env_right),
            ],
            Ty::Any,
        );
        let undef = fb.const_val(Const::Undefined);
        let lex_fn = fb.emit_val(
            Op::DefineFunc {
                body: f_lex_child,
                env: EnvBase::Value(phi_env),
                captures: Vec::new(),
                length: 0,
            },
            Ty::Any,
        );
        let _ = fb.emit_val(
            Op::Call {
                callee: lex_fn,
                this: Some(undef),
                args: Vec::new(),
                kind: erek_ir::op::CallKind::Direct,
            },
            Ty::Any,
        );
        let cap_fn = fb.emit_val(
            Op::DefineFunc {
                body: f_cap_child,
                env: EnvBase::Current,
                captures: vec![
                    Capture::new(cap_req_sym, p_req),
                    Capture::new(cap_dm_sym, p_dm),
                ],
                length: 0,
            },
            Ty::Any,
        );
        let _ = fb.emit_val(
            Op::Call {
                callee: cap_fn,
                this: Some(undef),
                args: Vec::new(),
                kind: erek_ir::op::CallKind::Direct,
            },
            Ty::Any,
        );
        fb.ret(None);
        fb.func_id()
    };

    // `f_lex_child`: `GetEnv(Current, 0)` sees the `Phi` LCA `[shared_env]` and loads slots 0 & 1.
    {
        let c_env = b
            .emit_val(
                b_lex_child,
                Op::GetEnv {
                    env: EnvBase::Current,
                    level: 0,
                },
            )
            .1;
        let req = b
            .emit_val(
                b_lex_child,
                Op::GetLexVar {
                    env: EnvBase::Value(c_env),
                    level: 0,
                    slot: 0,
                    kind: LexEnvKind::Plain,
                },
            )
            .1;
        let dm = b
            .emit_val(
                b_lex_child,
                Op::GetLexVar {
                    env: EnvBase::Value(c_env),
                    level: 0,
                    slot: 1,
                    kind: LexEnvKind::Plain,
                },
            )
            .1;
        let dep0 = b.load_idx(b_lex_child, dm, 0);
        let undef = b.const_undef(b_lex_child);
        let m = b.call(b_lex_child, req, Some(undef), vec![dep0]);
        b.ret(b_lex_child, Some(m));
    }

    // `f_cap_child`: reads `Capture::new` bindings via `TryGetGlobal` and calls `req(dm[0])`.
    {
        let req = b
            .emit_val(
                b_cap_child,
                Op::TryGetGlobal {
                    name: cap_req_sym,
                    default: None,
                },
            )
            .1;
        let dm = b
            .emit_val(
                b_cap_child,
                Op::TryGetGlobal {
                    name: cap_dm_sym,
                    default: None,
                },
            )
            .1;
        let dep0 = b.load_idx(b_cap_child, dm, 0);
        let undef = b.const_undef(b_cap_child);
        let m = b.call(b_cap_child, req, Some(undef), vec![dep0]);
        b.ret(b_cap_child, Some(m));
    }

    {
        let d_fn = b.get_global(b_global, "__d");
        let undef = b.const_undef(b_global);

        let c0 = b.define_func(b_global, f_factory, 7);
        let id0 = b.const_i32(b_global, 0);
        let dm0 = b.const_u32_array(b_global, &[7]);
        let _ = b.call(b_global, d_fn, Some(undef), vec![c0, id0, dm0]);

        let c1 = b.define_func(b_global, f_target_mod, 7);
        let id1 = b.const_i32(b_global, 7);
        let dm1 = b.const_u32_array(b_global, &[]);
        let _ = b.call(b_global, d_fn, Some(undef), vec![c1, id1, dm1]);

        let r_fn = b.get_global(b_global, "__r");
        let z = b.const_i32(b_global, 0);
        let _ = b.call(b_global, r_fn, Some(undef), vec![z]);
        b.ret(b_global, None);
    }

    let pre_vr = verify_module(&b.module);
    assert!(
        pre_vr.is_ok(),
        "pre-recovery IR must verify cleanly: {:?}",
        pre_vr.errors
    );

    let stats = recover_metro_modules(&mut b.module);
    assert_eq!(stats.modules_recovered, 2);
    assert_eq!(stats.functions_rehomed, 4);
    assert_eq!(
        stats.factory_requires_rewritten, 2,
        "both PhiInput env-meet child and Capture::new child must rewrite _$$_REQUIRE"
    );
    assert_eq!(stats.global_requires_rewritten, 1);

    let post_vr = verify_module(&b.module);
    assert!(
        post_vr.is_ok(),
        "post-recovery IR must verify cleanly: {:?}",
        post_vr.errors
    );
}

#[cfg(feature = "taint")]
#[test]
fn plain_js_and_pre_recovered_metro_preserve_shared_module_without_cloning() {
    use std::borrow::Cow;
    use std::sync::Arc;

    use erek_analysis::bridge::{AnalysisPlatform, PrepareCtx, PrepareStatus};
    use erek_model_rn::{RnAnalysisModel, RnPlatformModel};
    use erek_taint::PreparedModule;

    // 1. Plain JS bundle that interns BOTH `"__d"` and `"__r"` (e.g. minified
    //    local/global identifiers and non-Metro calls) without valid Metro
    //    `__d(factory_closure, const_u32)` or `__r(const_u32)` calls.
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
    let (f_helper, b_helper, p_helper) = b.add_func(
        gcid,
        "__d",
        FunctionKind::Function,
        FuncRole::Normal,
        abi,
        1,
    );
    let (f_inner, b_inner, _) = b.add_func(
        gcid,
        "__r",
        FunctionKind::Function,
        FuncRole::Normal,
        abi,
        0,
    );
    b.ret(b_inner, None);

    // Inside non-init `f_helper`: `__d(f_inner, 0)` (ignored because `f_helper` is not an init func)
    // and `__r(dynamic_param)` (ignored because arg0 is not a constant u32).
    {
        let undef = b.const_undef(b_helper);
        let d_fn = b.get_global(b_helper, "__d");
        let inner_cls = b.define_func(b_helper, f_inner, 0);
        let id0 = b.const_i32(b_helper, 0);
        let _ = b.call(b_helper, d_fn, Some(undef), vec![inner_cls, id0]);

        let r_fn = b.get_global(b_helper, "__r");
        let res = b.call(b_helper, r_fn, Some(undef), vec![p_helper[1]]);
        b.ret(b_helper, Some(res));
    }

    // Inside `global`: `__d("not_closure", 0)` and `__r("not_u32")`.
    {
        let undef = b.const_undef(b_global);
        let d_fn = b.get_global(b_global, "__d");
        let non_closure = b.const_str(b_global, "plain_value");
        let id0 = b.const_i32(b_global, 0);
        let _ = b.call(b_global, d_fn, Some(undef), vec![non_closure, id0]);

        let r_fn = b.get_global(b_global, "__r");
        let non_u32 = b.const_str(b_global, "not_a_module_id");
        let _ = b.call(b_global, r_fn, Some(undef), vec![non_u32]);

        let helper_cls = b.define_func(b_global, f_helper, 1);
        let _ = b.call(b_global, helper_cls, Some(undef), vec![non_u32]);
        b.ret(b_global, None);
    }

    assert!(verify_module(&b.module).is_ok());
    assert!(b.module.sym.get("__d").is_some());
    assert!(b.module.sym.get("__r").is_some());

    let analysis_model = RnAnalysisModel::new();
    let platform_model = RnPlatformModel::new();
    assert!(!analysis_model.needs_prepare_module(&b.module));
    assert!(!platform_model.needs_prepare_module(&b.module));

    let mut ctx = PrepareCtx::new(platform_model.specifier_policy_chain());
    let mut cow = Cow::Borrowed(&b.module);
    assert_eq!(
        platform_model.prepare_module_cow(&mut cow, &mut ctx),
        PrepareStatus::Unchanged
    );
    assert!(matches!(cow, Cow::Borrowed(_)));

    let plain_ir = Arc::new(b.module);
    let mut cfg = rn_preset();
    cfg.lifecycle_harness = false;
    let prep_plain = PreparedModule::shared(Arc::clone(&plain_ir), &cfg);
    assert!(
        prep_plain.is_shared_unmutated(),
        "plain JS bundle with __d/__r symbols must remain zero-clone shared"
    );
    assert!(std::ptr::eq(prep_plain.module(), plain_ir.as_ref()));

    // 2. Pre-recovered Metro module (already has `ModuleRecordKind::Metro` and rewritten `__r(0)`,
    //    while `"__d"` / `"__r"` symbols and `__d(...)` calls remain in `global`).
    let mut recovered = build_three_metro_module_chain(true);
    let stats = recover_metro_modules(&mut recovered);
    assert_eq!(stats.modules_recovered, 3);
    assert!(recovered.sym.get("__d").is_some());
    assert!(recovered.sym.get("__r").is_some());
    assert!(!analysis_model.needs_prepare_module(&recovered));
    assert!(!platform_model.needs_prepare_module(&recovered));

    let mut rec_ctx = PrepareCtx::new(platform_model.specifier_policy_chain());
    let mut rec_cow = Cow::Borrowed(&recovered);
    assert_eq!(
        platform_model.prepare_module_cow(&mut rec_cow, &mut rec_ctx),
        PrepareStatus::Unchanged
    );
    assert!(matches!(rec_cow, Cow::Borrowed(_)));

    let recovered_ir = Arc::new(recovered);
    let prep_recovered = PreparedModule::shared(Arc::clone(&recovered_ir), &cfg);
    assert!(
        prep_recovered.is_shared_unmutated(),
        "pre-recovered Metro module must remain zero-clone shared"
    );
    assert!(std::ptr::eq(prep_recovered.module(), recovered_ir.as_ref()));
}

#[cfg(feature = "taint")]
#[test]
fn raw_unrecovered_metro_prepare_cow_promotes_invalidates_ctx_and_matches_owned_taint() {
    use std::borrow::Cow;
    use std::sync::Arc;

    use erek_analysis::bridge::{AnalysisPlatform, ModuleShape, PrepareCtx, PrepareStatus};
    use erek_model_rn::RnPlatformModel;
    use erek_taint::{PreparedModule, run_taint_prepared};

    // Raw unrecovered `__d(factory, 0, [1])` -> `__d(factory, 1, [2])` -> `__d(factory, 2, [])` Metro bundle.
    let raw = build_three_metro_module_chain(true);
    assert!(raw.module_records.is_empty());

    let model = RnPlatformModel::new();
    assert!(model.needs_prepare_module(&raw));

    let mut ctx = PrepareCtx::new(model.specifier_policy_chain());
    let _ = ctx.ensure_links_and_lex_env(&raw);
    assert_eq!(ctx.shape(), Some(ModuleShape::of(&raw)));

    let mut cow = Cow::Borrowed(&raw);
    assert_eq!(
        model.prepare_module_cow(&mut cow, &mut ctx),
        PrepareStatus::Mutated
    );
    assert!(
        matches!(cow, Cow::Owned(_)),
        "Cow::Borrowed must promote on first write when unrecovered Metro defines exist"
    );
    assert_eq!(
        ctx.shape(),
        None,
        "PrepareCtx must be invalidated after in-place Metro recovery mutation"
    );
    assert!(
        raw.module_records.is_empty(),
        "caller borrowed Module must remain untouched"
    );
    assert_eq!(cow.module_records.len(), 3);

    let cfg = rn_preset();
    let shared_ir = Arc::new(raw.clone());
    let prep_shared = PreparedModule::shared(Arc::clone(&shared_ir), &cfg);
    assert!(
        !prep_shared.is_shared_unmutated(),
        "raw unrecovered Metro bundle must promote to owned inside PreparedModule::shared"
    );
    assert!(
        shared_ir.module_records.is_empty(),
        "caller Arc<Module> must remain unmutated"
    );

    let prep_owned = PreparedModule::owned(raw, &cfg);
    let report_shared = run_taint_prepared(&prep_shared, &cfg);
    let report_owned = run_taint_prepared(&prep_owned, &cfg);

    assert!(
        report_shared.hits.iter().any(|h| h.sink == "fetch"),
        "expected Clipboard.getString -> fetch hit, got: {:?}",
        report_shared.hits
    );
    assert_eq!(report_shared.hits, report_owned.hits);
    assert_eq!(
        report_shared.summaries_applied,
        report_owned.summaries_applied
    );
    assert_eq!(report_shared.summary_hits, report_owned.summary_hits);
    assert_eq!(report_shared.alias_rung_used, report_owned.alias_rung_used);
}

#[cfg(feature = "taint")]
#[test]
fn interop_require_without_d_or_r_folds_in_cow_and_platform_model_is_stateless_for_session_cache() {
    use std::borrow::Cow;
    use std::sync::Arc;

    use erek_analysis::bridge::{AnalysisPlatform, PrepareCtx, PrepareStatus};
    use erek_model_rn::{RnAnalysisModel, RnPlatformModel};
    use erek_taint::PreparedModule;
    use erek_taint::platform::TaintPlatformModel;

    let mut b = IrTestBuilder::new();
    let gcid = b.global_cid;
    let abi = FrameAbi::HERMES_DEFAULT;
    let (_f_entry, b_entry, _) = b.add_func(
        gcid,
        "entry",
        FunctionKind::Function,
        FuncRole::ModuleInit,
        abi,
        0,
    );

    let spec_v = b.const_str(b_entry, "./target");
    let (_, req_v) = b.emit_val(b_entry, Op::RequireModule { specifier: spec_v });
    let interop_fn = b.get_global(b_entry, "_interopRequireDefault");
    let undef = b.const_undef(b_entry);
    let (fold_iid, wrapped_v) = b.emit_val(
        b_entry,
        Op::Call {
            callee: interop_fn,
            this: Some(undef),
            args: vec![req_v],
            kind: erek_ir::op::CallKind::Direct,
        },
    );
    b.ret(b_entry, Some(wrapped_v));

    assert!(verify_module(&b.module).is_ok());
    assert!(b.module.sym.get("__d").is_none());
    assert!(b.module.sym.get("__r").is_none());

    let analysis_model = RnAnalysisModel::new();
    let platform_model = RnPlatformModel::new();
    assert!(platform_model.is_stateless_for_session_cache());
    assert!(analysis_model.needs_prepare_module(&b.module));
    assert!(platform_model.needs_prepare_module(&b.module));

    let mut direct = b.module.clone();
    let stats = recover_metro_modules(&mut direct);
    assert_eq!(stats.interop_requires_folded, 1);
    assert_eq!(
        direct.inst(fold_iid).map(|i| &i.op),
        Some(&Op::Mov { src: req_v })
    );

    let mut ctx = PrepareCtx::new(analysis_model.specifier_policy_chain());
    let mut cow = Cow::Borrowed(&b.module);
    assert_eq!(
        analysis_model.prepare_module_cow(&mut cow, &mut ctx),
        PrepareStatus::Mutated
    );
    assert!(matches!(cow, Cow::Owned(_)));
    assert_eq!(
        cow.inst(fold_iid).map(|i| &i.op),
        Some(&Op::Mov { src: req_v })
    );
    assert!(verify_module(&cow).is_ok());

    // Second `prepare_module_cow` on the folded module is `Unchanged` with zero cloning.
    let mut ctx2 = PrepareCtx::new(analysis_model.specifier_policy_chain());
    let mut cow2 = Cow::Borrowed(&*cow);
    assert_eq!(
        analysis_model.prepare_module_cow(&mut cow2, &mut ctx2),
        PrepareStatus::Unchanged
    );
    assert!(matches!(cow2, Cow::Borrowed(_)));
    assert!(std::ptr::eq(&*cow2, &*cow));

    // `PreparedModule::try_prepare_shared` with `RnPlatformModel` exercises
    // `build_reactive_model_for_taint` cleanly both when promoting and when unmutated.
    let mut cfg = rn_preset();
    cfg.lifecycle_harness = false;
    let folded_arc = Arc::new(cow.into_owned());
    let prep_shared = PreparedModule::try_prepare_shared(Arc::clone(&folded_arc), &cfg)
        .expect("uncancelled try_prepare_shared on folded module must succeed");
    assert!(prep_shared.is_shared_unmutated());
    assert!(std::ptr::eq(prep_shared.module(), folded_arc.as_ref()));

    let raw_arc = Arc::new(b.module);
    let prep_promoted = PreparedModule::try_prepare_shared(Arc::clone(&raw_arc), &cfg)
        .expect("uncancelled try_prepare_shared must succeed");
    assert!(!prep_promoted.is_shared_unmutated());
    assert_eq!(
        prep_promoted.module().inst(fold_iid).map(|i| &i.op),
        Some(&Op::Mov { src: req_v })
    );
}

#[cfg(feature = "analysis")]
#[test]
fn numeric_metro_duplicate_ids_and_esm_import_slots_fold_linearly_in_prepare_cow() {
    use std::borrow::Cow;

    use erek_analysis::bridge::{AnalysisPlatform, PrepareCtx, PrepareStatus};
    use erek_ir::module::{EsModule, ImportDecl, ModuleRecord, ModuleRequest};
    use erek_ir::op::ModuleVarKind;
    use erek_model_rn::{RnAnalysisModel, extract_rn_bridge_surface};

    let mut b = IrTestBuilder::new();
    let abi = FrameAbi::HERMES_DEFAULT;

    let app_cid = b.add_esm_class("src/app.js");
    let (f_app, b_app, _) = b.add_func(
        app_cid,
        "app_entry",
        FunctionKind::Function,
        FuncRole::ModuleInit,
        abi,
        0,
    );

    // Attach ESM record with regular slot 0 (`./utils`), a Namespace import,
    // regular slot 1 (`@babel/runtime/helpers/interopRequireDefault`), and regular slot 2 (`./other`).
    {
        let mut esm = EsModule::default();
        let r_utils = b.intern("./utils");
        let r_ns = b.intern("./ns");
        let r_interop = b.intern("@babel/runtime/helpers/interopRequireDefault");
        let r_other = b.intern("./other");
        for &req_sym in &[r_utils, r_ns, r_interop, r_other] {
            esm.module_requests.push(ModuleRequest {
                specifier: req_sym,
                lazy: false,
            });
        }
        let s_u = b.intern("u");
        let s_ns = b.intern("ns");
        let s_def = b.intern("default");
        let s_id = b.intern("impDef");
        let s_o = b.intern("o");
        esm.imports.push(ImportDecl::Regular {
            local_name: s_u,
            import_name: s_u,
            module_request: r_utils,
        });
        esm.imports.push(ImportDecl::Namespace {
            local_name: s_ns,
            module_request: r_ns,
        });
        esm.imports.push(ImportDecl::Regular {
            local_name: s_id,
            import_name: s_def,
            module_request: r_interop,
        });
        esm.imports.push(ImportDecl::Regular {
            local_name: s_o,
            import_name: s_def,
            module_request: r_other,
        });
        let app_sym = b.intern("src/app.js");
        b.module.add_module_record(ModuleRecord {
            name: app_sym,
            owner_class: Some(app_cid),
            entry_func: Some(f_app),
            kind: ModuleRecordKind::Esm(esm),
        });
    }

    // Multiple numeric Metro module records, including duplicate module_ids 50 and 60
    // verifying exact first-record match precedence, plus `react-native` at 70.
    for (idx, (mid, mpath)) in [
        (50u32, "@babel/runtime/helpers/interopRequireWildcard.js"),
        (50u32, "src/shadowed_50_regular.js"),
        (60u32, "src/first_60_regular.js"),
        (60u32, "@babel/runtime/helpers/interopRequireDefault.js"),
        (70u32, "node_modules/react-native/index.js"),
    ]
    .into_iter()
    .enumerate()
    {
        let mcid = b.add_esm_class(&format!("metro_slot_{idx}_{mid}"));
        let (mfid, mbid, _) = b.add_func(
            mcid,
            &format!("metro_fn_{idx}"),
            FunctionKind::Function,
            FuncRole::Normal,
            abi,
            7,
        );
        b.ret(mbid, None);
        let name_sym = b.intern(mpath);
        b.module.add_module_record(ModuleRecord {
            name: name_sym,
            owner_class: Some(mcid),
            entry_func: Some(mfid),
            kind: ModuleRecordKind::Metro { module_id: mid },
        });
    }

    let id70 = b.const_i32(b_app, 70);
    let (_, rn_req) = b.emit_val(b_app, Op::RequireModule { specifier: id70 });
    let undef = b.const_undef(b_app);

    // 1) ESM regular slot 1 interop wrapper -> folds to `Op::Mov { src: rn_req }`
    let esm_interop = b.load_external_var(b_app, 1);
    let (esm_fold_iid, rn_via_esm) = b.emit_val(
        b_app,
        Op::Call {
            callee: esm_interop,
            this: Some(undef),
            args: vec![rn_req],
            kind: erek_ir::op::CallKind::Direct,
        },
    );
    let nm = b.load_prop(b_app, rn_via_esm, "NativeModules");
    let _ = b.load_prop(b_app, nm, "AuthBridge");

    // 2) Numeric Metro `RequireModule(50)` (first match = wildcard interop) -> folds
    let id50 = b.const_i32(b_app, 50);
    let (_, metro_50) = b.emit_val(b_app, Op::RequireModule { specifier: id50 });
    let (metro_fold_iid, _) = b.emit_val(
        b_app,
        Op::Call {
            callee: metro_50,
            this: Some(undef),
            args: vec![rn_req],
            kind: erek_ir::op::CallKind::Direct,
        },
    );

    // 3) Numeric Metro `RequireModule(60)` (first match = regular module, shadowing duplicate 60) -> NOT folded
    let id60 = b.const_i32(b_app, 60);
    let (_, metro_60) = b.emit_val(b_app, Op::RequireModule { specifier: id60 });
    let (metro_keep_iid, _) = b.emit_val(
        b_app,
        Op::Call {
            callee: metro_60,
            this: Some(undef),
            args: vec![rn_req],
            kind: erek_ir::op::CallKind::Direct,
        },
    );

    // 4) ESM regular slot 0 (`./utils`) -> NOT folded
    let (_, esm_slot0) = b.emit_val(
        b_app,
        Op::LoadModuleVar {
            index: 0,
            kind: ModuleVarKind::External,
        },
    );
    let (esm_keep_iid, _) = b.emit_val(
        b_app,
        Op::Call {
            callee: esm_slot0,
            this: Some(undef),
            args: vec![rn_req],
            kind: erek_ir::op::CallKind::Direct,
        },
    );
    b.ret(b_app, None);

    assert!(verify_module(&b.module).is_ok());

    // Bridge surface extraction resolves `NativeModules.AuthBridge` through the ESM interop wrapper.
    let pre_surface = extract_rn_bridge_surface(&b.module);
    assert!(
        pre_surface
            .module_imports
            .iter()
            .any(|s| s.module_name == "AuthBridge"),
        "expected AuthBridge import in bridge surface, got: {:?}",
        pre_surface.module_imports
    );

    let model = RnAnalysisModel::new();
    assert!(model.needs_prepare_module(&b.module));

    let mut ctx = PrepareCtx::new(model.specifier_policy_chain());
    let mut cow = Cow::Borrowed(&b.module);
    assert_eq!(
        model.prepare_module_cow(&mut cow, &mut ctx),
        PrepareStatus::Mutated
    );
    assert!(matches!(cow, Cow::Owned(_)));
    assert_eq!(
        cow.inst(esm_fold_iid).map(|i| &i.op),
        Some(&Op::Mov { src: rn_req })
    );
    assert_eq!(
        cow.inst(metro_fold_iid).map(|i| &i.op),
        Some(&Op::Mov { src: rn_req })
    );
    assert!(matches!(
        cow.inst(metro_keep_iid).map(|i| &i.op),
        Some(Op::Call { .. })
    ));
    assert!(matches!(
        cow.inst(esm_keep_iid).map(|i| &i.op),
        Some(Op::Call { .. })
    ));
    assert!(!model.needs_prepare_module(&cow));

    let mut ctx2 = PrepareCtx::new(model.specifier_policy_chain());
    let mut cow2 = Cow::Borrowed(&*cow);
    assert_eq!(
        model.prepare_module_cow(&mut cow2, &mut ctx2),
        PrepareStatus::Unchanged
    );
    assert!(matches!(cow2, Cow::Borrowed(_)));
}
