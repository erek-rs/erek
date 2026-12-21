//! L1 integration tests for the `erek-analysis` execution model (`CancelToken`,
//! `Completion`, `Outcome`, `ExecutionError`), PTA step-accounting & root-slicing
//! edge cases (`step_budget == 0`, `step_budget == usize::MAX`), cooperative
//! cancellation across PTA and IFDS (including `with_block_func`, Phase 2
//! unbalanced returns, and `GlobalLane`), job-local `AdaptivePtaStage`
//! (`1-CFA`, `0-CFA` retry, disabled retry, and `Rung1Fallback` over
//! `base_graph`), named tuple-replacement structs, and checked multi-module
//! `ModuleOriginMap` / `try_merge_ir_modules_with_origins`.

use std::sync::atomic::{AtomicUsize, Ordering};

use erek_analysis::callgraph::{CallGraph, CallTargets};
use erek_analysis::dataflow::alias::Rung1AliasOracle;
use erek_analysis::dataflow::ifds::{
    FactId, FlowSink, IfdsConfig, IfdsProblem, IfdsSolver, PathEdgeRef, RawPathEdge,
};
use erek_analysis::dataflow::pta::{
    AdaptivePtaStage, DEFAULT_STEP_BUDGET, PtaConfig, PtaParts, PtaSession, Rung2AliasOracle,
    analyze, analyze_adaptive_with_links, analyze_with_links_and_roots, try_analyze,
    try_analyze_adaptive_with_links, try_analyze_with_links_and_roots,
};
use erek_analysis::module_link::{
    ClassOrigin, FuncOrigin, InstOrigin, ModuleLinkTable, ModuleOriginMap, NormalizedBundleParts,
    SpecifierPolicy, SpecifierPolicyChain, try_merge_ir_modules_with_origins,
};
use erek_analysis::{CancelToken, Completion, ExecutionError, Outcome};
use erek_ir::consts::Const;
use erek_ir::module::{ClassData, ExportDecl, ImportDecl, ModuleRequest};
use erek_ir::{
    CallKind, Capture, ClassId, EnvBase, FuncId, InstId, LexEnvKind, Module, Op, ValueId,
};

use crate::common::{
    add_func_named, add_static_func, alloc_object, closure_of, emit, emit_void, entry_of, inst_of,
    intern, load_number, load_string, mk_module,
};

fn build_lex_capture_and_heap_module() -> (Module, FuncId, FuncId, ValueId, InstId) {
    let mut m = mk_module();
    let main = add_func_named(&mut m, "main");
    let (child, _child_params) = add_static_func(&mut m, "child_reader", 0);
    let unused_helper = add_func_named(&mut m, "unused_helper");
    {
        let ub = entry_of(&m, unused_helper);
        emit_void(&mut m, ub, Op::Return { value: None });
    }

    let b = entry_of(&m, main);
    let obj = alloc_object(&mut m, b);
    let env = emit(
        &mut m,
        b,
        Op::NewLexEnv {
            parent: EnvBase::Current,
            num_vars: 2,
            kind: LexEnvKind::Plain,
        },
    );
    emit_void(
        &mut m,
        b,
        Op::PutLexVar {
            env: EnvBase::Value(env),
            level: 0,
            slot: 0,
            value: obj,
            kind: LexEnvKind::Plain,
        },
    );
    let cap_sym = intern(&mut m, "captured_obj");
    let def_child = emit(
        &mut m,
        b,
        Op::DefineFunc {
            env: EnvBase::Value(env),
            body: child,
            captures: vec![Capture::new(cap_sym, obj)],
            length: 0,
        },
    );
    let clos = emit(&mut m, b, Op::AllocClosure { func: def_child });
    let _call = emit(
        &mut m,
        b,
        Op::Call {
            callee: clos,
            this: None,
            args: vec![],
            kind: CallKind::Dynamic,
        },
    );
    emit_void(&mut m, b, Op::Return { value: None });

    let cb = entry_of(&m, child);
    let read_val = emit(
        &mut m,
        cb,
        Op::GetLexVar {
            env: EnvBase::Current,
            level: 0,
            slot: 0,
            kind: LexEnvKind::Plain,
        },
    );
    let ret_iid = emit_void(
        &mut m,
        cb,
        Op::Return {
            value: Some(read_val),
        },
    );
    (m, main, child, read_val, ret_iid)
}

#[test]
fn pta_step_budget_zero_and_usize_max_accounting_and_root_slicing() {
    // 1. Env-capped module (`NewLexEnv` + `DefineFunc` capture + extra uncalled function):
    //    `step_budget == 0` with `roots: None` must report `steps_taken == 0`,
    //    `capped == true`, and `root_sliced == false`!
    let (m_env, _main, _child, read_val, ret_iid) = build_lex_capture_and_heap_module();
    let links_env = ModuleLinkTable::build(&m_env);
    let base_env = CallGraph::build_with_links(&m_env, &links_env);

    let zero_cfg = PtaConfig {
        step_budget: 0,
        ..PtaConfig::default()
    };
    let zero_env_out =
        try_analyze_with_links_and_roots(&m_env, &links_env, &base_env, &zero_cfg, None)
            .expect("uncancelled");
    assert!(zero_env_out.is_budget_exceeded());
    assert!(!zero_env_out.is_complete());
    assert_eq!(
        zero_env_out.completion,
        Completion::BudgetExceeded { steps: 0 }
    );
    assert_eq!(zero_env_out.completion.exceeded_steps(), Some(0));
    assert_eq!(zero_env_out.value.stats().steps_taken, 0);
    assert!(zero_env_out.value.stats().capped);
    assert!(
        !zero_env_out.value.stats().root_sliced,
        "whole-module (roots: None) run capped in env_analysis must never set root_sliced = true"
    );

    // Direct `PtaSession` check of `steps_taken()` and `root_sliced == false`.
    let mut sess = PtaSession::try_new(&m_env, &links_env, &base_env, &zero_cfg).expect("session");
    assert_eq!(sess.steps_taken(), 0);
    assert!(sess.is_capped());
    sess.try_expand_roots(None).expect("expand whole module");
    assert_eq!(sess.steps_taken(), 0);
    let sess_out = sess.finish();
    assert_eq!(sess_out.stats().steps_taken, 0);
    assert!(sess_out.stats().capped);
    assert!(!sess_out.stats().root_sliced);

    // 2. Propagation-worklist-capped module (zero lexical environments):
    //    `step_budget == 0` must also report `steps_taken == 0`, `capped == true`, `root_sliced == false`.
    let mut m_prop = mk_module();
    let p_main = add_func_named(&mut m_prop, "main");
    let p_extra = add_func_named(&mut m_prop, "extra");
    {
        let eb = entry_of(&m_prop, p_extra);
        emit_void(&mut m_prop, eb, Op::Return { value: None });
    }
    {
        let mb = entry_of(&m_prop, p_main);
        let o = alloc_object(&mut m_prop, mb);
        let sym_a = intern(&mut m_prop, "a");
        emit_void(
            &mut m_prop,
            mb,
            Op::StoreProp {
                object: o,
                name: sym_a,
                value: o,
            },
        );
        emit_void(&mut m_prop, mb, Op::Return { value: None });
    }
    let zero_prop_out = try_analyze(&m_prop, &CallGraph::build(&m_prop), &zero_cfg).expect("ok");
    assert_eq!(
        zero_prop_out.completion,
        Completion::BudgetExceeded { steps: 0 }
    );
    assert_eq!(zero_prop_out.value.stats().steps_taken, 0);
    assert!(zero_prop_out.value.stats().capped);
    assert!(!zero_prop_out.value.stats().root_sliced);

    // 3. `step_budget == usize::MAX` must converge cleanly with zero arithmetic overflow.
    let max_cfg = PtaConfig {
        step_budget: usize::MAX,
        ..PtaConfig::default()
    };
    let max_out = try_analyze_with_links_and_roots(&m_env, &links_env, &base_env, &max_cfg, None)
        .expect("usize::MAX budget must not overflow");
    assert!(max_out.is_complete());
    assert_eq!(max_out.completion, Completion::Complete);
    let PtaParts { tables, stats, .. } = max_out.into_value().into_parts();
    assert!(!stats.capped);
    assert!(!stats.root_sliced);
    assert!(stats.steps_taken > 0);
    let oracle = Rung2AliasOracle::new(&m_env, tables, stats);
    let ans = oracle.query(read_val, ret_iid);
    assert!(!ans.capped);
    assert_eq!(ans.sites.len(), 1);
}

#[test]
fn pta_cancellation_pre_cancelled_mid_session_and_adaptive_never_retries_on_cancel() {
    let (m, main, child, read_val, ret_iid) = build_lex_capture_and_heap_module();
    let links = ModuleLinkTable::build(&m);
    let base = CallGraph::build_with_links(&m, &links);

    let pre_cancelled = CancelToken::new();
    assert_eq!(pre_cancelled.check(), Ok(()));
    pre_cancelled.cancel();
    assert!(pre_cancelled.is_cancelled());
    assert_eq!(pre_cancelled.check(), Err(ExecutionError::Cancelled));

    let cfg = PtaConfig {
        step_budget: 1,
        cancel: Some(pre_cancelled.clone()),
        ..PtaConfig::default()
    };

    assert_eq!(
        try_analyze(&m, &base, &cfg).unwrap_err(),
        ExecutionError::Cancelled
    );
    assert_eq!(
        try_analyze_with_links_and_roots(&m, &links, &base, &cfg, None).unwrap_err(),
        ExecutionError::Cancelled
    );
    assert!(matches!(
        PtaSession::try_new(&m, &links, &base, &cfg),
        Err(ExecutionError::Cancelled)
    ));

    // `try_analyze_adaptive_with_links` must propagate `Err(ExecutionError::Cancelled)`
    // immediately — never retrying `0-CFA` or falling back to `Rung1Fallback`.
    assert_eq!(
        try_analyze_adaptive_with_links(&m, &links, &base, &cfg, true).unwrap_err(),
        ExecutionError::Cancelled
    );

    // `CallGraph::try_refine_with_points_to` polls cancellation.
    let r1 = Rung1AliasOracle::with_links(&m, &base, &links, None);
    assert_eq!(
        CallGraph::try_refine_with_points_to(&m, &base, &r1, Some(&pre_cancelled)).unwrap_err(),
        ExecutionError::Cancelled
    );

    // Uncancelled convenience wrappers ignore `config.cancel`.
    let uncancelled_cfg = PtaConfig {
        step_budget: DEFAULT_STEP_BUDGET,
        cancel: Some(pre_cancelled),
        ..PtaConfig::default()
    };
    let direct_out = analyze(&m, &base, &uncancelled_cfg);
    assert!(!direct_out.stats().capped);
    let adaptive_out = analyze_adaptive_with_links(&m, &links, &base, &uncancelled_cfg, true);
    assert!(adaptive_out.is_complete());
    assert_eq!(adaptive_out.value.alias_rung_used(), 2);

    // Mid-session cancellation between demand-expansion waves:
    let live_token = CancelToken::new();
    let live_cfg = PtaConfig {
        cancel: Some(live_token.clone()),
        ..PtaConfig::default()
    };
    let mut session = PtaSession::try_new(&m, &links, &base, &live_cfg).expect("uncancelled init");
    session
        .try_expand_roots(Some(&[child]))
        .expect("wave 1 succeeds before cancellation");
    live_token.cancel();
    let steps_before_cancel = session.steps_taken();
    assert!(steps_before_cancel > 0);
    assert_eq!(
        session.try_expand_roots(Some(&[main])).unwrap_err(),
        ExecutionError::Cancelled
    );
    assert!(session.is_capped());
    // Subsequent `expand_roots` calls no-op cleanly without panicking.
    session.expand_roots(Some(&[main]));
    session.expand_roots(None);
    // `session.finish()` returns a conservatively incomplete capped `PtaOutcome`.
    let finished = session.finish();
    assert!(finished.stats().capped);
    assert_eq!(finished.stats().steps_taken, steps_before_cancel);
    let PtaParts { tables, stats, .. } = finished.into_parts();
    let oracle = Rung2AliasOracle::new(&m, tables, stats);
    let ans = oracle.query(read_val, ret_iid);
    assert!(ans.capped);
    assert!(ans.sites.is_empty());
}

#[test]
fn pta_session_wave_promotion_cancellation_poisons_session_and_returns_incomplete_answers() {
    let mut m = mk_module();
    let main = add_func_named(&mut m, "entry_main");
    m.func_mut(main).unwrap().role = erek_ir::FuncRole::ModuleInit;
    let wave1_fn = add_func_named(&mut m, "wave1_fn");
    let (wave1_val, wave1_ret) = {
        let wb = entry_of(&m, wave1_fn);
        let mut cur = alloc_object(&mut m, wb);
        for _ in 0..4 {
            cur = emit(&mut m, wb, Op::Mov { src: cur });
        }
        let ret = emit_void(&mut m, wb, Op::Return { value: Some(cur) });
        (cur, ret)
    };
    let (chain_id, chain_params) = add_static_func(&mut m, "chain_id", 1);
    {
        let cb = entry_of(&m, chain_id);
        let mut cur = chain_params[3];
        for _ in 0..8 {
            cur = emit(&mut m, cb, Op::Mov { src: cur });
        }
        emit_void(&mut m, cb, Op::Return { value: Some(cur) });
    }
    let mb = entry_of(&m, main);
    let obj = alloc_object(&mut m, mb);
    let clos = closure_of(&mut m, mb, chain_id);
    let mut last_val = obj;
    for _ in 0..4 {
        last_val = emit(
            &mut m,
            mb,
            Op::Call {
                callee: clos,
                this: None,
                args: vec![obj],
                kind: CallKind::Dynamic,
            },
        );
    }
    let ret_iid = emit_void(
        &mut m,
        mb,
        Op::Return {
            value: Some(last_val),
        },
    );

    let links = ModuleLinkTable::build(&m);
    let base = CallGraph::build_with_links(&m, &links);
    let uncollapsed_cfg = PtaConfig {
        context_collapse_threshold: None,
        ..PtaConfig::default()
    };

    // Baseline uncancelled whole-module run converges with complete singleton points-to answers.
    let baseline = analyze_with_links_and_roots(&m, &links, &base, &uncollapsed_cfg, None);
    let full_steps = baseline.stats().steps_taken;
    assert!(!baseline.stats().capped);
    assert!(full_steps > 0);
    {
        let PtaParts { tables, stats, .. } = baseline.into_parts();
        let oracle = Rung2AliasOracle::new(&m, tables, stats);
        for (val, at) in [(wave1_val, wave1_ret), (last_val, ret_iid)] {
            let ans = oracle.query(val, at);
            assert!(!ans.capped);
            assert!(!ans.has_unknown);
            assert_eq!(ans.sites.len(), 1);
        }
    }

    // Uncancelled wave-1-only session solves `wave1_val` while leaving unscanned `main` incomplete.
    {
        let mut s1 = PtaSession::new(&m, &links, &base, &uncollapsed_cfg);
        s1.expand_roots(Some(&[wave1_fn]));
        assert!(!s1.is_capped());
        let w1_out = s1.finish();
        assert!(!w1_out.stats().capped);
        assert!(w1_out.stats().root_sliced);
        let PtaParts { tables, stats, .. } = w1_out.into_parts();
        let oracle = Rung2AliasOracle::new(&m, tables, stats);
        let w1_ans = oracle.query(wave1_val, wave1_ret);
        assert!(!w1_ans.capped);
        assert!(!w1_ans.has_unknown);
        assert_eq!(w1_ans.sites.len(), 1);
        let main_ans = oracle.query(last_val, ret_iid);
        assert!(!main_ans.capped);
        assert!(main_ans.has_unknown);
        assert!(main_ans.sites.is_empty());
    }

    // Deterministic multi-wave `PtaSession` poisoning (zero threads, zero sleeps;
    // mid-pump tick cancellation itself is unit-tested via `cancel_on_poll_tick`
    // in `src/dataflow/pta/session.rs`):
    // 1) Wave 1 (`Some(&[wave1_fn])`) succeeds with `0 < steps_after_wave1 < full_steps`.
    // 2) `token.cancel()`, then wave 2 whole-module promotion (`try_expand_roots(None)`)
    //    returns `Err(ExecutionError::Cancelled)` and poisons `session`.
    let token = CancelToken::new();
    let cfg = PtaConfig {
        cancel: Some(token.clone()),
        ..uncollapsed_cfg
    };
    let mut session = PtaSession::try_new(&m, &links, &base, &cfg).expect("uncancelled init");
    assert!(!session.is_capped());
    let steps_before = session.steps_taken();

    session
        .try_expand_roots(Some(&[wave1_fn]))
        .expect("wave 1 succeeds before cancellation");
    assert!(!session.is_capped());
    let steps_after_wave1 = session.steps_taken();
    assert!(steps_after_wave1 > steps_before && steps_after_wave1 < full_steps);

    token.cancel();
    assert_eq!(
        session.try_expand_roots(None),
        Err(ExecutionError::Cancelled)
    );
    assert!(session.is_capped());
    assert_eq!(session.steps_taken(), steps_after_wave1);

    // Subsequent `expand_roots` calls no-op cleanly without advancing `steps_taken` or panicking.
    session.expand_roots(Some(&[main]));
    session.expand_roots(None);
    assert_eq!(session.steps_taken(), steps_after_wave1);
    assert!(session.is_capped());

    // `finish()` returns `stats.capped == true` with conservative incomplete answers
    // (including discarding wave 1's partial solver state).
    let finished = session.finish();
    assert!(finished.stats().capped);
    assert_eq!(finished.stats().steps_taken, steps_after_wave1);
    let PtaParts { tables, stats, .. } = finished.into_parts();
    let oracle = Rung2AliasOracle::new(&m, tables, stats);
    for (val, at) in [(wave1_val, wave1_ret), (last_val, ret_iid)] {
        let ans = oracle.query(val, at);
        assert!(ans.capped);
        assert!(ans.has_unknown);
        assert!(ans.sites.is_empty());
    }
}

/// Build a module with:
/// - `heavy_id(x)`: 32-hop `Mov` chain returning `x`, called from 12 distinct
///   call sites in `main` with the SAME `shared_obj` (`1-CFA` scans 12 contexts
///   ~= 400+ steps, whereas `0-CFA` collapses into 1 context ~= 50 steps);
/// - `pta_box.fn = pta_only_target; let f = pta_box.fn; f()` in `main`
///   (resolved early by Rung-2 PTA heap property tracking, but opaque to Rung 1);
/// - `register(cb) { cb(); }; register(rung1_cb)` in `main`
///   (opaque to Rung-0 `CallGraph::build`, resolved by Rung-1 `refine_with_points_to`).
fn build_adaptive_ladder_fixture() -> (Module, InstId, FuncId, InstId, FuncId) {
    let mut m = mk_module();
    let main = add_func_named(&mut m, "entry_main");
    m.func_mut(main).unwrap().role = erek_ir::FuncRole::ModuleInit;
    let (pta_only_target, _) = add_static_func(&mut m, "pta_only_target", 0);
    {
        let b = entry_of(&m, pta_only_target);
        emit_void(&mut m, b, Op::Return { value: None });
    }
    let (rung1_cb, _) = add_static_func(&mut m, "rung1_cb", 0);
    {
        let b = entry_of(&m, rung1_cb);
        emit_void(&mut m, b, Op::Return { value: None });
    }
    let (register_fn, reg_params) = add_static_func(&mut m, "register", 1);
    let r1_call_iid = {
        let b = entry_of(&m, register_fn);
        let call_v = emit(
            &mut m,
            b,
            Op::Call {
                callee: reg_params[3],
                this: None,
                args: vec![],
                kind: CallKind::Dynamic,
            },
        );
        emit_void(&mut m, b, Op::Return { value: None });
        inst_of(&m, call_v)
    };
    let (heavy_id, heavy_params) = add_static_func(&mut m, "heavy_id", 1);
    {
        let b = entry_of(&m, heavy_id);
        let mut cur = heavy_params[3];
        for _ in 0..32 {
            cur = emit(&mut m, b, Op::Mov { src: cur });
        }
        emit_void(&mut m, b, Op::Return { value: Some(cur) });
    }

    let (install_fn, install_params) = add_static_func(&mut m, "install_pta_target", 1);
    {
        let b = entry_of(&m, install_fn);
        let pta_clos = closure_of(&mut m, b, pta_only_target);
        let f_sym = intern(&mut m, "f");
        emit_void(
            &mut m,
            b,
            Op::StoreProp {
                object: install_params[3],
                name: f_sym,
                value: pta_clos,
            },
        );
        emit_void(&mut m, b, Op::Return { value: None });
    }

    let mb = entry_of(&m, main);
    // 1) Early PTA-only interprocedural heap-mutation call (`install_pta_target(box); (box.f)()`).
    let pta_box = alloc_object(&mut m, mb);
    let install_clos = closure_of(&mut m, mb, install_fn);
    let _ = emit(
        &mut m,
        mb,
        Op::Call {
            callee: install_clos,
            this: None,
            args: vec![pta_box],
            kind: CallKind::Dynamic,
        },
    );
    let f_sym = intern(&mut m, "f");
    let loaded_fn = emit(
        &mut m,
        mb,
        Op::LoadProp {
            object: pta_box,
            name: f_sym,
        },
    );
    let pta_call_val = emit(
        &mut m,
        mb,
        Op::Call {
            callee: loaded_fn,
            this: None,
            args: vec![],
            kind: CallKind::Dynamic,
        },
    );
    let pta_call_iid = inst_of(&m, pta_call_val);

    // 2) Rung-1 parameter callback (`register(rung1_cb)`).
    let reg_clos = closure_of(&mut m, mb, register_fn);
    let cb_clos = closure_of(&mut m, mb, rung1_cb);
    let _ = emit(
        &mut m,
        mb,
        Op::Call {
            callee: reg_clos,
            this: None,
            args: vec![cb_clos],
            kind: CallKind::Dynamic,
        },
    );

    // 3) 12 distinct `1-CFA` calls to `heavy_id(shared_obj)`.
    let shared_obj = alloc_object(&mut m, mb);
    let heavy_clos = closure_of(&mut m, mb, heavy_id);
    for _ in 0..12 {
        let _ = emit(
            &mut m,
            mb,
            Op::Call {
                callee: heavy_clos,
                this: None,
                args: vec![shared_obj],
                kind: CallKind::Dynamic,
            },
        );
    }
    emit_void(&mut m, mb, Op::Return { value: None });

    (m, pta_call_iid, pta_only_target, r1_call_iid, rung1_cb)
}

#[test]
fn adaptive_pta_stage_covers_1cfa_0cfa_retry_disabled_retry_and_rung1_base_graph_fallback() {
    let (m, pta_call_iid, pta_only_target, r1_call_iid, rung1_cb) = build_adaptive_ladder_fixture();
    let links = ModuleLinkTable::build(&m);
    let base_cg = CallGraph::build_with_links(&m, &links);

    // Preconditions on `base_cg`: neither `pta_call_iid` nor `r1_call_iid` is resolved at Rung 0.
    assert_eq!(
        base_cg.edge_at(pta_call_iid).unwrap().targets,
        CallTargets::UnknownCallees
    );
    assert_eq!(
        base_cg.edge_at(r1_call_iid).unwrap().targets,
        CallTargets::UnknownCallees
    );

    // Measure exact `1-CFA` vs `0-CFA` step counts so the retry budget sits strictly between them.
    let full_1cfa = analyze_with_links_and_roots(&m, &links, &base_cg, &PtaConfig::default(), None);
    let steps_1cfa = full_1cfa.stats().steps_taken;
    let full_0cfa = analyze_with_links_and_roots(
        &m,
        &links,
        &base_cg,
        &PtaConfig {
            context_collapse_threshold: Some(0),
            ..PtaConfig::default()
        },
        None,
    );
    let steps_0cfa = full_0cfa.stats().steps_taken;
    assert!(
        steps_0cfa + 50 < steps_1cfa,
        "expected 0-CFA ({steps_0cfa}) << 1-CFA ({steps_1cfa})"
    );
    let mid_budget = (steps_0cfa + steps_1cfa) / 2;

    // Regime 1: `1-CFA` converges directly (`DEFAULT_STEP_BUDGET`, both `allow_0cfa_retry` values).
    for allow_retry in [true, false] {
        let out = try_analyze_adaptive_with_links(
            &m,
            &links,
            &base_cg,
            &PtaConfig::default(),
            allow_retry,
        )
        .expect("converged 1-CFA");
        assert!(out.is_complete());
        assert_eq!(out.value.alias_rung_used(), 2);
        assert_eq!(out.value.stats().steps_taken, steps_1cfa);
        assert_eq!(
            out.value.graph().edge_at(pta_call_iid).unwrap().targets,
            CallTargets::Resolved(vec![pta_only_target])
        );
        assert_eq!(
            out.value.graph().edge_at(r1_call_iid).unwrap().targets,
            CallTargets::Resolved(vec![rung1_cb])
        );
        match out.value {
            AdaptivePtaStage::Rung2 {
                retried_0cfa_from, ..
            } => assert_eq!(retried_0cfa_from, None),
            AdaptivePtaStage::Rung1Fallback { .. } => panic!("expected Rung2"),
        }
    }

    // Regime 2: `1-CFA` caps at `mid_budget`, `allow_0cfa_retry == true` retries `0-CFA` and converges!
    let mid_cfg = PtaConfig {
        step_budget: mid_budget,
        ..PtaConfig::default()
    };
    let retried_out =
        try_analyze_adaptive_with_links(&m, &links, &base_cg, &mid_cfg, true).expect("retried");
    assert!(retried_out.is_complete());
    assert_eq!(retried_out.value.alias_rung_used(), 2);
    assert!(!retried_out.value.stats().capped);
    assert!(retried_out.value.stats().global_0cfa);
    assert_eq!(retried_out.value.stats().steps_taken, steps_0cfa);
    match &retried_out.value {
        AdaptivePtaStage::Rung2 {
            retried_0cfa_from: Some(first_stats),
            ..
        } => {
            assert!(first_stats.capped);
            assert!(!first_stats.global_0cfa);
            assert_eq!(first_stats.steps_taken, mid_budget);
        }
        other => panic!("expected Rung2 with retried_0cfa_from: Some(_), got {other:?}"),
    }

    // Regime 3: Same `mid_budget` with `allow_0cfa_retry == false` MUST NOT retry `0-CFA`,
    // degrading directly to `Rung1Fallback` refining over the ORIGINAL `base_cg`!
    let no_retry_out =
        try_analyze_adaptive_with_links(&m, &links, &base_cg, &mid_cfg, false).expect("no retry");
    assert!(no_retry_out.is_budget_exceeded());
    assert_eq!(
        no_retry_out.completion,
        Completion::BudgetExceeded { steps: mid_budget }
    );
    assert_eq!(no_retry_out.value.alias_rung_used(), 1);
    assert!(no_retry_out.value.stats().capped);
    // Notice: at `mid_budget`, the capped first PTA attempt HAD already resolved `pta_call_iid`!
    let raw_capped = analyze_with_links_and_roots(&m, &links, &base_cg, &mid_cfg, None);
    assert!(raw_capped.stats().capped);
    assert_eq!(
        raw_capped.graph().edge_at(pta_call_iid).unwrap().targets,
        CallTargets::Resolved(vec![pta_only_target]),
        "sanity check: capped PTA graph polluted pta_call_iid before budget expired"
    );
    // Yet `Rung1Fallback` MUST refine over the original `base_cg` (NOT `raw_capped.graph()`):
    // `r1_call_iid` IS resolved by Rung 1, while `pta_call_iid` stays `UnknownCallees`!
    assert_eq!(
        no_retry_out
            .value
            .graph()
            .edge_at(r1_call_iid)
            .unwrap()
            .targets,
        CallTargets::Resolved(vec![rung1_cb])
    );
    assert_eq!(
        no_retry_out
            .value
            .graph()
            .edge_at(pta_call_iid)
            .unwrap()
            .targets,
        CallTargets::UnknownCallees,
        "Rung1Fallback must refine over original base_graph, never capped PTA graph"
    );

    // Also verify `allow_0cfa_retry == false` never retries even when `step_budget == DEFAULT_STEP_BUDGET`
    // if `context_collapse_threshold` vs `step_budget` would otherwise be eligible (already verified
    // above on `DEFAULT_STEP_BUDGET`, plus verify tiny budget with `allow_0cfa_retry == true` where
    // BOTH `1-CFA` and `0-CFA` cap -> `Rung1Fallback`).
    let tiny_cfg = PtaConfig {
        step_budget: 3,
        ..PtaConfig::default()
    };
    let tiny_out =
        try_analyze_adaptive_with_links(&m, &links, &base_cg, &tiny_cfg, true).expect("fallback");
    assert!(tiny_out.is_budget_exceeded());
    assert_eq!(tiny_out.value.alias_rung_used(), 1);
    assert_eq!(
        tiny_out.value.graph().edge_at(r1_call_iid).unwrap().targets,
        CallTargets::Resolved(vec![rung1_cb])
    );
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum TestFact {
    Zero,
    Tainted(u32),
    GlobalChan(u32),
}

struct CancelProbeProblem {
    seeds: Vec<(FuncId, TestFact)>,
    cancel_after_callbacks: Option<(usize, CancelToken)>,
    calls: AtomicUsize,
    enable_global: bool,
    global_reader: Option<InstId>,
}

impl CancelProbeProblem {
    fn tick(&self) {
        let n = self.calls.fetch_add(1, Ordering::Relaxed) + 1;
        if let Some((limit, ref tok)) = self.cancel_after_callbacks
            && n >= limit
        {
            tok.cancel();
        }
    }
}

impl IfdsProblem for CancelProbeProblem {
    type Fact = TestFact;

    fn zero(&self) -> TestFact {
        TestFact::Zero
    }

    fn initial_seeds(&self) -> Vec<(FuncId, TestFact)> {
        self.seeds.clone()
    }

    fn sparse_enabled(&self) -> bool {
        self.enable_global
    }

    fn is_global_channel_fact(&self, _fact_id: FactId, fact: &TestFact) -> bool {
        self.enable_global && matches!(fact, TestFact::GlobalChan(_))
    }

    fn collect_global_fact_readers(
        &self,
        _module: &Module,
        _publisher: InstId,
        _scope_key: u32,
        _fact_id: FactId,
        fact: &TestFact,
        out: &mut Vec<InstId>,
    ) {
        self.tick();
        if matches!(fact, TestFact::GlobalChan(_))
            && let Some(reader) = self.global_reader
        {
            out.push(reader);
        }
    }

    fn normal_flow_out(
        &self,
        _module: &Module,
        _curr: InstId,
        _succ: InstId,
        _src_id: FactId,
        source: &TestFact,
        out: &mut FlowSink<TestFact>,
    ) {
        self.tick();
        out.pass_through();
        if *source == TestFact::Zero {
            out.emit(TestFact::Tainted(1));
            if self.enable_global {
                out.emit(TestFact::GlobalChan(7));
            }
        }
    }

    fn call_flow_out(
        &self,
        _module: &Module,
        _call: InstId,
        _callee: FuncId,
        _src_id: FactId,
        _source: &TestFact,
        out: &mut FlowSink<TestFact>,
    ) {
        self.tick();
        out.pass_through();
    }

    fn return_flow_out(
        &self,
        _module: &Module,
        _call: Option<InstId>,
        _callee: FuncId,
        _exit: InstId,
        _ret: Option<InstId>,
        _src_id: FactId,
        _source: &TestFact,
        out: &mut FlowSink<TestFact>,
    ) {
        self.tick();
        out.pass_through();
    }

    fn call_to_return_flow_out(
        &self,
        _module: &Module,
        _call: InstId,
        _ret: InstId,
        _src_id: FactId,
        _source: &TestFact,
        out: &mut FlowSink<TestFact>,
    ) {
        self.tick();
        out.pass_through();
    }

    fn allow_unbalanced_return(
        &self,
        _module: &Module,
        _call_site: Option<InstId>,
        _callee: FuncId,
        _exit: InstId,
        _fact_id: FactId,
        _fact: &TestFact,
    ) -> bool {
        self.tick();
        true
    }
}

#[test]
fn ifds_try_solve_outcomes_named_edges_and_cancellation_across_all_phases() {
    let mut m = mk_module();
    let caller = add_func_named(&mut m, "caller");
    let (callee, _) = add_static_func(&mut m, "callee", 0);
    let reader_fn = add_func_named(&mut m, "reader_fn");

    let reader_inst = {
        let rb = entry_of(&m, reader_fn);
        let v = load_number(&mut m, rb, 1.0);
        emit_void(&mut m, rb, Op::Return { value: Some(v) })
    };
    let callee_ret = {
        let cb = entry_of(&m, callee);
        let s = load_string(&mut m, cb, "payload");
        let m1 = emit(&mut m, cb, Op::Mov { src: s });
        let m2 = emit(&mut m, cb, Op::Mov { src: m1 });
        emit_void(&mut m, cb, Op::Return { value: Some(m2) })
    };
    {
        let b = entry_of(&m, caller);
        let c_clos = closure_of(&mut m, b, callee);
        let cv = emit(
            &mut m,
            b,
            Op::Call {
                callee: c_clos,
                this: None,
                args: vec![],
                kind: CallKind::Dynamic,
            },
        );
        emit_void(&mut m, b, Op::Return { value: Some(cv) });
    }

    let links = ModuleLinkTable::build(&m);
    let cg = CallGraph::build_with_links(&m, &links);

    // 1. Complete `try_solve` + named `RawPathEdge` / `PathEdgeRef` + `try_raw_path_edges`.
    let base_prob = CancelProbeProblem {
        seeds: vec![(caller, TestFact::Zero)],
        cancel_after_callbacks: None,
        calls: AtomicUsize::new(0),
        enable_global: false,
        global_reader: None,
    };
    let complete_out: Outcome<_> = IfdsSolver::new(&m, &base_prob, &cg, IfdsConfig::default())
        .with_block_func(links.block_func_slice())
        .try_solve()
        .expect("complete solve");
    assert!(complete_out.is_complete());
    let res = complete_out.into_value();
    let raw_edges: &[RawPathEdge] = res.try_raw_path_edges().expect("raw edges");
    assert!(!raw_edges.is_empty());
    assert_eq!(res.raw_edge_at(0), Some(raw_edges[0]));
    assert_eq!(res.raw_edge_at(u32::MAX), None);
    let PathEdgeRef {
        source_fact,
        target_node,
        target_fact,
    } = res.edge_at(0).expect("edge 0");
    assert_eq!(target_node, raw_edges[0].target_node);
    assert_eq!(
        res.fact_by_id(raw_edges[0].source_fact_id),
        Some(source_fact)
    );
    assert_eq!(
        res.fact_by_id(raw_edges[0].target_fact_id),
        Some(target_fact)
    );
    assert!(res.is_reached(callee_ret, &TestFact::Tainted(1)));

    // 2. Budget-exceeded `try_solve` (`step_budget: Some(1)`).
    let capped_out = IfdsSolver::new(
        &m,
        &base_prob,
        &cg,
        IfdsConfig {
            step_budget: Some(1),
            ..IfdsConfig::default()
        },
    )
    .try_solve()
    .expect("budget capped");
    assert!(capped_out.is_budget_exceeded());
    assert_eq!(
        capped_out.completion,
        Completion::BudgetExceeded { steps: 1 }
    );

    // 3. Pre-cancelled `CancelToken` on both default and `with_block_func` paths.
    let pre_tok = CancelToken::new();
    pre_tok.cancel();
    let pre_cfg = IfdsConfig {
        cancel: Some(pre_tok),
        ..IfdsConfig::default()
    };
    assert_eq!(
        IfdsSolver::new(&m, &base_prob, &cg, pre_cfg.clone())
            .try_solve()
            .unwrap_err(),
        ExecutionError::Cancelled
    );
    assert_eq!(
        IfdsSolver::new(&m, &base_prob, &cg, pre_cfg.clone())
            .with_block_func(links.block_func_slice())
            .try_solve()
            .unwrap_err(),
        ExecutionError::Cancelled
    );
    // Uncancelled convenience `solve()` ignores `config.cancel`.
    let uncancelled_res = IfdsSolver::new(&m, &base_prob, &cg, pre_cfg).solve();
    assert!(!uncancelled_res.is_capped());

    // 4. Mid-run cancellation in Phase 1 (both with and without `with_block_func`).
    for use_bf in [false, true] {
        let tok = CancelToken::new();
        let prob = CancelProbeProblem {
            seeds: vec![(caller, TestFact::Zero)],
            cancel_after_callbacks: Some((2, tok.clone())),
            calls: AtomicUsize::new(0),
            enable_global: false,
            global_reader: None,
        };
        let solver = IfdsSolver::new(
            &m,
            &prob,
            &cg,
            IfdsConfig {
                cancel: Some(tok),
                ..IfdsConfig::default()
            },
        );
        let res = if use_bf {
            solver.with_block_func(links.block_func_slice()).try_solve()
        } else {
            solver.try_solve()
        };
        assert_eq!(res.unwrap_err(), ExecutionError::Cancelled);
    }

    // 5. Mid-run cancellation in Phase 2 unbalanced return (`callee` seeded directly).
    {
        let tok = CancelToken::new();
        let prob = CancelProbeProblem {
            seeds: vec![(callee, TestFact::Zero)],
            cancel_after_callbacks: Some((5, tok.clone())),
            calls: AtomicUsize::new(0),
            enable_global: false,
            global_reader: None,
        };
        let res = IfdsSolver::new(
            &m,
            &prob,
            &cg,
            IfdsConfig {
                follow_returns_past_seeds: true,
                cancel: Some(tok),
                ..IfdsConfig::default()
            },
        )
        .with_block_func(links.block_func_slice())
        .try_solve();
        assert_eq!(res.unwrap_err(), ExecutionError::Cancelled);
    }

    // 6. Mid-run cancellation during `GlobalLane` reader collection/replay.
    {
        let tok = CancelToken::new();
        let prob = CancelProbeProblem {
            seeds: vec![(callee, TestFact::GlobalChan(7))],
            cancel_after_callbacks: Some((1, tok.clone())),
            calls: AtomicUsize::new(0),
            enable_global: true,
            global_reader: Some(reader_inst),
        };
        let res = IfdsSolver::new(
            &m,
            &prob,
            &cg,
            IfdsConfig {
                follow_returns_past_seeds: true,
                cancel: Some(tok),
                ..IfdsConfig::default()
            },
        )
        .try_solve();
        assert_eq!(res.unwrap_err(), ExecutionError::Cancelled);
    }
}

#[test]
fn module_origin_map_bidirectional_remapping_empty_spans_and_resource_limits() {
    // 0-module empty merge (`Vec<(String, Module)>` and lazy `&str` iterator).
    let empty_merged = try_merge_ir_modules_with_origins(
        Vec::<(String, Module)>::new(),
        &SpecifierPolicyChain::STANDARD,
    )
    .expect("empty merge");
    assert_eq!(empty_merged.origins.module_count(), 0);
    assert_eq!(empty_merged.origins.class_origin(ClassId::new(0)), None);
    assert_eq!(empty_merged.origins.func_origin(FuncId::new(0)), None);
    assert_eq!(empty_merged.origins.inst_origin(InstId::new(0)), None);
    assert_eq!(empty_merged.origins.merged_func_id(0, FuncId::new(0)), None);

    // Lazy streaming iterator with zero lower-bound `size_hint` (`filter`) and `&str` names:
    // verifies modules are consumed lazily one at a time and `spans` grows via `try_reserve`.
    let produced = AtomicUsize::new(0);
    let streamed = try_merge_ir_modules_with_origins(
        ["pkg/a", "pkg/b", "pkg/c", "pkg/d"]
            .into_iter()
            .filter(|name| !name.is_empty())
            .map(|name| {
                produced.fetch_add(1, Ordering::Relaxed);
                let mut m = mk_module();
                let f = add_func_named(&mut m, "init");
                let b = entry_of(&m, f);
                let v = load_string(&mut m, b, name);
                emit_void(&mut m, b, Op::Return { value: Some(v) });
                (name, m)
            }),
        &SpecifierPolicyChain::STANDARD,
    )
    .expect("lazy streaming merge");
    assert_eq!(produced.load(Ordering::Relaxed), 4);
    assert_eq!(streamed.origins.module_count(), 4);
    for mi in 0..4u32 {
        let merged_fid = streamed
            .origins
            .merged_func_id(mi, FuncId::new(0))
            .expect("streamed func");
        assert_eq!(
            streamed.origins.func_origin(merged_fid),
            Some(FuncOrigin {
                module_index: mi,
                func_id: FuncId::new(0),
            })
        );
    }

    // Build 3 modules:
    // - Module 0 ("app/entry"): 2 classes, 2 functions, imports `helper` from `./util`
    // - Module 1 ("app/empty"): 1 class, 0 functions, 0 instructions (empty-span edge case!)
    // - Module 2 ("app/util"):  2 classes, 2 functions, exports `helper`
    let mut m0 = Module::new();
    let g0 = m0.sym.intern("");
    let mut g0_cls = ClassData::new(g0, g0);
    g0_cls.role = erek_ir::ClassRole::Global;
    m0.classes.push(g0_cls);
    let c0_extra_sym = m0.sym.intern("LEntryExtra;");
    m0.classes.push(ClassData::new(c0_extra_sym, c0_extra_sym));
    let f0_main = add_func_named(&mut m0, "entry_init");
    m0.func_mut(f0_main).unwrap().role = erek_ir::FuncRole::ModuleInit;
    let f0_sub = add_func_named(&mut m0, "entry_sub");
    let req_sym = m0.sym.intern("./util");
    let imp_sym = m0.sym.intern("helper");
    m0.module_requests.push(ModuleRequest {
        specifier: req_sym,
        lazy: false,
    });
    m0.imports.push(ImportDecl::Regular {
        local_name: imp_sym,
        import_name: imp_sym,
        module_request: req_sym,
    });
    {
        let b = entry_of(&m0, f0_main);
        let imported = emit(
            &mut m0,
            b,
            Op::LoadModuleVar {
                index: 0,
                kind: erek_ir::ModuleVarKind::External,
            },
        );
        emit_void(
            &mut m0,
            b,
            Op::Return {
                value: Some(imported),
            },
        );
    }
    {
        let b = entry_of(&m0, f0_sub);
        let n = load_number(&mut m0, b, 42.0);
        emit_void(&mut m0, b, Op::Return { value: Some(n) });
    }

    // `single_module` identity map check on `m0`.
    let single_map = ModuleOriginMap::single_module(&m0).expect("single_module");
    assert_eq!(single_map.module_count(), 1);
    for ci in 0..(m0.classes.len() as u32) {
        let cid = ClassId::new(ci);
        assert_eq!(
            single_map.class_origin(cid),
            Some(ClassOrigin {
                module_index: 0,
                class_id: cid
            })
        );
        assert_eq!(single_map.merged_class_id(0, cid), Some(cid));
    }
    assert_eq!(single_map.class_origin(ClassId::new(u32::MAX)), None);
    assert_eq!(single_map.merged_class_id(1, ClassId::new(0)), None);

    let mut m1_empty = Module::new();
    let e_sym = m1_empty.sym.intern("LEmptyRecord;");
    m1_empty.classes.push(ClassData::new(e_sym, e_sym));
    assert_eq!(m1_empty.functions.len(), 0);
    assert_eq!(m1_empty.insts.len(), 0);

    let mut m2 = Module::new();
    let g2 = m2.sym.intern("");
    let mut g2_cls = ClassData::new(g2, g2);
    g2_cls.role = erek_ir::ClassRole::Global;
    m2.classes.push(g2_cls);
    let c2_extra_sym = m2.sym.intern("LUtilHelper;");
    m2.classes.push(ClassData::new(c2_extra_sym, c2_extra_sym));
    let f2_main = add_func_named(&mut m2, "util_init");
    m2.func_mut(f2_main).unwrap().role = erek_ir::FuncRole::ModuleInit;
    let f2_exported = add_func_named(&mut m2, "util_fn");
    let exp_sym = m2.sym.intern("helper");
    m2.exports.push(ExportDecl::Local {
        local_name: exp_sym,
        export_name: exp_sym,
    });
    {
        let b = entry_of(&m2, f2_main);
        let clos = closure_of(&mut m2, b, f2_exported);
        emit_void(
            &mut m2,
            b,
            Op::StoreModuleVar {
                index: 0,
                value: clos,
            },
        );
        emit_void(&mut m2, b, Op::Return { value: None });
    }
    {
        let b = entry_of(&m2, f2_exported);
        let s = load_string(&mut m2, b, "ok");
        emit_void(&mut m2, b, Op::Return { value: Some(s) });
    }

    let counts = [
        (
            m0.classes.len() as u32,
            m0.functions.len() as u32,
            m0.insts.len() as u32,
        ),
        (
            m1_empty.classes.len() as u32,
            m1_empty.functions.len() as u32,
            m1_empty.insts.len() as u32,
        ),
        (
            m2.classes.len() as u32,
            m2.functions.len() as u32,
            m2.insts.len() as u32,
        ),
    ];

    let mut merged = try_merge_ir_modules_with_origins(
        vec![
            ("app/entry".to_owned(), m0),
            ("app/empty".to_owned(), m1_empty),
            ("app/util".to_owned(), m2),
        ],
        &SpecifierPolicyChain::STANDARD,
    )
    .expect("3-module merge");

    assert_eq!(merged.origins.module_count(), 3);

    // Exhaustive bidirectional round-trip across all 3 modules (including empty module 1).
    for (mi, &(n_cls, n_fn, n_inst)) in counts.iter().enumerate() {
        let mi_u32 = mi as u32;
        for ci in 0..n_cls {
            let orig = ClassId::new(ci);
            let m_cid = merged
                .origins
                .merged_class_id(mi_u32, orig)
                .expect("merged class");
            assert_eq!(
                merged.origins.class_origin(m_cid),
                Some(ClassOrigin {
                    module_index: mi_u32,
                    class_id: orig,
                })
            );
        }
        assert_eq!(
            merged.origins.merged_class_id(mi_u32, ClassId::new(n_cls)),
            None
        );

        for fi in 0..n_fn {
            let orig = FuncId::new(fi);
            let m_fid = merged
                .origins
                .merged_func_id(mi_u32, orig)
                .expect("merged func");
            assert_eq!(
                merged.origins.func_origin(m_fid),
                Some(FuncOrigin {
                    module_index: mi_u32,
                    func_id: orig,
                })
            );
        }
        assert_eq!(
            merged.origins.merged_func_id(mi_u32, FuncId::new(n_fn)),
            None
        );

        for ii in 0..n_inst {
            let orig = InstId::new(ii);
            let m_iid = merged
                .origins
                .merged_inst_id(mi_u32, orig)
                .expect("merged inst");
            assert_eq!(
                merged.origins.inst_origin(m_iid),
                Some(InstOrigin {
                    module_index: mi_u32,
                    inst_id: orig,
                })
            );
        }
        assert_eq!(
            merged.origins.merged_inst_id(mi_u32, InstId::new(n_inst)),
            None
        );
    }

    // Cross-module ESM linking works over `merged.module`.
    let links = ModuleLinkTable::build(&merged.module);
    let m0_carrier = merged.origins.merged_class_id(0, ClassId::new(0)).unwrap();
    let m2_carrier = merged.origins.merged_class_id(2, ClassId::new(0)).unwrap();
    let ext_target = links
        .external_load(m0_carrier, 0)
        .expect("resolved cross-module import");
    assert!(!ext_target.unresolved_external);
    assert_eq!(ext_target.slots.len(), 1);
    assert_eq!(ext_target.slots[0].class_id, m2_carrier);

    // Post-merge synthetic function / instruction appended after merge resolves to `None`!
    let synth_fn = add_func_named(&mut merged.module, "__synth_post_merge__");
    let synth_b = entry_of(&merged.module, synth_fn);
    let synth_ret = emit_void(&mut merged.module, synth_b, Op::Return { value: None });
    assert_eq!(merged.origins.func_origin(synth_fn), None);
    assert_eq!(merged.origins.inst_origin(synth_ret), None);
    assert_eq!(merged.origins.func_origin(FuncId::new(u32::MAX)), None);
    assert_eq!(merged.origins.inst_origin(InstId::new(u32::MAX)), None);
    assert_eq!(
        merged.origins.merged_func_id(u32::MAX, FuncId::new(0)),
        None
    );

    // Checked sentinel-safe resource-limit paths (`stage == "module_merge"`):
    // (a) Instruction operand `FuncId(u32::MAX - 1)` shifted by `func_offset == 1` -> `u32::MAX` sentinel overflow!
    let mut base_a = mk_module();
    let _ = add_func_named(&mut base_a, "f0");
    let mut bad_inst_mod = mk_module();
    let bad_f = add_func_named(&mut bad_inst_mod, "f1");
    {
        let b = entry_of(&bad_inst_mod, bad_f);
        let _ = emit(
            &mut bad_inst_mod,
            b,
            Op::CallStatic {
                callee: FuncId::new(u32::MAX - 1),
                args: Box::new([]),
            },
        );
        emit_void(&mut bad_inst_mod, b, Op::Return { value: None });
    }
    let err_a = try_merge_ir_modules_with_origins(
        vec![("a".to_owned(), base_a), ("b".to_owned(), bad_inst_mod)],
        &SpecifierPolicyChain::STANDARD,
    )
    .expect_err("sentinel FuncId overflow must return ResourceLimit");
    assert!(
        matches!(
            err_a,
            ExecutionError::ResourceLimit {
                stage: "module_merge",
                ..
            }
        ),
        "unexpected error: {err_a:?}"
    );

    // (b) `ConstPool` `MethodRef { func: FuncId(u32::MAX - 1) }` shifted by `func_offset == 1`!
    let mut base_b = mk_module();
    let _ = add_func_named(&mut base_b, "f0");
    let mut bad_const_mod = mk_module();
    let _ = bad_const_mod
        .consts
        .push(Const::method_ref(FuncId::new(u32::MAX - 1)));
    let err_b = try_merge_ir_modules_with_origins(
        vec![("a".to_owned(), base_b), ("b".to_owned(), bad_const_mod)],
        &SpecifierPolicyChain::STANDARD,
    )
    .expect_err("ConstPool MethodRef FuncId overflow must return ResourceLimit");
    assert!(
        matches!(
            err_b,
            ExecutionError::ResourceLimit {
                stage: "module_merge",
                ..
            }
        ),
        "unexpected error: {err_b:?}"
    );

    // Named `NormalizedBundleParts` policy check.
    fn custom_parts(raw: &str) -> Option<NormalizedBundleParts<'_>> {
        let rest = raw.strip_prefix("pkg://")?;
        let (module_name, tail) = rest.split_once(':')?;
        let (bundle_name, import_path) = tail.split_once('/')?;
        Some(NormalizedBundleParts {
            module_name,
            bundle_name,
            import_path,
        })
    }
    let chain = SpecifierPolicyChain::single(SpecifierPolicy {
        normalized_bundle_parts: custom_parts,
        ..SpecifierPolicy::STANDARD
    });
    assert_eq!(
        chain.normalized_bundle_parts("pkg://core:acme/lib/util"),
        Some(NormalizedBundleParts {
            module_name: "core",
            bundle_name: "acme",
            import_path: "lib/util",
        })
    );
}
