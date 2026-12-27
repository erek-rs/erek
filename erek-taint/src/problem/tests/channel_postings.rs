//! Wave 43B (`#99`, `N20`) unit tests:
//! 1. Property-partitioned `SiteObserverPostings` (`by_prop`, `bridged_peers`, `GetLexVar`
//!    slot symbols, `dyn_wildcards`, `any_index_readers`, `unfiltered`, `all_readers`) and
//!    precomputed `CallDirectObsSpec` (indexing only referenced summary params/base and
//!    skipping non-summary `CALL_GAP` calls), verified both white-box and under the
//!    `active_funcs_count <= 64` exhaustive debug oracle (`assert_dense_vs_sparse_equiv`);
//! 2. Overflow `uc_roots.len() > 255` wildcard projection factoring (`case3_proj_scope_for_pid`
//!    returning `OVERFLOW_CASE3_PUB_TAG` -> `DecodedScopeKey::ProjCase3Base` emitting 1
//!    factored projection instead of `260` per-root projections) and unconditional
//!    `case3_base_pids` `(non_root_pub_pid, active_cnt)` memoization;
//! 3. High-fan-in `#println` logger helper backward witness-path reconstruction (`0-1` BFS
//!    prioritizing `Zero`-anchored callers + exact `call_flow` self-loop filtering) recovering
//!    full seed-to-sink paths instead of `parent.len() > 4096` `path_len == 1` fallback.

use std::borrow::Cow;
use std::rc::Rc;

use erek_analysis::callgraph::CallGraph;
use erek_analysis::dataflow::Rung2AliasOracle;
use erek_analysis::dataflow::heap::{FieldChain, FieldKey};
use erek_analysis::dataflow::ifds::{FactId, IfdsConfig, IfdsProblem, IfdsSolver};
use erek_analysis::dataflow::pta::{PtaConfig, PtaParts, analyze_with_links_and_roots};
use erek_analysis::module_link::ModuleLinkTable;
use erek_ir::consts::LitMethodKind;
use erek_ir::module::{ClassData, EsModule, ExportDecl};
use erek_ir::op::{DefineClassData, ModuleVarKind};
use erek_ir::ty::Ty;
use erek_ir::{
    BinOp, Block, BlockId, CallKind, ClassId, Const, ConstId, Edge, EdgeKind, FuncId, FunctionData,
    FunctionKind, Inst, InstId, LexEnvKind, Modifiers, Module, Op, Sym, Value, ValueDef, ValueId,
};

use crate::driver::{
    SinkSpec, SourceSpec, TaintConfig, TaintReport, run_taint, run_taint_with_sparse_for_test,
};
use crate::fact::{Fact, HeapKey, TaintBase, TaintFact};
use crate::names::ClassPropStores;
use crate::oracle::Oracle;
use crate::reactive::{WrapperOwnerProp, WrapperSetCall};
use crate::summary::SummaryRegistry;

use super::super::TaintProblem;
use super::super::channel::{
    CandInst, DecodedScopeKey, EnterRootsSlice, HARNESS_PUB_TAG, OVERFLOW_CASE3_PUB_TAG,
    POST_ENTRY_POS, PidGroupedPostings,
};
use super::super::lex_env::lex_slot_sym;

fn mk_esm_module(record_desc: &str) -> (Module, ClassId) {
    let mut m = Module::new();
    let d_rec = m.sym.intern(record_desc);
    let cid = ClassId::new(0);
    let mut c0 = ClassData::new(d_rec, d_rec);
    c0.role = erek_ir::ClassRole::ModuleRecord;
    m.classes.push(c0);
    m.add_module_record(erek_ir::ModuleRecord {
        name: d_rec,
        owner_class: Some(cid),
        entry_func: None,
        kind: erek_ir::ModuleRecordKind::Esm(EsModule::default()),
    });
    (m, cid)
}

fn add_fn_in(
    m: &mut Module,
    cid: ClassId,
    name: &str,
    kind: FunctionKind,
    n_params: usize,
) -> (FuncId, BlockId) {
    let sym = m.sym.intern(name);
    let fid = FuncId::new(m.functions.len() as u32);
    let mut fd = FunctionData::new(cid, sym, kind);
    fd.modifiers = Modifiers::PUBLIC.union(Modifiers::STATIC);
    if name == "func_main_0" {
        fd.role = erek_ir::FuncRole::ModuleInit;
    } else if name == "__erek_lifecycle_harness__" {
        fd.role = erek_ir::FuncRole::SyntheticHarness;
    }
    for i in 0..n_params {
        let pv = ValueId::new(m.values.len() as u32);
        m.values.push(Value {
            def: ValueDef::Param(i as u16),
            ty: Ty::Any,
        });
        fd.params.push(pv);
    }
    let bid = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    fd.blocks.push(bid);
    m.functions.push(fd);
    m.classes[cid.index()].methods.push(fid);
    (fid, bid)
}

fn push_op(m: &mut Module, bid: BlockId, op: Op, with_res: bool) -> (InstId, ValueId) {
    let iid = InstId::new(m.insts.len() as u32);
    let rv = (with_res || op.has_result()).then(|| {
        let v = ValueId::new(m.values.len() as u32);
        m.values.push(Value {
            def: ValueDef::Inst(iid),
            ty: Ty::Any,
        });
        v
    });
    m.insts.push(Inst {
        op,
        result: rv,
        block: bid,
        loc: None,
    });
    m.blocks[bid.index()].insts.push(iid);
    (iid, rv.unwrap_or(ValueId::new(0)))
}

fn get_global(m: &mut Module, bid: BlockId, name: Sym) -> ValueId {
    push_op(
        m,
        bid,
        Op::TryGetGlobal {
            name,
            default: None,
        },
        true,
    )
    .1
}

fn load_const(m: &mut Module, bid: BlockId, cid: ConstId) -> ValueId {
    push_op(m, bid, Op::LoadConst(cid), true).1
}

fn call_method(
    m: &mut Module,
    bid: BlockId,
    recv: ValueId,
    method: Sym,
    args: Vec<ValueId>,
    with_res: bool,
) -> (InstId, ValueId) {
    let (_, callee) = push_op(
        m,
        bid,
        Op::LoadProp {
            object: recv,
            name: method,
        },
        true,
    );
    push_op(
        m,
        bid,
        Op::Call {
            callee,
            this: Some(recv),
            args,
            kind: CallKind::Dynamic,
        },
        with_res,
    )
}

fn call_sink(m: &mut Module, bid: BlockId, sink_sym: Sym, arg: ValueId) -> InstId {
    let callee = get_global(m, bid, sink_sym);
    push_op(
        m,
        bid,
        Op::Call {
            callee,
            this: None,
            args: vec![arg],
            kind: CallKind::Direct,
        },
        false,
    )
    .0
}

fn build_rung2_problem<'m>(
    m: &'m Module,
    reg: &'m SummaryRegistry,
    cfg: &'m TaintConfig,
    mut pta_cfg: PtaConfig,
) -> (CallGraph, ModuleLinkTable, TaintProblem<'m>) {
    let links = ModuleLinkTable::build(m);
    let prop_stores = ClassPropStores::build(m);
    let rm = cfg
        .platform_model
        .as_ref()
        .map(|pm| std::sync::Arc::new(pm.build_reactive_model(m, &links)));
    let base_cg = match &rm {
        Some(r) => CallGraph::build_with_reactive(m, &links, r),
        None => CallGraph::build_with_links(m, &links),
    };
    if pta_cfg.reactive_model.is_none() {
        pta_cfg.reactive_model = rm.clone();
    }
    let PtaParts {
        graph: cg,
        tables,
        stats,
    } = analyze_with_links_and_roots(m, &links, &base_cg, &pta_cfg, None).into_parts();
    let oracle = Oracle::rung2(Rung2AliasOracle::new(m, tables, stats));
    let cg_box = Box::leak(Box::new(cg));
    let links_clone = links.clone();
    let prob = TaintProblem::new_with_indexed_and_reactive(
        m,
        Cow::Owned(links_clone),
        prop_stores,
        cg_box,
        oracle,
        reg,
        cfg,
        None,
        rm,
    );
    (cg_box.clone(), links, prob)
}

fn assert_dense_vs_sparse_equiv(m: &Module, cfg: &TaintConfig) -> (TaintReport, TaintReport) {
    let (dense, _) = run_taint_with_sparse_for_test(m, cfg, false);
    let (sparse, _) = run_taint_with_sparse_for_test(m, cfg, true);
    assert_eq!(
        sparse.hits.len(),
        dense.hits.len(),
        "hit count mismatch:\n  sparse={:?}\n  dense={:?}",
        sparse.hits,
        dense.hits
    );
    for (sh, dh) in sparse.hits.iter().zip(dense.hits.iter()) {
        assert_eq!(sh.sink, dh.sink);
        assert_eq!(sh.call, dh.call);
        assert_eq!(sh.position, dh.position);
        assert_eq!(sh.fact, dh.fact);
        assert!(!sh.path.is_empty());
    }
    (dense, sparse)
}

/// Suite 1: `SiteObserverPostings` exactness across `Named(prop)`, `bridged_peers`,
/// `GetLexVar` slot symbols, `AnyIndex`, `AnyDynamic`, empty `fields`, `StoreProp`
/// unfiltered postings, `Summary` `CallDirectObsSpec` param filtering, and exclusion
/// of non-summary `CALL_GAP` calls.
#[test]
fn site_observer_postings_partitions_props_lex_slots_bridged_peers_and_call_specs() {
    let (mut m, cid) = mk_esm_module("Lwave43/SitePostings;");
    let s_src = m.sym.intern("SRC_W43");
    let s_dyn_key = m.sym.intern("DYN_KEY_GLOBAL");
    let s_async_fetch = m.sym.intern("asyncFetchGap");
    let s_json = m.sym.intern("JSON");
    let s_stringify = m.sym.intern("stringify");
    let s_sink = m.sym.intern("sink_w43");
    let s_secret = m.sym.intern("secret");
    let s_idx0 = m.sym.intern("0");
    let s_box = m.sym.intern("box");
    let s_base_view = m.sym.intern("BaseView");
    let s_obs_cls = m.sym.intern("StateCell");
    let s_get = m.sym.intern("get");
    let s_set = m.sym.intern("set");
    let s_state = m.sym.intern("localState");
    let s_bstate = m.sym.intern("__localState");
    let s_rerender = m.sym.intern("rerender");
    let mut other_props = Vec::with_capacity(12);
    for i in 0..12 {
        other_props.push(m.sym.intern(&format!("other_{i}")));
    }
    let shape = m.consts.push_object([]);
    let c_empty = m.consts.push(Const::String(m.sym.intern("")));
    let c_idx0 = m.consts.push(Const::Int32(0));
    let c_idx1 = m.consts.push(Const::Int32(1));

    // Lexical closure reading slot 0 -> sink and slot 1 -> dead local.
    let (f_lex_cb, b_lex) = add_fn_in(&mut m, cid, "lex_reader_cb", FunctionKind::Arrow, 3);
    let (get_lex0_iid, v_lex0) = push_op(
        &mut m,
        b_lex,
        Op::GetLexVar {
            env: erek_ir::EnvBase::Current,
            level: 0,
            slot: 0,
            kind: LexEnvKind::Plain,
        },
        true,
    );
    let (get_lex1_iid, _) = push_op(
        &mut m,
        b_lex,
        Op::GetLexVar {
            env: erek_ir::EnvBase::Current,
            level: 0,
            slot: 1,
            kind: LexEnvKind::Plain,
        },
        true,
    );
    let _ = call_sink(&mut m, b_lex, s_sink, v_lex0);
    let _ = push_op(&mut m, b_lex, Op::Return { value: None }, false);

    // Async callback for `source_cb_edges` (creates a non-summary `CALL_GAP` call site!).
    let (f_src_cb, b_scb) = add_fn_in(&mut m, cid, "async_src_cb", FunctionKind::Arrow, 5);
    let p_scb_data = m.functions[f_src_cb.index()].params[4];
    let _ = call_sink(&mut m, b_scb, s_sink, p_scb_data);
    let _ = push_op(&mut m, b_scb, Op::Return { value: None }, false);

    // Reactive `BaseView` component with state `localState` <-> `__localState` bridged peers.
    let (f_v_ctor, b_vc) = add_fn_in(&mut m, cid, "Comp_ctor", FunctionKind::Constructor, 3);
    let p_vc_this = m.functions[f_v_ctor.index()].params[2];
    let v_obs = get_global(&mut m, b_vc, s_obs_cls);
    let v_e = load_const(&mut m, b_vc, c_empty);
    let (w_iid, v_wrap) = push_op(
        &mut m,
        b_vc,
        Op::Call {
            callee: v_obs,
            this: None,
            args: vec![v_e, p_vc_this],
            kind: CallKind::New,
        },
        true,
    );
    let (v_store_iid, _) = push_op(
        &mut m,
        b_vc,
        Op::StoreProp {
            object: p_vc_this,
            name: s_bstate,
            value: v_wrap,
        },
        false,
    );
    let _ = push_op(
        &mut m,
        b_vc,
        Op::Return {
            value: Some(p_vc_this),
        },
        false,
    );

    let (f_v_get, b_vg) = add_fn_in(&mut m, cid, "Comp_get_state", FunctionKind::Getter, 3);
    let p_vg_this = m.functions[f_v_get.index()].params[2];
    let (_, v_vg_w) = push_op(
        &mut m,
        b_vg,
        Op::LoadProp {
            object: p_vg_this,
            name: s_bstate,
        },
        true,
    );
    let (vg_get_iid, v_vg_val) = call_method(&mut m, b_vg, v_vg_w, s_get, Vec::new(), true);
    let _ = push_op(
        &mut m,
        b_vg,
        Op::Return {
            value: Some(v_vg_val),
        },
        false,
    );

    let (f_v_set, b_vs) = add_fn_in(&mut m, cid, "Comp_set_state", FunctionKind::Setter, 4);
    let p_vs_this = m.functions[f_v_set.index()].params[2];
    let p_vs_val = m.functions[f_v_set.index()].params[3];
    let (_, v_vs_w) = push_op(
        &mut m,
        b_vs,
        Op::LoadProp {
            object: p_vs_this,
            name: s_bstate,
        },
        true,
    );
    let (vs_set_iid, _) = call_method(&mut m, b_vs, v_vs_w, s_set, vec![p_vs_val], false);
    let _ = push_op(&mut m, b_vs, Op::Return { value: None }, false);

    let (f_v_rr, b_vrr) = add_fn_in(&mut m, cid, "Comp_rerender", FunctionKind::Function, 3);
    let p_vrr_this = m.functions[f_v_rr.index()].params[2];
    let (bridged_load_iid, v_rd_state) = push_op(
        &mut m,
        b_vrr,
        Op::LoadProp {
            object: p_vrr_this,
            name: s_state,
        },
        true,
    );
    let _ = call_sink(&mut m, b_vrr, s_sink, v_rd_state);
    let _ = push_op(&mut m, b_vrr, Op::Return { value: None }, false);

    let c_st_n = m.consts.push(Const::String(s_state));
    let c_st_g = m.consts.push(Const::MethodRef {
        func: f_v_get,
        kind: LitMethodKind::Getter,
    });
    let c_st_s = m.consts.push(Const::MethodRef {
        func: f_v_set,
        kind: LitMethodKind::Setter,
    });
    let c_rr_n = m.consts.push(Const::String(s_rerender));
    let c_rr_m = m.consts.push(Const::method_ref(f_v_rr));
    let c_cnt3 = m.consts.push(Const::Int32(3));
    let comp_members = m
        .consts
        .push_array(vec![c_st_n, c_st_g, c_st_n, c_st_s, c_rr_n, c_rr_m, c_cnt3]);

    // Reader helper invoked from `func_main_0` exercising multi-prop loads, `AnyIndex`,
    // `AnyDynamic`, `StoreProp`, `JSON.stringify(obj, unused_replacer)`, and non-summary `CALL_GAP`.
    let (f_reader, b_rd) = add_fn_in(&mut m, cid, "reader_helper", FunctionKind::Function, 6);
    let p_obj = m.functions[f_reader.index()].params[3];
    let p_replacer = m.functions[f_reader.index()].params[4];
    let p_gap_only = m.functions[f_reader.index()].params[5];

    let mut other_load_iids = Vec::with_capacity(other_props.len());
    for &op_sym in &other_props {
        let (liid, _) = push_op(
            &mut m,
            b_rd,
            Op::LoadProp {
                object: p_obj,
                name: op_sym,
            },
            true,
        );
        other_load_iids.push(liid);
    }
    let (load_secret_iid, v_sec) = push_op(
        &mut m,
        b_rd,
        Op::LoadProp {
            object: p_obj,
            name: s_secret,
        },
        true,
    );
    let (load_idx0_iid, v_idx0) = push_op(
        &mut m,
        b_rd,
        Op::LoadProp {
            object: p_obj,
            name: s_idx0,
        },
        true,
    );
    let v_i1 = load_const(&mut m, b_rd, c_idx1);
    let (load_prop_idx_iid, v_pidx) = push_op(
        &mut m,
        b_rd,
        Op::LoadPropIdx {
            object: p_obj,
            index: v_i1,
        },
        true,
    );
    let v_dyn_k = get_global(&mut m, b_rd, s_dyn_key);
    let (load_dyn_iid, v_pdyn) = push_op(
        &mut m,
        b_rd,
        Op::LoadPropDyn {
            object: p_obj,
            key: v_dyn_k,
        },
        true,
    );
    let (_, v_holder) = push_op(&mut m, b_rd, Op::AllocObject { shape }, true);
    let (store_val_iid, _) = push_op(
        &mut m,
        b_rd,
        Op::StoreProp {
            object: v_holder,
            name: s_box,
            value: p_obj,
        },
        false,
    );
    let v_json = get_global(&mut m, b_rd, s_json);
    let (stringify_iid, v_str) = call_method(
        &mut m,
        b_rd,
        v_json,
        s_stringify,
        vec![p_obj, p_replacer],
        true,
    );
    let (_, v_scb) = push_op(
        &mut m,
        b_rd,
        Op::DefineFunc {
            body: f_src_cb,
            env: erek_ir::EnvBase::Current,
            captures: Vec::new(),
            length: 2,
        },
        true,
    );
    let v_fetch_cal = get_global(&mut m, b_rd, s_async_fetch);
    let (gap_nonsum_call_iid, _) = push_op(
        &mut m,
        b_rd,
        Op::Call {
            callee: v_fetch_cal,
            this: None,
            args: vec![p_gap_only, v_scb],
            kind: CallKind::Direct,
        },
        true,
    );
    let _ = call_sink(&mut m, b_rd, s_sink, v_sec);
    let _ = call_sink(&mut m, b_rd, s_sink, v_idx0);
    let _ = call_sink(&mut m, b_rd, s_sink, v_pidx);
    let _ = call_sink(&mut m, b_rd, s_sink, v_pdyn);
    let _ = call_sink(&mut m, b_rd, s_sink, v_str);
    let _ = push_op(&mut m, b_rd, Op::Return { value: None }, false);

    // `func_main_0`: allocates `v_obj`, `v_replacer`, `v_gap_only`, `NewLexEnv`, and `Comp`.
    let (_, b_main) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    let (env_iid, _) = push_op(
        &mut m,
        b_main,
        Op::NewLexEnv {
            parent: erek_ir::EnvBase::Current,
            num_vars: 2,
            kind: LexEnvKind::Plain,
        },
        false,
    );
    let v_taint = get_global(&mut m, b_main, s_src);
    let _ = push_op(
        &mut m,
        b_main,
        Op::PutLexVar {
            env: erek_ir::EnvBase::Current,
            level: 0,
            slot: 0,
            value: v_taint,
            kind: LexEnvKind::Plain,
        },
        false,
    );
    let (_, v_lex_fn) = push_op(
        &mut m,
        b_main,
        Op::DefineFunc {
            body: f_lex_cb,
            env: erek_ir::EnvBase::Current,
            captures: Vec::new(),
            length: 0,
        },
        true,
    );
    let _ = push_op(
        &mut m,
        b_main,
        Op::Call {
            callee: v_lex_fn,
            this: None,
            args: Vec::new(),
            kind: CallKind::Direct,
        },
        false,
    );

    let (alloc_obj_iid, v_obj) = push_op(&mut m, b_main, Op::AllocObject { shape }, true);
    let (alloc_replacer_iid, v_replacer) = push_op(&mut m, b_main, Op::AllocObject { shape }, true);
    let (alloc_gap_only_iid, v_gap_only) = push_op(&mut m, b_main, Op::AllocObject { shape }, true);
    let _ = push_op(
        &mut m,
        b_main,
        Op::StoreProp {
            object: v_obj,
            name: s_secret,
            value: v_taint,
        },
        false,
    );
    let v_i0 = load_const(&mut m, b_main, c_idx0);
    let _ = push_op(
        &mut m,
        b_main,
        Op::StorePropIdx {
            object: v_obj,
            index: v_i0,
            value: v_taint,
        },
        false,
    );
    let (_, v_rd_fn) = push_op(
        &mut m,
        b_main,
        Op::DefineFunc {
            body: f_reader,
            env: erek_ir::EnvBase::Current,
            captures: Vec::new(),
            length: 3,
        },
        true,
    );
    let _ = push_op(
        &mut m,
        b_main,
        Op::Call {
            callee: v_rd_fn,
            this: None,
            args: vec![v_obj, v_replacer, v_gap_only],
            kind: CallKind::Direct,
        },
        false,
    );

    let v_vp = get_global(&mut m, b_main, s_base_view);
    let (_, v_comp_cls) = push_op(
        &mut m,
        b_main,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: f_v_ctor,
            heritage: Some(v_vp),
            members: comp_members,
            member_attrs: Vec::new(),
            count: 3,
        })),
        true,
    );
    let (comp_new_iid, v_comp) = push_op(
        &mut m,
        b_main,
        Op::Call {
            callee: v_comp_cls,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
        true,
    );
    let _ = push_op(
        &mut m,
        b_main,
        Op::StoreProp {
            object: v_comp,
            name: s_state,
            value: v_taint,
        },
        false,
    );
    let _ = call_method(&mut m, b_main, v_comp, s_rerender, Vec::new(), false);
    let _ = push_op(&mut m, b_main, Op::Return { value: None }, false);

    let model = crate::platform::test_support::TestHostModel::new()
        .with_reactive_model(move |_m, _links, rm| {
            rm.wrapper_calls.insert(
                w_iid,
                crate::platform::test_support::observed_wrapper_site(f_v_ctor, Some(v_e)),
            );
        })
        .with_taint(move |_ctx, idx| {
            idx.wrapper_sites.insert(w_iid);
            idx.wrapper_val_sites.extend([v_wrap, v_vg_w, v_vs_w]);
            idx.wrapper_init_args.insert(w_iid, v_e);
            idx.wrapper_owner_props.insert(
                w_iid,
                vec![
                    WrapperOwnerProp::new(v_store_iid, p_vc_this, s_bstate),
                    WrapperOwnerProp::new(v_store_iid, p_vc_this, s_state),
                ],
            );
            idx.wrapper_get_calls.insert(vg_get_iid, v_vg_w);
            idx.wrapper_set_calls
                .insert(vs_set_iid, WrapperSetCall::new(v_vs_w, p_vs_val));
        })
        .into_arc();

    let cfg = TaintConfig {
        sources: vec![
            SourceSpec::GlobalLoad {
                name: "SRC_W43".to_owned(),
            },
            SourceSpec::CallReturn {
                name: "asyncFetchGap".to_owned(),
            },
        ],
        sinks: vec![SinkSpec::Call {
            name: "sink_w43".to_owned(),
        }],
        lifecycle_harness: false,
        platform_model: Some(model),
        ..TaintConfig::default()
    };

    let reg = SummaryRegistry::with_builtins();
    let (_, _, prob) = build_rung2_problem(&m, &reg, &cfg, PtaConfig::default());
    // Force `ChannelObserverIndex` build and verify exact bucket partitioning + `CallDirectObsSpec`.
    let probe_fact = Fact::of(TaintFact {
        base: TaintBase::Heap(HeapKey::weak(alloc_obj_iid)),
        fields: FieldChain::new().pushed(FieldKey::Named(s_secret), 8),
    });
    let _ = prob.classify_global_publication(&m, alloc_obj_iid, FactId(1), &probe_fact);
    {
        let fidx_borrow = prob.func_sparse_index.borrow();
        let rd_fidx = fidx_borrow[f_reader.index()]
            .as_deref()
            .expect("reader FuncSparseIndex built");
        let str_spec = rd_fidx.call_info[&stringify_iid].direct_obs;
        assert!(str_spec.has_direct_call_obs);
        assert!(!str_spec.check_callee);
        assert!(str_spec.uses_arg(0));
        assert!(
            !str_spec.uses_arg(1),
            "JSON.stringify spec must not index unused replacer arg 1"
        );
        let gap_spec = rd_fidx.call_info[&gap_nonsum_call_iid].direct_obs;
        assert!(
            !gap_spec.has_direct_call_obs,
            "non-summary CALL_GAP call must have has_direct_call_obs == false"
        );

        let idx_ref = prob.channel_observer_index.borrow();
        let idx = idx_ref.as_ref().expect("ChannelObserverIndex built");

        // 1. Unused summary arg 1 (`alloc_replacer_iid`) and non-summary `CALL_GAP` arg (`alloc_gap_only_iid`)
        //    have zero entries in `heap_by_site`!
        assert!(
            !idx.heap_by_site.contains_key(&alloc_replacer_iid),
            "unreferenced summary arg must not pollute heap_by_site"
        );
        assert!(
            !idx.heap_by_site.contains_key(&alloc_gap_only_iid),
            "non-summary CALL_GAP arg must not pollute heap_by_site"
        );

        // 2. `alloc_obj_iid` partitions `secret` from all 12 `other_*` `LoadProp`s, places
        //    `LoadPropIdx` + `LoadPropDyn` in `dyn_wildcards`, and `StoreProp` + `JSON.stringify` in `unfiltered`.
        let sp_obj = &idx.heap_by_site[&alloc_obj_iid];
        let sec_iids: Vec<InstId> = sp_obj.by_prop[&s_secret]
            .items
            .iter()
            .map(|&(_, i)| i)
            .collect();
        assert_eq!(sec_iids, vec![load_secret_iid]);
        for (&op_sym, &op_iid) in other_props.iter().zip(&other_load_iids) {
            let bucket_iids: Vec<InstId> = sp_obj.by_prop[&op_sym]
                .items
                .iter()
                .map(|&(_, i)| i)
                .collect();
            assert_eq!(bucket_iids, vec![op_iid]);
            assert!(!sec_iids.contains(&op_iid));
        }
        let dyn_iids: Vec<InstId> = sp_obj.dyn_wildcards.items.iter().map(|&(_, i)| i).collect();
        assert!(dyn_iids.contains(&load_prop_idx_iid));
        assert!(dyn_iids.contains(&load_dyn_iid));
        let unfilt_iids: Vec<InstId> = sp_obj.unfiltered.items.iter().map(|&(_, i)| i).collect();
        assert!(unfilt_iids.contains(&store_val_iid));
        assert!(unfilt_iids.contains(&stringify_iid));
        let any_idx_iids: Vec<InstId> = sp_obj
            .any_index_readers
            .items
            .iter()
            .map(|&(_, i)| i)
            .collect();
        assert!(any_idx_iids.contains(&load_idx0_iid));
        assert!(any_idx_iids.contains(&load_prop_idx_iid));
        assert!(!any_idx_iids.contains(&load_secret_iid));

        // 3. `env_iid` partitions `lex_slot_sym(0)` vs `lex_slot_sym(1)` and excludes synthetic slots from `any_index_readers`.
        let sp_env = &idx.heap_by_site[&env_iid];
        let s0_iids: Vec<InstId> = sp_env.by_prop[&lex_slot_sym(0)]
            .items
            .iter()
            .map(|&(_, i)| i)
            .collect();
        let s1_iids: Vec<InstId> = sp_env.by_prop[&lex_slot_sym(1)]
            .items
            .iter()
            .map(|&(_, i)| i)
            .collect();
        assert_eq!(s0_iids, vec![get_lex0_iid]);
        assert_eq!(s1_iids, vec![get_lex1_iid]);
        assert!(sp_env.any_index_readers.is_empty());

        // 4. `comp_new_iid` indexes `bridged_load_iid` under BOTH `s_state` and `s_bstate` via `bridged_peers`!
        let sp_comp = &idx.heap_by_site[&comp_new_iid];
        assert!(
            sp_comp.by_prop[&s_state]
                .items
                .iter()
                .any(|&(_, i)| i == bridged_load_iid)
        );
        assert!(
            sp_comp.by_prop[&s_bstate]
                .items
                .iter()
                .any(|&(_, i)| i == bridged_load_iid)
        );
    }

    // End-to-end dense-vs-sparse equivalence (triggers the `<= 64` active funcs exhaustive debug oracle!).
    let (dense, sparse) = assert_dense_vs_sparse_equiv(&m, &cfg);
    assert!(
        dense.hits.len() >= 6,
        "expected >= 6 hits across secret, idx0, prop_idx, dyn, stringify, lex0, bridged state; got {}",
        dense.hits.len()
    );
    assert_eq!(sparse.hits.len(), dense.hits.len());
}

/// Suite 2: Overflow `uc_roots.len() = 260 > 255` wildcard projection factoring
/// (`case3_proj_scope_for_pid` returning `OVERFLOW_CASE3_PUB_TAG` `ProjCase3Base`
/// instead of `None`) and `case3_base_pids` unconditional memoization.
#[test]
fn overflow_260_user_call_roots_factors_proj_case3_base_and_memoizes_base_pids() {
    let (mut m, cid) = mk_esm_module("Lwave43/OverflowProj260;");
    let s_src = m.sym.intern("SRC_OVERFLOW_PROJ");
    let s_unk_global = m.sym.intern("EXTERNAL_STORE_HOOK");
    let s_secret = m.sym.intern("secret");
    let s_sink = m.sym.intern("sink_overflow_proj");
    let shape = m.consts.push_object([]);

    // Shared publisher helper reached from all 260 `UserCall` roots: allocates an object,
    // stores `param -> obj.secret`, and passes `obj` to an unknown external hook so
    // `site_may_reach_unknown(alloc_iid)` + `LocalSiteEscape::Escapes` triggers wildcard projection!
    let (f_pub, b_pub) = add_fn_in(
        &mut m,
        cid,
        "shared_heap_pub_260",
        FunctionKind::Function,
        4,
    );
    let p_pub_val = m.functions[f_pub.index()].params[3];
    let (alloc_iid, v_obj) = push_op(&mut m, b_pub, Op::AllocObject { shape }, true);
    let (pub_store_iid, _) = push_op(
        &mut m,
        b_pub,
        Op::StoreProp {
            object: v_obj,
            name: s_secret,
            value: p_pub_val,
        },
        false,
    );
    let v_hook = get_global(&mut m, b_pub, s_unk_global);
    let _ = push_op(
        &mut m,
        b_pub,
        Op::Call {
            callee: v_hook,
            this: None,
            args: vec![v_obj],
            kind: CallKind::Direct,
        },
        false,
    );
    let _ = push_op(&mut m, b_pub, Op::Return { value: None }, false);

    // Reader helper under the 260th root reading `(EXTERNAL_STORE_HOOK()).secret` -> `sink_overflow_proj`.
    let (f_reader, b_rd) = add_fn_in(&mut m, cid, "unk_reader_259", FunctionKind::Function, 3);
    let v_hook_rd = get_global(&mut m, b_rd, s_unk_global);
    let (_, v_unk_obj) = push_op(
        &mut m,
        b_rd,
        Op::Call {
            callee: v_hook_rd,
            this: None,
            args: Vec::new(),
            kind: CallKind::Direct,
        },
        true,
    );
    let (_, v_got) = push_op(
        &mut m,
        b_rd,
        Op::LoadProp {
            object: v_unk_obj,
            name: s_secret,
        },
        true,
    );
    let _ = call_sink(&mut m, b_rd, s_sink, v_got);
    let _ = push_op(&mut m, b_rd, Op::Return { value: None }, false);

    let mut wrappers = Vec::with_capacity(260);
    for i in 0..260 {
        let (fw, bw) = add_fn_in(
            &mut m,
            cid,
            &format!("ov_wrap_{i}"),
            FunctionKind::Function,
            4,
        );
        let pw = m.functions[fw.index()].params[3];
        let (_, vf_pub) = push_op(
            &mut m,
            bw,
            Op::DefineFunc {
                body: f_pub,
                env: erek_ir::EnvBase::Current,
                captures: Vec::new(),
                length: 1,
            },
            true,
        );
        let _ = push_op(
            &mut m,
            bw,
            Op::Call {
                callee: vf_pub,
                this: None,
                args: vec![pw],
                kind: CallKind::Direct,
            },
            false,
        );
        if i == 259 {
            let (_, vf_rd) = push_op(
                &mut m,
                bw,
                Op::DefineFunc {
                    body: f_reader,
                    env: erek_ir::EnvBase::Current,
                    captures: Vec::new(),
                    length: 0,
                },
                true,
            );
            let _ = push_op(
                &mut m,
                bw,
                Op::Call {
                    callee: vf_rd,
                    this: None,
                    args: Vec::new(),
                    kind: CallKind::Direct,
                },
                false,
            );
        }
        let _ = push_op(&mut m, bw, Op::Return { value: None }, false);
        wrappers.push(fw);
    }

    let (_, b_main) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    let c_zero = m.consts.push(Const::Int32(0));
    let v_clean = load_const(&mut m, b_main, c_zero);
    let v_taint = get_global(&mut m, b_main, s_src);
    let mut root_calls = Vec::with_capacity(260);
    for (i, &fw) in wrappers.iter().enumerate() {
        let (_, vfw) = push_op(
            &mut m,
            b_main,
            Op::DefineFunc {
                body: fw,
                env: erek_ir::EnvBase::Current,
                captures: Vec::new(),
                length: 1,
            },
            true,
        );
        let arg = if i == 259 { v_taint } else { v_clean };
        let (rc_iid, _) = push_op(
            &mut m,
            b_main,
            Op::Call {
                callee: vfw,
                this: None,
                args: vec![arg],
                kind: CallKind::Direct,
            },
            false,
        );
        root_calls.push(rc_iid);
    }
    let _ = push_op(&mut m, b_main, Op::Return { value: None }, false);

    let cfg = TaintConfig {
        sources: vec![SourceSpec::GlobalLoad {
            name: "SRC_OVERFLOW_PROJ".to_owned(),
        }],
        sinks: vec![SinkSpec::Call {
            name: "sink_overflow_proj".to_owned(),
        }],
        lifecycle_harness: false,
        ..TaintConfig::default()
    };

    let reg = SummaryRegistry::with_builtins();
    let (_, _, prob) = build_rung2_problem(&m, &reg, &cfg, PtaConfig::default());
    let heap_fact = Fact::of(TaintFact {
        base: TaintBase::Heap(HeapKey::weak(alloc_iid)),
        fields: FieldChain::new().pushed(FieldKey::Named(s_secret), 8),
    });

    // Activate all 260 roots so `active_cnt == 260 > 255`:
    for &rc in &root_calls[..255] {
        prob.note_tainted_call_entry(rc);
    }
    let pub_sk_255 = prob
        .classify_global_publication(&m, pub_store_iid, FactId(7), &heap_fact)
        .expect("pub scope at 255 active roots");
    let bp_255 = {
        let idx_ref = prob.channel_observer_index.borrow();
        let idx = idx_ref.as_ref().expect("ChannelObserverIndex built");
        let pub_pid = idx.profile_of_func[f_pub.index()];
        assert_eq!(idx.pid_user_call_roots[&pub_pid].len(), 260);
        let first = idx.case3_base_pids(pub_pid).expect("base pids at 255");
        let second = idx
            .case3_base_pids(pub_pid)
            .expect("memoized base pids at 255");
        assert!(
            Rc::ptr_eq(&first, &second),
            "case3_base_pids must hit case3_base_pids_memo even when uc_roots.len() > 255"
        );
        first
    };

    for &rc in &root_calls[255..] {
        prob.note_tainted_call_entry(rc);
    }
    let pub_sk_260 = prob
        .classify_global_publication(&m, pub_store_iid, FactId(7), &heap_fact)
        .expect("pub scope at 260 active roots");
    assert_ne!(pub_sk_255, pub_sk_260);

    {
        let idx_ref = prob.channel_observer_index.borrow();
        let idx = idx_ref.as_ref().expect("ChannelObserverIndex built");
        let pub_pid = idx.profile_of_func[f_pub.index()];
        let bp_260_a = idx.case3_base_pids(pub_pid).expect("base pids at 260");
        let bp_260_b = idx
            .case3_base_pids(pub_pid)
            .expect("memoized base pids at 260");
        assert!(Rc::ptr_eq(&bp_260_a, &bp_260_b));
        assert!(!Rc::ptr_eq(&bp_255, &bp_260_a));

        let c3_proj_sk = idx
            .case3_proj_scope_for_pid(pub_pid, true)
            .expect("case3_proj_scope_for_pid must intern overflow ProjCase3Base instead of None");
        assert_eq!(c3_proj_sk & 0xF000_0000, OVERFLOW_CASE3_PUB_TAG);
        assert_eq!(
            idx.decode_scope_key(c3_proj_sk),
            Some(DecodedScopeKey::ProjCase3Base { pub_pid })
        );
    }

    let mut projs = Vec::new();
    prob.collect_global_channel_projections(
        &m,
        pub_store_iid,
        pub_sk_260,
        FactId(7),
        &heap_fact,
        &mut projs,
    );
    assert_eq!(
        projs.len(),
        1,
        "overflow uc_roots must emit 1 factored ProjCase3Base projection instead of 260 per-root publications"
    );

    let (dense, sparse) = assert_dense_vs_sparse_equiv(&m, &cfg);
    assert_eq!(dense.hits.len(), 1);
    assert_eq!(sparse.hits.len(), 1);
}

/// Suite 3: Shared `#println(msg, tag)` logger helper with `320` balanced multi-step
/// callers (`320 * 16 > 4,096` edges), an early caller with tainted `arg 1` (`tag`) +
/// unrelated live tainted local, and a late `Zero`-anchored seed caller recovers the
/// full multi-step seed-to-sink path instead of `path_len == 1` fallback or wrong caller.
#[test]
fn logger_helper_with_many_balanced_callers_reconstructs_full_seed_to_sink_path() {
    let (mut m, cid) = mk_esm_module("Lwave43/LoggerReplay;");
    let s_src_true = m.sym.intern("SRC_LOGGER_MSG");
    let s_src_decoy = m.sym.intern("SRC_DECOY_TAG");
    let s_sink = m.sym.intern("sink_logger_out");
    let c_one = m.consts.push(Const::Int32(1));
    let c_clean = m.consts.push(Const::String(m.sym.intern("ok")));

    // Shared `#println(msg, tag)`: only `msg` (`params[3]`) flows to `sink_logger_out`.
    let (f_logger, b_log) = add_fn_in(&mut m, cid, "#println", FunctionKind::Function, 5);
    let p_msg = m.functions[f_logger.index()].params[3];
    let v_log_c = load_const(&mut m, b_log, c_one);
    let (_, v_fmt) = push_op(
        &mut m,
        b_log,
        Op::BinaryOp {
            op: BinOp::Add,
            lhs: p_msg,
            rhs: v_log_c,
        },
        true,
    );
    let sink_iid = call_sink(&mut m, b_log, s_sink, v_fmt);
    let _ = push_op(&mut m, b_log, Op::Return { value: None }, false);

    // Caller 0 (decoy caller, registered FIRST): holds an unrelated live tainted local `v_unrel`
    // AND passes tainted `v_decoy_tag` as `arg 1` (`tag`) while passing CLEAN `c_clean` as `arg 0` (`msg`)!
    let (f_decoy, b_dec) = add_fn_in(&mut m, cid, "decoy_caller_0", FunctionKind::Function, 3);
    let v_decoy_tag = get_global(&mut m, b_dec, s_src_decoy);
    let (_, v_unrel) = push_op(
        &mut m,
        b_dec,
        Op::BinaryOp {
            op: BinOp::Add,
            lhs: v_decoy_tag,
            rhs: v_decoy_tag,
        },
        true,
    );
    let v_clean_msg = load_const(&mut m, b_dec, c_clean);
    let (_, vf_log_dec) = push_op(
        &mut m,
        b_dec,
        Op::DefineFunc {
            body: f_logger,
            env: erek_ir::EnvBase::Current,
            captures: Vec::new(),
            length: 2,
        },
        true,
    );
    let _ = push_op(
        &mut m,
        b_dec,
        Op::Call {
            callee: vf_log_dec,
            this: None,
            args: vec![v_clean_msg, v_decoy_tag],
            kind: CallKind::Direct,
        },
        false,
    );
    // Keep `v_unrel` live across the call site!
    let _ = push_op(
        &mut m,
        b_dec,
        Op::Return {
            value: Some(v_unrel),
        },
        false,
    );

    // 320 balanced intermediate callers (`mid_0 .. mid_319`), each transforming its formal
    // parameter across 16 `BinaryOp::Add` steps (`320 * 16 = 5,120 > 4,096` parent cap!) before
    // calling `#println(cur, clean_tag)`.
    let mut mid_funcs = Vec::with_capacity(320);
    for i in 0..320 {
        let (fm, bm) = add_fn_in(
            &mut m,
            cid,
            &format!("balanced_mid_{i}"),
            FunctionKind::Function,
            4,
        );
        let mut cur = m.functions[fm.index()].params[3];
        let v_step = load_const(&mut m, bm, c_one);
        for _ in 0..16 {
            cur = push_op(
                &mut m,
                bm,
                Op::BinaryOp {
                    op: BinOp::Add,
                    lhs: cur,
                    rhs: v_step,
                },
                true,
            )
            .1;
        }
        let v_tag = load_const(&mut m, bm, c_clean);
        let (_, vf_log) = push_op(
            &mut m,
            bm,
            Op::DefineFunc {
                body: f_logger,
                env: erek_ir::EnvBase::Current,
                captures: Vec::new(),
                length: 2,
            },
            true,
        );
        let _ = push_op(
            &mut m,
            bm,
            Op::Call {
                callee: vf_log,
                this: None,
                args: vec![cur, v_tag],
                kind: CallKind::Direct,
            },
            false,
        );
        let _ = push_op(&mut m, bm, Op::Return { value: None }, false);
        mid_funcs.push(fm);
    }

    // Late `Zero`-anchored seed caller (`func_main_0`), registered LAST so its direct call
    // to `#println` comes AFTER `decoy_caller_0` and all `320` balanced callers in `callers_of(#println)`!
    let (f_main, b_main) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    let (_, vf_dec) = push_op(
        &mut m,
        b_main,
        Op::DefineFunc {
            body: f_decoy,
            env: erek_ir::EnvBase::Current,
            captures: Vec::new(),
            length: 0,
        },
        true,
    );
    let _ = push_op(
        &mut m,
        b_main,
        Op::Call {
            callee: vf_dec,
            this: None,
            args: Vec::new(),
            kind: CallKind::Direct,
        },
        true,
    );
    let (seed_src_iid, v_seed_src) = push_op(
        &mut m,
        b_main,
        Op::TryGetGlobal {
            name: s_src_true,
            default: None,
        },
        true,
    );
    let v_one_m = load_const(&mut m, b_main, c_one);
    let (_, v_s1) = push_op(
        &mut m,
        b_main,
        Op::BinaryOp {
            op: BinOp::Add,
            lhs: v_seed_src,
            rhs: v_one_m,
        },
        true,
    );
    let (_, v_s2) = push_op(
        &mut m,
        b_main,
        Op::BinaryOp {
            op: BinOp::Add,
            lhs: v_s1,
            rhs: v_one_m,
        },
        true,
    );
    for &fm in &mid_funcs {
        let (_, vfm) = push_op(
            &mut m,
            b_main,
            Op::DefineFunc {
                body: fm,
                env: erek_ir::EnvBase::Current,
                captures: Vec::new(),
                length: 1,
            },
            true,
        );
        let _ = push_op(
            &mut m,
            b_main,
            Op::Call {
                callee: vfm,
                this: None,
                args: vec![v_s2],
                kind: CallKind::Direct,
            },
            false,
        );
    }
    let v_main_tag = load_const(&mut m, b_main, c_clean);
    let (_, vf_log_main) = push_op(
        &mut m,
        b_main,
        Op::DefineFunc {
            body: f_logger,
            env: erek_ir::EnvBase::Current,
            captures: Vec::new(),
            length: 2,
        },
        true,
    );
    let _ = push_op(
        &mut m,
        b_main,
        Op::Call {
            callee: vf_log_main,
            this: None,
            args: vec![v_s2, v_main_tag],
            kind: CallKind::Direct,
        },
        false,
    );
    let _ = push_op(&mut m, b_main, Op::Return { value: None }, false);

    let cfg = TaintConfig {
        sources: vec![
            SourceSpec::GlobalLoad {
                name: "SRC_LOGGER_MSG".to_owned(),
            },
            SourceSpec::GlobalLoad {
                name: "SRC_DECOY_TAG".to_owned(),
            },
        ],
        sinks: vec![SinkSpec::Call {
            name: "sink_logger_out".to_owned(),
        }],
        lifecycle_harness: false,
        ..TaintConfig::default()
    };

    let rep = run_taint(&m, &cfg);
    assert_eq!(rep.hits.len(), 1);
    let hit = &rep.hits[0];
    assert_eq!(hit.call, sink_iid);
    assert_eq!(
        hit.seed.0, f_main,
        "reconstruct_path must trace back to Zero-anchored seed function f_main (not decoy_caller_0 or fallback)"
    );
    assert_eq!(
        hit.path.first().map(|s| s.inst),
        Some(seed_src_iid),
        "reconstruct_path must start at TryGetGlobal source instruction instead of path_len == 1 fallback"
    );
    assert!(
        hit.path.len() >= 6,
        "expected full multi-step seed-to-sink path (len >= 6), got len {} ({:?})",
        hit.path.len(),
        hit.path
    );
    assert_eq!(hit.path.last().map(|s| s.inst), Some(sink_iid));
}

/// Suite 4 (Wave 44): `fact_allowed_enter_roots_id` + `resolve_3c_proj_batch` /
/// `resolve_hpub_proj_batch` `ProjRootBatch::pids_bits` reuse across `Global`,
/// `ModuleVar`, and `Heap(Site)` with selective harness root filtering
/// (`allowed.len() < idx.harness_roots.len()`), `ProjRootBatch` uniform vs mixed
/// `min_pos` / `max_pos` `batch_eff_pos_for_pid` parity, `for_each_in_bitset` parity,
/// and empty-postings fast return.
#[test]
fn wave44_harness_proj_batch_memo_across_bases_and_min_max_pos_parity() {
    let (mut m, cid0) = mk_esm_module("Lwave44/ModA;");
    let d_mod_b = m.sym.intern("Lwave44/ModB;");
    let cid1 = ClassId::new(m.classes.len() as u32);
    let s_exp = m.sym.intern("expSlot0");
    if let Some(erek_ir::ModuleRecordKind::Esm(esm)) =
        m.module_records.get_mut(0).map(|r| &mut r.kind)
    {
        esm.exports.push(ExportDecl::Local {
            export_name: s_exp,
            local_name: s_exp,
        });
    }
    let mut c1 = ClassData::new(d_mod_b, d_mod_b);
    c1.role = erek_ir::ClassRole::ModuleRecord;
    m.classes.push(c1);
    m.add_module_record(erek_ir::ModuleRecord {
        name: d_mod_b,
        owner_class: Some(cid1),
        entry_func: None,
        kind: erek_ir::ModuleRecordKind::Esm(EsModule::default()),
    });

    let s_src = m.sym.intern("SRC_W44");
    let s_glob = m.sym.intern("G_W44");
    let s_glob_obj = m.sym.intern("G_OBJ_W44");
    let s_unread_glob = m.sym.intern("G_UNREAD_W44");
    let s_prop = m.sym.intern("payload");
    let s_sink = m.sym.intern("sink_w44");
    let shape = m.consts.push_object([]);

    // Entry 0 (`cid0`): publishes `Global(G_W44)`, `ModuleVar(cid0, 0)`, `Heap(alloc_iid).[payload]`,
    // and unread `Global(G_UNREAD_W44)`.
    let (f_e0, b_e0) = add_fn_in(&mut m, cid0, "entry0_pub", FunctionKind::Function, 3);
    let v_src = get_global(&mut m, b_e0, s_src);
    let _ = push_op(
        &mut m,
        b_e0,
        Op::StoreGlobal {
            name: s_glob,
            value: v_src,
        },
        false,
    );
    let _ = push_op(
        &mut m,
        b_e0,
        Op::StoreGlobal {
            name: s_unread_glob,
            value: v_src,
        },
        false,
    );
    let _ = push_op(
        &mut m,
        b_e0,
        Op::StoreModuleVar {
            index: 0,
            value: v_src,
        },
        false,
    );
    let (alloc_iid, v_obj) = push_op(&mut m, b_e0, Op::AllocObject { shape }, true);
    let _ = push_op(
        &mut m,
        b_e0,
        Op::StoreProp {
            object: v_obj,
            name: s_prop,
            value: v_src,
        },
        false,
    );
    let _ = push_op(
        &mut m,
        b_e0,
        Op::StoreGlobal {
            name: s_glob_obj,
            value: v_obj,
        },
        false,
    );
    let _ = push_op(&mut m, b_e0, Op::Return { value: None }, false);

    // Entry 1 (`cid0`): reads `ModuleVar(cid0, 0)` and `G_OBJ_W44.payload` -> `sink_w44`.
    let (f_e1, b_e1) = add_fn_in(
        &mut m,
        cid0,
        "entry1_mod_heap_rd",
        FunctionKind::Function,
        3,
    );
    let (_, v_mv) = push_op(
        &mut m,
        b_e1,
        Op::LoadModuleVar {
            index: 0,
            kind: ModuleVarKind::Local,
        },
        true,
    );
    let _ = call_sink(&mut m, b_e1, s_sink, v_mv);
    let v_go = get_global(&mut m, b_e1, s_glob_obj);
    let (_, v_pay) = push_op(
        &mut m,
        b_e1,
        Op::LoadProp {
            object: v_go,
            name: s_prop,
        },
        true,
    );
    let _ = call_sink(&mut m, b_e1, s_sink, v_pay);
    let _ = push_op(&mut m, b_e1, Op::Return { value: None }, false);

    // Entry 2 (`cid1`, isolated module): only reads `G_W44` -> `sink_w44` (never touches `cid0` `ModuleVar` or `alloc_iid`!).
    let (f_e2, b_e2) = add_fn_in(
        &mut m,
        cid1,
        "entry2_isolated_modb",
        FunctionKind::Function,
        3,
    );
    let v_g2 = get_global(&mut m, b_e2, s_glob);
    let _ = call_sink(&mut m, b_e2, s_sink, v_g2);
    let _ = push_op(&mut m, b_e2, Op::Return { value: None }, false);

    // Post-entry callbacks (`POST_ENTRY_POS`) in `cid1`: neither reads `ModuleVar(cid0, 0)`!
    let (f_post1, b_p1) = add_fn_in(&mut m, cid1, "post_cb_1", FunctionKind::Function, 3);
    let v_gp1 = get_global(&mut m, b_p1, s_glob);
    let _ = call_sink(&mut m, b_p1, s_sink, v_gp1);
    let _ = push_op(&mut m, b_p1, Op::Return { value: None }, false);

    let (f_post2, b_p2) = add_fn_in(&mut m, cid1, "post_cb_2", FunctionKind::Function, 3);
    let v_gp2 = get_global(&mut m, b_p2, s_glob);
    let _ = call_sink(&mut m, b_p2, s_sink, v_gp2);
    let _ = push_op(&mut m, b_p2, Op::Return { value: None }, false);

    // Synthetic `__erek_lifecycle_harness__`: acyclic `h_entry` (`f_e0` at pos 0, `f_e1` at pos 1,
    // `f_e2` at pos 2) followed by loop `h_loop` (`f_post1`, `f_post2` at `POST_ENTRY_POS`).
    let (h_fid, h_entry) = add_fn_in(
        &mut m,
        cid0,
        "__erek_lifecycle_harness__",
        FunctionKind::Function,
        3,
    );
    let h_loop = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    m.functions[h_fid.index()].blocks.push(h_loop);

    let mut entry_calls = Vec::new();
    for &tfn in &[f_e0, f_e1, f_e2] {
        let (_, vf) = push_op(
            &mut m,
            h_entry,
            Op::DefineFunc {
                body: tfn,
                env: erek_ir::EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
            true,
        );
        let (hc, _) = push_op(
            &mut m,
            h_entry,
            Op::Call {
                callee: vf,
                this: None,
                args: Vec::new(),
                kind: CallKind::Direct,
            },
            false,
        );
        entry_calls.push(hc);
    }
    let _ = push_op(&mut m, h_entry, Op::Branch { dest: h_loop }, false);
    m.blocks[h_loop.index()].preds.push(Edge {
        from: h_entry,
        kind: EdgeKind::Normal,
    });

    for &pfn in &[f_post1, f_post2] {
        let (_, vf) = push_op(
            &mut m,
            h_loop,
            Op::DefineFunc {
                body: pfn,
                env: erek_ir::EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
            true,
        );
        let _ = push_op(
            &mut m,
            h_loop,
            Op::Call {
                callee: vf,
                this: None,
                args: Vec::new(),
                kind: CallKind::Direct,
            },
            false,
        );
    }
    let _ = push_op(&mut m, h_loop, Op::Branch { dest: h_loop }, false);
    m.blocks[h_loop.index()].preds.push(Edge {
        from: h_loop,
        kind: EdgeKind::Normal,
    });

    let cfg = TaintConfig {
        lifecycle_harness: false,
        sources: vec![SourceSpec::GlobalLoad {
            name: "SRC_W44".to_owned(),
        }],
        sinks: vec![SinkSpec::Call {
            name: "sink_w44".to_owned(),
        }],
        ..TaintConfig::default()
    };

    let links = ModuleLinkTable::build(&m);
    let prop_stores = ClassPropStores::build(&m);
    let base_cg = CallGraph::build_with_links(&m, &links);
    let pta_cfg = PtaConfig {
        harness_func: Some(h_fid),
        ..PtaConfig::default()
    };
    let PtaParts {
        graph: cg,
        tables,
        stats,
    } = analyze_with_links_and_roots(&m, &links, &base_cg, &pta_cfg, None).into_parts();
    let reg = SummaryRegistry::with_builtins();
    let prob = TaintProblem::new_with_indexed(
        &m,
        Cow::Borrowed(&links),
        prop_stores.clone(),
        &cg,
        Oracle::rung2(Rung2AliasOracle::new(&m, tables.clone(), stats)),
        &reg,
        &cfg,
        Some(h_fid),
    );
    assert!(prob.harness.has_entry_order);

    let tf_glob = TaintFact {
        base: TaintBase::Global(s_glob),
        fields: FieldChain::new(),
    };
    let tf_unread = TaintFact {
        base: TaintBase::Global(s_unread_glob),
        fields: FieldChain::new(),
    };
    let tf_modvar = TaintFact {
        base: TaintBase::ModuleVar(cid0, 0),
        fields: FieldChain::new(),
    };
    let tf_heap = TaintFact {
        base: TaintBase::Heap(HeapKey::weak(alloc_iid)),
        fields: FieldChain::new().pushed(FieldKey::Named(s_prop), 8),
    };

    // Trigger ChannelObserverIndex construction and verify `fact_allowed_enter_roots_id` +
    // `resolve_3c_proj_batch` / `resolve_hpub_proj_batch` bitset parity & memoization.
    let f_glob = Fact::of(tf_glob.clone());
    let pub_sk = prob
        .classify_global_publication(&m, alloc_iid, FactId(1), &f_glob)
        .expect("case3 pub scope");
    {
        let idx_ref = prob.channel_observer_index.borrow();
        let idx = idx_ref.as_ref().expect("ChannelObserverIndex built");
        let hcfg = idx.harness_cfg.as_ref().expect("harness_cfg built");
        assert_eq!(idx.harness_roots.len(), 5);
        let pub_pid = idx.profile_of_func[f_e0.index()];

        let aid_glob_1 = prob.fact_allowed_enter_roots_id(idx, &tf_glob);
        let aid_glob_2 = prob.fact_allowed_enter_roots_id(idx, &tf_glob);
        assert_eq!(aid_glob_1, aid_glob_2);
        assert!(idx.allowed_id_by_global.borrow().contains_key(&s_glob));

        let aid_mv_1 = prob.fact_allowed_enter_roots_id(idx, &tf_modvar);
        let aid_mv_2 = prob.fact_allowed_enter_roots_id(idx, &tf_modvar);
        assert_eq!(aid_mv_1, aid_mv_2);
        assert!(idx.allowed_id_by_modvar.borrow().contains_key(&(cid0, 0)));
        // `ModuleVar(cid0, 0)` is confined to `cid0` readers (`allowed.len() < idx.harness_roots.len()`):
        assert!(
            idx.allowed_slice(aid_mv_1).len() < idx.harness_roots.len(),
            "ModuleVar(cid0, 0) must filter out unrelated cid1 harness roots"
        );

        let aid_hp_1 = prob.fact_allowed_enter_roots_id(idx, &tf_heap);
        let aid_hp_2 = prob.fact_allowed_enter_roots_id(idx, &tf_heap);
        assert_eq!(aid_hp_1, aid_hp_2);
        assert!(idx.allowed_id_by_site.borrow().contains_key(&alloc_iid));
        assert!(idx.allowed_slice(aid_hp_1).len() < idx.harness_roots.len());

        // Verify `resolve_3c_proj_batch` + `or_batch_pids_into` matches manual `reach3c` union across all 3 bases:
        let reach3c = idx.pid_reach3c(hcfg, pub_pid).expect("reach3c");
        for &(aid, tf_ref) in &[
            (aid_glob_1, &tf_glob),
            (aid_mv_1, &tf_modvar),
            (aid_hp_1, &tf_heap),
        ] {
            let mut expected = super::super::FuncBitSet::new(idx.num_profiles);
            for &(r2, hi2) in prob.idx_allowed_enter_harness_roots(idx, tf_ref).iter() {
                if reach3c.reaches_idx(hi2, hcfg) {
                    expected.or_with(&idx.pids_of_root_bits[r2 as usize]);
                }
            }
            let mut actual = super::super::FuncBitSet::new(idx.num_profiles);
            if let Some(b_id) =
                prob.resolve_3c_proj_batch(idx, hcfg, aid, pub_pid, None, m.functions.len())
            {
                idx.or_batch_pids_into(b_id as usize, &mut actual);
            }
            assert_eq!(actual, expected);
            assert!(
                idx.batch_3c_memo
                    .borrow()
                    .contains_key(&(aid, pub_pid, None))
            );

            // Also verify `resolve_hpub_proj_batch` from `entry_calls[0]` populates `batch_hpub_memo`:
            let hc0 = entry_calls[0];
            let b_hpub = prob.resolve_hpub_proj_batch(idx, hcfg, hc0, aid, None, m.functions.len());
            assert!(idx.batch_hpub_memo.borrow().contains_key(&(hc0, aid, None)));
            assert!(b_hpub.is_some());
        }

        // Verify `ProjRootBatch` `min_pos` / `max_pos` fast path vs mixed-position batch:
        let b_uniform_post = idx
            .intern_proj_root_batch(vec![3, 4], &prob.harness.entry_call_pos)
            .expect("uniform post-entry batch") as usize;
        {
            let batches = idx.proj_root_batches.borrow();
            assert_eq!(batches[b_uniform_post].min_pos, POST_ENTRY_POS);
            assert_eq!(batches[b_uniform_post].max_pos, POST_ENTRY_POS);
        }
        let pid_p1 = idx.profile_of_func[f_post1.index()];
        assert_eq!(
            idx.batch_eff_pos_for_pid(b_uniform_post, pid_p1),
            POST_ENTRY_POS
        );

        let b_mixed = idx
            .intern_proj_root_batch(vec![0, 2, 3], &prob.harness.entry_call_pos)
            .expect("mixed batch") as usize;
        {
            let batches = idx.proj_root_batches.borrow();
            assert_eq!(batches[b_mixed].min_pos, 0);
            assert_eq!(batches[b_mixed].max_pos, POST_ENTRY_POS);
        }
        let pid_e2 = idx.profile_of_func[f_e2.index()];
        assert_eq!(idx.batch_eff_pos_for_pid(b_mixed, pid_e2), 2);
        assert_eq!(idx.batch_eff_pos_for_pid(b_mixed, pid_p1), POST_ENTRY_POS);

        // Verify `PidGroupedPostings::for_each_in_bitset` matches `for_each_matching_pid`:
        let sample_postings = PidGroupedPostings::from_vec(vec![
            CandInst {
                pid: 0,
                func: f_e0,
                iid: InstId::new(1),
            },
            CandInst {
                pid: 2,
                func: f_e2,
                iid: InstId::new(2),
            },
            CandInst {
                pid: 4,
                func: f_post2,
                iid: InstId::new(3),
            },
        ]);
        let mut bs = super::super::FuncBitSet::new(8);
        let _ = bs.set(2);
        let _ = bs.set(4);
        let mut via_bs = Vec::new();
        sample_postings.for_each_in_bitset(&bs, |s| via_bs.extend_from_slice(s));
        let mut via_sorted = Vec::new();
        sample_postings.for_each_matching_pid(&[2, 4], |s| via_sorted.extend_from_slice(s));
        assert_eq!(via_bs, via_sorted);
    }

    // Exercise `is_harness_pub` reader collection and unread empty-postings reader collection:
    let hpub_sk = HARNESS_PUB_TAG | entry_calls[0].raw();
    let mut hpub_readers = Vec::new();
    prob.collect_global_fact_readers(
        &m,
        entry_calls[0],
        hpub_sk,
        FactId(2),
        &Fact::of(tf_modvar),
        &mut hpub_readers,
    );
    assert!(!hpub_readers.is_empty());

    let mut unread_readers = Vec::new();
    prob.collect_global_fact_readers(
        &m,
        alloc_iid,
        pub_sk,
        FactId(3),
        &Fact::of(tf_unread),
        &mut unread_readers,
    );
    assert!(unread_readers.is_empty());

    // End-to-end IFDS solve parity (sparse + GlobalLane vs dense):
    let mut prob_dense = TaintProblem::new_with_indexed(
        &m,
        Cow::Borrowed(&links),
        prop_stores,
        &cg,
        Oracle::rung2(Rung2AliasOracle::new(&m, tables, stats)),
        &reg,
        &cfg,
        Some(h_fid),
    );
    prob_dense.set_disable_sparse_for_test(true);

    let ifds_cfg = IfdsConfig {
        follow_returns_past_seeds: true,
        step_budget: None,
        cancel: None,
    };
    let gap_sparse = crate::gap::GapCallGraph::new(&cg, prob.gap_edges());
    let gap_dense = crate::gap::GapCallGraph::new(&cg, prob_dense.gap_edges());
    let res_sparse = IfdsSolver::new(&m, &prob, &gap_sparse, ifds_cfg.clone()).solve();
    let res_dense = IfdsSolver::new(&m, &prob_dense, &gap_dense, ifds_cfg).solve();
    for (fi, fd) in m.functions.iter().enumerate() {
        if FuncId::new(fi as u32) == h_fid {
            continue;
        }
        for &b in &fd.blocks {
            for &iid in &m.blocks[b.index()].insts {
                if prob.is_sink_call_site(iid) {
                    let zero = Fact::Zero;
                    assert!(res_sparse.has_non_zero_fact_at(iid, &zero));
                    let mut sf: Vec<Fact> = res_sparse
                        .facts_at(iid, &zero)
                        .into_iter()
                        .filter(|f| !f.taint().is_some_and(TaintFact::is_state_base))
                        .collect();
                    let mut df: Vec<Fact> = res_dense
                        .facts_at(iid, &zero)
                        .into_iter()
                        .filter(|f| !f.taint().is_some_and(TaintFact::is_state_base))
                        .collect();
                    sf.sort();
                    df.sort();
                    assert_eq!(sf, df, "sink local fact mismatch at {iid:?}");
                }
            }
        }
    }
}

/// Suite 4: Pre-indexed `ChannelObserverIndex` harness-root postings (`all_enter_roots`,
/// `harness_callee_set`, `roots_by_h_call`, `roots_by_callee`, `roots_by_callee_class`)
/// and `idx_allowed_enter_harness_roots` 100% bit-exact equivalence across `Heap` (harness
/// alloc, `NewLexEnv` slot-sensitive & non-exiting, Rung-2 `hr`/`ms`/`gl`/`mc`/
/// `class_container_slots`, non-exiting local site), `Global` (named, unread, and dynamic
/// `DYN_GLOBAL_ANY_SYM`), `ModuleVar`, `LexVar`, `Heap(Unknown)`, and `Local` at both
/// Rung 2 and Rung 0.
#[test]
fn enter_harness_root_postings_match_naive_across_all_taint_bases_and_escape_labels() {
    use erek_analysis::dataflow::heap::Rung0AliasOracle;

    use super::super::lex_env::DYN_GLOBAL_ANY_SYM;
    use crate::reactive::scoped_param_sym;

    let (mut m, cid0) = mk_esm_module("Lpostings/Mod0;");
    let s_exp0 = m.sym.intern("exp0");
    let s_exp1 = m.sym.intern("exp1");
    if let Some(erek_ir::ModuleRecordKind::Esm(esm)) =
        m.module_records.get_mut(0).map(|r| &mut r.kind)
    {
        esm.exports.push(ExportDecl::Local {
            export_name: s_exp0,
            local_name: s_exp0,
        });
        esm.exports.push(ExportDecl::Local {
            export_name: s_exp1,
            local_name: s_exp1,
        });
    }
    let cid1 = ClassId::new(1);
    let d_mod1 = m.sym.intern("Lpostings/Mod1;");
    let mut c1 = ClassData::new(d_mod1, d_mod1);
    c1.role = erek_ir::ClassRole::ModuleRecord;
    m.classes.push(c1);
    m.add_module_record(erek_ir::ModuleRecord {
        name: d_mod1,
        owner_class: Some(cid1),
        entry_func: None,
        kind: erek_ir::ModuleRecordKind::Esm(EsModule::default()),
    });

    let cid2 = ClassId::new(2);
    let d_mod2 = m.sym.intern("Lpostings/Mod2;");
    let mut c2 = ClassData::new(d_mod2, d_mod2);
    c2.role = erek_ir::ClassRole::ModuleRecord;
    m.classes.push(c2);
    m.add_module_record(erek_ir::ModuleRecord {
        name: d_mod2,
        owner_class: Some(cid2),
        entry_func: None,
        kind: erek_ir::ModuleRecordKind::Esm(EsModule::default()),
    });

    let s_src = m.sym.intern("SRC_POSTINGS");
    let s_sink = m.sym.intern("sink_postings");
    let s_ext_unk = m.sym.intern("extUnknownProducer");
    let s_ext_esc = m.sym.intern("extUnknownSink");
    let s_g_named = m.sym.intern("G_NAMED_POST");
    let s_g_heap = m.sym.intern("G_HEAP_ESC_POST");
    let s_g_unread = m.sym.intern("G_UNREAD_POST");
    let s_dyn_k = m.sym.intern("DYN_KEY_POST");
    let s_child = m.sym.intern("child");
    let s_render = m.sym.intern("render");
    let s_scoped = scoped_param_sym(7);
    let shape = m.consts.push_object([]);

    let seed_and_sink = |m: &mut Module, b: BlockId| {
        let vs = get_global(m, b, s_src);
        let _ = call_sink(m, b, s_sink, vs);
    };

    // Component A (`cid0`) + `hr` child sites (`site_hr_local` and `site_hr_unk`).
    let (f_comp_a_ctor, b_ac) = add_fn_in(&mut m, cid0, "CompA_ctor", FunctionKind::Constructor, 3);
    let p_a_this = m.functions[f_comp_a_ctor.index()].params[2];
    seed_and_sink(&mut m, b_ac);
    let (site_hr_local, v_hr_loc) = push_op(&mut m, b_ac, Op::AllocObject { shape }, true);
    let _ = push_op(
        &mut m,
        b_ac,
        Op::StoreProp {
            object: p_a_this,
            name: s_child,
            value: v_hr_loc,
        },
        false,
    );
    let (site_hr_unk, v_hr_unk) = push_op(&mut m, b_ac, Op::AllocObject { shape }, true);
    let _ = push_op(
        &mut m,
        b_ac,
        Op::StoreProp {
            object: p_a_this,
            name: s_render,
            value: v_hr_unk,
        },
        false,
    );
    let v_ext_esc_a = get_global(&mut m, b_ac, s_ext_esc);
    let _ = push_op(
        &mut m,
        b_ac,
        Op::Call {
            callee: v_ext_esc_a,
            this: None,
            args: vec![v_hr_unk],
            kind: CallKind::Direct,
        },
        false,
    );
    let _ = push_op(
        &mut m,
        b_ac,
        Op::Return {
            value: Some(p_a_this),
        },
        false,
    );

    let (f_comp_a_render, b_ar) =
        add_fn_in(&mut m, cid0, "CompA_render", FunctionKind::Function, 3);
    seed_and_sink(&mut m, b_ar);
    let _ = push_op(&mut m, b_ar, Op::Return { value: None }, false);

    // Component B (`cid1`).
    let (f_comp_b_ctor, b_bc) = add_fn_in(&mut m, cid1, "CompB_ctor", FunctionKind::Constructor, 3);
    let p_b_this = m.functions[f_comp_b_ctor.index()].params[2];
    seed_and_sink(&mut m, b_bc);
    let _ = push_op(
        &mut m,
        b_bc,
        Op::Return {
            value: Some(p_b_this),
        },
        false,
    );
    let (f_comp_b_render, b_br) =
        add_fn_in(&mut m, cid1, "CompB_render", FunctionKind::Function, 3);
    seed_and_sink(&mut m, b_br);
    let _ = push_op(&mut m, b_br, Op::Return { value: None }, false);

    // Closure readers for `func_main_0` lexical env slots 0 and 1 (`cid0`).
    let (f_env_s0, b_es0) = add_fn_in(&mut m, cid0, "env_slot0_cb", FunctionKind::Arrow, 3);
    let (_, v_l0) = push_op(
        &mut m,
        b_es0,
        Op::GetLexVar {
            env: erek_ir::EnvBase::Current,
            level: 0,
            slot: 0,
            kind: LexEnvKind::Plain,
        },
        true,
    );
    let _ = call_sink(&mut m, b_es0, s_sink, v_l0);
    let _ = push_op(&mut m, b_es0, Op::Return { value: None }, false);

    let (f_env_s1, b_es1) = add_fn_in(&mut m, cid0, "env_slot1_cb", FunctionKind::Arrow, 3);
    let (_, v_l1) = push_op(
        &mut m,
        b_es1,
        Op::GetLexVar {
            env: erek_ir::EnvBase::Current,
            level: 0,
            slot: 1,
            kind: LexEnvKind::Plain,
        },
        true,
    );
    let _ = call_sink(&mut m, b_es1, s_sink, v_l1);
    let _ = push_op(&mut m, b_es1, Op::Return { value: None }, false);

    // Non-exiting local `NewLexEnv` owner (`cid0`) + non-exiting local `AllocObject`.
    let (f_local_helper, b_lh) =
        add_fn_in(&mut m, cid0, "local_env_helper", FunctionKind::Arrow, 3);
    let _ = push_op(&mut m, b_lh, Op::Return { value: None }, false);

    let (f_non_exit, b_ne) = add_fn_in(&mut m, cid0, "non_exit_owner", FunctionKind::Function, 3);
    seed_and_sink(&mut m, b_ne);
    let (env_non_exit, _) = push_op(
        &mut m,
        b_ne,
        Op::NewLexEnv {
            parent: erek_ir::EnvBase::Current,
            num_vars: 1,
            kind: LexEnvKind::Plain,
        },
        false,
    );
    let (_, v_lh_fn) = push_op(
        &mut m,
        b_ne,
        Op::DefineFunc {
            body: f_local_helper,
            env: erek_ir::EnvBase::Current,
            captures: Vec::new(),
            length: 0,
        },
        true,
    );
    let _ = push_op(
        &mut m,
        b_ne,
        Op::Call {
            callee: v_lh_fn,
            this: None,
            args: Vec::new(),
            kind: CallKind::Direct,
        },
        false,
    );
    let _ = push_op(&mut m, b_ne, Op::PopLexEnv, false);
    let (site_non_exit, _) = push_op(&mut m, b_ne, Op::AllocObject { shape }, true);
    let _ = push_op(&mut m, b_ne, Op::Return { value: None }, false);

    // `cid0` `func_main_0`: allocates `env_main` (`NewLexEnv` slots 0 & 1) + `site_mc` (`ESC_MC`).
    let (f_main0, b_m0) = add_fn_in(&mut m, cid0, "func_main_0", FunctionKind::Function, 3);
    seed_and_sink(&mut m, b_m0);
    let (env_main, _) = push_op(
        &mut m,
        b_m0,
        Op::NewLexEnv {
            parent: erek_ir::EnvBase::Current,
            num_vars: 2,
            kind: LexEnvKind::Plain,
        },
        false,
    );
    let (_, v_es0_fn) = push_op(
        &mut m,
        b_m0,
        Op::DefineFunc {
            body: f_env_s0,
            env: erek_ir::EnvBase::Current,
            captures: Vec::new(),
            length: 0,
        },
        true,
    );
    let (_, v_es1_fn) = push_op(
        &mut m,
        b_m0,
        Op::DefineFunc {
            body: f_env_s1,
            env: erek_ir::EnvBase::Current,
            captures: Vec::new(),
            length: 0,
        },
        true,
    );
    let v_ext_m0 = get_global(&mut m, b_m0, s_ext_esc);
    let _ = push_op(
        &mut m,
        b_m0,
        Op::Call {
            callee: v_ext_m0,
            this: None,
            args: vec![v_es0_fn, v_es1_fn],
            kind: CallKind::Direct,
        },
        false,
    );
    let (site_mc, v_mc) = push_op(&mut m, b_m0, Op::AllocObject { shape }, true);
    let _ = push_op(&mut m, b_m0, Op::Return { value: Some(v_mc) }, false);

    // `ms`, `gl`, and `class_container_slots` publishers in `cid0` (non-`func_main_0`).
    let (f_pub_esc, b_pe) = add_fn_in(&mut m, cid0, "pub_escape_sites", FunctionKind::Function, 3);
    seed_and_sink(&mut m, b_pe);
    let (site_ms, v_ms) = push_op(&mut m, b_pe, Op::AllocObject { shape }, true);
    let _ = push_op(
        &mut m,
        b_pe,
        Op::StoreModuleVar {
            index: 0,
            value: v_ms,
        },
        false,
    );
    let (site_gl, v_gl) = push_op(&mut m, b_pe, Op::AllocObject { shape }, true);
    let _ = push_op(
        &mut m,
        b_pe,
        Op::StoreGlobal {
            name: s_g_heap,
            value: v_gl,
        },
        false,
    );
    let v_unk_prod = get_global(&mut m, b_pe, s_ext_unk);
    let (_, v_unk_container) = push_op(
        &mut m,
        b_pe,
        Op::Call {
            callee: v_unk_prod,
            this: None,
            args: Vec::new(),
            kind: CallKind::Direct,
        },
        true,
    );
    let _ = push_op(
        &mut m,
        b_pe,
        Op::StoreModuleVar {
            index: 1,
            value: v_unk_container,
        },
        false,
    );
    let (site_cls_cont, v_cc) = push_op(&mut m, b_pe, Op::AllocObject { shape }, true);
    let v_ext_pe = get_global(&mut m, b_pe, s_ext_esc);
    let _ = push_op(
        &mut m,
        b_pe,
        Op::Call {
            callee: v_ext_pe,
            this: None,
            args: vec![v_cc],
            kind: CallKind::Direct,
        },
        false,
    );
    let _ = push_op(&mut m, b_pe, Op::Return { value: None }, false);

    // Dedicated state readers across `cid0`, `cid1`, and `cid2`.
    let (f_mod0_rd, b_mr0) = add_fn_in(&mut m, cid0, "mod0_slot0_rd", FunctionKind::Function, 3);
    let (_, v_mv0) = push_op(
        &mut m,
        b_mr0,
        Op::LoadModuleVar {
            index: 0,
            kind: ModuleVarKind::Local,
        },
        true,
    );
    let _ = call_sink(&mut m, b_mr0, s_sink, v_mv0);
    seed_and_sink(&mut m, b_mr0);
    let _ = push_op(&mut m, b_mr0, Op::Return { value: None }, false);

    let (f_cont_rd, b_crd) = add_fn_in(&mut m, cid0, "mod0_slot1_rd", FunctionKind::Function, 3);
    let (_, v_mv1) = push_op(
        &mut m,
        b_crd,
        Op::LoadModuleVar {
            index: 1,
            kind: ModuleVarKind::Local,
        },
        true,
    );
    let _ = call_sink(&mut m, b_crd, s_sink, v_mv1);
    seed_and_sink(&mut m, b_crd);
    let _ = push_op(&mut m, b_crd, Op::Return { value: None }, false);

    let (f_gn_rd, b_gn) = add_fn_in(&mut m, cid1, "glob_named_rd", FunctionKind::Function, 3);
    let v_gn = get_global(&mut m, b_gn, s_g_named);
    let _ = call_sink(&mut m, b_gn, s_sink, v_gn);
    seed_and_sink(&mut m, b_gn);
    let _ = push_op(&mut m, b_gn, Op::Return { value: None }, false);

    let (f_gh_rd, b_gh) = add_fn_in(&mut m, cid1, "glob_heap_rd", FunctionKind::Function, 3);
    let v_gh = get_global(&mut m, b_gh, s_g_heap);
    let _ = call_sink(&mut m, b_gh, s_sink, v_gh);
    seed_and_sink(&mut m, b_gh);
    let _ = push_op(&mut m, b_gh, Op::Return { value: None }, false);

    let (f_dyn_g_rd, b_dg) = add_fn_in(&mut m, cid2, "dyn_glob_rd", FunctionKind::Function, 3);
    let (_, v_gobj) = push_op(&mut m, b_dg, Op::LoadGlobalObject, true);
    let v_dk = get_global(&mut m, b_dg, s_dyn_k);
    let (_, v_dg_val) = push_op(
        &mut m,
        b_dg,
        Op::LoadPropDyn {
            object: v_gobj,
            key: v_dk,
        },
        true,
    );
    let _ = call_sink(&mut m, b_dg, s_sink, v_dg_val);
    seed_and_sink(&mut m, b_dg);
    let _ = push_op(&mut m, b_dg, Op::Return { value: None }, false);

    let (f_iso_cid2, b_iso) = add_fn_in(&mut m, cid2, "isolated_cid2", FunctionKind::Function, 3);
    seed_and_sink(&mut m, b_iso);
    let _ = push_op(&mut m, b_iso, Op::Return { value: None }, false);

    // Synthetic lifecycle harness dispatching all component instances and root callbacks.
    let (h_fid, b_h) = add_fn_in(
        &mut m,
        cid0,
        "__erek_lifecycle_harness__",
        FunctionKind::Function,
        3,
    );
    let emit_h_call =
        |m: &mut Module, b: BlockId, body: FuncId, this_arg: Option<ValueId>, kind: CallKind| {
            let (_, vf) = push_op(
                m,
                b,
                Op::DefineFunc {
                    body,
                    env: erek_ir::EnvBase::Current,
                    captures: Vec::new(),
                    length: 0,
                },
                true,
            );
            push_op(
                m,
                b,
                Op::Call {
                    callee: vf,
                    this: this_arg,
                    args: Vec::new(),
                    kind,
                },
                matches!(kind, CallKind::New),
            )
        };
    let (h_alloc_a, v_comp_a) = emit_h_call(&mut m, b_h, f_comp_a_ctor, None, CallKind::New);
    let (h_call_a1, _) = emit_h_call(
        &mut m,
        b_h,
        f_comp_a_render,
        Some(v_comp_a),
        CallKind::Dynamic,
    );
    let (h_call_a2, _) = emit_h_call(
        &mut m,
        b_h,
        f_comp_a_render,
        Some(v_comp_a),
        CallKind::Dynamic,
    );
    let (h_call_a_direct, _) = emit_h_call(&mut m, b_h, f_comp_a_render, None, CallKind::Direct);
    let (h_alloc_b, v_comp_b) = emit_h_call(&mut m, b_h, f_comp_b_ctor, None, CallKind::New);
    let _ = emit_h_call(
        &mut m,
        b_h,
        f_comp_b_render,
        Some(v_comp_b),
        CallKind::Dynamic,
    );
    for &target in &[
        f_main0, f_pub_esc, f_env_s0, f_env_s1, f_non_exit, f_mod0_rd, f_cont_rd, f_gn_rd, f_gh_rd,
        f_dyn_g_rd, f_iso_cid2,
    ] {
        let _ = emit_h_call(&mut m, b_h, target, None, CallKind::Direct);
    }
    let _ = push_op(&mut m, b_h, Op::Return { value: None }, false);

    let cfg = TaintConfig {
        lifecycle_harness: false,
        sources: vec![SourceSpec::GlobalLoad {
            name: "SRC_POSTINGS".to_owned(),
        }],
        sinks: vec![SinkSpec::Call {
            name: "sink_postings".to_owned(),
        }],
        ..TaintConfig::default()
    };

    let links = ModuleLinkTable::build(&m);
    let prop_stores = ClassPropStores::build(&m);
    let base_cg = CallGraph::build_with_links(&m, &links);
    let pta_cfg = PtaConfig {
        harness_func: Some(h_fid),
        ..PtaConfig::default()
    };
    let PtaParts {
        graph: cg,
        tables,
        stats,
    } = analyze_with_links_and_roots(&m, &links, &base_cg, &pta_cfg, None).into_parts();
    let reg = SummaryRegistry::with_builtins();

    let facts = vec![
        ("Local", TaintFact::local(v_comp_a)),
        (
            "LexVar",
            TaintFact {
                base: TaintBase::LexVar(0, 0),
                fields: FieldChain::new(),
            },
        ),
        (
            "Heap(Unknown)",
            TaintFact {
                base: TaintBase::Heap(HeapKey::Unknown),
                fields: FieldChain::new(),
            },
        ),
        (
            "Heap(harness_alloc_a)",
            TaintFact {
                base: TaintBase::Heap(HeapKey::weak(h_alloc_a)),
                fields: FieldChain::new(),
            },
        ),
        (
            "Heap(harness_alloc_b)",
            TaintFact {
                base: TaintBase::Heap(HeapKey::weak(h_alloc_b)),
                fields: FieldChain::new(),
            },
        ),
        (
            "Heap(hr_local)",
            TaintFact {
                base: TaintBase::Heap(HeapKey::weak(site_hr_local)),
                fields: FieldChain::new(),
            },
        ),
        (
            "Heap(hr_unk)",
            TaintFact {
                base: TaintBase::Heap(HeapKey::weak(site_hr_unk)),
                fields: FieldChain::new(),
            },
        ),
        (
            "Heap(ms)",
            TaintFact {
                base: TaintBase::Heap(HeapKey::weak(site_ms)),
                fields: FieldChain::new(),
            },
        ),
        (
            "Heap(gl)",
            TaintFact {
                base: TaintBase::Heap(HeapKey::weak(site_gl)),
                fields: FieldChain::new(),
            },
        ),
        (
            "Heap(mc)",
            TaintFact {
                base: TaintBase::Heap(HeapKey::weak(site_mc)),
                fields: FieldChain::new(),
            },
        ),
        (
            "Heap(class_container_slots)",
            TaintFact {
                base: TaintBase::Heap(HeapKey::weak(site_cls_cont)),
                fields: FieldChain::new(),
            },
        ),
        (
            "Heap(non_exiting)",
            TaintFact {
                base: TaintBase::Heap(HeapKey::weak(site_non_exit)),
                fields: FieldChain::new(),
            },
        ),
        (
            "Heap(env_main_slot0)",
            TaintFact {
                base: TaintBase::Heap(HeapKey::weak(env_main)),
                fields: FieldChain::new().pushed(FieldKey::Named(lex_slot_sym(0)), 8),
            },
        ),
        (
            "Heap(env_main_slot1)",
            TaintFact {
                base: TaintBase::Heap(HeapKey::weak(env_main)),
                fields: FieldChain::new().pushed(FieldKey::Named(lex_slot_sym(1)), 8),
            },
        ),
        (
            "Heap(env_main_any)",
            TaintFact {
                base: TaintBase::Heap(HeapKey::weak(env_main)),
                fields: FieldChain::new(),
            },
        ),
        (
            "Heap(env_non_exit)",
            TaintFact {
                base: TaintBase::Heap(HeapKey::weak(env_non_exit)),
                fields: FieldChain::new().pushed(FieldKey::Named(lex_slot_sym(0)), 8),
            },
        ),
        (
            "Global(named)",
            TaintFact {
                base: TaintBase::Global(s_g_named),
                fields: FieldChain::new(),
            },
        ),
        (
            "Global(unread)",
            TaintFact {
                base: TaintBase::Global(s_g_unread),
                fields: FieldChain::new(),
            },
        ),
        (
            "Global(DYN_GLOBAL_ANY_SYM)",
            TaintFact {
                base: TaintBase::Global(DYN_GLOBAL_ANY_SYM),
                fields: FieldChain::new(),
            },
        ),
        (
            "Global(scoped_param)",
            TaintFact {
                base: TaintBase::Global(s_scoped),
                fields: FieldChain::new(),
            },
        ),
        (
            "ModuleVar(cid0, 0)",
            TaintFact {
                base: TaintBase::ModuleVar(cid0, 0),
                fields: FieldChain::new(),
            },
        ),
        (
            "ModuleVar(cid0, 99)",
            TaintFact {
                base: TaintBase::ModuleVar(cid0, 99),
                fields: FieldChain::new(),
            },
        ),
    ];

    for (rung_label, oracle) in [
        (
            "Rung2",
            Oracle::rung2(Rung2AliasOracle::new(&m, tables, stats)),
        ),
        ("Rung0", Oracle::Rung0(Rung0AliasOracle::new(&m))),
    ] {
        let prob = TaintProblem::new_with_indexed(
            &m,
            Cow::Borrowed(&links),
            prop_stores.clone(),
            &cg,
            oracle,
            &reg,
            &cfg,
            Some(h_fid),
        );
        let idx = prob.build_channel_observer_index(&m);
        assert!(
            idx.harness_roots.len() >= 15,
            "expected >= 15 harness roots, got {}",
            idx.harness_roots.len()
        );
        assert_eq!(idx.all_enter_roots.len(), idx.harness_roots.len());

        let mut by_tag: super::super::DetHashMap<&str, EnterRootsSlice> =
            super::super::DetHashMap::default();
        for &(tag, ref tf) in &facts {
            let mut naive: Vec<(u32, u32)> = Vec::new();
            for &(r_idx, h_call, h_idx, callee) in idx.harness_roots.iter() {
                if prob.allow_state_across_harness(h_call, callee, tf, true) {
                    naive.push((r_idx, h_idx));
                }
            }
            let fast = prob.idx_allowed_enter_harness_roots(&idx, tf);
            assert_eq!(
                fast.as_ref(),
                naive.as_slice(),
                "{rung_label} posting mismatch on {tag} ({tf:?})"
            );
            // Second lookup hits memo and returns identical slice.
            let memoed = prob.idx_allowed_enter_harness_roots(&idx, tf);
            assert_eq!(memoed.as_ref(), naive.as_slice());
            by_tag.insert(tag, fast);
        }

        assert_eq!(by_tag["Local"].as_ref(), idx.all_enter_roots.as_ref());
        assert!(by_tag["LexVar"].is_empty());
        assert!(by_tag["Heap(Unknown)"].is_empty());
        assert!(by_tag["Heap(non_exiting)"].is_empty());
        assert!(by_tag["Heap(env_non_exit)"].is_empty());
        assert!(by_tag["ModuleVar(cid0, 99)"].is_empty());
        assert!(by_tag["Global(scoped_param)"].is_empty());
        assert_eq!(by_tag["Heap(harness_alloc_a)"].len(), 3);
        assert_ne!(
            by_tag["Heap(env_main_slot0)"].as_ref(),
            by_tag["Heap(env_main_slot1)"].as_ref()
        );

        if rung_label == "Rung2" {
            let _ = (h_call_a1, h_call_a2, h_call_a_direct);
            // `hr_local` matches the 3 `v_comp_a` calls (`matches_h_root`), whereas escaped `hr_unk`
            // additionally matches `h_call_a_direct` (`labels.hr_callees`) and `f_cont_rd`
            // (`class_container_slots[&cid0]`) = 5 roots!
            assert_eq!(by_tag["Heap(hr_local)"].len(), 3);
            assert_eq!(by_tag["Heap(hr_unk)"].len(), 5);
            assert!(!by_tag["Heap(ms)"].is_empty());
            assert!(!by_tag["Heap(gl)"].is_empty());
            assert!(!by_tag["Heap(mc)"].is_empty());
            assert_eq!(by_tag["Heap(class_container_slots)"].len(), 1);
            assert!(by_tag["Global(named)"].len() > by_tag["Global(unread)"].len());
            assert!(by_tag["Global(DYN_GLOBAL_ANY_SYM)"].len() > by_tag["Global(named)"].len());
        }
    }
}
