//! Wave 41 L1 regression tests:
//! 1. Dense-vs-sparse exactness (`disable_sparse_for_test = true` vs `false`) and
//!    non-operand `Local(v)` sparse irrelevance across reactive component methods
//!    (`BaseView.create`, `observeComponentCreation2`, `addProvidedVar`,
//!    `new ScopedStore({ k: src })`, and `wrapper.get()`).
//! 2. Dead `Local(v)` pruning across subsequent non-aliasing `Op::Call` instructions
//!    even when `v` shares a Rung-2 PTA site with `this`, while preserving true
//!    `local_alias_evidence` through `LoadProp`, `forEachUpdateFunction`, and
//!    `declareWatch` (including multi-word `ValueAliasLoads` bitmasks).

use std::borrow::Cow;

use erek_analysis::callgraph::CallGraph;
use erek_analysis::dataflow::Rung2AliasOracle;
use erek_analysis::dataflow::heap::FieldKey;
use erek_analysis::dataflow::ifds::{FactId, IfdsProblem};
use erek_analysis::dataflow::pta::{PtaConfig, PtaParts, analyze_with_links_and_roots};
use erek_analysis::module_link::ModuleLinkTable;
use erek_ir::module::{ClassData, ClassRole, EsModule, FuncRole, ModuleRecord, ModuleRecordKind};
use erek_ir::op::{DefineClassData, EnvBase};
use erek_ir::ty::Ty;
use erek_ir::{
    BinOp, Block, BlockId, CallKind, ClassId, Const, ConstId, Edge, EdgeKind, FuncId, FunctionData,
    FunctionKind, Inst, InstId, Modifiers, Module, Op, Sym, Value, ValueDef, ValueId,
};

use crate::driver::{SinkSpec, SourceSpec, TaintConfig, run_taint_with_sparse_for_test};
use crate::fact::{Fact, TaintFact};
use crate::names::ClassPropStores;
use crate::oracle::Oracle;
use crate::reactive::{ChannelValueOperand, ChannelValueWrite, ScopedPropKey, WrapperOwnerProp};
use crate::summary::SummaryRegistry;

use super::super::TaintProblem;

fn mk_esm_module(record_desc: &str) -> (Module, ClassId) {
    let mut m = Module::new();
    let d_rec = m.sym.intern(record_desc);
    let cid = ClassId::new(0);
    let mut c0 = ClassData::new(d_rec, d_rec);
    c0.role = ClassRole::ModuleRecord;
    m.classes.push(c0);
    m.add_module_record(ModuleRecord {
        name: d_rec,
        owner_class: Some(cid),
        entry_func: None,
        kind: ModuleRecordKind::Esm(EsModule::default()),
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
        fd.role = FuncRole::ModuleInit;
        if let Some(mrid) = m.classes[cid.index()].module_record
            && let Some(rec) = m.module_record_mut(mrid)
        {
            rec.entry_func = Some(fid);
        }
    } else if name == "<cctor>" {
        fd.role = FuncRole::ClassStaticInit;
    } else if name == "__erek_lifecycle_harness__" {
        fd.role = FuncRole::SyntheticHarness;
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

fn add_block(m: &mut Module, fid: FuncId) -> BlockId {
    let bid = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    m.functions[fid.index()].blocks.push(bid);
    bid
}

fn link_edge(m: &mut Module, from: BlockId, to: BlockId, kind: EdgeKind) {
    m.blocks[to.index()].preds.push(Edge { from, kind });
}

fn push_op(m: &mut Module, bid: BlockId, op: Op, with_res: bool) -> (InstId, ValueId) {
    let iid = InstId::new(m.insts.len() as u32);
    let rv = if with_res {
        let v = ValueId::new(m.values.len() as u32);
        m.values.push(Value {
            def: ValueDef::Inst(iid),
            ty: Ty::Any,
        });
        Some(v)
    } else {
        None
    };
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

fn build_rung2_parts<'m>(
    m: &'m Module,
    cfg: &TaintConfig,
) -> (
    CallGraph,
    ModuleLinkTable,
    ClassPropStores,
    Oracle<'m>,
    Option<std::sync::Arc<erek_analysis::callgraph::ReactiveModelIndex>>,
) {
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
    let pta_cfg = PtaConfig {
        reactive_model: rm.clone(),
        ..PtaConfig::default()
    };
    let PtaParts {
        graph: cg,
        tables,
        stats,
    } = analyze_with_links_and_roots(m, &links, &base_cg, &pta_cfg, None).into_parts();
    let oracle = Oracle::rung2(Rung2AliasOracle::new(m, tables, stats));
    (cg, links, prop_stores, oracle, rm)
}

#[test]
fn reactive_dense_vs_sparse_exact_and_non_operand_local_skips_view_calls() {
    let (mut m, cid) = mk_esm_module("Lwave41/ReactiveRenderSparse;");
    let s_vpu = m.sym.intern("BaseView");
    let s_obs_prop = m.sym.intern("StateCell");
    let s_ls = m.sym.intern("ScopedStore");
    let s_create = m.sym.intern("create");
    let s_obs2 = m.sym.intern("observeComponentCreation2");
    let s_add_prov = m.sym.intern("addProvidedVar");
    let s_init_cons = m.sym.intern("initializeConsume");
    let s_get = m.sym.intern("get");
    let s_init_render = m.sym.intern("initialRender");
    let s_dunder_tok = m.sym.intern("__tok");
    let s_tok = m.sym.intern("tok");
    let s_ls_key = m.sym.intern("lsKey");
    let s_noop = m.sym.intern("extNoop");

    let s_src_prov = m.sym.intern("SRC_PROV");
    let s_src_ls = m.sym.intern("SRC_LS");
    let s_src_live = m.sym.intern("SRC_LIVE");
    let s_src_dead = m.sym.intern("SRC_DEAD");

    let s_sink_cons = m.sym.intern("sink_consume");
    let s_sink_ls = m.sym.intern("sink_local_storage");
    let s_sink_live = m.sym.intern("sink_live_local");
    let s_sink_dead_chk = m.sym.intern("sink_dead_unused");

    let c_tok = m.consts.push(Const::String(s_tok));
    let c_ls_key = m.consts.push(Const::String(s_ls_key));
    let c_one = m.consts.push(Const::Int32(1));
    let empty_shape = m.consts.push(Const::ObjectLiteral(Vec::new()));

    // Child component consuming `@Consume("tok")` -> `sink_consume`.
    let (child_ctor, b_cc) = add_fn_in(&mut m, cid, "ChildComp", FunctionKind::Constructor, 3);
    let p_cc_this = m.functions[child_ctor.index()].params[2];
    let v_ctok_c = load_const(&mut m, b_cc, c_tok);
    let (init_cons_iid, v_cons_w) = call_method(
        &mut m,
        b_cc,
        p_cc_this,
        s_init_cons,
        vec![v_ctok_c, v_ctok_c],
        true,
    );
    let _ = push_op(
        &mut m,
        b_cc,
        Op::StoreProp {
            object: p_cc_this,
            name: s_dunder_tok,
            value: v_cons_w,
        },
        false,
    );
    let _ = push_op(
        &mut m,
        b_cc,
        Op::Return {
            value: Some(p_cc_this),
        },
        false,
    );

    let (child_render, b_cr) = add_fn_in(&mut m, cid, "initialRender", FunctionKind::Function, 3);
    let p_cr_this = m.functions[child_render.index()].params[2];
    let (_, v_cw) = push_op(
        &mut m,
        b_cr,
        Op::LoadProp {
            object: p_cr_this,
            name: s_dunder_tok,
        },
        true,
    );
    let (c_wget_iid, v_cval) = call_method(&mut m, b_cr, v_cw, s_get, Vec::new(), true);
    let _ = call_sink(&mut m, b_cr, s_sink_cons, v_cval);
    let _ = push_op(&mut m, b_cr, Op::Return { value: None }, false);

    // Render closure passed to `this.observeComponentCreation2(cb, BaseView)`.
    let (obs_cb, b_ocb) = add_fn_in(&mut m, cid, "obsCb", FunctionKind::Arrow, 5);
    let v_noop_cb = get_global(&mut m, b_ocb, s_noop);
    let v_one_cb = load_const(&mut m, b_ocb, c_one);
    let _ = push_op(
        &mut m,
        b_ocb,
        Op::Call {
            callee: v_noop_cb,
            this: None,
            args: vec![v_one_cb],
            kind: CallKind::Direct,
        },
        false,
    );
    let _ = push_op(&mut m, b_ocb, Op::Return { value: None }, false);

    // Parent component constructor: off-operand `v_prov_init` wrapped in `StateCell`,
    // followed by non-aliasing calls before `this.addProvidedVar("tok", w)`.
    let (parent_ctor, b_pc) = add_fn_in(&mut m, cid, "ParentComp", FunctionKind::Constructor, 3);
    let p_pc_this = m.functions[parent_ctor.index()].params[2];
    let v_prov_init = get_global(&mut m, b_pc, s_src_prov);
    let v_obs_cls = get_global(&mut m, b_pc, s_obs_prop);
    let v_ptok = load_const(&mut m, b_pc, c_tok);
    let (pw_iid, v_pw) = push_op(
        &mut m,
        b_pc,
        Op::Call {
            callee: v_obs_cls,
            this: None,
            args: vec![v_prov_init, p_pc_this, v_ptok],
            kind: CallKind::New,
        },
        true,
    );
    let (p_store_iid, _) = push_op(
        &mut m,
        b_pc,
        Op::StoreProp {
            object: p_pc_this,
            name: s_dunder_tok,
            value: v_pw,
        },
        false,
    );
    let v_noop_pc = get_global(&mut m, b_pc, s_noop);
    let _ = push_op(
        &mut m,
        b_pc,
        Op::Call {
            callee: v_noop_pc,
            this: None,
            args: vec![v_ptok],
            kind: CallKind::Direct,
        },
        false,
    );
    let (add_prov_iid, _) = call_method(
        &mut m,
        b_pc,
        p_pc_this,
        s_add_prov,
        vec![v_ptok, v_pw],
        false,
    );
    let (after_prov_iid, _) = push_op(
        &mut m,
        b_pc,
        Op::Call {
            callee: v_noop_pc,
            this: None,
            args: vec![v_ptok],
            kind: CallKind::Direct,
        },
        false,
    );
    let _ = push_op(
        &mut m,
        b_pc,
        Op::Return {
            value: Some(p_pc_this),
        },
        false,
    );

    // Parent `initialRender`: holds `v_live` and `v_dead` across `observeComponentCreation2`,
    // `BaseView.create`, `wrapper.get()`, and `new ScopedStore({ lsKey: SRC_LS })`.
    let (parent_render, b_pr) = add_fn_in(&mut m, cid, "initialRender", FunctionKind::Function, 3);
    let p_pr_this = m.functions[parent_render.index()].params[2];
    let v_live = get_global(&mut m, b_pr, s_src_live);
    let v_dead = get_global(&mut m, b_pr, s_src_dead);
    let v_one_pr = load_const(&mut m, b_pr, c_one);
    // Single early dead use of `v_dead` whose result is unused.
    let _ = push_op(
        &mut m,
        b_pr,
        Op::BinaryOp {
            op: BinOp::Add,
            lhs: v_dead,
            rhs: v_one_pr,
        },
        true,
    );

    let (_, v_ocb_fn) = push_op(
        &mut m,
        b_pr,
        Op::DefineFunc {
            body: obs_cb,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 2,
        },
        true,
    );
    let v_vpu_pr = get_global(&mut m, b_pr, s_vpu);
    let (obs2_iid, _) = call_method(
        &mut m,
        b_pr,
        p_pr_this,
        s_obs2,
        vec![v_ocb_fn, v_vpu_pr],
        false,
    );

    let (_, v_pr_w) = push_op(
        &mut m,
        b_pr,
        Op::LoadProp {
            object: p_pr_this,
            name: s_dunder_tok,
        },
        true,
    );
    let (wget_iid, _) = call_method(&mut m, b_pr, v_pr_w, s_get, Vec::new(), true);

    let c_cr_n = m.consts.push(Const::String(s_init_render));
    let c_cr_m = m.consts.push(Const::method_ref(child_render));
    let c_cnt1 = m.consts.push(Const::Int32(1));
    let child_members = m.consts.push_array(vec![c_cr_n, c_cr_m, c_cnt1]);
    let (child_cls_iid, v_child_cls) = push_op(
        &mut m,
        b_pr,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: child_ctor,
            heritage: Some(v_vpu_pr),
            members: child_members,
            member_attrs: Vec::new(),
            count: 1,
        })),
        true,
    );
    let (_, v_child_inst) = push_op(
        &mut m,
        b_pr,
        Op::Call {
            callee: v_child_cls,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
        true,
    );
    let (view_create_iid, _) =
        call_method(&mut m, b_pr, v_vpu_pr, s_create, vec![v_child_inst], false);

    let (_, v_ls_obj) = push_op(&mut m, b_pr, Op::AllocObject { shape: empty_shape }, true);
    let v_ls_taint = get_global(&mut m, b_pr, s_src_ls);
    let _ = push_op(
        &mut m,
        b_pr,
        Op::StoreProp {
            object: v_ls_obj,
            name: s_ls_key,
            value: v_ls_taint,
        },
        false,
    );
    let v_ls_cls = get_global(&mut m, b_pr, s_ls);
    let (ls_new_iid, v_ls_inst) = push_op(
        &mut m,
        b_pr,
        Op::Call {
            callee: v_ls_cls,
            this: None,
            args: vec![v_ls_obj],
            kind: CallKind::New,
        },
        true,
    );
    let v_k_ls = load_const(&mut m, b_pr, c_ls_key);
    let (ls_get_iid, v_ls_got) = call_method(&mut m, b_pr, v_ls_inst, s_get, vec![v_k_ls], true);
    let _ = call_sink(&mut m, b_pr, s_sink_ls, v_ls_got);
    let _ = call_sink(&mut m, b_pr, s_sink_live, v_live);
    let _ = call_sink(&mut m, b_pr, s_sink_dead_chk, v_one_pr);
    let _ = push_op(&mut m, b_pr, Op::Return { value: None }, false);

    // Module `func_main_0` instantiates `ParentComp` and calls `BaseView.create`.
    let (_, b_main) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    let v_vpu_m = get_global(&mut m, b_main, s_vpu);
    let c_pr_n = m.consts.push(Const::String(s_init_render));
    let c_pr_m = m.consts.push(Const::method_ref(parent_render));
    let parent_members = m.consts.push_array(vec![c_pr_n, c_pr_m, c_cnt1]);
    let (parent_cls_iid, v_parent_cls) = push_op(
        &mut m,
        b_main,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: parent_ctor,
            heritage: Some(v_vpu_m),
            members: parent_members,
            member_attrs: Vec::new(),
            count: 1,
        })),
        true,
    );
    let (_, v_parent_inst) = push_op(
        &mut m,
        b_main,
        Op::Call {
            callee: v_parent_cls,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
        true,
    );
    let _ = call_method(
        &mut m,
        b_main,
        v_vpu_m,
        s_create,
        vec![v_parent_inst],
        false,
    );
    let _ = push_op(&mut m, b_main, Op::Return { value: None }, false);

    let ctx_tok = crate::reactive::context_sym(s_tok);
    let ls_chan = crate::reactive::channel_sym(crate::reactive::ChannelDomain::DOMAIN_1, s_ls_key);
    let model1 = crate::platform::test_support::TestHostModel::new()
        .with_reactive_model(move |_m, _links, rm| {
            use crate::platform::test_support::{consume_wrapper_site, observed_wrapper_site};
            use erek_analysis::callgraph::reactive::{
                ChannelApiCall, ContextProvideSite, ViewRenderCall,
            };
            rm.wrapper_calls.insert(
                pw_iid,
                observed_wrapper_site(parent_ctor, Some(v_prov_init)),
            );
            rm.wrapper_calls
                .insert(init_cons_iid, consume_wrapper_site(child_ctor, s_tok));
            let prov_site = ContextProvideSite {
                func: parent_ctor,
                call_inst: add_prov_iid,
                alias: s_tok,
                value: v_pw,
            };
            rm.provide_calls_by_inst.insert(add_prov_iid, prov_site);
            rm.providers_by_alias
                .entry(s_tok)
                .or_default()
                .push(prov_site);
            rm.view_render_calls.insert(
                obs2_iid,
                ViewRenderCall::ObserveComponent {
                    cb: v_ocb_fn,
                    view_class: Some(v_vpu_pr),
                },
            );
            rm.channel_api_calls.insert(
                ls_new_iid,
                ChannelApiCall::NewHandle {
                    domain: crate::reactive::ChannelDomain::DOMAIN_1,
                    init_obj: Some(v_ls_obj),
                },
            );
            rm.channel_api_calls.insert(
                ls_get_iid,
                ChannelApiCall::Read {
                    domain: crate::reactive::ChannelDomain::DOMAIN_1,
                    key: Some(s_ls_key),
                },
            );
            rm.all_channel_writer_funcs[1] = Box::new([parent_render]);
            rm.dyn_channel_writer_funcs[1] = Box::new([parent_render]);
            rm.channel_write_site_count[1] = 1;
            rm.dyn_channel_write_site_count[1] = 1;
        })
        .with_taint(move |_ctx, idx| {
            idx.wrapper_sites.extend([pw_iid, init_cons_iid]);
            idx.wrapper_val_sites.extend([v_pw, v_cons_w, v_cw, v_pr_w]);
            idx.wrapper_init_args.insert(pw_iid, v_prov_init);
            idx.wrapper_owner_props.insert(
                pw_iid,
                vec![WrapperOwnerProp::new(p_store_iid, p_pc_this, s_dunder_tok)],
            );
            idx.wrapper_get_calls.insert(c_wget_iid, v_cw);
            idx.wrapper_get_calls.insert(wget_iid, v_pr_w);
            idx.bookkeeping_noop_calls.insert(add_prov_iid);
            idx.writable_channel_props.insert(
                ScopedPropKey::new(cid, Some(parent_cls_iid), s_dunder_tok),
                vec![ctx_tok],
            );
            idx.readable_channel_props.insert(
                ScopedPropKey::new(cid, Some(child_cls_iid), s_dunder_tok),
                vec![ctx_tok],
            );
            idx.readable_wrapper_vals.insert(v_cw, vec![ctx_tok]);
            idx.channel_write_calls.insert(
                add_prov_iid,
                vec![ChannelValueOperand::new(ctx_tok, v_prov_init)],
            );
            idx.channel_value_operands.push(ChannelValueWrite::new(
                ctx_tok,
                add_prov_iid,
                v_prov_init,
            ));
            idx.channel_global_readers.push((ctx_tok, child_render));
            idx.domain_handle_new_calls[crate::reactive::ChannelDomain::DOMAIN_1.idx()]
                .insert(ls_new_iid);
            idx.handle_new_inits.insert(
                ls_new_iid,
                (crate::reactive::ChannelDomain::DOMAIN_1, v_ls_obj),
            );
            idx.channel_read_calls.insert(ls_get_iid, ls_chan);
            idx.channel_global_readers.push((ls_chan, parent_render));
        })
        .with_view_edges(move |_ctx, idx, gap_edges| {
            idx.render_closure_calls.insert(
                obs2_iid,
                crate::reactive::RenderClosureInfo {
                    kind: crate::reactive::RenderClosureKind::ObserveComponent,
                    cb_funcs: vec![obs_cb],
                },
            );
            gap_edges.entry(obs2_iid).or_default().push(obs_cb);
        })
        .into_arc();

    let cfg = TaintConfig {
        lifecycle_harness: true,
        platform_model: Some(model1),
        sources: vec![
            SourceSpec::GlobalLoad {
                name: "SRC_PROV".to_owned(),
            },
            SourceSpec::GlobalLoad {
                name: "SRC_LS".to_owned(),
            },
            SourceSpec::GlobalLoad {
                name: "SRC_LIVE".to_owned(),
            },
            SourceSpec::GlobalLoad {
                name: "SRC_DEAD".to_owned(),
            },
        ],
        sinks: vec![
            SinkSpec::Call {
                name: "sink_consume".to_owned(),
            },
            SinkSpec::Call {
                name: "sink_local_storage".to_owned(),
            },
            SinkSpec::Call {
                name: "sink_live_local".to_owned(),
            },
            SinkSpec::Call {
                name: "sink_dead_unused".to_owned(),
            },
        ],
        ..TaintConfig::default()
    };

    let (dense, _) = run_taint_with_sparse_for_test(&m, &cfg, false);
    let (sparse, _) = run_taint_with_sparse_for_test(&m, &cfg, true);
    assert_eq!(sparse.hits.len(), 3);
    assert_eq!(sparse.hits.len(), dense.hits.len());
    for (sh, dh) in sparse.hits.iter().zip(dense.hits.iter()) {
        assert_eq!(sh.sink, dh.sink);
        assert_eq!(sh.call, dh.call);
        assert_eq!(sh.position, dh.position);
        assert_eq!(sh.fact, dh.fact);
        assert!(!sh.path.is_empty());
    }
    assert_eq!(sparse.summaries_applied, dense.summaries_applied);
    assert_eq!(sparse.summary_hits, dense.summary_hits);
    for (k, &sv) in &sparse.summary_misses {
        let dv = dense.summary_misses.get(k).copied().unwrap_or(0);
        assert!(sv <= dv, "summary_misses[{k}]: sparse {sv} > dense {dv}");
    }
    assert!(sparse.stats.sites_body_step <= dense.stats.sites_body_step);
    assert!(sparse.stats.sites_native_keep <= dense.stats.sites_native_keep);

    // Without synthetic `__erek_lifecycle_harness__`, user-function reconciliation makes
    // `summary_misses` and fallback `stats` 100% identical between sparse and dense.
    let mut no_harness_cfg = cfg.clone();
    no_harness_cfg.lifecycle_harness = false;
    let (dense_nh, _) = run_taint_with_sparse_for_test(&m, &no_harness_cfg, false);
    let (sparse_nh, _) = run_taint_with_sparse_for_test(&m, &no_harness_cfg, true);
    assert_eq!(sparse_nh.hits.len(), dense_nh.hits.len());
    assert_eq!(sparse_nh.summaries_applied, dense_nh.summaries_applied);
    assert_eq!(sparse_nh.summary_hits, dense_nh.summary_hits);
    assert_eq!(sparse_nh.summary_misses, dense_nh.summary_misses);
    assert_eq!(
        format!("{:?}", sparse_nh.stats),
        format!("{:?}", dense_nh.stats)
    );

    // Direct white-box verification of `modeled_call_bits`, `lazy_pop_uses`, and
    // non-operand `Local(v)` sparse irrelevance.
    let reg = SummaryRegistry::with_builtins();
    let (cg, links, prop_stores, oracle, rm) = build_rung2_parts(&m, &cfg);
    let prob = TaintProblem::new_with_indexed_and_reactive(
        &m,
        Cow::Owned(links),
        prop_stores,
        &cg,
        oracle,
        &reg,
        &cfg,
        None,
        rm,
    );

    for modeled in [
        add_prov_iid,
        obs2_iid,
        wget_iid,
        view_create_iid,
        ls_new_iid,
    ] {
        assert!(prob.reactive.is_modeled_reactive_call(modeled));
    }
    assert!(!prob.reactive.is_modeled_reactive_call(after_prov_iid));

    // Off-operand `v_prov_init` stays live at `addProvidedVar` via `finalize_tables`
    // and is pruned immediately after `addProvidedVar`.
    assert!(prob.should_retain_local_at(v_prov_init, add_prov_iid));
    assert!(!prob.should_retain_local_at(v_prov_init, after_prov_iid));
    let prov_fact = Fact::of(TaintFact::local(v_prov_init));
    let _ = prob.sparse_fact_class(&m, parent_ctor, FactId(1), &prov_fact);
    assert!(prob.is_sparse_relevant(&m, parent_ctor, add_prov_iid, FactId(1), &prov_fact));

    // Non-operand `Local(v_live)` is NOT sparse-relevant at `observeComponentCreation2`,
    // `wrapper.get()`, `BaseView.create`, or `new ScopedStore(...)`!
    let live_fact = Fact::of(TaintFact::local(v_live));
    let _ = prob.sparse_fact_class(&m, parent_render, FactId(2), &live_fact);
    for irrel_reactive_call in [obs2_iid, wget_iid, view_create_iid, ls_new_iid] {
        assert!(
            !prob.is_sparse_relevant(
                &m,
                parent_render,
                irrel_reactive_call,
                FactId(2),
                &live_fact
            ),
            "non-operand Local(v_live) must skip modeled reactive call {irrel_reactive_call:?}"
        );
    }
    // Dead `Local(v_dead)` is pruned before reaching `observeComponentCreation2`.
    assert!(!prob.should_retain_local_at(v_dead, obs2_iid));
}

#[test]
fn dead_local_pruned_across_pta_shared_calls_while_preserving_load_foreach_and_watch_aliases() {
    let (mut m, cid) = mk_esm_module("Lwave41/DeadLocalAliasPruning;");
    let s_vpu = m.sym.intern("BaseView");
    let s_create = m.sym.intern("create");
    let s_decl_watch = m.sym.intern("declareWatch");
    let s_foreach = m.sym.intern("forEachUpdateFunction");
    let s_init_render = m.sym.intern("initialRender");
    let s_secret_f = m.sym.intern("secret");
    let s_prop_f = m.sym.intern("prop");
    let s_noop = m.sym.intern("extNoop");

    let s_src_alias = m.sym.intern("SRC_LOAD_ALIAS");
    let s_src_watch = m.sym.intern("SRC_WATCH_ALIAS");
    let s_src_fe = m.sym.intern("SRC_FOREACH_ALIAS");

    let s_sink_load = m.sym.intern("sink_load_alias");
    let s_sink_watch = m.sym.intern("sink_watch_alias");
    let s_sink_fe = m.sym.intern("sink_foreach_alias");

    let c_zero = m.consts.push(Const::Int32(0));
    let c_prop_str = m.consts.push(Const::String(s_prop_f));
    let empty_shape = m.consts.push(Const::ObjectLiteral(Vec::new()));

    // Identity helper `idSelf(x) { return x; }` so two distinct SSA locals (`v_dead_this`
    // and `p_this` / `v_alias_a` and `v_alias_b`) share concrete Rung-2 PTA sites without
    // sharing a `peel_movs` root.
    let (f_id, b_id) = add_fn_in(&mut m, cid, "idSelf", FunctionKind::Function, 4);
    let p_id_x = m.functions[f_id.index()].params[3];
    let _ = push_op(
        &mut m,
        b_id,
        Op::Return {
            value: Some(p_id_x),
        },
        false,
    );

    // Non-aliasing method `touchOnly(self) { extNoop(0); }` with zero property loads on `self`.
    let (f_touch, b_tc) = add_fn_in(&mut m, cid, "touchOnly", FunctionKind::Function, 4);
    let v_np = get_global(&mut m, b_tc, s_noop);
    let v_z0 = load_const(&mut m, b_tc, c_zero);
    let _ = push_op(
        &mut m,
        b_tc,
        Op::Call {
            callee: v_np,
            this: None,
            args: vec![v_z0],
            kind: CallKind::Direct,
        },
        false,
    );
    let _ = push_op(&mut m, b_tc, Op::Return { value: None }, false);

    // Function 1 (`checkDeadCallPruning`): `v_dead` shares PTA site `s_shared` with `v_live`,
    // has no `LoadProp` on `s_shared`, and is followed by 8 calls passing `v_live`.
    let (f_prune, b_pr0) = add_fn_in(
        &mut m,
        cid,
        "checkDeadCallPruning",
        FunctionKind::Function,
        3,
    );
    let (_, v_shared) = push_op(&mut m, b_pr0, Op::AllocObject { shape: empty_shape }, true);
    let (_, v_id_fn1) = push_op(
        &mut m,
        b_pr0,
        Op::DefineFunc {
            body: f_id,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 1,
        },
        true,
    );
    let (_, v_dead) = push_op(
        &mut m,
        b_pr0,
        Op::Call {
            callee: v_id_fn1,
            this: None,
            args: vec![v_shared],
            kind: CallKind::Direct,
        },
        true,
    );
    let (_, v_live_peer) = push_op(
        &mut m,
        b_pr0,
        Op::Call {
            callee: v_id_fn1,
            this: None,
            args: vec![v_shared],
            kind: CallKind::Direct,
        },
        true,
    );
    let (_, v_touch_fn) = push_op(
        &mut m,
        b_pr0,
        Op::DefineFunc {
            body: f_touch,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 1,
        },
        true,
    );
    let mut non_aliasing_calls = Vec::new();
    for _ in 0..8 {
        let (ciid, _) = push_op(
            &mut m,
            b_pr0,
            Op::Call {
                callee: v_touch_fn,
                this: None,
                args: vec![v_live_peer],
                kind: CallKind::Direct,
            },
            false,
        );
        non_aliasing_calls.push(ciid);
    }
    let _ = push_op(&mut m, b_pr0, Op::Return { value: None }, false);

    // Function 2 (`checkMultiWordLoadReachability`): >70 `LoadProp`s across 2 blocks to
    // exercise multi-word `ValueAliasLoads::word_masks` + `block_max_pos`.
    let (f_loads, b_ld0) = add_fn_in(
        &mut m,
        cid,
        "checkMultiWordLoadReachability",
        FunctionKind::Function,
        3,
    );
    let b_ld1 = add_block(&mut m, f_loads);
    link_edge(&mut m, b_ld0, b_ld1, EdgeKind::Normal);
    let (_, v_box_a) = push_op(&mut m, b_ld0, Op::AllocObject { shape: empty_shape }, true);
    let (_, v_box_other) = push_op(&mut m, b_ld0, Op::AllocObject { shape: empty_shape }, true);
    let (_, v_id_fn2) = push_op(
        &mut m,
        b_ld0,
        Op::DefineFunc {
            body: f_id,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 1,
        },
        true,
    );
    let (_, v_alias_dead) = push_op(
        &mut m,
        b_ld0,
        Op::Call {
            callee: v_id_fn2,
            this: None,
            args: vec![v_box_a],
            kind: CallKind::Direct,
        },
        true,
    );
    let (_, v_alias_reader) = push_op(
        &mut m,
        b_ld0,
        Op::Call {
            callee: v_id_fn2,
            this: None,
            args: vec![v_box_a],
            kind: CallKind::Direct,
        },
        true,
    );
    let v_t_alias = get_global(&mut m, b_ld0, s_src_alias);
    let _ = push_op(
        &mut m,
        b_ld0,
        Op::StoreProp {
            object: v_alias_dead,
            name: s_secret_f,
            value: v_t_alias,
        },
        false,
    );
    // 70 unrelated object loads so `loads.len() > 64` (2 `u64` words per block).
    let mut first_pad_iid = InstId::new(0);
    for idx in 0..70 {
        let (liid, _) = push_op(
            &mut m,
            b_ld0,
            Op::LoadProp {
                object: v_box_other,
                name: s_prop_f,
            },
            true,
        );
        if idx == 0 {
            first_pad_iid = liid;
        }
    }
    let _ = push_op(&mut m, b_ld0, Op::Branch { dest: b_ld1 }, false);
    let (true_load_iid, v_read_sec) = push_op(
        &mut m,
        b_ld1,
        Op::LoadProp {
            object: v_alias_reader,
            name: s_secret_f,
        },
        true,
    );
    let post_load_sink_iid = call_sink(&mut m, b_ld1, s_sink_load, v_read_sec);
    let _ = push_op(&mut m, b_ld1, Op::Return { value: None }, false);

    // Reactive component exercising `declareWatch` + `forEachUpdateFunction` alias evidence.
    let (f_watch_cb, b_wcb) = add_fn_in(&mut m, cid, "onWatch", FunctionKind::Function, 4);
    let p_w_this = m.functions[f_watch_cb.index()].params[2];
    let (_, v_w_sec) = push_op(
        &mut m,
        b_wcb,
        Op::LoadProp {
            object: p_w_this,
            name: s_secret_f,
        },
        true,
    );
    let _ = call_sink(&mut m, b_wcb, s_sink_watch, v_w_sec);
    let _ = push_op(&mut m, b_wcb, Op::Return { value: None }, false);

    let (f_fe_item, b_fei) = add_fn_in(&mut m, cid, "feItem", FunctionKind::Arrow, 4);
    let p_fe_item = m.functions[f_fe_item.index()].params[3];
    let _ = call_sink(&mut m, b_fei, s_sink_fe, p_fe_item);
    let _ = push_op(&mut m, b_fei, Op::Return { value: None }, false);

    let (comp_ctor, b_cpc) = add_fn_in(&mut m, cid, "AliasComp", FunctionKind::Constructor, 3);
    let p_cpc_this = m.functions[comp_ctor.index()].params[2];
    let (_, v_id_fn3) = push_op(
        &mut m,
        b_cpc,
        Op::DefineFunc {
            body: f_id,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 1,
        },
        true,
    );
    let (_, v_this_peer) = push_op(
        &mut m,
        b_cpc,
        Op::Call {
            callee: v_id_fn3,
            this: None,
            args: vec![p_cpc_this],
            kind: CallKind::Direct,
        },
        true,
    );
    let v_tw = get_global(&mut m, b_cpc, s_src_watch);
    let _ = push_op(
        &mut m,
        b_cpc,
        Op::StoreProp {
            object: v_this_peer,
            name: s_secret_f,
            value: v_tw,
        },
        false,
    );
    let v_cprop = load_const(&mut m, b_cpc, c_prop_str);
    let (_, v_wfn) = push_op(
        &mut m,
        b_cpc,
        Op::DefineFunc {
            body: f_watch_cb,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 1,
        },
        true,
    );
    let (dw_call_iid, _) = call_method(
        &mut m,
        b_cpc,
        p_cpc_this,
        s_decl_watch,
        vec![v_cprop, v_wfn],
        false,
    );
    let _ = push_op(
        &mut m,
        b_cpc,
        Op::Return {
            value: Some(p_cpc_this),
        },
        false,
    );

    let (comp_render, b_cpr) = add_fn_in(&mut m, cid, "initialRender", FunctionKind::Function, 3);
    let p_cpr_this = m.functions[comp_render.index()].params[2];
    let (_, v_arr_orig) = push_op(&mut m, b_cpr, Op::AllocArray { shape: None }, true);
    let (_, v_id_fn4) = push_op(
        &mut m,
        b_cpr,
        Op::DefineFunc {
            body: f_id,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 1,
        },
        true,
    );
    let (_, v_arr_alias) = push_op(
        &mut m,
        b_cpr,
        Op::Call {
            callee: v_id_fn4,
            this: None,
            args: vec![v_arr_orig],
            kind: CallKind::Direct,
        },
        true,
    );
    let v_tfe = get_global(&mut m, b_cpr, s_src_fe);
    let v_idx0 = load_const(&mut m, b_cpr, c_zero);
    let _ = push_op(
        &mut m,
        b_cpr,
        Op::StorePropIdx {
            object: v_arr_alias,
            index: v_idx0,
            value: v_tfe,
        },
        false,
    );
    let (_, v_fe_fn) = push_op(
        &mut m,
        b_cpr,
        Op::DefineFunc {
            body: f_fe_item,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 1,
        },
        true,
    );
    let (fe_call_iid, _) = call_method(
        &mut m,
        b_cpr,
        p_cpr_this,
        s_foreach,
        vec![v_idx0, v_arr_orig, v_fe_fn],
        false,
    );
    let _ = push_op(&mut m, b_cpr, Op::Return { value: None }, false);

    let (_, b_main) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    for f in [f_prune, f_loads] {
        let (_, vf) = push_op(
            &mut m,
            b_main,
            Op::DefineFunc {
                body: f,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
            true,
        );
        let _ = push_op(
            &mut m,
            b_main,
            Op::Call {
                callee: vf,
                this: None,
                args: Vec::new(),
                kind: CallKind::Direct,
            },
            false,
        );
    }
    let v_vpu_m = get_global(&mut m, b_main, s_vpu);
    let c_ir_n = m.consts.push(Const::String(s_init_render));
    let c_ir_m = m.consts.push(Const::method_ref(comp_render));
    let c_cnt1 = m.consts.push(Const::Int32(1));
    let comp_members = m.consts.push_array(vec![c_ir_n, c_ir_m, c_cnt1]);
    let (_, v_comp_cls) = push_op(
        &mut m,
        b_main,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: comp_ctor,
            heritage: Some(v_vpu_m),
            members: comp_members,
            member_attrs: Vec::new(),
            count: 1,
        })),
        true,
    );
    let (_, v_comp_inst) = push_op(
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
    let _ = call_method(&mut m, b_main, v_vpu_m, s_create, vec![v_comp_inst], false);
    let _ = push_op(&mut m, b_main, Op::Return { value: None }, false);

    let model2 = crate::platform::test_support::TestHostModel::new()
        .with_reactive_model(move |_m, _links, rm| {
            use erek_analysis::callgraph::reactive::{DeclareWatchCall, ViewRenderCall};
            rm.declare_watch_calls.insert(
                dw_call_iid,
                DeclareWatchCall {
                    recv: p_cpc_this,
                    cb: v_wfn,
                },
            );
            rm.view_render_calls.insert(
                fe_call_iid,
                ViewRenderCall::ForEachUpdate {
                    arr: v_arr_orig,
                    generators: Box::new([v_fe_fn]),
                },
            );
        })
        .with_view_edges(move |_ctx, idx, gap_edges| {
            idx.declare_watch_calls.insert(
                dw_call_iid,
                crate::reactive::DeclareWatchInfo {
                    recv_this: p_cpc_this,
                    prop_arg: v_cprop,
                    watch_funcs: vec![f_watch_cb],
                },
            );
            idx.foreach_update_calls.insert(
                fe_call_iid,
                crate::reactive::ForEachUpdateInfo {
                    arr: v_arr_orig,
                    gen_funcs: vec![f_fe_item],
                    wrap_field: None,
                },
            );
            gap_edges.entry(dw_call_iid).or_default().push(f_watch_cb);
            gap_edges.entry(fe_call_iid).or_default().push(f_fe_item);
        })
        .into_arc();

    let cfg = TaintConfig {
        lifecycle_harness: true,
        platform_model: Some(model2),
        sources: vec![
            SourceSpec::GlobalLoad {
                name: "SRC_LOAD_ALIAS".to_owned(),
            },
            SourceSpec::GlobalLoad {
                name: "SRC_WATCH_ALIAS".to_owned(),
            },
            SourceSpec::GlobalLoad {
                name: "SRC_FOREACH_ALIAS".to_owned(),
            },
        ],
        sinks: vec![
            SinkSpec::Call {
                name: "sink_load_alias".to_owned(),
            },
            SinkSpec::Call {
                name: "sink_watch_alias".to_owned(),
            },
            SinkSpec::Call {
                name: "sink_foreach_alias".to_owned(),
            },
        ],
        ..TaintConfig::default()
    };

    let (dense, _) = run_taint_with_sparse_for_test(&m, &cfg, false);
    let (sparse, _) = run_taint_with_sparse_for_test(&m, &cfg, true);
    assert_eq!(sparse.hits.len(), 3);
    assert_eq!(sparse.hits.len(), dense.hits.len());
    for want in ["sink_load_alias", "sink_watch_alias", "sink_foreach_alias"] {
        assert!(
            sparse
                .hits
                .iter()
                .any(|h| h.sink == want && !h.path.is_empty())
        );
    }

    let reg = SummaryRegistry::with_builtins();
    let (cg, links, prop_stores, oracle, rm) = build_rung2_parts(&m, &cfg);
    let prob = TaintProblem::new_with_indexed_and_reactive(
        &m,
        Cow::Owned(links),
        prop_stores,
        &cg,
        oracle,
        &reg,
        &cfg,
        None,
        rm,
    );

    // 1. Dead `v_dead` sharing PTA site with `v_live_peer` is pruned at ALL 8 non-aliasing calls!
    for &ciid in &non_aliasing_calls {
        assert!(
            !prob.should_retain_local_at(v_dead, ciid),
            "dead local sharing PTA site must be pruned across non-aliasing Op::Call {ciid:?}"
        );
    }

    // 2. Multi-word `ValueAliasLoads` keeps `v_alias_dead` alive across block 0 -> `true_load_iid`
    //    (index > 64 -> word 1) and prunes it immediately after `true_load_iid`!
    assert!(prob.should_retain_local_at(v_alias_dead, first_pad_iid));
    assert!(prob.should_retain_local_at(v_alias_dead, true_load_iid));
    assert!(!prob.should_retain_local_at(v_alias_dead, post_load_sink_iid));

    // 3. `forEachUpdateFunction` retains and marks relevant `Local(v_arr_alias).[AnyIndex]`!
    assert!(prob.should_retain_local_at(v_arr_alias, fe_call_iid));
    let arr_fact = Fact::of(TaintFact::local(v_arr_alias).pushed(FieldKey::AnyIndex, 4));
    let _ = prob.sparse_fact_class(&m, comp_render, FactId(3), &arr_fact);
    assert!(prob.is_sparse_relevant(&m, comp_render, fe_call_iid, FactId(3), &arr_fact));
}

#[test]
fn foreach_wrap_field_projects_element_onto_wrapper_property_for_heap_and_local_arrays() {
    let (mut m, cid) = mk_esm_module("Ltest/WrappedForEachProjection;");
    let s_base_view = m.sym.intern("BaseView");
    let s_init_render = m.sym.intern("initialRender");
    let s_make_iter = m.sym.intern("makeIter");
    let s_each = m.sym.intern("each");
    let s_push = m.sym.intern("push");
    let s_ext_arr = m.sym.intern("extArr");
    let s_val = m.sym.intern("val");
    let s_idx = m.sym.intern("idx");
    let s_secret = m.sym.intern("secret");
    let s_safe = m.sym.intern("safe");
    let s_rows = m.sym.intern("rows");

    let s_src_state = m.sym.intern("SRC_STATE_ELEM");
    let s_src_nested = m.sym.intern("SRC_NESTED_SECRET");
    let s_src_pushed = m.sym.intern("SRC_PUSHED_SECRET");
    let s_src_local = m.sym.intern("SRC_LOCAL_ELEM");
    let s_src_ext_local = m.sym.intern("SRC_EXT_LOCAL_ELEM");

    let s_sink_state_val = m.sym.intern("sink_state_val");
    let s_sink_state_idx = m.sym.intern("sink_state_idx");
    let s_sink_nested_sec = m.sym.intern("sink_nested_secret");
    let s_sink_nested_safe = m.sym.intern("sink_nested_safe");
    let s_sink_nested_idx = m.sym.intern("sink_nested_idx");
    let s_sink_pushed_sec = m.sym.intern("sink_pushed_secret");
    let s_sink_pushed_safe = m.sym.intern("sink_pushed_safe");
    let s_sink_pushed_idx = m.sym.intern("sink_pushed_idx");
    let s_sink_local_val = m.sym.intern("sink_local_val");
    let s_sink_local_idx = m.sym.intern("sink_local_idx");
    let s_sink_ext_val = m.sym.intern("sink_ext_local_val");
    let s_sink_ext_idx = m.sym.intern("sink_ext_local_idx");

    let s_ok = m.sym.intern("ok");
    let c_ok = m.consts.push(Const::String(s_ok));
    let empty_obj_shape = m.consts.push(Const::ObjectLiteral(Vec::new()));
    let empty_arr_shape = m.consts.push_array(Vec::new());

    // Helper building `(wrapper) => { sink_val(wrapper.val); sink_idx(wrapper.idx); }`.
    let build_val_idx_cb = |m: &mut Module, name: &str, sink_val: Sym, sink_idx: Sym| -> FuncId {
        let (f_cb, b_cb) = add_fn_in(m, cid, name, FunctionKind::Arrow, 4);
        let p_wrap = m.functions[f_cb.index()].params[3];
        let (_, v_val) = push_op(
            m,
            b_cb,
            Op::LoadProp {
                object: p_wrap,
                name: s_val,
            },
            true,
        );
        let _ = call_sink(m, b_cb, sink_val, v_val);
        let (_, v_idx) = push_op(
            m,
            b_cb,
            Op::LoadProp {
                object: p_wrap,
                name: s_idx,
            },
            true,
        );
        let _ = call_sink(m, b_cb, sink_idx, v_idx);
        let _ = push_op(m, b_cb, Op::Return { value: None }, false);
        f_cb
    };

    // Helper building `(wrapper) => { sink_sec(wrapper.val.secret); sink_safe(wrapper.val.safe); sink_idx(wrapper.idx); }`.
    let build_nested_cb =
        |m: &mut Module, name: &str, sink_sec: Sym, sink_safe: Sym, sink_idx: Sym| -> FuncId {
            let (f_cb, b_cb) = add_fn_in(m, cid, name, FunctionKind::Arrow, 4);
            let p_wrap = m.functions[f_cb.index()].params[3];
            let (_, v_elem) = push_op(
                m,
                b_cb,
                Op::LoadProp {
                    object: p_wrap,
                    name: s_val,
                },
                true,
            );
            let (_, v_sec) = push_op(
                m,
                b_cb,
                Op::LoadProp {
                    object: v_elem,
                    name: s_secret,
                },
                true,
            );
            let _ = call_sink(m, b_cb, sink_sec, v_sec);
            let (_, v_sf) = push_op(
                m,
                b_cb,
                Op::LoadProp {
                    object: v_elem,
                    name: s_safe,
                },
                true,
            );
            let _ = call_sink(m, b_cb, sink_safe, v_sf);
            let (_, v_idx) = push_op(
                m,
                b_cb,
                Op::LoadProp {
                    object: p_wrap,
                    name: s_idx,
                },
                true,
            );
            let _ = call_sink(m, b_cb, sink_idx, v_idx);
            let _ = push_op(m, b_cb, Op::Return { value: None }, false);
            f_cb
        };

    let f_cb_state = build_val_idx_cb(&mut m, "cb_state", s_sink_state_val, s_sink_state_idx);
    let f_cb_nested = build_nested_cb(
        &mut m,
        "cb_nested",
        s_sink_nested_sec,
        s_sink_nested_safe,
        s_sink_nested_idx,
    );
    let f_cb_pushed = build_nested_cb(
        &mut m,
        "cb_pushed",
        s_sink_pushed_sec,
        s_sink_pushed_safe,
        s_sink_pushed_idx,
    );
    let f_cb_local = build_val_idx_cb(&mut m, "cb_local", s_sink_local_val, s_sink_local_idx);
    let f_cb_ext = build_val_idx_cb(&mut m, "cb_ext_local", s_sink_ext_val, s_sink_ext_idx);

    // Component constructor populating heap-backed state array `this.rows = [SRC_STATE_ELEM]`.
    let (comp_ctor, b_ctor) = add_fn_in(&mut m, cid, "ListComp", FunctionKind::Constructor, 3);
    let p_ctor_this = m.functions[comp_ctor.index()].params[2];
    let c_zero = m.consts.push(Const::Int32(0));
    let v_ctor_i0 = load_const(&mut m, b_ctor, c_zero);

    let (_, v_rows_arr) = push_op(
        &mut m,
        b_ctor,
        Op::AllocArray {
            shape: Some(empty_arr_shape),
        },
        true,
    );
    let v_src_s = get_global(&mut m, b_ctor, s_src_state);
    let _ = push_op(
        &mut m,
        b_ctor,
        Op::StorePropIdx {
            object: v_rows_arr,
            index: v_ctor_i0,
            value: v_src_s,
        },
        false,
    );
    let _ = push_op(
        &mut m,
        b_ctor,
        Op::StoreProp {
            object: p_ctor_this,
            name: s_rows,
            value: v_rows_arr,
        },
        false,
    );
    let _ = push_op(&mut m, b_ctor, Op::Return { value: None }, false);

    // `initialRender()` exercises fluent-builder `makeIter(arr).each(cb)` where `fe.arr` is not a direct operand of `.each(cb)`.
    let (comp_render, b_ren) = add_fn_in(&mut m, cid, "initialRender", FunctionKind::Function, 3);
    let p_ren_this = m.functions[comp_render.index()].params[2];
    let v_ren_i0 = load_const(&mut m, b_ren, c_zero);

    let emit_wrapped_iter =
        |m: &mut Module, arr: ValueId, cb_fid: FuncId| -> (InstId, InstId, ValueId) {
            let v_mk = get_global(m, b_ren, s_make_iter);
            let (mk_iid, v_builder) = push_op(
                m,
                b_ren,
                Op::Call {
                    callee: v_mk,
                    this: None,
                    args: vec![arr],
                    kind: CallKind::Direct,
                },
                true,
            );
            let (_, v_cb) = push_op(
                m,
                b_ren,
                Op::DefineFunc {
                    body: cb_fid,
                    env: EnvBase::Current,
                    captures: Vec::new(),
                    length: 1,
                },
                true,
            );
            let (each_iid, _) = call_method(m, b_ren, v_builder, s_each, vec![v_cb], false);
            (mk_iid, each_iid, v_cb)
        };

    // 1) Heap-backed state array `this.rows`.
    let (_, v_ren_rows) = push_op(
        &mut m,
        b_ren,
        Op::LoadProp {
            object: p_ren_this,
            name: s_rows,
        },
        true,
    );
    let (mk_state_iid, fe_state_iid, v_cb_state) =
        emit_wrapped_iter(&mut m, v_ren_rows, f_cb_state);

    // 2) Nested-field array `const recs = [{ secret: SRC_NESTED_SECRET, safe: "ok" }]`.
    let (_, v_rec_obj) = push_op(
        &mut m,
        b_ren,
        Op::AllocObject {
            shape: empty_obj_shape,
        },
        true,
    );
    let v_src_n = get_global(&mut m, b_ren, s_src_nested);
    let v_ok_n = load_const(&mut m, b_ren, c_ok);
    let _ = push_op(
        &mut m,
        b_ren,
        Op::StoreProp {
            object: v_rec_obj,
            name: s_secret,
            value: v_src_n,
        },
        false,
    );
    let _ = push_op(
        &mut m,
        b_ren,
        Op::StoreProp {
            object: v_rec_obj,
            name: s_safe,
            value: v_ok_n,
        },
        false,
    );
    let (_, v_recs_arr) = push_op(
        &mut m,
        b_ren,
        Op::AllocArray {
            shape: Some(empty_arr_shape),
        },
        true,
    );
    let _ = push_op(
        &mut m,
        b_ren,
        Op::StorePropIdx {
            object: v_recs_arr,
            index: v_ren_i0,
            value: v_rec_obj,
        },
        false,
    );
    let (mk_nested_iid, fe_nested_iid, v_cb_nested) =
        emit_wrapped_iter(&mut m, v_recs_arr, f_cb_nested);

    // 3) Summary-container array `const pushed = []; const rec = { safe: "ok" }; pushed.push(rec); rec.secret = SRC_PUSHED_SECRET`.
    let (_, v_pushed_arr) = push_op(
        &mut m,
        b_ren,
        Op::AllocArray {
            shape: Some(empty_arr_shape),
        },
        true,
    );
    let (_, v_pushed_rec) = push_op(
        &mut m,
        b_ren,
        Op::AllocObject {
            shape: empty_obj_shape,
        },
        true,
    );
    let v_ok_p = load_const(&mut m, b_ren, c_ok);
    let _ = push_op(
        &mut m,
        b_ren,
        Op::StoreProp {
            object: v_pushed_rec,
            name: s_safe,
            value: v_ok_p,
        },
        false,
    );
    let _ = call_method(
        &mut m,
        b_ren,
        v_pushed_arr,
        s_push,
        vec![v_pushed_rec],
        false,
    );
    let v_src_p = get_global(&mut m, b_ren, s_src_pushed);
    let _ = push_op(
        &mut m,
        b_ren,
        Op::StoreProp {
            object: v_pushed_rec,
            name: s_secret,
            value: v_src_p,
        },
        false,
    );
    let (mk_pushed_iid, fe_pushed_iid, v_cb_pushed) =
        emit_wrapped_iter(&mut m, v_pushed_arr, f_cb_pushed);

    // 4) Local array `const xs = [SRC_LOCAL_ELEM]`.
    let (_, v_local_arr) = push_op(
        &mut m,
        b_ren,
        Op::AllocArray {
            shape: Some(empty_arr_shape),
        },
        true,
    );
    let v_src_l = get_global(&mut m, b_ren, s_src_local);
    let _ = push_op(
        &mut m,
        b_ren,
        Op::StorePropIdx {
            object: v_local_arr,
            index: v_ren_i0,
            value: v_src_l,
        },
        false,
    );
    let (mk_local_iid, fe_local_iid, v_cb_local) =
        emit_wrapped_iter(&mut m, v_local_arr, f_cb_local);

    // Pure `TaintBase::Local` array (`const ext = extArr(); ext[0] = SRC_EXT_LOCAL_ELEM`) without a known heap site.
    let v_ext_fn = get_global(&mut m, b_ren, s_ext_arr);
    let (_, v_ext_arr) = push_op(
        &mut m,
        b_ren,
        Op::Call {
            callee: v_ext_fn,
            this: None,
            args: Vec::new(),
            kind: CallKind::Direct,
        },
        true,
    );
    let v_src_el = get_global(&mut m, b_ren, s_src_ext_local);
    let _ = push_op(
        &mut m,
        b_ren,
        Op::StorePropIdx {
            object: v_ext_arr,
            index: v_ren_i0,
            value: v_src_el,
        },
        false,
    );
    let (mk_ext_iid, fe_ext_iid, v_cb_ext) = emit_wrapped_iter(&mut m, v_ext_arr, f_cb_ext);
    let _ = push_op(&mut m, b_ren, Op::Return { value: None }, false);

    // `func_main_0` defines `ListComp extends BaseView`; `lifecycle_harness` instantiates it and runs `initialRender()`.
    let (_, b_main) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    let v_bv = get_global(&mut m, b_main, s_base_view);
    let c_ir_n = m.consts.push(Const::String(s_init_render));
    let c_ir_m = m.consts.push(Const::method_ref(comp_render));
    let c_cnt1 = m.consts.push(Const::Int32(1));
    let comp_members = m.consts.push_array(vec![c_ir_n, c_ir_m, c_cnt1]);
    let _ = push_op(
        &mut m,
        b_main,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: comp_ctor,
            heritage: Some(v_bv),
            members: comp_members,
            member_attrs: Vec::new(),
            count: 1,
        })),
        true,
    );
    let _ = push_op(&mut m, b_main, Op::Return { value: None }, false);

    let fe_specs = [
        (
            mk_state_iid,
            fe_state_iid,
            v_ren_rows,
            v_cb_state,
            f_cb_state,
        ),
        (
            mk_nested_iid,
            fe_nested_iid,
            v_recs_arr,
            v_cb_nested,
            f_cb_nested,
        ),
        (
            mk_pushed_iid,
            fe_pushed_iid,
            v_pushed_arr,
            v_cb_pushed,
            f_cb_pushed,
        ),
        (
            mk_local_iid,
            fe_local_iid,
            v_local_arr,
            v_cb_local,
            f_cb_local,
        ),
        (mk_ext_iid, fe_ext_iid, v_ext_arr, v_cb_ext, f_cb_ext),
    ];

    let model = crate::platform::test_support::TestHostModel::new()
        .with_reactive_model(move |_m, _links, rm| {
            use erek_analysis::callgraph::reactive::ViewRenderCall;
            for &(mk_iid, fe_iid, arr, cb_val, _) in &fe_specs {
                rm.view_render_calls.insert(
                    mk_iid,
                    ViewRenderCall::ForEachUpdate {
                        arr,
                        generators: Box::new([]),
                    },
                );
                rm.view_render_calls.insert(
                    fe_iid,
                    ViewRenderCall::ForEachUpdate {
                        arr,
                        generators: Box::new([cb_val]),
                    },
                );
            }
        })
        .with_view_edges(move |_ctx, idx, gap_edges| {
            for &(mk_iid, fe_iid, arr, _, cb_fid) in &fe_specs {
                idx.bookkeeping_noop_calls.insert(mk_iid);
                idx.foreach_update_calls.insert(
                    fe_iid,
                    crate::reactive::ForEachUpdateInfo {
                        arr,
                        gen_funcs: vec![cb_fid],
                        wrap_field: Some(s_val),
                    },
                );
                gap_edges.entry(fe_iid).or_default().push(cb_fid);
            }
        })
        .into_arc();

    let cfg = TaintConfig {
        lifecycle_harness: true,
        platform_model: Some(model),
        sources: vec![
            SourceSpec::GlobalLoad {
                name: "SRC_STATE_ELEM".to_owned(),
            },
            SourceSpec::GlobalLoad {
                name: "SRC_NESTED_SECRET".to_owned(),
            },
            SourceSpec::GlobalLoad {
                name: "SRC_PUSHED_SECRET".to_owned(),
            },
            SourceSpec::GlobalLoad {
                name: "SRC_LOCAL_ELEM".to_owned(),
            },
            SourceSpec::GlobalLoad {
                name: "SRC_EXT_LOCAL_ELEM".to_owned(),
            },
        ],
        sinks: vec![
            SinkSpec::Call {
                name: "sink_state_val".to_owned(),
            },
            SinkSpec::Call {
                name: "sink_state_idx".to_owned(),
            },
            SinkSpec::Call {
                name: "sink_nested_secret".to_owned(),
            },
            SinkSpec::Call {
                name: "sink_nested_safe".to_owned(),
            },
            SinkSpec::Call {
                name: "sink_nested_idx".to_owned(),
            },
            SinkSpec::Call {
                name: "sink_pushed_secret".to_owned(),
            },
            SinkSpec::Call {
                name: "sink_pushed_safe".to_owned(),
            },
            SinkSpec::Call {
                name: "sink_pushed_idx".to_owned(),
            },
            SinkSpec::Call {
                name: "sink_local_val".to_owned(),
            },
            SinkSpec::Call {
                name: "sink_local_idx".to_owned(),
            },
            SinkSpec::Call {
                name: "sink_ext_local_val".to_owned(),
            },
            SinkSpec::Call {
                name: "sink_ext_local_idx".to_owned(),
            },
        ],
        ..TaintConfig::default()
    };

    let (dense, _) = run_taint_with_sparse_for_test(&m, &cfg, false);
    let (sparse, _) = run_taint_with_sparse_for_test(&m, &cfg, true);

    let expected_tainted = [
        "sink_state_val",
        "sink_nested_secret",
        "sink_pushed_secret",
        "sink_local_val",
        "sink_ext_local_val",
    ];
    let expected_untainted = [
        "sink_state_idx",
        "sink_nested_safe",
        "sink_nested_idx",
        "sink_pushed_safe",
        "sink_pushed_idx",
        "sink_local_idx",
        "sink_ext_local_idx",
    ];

    for want in expected_tainted {
        assert!(
            sparse
                .hits
                .iter()
                .any(|h| h.sink == want && !h.path.is_empty()),
            "expected sparse taint hit on {want}, got {:?}",
            sparse.hits
        );
        assert!(
            dense.hits.iter().any(|h| h.sink == want),
            "expected dense taint hit on {want}, got {:?}",
            dense.hits
        );
    }
    for clean in expected_untainted {
        assert!(
            !sparse.hits.iter().any(|h| h.sink == clean),
            "unexpected false positive on {clean} (sparse): {:?}",
            sparse.hits
        );
        assert!(
            !dense.hits.iter().any(|h| h.sink == clean),
            "unexpected false positive on {clean} (dense): {:?}",
            dense.hits
        );
    }
}

#[test]
fn foreach_wrap_field_degrades_soundly_at_small_k_limits() {
    let (mut m, cid) = mk_esm_module("Ltest/WrappedForEachKLimit;");
    let s_each = m.sym.intern("eachWrapped");
    let s_val = m.sym.intern("val");
    let s_idx = m.sym.intern("idx");
    let s_secret = m.sym.intern("secret");
    let s_safe = m.sym.intern("safe");
    let s_ok = m.sym.intern("ok");
    let s_src = m.sym.intern("SRC_KLIM_SECRET");
    let s_sink_sec = m.sym.intern("sink_klim_secret");
    let s_sink_idx = m.sym.intern("sink_klim_idx");

    let c_ok = m.consts.push(Const::String(s_ok));
    let empty_obj_shape = m.consts.push(Const::ObjectLiteral(Vec::new()));
    let empty_arr_shape = m.consts.push_array(Vec::new());

    let (f_cb, b_cb) = add_fn_in(&mut m, cid, "cb_klim", FunctionKind::Arrow, 4);
    let p_wrap = m.functions[f_cb.index()].params[3];
    let (_, v_elem) = push_op(
        &mut m,
        b_cb,
        Op::LoadProp {
            object: p_wrap,
            name: s_val,
        },
        true,
    );
    let (_, v_sec) = push_op(
        &mut m,
        b_cb,
        Op::LoadProp {
            object: v_elem,
            name: s_secret,
        },
        true,
    );
    let _ = call_sink(&mut m, b_cb, s_sink_sec, v_sec);
    let (_, v_idx) = push_op(
        &mut m,
        b_cb,
        Op::LoadProp {
            object: p_wrap,
            name: s_idx,
        },
        true,
    );
    let _ = call_sink(&mut m, b_cb, s_sink_idx, v_idx);
    let _ = push_op(&mut m, b_cb, Op::Return { value: None }, false);

    let (_, b_main) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    let (_, v_obj) = push_op(
        &mut m,
        b_main,
        Op::AllocObject {
            shape: empty_obj_shape,
        },
        true,
    );
    let v_src = get_global(&mut m, b_main, s_src);
    let v_ok = load_const(&mut m, b_main, c_ok);
    let _ = push_op(
        &mut m,
        b_main,
        Op::StoreProp {
            object: v_obj,
            name: s_secret,
            value: v_src,
        },
        false,
    );
    let _ = push_op(
        &mut m,
        b_main,
        Op::StoreProp {
            object: v_obj,
            name: s_safe,
            value: v_ok,
        },
        false,
    );
    let (_, v_arr) = push_op(
        &mut m,
        b_main,
        Op::AllocArray {
            shape: Some(empty_arr_shape),
        },
        true,
    );
    let c_zero = m.consts.push(Const::Int32(0));
    let v_i0 = load_const(&mut m, b_main, c_zero);
    let _ = push_op(
        &mut m,
        b_main,
        Op::StorePropIdx {
            object: v_arr,
            index: v_i0,
            value: v_obj,
        },
        false,
    );
    let (_, v_cb) = push_op(
        &mut m,
        b_main,
        Op::DefineFunc {
            body: f_cb,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 1,
        },
        true,
    );
    let v_each = get_global(&mut m, b_main, s_each);
    let (fe_iid, _) = push_op(
        &mut m,
        b_main,
        Op::Call {
            callee: v_each,
            this: None,
            args: vec![v_arr, v_cb],
            kind: CallKind::Direct,
        },
        false,
    );
    let _ = push_op(&mut m, b_main, Op::Return { value: None }, false);

    let model = crate::platform::test_support::TestHostModel::new()
        .with_reactive_model(move |_m, _links, rm| {
            use erek_analysis::callgraph::reactive::ViewRenderCall;
            rm.view_render_calls.insert(
                fe_iid,
                ViewRenderCall::ForEachUpdate {
                    arr: v_arr,
                    generators: Box::new([v_cb]),
                },
            );
        })
        .with_view_edges(move |_ctx, idx, gap_edges| {
            idx.foreach_update_calls.insert(
                fe_iid,
                crate::reactive::ForEachUpdateInfo {
                    arr: v_arr,
                    gen_funcs: vec![f_cb],
                    wrap_field: Some(s_val),
                },
            );
            gap_edges.entry(fe_iid).or_default().push(f_cb);
        })
        .into_arc();

    let mk_cfg = |max_field_chain: usize| TaintConfig {
        max_field_chain,
        platform_model: Some(model.clone()),
        sources: vec![SourceSpec::GlobalLoad {
            name: "SRC_KLIM_SECRET".to_owned(),
        }],
        sinks: vec![
            SinkSpec::Call {
                name: "sink_klim_secret".to_owned(),
            },
            SinkSpec::Call {
                name: "sink_klim_idx".to_owned(),
            },
        ],
        ..TaintConfig::default()
    };

    // k_limit == 1: `[Named(val), Named(secret)]` clamps to `[Named(val)]`, keeping `wrapper.val.secret`
    // tainted while `wrapper.idx` remains untainted.
    let (rep_k1, _) = run_taint_with_sparse_for_test(&m, &mk_cfg(1), true);
    assert!(rep_k1.hits.iter().any(|h| h.sink == "sink_klim_secret"));
    assert!(!rep_k1.hits.iter().any(|h| h.sink == "sink_klim_idx"));

    // k_limit == 0: degrades soundly to whole-wrapper taint (`[]`) rather than dropping taint.
    let (rep_k0, _) = run_taint_with_sparse_for_test(&m, &mk_cfg(0), true);
    assert!(rep_k0.hits.iter().any(|h| h.sink == "sink_klim_secret"));
}

#[test]
fn scoped_param_sym_exact_channel_flow_isolates_from_context_any_and_sibling_params() {
    let (mut m, cid) = mk_esm_module("Lscoped/ParamIsolation;");
    let s_base_view = m.sym.intern("BaseView");
    let s_render = m.sym.intern("initialRender");
    let s_title = m.sym.intern("title");
    let s_tok = m.sym.intern("ctxToken");
    let s_write_fn = m.sym.intern("writeChannelHelper");
    let s_read_fn = m.sym.intern("readChannelHelper");
    let s_src_ctx_any = m.sym.intern("SRC_CTX_ANY");
    let s_src_param0 = m.sym.intern("SRC_SCOPED_PARAM0");
    let s_sink_p0_from_ctx = m.sym.intern("sink_p0_or_p1");
    let s_sink_p0 = m.sym.intern("sink_scoped_param0");
    let s_sink_p1 = m.sym.intern("sink_scoped_param1");
    let s_sink_ctx_named = m.sym.intern("sink_ctx_named");
    let s_sink_ctx_any = m.sym.intern("sink_ctx_any");

    // 1. Writer component A: writes `SRC_CTX_ANY` into `CONTEXT_ANY_SYM` ONLY.
    let (ctor_a, b_ctor_a) = add_fn_in(&mut m, cid, "WriterCtxAny", FunctionKind::Constructor, 3);
    let _ = push_op(&mut m, b_ctor_a, Op::Return { value: None }, false);
    let (render_a, b_ra) = add_fn_in(&mut m, cid, "renderA", FunctionKind::Function, 3);
    let v_src_ctx = get_global(&mut m, b_ra, s_src_ctx_any);
    let v_w_a = get_global(&mut m, b_ra, s_write_fn);
    let (write_ctx_any_iid, _) = push_op(
        &mut m,
        b_ra,
        Op::Call {
            callee: v_w_a,
            this: None,
            args: vec![v_src_ctx],
            kind: CallKind::Direct,
        },
        false,
    );
    let _ = push_op(&mut m, b_ra, Op::Return { value: None }, false);

    // 2. Writer component B: stores `SRC_SCOPED_PARAM0` on `{ title: src }` and writes `bag.title`
    //    into `scoped_param_sym(0)` via `channel_write_calls` (exercising both direct and LoadProp cut).
    let (ctor_b, b_ctor_b) = add_fn_in(&mut m, cid, "WriterParam0", FunctionKind::Constructor, 3);
    let _ = push_op(&mut m, b_ctor_b, Op::Return { value: None }, false);
    let (render_b, b_rb) = add_fn_in(&mut m, cid, "renderB", FunctionKind::Function, 3);
    let v_src_p0 = get_global(&mut m, b_rb, s_src_param0);
    let empty_shape = m.consts.push(Const::ObjectLiteral(Vec::new()));
    let (_, v_bag) = push_op(&mut m, b_rb, Op::AllocObject { shape: empty_shape }, true);
    let _ = push_op(
        &mut m,
        b_rb,
        Op::StoreProp {
            object: v_bag,
            name: s_title,
            value: v_src_p0,
        },
        false,
    );
    let (_, v_loaded_title) = push_op(
        &mut m,
        b_rb,
        Op::LoadProp {
            object: v_bag,
            name: s_title,
        },
        true,
    );
    let v_w_b = get_global(&mut m, b_rb, s_write_fn);
    let (write_p0_iid, _) = push_op(
        &mut m,
        b_rb,
        Op::Call {
            callee: v_w_b,
            this: None,
            args: vec![v_loaded_title],
            kind: CallKind::Direct,
        },
        false,
    );
    let _ = push_op(&mut m, b_rb, Op::Return { value: None }, false);

    // 3. Reader component P0: reads `scoped_param_sym(0)` via `readable_channel_props`.
    let (ctor_p0, b_ctor_p0) = add_fn_in(&mut m, cid, "ReaderParam0", FunctionKind::Constructor, 3);
    let _ = push_op(&mut m, b_ctor_p0, Op::Return { value: None }, false);
    let (render_p0, b_rp0) = add_fn_in(&mut m, cid, "renderP0", FunctionKind::Function, 3);
    let p_rp0_this = m.functions[render_p0.index()].params[2];
    let (_, v_p0_val) = push_op(
        &mut m,
        b_rp0,
        Op::LoadProp {
            object: p_rp0_this,
            name: s_title,
        },
        true,
    );
    let _ = call_sink(&mut m, b_rp0, s_sink_p0, v_p0_val);
    let _ = call_sink(&mut m, b_rp0, s_sink_p0_from_ctx, v_p0_val);
    let _ = push_op(&mut m, b_rp0, Op::Return { value: None }, false);

    // 4. Reader component P1: reads `scoped_param_sym(1)` via `readable_channel_props`.
    let (ctor_p1, b_ctor_p1) = add_fn_in(&mut m, cid, "ReaderParam1", FunctionKind::Constructor, 3);
    let _ = push_op(&mut m, b_ctor_p1, Op::Return { value: None }, false);
    let (render_p1, b_rp1) = add_fn_in(&mut m, cid, "renderP1", FunctionKind::Function, 3);
    let p_rp1_this = m.functions[render_p1.index()].params[2];
    let (_, v_p1_val) = push_op(
        &mut m,
        b_rp1,
        Op::LoadProp {
            object: p_rp1_this,
            name: s_title,
        },
        true,
    );
    let _ = call_sink(&mut m, b_rp1, s_sink_p1, v_p1_val);
    let _ = call_sink(&mut m, b_rp1, s_sink_p0_from_ctx, v_p1_val);
    let _ = push_op(&mut m, b_rp1, Op::Return { value: None }, false);

    // 5. Reader component CtxNamed & CtxAny: read `context_sym(s_tok)` and `CONTEXT_ANY_SYM`.
    let (ctor_cn, b_ctor_cn) =
        add_fn_in(&mut m, cid, "ReaderCtxNamed", FunctionKind::Constructor, 3);
    let _ = push_op(&mut m, b_ctor_cn, Op::Return { value: None }, false);
    let (render_cn, b_rcn) = add_fn_in(&mut m, cid, "renderCtxNamed", FunctionKind::Function, 3);
    let v_r_cn = get_global(&mut m, b_rcn, s_read_fn);
    let (read_ctx_named_iid, v_cn_val) = push_op(
        &mut m,
        b_rcn,
        Op::Call {
            callee: v_r_cn,
            this: None,
            args: Vec::new(),
            kind: CallKind::Direct,
        },
        true,
    );
    let _ = call_sink(&mut m, b_rcn, s_sink_ctx_named, v_cn_val);
    let _ = push_op(&mut m, b_rcn, Op::Return { value: None }, false);

    let (ctor_ca, b_ctor_ca) = add_fn_in(&mut m, cid, "ReaderCtxAny", FunctionKind::Constructor, 3);
    let _ = push_op(&mut m, b_ctor_ca, Op::Return { value: None }, false);
    let (render_ca, b_rca) = add_fn_in(&mut m, cid, "renderCtxAny", FunctionKind::Function, 3);
    let v_r_ca = get_global(&mut m, b_rca, s_read_fn);
    let (read_ctx_any_iid, v_ca_val) = push_op(
        &mut m,
        b_rca,
        Op::Call {
            callee: v_r_ca,
            this: None,
            args: Vec::new(),
            kind: CallKind::Direct,
        },
        true,
    );
    let _ = call_sink(&mut m, b_rca, s_sink_ctx_any, v_ca_val);
    let _ = push_op(&mut m, b_rca, Op::Return { value: None }, false);

    // Module init defines all 6 `BaseView` subclasses.
    let (f_init, b_main) = add_fn_in(&mut m, cid, "entry_init", FunctionKind::Function, 3);
    m.functions[f_init.index()].role = FuncRole::ModuleInit;
    if let Some(mrid) = m.classes[cid.index()].module_record
        && let Some(rec) = m.module_record_mut(mrid)
    {
        rec.entry_func = Some(f_init);
    }
    let v_bv = get_global(&mut m, b_main, s_base_view);
    let c_rn = m.consts.push(Const::String(s_render));
    let c_cnt1 = m.consts.push(Const::Int32(1));
    let mut def_cls = |ctor: FuncId, render_fn: FuncId| -> InstId {
        let cm = m.consts.push(Const::method_ref(render_fn));
        let members = m.consts.push_array(vec![c_rn, cm, c_cnt1]);
        push_op(
            &mut m,
            b_main,
            Op::DefineClass(Box::new(DefineClassData {
                ctor,
                heritage: Some(v_bv),
                members,
                member_attrs: Vec::new(),
                count: 1,
            })),
            true,
        )
        .0
    };
    let cls_a_iid = def_cls(ctor_a, render_a);
    let cls_b_iid = def_cls(ctor_b, render_b);
    let cls_p0_iid = def_cls(ctor_p0, render_p0);
    let cls_p1_iid = def_cls(ctor_p1, render_p1);
    let cls_cn_iid = def_cls(ctor_cn, render_cn);
    let cls_ca_iid = def_cls(ctor_ca, render_ca);
    let _ = push_op(&mut m, b_main, Op::Return { value: None }, false);

    let p0_sym = crate::reactive::scoped_param_sym(0);
    let p1_sym = crate::reactive::scoped_param_sym(1);
    let ctx_named_sym = crate::reactive::context_sym(s_tok);
    let ctx_any_sym = crate::reactive::CONTEXT_ANY_SYM;

    let model = crate::platform::test_support::TestHostModel::new()
        .with_taint(move |_ctx, idx| {
            for (rf, cs) in [
                (render_a, cls_a_iid),
                (render_b, cls_b_iid),
                (render_p0, cls_p0_iid),
                (render_p1, cls_p1_iid),
                (render_cn, cls_cn_iid),
                (render_ca, cls_ca_iid),
            ] {
                if idx.func_class_sites.len() <= rf.index() {
                    idx.func_class_sites.resize(rf.index() + 1, None);
                }
                idx.func_class_sites[rf.index()] = Some(cs);
            }
            idx.channel_write_calls.insert(
                write_ctx_any_iid,
                vec![ChannelValueOperand::new(ctx_any_sym, v_src_ctx)],
            );
            idx.channel_value_operands.push(ChannelValueWrite::new(
                ctx_any_sym,
                write_ctx_any_iid,
                v_src_ctx,
            ));

            idx.channel_write_calls.insert(
                write_p0_iid,
                vec![ChannelValueOperand::new(p0_sym, v_loaded_title)],
            );
            idx.channel_value_operands.push(ChannelValueWrite::new(
                p0_sym,
                write_p0_iid,
                v_loaded_title,
            ));

            idx.readable_channel_props.insert(
                ScopedPropKey::new(cid, Some(cls_p0_iid), s_title),
                vec![p0_sym],
            );
            idx.readable_channel_props.insert(
                ScopedPropKey::new(cid, Some(cls_p1_iid), s_title),
                vec![p1_sym],
            );
            idx.channel_read_calls
                .insert(read_ctx_named_iid, ctx_named_sym);
            idx.channel_read_calls.insert(read_ctx_any_iid, ctx_any_sym);

            idx.channel_global_readers.extend([
                (p0_sym, render_p0),
                (p1_sym, render_p1),
                (ctx_named_sym, render_cn),
                (ctx_any_sym, render_ca),
            ]);
            idx.rebuild_derived_channel_tables();
        })
        .into_arc();

    // Run 1: ONLY `SRC_CTX_ANY` tainted -> must hit `sink_ctx_named` & `sink_ctx_any`,
    // and NEVER hit `sink_scoped_param0`, `sink_scoped_param1`, or `sink_p0_or_p1`.
    let cfg_ctx_only = TaintConfig {
        lifecycle_harness: true,
        platform_model: Some(model.clone()),
        sources: vec![SourceSpec::GlobalLoad {
            name: "SRC_CTX_ANY".to_owned(),
        }],
        sinks: vec![
            SinkSpec::Call {
                name: "sink_scoped_param0".to_owned(),
            },
            SinkSpec::Call {
                name: "sink_scoped_param1".to_owned(),
            },
            SinkSpec::Call {
                name: "sink_p0_or_p1".to_owned(),
            },
            SinkSpec::Call {
                name: "sink_ctx_named".to_owned(),
            },
            SinkSpec::Call {
                name: "sink_ctx_any".to_owned(),
            },
        ],
        ..TaintConfig::default()
    };
    let (dense_ctx, _) = run_taint_with_sparse_for_test(&m, &cfg_ctx_only, false);
    let (sparse_ctx, _) = run_taint_with_sparse_for_test(&m, &cfg_ctx_only, true);
    assert_eq!(dense_ctx.hits.len(), sparse_ctx.hits.len());
    assert!(sparse_ctx.hits.iter().any(|h| h.sink == "sink_ctx_named"));
    assert!(sparse_ctx.hits.iter().any(|h| h.sink == "sink_ctx_any"));
    assert!(
        !sparse_ctx
            .hits
            .iter()
            .any(|h| h.sink == "sink_scoped_param0"
                || h.sink == "sink_scoped_param1"
                || h.sink == "sink_p0_or_p1"),
        "CONTEXT_ANY_SYM write must NEVER flow to scoped_param_sym readers: {:?}",
        sparse_ctx.hits
    );

    // Run 2: ONLY `SRC_SCOPED_PARAM0` tainted -> must hit `sink_scoped_param0` (and `sink_p0_or_p1`
    // via P0 only), and NEVER hit `sink_scoped_param1`, `sink_ctx_named`, or `sink_ctx_any`.
    let cfg_p0_only = TaintConfig {
        lifecycle_harness: true,
        platform_model: Some(model),
        sources: vec![SourceSpec::GlobalLoad {
            name: "SRC_SCOPED_PARAM0".to_owned(),
        }],
        sinks: vec![
            SinkSpec::Call {
                name: "sink_scoped_param0".to_owned(),
            },
            SinkSpec::Call {
                name: "sink_scoped_param1".to_owned(),
            },
            SinkSpec::Call {
                name: "sink_ctx_named".to_owned(),
            },
            SinkSpec::Call {
                name: "sink_ctx_any".to_owned(),
            },
        ],
        ..TaintConfig::default()
    };
    let (dense_p0, _) = run_taint_with_sparse_for_test(&m, &cfg_p0_only, false);
    let (sparse_p0, _) = run_taint_with_sparse_for_test(&m, &cfg_p0_only, true);
    assert_eq!(dense_p0.hits.len(), sparse_p0.hits.len());
    assert!(
        sparse_p0
            .hits
            .iter()
            .any(|h| h.sink == "sink_scoped_param0" && !h.path.is_empty()),
        "expected scoped_param_sym(0) hit with witness path, got {:?}",
        sparse_p0.hits
    );
    assert!(
        !sparse_p0.hits.iter().any(|h| h.sink == "sink_scoped_param1"
            || h.sink == "sink_ctx_named"
            || h.sink == "sink_ctx_any"),
        "scoped_param_sym(0) write must NOT flow to scoped_param_sym(1) or context readers: {:?}",
        sparse_p0.hits
    );
}

#[test]
fn foreach_update_three_arg_user_heap_options_and_arg0_sites_escape() {
    use super::super::escape::LocalSiteEscape;

    let (mut m, cid) = mk_esm_module("Lforeach/ThreeArgEscape;");
    let s_iter_helper = m.sym.intern("iterTemplate");
    let s_type_str = m.sym.intern("rowKind");
    let s_flag = m.sym.intern("flag");
    let s_src = m.sym.intern("SRC_FOREACH_ESC");
    let s_sink = m.sym.intern("sink_foreach_esc");

    let (f_cb, b_cb) = add_fn_in(&mut m, cid, "genCb", FunctionKind::Arrow, 3);
    let _ = push_op(&mut m, b_cb, Op::Return { value: None }, false);

    let (f_host, b_host) = add_fn_in(&mut m, cid, "hostRender", FunctionKind::Function, 3);
    let v_src = get_global(&mut m, b_host, s_src);
    let c_type = m.consts.push(Const::String(s_type_str));
    let v_type_prim = load_const(&mut m, b_host, c_type);

    let (arr_site, v_arr) = push_op(&mut m, b_host, Op::AllocArray { shape: None }, true);
    let (cb_site, v_cb) = push_op(
        &mut m,
        b_host,
        Op::DefineFunc {
            body: f_cb,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 1,
        },
        true,
    );

    // 1. User heap options object `optsObj` passed at `args[2]` of 3-arg `foreach_update_calls`.
    let empty_shape = m.consts.push(Const::ObjectLiteral(Vec::new()));
    let (opts_site, v_opts) = push_op(&mut m, b_host, Op::AllocObject { shape: empty_shape }, true);
    let _ = push_op(
        &mut m,
        b_host,
        Op::StoreProp {
            object: v_opts,
            name: s_flag,
            value: v_src,
        },
        false,
    );
    let v_helper1 = get_global(&mut m, b_host, s_iter_helper);
    let (fe_opts_call, _) = push_op(
        &mut m,
        b_host,
        Op::Call {
            callee: v_helper1,
            this: None,
            args: vec![v_type_prim, v_cb, v_opts],
            kind: CallKind::Direct,
        },
        false,
    );

    // 2. User heap object `idObj` passed at `args[0]` of 3-arg `foreach_update_calls`.
    let (id_obj_site, v_id_obj) =
        push_op(&mut m, b_host, Op::AllocObject { shape: empty_shape }, true);
    let v_helper2 = get_global(&mut m, b_host, s_iter_helper);
    let (fe_arg0_call, _) = push_op(
        &mut m,
        b_host,
        Op::Call {
            callee: v_helper2,
            this: None,
            args: vec![v_id_obj, v_arr, v_cb],
            kind: CallKind::Direct,
        },
        false,
    );

    // 3. Clean 3-arg `foreach_update_calls` with primitive `args[0]`, `arr` at `args[1]`, and
    //    modeled generator closure `cb` at `args[2]`: neither `arr_clean_site` nor `cb` escapes.
    let (arr_clean_site, v_arr_clean) =
        push_op(&mut m, b_host, Op::AllocArray { shape: None }, true);
    let v_helper3 = get_global(&mut m, b_host, s_iter_helper);
    let (fe_clean_call, _) = push_op(
        &mut m,
        b_host,
        Op::Call {
            callee: v_helper3,
            this: None,
            args: vec![v_type_prim, v_arr_clean, v_cb],
            kind: CallKind::Direct,
        },
        false,
    );
    let _ = push_op(&mut m, b_host, Op::Return { value: None }, false);

    // Entry init invokes `f_host` alongside a synthetic harness so both local and
    // cross-harness escape predicates run over `f_host`.
    let (f_harness, b_h) = add_fn_in(
        &mut m,
        cid,
        "__erek_lifecycle_harness__",
        FunctionKind::Function,
        3,
    );
    let _ = f_harness;
    let c_host = m.consts.push(Const::method_ref(f_host));
    let v_host_fn = load_const(&mut m, b_h, c_host);
    let _ = push_op(
        &mut m,
        b_h,
        Op::Call {
            callee: v_host_fn,
            this: None,
            args: Vec::new(),
            kind: CallKind::Direct,
        },
        false,
    );
    let _ = call_sink(&mut m, b_h, s_sink, v_host_fn);
    let _ = push_op(&mut m, b_h, Op::Return { value: None }, false);

    let model = crate::platform::test_support::TestHostModel::new()
        .with_view_edges(move |_ctx, idx, gap_edges| {
            idx.foreach_update_calls.insert(
                fe_opts_call,
                crate::reactive::ForEachUpdateInfo {
                    arr: v_arr,
                    gen_funcs: vec![f_cb],
                    wrap_field: None,
                },
            );
            idx.foreach_update_calls.insert(
                fe_arg0_call,
                crate::reactive::ForEachUpdateInfo {
                    arr: v_arr,
                    gen_funcs: vec![f_cb],
                    wrap_field: None,
                },
            );
            idx.foreach_update_calls.insert(
                fe_clean_call,
                crate::reactive::ForEachUpdateInfo {
                    arr: v_arr_clean,
                    gen_funcs: vec![f_cb],
                    wrap_field: None,
                },
            );
            for call_iid in [fe_opts_call, fe_arg0_call, fe_clean_call] {
                gap_edges.entry(call_iid).or_default().push(f_cb);
            }
        })
        .into_arc();

    let cfg = TaintConfig {
        lifecycle_harness: false,
        platform_model: Some(model),
        sources: vec![SourceSpec::GlobalLoad {
            name: "SRC_FOREACH_ESC".to_owned(),
        }],
        sinks: vec![SinkSpec::Call {
            name: "sink_foreach_esc".to_owned(),
        }],
        ..TaintConfig::default()
    };

    let reg = SummaryRegistry::with_builtins();
    let (cg, links, prop_stores, oracle, rm) = build_rung2_parts(&m, &cfg);
    let prob = TaintProblem::new_with_indexed_and_reactive(
        &m,
        Cow::Owned(links),
        prop_stores,
        &cg,
        oracle,
        &reg,
        &cfg,
        Some(f_harness),
        rm,
    );

    assert_eq!(
        prob.classify_local_site_escape(opts_site),
        LocalSiteEscape::Escapes,
        "user heap options object at args[2] must escape locally"
    );
    assert!(
        prob.site_escapes_upward_from_owner(opts_site),
        "user heap options object at args[2] must NOT be misclassified as a generator closure"
    );

    assert_eq!(
        prob.classify_local_site_escape(id_obj_site),
        LocalSiteEscape::Escapes,
        "user heap object at args[0] must escape locally"
    );
    assert!(
        prob.site_escapes_upward_from_owner(id_obj_site),
        "user heap object at args[0] must escape upward from owner"
    );

    assert_ne!(
        prob.classify_local_site_escape(arr_clean_site),
        LocalSiteEscape::Escapes,
        "iterated array with primitive args[0] and modeled generator closure args[2] stays local"
    );
    assert!(!prob.site_escapes_upward_from_owner(arr_clean_site));
    assert!(!prob.site_escapes_upward_from_owner(arr_site));
    assert!(!prob.site_can_exit_to_harness(arr_clean_site));
    assert!(!prob.site_can_exit_to_harness(cb_site));
}
