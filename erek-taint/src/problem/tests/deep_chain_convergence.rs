//! Wave 47 (`#97`–`#100`, `N20`) unit tests:
//! 1. Wrapper-only `@StorageLink` / `@Consume` (`createStorageLink`, `initializeConsume`,
//!    `setAndLink`) pruning from `channel_read_calls` & storage `wrapper_init_args`,
//!    with full sink parity across `this.prop`, `this.__prop.get()`, child `@Link`,
//!    `setAndLink` defaults, and direct `return GlobalStore.link(...)` / `GlobalStore.get(...)`;
//! 2. Rung-2 provably-primitive method return detection & `store_rule` suffix flattening
//!    (`len == 1` `[lastTotalCount]`), plus Rung-2 subsumed container chain depth cap;
//! 3. `Op::PutLexVar` Rung-2 heap subsumption avoiding redundant `Heap(env_site)` facts
//!    while preserving deep-field and whole-object closure sinks.

use std::borrow::Cow;

use erek_analysis::callgraph::CallGraph;
use erek_analysis::dataflow::Rung2AliasOracle;
use erek_analysis::dataflow::heap::FieldKey;
use erek_analysis::dataflow::pta::{PtaConfig, PtaParts, analyze_with_links_and_roots};
use erek_analysis::module_link::ModuleLinkTable;
use erek_ir::consts::LitMethodKind;
use erek_ir::module::{ClassData, ClassRole, EsModule, FuncRole, ModuleRecord, ModuleRecordKind};
use erek_ir::op::{BinOp, DefineClassData, EnvBase};
use erek_ir::ty::Ty;
use erek_ir::{
    Block, BlockId, CallKind, ClassId, Const, ConstId, FuncId, FunctionData, FunctionKind, Inst,
    InstId, LexEnvKind, Modifiers, Module, Op, Sym, Value, ValueDef, ValueId,
};

use crate::driver::{
    SinkSpec, SourceSpec, TaintConfig, TaintReport, run_taint_with_sparse_for_test,
};
use crate::fact::{Fact, TaintBase};
use crate::names::ClassPropStores;
use crate::oracle::Oracle;
use crate::reactive::{
    ChannelValueOperand, ChannelValueWrite, ContextProviderEdge, ContextProviderLink,
    ScopedPropKey, WrapperCandidateSite, WrapperOwnerProp,
};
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

fn lp(m: &mut Module, b: BlockId, object: ValueId, name: Sym) -> ValueId {
    push_op(m, b, Op::LoadProp { object, name }, true).1
}

fn sp(m: &mut Module, b: BlockId, object: ValueId, name: Sym, value: ValueId) -> InstId {
    push_op(
        m,
        b,
        Op::StoreProp {
            object,
            name,
            value,
        },
        false,
    )
    .0
}

fn lc(m: &mut Module, b: BlockId, cid: ConstId) -> ValueId {
    push_op(m, b, Op::LoadConst(cid), true).1
}

fn alloc_obj(m: &mut Module, b: BlockId, shape: ConstId) -> (InstId, ValueId) {
    push_op(m, b, Op::AllocObject { shape }, true)
}

fn call_new(m: &mut Module, b: BlockId, callee: ValueId, args: Vec<ValueId>) -> (InstId, ValueId) {
    push_op(
        m,
        b,
        Op::Call {
            callee,
            this: None,
            args,
            kind: CallKind::New,
        },
        true,
    )
}

fn call_dir(
    m: &mut Module,
    b: BlockId,
    callee: ValueId,
    args: Vec<ValueId>,
    res: bool,
) -> (InstId, ValueId) {
    push_op(
        m,
        b,
        Op::Call {
            callee,
            this: None,
            args,
            kind: CallKind::Direct,
        },
        res,
    )
}

fn call_sink(m: &mut Module, bid: BlockId, sink_sym: Sym, arg: ValueId) -> InstId {
    let callee = get_global(m, bid, sink_sym);
    call_dir(m, bid, callee, vec![arg], false).0
}

fn ret_val(m: &mut Module, b: BlockId, val: Option<ValueId>) -> InstId {
    push_op(m, b, Op::Return { value: val }, false).0
}

fn call_m_res(
    m: &mut Module,
    b: BlockId,
    recv: ValueId,
    msym: Sym,
    args: Vec<ValueId>,
) -> (InstId, ValueId) {
    let cal = lp(m, b, recv, msym);
    push_op(
        m,
        b,
        Op::Call {
            callee: cal,
            this: Some(recv),
            args,
            kind: CallKind::Dynamic,
        },
        true,
    )
}

fn cfg_of(srcs: &[&str], sinks: &[&str]) -> TaintConfig {
    TaintConfig {
        lifecycle_harness: false,
        sources: srcs
            .iter()
            .map(|&n| SourceSpec::GlobalLoad { name: n.to_owned() })
            .collect(),
        sinks: sinks
            .iter()
            .map(|&n| SinkSpec::Call { name: n.to_owned() })
            .collect(),
        ..TaintConfig::default()
    }
}

fn assert_dense_vs_sparse_equiv(
    m: &Module,
    cfg: &TaintConfig,
) -> (TaintReport, erek_analysis::dataflow::ifds::IfdsResult<Fact>) {
    let (dense, _) = run_taint_with_sparse_for_test(m, cfg, false);
    let (sparse, sparse_res) = run_taint_with_sparse_for_test(m, cfg, true);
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
    (sparse, sparse_res)
}

#[test]
fn wave47_wrapper_only_storage_and_consume_prune_ctor_channel_reads_soundly() {
    let (mut m, cid) = mk_esm_module("Lw47_wrapper_prune;");
    let empty_shape = m.consts.push(Const::ObjectLiteral(Vec::new()));
    let s_view_pu = m.sym.intern("BaseView");
    let s_app_storage = m.sym.intern("GlobalStore");
    let s_set_or_create = m.sym.intern("setOrCreate");
    let s_set_and_link = m.sym.intern("setAndLink");
    let s_link = m.sym.intern("link");
    let s_get = m.sym.intern("get");
    let s_create_sl = m.sym.intern("createStorageLink");
    let s_init_cons = m.sym.intern("initializeConsume");
    let s_add_prov = m.sym.intern("addProvidedVar");
    let s_synched_tw = m.sym.intern("TwoWayCell");
    let s_obs_simple = m.sym.intern("StateCell");
    let s_sl_prop = m.sym.intern("slProp");
    let s_bsl_prop = m.sym.intern("__slProp");
    let s_cons_prop = m.sym.intern("consProp");
    let s_bcons_prop = m.sym.intern("__consProp");
    let s_prov_prop = m.sym.intern("provProp");
    let s_bprov_prop = m.sym.intern("__provProp");
    let s_child_prop = m.sym.intern("childLink");
    let s_bchild_prop = m.sym.intern("__childLink");
    let s_sub = m.sym.intern("sub");
    let s_rerender = m.sym.intern("rerender");
    let s_src_sl = m.sym.intern("SRC_W47_SL");
    let s_src_cons = m.sym.intern("SRC_W47_CONS");
    let s_src_def = m.sym.intern("SRC_W47_DEF");
    let s_sink_sl_prop = m.sym.intern("sink_w47_sl_prop");
    let s_sink_sl_get = m.sym.intern("sink_w47_sl_get");
    let s_sink_cons_prop = m.sym.intern("sink_w47_cons_prop");
    let s_sink_def = m.sym.intern("sink_w47_def");
    let s_sink_child_link = m.sym.intern("sink_w47_child_link");
    let s_sink_direct_link = m.sym.intern("sink_w47_direct_link");
    let s_sink_direct_get = m.sym.intern("sink_w47_direct_get");

    let s_k1 = m.sym.intern("w47_sl_key");
    let s_k2 = m.sym.intern("w47_cons_key");
    let s_k3 = m.sym.intern("w47_def_key");
    let c_sl_key = m.consts.push(Const::String(s_k1));
    let c_cons_key = m.consts.push(Const::String(s_k2));
    let c_def_key = m.consts.push(Const::String(s_k3));
    let c_undef = m.consts.push(Const::Undefined);
    let c_zero = m.consts.push(Const::Int32(0));

    let mk_getter = |m: &mut Module, name: &str, backing: Sym| -> (FuncId, InstId, ValueId) {
        let (fg, bg) = add_fn_in(m, cid, name, FunctionKind::Getter, 3);
        let p_this = m.functions[fg.index()].params[2];
        let bw = lp(m, bg, p_this, backing);
        let (giid, val) = call_m_res(m, bg, bw, s_get, Vec::new());
        let _ = ret_val(m, bg, Some(val));
        (fg, giid, bw)
    };

    let (f_prov_ctor, b_pc) = add_fn_in(&mut m, cid, "ProvView_ctor", FunctionKind::Constructor, 3);
    let p_pc_this = m.functions[f_prov_ctor.index()].params[2];
    let (_, v_cons_box) = alloc_obj(&mut m, b_pc, empty_shape);
    let v_src_c = get_global(&mut m, b_pc, s_src_cons);
    let _ = sp(&mut m, b_pc, v_cons_box, s_sub, v_src_c);
    let v_obs_cls = get_global(&mut m, b_pc, s_obs_simple);
    let (prov_w_iid, v_prov_w) = call_new(&mut m, b_pc, v_obs_cls, vec![v_cons_box, p_pc_this]);
    let prov_store_iid = sp(&mut m, b_pc, p_pc_this, s_bprov_prop, v_prov_w);
    let v_ck0 = lc(&mut m, b_pc, c_cons_key);
    let (add_prov_iid, _) = call_m_res(&mut m, b_pc, p_pc_this, s_add_prov, vec![v_ck0, v_prov_w]);
    let _ = ret_val(&mut m, b_pc, Some(p_pc_this));
    let (f_prov_get, prov_get_iid, bw_prov) = mk_getter(&mut m, "ProvView_get", s_bprov_prop);

    let (f_child_ctor, b_cc) =
        add_fn_in(&mut m, cid, "ChildLink_ctor", FunctionKind::Constructor, 4);
    let p_cc_this = m.functions[f_child_ctor.index()].params[2];
    let p_cc_init = m.functions[f_child_ctor.index()].params[3];
    let v_stw_cls = get_global(&mut m, b_cc, s_synched_tw);
    let (child_w_iid, v_child_w) = call_new(&mut m, b_cc, v_stw_cls, vec![p_cc_init, p_cc_this]);
    let child_store_iid = sp(&mut m, b_cc, p_cc_this, s_bchild_prop, v_child_w);
    let _ = ret_val(&mut m, b_cc, Some(p_cc_this));
    let (f_child_get, child_get_iid, bw_child) = mk_getter(&mut m, "ChildLink_get", s_bchild_prop);

    let (f_child_rr, b_cr) = add_fn_in(&mut m, cid, "ChildLink_rr", FunctionKind::Function, 3);
    let p_cr_this = m.functions[f_child_rr.index()].params[2];
    let v_cr_p = lp(&mut m, b_cr, p_cr_this, s_child_prop);
    let v_cr_sub = lp(&mut m, b_cr, v_cr_p, s_sub);
    let _ = call_sink(&mut m, b_cr, s_sink_child_link, v_cr_sub);
    let _ = ret_val(&mut m, b_cr, None);

    let (f_photo_ctor, b_phc) =
        add_fn_in(&mut m, cid, "PhotoItem_ctor", FunctionKind::Constructor, 4);
    let p_ph_this = m.functions[f_photo_ctor.index()].params[2];
    let (v_slk, v_def0) = (lc(&mut m, b_phc, c_sl_key), lc(&mut m, b_phc, c_zero));
    let (create_sl_iid, v_sl_wrap) =
        call_m_res(&mut m, b_phc, p_ph_this, s_create_sl, vec![v_slk, v_def0]);
    let _ = sp(&mut m, b_phc, p_ph_this, s_bsl_prop, v_sl_wrap);
    let (v_u0, v_ck1) = (lc(&mut m, b_phc, c_undef), lc(&mut m, b_phc, c_cons_key));
    let (init_cons_iid, v_cons_wrap) =
        call_m_res(&mut m, b_phc, p_ph_this, s_init_cons, vec![v_u0, v_ck1]);
    let store_cons_iid = sp(&mut m, b_phc, p_ph_this, s_bcons_prop, v_cons_wrap);
    let ctor_ret_iid = ret_val(&mut m, b_phc, Some(p_ph_this));
    let (f_photo_get_sl, photo_sl_get_iid, bw_psl) =
        mk_getter(&mut m, "PhotoItem_get_sl", s_bsl_prop);
    let (f_photo_get_cons, photo_cons_get_iid, bw_pcons) =
        mk_getter(&mut m, "PhotoItem_get_cons", s_bcons_prop);

    let (f_photo_rr, b_prr) =
        add_fn_in(&mut m, cid, "PhotoItem_rerender", FunctionKind::Function, 4);
    let p_prr_this = m.functions[f_photo_rr.index()].params[2];
    let p_prr_child_cls = m.functions[f_photo_rr.index()].params[3];
    let v_r_sl = lp(&mut m, b_prr, p_prr_this, s_sl_prop);
    let v_r_sl_sub = lp(&mut m, b_prr, v_r_sl, s_sub);
    let _ = call_sink(&mut m, b_prr, s_sink_sl_prop, v_r_sl_sub);
    let v_r_bsl = lp(&mut m, b_prr, p_prr_this, s_bsl_prop);
    let (prr_bsl_get_iid, v_r_bsl_g) = call_m_res(&mut m, b_prr, v_r_bsl, s_get, Vec::new());
    let v_r_bsl_sub = lp(&mut m, b_prr, v_r_bsl_g, s_sub);
    let _ = call_sink(&mut m, b_prr, s_sink_sl_get, v_r_bsl_sub);
    let v_r_cons = lp(&mut m, b_prr, p_prr_this, s_cons_prop);
    let v_r_cons_sub = lp(&mut m, b_prr, v_r_cons, s_sub);
    let _ = call_sink(&mut m, b_prr, s_sink_cons_prop, v_r_cons_sub);
    let v_pass_bsl = lp(&mut m, b_prr, p_prr_this, s_bsl_prop);
    let (_, v_child_inst) = call_new(&mut m, b_prr, p_prr_child_cls, vec![v_pass_bsl]);
    let _ = call_m_res(&mut m, b_prr, v_child_inst, s_rerender, Vec::new());
    let _ = ret_val(&mut m, b_prr, None);

    let (f_ret_link, b_rl) = add_fn_in(&mut m, cid, "ret_direct_link", FunctionKind::Function, 3);
    let v_as_rl = get_global(&mut m, b_rl, s_app_storage);
    let v_k_rl = lc(&mut m, b_rl, c_sl_key);
    let (direct_link_iid, v_direct_h) = call_m_res(&mut m, b_rl, v_as_rl, s_link, vec![v_k_rl]);
    let _ = ret_val(&mut m, b_rl, Some(v_direct_h));

    let (f_main, b_main) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    let v_vpu = get_global(&mut m, b_main, s_view_pu);
    let mk_cls = |m: &mut Module,
                  b: BlockId,
                  ctor: FuncId,
                  entries: &[(Sym, FuncId, bool)]|
     -> (InstId, ValueId) {
        let mut arr = Vec::new();
        for &(ps, mf, is_get) in entries {
            arr.push(m.consts.push(Const::String(ps)));
            arr.push(if is_get {
                m.consts.push(Const::MethodRef {
                    func: mf,
                    kind: LitMethodKind::Getter,
                })
            } else {
                m.consts.push(Const::method_ref(mf))
            });
        }
        arr.push(m.consts.push(Const::Int32(entries.len() as u32)));
        let members = m.consts.push_array(arr);
        let cls = DefineClassData {
            ctor,
            heritage: Some(v_vpu),
            members,
            member_attrs: Vec::new(),
            count: entries.len() as u16,
        };
        push_op(m, b, Op::DefineClass(Box::new(cls)), true)
    };

    let (_prov_cls_iid, v_prov_cls) = mk_cls(
        &mut m,
        b_main,
        f_prov_ctor,
        &[(s_prov_prop, f_prov_get, true)],
    );
    let (_, v_child_cls) = mk_cls(
        &mut m,
        b_main,
        f_child_ctor,
        &[
            (s_child_prop, f_child_get, true),
            (s_rerender, f_child_rr, false),
        ],
    );
    let (photo_cls_iid, v_photo_cls) = mk_cls(
        &mut m,
        b_main,
        f_photo_ctor,
        &[
            (s_sl_prop, f_photo_get_sl, true),
            (s_cons_prop, f_photo_get_cons, true),
            (s_rerender, f_photo_rr, false),
        ],
    );

    let v_as_m = get_global(&mut m, b_main, s_app_storage);
    let (_, v_sl_box) = alloc_obj(&mut m, b_main, empty_shape);
    let v_src_s = get_global(&mut m, b_main, s_src_sl);
    let _ = sp(&mut m, b_main, v_sl_box, s_sub, v_src_s);
    let v_k_m = lc(&mut m, b_main, c_sl_key);
    let (soc_main_iid, _) = call_m_res(
        &mut m,
        b_main,
        v_as_m,
        s_set_or_create,
        vec![v_k_m, v_sl_box],
    );
    let _ = call_new(&mut m, b_main, v_prov_cls, Vec::new());
    let (_, v_photo_inst) = call_new(&mut m, b_main, v_photo_cls, vec![v_child_cls]);
    let _ = call_m_res(&mut m, b_main, v_photo_inst, s_rerender, vec![v_child_cls]);

    let v_dk_m = lc(&mut m, b_main, c_def_key);
    let v_src_d = get_global(&mut m, b_main, s_src_def);
    let (sal_unused_iid, v_sal_unused) = call_m_res(
        &mut m,
        b_main,
        v_as_m,
        s_set_and_link,
        vec![v_dk_m, v_src_d],
    );
    let (get_def_iid, v_got_def) = call_m_res(&mut m, b_main, v_as_m, s_get, vec![v_dk_m]);
    let _ = call_sink(&mut m, b_main, s_sink_def, v_got_def);

    let (_, v_fn_rl) = push_op(
        &mut m,
        b_main,
        Op::DefineFunc {
            body: f_ret_link,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 0,
        },
        true,
    );
    let (_, v_ret_h) = call_dir(&mut m, b_main, v_fn_rl, Vec::new(), true);
    let _ = call_sink(&mut m, b_main, s_sink_direct_link, v_ret_h);
    let (get_sl_iid, v_got_sl) = call_m_res(&mut m, b_main, v_as_m, s_get, vec![v_k_m]);
    let v_got_sl_sub = lp(&mut m, b_main, v_got_sl, s_sub);
    let _ = call_sink(&mut m, b_main, s_sink_direct_get, v_got_sl_sub);
    let _ = ret_val(&mut m, b_main, None);

    let sink_names = [
        "sink_w47_sl_prop",
        "sink_w47_sl_get",
        "sink_w47_cons_prop",
        "sink_w47_def",
        "sink_w47_child_link",
        "sink_w47_direct_link",
        "sink_w47_direct_get",
    ];
    let sl_chan = crate::reactive::channel_sym(crate::reactive::ChannelDomain::DOMAIN_0, s_k1);
    let cons_chan = crate::reactive::context_sym(s_k2);
    let def_chan = crate::reactive::channel_sym(crate::reactive::ChannelDomain::DOMAIN_0, s_k3);
    let model = crate::platform::test_support::TestHostModel::new()
        .with_reactive_model(move |_m, _links, rm| {
            use crate::platform::test_support::{
                channel_wrapper_site, consume_wrapper_site, observed_wrapper_site,
                two_way_wrapper_site,
            };
            use erek_analysis::callgraph::reactive::{ChannelApiCall, ContextProvideSite};
            rm.wrapper_calls.insert(
                prov_w_iid,
                observed_wrapper_site(f_prov_ctor, Some(v_cons_box)),
            );
            let prov_site = ContextProvideSite {
                func: f_prov_ctor,
                call_inst: add_prov_iid,
                alias: s_k2,
                value: v_prov_w,
            };
            rm.provide_calls_by_inst.insert(add_prov_iid, prov_site);
            rm.providers_by_alias
                .entry(s_k2)
                .or_default()
                .push(prov_site);
            rm.wrapper_calls.insert(
                child_w_iid,
                two_way_wrapper_site(f_child_ctor, Some(p_cc_init)),
            );
            rm.wrapper_calls.insert(
                create_sl_iid,
                channel_wrapper_site(
                    f_photo_ctor,
                    crate::reactive::ChannelDomain::DOMAIN_0,
                    Some(s_k1),
                    Some(v_def0),
                    true,
                ),
            );
            rm.wrapper_calls
                .insert(init_cons_iid, consume_wrapper_site(f_photo_ctor, s_k2));
            rm.wrapper_calls.insert(
                direct_link_iid,
                channel_wrapper_site(
                    f_ret_link,
                    crate::reactive::ChannelDomain::DOMAIN_0,
                    Some(s_k1),
                    None,
                    true,
                ),
            );
            rm.wrapper_calls.insert(
                sal_unused_iid,
                channel_wrapper_site(
                    f_main,
                    crate::reactive::ChannelDomain::DOMAIN_0,
                    Some(s_k3),
                    Some(v_src_d),
                    true,
                ),
            );
            rm.channel_api_calls.insert(
                soc_main_iid,
                ChannelApiCall::Write {
                    domain: crate::reactive::ChannelDomain::DOMAIN_0,
                    key: Some(s_k1),
                    value: v_sl_box,
                },
            );
            rm.channel_api_calls.insert(
                create_sl_iid,
                ChannelApiCall::Write {
                    domain: crate::reactive::ChannelDomain::DOMAIN_0,
                    key: Some(s_k1),
                    value: v_def0,
                },
            );
            rm.channel_api_calls.insert(
                sal_unused_iid,
                ChannelApiCall::Write {
                    domain: crate::reactive::ChannelDomain::DOMAIN_0,
                    key: Some(s_k3),
                    value: v_src_d,
                },
            );
            rm.channel_api_calls.insert(
                get_def_iid,
                ChannelApiCall::Read {
                    domain: crate::reactive::ChannelDomain::DOMAIN_0,
                    key: Some(s_k3),
                },
            );
            rm.channel_api_calls.insert(
                get_sl_iid,
                ChannelApiCall::Read {
                    domain: crate::reactive::ChannelDomain::DOMAIN_0,
                    key: Some(s_k1),
                },
            );
            rm.all_channel_writer_funcs[0] = Box::new([f_photo_ctor, f_main]);
            rm.channel_writer_funcs_by_key[0].insert(s_k1, Box::new([f_photo_ctor, f_main]));
            rm.channel_writer_funcs_by_key[0].insert(s_k3, Box::new([f_main]));
            rm.channel_write_site_count[0] = 3;
        })
        .with_taint(move |ctx, idx| {
            let mut context_provide_calls = std::collections::HashMap::new();
            context_provide_calls
                .insert(add_prov_iid, ContextProviderLink::new(cons_chan, v_prov_w));

            idx.wrapper_sites.extend([
                prov_w_iid,
                child_w_iid,
                create_sl_iid,
                init_cons_iid,
                direct_link_iid,
                sal_unused_iid,
            ]);
            idx.wrapper_val_sites.extend([
                v_prov_w,
                v_child_w,
                v_sl_wrap,
                v_cons_wrap,
                v_direct_h,
                v_sal_unused,
                bw_prov,
                bw_child,
                bw_psl,
                bw_pcons,
                v_r_bsl,
            ]);
            idx.wrapper_init_args.insert(prov_w_iid, v_cons_box);
            idx.wrapper_init_args.insert(child_w_iid, p_cc_init);
            idx.wrapper_init_args.insert(create_sl_iid, v_def0);
            idx.wrapper_init_args.insert(sal_unused_iid, v_src_d);
            idx.synched_two_way_inits.push((child_w_iid, p_cc_init));
            idx.wrapper_owner_props.insert(
                prov_w_iid,
                vec![
                    WrapperOwnerProp::new(prov_store_iid, p_pc_this, s_bprov_prop),
                    WrapperOwnerProp::new(prov_store_iid, p_pc_this, s_prov_prop),
                ],
            );
            idx.wrapper_owner_props.insert(
                child_w_iid,
                vec![
                    WrapperOwnerProp::new(child_store_iid, p_cc_this, s_bchild_prop),
                    WrapperOwnerProp::new(child_store_iid, p_cc_this, s_child_prop),
                ],
            );
            idx.wrapper_get_calls.insert(prov_get_iid, bw_prov);
            idx.wrapper_get_calls.insert(child_get_iid, bw_child);
            idx.wrapper_get_calls.insert(photo_sl_get_iid, bw_psl);
            idx.wrapper_get_calls.insert(photo_cons_get_iid, bw_pcons);
            idx.wrapper_get_calls.insert(prr_bsl_get_iid, v_r_bsl);
            idx.bookkeeping_noop_calls.insert(add_prov_iid);

            for hs in [create_sl_iid, direct_link_iid] {
                idx.channel_handles.insert(
                    hs,
                    crate::reactive::ChannelHandleInfo {
                        channel_sym: sl_chan,
                        is_two_way: true,
                    },
                );
            }
            idx.channel_handles.insert(
                sal_unused_iid,
                crate::reactive::ChannelHandleInfo {
                    channel_sym: def_chan,
                    is_two_way: true,
                },
            );
            idx.handle_get_calls
                .insert(photo_sl_get_iid, vec![create_sl_iid]);
            idx.handle_get_calls
                .insert(prr_bsl_get_iid, vec![create_sl_iid]);

            for prop in [s_sl_prop, s_bsl_prop] {
                idx.readable_channel_props.insert(
                    ScopedPropKey::new(cid, Some(photo_cls_iid), prop),
                    vec![sl_chan],
                );
                idx.writable_channel_props.insert(
                    ScopedPropKey::new(cid, Some(photo_cls_iid), prop),
                    vec![sl_chan],
                );
            }
            for prop in [s_cons_prop, s_bcons_prop] {
                idx.readable_channel_props.insert(
                    ScopedPropKey::new(cid, Some(photo_cls_iid), prop),
                    vec![cons_chan],
                );
            }
            idx.readable_wrapper_vals.insert(bw_psl, vec![sl_chan]);
            idx.readable_wrapper_vals.insert(v_r_bsl, vec![sl_chan]);
            idx.readable_wrapper_vals.insert(bw_pcons, vec![cons_chan]);
            idx.context_provider_links.push(ContextProviderEdge::new(
                init_cons_iid,
                add_prov_iid,
                v_prov_w,
            ));

            idx.channel_write_calls.insert(
                add_prov_iid,
                vec![ChannelValueOperand::new(cons_chan, v_cons_box)],
            );
            idx.channel_value_operands.push(ChannelValueWrite::new(
                cons_chan,
                add_prov_iid,
                v_cons_box,
            ));
            idx.channel_write_calls.insert(
                soc_main_iid,
                vec![ChannelValueOperand::new(sl_chan, v_sl_box)],
            );
            idx.channel_value_operands.push(ChannelValueWrite::new(
                sl_chan,
                soc_main_iid,
                v_sl_box,
            ));
            idx.channel_write_calls.insert(
                create_sl_iid,
                vec![ChannelValueOperand::new(sl_chan, v_def0)],
            );
            idx.channel_value_operands
                .push(ChannelValueWrite::new(sl_chan, create_sl_iid, v_def0));
            idx.channel_write_calls.insert(
                sal_unused_iid,
                vec![ChannelValueOperand::new(def_chan, v_src_d)],
            );
            idx.channel_value_operands.push(ChannelValueWrite::new(
                def_chan,
                sal_unused_iid,
                v_src_d,
            ));

            // Initial unpruned channel_read_calls before `prune_pure_wrapper_channel_reads`:
            idx.channel_read_calls.insert(create_sl_iid, sl_chan);
            idx.channel_read_calls.insert(init_cons_iid, cons_chan);
            idx.channel_read_calls.insert(direct_link_iid, sl_chan);
            idx.channel_read_calls.insert(sal_unused_iid, def_chan);
            idx.channel_read_calls.insert(get_def_iid, def_chan);
            idx.channel_read_calls.insert(get_sl_iid, sl_chan);

            idx.channel_global_readers.extend([
                (sl_chan, f_photo_get_sl),
                (sl_chan, f_photo_rr),
                (sl_chan, f_ret_link),
                (sl_chan, f_main),
                (cons_chan, f_photo_get_cons),
                (cons_chan, f_photo_rr),
                (def_chan, f_main),
            ]);

            let (_, handle_prop_stores) =
                idx.propagate_channel_handle_vals(ctx.module, ctx.links, ctx.static_lex_env);
            idx.handle_prop_stores = handle_prop_stores;

            let candidates = [
                WrapperCandidateSite::new(f_photo_ctor, create_sl_iid, Some(v_sl_wrap)),
                WrapperCandidateSite::new(f_photo_ctor, init_cons_iid, Some(v_cons_wrap)),
                WrapperCandidateSite::new(f_ret_link, direct_link_iid, Some(v_direct_h)),
                WrapperCandidateSite::new(f_main, sal_unused_iid, Some(v_sal_unused)),
            ];
            let mut read_calls = std::mem::take(&mut idx.channel_read_calls);
            let mut init_args = std::mem::take(&mut idx.wrapper_init_args);
            let pctx = crate::reactive::WrapperReadPruneCtx {
                module: ctx.module,
                links: ctx.links,
                func_class_sites: &idx.func_class_sites,
                readable_channel_props: &idx.readable_channel_props,
                wrapper_get_calls: &idx.wrapper_get_calls,
                wrapper_set_calls: &idx.wrapper_set_calls,
                handle_get_calls: &idx.handle_get_calls,
                handle_set_calls: &idx.handle_set_calls,
                bookkeeping_noop_calls: &idx.bookkeeping_noop_calls,
                context_provide_calls: &context_provide_calls,
                channel_handles: &idx.channel_handles,
                channel_write_calls: &idx.channel_write_calls,
            };
            crate::reactive::prune_pure_wrapper_channel_reads(
                &pctx,
                &candidates,
                &mut read_calls,
                &mut init_args,
            );
            idx.channel_read_calls = read_calls;
            idx.wrapper_init_args = init_args;
        })
        .into_arc();

    let mut cfg = cfg_of(&["SRC_W47_SL", "SRC_W47_CONS", "SRC_W47_DEF"], &sink_names);
    cfg.platform_model = Some(model);
    let links = ModuleLinkTable::build(&m);
    let rm = std::sync::Arc::new(
        cfg.platform_model
            .as_ref()
            .unwrap()
            .build_reactive_model(&m, &links),
    );
    let base_cg = CallGraph::build_with_reactive(&m, &links, &rm);
    let pta_cfg = PtaConfig {
        reactive_model: Some(std::sync::Arc::clone(&rm)),
        ..PtaConfig::default()
    };
    let PtaParts {
        graph: cg,
        tables,
        stats,
    } = analyze_with_links_and_roots(&m, &links, &base_cg, &pta_cfg, None).into_parts();
    let reg = SummaryRegistry::with_builtins();
    let prob = TaintProblem::new_with_indexed_and_reactive(
        &m,
        Cow::Borrowed(&links),
        ClassPropStores::build(&m),
        &cg,
        Oracle::rung2(Rung2AliasOracle::new(&m, tables, stats)),
        &reg,
        &cfg,
        None,
        Some(rm),
    );

    assert!(
        !prob
            .reactive
            .channel_read_calls
            .contains_key(&create_sl_iid)
    );
    assert!(!prob.reactive.wrapper_init_args.contains_key(&create_sl_iid));
    assert!(
        !prob
            .reactive
            .channel_read_calls
            .contains_key(&init_cons_iid)
    );
    assert!(
        !prob
            .reactive
            .channel_read_calls
            .contains_key(&sal_unused_iid)
    );
    assert!(
        !prob
            .reactive
            .wrapper_init_args
            .contains_key(&sal_unused_iid)
    );
    assert!(
        prob.reactive
            .channel_read_calls
            .contains_key(&direct_link_iid)
    );

    let (sparse_rep, ifds_res) = assert_dense_vs_sparse_equiv(&m, &cfg);
    for check_iid in [store_cons_iid, ctor_ret_iid] {
        for f in ifds_res.facts_at(check_iid, &Fact::Zero) {
            if let Fact::Taint(tf) = f {
                assert_ne!(tf.base, TaintBase::Local(v_sl_wrap));
                assert_ne!(tf.base, TaintBase::Local(v_cons_wrap));
                if tf.base == TaintBase::Local(p_ph_this) {
                    assert!(
                        !matches!(
                            tf.fields.elements().first(),
                            Some(&FieldKey::Named(p)) if p == s_bsl_prop || p == s_bcons_prop
                        ),
                        "PhotoItem_ctor must not carry unwrapped channel chains on Local(this): {tf:?}"
                    );
                }
            }
        }
    }
    for want in sink_names {
        assert!(
            sparse_rep.hits.iter().any(|h| h.sink == want),
            "expected hit on {want}, got: {:?}",
            sparse_rep.hits
        );
    }
}

#[test]
fn wave47_rung2_primitive_method_store_flattens_suffix_fields_and_caps_container_chains() {
    let (mut m, cid) = mk_esm_module("Lw47_prim_store;");
    let empty_shape = m.consts.push(Const::ObjectLiteral(Vec::new()));
    let s_string = m.sym.intern("String");
    let s_compute = m.sym.intern("computeCount");
    let s_id_prim = m.sym.intern("idPrim");
    let s_item = m.sym.intern("item");
    let s_thumb = m.sym.intern("thumbnail");
    let s_last_total = m.sym.intern("lastTotalCount");
    let s_media = m.sym.intern("media");
    let s_ds = m.sym.intern("dataSource");
    let s_clean = m.sym.intern("cleanField");
    let s_src = m.sym.intern("SRC_W47_THUMB");
    let s_sink_count = m.sym.intern("sink_w47_count");
    let s_sink_deep = m.sym.intern("sink_w47_deep_thumb");
    let s_sink_clean = m.sym.intern("sink_w47_clean");

    let (f_ds_ctor, b_dsc) =
        add_fn_in(&mut m, cid, "DataSource_ctor", FunctionKind::Constructor, 3);
    let p_dsc_this = m.functions[f_ds_ctor.index()].params[2];
    let _ = ret_val(&mut m, b_dsc, Some(p_dsc_this));

    let (f_compute, b_cmp) = add_fn_in(&mut m, cid, "computeCount", FunctionKind::Function, 3);
    let p_cmp_this = m.functions[f_compute.index()].params[2];
    let v_it = lp(&mut m, b_cmp, p_cmp_this, s_item);
    let v_str_fn = get_global(&mut m, b_cmp, s_string);
    let (_, v_str_res) = call_dir(&mut m, b_cmp, v_str_fn, vec![v_it], true);
    let _ = ret_val(&mut m, b_cmp, Some(v_str_res));

    let (f_id_prim, b_idp) = add_fn_in(&mut m, cid, "idPrim", FunctionKind::Function, 4);
    let p_idp_arg = m.functions[f_id_prim.index()].params[3];
    let _ = ret_val(&mut m, b_idp, Some(p_idp_arg));

    let c_cmp_n = m.consts.push(Const::String(s_compute));
    let c_cmp_m = m.consts.push(Const::method_ref(f_compute));
    let c_idp_n = m.consts.push(Const::String(s_id_prim));
    let c_idp_m = m.consts.push(Const::method_ref(f_id_prim));
    let c_cnt2 = m.consts.push(Const::Int32(2));
    let ds_members = m
        .consts
        .push_array(vec![c_cmp_n, c_cmp_m, c_idp_n, c_idp_m, c_cnt2]);

    let (_, b_main) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    let ds_cls_data = DefineClassData {
        ctor: f_ds_ctor,
        heritage: None,
        members: ds_members,
        member_attrs: Vec::new(),
        count: 2,
    };
    let (_, v_ds_cls) = push_op(&mut m, b_main, Op::DefineClass(Box::new(ds_cls_data)), true);
    let (_, v_ds) = call_new(&mut m, b_main, v_ds_cls, Vec::new());
    let (_, v_item) = alloc_obj(&mut m, b_main, empty_shape);
    let v_src = get_global(&mut m, b_main, s_src);
    let _ = sp(&mut m, b_main, v_item, s_thumb, v_src);
    let _ = sp(&mut m, b_main, v_ds, s_item, v_item);
    let (_, v_media) = alloc_obj(&mut m, b_main, empty_shape);
    let _ = sp(&mut m, b_main, v_media, s_item, v_item);
    let _ = sp(&mut m, b_main, v_ds, s_media, v_media);

    let (_, v_count) = call_m_res(&mut m, b_main, v_ds, s_compute, Vec::new());
    let _ = sp(&mut m, b_main, v_ds, s_last_total, v_count);
    let c_one = m.consts.push(Const::Int32(1));
    let v_one = lc(&mut m, b_main, c_one);
    let (_, v_two) = push_op(
        &mut m,
        b_main,
        Op::BinaryOp {
            op: BinOp::Add,
            lhs: v_one,
            rhs: v_one,
        },
        true,
    );
    let (_, v_id_prim) = call_m_res(&mut m, b_main, v_ds, s_id_prim, vec![v_two]);
    let (view_site, v_view) = alloc_obj(&mut m, b_main, empty_shape);
    let _ = sp(&mut m, b_main, v_view, s_ds, v_ds);

    let (read_cnt_iid, v_read_cnt) = push_op(
        &mut m,
        b_main,
        Op::LoadProp {
            object: v_ds,
            name: s_last_total,
        },
        true,
    );
    let _ = call_sink(&mut m, b_main, s_sink_count, v_read_cnt);
    let (read_ds_iid, v_r_ds) = push_op(
        &mut m,
        b_main,
        Op::LoadProp {
            object: v_view,
            name: s_ds,
        },
        true,
    );
    let v_r_clean = lp(&mut m, b_main, v_r_ds, s_clean);
    let _ = call_sink(&mut m, b_main, s_sink_clean, v_r_clean);
    let v_r_med = lp(&mut m, b_main, v_r_ds, s_media);
    let v_r_it = lp(&mut m, b_main, v_r_med, s_item);
    let v_r_th = lp(&mut m, b_main, v_r_it, s_thumb);
    let _ = call_sink(&mut m, b_main, s_sink_deep, v_r_th);
    let _ = ret_val(&mut m, b_main, None);

    let cfg = cfg_of(
        &["SRC_W47_THUMB"],
        &["sink_w47_count", "sink_w47_deep_thumb", "sink_w47_clean"],
    );
    let links = ModuleLinkTable::build(&m);
    let base_cg = CallGraph::build_with_links(&m, &links);
    let PtaParts {
        graph: cg,
        tables,
        stats,
    } = analyze_with_links_and_roots(&m, &links, &base_cg, &PtaConfig::default(), None)
        .into_parts();
    let reg = SummaryRegistry::with_builtins();
    let prob = TaintProblem::new_with_indexed(
        &m,
        Cow::Borrowed(&links),
        ClassPropStores::build(&m),
        &cg,
        Oracle::rung2(Rung2AliasOracle::new(&m, tables, stats)),
        &reg,
        &cfg,
        None,
    );
    assert!(prob.cannot_be_user_heap_site(v_count));
    assert!(prob.is_provably_primitive_value(v_count));
    assert!(prob.cannot_be_user_heap_site(v_id_prim));
    assert!(prob.is_provably_primitive_value(v_id_prim));

    let (sparse_rep, ifds_res) = assert_dense_vs_sparse_equiv(&m, &cfg);
    let mut saw_flat_last_total = false;
    for check_iid in [read_cnt_iid, read_ds_iid] {
        for f in ifds_res.facts_at(check_iid, &Fact::Zero) {
            if let Fact::Taint(tf) = f {
                if tf.fields.elements().first() == Some(&FieldKey::Named(s_last_total)) {
                    assert_eq!(
                        tf.fields.len(),
                        1,
                        "expected len==1 [lastTotalCount]: {tf:?}"
                    );
                    saw_flat_last_total = true;
                }
                if let TaintBase::Heap(hk) = tf.base
                    && hk.site() == Some(view_site)
                {
                    assert!(tf.fields.len() <= 3, "expected capped chain len<=3: {tf:?}");
                }
                if tf.base == TaintBase::Local(v_view) {
                    assert!(tf.fields.len() <= 3, "expected capped chain len<=3: {tf:?}");
                }
            }
        }
    }
    assert!(saw_flat_last_total);
    assert!(sparse_rep.hits.iter().any(|h| h.sink == "sink_w47_count"));
    assert!(
        sparse_rep
            .hits
            .iter()
            .any(|h| h.sink == "sink_w47_deep_thumb")
    );
    assert!(!sparse_rep.hits.iter().any(|h| h.sink == "sink_w47_clean"));
}

#[test]
fn wave47_put_lex_var_rung2_subsumption_avoids_env_reroot_and_preserves_sinks() {
    let (mut m, cid) = mk_esm_module("Lw47_put_lex_var;");
    let empty_shape = m.consts.push(Const::ObjectLiteral(Vec::new()));
    let s_ok = m.sym.intern("clean_ok");
    let c_clean_str = m.consts.push(Const::String(s_ok));
    let s_f1 = m.sym.intern("f1");
    let s_f2 = m.sym.intern("f2");
    let s_clean = m.sym.intern("clean");
    let s_src = m.sym.intern("SRC_W47_LEX");
    let s_sink_deep = m.sym.intern("sink_w47_lex_deep");
    let s_sink_whole = m.sym.intern("sink_w47_lex_whole");
    let s_sink_clean = m.sym.intern("sink_w47_lex_clean");

    let (f_cb, b_cb) = add_fn_in(&mut m, cid, "lex_cb", FunctionKind::Arrow, 3);
    let (_, v_cap) = push_op(
        &mut m,
        b_cb,
        Op::GetLexVar {
            env: EnvBase::Current,
            level: 0,
            slot: 0,
            kind: LexEnvKind::Plain,
        },
        true,
    );
    let v_c_f1 = lp(&mut m, b_cb, v_cap, s_f1);
    let v_c_f2 = lp(&mut m, b_cb, v_c_f1, s_f2);
    let cb_sink_iid = call_sink(&mut m, b_cb, s_sink_deep, v_c_f2);
    let _ = call_sink(&mut m, b_cb, s_sink_whole, v_cap);
    let v_c_clean = lp(&mut m, b_cb, v_cap, s_clean);
    let _ = call_sink(&mut m, b_cb, s_sink_clean, v_c_clean);
    let _ = ret_val(&mut m, b_cb, None);

    let (_, b_main) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    let (env_site, _) = push_op(
        &mut m,
        b_main,
        Op::NewLexEnv {
            parent: EnvBase::Current,
            num_vars: 1,
            kind: LexEnvKind::Plain,
        },
        true,
    );
    let (_, v_inner) = alloc_obj(&mut m, b_main, empty_shape);
    let v_src = get_global(&mut m, b_main, s_src);
    let _ = sp(&mut m, b_main, v_inner, s_f2, v_src);
    let (_, v_obj) = alloc_obj(&mut m, b_main, empty_shape);
    let _ = sp(&mut m, b_main, v_obj, s_f1, v_inner);
    let v_clean_v = lc(&mut m, b_main, c_clean_str);
    let _ = sp(&mut m, b_main, v_obj, s_clean, v_clean_v);
    let _ = push_op(
        &mut m,
        b_main,
        Op::PutLexVar {
            env: EnvBase::Current,
            level: 0,
            slot: 0,
            value: v_obj,
            kind: LexEnvKind::Plain,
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
            length: 0,
        },
        true,
    );
    let (call_cb_iid, _) = call_dir(&mut m, b_main, v_cb, Vec::new(), false);
    let _ = ret_val(&mut m, b_main, None);

    let cfg = cfg_of(
        &["SRC_W47_LEX"],
        &[
            "sink_w47_lex_deep",
            "sink_w47_lex_whole",
            "sink_w47_lex_clean",
        ],
    );
    let links = ModuleLinkTable::build(&m);
    let base_cg = CallGraph::build_with_links(&m, &links);
    let PtaParts {
        graph: cg,
        tables,
        stats,
    } = analyze_with_links_and_roots(&m, &links, &base_cg, &PtaConfig::default(), None)
        .into_parts();
    let reg = SummaryRegistry::with_builtins();
    let prob = TaintProblem::new_with_indexed(
        &m,
        Cow::Borrowed(&links),
        ClassPropStores::build(&m),
        &cg,
        Oracle::rung2(Rung2AliasOracle::new(&m, tables, stats)),
        &reg,
        &cfg,
        None,
    );
    assert!(prob.is_lex_slot_rung2_clean(env_site, 0));

    let (sparse_rep, ifds_res) = assert_dense_vs_sparse_equiv(&m, &cfg);
    for check_iid in [call_cb_iid, cb_sink_iid] {
        for f in ifds_res.facts_at(check_iid, &Fact::Zero) {
            if let Fact::Taint(tf) = f
                && let TaintBase::Heap(hk) = tf.base
            {
                assert_ne!(
                    hk.site(),
                    Some(env_site),
                    "unexpected Heap(env_site): {tf:?}"
                );
            }
        }
    }
    assert!(
        sparse_rep
            .hits
            .iter()
            .any(|h| h.sink == "sink_w47_lex_deep")
    );
    assert!(
        sparse_rep
            .hits
            .iter()
            .any(|h| h.sink == "sink_w47_lex_whole")
    );
    assert!(
        !sparse_rep
            .hits
            .iter()
            .any(|h| h.sink == "sink_w47_lex_clean")
    );
}

#[test]
fn eight_hop_reactive_handle_chain_flows_set_to_get_taint_end_to_end() {
    use erek_ir::function::{Edge, EdgeKind};
    use erek_ir::module::{ExportDecl, ImportDecl, ModuleRequest};
    use erek_ir::op::{ModuleVarKind, PhiInput};

    let mut m = Module::new();
    let sym_exp_handle = m.sym.intern("exportedHandle");
    let sym_prod_req = m.sym.intern("./HandleProducer");

    // Record 0: `LHandleProducer;` exports `exportedHandle`.
    let d_prod = m.sym.intern("LHandleProducer;");
    let prod_cid = ClassId::new(0);
    let mut c_prod = ClassData::new(d_prod, d_prod);
    c_prod.role = ClassRole::ModuleRecord;
    m.classes.push(c_prod);
    m.add_module_record(ModuleRecord {
        name: d_prod,
        owner_class: Some(prod_cid),
        entry_func: None,
        kind: ModuleRecordKind::Esm(EsModule {
            imports: Vec::new(),
            exports: vec![ExportDecl::Local {
                export_name: sym_exp_handle,
                local_name: sym_exp_handle,
            }],
            module_requests: Vec::new(),
        }),
    });

    // Record 1: `LHandleConsumer;` imports `exportedHandle` from `./HandleProducer`.
    let d_cons = m.sym.intern("LHandleConsumer;");
    let cons_cid = ClassId::new(1);
    let mut c_cons = ClassData::new(d_cons, d_cons);
    c_cons.role = ClassRole::ModuleRecord;
    m.classes.push(c_cons);
    m.add_module_record(ModuleRecord {
        name: d_cons,
        owner_class: Some(cons_cid),
        entry_func: None,
        kind: ModuleRecordKind::Esm(EsModule {
            imports: vec![ImportDecl::Regular {
                local_name: sym_exp_handle,
                import_name: sym_exp_handle,
                module_request: sym_prod_req,
            }],
            exports: Vec::new(),
            module_requests: vec![ModuleRequest {
                specifier: sym_prod_req,
                lazy: false,
            }],
        }),
    });

    let s_hub = m.sym.intern("ChannelHub");
    let s_link = m.sym.intern("openHandle");
    let s_set = m.sym.intern("set");
    let s_get = m.sym.intern("get");
    let s_key_tok = m.sym.intern("tokKey");
    let s_key_clean = m.sym.intern("cleanKey");
    let s_prop_h = m.sym.intern("holderHandle");
    let s_write_m = m.sym.intern("writeThroughHandle");
    let s_read_m = m.sym.intern("readThroughHandle");
    let s_src = m.sym.intern("SRC_EIGHT_HOP_HANDLE");
    let s_sink_hit = m.sym.intern("sink_eight_hop_handle");
    let s_sink_clean = m.sym.intern("sink_eight_hop_clean");
    let c_key_tok = m.consts.intern(Const::String(s_key_tok));
    let c_key_clean = m.consts.intern(Const::String(s_key_clean));
    let c_null = m.consts.intern(Const::Null);
    let c_zero = m.consts.intern(Const::Int32(0));

    // Producer init + nested closure:
    // Hop 0: `handle_site = ChannelHub.openHandle("tokKey")` -> `v0`
    // Hop 1: `v1 = Mov(v0)`
    // Hop 2: `v2 = Phi(v1, null)`
    // Hop 3: `PutLexVar(slot 0, v2)`
    // Hop 4: nested `prodPublish`: `v3 = GetLexVar(slot 0)`
    // Hop 5: `StoreModuleVar(0, v3)`
    let (f_prod_main, b_pm_entry) =
        add_fn_in(&mut m, prod_cid, "func_main_0", FunctionKind::Function, 3);
    let b_pm_alt = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    let b_pm_join = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    m.functions[f_prod_main.index()]
        .blocks
        .extend([b_pm_alt, b_pm_join]);
    m.blocks[b_pm_alt.index()].preds.push(Edge {
        from: b_pm_entry,
        kind: EdgeKind::Normal,
    });
    m.blocks[b_pm_join.index()].preds.extend([
        Edge {
            from: b_pm_entry,
            kind: EdgeKind::Normal,
        },
        Edge {
            from: b_pm_alt,
            kind: EdgeKind::Normal,
        },
    ]);
    let (f_prod_pub, b_prod_pub) =
        add_fn_in(&mut m, prod_cid, "prodPublish", FunctionKind::Function, 3);

    let v_hub = get_global(&mut m, b_pm_entry, s_hub);
    let v_ktok = lc(&mut m, b_pm_entry, c_key_tok);
    let (handle_site, v0) = call_m_res(&mut m, b_pm_entry, v_hub, s_link, vec![v_ktok]);
    let (_, v1) = push_op(&mut m, b_pm_entry, Op::Mov { src: v0 }, true);
    let _ = push_op(
        &mut m,
        b_pm_entry,
        Op::NewLexEnv {
            num_vars: 1,
            parent: EnvBase::Current,
            kind: LexEnvKind::Plain,
        },
        false,
    );
    let s_flag_cond = m.sym.intern("FLAG_COND");
    let v_cond = get_global(&mut m, b_pm_entry, s_flag_cond);
    let _ = push_op(
        &mut m,
        b_pm_entry,
        Op::CondBranch {
            cond: v_cond,
            true_dest: b_pm_join,
            false_dest: b_pm_alt,
        },
        false,
    );
    let v_null = lc(&mut m, b_pm_alt, c_null);
    let _ = push_op(&mut m, b_pm_alt, Op::Branch { dest: b_pm_join }, false);
    let (_, v2) = push_op(
        &mut m,
        b_pm_join,
        Op::Phi {
            entries: vec![
                PhiInput::normal(b_pm_entry, v1),
                PhiInput::normal(b_pm_alt, v_null),
            ],
        },
        true,
    );
    let _ = push_op(
        &mut m,
        b_pm_join,
        Op::PutLexVar {
            env: EnvBase::Current,
            level: 0,
            slot: 0,
            value: v2,
            kind: LexEnvKind::Plain,
        },
        false,
    );
    let (_, v_pub_fn) = push_op(
        &mut m,
        b_pm_join,
        Op::DefineFunc {
            body: f_prod_pub,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 0,
        },
        true,
    );
    let _ = call_dir(&mut m, b_pm_join, v_pub_fn, Vec::new(), false);
    let _ = ret_val(&mut m, b_pm_join, None);

    let (_, v3) = push_op(
        &mut m,
        b_prod_pub,
        Op::GetLexVar {
            env: EnvBase::Current,
            level: 0,
            slot: 0,
            kind: LexEnvKind::Plain,
        },
        true,
    );
    let _ = push_op(
        &mut m,
        b_prod_pub,
        Op::StoreModuleVar {
            index: 0,
            value: v3,
        },
        false,
    );
    let _ = ret_val(&mut m, b_prod_pub, None);

    // Consumer class:
    // Hop 6: `v4 = LoadModuleVar(External, 0)` in `HolderCtor`
    // Hop 7: `StoreProp(this, "holderHandle", v4)`
    // Hop 8: `v5 = LoadProp(this, "holderHandle")` in `writeThroughHandle` & `readThroughHandle`
    // Hop 9: `v6 = Mov(v5)` -> `v6.set(tainted)` and `out = v6_r.get(); sink(out)`
    let (f_holder_ctor, b_h_ctor) =
        add_fn_in(&mut m, cons_cid, "HolderCtor", FunctionKind::Constructor, 3);
    m.functions[f_holder_ctor.index()].modifiers = Modifiers::PUBLIC;
    let p_ctor_this = m.functions[f_holder_ctor.index()].params[2];
    let (_, v4) = push_op(
        &mut m,
        b_h_ctor,
        Op::LoadModuleVar {
            index: 0,
            kind: ModuleVarKind::External,
        },
        true,
    );
    let _ = sp(&mut m, b_h_ctor, p_ctor_this, s_prop_h, v4);
    let _ = ret_val(&mut m, b_h_ctor, Some(p_ctor_this));

    let (f_holder_write, b_h_write) = add_fn_in(
        &mut m,
        cons_cid,
        "writeThroughHandle",
        FunctionKind::Function,
        4,
    );
    m.functions[f_holder_write.index()].modifiers = Modifiers::PUBLIC;
    let p_w_this = m.functions[f_holder_write.index()].params[2];
    let p_w_arg = m.functions[f_holder_write.index()].params[3];
    let v5_w = lp(&mut m, b_h_write, p_w_this, s_prop_h);
    let (_, v6_w) = push_op(&mut m, b_h_write, Op::Mov { src: v5_w }, true);
    let (set_call_iid, _) = call_m_res(&mut m, b_h_write, v6_w, s_set, vec![p_w_arg]);
    let _ = ret_val(&mut m, b_h_write, None);

    let (f_holder_read, b_h_read) = add_fn_in(
        &mut m,
        cons_cid,
        "readThroughHandle",
        FunctionKind::Function,
        3,
    );
    m.functions[f_holder_read.index()].modifiers = Modifiers::PUBLIC;
    let p_r_this = m.functions[f_holder_read.index()].params[2];
    let v5_r = lp(&mut m, b_h_read, p_r_this, s_prop_h);
    let (_, v6_r) = push_op(&mut m, b_h_read, Op::Mov { src: v5_r }, true);
    let (get_call_iid, v_got) = call_m_res(&mut m, b_h_read, v6_r, s_get, Vec::new());
    let _ = call_sink(&mut m, b_h_read, s_sink_hit, v_got);
    let _ = ret_val(&mut m, b_h_read, None);

    let (f_cons_main, b_cm) = add_fn_in(&mut m, cons_cid, "func_main_0", FunctionKind::Function, 3);
    // Evaluate imported producer module init first (`import "./HandleProducer"`).
    let c_prod_init_ref = m.consts.push(Const::method_ref(f_prod_main));
    let v_prod_init = lc(&mut m, b_cm, c_prod_init_ref);
    let _ = call_dir(&mut m, b_cm, v_prod_init, Vec::new(), false);

    let cw_name = m.consts.intern(Const::String(s_write_m));
    let cw_ref = m.consts.push(Const::method_ref(f_holder_write));
    let cr_name = m.consts.intern(Const::String(s_read_m));
    let cr_ref = m.consts.push(Const::method_ref(f_holder_read));
    let c_two = m.consts.intern(Const::Int32(2));
    let holder_members = m.consts.push(Const::ArrayLiteral(vec![
        cw_name, cw_ref, cr_name, cr_ref, c_two,
    ]));
    let (_, v_holder_cls) = push_op(
        &mut m,
        b_cm,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: f_holder_ctor,
            heritage: None,
            members: holder_members,
            member_attrs: Vec::new(),
            count: 2,
        })),
        true,
    );
    let (_, v_holder) = call_new(&mut m, b_cm, v_holder_cls, Vec::new());
    let v_tainted = get_global(&mut m, b_cm, s_src);
    let _ = call_m_res(&mut m, b_cm, v_holder, s_write_m, vec![v_tainted]);
    let _ = call_m_res(&mut m, b_cm, v_holder, s_read_m, Vec::new());

    // Unrelated handle on `cleanKey` must NOT receive taint from `tokKey`.
    let v_hub2 = get_global(&mut m, b_cm, s_hub);
    let v_kclean = lc(&mut m, b_cm, c_key_clean);
    let (clean_handle_site, v_clean_h) = call_m_res(&mut m, b_cm, v_hub2, s_link, vec![v_kclean]);
    let (clean_get_iid, v_clean_val) = call_m_res(&mut m, b_cm, v_clean_h, s_get, Vec::new());
    let _ = call_sink(&mut m, b_cm, s_sink_clean, v_clean_val);
    let _ = lc(&mut m, b_cm, c_zero);
    let _ = ret_val(&mut m, b_cm, None);

    let tok_chan =
        crate::reactive::channel_sym(crate::reactive::ChannelDomain::DOMAIN_0, s_key_tok);
    let clean_chan =
        crate::reactive::channel_sym(crate::reactive::ChannelDomain::DOMAIN_0, s_key_clean);

    let model = crate::platform::test_support::TestHostModel::new()
        .with_reactive_model(move |_m, _links, rm| {
            use crate::platform::test_support::channel_wrapper_site;
            use erek_analysis::callgraph::reactive::ChannelApiCall;
            rm.wrapper_calls.insert(
                handle_site,
                channel_wrapper_site(
                    f_prod_main,
                    crate::reactive::ChannelDomain::DOMAIN_0,
                    Some(s_key_tok),
                    None,
                    true,
                ),
            );
            rm.wrapper_calls.insert(
                clean_handle_site,
                channel_wrapper_site(
                    f_cons_main,
                    crate::reactive::ChannelDomain::DOMAIN_0,
                    Some(s_key_clean),
                    None,
                    true,
                ),
            );
            rm.channel_api_calls.insert(
                set_call_iid,
                ChannelApiCall::Write {
                    domain: crate::reactive::ChannelDomain::DOMAIN_0,
                    key: Some(s_key_tok),
                    value: p_w_arg,
                },
            );
            rm.channel_api_calls.insert(
                get_call_iid,
                ChannelApiCall::Read {
                    domain: crate::reactive::ChannelDomain::DOMAIN_0,
                    key: Some(s_key_tok),
                },
            );
            rm.channel_api_calls.insert(
                clean_get_iid,
                ChannelApiCall::Read {
                    domain: crate::reactive::ChannelDomain::DOMAIN_0,
                    key: Some(s_key_clean),
                },
            );
            rm.all_channel_writer_funcs[0] = Box::new([f_holder_write]);
            rm.channel_writer_funcs_by_key[0].insert(s_key_tok, Box::new([f_holder_write]));
            rm.channel_write_site_count[0] = 1;
        })
        .with_taint(move |ctx, idx| {
            use erek_ir::query::peel_movs;

            idx.wrapper_sites.extend([handle_site, clean_handle_site]);
            idx.wrapper_val_sites.extend([v0, v_clean_h, v5_w, v5_r]);
            idx.bookkeeping_noop_calls
                .extend([handle_site, clean_handle_site]);
            idx.channel_handles.insert(
                handle_site,
                crate::reactive::ChannelHandleInfo {
                    channel_sym: tok_chan,
                    is_two_way: true,
                },
            );
            idx.channel_handles.insert(
                clean_handle_site,
                crate::reactive::ChannelHandleInfo {
                    channel_sym: clean_chan,
                    is_two_way: true,
                },
            );

            // Wire `handle_set_calls` and `handle_get_calls` purely from
            // `propagate_channel_handle_vals` (no hardcoded handle list at the
            // 9-hop consumer sites!), proving the sparse worklist resolves >6 hops.
            let (val_handles, handle_prop_stores) =
                idx.propagate_channel_handle_vals(ctx.module, ctx.links, ctx.static_lex_env);
            idx.handle_prop_stores = handle_prop_stores;

            let w_sites = val_handles
                .get(&v6_w)
                .cloned()
                .expect("9-hop writer receiver must resolve channel handle");
            let r_sites = val_handles
                .get(&v6_r)
                .cloned()
                .expect("9-hop reader receiver must resolve channel handle");
            let c_sites = val_handles
                .get(&v_clean_h)
                .cloned()
                .expect("clean handle receiver must resolve");
            assert_eq!(w_sites, vec![handle_site]);
            assert_eq!(r_sites, vec![handle_site]);
            assert_eq!(c_sites, vec![clean_handle_site]);

            let recv_w = peel_movs(ctx.module, v6_w);
            let recv_r = peel_movs(ctx.module, v6_r);
            let recv_c = peel_movs(ctx.module, v_clean_h);
            idx.wrapper_set_calls.insert(
                set_call_iid,
                crate::reactive::WrapperSetCall::new(recv_w, p_w_arg),
            );
            idx.handle_set_calls.insert(
                set_call_iid,
                crate::reactive::HandleSetCall::new(w_sites, p_w_arg),
            );
            idx.wrapper_get_calls.insert(get_call_iid, recv_r);
            idx.handle_get_calls.insert(get_call_iid, r_sites);
            idx.wrapper_get_calls.insert(clean_get_iid, recv_c);
            idx.handle_get_calls.insert(clean_get_iid, c_sites);

            idx.channel_value_operands.push(ChannelValueWrite::new(
                tok_chan,
                set_call_iid,
                p_w_arg,
            ));
            idx.channel_global_readers
                .extend([(tok_chan, f_holder_read), (clean_chan, f_cons_main)]);
        })
        .into_arc();

    let mut cfg = cfg_of(
        &["SRC_EIGHT_HOP_HANDLE"],
        &["sink_eight_hop_handle", "sink_eight_hop_clean"],
    );
    cfg.platform_model = Some(model);

    let (rep, _) = assert_dense_vs_sparse_equiv(&m, &cfg);
    assert!(
        rep.hits.iter().any(|h| h.sink == "sink_eight_hop_handle"),
        "expected end-to-end taint hit across >6-hop reactive handle chain, got {:?}",
        rep.hits
    );
    assert!(
        !rep.hits.iter().any(|h| h.sink == "sink_eight_hop_clean"),
        "distinct channel handle must stay untainted, got {:?}",
        rep.hits
    );
}

#[test]
fn ctor_conditional_multihop_this_alias_pre_init_read_widens_dyn_key_soundly() {
    use erek_ir::function::{Edge, EdgeKind};
    use erek_ir::op::PhiInput;

    // Class `KeyHolder`:
    //   constructor(flag) {
    //     let decoy = {};
    //     let maybeThis = flag ? this : decoy; // conditional `Phi` + 3-hop `LexVar` chain
    //     observeBeforeInit(maybeThis);        // reads `maybeThis.idxProp` (`undefined` when `flag`!)
    //     this.idxProp = 0;                    // numeric init AFTER `this.idxProp` could be observed!
    //   }
    // `observeBeforeInit` stashes `maybeThis.idxProp` (`"undefined"` / non-numeric key usage:
    // specifically `bag["undefined"] = SRC_PRE_INIT_THIS; sink(bag[String(preRead)])` vs
    // direct `classify_dyn_prop_key_precise(holder.idxProp)` check!).
    // Before fixing `for _ in 0..2` + `may_this_aliases` in `ctor_unconditionally_inits_prop_uncached`,
    // `maybeThis` was omitted from `this_aliases`, so `ctor_pre_prefix_safe` missed the pre-init
    // `maybeThis.idxProp` read and falsely classified `holder.idxProp` as `FieldKey::AnyIndex`!
    let (mut m, cid) = mk_esm_module("Lctor_may_this_pre_init;");
    let empty_shape = m.consts.push(Const::ObjectLiteral(Vec::new()));
    let s_idx = m.sym.intern("idxProp");
    let c_zero = m.consts.intern(Const::Int32(0));

    let (f_obs, b_obs) = add_fn_in(&mut m, cid, "observeBeforeInit", FunctionKind::Function, 4);
    let p_obs_arg = m.functions[f_obs.index()].params[3];
    let v_obs_read = lp(&mut m, b_obs, p_obs_arg, s_idx);
    let _ = ret_val(&mut m, b_obs, Some(v_obs_read));

    let (f_ctor, b_c_entry) = add_fn_in(&mut m, cid, "KeyHolderCtor", FunctionKind::Constructor, 4);
    let p_c_this = m.functions[f_ctor.index()].params[2];
    let p_c_flag = m.functions[f_ctor.index()].params[3];

    let b_c_false = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    let b_c_join = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    m.functions[f_ctor.index()]
        .blocks
        .extend([b_c_false, b_c_join]);
    m.blocks[b_c_false.index()].preds.push(Edge {
        from: b_c_entry,
        kind: EdgeKind::Normal,
    });
    m.blocks[b_c_join.index()].preds.extend([
        Edge {
            from: b_c_entry,
            kind: EdgeKind::Normal,
        },
        Edge {
            from: b_c_false,
            kind: EdgeKind::Normal,
        },
    ]);

    let _ = push_op(
        &mut m,
        b_c_entry,
        Op::NewLexEnv {
            num_vars: 3,
            parent: EnvBase::Current,
            kind: LexEnvKind::Plain,
        },
        false,
    );
    let _ = push_op(
        &mut m,
        b_c_entry,
        Op::CondBranch {
            cond: p_c_flag,
            true_dest: b_c_join,
            false_dest: b_c_false,
        },
        false,
    );
    let (_, v_decoy) = alloc_obj(&mut m, b_c_false, empty_shape);
    let _ = push_op(&mut m, b_c_false, Op::Branch { dest: b_c_join }, false);

    let (_, v_phi) = push_op(
        &mut m,
        b_c_join,
        Op::Phi {
            entries: vec![
                PhiInput::normal(b_c_entry, p_c_this),
                PhiInput::normal(b_c_false, v_decoy),
            ],
        },
        true,
    );
    // 3-hop `LexVar` chain (`slot 0 -> slot 1 -> slot 2`), exceeding the old 2-round loop.
    let mut cur_alias = v_phi;
    for slot in 0..3u16 {
        let _ = push_op(
            &mut m,
            b_c_join,
            Op::PutLexVar {
                env: EnvBase::Current,
                level: 0,
                slot,
                value: cur_alias,
                kind: LexEnvKind::Plain,
            },
            false,
        );
        cur_alias = push_op(
            &mut m,
            b_c_join,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot,
                kind: LexEnvKind::Plain,
            },
            true,
        )
        .1;
    }

    let c_obs_ref = m.consts.push(Const::method_ref(f_obs));
    let v_obs_fn = lc(&mut m, b_c_join, c_obs_ref);
    let _ = call_dir(&mut m, b_c_join, v_obs_fn, vec![cur_alias], false);

    let v_zero = lc(&mut m, b_c_join, c_zero);
    let _ = sp(&mut m, b_c_join, p_c_this, s_idx, v_zero);
    let _ = ret_val(&mut m, b_c_join, Some(p_c_this));

    let (_f_main, b_main) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    let empty_members = m.consts.push(Const::ArrayLiteral(vec![c_zero]));
    let (_, v_cls) = push_op(
        &mut m,
        b_main,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: f_ctor,
            heritage: None,
            members: empty_members,
            member_attrs: Vec::new(),
            count: 0,
        })),
        true,
    );
    let s_flag_rt = m.sym.intern("FLAG_RUNTIME");
    let v_flag = get_global(&mut m, b_main, s_flag_rt);
    let (_, v_inst) = call_new(&mut m, b_main, v_cls, vec![v_flag]);
    let v_key = lp(&mut m, b_main, v_inst, s_idx);
    let _ = ret_val(&mut m, b_main, Some(v_key));

    let cfg = cfg_of(&[], &[]);
    let links = ModuleLinkTable::build(&m);
    let base_cg = CallGraph::build_with_links(&m, &links);
    let PtaParts {
        graph: cg,
        tables,
        stats,
    } = analyze_with_links_and_roots(&m, &links, &base_cg, &PtaConfig::default(), None)
        .into_parts();
    let reg = SummaryRegistry::with_builtins();
    let prob = TaintProblem::new_with_indexed(
        &m,
        Cow::Borrowed(&links),
        ClassPropStores::build(&m),
        &cg,
        Oracle::rung2(Rung2AliasOracle::new(&m, tables, stats)),
        &reg,
        &cfg,
        None,
    );

    assert_eq!(
        prob.classify_dyn_prop_key_precise(v_key),
        FieldKey::AnyDynamic,
        "pre-init read through conditional 3-hop `this` alias must prevent unsound `AnyIndex` narrowing"
    );
}

#[test]
fn seventeen_and_thirty_five_merged_channel_handles_saturate_soundly_without_dropping_secret() {
    use erek_ir::op::ModuleVarKind;
    use erek_ir::query::peel_movs;

    for total_handles in [17usize, 35usize] {
        let (mut m, cid) = mk_esm_module("Lsaturated_channel_handles;");
        let empty_shape = m.consts.push(Const::ObjectLiteral(Vec::new()));
        let s_hub = m.sym.intern("ChannelHub");
        let s_open = m.sym.intern("openHandle");
        let s_set = m.sym.intern("set");
        let s_get = m.sym.intern("get");
        let s_get_dom1 = m.sym.intern("getDomain1");
        let s_secret = m.sym.intern("secret");
        let s_other_dom = m.sym.intern("otherDomainKey");
        let s_hprop = m.sym.intern("storedHandle");
        let s_src = m.sym.intern("SRC_SAT_SECRET");
        let s_sink_secret = m.sym.intern("sink_sat_secret");
        let s_sink_handle_get = m.sym.intern("sink_sat_handle_get");
        let s_sink_other_dom = m.sym.intern("sink_sat_other_domain");

        let c_secret = m.consts.intern(Const::String(s_secret));
        let c_other_dom = m.consts.intern(Const::String(s_other_dom));

        let (f_main, b_main) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
        let v_hub = get_global(&mut m, b_main, s_hub);

        // Handle #1 ("secret") passes through `Mov` -> `StoreModuleVar(0)`.
        let v_k_secret = lc(&mut m, b_main, c_secret);
        let (secret_hs, v_h_secret) = call_m_res(&mut m, b_main, v_hub, s_open, vec![v_k_secret]);
        let (_, v_h_secret_mov) = push_op(&mut m, b_main, Op::Mov { src: v_h_secret }, true);

        // Handles #2..=total_handles store directly into `StoreModuleVar(0)` first!
        let mut all_handles: Vec<(InstId, Sym)> = vec![(secret_hs, s_secret)];
        for idx_h in 2..=total_handles {
            let ks = m.sym.intern(&format!("decoy_{idx_h}"));
            let ck = m.consts.intern(Const::String(ks));
            let vk = lc(&mut m, b_main, ck);
            let (hs, vh) = call_m_res(&mut m, b_main, v_hub, s_open, vec![vk]);
            let _ = push_op(
                &mut m,
                b_main,
                Op::StoreModuleVar {
                    index: 0,
                    value: vh,
                },
                false,
            );
            all_handles.push((hs, ks));
        }
        // Now `StoreModuleVar(0, v_h_secret_mov)` arrives as the `total_handles`-th handle!
        let _ = push_op(
            &mut m,
            b_main,
            Op::StoreModuleVar {
                index: 0,
                value: v_h_secret_mov,
            },
            false,
        );

        let (_, v_merged_h) = push_op(
            &mut m,
            b_main,
            Op::LoadModuleVar {
                index: 0,
                kind: ModuleVarKind::Local,
            },
            true,
        );
        // Also store `v_merged_h` onto an object property to exercise `handle_prop_stores`
        // expansion without inserting `InstId(u32::MAX)` into `store_edges`.
        let (holder_site, v_holder) = alloc_obj(&mut m, b_main, empty_shape);
        let _ = sp(&mut m, b_main, v_holder, s_hprop, v_merged_h);
        let v_prop_h = lp(&mut m, b_main, v_holder, s_hprop);

        let v_tainted = get_global(&mut m, b_main, s_src);
        let (set_iid, _) = call_m_res(&mut m, b_main, v_merged_h, s_set, vec![v_tainted]);

        // Read back via `ChannelHub.get("secret")` AND via saturated `v_prop_h.get()`.
        let v_k_secret2 = lc(&mut m, b_main, c_secret);
        let (get_secret_iid, v_got_secret) =
            call_m_res(&mut m, b_main, v_hub, s_get, vec![v_k_secret2]);
        let _ = call_sink(&mut m, b_main, s_sink_secret, v_got_secret);

        let (handle_get_iid, v_got_handle) =
            call_m_res(&mut m, b_main, v_prop_h, s_get, Vec::new());
        let _ = call_sink(&mut m, b_main, s_sink_handle_get, v_got_handle);

        // Read from disjoint `DOMAIN_1` -> must remain untainted.
        let v_k_other = lc(&mut m, b_main, c_other_dom);
        let (get_dom1_iid, v_got_dom1) =
            call_m_res(&mut m, b_main, v_hub, s_get_dom1, vec![v_k_other]);
        let _ = call_sink(&mut m, b_main, s_sink_other_dom, v_got_dom1);
        let _ = ret_val(&mut m, b_main, None);

        let secret_chan =
            crate::reactive::channel_sym(crate::reactive::ChannelDomain::DOMAIN_0, s_secret);
        let other_dom_chan =
            crate::reactive::channel_sym(crate::reactive::ChannelDomain::DOMAIN_1, s_other_dom);
        let handles_for_rm = all_handles.clone();
        let handles_for_taint = all_handles;

        let model = crate::platform::test_support::TestHostModel::new()
            .with_reactive_model(move |_m, _links, rm| {
                use crate::platform::test_support::channel_wrapper_site;
                use erek_analysis::callgraph::reactive::ChannelApiCall;
                for &(hs, ks) in &handles_for_rm {
                    rm.wrapper_calls.insert(
                        hs,
                        channel_wrapper_site(
                            f_main,
                            crate::reactive::ChannelDomain::DOMAIN_0,
                            Some(ks),
                            None,
                            true,
                        ),
                    );
                }
                rm.channel_api_calls.insert(
                    set_iid,
                    ChannelApiCall::Write {
                        domain: crate::reactive::ChannelDomain::DOMAIN_0,
                        key: None,
                        value: v_tainted,
                    },
                );
                rm.channel_api_calls.insert(
                    get_secret_iid,
                    ChannelApiCall::Read {
                        domain: crate::reactive::ChannelDomain::DOMAIN_0,
                        key: Some(s_secret),
                    },
                );
                rm.channel_api_calls.insert(
                    get_dom1_iid,
                    ChannelApiCall::Read {
                        domain: crate::reactive::ChannelDomain::DOMAIN_1,
                        key: Some(s_other_dom),
                    },
                );
                rm.all_channel_writer_funcs[0] = Box::new([f_main]);
                rm.dyn_channel_writer_funcs[0] = Box::new([f_main]);
                rm.channel_write_site_count[0] = 1;
            })
            .with_taint(move |ctx, idx| {
                for &(hs, ks) in &handles_for_taint {
                    idx.wrapper_sites.insert(hs);
                    idx.bookkeeping_noop_calls.insert(hs);
                    if let Some(rv) = ctx.module.inst(hs).and_then(|i| i.result) {
                        idx.wrapper_val_sites.insert(rv);
                    }
                    let csym =
                        crate::reactive::channel_sym(crate::reactive::ChannelDomain::DOMAIN_0, ks);
                    idx.channel_handles.insert(
                        hs,
                        crate::reactive::ChannelHandleInfo {
                            channel_sym: csym,
                            is_two_way: true,
                        },
                    );
                }
                idx.wrapper_val_sites.extend([v_merged_h, v_prop_h]);

                let (val_handles, handle_prop_stores) =
                    idx.propagate_channel_handle_vals(ctx.module, ctx.links, ctx.static_lex_env);
                assert_eq!(
                    val_handles.get(&v_merged_h).map(Vec::as_slice),
                    Some(&[crate::reactive::SATURATED_CHANNEL_HANDLE][..]),
                    "carrier with {total_handles} handles must saturate to SATURATED_CHANNEL_HANDLE"
                );
                assert_eq!(
                    val_handles.get(&v_prop_h).map(Vec::as_slice),
                    Some(&[crate::reactive::SATURATED_CHANNEL_HANDLE][..])
                );
                idx.handle_prop_stores = handle_prop_stores;

                let recv_set = peel_movs(ctx.module, v_merged_h);
                let recv_get = peel_movs(ctx.module, v_prop_h);
                let sat_set = val_handles[&v_merged_h].clone();
                let sat_get = val_handles[&v_prop_h].clone();

                idx.wrapper_set_calls.insert(
                    set_iid,
                    crate::reactive::WrapperSetCall::new(recv_set, v_tainted),
                );
                idx.handle_set_calls.insert(
                    set_iid,
                    crate::reactive::HandleSetCall::new(sat_set, v_tainted),
                );
                idx.wrapper_get_calls.insert(handle_get_iid, recv_get);
                idx.handle_get_calls.insert(handle_get_iid, sat_get);

                idx.channel_read_calls.insert(get_secret_iid, secret_chan);
                idx.channel_read_calls.insert(get_dom1_iid, other_dom_chan);
                idx.channel_global_readers
                    .extend([(secret_chan, f_main), (other_dom_chan, f_main)]);
            })
            .into_arc();

        let mut cfg = cfg_of(
            &["SRC_SAT_SECRET"],
            &[
                "sink_sat_secret",
                "sink_sat_handle_get",
                "sink_sat_other_domain",
            ],
        );
        cfg.platform_model = Some(model);

        // Verify `store_edges` never receives raw `InstId(u32::MAX)`.
        let links = ModuleLinkTable::build(&m);
        let rm = std::sync::Arc::new(
            cfg.platform_model
                .as_ref()
                .unwrap()
                .build_reactive_model(&m, &links),
        );
        let base_cg = CallGraph::build_with_reactive(&m, &links, &rm);
        let pta_cfg = PtaConfig {
            reactive_model: Some(std::sync::Arc::clone(&rm)),
            ..PtaConfig::default()
        };
        let PtaParts {
            graph: cg,
            tables,
            stats,
        } = analyze_with_links_and_roots(&m, &links, &base_cg, &pta_cfg, None).into_parts();
        let reg = SummaryRegistry::with_builtins();
        let prob = TaintProblem::new_with_indexed_and_reactive(
            &m,
            Cow::Borrowed(&links),
            ClassPropStores::build(&m),
            &cg,
            Oracle::rung2(Rung2AliasOracle::new(&m, tables, stats)),
            &reg,
            &cfg,
            None,
            Some(rm),
        );
        let mut store_edges = std::collections::HashMap::new();
        prob.record_reactive_handle_prop_store_edges(&mut store_edges);
        let holder_edges = store_edges
            .get(&holder_site)
            .expect("holder store edges expanded");
        assert_eq!(holder_edges.len(), total_handles.min(32));
        assert!(!holder_edges.contains(&crate::reactive::SATURATED_CHANNEL_HANDLE));
        assert!(!store_edges.contains_key(&crate::reactive::SATURATED_CHANNEL_HANDLE));

        let (rep, _) = assert_dense_vs_sparse_equiv(&m, &cfg);
        assert!(
            rep.hits.iter().any(|h| h.sink == "sink_sat_secret"),
            "total_handles={total_handles}: `ChannelHub.get(\"secret\")` must detect taint through saturated handle: {:?}",
            rep.hits
        );
        assert!(
            rep.hits.iter().any(|h| h.sink == "sink_sat_handle_get"),
            "total_handles={total_handles}: saturated `h.get()` must detect taint: {:?}",
            rep.hits
        );
        assert!(
            !rep.hits.iter().any(|h| h.sink == "sink_sat_other_domain"),
            "total_handles={total_handles}: disjoint channel domain must stay untainted: {:?}",
            rep.hits
        );
    }
}

#[test]
fn thirty_five_sdk_factories_shared_callback_detects_sdk35_read_source_end_to_end() {
    use crate::platform::{CallbackPayloadSlot, PlatformNameRules};
    use crate::summary::{Summary, SummaryRule};

    #[derive(Debug)]
    struct ThirtyFiveSdkRules {
        factories: std::collections::HashMap<String, &'static str>,
    }

    impl ThirtyFiveSdkRules {
        fn build_catalog() -> Self {
            let mut factories = std::collections::HashMap::new();
            for i in 1..=35usize {
                let ret: &'static str = Box::leak(format!("Sdk{i}").into_boxed_str());
                factories.insert(format!("SdkCatalog.open{i}"), ret);
            }
            Self { factories }
        }
    }

    impl PlatformNameRules for ThirtyFiveSdkRules {
        fn factory_return_type(&self, callee_cand: &str) -> Option<&'static str> {
            self.factories.get(callee_cand).copied()
        }

        fn factory_callback_payload_formal(
            &self,
            _callee_cand: &str,
            _declared_visible_formals: usize,
        ) -> CallbackPayloadSlot {
            CallbackPayloadSlot::Formal(0)
        }

        fn is_sdk_receiver_candidate(&self, cand: &str) -> bool {
            cand.starts_with("Sdk")
        }
    }

    let (mut m, cid) = mk_esm_module("Lthirty_five_sdk_shared_cb;");
    let s_cat = m.sym.intern("SdkCatalog");
    let s_read = m.sym.intern("read");
    let s_sink = m.sym.intern("sink_sdk35_shared_cb");

    // Shared callback `cb(p) { sink_sdk35_shared_cb(p.read()); }`
    let (f_cb, b_cb) = add_fn_in(&mut m, cid, "sharedSdkCb", FunctionKind::Function, 4);
    let p_handle = m.functions[f_cb.index()].params[3];
    let (_, v_read_res) = call_m_res(&mut m, b_cb, p_handle, s_read, Vec::new());
    let _ = call_sink(&mut m, b_cb, s_sink, v_read_res);
    let _ = ret_val(&mut m, b_cb, None);

    let (_f_main, b_main) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    let v_cat = get_global(&mut m, b_main, s_cat);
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
    let mut extra_summaries = Vec::new();
    for i in 1..=35usize {
        let mname = format!("open{i}");
        let s_open = m.sym.intern(&mname);
        let _ = call_m_res(&mut m, b_main, v_cat, s_open, vec![v_cb]);
        extra_summaries.push(SummaryRule::exact(
            format!("SdkCatalog.{mname}"),
            1,
            Summary::new("sdk factory callback").spawn_callback(0),
        ));
    }
    let _ = ret_val(&mut m, b_main, None);

    let model = crate::platform::test_support::TestHostModel::new()
        .with_name_rules(std::sync::Arc::new(ThirtyFiveSdkRules::build_catalog()))
        .into_arc();
    let cfg = TaintConfig {
        lifecycle_harness: false,
        sources: vec![SourceSpec::CallReturn {
            name: "Sdk35.read".to_owned(),
        }],
        sinks: vec![SinkSpec::Call {
            name: "sink_sdk35_shared_cb".to_owned(),
        }],
        extra_summaries,
        platform_model: Some(model),
        ..TaintConfig::default()
    };

    let (rep, _) = assert_dense_vs_sparse_equiv(&m, &cfg);
    assert!(
        rep.hits.iter().any(|h| h.sink == "sink_sdk35_shared_cb"),
        "35th SDK factory sharing one callback must preserve `Sdk35.read` source hit: {:?}",
        rep.hits
    );
}

#[test]
fn ctor_sixty_four_step_alternating_lex_this_alias_inits_prop_in_linear_worklist() {
    let (mut m, cid) = mk_esm_module("Lctor_64_lex_this_chain;");
    let s_idx = m.sym.intern("idxProp");
    let c_zero = m.consts.intern(Const::Int32(0));

    let (f_ctor, b_ctor) = add_fn_in(&mut m, cid, "LinearKeyCtor", FunctionKind::Constructor, 3);
    let p_this = m.functions[f_ctor.index()].params[2];

    let _ = push_op(
        &mut m,
        b_ctor,
        Op::NewLexEnv {
            num_vars: 64,
            parent: EnvBase::Current,
            kind: LexEnvKind::Plain,
        },
        false,
    );
    let mut cur_alias = p_this;
    for slot in 0..64u16 {
        let _ = push_op(
            &mut m,
            b_ctor,
            Op::PutLexVar {
                env: EnvBase::Current,
                level: 0,
                slot,
                value: cur_alias,
                kind: LexEnvKind::Plain,
            },
            false,
        );
        cur_alias = push_op(
            &mut m,
            b_ctor,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot,
                kind: LexEnvKind::Plain,
            },
            true,
        )
        .1;
    }
    let v_zero = lc(&mut m, b_ctor, c_zero);
    let _ = sp(&mut m, b_ctor, cur_alias, s_idx, v_zero);
    let _ = ret_val(&mut m, b_ctor, Some(cur_alias));

    let (_f_main, b_main) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    let empty_members = m.consts.push(Const::ArrayLiteral(vec![c_zero]));
    let (_, v_cls) = push_op(
        &mut m,
        b_main,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: f_ctor,
            heritage: None,
            members: empty_members,
            member_attrs: Vec::new(),
            count: 0,
        })),
        true,
    );
    let (_, v_inst) = call_new(&mut m, b_main, v_cls, Vec::new());
    let v_key = lp(&mut m, b_main, v_inst, s_idx);
    let _ = ret_val(&mut m, b_main, Some(v_key));

    let cfg = cfg_of(&[], &[]);
    let links = ModuleLinkTable::build(&m);
    let base_cg = CallGraph::build_with_links(&m, &links);
    let PtaParts {
        graph: cg,
        tables,
        stats,
    } = analyze_with_links_and_roots(&m, &links, &base_cg, &PtaConfig::default(), None)
        .into_parts();
    let reg = SummaryRegistry::with_builtins();
    let prob = TaintProblem::new_with_indexed(
        &m,
        Cow::Borrowed(&links),
        ClassPropStores::build(&m),
        &cg,
        Oracle::rung2(Rung2AliasOracle::new(&m, tables, stats)),
        &reg,
        &cfg,
        None,
    );

    assert_eq!(
        prob.classify_dyn_prop_key_precise(v_key),
        FieldKey::AnyIndex,
        "64-step alternating PutLexVar/GetLexVar `this` alias chain must prove unconditional numeric init"
    );
}

#[test]
fn thirty_five_merged_one_way_handles_at_rung0_detect_h35_get_without_channel_leak_or_quadratic_prop_edges()
 {
    use erek_ir::op::ModuleVarKind;
    use erek_ir::query::peel_movs;

    let (mut m, cid) = mk_esm_module("Lthirty_five_one_way_rung0;");
    let empty_shape = m.consts.push(Const::ObjectLiteral(Vec::new()));
    let s_hub = m.sym.intern("ChannelHub");
    let s_open_one_way = m.sym.intern("openOneWay");
    let s_set = m.sym.intern("set");
    let s_get = m.sym.intern("get");
    let s_hprop = m.sym.intern("oneWaySlot");
    let s_src = m.sym.intern("SRC_ONE_WAY_35");
    let s_sink_h35_get = m.sym.intern("sink_one_way_h35_get");
    let s_sink_hub_get = m.sym.intern("sink_one_way_hub_get");
    let s_sink_cell_get = m.sym.intern("sink_unrelated_cell_get");
    let s_cell_cls = m.sym.intern("PlainStateCell");
    let c_zero = m.consts.intern(Const::Int32(0));

    let (f_main, b_main) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    let v_hub = get_global(&mut m, b_main, s_hub);

    // Register 35 distinct one-way handles (`is_two_way == false`); #35 is `"key_35"`.
    let mut all_handles: Vec<(InstId, ValueId, Sym)> = Vec::new();
    for idx_h in 1..=35usize {
        let ks = m.sym.intern(&format!("key_{idx_h}"));
        let ck = m.consts.intern(Const::String(ks));
        let vk = lc(&mut m, b_main, ck);
        let (hs, vh) = call_m_res(&mut m, b_main, v_hub, s_open_one_way, vec![vk]);
        let _ = push_op(
            &mut m,
            b_main,
            Op::StoreModuleVar {
                index: 0,
                value: vh,
            },
            false,
        );
        all_handles.push((hs, vh, ks));
    }

    let (_, v_merged_h) = push_op(
        &mut m,
        b_main,
        Op::LoadModuleVar {
            index: 0,
            kind: ModuleVarKind::Local,
        },
        true,
    );

    // Store `v_merged_h` onto 40 distinct holder objects to assert O(N) bounded `store_edges`
    // (`<= 32` edges per holder rather than `40 * 35 = 1,400` quadratic expansion).
    let mut holder_sites = Vec::new();
    for _ in 0..40usize {
        let (hsite, v_holder) = alloc_obj(&mut m, b_main, empty_shape);
        let _ = sp(&mut m, b_main, v_holder, s_hprop, v_merged_h);
        holder_sites.push(hsite);
    }

    // Write taint into saturated `v_merged_h.set(source())`.
    let v_tainted = get_global(&mut m, b_main, s_src);
    let (set_iid, _) = call_m_res(&mut m, b_main, v_merged_h, s_set, vec![v_tainted]);

    // Read directly from handle #35 (`h35.get()`, which was dropped past the 32-site `AllocSiteSet` cap!).
    let (_, v_h35, s_key35) = all_handles[34];
    let (h35_get_iid, v_got_h35) = call_m_res(&mut m, b_main, v_h35, s_get, Vec::new());
    let _ = call_sink(&mut m, b_main, s_sink_h35_get, v_got_h35);

    // Ordinary channel read `ChannelHub.get("key_35")` -> MUST stay clean because all 35 handles are one-way!
    let c_key35 = m.consts.intern(Const::String(s_key35));
    let v_k35_read = lc(&mut m, b_main, c_key35);
    let (hub_get_iid, v_got_hub) = call_m_res(&mut m, b_main, v_hub, s_get, vec![v_k35_read]);
    let _ = call_sink(&mut m, b_main, s_sink_hub_get, v_got_hub);

    // Unrelated local wrapper cell `PlainStateCell` (not a channel handle) -> MUST stay clean!
    let v_cell_cls = get_global(&mut m, b_main, s_cell_cls);
    let v_init0 = lc(&mut m, b_main, c_zero);
    let (cell_iid, v_cell) = call_new(&mut m, b_main, v_cell_cls, vec![v_init0]);
    let (cell_get_iid, v_got_cell) = call_m_res(&mut m, b_main, v_cell, s_get, Vec::new());
    let _ = call_sink(&mut m, b_main, s_sink_cell_get, v_got_cell);
    let _ = ret_val(&mut m, b_main, None);

    let key35_chan =
        crate::reactive::channel_sym(crate::reactive::ChannelDomain::DOMAIN_0, s_key35);
    let handles_for_rm: Vec<(InstId, Sym)> =
        all_handles.iter().map(|&(hs, _, ks)| (hs, ks)).collect();
    let handles_for_taint = handles_for_rm.clone();

    let model = crate::platform::test_support::TestHostModel::new()
        .with_reactive_model(move |_m, _links, rm| {
            use crate::platform::test_support::channel_wrapper_site;
            use erek_analysis::callgraph::reactive::ChannelApiCall;
            for &(hs, ks) in &handles_for_rm {
                rm.wrapper_calls.insert(
                    hs,
                    channel_wrapper_site(
                        f_main,
                        crate::reactive::ChannelDomain::DOMAIN_0,
                        Some(ks),
                        None,
                        false,
                    ),
                );
            }
            rm.channel_api_calls.insert(
                hub_get_iid,
                ChannelApiCall::Read {
                    domain: crate::reactive::ChannelDomain::DOMAIN_0,
                    key: Some(s_key35),
                },
            );
        })
        .with_taint(move |ctx, idx| {
            for &(hs, ks) in &handles_for_taint {
                idx.wrapper_sites.insert(hs);
                idx.bookkeeping_noop_calls.insert(hs);
                if let Some(rv) = ctx.module.inst(hs).and_then(|i| i.result) {
                    idx.wrapper_val_sites.insert(rv);
                }
                let csym =
                    crate::reactive::channel_sym(crate::reactive::ChannelDomain::DOMAIN_0, ks);
                idx.channel_handles.insert(
                    hs,
                    crate::reactive::ChannelHandleInfo {
                        channel_sym: csym,
                        is_two_way: false,
                    },
                );
            }
            idx.wrapper_sites.insert(cell_iid);
            idx.bookkeeping_noop_calls.insert(cell_iid);
            idx.wrapper_val_sites.extend([v_merged_h, v_cell]);
            idx.wrapper_init_args.insert(cell_iid, v_init0);

            let (val_handles, handle_prop_stores) =
                idx.propagate_channel_handle_vals(ctx.module, ctx.links, ctx.static_lex_env);
            assert_eq!(
                val_handles.get(&v_merged_h).map(Vec::as_slice),
                Some(&[crate::reactive::SATURATED_CHANNEL_HANDLE][..])
            );
            assert_eq!(
                val_handles.get(&v_h35).map(Vec::as_slice),
                Some(&[handles_for_taint[34].0][..])
            );
            idx.handle_prop_stores = handle_prop_stores;

            let recv_set = peel_movs(ctx.module, v_merged_h);
            idx.wrapper_set_calls.insert(
                set_iid,
                crate::reactive::WrapperSetCall::new(recv_set, v_tainted),
            );
            idx.handle_set_calls.insert(
                set_iid,
                crate::reactive::HandleSetCall::new(val_handles[&v_merged_h].clone(), v_tainted),
            );

            idx.wrapper_get_calls
                .insert(h35_get_iid, peel_movs(ctx.module, v_h35));
            idx.handle_get_calls
                .insert(h35_get_iid, val_handles[&v_h35].clone());

            idx.wrapper_get_calls
                .insert(cell_get_iid, peel_movs(ctx.module, v_cell));

            idx.channel_read_calls.insert(hub_get_iid, key35_chan);
            idx.channel_global_readers.push((key35_chan, f_main));
        })
        .into_arc();

    // Verify bounded `store_edges` (`<= 32` per holder across all 40 holders).
    {
        let mut r2_cfg = cfg_of(&["SRC_ONE_WAY_35"], &["sink_one_way_h35_get"]);
        r2_cfg.platform_model = Some(std::sync::Arc::clone(&model));
        let links = ModuleLinkTable::build(&m);
        let rm = std::sync::Arc::new(model.build_reactive_model(&m, &links));
        let base_cg = CallGraph::build_with_reactive(&m, &links, &rm);
        let pta_cfg = PtaConfig {
            reactive_model: Some(std::sync::Arc::clone(&rm)),
            ..PtaConfig::default()
        };
        let PtaParts {
            graph: cg,
            tables,
            stats,
        } = analyze_with_links_and_roots(&m, &links, &base_cg, &pta_cfg, None).into_parts();
        let reg = SummaryRegistry::with_builtins();
        let prob = TaintProblem::new_with_indexed_and_reactive(
            &m,
            Cow::Borrowed(&links),
            ClassPropStores::build(&m),
            &cg,
            Oracle::rung2(Rung2AliasOracle::new(&m, tables, stats)),
            &reg,
            &r2_cfg,
            None,
            Some(rm),
        );
        let mut store_edges = std::collections::HashMap::new();
        prob.record_reactive_handle_prop_store_edges(&mut store_edges);
        for &hsite in &holder_sites {
            let edges = store_edges.get(&hsite).expect("holder edges");
            assert_eq!(edges.len(), 32, "must cap per-holder saturated edges at 32");
            assert!(!edges.contains(&crate::reactive::SATURATED_CHANNEL_HANDLE));
        }
    }

    // Run end-to-end taint at `alias_rung = 0` checking dense == sparse parity!
    let mut cfg = cfg_of(
        &["SRC_ONE_WAY_35"],
        &[
            "sink_one_way_h35_get",
            "sink_one_way_hub_get",
            "sink_unrelated_cell_get",
        ],
    );
    cfg.alias_rung = 0;
    cfg.platform_model = Some(model);

    let (rep, _) = assert_dense_vs_sparse_equiv(&m, &cfg);
    assert!(
        rep.hits.iter().any(|h| h.sink == "sink_one_way_h35_get"),
        "35th one-way handle at alias_rung=0 must receive taint from saturated `h.set(source())`: {:?}",
        rep.hits
    );
    assert!(
        !rep.hits.iter().any(|h| h.sink == "sink_one_way_hub_get"),
        "one-way handle write must NOT leak to `ChannelHub.get(\"key_35\")`: {:?}",
        rep.hits
    );
    assert!(
        !rep.hits.iter().any(|h| h.sink == "sink_unrelated_cell_get"),
        "unrelated non-handle wrapper cell must stay untainted: {:?}",
        rep.hits
    );
}

#[test]
fn depth_thirty_three_unknown_lex_frame_propagates_channel_handles_both_ways() {
    use erek_analysis::dataflow::StaticLexEnvIndex;
    use erek_ir::query::peel_movs;

    let (mut m, cid) = mk_esm_module("Ldepth33_unknown_lex_handles;");
    let s_hub = m.sym.intern("ChannelHub");
    let s_open = m.sym.intern("openHandle");
    let s_set = m.sym.intern("set");
    let s_get = m.sym.intern("get");
    let s_ka = m.sym.intern("lexDepthA");
    let s_kb = m.sym.intern("lexDepthB");
    let s_src_a = m.sym.intern("SRC_DEPTH33_A");
    let s_src_b = m.sym.intern("SRC_DEPTH33_B");
    let s_sink_a = m.sym.intern("sink_depth33_a");
    let s_sink_b = m.sym.intern("sink_depth33_b");

    let c_ka = m.consts.intern(Const::String(s_ka));
    let c_kb = m.consts.intern(Const::String(s_kb));

    // `f_deep` sits under 34 nested `NewLexEnv` frames (`level: 33` exceeds `MAX_ENV_CHAIN_DEPTH = 32`
    // so `static_lex_env.env_ids_at(...)` returns `&[]` for both `GetLexVar` and `PutLexVar`!).
    let (f_deep, b_deep) = add_fn_in(&mut m, cid, "deepLexCb33", FunctionKind::Function, 3);
    let (deep_get_iid, v_h_from_outer) = push_op(
        &mut m,
        b_deep,
        Op::GetLexVar {
            env: EnvBase::Current,
            level: 33,
            slot: 0,
            kind: LexEnvKind::Plain,
        },
        true,
    );
    let v_src_a = get_global(&mut m, b_deep, s_src_a);
    let (deep_set_iid, _) = call_m_res(&mut m, b_deep, v_h_from_outer, s_set, vec![v_src_a]);

    let v_hub_deep = get_global(&mut m, b_deep, s_hub);
    let v_kb_deep = lc(&mut m, b_deep, c_kb);
    let (hs_b, v_hb) = call_m_res(&mut m, b_deep, v_hub_deep, s_open, vec![v_kb_deep]);
    let (deep_put_iid, _) = push_op(
        &mut m,
        b_deep,
        Op::PutLexVar {
            env: EnvBase::Current,
            level: 33,
            slot: 1,
            value: v_hb,
            kind: LexEnvKind::Plain,
        },
        false,
    );
    let _ = ret_val(&mut m, b_deep, None);

    // `f_known_reader` is captured at depth 1 (before the 33 inner `NewLexEnv` pushes) so its
    // `GetLexVar { level: 0, slot: 1 }` has a KNOWN non-empty `env_ids_at` reading slot 1 written
    // by `deep_put_iid` (which has an UNKNOWN empty `env_ids_at`!).
    let (f_known_reader, b_known) =
        add_fn_in(&mut m, cid, "knownLexReader", FunctionKind::Function, 3);
    let (outer_get_iid, v_hb_in_outer) = push_op(
        &mut m,
        b_known,
        Op::GetLexVar {
            env: EnvBase::Current,
            level: 0,
            slot: 1,
            kind: LexEnvKind::Plain,
        },
        true,
    );
    let v_src_b = get_global(&mut m, b_known, s_src_b);
    let (outer_set_iid, _) = call_m_res(&mut m, b_known, v_hb_in_outer, s_set, vec![v_src_b]);
    let _ = ret_val(&mut m, b_known, None);

    let (f_main, b_main) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    // Root frame (`level: 33` from `f_deep`, `level: 0` from `f_known_reader`).
    let _ = push_op(
        &mut m,
        b_main,
        Op::NewLexEnv {
            num_vars: 2,
            parent: EnvBase::Current,
            kind: LexEnvKind::Plain,
        },
        true,
    );
    let (_, v_known_reader_fn) = push_op(
        &mut m,
        b_main,
        Op::DefineFunc {
            body: f_known_reader,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 0,
        },
        true,
    );
    let v_hub_main = get_global(&mut m, b_main, s_hub);
    let v_ka_main = lc(&mut m, b_main, c_ka);
    let (hs_a, v_ha) = call_m_res(&mut m, b_main, v_hub_main, s_open, vec![v_ka_main]);
    let (outer_put_iid, _) = push_op(
        &mut m,
        b_main,
        Op::PutLexVar {
            env: EnvBase::Current,
            level: 0,
            slot: 0,
            value: v_ha,
            kind: LexEnvKind::Plain,
        },
        false,
    );

    // Push 33 inner `NewLexEnv` frames, capture into `f_deep`, invoke `f_deep`, then invoke `f_known_reader`.
    for _ in 0..33usize {
        let _ = push_op(
            &mut m,
            b_main,
            Op::NewLexEnv {
                num_vars: 1,
                parent: EnvBase::Current,
                kind: LexEnvKind::Plain,
            },
            true,
        );
    }
    let (_, v_deep_fn) = push_op(
        &mut m,
        b_main,
        Op::DefineFunc {
            body: f_deep,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 0,
        },
        true,
    );
    let _ = call_dir(&mut m, b_main, v_deep_fn, Vec::new(), false);
    let _ = call_dir(&mut m, b_main, v_known_reader_fn, Vec::new(), false);

    let v_ka_read = lc(&mut m, b_main, c_ka);
    let (get_a_iid, v_got_a) = call_m_res(&mut m, b_main, v_hub_main, s_get, vec![v_ka_read]);
    let _ = call_sink(&mut m, b_main, s_sink_a, v_got_a);

    let v_kb_read = lc(&mut m, b_main, c_kb);
    let (get_b_iid, v_got_b) = call_m_res(&mut m, b_main, v_hub_main, s_get, vec![v_kb_read]);
    let _ = call_sink(&mut m, b_main, s_sink_b, v_got_b);
    let _ = ret_val(&mut m, b_main, None);

    // Mechanically verify `env_ids_at` is non-empty at outer sites and EMPTY at depth-33 sites!
    {
        let links_chk = ModuleLinkTable::build(&m);
        let static_lex_chk = StaticLexEnvIndex::build(&m, &links_chk);
        assert!(!static_lex_chk.env_ids_at(outer_put_iid).is_empty());
        assert!(!static_lex_chk.env_ids_at(outer_get_iid).is_empty());
        assert!(
            static_lex_chk.env_ids_at(deep_get_iid).is_empty(),
            "depth-33 GetLexVar must have empty env_ids_at"
        );
        assert!(
            static_lex_chk.env_ids_at(deep_put_iid).is_empty(),
            "depth-33 PutLexVar must have empty env_ids_at"
        );
    }

    let chan_a = crate::reactive::channel_sym(crate::reactive::ChannelDomain::DOMAIN_0, s_ka);
    let chan_b = crate::reactive::channel_sym(crate::reactive::ChannelDomain::DOMAIN_0, s_kb);

    let model = crate::platform::test_support::TestHostModel::new()
        .with_reactive_model(move |_m, _links, rm| {
            use crate::platform::test_support::channel_wrapper_site;
            use erek_analysis::callgraph::reactive::ChannelApiCall;
            rm.wrapper_calls.insert(
                hs_a,
                channel_wrapper_site(
                    f_main,
                    crate::reactive::ChannelDomain::DOMAIN_0,
                    Some(s_ka),
                    None,
                    true,
                ),
            );
            rm.wrapper_calls.insert(
                hs_b,
                channel_wrapper_site(
                    f_deep,
                    crate::reactive::ChannelDomain::DOMAIN_0,
                    Some(s_kb),
                    None,
                    true,
                ),
            );
            rm.channel_api_calls.insert(
                deep_set_iid,
                ChannelApiCall::Write {
                    domain: crate::reactive::ChannelDomain::DOMAIN_0,
                    key: Some(s_ka),
                    value: v_src_a,
                },
            );
            rm.channel_api_calls.insert(
                outer_set_iid,
                ChannelApiCall::Write {
                    domain: crate::reactive::ChannelDomain::DOMAIN_0,
                    key: Some(s_kb),
                    value: v_src_b,
                },
            );
            rm.channel_api_calls.insert(
                get_a_iid,
                ChannelApiCall::Read {
                    domain: crate::reactive::ChannelDomain::DOMAIN_0,
                    key: Some(s_ka),
                },
            );
            rm.channel_api_calls.insert(
                get_b_iid,
                ChannelApiCall::Read {
                    domain: crate::reactive::ChannelDomain::DOMAIN_0,
                    key: Some(s_kb),
                },
            );
            rm.all_channel_writer_funcs[0] = Box::new([f_deep, f_known_reader, f_main]);
            rm.channel_write_site_count[0] = 2;
        })
        .with_taint(move |ctx, idx| {
            for (hs, csym) in [(hs_a, chan_a), (hs_b, chan_b)] {
                idx.wrapper_sites.insert(hs);
                idx.bookkeeping_noop_calls.insert(hs);
                if let Some(rv) = ctx.module.inst(hs).and_then(|i| i.result) {
                    idx.wrapper_val_sites.insert(rv);
                }
                idx.channel_handles.insert(
                    hs,
                    crate::reactive::ChannelHandleInfo {
                        channel_sym: csym,
                        is_two_way: true,
                    },
                );
            }
            let (val_handles, handle_prop_stores) =
                idx.propagate_channel_handle_vals(ctx.module, ctx.links, ctx.static_lex_env);
            assert_eq!(
                val_handles.get(&v_h_from_outer).map(Vec::as_slice),
                Some(&[hs_a][..]),
                "known PutLexVar -> unknown depth-33 GetLexVar must propagate handle"
            );
            assert_eq!(
                val_handles.get(&v_hb_in_outer).map(Vec::as_slice),
                Some(&[hs_b][..]),
                "unknown depth-33 PutLexVar -> known outer GetLexVar must propagate handle"
            );
            idx.handle_prop_stores = handle_prop_stores;

            idx.wrapper_val_sites
                .extend([v_h_from_outer, v_hb_in_outer]);
            idx.wrapper_set_calls.insert(
                deep_set_iid,
                crate::reactive::WrapperSetCall::new(
                    peel_movs(ctx.module, v_h_from_outer),
                    v_src_a,
                ),
            );
            idx.handle_set_calls.insert(
                deep_set_iid,
                crate::reactive::HandleSetCall::new(val_handles[&v_h_from_outer].clone(), v_src_a),
            );
            idx.wrapper_set_calls.insert(
                outer_set_iid,
                crate::reactive::WrapperSetCall::new(peel_movs(ctx.module, v_hb_in_outer), v_src_b),
            );
            idx.handle_set_calls.insert(
                outer_set_iid,
                crate::reactive::HandleSetCall::new(val_handles[&v_hb_in_outer].clone(), v_src_b),
            );
            idx.channel_read_calls.insert(get_a_iid, chan_a);
            idx.channel_read_calls.insert(get_b_iid, chan_b);
            idx.channel_global_readers
                .extend([(chan_a, f_main), (chan_b, f_main)]);
        })
        .into_arc();

    let mut cfg = cfg_of(
        &["SRC_DEPTH33_A", "SRC_DEPTH33_B"],
        &["sink_depth33_a", "sink_depth33_b"],
    );
    cfg.platform_model = Some(model);

    let (rep, _) = assert_dense_vs_sparse_equiv(&m, &cfg);
    assert!(
        rep.hits.iter().any(|h| h.sink == "sink_depth33_a"),
        "known PutLexVar -> depth-33 GetLexVar handle write must reach sink_depth33_a: {:?}",
        rep.hits
    );
    assert!(
        rep.hits.iter().any(|h| h.sink == "sink_depth33_b"),
        "depth-33 PutLexVar -> known GetLexVar handle write must reach sink_depth33_b: {:?}",
        rep.hits
    );
}

#[test]
fn two_hundred_sixty_sdk_factories_plus_then_detects_sdk_secret_source_in_both_orders() {
    use crate::platform::{CallbackPayloadSlot, PlatformNameRules};
    use crate::summary::{Summary, SummaryRule};

    #[derive(Debug)]
    struct TwoSixtySdkRules {
        factories: std::collections::HashMap<String, &'static str>,
    }

    impl TwoSixtySdkRules {
        fn build_catalog() -> Self {
            let mut factories = std::collections::HashMap::new();
            for i in 1..=260usize {
                let ret: &'static str = Box::leak(format!("Sdk{i}").into_boxed_str());
                factories.insert(format!("SdkCatalog.open{i}"), ret);
            }
            Self { factories }
        }
    }

    impl PlatformNameRules for TwoSixtySdkRules {
        fn factory_return_type(&self, callee_cand: &str) -> Option<&'static str> {
            self.factories.get(callee_cand).copied()
        }

        fn factory_callback_payload_formal(
            &self,
            _callee_cand: &str,
            _declared_visible_formals: usize,
        ) -> CallbackPayloadSlot {
            CallbackPayloadSlot::Formal(0)
        }

        fn is_sdk_receiver_candidate(&self, cand: &str) -> bool {
            cand.starts_with("Sdk")
        }
    }

    for then_first in [false, true] {
        let (mut m, cid) = mk_esm_module("Ltwo_sixty_sdk_plus_then;");
        let s_cat = m.sym.intern("SdkCatalog");
        let s_secret = m.sym.intern("SdkSecret");
        let s_then = m.sym.intern("then");
        let s_read = m.sym.intern("read");
        let s_sink = m.sym.intern("sink_sdk_secret_after_260");

        let (f_cb, b_cb) = add_fn_in(&mut m, cid, "sharedSdk260Cb", FunctionKind::Function, 4);
        let p_handle = m.functions[f_cb.index()].params[3];
        let (_, v_read_res) = call_m_res(&mut m, b_cb, p_handle, s_read, Vec::new());
        let _ = call_sink(&mut m, b_cb, s_sink, v_read_res);
        let _ = ret_val(&mut m, b_cb, None);

        let (_f_main, b_main) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
        let v_cat = get_global(&mut m, b_main, s_cat);
        let v_secret = get_global(&mut m, b_main, s_secret);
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

        let mut extra_summaries = vec![SummaryRule::exact(
            "SdkSecret.then",
            1,
            Summary::new("sdk promise then").spawn_callback(0),
        )];
        for i in 1..=260usize {
            extra_summaries.push(SummaryRule::exact(
                format!("SdkCatalog.open{i}"),
                1,
                Summary::new("sdk factory callback").spawn_callback(0),
            ));
        }

        if then_first {
            let _ = call_m_res(&mut m, b_main, v_secret, s_then, vec![v_cb]);
            for i in 1..=260usize {
                let s_open = m.sym.intern(&format!("open{i}"));
                let _ = call_m_res(&mut m, b_main, v_cat, s_open, vec![v_cb]);
            }
        } else {
            for i in 1..=260usize {
                let s_open = m.sym.intern(&format!("open{i}"));
                let _ = call_m_res(&mut m, b_main, v_cat, s_open, vec![v_cb]);
            }
            let _ = call_m_res(&mut m, b_main, v_secret, s_then, vec![v_cb]);
        }
        let _ = ret_val(&mut m, b_main, None);

        let model = crate::platform::test_support::TestHostModel::new()
            .with_name_rules(std::sync::Arc::new(TwoSixtySdkRules::build_catalog()))
            .into_arc();
        let cfg = TaintConfig {
            lifecycle_harness: false,
            sources: vec![SourceSpec::CallReturn {
                name: "SdkSecret.read".to_owned(),
            }],
            sinks: vec![SinkSpec::Call {
                name: "sink_sdk_secret_after_260".to_owned(),
            }],
            extra_summaries,
            platform_model: Some(model),
            ..TaintConfig::default()
        };

        let (rep, _) = assert_dense_vs_sparse_equiv(&m, &cfg);
        assert!(
            rep.hits
                .iter()
                .any(|h| h.sink == "sink_sdk_secret_after_260"),
            "then_first={then_first}: `SdkSecret.then(cb)` must preserve `SdkSecret.read` source hit alongside 260 direct factories: {:?}",
            rep.hits
        );
    }
}

#[test]
fn cross_record_and_same_record_mixed_lex_slot_never_seals_non_handle_call() {
    use erek_analysis::dataflow::StaticLexEnvIndex;
    use erek_ir::query::peel_movs;

    // ── Subtest A: Cross-record isolation (`Record P` slot 0 handle vs `Record Q` slot 0 `ext`) ──
    {
        let mut m = Module::new();
        let d_p = m.sym.intern("LRecordP;");
        let cid_p = ClassId::new(0);
        let mut c_p = ClassData::new(d_p, d_p);
        c_p.role = ClassRole::ModuleRecord;
        m.classes.push(c_p);
        m.add_module_record(ModuleRecord {
            name: d_p,
            owner_class: Some(cid_p),
            entry_func: None,
            kind: ModuleRecordKind::Esm(EsModule::default()),
        });

        let d_q = m.sym.intern("LRecordQ;");
        let cid_q = ClassId::new(1);
        let mut c_q = ClassData::new(d_q, d_q);
        c_q.role = ClassRole::ModuleRecord;
        m.classes.push(c_q);
        m.add_module_record(ModuleRecord {
            name: d_q,
            owner_class: Some(cid_q),
            entry_func: None,
            kind: ModuleRecordKind::Esm(EsModule::default()),
        });

        let s_hub = m.sym.intern("ChannelHub");
        let s_link = m.sym.intern("link");
        let s_info = m.sym.intern("info");
        let s_kp = m.sym.intern("kp");
        let s_ext_g = m.sym.intern("EXTERNAL_LOGGER");
        let s_src = m.sym.intern("SRC_CROSS_REC");
        let s_sink = m.sym.intern("sink_cross_rec");
        let c_kp = m.consts.intern(Const::String(s_kp));

        // Record P: stores `ChannelHub.link("kp")` into slot 0.
        let (f_p_main, b_p) = add_fn_in(&mut m, cid_p, "func_main_0", FunctionKind::Function, 3);
        let _ = push_op(
            &mut m,
            b_p,
            Op::NewLexEnv {
                num_vars: 1,
                parent: EnvBase::Current,
                kind: LexEnvKind::Plain,
            },
            true,
        );
        let v_hub_p = get_global(&mut m, b_p, s_hub);
        let v_kp = lc(&mut m, b_p, c_kp);
        let (hs_p, v_hp) = call_m_res(&mut m, b_p, v_hub_p, s_link, vec![v_kp]);
        let _ = push_op(
            &mut m,
            b_p,
            Op::PutLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                value: v_hp,
                kind: LexEnvKind::Plain,
            },
            false,
        );
        let _ = ret_val(&mut m, b_p, None);

        // Record Q: `f_q_deep` reads slot 0 at depth 33 (`env_ids_at == &[]`) and runs `sink(ext.info(source()))`.
        let (f_q_deep, b_qd) = add_fn_in(&mut m, cid_q, "recordQDeep", FunctionKind::Function, 3);
        let (q_deep_get_iid, v_q_ext_deep) = push_op(
            &mut m,
            b_qd,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 33,
                slot: 0,
                kind: LexEnvKind::Plain,
            },
            true,
        );
        let v_q_src = get_global(&mut m, b_qd, s_src);
        let (q_info_call_iid, v_q_info_res) =
            call_m_res(&mut m, b_qd, v_q_ext_deep, s_info, vec![v_q_src]);
        let _ = call_sink(&mut m, b_qd, s_sink, v_q_info_res);
        let _ = ret_val(&mut m, b_qd, None);

        let (f_q_worker, b_qw) =
            add_fn_in(&mut m, cid_q, "recordQWorker", FunctionKind::Function, 4);
        let p_q_ext = m.functions[f_q_worker.index()].params[3];
        let _ = push_op(
            &mut m,
            b_qw,
            Op::NewLexEnv {
                num_vars: 1,
                parent: EnvBase::Current,
                kind: LexEnvKind::Plain,
            },
            true,
        );
        let _ = push_op(
            &mut m,
            b_qw,
            Op::PutLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                value: p_q_ext,
                kind: LexEnvKind::Plain,
            },
            false,
        );
        for _ in 0..33usize {
            let _ = push_op(
                &mut m,
                b_qw,
                Op::NewLexEnv {
                    num_vars: 1,
                    parent: EnvBase::Current,
                    kind: LexEnvKind::Plain,
                },
                true,
            );
        }
        let (_, v_qd_fn) = push_op(
            &mut m,
            b_qw,
            Op::DefineFunc {
                body: f_q_deep,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
            true,
        );
        let _ = call_dir(&mut m, b_qw, v_qd_fn, Vec::new(), false);
        let _ = ret_val(&mut m, b_qw, None);

        let (_f_q_main, b_qm) = add_fn_in(&mut m, cid_q, "func_main_0", FunctionKind::Function, 3);
        let v_ext_g = get_global(&mut m, b_qm, s_ext_g);
        let (_, v_qw_fn) = push_op(
            &mut m,
            b_qm,
            Op::DefineFunc {
                body: f_q_worker,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 1,
            },
            true,
        );
        let _ = call_dir(&mut m, b_qm, v_qw_fn, vec![v_ext_g], false);
        let _ = ret_val(&mut m, b_qm, None);

        {
            let links_chk = ModuleLinkTable::build(&m);
            let static_lex_chk = StaticLexEnvIndex::build(&m, &links_chk);
            assert!(static_lex_chk.env_ids_at(q_deep_get_iid).is_empty());
        }

        let chan_kp = crate::reactive::channel_sym(crate::reactive::ChannelDomain::DOMAIN_0, s_kp);
        let model = crate::platform::test_support::TestHostModel::new()
            .with_reactive_model(move |_m, _links, rm| {
                use crate::platform::test_support::channel_wrapper_site;
                rm.wrapper_calls.insert(
                    hs_p,
                    channel_wrapper_site(
                        f_p_main,
                        crate::reactive::ChannelDomain::DOMAIN_0,
                        Some(s_kp),
                        None,
                        true,
                    ),
                );
            })
            .with_taint(move |ctx, idx| {
                idx.wrapper_sites.insert(hs_p);
                idx.bookkeeping_noop_calls.insert(hs_p);
                idx.wrapper_val_sites.insert(v_hp);
                idx.channel_handles.insert(
                    hs_p,
                    crate::reactive::ChannelHandleInfo {
                        channel_sym: chan_kp,
                        is_two_way: true,
                    },
                );
                let (val_handles, _) =
                    idx.propagate_channel_handle_vals(ctx.module, ctx.links, ctx.static_lex_env);
                assert!(
                    !val_handles.contains_key(&v_q_ext_deep),
                    "Record P handle must NEVER leak into Record Q deep GetLexVar"
                );
                // Simulate platform model sealing any method call whose receiver is in `val_handles`!
                if val_handles.contains_key(&peel_movs(ctx.module, v_q_ext_deep)) {
                    idx.bookkeeping_noop_calls.insert(q_info_call_iid);
                }
            })
            .into_arc();

        let mut cfg = cfg_of(&["SRC_CROSS_REC"], &["sink_cross_rec"]);
        cfg.native_identity = true;
        cfg.platform_model = Some(model);

        let (rep, _) = assert_dense_vs_sparse_equiv(&m, &cfg);
        assert!(
            rep.hits.iter().any(|h| h.sink == "sink_cross_rec"),
            "cross-record deep GetLexVar must NOT seal `ext.info(source())`: {:?}",
            rep.hits
        );
    }

    // ── Subtest B: Same-record mixed slot 0 (`f` stores handle in slot 0 + deep put in slot 0,
    //    `g(ext)` stores `ext` in slot 0 and calls `sink(ext.info(source()))` in both known & deep frames) ──
    {
        let (mut m, cid) = mk_esm_module("Lsame_record_mixed_slot0;");
        let s_hub = m.sym.intern("ChannelHub");
        let s_link = m.sym.intern("link");
        let s_info = m.sym.intern("info");
        let s_k1 = m.sym.intern("k1");
        let s_k2 = m.sym.intern("k2");
        let s_ext_g = m.sym.intern("EXTERNAL_LOGGER");
        let s_src_known = m.sym.intern("SRC_SAME_REC_KNOWN");
        let s_src_deep = m.sym.intern("SRC_SAME_REC_DEEP");
        let s_sink_known = m.sym.intern("sink_same_rec_known");
        let s_sink_deep = m.sym.intern("sink_same_rec_deep");
        let c_k1 = m.consts.intern(Const::String(s_k1));
        let c_k2 = m.consts.intern(Const::String(s_k2));

        // `f_deep_handle_put`: writes handle `hs_2` at depth 33 (`env_ids_at == &[]`) to slot 0.
        let (f_deep_handle_put, b_dhp) =
            add_fn_in(&mut m, cid, "deepHandlePut", FunctionKind::Function, 3);
        let v_hub_dhp = get_global(&mut m, b_dhp, s_hub);
        let v_k2 = lc(&mut m, b_dhp, c_k2);
        let (hs_2, v_h2) = call_m_res(&mut m, b_dhp, v_hub_dhp, s_link, vec![v_k2]);
        let (deep_put_iid, _) = push_op(
            &mut m,
            b_dhp,
            Op::PutLexVar {
                env: EnvBase::Current,
                level: 33,
                slot: 0,
                value: v_h2,
                kind: LexEnvKind::Plain,
            },
            false,
        );
        let _ = ret_val(&mut m, b_dhp, None);

        // `f_handle_owner`: stores `hs_1` in its known frame `E1` slot 0 and reads `v_f_own` in `E1`.
        let (f_handle_owner, b_fho) =
            add_fn_in(&mut m, cid, "handleOwner", FunctionKind::Function, 3);
        let _ = push_op(
            &mut m,
            b_fho,
            Op::NewLexEnv {
                num_vars: 1,
                parent: EnvBase::Current,
                kind: LexEnvKind::Plain,
            },
            true,
        );
        let v_hub_f = get_global(&mut m, b_fho, s_hub);
        let v_k1 = lc(&mut m, b_fho, c_k1);
        let (hs_1, v_h1) = call_m_res(&mut m, b_fho, v_hub_f, s_link, vec![v_k1]);
        let _ = push_op(
            &mut m,
            b_fho,
            Op::PutLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                value: v_h1,
                kind: LexEnvKind::Plain,
            },
            false,
        );
        let (_, v_f_own) = push_op(
            &mut m,
            b_fho,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                kind: LexEnvKind::Plain,
            },
            true,
        );
        for _ in 0..33usize {
            let _ = push_op(
                &mut m,
                b_fho,
                Op::NewLexEnv {
                    num_vars: 1,
                    parent: EnvBase::Current,
                    kind: LexEnvKind::Plain,
                },
                true,
            );
        }
        let (_, v_dhp_fn) = push_op(
            &mut m,
            b_fho,
            Op::DefineFunc {
                body: f_deep_handle_put,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
            true,
        );
        let _ = call_dir(&mut m, b_fho, v_dhp_fn, Vec::new(), false);
        let _ = ret_val(&mut m, b_fho, Some(v_f_own));

        // `g_deep_ext`: reads `ext` at depth 33 (`env_ids_at == &[]`) from slot 0 and calls `sink_deep(ext.info(src))`.
        let (g_deep_ext, b_gde) = add_fn_in(&mut m, cid, "gDeepExt", FunctionKind::Function, 3);
        let (g_deep_get_iid, v_ext_deep) = push_op(
            &mut m,
            b_gde,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 33,
                slot: 0,
                kind: LexEnvKind::Plain,
            },
            true,
        );
        let v_src_d = get_global(&mut m, b_gde, s_src_deep);
        let (g_deep_info_iid, v_res_d) =
            call_m_res(&mut m, b_gde, v_ext_deep, s_info, vec![v_src_d]);
        let _ = call_sink(&mut m, b_gde, s_sink_deep, v_res_d);
        let _ = ret_val(&mut m, b_gde, None);

        // `g_ext`: stores external param `ext` in `E2` slot 0, reads `v_ext_known` in `E2`, and spawns `g_deep_ext`.
        let (g_ext, b_ge) = add_fn_in(&mut m, cid, "gExtWorker", FunctionKind::Function, 4);
        let p_ext = m.functions[g_ext.index()].params[3];
        let _ = push_op(
            &mut m,
            b_ge,
            Op::NewLexEnv {
                num_vars: 1,
                parent: EnvBase::Current,
                kind: LexEnvKind::Plain,
            },
            true,
        );
        let _ = push_op(
            &mut m,
            b_ge,
            Op::PutLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                value: p_ext,
                kind: LexEnvKind::Plain,
            },
            false,
        );
        let (_, v_ext_known) = push_op(
            &mut m,
            b_ge,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                kind: LexEnvKind::Plain,
            },
            true,
        );
        let v_src_k = get_global(&mut m, b_ge, s_src_known);
        let (g_known_info_iid, v_res_k) =
            call_m_res(&mut m, b_ge, v_ext_known, s_info, vec![v_src_k]);
        let _ = call_sink(&mut m, b_ge, s_sink_known, v_res_k);
        for _ in 0..33usize {
            let _ = push_op(
                &mut m,
                b_ge,
                Op::NewLexEnv {
                    num_vars: 1,
                    parent: EnvBase::Current,
                    kind: LexEnvKind::Plain,
                },
                true,
            );
        }
        let (_, v_gde_fn) = push_op(
            &mut m,
            b_ge,
            Op::DefineFunc {
                body: g_deep_ext,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
            true,
        );
        let _ = call_dir(&mut m, b_ge, v_gde_fn, Vec::new(), false);
        let _ = ret_val(&mut m, b_ge, None);

        let (_f_main, b_main) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
        let (_, v_fho_fn) = push_op(
            &mut m,
            b_main,
            Op::DefineFunc {
                body: f_handle_owner,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
            true,
        );
        let _ = call_dir(&mut m, b_main, v_fho_fn, Vec::new(), false);
        let v_ext_g = get_global(&mut m, b_main, s_ext_g);
        let (_, v_ge_fn) = push_op(
            &mut m,
            b_main,
            Op::DefineFunc {
                body: g_ext,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 1,
            },
            true,
        );
        let _ = call_dir(&mut m, b_main, v_ge_fn, vec![v_ext_g], false);
        let _ = ret_val(&mut m, b_main, None);

        {
            let links_chk = ModuleLinkTable::build(&m);
            let static_lex_chk = StaticLexEnvIndex::build(&m, &links_chk);
            assert!(static_lex_chk.env_ids_at(deep_put_iid).is_empty());
            assert!(static_lex_chk.env_ids_at(g_deep_get_iid).is_empty());
        }

        let chan_k1 = crate::reactive::channel_sym(crate::reactive::ChannelDomain::DOMAIN_0, s_k1);
        let chan_k2 = crate::reactive::channel_sym(crate::reactive::ChannelDomain::DOMAIN_0, s_k2);
        let model = crate::platform::test_support::TestHostModel::new()
            .with_taint(move |ctx, idx| {
                for (hs, vh, csym) in [(hs_1, v_h1, chan_k1), (hs_2, v_h2, chan_k2)] {
                    idx.wrapper_sites.insert(hs);
                    idx.bookkeeping_noop_calls.insert(hs);
                    idx.wrapper_val_sites.insert(vh);
                    idx.channel_handles.insert(
                        hs,
                        crate::reactive::ChannelHandleInfo {
                            channel_sym: csym,
                            is_two_way: true,
                        },
                    );
                }
                let (val_handles, _) =
                    idx.propagate_channel_handle_vals(ctx.module, ctx.links, ctx.static_lex_env);
                // Positive handle reachability preserves both `hs_1` (`(E1, 0)`) and `hs_2`
                // (depth-33 `unknown_put_handles_by_record_slot`), while `v_f_own` stays clean
                // (`!is_uncertain_handle_carrier`) because neither `(E1, 0)` nor the deep put
                // wrote a non-handle!
                let own_hs = val_handles.get(&v_f_own).expect("v_f_own handles");
                assert!(own_hs.contains(&hs_1) && own_hs.contains(&hs_2));
                assert!(!idx.is_uncertain_handle_carrier(v_f_own));
                // Mixed non-handle carriers (`v_ext_known` in `(E2, 0)` and `v_ext_deep` at
                // depth 33) are flagged uncertain so `.info(...)` is never sealed!
                assert!(idx.is_uncertain_handle_carrier(v_ext_known));
                assert!(idx.is_uncertain_handle_carrier(v_ext_deep));
                let pk = peel_movs(ctx.module, v_ext_known);
                if val_handles.contains_key(&pk) && !idx.is_uncertain_handle_carrier(pk) {
                    idx.bookkeeping_noop_calls.insert(g_known_info_iid);
                }
                let pd = peel_movs(ctx.module, v_ext_deep);
                if val_handles.contains_key(&pd) && !idx.is_uncertain_handle_carrier(pd) {
                    idx.bookkeeping_noop_calls.insert(g_deep_info_iid);
                }
            })
            .into_arc();

        let mut cfg = cfg_of(
            &["SRC_SAME_REC_KNOWN", "SRC_SAME_REC_DEEP"],
            &["sink_same_rec_known", "sink_same_rec_deep"],
        );
        cfg.native_identity = true;
        cfg.platform_model = Some(model);

        let (rep, _) = assert_dense_vs_sparse_equiv(&m, &cfg);
        assert!(
            rep.hits.iter().any(|h| h.sink == "sink_same_rec_known"),
            "same-record known GetLexVar must NOT be polluted by deep handle PutLexVar when slot is mixed: {:?}",
            rep.hits
        );
        assert!(
            rep.hits.iter().any(|h| h.sink == "sink_same_rec_deep"),
            "same-record deep GetLexVar must NOT be polluted by handle PutLexVar when slot is mixed: {:?}",
            rep.hits
        );
    }
}

#[test]
fn thirty_five_one_way_handles_heap_payload_field_flows_to_saturated_get_in_dense_and_sparse() {
    use erek_ir::op::ModuleVarKind;
    use erek_ir::query::peel_movs;

    let (mut m, cid) = mk_esm_module("Lheap_payload_saturated_one_way_get;");
    let empty_shape = m.consts.push(Const::ObjectLiteral(Vec::new()));
    let s_hub = m.sym.intern("ChannelHub");
    let s_open_one_way = m.sym.intern("openOneWay");
    let s_set = m.sym.intern("set");
    let s_get = m.sym.intern("get");
    let s_secret_prop = m.sym.intern("secret");
    let s_clean_prop = m.sym.intern("clean");
    let s_src = m.sym.intern("SRC_SAT_ONE_WAY");
    let s_sink_secret = m.sym.intern("sink_sat_get_secret");
    let s_sink_raw = m.sym.intern("sink_sat_get_raw");
    let s_sink_clean = m.sym.intern("sink_sat_get_clean");
    let s_sink_hub_raw = m.sym.intern("sink_hub_get_raw");
    let s_sink_unrel_raw = m.sym.intern("sink_unrelated_handle_get_raw");

    let (f_main, b_main) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    let v_hub = get_global(&mut m, b_main, s_hub);

    let mut all_handles: Vec<(InstId, ValueId, Sym)> = Vec::new();
    for idx_h in 1..=35usize {
        let ks = m.sym.intern(&format!("ow_key_{idx_h}"));
        let ck = m.consts.intern(Const::String(ks));
        let vk = lc(&mut m, b_main, ck);
        let (hs, vh) = call_m_res(&mut m, b_main, v_hub, s_open_one_way, vec![vk]);
        let _ = push_op(
            &mut m,
            b_main,
            Op::StoreModuleVar {
                index: 0,
                value: vh,
            },
            false,
        );
        all_handles.push((hs, vh, ks));
    }

    // Unmerged 36th one-way handle (`ow_unrelated`): since `h35.set(obj)` writes a concrete
    // singleton handle (`!overflowed`, so only `SATURATED_HANDLE_READ_SYM` is active, NOT
    // `SATURATED_HANDLE_HEAP_SYM`), `h_unrelated.get()` must stay completely untainted!
    let s_key_unrel = m.sym.intern("ow_unrelated");
    let c_key_unrel = m.consts.intern(Const::String(s_key_unrel));
    let v_k_unrel = lc(&mut m, b_main, c_key_unrel);
    let (hs_unrel, v_h_unrel) = call_m_res(&mut m, b_main, v_hub, s_open_one_way, vec![v_k_unrel]);

    let (_, v_saturated) = push_op(
        &mut m,
        b_main,
        Op::LoadModuleVar {
            index: 0,
            kind: ModuleVarKind::Local,
        },
        true,
    );

    // `const obj = {}; h35.set(obj); obj.secret = source(); sink(saturated.get().secret);`
    // Notice `h35.set(obj)` executes BEFORE `obj.secret = source()` so `obj` is untainted at
    // `h35.set(obj)` and the flow relies strictly on `TaintBase::Heap(obj_site).[secret]`
    // matching `SATURATED_HANDLE_READ_SYM`'s `channel_value_operands` at `saturated.get()`!
    let (_, v_obj) = alloc_obj(&mut m, b_main, empty_shape);
    let (_, v_h35, s_key35) = all_handles[34];
    let (h35_set_iid, _) = call_m_res(&mut m, b_main, v_h35, s_set, vec![v_obj]);

    let v_src = get_global(&mut m, b_main, s_src);
    let _ = sp(&mut m, b_main, v_obj, s_secret_prop, v_src);

    let (sat_get_iid, v_got_obj) = call_m_res(&mut m, b_main, v_saturated, s_get, Vec::new());
    let _ = call_sink(&mut m, b_main, s_sink_raw, v_got_obj);
    let v_got_secret = lp(&mut m, b_main, v_got_obj, s_secret_prop);
    let _ = call_sink(&mut m, b_main, s_sink_secret, v_got_secret);

    let v_got_clean = lp(&mut m, b_main, v_got_obj, s_clean_prop);
    let _ = call_sink(&mut m, b_main, s_sink_clean, v_got_clean);

    let c_key35 = m.consts.intern(Const::String(s_key35));
    let v_k35_read = lc(&mut m, b_main, c_key35);
    let (hub_get_iid, v_hub_obj) = call_m_res(&mut m, b_main, v_hub, s_get, vec![v_k35_read]);
    let _ = call_sink(&mut m, b_main, s_sink_hub_raw, v_hub_obj);

    let (unrel_get_iid, v_unrel_obj) = call_m_res(&mut m, b_main, v_h_unrel, s_get, Vec::new());
    let _ = call_sink(&mut m, b_main, s_sink_unrel_raw, v_unrel_obj);
    let _ = ret_val(&mut m, b_main, None);

    let key35_chan =
        crate::reactive::channel_sym(crate::reactive::ChannelDomain::DOMAIN_0, s_key35);
    let mut handles_for_rm: Vec<(InstId, Sym)> =
        all_handles.iter().map(|&(hs, _, ks)| (hs, ks)).collect();
    handles_for_rm.push((hs_unrel, s_key_unrel));
    let handles_for_taint = handles_for_rm.clone();

    let model = crate::platform::test_support::TestHostModel::new()
        .with_reactive_model(move |_m, _links, rm| {
            use crate::platform::test_support::channel_wrapper_site;
            use erek_analysis::callgraph::reactive::ChannelApiCall;
            for &(hs, ks) in &handles_for_rm {
                rm.wrapper_calls.insert(
                    hs,
                    channel_wrapper_site(
                        f_main,
                        crate::reactive::ChannelDomain::DOMAIN_0,
                        Some(ks),
                        None,
                        false,
                    ),
                );
            }
            rm.channel_api_calls.insert(
                hub_get_iid,
                ChannelApiCall::Read {
                    domain: crate::reactive::ChannelDomain::DOMAIN_0,
                    key: Some(s_key35),
                },
            );
        })
        .with_taint(move |ctx, idx| {
            for &(hs, ks) in &handles_for_taint {
                idx.wrapper_sites.insert(hs);
                idx.bookkeeping_noop_calls.insert(hs);
                if let Some(rv) = ctx.module.inst(hs).and_then(|i| i.result) {
                    idx.wrapper_val_sites.insert(rv);
                }
                let csym =
                    crate::reactive::channel_sym(crate::reactive::ChannelDomain::DOMAIN_0, ks);
                idx.channel_handles.insert(
                    hs,
                    crate::reactive::ChannelHandleInfo {
                        channel_sym: csym,
                        is_two_way: false,
                    },
                );
            }
            idx.wrapper_val_sites.insert(v_saturated);

            let (val_handles, handle_prop_stores) =
                idx.propagate_channel_handle_vals(ctx.module, ctx.links, ctx.static_lex_env);
            assert_eq!(
                val_handles.get(&v_saturated).map(Vec::as_slice),
                Some(&[crate::reactive::SATURATED_CHANNEL_HANDLE][..])
            );
            assert_eq!(
                val_handles.get(&v_h_unrel).map(Vec::as_slice),
                Some(&[hs_unrel][..])
            );
            idx.handle_prop_stores = handle_prop_stores;

            idx.wrapper_set_calls.insert(
                h35_set_iid,
                crate::reactive::WrapperSetCall::new(peel_movs(ctx.module, v_h35), v_obj),
            );
            idx.handle_set_calls.insert(
                h35_set_iid,
                crate::reactive::HandleSetCall::new(val_handles[&v_h35].clone(), v_obj),
            );

            idx.wrapper_get_calls
                .insert(sat_get_iid, peel_movs(ctx.module, v_saturated));
            idx.handle_get_calls
                .insert(sat_get_iid, val_handles[&v_saturated].clone());

            idx.wrapper_get_calls
                .insert(unrel_get_iid, peel_movs(ctx.module, v_h_unrel));
            idx.handle_get_calls
                .insert(unrel_get_iid, val_handles[&v_h_unrel].clone());

            idx.channel_read_calls.insert(hub_get_iid, key35_chan);
            idx.channel_global_readers.push((key35_chan, f_main));
        })
        .into_arc();

    for rung in [0u8, 1, 2] {
        let mut cfg = cfg_of(
            &["SRC_SAT_ONE_WAY"],
            &[
                "sink_sat_get_secret",
                "sink_sat_get_raw",
                "sink_sat_get_clean",
                "sink_hub_get_raw",
                "sink_unrelated_handle_get_raw",
            ],
        );
        cfg.alias_rung = rung;
        cfg.platform_model = Some(std::sync::Arc::clone(&model));

        let (rep, _) = assert_dense_vs_sparse_equiv(&m, &cfg);
        assert!(
            rep.hits.iter().any(|h| h.sink == "sink_sat_get_secret"),
            "rung={rung}: `h35.set(obj); obj.secret = source(); sink(saturated.get().secret)` must hit in dense & sparse: {:?}",
            rep.hits
        );
        assert!(
            rep.hits.iter().any(|h| h.sink == "sink_sat_get_raw"),
            "rung={rung}: `saturated.get()` itself must rebase `Heap(obj).[secret]` -> `Local(v_got_obj).[secret]`: {:?}",
            rep.hits
        );
        assert!(
            !rep.hits.iter().any(|h| h.sink == "sink_sat_get_clean"),
            "rung={rung}: sibling property `.clean` must stay untainted: {:?}",
            rep.hits
        );
        assert!(
            !rep.hits.iter().any(|h| h.sink == "sink_hub_get_raw"),
            "rung={rung}: one-way handle heap payload must NOT rebase at `ChannelHub.get(\"ow_key_35\")`: {:?}",
            rep.hits
        );
        assert!(
            !rep.hits
                .iter()
                .any(|h| h.sink == "sink_unrelated_handle_get_raw"),
            "rung={rung}: unmerged 36th one-way handle `h_unrelated.get()` must stay untainted: {:?}",
            rep.hits
        );
    }
}

#[test]
fn deep_put_lex_var_and_phi_mark_uncertain_handle_carrier_without_dropping_set() {
    use erek_analysis::dataflow::StaticLexEnvIndex;
    use erek_analysis::module_link::ModuleLinkTable;
    use erek_ir::function::{Edge, EdgeKind};
    use erek_ir::op::{EnvBase, LexEnvKind, PhiInput};
    use erek_ir::query::peel_movs;

    let (mut m, cid) = mk_esm_module("Ldeep_put_and_phi_uncertain_handle_carrier;");
    let s_hub = m.sym.intern("ChannelHub");
    let s_link = m.sym.intern("link");
    let s_info = m.sym.intern("info");
    let s_set = m.sym.intern("set");
    let s_get = m.sym.intern("get");
    let s_k = m.sym.intern("k");
    let s_k_clean = m.sym.intern("k_clean");
    let s_ext = m.sym.intern("EXTERNAL_LOGGER");
    let s_src_lex = m.sym.intern("SRC_DEEP_UNC_LEX");
    let s_src_phi = m.sym.intern("SRC_DEEP_UNC_PHI");
    let s_src_set = m.sym.intern("SRC_DEEP_UNC_SET");
    let s_sink_lex = m.sym.intern("sink_deep_unc_lex_info");
    let s_sink_phi = m.sym.intern("sink_deep_unc_phi_info");
    let s_sink_set = m.sym.intern("sink_deep_unc_two_way_get");
    let c_k = m.consts.intern(Const::String(s_k));
    let c_kc = m.consts.intern(Const::String(s_k_clean));

    let (f_main, b_entry) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 4);
    let b_then = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    let b_join = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    m.functions[f_main.index()].blocks.extend([b_then, b_join]);
    m.blocks[b_then.index()].preds.push(Edge {
        from: b_entry,
        kind: EdgeKind::Normal,
    });
    m.blocks[b_join.index()].preds.extend([
        Edge {
            from: b_entry,
            kind: EdgeKind::Normal,
        },
        Edge {
            from: b_then,
            kind: EdgeKind::Normal,
        },
    ]);
    let p_cond = m.functions[f_main.index()].params[3];

    // `E = NewLexEnv; PutLexVar(E, 0, link("k")); PutLexVar(E, 1, link("k_clean"));`
    let (_, v_env_e) = push_op(
        &mut m,
        b_entry,
        Op::NewLexEnv {
            num_vars: 2,
            parent: EnvBase::Current,
            kind: LexEnvKind::Plain,
        },
        true,
    );
    let v_hub = get_global(&mut m, b_entry, s_hub);
    let v_k = lc(&mut m, b_entry, c_k);
    let (hs_k, v_hk) = call_m_res(&mut m, b_entry, v_hub, s_link, vec![v_k]);
    let v_kc = lc(&mut m, b_entry, c_kc);
    let (hs_clean, v_hc) = call_m_res(&mut m, b_entry, v_hub, s_link, vec![v_kc]);
    let _ = push_op(
        &mut m,
        b_entry,
        Op::PutLexVar {
            env: EnvBase::Value(v_env_e),
            level: 0,
            slot: 0,
            value: v_hk,
            kind: LexEnvKind::Plain,
        },
        false,
    );
    let _ = push_op(
        &mut m,
        b_entry,
        Op::PutLexVar {
            env: EnvBase::Value(v_env_e),
            level: 0,
            slot: 1,
            value: v_hc,
            kind: LexEnvKind::Plain,
        },
        false,
    );

    // `33 × NewLexEnv; PutLexVar(Current, 33, 0, external);` (`env_ids_at == &[]`)
    for _ in 0..33usize {
        let _ = push_op(
            &mut m,
            b_entry,
            Op::NewLexEnv {
                num_vars: 1,
                parent: EnvBase::Current,
                kind: LexEnvKind::Plain,
            },
            true,
        );
    }
    let v_ext = get_global(&mut m, b_entry, s_ext);
    let (deep_put_iid, _) = push_op(
        &mut m,
        b_entry,
        Op::PutLexVar {
            env: EnvBase::Current,
            level: 33,
            slot: 0,
            value: v_ext,
            kind: LexEnvKind::Plain,
        },
        false,
    );

    // `r = GetLexVar(Value(E), 0, 0)` has known `eids = [eid(E)]`!
    let (known_get_iid, v_r) = push_op(
        &mut m,
        b_entry,
        Op::GetLexVar {
            env: EnvBase::Value(v_env_e),
            level: 0,
            slot: 0,
            kind: LexEnvKind::Plain,
        },
        true,
    );
    let (_, v_r_clean) = push_op(
        &mut m,
        b_entry,
        Op::GetLexVar {
            env: EnvBase::Value(v_env_e),
            level: 0,
            slot: 1,
            kind: LexEnvKind::Plain,
        },
        true,
    );
    let v_src_lex = get_global(&mut m, b_entry, s_src_lex);
    let (lex_info_iid, v_lex_info_res) = call_m_res(&mut m, b_entry, v_r, s_info, vec![v_src_lex]);
    let _ = call_sink(&mut m, b_entry, s_sink_lex, v_lex_info_res);

    // Positive two-way `.set(src_set)` on `r` must STILL propagate to channel `"k"`!
    let v_src_set = get_global(&mut m, b_entry, s_src_set);
    let (r_set_iid, _) = call_m_res(&mut m, b_entry, v_r, s_set, vec![v_src_set]);
    let v_k_get = lc(&mut m, b_entry, c_k);
    let (hub_get_iid, v_got_k) = call_m_res(&mut m, b_entry, v_hub, s_get, vec![v_k_get]);
    let _ = call_sink(&mut m, b_entry, s_sink_set, v_got_k);

    let _ = push_op(
        &mut m,
        b_entry,
        Op::CondBranch {
            cond: p_cond,
            true_dest: b_then,
            false_dest: b_join,
        },
        false,
    );
    let v_ext_then = get_global(&mut m, b_then, s_ext);
    let _ = push_op(&mut m, b_then, Op::Branch { dest: b_join }, false);

    let (_, v_phi) = push_op(
        &mut m,
        b_join,
        Op::Phi {
            entries: vec![
                PhiInput::normal(b_entry, v_hk),
                PhiInput::normal(b_then, v_ext_then),
            ],
        },
        true,
    );
    let v_src_phi = get_global(&mut m, b_join, s_src_phi);
    let (phi_info_iid, v_phi_info_res) = call_m_res(&mut m, b_join, v_phi, s_info, vec![v_src_phi]);
    let _ = call_sink(&mut m, b_join, s_sink_phi, v_phi_info_res);
    let _ = ret_val(&mut m, b_join, Some(v_r_clean));

    {
        let links_chk = ModuleLinkTable::build(&m);
        let static_lex_chk = StaticLexEnvIndex::build(&m, &links_chk);
        assert!(static_lex_chk.env_ids_at(deep_put_iid).is_empty());
        assert!(!static_lex_chk.env_ids_at(known_get_iid).is_empty());
    }

    let chan_k = crate::reactive::channel_sym(crate::reactive::ChannelDomain::DOMAIN_0, s_k);
    let chan_kc = crate::reactive::channel_sym(crate::reactive::ChannelDomain::DOMAIN_0, s_k_clean);
    let model = crate::platform::test_support::TestHostModel::new()
        .with_reactive_model(move |_m, _links, rm| {
            use crate::platform::test_support::channel_wrapper_site;
            use erek_analysis::callgraph::reactive::ChannelApiCall;
            rm.wrapper_calls.insert(
                hs_k,
                channel_wrapper_site(
                    f_main,
                    crate::reactive::ChannelDomain::DOMAIN_0,
                    Some(s_k),
                    None,
                    true,
                ),
            );
            rm.channel_api_calls.insert(
                hub_get_iid,
                ChannelApiCall::Read {
                    domain: crate::reactive::ChannelDomain::DOMAIN_0,
                    key: Some(s_k),
                },
            );
        })
        .with_taint(move |ctx, idx| {
            for (hs, vh, csym) in [(hs_k, v_hk, chan_k), (hs_clean, v_hc, chan_kc)] {
                idx.wrapper_sites.insert(hs);
                idx.bookkeeping_noop_calls.insert(hs);
                idx.wrapper_val_sites.insert(vh);
                idx.channel_handles.insert(
                    hs,
                    crate::reactive::ChannelHandleInfo {
                        channel_sym: csym,
                        is_two_way: true,
                    },
                );
            }
            let (val_handles, _) =
                idx.propagate_channel_handle_vals(ctx.module, ctx.links, ctx.static_lex_env);
            assert_eq!(val_handles.get(&v_r).map(Vec::as_slice), Some(&[hs_k][..]));
            assert_eq!(
                val_handles.get(&v_phi).map(Vec::as_slice),
                Some(&[hs_k][..])
            );
            assert_eq!(
                val_handles.get(&v_r_clean).map(Vec::as_slice),
                Some(&[hs_clean][..])
            );
            assert!(idx.is_uncertain_handle_carrier(v_r));
            assert!(idx.is_uncertain_handle_carrier(v_phi));
            assert!(!idx.is_uncertain_handle_carrier(v_r_clean));
            assert!(!idx.is_uncertain_handle_carrier(v_hk));

            // Two-way `.set` still wires from positive `val_handles[&v_r]`!
            let pr = peel_movs(ctx.module, v_r);
            idx.wrapper_set_calls.insert(
                r_set_iid,
                crate::reactive::WrapperSetCall::new(pr, v_src_set),
            );
            idx.handle_set_calls.insert(
                r_set_iid,
                crate::reactive::HandleSetCall::new(val_handles[&v_r].clone(), v_src_set),
            );
            idx.channel_value_operands
                .push(crate::reactive::ChannelValueWrite::new(
                    chan_k, r_set_iid, v_src_set,
                ));
            idx.channel_read_calls.insert(hub_get_iid, chan_k);
            idx.channel_global_readers.push((chan_k, f_main));

            // Handle-only `.info` bookkeeping must NOT seal uncertain carriers!
            for (recv_v, info_iid) in [(v_r, lex_info_iid), (v_phi, phi_info_iid)] {
                let pv = peel_movs(ctx.module, recv_v);
                if val_handles.contains_key(&pv) && !idx.is_uncertain_handle_carrier(pv) {
                    idx.bookkeeping_noop_calls.insert(info_iid);
                }
            }
        })
        .into_arc();

    let mut cfg = cfg_of(
        &["SRC_DEEP_UNC_LEX", "SRC_DEEP_UNC_PHI", "SRC_DEEP_UNC_SET"],
        &[
            "sink_deep_unc_lex_info",
            "sink_deep_unc_phi_info",
            "sink_deep_unc_two_way_get",
        ],
    );
    cfg.native_identity = true;
    cfg.platform_model = Some(model);

    let (rep, _) = assert_dense_vs_sparse_equiv(&m, &cfg);
    for expected in [
        "sink_deep_unc_lex_info",
        "sink_deep_unc_phi_info",
        "sink_deep_unc_two_way_get",
    ] {
        assert!(
            rep.hits.iter().any(|h| h.sink == expected),
            "expected hit at `{expected}`, got {:?}",
            rep.hits
        );
    }
}

#[test]
fn external_env_param_lex_get_and_uncertain_handle_reset_preserve_soundness() {
    use erek_analysis::dataflow::StaticLexEnvIndex;
    use erek_analysis::module_link::ModuleLinkTable;
    use erek_ir::function::{Edge, EdgeKind};
    use erek_ir::op::{EnvBase, LexEnvKind, PhiInput};
    use erek_ir::query::peel_movs;

    let (mut m, cid) = mk_esm_module("Lexternal_env_and_uncertain_reset;");
    let s_hub = m.sym.intern("SharedBus");
    let s_link = m.sym.intern("link");
    let s_info = m.sym.intern("info");
    let s_set = m.sym.intern("set");
    let s_reset = m.sym.intern("reset");
    let s_get = m.sym.intern("get");
    let s_k_lex = m.sym.intern("k_lex");
    let s_k_phi = m.sym.intern("k_phi");
    let s_ext = m.sym.intern("EXTERNAL_OBJ");
    let s_src_lex_info = m.sym.intern("SRC_EXT_ENV_INFO");
    let s_src_lex_set = m.sym.intern("SRC_EXT_ENV_SET");
    let s_src_reset_arg1 = m.sym.intern("SRC_UNCERTAIN_RESET_ARG1");
    let s_src_reset_arg0 = m.sym.intern("SRC_UNCERTAIN_RESET_ARG0");
    let s_sink_lex_info = m.sym.intern("sink_ext_env_info");
    let s_sink_lex_set = m.sym.intern("sink_ext_env_two_way");
    let s_sink_reset_ret = m.sym.intern("sink_uncertain_reset_ret");
    let s_sink_phi_chan = m.sym.intern("sink_uncertain_reset_chan");
    let c_k_lex = m.consts.intern(Const::String(s_k_lex));
    let c_k_phi = m.consts.intern(Const::String(s_k_phi));

    // Helper function taking `externalEnvParam` (`params[3]`), reading `GetLexVar(Value(p_env), 0, 0)`
    // (`env_ids_at == &[]`) in a record whose only `PutLexVar` to slot 0 stored a handle!
    let (f_ext_reader, b_er) = add_fn_in(&mut m, cid, "readExternalEnv", FunctionKind::Function, 4);
    let p_env = m.functions[f_ext_reader.index()].params[3];
    let (ext_get_iid, v_r_ext) = push_op(
        &mut m,
        b_er,
        Op::GetLexVar {
            env: EnvBase::Value(p_env),
            level: 0,
            slot: 0,
            kind: LexEnvKind::Plain,
        },
        true,
    );
    let v_src_li = get_global(&mut m, b_er, s_src_lex_info);
    let (ext_info_iid, v_ext_info_res) = call_m_res(&mut m, b_er, v_r_ext, s_info, vec![v_src_li]);
    let _ = call_sink(&mut m, b_er, s_sink_lex_info, v_ext_info_res);
    let v_src_ls = get_global(&mut m, b_er, s_src_lex_set);
    let (ext_set_iid, _) = call_m_res(&mut m, b_er, v_r_ext, s_set, vec![v_src_ls]);
    let _ = ret_val(&mut m, b_er, None);

    let (f_main, b_entry) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 4);
    let b_then = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    let b_join = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    m.functions[f_main.index()].blocks.extend([b_then, b_join]);
    m.blocks[b_then.index()].preds.push(Edge {
        from: b_entry,
        kind: EdgeKind::Normal,
    });
    m.blocks[b_join.index()].preds.extend([
        Edge {
            from: b_entry,
            kind: EdgeKind::Normal,
        },
        Edge {
            from: b_then,
            kind: EdgeKind::Normal,
        },
    ]);
    let p_cond = m.functions[f_main.index()].params[3];

    let (_, v_env_e) = push_op(
        &mut m,
        b_entry,
        Op::NewLexEnv {
            num_vars: 1,
            parent: EnvBase::Current,
            kind: LexEnvKind::Plain,
        },
        true,
    );
    let v_hub = get_global(&mut m, b_entry, s_hub);
    let v_kl = lc(&mut m, b_entry, c_k_lex);
    let (hs_lex, v_h_lex) = call_m_res(&mut m, b_entry, v_hub, s_link, vec![v_kl]);
    let _ = push_op(
        &mut m,
        b_entry,
        Op::PutLexVar {
            env: EnvBase::Value(v_env_e),
            level: 0,
            slot: 0,
            value: v_h_lex,
            kind: LexEnvKind::Plain,
        },
        false,
    );
    let v_ext_env_arg = get_global(&mut m, b_entry, s_ext);
    let (_, v_er_fn) = push_op(
        &mut m,
        b_entry,
        Op::DefineFunc {
            body: f_ext_reader,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 1,
        },
        true,
    );
    let _ = call_dir(&mut m, b_entry, v_er_fn, vec![v_ext_env_arg], false);
    let v_kl_get = lc(&mut m, b_entry, c_k_lex);
    let (hub_get_lex_iid, v_got_lex) = call_m_res(&mut m, b_entry, v_hub, s_get, vec![v_kl_get]);
    let _ = call_sink(&mut m, b_entry, s_sink_lex_set, v_got_lex);

    let v_kp = lc(&mut m, b_entry, c_k_phi);
    let (hs_phi, v_h_phi) = call_m_res(&mut m, b_entry, v_hub, s_link, vec![v_kp]);
    let _ = push_op(
        &mut m,
        b_entry,
        Op::CondBranch {
            cond: p_cond,
            true_dest: b_then,
            false_dest: b_join,
        },
        false,
    );
    let v_ext_then = get_global(&mut m, b_then, s_ext);
    let _ = push_op(&mut m, b_then, Op::Branch { dest: b_join }, false);

    let (_, v_phi) = push_op(
        &mut m,
        b_join,
        Op::Phi {
            entries: vec![
                PhiInput::normal(b_entry, v_h_phi),
                PhiInput::normal(b_then, v_ext_then),
            ],
        },
        true,
    );
    let c_zero = m.consts.intern(Const::number(0.0));
    let v_zero = lc(&mut m, b_join, c_zero);
    let v_arg1 = get_global(&mut m, b_join, s_src_reset_arg1);
    let (reset_iid, v_reset_res) = call_m_res(&mut m, b_join, v_phi, s_reset, vec![v_zero, v_arg1]);
    let _ = call_sink(&mut m, b_join, s_sink_reset_ret, v_reset_res);
    let v_phi_set_src = get_global(&mut m, b_join, s_src_reset_arg0);
    let (phi_set_iid, _) = call_m_res(&mut m, b_join, v_phi, s_set, vec![v_phi_set_src]);
    let v_kp_get = lc(&mut m, b_join, c_k_phi);
    let (hub_get_phi_iid, v_got_phi) = call_m_res(&mut m, b_join, v_hub, s_get, vec![v_kp_get]);
    let _ = call_sink(&mut m, b_join, s_sink_phi_chan, v_got_phi);
    let _ = ret_val(&mut m, b_join, None);

    {
        let links_chk = ModuleLinkTable::build(&m);
        let static_lex_chk = StaticLexEnvIndex::build(&m, &links_chk);
        assert!(static_lex_chk.env_ids_at(ext_get_iid).is_empty());
    }

    let chan_lex = crate::reactive::channel_sym(crate::reactive::ChannelDomain::DOMAIN_0, s_k_lex);
    let chan_phi = crate::reactive::channel_sym(crate::reactive::ChannelDomain::DOMAIN_0, s_k_phi);
    let model = crate::platform::test_support::TestHostModel::new()
        .with_taint(move |ctx, idx| {
            for (hs, vh, csym) in [(hs_lex, v_h_lex, chan_lex), (hs_phi, v_h_phi, chan_phi)] {
                idx.wrapper_sites.insert(hs);
                idx.bookkeeping_noop_calls.insert(hs);
                idx.wrapper_val_sites.insert(vh);
                idx.channel_handles.insert(
                    hs,
                    crate::reactive::ChannelHandleInfo {
                        channel_sym: csym,
                        is_two_way: true,
                    },
                );
            }
            let (val_handles, _) =
                idx.propagate_channel_handle_vals(ctx.module, ctx.links, ctx.static_lex_env);
            assert_eq!(
                val_handles.get(&v_r_ext).map(Vec::as_slice),
                Some(&[hs_lex][..])
            );
            assert!(idx.is_uncertain_handle_carrier(v_r_ext));
            assert!(idx.is_uncertain_handle_carrier(v_phi));

            let pv_ext = peel_movs(ctx.module, v_r_ext);
            if val_handles.contains_key(&pv_ext) && !idx.is_uncertain_handle_carrier(pv_ext) {
                idx.bookkeeping_noop_calls.insert(ext_info_iid);
            }
            idx.wrapper_set_calls.insert(
                ext_set_iid,
                crate::reactive::WrapperSetCall::new(pv_ext, v_src_ls),
            );
            idx.handle_set_calls.insert(
                ext_set_iid,
                crate::reactive::HandleSetCall::new(val_handles[&v_r_ext].clone(), v_src_ls),
            );
            idx.channel_value_operands
                .push(crate::reactive::ChannelValueWrite::new(
                    chan_lex,
                    ext_set_iid,
                    v_src_ls,
                ));

            let pv_phi = peel_movs(ctx.module, v_phi);
            idx.wrapper_set_calls.insert(
                reset_iid,
                crate::reactive::WrapperSetCall::new(pv_phi, v_zero),
            );
            idx.handle_set_calls.insert(
                reset_iid,
                crate::reactive::HandleSetCall::new(val_handles[&v_phi].clone(), v_zero),
            );
            idx.channel_value_operands
                .push(crate::reactive::ChannelValueWrite::new(
                    chan_phi, reset_iid, v_zero,
                ));
            idx.wrapper_set_calls.insert(
                phi_set_iid,
                crate::reactive::WrapperSetCall::new(pv_phi, v_phi_set_src),
            );
            idx.handle_set_calls.insert(
                phi_set_iid,
                crate::reactive::HandleSetCall::new(val_handles[&v_phi].clone(), v_phi_set_src),
            );
            idx.channel_value_operands
                .push(crate::reactive::ChannelValueWrite::new(
                    chan_phi,
                    phi_set_iid,
                    v_phi_set_src,
                ));
            assert!(idx.is_uncertain_handle_call(reset_iid));
            assert!(!idx.suppresses_native_identity(reset_iid));
            assert!(!idx.is_non_host_escaping_call(reset_iid));

            idx.channel_read_calls.insert(hub_get_lex_iid, chan_lex);
            idx.channel_read_calls.insert(hub_get_phi_iid, chan_phi);
            idx.channel_global_readers.push((chan_lex, f_main));
            idx.channel_global_readers.push((chan_phi, f_main));
        })
        .into_arc();

    let mut cfg = cfg_of(
        &[
            "SRC_EXT_ENV_INFO",
            "SRC_EXT_ENV_SET",
            "SRC_UNCERTAIN_RESET_ARG1",
            "SRC_UNCERTAIN_RESET_ARG0",
        ],
        &[
            "sink_ext_env_info",
            "sink_ext_env_two_way",
            "sink_uncertain_reset_ret",
            "sink_uncertain_reset_chan",
        ],
    );
    cfg.native_identity = true;
    cfg.platform_model = Some(model);

    let (rep, _) = assert_dense_vs_sparse_equiv(&m, &cfg);
    for expected_sink in [
        "sink_ext_env_info",
        "sink_ext_env_two_way",
        "sink_uncertain_reset_ret",
        "sink_uncertain_reset_chan",
    ] {
        assert!(
            rep.hits.iter().any(|h| h.sink == expected_sink),
            "expected hit at `{expected_sink}`, got {:?}",
            rep.hits
        );
    }
}

#[test]
fn property_loaded_handle_carrier_stays_uncertain_for_external_info_while_preserving_set_flow() {
    use erek_ir::op::EnvBase;
    use erek_ir::query::peel_movs;

    let (mut m, cid) = mk_esm_module("Lprop_loaded_uncertain_handle;");
    let empty_shape = m.consts.push(Const::ObjectLiteral(Vec::new()));
    let s_hub = m.sym.intern("SharedBus");
    let s_link = m.sym.intern("Link");
    let s_get = m.sym.intern("Get");
    let s_h = m.sym.intern("h");
    let s_info = m.sym.intern("info");
    let s_set = m.sym.intern("set");
    let s_k = m.sym.intern("k");
    let s_ext = m.sym.intern("EXTERNAL_PARAM");
    let s_src_info = m.sym.intern("SRC_PROP_EXT_INFO");
    let s_src_set = m.sym.intern("SRC_PROP_HANDLE_SET");
    let s_sink_info = m.sym.intern("sink_prop_ext_info");
    let s_sink_chan = m.sym.intern("sink_prop_handle_chan");
    let c_k = m.consts.intern(Const::String(s_k));

    let (f_worker, b_w) = add_fn_in(&mut m, cid, "exercisePropHandle", FunctionKind::Function, 4);
    let p_ext = m.functions[f_worker.index()].params[3];
    let (_, v_a) = push_op(&mut m, b_w, Op::AllocObject { shape: empty_shape }, true);
    let v_hub = get_global(&mut m, b_w, s_hub);
    let v_k_link = lc(&mut m, b_w, c_k);
    let (hs_k, v_h_link) = call_m_res(&mut m, b_w, v_hub, s_link, vec![v_k_link]);
    let _ = push_op(
        &mut m,
        b_w,
        Op::StoreProp {
            object: v_a,
            name: s_h,
            value: v_h_link,
        },
        false,
    );

    // `externalParam.h.info(source())` must NOT be suppressed as handle bookkeeping!
    let (_, v_ext_h) = push_op(
        &mut m,
        b_w,
        Op::LoadProp {
            object: p_ext,
            name: s_h,
        },
        true,
    );
    let v_src_info = get_global(&mut m, b_w, s_src_info);
    let (ext_info_iid, v_info_res) = call_m_res(&mut m, b_w, v_ext_h, s_info, vec![v_src_info]);
    let _ = call_sink(&mut m, b_w, s_sink_info, v_info_res);

    // Positive flow `a.h.set(source())` -> `SharedBus.Get("k")` must still deliver taint!
    let (_, v_a_h) = push_op(
        &mut m,
        b_w,
        Op::LoadProp {
            object: v_a,
            name: s_h,
        },
        true,
    );
    let v_src_set = get_global(&mut m, b_w, s_src_set);
    let (a_set_iid, _) = call_m_res(&mut m, b_w, v_a_h, s_set, vec![v_src_set]);
    let v_k_get = lc(&mut m, b_w, c_k);
    let (hub_get_iid, v_got) = call_m_res(&mut m, b_w, v_hub, s_get, vec![v_k_get]);
    let _ = call_sink(&mut m, b_w, s_sink_chan, v_got);
    let _ = ret_val(&mut m, b_w, None);

    let (_f_main, b_main) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    let v_ext_arg = get_global(&mut m, b_main, s_ext);
    let (_, v_worker_fn) = push_op(
        &mut m,
        b_main,
        Op::DefineFunc {
            body: f_worker,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 1,
        },
        true,
    );
    let _ = call_dir(&mut m, b_main, v_worker_fn, vec![v_ext_arg], false);
    let _ = ret_val(&mut m, b_main, None);

    let chan_k = crate::reactive::channel_sym(crate::reactive::ChannelDomain::DOMAIN_0, s_k);
    let model = crate::platform::test_support::TestHostModel::new()
        .with_taint(move |ctx, idx| {
            idx.wrapper_sites.insert(hs_k);
            idx.bookkeeping_noop_calls.insert(hs_k);
            idx.wrapper_val_sites.insert(v_h_link);
            idx.channel_handles.insert(
                hs_k,
                crate::reactive::ChannelHandleInfo {
                    channel_sym: chan_k,
                    is_two_way: true,
                },
            );
            let (val_handles, _) =
                idx.propagate_channel_handle_vals(ctx.module, ctx.links, ctx.static_lex_env);

            assert_eq!(
                val_handles.get(&v_ext_h).map(Vec::as_slice),
                Some(&[hs_k][..])
            );
            assert_eq!(
                val_handles.get(&v_a_h).map(Vec::as_slice),
                Some(&[hs_k][..])
            );
            assert!(!idx.is_uncertain_handle_carrier(v_h_link));
            assert!(idx.is_uncertain_handle_carrier(v_ext_h));
            assert!(idx.is_uncertain_handle_carrier(v_a_h));

            let pv_ext_h = peel_movs(ctx.module, v_ext_h);
            if val_handles.contains_key(&pv_ext_h) && !idx.is_uncertain_handle_carrier(pv_ext_h) {
                idx.bookkeeping_noop_calls.insert(ext_info_iid);
            }
            assert!(!idx.bookkeeping_noop_calls.contains(&ext_info_iid));

            let pv_a_h = peel_movs(ctx.module, v_a_h);
            idx.wrapper_set_calls.insert(
                a_set_iid,
                crate::reactive::WrapperSetCall::new(pv_a_h, v_src_set),
            );
            idx.handle_set_calls.insert(
                a_set_iid,
                crate::reactive::HandleSetCall::new(val_handles[&v_a_h].clone(), v_src_set),
            );
            idx.channel_value_operands
                .push(crate::reactive::ChannelValueWrite::new(
                    chan_k, a_set_iid, v_src_set,
                ));
            assert!(idx.is_uncertain_handle_call(a_set_iid));

            idx.channel_read_calls.insert(hub_get_iid, chan_k);
            idx.channel_global_readers.push((chan_k, f_worker));
        })
        .into_arc();

    let mut cfg = cfg_of(
        &["SRC_PROP_EXT_INFO", "SRC_PROP_HANDLE_SET"],
        &["sink_prop_ext_info", "sink_prop_handle_chan"],
    );
    cfg.native_identity = true;
    cfg.platform_model = Some(model);

    let (rep, _) = assert_dense_vs_sparse_equiv(&m, &cfg);
    for expected_sink in ["sink_prop_ext_info", "sink_prop_handle_chan"] {
        assert!(
            rep.hits.iter().any(|h| h.sink == expected_sink),
            "expected hit at `{expected_sink}`, got {:?}",
            rep.hits
        );
    }
}
