//! End-to-end L1 integration tests for Unified ArkUI V1+V2 reactive state,
//! `UIUtils.{makeObserved, getTarget}`, `Repeat` fluent chains,
//! `observeRecycleComponentCreation`, `AppStorageV2.connect` /
//! `PersistenceV2.globalConnect`, `@ComponentV2` `@Provider`/`@Consumer`,
//! `@Param`, `@Computed`, `@Monitor` on `ViewV2`, and `@ObservedV2` + `@Trace` +
//! `@Monitor` model classes (`#35`).

use std::collections::BTreeSet;

use super::reactive_helpers::*;
use super::*;

fn new_single_record_module() -> (Module, ClassId) {
    let mut m = Module::new();
    let d_rec = m.sym.intern("L@bundle:com.demo.v2/entry/ets/Index;");
    let n_rec = m.sym.intern("@bundle:com.demo.v2/entry/ets/Index");
    let cid = ClassId::new(0);
    let mut c0 = ClassData::new(d_rec, n_rec);
    c0.role = ClassRole::ModuleRecord;
    m.classes.push(c0);
    m.add_module_record(ModuleRecord {
        name: n_rec,
        owner_class: Some(cid),
        entry_func: None,
        kind: ModuleRecordKind::Esm(EsModule {
            imports: Vec::new(),
            exports: Vec::new(),
            module_requests: Vec::new(),
        }),
    });
    (m, cid)
}

fn load_str(m: &mut Module, bid: BlockId, s: &str) -> ValueId {
    let sym = m.sym.intern(s);
    let cid = m.consts.push(Const::String(sym));
    load_const(m, bid, cid)
}

fn load_undef(m: &mut Module, bid: BlockId) -> ValueId {
    let cid = m.consts.push(Const::Undefined);
    load_const(m, bid, cid)
}

fn alloc_empty_obj(m: &mut Module, bid: BlockId) -> (InstId, ValueId) {
    let shape = m.consts.push(Const::ObjectLiteral {
        keys: Vec::new(),
        values: Vec::new(),
    });
    push_op(m, bid, Op::AllocObject { shape }, true)
}

fn alloc_empty_arr(m: &mut Module, bid: BlockId) -> (InstId, ValueId) {
    let shape = m.consts.push(Const::ArrayLiteral(Vec::new()));
    push_op(m, bid, Op::AllocArray { shape: Some(shape) }, true)
}

fn store_arr_elem(m: &mut Module, bid: BlockId, arr: ValueId, idx: u32, value: ValueId) {
    let cid = m.consts.push(Const::Int32(idx));
    let v_idx = load_const(m, bid, cid);
    let _ = push_op(
        m,
        bid,
        Op::StorePropIdx {
            object: arr,
            index: v_idx,
            value,
        },
        false,
    );
}

fn define_func_val(m: &mut Module, bid: BlockId, body: FuncId) -> ValueId {
    push_op(
        m,
        bid,
        Op::DefineFunc {
            env: EnvBase::Current,
            body,
            length: 0,
            captures: Vec::new(),
        },
        true,
    )
    .1
}

fn call_direct(
    m: &mut Module,
    bid: BlockId,
    callee: ValueId,
    args: Vec<ValueId>,
    has_res: bool,
) -> (InstId, ValueId) {
    push_op(
        m,
        bid,
        Op::Call {
            callee,
            this: None,
            args,
            kind: CallKind::Direct,
        },
        has_res,
    )
}

fn call_new(
    m: &mut Module,
    bid: BlockId,
    callee: ValueId,
    args: Vec<ValueId>,
) -> (InstId, ValueId) {
    push_op(
        m,
        bid,
        Op::Call {
            callee,
            this: None,
            args,
            kind: CallKind::New,
        },
        true,
    )
}

fn call_source(m: &mut Module, bid: BlockId) -> ValueId {
    let s_src = m.sym.intern("TAINT_SRC");
    let fn_src = get_global(m, bid, s_src);
    call_direct(m, bid, fn_src, Vec::new(), true).1
}

fn define_class_with_members(
    m: &mut Module,
    bid: BlockId,
    ctor: FuncId,
    heritage: Option<ValueId>,
    members_spec: &[(&str, FuncId, LitMethodKind)],
) -> (InstId, ValueId) {
    let mut arr = Vec::new();
    let mut member_attrs = Vec::new();
    for &(name, fid, lkind) in members_spec {
        let nsym = m.sym.intern(name);
        let nc = m.consts.push(Const::String(nsym));
        let mc = m.consts.push(Const::MethodRef {
            func: fid,
            kind: lkind,
        });
        arr.push(nc);
        arr.push(mc);
        let fkind = match lkind {
            LitMethodKind::Getter => FunctionKind::Getter,
            LitMethodKind::Setter => FunctionKind::Setter,
            _ => FunctionKind::Function,
        };
        member_attrs.push(MemberAttrs {
            is_static: false,
            kind: fkind,
        });
    }
    let cnt = m.consts.push(Const::Int32(members_spec.len() as u32));
    arr.push(cnt);
    let members = m.consts.push(Const::ArrayLiteral(arr));
    push_op(
        m,
        bid,
        Op::DefineClass(Box::new(DefineClassData {
            ctor,
            heritage,
            members,
            member_attrs,
            count: 0,
        })),
        true,
    )
}

fn hit_sinks(report: &erek_taint::driver::TaintReport) -> BTreeSet<String> {
    report.hits.iter().map(|h| h.sink.clone()).collect()
}

#[test]
fn ui_utils_make_observed_and_get_target_preserve_field_sensitive_taint() {
    let (mut m, cid) = new_single_record_module();
    let (_, b0) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);

    let s_ui_utils = m.sym.intern("UIUtils");
    let s_make_obs = m.sym.intern("makeObserved");
    let s_get_target = m.sym.intern("getTarget");
    let s_secret = m.sym.intern("secret");
    let s_secret2 = m.sym.intern("secret2");
    let s_safe = m.sym.intern("safe");
    let s_sink_sec1 = m.sym.intern("sink_sec1");
    let s_sink_sec2 = m.sym.intern("sink_sec2");
    let s_sink_safe = m.sym.intern("sink_safe");

    let (obj_site, v_obj) = alloc_empty_obj(&mut m, b0);
    let v_taint1 = call_source(&mut m, b0);
    let v_ok = load_str(&mut m, b0, "ok");
    store_prop(&mut m, b0, v_obj, s_secret, v_taint1);
    store_prop(&mut m, b0, v_obj, s_safe, v_ok);

    let ui_utils = get_global(&mut m, b0, s_ui_utils);
    let (_, v_proxy) = call_method(&mut m, b0, ui_utils, s_make_obs, vec![v_obj], true);

    // Mutate `proxy.secret2 = TAINT_SRC()` after `makeObserved`, then unwrap via `UIUtils.getTarget(proxy)`.
    let v_taint2 = call_source(&mut m, b0);
    store_prop(&mut m, b0, v_proxy, s_secret2, v_taint2);

    let (_, v_raw) = call_method(&mut m, b0, ui_utils, s_get_target, vec![v_proxy], true);

    let r_sec1 = load_prop(&mut m, b0, v_proxy, s_secret);
    let r_sec2 = load_prop(&mut m, b0, v_raw, s_secret2);
    let r_safe = load_prop(&mut m, b0, v_raw, s_safe);

    call_sink(&mut m, b0, s_sink_sec1, r_sec1);
    call_sink(&mut m, b0, s_sink_sec2, r_sec2);
    call_sink(&mut m, b0, s_sink_safe, r_safe);
    ret_none(&mut m, b0);

    let inspector = TestTaintInspector::build(&m, None);
    assert!(
        !inspector.site_may_reach_unknown(obj_site),
        "UIUtils.makeObserved / UIUtils.getTarget must not escape wrapped object"
    );

    let mut cfg = ohos_default_taint_cfg();
    cfg.sources = vec![SourceSpec::CallReturn {
        name: "TAINT_SRC".into(),
    }];
    cfg.sinks = vec![
        SinkSpec::Call {
            name: "sink_sec1".into(),
        },
        SinkSpec::Call {
            name: "sink_sec2".into(),
        },
        SinkSpec::Call {
            name: "sink_safe".into(),
        },
    ];
    let rep = run_taint(&m, &cfg);
    let sinks = hit_sinks(&rep);
    assert!(
        sinks.contains("sink_sec1"),
        "expected proxy.secret taint hit: {sinks:?}"
    );
    assert!(
        sinks.contains("sink_sec2"),
        "expected getTarget(proxy).secret2 taint hit: {sinks:?}"
    );
    assert!(
        !sinks.contains("sink_safe"),
        "clean sibling field must stay untainted: {sinks:?}"
    );
}

#[test]
fn repeat_fluent_chain_and_observe_recycle_on_viewv2_and_local_array_isolate_item_and_index() {
    let (mut m, cid) = new_single_record_module();

    let s_view_v2 = m.sym.intern("ViewV2");
    let s_comp_v2 = m.sym.intern("ComponentV2");
    let s_local = m.sym.intern("Local");
    let s_repeat = m.sym.intern("Repeat");
    let s_prototype = m.sym.intern("prototype");
    let s_items = m.sym.intern("items");
    let s_clean_items = m.sym.intern("cleanItems");
    let s_banner = m.sym.intern("banner");
    let s_item = m.sym.intern("item");
    let s_index = m.sym.intern("index");
    let s_secret = m.sym.intern("secret");
    let s_safe = m.sym.intern("safe");
    let s_virtual_scroll = m.sym.intern("virtualScroll");
    let s_each = m.sym.intern("each");
    let s_template = m.sym.intern("template");
    let s_key = m.sym.intern("key");
    let s_template_id = m.sym.intern("templateId");
    let s_total_count = m.sym.intern("totalCount");
    let s_render = m.sym.intern("render");
    let s_obs_recycle = m.sym.intern("observeRecycleComponentCreation");

    let s_sink1 = m.sym.intern("sink1");
    let s_sink2 = m.sym.intern("sink2");
    let s_sink3 = m.sym.intern("sink3");
    let s_sink4 = m.sym.intern("sink4");
    let s_sink5 = m.sym.intern("sink5");
    let s_sink6 = m.sym.intern("sink6");
    let s_sink_local_each = m.sym.intern("sink_local_each");
    let s_sink_local_safe = m.sym.intern("sink_local_safe");
    let s_sink_local_tmpl_sec = m.sym.intern("sink_local_tmpl_sec");
    let s_sink_local_tmpl_safe = m.sym.intern("sink_local_tmpl_safe");
    let s_sink_local_idx = m.sym.intern("sink_local_idx");
    let s_sink_local_key = m.sym.intern("sink_local_key");
    let s_sink_local_tid_safe = m.sym.intern("sink_local_tid_safe");
    let s_sink_recycle = m.sym.intern("sink_recycle");

    // 1. ViewV2 constructor: `super(); this.items = [TAINT_SRC()]; this.cleanItems = ["ok"]; this.banner = TAINT_SRC();`
    let (f_ctor, b_ctor) = add_fn_in(&mut m, cid, "RepeatPage", FunctionKind::Constructor, 5);
    let p_ctor_in_this = m.functions[f_ctor.index()].params[2];
    let v_base_ctor = get_global(&mut m, b_ctor, s_view_v2);
    let (_, p_ctor_this) = push_op(
        &mut m,
        b_ctor,
        Op::Call {
            callee: v_base_ctor,
            this: Some(p_ctor_in_this),
            args: Vec::new(),
            kind: CallKind::Super,
        },
        true,
    );
    let v_t1 = call_source(&mut m, b_ctor);
    let (_, v_arr) = alloc_empty_arr(&mut m, b_ctor);
    store_arr_elem(&mut m, b_ctor, v_arr, 0, v_t1);
    store_prop(&mut m, b_ctor, p_ctor_this, s_items, v_arr);

    let v_ok1 = load_str(&mut m, b_ctor, "ok");
    let (_, v_clean_arr) = alloc_empty_arr(&mut m, b_ctor);
    store_arr_elem(&mut m, b_ctor, v_clean_arr, 0, v_ok1);
    store_prop(&mut m, b_ctor, p_ctor_this, s_clean_items, v_clean_arr);

    let v_t_banner = call_source(&mut m, b_ctor);
    store_prop(&mut m, b_ctor, p_ctor_this, s_banner, v_t_banner);
    let _ = push_op(
        &mut m,
        b_ctor,
        Op::Return {
            value: Some(p_ctor_this),
        },
        false,
    );

    // Callbacks for ViewV2 `Repeat(this.items, this)` & `Repeat(this.cleanItems, this)`:
    // `.each((ri) => { sink1(ri.item); sink3(ri.index); })`
    let (f_each, b_each) = add_fn_in(&mut m, cid, "each_cb", FunctionKind::Arrow, 4);
    let p_ri = m.functions[f_each.index()].params[3];
    let v_ri_item = load_prop(&mut m, b_each, p_ri, s_item);
    let v_ri_idx = load_prop(&mut m, b_each, p_ri, s_index);
    call_sink(&mut m, b_each, s_sink1, v_ri_item);
    call_sink(&mut m, b_each, s_sink3, v_ri_idx);
    ret_none(&mut m, b_each);

    // Clean `.each((ri) => sink2(ri.item))` on `this.cleanItems`
    let (f_clean_each, b_ceach) = add_fn_in(&mut m, cid, "clean_each_cb", FunctionKind::Arrow, 4);
    let p_cri = m.functions[f_clean_each.index()].params[3];
    let v_cri_item = load_prop(&mut m, b_ceach, p_cri, s_item);
    call_sink(&mut m, b_ceach, s_sink2, v_cri_item);
    ret_none(&mut m, b_ceach);

    // `.template("t", (ri) => sink4(ri.item))`
    let (f_tmpl, b_tmpl) = add_fn_in(&mut m, cid, "tmpl_cb", FunctionKind::Arrow, 4);
    let p_tri = m.functions[f_tmpl.index()].params[3];
    let v_tri_item = load_prop(&mut m, b_tmpl, p_tri, s_item);
    call_sink(&mut m, b_tmpl, s_sink4, v_tri_item);
    ret_none(&mut m, b_tmpl);

    // `.key((it) => sink5(it))` (unwrapped `it`!)
    let (f_key, b_key) = add_fn_in(&mut m, cid, "key_cb", FunctionKind::Arrow, 4);
    let p_kit = m.functions[f_key.index()].params[3];
    call_sink(&mut m, b_key, s_sink5, p_kit);
    ret_none(&mut m, b_key);

    // Clean `.templateId((it) => sink6(it))` on `this.cleanItems` (unwrapped `it`!)
    let (f_tid, b_tid) = add_fn_in(&mut m, cid, "tid_cb", FunctionKind::Arrow, 4);
    let p_tit = m.functions[f_tid.index()].params[3];
    call_sink(&mut m, b_tid, s_sink6, p_tit);
    ret_none(&mut m, b_tid);

    // `this.observeRecycleComponentCreation("ReusableChild", (elmtId, isInitial) => sink_recycle(this.banner))`
    let (f_rec_cb, b_rec_cb) = add_fn_in(&mut m, cid, "recycle_cb", FunctionKind::Arrow, 5);
    let v_cap_this = push_op(
        &mut m,
        b_rec_cb,
        Op::GetLexVar {
            env: EnvBase::Current,
            level: 0,
            slot: 0,
            kind: LexEnvKind::Plain,
        },
        true,
    )
    .1;
    let v_ban = load_prop(&mut m, b_rec_cb, v_cap_this, s_banner);
    call_sink(&mut m, b_rec_cb, s_sink_recycle, v_ban);
    ret_none(&mut m, b_rec_cb);

    // `initialRender` on `RepeatPage`
    let (f_render, b_ren) = add_fn_in(&mut m, cid, "initialRender", FunctionKind::Function, 3);
    let p_ren_this = m.functions[f_render.index()].params[2];
    let _ = push_op(
        &mut m,
        b_ren,
        Op::NewLexEnv {
            parent: EnvBase::Current,
            num_vars: 1,
            kind: LexEnvKind::Plain,
        },
        true,
    );
    let _ = push_op(
        &mut m,
        b_ren,
        Op::PutLexVar {
            env: EnvBase::Current,
            level: 0,
            slot: 0,
            value: p_ren_this,
            kind: LexEnvKind::Plain,
        },
        false,
    );

    let v_this_items = load_prop(&mut m, b_ren, p_ren_this, s_items);
    let fn_repeat = get_global(&mut m, b_ren, s_repeat);
    let (_, r0) = call_direct(
        &mut m,
        b_ren,
        fn_repeat,
        vec![v_this_items, p_ren_this],
        true,
    );
    let (_, v_vs_opts) = alloc_empty_obj(&mut m, b_ren);
    let (_, r1) = call_method(&mut m, b_ren, r0, s_virtual_scroll, vec![v_vs_opts], true);
    let cb_each = define_func_val(&mut m, b_ren, f_each);
    let (_, r2) = call_method(&mut m, b_ren, r1, s_each, vec![cb_each], true);
    let s_t_val = load_str(&mut m, b_ren, "t");
    let cb_tmpl = define_func_val(&mut m, b_ren, f_tmpl);
    let (_, r3) = call_method(&mut m, b_ren, r2, s_template, vec![s_t_val, cb_tmpl], true);
    let cb_key = define_func_val(&mut m, b_ren, f_key);
    let (_, r4) = call_method(&mut m, b_ren, r3, s_key, vec![cb_key], true);
    let c_one = m.consts.push(Const::Int32(1));
    let v_one = load_const(&mut m, b_ren, c_one);
    let (_, r5) = call_method(&mut m, b_ren, r4, s_total_count, vec![v_one], true);
    let _ = call_method(&mut m, b_ren, r5, s_render, Vec::new(), false);

    let v_this_clean = load_prop(&mut m, b_ren, p_ren_this, s_clean_items);
    let (_, cr0) = call_direct(
        &mut m,
        b_ren,
        fn_repeat,
        vec![v_this_clean, p_ren_this],
        true,
    );
    let cb_ceach = define_func_val(&mut m, b_ren, f_clean_each);
    let (_, cr1) = call_method(&mut m, b_ren, cr0, s_each, vec![cb_ceach], true);
    let cb_tid = define_func_val(&mut m, b_ren, f_tid);
    let (_, cr2) = call_method(&mut m, b_ren, cr1, s_template_id, vec![cb_tid], true);
    let _ = call_method(&mut m, b_ren, cr2, s_render, Vec::new(), false);

    let v_child_name = load_str(&mut m, b_ren, "ReusableChild");
    let cb_recycle = define_func_val(&mut m, b_ren, f_rec_cb);
    let _ = call_method(
        &mut m,
        b_ren,
        p_ren_this,
        s_obs_recycle,
        vec![v_child_name, cb_recycle],
        false,
    );
    ret_none(&mut m, b_ren);

    // 2. Function-local object array `Repeat(localArr).virtualScroll(...).each(...).template("t", ...).key(...).templateId(...).render()`
    //    verifying full field sensitivity (`ri.item.secret` / `it.secret` tainted, `ri.item.safe` / `it.safe` clean, `ri.index` clean)!
    let (f_leach, b_leach) = add_fn_in(&mut m, cid, "local_each_cb", FunctionKind::Arrow, 4);
    let p_lri = m.functions[f_leach.index()].params[3];
    let v_lri_item = load_prop(&mut m, b_leach, p_lri, s_item);
    let v_lri_sec = load_prop(&mut m, b_leach, v_lri_item, s_secret);
    let v_lri_safe = load_prop(&mut m, b_leach, v_lri_item, s_safe);
    let v_lri_idx = load_prop(&mut m, b_leach, p_lri, s_index);
    call_sink(&mut m, b_leach, s_sink_local_each, v_lri_sec);
    call_sink(&mut m, b_leach, s_sink_local_safe, v_lri_safe);
    call_sink(&mut m, b_leach, s_sink_local_idx, v_lri_idx);
    ret_none(&mut m, b_leach);

    let (f_ltmpl, b_ltmpl) = add_fn_in(&mut m, cid, "local_tmpl_cb", FunctionKind::Arrow, 4);
    let p_ltri = m.functions[f_ltmpl.index()].params[3];
    let v_ltri_item = load_prop(&mut m, b_ltmpl, p_ltri, s_item);
    let v_ltri_sec = load_prop(&mut m, b_ltmpl, v_ltri_item, s_secret);
    let v_ltri_safe = load_prop(&mut m, b_ltmpl, v_ltri_item, s_safe);
    call_sink(&mut m, b_ltmpl, s_sink_local_tmpl_sec, v_ltri_sec);
    call_sink(&mut m, b_ltmpl, s_sink_local_tmpl_safe, v_ltri_safe);
    ret_none(&mut m, b_ltmpl);

    let (f_lkey, b_lkey) = add_fn_in(&mut m, cid, "local_key_cb", FunctionKind::Arrow, 4);
    let p_lkit = m.functions[f_lkey.index()].params[3];
    let v_lkit_sec = load_prop(&mut m, b_lkey, p_lkit, s_secret);
    call_sink(&mut m, b_lkey, s_sink_local_key, v_lkit_sec);
    ret_none(&mut m, b_lkey);

    let (f_ltid, b_ltid) = add_fn_in(&mut m, cid, "local_tid_cb", FunctionKind::Arrow, 4);
    let p_ltit = m.functions[f_ltid.index()].params[3];
    let v_ltit_safe = load_prop(&mut m, b_ltid, p_ltit, s_safe);
    call_sink(&mut m, b_ltid, s_sink_local_tid_safe, v_ltit_safe);
    ret_none(&mut m, b_ltid);

    let (_, b_main) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    let v_view_v2 = get_global(&mut m, b_main, s_view_v2);
    let (_, cls_v) = define_class_with_members(
        &mut m,
        b_main,
        f_ctor,
        Some(v_view_v2),
        &[("initialRender", f_render, LitMethodKind::Method)],
    );
    let proto_v = load_prop(&mut m, b_main, cls_v, s_prototype);
    let fn_local_dec = get_global(&mut m, b_main, s_local);
    let v_items_str = load_str(&mut m, b_main, "items");
    let _ = call_direct(
        &mut m,
        b_main,
        fn_local_dec,
        vec![proto_v, v_items_str],
        false,
    );
    let fn_comp_v2 = get_global(&mut m, b_main, s_comp_v2);
    let _ = call_direct(&mut m, b_main, fn_comp_v2, vec![cls_v], true);

    // Local array `Repeat(localArr).virtualScroll(...).each(...).template(...).key(...).templateId(...).render()`
    let (_, v_lelem) = alloc_empty_obj(&mut m, b_main);
    let v_lt = call_source(&mut m, b_main);
    let v_lok = load_str(&mut m, b_main, "ok");
    store_prop(&mut m, b_main, v_lelem, s_secret, v_lt);
    store_prop(&mut m, b_main, v_lelem, s_safe, v_lok);
    let (_, v_larr) = alloc_empty_arr(&mut m, b_main);
    store_arr_elem(&mut m, b_main, v_larr, 0, v_lelem);
    let fn_rep2 = get_global(&mut m, b_main, s_repeat);
    let (_, lr0) = call_direct(&mut m, b_main, fn_rep2, vec![v_larr], true);
    let (_, lvs_opts) = alloc_empty_obj(&mut m, b_main);
    let (_, lr_vs) = call_method(&mut m, b_main, lr0, s_virtual_scroll, vec![lvs_opts], true);
    let lcb_each = define_func_val(&mut m, b_main, f_leach);
    let (_, lr1) = call_method(&mut m, b_main, lr_vs, s_each, vec![lcb_each], true);
    let v_lt_str = load_str(&mut m, b_main, "t");
    let lcb_tmpl = define_func_val(&mut m, b_main, f_ltmpl);
    let (_, lr2) = call_method(
        &mut m,
        b_main,
        lr1,
        s_template,
        vec![v_lt_str, lcb_tmpl],
        true,
    );
    let lcb_key = define_func_val(&mut m, b_main, f_lkey);
    let (_, lr3) = call_method(&mut m, b_main, lr2, s_key, vec![lcb_key], true);
    let lcb_tid = define_func_val(&mut m, b_main, f_ltid);
    let (_, lr4) = call_method(&mut m, b_main, lr3, s_template_id, vec![lcb_tid], true);
    let _ = call_method(&mut m, b_main, lr4, s_render, Vec::new(), false);
    ret_none(&mut m, b_main);

    let mut cfg = ohos_default_taint_cfg();
    cfg.lifecycle_harness = true;
    cfg.sources = vec![SourceSpec::CallReturn {
        name: "TAINT_SRC".into(),
    }];
    for sink_name in [
        "sink1",
        "sink2",
        "sink3",
        "sink4",
        "sink5",
        "sink6",
        "sink_local_each",
        "sink_local_safe",
        "sink_local_tmpl_sec",
        "sink_local_tmpl_safe",
        "sink_local_idx",
        "sink_local_key",
        "sink_local_tid_safe",
        "sink_recycle",
    ] {
        cfg.sinks.push(SinkSpec::Call {
            name: sink_name.into(),
        });
    }
    let rep = run_taint(&m, &cfg);
    let sinks = hit_sinks(&rep);
    assert!(
        sinks.contains("sink1"),
        "expected ViewV2 Repeat.each ri.item hit: {sinks:?}"
    );
    assert!(
        sinks.contains("sink4"),
        "expected ViewV2 Repeat.template ri.item hit: {sinks:?}"
    );
    assert!(
        sinks.contains("sink5"),
        "expected ViewV2 Repeat.key unwrapped it hit: {sinks:?}"
    );
    assert!(
        sinks.contains("sink_local_each"),
        "expected local Repeat.each ri.item.secret hit: {sinks:?}"
    );
    assert!(
        sinks.contains("sink_local_tmpl_sec"),
        "expected local Repeat.template ri.item.secret hit: {sinks:?}"
    );
    assert!(
        sinks.contains("sink_local_key"),
        "expected local Repeat.key unwrapped it.secret hit: {sinks:?}"
    );
    assert!(
        sinks.contains("sink_recycle"),
        "expected observeRecycleComponentCreation callback hit: {sinks:?}"
    );
    assert!(
        !sinks.contains("sink2"),
        "clean ViewV2 Repeat.each ri.item must stay untainted: {sinks:?}"
    );
    assert!(
        !sinks.contains("sink3"),
        "unset sibling ri.index must stay untainted: {sinks:?}"
    );
    assert!(
        !sinks.contains("sink6"),
        "clean ViewV2 Repeat.templateId it must stay untainted: {sinks:?}"
    );
    assert!(
        !sinks.contains("sink_local_safe"),
        "local Repeat.each ri.item.safe must stay untainted: {sinks:?}"
    );
    assert!(
        !sinks.contains("sink_local_tmpl_safe"),
        "local Repeat.template ri.item.safe must stay untainted: {sinks:?}"
    );
    assert!(
        !sinks.contains("sink_local_tid_safe"),
        "local Repeat.templateId it.safe must stay untainted: {sinks:?}"
    );
    assert!(
        !sinks.contains("sink_local_idx"),
        "local Repeat.each ri.index must stay untainted: {sinks:?}"
    );
}

#[test]
fn app_storage_v2_and_persistence_v2_connect_and_global_connect_share_field_sensitive_taint() {
    let (mut m, cid) = new_single_record_module();

    let s_view_v2 = m.sym.intern("ViewV2");
    let s_app_v2 = m.sym.intern("AppStorageV2");
    let s_pers_v2 = m.sym.intern("PersistenceV2");
    let s_obs_v2 = m.sym.intern("ObservedV2");
    let s_connect = m.sym.intern("connect");
    let s_global_connect = m.sym.intern("globalConnect");
    let s_type = m.sym.intern("type");
    let s_key = m.sym.intern("key");
    let s_default_creator = m.sym.intern("defaultCreator");
    let s_secret = m.sym.intern("secret");
    let s_safe = m.sym.intern("safe");
    let s_token = m.sym.intern("token");
    let s_clean = m.sym.intern("clean");

    let s_sink_dc_sec = m.sym.intern("sink_dc_sec");
    let s_sink_dc_safe = m.sym.intern("sink_dc_safe");
    let s_sink_other_k = m.sym.intern("sink_other_k");
    let s_sink_mut_sec = m.sym.intern("sink_mut_sec");
    let s_sink_mut_explicit = m.sym.intern("sink_mut_explicit");
    let s_sink_mut_safe = m.sym.intern("sink_mut_safe");
    let s_sink_p_sec = m.sym.intern("sink_p_sec");
    let s_sink_p_safe = m.sym.intern("sink_p_safe");

    // Model constructors (`CreatorStore`, `DefaultKeyStore`, `PersistStore`)
    let (f_cstore_ctor, b_cs) =
        add_fn_in(&mut m, cid, "CreatorStore", FunctionKind::Constructor, 3);
    let p_cs_this = m.functions[f_cstore_ctor.index()].params[2];
    let _ = push_op(
        &mut m,
        b_cs,
        Op::Return {
            value: Some(p_cs_this),
        },
        false,
    );

    let (f_dstore_ctor, b_ds) =
        add_fn_in(&mut m, cid, "DefaultKeyStore", FunctionKind::Constructor, 3);
    let p_ds_this = m.functions[f_dstore_ctor.index()].params[2];
    let _ = push_op(
        &mut m,
        b_ds,
        Op::Return {
            value: Some(p_ds_this),
        },
        false,
    );

    let (f_pstore_ctor, b_ps) =
        add_fn_in(&mut m, cid, "PersistStore", FunctionKind::Constructor, 3);
    let p_ps_this = m.functions[f_pstore_ctor.index()].params[2];
    let _ = push_op(
        &mut m,
        b_ps,
        Op::Return {
            value: Some(p_ps_this),
        },
        false,
    );

    // `defaultCreator` for `AppStorageV2.connect(CreatorStore, "explicit_k", () => ({ secret: TAINT_SRC(), safe: "ok" }))`
    let (f_dc_app, b_dc_app) =
        add_fn_in(&mut m, cid, "app_default_creator", FunctionKind::Arrow, 3);
    let (_, v_dc_obj) = alloc_empty_obj(&mut m, b_dc_app);
    let v_dc_t = call_source(&mut m, b_dc_app);
    let v_dc_ok = load_str(&mut m, b_dc_app, "ok");
    store_prop(&mut m, b_dc_app, v_dc_obj, s_secret, v_dc_t);
    store_prop(&mut m, b_dc_app, v_dc_obj, s_safe, v_dc_ok);
    let _ = push_op(
        &mut m,
        b_dc_app,
        Op::Return {
            value: Some(v_dc_obj),
        },
        false,
    );

    // `defaultCreator` for `PersistenceV2.globalConnect({ type: PersistStore, key: "persist_k", defaultCreator })`
    let (f_dc_pers, b_dc_pers) =
        add_fn_in(&mut m, cid, "pers_default_creator", FunctionKind::Arrow, 3);
    let (_, v_p_obj) = alloc_empty_obj(&mut m, b_dc_pers);
    let v_p_t = call_source(&mut m, b_dc_pers);
    let v_p_ok = load_str(&mut m, b_dc_pers, "ok");
    store_prop(&mut m, b_dc_pers, v_p_obj, s_secret, v_p_t);
    store_prop(&mut m, b_dc_pers, v_p_obj, s_safe, v_p_ok);
    let _ = push_op(
        &mut m,
        b_dc_pers,
        Op::Return {
            value: Some(v_p_obj),
        },
        false,
    );

    // `WriterView extends ViewV2`: seeds `AppStorageV2` & `PersistenceV2`
    let (f_w_ctor, b_wc) = add_fn_in(&mut m, cid, "WriterView", FunctionKind::Constructor, 5);
    let p_wc_this = m.functions[f_w_ctor.index()].params[2];
    let _ = push_op(
        &mut m,
        b_wc,
        Op::Return {
            value: Some(p_wc_this),
        },
        false,
    );

    let (f_w_ren, b_wr) = add_fn_in(
        &mut m,
        cid,
        "Writer_initialRender",
        FunctionKind::Function,
        3,
    );
    let v_app_w = get_global(&mut m, b_wr, s_app_v2);
    let v_pers_w = get_global(&mut m, b_wr, s_pers_v2);
    let v_cs_cls_w = push_op(
        &mut m,
        b_wr,
        Op::LoadModuleVar {
            index: 0,
            kind: ModuleVarKind::Local,
        },
        true,
    )
    .1;
    let v_ds_cls_w = push_op(
        &mut m,
        b_wr,
        Op::LoadModuleVar {
            index: 1,
            kind: ModuleVarKind::Local,
        },
        true,
    )
    .1;
    let v_ps_cls_w = push_op(
        &mut m,
        b_wr,
        Op::LoadModuleVar {
            index: 2,
            kind: ModuleVarKind::Local,
        },
        true,
    )
    .1;

    // 1) `AppStorageV2.connect(CreatorStore, "explicit_k", app_default_creator)`
    let v_exp_k = load_str(&mut m, b_wr, "explicit_k");
    let cb_dc_app = define_func_val(&mut m, b_wr, f_dc_app);
    let _ = call_method(
        &mut m,
        b_wr,
        v_app_w,
        s_connect,
        vec![v_cs_cls_w, v_exp_k, cb_dc_app],
        true,
    );

    // 2) `const s1 = AppStorageV2.connect(DefaultKeyStore); s1.token = TAINT_SRC(); s1.clean = "ok";`
    let (_, v_s1) = call_method(&mut m, b_wr, v_app_w, s_connect, vec![v_ds_cls_w], true);
    let v_tok_t = call_source(&mut m, b_wr);
    let v_tok_ok = load_str(&mut m, b_wr, "ok");
    store_prop(&mut m, b_wr, v_s1, s_token, v_tok_t);
    store_prop(&mut m, b_wr, v_s1, s_clean, v_tok_ok);

    // 3) `PersistenceV2.globalConnect({ type: PersistStore, key: "persist_k", defaultCreator: pers_default_creator })`
    let (_, v_cfg_w) = alloc_empty_obj(&mut m, b_wr);
    let v_pk_w = load_str(&mut m, b_wr, "persist_k");
    let cb_dc_pers = define_func_val(&mut m, b_wr, f_dc_pers);
    store_prop(&mut m, b_wr, v_cfg_w, s_type, v_ps_cls_w);
    store_prop(&mut m, b_wr, v_cfg_w, s_key, v_pk_w);
    store_prop(&mut m, b_wr, v_cfg_w, s_default_creator, cb_dc_pers);
    let _ = call_method(
        &mut m,
        b_wr,
        v_pers_w,
        s_global_connect,
        vec![v_cfg_w],
        true,
    );
    ret_none(&mut m, b_wr);

    // `ReaderView extends ViewV2`: connects in another component and reads fields
    let (f_r_ctor, b_rc) = add_fn_in(&mut m, cid, "ReaderView", FunctionKind::Constructor, 5);
    let p_rc_this = m.functions[f_r_ctor.index()].params[2];
    let _ = push_op(
        &mut m,
        b_rc,
        Op::Return {
            value: Some(p_rc_this),
        },
        false,
    );

    let (f_r_ren, b_rr) = add_fn_in(
        &mut m,
        cid,
        "Reader_initialRender",
        FunctionKind::Function,
        3,
    );
    let v_app_r = get_global(&mut m, b_rr, s_app_v2);
    let v_pers_r = get_global(&mut m, b_rr, s_pers_v2);
    let v_cs_cls_r = push_op(
        &mut m,
        b_rr,
        Op::LoadModuleVar {
            index: 0,
            kind: ModuleVarKind::Local,
        },
        true,
    )
    .1;
    let v_ds_cls_r = push_op(
        &mut m,
        b_rr,
        Op::LoadModuleVar {
            index: 1,
            kind: ModuleVarKind::Local,
        },
        true,
    )
    .1;
    let v_ps_cls_r = push_op(
        &mut m,
        b_rr,
        Op::LoadModuleVar {
            index: 2,
            kind: ModuleVarKind::Local,
        },
        true,
    )
    .1;

    let v_exp_kr = load_str(&mut m, b_rr, "explicit_k");
    let (_, r_dc) = call_method(
        &mut m,
        b_rr,
        v_app_r,
        s_connect,
        vec![v_cs_cls_r, v_exp_kr],
        true,
    );
    let r_dc_sec = load_prop(&mut m, b_rr, r_dc, s_secret);
    let r_dc_safe = load_prop(&mut m, b_rr, r_dc, s_safe);
    call_sink(&mut m, b_rr, s_sink_dc_sec, r_dc_sec);
    call_sink(&mut m, b_rr, s_sink_dc_safe, r_dc_safe);

    let v_other_kr = load_str(&mut m, b_rr, "unrelated_k");
    let (_, r_other) = call_method(
        &mut m,
        b_rr,
        v_app_r,
        s_connect,
        vec![v_cs_cls_r, v_other_kr],
        true,
    );
    let r_other_sec = load_prop(&mut m, b_rr, r_other, s_secret);
    call_sink(&mut m, b_rr, s_sink_other_k, r_other_sec);

    // Read `DefaultKeyStore` via both omitted key AND explicit `"DefaultKeyStore"` key!
    let (_, r_def) = call_method(&mut m, b_rr, v_app_r, s_connect, vec![v_ds_cls_r], true);
    let r_def_tok = load_prop(&mut m, b_rr, r_def, s_token);
    let r_def_clean = load_prop(&mut m, b_rr, r_def, s_clean);
    call_sink(&mut m, b_rr, s_sink_mut_sec, r_def_tok);
    call_sink(&mut m, b_rr, s_sink_mut_safe, r_def_clean);

    let v_def_name_str = load_str(&mut m, b_rr, "DefaultKeyStore");
    let (_, r_def_exp) = call_method(
        &mut m,
        b_rr,
        v_app_r,
        s_connect,
        vec![v_ds_cls_r, v_def_name_str],
        true,
    );
    let r_def_exp_tok = load_prop(&mut m, b_rr, r_def_exp, s_token);
    call_sink(&mut m, b_rr, s_sink_mut_explicit, r_def_exp_tok);

    // Read `PersistenceV2.globalConnect({ type: PersistStore, key: "persist_k" })`
    let (_, v_cfg_r) = alloc_empty_obj(&mut m, b_rr);
    let v_pk_r = load_str(&mut m, b_rr, "persist_k");
    store_prop(&mut m, b_rr, v_cfg_r, s_type, v_ps_cls_r);
    store_prop(&mut m, b_rr, v_cfg_r, s_key, v_pk_r);
    let (_, r_pers) = call_method(
        &mut m,
        b_rr,
        v_pers_r,
        s_global_connect,
        vec![v_cfg_r],
        true,
    );
    let r_pers_sec = load_prop(&mut m, b_rr, r_pers, s_secret);
    let r_pers_safe = load_prop(&mut m, b_rr, r_pers, s_safe);
    call_sink(&mut m, b_rr, s_sink_p_sec, r_pers_sec);
    call_sink(&mut m, b_rr, s_sink_p_safe, r_pers_safe);
    ret_none(&mut m, b_rr);

    // `func_main_0` defines classes & module slots
    let (_, b_main) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    let fn_obs_v2 = get_global(&mut m, b_main, s_obs_v2);
    let (_, cs_raw) = define_class_with_members(&mut m, b_main, f_cstore_ctor, None, &[]);
    let (_, cs_dec) = call_direct(&mut m, b_main, fn_obs_v2, vec![cs_raw], true);
    let _ = push_op(
        &mut m,
        b_main,
        Op::StoreModuleVar {
            index: 0,
            value: cs_dec,
        },
        false,
    );

    let (_, ds_raw) = define_class_with_members(&mut m, b_main, f_dstore_ctor, None, &[]);
    let (_, ds_dec) = call_direct(&mut m, b_main, fn_obs_v2, vec![ds_raw], true);
    let _ = push_op(
        &mut m,
        b_main,
        Op::StoreModuleVar {
            index: 1,
            value: ds_dec,
        },
        false,
    );

    let (_, ps_raw) = define_class_with_members(&mut m, b_main, f_pstore_ctor, None, &[]);
    let (_, ps_dec) = call_direct(&mut m, b_main, fn_obs_v2, vec![ps_raw], true);
    let _ = push_op(
        &mut m,
        b_main,
        Op::StoreModuleVar {
            index: 2,
            value: ps_dec,
        },
        false,
    );

    let v_view_v2 = get_global(&mut m, b_main, s_view_v2);
    let _ = define_class_with_members(
        &mut m,
        b_main,
        f_w_ctor,
        Some(v_view_v2),
        &[("initialRender", f_w_ren, LitMethodKind::Method)],
    );
    let _ = define_class_with_members(
        &mut m,
        b_main,
        f_r_ctor,
        Some(v_view_v2),
        &[("initialRender", f_r_ren, LitMethodKind::Method)],
    );
    ret_none(&mut m, b_main);

    // Expand `EsModule.exports` so local `StoreModuleVar` slots `0..=2` exist in `ModuleLinkTable`.
    let s_e0 = m.sym.intern("CreatorStore");
    let s_e1 = m.sym.intern("DefaultKeyStore");
    let s_e2 = m.sym.intern("PersistStore");
    if let Some(rec) = m.module_record_mut(erek_ir::ModuleRecordId::new(0))
        && let ModuleRecordKind::Esm(esm) = &mut rec.kind
    {
        esm.exports.push(ExportDecl::Local {
            local_name: s_e0,
            export_name: s_e0,
        });
        esm.exports.push(ExportDecl::Local {
            local_name: s_e1,
            export_name: s_e1,
        });
        esm.exports.push(ExportDecl::Local {
            local_name: s_e2,
            export_name: s_e2,
        });
    }

    let mut cfg = ohos_default_taint_cfg();
    cfg.lifecycle_harness = true;
    cfg.sources = vec![SourceSpec::CallReturn {
        name: "TAINT_SRC".into(),
    }];
    for sink_name in [
        "sink_dc_sec",
        "sink_dc_safe",
        "sink_other_k",
        "sink_mut_sec",
        "sink_mut_explicit",
        "sink_mut_safe",
        "sink_p_sec",
        "sink_p_safe",
    ] {
        cfg.sinks.push(SinkSpec::Call {
            name: sink_name.into(),
        });
    }
    let rep = run_taint(&m, &cfg);
    let sinks = hit_sinks(&rep);
    assert!(
        sinks.contains("sink_dc_sec"),
        "expected AppStorageV2.connect defaultCreator secret hit: {sinks:?}"
    );
    assert!(
        sinks.contains("sink_mut_sec"),
        "expected AppStorageV2.connect post-connect mutation hit via default Type.name key: {sinks:?}"
    );
    assert!(
        sinks.contains("sink_mut_explicit"),
        "expected default Type.name key to match explicit \"DefaultKeyStore\" key: {sinks:?}"
    );
    assert!(
        sinks.contains("sink_p_sec"),
        "expected PersistenceV2.globalConnect defaultCreator secret hit: {sinks:?}"
    );
    assert!(
        !sinks.contains("sink_dc_safe"),
        "clean field on AppStorageV2 defaultCreator object must stay untainted: {sinks:?}"
    );
    assert!(
        !sinks.contains("sink_other_k"),
        "different AppStorageV2 key must not cross-taint: {sinks:?}"
    );
    assert!(
        !sinks.contains("sink_mut_safe"),
        "clean field on post-connect mutated store must stay untainted: {sinks:?}"
    );
    assert!(
        !sinks.contains("sink_p_safe"),
        "clean field on PersistenceV2.globalConnect object must stay untainted: {sinks:?}"
    );
}

#[test]
fn component_v2_provider_consumer_param_computed_and_monitor_on_view_and_observed_v2_model() {
    let (mut m, cid) = new_single_record_module();

    let s_view_v2 = m.sym.intern("ViewV2");
    let s_comp_v2 = m.sym.intern("ComponentV2");
    let s_obs_v2 = m.sym.intern("ObservedV2");
    let s_reusable_v2 = m.sym.intern("__ReusableV2_Inner_Decorator__");
    let s_entry = m.sym.intern("Entry");
    let s_provider = m.sym.intern("Provider");
    let s_consumer = m.sym.intern("Consumer");
    let s_param = m.sym.intern("Param");
    let s_computed = m.sym.intern("Computed");
    let s_monitor = m.sym.intern("Monitor");
    let s_trace = m.sym.intern("Trace");
    let s_decorate = m.sym.intern("__decorate");
    let s_object = m.sym.intern("Object");
    let s_define_prop = m.sym.intern("defineProperty");
    let s_get = m.sym.intern("get");
    let s_prototype = m.sym.intern("prototype");
    let s_create = m.sym.intern("create");
    let s_obs_comp2 = m.sym.intern("observeComponentCreation2");
    let s_init_param = m.sym.intern("initParam");

    let s_prov_tok = m.sym.intern("provTok");
    let s_cons_tok = m.sym.intern("consTok");
    let s_prov_user = m.sym.intern("provUser");
    let s_cons_user = m.sym.intern("consUser");
    let s_shared_def = m.sym.intern("sharedDefault");
    let s_other_cons = m.sym.intern("otherCons");
    let s_child_param = m.sym.intern("childParam");
    let s_clean_param = m.sym.intern("cleanParam");
    let s_profile = m.sym.intern("profile");
    let s_derived = m.sym.intern("derived");
    let s_derived_def = m.sym.intern("derivedDef");
    let s_mon_field = m.sym.intern("monField");
    let s_mon_safe = m.sym.intern("monSafe");
    let s_secret = m.sym.intern("secret");
    let s_safe = m.sym.intern("safe");

    let s_sink_tok = m.sym.intern("sink_tok");
    let s_sink_user_sec = m.sym.intern("sink_user_sec");
    let s_sink_user_safe = m.sym.intern("sink_user_safe");
    let s_sink_def_alias = m.sym.intern("sink_def_alias");
    let s_sink_other_alias = m.sym.intern("sink_other_alias");
    let s_sink_param = m.sym.intern("sink_param");
    let s_sink_clean_param = m.sym.intern("sink_clean_param");
    let s_sink_comp_sec = m.sym.intern("sink_comp_sec");
    let s_sink_comp_safe = m.sym.intern("sink_comp_safe");
    let s_sink_defprop_sec = m.sym.intern("sink_defprop_sec");
    let s_sink_view_mon = m.sym.intern("sink_view_mon");
    let s_sink_view_mon_safe = m.sym.intern("sink_view_mon_safe");
    let s_sink_model_mon = m.sym.intern("sink_model_mon");
    let s_sink_model_mon_safe = m.sym.intern("sink_model_mon_safe");

    // 1. `@ObservedV2 class ProfileModel` with `@Trace secret`, `@Trace safe`,
    //    and `@Monitor("secret") onSecretChange() { sink_model_mon(this.secret); sink_model_mon_safe(this.safe); }`
    let (f_m_ctor, b_mc) = add_fn_in(&mut m, cid, "ProfileModel", FunctionKind::Constructor, 3);
    let p_mc_this = m.functions[f_m_ctor.index()].params[2];
    let v_init_empty = load_str(&mut m, b_mc, "");
    store_prop(&mut m, b_mc, p_mc_this, s_secret, v_init_empty);
    store_prop(&mut m, b_mc, p_mc_this, s_safe, v_init_empty);
    let _ = push_op(
        &mut m,
        b_mc,
        Op::Return {
            value: Some(p_mc_this),
        },
        false,
    );

    let (f_m_mon, b_mmon) = add_fn_in(&mut m, cid, "onSecretChange", FunctionKind::Function, 4);
    let p_mmon_this = m.functions[f_m_mon.index()].params[2];
    let r_msec = load_prop(&mut m, b_mmon, p_mmon_this, s_secret);
    let r_msafe = load_prop(&mut m, b_mmon, p_mmon_this, s_safe);
    call_sink(&mut m, b_mmon, s_sink_model_mon, r_msec);
    call_sink(&mut m, b_mmon, s_sink_model_mon_safe, r_msafe);
    ret_none(&mut m, b_mmon);

    // 2. `@ComponentV2 class ChildV2 extends ViewV2` with `@Consumer("tok") consTok`,
    //    `@Consumer("usr") consUser`, default-alias `@Consumer() sharedDefault`,
    //    unrelated `@Consumer("unmatched") otherCons`, and `@Param childParam` / `cleanParam`.
    let (f_c_ctor, b_cc) = add_fn_in(&mut m, cid, "ChildV2", FunctionKind::Constructor, 5);
    let p_cc_this = m.functions[f_c_ctor.index()].params[2];
    let _ = push_op(
        &mut m,
        b_cc,
        Op::Return {
            value: Some(p_cc_this),
        },
        false,
    );

    let (f_c_ren, b_cr) = add_fn_in(
        &mut m,
        cid,
        "Child_initialRender",
        FunctionKind::Function,
        3,
    );
    let p_cr_this = m.functions[f_c_ren.index()].params[2];
    let r_ctok = load_prop(&mut m, b_cr, p_cr_this, s_cons_tok);
    call_sink(&mut m, b_cr, s_sink_tok, r_ctok);

    let r_cuser = load_prop(&mut m, b_cr, p_cr_this, s_cons_user);
    let r_cuser_sec = load_prop(&mut m, b_cr, r_cuser, s_secret);
    let r_cuser_safe = load_prop(&mut m, b_cr, r_cuser, s_safe);
    call_sink(&mut m, b_cr, s_sink_user_sec, r_cuser_sec);
    call_sink(&mut m, b_cr, s_sink_user_safe, r_cuser_safe);

    let r_cdef = load_prop(&mut m, b_cr, p_cr_this, s_shared_def);
    call_sink(&mut m, b_cr, s_sink_def_alias, r_cdef);

    let r_cother = load_prop(&mut m, b_cr, p_cr_this, s_other_cons);
    call_sink(&mut m, b_cr, s_sink_other_alias, r_cother);

    let r_cparam = load_prop(&mut m, b_cr, p_cr_this, s_child_param);
    let r_clean_p = load_prop(&mut m, b_cr, p_cr_this, s_clean_param);
    call_sink(&mut m, b_cr, s_sink_param, r_cparam);
    call_sink(&mut m, b_cr, s_sink_clean_param, r_clean_p);
    ret_none(&mut m, b_cr);

    // 3. `@Entry @ComponentV2 class ParentV2 extends ViewV2`:
    //    - constructor initializes `@Provider("tok") this.provTok = TAINT_SRC()`,
    //      `@Provider("usr") this.provUser = { secret: TAINT_SRC(), safe: "ok" }`,
    //      default-alias `@Provider() this.sharedDefault = TAINT_SRC()`,
    //      `this.profile = { secret: TAINT_SRC(), safe: "ok" }`
    //    - `@Computed get derived() { return this.profile; }` (inline `DefineClass`)
    //    - `@Computed get derivedDef() { return this.profile; }` (`Object.defineProperty`)
    //    - `@Monitor("monField") onMonFieldChange() { sink_view_mon(this.monField); sink_view_mon_safe(this.monSafe); }`
    //    - `initialRender()`: mutates `this.monField = TAINT_SRC()`, reads `this.derived` & `this.derivedDef`,
    //      mounts `ChildV2` with `child.initParam("childParam", TAINT_SRC())` & `child.initParam("cleanParam", "ok")`,
    //      and constructs `const m = new ProfileModel(); m.secret = TAINT_SRC(); m.safe = "ok";`
    //      (plus decoy plain `{ secret: TAINT_SRC() }` that must NOT trigger `ProfileModel.onSecretChange` or summary misses!).
    let (f_p_ctor, b_pc) = add_fn_in(&mut m, cid, "ParentV2", FunctionKind::Constructor, 5);
    let p_pc_this = m.functions[f_p_ctor.index()].params[2];
    let v_ptok = call_source(&mut m, b_pc);
    store_prop(&mut m, b_pc, p_pc_this, s_prov_tok, v_ptok);

    let (_, v_puser) = alloc_empty_obj(&mut m, b_pc);
    let v_puser_t = call_source(&mut m, b_pc);
    let v_puser_ok = load_str(&mut m, b_pc, "ok");
    store_prop(&mut m, b_pc, v_puser, s_secret, v_puser_t);
    store_prop(&mut m, b_pc, v_puser, s_safe, v_puser_ok);
    store_prop(&mut m, b_pc, p_pc_this, s_prov_user, v_puser);

    let v_pdef = call_source(&mut m, b_pc);
    store_prop(&mut m, b_pc, p_pc_this, s_shared_def, v_pdef);

    let (_, v_prof) = alloc_empty_obj(&mut m, b_pc);
    let v_prof_t = call_source(&mut m, b_pc);
    let v_prof_ok = load_str(&mut m, b_pc, "ok");
    store_prop(&mut m, b_pc, v_prof, s_secret, v_prof_t);
    store_prop(&mut m, b_pc, v_prof, s_safe, v_prof_ok);
    store_prop(&mut m, b_pc, p_pc_this, s_profile, v_prof);

    let v_msafe_ok = load_str(&mut m, b_pc, "ok");
    store_prop(&mut m, b_pc, p_pc_this, s_mon_safe, v_msafe_ok);
    let _ = push_op(
        &mut m,
        b_pc,
        Op::Return {
            value: Some(p_pc_this),
        },
        false,
    );

    let (f_p_get_der, b_pgd) = add_fn_in(&mut m, cid, "get_derived", FunctionKind::Getter, 3);
    let p_pgd_this = m.functions[f_p_get_der.index()].params[2];
    let v_pgd_prof = load_prop(&mut m, b_pgd, p_pgd_this, s_profile);
    let _ = push_op(
        &mut m,
        b_pgd,
        Op::Return {
            value: Some(v_pgd_prof),
        },
        false,
    );

    let (f_p_get_def, b_pgdef) = add_fn_in(&mut m, cid, "get_derivedDef", FunctionKind::Getter, 3);
    let p_pgdef_this = m.functions[f_p_get_def.index()].params[2];
    let v_pgdef_prof = load_prop(&mut m, b_pgdef, p_pgdef_this, s_profile);
    let _ = push_op(
        &mut m,
        b_pgdef,
        Op::Return {
            value: Some(v_pgdef_prof),
        },
        false,
    );

    let (f_p_mon, b_pmon) = add_fn_in(&mut m, cid, "onMonFieldChange", FunctionKind::Function, 4);
    let p_pmon_this = m.functions[f_p_mon.index()].params[2];
    let r_pmon_f = load_prop(&mut m, b_pmon, p_pmon_this, s_mon_field);
    let r_pmon_s = load_prop(&mut m, b_pmon, p_pmon_this, s_mon_safe);
    call_sink(&mut m, b_pmon, s_sink_view_mon, r_pmon_f);
    call_sink(&mut m, b_pmon, s_sink_view_mon_safe, r_pmon_s);
    ret_none(&mut m, b_pmon);

    // Child creation closure inside `ParentV2.initialRender`:
    // `(elmtId, isInitial) => { const c = new ChildV2(); c.initParam("childParam", TAINT_SRC()); c.initParam("cleanParam", "ok"); ViewV2.create(c); }`
    let (f_child_cb, b_ccb) = add_fn_in(&mut m, cid, "mount_child_cb", FunctionKind::Arrow, 5);
    let v_child_cls = push_op(
        &mut m,
        b_ccb,
        Op::LoadModuleVar {
            index: 0,
            kind: ModuleVarKind::Local,
        },
        true,
    )
    .1;
    let (_, v_child_inst) = call_new(&mut m, b_ccb, v_child_cls, Vec::new());
    let k_cparam = load_str(&mut m, b_ccb, "childParam");
    let v_cparam_t = call_source(&mut m, b_ccb);
    let _ = call_method(
        &mut m,
        b_ccb,
        v_child_inst,
        s_init_param,
        vec![k_cparam, v_cparam_t],
        false,
    );
    let k_cleanp = load_str(&mut m, b_ccb, "cleanParam");
    let v_cleanp_ok = load_str(&mut m, b_ccb, "ok");
    let _ = call_method(
        &mut m,
        b_ccb,
        v_child_inst,
        s_init_param,
        vec![k_cleanp, v_cleanp_ok],
        false,
    );
    let g_view_v2_c = get_global(&mut m, b_ccb, s_view_v2);
    let _ = call_method(
        &mut m,
        b_ccb,
        g_view_v2_c,
        s_create,
        vec![v_child_inst],
        false,
    );
    ret_none(&mut m, b_ccb);

    let (f_p_ren, b_pr) = add_fn_in(
        &mut m,
        cid,
        "Parent_initialRender",
        FunctionKind::Function,
        3,
    );
    let p_pr_this = m.functions[f_p_ren.index()].params[2];
    let v_mon_t = call_source(&mut m, b_pr);
    store_prop(&mut m, b_pr, p_pr_this, s_mon_field, v_mon_t);

    let r_der = load_prop(&mut m, b_pr, p_pr_this, s_derived);
    let r_der_sec = load_prop(&mut m, b_pr, r_der, s_secret);
    let r_der_safe = load_prop(&mut m, b_pr, r_der, s_safe);
    call_sink(&mut m, b_pr, s_sink_comp_sec, r_der_sec);
    call_sink(&mut m, b_pr, s_sink_comp_safe, r_der_safe);

    let r_ddef = load_prop(&mut m, b_pr, p_pr_this, s_derived_def);
    let r_ddef_sec = load_prop(&mut m, b_pr, r_ddef, s_secret);
    call_sink(&mut m, b_pr, s_sink_defprop_sec, r_ddef_sec);

    let cb_mount_child = define_func_val(&mut m, b_pr, f_child_cb);
    let _ = call_method(
        &mut m,
        b_pr,
        p_pr_this,
        s_obs_comp2,
        vec![cb_mount_child],
        false,
    );

    // Construct `ProfileModel` (`@ObservedV2`) and mutate `@Trace secret`:
    let v_model_cls = push_op(
        &mut m,
        b_pr,
        Op::LoadModuleVar {
            index: 1,
            kind: ModuleVarKind::Local,
        },
        true,
    )
    .1;
    let (_, v_model_inst) = call_new(&mut m, b_pr, v_model_cls, Vec::new());
    let v_mod_sec_t = call_source(&mut m, b_pr);
    let v_mod_safe_ok = load_str(&mut m, b_pr, "ok");
    store_prop(&mut m, b_pr, v_model_inst, s_secret, v_mod_sec_t);
    store_prop(&mut m, b_pr, v_model_inst, s_safe, v_mod_safe_ok);

    // Plain object decoy `{ secret: TAINT_SRC() }` must NOT cause summary misses or trigger `ProfileModel.onSecretChange`.
    let (_, v_plain_decoy) = alloc_empty_obj(&mut m, b_pr);
    let v_decoy_t = call_source(&mut m, b_pr);
    store_prop(&mut m, b_pr, v_plain_decoy, s_secret, v_decoy_t);
    ret_none(&mut m, b_pr);

    // `func_main_0`: register all classes and ArkUI V2 decorators
    let (_, b_main) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    let v_undef = load_undef(&mut m, b_main);

    // `ProfileModel` + `Trace` + `Monitor("secret")` + `__decorate([ObservedV2], ProfileModel)`
    let (model_cls_site, model_cls_raw) = define_class_with_members(
        &mut m,
        b_main,
        f_m_ctor,
        None,
        &[("onSecretChange", f_m_mon, LitMethodKind::Method)],
    );
    let model_proto = load_prop(&mut m, b_main, model_cls_raw, s_prototype);
    let fn_trace = get_global(&mut m, b_main, s_trace);
    let k_sec_str = load_str(&mut m, b_main, "secret");
    let k_safe_str = load_str(&mut m, b_main, "safe");
    let _ = call_direct(
        &mut m,
        b_main,
        fn_trace,
        vec![model_proto, k_sec_str],
        false,
    );
    let _ = call_direct(
        &mut m,
        b_main,
        fn_trace,
        vec![model_proto, k_safe_str],
        false,
    );
    let fn_monitor = get_global(&mut m, b_main, s_monitor);
    let (_, mon_sec_fac) = call_direct(&mut m, b_main, fn_monitor, vec![k_sec_str], true);
    let k_on_sec_chg = load_str(&mut m, b_main, "onSecretChange");
    let _ = call_direct(
        &mut m,
        b_main,
        mon_sec_fac,
        vec![model_proto, k_on_sec_chg, v_undef],
        false,
    );
    let fn_decorate = get_global(&mut m, b_main, s_decorate);
    let fn_obs_v2 = get_global(&mut m, b_main, s_obs_v2);
    let (_, dec_arr_m) = alloc_empty_arr(&mut m, b_main);
    store_arr_elem(&mut m, b_main, dec_arr_m, 0, fn_obs_v2);
    let (_, model_cls_dec) = call_direct(
        &mut m,
        b_main,
        fn_decorate,
        vec![dec_arr_m, model_cls_raw],
        true,
    );
    let _ = push_op(
        &mut m,
        b_main,
        Op::StoreModuleVar {
            index: 1,
            value: model_cls_dec,
        },
        false,
    );

    // `ChildV2` + `@Consumer` + `@Param` + `@ReusableV2` + `@ComponentV2`
    let g_view_v2 = get_global(&mut m, b_main, s_view_v2);
    let (child_cls_site, child_cls_raw) = define_class_with_members(
        &mut m,
        b_main,
        f_c_ctor,
        Some(g_view_v2),
        &[("initialRender", f_c_ren, LitMethodKind::Method)],
    );
    let child_proto = load_prop(&mut m, b_main, child_cls_raw, s_prototype);
    let fn_consumer = get_global(&mut m, b_main, s_consumer);
    let k_tok_alias = load_str(&mut m, b_main, "tok");
    let (_, cons_tok_fac) = call_direct(&mut m, b_main, fn_consumer, vec![k_tok_alias], true);
    let k_cons_tok_prop = load_str(&mut m, b_main, "consTok");
    let _ = call_direct(
        &mut m,
        b_main,
        cons_tok_fac,
        vec![child_proto, k_cons_tok_prop],
        false,
    );

    // Also test `__decorate([Consumer("usr")], child_proto, "consUser", undefined)`
    let k_usr_alias = load_str(&mut m, b_main, "usr");
    let (_, cons_usr_fac) = call_direct(&mut m, b_main, fn_consumer, vec![k_usr_alias], true);
    let (_, dec_arr_cu) = alloc_empty_arr(&mut m, b_main);
    store_arr_elem(&mut m, b_main, dec_arr_cu, 0, cons_usr_fac);
    let k_cons_user_prop = load_str(&mut m, b_main, "consUser");
    let _ = call_direct(
        &mut m,
        b_main,
        fn_decorate,
        vec![dec_arr_cu, child_proto, k_cons_user_prop, v_undef],
        false,
    );

    // Default-alias `Consumer()(child_proto, "sharedDefault")`
    let (_, cons_def_fac) = call_direct(&mut m, b_main, fn_consumer, Vec::new(), true);
    let k_shared_def_prop = load_str(&mut m, b_main, "sharedDefault");
    let _ = call_direct(
        &mut m,
        b_main,
        cons_def_fac,
        vec![child_proto, k_shared_def_prop],
        false,
    );

    // Unmatched `Consumer("unmatched")(child_proto, "otherCons")`
    let k_unmatched = load_str(&mut m, b_main, "unmatched");
    let (_, cons_other_fac) = call_direct(&mut m, b_main, fn_consumer, vec![k_unmatched], true);
    let k_other_cons_prop = load_str(&mut m, b_main, "otherCons");
    let _ = call_direct(
        &mut m,
        b_main,
        cons_other_fac,
        vec![child_proto, k_other_cons_prop],
        false,
    );

    let fn_param_dec = get_global(&mut m, b_main, s_param);
    let k_cparam_prop = load_str(&mut m, b_main, "childParam");
    let _ = call_direct(
        &mut m,
        b_main,
        fn_param_dec,
        vec![child_proto, k_cparam_prop],
        false,
    );
    let fn_reusable_v2 = get_global(&mut m, b_main, s_reusable_v2);
    let (_, child_cls_r) = call_direct(&mut m, b_main, fn_reusable_v2, vec![child_cls_raw], true);
    let fn_comp_v2 = get_global(&mut m, b_main, s_comp_v2);
    let (_, child_cls_dec) = call_direct(&mut m, b_main, fn_comp_v2, vec![child_cls_r], true);
    let _ = push_op(
        &mut m,
        b_main,
        Op::StoreModuleVar {
            index: 0,
            value: child_cls_dec,
        },
        false,
    );

    // `ParentV2` + `@Provider` + `@Computed` (`DefineClass` AND `Object.defineProperty`) + `@Monitor` + `@Entry`
    let (parent_cls_site, parent_cls_raw) = define_class_with_members(
        &mut m,
        b_main,
        f_p_ctor,
        Some(g_view_v2),
        &[
            ("derived", f_p_get_der, LitMethodKind::Getter),
            ("onMonFieldChange", f_p_mon, LitMethodKind::Method),
            ("initialRender", f_p_ren, LitMethodKind::Method),
        ],
    );
    let parent_proto = load_prop(&mut m, b_main, parent_cls_raw, s_prototype);
    // Attach `derivedDef` via `Object.defineProperty(ParentV2.prototype, "derivedDef", { get: get_derivedDef })`
    let g_obj = get_global(&mut m, b_main, s_object);
    let (_, desc_obj) = alloc_empty_obj(&mut m, b_main);
    let fn_get_def_v = define_func_val(&mut m, b_main, f_p_get_def);
    store_prop(&mut m, b_main, desc_obj, s_get, fn_get_def_v);
    let k_der_def_prop = load_str(&mut m, b_main, "derivedDef");
    let _ = call_method(
        &mut m,
        b_main,
        g_obj,
        s_define_prop,
        vec![parent_proto, k_der_def_prop, desc_obj],
        true,
    );

    let fn_computed = get_global(&mut m, b_main, s_computed);
    let k_der_prop = load_str(&mut m, b_main, "derived");
    let _ = call_direct(
        &mut m,
        b_main,
        fn_computed,
        vec![parent_proto, k_der_prop, v_undef],
        false,
    );
    let _ = call_direct(
        &mut m,
        b_main,
        fn_computed,
        vec![parent_proto, k_der_def_prop, desc_obj],
        false,
    );

    let fn_provider = get_global(&mut m, b_main, s_provider);
    let (_, prov_tok_fac) = call_direct(&mut m, b_main, fn_provider, vec![k_tok_alias], true);
    let k_prov_tok_prop = load_str(&mut m, b_main, "provTok");
    let _ = call_direct(
        &mut m,
        b_main,
        prov_tok_fac,
        vec![parent_proto, k_prov_tok_prop],
        false,
    );
    let (_, prov_usr_fac) = call_direct(&mut m, b_main, fn_provider, vec![k_usr_alias], true);
    let k_prov_user_prop = load_str(&mut m, b_main, "provUser");
    let _ = call_direct(
        &mut m,
        b_main,
        prov_usr_fac,
        vec![parent_proto, k_prov_user_prop],
        false,
    );
    // Direct non-factory `Provider(parent_proto, "sharedDefault")` default-alias form
    let _ = call_direct(
        &mut m,
        b_main,
        fn_provider,
        vec![parent_proto, k_shared_def_prop],
        false,
    );

    let k_mon_field_str = load_str(&mut m, b_main, "monField");
    let (_, p_mon_fac) = call_direct(&mut m, b_main, fn_monitor, vec![k_mon_field_str], true);
    let k_on_mon_chg = load_str(&mut m, b_main, "onMonFieldChange");
    let _ = call_direct(
        &mut m,
        b_main,
        p_mon_fac,
        vec![parent_proto, k_on_mon_chg, v_undef],
        false,
    );

    let fn_entry = get_global(&mut m, b_main, s_entry);
    let (_, entry_opts) = alloc_empty_obj(&mut m, b_main);
    let (_, entry_dec) = call_direct(&mut m, b_main, fn_entry, vec![entry_opts], true);
    let (_, parent_cls_c) = call_direct(&mut m, b_main, fn_comp_v2, vec![parent_cls_raw], true);
    let _ = call_direct(&mut m, b_main, entry_dec, vec![parent_cls_c], true);
    ret_none(&mut m, b_main);

    let s_e_child = m.sym.intern("ChildV2");
    let s_e_model = m.sym.intern("ProfileModel");
    if let Some(rec) = m.module_record_mut(erek_ir::ModuleRecordId::new(0))
        && let ModuleRecordKind::Esm(esm) = &mut rec.kind
    {
        esm.exports.push(ExportDecl::Local {
            local_name: s_e_child,
            export_name: s_e_child,
        });
        esm.exports.push(ExportDecl::Local {
            local_name: s_e_model,
            export_name: s_e_model,
        });
    }

    // Verify `ReactiveModelIndex` decorator sealing invariants first.
    let links = ModuleLinkTable::build_with_policy(&m, None, OHOS_SPECIFIER_POLICY);
    let reactive = build_ohos_reactive_index(&m, &links);
    assert!(
        reactive.observed_classes.contains(&model_cls_site),
        "ObservedV2 via __decorate must populate observed_classes"
    );
    assert!(
        !reactive.escaped_view_classes.contains(&parent_cls_site)
            && !reactive.escaped_view_classes.contains(&child_cls_site),
        "ComponentV2 / ReusableV2 / Entry / Computed / Monitor / Provider / Consumer decorators must not escape view classes"
    );

    let mut cfg = ohos_default_taint_cfg();
    cfg.lifecycle_harness = true;
    cfg.sources = vec![SourceSpec::CallReturn {
        name: "TAINT_SRC".into(),
    }];
    for sink_name in [
        "sink_tok",
        "sink_user_sec",
        "sink_user_safe",
        "sink_def_alias",
        "sink_other_alias",
        "sink_param",
        "sink_clean_param",
        "sink_comp_sec",
        "sink_comp_safe",
        "sink_defprop_sec",
        "sink_view_mon",
        "sink_view_mon_safe",
        "sink_model_mon",
        "sink_model_mon_safe",
    ] {
        cfg.sinks.push(SinkSpec::Call {
            name: sink_name.into(),
        });
    }
    let rep = run_taint(&m, &cfg);
    let sinks = hit_sinks(&rep);

    assert!(
        sinks.contains("sink_tok"),
        "expected @Provider(\"tok\") -> @Consumer(\"tok\") primitive hit: {sinks:?}"
    );
    assert!(
        sinks.contains("sink_user_sec"),
        "expected @Provider(\"usr\") -> @Consumer(\"usr\") field-sensitive object hit: {sinks:?}"
    );
    assert!(
        sinks.contains("sink_def_alias"),
        "expected default-alias @Provider -> @Consumer hit: {sinks:?}"
    );
    assert!(
        sinks.contains("sink_param"),
        "expected @Param initParam hit: {sinks:?}"
    );
    assert!(
        sinks.contains("sink_comp_sec"),
        "expected inline @Computed getter field-sensitive hit: {sinks:?}"
    );
    assert!(
        sinks.contains("sink_defprop_sec"),
        "expected Object.defineProperty @Computed getter field-sensitive hit: {sinks:?}"
    );
    assert!(
        sinks.contains("sink_view_mon"),
        "expected ViewV2 @Monitor method steady-state hit: {sinks:?}"
    );
    assert!(
        sinks.contains("sink_model_mon"),
        "expected @ObservedV2 + @Trace + @Monitor model mutation hit: {sinks:?}"
    );

    assert!(
        !sinks.contains("sink_user_safe"),
        "@Provider/@Consumer clean sibling field must stay untainted: {sinks:?}"
    );
    assert!(
        !sinks.contains("sink_other_alias"),
        "unmatched @Consumer alias must stay untainted: {sinks:?}"
    );
    assert!(
        !sinks.contains("sink_clean_param"),
        "clean @Param must stay untainted: {sinks:?}"
    );
    assert!(
        !sinks.contains("sink_comp_safe"),
        "@Computed clean sibling field must stay untainted: {sinks:?}"
    );
    assert!(
        !sinks.contains("sink_view_mon_safe"),
        "ViewV2 @Monitor clean sibling field must stay untainted: {sinks:?}"
    );
    assert!(
        !sinks.contains("sink_model_mon_safe"),
        "@ObservedV2 @Monitor clean sibling field must stay untainted: {sinks:?}"
    );
    // Out of 4 `.secret = ...` stores in `ParentV2` (`provUser`, `profile`, `ProfileModel`,
    // and `v_plain_decoy`), only the 1 resolved `BodyStep` on `ProfileModel` enters
    // `onSecretChange`; the 3 non-model synthetic monitor probes remain silent `bookkeeping_noop_calls`.
    assert_eq!(
        rep.summary_misses
            .get("onSecretChange")
            .copied()
            .unwrap_or(0),
        1,
        "expected only the 1 resolved ProfileModel monitor call to classify onSecretChange, got: {:?}",
        rep.summary_misses
    );
}

#[test]
fn persistence_v2_global_connect_prop_callbacks_materialize_and_spawn_without_positional_callback()
{
    let model = ohos_platform_model();
    let sum = model
        .lookup_framework_summary("PersistenceV2.globalConnect", 1)
        .expect("PersistenceV2.globalConnect summary must exist");
    let cb = sum
        .callback
        .as_ref()
        .expect("PersistenceV2.globalConnect must materialize CallbackGap for prop_callbacks");
    assert!(cb.spawn_always);
    assert!(
        cb.prop_callbacks
            .iter()
            .any(|(idx, prop)| *idx == 0 && prop.as_ref() == "defaultCreator"),
        "expected (0, \"defaultCreator\") in prop_callbacks, got {:?}",
        cb.prop_callbacks
    );
    assert!(
        cb.prop_callbacks
            .iter()
            .any(|(idx, prop)| *idx == 0 && prop.as_ref() == "defaultSubCreator"),
        "expected (0, \"defaultSubCreator\") in prop_callbacks, got {:?}",
        cb.prop_callbacks
    );

    // End-to-end check: `PersistenceV2.globalConnect({ defaultSubCreator: () => sink_sub(captured) })`
    // has no `type` property (so store lowering is idle) and no positional callback — only
    // `sdk_catalog.rs`'s `prop_callbacks` gap edge spawns `defaultSubCreator`.
    let (mut m, cid) = new_single_record_module();
    let s_pers_v2 = m.sym.intern("PersistenceV2");
    let s_global_connect = m.sym.intern("globalConnect");
    let s_sub_creator = m.sym.intern("defaultSubCreator");
    let s_sink_sub = m.sym.intern("sink_sub");

    let (f_sub_cb, b_acb) = add_fn_in(&mut m, cid, "sub_creator_cb", FunctionKind::Arrow, 3);
    let v_cap = push_op(
        &mut m,
        b_acb,
        Op::GetLexVar {
            env: EnvBase::Current,
            level: 0,
            slot: 0,
            kind: LexEnvKind::Plain,
        },
        true,
    )
    .1;
    call_sink(&mut m, b_acb, s_sink_sub, v_cap);
    ret_none(&mut m, b_acb);

    let (_, b0) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    let _ = push_op(
        &mut m,
        b0,
        Op::NewLexEnv {
            parent: EnvBase::Current,
            num_vars: 1,
            kind: LexEnvKind::Plain,
        },
        true,
    );
    let v_src = call_source(&mut m, b0);
    let _ = push_op(
        &mut m,
        b0,
        Op::PutLexVar {
            env: EnvBase::Current,
            level: 0,
            slot: 0,
            value: v_src,
            kind: LexEnvKind::Plain,
        },
        false,
    );
    let (_, cfg_obj) = alloc_empty_obj(&mut m, b0);
    let cb_sub = define_func_val(&mut m, b0, f_sub_cb);
    store_prop(&mut m, b0, cfg_obj, s_sub_creator, cb_sub);
    let v_pers = get_global(&mut m, b0, s_pers_v2);
    let _ = call_method(&mut m, b0, v_pers, s_global_connect, vec![cfg_obj], true);
    ret_none(&mut m, b0);

    let mut cfg = ohos_default_taint_cfg();
    cfg.sources = vec![SourceSpec::CallReturn {
        name: "TAINT_SRC".into(),
    }];
    cfg.sinks = vec![SinkSpec::Call {
        name: "sink_sub".into(),
    }];
    let rep = run_taint(&m, &cfg);
    let sinks = hit_sinks(&rep);
    assert!(
        sinks.contains("sink_sub"),
        "expected PersistenceV2.globalConnect prop_callbacks gap edge to spawn defaultSubCreator: {sinks:?}"
    );
}

#[test]
fn observed_v2_monitor_nested_path_ctor_peer_store_and_unrelated_class_isolation() {
    let (mut m, cid) = new_single_record_module();

    let s_obs_v2 = m.sym.intern("ObservedV2");
    let s_monitor = m.sym.intern("Monitor");
    let s_proto = m.sym.intern("prototype");
    let s_user = m.sym.intern("user");
    let s_name = m.sym.intern("name");
    let s_clean = m.sym.intern("clean");
    let s_x = m.sym.intern("x");
    let s_self_prop = m.sym.intern("selfProp");
    let s_secret = m.sym.intern("secret");
    let s_item = m.sym.intern("item");
    let s_object = m.sym.intern("Object");
    let s_define_prop = m.sym.intern("defineProperty");
    let s_value = m.sym.intern("value");
    let s_dp_prop = m.sym.intern("dpProp");
    let s_dp_clean = m.sym.intern("dpClean");

    let s_sink_nested_mon = m.sym.intern("sink_nested_mon");
    let s_sink_nested_clean = m.sym.intern("sink_nested_clean");
    let s_sink_peer_ctor = m.sym.intern("sink_peer_ctor");
    let s_sink_self_ctor_dup = m.sym.intern("sink_self_ctor_dup");
    let s_sink_wrong_other = m.sym.intern("sink_wrong_other");
    let s_sink_secret_model = m.sym.intern("sink_secret_model");
    let s_sink_defprop_mon = m.sym.intern("sink_defprop_mon");
    let s_sink_defprop_clean = m.sym.intern("sink_defprop_clean");
    let s_sink_wrong_defprop_other = m.sym.intern("sink_wrong_defprop_other");

    // 1. `@ObservedV2 class UserVm`:
    //    `constructor() { this.user = { name: "ok", clean: "ok" }; }`
    //    `@Monitor("user.name") onUserName(m) { sink_nested_mon(this.user.name); sink_nested_clean(this.user.clean); }`
    let (f_user_ctor, b_uc) = add_fn_in(&mut m, cid, "UserVm", FunctionKind::Constructor, 3);
    {
        let p_this = m.functions[f_user_ctor.index()].params[2];
        let (_, u_obj) = alloc_empty_obj(&mut m, b_uc);
        let ok = load_str(&mut m, b_uc, "ok");
        store_prop(&mut m, b_uc, u_obj, s_name, ok);
        store_prop(&mut m, b_uc, u_obj, s_clean, ok);
        store_prop(&mut m, b_uc, p_this, s_user, u_obj);
        let _ = push_op(
            &mut m,
            b_uc,
            Op::Return {
                value: Some(p_this),
            },
            false,
        );
    }
    let (f_on_user_name, b_oun) = add_fn_in(&mut m, cid, "onUserName", FunctionKind::Function, 4);
    {
        let p_this = m.functions[f_on_user_name.index()].params[2];
        let v_u = load_prop(&mut m, b_oun, p_this, s_user);
        let v_n = load_prop(&mut m, b_oun, v_u, s_name);
        let v_c = load_prop(&mut m, b_oun, v_u, s_clean);
        call_sink(&mut m, b_oun, s_sink_nested_mon, v_n);
        call_sink(&mut m, b_oun, s_sink_nested_clean, v_c);
        ret_none(&mut m, b_oun);
    }

    // 2. `@ObservedV2 class PeerVm`:
    //    `@Monitor("x") onPeerX(m) { sink_peer_ctor(this.x); }`
    let (f_peer_ctor, b_pc) = add_fn_in(&mut m, cid, "PeerVm", FunctionKind::Constructor, 3);
    {
        let p_this = m.functions[f_peer_ctor.index()].params[2];
        let _ = push_op(
            &mut m,
            b_pc,
            Op::Return {
                value: Some(p_this),
            },
            false,
        );
    }
    let (f_on_peer_x, b_opx) = add_fn_in(&mut m, cid, "onPeerX", FunctionKind::Function, 4);
    {
        let p_this = m.functions[f_on_peer_x.index()].params[2];
        let v_x = load_prop(&mut m, b_opx, p_this, s_x);
        call_sink(&mut m, b_opx, s_sink_peer_ctor, v_x);
        ret_none(&mut m, b_opx);
    }

    // 3. `@ObservedV2 class MutatorVm`:
    //    `constructor(peer) { this.selfProp = "clean"; peer.x = TAINT_SRC(); return this; }`
    let (f_mut_ctor, b_mc) = add_fn_in(&mut m, cid, "MutatorVm", FunctionKind::Constructor, 4);
    {
        let p_this = m.functions[f_mut_ctor.index()].params[2];
        let p_peer = m.functions[f_mut_ctor.index()].params[3];
        let v_clean = load_str(&mut m, b_mc, "clean");
        store_prop(&mut m, b_mc, p_this, s_self_prop, v_clean);
        let v_taint = call_source(&mut m, b_mc);
        store_prop(&mut m, b_mc, p_peer, s_x, v_taint);
        let _ = push_op(
            &mut m,
            b_mc,
            Op::Return {
                value: Some(p_this),
            },
            false,
        );
    }
    let (f_on_self_prop, b_osp) = add_fn_in(&mut m, cid, "onSelfProp", FunctionKind::Function, 4);
    {
        let p_this = m.functions[f_on_self_prop.index()].params[2];
        let v_sp = load_prop(&mut m, b_osp, p_this, s_self_prop);
        call_sink(&mut m, b_osp, s_sink_self_ctor_dup, v_sp);
        ret_none(&mut m, b_osp);
    }

    // 4. Unrelated non-`@ObservedV2` classes vs `@ObservedV2 class SecretModel`:
    let (f_other_ctor, b_oc) =
        add_fn_in(&mut m, cid, "OtherWithMethod", FunctionKind::Constructor, 3);
    {
        let p_this = m.functions[f_other_ctor.index()].params[2];
        let _ = push_op(
            &mut m,
            b_oc,
            Op::Return {
                value: Some(p_this),
            },
            false,
        );
    }
    let (f_other_on_sec, b_oos) =
        add_fn_in(&mut m, cid, "onSecretChange", FunctionKind::Function, 4);
    {
        let p_this = m.functions[f_other_on_sec.index()].params[2];
        let v_sec = load_prop(&mut m, b_oos, p_this, s_secret);
        call_sink(&mut m, b_oos, s_sink_wrong_other, v_sec);
        ret_none(&mut m, b_oos);
    }

    let (f_plain_ctor, b_plc) = add_fn_in(
        &mut m,
        cid,
        "PlainOtherNoMethod",
        FunctionKind::Constructor,
        3,
    );
    {
        let p_this = m.functions[f_plain_ctor.index()].params[2];
        let _ = push_op(
            &mut m,
            b_plc,
            Op::Return {
                value: Some(p_this),
            },
            false,
        );
    }

    let (f_sec_ctor, b_sc) = add_fn_in(&mut m, cid, "SecretModel", FunctionKind::Constructor, 3);
    {
        let p_this = m.functions[f_sec_ctor.index()].params[2];
        let _ = push_op(
            &mut m,
            b_sc,
            Op::Return {
                value: Some(p_this),
            },
            false,
        );
    }
    let (f_sec_mon, b_sm) = add_fn_in(&mut m, cid, "onSecretChange", FunctionKind::Function, 4);
    {
        let p_this = m.functions[f_sec_mon.index()].params[2];
        let v_sec = load_prop(&mut m, b_sm, p_this, s_secret);
        call_sink(&mut m, b_sm, s_sink_secret_model, v_sec);
        ret_none(&mut m, b_sm);
    }

    // Non-`this` `Param` helper `function mutateSecretViaParam(target) { target.secret = TAINT_SRC(); }`
    // where `receiver_is_unrelated_to_class` cannot rule out `SecretModel` locally, proving
    // synthetic prototype dispatch (`__erek_v2_mon$...`) + Rung-2 PTA neither invokes
    // `OtherWithMethod.onSecretChange` (same user method name!) nor `SecretModel.onSecretChange`.
    let (f_mut_param, b_mp) = add_fn_in(
        &mut m,
        cid,
        "mutateSecretViaParam",
        FunctionKind::Function,
        4,
    );
    {
        let p_target = m.functions[f_mut_param.index()].params[3];
        let v_t = call_source(&mut m, b_mp);
        store_prop(&mut m, b_mp, p_target, s_secret, v_t);
        ret_none(&mut m, b_mp);
    }

    // 5. `@ObservedV2 class DefPropVm` whose `@Monitor("dpProp") onDefPropMon` method is
    //    installed via `Object.defineProperty(DefPropVm.prototype, "onDefPropMon", { value: fn })`,
    //    paired with unrelated `OtherWithDefPropMethod` defining same-named `onDefPropMon`:
    let (f_dp_ctor, b_dpc) = add_fn_in(&mut m, cid, "DefPropVm", FunctionKind::Constructor, 3);
    {
        let p_this = m.functions[f_dp_ctor.index()].params[2];
        let v_ok = load_str(&mut m, b_dpc, "clean_ok");
        store_prop(&mut m, b_dpc, p_this, s_dp_clean, v_ok);
        let _ = push_op(
            &mut m,
            b_dpc,
            Op::Return {
                value: Some(p_this),
            },
            false,
        );
    }
    let (f_dp_mon, b_dpm) = add_fn_in(&mut m, cid, "onDefPropMon", FunctionKind::Function, 4);
    {
        let p_this = m.functions[f_dp_mon.index()].params[2];
        let v_p = load_prop(&mut m, b_dpm, p_this, s_dp_prop);
        let v_c = load_prop(&mut m, b_dpm, p_this, s_dp_clean);
        call_sink(&mut m, b_dpm, s_sink_defprop_mon, v_p);
        call_sink(&mut m, b_dpm, s_sink_defprop_clean, v_c);
        ret_none(&mut m, b_dpm);
    }
    let (f_odp_ctor, b_odpc) = add_fn_in(
        &mut m,
        cid,
        "OtherWithDefPropMethod",
        FunctionKind::Constructor,
        3,
    );
    {
        let p_this = m.functions[f_odp_ctor.index()].params[2];
        let _ = push_op(
            &mut m,
            b_odpc,
            Op::Return {
                value: Some(p_this),
            },
            false,
        );
    }
    let (f_odp_mon, b_odpm) = add_fn_in(&mut m, cid, "onDefPropMon", FunctionKind::Function, 4);
    {
        let p_this = m.functions[f_odp_mon.index()].params[2];
        let v_p = load_prop(&mut m, b_odpm, p_this, s_dp_prop);
        call_sink(&mut m, b_odpm, s_sink_wrong_defprop_other, v_p);
        ret_none(&mut m, b_odpm);
    }
    let (f_mut_dp_other, b_mdo) =
        add_fn_in(&mut m, cid, "mutateDpOtherParam", FunctionKind::Function, 4);
    {
        let p_target = m.functions[f_mut_dp_other.index()].params[3];
        let v_t = call_source(&mut m, b_mdo);
        store_prop(&mut m, b_mdo, p_target, s_dp_prop, v_t);
        ret_none(&mut m, b_mdo);
    }
    let (f_mut_dp_real, b_mdr) =
        add_fn_in(&mut m, cid, "mutateDpRealParam", FunctionKind::Function, 4);
    {
        let p_target = m.functions[f_mut_dp_real.index()].params[3];
        let v_t = call_source(&mut m, b_mdr);
        store_prop(&mut m, b_mdr, p_target, s_dp_prop, v_t);
        ret_none(&mut m, b_mdr);
    }

    // `func_main_0`
    let (_, b_main) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    let fn_obs_v2 = get_global(&mut m, b_main, s_obs_v2);
    let fn_mon = get_global(&mut m, b_main, s_monitor);
    let v_undef = load_undef(&mut m, b_main);

    let (_, user_cls) = define_class_with_members(
        &mut m,
        b_main,
        f_user_ctor,
        None,
        &[("onUserName", f_on_user_name, LitMethodKind::Method)],
    );
    let user_proto = load_prop(&mut m, b_main, user_cls, s_proto);
    let k_user_name_path = load_str(&mut m, b_main, "user.name");
    let (_, mon_user_name) = call_direct(&mut m, b_main, fn_mon, vec![k_user_name_path], true);
    let k_on_user_name = load_str(&mut m, b_main, "onUserName");
    let _ = call_direct(
        &mut m,
        b_main,
        mon_user_name,
        vec![user_proto, k_on_user_name, v_undef],
        false,
    );
    let (_, user_cls_d) = call_direct(&mut m, b_main, fn_obs_v2, vec![user_cls], true);

    let (_, peer_cls) = define_class_with_members(
        &mut m,
        b_main,
        f_peer_ctor,
        None,
        &[("onPeerX", f_on_peer_x, LitMethodKind::Method)],
    );
    let peer_proto = load_prop(&mut m, b_main, peer_cls, s_proto);
    let k_x_path = load_str(&mut m, b_main, "x");
    let (_, mon_peer_x) = call_direct(&mut m, b_main, fn_mon, vec![k_x_path], true);
    let k_on_peer_x = load_str(&mut m, b_main, "onPeerX");
    let _ = call_direct(
        &mut m,
        b_main,
        mon_peer_x,
        vec![peer_proto, k_on_peer_x, v_undef],
        false,
    );
    let (_, peer_cls_d) = call_direct(&mut m, b_main, fn_obs_v2, vec![peer_cls], true);

    let (_, mut_cls) = define_class_with_members(
        &mut m,
        b_main,
        f_mut_ctor,
        None,
        &[("onSelfProp", f_on_self_prop, LitMethodKind::Method)],
    );
    let mut_proto = load_prop(&mut m, b_main, mut_cls, s_proto);
    let k_sp_path = load_str(&mut m, b_main, "selfProp");
    let (_, mon_sp) = call_direct(&mut m, b_main, fn_mon, vec![k_sp_path], true);
    let k_on_sp = load_str(&mut m, b_main, "onSelfProp");
    let _ = call_direct(
        &mut m,
        b_main,
        mon_sp,
        vec![mut_proto, k_on_sp, v_undef],
        false,
    );
    let (_, mut_cls_d) = call_direct(&mut m, b_main, fn_obs_v2, vec![mut_cls], true);

    let (_, other_cls) = define_class_with_members(
        &mut m,
        b_main,
        f_other_ctor,
        None,
        &[("onSecretChange", f_other_on_sec, LitMethodKind::Method)],
    );
    let (_, plain_cls) = define_class_with_members(&mut m, b_main, f_plain_ctor, None, &[]);
    let (_, sec_cls) = define_class_with_members(
        &mut m,
        b_main,
        f_sec_ctor,
        None,
        &[("onSecretChange", f_sec_mon, LitMethodKind::Method)],
    );
    let sec_proto = load_prop(&mut m, b_main, sec_cls, s_proto);
    let k_sec_path = load_str(&mut m, b_main, "secret");
    let (_, mon_sec) = call_direct(&mut m, b_main, fn_mon, vec![k_sec_path], true);
    let k_on_sec = load_str(&mut m, b_main, "onSecretChange");
    let _ = call_direct(
        &mut m,
        b_main,
        mon_sec,
        vec![sec_proto, k_on_sec, v_undef],
        false,
    );
    let (_, sec_cls_d) = call_direct(&mut m, b_main, fn_obs_v2, vec![sec_cls], true);

    let (_, dp_cls) = define_class_with_members(&mut m, b_main, f_dp_ctor, None, &[]);
    let dp_proto = load_prop(&mut m, b_main, dp_cls, s_proto);
    let g_obj = get_global(&mut m, b_main, s_object);
    let (_, dp_desc) = alloc_empty_obj(&mut m, b_main);
    let fn_dp_mon_v = define_func_val(&mut m, b_main, f_dp_mon);
    store_prop(&mut m, b_main, dp_desc, s_value, fn_dp_mon_v);
    let k_on_dp_mon = load_str(&mut m, b_main, "onDefPropMon");
    let _ = call_method(
        &mut m,
        b_main,
        g_obj,
        s_define_prop,
        vec![dp_proto, k_on_dp_mon, dp_desc],
        true,
    );
    let k_dp_path = load_str(&mut m, b_main, "dpProp");
    let (_, mon_dp) = call_direct(&mut m, b_main, fn_mon, vec![k_dp_path], true);
    let _ = call_direct(
        &mut m,
        b_main,
        mon_dp,
        vec![dp_proto, k_on_dp_mon, dp_desc],
        false,
    );
    let (_, dp_cls_d) = call_direct(&mut m, b_main, fn_obs_v2, vec![dp_cls], true);
    let (_, odp_cls) = define_class_with_members(
        &mut m,
        b_main,
        f_odp_ctor,
        None,
        &[("onDefPropMon", f_odp_mon, LitMethodKind::Method)],
    );

    // Exercise 1: nested path `const u = vm.user; u.name = TAINT_SRC();`
    let (_, vm_inst) = call_new(&mut m, b_main, user_cls_d, Vec::new());
    let v_nested_u = load_prop(&mut m, b_main, vm_inst, s_user);
    let v_taint_name = call_source(&mut m, b_main);
    store_prop(&mut m, b_main, v_nested_u, s_name, v_taint_name);

    // Exercise 2: `@ObservedV2` constructor peer mutation `new MutatorVm(peerInst)`
    let (_, peer_inst) = call_new(&mut m, b_main, peer_cls_d, Vec::new());
    let _ = call_new(&mut m, b_main, mut_cls_d, vec![peer_inst]);

    // Exercise 3: unrelated class mutations (direct, non-`this` `Param` helper, AND `LoadProp`
    // receiver — including `OtherWithMethod` defining the exact same `onSecretChange` method
    // name as `SecretModel`'s `@Monitor`) must NOT fire `OtherWithMethod.onSecretChange`
    // or `SecretModel.onSecretChange` or unknown-callee `LoadProp` calls.
    let (_, other_inst) = call_new(&mut m, b_main, other_cls, Vec::new());
    let v_taint_other = call_source(&mut m, b_main);
    store_prop(&mut m, b_main, other_inst, s_secret, v_taint_other);

    let (_, plain_inst) = call_new(&mut m, b_main, plain_cls, Vec::new());
    let v_taint_plain = call_source(&mut m, b_main);
    store_prop(&mut m, b_main, plain_inst, s_secret, v_taint_plain);

    let fn_mut_param = define_func_val(&mut m, b_main, f_mut_param);
    let _ = call_direct(&mut m, b_main, fn_mut_param, vec![other_inst], false);
    let _ = call_direct(&mut m, b_main, fn_mut_param, vec![plain_inst], false);

    let (_, holder_obj) = alloc_empty_obj(&mut m, b_main);
    store_prop(&mut m, b_main, holder_obj, s_item, other_inst);
    let loaded_other = load_prop(&mut m, b_main, holder_obj, s_item);
    let v_taint_loaded_other = call_source(&mut m, b_main);
    store_prop(&mut m, b_main, loaded_other, s_secret, v_taint_loaded_other);

    // Instantiate a clean `SecretModel` without mutating `.secret`.
    let (_, clean_sec_inst) = call_new(&mut m, b_main, sec_cls_d, Vec::new());
    let v_ok_sec = load_str(&mut m, b_main, "benign");
    store_prop(&mut m, b_main, clean_sec_inst, s_clean, v_ok_sec);

    // Exercise 4: `Object.defineProperty`-installed `@ObservedV2` `@Monitor("dpProp") onDefPropMon`
    // vs unrelated `OtherWithDefPropMethod.onDefPropMon` through non-`this` `Param` helpers.
    let (_, odp_inst) = call_new(&mut m, b_main, odp_cls, Vec::new());
    let fn_mut_dp_other = define_func_val(&mut m, b_main, f_mut_dp_other);
    let _ = call_direct(&mut m, b_main, fn_mut_dp_other, vec![odp_inst], false);

    let (_, dp_inst) = call_new(&mut m, b_main, dp_cls_d, Vec::new());
    let fn_mut_dp_real = define_func_val(&mut m, b_main, f_mut_dp_real);
    let _ = call_direct(&mut m, b_main, fn_mut_dp_real, vec![dp_inst], false);

    ret_none(&mut m, b_main);

    let mut cfg = ohos_default_taint_cfg();
    cfg.sources = vec![SourceSpec::CallReturn {
        name: "TAINT_SRC".into(),
    }];
    for s in [
        "sink_nested_mon",
        "sink_nested_clean",
        "sink_peer_ctor",
        "sink_self_ctor_dup",
        "sink_wrong_other",
        "sink_secret_model",
        "sink_defprop_mon",
        "sink_defprop_clean",
        "sink_wrong_defprop_other",
    ] {
        cfg.sinks.push(SinkSpec::Call { name: s.into() });
    }

    let rep = run_taint(&m, &cfg);
    let sinks = hit_sinks(&rep);

    assert!(
        sinks.contains("sink_nested_mon"),
        "expected nested @Monitor(\"user.name\") to trigger with this = vm on `u = vm.user; u.name = TAINT_SRC()`: {sinks:?}"
    );
    assert!(
        !sinks.contains("sink_nested_clean"),
        "clean sibling `this.user.clean` must stay untainted: {sinks:?}"
    );
    assert!(
        sinks.contains("sink_peer_ctor"),
        "expected peer @ObservedV2 mutation inside @ObservedV2 constructor to trigger peer @Monitor(\"x\"): {sinks:?}"
    );
    assert!(
        !sinks.contains("sink_self_ctor_dup"),
        "clean selfProp inside MutatorVm constructor must stay untainted: {sinks:?}"
    );
    assert!(
        !sinks.contains("sink_wrong_other"),
        "unrelated class OtherWithMethod.onSecretChange (same method name as @ObservedV2 @Monitor) must NOT be invoked on direct, Param, or LoadProp mutations: {sinks:?}"
    );
    assert!(
        !sinks.contains("sink_secret_model"),
        "clean SecretModel.onSecretChange must NOT receive taint from unrelated classes across Param or LoadProp mutations: {sinks:?}"
    );
    assert_eq!(
        rep.summary_misses
            .get("onSecretChange")
            .copied()
            .unwrap_or(0),
        0,
        "unrelated class stores must not emit any resolved or missed onSecretChange monitor call: {:?}",
        rep.summary_misses
    );
    assert!(
        sinks.contains("sink_defprop_mon"),
        "expected Object.defineProperty-installed @ObservedV2 @Monitor(\"dpProp\") to trigger via synthetic prototype method: {sinks:?}"
    );
    assert!(
        !sinks.contains("sink_defprop_clean"),
        "clean sibling `this.dpClean` on DefPropVm must stay untainted: {sinks:?}"
    );
    assert!(
        !sinks.contains("sink_wrong_defprop_other"),
        "unrelated OtherWithDefPropMethod.onDefPropMon (same method name) must NOT be invoked: {sinks:?}"
    );
}

#[test]
fn app_storage_v2_connect_default_creator_defined_in_dominating_entry_block_seeds_store() {
    let (mut m, cid) = new_single_record_module();

    let s_app_v2 = m.sym.intern("AppStorageV2");
    let s_connect = m.sym.intern("connect");
    let s_token = m.sym.intern("token");
    let s_clean = m.sym.intern("clean");
    let s_flag = m.sym.intern(" runtimeFlag ");
    let s_sink_dom_tok = m.sym.intern("sink_dom_tok");
    let s_sink_dom_clean = m.sym.intern("sink_dom_clean");

    let (f_store_ctor, b_sc) = add_fn_in(&mut m, cid, "DomStore", FunctionKind::Constructor, 3);
    {
        let p_this = m.functions[f_store_ctor.index()].params[2];
        let _ = push_op(
            &mut m,
            b_sc,
            Op::Return {
                value: Some(p_this),
            },
            false,
        );
    }

    // `const creator = () => ({ token: TAINT_SRC(), clean: "safe" });`
    let (f_creator, b_cr) = add_fn_in(&mut m, cid, "dom_creator", FunctionKind::Arrow, 3);
    {
        let (_, obj) = alloc_empty_obj(&mut m, b_cr);
        let t = call_source(&mut m, b_cr);
        let c = load_str(&mut m, b_cr, "safe");
        store_prop(&mut m, b_cr, obj, s_token, t);
        store_prop(&mut m, b_cr, obj, s_clean, c);
        let _ = push_op(&mut m, b_cr, Op::Return { value: Some(obj) }, false);
    }

    let (f_main, b_entry) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    let b_then = add_block(&mut m, f_main);
    let b_join = add_block(&mut m, f_main);

    let (_, dom_cls) = define_class_with_members(&mut m, b_entry, f_store_ctor, None, &[]);
    // Define `creator` closure in dominating `b_entry`, BEFORE branching to `b_then`.
    let df_creator = define_func_val(&mut m, b_entry, f_creator);
    let (_, cl_creator) = push_op(&mut m, b_entry, Op::AllocClosure { func: df_creator }, true);
    let cond = get_global(&mut m, b_entry, s_flag);
    let _ = push_op(
        &mut m,
        b_entry,
        Op::CondBranch {
            cond,
            true_dest: b_then,
            false_dest: b_join,
        },
        false,
    );
    link_normal(&mut m, b_entry, b_then);
    link_normal(&mut m, b_entry, b_join);

    // `if (cond) { AppStorageV2.connect(DomStore, "dom_key", creator); }` in `b_then`!
    let v_app_then = get_global(&mut m, b_then, s_app_v2);
    let k_dom_then = load_str(&mut m, b_then, "dom_key");
    let _ = call_method(
        &mut m,
        b_then,
        v_app_then,
        s_connect,
        vec![dom_cls, k_dom_then, cl_creator],
        true,
    );
    let _ = push_op(&mut m, b_then, Op::Branch { dest: b_join }, false);
    link_normal(&mut m, b_then, b_join);

    // Read `AppStorageV2.connect(DomStore, "dom_key")` in `b_join`.
    let v_app_join = get_global(&mut m, b_join, s_app_v2);
    let k_dom_join = load_str(&mut m, b_join, "dom_key");
    let (_, v_read) = call_method(
        &mut m,
        b_join,
        v_app_join,
        s_connect,
        vec![dom_cls, k_dom_join],
        true,
    );
    let v_tok = load_prop(&mut m, b_join, v_read, s_token);
    let v_cln = load_prop(&mut m, b_join, v_read, s_clean);
    call_sink(&mut m, b_join, s_sink_dom_tok, v_tok);
    call_sink(&mut m, b_join, s_sink_dom_clean, v_cln);
    ret_none(&mut m, b_join);

    let mut cfg = ohos_default_taint_cfg();
    cfg.sources = vec![SourceSpec::CallReturn {
        name: "TAINT_SRC".into(),
    }];
    cfg.sinks = vec![
        SinkSpec::Call {
            name: "sink_dom_tok".into(),
        },
        SinkSpec::Call {
            name: "sink_dom_clean".into(),
        },
    ];
    let rep = run_taint(&m, &cfg);
    let sinks = hit_sinks(&rep);

    assert!(
        sinks.contains("sink_dom_tok"),
        "defaultCreator defined in dominating entry block must seed AppStorageV2 key across blocks: {sinks:?}"
    );
    assert!(
        !sinks.contains("sink_dom_clean"),
        "clean field on seeded store object must stay untainted: {sinks:?}"
    );
}

fn func_contains_global_ref(m: &Module, fid: FuncId, global_name: &str) -> bool {
    let gsym = m.sym.get(global_name);
    let check_synth_mon = global_name == "__erek_ohos_v2_monitor_arg__";
    if gsym.is_none() && !check_synth_mon {
        return false;
    }
    let Some(fd) = m.func(fid) else {
        return false;
    };
    for &b in &fd.blocks {
        let Some(bb) = m.block(b) else { continue };
        for &iid in &bb.insts {
            match m.inst(iid).map(|i| &i.op) {
                Some(Op::TryGetGlobal { name, .. }) if Some(*name) == gsym => {
                    return true;
                }
                Some(Op::LoadProp { name, .. })
                    if check_synth_mon
                        && m.sym
                            .resolve(*name)
                            .is_some_and(|s| s.starts_with("__erek_v2_mon$")) =>
                {
                    return true;
                }
                _ => {}
            }
        }
    }
    false
}

#[test]
fn observed_v2_monitor_array_paths_and_direct_3arg_descriptor_do_not_trigger_dynamic_path() {
    use erek_analysis::bridge::AnalysisPlatform;

    let (mut m, cid) = new_single_record_module();

    let s_obs_v2 = m.sym.intern("ObservedV2");
    let s_monitor = m.sym.intern("Monitor");
    let s_sync_monitor = m.sym.intern("SyncMonitor");
    let s_proto = m.sym.intern("prototype");
    let s_a = m.sym.intern("a");
    let s_b = m.sym.intern("b");
    let s_c = m.sym.intern("c");
    let s_d = m.sym.intern("d");
    let s_clean_sib = m.sym.intern("cleanSibling");
    let s_unwatched = m.sym.intern("unwatched");
    let s_unrelated = m.sym.intern("unrelated");

    let s_sink_arr_a = m.sym.intern("sink_arr_a");
    let s_sink_arr_bc = m.sym.intern("sink_arr_bc");
    let s_sink_arr_clean_sib = m.sym.intern("sink_arr_clean_sib");
    let s_sink_arr_unwatched = m.sym.intern("sink_arr_unwatched");
    let s_sink_buf_d = m.sym.intern("sink_buf_d");
    let s_sink_direct_3arg = m.sym.intern("sink_direct_3arg");
    let s_sink_empty_fac = m.sym.intern("sink_empty_fac");

    // 1. `@ObservedV2 class ArrMonVm`:
    //    - `@Monitor(["a", "b.c"]) onArrMon(m)`
    //    - `@SyncMonitor(["d"]) onBufMon(m)` (constant literal-array buffer shape)
    let (f_arr_ctor, b_ac) = add_fn_in(&mut m, cid, "ArrMonVm", FunctionKind::Constructor, 3);
    {
        let p_this = m.functions[f_arr_ctor.index()].params[2];
        let ok = load_str(&mut m, b_ac, "ok");
        store_prop(&mut m, b_ac, p_this, s_a, ok);
        let (_, b_obj) = alloc_empty_obj(&mut m, b_ac);
        store_prop(&mut m, b_ac, b_obj, s_c, ok);
        store_prop(&mut m, b_ac, p_this, s_b, b_obj);
        store_prop(&mut m, b_ac, p_this, s_d, ok);
        store_prop(&mut m, b_ac, p_this, s_clean_sib, ok);
        let _ = push_op(
            &mut m,
            b_ac,
            Op::Return {
                value: Some(p_this),
            },
            false,
        );
    }
    let (f_on_arr_mon, b_oam) = add_fn_in(&mut m, cid, "onArrMon", FunctionKind::Function, 4);
    {
        let p_this = m.functions[f_on_arr_mon.index()].params[2];
        let va = load_prop(&mut m, b_oam, p_this, s_a);
        let vb = load_prop(&mut m, b_oam, p_this, s_b);
        let vbc = load_prop(&mut m, b_oam, vb, s_c);
        let vcs = load_prop(&mut m, b_oam, p_this, s_clean_sib);
        call_sink(&mut m, b_oam, s_sink_arr_a, va);
        call_sink(&mut m, b_oam, s_sink_arr_bc, vbc);
        call_sink(&mut m, b_oam, s_sink_arr_clean_sib, vcs);
        ret_none(&mut m, b_oam);
    }
    let (f_on_buf_mon, b_obm) = add_fn_in(&mut m, cid, "onBufMon", FunctionKind::Function, 4);
    {
        let p_this = m.functions[f_on_buf_mon.index()].params[2];
        let vd = load_prop(&mut m, b_obm, p_this, s_d);
        call_sink(&mut m, b_obm, s_sink_buf_d, vd);
        ret_none(&mut m, b_obm);
    }

    // 1b. `@ObservedV2 class UnwatchedProbeVm` with `@Monitor(["a", "b.c"]) onProbeMon(m)`
    //     whose `.unwatched` property is mutated via `Param`, while `.a` and `.b.c` are never mutated:
    let (f_probe_ctor, b_pc) = add_fn_in(
        &mut m,
        cid,
        "UnwatchedProbeVm",
        FunctionKind::Constructor,
        3,
    );
    {
        let p_this = m.functions[f_probe_ctor.index()].params[2];
        let ok = load_str(&mut m, b_pc, "ok");
        store_prop(&mut m, b_pc, p_this, s_unwatched, ok);
        let _ = push_op(
            &mut m,
            b_pc,
            Op::Return {
                value: Some(p_this),
            },
            false,
        );
    }
    let (f_on_probe_mon, b_opm) = add_fn_in(&mut m, cid, "onProbeMon", FunctionKind::Function, 4);
    {
        let p_this = m.functions[f_on_probe_mon.index()].params[2];
        let vu = load_prop(&mut m, b_opm, p_this, s_unwatched);
        call_sink(&mut m, b_opm, s_sink_arr_unwatched, vu);
        ret_none(&mut m, b_opm);
    }

    // 2. `@ObservedV2 class DirectDescVm`:
    //    - Direct non-factory 3-arg `Monitor(DirectDescVm.prototype, "onDirectDesc", desc)`
    //    - 0-arg factory `Monitor()(DirectDescVm.prototype, "onEmptyFac", desc)`
    let (f_dir_ctor, b_dc) = add_fn_in(&mut m, cid, "DirectDescVm", FunctionKind::Constructor, 3);
    {
        let p_this = m.functions[f_dir_ctor.index()].params[2];
        let ok = load_str(&mut m, b_dc, "ok");
        store_prop(&mut m, b_dc, p_this, s_unrelated, ok);
        let _ = push_op(
            &mut m,
            b_dc,
            Op::Return {
                value: Some(p_this),
            },
            false,
        );
    }
    let (f_on_direct, b_od) = add_fn_in(&mut m, cid, "onDirectDesc", FunctionKind::Function, 4);
    {
        let p_this = m.functions[f_on_direct.index()].params[2];
        let vur = load_prop(&mut m, b_od, p_this, s_unrelated);
        call_sink(&mut m, b_od, s_sink_direct_3arg, vur);
        ret_none(&mut m, b_od);
    }
    let (f_on_empty_fac, b_oef) = add_fn_in(&mut m, cid, "onEmptyFac", FunctionKind::Function, 4);
    {
        let p_this = m.functions[f_on_empty_fac.index()].params[2];
        let vur = load_prop(&mut m, b_oef, p_this, s_unrelated);
        call_sink(&mut m, b_oef, s_sink_empty_fac, vur);
        ret_none(&mut m, b_oef);
    }

    // `Param`-receiver helper mutating unwatched properties:
    // `function setUnwatchedViaParam(target) { target.unwatched = TAINT_SRC(); target.unrelated = TAINT_SRC(); }`
    let (f_set_unwatched, b_su) = add_fn_in(
        &mut m,
        cid,
        "setUnwatchedViaParam",
        FunctionKind::Function,
        4,
    );
    {
        let p_target = m.functions[f_set_unwatched.index()].params[3];
        let t1 = call_source(&mut m, b_su);
        store_prop(&mut m, b_su, p_target, s_unwatched, t1);
        let t2 = call_source(&mut m, b_su);
        store_prop(&mut m, b_su, p_target, s_unrelated, t2);
        ret_none(&mut m, b_su);
    }

    let (_, b_main) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    let fn_obs_v2 = get_global(&mut m, b_main, s_obs_v2);
    let fn_mon = get_global(&mut m, b_main, s_monitor);
    let fn_sync_mon = get_global(&mut m, b_main, s_sync_monitor);

    let (_, arr_cls) = define_class_with_members(
        &mut m,
        b_main,
        f_arr_ctor,
        None,
        &[
            ("onArrMon", f_on_arr_mon, LitMethodKind::Method),
            ("onBufMon", f_on_buf_mon, LitMethodKind::Method),
        ],
    );
    let arr_proto = load_prop(&mut m, b_main, arr_cls, s_proto);

    // `@Monitor(["a", "b.c"])` via `AllocArray` + `StorePropIdx`
    let (_, paths_arr) = alloc_empty_arr(&mut m, b_main);
    let v_str_a = load_str(&mut m, b_main, "a");
    let v_str_bc = load_str(&mut m, b_main, "b.c");
    store_arr_elem(&mut m, b_main, paths_arr, 0, v_str_a);
    store_arr_elem(&mut m, b_main, paths_arr, 1, v_str_bc);
    let (_, mon_arr_fac) = call_direct(&mut m, b_main, fn_mon, vec![paths_arr], true);
    let k_on_arr_mon = load_str(&mut m, b_main, "onArrMon");
    let (_, desc_obj) = alloc_empty_obj(&mut m, b_main);
    let _ = call_direct(
        &mut m,
        b_main,
        mon_arr_fac,
        vec![arr_proto, k_on_arr_mon, desc_obj],
        false,
    );

    // `@SyncMonitor(["d"])` via constant `Const::ArrayLiteral` buffer shape (zero `StorePropIdx`)
    let cid_d_str = m.consts.push(Const::String(s_d));
    let buf_shape = m.consts.push(Const::ArrayLiteral(vec![cid_d_str]));
    let (_, buf_arr) = push_op(
        &mut m,
        b_main,
        Op::AllocArray {
            shape: Some(buf_shape),
        },
        true,
    );
    let (_, mon_buf_fac) = call_direct(&mut m, b_main, fn_sync_mon, vec![buf_arr], true);
    let k_on_buf_mon = load_str(&mut m, b_main, "onBufMon");
    let _ = call_direct(
        &mut m,
        b_main,
        mon_buf_fac,
        vec![arr_proto, k_on_buf_mon, desc_obj],
        false,
    );
    let (_, arr_cls_d) = call_direct(&mut m, b_main, fn_obs_v2, vec![arr_cls], true);

    let (_, probe_cls) = define_class_with_members(
        &mut m,
        b_main,
        f_probe_ctor,
        None,
        &[("onProbeMon", f_on_probe_mon, LitMethodKind::Method)],
    );
    let probe_proto = load_prop(&mut m, b_main, probe_cls, s_proto);
    let (_, probe_paths_arr) = alloc_empty_arr(&mut m, b_main);
    store_arr_elem(&mut m, b_main, probe_paths_arr, 0, v_str_a);
    store_arr_elem(&mut m, b_main, probe_paths_arr, 1, v_str_bc);
    let (_, mon_probe_fac) = call_direct(&mut m, b_main, fn_mon, vec![probe_paths_arr], true);
    let k_on_probe_mon = load_str(&mut m, b_main, "onProbeMon");
    let _ = call_direct(
        &mut m,
        b_main,
        mon_probe_fac,
        vec![probe_proto, k_on_probe_mon, desc_obj],
        false,
    );
    let (_, probe_cls_d) = call_direct(&mut m, b_main, fn_obs_v2, vec![probe_cls], true);

    // `DirectDescVm` with direct 3-arg `Monitor(proto, "onDirectDesc", desc_obj)` and `Monitor()(proto, "onEmptyFac", desc_obj)`
    let (_, dir_cls) = define_class_with_members(
        &mut m,
        b_main,
        f_dir_ctor,
        None,
        &[
            ("onDirectDesc", f_on_direct, LitMethodKind::Method),
            ("onEmptyFac", f_on_empty_fac, LitMethodKind::Method),
        ],
    );
    let dir_proto = load_prop(&mut m, b_main, dir_cls, s_proto);
    let k_on_direct = load_str(&mut m, b_main, "onDirectDesc");
    let _ = call_direct(
        &mut m,
        b_main,
        fn_mon,
        vec![dir_proto, k_on_direct, desc_obj],
        false,
    );
    let (_, empty_mon_fac) = call_direct(&mut m, b_main, fn_mon, Vec::new(), true);
    let k_on_empty_fac = load_str(&mut m, b_main, "onEmptyFac");
    let _ = call_direct(
        &mut m,
        b_main,
        empty_mon_fac,
        vec![dir_proto, k_on_empty_fac, desc_obj],
        false,
    );
    let (_, dir_cls_d) = call_direct(&mut m, b_main, fn_obs_v2, vec![dir_cls], true);

    // Mutate unwatched fields via `Param` helper on `probe_inst` and `dir_inst`, then mutate watched fields on `arr_inst`.
    let (_, arr_inst) = call_new(&mut m, b_main, arr_cls_d, Vec::new());
    let (_, probe_inst) = call_new(&mut m, b_main, probe_cls_d, Vec::new());
    let (_, dir_inst) = call_new(&mut m, b_main, dir_cls_d, Vec::new());
    let fn_set_unw = define_func_val(&mut m, b_main, f_set_unwatched);
    let _ = call_direct(&mut m, b_main, fn_set_unw, vec![probe_inst], false);
    let _ = call_direct(&mut m, b_main, fn_set_unw, vec![dir_inst], false);

    let t_a = call_source(&mut m, b_main);
    store_prop(&mut m, b_main, arr_inst, s_a, t_a);
    let vb_nested = load_prop(&mut m, b_main, arr_inst, s_b);
    let t_bc = call_source(&mut m, b_main);
    store_prop(&mut m, b_main, vb_nested, s_c, t_bc);
    let t_d = call_source(&mut m, b_main);
    store_prop(&mut m, b_main, arr_inst, s_d, t_d);
    ret_none(&mut m, b_main);

    // Verify `prepare_module` emits ZERO synthetic monitor hooks on unwatched property stores in `setUnwatchedViaParam`.
    let mut prepared = m.clone();
    OhosPlatformModel::new().prepare_module(&mut prepared);
    assert!(
        !func_contains_global_ref(&prepared, f_set_unwatched, "__erek_ohos_v2_monitor_arg__"),
        "setUnwatchedViaParam must not receive synthetic monitor hooks when no dynamic path monitor is active"
    );

    let mut cfg = ohos_default_taint_cfg();
    cfg.sources = vec![SourceSpec::CallReturn {
        name: "TAINT_SRC".into(),
    }];
    for s in [
        "sink_arr_a",
        "sink_arr_bc",
        "sink_arr_clean_sib",
        "sink_arr_unwatched",
        "sink_buf_d",
        "sink_direct_3arg",
        "sink_empty_fac",
    ] {
        cfg.sinks.push(SinkSpec::Call { name: s.into() });
    }
    let rep = run_taint(&m, &cfg);
    let sinks = hit_sinks(&rep);

    assert!(
        sinks.contains("sink_arr_a"),
        "expected @Monitor([\"a\", \"b.c\"]) to trigger on `.a = TAINT_SRC()`: {sinks:?}"
    );
    assert!(
        sinks.contains("sink_arr_bc"),
        "expected @Monitor([\"a\", \"b.c\"]) to trigger on `vm.b.c = TAINT_SRC()`: {sinks:?}"
    );
    assert!(
        sinks.contains("sink_buf_d"),
        "expected @SyncMonitor([\"d\"]) constant ArrayLiteral buffer to trigger on `.d = TAINT_SRC()`: {sinks:?}"
    );
    assert!(
        !sinks.contains("sink_arr_clean_sib"),
        "clean sibling property on ArrMonVm must stay untainted: {sinks:?}"
    );
    assert!(
        !sinks.contains("sink_arr_unwatched"),
        "unwatched property store must NOT trigger @Monitor([\"a\", \"b.c\"]): {sinks:?}"
    );
    assert!(
        !sinks.contains("sink_direct_3arg"),
        "direct 3-arg Monitor(proto, \"onDirectDesc\", desc) must NOT treat descriptor as dynamic path: {sinks:?}"
    );
    assert!(
        !sinks.contains("sink_empty_fac"),
        "0-arg Monitor()(proto, \"onEmptyFac\", desc) must NOT trigger has_dynamic_path: {sinks:?}"
    );
}

#[test]
fn observed_v2_dynamic_monitor_path_scopes_store_hooks_to_reverse_importing_modules() {
    use erek_analysis::bridge::AnalysisPlatform;

    let mut m = Module::new();
    let d_model = m.sym.intern("LModelMod;");
    let d_imp = m.sym.intern("LImporterMod;");
    let d_unrel = m.sym.intern("LUnrelatedMod;");
    let cid_model = ClassId::new(0);
    let cid_imp = ClassId::new(1);
    let cid_unrel = ClassId::new(2);
    for d in [d_model, d_imp, d_unrel] {
        let mut cd = ClassData::new(d, d);
        cd.role = ClassRole::ModuleRecord;
        m.classes.push(cd);
    }

    let s_model_req = m.sym.intern("./ModelMod");
    let s_dyn_vm = m.sym.intern("DynMonVm");
    m.add_module_record(ModuleRecord {
        name: d_model,
        owner_class: Some(cid_model),
        entry_func: None,
        kind: ModuleRecordKind::Esm(EsModule {
            module_requests: Vec::new(),
            imports: Vec::new(),
            exports: vec![ExportDecl::Local {
                export_name: s_dyn_vm,
                local_name: s_dyn_vm,
            }],
        }),
    });
    m.add_module_record(ModuleRecord {
        name: d_imp,
        owner_class: Some(cid_imp),
        entry_func: None,
        kind: ModuleRecordKind::Esm(EsModule {
            module_requests: vec![ModuleRequest {
                specifier: s_model_req,
                lazy: false,
            }],
            imports: vec![ImportDecl::Regular {
                local_name: s_dyn_vm,
                import_name: s_dyn_vm,
                module_request: s_model_req,
            }],
            exports: Vec::new(),
        }),
    });
    m.add_module_record(ModuleRecord {
        name: d_unrel,
        owner_class: Some(cid_unrel),
        entry_func: None,
        kind: ModuleRecordKind::Esm(EsModule {
            module_requests: Vec::new(),
            imports: Vec::new(),
            exports: Vec::new(),
        }),
    });

    let s_obs_v2 = m.sym.intern("ObservedV2");
    let s_monitor = m.sym.intern("Monitor");
    let s_proto = m.sym.intern("prototype");
    let s_dyn_path_glob = m.sym.intern("DYN_PATH_VAR");
    let s_secret = m.sym.intern("secret");
    let s_other_prop = m.sym.intern("otherProp");
    let s_sink_dyn_mon = m.sym.intern("sink_dyn_mon");

    // `LModelMod`: `@ObservedV2 export class DynMonVm { @Monitor(DYN_PATH_VAR) onDynMon(m) { sink_dyn_mon(this.secret); } }`
    let (f_vm_ctor, b_vc) = add_fn_in(&mut m, cid_model, "DynMonVm", FunctionKind::Constructor, 3);
    {
        let p_this = m.functions[f_vm_ctor.index()].params[2];
        let _ = push_op(
            &mut m,
            b_vc,
            Op::Return {
                value: Some(p_this),
            },
            false,
        );
    }
    let (f_on_dyn, b_od) = add_fn_in(&mut m, cid_model, "onDynMon", FunctionKind::Function, 4);
    {
        let p_this = m.functions[f_on_dyn.index()].params[2];
        let vs = load_prop(&mut m, b_od, p_this, s_secret);
        call_sink(&mut m, b_od, s_sink_dyn_mon, vs);
        ret_none(&mut m, b_od);
    }
    let (_, b_model_main) = add_fn_in(&mut m, cid_model, "func_main_0", FunctionKind::Function, 3);
    {
        let fn_obs = get_global(&mut m, b_model_main, s_obs_v2);
        let fn_mon = get_global(&mut m, b_model_main, s_monitor);
        let dyn_p = get_global(&mut m, b_model_main, s_dyn_path_glob);
        let (_, cls_v) = define_class_with_members(
            &mut m,
            b_model_main,
            f_vm_ctor,
            None,
            &[("onDynMon", f_on_dyn, LitMethodKind::Method)],
        );
        let proto_v = load_prop(&mut m, b_model_main, cls_v, s_proto);
        let (_, mon_fac) = call_direct(&mut m, b_model_main, fn_mon, vec![dyn_p], true);
        let k_on_dyn = load_str(&mut m, b_model_main, "onDynMon");
        let v_undef = load_undef(&mut m, b_model_main);
        let _ = call_direct(
            &mut m,
            b_model_main,
            mon_fac,
            vec![proto_v, k_on_dyn, v_undef],
            false,
        );
        let (_, cls_d) = call_direct(&mut m, b_model_main, fn_obs, vec![cls_v], true);
        let _ = push_op(
            &mut m,
            b_model_main,
            Op::StoreModuleVar {
                index: 0,
                value: cls_d,
            },
            false,
        );
        ret_none(&mut m, b_model_main);
    }

    // `LImporterMod`: imports `DynMonVm` from `./ModelMod` and mutates via `Param` helper.
    let (f_imp_mut, b_im) = add_fn_in(
        &mut m,
        cid_imp,
        "mutateInImporter",
        FunctionKind::Function,
        4,
    );
    {
        let p_t = m.functions[f_imp_mut.index()].params[3];
        let tv = call_source(&mut m, b_im);
        store_prop(&mut m, b_im, p_t, s_secret, tv);
        ret_none(&mut m, b_im);
    }
    let (_, b_imp_main) = add_fn_in(&mut m, cid_imp, "func_main_0", FunctionKind::Function, 3);
    {
        let (_, imp_cls) = push_op(
            &mut m,
            b_imp_main,
            Op::LoadModuleVar {
                index: 0,
                kind: ModuleVarKind::External,
            },
            true,
        );
        let (_, vm_inst) = call_new(&mut m, b_imp_main, imp_cls, Vec::new());
        let fn_mut = define_func_val(&mut m, b_imp_main, f_imp_mut);
        let _ = call_direct(&mut m, b_imp_main, fn_mut, vec![vm_inst], false);
        ret_none(&mut m, b_imp_main);
    }

    // `LUnrelatedMod`: does NOT import `LModelMod`, mutates via `Param` helper.
    let (f_unrel_mut, b_um) = add_fn_in(
        &mut m,
        cid_unrel,
        "mutateInUnrelated",
        FunctionKind::Function,
        4,
    );
    {
        let p_t = m.functions[f_unrel_mut.index()].params[3];
        let tv = call_source(&mut m, b_um);
        store_prop(&mut m, b_um, p_t, s_other_prop, tv);
        ret_none(&mut m, b_um);
    }
    let (_, b_unrel_main) = add_fn_in(&mut m, cid_unrel, "func_main_0", FunctionKind::Function, 3);
    {
        let (_, local_obj) = alloc_empty_obj(&mut m, b_unrel_main);
        let fn_um = define_func_val(&mut m, b_unrel_main, f_unrel_mut);
        let _ = call_direct(&mut m, b_unrel_main, fn_um, vec![local_obj], false);
        ret_none(&mut m, b_unrel_main);
    }

    let mut prepared = m.clone();
    OhosPlatformModel::new().prepare_module(&mut prepared);
    assert!(
        func_contains_global_ref(&prepared, f_imp_mut, "__erek_ohos_v2_monitor_arg__"),
        "reverse-importing module must receive dynamic @Monitor store hook"
    );
    assert!(
        !func_contains_global_ref(&prepared, f_unrel_mut, "__erek_ohos_v2_monitor_arg__"),
        "unrelated module without reverse-import path from LModelMod must NOT receive wildcard dynamic @Monitor hooks"
    );

    let mut cfg = ohos_default_taint_cfg();
    cfg.sources = vec![SourceSpec::CallReturn {
        name: "TAINT_SRC".into(),
    }];
    cfg.sinks = vec![SinkSpec::Call {
        name: "sink_dyn_mon".into(),
    }];
    let rep = run_taint(&m, &cfg);
    let sinks = hit_sinks(&rep);
    assert!(
        sinks.contains("sink_dyn_mon"),
        "expected dynamic @Monitor in reverse-importing module to trigger: {sinks:?}"
    );
}

#[test]
fn generic_wrap_connect_helper_with_param_args_does_not_pollute_app_storage_keys() {
    use erek_analysis::bridge::AnalysisPlatform;

    let (mut m, cid) = new_single_record_module();

    let s_app_v2 = m.sym.intern("AppStorageV2");
    let s_pers_v2 = m.sym.intern("PersistenceV2");
    let s_app_v1 = m.sym.intern("AppStorage");
    let s_connect = m.sym.intern("connect");
    let s_set_or_create = m.sym.intern("setOrCreate");
    let s_get = m.sym.intern("get");
    let s_dyn_key = m.sym.intern("DYN_STORAGE_KEY");
    let s_unknown_esc = m.sym.intern("UNKNOWN_EXTERNAL_ESCAPE");
    let s_escaped_prop = m.sym.intern("escapedOnlyProp");
    let s_v2_secret = m.sym.intern("v2Secret");
    let s_safe = m.sym.intern("safe");

    let s_sink_const_app = m.sym.intern("sink_const_app");
    let s_sink_dyn_app = m.sym.intern("sink_dyn_app");
    let s_sink_real_v2_sec = m.sym.intern("sink_real_v2_sec");
    let s_sink_real_v2_safe = m.sym.intern("sink_real_v2_safe");

    // 1. Generic wrapper helpers with opaque `Param` arguments:
    //    `function wrapAppConnect(t, k, creator) { return AppStorageV2.connect(t, k, creator); }`
    //    `function wrapPersistConnect(t, k, creator) { return PersistenceV2.connect(t, k, creator); }`
    let (f_wrap_app, b_wa) = add_fn_in(&mut m, cid, "wrapAppConnect", FunctionKind::Function, 6);
    {
        let p_t = m.functions[f_wrap_app.index()].params[3];
        let p_k = m.functions[f_wrap_app.index()].params[4];
        let p_c = m.functions[f_wrap_app.index()].params[5];
        let v_app2 = get_global(&mut m, b_wa, s_app_v2);
        let (_, rv) = call_method(&mut m, b_wa, v_app2, s_connect, vec![p_t, p_k, p_c], true);
        let _ = push_op(&mut m, b_wa, Op::Return { value: Some(rv) }, false);
    }
    let (f_wrap_pers, b_wp) =
        add_fn_in(&mut m, cid, "wrapPersistConnect", FunctionKind::Function, 6);
    {
        let p_t = m.functions[f_wrap_pers.index()].params[3];
        let p_k = m.functions[f_wrap_pers.index()].params[4];
        let p_c = m.functions[f_wrap_pers.index()].params[5];
        let v_pers2 = get_global(&mut m, b_wp, s_pers_v2);
        let (_, rv) = call_method(&mut m, b_wp, v_pers2, s_connect, vec![p_t, p_k, p_c], true);
        let _ = push_op(&mut m, b_wp, Op::Return { value: Some(rv) }, false);
    }

    // 2. Real `RealV2Store` + concrete `defaultCreator` closure so `prepare_ohos_module` runs
    //    and seeds `"real_v2_k"`.
    let (f_real_ctor, b_rc) = add_fn_in(&mut m, cid, "RealV2Store", FunctionKind::Constructor, 3);
    {
        let p_this = m.functions[f_real_ctor.index()].params[2];
        let _ = push_op(
            &mut m,
            b_rc,
            Op::Return {
                value: Some(p_this),
            },
            false,
        );
    }
    let (f_real_dc, b_rdc) = add_fn_in(&mut m, cid, "real_dc", FunctionKind::Arrow, 3);
    {
        let (_, obj) = alloc_empty_obj(&mut m, b_rdc);
        let t = call_source(&mut m, b_rdc);
        let ok = load_str(&mut m, b_rdc, "ok");
        store_prop(&mut m, b_rdc, obj, s_v2_secret, t);
        store_prop(&mut m, b_rdc, obj, s_safe, ok);
        let _ = push_op(&mut m, b_rdc, Op::Return { value: Some(obj) }, false);
    }

    let (_, b_main) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);

    // Escape an unrelated object with `.escapedOnlyProp = TAINT_SRC()` to `Obj::Unknown` so any
    // `Obj::Unknown` pollution in `AppStorage` would taint `.escapedOnlyProp` reads!
    let (_, esc_obj) = alloc_empty_obj(&mut m, b_main);
    let v_esc_t = call_source(&mut m, b_main);
    store_prop(&mut m, b_main, esc_obj, s_escaped_prop, v_esc_t);
    let fn_esc = get_global(&mut m, b_main, s_unknown_esc);
    let _ = call_direct(&mut m, b_main, fn_esc, vec![esc_obj], false);

    // V1 `AppStorage.setOrCreate("clean_k", { escapedOnlyProp: "benign" })`
    let v_app1 = get_global(&mut m, b_main, s_app_v1);
    let k_clean = load_str(&mut m, b_main, "clean_k");
    let (_, clean_obj) = alloc_empty_obj(&mut m, b_main);
    let v_benign = load_str(&mut m, b_main, "benign");
    store_prop(&mut m, b_main, clean_obj, s_escaped_prop, v_benign);
    let _ = call_method(
        &mut m,
        b_main,
        v_app1,
        s_set_or_create,
        vec![k_clean, clean_obj],
        false,
    );

    // V2 `AppStorageV2.connect(RealV2Store, "real_v2_k", real_dc)`
    let (_, real_cls) = define_class_with_members(&mut m, b_main, f_real_ctor, None, &[]);
    let v_app2 = get_global(&mut m, b_main, s_app_v2);
    let k_real_v2 = load_str(&mut m, b_main, "real_v2_k");
    let cb_real_dc = define_func_val(&mut m, b_main, f_real_dc);
    let _ = call_method(
        &mut m,
        b_main,
        v_app2,
        s_connect,
        vec![real_cls, k_real_v2, cb_real_dc],
        true,
    );

    // Read V1 constant key `"clean_k"` and dynamic key `DYN_STORAGE_KEY`, plus V2 `"real_v2_k"`.
    let k_clean_r = load_str(&mut m, b_main, "clean_k");
    let (_, v_const_get) = call_method(&mut m, b_main, v_app1, s_get, vec![k_clean_r], true);
    let v_const_sec = load_prop(&mut m, b_main, v_const_get, s_escaped_prop);
    call_sink(&mut m, b_main, s_sink_const_app, v_const_sec);

    let v_dyn_k = get_global(&mut m, b_main, s_dyn_key);
    let (_, v_dyn_get) = call_method(&mut m, b_main, v_app1, s_get, vec![v_dyn_k], true);
    let v_dyn_sec = load_prop(&mut m, b_main, v_dyn_get, s_escaped_prop);
    call_sink(&mut m, b_main, s_sink_dyn_app, v_dyn_sec);

    let k_real_v2_r = load_str(&mut m, b_main, "real_v2_k");
    let (_, v_real_get) = call_method(
        &mut m,
        b_main,
        v_app2,
        s_connect,
        vec![real_cls, k_real_v2_r],
        true,
    );
    let v_real_sec = load_prop(&mut m, b_main, v_real_get, s_v2_secret);
    let v_real_safe = load_prop(&mut m, b_main, v_real_get, s_safe);
    call_sink(&mut m, b_main, s_sink_real_v2_sec, v_real_sec);
    call_sink(&mut m, b_main, s_sink_real_v2_safe, v_real_safe);
    ret_none(&mut m, b_main);

    let mut prepared = m.clone();
    OhosPlatformModel::new().prepare_module(&mut prepared);
    assert!(
        !func_contains_global_ref(&prepared, f_wrap_app, "__erek_ohos_v2_store_seed__"),
        "generic wrapAppConnect(t, k, creator) with Param args must not emit wildcard store seed"
    );
    assert!(
        !func_contains_global_ref(&prepared, f_wrap_pers, "__erek_ohos_v2_store_seed__"),
        "generic wrapPersistConnect(t, k, creator) with Param args must not emit wildcard store seed"
    );
    let inspector = TestTaintInspector::build(&prepared, None);
    assert!(
        !inspector.r2.query(v_const_get, InstId::new(0)).has_unknown,
        "constant AppStorage.get(\"clean_k\") must not point to Obj::Unknown"
    );
    assert!(
        !inspector.r2.query(v_dyn_get, InstId::new(0)).has_unknown,
        "dynamic AppStorage.get(dynKey) must not point to Obj::Unknown from generic wrapConnect"
    );

    let mut cfg = ohos_default_taint_cfg();
    cfg.sources = vec![SourceSpec::CallReturn {
        name: "TAINT_SRC".into(),
    }];
    for s in [
        "sink_const_app",
        "sink_dyn_app",
        "sink_real_v2_sec",
        "sink_real_v2_safe",
    ] {
        cfg.sinks.push(SinkSpec::Call { name: s.into() });
    }
    let rep = run_taint(&m, &cfg);
    let sinks = hit_sinks(&rep);

    assert!(
        sinks.contains("sink_real_v2_sec"),
        "expected real AppStorageV2.connect defaultCreator closure to seed \"real_v2_k\": {sinks:?}"
    );
    assert!(
        !sinks.contains("sink_real_v2_safe"),
        "clean field on real AppStorageV2 store must stay untainted: {sinks:?}"
    );
    assert!(
        !sinks.contains("sink_const_app"),
        "generic wrapConnect(t, k, creator) must NOT pollute constant AppStorage key: {sinks:?}"
    );
    assert!(
        !sinks.contains("sink_dyn_app"),
        "generic wrapConnect(t, k, creator) must NOT pollute dynamic AppStorage reader with Obj::Unknown: {sinks:?}"
    );
}

#[test]
fn sibling_component_v2_same_name_params_isolate_per_class_one_way_without_view_create_gap_edges() {
    let (mut m, cid) = new_single_record_module();

    let s_view_v2 = m.sym.intern("ViewV2");
    let s_comp_v2 = m.sym.intern("ComponentV2");
    let s_entry = m.sym.intern("Entry");
    let s_param = m.sym.intern("Param");
    let s_monitor = m.sym.intern("Monitor");
    let s_prototype = m.sym.intern("prototype");
    let s_create = m.sym.intern("create");
    let s_obs_comp2 = m.sym.intern("observeComponentCreation2");
    let s_init_param = m.sym.intern("initParam");
    let s_update_param = m.sym.intern("updateParam");

    let s_shared_param = m.sym.intern("sharedParam");
    let s_bridged_param = m.sym.intern("bridgedParam");
    let s_ob_bridged_param = m.sym.intern("__ob_bridgedParam");
    let s_one_way_param = m.sym.intern("oneWayParam");
    let s_parent_one_way = m.sym.intern("parentOneWay");
    let s_parent_shared_clean = m.sym.intern("parentSharedClean");
    let s_secret = m.sym.intern("secret");
    let s_safe = m.sym.intern("safe");

    let s_sink_a_shared = m.sym.intern("sink_child_a_shared");
    let s_sink_a_bridged_sec = m.sym.intern("sink_child_a_bridged_sec");
    let s_sink_a_bridged_safe = m.sym.intern("sink_child_a_bridged_safe");
    let s_sink_a_mon = m.sym.intern("sink_child_a_mon");
    let s_sink_a_oneway_local = m.sym.intern("sink_child_a_oneway_local");
    let s_sink_b_shared = m.sym.intern("sink_child_b_shared");
    let s_sink_b_bridged_sec = m.sym.intern("sink_child_b_bridged_sec");
    let s_sink_b_mon = m.sym.intern("sink_child_b_mon");
    let s_sink_parent_rev = m.sym.intern("sink_parent_reverse");
    let s_sink_parent_shared_rev = m.sym.intern("sink_parent_shared_reverse");

    // 1. `@ComponentV2 class ChildA extends ViewV2`:
    //    - `@Param sharedParam`
    //    - `@Param bridgedParam` (`get bridgedParam() { return this.__ob_bridgedParam; }`)
    //    - `@Param oneWayParam` (mutated locally inside `ChildA` to verify strictly one-way parent -> child)
    //    - `@Monitor("sharedParam") onSharedChange() { sink_child_a_mon(this.sharedParam); }`
    let (f_a_ctor, b_ac) = add_fn_in(&mut m, cid, "ChildA", FunctionKind::Constructor, 5);
    {
        let p_this = m.functions[f_a_ctor.index()].params[2];
        let _ = push_op(
            &mut m,
            b_ac,
            Op::Return {
                value: Some(p_this),
            },
            false,
        );
    }
    let (f_a_get_bridged, b_agb) = add_fn_in(
        &mut m,
        cid,
        "ChildA_get_bridgedParam",
        FunctionKind::Getter,
        3,
    );
    {
        let p_this = m.functions[f_a_get_bridged.index()].params[2];
        let v_ob = load_prop(&mut m, b_agb, p_this, s_ob_bridged_param);
        let _ = push_op(&mut m, b_agb, Op::Return { value: Some(v_ob) }, false);
    }
    let (f_a_mon, b_amon) = add_fn_in(&mut m, cid, "ChildA_onShared", FunctionKind::Function, 4);
    {
        let p_this = m.functions[f_a_mon.index()].params[2];
        let r_sh = load_prop(&mut m, b_amon, p_this, s_shared_param);
        call_sink(&mut m, b_amon, s_sink_a_mon, r_sh);
        ret_none(&mut m, b_amon);
    }
    let (f_a_ren, b_ar) = add_fn_in(
        &mut m,
        cid,
        "ChildA_initialRender",
        FunctionKind::Function,
        3,
    );
    {
        let p_this = m.functions[f_a_ren.index()].params[2];
        let r_sh = load_prop(&mut m, b_ar, p_this, s_shared_param);
        call_sink(&mut m, b_ar, s_sink_a_shared, r_sh);

        let r_br = load_prop(&mut m, b_ar, p_this, s_bridged_param);
        let r_br_sec = load_prop(&mut m, b_ar, r_br, s_secret);
        let r_br_safe = load_prop(&mut m, b_ar, r_br, s_safe);
        call_sink(&mut m, b_ar, s_sink_a_bridged_sec, r_br_sec);
        call_sink(&mut m, b_ar, s_sink_a_bridged_safe, r_br_safe);

        // Mutate `this.oneWayParam = TAINT_SRC()` and `this.sharedParam = TAINT_SRC()` inside `ChildA`:
        // must NOT reverse-propagate back to `ParentV2` or cross-bleed into `ChildB`.
        let v_mut_t = call_source(&mut m, b_ar);
        store_prop(&mut m, b_ar, p_this, s_one_way_param, v_mut_t);
        let r_ow = load_prop(&mut m, b_ar, p_this, s_one_way_param);
        call_sink(&mut m, b_ar, s_sink_a_oneway_local, r_ow);

        let v_mut_sh = call_source(&mut m, b_ar);
        store_prop(&mut m, b_ar, p_this, s_shared_param, v_mut_sh);
        ret_none(&mut m, b_ar);
    }

    // 2. `@ComponentV2 class ChildB extends ViewV2` with the EXACT SAME `@Param` names:
    //    `sharedParam` and `bridgedParam` (`get bridgedParam() { return this.__ob_bridgedParam; }`).
    let (f_b_ctor, b_bc) = add_fn_in(&mut m, cid, "ChildB", FunctionKind::Constructor, 5);
    {
        let p_this = m.functions[f_b_ctor.index()].params[2];
        let _ = push_op(
            &mut m,
            b_bc,
            Op::Return {
                value: Some(p_this),
            },
            false,
        );
    }
    let (f_b_get_bridged, b_bgb) = add_fn_in(
        &mut m,
        cid,
        "ChildB_get_bridgedParam",
        FunctionKind::Getter,
        3,
    );
    {
        let p_this = m.functions[f_b_get_bridged.index()].params[2];
        let v_ob = load_prop(&mut m, b_bgb, p_this, s_ob_bridged_param);
        let _ = push_op(&mut m, b_bgb, Op::Return { value: Some(v_ob) }, false);
    }
    let (f_b_mon, b_bmon) = add_fn_in(&mut m, cid, "ChildB_onShared", FunctionKind::Function, 4);
    {
        let p_this = m.functions[f_b_mon.index()].params[2];
        let r_sh = load_prop(&mut m, b_bmon, p_this, s_shared_param);
        call_sink(&mut m, b_bmon, s_sink_b_mon, r_sh);
        ret_none(&mut m, b_bmon);
    }
    let (f_b_ren, b_br) = add_fn_in(
        &mut m,
        cid,
        "ChildB_initialRender",
        FunctionKind::Function,
        3,
    );
    {
        let p_this = m.functions[f_b_ren.index()].params[2];
        let r_sh = load_prop(&mut m, b_br, p_this, s_shared_param);
        call_sink(&mut m, b_br, s_sink_b_shared, r_sh);

        let r_br = load_prop(&mut m, b_br, p_this, s_bridged_param);
        let r_br_sec = load_prop(&mut m, b_br, r_br, s_secret);
        call_sink(&mut m, b_br, s_sink_b_bridged_sec, r_br_sec);
        ret_none(&mut m, b_br);
    }

    // 3. `@Entry @ComponentV2 class ParentV2 extends ViewV2` mounting `ChildA` and `ChildB`.
    let (f_p_ctor, b_pc) = add_fn_in(&mut m, cid, "ParentV2", FunctionKind::Constructor, 5);
    {
        let p_this = m.functions[f_p_ctor.index()].params[2];
        let v_clean1 = load_str(&mut m, b_pc, "clean");
        let v_clean2 = load_str(&mut m, b_pc, "clean");
        store_prop(&mut m, b_pc, p_this, s_parent_one_way, v_clean1);
        store_prop(&mut m, b_pc, p_this, s_parent_shared_clean, v_clean2);
        let _ = push_op(
            &mut m,
            b_pc,
            Op::Return {
                value: Some(p_this),
            },
            false,
        );
    }

    let (f_mount_cb, b_mcb) = add_fn_in(&mut m, cid, "mount_children_cb", FunctionKind::Arrow, 5);
    let (create_a_iid, create_b_iid) = {
        let v_cap_this = push_op(
            &mut m,
            b_mcb,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                kind: LexEnvKind::Plain,
            },
            true,
        )
        .1;
        let v_cls_a = push_op(
            &mut m,
            b_mcb,
            Op::LoadModuleVar {
                index: 0,
                kind: ModuleVarKind::Local,
            },
            true,
        )
        .1;
        let v_cls_b = push_op(
            &mut m,
            b_mcb,
            Op::LoadModuleVar {
                index: 1,
                kind: ModuleVarKind::Local,
            },
            true,
        )
        .1;

        // `const childA = new ChildA();`
        // `childA.initParam("sharedParam", TAINT_SRC());`
        // `childA.updateParam("sharedParam", this.parentSharedClean);`
        // `childA.initParam("oneWayParam", this.parentOneWay);`
        // `childA.updateParam("bridgedParam", { secret: TAINT_SRC(), safe: "ok" });`
        // `ViewV2.create(childA);`
        let (_, child_a) = call_new(&mut m, b_mcb, v_cls_a, Vec::new());
        let k_sh_a = load_str(&mut m, b_mcb, "sharedParam");
        let v_t_sh = call_source(&mut m, b_mcb);
        let _ = call_method(
            &mut m,
            b_mcb,
            child_a,
            s_init_param,
            vec![k_sh_a, v_t_sh],
            false,
        );
        let v_p_sh_clean = load_prop(&mut m, b_mcb, v_cap_this, s_parent_shared_clean);
        let _ = call_method(
            &mut m,
            b_mcb,
            child_a,
            s_update_param,
            vec![k_sh_a, v_p_sh_clean],
            false,
        );
        let k_ow_a = load_str(&mut m, b_mcb, "oneWayParam");
        let v_p_ow = load_prop(&mut m, b_mcb, v_cap_this, s_parent_one_way);
        let _ = call_method(
            &mut m,
            b_mcb,
            child_a,
            s_init_param,
            vec![k_ow_a, v_p_ow],
            false,
        );
        let (_, obj_a) = alloc_empty_obj(&mut m, b_mcb);
        let v_t_obj = call_source(&mut m, b_mcb);
        let v_ok_obj = load_str(&mut m, b_mcb, "ok");
        store_prop(&mut m, b_mcb, obj_a, s_secret, v_t_obj);
        store_prop(&mut m, b_mcb, obj_a, s_safe, v_ok_obj);
        let k_br_a = load_str(&mut m, b_mcb, "bridgedParam");
        let _ = call_method(
            &mut m,
            b_mcb,
            child_a,
            s_update_param,
            vec![k_br_a, obj_a],
            false,
        );
        let g_v2 = get_global(&mut m, b_mcb, s_view_v2);
        let (ca_iid, _) = call_method(&mut m, b_mcb, g_v2, s_create, vec![child_a], false);

        // `const childB = new ChildB();`
        // `childB.initParam("sharedParam", "clean");`
        // `childB.updateParam("bridgedParam", { secret: "clean", safe: "ok" });`
        // `ViewV2.create(childB);`
        let (_, child_b) = call_new(&mut m, b_mcb, v_cls_b, Vec::new());
        let k_sh_b = load_str(&mut m, b_mcb, "sharedParam");
        let v_clean_b = load_str(&mut m, b_mcb, "clean");
        let _ = call_method(
            &mut m,
            b_mcb,
            child_b,
            s_init_param,
            vec![k_sh_b, v_clean_b],
            false,
        );
        let (_, obj_b) = alloc_empty_obj(&mut m, b_mcb);
        let v_clean_sec = load_str(&mut m, b_mcb, "clean");
        let v_clean_safe = load_str(&mut m, b_mcb, "ok");
        store_prop(&mut m, b_mcb, obj_b, s_secret, v_clean_sec);
        store_prop(&mut m, b_mcb, obj_b, s_safe, v_clean_safe);
        let k_br_b = load_str(&mut m, b_mcb, "bridgedParam");
        let _ = call_method(
            &mut m,
            b_mcb,
            child_b,
            s_update_param,
            vec![k_br_b, obj_b],
            false,
        );
        let (cb_iid, _) = call_method(&mut m, b_mcb, g_v2, s_create, vec![child_b], false);
        ret_none(&mut m, b_mcb);
        (ca_iid, cb_iid)
    };

    let (f_p_ren, b_pr) = add_fn_in(
        &mut m,
        cid,
        "Parent_initialRender",
        FunctionKind::Function,
        3,
    );
    {
        let p_this = m.functions[f_p_ren.index()].params[2];
        let _ = push_op(
            &mut m,
            b_pr,
            Op::NewLexEnv {
                parent: EnvBase::Current,
                num_vars: 1,
                kind: LexEnvKind::Plain,
            },
            true,
        );
        let _ = push_op(
            &mut m,
            b_pr,
            Op::PutLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                value: p_this,
                kind: LexEnvKind::Plain,
            },
            false,
        );
        let cb_mount = define_func_val(&mut m, b_pr, f_mount_cb);
        let _ = call_method(&mut m, b_pr, p_this, s_obs_comp2, vec![cb_mount], false);

        let r_p_ow = load_prop(&mut m, b_pr, p_this, s_parent_one_way);
        call_sink(&mut m, b_pr, s_sink_parent_rev, r_p_ow);
        let r_p_sh = load_prop(&mut m, b_pr, p_this, s_parent_shared_clean);
        call_sink(&mut m, b_pr, s_sink_parent_shared_rev, r_p_sh);
        ret_none(&mut m, b_pr);
    }

    // `func_main_0`: define & decorate `ChildA`, `ChildB`, and `ParentV2`
    let (_, b_main) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    let v_undef = load_undef(&mut m, b_main);
    let g_view_v2 = get_global(&mut m, b_main, s_view_v2);
    let fn_param = get_global(&mut m, b_main, s_param);
    let fn_monitor = get_global(&mut m, b_main, s_monitor);
    let fn_comp_v2 = get_global(&mut m, b_main, s_comp_v2);

    let (_, cls_a_raw) = define_class_with_members(
        &mut m,
        b_main,
        f_a_ctor,
        Some(g_view_v2),
        &[
            ("bridgedParam", f_a_get_bridged, LitMethodKind::Getter),
            ("onShared", f_a_mon, LitMethodKind::Method),
            ("initialRender", f_a_ren, LitMethodKind::Method),
        ],
    );
    let proto_a = load_prop(&mut m, b_main, cls_a_raw, s_prototype);
    for pname in ["sharedParam", "bridgedParam", "oneWayParam"] {
        let kp = load_str(&mut m, b_main, pname);
        let _ = call_direct(&mut m, b_main, fn_param, vec![proto_a, kp], false);
    }
    let k_sh_mon = load_str(&mut m, b_main, "sharedParam");
    let (_, mon_fac_a) = call_direct(&mut m, b_main, fn_monitor, vec![k_sh_mon], true);
    let k_on_shared = load_str(&mut m, b_main, "onShared");
    let _ = call_direct(
        &mut m,
        b_main,
        mon_fac_a,
        vec![proto_a, k_on_shared, v_undef],
        false,
    );
    let (_, cls_a_dec) = call_direct(&mut m, b_main, fn_comp_v2, vec![cls_a_raw], true);
    let _ = push_op(
        &mut m,
        b_main,
        Op::StoreModuleVar {
            index: 0,
            value: cls_a_dec,
        },
        false,
    );

    let (_, cls_b_raw) = define_class_with_members(
        &mut m,
        b_main,
        f_b_ctor,
        Some(g_view_v2),
        &[
            ("bridgedParam", f_b_get_bridged, LitMethodKind::Getter),
            ("onShared", f_b_mon, LitMethodKind::Method),
            ("initialRender", f_b_ren, LitMethodKind::Method),
        ],
    );
    let proto_b = load_prop(&mut m, b_main, cls_b_raw, s_prototype);
    for pname in ["sharedParam", "bridgedParam"] {
        let kp = load_str(&mut m, b_main, pname);
        let _ = call_direct(&mut m, b_main, fn_param, vec![proto_b, kp], false);
    }
    let (_, mon_fac_b) = call_direct(&mut m, b_main, fn_monitor, vec![k_sh_mon], true);
    let _ = call_direct(
        &mut m,
        b_main,
        mon_fac_b,
        vec![proto_b, k_on_shared, v_undef],
        false,
    );
    let (_, cls_b_dec) = call_direct(&mut m, b_main, fn_comp_v2, vec![cls_b_raw], true);
    let _ = push_op(
        &mut m,
        b_main,
        Op::StoreModuleVar {
            index: 1,
            value: cls_b_dec,
        },
        false,
    );

    let (_, cls_p_raw) = define_class_with_members(
        &mut m,
        b_main,
        f_p_ctor,
        Some(g_view_v2),
        &[("initialRender", f_p_ren, LitMethodKind::Method)],
    );
    let fn_entry = get_global(&mut m, b_main, s_entry);
    let (_, entry_opts) = alloc_empty_obj(&mut m, b_main);
    let (_, entry_dec) = call_direct(&mut m, b_main, fn_entry, vec![entry_opts], true);
    let (_, cls_p_c) = call_direct(&mut m, b_main, fn_comp_v2, vec![cls_p_raw], true);
    let _ = call_direct(&mut m, b_main, entry_dec, vec![cls_p_c], true);
    ret_none(&mut m, b_main);

    let s_e_a = m.sym.intern("ChildA");
    let s_e_b = m.sym.intern("ChildB");
    if let Some(rec) = m.module_record_mut(erek_ir::ModuleRecordId::new(0))
        && let ModuleRecordKind::Esm(esm) = &mut rec.kind
    {
        esm.exports.push(ExportDecl::Local {
            local_name: s_e_a,
            export_name: s_e_a,
        });
        esm.exports.push(ExportDecl::Local {
            local_name: s_e_b,
            export_name: s_e_b,
        });
    }

    let mut cfg = ohos_default_taint_cfg();
    cfg.lifecycle_harness = true;
    cfg.sources = vec![SourceSpec::CallReturn {
        name: "TAINT_SRC".into(),
    }];
    for sink_name in [
        "sink_child_a_shared",
        "sink_child_a_bridged_sec",
        "sink_child_a_bridged_safe",
        "sink_child_a_mon",
        "sink_child_a_oneway_local",
        "sink_child_b_shared",
        "sink_child_b_bridged_sec",
        "sink_child_b_mon",
        "sink_parent_reverse",
        "sink_parent_shared_reverse",
    ] {
        cfg.sinks.push(SinkSpec::Call {
            name: sink_name.into(),
        });
    }

    // Verify `ViewV2.create(...)` attaches ZERO `GapCallGraph` / `render_closure_calls` edges
    // while still registering in `view_create_calls` (`is_non_escaping_view_call`).
    {
        let (aug, hfid) = synth_cloned(&m, None).expect("synthesize harness");
        let links = ModuleLinkTable::build_with_policy(&aug, Some(hfid), OHOS_SPECIFIER_POLICY);
        let reactive = std::sync::Arc::new(build_ohos_reactive_index(&aug, &links));
        let base_cg = CallGraph::build_with_reactive(&aug, &links, &reactive);
        let pta_cfg = PtaConfig {
            harness_func: Some(hfid),
            reactive_model: Some(reactive),
            canary_policy: OHOS_CHANNEL_CANARY_POLICY,
            ..PtaConfig::default()
        };
        let (cg, tables, stats) =
            analyze_with_links_and_roots(&aug, &links, &base_cg, &pta_cfg, None).into_parts();
        let oracle = Oracle::rung2(Rung2AliasOracle::new(&aug, tables, stats));
        let reg = SummaryRegistry::with_builtins_and_platform(Some(ohos_platform_model()));
        let prob = TaintProblem::new_with_harness(&aug, links, &cg, oracle, &reg, &cfg, Some(hfid));
        assert!(
            prob.reactive().view_create_calls.contains(&create_a_iid)
                && prob.reactive().view_create_calls.contains(&create_b_iid),
            "ViewV2.create sites must still register in view_create_calls"
        );
        assert!(
            !prob.gap_edges().contains_key(&create_a_iid)
                && !prob.gap_edges().contains_key(&create_b_iid)
                && !prob
                    .reactive()
                    .render_closure_calls
                    .contains_key(&create_a_iid)
                && !prob
                    .reactive()
                    .render_closure_calls
                    .contains_key(&create_b_iid),
            "ViewV2.create must NOT attach inline lifecycle/render/monitor GapCallGraph edges"
        );
    }

    let rep = run_taint(&m, &cfg);
    let sinks = hit_sinks(&rep);

    assert!(
        sinks.contains("sink_child_a_shared"),
        "expected ChildA @Param sharedParam hit: {sinks:?}"
    );
    assert!(
        sinks.contains("sink_child_a_bridged_sec"),
        "expected ChildA bridged @Param __ob_bridgedParam.secret hit via updateParam: {sinks:?}"
    );
    assert!(
        sinks.contains("sink_child_a_mon"),
        "expected ChildA @Monitor(\"sharedParam\") hit: {sinks:?}"
    );
    assert!(
        sinks.contains("sink_child_a_oneway_local"),
        "expected ChildA local mutation read to hit inside ChildA: {sinks:?}"
    );

    assert!(
        !sinks.contains("sink_child_a_bridged_safe"),
        "ChildA bridged @Param clean sibling field must stay untainted: {sinks:?}"
    );
    assert!(
        !sinks.contains("sink_child_b_shared"),
        "sibling ChildB with identical @Param name \"sharedParam\" must NOT cross-bleed from ChildA: {sinks:?}"
    );
    assert!(
        !sinks.contains("sink_child_b_bridged_sec"),
        "sibling ChildB with identical bridged @Param name \"bridgedParam\" must NOT cross-bleed from ChildA: {sinks:?}"
    );
    assert!(
        !sinks.contains("sink_child_b_mon"),
        "sibling ChildB @Monitor(\"sharedParam\") must NOT cross-bleed from ChildA: {sinks:?}"
    );
    assert!(
        !sinks.contains("sink_parent_reverse"),
        "ChildA mutating @Param oneWayParam must NOT reverse-propagate back to ParentV2: {sinks:?}"
    );
    assert!(
        !sinks.contains("sink_parent_shared_reverse"),
        "ChildA mutating @Param sharedParam must NOT reverse-propagate back to ParentV2: {sinks:?}"
    );
}

#[test]
fn app_storage_v1_and_v2_domains_are_disjoint_including_dynamic_writes_and_composite_bind_channels()
{
    use erek_analysis::bridge::AnalysisPlatform;
    use erek_analysis::callgraph::{ChannelDomain, ChannelRegistry};
    use erek_model_ohos::{
        OHOS_APP_STORAGE_CHANNEL, OHOS_APP_STORAGE_V2_CHANNEL, OHOS_LOCAL_STORAGE_CHANNEL,
    };
    use erek_taint::platform::CompositePlatform;

    #[derive(Clone, Copy, Debug)]
    struct DummyGuestSlotsModel;
    impl AnalysisPlatform for DummyGuestSlotsModel {}
    impl TaintPlatformModel for DummyGuestSlotsModel {
        fn bind_channels(
            &self,
            registry: &mut ChannelRegistry,
        ) -> Option<std::sync::Arc<dyn TaintPlatformModel>> {
            let mut next = registry.clone();
            let _ = next.register("guest.slot0")?;
            let _ = next.register("guest.slot1")?;
            *registry = next;
            Some(std::sync::Arc::new(*self))
        }
    }

    let (mut m, cid) = new_single_record_module();

    let s_app_v1 = m.sym.intern("AppStorage");
    let s_app_v2 = m.sym.intern("AppStorageV2");
    let s_set_or_create = m.sym.intern("setOrCreate");
    let s_get = m.sym.intern("get");
    let s_connect = m.sym.intern("connect");
    let s_dyn_v1_key = m.sym.intern("DYN_V1_KEY");
    let s_dyn_v1_read = m.sym.intern("DYN_V1_READ_KEY");
    let s_v1_field = m.sym.intern("v1Field");
    let s_v2_secret = m.sym.intern("v2Secret");
    let s_v2_safe = m.sym.intern("v2Safe");

    let s_sink_v1_self = m.sym.intern("sink_v1_self");
    let s_sink_v1_to_v2_bleed = m.sym.intern("sink_v1_to_v2_bleed");
    let s_sink_v2_self_sec = m.sym.intern("sink_v2_self_sec");
    let s_sink_v2_self_safe = m.sym.intern("sink_v2_self_safe");
    let s_sink_v2_to_v1_bleed = m.sym.intern("sink_v2_to_v1_bleed");
    let s_sink_v2_to_v1_dyn_bleed = m.sym.intern("sink_v2_to_v1_dyn_bleed");

    let (f_clean_v2_ctor, b_cv2) =
        add_fn_in(&mut m, cid, "CleanV2Store", FunctionKind::Constructor, 3);
    {
        let p_this = m.functions[f_clean_v2_ctor.index()].params[2];
        let _ = push_op(
            &mut m,
            b_cv2,
            Op::Return {
                value: Some(p_this),
            },
            false,
        );
    }
    let (f_tainted_v2_ctor, b_tv2) =
        add_fn_in(&mut m, cid, "TaintedV2Store", FunctionKind::Constructor, 3);
    {
        let p_this = m.functions[f_tainted_v2_ctor.index()].params[2];
        let _ = push_op(
            &mut m,
            b_tv2,
            Op::Return {
                value: Some(p_this),
            },
            false,
        );
    }
    let (f_v2_dc, b_v2dc) = add_fn_in(&mut m, cid, "tainted_v2_dc", FunctionKind::Arrow, 3);
    {
        let (_, obj) = alloc_empty_obj(&mut m, b_v2dc);
        let t = call_source(&mut m, b_v2dc);
        let ok = load_str(&mut m, b_v2dc, "ok");
        store_prop(&mut m, b_v2dc, obj, s_v2_secret, t);
        store_prop(&mut m, b_v2dc, obj, s_v2_safe, ok);
        let _ = push_op(&mut m, b_v2dc, Op::Return { value: Some(obj) }, false);
    }

    let (_, b_main) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    let (_, clean_v2_cls) = define_class_with_members(&mut m, b_main, f_clean_v2_ctor, None, &[]);
    let (_, tainted_v2_cls) =
        define_class_with_members(&mut m, b_main, f_tainted_v2_ctor, None, &[]);

    // 1. V1 `AppStorage.setOrCreate("shared_k", { v1Field: TAINT_SRC() })` AND
    //    dynamic V1 `AppStorage.setOrCreate(DYN_V1_KEY, { v1Field: TAINT_SRC() })`.
    let v_app1 = get_global(&mut m, b_main, s_app_v1);
    let k_shared_1 = load_str(&mut m, b_main, "shared_k");
    let (_, v1_obj1) = alloc_empty_obj(&mut m, b_main);
    let t_v1_1 = call_source(&mut m, b_main);
    store_prop(&mut m, b_main, v1_obj1, s_v1_field, t_v1_1);
    let _ = call_method(
        &mut m,
        b_main,
        v_app1,
        s_set_or_create,
        vec![k_shared_1, v1_obj1],
        false,
    );

    let v_dyn_k = get_global(&mut m, b_main, s_dyn_v1_key);
    let (_, v1_obj2) = alloc_empty_obj(&mut m, b_main);
    let t_v1_2 = call_source(&mut m, b_main);
    store_prop(&mut m, b_main, v1_obj2, s_v1_field, t_v1_2);
    let _ = call_method(
        &mut m,
        b_main,
        v_app1,
        s_set_or_create,
        vec![v_dyn_k, v1_obj2],
        false,
    );

    // V1 read of `"shared_k"` MUST hit; V2 `AppStorageV2.connect(CleanV2Store, "shared_k")` MUST NOT!
    let k_shared_r1 = load_str(&mut m, b_main, "shared_k");
    let (_, r_v1_self) = call_method(&mut m, b_main, v_app1, s_get, vec![k_shared_r1], true);
    let r_v1_f = load_prop(&mut m, b_main, r_v1_self, s_v1_field);
    call_sink(&mut m, b_main, s_sink_v1_self, r_v1_f);

    let v_app2 = get_global(&mut m, b_main, s_app_v2);
    let k_shared_r2 = load_str(&mut m, b_main, "shared_k");
    let (_, r_v2_from_v1) = call_method(
        &mut m,
        b_main,
        v_app2,
        s_connect,
        vec![clean_v2_cls, k_shared_r2],
        true,
    );
    let r_v2_bleed_f = load_prop(&mut m, b_main, r_v2_from_v1, s_v1_field);
    call_sink(&mut m, b_main, s_sink_v1_to_v2_bleed, r_v2_bleed_f);

    // 2. V2 `AppStorageV2.connect(TaintedV2Store, "v2_shared_k", tainted_v2_dc)`:
    //    V2 reader MUST hit `v2Secret` (not `v2Safe`); V1 `AppStorage.get("v2_shared_k")` and
    //    `AppStorage.get(DYN_V1_READ_KEY)` MUST NOT hit `v2Secret`!
    let k_v2_sh_w = load_str(&mut m, b_main, "v2_shared_k");
    let cb_v2_dc = define_func_val(&mut m, b_main, f_v2_dc);
    let _ = call_method(
        &mut m,
        b_main,
        v_app2,
        s_connect,
        vec![tainted_v2_cls, k_v2_sh_w, cb_v2_dc],
        true,
    );

    let k_v2_sh_r = load_str(&mut m, b_main, "v2_shared_k");
    let (_, r_v2_self) = call_method(
        &mut m,
        b_main,
        v_app2,
        s_connect,
        vec![tainted_v2_cls, k_v2_sh_r],
        true,
    );
    let r_v2_sec = load_prop(&mut m, b_main, r_v2_self, s_v2_secret);
    let r_v2_safe = load_prop(&mut m, b_main, r_v2_self, s_v2_safe);
    call_sink(&mut m, b_main, s_sink_v2_self_sec, r_v2_sec);
    call_sink(&mut m, b_main, s_sink_v2_self_safe, r_v2_safe);

    let k_v1_from_v2 = load_str(&mut m, b_main, "v2_shared_k");
    let (_, r_v1_from_v2) = call_method(&mut m, b_main, v_app1, s_get, vec![k_v1_from_v2], true);
    let r_v1_bleed_sec = load_prop(&mut m, b_main, r_v1_from_v2, s_v2_secret);
    call_sink(&mut m, b_main, s_sink_v2_to_v1_bleed, r_v1_bleed_sec);

    let v_dyn_r = get_global(&mut m, b_main, s_dyn_v1_read);
    let (_, r_v1_dyn) = call_method(&mut m, b_main, v_app1, s_get, vec![v_dyn_r], true);
    let r_v1_dyn_bleed = load_prop(&mut m, b_main, r_v1_dyn, s_v2_secret);
    call_sink(&mut m, b_main, s_sink_v2_to_v1_dyn_bleed, r_v1_dyn_bleed);
    ret_none(&mut m, b_main);

    let make_cfg = |model_opt: Option<std::sync::Arc<dyn TaintPlatformModel>>| {
        let mut cfg = ohos_default_taint_cfg();
        if let Some(pm) = model_opt {
            cfg.platform_model = Some(pm);
        }
        cfg.sources = vec![SourceSpec::CallReturn {
            name: "TAINT_SRC".into(),
        }];
        for s in [
            "sink_v1_self",
            "sink_v1_to_v2_bleed",
            "sink_v2_self_sec",
            "sink_v2_self_safe",
            "sink_v2_to_v1_bleed",
            "sink_v2_to_v1_dyn_bleed",
        ] {
            cfg.sinks.push(SinkSpec::Call { name: s.into() });
        }
        cfg
    };

    // Standalone `OhosPlatformModel`:
    let rep_standalone = run_taint(&m, &make_cfg(None));
    let sinks_standalone = hit_sinks(&rep_standalone);
    assert!(
        sinks_standalone.contains("sink_v1_self"),
        "expected V1 AppStorage -> V1 AppStorage hit: {sinks_standalone:?}"
    );
    assert!(
        sinks_standalone.contains("sink_v2_self_sec"),
        "expected V2 AppStorageV2.connect -> AppStorageV2.connect hit: {sinks_standalone:?}"
    );
    assert!(
        !sinks_standalone.contains("sink_v2_self_safe"),
        "clean field on V2 store must stay untainted: {sinks_standalone:?}"
    );
    assert!(
        !sinks_standalone.contains("sink_v1_to_v2_bleed"),
        "V1 AppStorage (const + dynamic key) must NOT bleed into V2 AppStorageV2.connect: {sinks_standalone:?}"
    );
    assert!(
        !sinks_standalone.contains("sink_v2_to_v1_bleed"),
        "V2 AppStorageV2.connect must NOT bleed into V1 AppStorage.get(\"v2_shared_k\"): {sinks_standalone:?}"
    );
    assert!(
        !sinks_standalone.contains("sink_v2_to_v1_dyn_bleed"),
        "V2 AppStorageV2.connect must NOT bleed into dynamic V1 AppStorage.get(dynKey): {sinks_standalone:?}"
    );

    // 1) Host-first `CompositePlatform([ohos, guest])` (`ADR-27` 4-domain layout:
    //    `0..1` = OHOS V1/Local, `2..3` = guest channels, V2 isolated at top slot `15`):
    let comp_host_first = CompositePlatform::new(vec![
        ohos_platform_model(),
        std::sync::Arc::new(DummyGuestSlotsModel),
    ]);
    assert_eq!(comp_host_first.channel_registry().len(), 4);
    assert_eq!(
        comp_host_first
            .channel_registry()
            .lookup(OHOS_APP_STORAGE_CHANNEL),
        Some(ChannelDomain::DOMAIN_0)
    );
    assert_eq!(
        comp_host_first
            .channel_registry()
            .lookup(OHOS_LOCAL_STORAGE_CHANNEL),
        Some(ChannelDomain::DOMAIN_1)
    );
    assert_eq!(
        comp_host_first.channel_registry().lookup("guest.slot0"),
        Some(ChannelDomain::DOMAIN_2)
    );
    assert_eq!(
        comp_host_first.channel_registry().lookup("guest.slot1"),
        Some(ChannelDomain::DOMAIN_3)
    );
    assert_eq!(
        comp_host_first
            .channel_registry()
            .lookup(OHOS_APP_STORAGE_V2_CHANNEL),
        None
    );
    let rep_host_first = run_taint(&m, &make_cfg(Some(std::sync::Arc::new(comp_host_first))));
    assert_eq!(
        hit_sinks(&rep_host_first),
        sinks_standalone,
        "Host-first CompositePlatform must preserve ADR-27 0..3 layout and disjoint V1/V2 taint"
    );

    // 2) Shifted `CompositePlatform([guest, ohos])` (`DOMAIN_0..1` claimed by guest,
    //    `DOMAIN_2..3` allocated to OHOS V1/Local, V2 isolated at top slot `15`):
    let comp = CompositePlatform::new(vec![
        std::sync::Arc::new(DummyGuestSlotsModel),
        ohos_platform_model(),
    ]);
    assert_eq!(comp.channel_registry().len(), 4);
    assert_eq!(
        comp.channel_registry().lookup(OHOS_APP_STORAGE_CHANNEL),
        Some(ChannelDomain::DOMAIN_2)
    );
    assert_eq!(
        comp.channel_registry().lookup(OHOS_LOCAL_STORAGE_CHANNEL),
        Some(ChannelDomain::DOMAIN_3)
    );
    assert_eq!(
        comp.channel_registry().lookup(OHOS_APP_STORAGE_V2_CHANNEL),
        None
    );
    let rep_comp = run_taint(&m, &make_cfg(Some(std::sync::Arc::new(comp))));
    assert_eq!(
        hit_sinks(&rep_comp),
        sinks_standalone,
        "CompositePlatform shifted channel domains must produce identical disjoint V1/V2 taint results"
    );
}

#[test]
fn dynamic_provider_alias_does_not_bleed_into_unrelated_component_v2_param() {
    let (mut m, cid) = new_single_record_module();

    let s_view_v2 = m.sym.intern("ViewV2");
    let s_comp_v2 = m.sym.intern("ComponentV2");
    let s_entry = m.sym.intern("Entry");
    let s_provider = m.sym.intern("Provider");
    let s_consumer = m.sym.intern("Consumer");
    let s_param = m.sym.intern("Param");
    let s_proto = m.sym.intern("prototype");
    let s_init_param = m.sym.intern("initParam");
    let s_create = m.sym.intern("create");
    let s_obs_comp2 = m.sym.intern("observeComponentCreation2");
    let s_dyn_key = m.sym.intern("DYN_PROVIDER_KEY");

    let s_dyn_prov = m.sym.intern("dynProv");
    let s_p = m.sym.intern("p");
    let s_cons = m.sym.intern("cons");
    let s_sink_clean_param = m.sym.intern("sink_clean_child_param");
    let s_sink_tainted_param = m.sym.intern("sink_tainted_child_param");
    let s_sink_dyn_consumer = m.sym.intern("sink_dyn_consumer");

    // 1. `CleanParamChild`: `@ComponentV2` with `@Param p` (receives only `"clean"`).
    let (f_clean_ctor, b_cc) =
        add_fn_in(&mut m, cid, "CleanParamChild", FunctionKind::Constructor, 5);
    {
        let p_this = m.functions[f_clean_ctor.index()].params[2];
        let _ = push_op(
            &mut m,
            b_cc,
            Op::Return {
                value: Some(p_this),
            },
            false,
        );
    }
    let (f_clean_ren, b_cr) = add_fn_in(
        &mut m,
        cid,
        "CleanParamChild_render",
        FunctionKind::Function,
        3,
    );
    {
        let p_this = m.functions[f_clean_ren.index()].params[2];
        let vp = load_prop(&mut m, b_cr, p_this, s_p);
        call_sink(&mut m, b_cr, s_sink_clean_param, vp);
        ret_none(&mut m, b_cr);
    }

    // 2. `TaintedParamChild`: `@ComponentV2` with `@Param p` (receives `TAINT_SRC()`)
    //    and `@Consumer("fixedKey") cons` (matched by dynamic `@Provider(DYN_KEY)`).
    let (f_taint_ctor, b_tc) = add_fn_in(
        &mut m,
        cid,
        "TaintedParamChild",
        FunctionKind::Constructor,
        5,
    );
    {
        let p_this = m.functions[f_taint_ctor.index()].params[2];
        let _ = push_op(
            &mut m,
            b_tc,
            Op::Return {
                value: Some(p_this),
            },
            false,
        );
    }
    let (f_taint_ren, b_tr) = add_fn_in(
        &mut m,
        cid,
        "TaintedParamChild_render",
        FunctionKind::Function,
        3,
    );
    {
        let p_this = m.functions[f_taint_ren.index()].params[2];
        let vp = load_prop(&mut m, b_tr, p_this, s_p);
        call_sink(&mut m, b_tr, s_sink_tainted_param, vp);
        let vc = load_prop(&mut m, b_tr, p_this, s_cons);
        call_sink(&mut m, b_tr, s_sink_dyn_consumer, vc);
        ret_none(&mut m, b_tr);
    }

    // 3. `ParentRoot`: writes `this.dynProv = TAINT_SRC()` on `@Provider(DYN_PROVIDER_KEY)`,
    //    mounts `CleanParamChild` with `initParam("p", "clean")`, and mounts
    //    `TaintedParamChild` with `initParam("p", TAINT_SRC())`.
    let (f_mount_cb, b_mcb) = add_fn_in(&mut m, cid, "mount_cb", FunctionKind::Arrow, 5);
    {
        let cls_clean = push_op(
            &mut m,
            b_mcb,
            Op::LoadModuleVar {
                index: 0,
                kind: ModuleVarKind::Local,
            },
            true,
        )
        .1;
        let cls_taint = push_op(
            &mut m,
            b_mcb,
            Op::LoadModuleVar {
                index: 1,
                kind: ModuleVarKind::Local,
            },
            true,
        )
        .1;
        let (_, c_clean) = call_new(&mut m, b_mcb, cls_clean, Vec::new());
        let kp1 = load_str(&mut m, b_mcb, "p");
        let v_ok = load_str(&mut m, b_mcb, "clean");
        let _ = call_method(&mut m, b_mcb, c_clean, s_init_param, vec![kp1, v_ok], false);
        let g_vv2 = get_global(&mut m, b_mcb, s_view_v2);
        let _ = call_method(&mut m, b_mcb, g_vv2, s_create, vec![c_clean], false);

        let (_, c_taint) = call_new(&mut m, b_mcb, cls_taint, Vec::new());
        let kp2 = load_str(&mut m, b_mcb, "p");
        let v_src = call_source(&mut m, b_mcb);
        let _ = call_method(
            &mut m,
            b_mcb,
            c_taint,
            s_init_param,
            vec![kp2, v_src],
            false,
        );
        let _ = call_method(&mut m, b_mcb, g_vv2, s_create, vec![c_taint], false);
        ret_none(&mut m, b_mcb);
    }

    let (f_root_ctor, b_rc) = add_fn_in(&mut m, cid, "ParentRoot", FunctionKind::Constructor, 5);
    {
        let p_this = m.functions[f_root_ctor.index()].params[2];
        let v_t = call_source(&mut m, b_rc);
        store_prop(&mut m, b_rc, p_this, s_dyn_prov, v_t);
        let _ = push_op(
            &mut m,
            b_rc,
            Op::Return {
                value: Some(p_this),
            },
            false,
        );
    }
    let (f_root_ren, b_rr) = add_fn_in(&mut m, cid, "ParentRoot_render", FunctionKind::Function, 3);
    {
        let p_this = m.functions[f_root_ren.index()].params[2];
        let cb = define_func_val(&mut m, b_rr, f_mount_cb);
        let _ = call_method(&mut m, b_rr, p_this, s_obs_comp2, vec![cb], false);
        ret_none(&mut m, b_rr);
    }

    let (_, b_main) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    {
        let g_vv2 = get_global(&mut m, b_main, s_view_v2);
        let fn_comp_v2 = get_global(&mut m, b_main, s_comp_v2);
        let fn_entry = get_global(&mut m, b_main, s_entry);
        let fn_provider = get_global(&mut m, b_main, s_provider);
        let fn_consumer = get_global(&mut m, b_main, s_consumer);
        let fn_param = get_global(&mut m, b_main, s_param);

        let (_, clean_raw) = define_class_with_members(
            &mut m,
            b_main,
            f_clean_ctor,
            Some(g_vv2),
            &[("initialRender", f_clean_ren, LitMethodKind::Method)],
        );
        let clean_proto = load_prop(&mut m, b_main, clean_raw, s_proto);
        let kp_c = load_str(&mut m, b_main, "p");
        let _ = call_direct(&mut m, b_main, fn_param, vec![clean_proto, kp_c], false);
        let (_, clean_dec) = call_direct(&mut m, b_main, fn_comp_v2, vec![clean_raw], true);
        let _ = push_op(
            &mut m,
            b_main,
            Op::StoreModuleVar {
                index: 0,
                value: clean_dec,
            },
            false,
        );

        let (_, taint_raw) = define_class_with_members(
            &mut m,
            b_main,
            f_taint_ctor,
            Some(g_vv2),
            &[("initialRender", f_taint_ren, LitMethodKind::Method)],
        );
        let taint_proto = load_prop(&mut m, b_main, taint_raw, s_proto);
        let kp_t = load_str(&mut m, b_main, "p");
        let _ = call_direct(&mut m, b_main, fn_param, vec![taint_proto, kp_t], false);
        let k_fixed = load_str(&mut m, b_main, "fixedKey");
        let (_, cons_fac) = call_direct(&mut m, b_main, fn_consumer, vec![k_fixed], true);
        let k_cons_prop = load_str(&mut m, b_main, "cons");
        let _ = call_direct(
            &mut m,
            b_main,
            cons_fac,
            vec![taint_proto, k_cons_prop],
            false,
        );
        let (_, taint_dec) = call_direct(&mut m, b_main, fn_comp_v2, vec![taint_raw], true);
        let _ = push_op(
            &mut m,
            b_main,
            Op::StoreModuleVar {
                index: 1,
                value: taint_dec,
            },
            false,
        );

        let (_, root_raw) = define_class_with_members(
            &mut m,
            b_main,
            f_root_ctor,
            Some(g_vv2),
            &[("initialRender", f_root_ren, LitMethodKind::Method)],
        );
        let root_proto = load_prop(&mut m, b_main, root_raw, s_proto);
        let dyn_k = get_global(&mut m, b_main, s_dyn_key);
        let (_, prov_fac) = call_direct(&mut m, b_main, fn_provider, vec![dyn_k], true);
        let k_dprov = load_str(&mut m, b_main, "dynProv");
        let _ = call_direct(&mut m, b_main, prov_fac, vec![root_proto, k_dprov], false);
        let (_, root_c) = call_direct(&mut m, b_main, fn_comp_v2, vec![root_raw], true);
        let _ = call_direct(&mut m, b_main, fn_entry, vec![root_c], true);
        ret_none(&mut m, b_main);
    }

    let s_exp0 = m.sym.intern("CleanParamChild");
    let s_exp1 = m.sym.intern("TaintedParamChild");
    if let Some(rec) = m.module_record_mut(erek_ir::ModuleRecordId::new(0))
        && let ModuleRecordKind::Esm(esm) = &mut rec.kind
    {
        esm.exports.push(ExportDecl::Local {
            local_name: s_exp0,
            export_name: s_exp0,
        });
        esm.exports.push(ExportDecl::Local {
            local_name: s_exp1,
            export_name: s_exp1,
        });
    }

    let mut cfg = ohos_default_taint_cfg();
    cfg.sources = vec![SourceSpec::CallReturn {
        name: "TAINT_SRC".into(),
    }];
    for s in [
        "sink_clean_child_param",
        "sink_tainted_child_param",
        "sink_dyn_consumer",
    ] {
        cfg.sinks.push(SinkSpec::Call { name: s.into() });
    }
    let rep = run_taint(&m, &cfg);
    let sinks = hit_sinks(&rep);

    assert!(
        sinks.contains("sink_tainted_child_param"),
        "expected parent `<TaintedParamChild p={{tainted}} />` to flow to child `@Param p`: {sinks:?}"
    );
    assert!(
        sinks.contains("sink_dyn_consumer"),
        "dynamic `@Provider(dynKey)` must still reach `@Consumer`: {sinks:?}"
    );
    assert!(
        !sinks.contains("sink_clean_child_param"),
        "dynamic `@Provider(dynKey)` (`CONTEXT_ANY_SYM`) must NOT bleed into unrelated child `@Param`: {sinks:?}"
    );
}

#[test]
fn imonitor_formal_arg_value_now_and_before_propagate_on_observed_v2_and_component_v2() {
    use erek_analysis::bridge::AnalysisPlatform;

    let (mut m, cid) = new_single_record_module();

    let s_view_v2 = m.sym.intern("ViewV2");
    let s_comp_v2 = m.sym.intern("ComponentV2");
    let s_obs_v2 = m.sym.intern("ObservedV2");
    let s_entry = m.sym.intern("Entry");
    let s_monitor = m.sym.intern("Monitor");
    let s_param = m.sym.intern("Param");
    let s_proto = m.sym.intern("prototype");
    let s_update_param = m.sym.intern("updateParam");
    let s_create = m.sym.intern("create");
    let s_obs_comp2 = m.sym.intern("observeComponentCreation2");

    let s_value = m.sym.intern("value");
    let s_now = m.sym.intern("now");
    let s_before = m.sym.intern("before");
    let s_secret = m.sym.intern("secret");
    let s_ob_secret = m.sym.intern("__ob_secret");
    let s_benign = m.sym.intern("benign");

    let emit_sink = |m: &mut Module, bid: BlockId, sink_sym: Sym, arg: ValueId| {
        let f = get_global(m, bid, sink_sym);
        let _ = call_direct(m, bid, f, vec![arg], true);
    };

    let s_sink_obs_now = m.sym.intern("sink_obs_now");
    let s_sink_obs_named = m.sym.intern("sink_obs_named");
    let s_sink_obs_before = m.sym.intern("sink_obs_before");
    let s_sink_ctor_now = m.sym.intern("sink_ctor_now");
    let s_sink_obs_benign = m.sym.intern("sink_obs_benign_only");
    let s_sink_comp_local_now = m.sym.intern("sink_comp_local_now");
    let s_sink_comp_param_now = m.sym.intern("sink_comp_param_now");
    let s_sink_comp_benign_now = m.sym.intern("sink_comp_benign_only");
    let s_sink_comp_benign_this = m.sym.intern("sink_comp_benign_this");

    // 1. `@ObservedV2 class SecretVm`: `@Monitor("secret") onChange(m)` reads
    //    `m.value().now`, `m.value("secret").now`, and `m.value().before`.
    let (f_svm_ctor, b_sc) = add_fn_in(&mut m, cid, "SecretVm", FunctionKind::Constructor, 3);
    {
        let p_this = m.functions[f_svm_ctor.index()].params[2];
        let _ = push_op(
            &mut m,
            b_sc,
            Op::Return {
                value: Some(p_this),
            },
            false,
        );
    }
    let (f_svm_mon, b_smon) =
        add_fn_in(&mut m, cid, "SecretVm_onChange", FunctionKind::Function, 4);
    {
        let p_m = m.functions[f_svm_mon.index()].params[3];
        let (_, v_any) = call_method(&mut m, b_smon, p_m, s_value, Vec::new(), true);
        let v_now = load_prop(&mut m, b_smon, v_any, s_now);
        let v_bef = load_prop(&mut m, b_smon, v_any, s_before);
        emit_sink(&mut m, b_smon, s_sink_obs_now, v_now);
        emit_sink(&mut m, b_smon, s_sink_obs_before, v_bef);

        let k_sec = load_str(&mut m, b_smon, "secret");
        let (_, v_named) = call_method(&mut m, b_smon, p_m, s_value, vec![k_sec], true);
        let v_named_now = load_prop(&mut m, b_smon, v_named, s_now);
        emit_sink(&mut m, b_smon, s_sink_obs_named, v_named_now);
        ret_none(&mut m, b_smon);
    }

    // 2. `@ObservedV2 class CtorInitVm`: initializes `this.__ob_secret = TAINT_SRC()` in ctor.
    let (f_cvm_ctor, b_cvc) = add_fn_in(&mut m, cid, "CtorInitVm", FunctionKind::Constructor, 3);
    {
        let p_this = m.functions[f_cvm_ctor.index()].params[2];
        let vt = call_source(&mut m, b_cvc);
        store_prop(&mut m, b_cvc, p_this, s_ob_secret, vt);
        let _ = push_op(
            &mut m,
            b_cvc,
            Op::Return {
                value: Some(p_this),
            },
            false,
        );
    }
    let (f_cvm_mon, b_cvmon) = add_fn_in(
        &mut m,
        cid,
        "CtorInitVm_onChange",
        FunctionKind::Function,
        4,
    );
    {
        let p_m = m.functions[f_cvm_mon.index()].params[3];
        let (_, v_val) = call_method(&mut m, b_cvmon, p_m, s_value, Vec::new(), true);
        let v_now = load_prop(&mut m, b_cvmon, v_val, s_now);
        emit_sink(&mut m, b_cvmon, s_sink_ctor_now, v_now);
        ret_none(&mut m, b_cvmon);
    }

    // 3. `@ObservedV2 class BenignOnlyVm`: only `.benign = TAINT_SRC()` is mutated;
    //    `@Monitor("secret") onSecret(m)` must NOT fire!
    let (f_bvm_ctor, b_bvc) = add_fn_in(&mut m, cid, "BenignOnlyVm", FunctionKind::Constructor, 3);
    {
        let p_this = m.functions[f_bvm_ctor.index()].params[2];
        let _ = push_op(
            &mut m,
            b_bvc,
            Op::Return {
                value: Some(p_this),
            },
            false,
        );
    }
    let (f_bvm_mon, b_bvmon) = add_fn_in(
        &mut m,
        cid,
        "BenignOnlyVm_onSecret",
        FunctionKind::Function,
        4,
    );
    {
        let p_m = m.functions[f_bvm_mon.index()].params[3];
        let (_, v_val) = call_method(&mut m, b_bvmon, p_m, s_value, Vec::new(), true);
        let v_now = load_prop(&mut m, b_bvmon, v_val, s_now);
        emit_sink(&mut m, b_bvmon, s_sink_obs_benign, v_now);
        ret_none(&mut m, b_bvmon);
    }

    // 4. `@ComponentV2 class ChildParamMonV2`: `@Param paramSecret` watched by
    //    `@Monitor("paramSecret") onParamChange(m) { sink_comp_param_now(m.value().now); }`
    let (f_cpm_ctor, b_cpm_c) =
        add_fn_in(&mut m, cid, "ChildParamMonV2", FunctionKind::Constructor, 5);
    {
        let p_this = m.functions[f_cpm_ctor.index()].params[2];
        let _ = push_op(
            &mut m,
            b_cpm_c,
            Op::Return {
                value: Some(p_this),
            },
            false,
        );
    }
    let (f_cpm_mon, b_cpm_mon) = add_fn_in(
        &mut m,
        cid,
        "ChildParamMonV2_onParamChange",
        FunctionKind::Function,
        4,
    );
    {
        let p_m = m.functions[f_cpm_mon.index()].params[3];
        let (_, v_val) = call_method(&mut m, b_cpm_mon, p_m, s_value, Vec::new(), true);
        let v_now = load_prop(&mut m, b_cpm_mon, v_val, s_now);
        emit_sink(&mut m, b_cpm_mon, s_sink_comp_param_now, v_now);
        ret_none(&mut m, b_cpm_mon);
    }
    let (f_cpm_ren, b_cpm_r) = add_fn_in(
        &mut m,
        cid,
        "ChildParamMonV2_render",
        FunctionKind::Function,
        3,
    );
    {
        ret_none(&mut m, b_cpm_r);
    }

    // 5. `@Entry @ComponentV2 class BenignCompV2`: mutates `this.benign = TAINT_SRC()`,
    //    while `@Monitor("secret") onSecret(m)` watches untouched `secret`.
    let (f_bc_ctor, b_bc_c) = add_fn_in(&mut m, cid, "BenignCompV2", FunctionKind::Constructor, 5);
    {
        let p_this = m.functions[f_bc_ctor.index()].params[2];
        let v_clean = load_str(&mut m, b_bc_c, "clean");
        store_prop(&mut m, b_bc_c, p_this, s_secret, v_clean);
        let _ = push_op(
            &mut m,
            b_bc_c,
            Op::Return {
                value: Some(p_this),
            },
            false,
        );
    }
    let (f_bc_mon, b_bc_mon) = add_fn_in(
        &mut m,
        cid,
        "BenignCompV2_onSecret",
        FunctionKind::Function,
        4,
    );
    {
        let p_this = m.functions[f_bc_mon.index()].params[2];
        let p_m = m.functions[f_bc_mon.index()].params[3];
        let (_, v_val) = call_method(&mut m, b_bc_mon, p_m, s_value, Vec::new(), true);
        let v_now = load_prop(&mut m, b_bc_mon, v_val, s_now);
        emit_sink(&mut m, b_bc_mon, s_sink_comp_benign_now, v_now);
        let vb = load_prop(&mut m, b_bc_mon, p_this, s_benign);
        emit_sink(&mut m, b_bc_mon, s_sink_comp_benign_this, vb);
        ret_none(&mut m, b_bc_mon);
    }
    let (f_bc_ren, b_bc_r) = add_fn_in(
        &mut m,
        cid,
        "BenignCompV2_render",
        FunctionKind::Function,
        3,
    );
    {
        let p_this = m.functions[f_bc_ren.index()].params[2];
        let vt = call_source(&mut m, b_bc_r);
        store_prop(&mut m, b_bc_r, p_this, s_benign, vt);
        ret_none(&mut m, b_bc_r);
    }

    // 6. `@Entry @ComponentV2 class ActiveCompV2`: mutates `this.secret = TAINT_SRC()`,
    //    mounts `ChildParamMonV2` with `child.updateParam("paramSecret", TAINT_SRC())`,
    //    and exercises `SecretVm`, `CtorInitVm`, and `BenignOnlyVm`.
    let (f_mount_child, b_mc) =
        add_fn_in(&mut m, cid, "mount_param_mon_child", FunctionKind::Arrow, 5);
    {
        let cls_child = push_op(
            &mut m,
            b_mc,
            Op::LoadModuleVar {
                index: 0,
                kind: ModuleVarKind::Local,
            },
            true,
        )
        .1;
        let (_, child_inst) = call_new(&mut m, b_mc, cls_child, Vec::new());
        let k_psec = load_str(&mut m, b_mc, "paramSecret");
        let vt = call_source(&mut m, b_mc);
        let _ = call_method(
            &mut m,
            b_mc,
            child_inst,
            s_update_param,
            vec![k_psec, vt],
            true,
        );
        let g_vv2 = get_global(&mut m, b_mc, s_view_v2);
        let _ = call_method(&mut m, b_mc, g_vv2, s_create, vec![child_inst], true);
        ret_none(&mut m, b_mc);
    }

    let (f_ac_ctor, b_ac_c) = add_fn_in(&mut m, cid, "ActiveCompV2", FunctionKind::Constructor, 5);
    {
        let p_this = m.functions[f_ac_ctor.index()].params[2];
        let _ = push_op(
            &mut m,
            b_ac_c,
            Op::Return {
                value: Some(p_this),
            },
            false,
        );
    }
    let (f_ac_mon, b_ac_mon) = add_fn_in(
        &mut m,
        cid,
        "ActiveCompV2_onLocalChange",
        FunctionKind::Function,
        4,
    );
    {
        let p_m = m.functions[f_ac_mon.index()].params[3];
        let (_, v_val) = call_method(&mut m, b_ac_mon, p_m, s_value, Vec::new(), true);
        let v_now = load_prop(&mut m, b_ac_mon, v_val, s_now);
        emit_sink(&mut m, b_ac_mon, s_sink_comp_local_now, v_now);
        ret_none(&mut m, b_ac_mon);
    }
    let (f_ac_ren, b_ac_r) = add_fn_in(
        &mut m,
        cid,
        "ActiveCompV2_render",
        FunctionKind::Function,
        3,
    );
    {
        let p_this = m.functions[f_ac_ren.index()].params[2];
        let vt_loc = call_source(&mut m, b_ac_r);
        store_prop(&mut m, b_ac_r, p_this, s_secret, vt_loc);

        let cb = define_func_val(&mut m, b_ac_r, f_mount_child);
        let _ = call_method(&mut m, b_ac_r, p_this, s_obs_comp2, vec![cb], true);

        let cls_svm = push_op(
            &mut m,
            b_ac_r,
            Op::LoadModuleVar {
                index: 1,
                kind: ModuleVarKind::Local,
            },
            true,
        )
        .1;
        let (_, svm_inst) = call_new(&mut m, b_ac_r, cls_svm, Vec::new());
        let vt_svm = call_source(&mut m, b_ac_r);
        store_prop(&mut m, b_ac_r, svm_inst, s_secret, vt_svm);

        let cls_cvm = push_op(
            &mut m,
            b_ac_r,
            Op::LoadModuleVar {
                index: 2,
                kind: ModuleVarKind::Local,
            },
            true,
        )
        .1;
        let _ = call_new(&mut m, b_ac_r, cls_cvm, Vec::new());

        let cls_bvm = push_op(
            &mut m,
            b_ac_r,
            Op::LoadModuleVar {
                index: 3,
                kind: ModuleVarKind::Local,
            },
            true,
        )
        .1;
        let (_, bvm_inst) = call_new(&mut m, b_ac_r, cls_bvm, Vec::new());
        let vt_bvm = call_source(&mut m, b_ac_r);
        store_prop(&mut m, b_ac_r, bvm_inst, s_benign, vt_bvm);
        ret_none(&mut m, b_ac_r);
    }

    let (_, b_main) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    {
        let u = load_undef(&mut m, b_main);
        let g_vv2 = get_global(&mut m, b_main, s_view_v2);
        let fn_comp_v2 = get_global(&mut m, b_main, s_comp_v2);
        let fn_obs_v2 = get_global(&mut m, b_main, s_obs_v2);
        let fn_entry = get_global(&mut m, b_main, s_entry);
        let fn_mon = get_global(&mut m, b_main, s_monitor);
        let fn_param = get_global(&mut m, b_main, s_param);

        // `ChildParamMonV2` -> slot 0
        let (_, cpm_raw) = define_class_with_members(
            &mut m,
            b_main,
            f_cpm_ctor,
            Some(g_vv2),
            &[
                ("onParamChange", f_cpm_mon, LitMethodKind::Method),
                ("initialRender", f_cpm_ren, LitMethodKind::Method),
            ],
        );
        let cpm_proto = load_prop(&mut m, b_main, cpm_raw, s_proto);
        let k_psec = load_str(&mut m, b_main, "paramSecret");
        let _ = call_direct(&mut m, b_main, fn_param, vec![cpm_proto, k_psec], true);
        let (_, mon_psec) = call_direct(&mut m, b_main, fn_mon, vec![k_psec], true);
        let k_on_pchg = load_str(&mut m, b_main, "onParamChange");
        let _ = call_direct(
            &mut m,
            b_main,
            mon_psec,
            vec![cpm_proto, k_on_pchg, u],
            true,
        );
        let (_, cpm_dec) = call_direct(&mut m, b_main, fn_comp_v2, vec![cpm_raw], true);
        let _ = push_op(
            &mut m,
            b_main,
            Op::StoreModuleVar {
                index: 0,
                value: cpm_dec,
            },
            false,
        );

        // `SecretVm` -> slot 1
        let (_, svm_raw) = define_class_with_members(
            &mut m,
            b_main,
            f_svm_ctor,
            None,
            &[("onChange", f_svm_mon, LitMethodKind::Method)],
        );
        let svm_proto = load_prop(&mut m, b_main, svm_raw, s_proto);
        let k_sec = load_str(&mut m, b_main, "secret");
        let (_, mon_sec) = call_direct(&mut m, b_main, fn_mon, vec![k_sec], true);
        let k_on_chg = load_str(&mut m, b_main, "onChange");
        let _ = call_direct(&mut m, b_main, mon_sec, vec![svm_proto, k_on_chg, u], true);
        let (_, svm_dec) = call_direct(&mut m, b_main, fn_obs_v2, vec![svm_raw], true);
        let _ = push_op(
            &mut m,
            b_main,
            Op::StoreModuleVar {
                index: 1,
                value: svm_dec,
            },
            false,
        );

        // `CtorInitVm` -> slot 2
        let (_, cvm_raw) = define_class_with_members(
            &mut m,
            b_main,
            f_cvm_ctor,
            None,
            &[("onChange", f_cvm_mon, LitMethodKind::Method)],
        );
        let cvm_proto = load_prop(&mut m, b_main, cvm_raw, s_proto);
        let _ = call_direct(&mut m, b_main, mon_sec, vec![cvm_proto, k_on_chg, u], true);
        let (_, cvm_dec) = call_direct(&mut m, b_main, fn_obs_v2, vec![cvm_raw], true);
        let _ = push_op(
            &mut m,
            b_main,
            Op::StoreModuleVar {
                index: 2,
                value: cvm_dec,
            },
            false,
        );

        // `BenignOnlyVm` -> slot 3
        let (_, bvm_raw) = define_class_with_members(
            &mut m,
            b_main,
            f_bvm_ctor,
            None,
            &[("onSecret", f_bvm_mon, LitMethodKind::Method)],
        );
        let bvm_proto = load_prop(&mut m, b_main, bvm_raw, s_proto);
        let k_on_sec = load_str(&mut m, b_main, "onSecret");
        let _ = call_direct(&mut m, b_main, mon_sec, vec![bvm_proto, k_on_sec, u], true);
        let (_, bvm_dec) = call_direct(&mut m, b_main, fn_obs_v2, vec![bvm_raw], true);
        let _ = push_op(
            &mut m,
            b_main,
            Op::StoreModuleVar {
                index: 3,
                value: bvm_dec,
            },
            false,
        );

        // `BenignCompV2`
        let (_, bc_raw) = define_class_with_members(
            &mut m,
            b_main,
            f_bc_ctor,
            Some(g_vv2),
            &[
                ("onSecret", f_bc_mon, LitMethodKind::Method),
                ("initialRender", f_bc_ren, LitMethodKind::Method),
            ],
        );
        let bc_proto = load_prop(&mut m, b_main, bc_raw, s_proto);
        let _ = call_direct(&mut m, b_main, mon_sec, vec![bc_proto, k_on_sec, u], true);
        let (_, bc_c) = call_direct(&mut m, b_main, fn_comp_v2, vec![bc_raw], true);
        let _ = call_direct(&mut m, b_main, fn_entry, vec![bc_c], true);

        // `ActiveCompV2`
        let (_, ac_raw) = define_class_with_members(
            &mut m,
            b_main,
            f_ac_ctor,
            Some(g_vv2),
            &[
                ("onLocalChange", f_ac_mon, LitMethodKind::Method),
                ("initialRender", f_ac_ren, LitMethodKind::Method),
            ],
        );
        let ac_proto = load_prop(&mut m, b_main, ac_raw, s_proto);
        let k_on_local = load_str(&mut m, b_main, "onLocalChange");
        let _ = call_direct(&mut m, b_main, mon_sec, vec![ac_proto, k_on_local, u], true);
        let (_, ac_c) = call_direct(&mut m, b_main, fn_comp_v2, vec![ac_raw], true);
        let _ = call_direct(&mut m, b_main, fn_entry, vec![ac_c], true);

        ret_none(&mut m, b_main);
    }

    for (idx, exp_name) in [
        (0, "ChildParamMonV2"),
        (1, "SecretVm"),
        (2, "CtorInitVm"),
        (3, "BenignOnlyVm"),
    ] {
        let _ = idx;
        let sym = m.sym.intern(exp_name);
        if let Some(rec) = m.module_record_mut(erek_ir::ModuleRecordId::new(0))
            && let ModuleRecordKind::Esm(esm) = &mut rec.kind
        {
            esm.exports.push(ExportDecl::Local {
                local_name: sym,
                export_name: sym,
            });
        }
    }

    // Verify lowered IR passes `erek_ir::verify::verify_module` cleanly.
    let mut prepared = m.clone();
    OhosPlatformModel::new().prepare_module(&mut prepared);
    let vrep = erek_ir::verify::verify_module(&prepared);
    assert!(
        vrep.is_ok(),
        "lowered IMonitor helper and hooks must pass erek_ir::verify: {:?}",
        vrep.errors
    );

    let mut cfg = ohos_default_taint_cfg();
    cfg.sources = vec![SourceSpec::CallReturn {
        name: "TAINT_SRC".into(),
    }];
    for s in [
        "sink_obs_now",
        "sink_obs_named",
        "sink_obs_before",
        "sink_ctor_now",
        "sink_obs_benign_only",
        "sink_comp_local_now",
        "sink_comp_param_now",
        "sink_comp_benign_only",
        "sink_comp_benign_this",
    ] {
        cfg.sinks.push(SinkSpec::Call { name: s.into() });
    }
    let rep = run_taint(&m, &cfg);
    let sinks = hit_sinks(&rep);

    assert!(
        sinks.contains("sink_obs_now")
            && sinks.contains("sink_obs_named")
            && sinks.contains("sink_obs_before"),
        "expected `@ObservedV2` `@Monitor` `m.value()?.now`, `m.value(\"secret\")?.now`, and `m.value()?.before` hits: {sinks:?}"
    );
    assert!(
        sinks.contains("sink_ctor_now"),
        "expected `@ObservedV2` constructor-initialized field taint to reach `m.value()?.now`: {sinks:?}"
    );
    assert!(
        sinks.contains("sink_comp_local_now"),
        "expected `@ComponentV2` `@Local` store taint to reach `m.value()?.now`: {sinks:?}"
    );
    assert!(
        sinks.contains("sink_comp_param_now"),
        "expected `@ComponentV2` `@Param` `updateParam` taint to reach `m.value()?.now`: {sinks:?}"
    );
    assert!(
        !sinks.contains("sink_obs_benign_only")
            && !sinks.contains("sink_comp_benign_only")
            && !sinks.contains("sink_comp_benign_this"),
        "`@Monitor(\"secret\")` must NOT fire when only `benign` is tainted: {sinks:?}"
    );
}

#[test]
fn repeat_on_move_with_drag_options_activates_all_callbacks() {
    let (mut m, cid) = new_single_record_module();

    let s_view_v2 = m.sym.intern("ViewV2");
    let s_comp_v2 = m.sym.intern("ComponentV2");
    let s_entry = m.sym.intern("Entry");
    let s_repeat = m.sym.intern("Repeat");
    let s_each = m.sym.intern("each");
    let s_on_move = m.sym.intern("onMove");
    let s_render = m.sym.intern("render");
    let s_on_drop = m.sym.intern("onDrop");
    let s_secret = m.sym.intern("secret");
    let s_clean = m.sym.intern("clean");
    let s_sink_cb1 = m.sym.intern("sink_repeat_on_move_cb1");
    let s_sink_cb2 = m.sym.intern("sink_repeat_on_drop_cb2");
    let s_sink_clean = m.sym.intern("sink_repeat_on_drop_clean");

    let (f_each_cb, b_ecb) = add_fn_in(&mut m, cid, "repeat_each_cb", FunctionKind::Arrow, 4);
    {
        ret_none(&mut m, b_ecb);
    }

    let (f_move_cb1, b_cb1) = add_fn_in(&mut m, cid, "on_move_cb1", FunctionKind::Arrow, 5);
    {
        let cap_this = push_op(
            &mut m,
            b_cb1,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                kind: LexEnvKind::Plain,
            },
            true,
        )
        .1;
        let vs = load_prop(&mut m, b_cb1, cap_this, s_secret);
        call_sink(&mut m, b_cb1, s_sink_cb1, vs);
        ret_none(&mut m, b_cb1);
    }

    let (f_drop_cb2, b_cb2) = add_fn_in(&mut m, cid, "on_drop_cb2", FunctionKind::Arrow, 4);
    {
        let cap_this = push_op(
            &mut m,
            b_cb2,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                kind: LexEnvKind::Plain,
            },
            true,
        )
        .1;
        let vs = load_prop(&mut m, b_cb2, cap_this, s_secret);
        call_sink(&mut m, b_cb2, s_sink_cb2, vs);
        let vc = load_prop(&mut m, b_cb2, cap_this, s_clean);
        call_sink(&mut m, b_cb2, s_sink_clean, vc);
        ret_none(&mut m, b_cb2);
    }

    let (f_ctor, b_c) = add_fn_in(&mut m, cid, "RepeatMovePage", FunctionKind::Constructor, 5);
    {
        let p_this = m.functions[f_ctor.index()].params[2];
        let vt = call_source(&mut m, b_c);
        store_prop(&mut m, b_c, p_this, s_secret, vt);
        let vok = load_str(&mut m, b_c, "ok");
        store_prop(&mut m, b_c, p_this, s_clean, vok);
        let _ = push_op(
            &mut m,
            b_c,
            Op::Return {
                value: Some(p_this),
            },
            false,
        );
    }

    let (f_ren, b_r) = add_fn_in(
        &mut m,
        cid,
        "RepeatMovePage_render",
        FunctionKind::Function,
        3,
    );
    {
        let p_this = m.functions[f_ren.index()].params[2];
        let _ = push_op(
            &mut m,
            b_r,
            Op::NewLexEnv {
                parent: EnvBase::Current,
                num_vars: 1,
                kind: LexEnvKind::Plain,
            },
            true,
        );
        let _ = push_op(
            &mut m,
            b_r,
            Op::PutLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                value: p_this,
                kind: LexEnvKind::Plain,
            },
            false,
        );
        let (_, arr) = alloc_empty_arr(&mut m, b_r);
        let fn_rep = get_global(&mut m, b_r, s_repeat);
        let (_, rep0) = call_direct(&mut m, b_r, fn_rep, vec![arr], true);
        let cb_each = define_func_val(&mut m, b_r, f_each_cb);
        let (_, rep1) = call_method(&mut m, b_r, rep0, s_each, vec![cb_each], true);
        let cb1 = define_func_val(&mut m, b_r, f_move_cb1);
        let cb2 = define_func_val(&mut m, b_r, f_drop_cb2);
        let (_, drag_opts) = alloc_empty_obj(&mut m, b_r);
        store_prop(&mut m, b_r, drag_opts, s_on_drop, cb2);
        let (_, rep2) = call_method(&mut m, b_r, rep1, s_on_move, vec![cb1, drag_opts], true);
        let _ = call_method(&mut m, b_r, rep2, s_render, Vec::new(), false);
        ret_none(&mut m, b_r);
    }

    let (_, b_main) = add_fn_in(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
    {
        let g_vv2 = get_global(&mut m, b_main, s_view_v2);
        let fn_comp_v2 = get_global(&mut m, b_main, s_comp_v2);
        let fn_entry = get_global(&mut m, b_main, s_entry);
        let (_, cls_raw) = define_class_with_members(
            &mut m,
            b_main,
            f_ctor,
            Some(g_vv2),
            &[("initialRender", f_ren, LitMethodKind::Method)],
        );
        let (_, cls_c) = call_direct(&mut m, b_main, fn_comp_v2, vec![cls_raw], true);
        let _ = call_direct(&mut m, b_main, fn_entry, vec![cls_c], true);
        ret_none(&mut m, b_main);
    }

    let mut cfg = ohos_default_taint_cfg();
    cfg.sources = vec![SourceSpec::CallReturn {
        name: "TAINT_SRC".into(),
    }];
    for s in [
        "sink_repeat_on_move_cb1",
        "sink_repeat_on_drop_cb2",
        "sink_repeat_on_drop_clean",
    ] {
        cfg.sinks.push(SinkSpec::Call { name: s.into() });
    }
    let rep = run_taint(&m, &cfg);
    let sinks = hit_sinks(&rep);

    assert!(
        sinks.contains("sink_repeat_on_move_cb1") && sinks.contains("sink_repeat_on_drop_cb2"),
        "`Repeat(arr).each(...).onMove(cb1, {{ onDrop: cb2 }})` must activate BOTH `cb1` and `cb2`: {sinks:?}"
    );
    assert!(
        !sinks.contains("sink_repeat_on_drop_clean"),
        "clean field inside `onDrop` callback must stay untainted: {sinks:?}"
    );
}
