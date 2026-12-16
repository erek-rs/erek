//! Direct-table engine unit tests for [`ReactiveModelIndex`], [`ChannelDomain`],
//! [`ChannelCanaryPolicy`], [`DataSourceIterCall`], and [`ConstStringAnalysis`].

use super::*;
use crate::callgraph::{
    AttachedClassAccessor, CandChannelHandleCall, CandChannelOp, ChannelApiCall,
    ChannelCanaryPolicy, ChannelDomain, ClosedDispatchOracle, DataSourceIterCall,
    DataSourceMethodKind, ReactiveAccessorBridge, ReactiveModelIndex, ReactiveWrapperKind,
    ViewRenderCall, WrapperCallSite,
};
use crate::dataflow::const_strings::ConstStringAnalysis;
use erek_ir::DefineClassData;
use erek_ir::function::{Block, FunctionData, Value};
use erek_ir::module::{ClassData, EsModule, FunctionKind};
use erek_ir::ty::Ty;
use std::sync::Arc;

fn make_esm_module() -> (Module, ClassId) {
    let mut m = Module::new();
    let d = m.sym.intern("Lapp/entry/ets/pages/Index;");
    let n = m.sym.intern("app/entry/ets/pages/Index");
    m.classes.push(ClassData::new(d, n));
    let cid = ClassId::new(0);
    set_class_es_module(
        &mut m,
        cid,
        EsModule {
            imports: Vec::new(),
            exports: Vec::new(),
            module_requests: Vec::new(),
        },
    );
    (m, cid)
}

fn add_cls_fn(
    m: &mut Module,
    cid: ClassId,
    name: &str,
    kind: FunctionKind,
    formals: usize,
) -> (FuncId, BlockId, Vec<ValueId>) {
    let role = match name {
        "func_main_0" => erek_ir::FuncRole::ModuleInit,
        "<cctor>" => erek_ir::FuncRole::ClassStaticInit,
        _ => erek_ir::FuncRole::Normal,
    };
    let sym = m.sym.intern(name);
    let fid = FuncId::new(m.functions.len() as u32);
    let mut fd = FunctionData::new(cid, sym, kind);
    fd.modifiers = Modifiers::PUBLIC.union(Modifiers::STATIC);
    fd.role = role;
    let bb = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    fd.blocks.push(bb);
    let mut params = Vec::new();
    for i in 0..(3 + formals) {
        let p = ValueId::new(m.values.len() as u32);
        m.values.push(Value {
            def: ValueDef::Param(i as u16),
            ty: Ty::Any,
        });
        fd.params.push(p);
        params.push(p);
    }
    m.functions.push(fd);
    m.classes[cid.index()].methods.push(fid);
    (fid, bb, params)
}

#[test]
fn channel_domains_and_candidate_handles_isolate_keys_and_preserve_non_escape() {
    let (mut m, cid) = make_esm_module();
    let s_k1 = m.sym.intern("sharedKey");
    let s_k2 = m.sym.intern("otherKey");
    let s_chan0 = m.sym.intern("ChanDomain0");
    let s_chan1 = m.sym.intern("ChanDomain1");
    let s_set = m.sym.intern("set");
    let s_get = m.sym.intern("get");
    let c_empty = m.consts.intern_object([]);

    let (main_fn, mb, _) = add_cls_fn(&mut m, cid, "func_main_0", FunctionKind::Function, 0);
    let obj_d0_k1_iid = InstId::new(m.insts.len() as u32);
    let obj_d0_k1 = emit(&mut m, mb, Op::AllocObject { shape: c_empty });
    let obj_d0_k2 = emit(&mut m, mb, Op::AllocObject { shape: c_empty });
    let obj_d1_k1_iid = InstId::new(m.insts.len() as u32);
    let obj_d1_k1 = emit(&mut m, mb, Op::AllocObject { shape: c_empty });

    let c0 = emit(
        &mut m,
        mb,
        Op::TryGetGlobal {
            name: s_chan0,
            default: None,
        },
    );
    let c0_set = emit(
        &mut m,
        mb,
        Op::LoadProp {
            object: c0,
            name: s_set,
        },
    );
    let c0_get = emit(
        &mut m,
        mb,
        Op::LoadProp {
            object: c0,
            name: s_get,
        },
    );
    let k1_v = load_string(&mut m, mb, "sharedKey");
    let k2_v = load_string(&mut m, mb, "otherKey");

    let w_d0_k1 = InstId::new(m.insts.len() as u32);
    let _ = emit(
        &mut m,
        mb,
        Op::Call {
            callee: c0_set,
            this: Some(c0),
            args: vec![k1_v, obj_d0_k1],
            kind: CallKind::Dynamic,
        },
    );
    let w_d0_k2 = InstId::new(m.insts.len() as u32);
    let _ = emit(
        &mut m,
        mb,
        Op::Call {
            callee: c0_set,
            this: Some(c0),
            args: vec![k2_v, obj_d0_k2],
            kind: CallKind::Dynamic,
        },
    );
    let r_d0_k1_iid = InstId::new(m.insts.len() as u32);
    let r_d0_k1 = emit(
        &mut m,
        mb,
        Op::Call {
            callee: c0_get,
            this: Some(c0),
            args: vec![k1_v],
            kind: CallKind::Dynamic,
        },
    );

    // `DOMAIN_1` via `NewHandle` + `CandChannelHandleCall` (`Write` + `Read`).
    let c1_ctor = emit(
        &mut m,
        mb,
        Op::TryGetGlobal {
            name: s_chan1,
            default: None,
        },
    );
    let new_h_iid = InstId::new(m.insts.len() as u32);
    let h1 = emit(
        &mut m,
        mb,
        Op::Call {
            callee: c1_ctor,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
    );
    let h1_set_load = InstId::new(m.insts.len() as u32);
    let h1_set = emit(
        &mut m,
        mb,
        Op::LoadProp {
            object: h1,
            name: s_set,
        },
    );
    let w_d1_k1 = InstId::new(m.insts.len() as u32);
    let _ = emit(
        &mut m,
        mb,
        Op::Call {
            callee: h1_set,
            this: Some(h1),
            args: vec![k1_v, obj_d1_k1],
            kind: CallKind::Dynamic,
        },
    );
    let h1_get_load = InstId::new(m.insts.len() as u32);
    let h1_get = emit(
        &mut m,
        mb,
        Op::LoadProp {
            object: h1,
            name: s_get,
        },
    );
    let r_d1_k1_iid = InstId::new(m.insts.len() as u32);
    let r_d1_k1 = emit(
        &mut m,
        mb,
        Op::Call {
            callee: h1_get,
            this: Some(h1),
            args: vec![k1_v],
            kind: CallKind::Dynamic,
        },
    );
    emit_void(&mut m, mb, Op::Return { value: None });

    let links = ModuleLinkTable::build(&m);
    let mut reactive = ReactiveModelIndex::from_es_accessors(&m);
    reactive.channel_api_calls.insert(
        w_d0_k1,
        ChannelApiCall::Write {
            domain: ChannelDomain::DOMAIN_0,
            key: Some(s_k1),
            value: obj_d0_k1,
        },
    );
    reactive.channel_api_calls.insert(
        w_d0_k2,
        ChannelApiCall::Write {
            domain: ChannelDomain::DOMAIN_0,
            key: Some(s_k2),
            value: obj_d0_k2,
        },
    );
    reactive.channel_api_calls.insert(
        r_d0_k1_iid,
        ChannelApiCall::Read {
            domain: ChannelDomain::DOMAIN_0,
            key: Some(s_k1),
        },
    );
    reactive.channel_api_calls.insert(
        new_h_iid,
        ChannelApiCall::NewHandle {
            domain: ChannelDomain::DOMAIN_1,
            init_obj: None,
        },
    );
    reactive.cand_channel_handle_calls.insert(
        w_d1_k1,
        CandChannelHandleCall {
            func: main_fn,
            domain: ChannelDomain::DOMAIN_1,
            load_inst: h1_set_load,
            recv: h1,
            method_sym: s_set,
            op: CandChannelOp::Write {
                key: Some(s_k1),
                value: obj_d1_k1,
            },
        },
    );
    reactive.cand_channel_handle_calls.insert(
        r_d1_k1_iid,
        CandChannelHandleCall {
            func: main_fn,
            domain: ChannelDomain::DOMAIN_1,
            load_inst: h1_get_load,
            recv: h1,
            method_sym: s_get,
            op: CandChannelOp::Read { key: Some(s_k1) },
        },
    );
    reactive.rebuild_derived_tables();

    let base = CallGraph::build_with_reactive(&m, &links, &reactive);
    let cfg = PtaConfig {
        reactive_model: Some(Arc::new(reactive)),
        ..PtaConfig::default()
    };
    let crate::dataflow::pta::PtaParts {
        graph: _,
        tables,
        stats,
    } = analyze(&m, &base, &cfg).into_parts();
    let oracle = Rung2AliasOracle::new(&m, tables, stats);

    // `DOMAIN_0["sharedKey"]` and `DOMAIN_1["sharedKey"]` stay completely isolated!
    let q0 = oracle.query(r_d0_k1, r_d0_k1_iid);
    assert!(!q0.has_unknown);
    assert_eq!(q0.sites.as_slice(), &[obj_d0_k1_iid]);
    assert_eq!(oracle.site_may_escape_to_host(obj_d0_k1_iid), Some(false));

    let q1 = oracle.query(r_d1_k1, r_d1_k1_iid);
    assert!(!q1.has_unknown);
    assert_eq!(q1.sites.as_slice(), &[obj_d1_k1_iid]);
    assert_eq!(oracle.site_may_escape_to_host(obj_d1_k1_iid), Some(false));
}

#[test]
fn custom_channel_canary_policy_promotes_catchall_without_escaping_clean_const_keys() {
    let (mut m, cid) = make_esm_module();
    let s_chan0 = m.sym.intern("ChanDomain0");
    let s_set = m.sym.intern("set");
    let s_get = m.sym.intern("get");
    let s_json = m.sym.intern("JSON");
    let s_stringify = m.sym.intern("stringify");
    let c_empty = m.consts.intern_object([]);

    let (_main, mb, mp) = add_cls_fn(&mut m, cid, "func_main_0", FunctionKind::Function, 1);
    let dyn_key = mp[3];
    let c0 = emit(
        &mut m,
        mb,
        Op::TryGetGlobal {
            name: s_chan0,
            default: None,
        },
    );
    let c0_set = emit(
        &mut m,
        mb,
        Op::LoadProp {
            object: c0,
            name: s_set,
        },
    );
    let c0_get = emit(
        &mut m,
        mb,
        Op::LoadProp {
            object: c0,
            name: s_get,
        },
    );

    let mut reactive = ReactiveModelIndex::from_es_accessors(&m);
    let mut stored_sites = Vec::new();
    for idx in 0..6 {
        let key_str = format!("k_{idx}");
        let key_sym = m.sym.intern(&key_str);
        let key_val = load_string(&mut m, mb, &key_str);
        let obj_site = InstId::new(m.insts.len() as u32);
        let obj_val = emit(&mut m, mb, Op::AllocObject { shape: c_empty });
        stored_sites.push((obj_site, obj_val));
        let w_iid = InstId::new(m.insts.len() as u32);
        let _ = emit(
            &mut m,
            mb,
            Op::Call {
                callee: c0_set,
                this: Some(c0),
                args: vec![key_val, obj_val],
                kind: CallKind::Dynamic,
            },
        );
        reactive.channel_api_calls.insert(
            w_iid,
            ChannelApiCall::Write {
                domain: ChannelDomain::DOMAIN_0,
                key: Some(key_sym),
                value: obj_val,
            },
        );
    }

    // Dynamic read `let v = c0.get(dynKey); JSON.stringify(v);`
    let dyn_read_iid = InstId::new(m.insts.len() as u32);
    let dyn_read_val = emit(
        &mut m,
        mb,
        Op::Call {
            callee: c0_get,
            this: Some(c0),
            args: vec![dyn_key],
            kind: CallKind::Dynamic,
        },
    );
    reactive.channel_api_calls.insert(
        dyn_read_iid,
        ChannelApiCall::Read {
            domain: ChannelDomain::DOMAIN_0,
            key: None,
        },
    );
    let json_g = emit(
        &mut m,
        mb,
        Op::TryGetGlobal {
            name: s_json,
            default: None,
        },
    );
    let str_fn = emit(
        &mut m,
        mb,
        Op::LoadProp {
            object: json_g,
            name: s_stringify,
        },
    );
    let _ = emit(
        &mut m,
        mb,
        Op::Call {
            callee: str_fn,
            this: Some(json_g),
            args: vec![dyn_read_val],
            kind: CallKind::Dynamic,
        },
    );
    emit_void(&mut m, mb, Op::Return { value: None });
    reactive.rebuild_derived_tables();

    let links = ModuleLinkTable::build(&m);
    let base = CallGraph::build_with_reactive(&m, &links, &reactive);

    // Lower `max_exact_catchall_writes` from 64 to 4 so the 6 writes trigger canary mode!
    let cfg = PtaConfig {
        reactive_model: Some(Arc::new(reactive)),
        canary_policy: ChannelCanaryPolicy {
            max_exact_catchall_writes: 4,
            max_exact_wildcard_writes: 2,
        },
        ..PtaConfig::default()
    };
    let crate::dataflow::pta::PtaParts {
        graph: _,
        tables,
        stats,
    } = analyze(&m, &base, &cfg).into_parts();
    let oracle = Rung2AliasOracle::new(&m, tables, stats);

    // Clean `JSON.stringify` over mega-channel canary does NOT mark any stored object escaped,
    // and `scanned_concrete_sites_at` preserves individual allocation sites!
    for &(site, val) in &stored_sites {
        assert_eq!(oracle.site_may_escape_to_host(site), Some(false));
        assert_eq!(
            oracle.scanned_concrete_sites_at(val),
            Some(AllocSiteSet::one(site))
        );
    }
}

#[test]
fn data_source_iter_call_wires_methods_and_generators_without_escaping_component() {
    let (mut m, cid) = make_esm_module();
    let s_total = m.sym.intern("totalCount");
    let s_get_data = m.sym.intern("getData");
    let s_reg_listener = m.sym.intern("registerDataChangeListener");
    let s_repeater = m.sym.intern("DataRepeater");
    let s_create = m.sym.intern("create");
    let c_zero = m.consts.intern(Const::Int32(0));
    let c_three = m.consts.intern(Const::number(3.0));

    let (ds_ctor, dsc_b, dsc_p) =
        add_cls_fn(&mut m, cid, "ItemSource", FunctionKind::Constructor, 0);
    emit_void(
        &mut m,
        dsc_b,
        Op::Return {
            value: Some(dsc_p[2]),
        },
    );
    let (fn_total, ft_b, _) = add_cls_fn(&mut m, cid, "totalCount", FunctionKind::Function, 0);
    let zero_v = emit(&mut m, ft_b, Op::LoadConst(c_zero));
    emit_void(
        &mut m,
        ft_b,
        Op::Return {
            value: Some(zero_v),
        },
    );
    let (fn_get_data, fg_b, _) = add_cls_fn(&mut m, cid, "getData", FunctionKind::Function, 1);
    let item_site = InstId::new(m.insts.len() as u32);
    let item_obj = alloc_object(&mut m, fg_b);
    emit_void(
        &mut m,
        fg_b,
        Op::Return {
            value: Some(item_obj),
        },
    );
    let (fn_reg, fr_b, _) = add_cls_fn(
        &mut m,
        cid,
        "registerDataChangeListener",
        FunctionKind::Function,
        1,
    );
    emit_void(&mut m, fr_b, Op::Return { value: None });

    let (item_gen, ig_b, ig_p) = add_cls_fn(&mut m, cid, "itemGen", FunctionKind::Function, 1);
    let ig_ret_iid = emit_void(&mut m, ig_b, Op::Return { value: None });

    let (_main, mb, _) = add_cls_fn(&mut m, cid, "func_main_0", FunctionKind::Function, 0);
    let c_t = m.consts.intern(Const::String(s_total));
    let c_tm = m.consts.intern(Const::method_ref(fn_total));
    let c_g = m.consts.intern(Const::String(s_get_data));
    let c_gm = m.consts.intern(Const::method_ref(fn_get_data));
    let c_r = m.consts.intern(Const::String(s_reg_listener));
    let c_rm = m.consts.intern(Const::method_ref(fn_reg));
    let ds_mem = m
        .consts
        .push_array(vec![c_t, c_tm, c_g, c_gm, c_r, c_rm, c_three]);
    let ds_cls = emit(
        &mut m,
        mb,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: ds_ctor,
            heritage: None,
            members: ds_mem,
            member_attrs: Vec::new(),
            count: 3,
        })),
    );

    let parent_site = InstId::new(m.insts.len() as u32);
    let parent_view = alloc_object(&mut m, mb);
    let ds_inst_site = InstId::new(m.insts.len() as u32);
    let ds_inst = emit(
        &mut m,
        mb,
        Op::Call {
            callee: ds_cls,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
    );
    let ig_clos = closure_of(&mut m, mb, item_gen);
    let rep_g = emit(
        &mut m,
        mb,
        Op::TryGetGlobal {
            name: s_repeater,
            default: None,
        },
    );
    let rep_create = emit(
        &mut m,
        mb,
        Op::LoadProp {
            object: rep_g,
            name: s_create,
        },
    );
    let id_str = load_string(&mut m, mb, "1");
    let create_iid = InstId::new(m.insts.len() as u32);
    let _ = emit(
        &mut m,
        mb,
        Op::Call {
            callee: rep_create,
            this: Some(rep_g),
            args: vec![id_str, parent_view, ds_inst, ig_clos],
            kind: CallKind::Dynamic,
        },
    );
    emit_void(&mut m, mb, Op::Return { value: None });

    let links = ModuleLinkTable::build(&m);
    let mut reactive = ReactiveModelIndex::from_es_accessors(&m);
    reactive.data_source_method_syms = vec![
        (s_total, DataSourceMethodKind::TotalCount),
        (s_get_data, DataSourceMethodKind::GetData),
        (s_reg_listener, DataSourceMethodKind::RegisterListener),
    ]
    .into_boxed_slice();
    reactive.data_source_calls.insert(
        create_iid,
        DataSourceIterCall {
            data_source: ds_inst,
            generators: vec![ig_clos].into_boxed_slice(),
        },
    );

    let base = CallGraph::build_with_reactive(&m, &links, &reactive);
    let cfg = PtaConfig {
        reactive_model: Some(Arc::new(reactive)),
        ..PtaConfig::default()
    };
    let crate::dataflow::pta::PtaParts {
        graph: pta_cg,
        tables,
        stats,
    } = analyze(&m, &base, &cfg).into_parts();
    let oracle = Rung2AliasOracle::new(&m, tables, stats);

    assert_eq!(oracle.site_may_escape_to_host(parent_site), Some(false));
    assert_eq!(oracle.site_may_escape_to_host(ds_inst_site), Some(false));
    let callees = pta_cg.callees_of_call_at(create_iid);
    for expected in [fn_total, fn_get_data, fn_reg, item_gen] {
        assert!(
            callees.contains(&expected),
            "missing {expected:?} in {callees:?}"
        );
    }
    let item_param_ans = oracle.query(ig_p[3], ig_ret_iid);
    assert!(!item_param_ans.has_unknown);
    assert_eq!(item_param_ans.sites.as_slice(), &[item_site]);
}

#[test]
fn const_string_analysis_resolves_static_initializer_and_tdz_hole_checks() {
    let (mut m, cid) = make_esm_module();
    let s_key = m.sym.intern("KEY");
    let s_val = m.sym.intern("resolved_const_token");
    let s_static_init = m.sym.intern("#static_initializer");
    let c_zero = m.consts.intern(Const::Int32(0));

    let (ctor, cb, cp) = add_cls_fn(&mut m, cid, "Holder", FunctionKind::Constructor, 0);
    emit_void(&mut m, cb, Op::Return { value: Some(cp[2]) });
    let (static_init, ccb, ccp) = add_cls_fn(
        &mut m,
        cid,
        "#static_initializer",
        FunctionKind::Function,
        0,
    );
    let k_str = load_string(&mut m, ccb, "resolved_const_token");
    emit_void(
        &mut m,
        ccb,
        Op::StoreProp {
            object: ccp[2],
            name: s_key,
            value: k_str,
        },
    );
    emit_void(&mut m, ccb, Op::Return { value: None });

    let (_main, mb, _) = add_cls_fn(&mut m, cid, "func_main_0", FunctionKind::Function, 0);
    let empty_mem = m.consts.push_array(vec![c_zero]);
    let cls_v = emit(
        &mut m,
        mb,
        Op::DefineClass(Box::new(DefineClassData {
            ctor,
            heritage: None,
            members: empty_mem,
            member_attrs: Vec::new(),
            count: 0,
        })),
    );
    let init_ref = load_method_ref(&mut m, mb, static_init);
    let dm_fn = emit(
        &mut m,
        mb,
        Op::DefineMethod {
            object: cls_v,
            name: s_static_init,
            func: init_ref,
            length: 0,
        },
    );
    let _ = emit(
        &mut m,
        mb,
        Op::Call {
            callee: dm_fn,
            this: Some(cls_v),
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );
    emit_void(
        &mut m,
        mb,
        Op::ThrowUndefinedIfHoleWithName {
            name: s_key,
            value: cls_v,
        },
    );
    let cls_mov = emit(&mut m, mb, Op::Mov { src: cls_v });
    let loaded = emit(
        &mut m,
        mb,
        Op::LoadProp {
            object: cls_mov,
            name: s_key,
        },
    );
    emit_void(&mut m, mb, Op::Return { value: None });

    let links = ModuleLinkTable::build(&m);
    let cs = ConstStringAnalysis::build(&m, &links);
    assert_eq!(cs.const_string_sym(&m, loaded), Some(s_val));
}

#[test]
fn root_sliced_pta_unrelated_map_get_and_set_do_not_activate_map_writers() {
    let (mut m, cid) = make_esm_module();
    let s_chan_global = m.sym.intern("ChanDomain1");
    let s_get_shared = m.sym.intern("GetShared");
    let s_map_global = m.sym.intern("globalCacheMap");
    let s_get = m.sym.intern("get");
    let s_set = m.sym.intern("set");
    let s_k = m.sym.intern("cacheKey");

    let c_undef = m.consts.intern(Const::Undefined);
    let c_k = m.consts.intern(Const::String(s_k));
    let c_empty_obj = m.consts.intern_object([]);

    let (root_fn, rb, _rp) = add_cls_fn(&mut m, cid, "targetReader", FunctionKind::Function, 0);
    let r_undef = emit(&mut m, rb, Op::LoadConst(c_undef));
    let some_map = emit(
        &mut m,
        rb,
        Op::TryGetGlobal {
            name: s_map_global,
            default: Some(r_undef),
        },
    );
    let rk = emit(&mut m, rb, Op::LoadConst(c_k));
    let map_get = emit(
        &mut m,
        rb,
        Op::LoadProp {
            object: some_map,
            name: s_get,
        },
    );
    let _ = emit(
        &mut m,
        rb,
        Op::Call {
            callee: map_get,
            this: Some(some_map),
            args: vec![rk],
            kind: CallKind::Dynamic,
        },
    );
    emit_void(&mut m, rb, Op::Return { value: None });

    let (unrel_writer, wb, _wp) =
        add_cls_fn(&mut m, cid, "unrelatedMapSetter", FunctionKind::Function, 0);
    let w_undef = emit(&mut m, wb, Op::LoadConst(c_undef));
    let other_map = emit(
        &mut m,
        wb,
        Op::TryGetGlobal {
            name: s_map_global,
            default: Some(w_undef),
        },
    );
    let wk = emit(&mut m, wb, Op::LoadConst(c_k));
    let wobj = emit(&mut m, wb, Op::AllocObject { shape: c_empty_obj });
    let map_set_load = InstId::new(m.insts.len() as u32);
    let map_set = emit(
        &mut m,
        wb,
        Op::LoadProp {
            object: other_map,
            name: s_set,
        },
    );
    let map_set_call = InstId::new(m.insts.len() as u32);
    let _ = emit(
        &mut m,
        wb,
        Op::Call {
            callee: map_set,
            this: Some(other_map),
            args: vec![wk, wobj],
            kind: CallKind::Dynamic,
        },
    );
    emit_void(&mut m, wb, Op::Return { value: None });

    let (_uncalled_ls, lb, _lp) = add_cls_fn(
        &mut m,
        cid,
        "uncalledHandleHolder",
        FunctionKind::Function,
        0,
    );
    let l_undef = emit(&mut m, lb, Op::LoadConst(c_undef));
    let ls_glob = emit(
        &mut m,
        lb,
        Op::TryGetGlobal {
            name: s_chan_global,
            default: Some(l_undef),
        },
    );
    let gs_fn = emit(
        &mut m,
        lb,
        Op::LoadProp {
            object: ls_glob,
            name: s_get_shared,
        },
    );
    let gs_call = InstId::new(m.insts.len() as u32);
    let _ = emit(
        &mut m,
        lb,
        Op::Call {
            callee: gs_fn,
            this: Some(ls_glob),
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );
    emit_void(&mut m, lb, Op::Return { value: None });

    let links = ModuleLinkTable::build(&m);
    let mut reactive = ReactiveModelIndex::from_es_accessors(&m);
    reactive.channel_api_calls.insert(
        gs_call,
        ChannelApiCall::SharedHandle {
            domain: ChannelDomain::DOMAIN_1,
        },
    );
    reactive.cand_channel_handle_calls.insert(
        map_set_call,
        CandChannelHandleCall {
            func: unrel_writer,
            domain: ChannelDomain::DOMAIN_1,
            load_inst: map_set_load,
            recv: other_map,
            method_sym: s_set,
            op: CandChannelOp::Write {
                key: Some(s_k),
                value: wobj,
            },
        },
    );
    reactive.rebuild_derived_tables();

    let base_cg = CallGraph::build_with_reactive(&m, &links, &reactive);
    let crate::dataflow::pta::PtaParts {
        graph: _,
        tables: _,
        stats,
    } = analyze_with_links_and_roots(
        &m,
        &links,
        &base_cg,
        &PtaConfig {
            reactive_model: Some(Arc::new(reactive)),
            ..PtaConfig::default()
        },
        Some(&[root_fn]),
    )
    .into_parts();
    assert!(stats.root_sliced);
    assert_eq!(
        stats.activations, 1,
        "only `targetReader` must be activated; `unrelatedMapSetter` must not be pulled in"
    );
}

#[test]
fn domain0_handle_passed_into_cand_channel_handle_call_propagates_through_domain0() {
    let (mut m, cid) = make_esm_module();
    let s_k0 = m.sym.intern("domain0Key");
    let s_chan0 = m.sym.intern("ChanDomain0");
    let s_chan1 = m.sym.intern("ChanDomain1");
    let s_set = m.sym.intern("set");
    let s_get = m.sym.intern("get");

    // `helperWrite(h, v) { h.set("domain0Key", v); }` registered with `cand.domain = DOMAIN_1`,
    // proving `DynamicChannelHandleCall` routes onto `h`'s confirmed `DOMAIN_0` identity!
    let (helper_write, hwb, hwp) =
        add_cls_fn(&mut m, cid, "helperWrite", FunctionKind::Function, 2);
    let hw_handle = hwp[3];
    let hw_val = hwp[4];
    let hw_key = load_string(&mut m, hwb, "domain0Key");
    let hw_set_load = InstId::new(m.insts.len() as u32);
    let hw_set = emit(
        &mut m,
        hwb,
        Op::LoadProp {
            object: hw_handle,
            name: s_set,
        },
    );
    let hw_call_iid = InstId::new(m.insts.len() as u32);
    let _ = emit(
        &mut m,
        hwb,
        Op::Call {
            callee: hw_set,
            this: Some(hw_handle),
            args: vec![hw_key, hw_val],
            kind: CallKind::Dynamic,
        },
    );
    emit_void(&mut m, hwb, Op::Return { value: None });

    // `helperRead(h) { return h.get("domain0Key"); }` also registered with `cand.domain = DOMAIN_1`.
    let (helper_read, hrb, hrp) = add_cls_fn(&mut m, cid, "helperRead", FunctionKind::Function, 1);
    let hr_handle = hrp[3];
    let hr_key = load_string(&mut m, hrb, "domain0Key");
    let hr_get_load = InstId::new(m.insts.len() as u32);
    let hr_get = emit(
        &mut m,
        hrb,
        Op::LoadProp {
            object: hr_handle,
            name: s_get,
        },
    );
    let hr_call_iid = InstId::new(m.insts.len() as u32);
    let hr_res = emit(
        &mut m,
        hrb,
        Op::Call {
            callee: hr_get,
            this: Some(hr_handle),
            args: vec![hr_key],
            kind: CallKind::Dynamic,
        },
    );
    emit_void(
        &mut m,
        hrb,
        Op::Return {
            value: Some(hr_res),
        },
    );

    let (_main, mb, _) = add_cls_fn(&mut m, cid, "func_main_0", FunctionKind::Function, 0);
    let obj_site = InstId::new(m.insts.len() as u32);
    let obj_val = alloc_object(&mut m, mb);

    let c0_ctor = emit(
        &mut m,
        mb,
        Op::TryGetGlobal {
            name: s_chan0,
            default: None,
        },
    );
    let new_h0_iid = InstId::new(m.insts.len() as u32);
    let h0 = emit(
        &mut m,
        mb,
        Op::Call {
            callee: c0_ctor,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
    );

    let hw_fn_val = closure_of(&mut m, mb, helper_write);
    let _ = emit(
        &mut m,
        mb,
        Op::Call {
            callee: hw_fn_val,
            this: None,
            args: vec![h0, obj_val],
            kind: CallKind::Dynamic,
        },
    );

    let hr_fn_val = closure_of(&mut m, mb, helper_read);
    let via_cand_read_iid = InstId::new(m.insts.len() as u32);
    let via_cand_read = emit(
        &mut m,
        mb,
        Op::Call {
            callee: hr_fn_val,
            this: None,
            args: vec![h0],
            kind: CallKind::Dynamic,
        },
    );

    // Direct `DOMAIN_0` and `DOMAIN_1` static reads of `"domain0Key"`.
    let m_key = load_string(&mut m, mb, "domain0Key");
    let c0_get = emit(
        &mut m,
        mb,
        Op::LoadProp {
            object: c0_ctor,
            name: s_get,
        },
    );
    let d0_read_iid = InstId::new(m.insts.len() as u32);
    let d0_read = emit(
        &mut m,
        mb,
        Op::Call {
            callee: c0_get,
            this: Some(c0_ctor),
            args: vec![m_key],
            kind: CallKind::Dynamic,
        },
    );
    let c1_glob = emit(
        &mut m,
        mb,
        Op::TryGetGlobal {
            name: s_chan1,
            default: None,
        },
    );
    let c1_get = emit(
        &mut m,
        mb,
        Op::LoadProp {
            object: c1_glob,
            name: s_get,
        },
    );
    let d1_read_iid = InstId::new(m.insts.len() as u32);
    let d1_read = emit(
        &mut m,
        mb,
        Op::Call {
            callee: c1_get,
            this: Some(c1_glob),
            args: vec![m_key],
            kind: CallKind::Dynamic,
        },
    );
    emit_void(&mut m, mb, Op::Return { value: None });

    let links = ModuleLinkTable::build(&m);
    let mut reactive = ReactiveModelIndex::from_es_accessors(&m);
    reactive.channel_api_calls.insert(
        new_h0_iid,
        ChannelApiCall::NewHandle {
            domain: ChannelDomain::DOMAIN_0,
            init_obj: None,
        },
    );
    reactive.cand_channel_handle_calls.insert(
        hw_call_iid,
        CandChannelHandleCall {
            func: helper_write,
            domain: ChannelDomain::DOMAIN_1,
            load_inst: hw_set_load,
            recv: hw_handle,
            method_sym: s_set,
            op: CandChannelOp::Write {
                key: Some(s_k0),
                value: hw_val,
            },
        },
    );
    reactive.cand_channel_handle_calls.insert(
        hr_call_iid,
        CandChannelHandleCall {
            func: helper_read,
            domain: ChannelDomain::DOMAIN_1,
            load_inst: hr_get_load,
            recv: hr_handle,
            method_sym: s_get,
            op: CandChannelOp::Read { key: Some(s_k0) },
        },
    );
    reactive.channel_api_calls.insert(
        d0_read_iid,
        ChannelApiCall::Read {
            domain: ChannelDomain::DOMAIN_0,
            key: Some(s_k0),
        },
    );
    reactive.channel_api_calls.insert(
        d1_read_iid,
        ChannelApiCall::Read {
            domain: ChannelDomain::DOMAIN_1,
            key: Some(s_k0),
        },
    );
    reactive.rebuild_derived_tables();

    let base = CallGraph::build_with_reactive(&m, &links, &reactive);
    let cfg = PtaConfig {
        reactive_model: Some(Arc::new(reactive)),
        ..PtaConfig::default()
    };
    let crate::dataflow::pta::PtaParts {
        graph: _,
        tables,
        stats,
    } = analyze(&m, &base, &cfg).into_parts();
    let oracle = Rung2AliasOracle::new(&m, tables, stats);

    let q_d0 = oracle.query(d0_read, d0_read_iid);
    assert!(!q_d0.has_unknown);
    assert_eq!(q_d0.sites.as_slice(), &[obj_site]);

    let q_cand = oracle.query(via_cand_read, via_cand_read_iid);
    assert!(!q_cand.has_unknown);
    assert_eq!(q_cand.sites.as_slice(), &[obj_site]);

    assert_eq!(
        oracle.scanned_concrete_sites_at(d1_read),
        Some(AllocSiteSet::new()),
        "DOMAIN_0 handle write must not leak into DOMAIN_1"
    );
}

#[test]
fn rebuild_derived_tables_with_module_derives_non_primitive_writers_for_root_sliced_pta() {
    let (mut m, cid) = make_esm_module();
    let s_k = m.sym.intern("slicedKey");
    let s_chan0 = m.sym.intern("ChanDomain0");
    let s_set = m.sym.intern("set");
    let s_get = m.sym.intern("get");
    let c_int = m.consts.intern(Const::Int32(42));

    // Unscanned heap-object writer for `"slicedKey"`.
    let (obj_writer, owb, _) =
        add_cls_fn(&mut m, cid, "unscannedObjWriter", FunctionKind::Function, 0);
    let written_site = InstId::new(m.insts.len() as u32);
    let written_obj = alloc_object(&mut m, owb);
    let ow_c0 = emit(
        &mut m,
        owb,
        Op::TryGetGlobal {
            name: s_chan0,
            default: None,
        },
    );
    let ow_set = emit(
        &mut m,
        owb,
        Op::LoadProp {
            object: ow_c0,
            name: s_set,
        },
    );
    let ow_key = load_string(&mut m, owb, "slicedKey");
    let ow_call_iid = InstId::new(m.insts.len() as u32);
    let _ = emit(
        &mut m,
        owb,
        Op::Call {
            callee: ow_set,
            this: Some(ow_c0),
            args: vec![ow_key, written_obj],
            kind: CallKind::Dynamic,
        },
    );
    emit_void(&mut m, owb, Op::Return { value: None });

    // Unscanned pure-primitive writer for `"slicedKey"` (must be filtered out of writer tables).
    let (_prim_writer, pwb, _) = add_cls_fn(
        &mut m,
        cid,
        "unscannedPrimWriter",
        FunctionKind::Function,
        0,
    );
    let pw_val = emit(&mut m, pwb, Op::LoadConst(c_int));
    let pw_c0 = emit(
        &mut m,
        pwb,
        Op::TryGetGlobal {
            name: s_chan0,
            default: None,
        },
    );
    let pw_set = emit(
        &mut m,
        pwb,
        Op::LoadProp {
            object: pw_c0,
            name: s_set,
        },
    );
    let pw_key = load_string(&mut m, pwb, "slicedKey");
    let pw_call_iid = InstId::new(m.insts.len() as u32);
    let _ = emit(
        &mut m,
        pwb,
        Op::Call {
            callee: pw_set,
            this: Some(pw_c0),
            args: vec![pw_key, pw_val],
            kind: CallKind::Dynamic,
        },
    );
    emit_void(&mut m, pwb, Op::Return { value: None });

    // Root reader function reading `"slicedKey"`.
    let (root_reader, rrb, _) = add_cls_fn(&mut m, cid, "rootReader", FunctionKind::Function, 0);
    let rr_c0 = emit(
        &mut m,
        rrb,
        Op::TryGetGlobal {
            name: s_chan0,
            default: None,
        },
    );
    let rr_get = emit(
        &mut m,
        rrb,
        Op::LoadProp {
            object: rr_c0,
            name: s_get,
        },
    );
    let rr_key = load_string(&mut m, rrb, "slicedKey");
    let rr_call_iid = InstId::new(m.insts.len() as u32);
    let rr_val = emit(
        &mut m,
        rrb,
        Op::Call {
            callee: rr_get,
            this: Some(rr_c0),
            args: vec![rr_key],
            kind: CallKind::Dynamic,
        },
    );
    emit_void(&mut m, rrb, Op::Return { value: None });

    let links = ModuleLinkTable::build(&m);
    let mut reactive = ReactiveModelIndex::from_es_accessors(&m);
    // Insert a stale load entry to verify non-grow-only rebuild when calls are present.
    reactive
        .cand_channel_handle_loads
        .insert(InstId::new(999_999), rr_val);
    reactive.cand_channel_handle_calls.insert(
        rr_call_iid,
        CandChannelHandleCall {
            func: root_reader,
            domain: ChannelDomain::DOMAIN_1,
            load_inst: InstId::new(0),
            recv: rr_c0,
            method_sym: s_get,
            op: CandChannelOp::PrimitiveNoop,
        },
    );
    reactive.rebuild_derived_tables();
    assert!(
        !reactive
            .cand_channel_handle_loads
            .contains_key(&InstId::new(999_999))
    );
    reactive.cand_channel_handle_calls.clear();
    reactive.cand_channel_handle_loads.clear();

    reactive.channel_api_calls.insert(
        ow_call_iid,
        ChannelApiCall::Write {
            domain: ChannelDomain::DOMAIN_0,
            key: Some(s_k),
            value: written_obj,
        },
    );
    reactive.channel_api_calls.insert(
        pw_call_iid,
        ChannelApiCall::Write {
            domain: ChannelDomain::DOMAIN_0,
            key: Some(s_k),
            value: pw_val,
        },
    );
    reactive.channel_api_calls.insert(
        rr_call_iid,
        ChannelApiCall::Read {
            domain: ChannelDomain::DOMAIN_0,
            key: Some(s_k),
        },
    );
    reactive.rebuild_derived_tables_with_module(&m, &links);

    assert_eq!(
        reactive.all_channel_writer_funcs(ChannelDomain::DOMAIN_0),
        &[obj_writer]
    );
    assert_eq!(
        reactive.channel_writer_funcs_for_key(ChannelDomain::DOMAIN_0, s_k),
        &[obj_writer]
    );
    assert!(
        reactive
            .dyn_channel_writer_funcs(ChannelDomain::DOMAIN_0)
            .is_empty()
    );
    assert_eq!(
        reactive.channel_write_site_count(ChannelDomain::DOMAIN_0),
        1
    );
    assert_eq!(
        reactive.dyn_channel_write_site_count(ChannelDomain::DOMAIN_0),
        0
    );

    let base_cg = CallGraph::build_with_reactive(&m, &links, &reactive);
    let cfg = PtaConfig {
        reactive_model: Some(Arc::new(reactive)),
        ..PtaConfig::default()
    };
    let crate::dataflow::pta::PtaParts {
        graph: _,
        tables,
        stats,
    } = analyze_with_links_and_roots(&m, &links, &base_cg, &cfg, Some(&[root_reader])).into_parts();
    assert!(stats.root_sliced);
    assert_eq!(
        stats.activations, 2,
        "`rootReader` and `unscannedObjWriter` must be activated while `unscannedPrimWriter` is skipped"
    );
    let oracle = Rung2AliasOracle::new(&m, tables, stats);
    let q = oracle.query(rr_val, rr_call_iid);
    assert!(!q.has_unknown);
    assert_eq!(q.sites.as_slice(), &[written_site]);
}

#[test]
fn domain2_and_domain3_isolate_writers_readers_and_canaries_across_all_four_domains() {
    assert_eq!(ChannelDomain::MAX_DOMAINS, 16);
    assert_eq!(ChannelDomain::COUNT, 16);
    assert_eq!(
        &ChannelDomain::ALL[..4],
        &[
            ChannelDomain::DOMAIN_0,
            ChannelDomain::DOMAIN_1,
            ChannelDomain::DOMAIN_2,
            ChannelDomain::DOMAIN_3,
        ]
    );
    for (expected_idx, dom) in ChannelDomain::ALL.into_iter().enumerate() {
        assert_eq!(dom.idx(), expected_idx);
        assert_eq!(dom.raw() as usize, expected_idx);
        assert_eq!(ChannelDomain::new(expected_idx as u8), Some(dom));
    }
    assert_eq!(ChannelDomain::new(16), None);
    assert_eq!(ChannelDomain::new(99), None);

    let (mut m, cid) = make_esm_module();
    let s_shared = m.sym.intern("sharedKey");
    let s_set = m.sym.intern("set");
    let s_get = m.sym.intern("get");
    let s_chan: [Sym; 4] = [
        m.sym.intern("ChanDomain0"),
        m.sym.intern("ChanDomain1"),
        m.sym.intern("ChanDomain2"),
        m.sym.intern("ChanDomain3"),
    ];
    let c_empty = m.consts.intern_object([]);

    // Four separate writer functions, one per `ChannelDomain`, each writing `"sharedKey"`.
    let mut writer_fns = Vec::new();
    let mut shared_sites = Vec::new();
    let mut write_iids = Vec::new();
    for (di, &ch_sym) in s_chan.iter().enumerate() {
        let fname = format!("writerDomain{di}");
        let (wf, wb, _) = add_cls_fn(&mut m, cid, &fname, FunctionKind::Function, 0);
        let obj_site = InstId::new(m.insts.len() as u32);
        let obj_val = emit(&mut m, wb, Op::AllocObject { shape: c_empty });
        let ch_g = emit(
            &mut m,
            wb,
            Op::TryGetGlobal {
                name: ch_sym,
                default: None,
            },
        );
        let ch_set = emit(
            &mut m,
            wb,
            Op::LoadProp {
                object: ch_g,
                name: s_set,
            },
        );
        let k_val = load_string(&mut m, wb, "sharedKey");
        let w_iid = InstId::new(m.insts.len() as u32);
        let _ = emit(
            &mut m,
            wb,
            Op::Call {
                callee: ch_set,
                this: Some(ch_g),
                args: vec![k_val, obj_val],
                kind: CallKind::Dynamic,
            },
        );
        emit_void(&mut m, wb, Op::Return { value: None });
        writer_fns.push(wf);
        shared_sites.push(obj_site);
        write_iids.push((w_iid, obj_val));
    }

    // Extra writes on `DOMAIN_2` so `DOMAIN_2` exceeds `max_exact_catchall_writes: 2`
    // (activating `StorageCanaryGroup` catch-all canary for `DOMAIN_2`!) and escapes via `Throw`.
    let (d2_mega_writer, d2b, _) =
        add_cls_fn(&mut m, cid, "writerDomain2Mega", FunctionKind::Function, 0);
    let d2_g = emit(
        &mut m,
        d2b,
        Op::TryGetGlobal {
            name: s_chan[2],
            default: None,
        },
    );
    let d2_set = emit(
        &mut m,
        d2b,
        Op::LoadProp {
            object: d2_g,
            name: s_set,
        },
    );
    let mut d2_extra_writes = Vec::new();
    for idx in 0..3 {
        let k_str = format!("d2_extra_{idx}");
        let k_sym = m.sym.intern(&k_str);
        let k_val = load_string(&mut m, d2b, &k_str);
        let extra_site = InstId::new(m.insts.len() as u32);
        let extra_obj = emit(&mut m, d2b, Op::AllocObject { shape: c_empty });
        let w_iid = InstId::new(m.insts.len() as u32);
        let _ = emit(
            &mut m,
            d2b,
            Op::Call {
                callee: d2_set,
                this: Some(d2_g),
                args: vec![k_val, extra_obj],
                kind: CallKind::Dynamic,
            },
        );
        d2_extra_writes.push((w_iid, k_sym, extra_obj, extra_site));
    }
    emit_void(&mut m, d2b, Op::Return { value: None });

    let (main_fn, mb, mp) = add_cls_fn(&mut m, cid, "func_main_0", FunctionKind::Function, 1);
    let dyn_key = mp[3];
    for &wf in &writer_fns {
        let f_val = closure_of(&mut m, mb, wf);
        let _ = emit(
            &mut m,
            mb,
            Op::Call {
                callee: f_val,
                this: None,
                args: Vec::new(),
                kind: CallKind::Dynamic,
            },
        );
    }
    let d2m_val = closure_of(&mut m, mb, d2_mega_writer);
    let _ = emit(
        &mut m,
        mb,
        Op::Call {
            callee: d2m_val,
            this: None,
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );

    // Read `"sharedKey"` from each of the 4 domains (`DOMAIN_3` via `NewHandle` + `CandChannelHandleCall`).
    let mut read_calls = Vec::new();
    for &ch_sym in &s_chan[..3] {
        let ch_g = emit(
            &mut m,
            mb,
            Op::TryGetGlobal {
                name: ch_sym,
                default: None,
            },
        );
        let ch_get = emit(
            &mut m,
            mb,
            Op::LoadProp {
                object: ch_g,
                name: s_get,
            },
        );
        let k_val = load_string(&mut m, mb, "sharedKey");
        let r_iid = InstId::new(m.insts.len() as u32);
        let r_val = emit(
            &mut m,
            mb,
            Op::Call {
                callee: ch_get,
                this: Some(ch_g),
                args: vec![k_val],
                kind: CallKind::Dynamic,
            },
        );
        read_calls.push((r_iid, r_val));
    }

    let d3_ctor = emit(
        &mut m,
        mb,
        Op::TryGetGlobal {
            name: s_chan[3],
            default: None,
        },
    );
    let d3_handle_iid = InstId::new(m.insts.len() as u32);
    let d3_handle = emit(
        &mut m,
        mb,
        Op::Call {
            callee: d3_ctor,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
    );
    let d3_get_load = InstId::new(m.insts.len() as u32);
    let d3_get = emit(
        &mut m,
        mb,
        Op::LoadProp {
            object: d3_handle,
            name: s_get,
        },
    );
    let d3_key = load_string(&mut m, mb, "sharedKey");
    let d3_read_iid = InstId::new(m.insts.len() as u32);
    let d3_read_val = emit(
        &mut m,
        mb,
        Op::Call {
            callee: d3_get,
            this: Some(d3_handle),
            args: vec![d3_key],
            kind: CallKind::Dynamic,
        },
    );
    read_calls.push((d3_read_iid, d3_read_val));

    // Dynamic read on `DOMAIN_2` followed by `Throw` to taint `DOMAIN_2`'s canary group ONLY!
    let d2_glob = emit(
        &mut m,
        mb,
        Op::TryGetGlobal {
            name: s_chan[2],
            default: None,
        },
    );
    let d2_get = emit(
        &mut m,
        mb,
        Op::LoadProp {
            object: d2_glob,
            name: s_get,
        },
    );
    let d2_dyn_read_iid = InstId::new(m.insts.len() as u32);
    let d2_dyn_read_val = emit(
        &mut m,
        mb,
        Op::Call {
            callee: d2_get,
            this: Some(d2_glob),
            args: vec![dyn_key],
            kind: CallKind::Dynamic,
        },
    );
    emit_void(
        &mut m,
        mb,
        Op::Throw {
            value: d2_dyn_read_val,
        },
    );

    let links = ModuleLinkTable::build(&m);
    let mut reactive = ReactiveModelIndex::from_es_accessors(&m);
    for (di, &(w_iid, obj_val)) in write_iids.iter().enumerate() {
        reactive.channel_api_calls.insert(
            w_iid,
            ChannelApiCall::Write {
                domain: ChannelDomain::ALL[di],
                key: Some(s_shared),
                value: obj_val,
            },
        );
    }
    for &(w_iid, k_sym, extra_obj, _) in &d2_extra_writes {
        reactive.channel_api_calls.insert(
            w_iid,
            ChannelApiCall::Write {
                domain: ChannelDomain::DOMAIN_2,
                key: Some(k_sym),
                value: extra_obj,
            },
        );
    }
    for (&(r_iid, _), &dom) in read_calls[..3].iter().zip(&ChannelDomain::ALL[..3]) {
        reactive.channel_api_calls.insert(
            r_iid,
            ChannelApiCall::Read {
                domain: dom,
                key: Some(s_shared),
            },
        );
    }
    reactive.channel_api_calls.insert(
        d3_handle_iid,
        ChannelApiCall::NewHandle {
            domain: ChannelDomain::DOMAIN_3,
            init_obj: None,
        },
    );
    reactive.cand_channel_handle_calls.insert(
        d3_read_iid,
        CandChannelHandleCall {
            func: main_fn,
            domain: ChannelDomain::DOMAIN_3,
            load_inst: d3_get_load,
            recv: d3_handle,
            method_sym: s_get,
            op: CandChannelOp::Read {
                key: Some(s_shared),
            },
        },
    );
    reactive.channel_api_calls.insert(
        d2_dyn_read_iid,
        ChannelApiCall::Read {
            domain: ChannelDomain::DOMAIN_2,
            key: None,
        },
    );
    reactive.rebuild_derived_tables_with_module(&m, &links);

    // Verify per-domain `ReactiveModelIndex` tables are disjoint across all 4 domains.
    assert_eq!(
        reactive.all_channel_writer_funcs(ChannelDomain::DOMAIN_0),
        &[writer_fns[0]]
    );
    assert_eq!(
        reactive.all_channel_writer_funcs(ChannelDomain::DOMAIN_1),
        &[writer_fns[1]]
    );
    assert_eq!(
        reactive.all_channel_writer_funcs(ChannelDomain::DOMAIN_2),
        &[writer_fns[2], d2_mega_writer]
    );
    assert_eq!(
        reactive.all_channel_writer_funcs(ChannelDomain::DOMAIN_3),
        &[writer_fns[3]]
    );
    for (di, &dom) in ChannelDomain::ALL[..4].iter().enumerate() {
        assert_eq!(
            reactive.channel_writer_funcs_for_key(dom, s_shared),
            &[writer_fns[di]]
        );
        assert!(reactive.dyn_channel_writer_funcs(dom).is_empty());
        assert_eq!(
            reactive.has_any_dyn_channel_read(dom),
            dom == ChannelDomain::DOMAIN_2
        );
    }
    for &dom in &ChannelDomain::ALL[4..] {
        assert!(reactive.all_channel_writer_funcs(dom).is_empty());
        assert!(reactive.dyn_channel_writer_funcs(dom).is_empty());
        assert!(!reactive.has_any_dyn_channel_read(dom));
        assert_eq!(reactive.channel_write_site_count(dom), 0);
    }
    assert_eq!(
        reactive.channel_write_site_count(ChannelDomain::DOMAIN_2),
        4
    );
    assert_eq!(
        reactive.channel_write_site_count(ChannelDomain::DOMAIN_3),
        1
    );

    let base = CallGraph::build_with_reactive(&m, &links, &reactive);
    let cfg = PtaConfig {
        reactive_model: Some(Arc::new(reactive)),
        canary_policy: ChannelCanaryPolicy {
            max_exact_catchall_writes: 2,
            max_exact_wildcard_writes: 2,
        },
        ..PtaConfig::default()
    };
    let crate::dataflow::pta::PtaParts {
        graph: _,
        tables,
        stats,
    } = analyze(&m, &base, &cfg).into_parts();
    let oracle = Rung2AliasOracle::new(&m, tables, stats);

    // Every domain reads ONLY its own `"sharedKey"` allocation site (zero cross-domain collision).
    for (di, (&(r_iid, r_val), &expected_site)) in read_calls.iter().zip(&shared_sites).enumerate()
    {
        let q = oracle.query(r_val, r_iid);
        assert!(!q.has_unknown, "domain {di} read must remain complete");
        assert_eq!(
            q.sites.as_slice(),
            &[expected_site],
            "domain {di} read must resolve solely to its own domain writer"
        );
    }

    // `DOMAIN_2`'s canary group escaped via `Throw`, tainting `DOMAIN_2` sites ONLY,
    // while `DOMAIN_0`, `DOMAIN_1`, and `DOMAIN_3` sites remain completely unescaped!
    assert_eq!(
        oracle.rung2_site_may_escape_to_host(shared_sites[0]),
        Some(false)
    );
    assert_eq!(
        oracle.rung2_site_may_escape_to_host(shared_sites[1]),
        Some(false)
    );
    assert_eq!(
        oracle.rung2_site_may_escape_to_host(shared_sites[2]),
        Some(true)
    );
    assert_eq!(
        oracle.rung2_site_may_escape_to_host(shared_sites[3]),
        Some(false)
    );
    for &(_, _, _, extra_site) in &d2_extra_writes {
        assert_eq!(oracle.rung2_site_may_escape_to_host(extra_site), Some(true));
    }
}

#[test]
fn channel_registry_16_domains_and_reactive_model_merge_preserve_msb_canary_isolation() {
    use crate::callgraph::ChannelRegistry;

    let mut reg = ChannelRegistry::new();
    assert!(reg.is_empty());
    assert_eq!(reg.len(), 0);
    for slot in 0..ChannelDomain::MAX_DOMAINS {
        let name = format!("chan_{slot}");
        let dom = reg.register(&name).expect("16 slots available");
        assert_eq!(dom.idx(), slot);
        // Idempotent re-registration returns the same slot without consuming another.
        assert_eq!(reg.register(&name), Some(dom));
        assert_eq!(reg.lookup(&name), Some(dom));
        assert_eq!(reg.name_of(dom), Some(name.as_str()));
    }
    assert_eq!(reg.len(), 16);
    assert!(!reg.is_empty());
    assert_eq!(reg.register("chan_overflow_16"), None);
    assert_eq!(reg.lookup("chan_overflow_16"), None);
    let iter_pairs: Vec<(&str, ChannelDomain)> = reg.iter().collect();
    assert_eq!(iter_pairs.len(), 16);
    assert_eq!(iter_pairs[0], ("chan_0", ChannelDomain::DOMAIN_0));
    assert_eq!(iter_pairs[15], ("chan_15", ChannelDomain::ALL[15]));

    let dom_hi = reg.lookup("chan_15").expect("slot 15");
    assert_eq!(dom_hi.raw(), 15);
    let dom_mid = reg.lookup("chan_9").expect("slot 9");
    assert_eq!(dom_mid.raw(), 9);

    let (mut m, cid) = make_esm_module();
    let s_k = m.sym.intern("payloadKey");
    let s_set = m.sym.intern("set");
    let s_get = m.sym.intern("get");
    let s_c9 = m.sym.intern("ChanBus9");
    let s_c15 = m.sym.intern("ChanBus15");
    let c_empty = m.consts.intern_object([]);

    // Domain 9 writer (clean, single write).
    let (w9_fn, w9b, _) = add_cls_fn(&mut m, cid, "writerDom9", FunctionKind::Function, 0);
    let site9 = InstId::new(m.insts.len() as u32);
    let obj9 = emit(&mut m, w9b, Op::AllocObject { shape: c_empty });
    let g9 = emit(
        &mut m,
        w9b,
        Op::TryGetGlobal {
            name: s_c9,
            default: None,
        },
    );
    let set9 = emit(
        &mut m,
        w9b,
        Op::LoadProp {
            object: g9,
            name: s_set,
        },
    );
    let k9 = load_string(&mut m, w9b, "payloadKey");
    let w9_iid = InstId::new(m.insts.len() as u32);
    let _ = emit(
        &mut m,
        w9b,
        Op::Call {
            callee: set9,
            this: Some(g9),
            args: vec![k9, obj9],
            kind: CallKind::Dynamic,
        },
    );
    emit_void(&mut m, w9b, Op::Return { value: None });

    // Domain 15 writer (exceeds max_exact_catchall_writes = 1 -> activates view_idx 62/63 on u64 MSB!).
    let (w15_fn, w15b, _) = add_cls_fn(&mut m, cid, "writerDom15", FunctionKind::Function, 0);
    let site15 = InstId::new(m.insts.len() as u32);
    let obj15 = emit(&mut m, w15b, Op::AllocObject { shape: c_empty });
    let g15 = emit(
        &mut m,
        w15b,
        Op::TryGetGlobal {
            name: s_c15,
            default: None,
        },
    );
    let set15 = emit(
        &mut m,
        w15b,
        Op::LoadProp {
            object: g15,
            name: s_set,
        },
    );
    let k15 = load_string(&mut m, w15b, "payloadKey");
    let w15_iid = InstId::new(m.insts.len() as u32);
    let _ = emit(
        &mut m,
        w15b,
        Op::Call {
            callee: set15,
            this: Some(g15),
            args: vec![k15, obj15],
            kind: CallKind::Dynamic,
        },
    );
    let extra15_site = InstId::new(m.insts.len() as u32);
    let extra15 = emit(&mut m, w15b, Op::AllocObject { shape: c_empty });
    let k15_extra = load_string(&mut m, w15b, "otherKey");
    let s_other = m.sym.intern("otherKey");
    let w15_extra_iid = InstId::new(m.insts.len() as u32);
    let _ = emit(
        &mut m,
        w15b,
        Op::Call {
            callee: set15,
            this: Some(g15),
            args: vec![k15_extra, extra15],
            kind: CallKind::Dynamic,
        },
    );
    emit_void(&mut m, w15b, Op::Return { value: None });

    let (main_fn, mb, mp) = add_cls_fn(&mut m, cid, "entryMain", FunctionKind::Function, 1);
    m.func_mut(main_fn).unwrap().role = erek_ir::FuncRole::ModuleInit;
    let dyn_k = mp[3];
    for wf in [w9_fn, w15_fn] {
        let fv = closure_of(&mut m, mb, wf);
        let _ = emit(
            &mut m,
            mb,
            Op::Call {
                callee: fv,
                this: None,
                args: Vec::new(),
                kind: CallKind::Dynamic,
            },
        );
    }
    let g9_m = emit(
        &mut m,
        mb,
        Op::TryGetGlobal {
            name: s_c9,
            default: None,
        },
    );
    let get9 = emit(
        &mut m,
        mb,
        Op::LoadProp {
            object: g9_m,
            name: s_get,
        },
    );
    let rk9 = load_string(&mut m, mb, "payloadKey");
    let r9_iid = InstId::new(m.insts.len() as u32);
    let r9_val = emit(
        &mut m,
        mb,
        Op::Call {
            callee: get9,
            this: Some(g9_m),
            args: vec![rk9],
            kind: CallKind::Dynamic,
        },
    );

    let g15_m = emit(
        &mut m,
        mb,
        Op::TryGetGlobal {
            name: s_c15,
            default: None,
        },
    );
    let get15 = emit(
        &mut m,
        mb,
        Op::LoadProp {
            object: g15_m,
            name: s_get,
        },
    );
    let rk15 = load_string(&mut m, mb, "payloadKey");
    let r15_iid = InstId::new(m.insts.len() as u32);
    let r15_val = emit(
        &mut m,
        mb,
        Op::Call {
            callee: get15,
            this: Some(g15_m),
            args: vec![rk15],
            kind: CallKind::Dynamic,
        },
    );
    let r15_dyn_iid = InstId::new(m.insts.len() as u32);
    let r15_dyn_val = emit(
        &mut m,
        mb,
        Op::Call {
            callee: get15,
            this: Some(g15_m),
            args: vec![dyn_k],
            kind: CallKind::Dynamic,
        },
    );
    emit_void(&mut m, mb, Op::Throw { value: r15_dyn_val });

    let links = ModuleLinkTable::build(&m);
    let mut model_a = ReactiveModelIndex::from_es_accessors(&m);
    assert_eq!(
        model_a.channel_registry.register("host_bus"),
        Some(ChannelDomain::DOMAIN_0)
    );
    assert_eq!(
        model_a.channel_registry.register("shared_bus"),
        Some(ChannelDomain::DOMAIN_1)
    );
    model_a.lifecycle_entry_funcs.push(w9_fn);
    model_a.channel_api_calls.insert(
        w9_iid,
        ChannelApiCall::Write {
            domain: dom_mid,
            key: Some(s_k),
            value: obj9,
        },
    );
    model_a.channel_api_calls.insert(
        r9_iid,
        ChannelApiCall::Read {
            domain: dom_mid,
            key: Some(s_k),
        },
    );
    model_a.rebuild_derived_tables_with_module(&m, &links);

    let mut model_b = ReactiveModelIndex::from_es_accessors(&m);
    assert_eq!(
        model_b.channel_registry.register("shared_bus"),
        Some(ChannelDomain::DOMAIN_0)
    );
    assert_eq!(
        model_b.channel_registry.register("guest_bus"),
        Some(ChannelDomain::DOMAIN_1)
    );
    model_b.lifecycle_entry_funcs.push(w9_fn);
    model_b.lifecycle_entry_funcs.push(w15_fn);
    model_b.channel_api_calls.insert(
        w15_iid,
        ChannelApiCall::Write {
            domain: dom_hi,
            key: Some(s_k),
            value: obj15,
        },
    );
    model_b.channel_api_calls.insert(
        w15_extra_iid,
        ChannelApiCall::Write {
            domain: dom_hi,
            key: Some(s_other),
            value: extra15,
        },
    );
    model_b.channel_api_calls.insert(
        r15_iid,
        ChannelApiCall::Read {
            domain: dom_hi,
            key: Some(s_k),
        },
    );
    model_b.channel_api_calls.insert(
        r15_dyn_iid,
        ChannelApiCall::Read {
            domain: dom_hi,
            key: None,
        },
    );
    model_b.rebuild_derived_tables_with_module(&m, &links);

    model_a.merge(model_b);
    assert_eq!(
        model_a.channel_registry.iter().collect::<Vec<_>>(),
        vec![
            ("host_bus", ChannelDomain::DOMAIN_0),
            ("shared_bus", ChannelDomain::DOMAIN_1),
            ("guest_bus", ChannelDomain::DOMAIN_2),
        ]
    );
    assert_eq!(model_a.lifecycle_entry_funcs, vec![w9_fn, w15_fn]);
    assert_eq!(model_a.all_channel_writer_funcs(dom_mid), &[w9_fn]);
    assert_eq!(model_a.all_channel_writer_funcs(dom_hi), &[w15_fn]);
    assert!(model_a.has_any_dyn_channel_read(dom_hi));
    assert!(!model_a.has_any_dyn_channel_read(dom_mid));
    assert_eq!(model_a.channel_write_site_count(dom_hi), 2);

    let base = CallGraph::build_with_reactive(&m, &links, &model_a);
    let cfg = PtaConfig {
        reactive_model: Some(Arc::new(model_a)),
        canary_policy: ChannelCanaryPolicy {
            max_exact_catchall_writes: 1,
            max_exact_wildcard_writes: 1,
        },
        ..PtaConfig::default()
    };
    let crate::dataflow::pta::PtaParts {
        graph: _,
        tables,
        stats,
    } = analyze(&m, &base, &cfg).into_parts();
    let oracle = Rung2AliasOracle::new(&m, tables, stats);

    let q9 = oracle.query(r9_val, r9_iid);
    assert!(!q9.has_unknown);
    assert_eq!(q9.sites.as_slice(), &[site9]);

    let q15 = oracle.query(r15_val, r15_iid);
    assert!(!q15.has_unknown);
    assert_eq!(q15.sites.as_slice(), &[site15]);

    assert_eq!(oracle.rung2_site_may_escape_to_host(site9), Some(false));
    assert_eq!(oracle.rung2_site_may_escape_to_host(site15), Some(true));
    assert_eq!(
        oracle.rung2_site_may_escape_to_host(extra15_site),
        Some(true)
    );
}

#[test]
fn for_each_wrapped_update_dispatches_element_method_and_skips_unset_sibling_unknown() {
    let (mut m, cid) = make_esm_module();
    let s_val = m.sym.intern("val");
    let s_idx = m.sym.intern("idx");
    let s_get_val = m.sym.intern("getVal");
    let s_iter_helper = m.sym.intern("iterWrapped");
    let s_unknown_cb = m.sym.intern("extGen");
    let s_slot = m.sym.intern("slot");

    let (fn_get_val, gvb, gvp) = add_cls_fn(&mut m, cid, "getVal", FunctionKind::Function, 0);
    let val_payload_site = InstId::new(m.insts.len() as u32);
    let val_payload = alloc_object(&mut m, gvb);
    let gv_ret_iid = emit_void(
        &mut m,
        gvb,
        Op::Return {
            value: Some(val_payload),
        },
    );

    let (cb_fn, cbb, cbp) = add_cls_fn(&mut m, cid, "renderWrapped", FunctionKind::Function, 1);
    let w_param = cbp[3];
    let w_val = emit(
        &mut m,
        cbb,
        Op::LoadProp {
            object: w_param,
            name: s_val,
        },
    );
    let gv_callee = emit(
        &mut m,
        cbb,
        Op::LoadProp {
            object: w_val,
            name: s_get_val,
        },
    );
    let get_val_call_iid = InstId::new(m.insts.len() as u32);
    let gv_res = emit(
        &mut m,
        cbb,
        Op::Call {
            callee: gv_callee,
            this: Some(w_val),
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );
    let w_idx = emit(
        &mut m,
        cbb,
        Op::LoadProp {
            object: w_param,
            name: s_idx,
        },
    );
    // Store `w.idx` alongside a known marker object so any `Obj::Unknown` synthesized
    // on `w.idx` would pollute `probe_box.slot`.
    let probe_box = alloc_object(&mut m, cbb);
    let probe_marker_site = InstId::new(m.insts.len() as u32);
    let probe_marker = alloc_object(&mut m, cbb);
    emit_void(
        &mut m,
        cbb,
        Op::StoreProp {
            object: probe_box,
            name: s_slot,
            value: w_idx,
        },
    );
    emit_void(
        &mut m,
        cbb,
        Op::StoreProp {
            object: probe_box,
            name: s_slot,
            value: probe_marker,
        },
    );
    let read_probe = emit(
        &mut m,
        cbb,
        Op::LoadProp {
            object: probe_box,
            name: s_slot,
        },
    );
    let cb_ret_iid = emit_void(&mut m, cbb, Op::Return { value: None });

    let (_main, mb, _) = add_cls_fn(&mut m, cid, "func_main_0", FunctionKind::Function, 0);
    let c_get_val_k = m.consts.intern(Const::String(s_get_val));
    let c_get_val_m = m.consts.intern(Const::method_ref(fn_get_val));
    let elem_shape = m
        .consts
        .intern_object([ObjectEntry::new(c_get_val_k, c_get_val_m)]);
    let elem_site = InstId::new(m.insts.len() as u32);
    let elem_obj = emit(&mut m, mb, Op::AllocObject { shape: elem_shape });

    let arr = emit(&mut m, mb, Op::AllocArray { shape: None });
    let c_zero = m.consts.intern(Const::Int32(0));
    let zero_v = emit(&mut m, mb, Op::LoadConst(c_zero));
    emit_void(
        &mut m,
        mb,
        Op::StorePropIdx {
            object: arr,
            index: zero_v,
            value: elem_obj,
        },
    );
    let cb_clos = closure_of(&mut m, mb, cb_fn);
    let iter_fn = emit(
        &mut m,
        mb,
        Op::TryGetGlobal {
            name: s_iter_helper,
            default: None,
        },
    );
    let iter_call_iid = InstId::new(m.insts.len() as u32);
    let _ = emit(
        &mut m,
        mb,
        Op::Call {
            callee: iter_fn,
            this: None,
            args: vec![arr, cb_clos],
            kind: CallKind::Direct,
        },
    );

    // Second wrapped-iteration site with an unknown generator operand to verify
    // `call_unknown` + `TaintEscape` propagation on yielded elements.
    let esc_elem_site = InstId::new(m.insts.len() as u32);
    let esc_elem = alloc_object(&mut m, mb);
    let esc_arr = emit(&mut m, mb, Op::AllocArray { shape: None });
    emit_void(
        &mut m,
        mb,
        Op::StorePropIdx {
            object: esc_arr,
            index: zero_v,
            value: esc_elem,
        },
    );
    let unknown_cb = emit(
        &mut m,
        mb,
        Op::TryGetGlobal {
            name: s_unknown_cb,
            default: None,
        },
    );
    let unk_iter_call_iid = InstId::new(m.insts.len() as u32);
    let _ = emit(
        &mut m,
        mb,
        Op::Call {
            callee: iter_fn,
            this: None,
            args: vec![esc_arr, unknown_cb],
            kind: CallKind::Direct,
        },
    );
    emit_void(&mut m, mb, Op::Return { value: None });

    let links = ModuleLinkTable::build(&m);
    let mut reactive = ReactiveModelIndex::from_es_accessors(&m);
    reactive.view_render_calls.insert(
        iter_call_iid,
        ViewRenderCall::ForEachWrappedUpdate {
            arr,
            wrap_field: s_val,
            generators: vec![cb_clos].into_boxed_slice(),
        },
    );
    reactive.view_render_calls.insert(
        unk_iter_call_iid,
        ViewRenderCall::ForEachWrappedUpdate {
            arr: esc_arr,
            wrap_field: s_val,
            generators: vec![unknown_cb].into_boxed_slice(),
        },
    );

    let base = CallGraph::build_with_reactive(&m, &links, &reactive);
    let cfg = PtaConfig {
        reactive_model: Some(Arc::new(reactive)),
        ..PtaConfig::default()
    };
    let crate::dataflow::pta::PtaParts {
        graph: pta_cg,
        tables,
        stats,
    } = analyze(&m, &base, &cfg).into_parts();
    assert!(!stats.capped);
    let oracle = Rung2AliasOracle::new(&m, tables, stats);

    assert_eq!(pta_cg.callees_of_call_at(iter_call_iid), &[cb_fn]);
    assert_eq!(pta_cg.callees_of_call_at(get_val_call_iid), &[fn_get_val]);
    assert!(
        pta_cg
            .edge_at(get_val_call_iid)
            .is_some_and(|e| e.resolution_complete)
    );

    let q_val = oracle.query(w_val, cb_ret_iid);
    assert!(!q_val.has_unknown, "expected exact elemObj, got {q_val:?}");
    assert_eq!(q_val.sites.as_slice(), &[elem_site]);

    let q_this = oracle.query(gvp[2], gv_ret_iid);
    assert!(
        !q_this.has_unknown,
        "expected exact receiver, got {q_this:?}"
    );
    assert_eq!(q_this.sites.as_slice(), &[elem_site]);

    let q_res = oracle.query(gv_res, cb_ret_iid);
    assert!(
        !q_res.has_unknown,
        "expected exact getVal return, got {q_res:?}"
    );
    assert_eq!(q_res.sites.as_slice(), &[val_payload_site]);
    assert_eq!(oracle.site_may_escape_to_host(elem_site), Some(false));

    // Unset sibling property `w.idx` stays empty and does NOT synthesize `Obj::Unknown`.
    assert!(oracle.query(w_idx, cb_ret_iid).sites.is_empty());
    assert_eq!(
        oracle.scanned_concrete_sites_at(w_idx),
        Some(AllocSiteSet::new())
    );
    let q_probe = oracle.query(read_probe, cb_ret_iid);
    assert!(
        !q_probe.has_unknown,
        "w.idx synthesized Obj::Unknown into probe_box.slot: {q_probe:?}"
    );
    assert_eq!(q_probe.sites.as_slice(), &[probe_marker_site]);

    // Unknown generator marks its call site incomplete and escapes yielded elements.
    assert!(
        !pta_cg
            .edge_at(unk_iter_call_iid)
            .is_some_and(|e| e.resolution_complete)
    );
    assert_eq!(oracle.site_may_escape_to_host(esc_elem_site), Some(true));
}

#[test]
fn view_render_callbacks_activates_all_callbacks_and_seals_local_allocs() {
    let (mut m, cid) = make_esm_module();
    let s_get_state = m.sym.intern("getState");
    let s_render = m.sym.intern("render");
    let s_slot = m.sym.intern("slot");
    let s_on_secondary = m.sym.intern("onSecondary");
    let s_on_tertiary = m.sym.intern("onTertiary");
    let s_register_hooks = m.sym.intern("__registerLifecycleCallbacks");

    let (ctor_fn, ctor_bb, ctor_p) =
        add_cls_fn(&mut m, cid, "ListHost", FunctionKind::Constructor, 0);
    emit_void(
        &mut m,
        ctor_bb,
        Op::Return {
            value: Some(ctor_p[2]),
        },
    );

    let (fn_get_state, gsb, _) = add_cls_fn(&mut m, cid, "getState", FunctionKind::Function, 0);
    let state_payload_site = InstId::new(m.insts.len() as u32);
    let state_payload = alloc_object(&mut m, gsb);
    emit_void(
        &mut m,
        gsb,
        Op::Return {
            value: Some(state_payload),
        },
    );

    // Callback 1: `(from, to) => { const self = lex[0]; const st = self.getState(); ... }`
    let (cb1_fn, cb1_bb, _) = add_cls_fn(&mut m, cid, "onPrimaryCb", FunctionKind::Function, 2);
    let cb1_self = emit(
        &mut m,
        cb1_bb,
        Op::GetLexVar {
            env: erek_ir::EnvBase::Current,
            level: 0,
            slot: 0,
            kind: erek_ir::LexEnvKind::Plain,
        },
    );
    let gs_callee = emit(
        &mut m,
        cb1_bb,
        Op::LoadProp {
            object: cb1_self,
            name: s_get_state,
        },
    );
    let state_call_iid = InstId::new(m.insts.len() as u32);
    let state_res = emit(
        &mut m,
        cb1_bb,
        Op::Call {
            callee: gs_callee,
            this: Some(cb1_self),
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );
    let box1 = alloc_object(&mut m, cb1_bb);
    let local1_site = InstId::new(m.insts.len() as u32);
    let local1 = alloc_object(&mut m, cb1_bb);
    emit_void(
        &mut m,
        cb1_bb,
        Op::StoreProp {
            object: box1,
            name: s_slot,
            value: local1,
        },
    );
    let read_local1 = emit(
        &mut m,
        cb1_bb,
        Op::LoadProp {
            object: box1,
            name: s_slot,
        },
    );
    let cb1_ret_iid = emit_void(&mut m, cb1_bb, Op::Return { value: None });

    // Callback 2: `(idx) => { const self = lex[0]; const local2 = {}; ... }`
    let (cb2_fn, cb2_bb, _) = add_cls_fn(&mut m, cid, "onSecondaryCb", FunctionKind::Function, 1);
    let cb2_self = emit(
        &mut m,
        cb2_bb,
        Op::GetLexVar {
            env: erek_ir::EnvBase::Current,
            level: 0,
            slot: 0,
            kind: erek_ir::LexEnvKind::Plain,
        },
    );
    let box2 = alloc_object(&mut m, cb2_bb);
    let local2_site = InstId::new(m.insts.len() as u32);
    let local2 = alloc_object(&mut m, cb2_bb);
    emit_void(
        &mut m,
        cb2_bb,
        Op::StoreProp {
            object: box2,
            name: s_slot,
            value: local2,
        },
    );
    let read_local2 = emit(
        &mut m,
        cb2_bb,
        Op::LoadProp {
            object: box2,
            name: s_slot,
        },
    );
    let cb2_ret_iid = emit_void(&mut m, cb2_bb, Op::Return { value: None });

    // Callback 3: `(idx) => { const self = lex[0]; const local3 = {}; ... }`
    let (cb3_fn, cb3_bb, _) = add_cls_fn(&mut m, cid, "onTertiaryCb", FunctionKind::Function, 1);
    let cb3_self = emit(
        &mut m,
        cb3_bb,
        Op::GetLexVar {
            env: erek_ir::EnvBase::Current,
            level: 0,
            slot: 0,
            kind: erek_ir::LexEnvKind::Plain,
        },
    );
    let box3 = alloc_object(&mut m, cb3_bb);
    let local3_site = InstId::new(m.insts.len() as u32);
    let local3 = alloc_object(&mut m, cb3_bb);
    emit_void(
        &mut m,
        cb3_bb,
        Op::StoreProp {
            object: box3,
            name: s_slot,
            value: local3,
        },
    );
    let read_local3 = emit(
        &mut m,
        cb3_bb,
        Op::LoadProp {
            object: box3,
            name: s_slot,
        },
    );
    let cb3_ret_iid = emit_void(&mut m, cb3_bb, Op::Return { value: None });

    // `render()` captures `this`, allocates `cb1`, `cb2`, `cb3` (plus an options bag
    // `{ onSecondary: cb2, onTertiary: cb3 }`), and invokes the multi-callback hook.
    let (fn_render, rb, rp) = add_cls_fn(&mut m, cid, "render", FunctionKind::Function, 0);
    let _ = new_lex_env(&mut m, rb);
    emit_void(
        &mut m,
        rb,
        Op::PutLexVar {
            env: erek_ir::EnvBase::Current,
            level: 0,
            slot: 0,
            value: rp[2],
            kind: erek_ir::LexEnvKind::Plain,
        },
    );
    let cb1 = closure_of(&mut m, rb, cb1_fn);
    let ValueDef::Inst(cb1_clos_site) = m.value(cb1).unwrap().def else {
        panic!("expected AllocClosure inst")
    };
    let cb2 = closure_of(&mut m, rb, cb2_fn);
    let ValueDef::Inst(cb2_clos_site) = m.value(cb2).unwrap().def else {
        panic!("expected AllocClosure inst")
    };
    let cb3 = closure_of(&mut m, rb, cb3_fn);
    let ValueDef::Inst(cb3_clos_site) = m.value(cb3).unwrap().def else {
        panic!("expected AllocClosure inst")
    };
    let opts_site = InstId::new(m.insts.len() as u32);
    let opts = alloc_object(&mut m, rb);
    emit_void(
        &mut m,
        rb,
        Op::StoreProp {
            object: opts,
            name: s_on_secondary,
            value: cb2,
        },
    );
    emit_void(
        &mut m,
        rb,
        Op::StoreProp {
            object: opts,
            name: s_on_tertiary,
            value: cb3,
        },
    );
    let hook_fn = emit(
        &mut m,
        rb,
        Op::TryGetGlobal {
            name: s_register_hooks,
            default: None,
        },
    );
    let multi_cb_call_iid = InstId::new(m.insts.len() as u32);
    let _ = emit(
        &mut m,
        rb,
        Op::Call {
            callee: hook_fn,
            this: None,
            args: vec![cb1, opts],
            kind: CallKind::Direct,
        },
    );
    emit_void(&mut m, rb, Op::Return { value: None });

    let (harness_fn, mb, _) = add_cls_fn(&mut m, cid, "entryHarness", FunctionKind::Function, 0);
    m.func_mut(harness_fn).unwrap().role = erek_ir::FuncRole::SyntheticHarness;
    let c_gs_k = m.consts.intern(Const::String(s_get_state));
    let c_gs_m = m.consts.intern(Const::method_ref(fn_get_state));
    let c_rn_k = m.consts.intern(Const::String(s_render));
    let c_rn_m = m.consts.intern(Const::method_ref(fn_render));
    let c_two = m.consts.intern(Const::Int32(2));
    let members_cid = m
        .consts
        .push_array(vec![c_gs_k, c_gs_m, c_rn_k, c_rn_m, c_two]);
    let host_cls = emit(
        &mut m,
        mb,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: ctor_fn,
            heritage: None,
            members: members_cid,
            member_attrs: Vec::new(),
            count: 2,
        })),
    );
    let host_inst_site = InstId::new(m.insts.len() as u32);
    let host_inst = emit(
        &mut m,
        mb,
        Op::Call {
            callee: host_cls,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
    );
    let render_callee = emit(
        &mut m,
        mb,
        Op::LoadProp {
            object: host_inst,
            name: s_render,
        },
    );
    let _ = emit(
        &mut m,
        mb,
        Op::Call {
            callee: render_callee,
            this: Some(host_inst),
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );
    emit_void(&mut m, mb, Op::Return { value: None });

    let links = ModuleLinkTable::build(&m);
    let mut reactive = ReactiveModelIndex::from_es_accessors(&m);
    reactive.view_render_calls.insert(
        multi_cb_call_iid,
        ViewRenderCall::Callbacks {
            cbs: Box::new([cb1, cb2, cb3]),
        },
    );

    let base = CallGraph::build_with_reactive(&m, &links, &reactive);
    let cfg = PtaConfig {
        reactive_model: Some(Arc::new(reactive)),
        ..PtaConfig::default()
    };
    let crate::dataflow::pta::PtaParts {
        graph: pta_cg,
        tables,
        stats,
    } = analyze(&m, &base, &cfg).into_parts();
    assert!(!stats.capped);
    let closed = tables
        .closed_dispatch()
        .expect("whole-module closed dispatch")
        .clone();
    let oracle = Rung2AliasOracle::new(&m, tables, stats);

    assert_eq!(
        pta_cg.callees_of_call_at(multi_cb_call_iid),
        &[cb1_fn, cb2_fn, cb3_fn]
    );
    assert!(
        pta_cg
            .edge_at(multi_cb_call_iid)
            .is_some_and(|e| e.resolution_complete)
    );
    assert_eq!(pta_cg.callees_of_call_at(state_call_iid), &[fn_get_state]);
    assert!(
        pta_cg
            .edge_at(state_call_iid)
            .is_some_and(|e| e.resolution_complete)
    );
    assert!(closed.is_call_closed(state_call_iid));

    for (self_v, ret_iid) in [
        (cb1_self, cb1_ret_iid),
        (cb2_self, cb2_ret_iid),
        (cb3_self, cb3_ret_iid),
    ] {
        let q_self = oracle.query(self_v, ret_iid);
        assert!(
            !q_self.has_unknown,
            "captured self gained Obj::Unknown: {q_self:?}"
        );
        assert_eq!(q_self.sites.as_slice(), &[host_inst_site]);
    }

    let q_state = oracle.query(state_res, cb1_ret_iid);
    assert!(!q_state.has_unknown, "state result polluted: {q_state:?}");
    assert_eq!(q_state.sites.as_slice(), &[state_payload_site]);

    for (read_v, ret_iid, expected_site) in [
        (read_local1, cb1_ret_iid, local1_site),
        (read_local2, cb2_ret_iid, local2_site),
        (read_local3, cb3_ret_iid, local3_site),
    ] {
        let q_local = oracle.query(read_v, ret_iid);
        assert!(
            !q_local.has_unknown,
            "callback local allocation gained Obj::Unknown: {q_local:?}"
        );
        assert_eq!(q_local.sites.as_slice(), &[expected_site]);
    }

    for sealed_site in [
        local1_site,
        local2_site,
        local3_site,
        cb1_clos_site,
        cb2_clos_site,
        cb3_clos_site,
        opts_site,
        host_inst_site,
        state_payload_site,
    ] {
        assert_eq!(
            oracle.site_may_escape_to_host(sealed_site),
            Some(false),
            "expected site {sealed_site:?} to remain sealed from host escape"
        );
    }
}

#[test]
fn mega_channel_canary_postings_match_exact_catchall_and_scale_2000x2000() {
    // 1. Exact points-to parity across every `project_mega_loc_named_load_deferred`
    //    branch and re-arm path (`loc_accessors` getter + setter-only fallthrough +
    //    own-getter override, `inst_classes` reactive accessor bridge + inherited
    //    prototype getter across dynamic `InheritClass`, `static_accessor_for_class_loc`,
    //    `Slot::Named`, `Slot::Index` via both `LoadPropIdx` and numeric `"0"`, and
    //    `Slot::Dynamic`), comparing:
    //    (a) exact catch-all mode (`max_exact_catchall_writes = usize::MAX`),
    //    (b) thresholded mega-canary postings mode (`max_exact_catchall_writes = 2`),
    //    (c) sliced-then-promoted `PtaSession` (`promote_to_whole_module`).
    {
        let (mut m, cid) = make_esm_module();
        let s_chan0 = m.sym.intern("ChanDomain0");
        let s_chan1 = m.sym.intern("ChanDomain1");
        let s_set = m.sym.intern("set");
        let s_get = m.sym.intern("get");
        let s_wrap_ctor = m.sym.intern("WrapCell");
        let s_bridge_prop = m.sym.intern("bridgeProp");
        let s_backing_prop = m.sym.intern("__bridgeBacking");
        let s_proto_get = m.sym.intern("protoGet");
        let s_fallthrough = m.sym.intern("setterOnlyFallthrough");
        let s_override = m.sym.intern("ownGetterOverride");
        let s_static_get = m.sym.intern("staticGet");
        let s_loc_get = m.sym.intern("locGet");
        let s_late_named = m.sym.intern("lateNamed");
        let s_late_inst_get = m.sym.intern("lateInstGet");
        let s_pre_reg = m.sym.intern("preRegisteredProp");
        let s_ctor_slot = m.sym.intern("ctorSlot");
        let s_num_zero = m.sym.intern("0");
        let s_dyn_probe = m.sym.intern("dynProbe");
        let s_unmatched = m.sym.intern("unmatchedProp");
        let c_empty = m.consts.intern_object([]);
        let c_zero = m.consts.intern(Const::Int32(0));
        let c_undef = m.consts.intern(Const::Undefined);

        let (fn_bridge_stub, bsb, _) =
            add_cls_fn(&mut m, cid, "bridgeStubGet", FunctionKind::Function, 0);
        emit_void(&mut m, bsb, Op::Return { value: None });

        let (fn_proto_get, pgb, _) =
            add_cls_fn(&mut m, cid, "protoGetFn", FunctionKind::Function, 0);
        let proto_get_site = InstId::new(m.insts.len() as u32);
        let proto_get_val = emit(&mut m, pgb, Op::AllocObject { shape: c_empty });
        emit_void(
            &mut m,
            pgb,
            Op::Return {
                value: Some(proto_get_val),
            },
        );

        let (fn_fallthrough_get, fgb, _) =
            add_cls_fn(&mut m, cid, "fallthroughGetFn", FunctionKind::Function, 0);
        let fallthrough_site = InstId::new(m.insts.len() as u32);
        let fallthrough_val = emit(&mut m, fgb, Op::AllocObject { shape: c_empty });
        emit_void(
            &mut m,
            fgb,
            Op::Return {
                value: Some(fallthrough_val),
            },
        );

        let (fn_noop_set, nsb, _) = add_cls_fn(&mut m, cid, "noopSetFn", FunctionKind::Function, 1);
        emit_void(&mut m, nsb, Op::Return { value: None });

        let (fn_shadowed_proto_get, spgb, _) =
            add_cls_fn(&mut m, cid, "shadowedProtoGetFn", FunctionKind::Function, 0);
        let _shadowed_val = emit(&mut m, spgb, Op::AllocObject { shape: c_empty });
        emit_void(
            &mut m,
            spgb,
            Op::Return {
                value: Some(_shadowed_val),
            },
        );

        let (fn_own_override_get, oogb, _) =
            add_cls_fn(&mut m, cid, "ownOverrideGetFn", FunctionKind::Function, 0);
        let own_override_site = InstId::new(m.insts.len() as u32);
        let own_override_val = emit(&mut m, oogb, Op::AllocObject { shape: c_empty });
        emit_void(
            &mut m,
            oogb,
            Op::Return {
                value: Some(own_override_val),
            },
        );

        let (fn_static_get, sgb, _) =
            add_cls_fn(&mut m, cid, "staticGetFn", FunctionKind::Function, 0);
        let static_get_site = InstId::new(m.insts.len() as u32);
        let static_get_val = emit(&mut m, sgb, Op::AllocObject { shape: c_empty });
        emit_void(
            &mut m,
            sgb,
            Op::Return {
                value: Some(static_get_val),
            },
        );

        let (fn_loc_get, lgb, _) = add_cls_fn(&mut m, cid, "locGetFn", FunctionKind::Function, 0);
        let loc_get_site = InstId::new(m.insts.len() as u32);
        let loc_get_val = emit(&mut m, lgb, Op::AllocObject { shape: c_empty });
        emit_void(
            &mut m,
            lgb,
            Op::Return {
                value: Some(loc_get_val),
            },
        );

        let (fn_late_cls_get, lcgb, _) =
            add_cls_fn(&mut m, cid, "lateClsGetFn", FunctionKind::Function, 0);
        let late_cls_get_site = InstId::new(m.insts.len() as u32);
        let late_cls_get_val = emit(&mut m, lcgb, Op::AllocObject { shape: c_empty });
        emit_void(
            &mut m,
            lcgb,
            Op::Return {
                value: Some(late_cls_get_val),
            },
        );

        let (plain_ctor, pcb, pcp) =
            add_cls_fn(&mut m, cid, "PlainCtor", FunctionKind::Function, 0);
        emit_void(
            &mut m,
            pcb,
            Op::Return {
                value: Some(pcp[2]),
            },
        );

        let (late_cls_ctor, lccb, lccp) =
            add_cls_fn(&mut m, cid, "LateClsCtor", FunctionKind::Function, 0);
        emit_void(
            &mut m,
            lccb,
            Op::Return {
                value: Some(lccp[2]),
            },
        );

        // `BaseCls` returned through a helper function so `SubCls extends getBase()`
        // resolves `Handler::InheritClass` dynamically via PTA value flow.
        let (base_ctor, bcb, bcp) = add_cls_fn(&mut m, cid, "BaseCtor", FunctionKind::Function, 0);
        emit_void(
            &mut m,
            bcb,
            Op::Return {
                value: Some(bcp[2]),
            },
        );

        let (sub_ctor, scb, scp) = add_cls_fn(&mut m, cid, "SubCtor", FunctionKind::Function, 0);
        let bridge_payload_site = InstId::new(m.insts.len() as u32);
        let bridge_payload = emit(&mut m, scb, Op::AllocObject { shape: c_empty });
        let wrap_ctor_g = emit(
            &mut m,
            scb,
            Op::TryGetGlobal {
                name: s_wrap_ctor,
                default: None,
            },
        );
        let wrap_call_iid = InstId::new(m.insts.len() as u32);
        let wrap_cell = emit(
            &mut m,
            scb,
            Op::Call {
                callee: wrap_ctor_g,
                this: None,
                args: vec![bridge_payload],
                kind: CallKind::New,
            },
        );
        emit_void(
            &mut m,
            scb,
            Op::StoreProp {
                object: scp[2],
                name: s_backing_prop,
                value: wrap_cell,
            },
        );
        emit_void(
            &mut m,
            scb,
            Op::Return {
                value: Some(scp[2]),
            },
        );

        let (fn_id_base, ibb, ibp) = add_cls_fn(&mut m, cid, "idBase", FunctionKind::Function, 1);
        emit_void(
            &mut m,
            ibb,
            Op::Return {
                value: Some(ibp[3]),
            },
        );

        // Late-mutator helper invoked after reads are already registered in `main_fn`,
        // exercising `rearm_mega_storage_bucket_deferred`,
        // `rearm_mega_storage_accessor_deferred`,
        // `rearm_mega_storage_inst_classes_deferred`, and
        // `insert_mega_loc_into_views_deferred` against pre-existing `mega_storage_named_loads`.
        let (fn_late_mutate, lmb, lmp) =
            add_cls_fn(&mut m, cid, "lateMutate", FunctionKind::Function, 4);
        let late_named_site = InstId::new(m.insts.len() as u32);
        let late_named_val = emit(&mut m, lmb, Op::AllocObject { shape: c_empty });
        emit_void(
            &mut m,
            lmb,
            Op::StoreProp {
                object: lmp[3],
                name: s_late_named,
                value: late_named_val,
            },
        );
        let late_undef = emit(&mut m, lmb, Op::LoadConst(c_undef));
        let late_key_loc = load_string(&mut m, lmb, "locGet");
        let loc_get_ref = load_method_ref(&mut m, lmb, fn_loc_get);
        let _ = emit(
            &mut m,
            lmb,
            Op::DefineGetterSetterByValue {
                obj: lmp[4],
                key: late_key_loc,
                getter: loc_get_ref,
                setter: late_undef,
                set_name: late_undef,
            },
        );
        // Feed `LateCls` into `poly_ctor_box.ctorSlot` (`lmp[5]`) so `poly_inst`
        // (already inside `mega_storage_locs`) dynamically gains a second class in `inst_classes`!
        emit_void(
            &mut m,
            lmb,
            Op::StoreProp {
                object: lmp[5],
                name: s_ctor_slot,
                value: lmp[6],
            },
        );
        // Also write a brand-new object into `DOMAIN_0` AFTER `main_fn`'s loads fired!
        let late_c0 = emit(
            &mut m,
            lmb,
            Op::TryGetGlobal {
                name: s_chan0,
                default: None,
            },
        );
        let late_c0_set = emit(
            &mut m,
            lmb,
            Op::LoadProp {
                object: late_c0,
                name: s_set,
            },
        );
        let late_written_obj = emit(&mut m, lmb, Op::AllocObject { shape: c_empty });
        let pre_reg_site = InstId::new(m.insts.len() as u32);
        let pre_reg_payload = emit(&mut m, lmb, Op::AllocObject { shape: c_empty });
        emit_void(
            &mut m,
            lmb,
            Op::StoreProp {
                object: late_written_obj,
                name: s_pre_reg,
                value: pre_reg_payload,
            },
        );
        let late_w_key = load_string(&mut m, lmb, "k_late_obj");
        let late_w_iid = InstId::new(m.insts.len() as u32);
        let _ = emit(
            &mut m,
            lmb,
            Op::Call {
                callee: late_c0_set,
                this: Some(late_c0),
                args: vec![late_w_key, late_written_obj],
                kind: CallKind::Dynamic,
            },
        );
        emit_void(&mut m, lmb, Op::Return { value: None });

        let (main_fn, mb, mp) = add_cls_fn(&mut m, cid, "entryMain", FunctionKind::Function, 1);
        m.func_mut(main_fn).unwrap().role = erek_ir::FuncRole::ModuleInit;
        let dyn_key = mp[3];
        let zero_v = emit(&mut m, mb, Op::LoadConst(c_zero));
        let undef_v = emit(&mut m, mb, Op::LoadConst(c_undef));

        let c0 = emit(
            &mut m,
            mb,
            Op::TryGetGlobal {
                name: s_chan0,
                default: None,
            },
        );
        let c0_set = emit(
            &mut m,
            mb,
            Op::LoadProp {
                object: c0,
                name: s_set,
            },
        );
        let c0_get = emit(
            &mut m,
            mb,
            Op::LoadProp {
                object: c0,
                name: s_get,
            },
        );
        let c1 = emit(
            &mut m,
            mb,
            Op::TryGetGlobal {
                name: s_chan1,
                default: None,
            },
        );
        let c1_set = emit(
            &mut m,
            mb,
            Op::LoadProp {
                object: c1,
                name: s_set,
            },
        );
        let c1_get = emit(
            &mut m,
            mb,
            Op::LoadProp {
                object: c1,
                name: s_get,
            },
        );

        let empty_mem = m.consts.intern(Const::ArrayLiteral(Vec::new()));
        let base_cls_site = InstId::new(m.insts.len() as u32);
        let base_cls_val = emit(
            &mut m,
            mb,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: base_ctor,
                heritage: None,
                members: empty_mem,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );
        let id_base_clo = closure_of(&mut m, mb, fn_id_base);
        let dyn_base_val = emit(
            &mut m,
            mb,
            Op::Call {
                callee: id_base_clo,
                this: None,
                args: vec![base_cls_val],
                kind: CallKind::Direct,
            },
        );
        let sub_cls_site = InstId::new(m.insts.len() as u32);
        let sub_cls_val = emit(
            &mut m,
            mb,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: sub_ctor,
                heritage: Some(dyn_base_val),
                members: empty_mem,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );
        let sub_inst = emit(
            &mut m,
            mb,
            Op::Call {
                callee: sub_cls_val,
                this: None,
                args: Vec::new(),
                kind: CallKind::New,
            },
        );

        // Attach setter-only `(None, Some(fn_noop_set))` on `sub_inst.setterOnlyFallthrough`
        // (must fall through to `BaseCls` prototype getter!) and own getter
        // `(Some(fn_own_override_get), None)` on `sub_inst.ownGetterOverride` (must override!).
        let key_ft = load_string(&mut m, mb, "setterOnlyFallthrough");
        let noop_set_ref = load_method_ref(&mut m, mb, fn_noop_set);
        let _ = emit(
            &mut m,
            mb,
            Op::DefineGetterSetterByValue {
                obj: sub_inst,
                key: key_ft,
                getter: undef_v,
                setter: noop_set_ref,
                set_name: undef_v,
            },
        );
        let key_ov = load_string(&mut m, mb, "ownGetterOverride");
        let own_ov_ref = load_method_ref(&mut m, mb, fn_own_override_get);
        let _ = emit(
            &mut m,
            mb,
            Op::DefineGetterSetterByValue {
                obj: sub_inst,
                key: key_ov,
                getter: own_ov_ref,
                setter: undef_v,
                set_name: undef_v,
            },
        );

        let arr_val = emit(&mut m, mb, Op::AllocArray { shape: None });
        let idx_payload_site = InstId::new(m.insts.len() as u32);
        let idx_payload = emit(&mut m, mb, Op::AllocObject { shape: c_empty });
        emit_void(
            &mut m,
            mb,
            Op::StorePropIdx {
                object: arr_val,
                index: zero_v,
                value: idx_payload,
            },
        );

        let late_bucket_holder = emit(&mut m, mb, Op::AllocObject { shape: c_empty });
        let late_acc_holder = emit(&mut m, mb, Op::AllocObject { shape: c_empty });

        let plain_cls_val = emit(
            &mut m,
            mb,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: plain_ctor,
                heritage: None,
                members: empty_mem,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );
        let late_cls_site = InstId::new(m.insts.len() as u32);
        let late_cls_val = emit(
            &mut m,
            mb,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: late_cls_ctor,
                heritage: None,
                members: empty_mem,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );
        let poly_ctor_box = emit(&mut m, mb, Op::AllocObject { shape: c_empty });
        emit_void(
            &mut m,
            mb,
            Op::StoreProp {
                object: poly_ctor_box,
                name: s_ctor_slot,
                value: plain_cls_val,
            },
        );
        let dyn_poly_ctor = emit(
            &mut m,
            mb,
            Op::LoadProp {
                object: poly_ctor_box,
                name: s_ctor_slot,
            },
        );
        let poly_inst = emit(
            &mut m,
            mb,
            Op::Call {
                callee: dyn_poly_ctor,
                this: None,
                args: Vec::new(),
                kind: CallKind::New,
            },
        );

        let mut reactive = ReactiveModelIndex::from_es_accessors(&m);
        reactive.wrapper_calls.insert(
            wrap_call_iid,
            WrapperCallSite {
                func: sub_ctor,
                kind: ReactiveWrapperKind::ObservedLocal,
                init_arg: Some(bridge_payload),
                channel_domain: None,
                channel_key_val: None,
                channel_key: None,
                channel_two_way: false,
            },
        );
        reactive.bridges_by_class_prop.insert(
            (base_cls_site, s_bridge_prop),
            ReactiveAccessorBridge {
                class_site: base_cls_site,
                prop: s_bridge_prop,
                backing_prop: s_backing_prop,
                getter: fn_bridge_stub,
                setter: None,
                unwraps_observed: false,
            },
        );
        reactive.class_accessors.push(AttachedClassAccessor {
            attach_inst: None,
            class_site: base_cls_site,
            is_static: false,
            prop: s_proto_get,
            getter: Some(fn_proto_get),
            setter: None,
        });
        reactive.class_accessors.push(AttachedClassAccessor {
            attach_inst: None,
            class_site: base_cls_site,
            is_static: false,
            prop: s_fallthrough,
            getter: Some(fn_fallthrough_get),
            setter: None,
        });
        reactive.class_accessors.push(AttachedClassAccessor {
            attach_inst: None,
            class_site: base_cls_site,
            is_static: false,
            prop: s_override,
            getter: Some(fn_shadowed_proto_get),
            setter: None,
        });
        reactive.class_accessors.push(AttachedClassAccessor {
            attach_inst: None,
            class_site: base_cls_site,
            is_static: true,
            prop: s_static_get,
            getter: Some(fn_static_get),
            setter: None,
        });
        reactive.class_accessors.push(AttachedClassAccessor {
            attach_inst: None,
            class_site: late_cls_site,
            is_static: false,
            prop: s_late_inst_get,
            getter: Some(fn_late_cls_get),
            setter: None,
        });
        let s_k_late_obj = m.sym.intern("k_late_obj");
        reactive.channel_api_calls.insert(
            late_w_iid,
            ChannelApiCall::Write {
                domain: ChannelDomain::DOMAIN_0,
                key: Some(s_k_late_obj),
                value: late_written_obj,
            },
        );

        let _ = sub_cls_site;
        let domain0_vals = [
            ("k_sub_inst", sub_inst),
            ("k_sub_cls", sub_cls_val),
            ("k_arr", arr_val),
            ("k_late_b", late_bucket_holder),
            ("k_late_a", late_acc_holder),
            ("k_poly", poly_inst),
        ];
        for (k_str, val) in domain0_vals {
            let k_sym = m.sym.intern(k_str);
            let k_v = load_string(&mut m, mb, k_str);
            let w_iid = InstId::new(m.insts.len() as u32);
            let _ = emit(
                &mut m,
                mb,
                Op::Call {
                    callee: c0_set,
                    this: Some(c0),
                    args: vec![k_v, val],
                    kind: CallKind::Dynamic,
                },
            );
            reactive.channel_api_calls.insert(
                w_iid,
                ChannelApiCall::Write {
                    domain: ChannelDomain::DOMAIN_0,
                    key: Some(k_sym),
                    value: val,
                },
            );
        }

        // `DOMAIN_1`: 3 writes (> 2) including a `Slot::Dynamic` object.
        let dyn_slot_obj = emit(&mut m, mb, Op::AllocObject { shape: c_empty });
        let dyn_slot_site = InstId::new(m.insts.len() as u32);
        let dyn_slot_payload = emit(&mut m, mb, Op::AllocObject { shape: c_empty });
        emit_void(
            &mut m,
            mb,
            Op::StorePropDyn {
                object: dyn_slot_obj,
                key: dyn_key,
                value: dyn_slot_payload,
            },
        );
        let d1_pad1 = emit(&mut m, mb, Op::AllocObject { shape: c_empty });
        let d1_pad2 = emit(&mut m, mb, Op::AllocObject { shape: c_empty });
        for (k_str, val) in [
            ("d1_dyn", dyn_slot_obj),
            ("d1_p1", d1_pad1),
            ("d1_p2", d1_pad2),
        ] {
            let k_sym = m.sym.intern(k_str);
            let k_v = load_string(&mut m, mb, k_str);
            let w_iid = InstId::new(m.insts.len() as u32);
            let _ = emit(
                &mut m,
                mb,
                Op::Call {
                    callee: c1_set,
                    this: Some(c1),
                    args: vec![k_v, val],
                    kind: CallKind::Dynamic,
                },
            );
            reactive.channel_api_calls.insert(
                w_iid,
                ChannelApiCall::Write {
                    domain: ChannelDomain::DOMAIN_1,
                    key: Some(k_sym),
                    value: val,
                },
            );
        }

        let r0_iid = InstId::new(m.insts.len() as u32);
        let dyn_v0 = emit(
            &mut m,
            mb,
            Op::Call {
                callee: c0_get,
                this: Some(c0),
                args: vec![dyn_key],
                kind: CallKind::Dynamic,
            },
        );
        reactive.channel_api_calls.insert(
            r0_iid,
            ChannelApiCall::Read {
                domain: ChannelDomain::DOMAIN_0,
                key: None,
            },
        );

        let r1_iid = InstId::new(m.insts.len() as u32);
        let dyn_v1 = emit(
            &mut m,
            mb,
            Op::Call {
                callee: c1_get,
                this: Some(c1),
                args: vec![dyn_key],
                kind: CallKind::Dynamic,
            },
        );
        reactive.channel_api_calls.insert(
            r1_iid,
            ChannelApiCall::Read {
                domain: ChannelDomain::DOMAIN_1,
                key: None,
            },
        );

        let q_bridge = emit(
            &mut m,
            mb,
            Op::LoadProp {
                object: dyn_v0,
                name: s_bridge_prop,
            },
        );
        let q_proto = emit(
            &mut m,
            mb,
            Op::LoadProp {
                object: dyn_v0,
                name: s_proto_get,
            },
        );
        let q_fallthrough = emit(
            &mut m,
            mb,
            Op::LoadProp {
                object: dyn_v0,
                name: s_fallthrough,
            },
        );
        let q_override = emit(
            &mut m,
            mb,
            Op::LoadProp {
                object: dyn_v0,
                name: s_override,
            },
        );
        let q_static = emit(
            &mut m,
            mb,
            Op::LoadProp {
                object: dyn_v0,
                name: s_static_get,
            },
        );
        let q_loc = emit(
            &mut m,
            mb,
            Op::LoadProp {
                object: dyn_v0,
                name: s_loc_get,
            },
        );
        let q_late = emit(
            &mut m,
            mb,
            Op::LoadProp {
                object: dyn_v0,
                name: s_late_named,
            },
        );
        let q_late_inst = emit(
            &mut m,
            mb,
            Op::LoadProp {
                object: dyn_v0,
                name: s_late_inst_get,
            },
        );
        let q_pre_reg = emit(
            &mut m,
            mb,
            Op::LoadProp {
                object: dyn_v0,
                name: s_pre_reg,
            },
        );
        let q_num_zero = emit(
            &mut m,
            mb,
            Op::LoadProp {
                object: dyn_v0,
                name: s_num_zero,
            },
        );
        let q_idx = emit(
            &mut m,
            mb,
            Op::LoadPropIdx {
                object: dyn_v0,
                index: zero_v,
            },
        );
        let q_unmatched = emit(
            &mut m,
            mb,
            Op::LoadProp {
                object: dyn_v0,
                name: s_unmatched,
            },
        );
        let q_d1_named = emit(
            &mut m,
            mb,
            Op::LoadProp {
                object: dyn_v1,
                name: s_dyn_probe,
            },
        );
        let q_d1_idx = emit(
            &mut m,
            mb,
            Op::LoadPropIdx {
                object: dyn_v1,
                index: zero_v,
            },
        );

        // Trigger `lateMutate(...)` via dynamic closure call so `lateMutate` scans
        // AFTER `main_fn`'s loads are already registered in `mega_storage_named_loads`.
        let late_clo = closure_of(&mut m, mb, fn_late_mutate);
        let _ = emit(
            &mut m,
            mb,
            Op::Call {
                callee: late_clo,
                this: None,
                args: vec![
                    late_bucket_holder,
                    late_acc_holder,
                    poly_ctor_box,
                    late_cls_val,
                ],
                kind: CallKind::Dynamic,
            },
        );
        emit_void(&mut m, mb, Op::Return { value: None });

        reactive.rebuild_derived_tables();
        let reactive_arc = Arc::new(reactive);
        let links = ModuleLinkTable::build(&m);
        let base = CallGraph::build_with_reactive(&m, &links, &reactive_arc);

        let exact_cfg = PtaConfig {
            reactive_model: Some(Arc::clone(&reactive_arc)),
            canary_policy: ChannelCanaryPolicy {
                max_exact_catchall_writes: usize::MAX,
                max_exact_wildcard_writes: usize::MAX,
            },
            ..PtaConfig::default()
        };
        let canary_cfg = PtaConfig {
            reactive_model: Some(Arc::clone(&reactive_arc)),
            canary_policy: ChannelCanaryPolicy {
                max_exact_catchall_writes: 2,
                max_exact_wildcard_writes: 2,
            },
            ..PtaConfig::default()
        };

        let crate::dataflow::pta::PtaParts {
            graph: _,
            tables: exact_tables,
            stats: exact_stats,
        } = analyze(&m, &base, &exact_cfg).into_parts();
        assert!(!exact_stats.capped);
        let exact_oracle = Rung2AliasOracle::new(&m, exact_tables, exact_stats);

        let crate::dataflow::pta::PtaParts {
            graph: _,
            tables: canary_tables,
            stats: canary_stats,
        } = analyze(&m, &base, &canary_cfg).into_parts();
        assert!(!canary_stats.capped);
        let canary_oracle = Rung2AliasOracle::new(&m, canary_tables, canary_stats);

        let mut session = PtaSession::new(&m, &links, &base, &canary_cfg);
        session.expand_roots(Some(&[main_fn]));
        session.expand_roots(None);
        let crate::dataflow::pta::PtaParts {
            graph: _,
            tables: promoted_tables,
            stats: promoted_stats,
        } = session.finish().into_parts();
        assert!(!promoted_stats.capped);
        let promoted_oracle = Rung2AliasOracle::new(&m, promoted_tables, promoted_stats);

        let expected: &[(ValueId, &[InstId], &str)] = &[
            (q_bridge, &[bridge_payload_site], "reactive accessor bridge"),
            (q_proto, &[proto_get_site], "inherited prototype getter"),
            (
                q_fallthrough,
                &[fallthrough_site],
                "setter-only loc_accessors fallthrough to inst_classes",
            ),
            (
                q_override,
                &[own_override_site],
                "own loc_accessors getter shadowing prototype getter",
            ),
            (
                q_static,
                &[static_get_site],
                "inherited static class getter",
            ),
            (q_loc, &[loc_get_site], "late-attached loc_accessors getter"),
            (
                q_late,
                &[late_named_site],
                "late-rearmed Slot::Named bucket",
            ),
            (
                q_late_inst,
                &[late_cls_get_site],
                "late-rearmed inst_classes prototype getter",
            ),
            (
                q_pre_reg,
                &[pre_reg_site],
                "late mega-storage write against pre-registered Read::Named load",
            ),
            (
                q_num_zero,
                &[idx_payload_site],
                "numeric Read::Named(\"0\")",
            ),
            (q_idx, &[idx_payload_site], "Read::Index"),
            (q_unmatched, &[], "unmatched named load"),
            (
                q_d1_named,
                &[dyn_slot_site],
                "Slot::Dynamic via Read::Named",
            ),
            (q_d1_idx, &[dyn_slot_site], "Slot::Dynamic via Read::Index"),
        ];

        for &(q_val, exp_sites, label) in expected {
            let mut want = AllocSiteSet::new();
            for &s in exp_sites {
                want.insert(s);
            }
            let got_exact = exact_oracle.scanned_concrete_sites_at(q_val);
            let got_canary = canary_oracle.scanned_concrete_sites_at(q_val);
            let got_promoted = promoted_oracle.scanned_concrete_sites_at(q_val);
            assert_eq!(got_canary, Some(want.clone()), "canary mismatch on {label}");
            assert_eq!(got_exact, got_canary, "exact vs canary mismatch on {label}");
            assert_eq!(
                got_promoted, got_canary,
                "session promote_to_whole_module mismatch on {label}"
            );
        }
    }

    // 2. Large-scale `2,000` mega-storage objects × `2,000` distinct `Read::Named`
    //    loads regression gate: verifies linear `O(L + Q)` postings scaling and
    //    exact singleton projection on every load without cross-slot blowup.
    {
        const SCALE: usize = 2_000;
        let (mut m, cid) = make_esm_module();
        let s_chan0 = m.sym.intern("ScaleChan0");
        let s_set = m.sym.intern("set");
        let s_get = m.sym.intern("get");
        let c_empty = m.consts.intern_object([]);

        let (main_fn, mb, mp) = add_cls_fn(&mut m, cid, "scaleMain", FunctionKind::Function, 1);
        m.func_mut(main_fn).unwrap().role = erek_ir::FuncRole::ModuleInit;
        let dyn_key = mp[3];
        let c0 = emit(
            &mut m,
            mb,
            Op::TryGetGlobal {
                name: s_chan0,
                default: None,
            },
        );
        let c0_set = emit(
            &mut m,
            mb,
            Op::LoadProp {
                object: c0,
                name: s_set,
            },
        );
        let c0_get = emit(
            &mut m,
            mb,
            Op::LoadProp {
                object: c0,
                name: s_get,
            },
        );

        let mut reactive = ReactiveModelIndex::from_es_accessors(&m);
        let mut prop_syms = Vec::with_capacity(SCALE);
        let mut payload_sites = Vec::with_capacity(SCALE);

        for i in 0..SCALE {
            let prop_sym = m.sym.intern(&format!("p_{i}"));
            prop_syms.push(prop_sym);
            let holder = emit(&mut m, mb, Op::AllocObject { shape: c_empty });
            let payload_site = InstId::new(m.insts.len() as u32);
            let payload = emit(&mut m, mb, Op::AllocObject { shape: c_empty });
            payload_sites.push(payload_site);
            emit_void(
                &mut m,
                mb,
                Op::StoreProp {
                    object: holder,
                    name: prop_sym,
                    value: payload,
                },
            );
            let k_str = format!("sk_{i}");
            let k_sym = m.sym.intern(&k_str);
            let k_val = load_string(&mut m, mb, &k_str);
            let w_iid = InstId::new(m.insts.len() as u32);
            let _ = emit(
                &mut m,
                mb,
                Op::Call {
                    callee: c0_set,
                    this: Some(c0),
                    args: vec![k_val, holder],
                    kind: CallKind::Dynamic,
                },
            );
            reactive.channel_api_calls.insert(
                w_iid,
                ChannelApiCall::Write {
                    domain: ChannelDomain::DOMAIN_0,
                    key: Some(k_sym),
                    value: holder,
                },
            );
        }

        let r_iid = InstId::new(m.insts.len() as u32);
        let dyn_val = emit(
            &mut m,
            mb,
            Op::Call {
                callee: c0_get,
                this: Some(c0),
                args: vec![dyn_key],
                kind: CallKind::Dynamic,
            },
        );
        reactive.channel_api_calls.insert(
            r_iid,
            ChannelApiCall::Read {
                domain: ChannelDomain::DOMAIN_0,
                key: None,
            },
        );

        let mut load_vals = Vec::with_capacity(SCALE);
        for &prop_sym in &prop_syms {
            let lv = emit(
                &mut m,
                mb,
                Op::LoadProp {
                    object: dyn_val,
                    name: prop_sym,
                },
            );
            load_vals.push(lv);
        }
        emit_void(&mut m, mb, Op::Return { value: None });

        reactive.rebuild_derived_tables();
        let links = ModuleLinkTable::build(&m);
        let base = CallGraph::build_with_reactive(&m, &links, &reactive);
        let cfg = PtaConfig {
            reactive_model: Some(Arc::new(reactive)),
            ..PtaConfig::default()
        };

        let t0 = std::time::Instant::now();
        let crate::dataflow::pta::PtaParts {
            graph: _,
            tables,
            stats,
        } = analyze(&m, &base, &cfg).into_parts();
        let elapsed = t0.elapsed();
        assert!(!stats.capped);
        assert!(
            stats.flow_edges <= SCALE * 8,
            "expected O(L + Q) flow edges, got {}",
            stats.flow_edges
        );
        assert!(
            elapsed < std::time::Duration::from_secs(2),
            "2000x2000 mega-canary projection regressed to {elapsed:?}"
        );

        let oracle = Rung2AliasOracle::new(&m, tables, stats);
        for (i, (&lv, &psite)) in load_vals.iter().zip(payload_sites.iter()).enumerate() {
            assert_eq!(
                oracle.scanned_concrete_sites_at(lv),
                Some(AllocSiteSet::one(psite)),
                "mismatch at prop p_{i}"
            );
        }
    }
}
